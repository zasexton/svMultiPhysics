/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#include "Interfaces/detail/PlanarMaterialBalanceGeometry.h"
#include "Interfaces/detail/PlanarMaterialBoundaryPoint.h"
#include "Interfaces/detail/PlanarMaterialSweptEdge.h"

#include "Assembly/Assembler.h"
#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#endif
#include "Interfaces/LevelSetInterfaceBuilder.h"
#include "Quadrature/QuadratureFactory.h"

#include <boost/multiprecision/cpp_int.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace svmp::FE::interfaces
{
namespace
{

using Rational = boost::multiprecision::cpp_rational;
using Point = std::array<Real, 3>;
using Side = geometry::CutIntegrationSide;

// Carry intersections exactly until the native quadrature and barycentric
// field coordinates are emitted. In particular, rounding a pair of crossing
// lines must not turn point contact into a connection of positive length.
struct Vertex {
    Rational x, y;
    friend bool operator==(const Vertex&, const Vertex&) = default;
};
using Triangle = std::array<Vertex, 3>;
using Polygon = std::vector<Vertex>;
using FacetEndpoints = std::array<Rational, 4>;
using MaterialFacets = std::map<detail::PlanarMaterialSourceId, std::set<FacetEndpoints>>;
// Point records start with a finite elevation, so its NaN encoding is free.
constexpr std::uint64_t material_facet_record = std::numeric_limits<std::uint64_t>::max();
const Triangle reference{{{0, 0}, {1, 0}, {0, 1}}};

Point rounded(const Vertex& a)
{
    return {Real(a.x), Real(a.y), 0};
}
std::uint8_t parentFacetMask(const Vertex& v)
{
    return (v.y == 0 ? 1u : 0u) | (v.x + v.y == 1 ? 2u : 0u) | (v.x == 0 ? 4u : 0u);
}
Point referencePoint(const Vertex& a)
{
    auto xi = rounded(a);
    // A rounded point on the hypotenuse must still be on the same facet in
    // both vertex charts. Subtracting the larger barycentric weight from 1
    // is exact in binary floating point.
    if (a.x + a.y == 1) {
        const std::size_t large = a.x >= a.y ? 0 : 1;
        xi[1 - large] = 1 - xi[large];
    }
    return xi;
}
Vertex exact(const Point& a)
{
    return {a[0], a[1]};
}

using Integer = boost::multiprecision::cpp_int;

void packInteger(std::vector<std::uint64_t>& words, const Integer& n)
{
    if (n == 0) {
        words.push_back(0);
        return;
    }
    const Integer magnitude = n < 0 ? -n : n;
    words.push_back((static_cast<std::uint64_t>(boost::multiprecision::msb(magnitude)) / 64 + 1) * 2 +
                    (n < 0));
    export_bits(magnitude, std::back_inserter(words), 64, false);
}

Integer readInteger(std::span<const std::uint64_t>& words)
{
    if (words.empty())
        throw std::invalid_argument("truncated planar material source chart");
    const auto size = words.front() / 2;
    const bool negative = (words.front() % 2) != 0;
    words = words.subspan(1);
    if (size > words.size())
        throw std::invalid_argument("invalid planar material chart integer length");
    Integer n = 0;
    if (size) {
        import_bits(n, words.begin(), words.begin() + static_cast<std::ptrdiff_t>(size), 64, false);
        words = words.subspan(static_cast<std::size_t>(size));
    }
    return negative ? -n : n;
}

// Most coordinates are representable, including background corners. Only
// serialize coordinates whose exact value differs from their public value.
constexpr std::uint64_t exact_image_flag = std::uint64_t{1} << 18;
constexpr std::uint64_t quadratic_motion_flag = exact_image_flag << 1;

// For normalized time t in [0,1], X(t) = X0 + t (X1 - X0) + t(t-1) K.
// The velocity relative to the endpoint chart is (X1 - X0 + K) / elapsed.
struct QuadraticMotion {
    Triangle k;
    Real elapsed{};
};

void retainChart(PlanarMaterialTriangle& t, const Triangle& xi, const Triangle& physical,
                 const Triangle* image = nullptr, const QuadraticMotion* motion = nullptr)
{
    auto& words = t.source_chart_words;
    std::uint64_t mask = image ? exact_image_flag : 0, bit = 1;
    if (image)
        words.push_back(0);
    for (unsigned chart = 0; chart < (image ? 3u : 2u); ++chart) {
        const auto& exact_chart = chart == 0 ? xi : (chart == 1 ? physical : *image);
        const auto& public_chart = chart == 0 ? t.source_coordinates : (chart == 1 ? t.departure : t.arrival);
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t d = 0; d < 2; ++d, bit <<= 1) {
                const auto& v = d == 0 ? exact_chart[i].x : exact_chart[i].y;
                if (v == Rational(public_chart[i][d]))
                    continue;
                if (!mask)
                    words.push_back(0);
                mask |= bit;
                packInteger(words, numerator(v));
                packInteger(words, denominator(v));
            }
        }
    }
    if (motion) {
        mask |= quadratic_motion_flag;
        words.push_back(std::bit_cast<std::uint64_t>(motion->elapsed));
        for (const auto& vertex : motion->k) {
            for (const auto* coordinate : {&vertex.x, &vertex.y}) {
                packInteger(words, numerator(*coordinate));
                if (*coordinate != 0) packInteger(words, denominator(*coordinate));
            }
        }
    }
    if (mask)
        words.front() = mask;
}

std::optional<QuadraticMotion>
restoreChart(const PlanarMaterialTriangle& t, Triangle& xi, Triangle& departure, Triangle& arrival)
{
    std::span<const std::uint64_t> words = t.source_chart_words;
    if (words.empty())
        return {};
    const auto mask = words.front();
    words = words.subspan(1);
    const bool exact_image = (mask & exact_image_flag) != 0;
    if (!mask || mask >= (exact_image ? 2 * quadratic_motion_flag : 4096))
        throw std::invalid_argument("invalid planar material source chart mask");
    std::uint64_t bit = 1;
    for (Triangle* chart : {&xi, &departure, &arrival}) {
        if (chart == &arrival && !exact_image)
            break;
        for (auto& v : *chart)
            for (Rational* coordinate : {&v.x, &v.y}) {
                if (mask & bit) {
                    const auto n = readInteger(words), den = readInteger(words);
                    if (den <= 0)
                        throw std::invalid_argument("invalid planar material chart denominator");
                    *coordinate = Rational(n, den);
                }
                bit <<= 1;
            }
    }
    std::optional<QuadraticMotion> motion;
    if (mask & quadratic_motion_flag) {
        if (words.empty())
            throw std::invalid_argument("missing quadratic material interval");
        motion.emplace();
        motion->elapsed = std::bit_cast<Real>(words.front());
        words = words.subspan(1);
        if (!std::isfinite(motion->elapsed) || motion->elapsed <= 0)
            throw std::invalid_argument("invalid quadratic material interval");
        for (auto& v : motion->k)
            for (auto* c : {&v.x, &v.y}) {
                const auto n = readInteger(words);
                if (n == 0) continue;
                const auto den = readInteger(words);
                if (den <= 0) throw std::invalid_argument("invalid quadratic material chart denominator");
                *c = Rational(n, den);
            }
    }
    if (!words.empty())
        throw std::invalid_argument("trailing planar material source chart data");
    for (std::size_t j = 0; j < 3; ++j) {
        const auto rounded_departure = rounded(departure[j]);
        if (referencePoint(xi[j]) != t.source_coordinates[j] || rounded_departure[0] != t.departure[j][0] ||
            rounded_departure[1] != t.departure[j][1])
            throw std::invalid_argument("planar material trajectory has stale exact source coordinates");
        if (exact_image) {
            const auto target = rounded(arrival[j]);
            if (target[0] != t.arrival[j][0] || target[1] != t.arrival[j][1])
                throw std::invalid_argument("planar material trajectory has stale exact arrival coordinates");
            continue;
        }
        // Apply the displacement the field supplied at the represented
        // point. An identity map preserves the exact accepted material.
        arrival[j].x += departure[j].x - Rational(t.departure[j][0]);
        arrival[j].y += departure[j].y - Rational(t.departure[j][1]);
    }
    return motion;
}

Triangle exactTriangle(const PlanarTriangleCoordinates& p)
{
    for (const auto& v : p) {
        if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2]) || v[2] != p[0][2]) {
            throw std::invalid_argument("planar material cut requires finite triangles in an xy plane");
        }
    }
    return {exact(p[0]), exact(p[1]), exact(p[2])};
}

// Positive homogeneous weights preserve the orientation of an exact directed
// edge without reducing a rational determinant at each vertex.
struct HomogeneousPoint {
    Integer x, y, weight;
    explicit HomogeneousPoint(const Vertex& p)
    {
        const auto wx = denominator(p.x), wy = denominator(p.y);
        if (wx == wy) {
            x = numerator(p.x);
            y = numerator(p.y);
            weight = wx;
        } else {
            x = numerator(p.x) * wy;
            y = numerator(p.y) * wx;
            weight = wx * wy;
        }
    }
};

struct DirectedHalfPlane {
    Integer x, y, constant;
    DirectedHalfPlane(const HomogeneousPoint& a, const HomogeneousPoint& b)
        : x(a.y * b.weight - a.weight * b.y), y(a.weight * b.x - a.x * b.weight),
          constant(a.x * b.y - a.y * b.x)
    {
    }
    Integer evaluate(const HomogeneousPoint& p) const
    {
        return x * p.x + y * p.y + constant * p.weight;
    }
    bool contains(const HomogeneousPoint& p) const { return evaluate(p) >= 0; }
};

Rational orient(const Vertex& a, const Vertex& b, const Vertex& c)
{
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

Vertex affinePoint(const Triangle& p, const Vertex& xi)
{
    return {p[0].x + xi.x * (p[1].x - p[0].x) + xi.y * (p[2].x - p[0].x),
            p[0].y + xi.x * (p[1].y - p[0].y) + xi.y * (p[2].y - p[0].y)};
}

Vertex inversePoint(const Triangle& p, const Vertex& x)
{
    const Rational det = orient(p[0], p[1], p[2]);
    return {orient(p[0], x, p[2]) / det, orient(p[0], p[1], x) / det};
}

Vertex interpolate(const Vertex& a, const Vertex& b, const Rational& t)
{
    return {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)};
}

struct Bounds {
    Real xmin, xmax, ymin, ymax;
    explicit Bounds(const PlanarTriangleCoordinates& x)
        : xmin(std::min({x[0][0], x[1][0], x[2][0]})), xmax(std::max({x[0][0], x[1][0], x[2][0]})),
          ymin(std::min({x[0][1], x[1][1], x[2][1]})), ymax(std::max({x[0][1], x[1][1], x[2][1]}))
    {
    }
    explicit Bounds(const std::array<Real, 4>& x) : xmin(x[0]), xmax(x[2]), ymin(x[1]), ymax(x[3]) {}
    bool intersects(const Bounds& b) const
    {
        return xmin <= b.xmax && xmax >= b.xmin && ymin <= b.ymax && ymax >= b.ymin;
    }
};

// Parents are visited in increasing xmin. Retire images to their left and
// expose the same candidate set to clipping and caller-visibility checks.
template <class Image, class ReceivingParent, class Visit>
void visitMaterialCandidates(const std::vector<Image>& images, const std::vector<ReceivingParent>& parents,
                             Visit&& visit)
{
    std::vector<std::size_t> by_x(images.size());
    std::iota(by_x.begin(), by_x.end(), std::size_t{0});
    std::sort(by_x.begin(), by_x.end(), [&](auto a, auto b) { return images[a].bounds.xmin < images[b].bounds.xmin; });
    std::set<std::size_t> candidates;
    std::size_t next = 0;
    for (const auto& parent : parents) {
        while (next < by_x.size() && images[by_x[next]].bounds.xmin <= parent.bounds.xmax)
            candidates.insert(by_x[next++]);
        std::erase_if(candidates, [&](auto i) { return images[i].bounds.xmax < parent.bounds.xmin; });
        visit(parent, candidates);
    }
}

Rational doubleArea(const Polygon& p)
{
    Rational sum = 0;
    for (std::size_t i = 1; i + 1 < p.size(); ++i)
        sum += orient(p[0], p[i], p[i + 1]);
    return sum;
}

// Both outputs retain the cyclic order of a convex input. Points on the
// cutting line belong to both closures; a line or a point has zero area.
std::pair<Polygon, Polygon> split(const Polygon& p, const Vertex& a, const Vertex& b)
{
    // An ordered convex polygon has area exactly when a third point is
    // off a line through two distinct vertices, in either winding.
    if (p.size() < 3) return {};
    const auto next = std::find_if(std::next(p.begin()), p.end(), [&](const auto& x) { return x != p.front(); });
    if (next == p.end()) return {};
    const DirectedHalfPlane base{HomogeneousPoint(p.front()), HomogeneousPoint(*next)};
    if (std::none_of(std::next(next), p.end(), [&](const auto& x) { return base.evaluate(HomogeneousPoint(x)) != 0; }))
        return {};
    if (a == b) return {p, p};

    const DirectedHalfPlane line{HomogeneousPoint(a), HomogeneousPoint(b)};
    Polygon left, right;
    left.reserve(p.size() + 1);
    right.reserve(p.size() + 1);
    bool strictly_left = false, strictly_right = false;
    HomogeneousPoint previous(p.back());
    Integer d0 = line.evaluate(previous);
    for (const auto& vertex : p) {
        HomogeneousPoint current(vertex);
        Integer d1 = line.evaluate(current);
        if ((d0 < 0 && d1 > 0) || (d0 > 0 && d1 < 0)) {
            // D1 P0 - D0 P1 is the intersection in homogeneous coordinates.
            // The signs oppose, so positive weights give the same point.
            const Integer w0 = abs(d1), w1 = abs(d0);
            const Integer weight = w0 * previous.weight + w1 * current.weight;
            const Vertex cross{Rational(w0 * previous.x + w1 * current.x, weight),
                               Rational(w0 * previous.y + w1 * current.y, weight)};
            left.push_back(cross);
            right.push_back(cross);
        }
        if (d1 >= 0) left.push_back(vertex);
        if (d1 <= 0) right.push_back(vertex);
        strictly_left |= d1 > 0;
        strictly_right |= d1 < 0;
        previous = std::move(current);
        d0 = std::move(d1);
    }
    // On a positive-area convex input a half-plane retains positive area
    // exactly when it contains a strict vertex. Point and edge contacts vanish.
    if (!strictly_left) left.clear();
    if (!strictly_right) right.clear();
    return {std::move(left), std::move(right)};
}

// Keep the intersected polygon; the disjoint outside pieces cover its
// complement within p, including the parts around an entirely enclosed cut.
Polygon intersect(Polygon p, std::span<const Vertex> clip, std::vector<Polygon>* outside = nullptr)
{
    for (std::size_t i = 0; i < clip.size() && !p.empty(); ++i) {
        auto [inside, remainder] = split(p, clip[i], clip[(i + 1) % clip.size()]);
        if (outside && !remainder.empty())
            outside->push_back(std::move(remainder));
        p = std::move(inside);
    }
    return p;
}

struct Interval {
    Rational first, last;
};

// Collinearity needs only the sign of the determinant. Retain the integer
// numerator so the predicate can avoid reducing intermediate fractions.
Integer differenceNumerator(const Rational& a, const Rational& b)
{
    return numerator(a) * denominator(b) - numerator(b) * denominator(a);
}

bool sameSupportingLine(const Vertex& a, const Vertex& b, const Vertex& c, const Vertex& d)
{
    if (a.x == b.x) return c.x == a.x && d.x == a.x;
    if (a.y == b.y) return c.y == a.y && d.y == a.y;
    if ((a == c && b == d) || (a == d && b == c)) return true;
    // Cross-multiply (bx-ax)(py-ay) = (by-ay)(px-ax). The two
    // denominators of the common origin cancel from both sides.
    const Integer dx = differenceNumerator(b.x, a.x) * denominator(b.y);
    const Integer dy = differenceNumerator(b.y, a.y) * denominator(b.x);
    const auto on_line = [&](const Vertex& p) {
        return dx * differenceNumerator(p.y, a.y) * denominator(p.x) ==
               dy * differenceNumerator(p.x, a.x) * denominator(p.y);
    };
    return on_line(c) && on_line(d);
}

struct SharedEdgeSpan {
    const Rational& from;
    const Rational& to;
    const Rational& first;
    const Rational& last;
    bool opposed;

    Interval parameters() const
    {
        if (first == from && last == to) return {0, 1};
        const Rational length = to - from;
        const auto parameter = [&](const Rational& value) -> Rational {
            if (value == from) return 0;
            if (value == to) return 1;
            return (value - from) / length;
        };
        return {parameter(first), parameter(last)};
    }
};

std::optional<SharedEdgeSpan> sharedEdgeSpan(const Vertex& a, const Vertex& b,
                                            const Vertex& c, const Vertex& d)
{
    const bool use_x = a.x != b.x;
    const auto& from = use_x ? a.x : a.y;
    const auto& to = use_x ? b.x : b.y;
    const auto& start = use_x ? c.x : c.y;
    const auto& end = use_x ? d.x : d.y;
    const bool forward = from < to, other_forward = start < end;
    const auto& lo = std::max(forward ? from : to, other_forward ? start : end);
    const auto& hi = std::min(forward ? to : from, other_forward ? end : start);
    if (!(lo < hi) || !sameSupportingLine(a, b, c, d)) return {};
    return SharedEdgeSpan{from, to, forward ? lo : hi, forward ? hi : lo, forward != other_forward};
}

std::optional<Interval> sharedInterval(const Vertex& a, const Vertex& b, const Vertex& c, const Vertex& d)
{
    if (const auto span = sharedEdgeSpan(a, b, c, d)) return span->parameters();
    return {};
}

// Closed intervals on a dyadic grid in receiving-parent coordinates. The
// grid is only a rejection filter. All positive spans use rational endpoints.
constexpr int edge_grid_fraction_bits = 26;

struct GridInterval {
    std::int32_t lo, hi;
    static constexpr auto unbounded = std::numeric_limits<std::int32_t>::max();
};

GridInterval gridInterval(const Rational& coordinate)
{
    constexpr int limit = 1 << 29;
    const Integer scaled = numerator(coordinate) << edge_grid_fraction_bits;
    Integer quotient, remainder;
    boost::multiprecision::divide_qr(scaled, denominator(coordinate), quotient, remainder);
    // Leave very distant image vertices to the exact predicate. Bounding the
    // finite endpoints to +/-2^29 also bounds each determinant by 2^61.
    if (quotient <= -limit || quotient >= limit)
        return {-GridInterval::unbounded, GridInterval::unbounded};
    const auto q = quotient.convert_to<std::int32_t>();
    return {q - (remainder < 0), q + (remainder > 0)};
}

struct GridBox {
    GridInterval x, y;
};

GridBox pointBounds(const Vertex& p)
{
    return {gridInterval(p.x), gridInterval(p.y)};
}

GridInterval hull(GridInterval a, GridInterval b)
{
    return {std::min(a.lo, b.lo), std::max(a.hi, b.hi)};
}

GridBox hull(GridBox a, GridBox b)
{
    return {hull(a.x, b.x), hull(a.y, b.y)};
}

bool separated(GridInterval a, GridInterval b)
{
    return a.hi < b.lo || b.hi < a.lo;
}

bool separated(GridBox a, GridBox b)
{
    return separated(a.x, b.x) || separated(a.y, b.y);
}

bool excludesPositiveProjection(GridInterval a, GridInterval b, GridInterval c, GridInterval d)
{
    const auto ab = hull(a, b), cd = hull(c, d);
    // Equality at an extreme excludes point-only contact on a varying axis.
    // The same equality on the fixed axis of a vertical or horizontal edge
    // is compatible with a positive shared span.
    return separated(ab, cd) || ((ab.hi == cd.lo || cd.hi == ab.lo) && separated(a, b));
}

bool offSupportingLine(const GridBox& a, const GridBox& b, const GridBox& p)
{
    const auto bounded = [](const GridBox& v) {
        return v.x.hi != GridInterval::unbounded && v.y.hi != GridInterval::unbounded;
    };
    if (!bounded(a) || !bounded(b) || !bounded(p)) return false;
    const std::int64_t dx = b.x.lo - a.x.lo, dy = b.y.lo - a.y.lo;
    const std::int64_t px = p.x.lo - a.x.lo, py = p.y.lo - a.y.lo;
    // Each bounded coordinate is within one grid unit above its lower end,
    // so each difference has absolute error <= 1. Expanding the two
    // products gives this bound on the error of the integer determinant.
    const auto error = std::abs(dx) + std::abs(dy) + std::abs(px) + std::abs(py) + 2;
    return std::abs(dx * py - dy * px) > error;
}

struct PreparedEdge {
    const Vertex &a, &b;
    GridBox first, last;
};

PreparedEdge referenceEdge(std::size_t i)
{
    constexpr GridInterval zero{0, 0};
    constexpr GridInterval one{1 << edge_grid_fraction_bits, 1 << edge_grid_fraction_bits};
    constexpr std::array<GridBox, 3> points{{{zero, zero}, {one, zero}, {zero, one}}};
    const auto next = (i + 1) % points.size();
    return {reference[i], reference[next], points[i], points[next]};
}

std::optional<SharedEdgeSpan> filteredSpan(const PreparedEdge& e, const PreparedEdge& f)
{
    if (excludesPositiveProjection(e.first.x, e.last.x, f.first.x, f.last.x) ||
        excludesPositiveProjection(e.first.y, e.last.y, f.first.y, f.last.y)) return {};
    const bool opposed = e.a == f.b && e.b == f.a;
    if (opposed || (e.a == f.a && e.b == f.b)) {
        const bool use_x = e.a.x != e.b.x;
        if (!use_x && e.a.y == e.b.y) return {};
        const auto& from = use_x ? e.a.x : e.a.y;
        const auto& to = use_x ? e.b.x : e.b.y;
        return SharedEdgeSpan{from, to, from, to, opposed};
    }
    if (offSupportingLine(e.first, e.last, f.first) ||
        offSupportingLine(e.first, e.last, f.last)) return {};
    return sharedEdgeSpan(e.a, e.b, f.a, f.b);
}

// Views are constructed after clipping/subtraction, while all final parent
// polygons and neighboring images have stable addresses and exact vertices.
struct PreparedPolygon {
    std::span<const Vertex> vertices;
    std::vector<GridBox> points;
    GridBox box{};

    explicit PreparedPolygon(std::span<const Vertex> polygon) : vertices(polygon)
    {
        points.reserve(polygon.size());
        for (const auto& p : polygon) {
            const auto bounds = pointBounds(p);
            box = points.empty() ? bounds : hull(box, bounds);
            points.push_back(bounds);
        }
    }

    PreparedEdge edge(std::size_t i) const
    {
        const auto next = (i + 1) % vertices.size();
        return {vertices[i], vertices[next], points[i], points[next]};
    }
};

template<class T, class Coordinates>
std::vector<PreparedPolygon> preparePolygons(const std::vector<T>& inputs, Coordinates T::* coordinates)
{
    std::vector<PreparedPolygon> result;
    result.reserve(inputs.size());
    for (const auto& input : inputs) result.emplace_back(input.*coordinates);
    return result;
}

bool connected(const PreparedPolygon& a, const PreparedPolygon& b)
{
    if (separated(a.box, b.box)) return false;
    for (std::size_t i = 0; i < a.vertices.size(); ++i) {
        const auto subject = a.edge(i);
        for (std::size_t j = 0; j < b.vertices.size(); ++j)
            if (filteredSpan(subject, b.edge(j))) return true;
    }
    return false;
}

bool connected(const Polygon& a, const Polygon& b)
{
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = 0; j < b.size(); ++j) {
            if (sharedEdgeSpan(a[i], a[(i + 1) % a.size()], b[j], b[(j + 1) % b.size()]))
                return true;
        }
    }
    return false;
}

using WidePoint = std::array<long double, 2>;
using WideTriangle = std::array<WidePoint, 3>;
using WideGradient = std::array<WidePoint, 2>;

long double trajectoryValue(const Rational& v)
{
    const auto result = static_cast<long double>(v);
    if (!std::isfinite(result) || (result == 0 && v != 0))
        throw std::range_error("unrepresentable planar material trajectory geometry");
    return result;
}

WidePoint wide(const Vertex& v)
{
    return {trajectoryValue(v.x), trajectoryValue(v.y)};
}

// Coefficients of twice the moving area in normalized time, oriented with
// the departure triangle. Each physical edge has degree at most two.
std::vector<Rational> areaPolynomial(const Triangle& old, const Triangle& image, const Triangle& k,
                                     const Rational& old_det)
{
    const auto edge = [](const Triangle& t, std::size_t j) {
        return Vertex{t[j].x - t[0].x, t[j].y - t[0].y};
    };
    const auto coefficients = [&](std::size_t j) {
        const auto a = edge(old, j), b = edge(image, j), c = edge(k, j);
        return Triangle{a, Vertex{b.x-a.x-c.x, b.y-a.y-c.y}, c};
    };
    const auto x = coefficients(1), y = coefficients(2);
    std::vector<Rational> p(5);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            p[i+j] += x[i].x*y[j].y - x[i].y*y[j].x;
    if (old_det < 0)
        for (auto& c : p) c = -c;

    return p;
}

// Test the orientation over the whole quadratic motion. A change of sign
// and a tangency to zero both fold a material element.
bool nonsingularMotion(const Triangle& old, const Triangle& image, const Triangle& k, const Rational& old_det)
{
    auto p = areaPolynomial(old, image, k, old_det);
    // Positive Bernstein coefficients certify the usual small motion
    // without building a polynomial remainder sequence.
    if (4*p[0]+p[1] > 0 && 6*p[0]+3*p[1]+p[2] > 0 && 4*p[0]+3*p[1]+2*p[2]+p[3] > 0)
        return true; // both endpoint determinants were checked by the caller
    const auto trim = [](auto& polynomial) {
        while (!polynomial.empty() && polynomial.back() == 0) polynomial.pop_back();
    };
    trim(p);
    std::vector<Rational> derivative;
    for (std::size_t i = 1; i < p.size(); ++i) derivative.push_back(i*p[i]);
    int previous[2]{}, changes[2]{};
    // Sturm variations at the endpoints count distinct interior real roots,
    // including even-multiplicity ones that would escape sampled checks.
    while (!p.empty()) {
        const std::array<Rational, 2> endpoints{p.front(), std::accumulate(p.begin(), p.end(), Rational(0))};
        for (std::size_t i = 0; i < endpoints.size(); ++i) {
            if (endpoints[i] == 0) continue;
            const int sign = endpoints[i] < 0 ? -1 : 1;
            if (previous[i] && previous[i] != sign) ++changes[i];
            previous[i] = sign;
        }
        if (derivative.empty()) break;
        while (p.size() >= derivative.size()) {
            const std::size_t offset = p.size() - derivative.size();
            const Rational factor = p.back() / derivative.back();
            for (std::size_t i = 0; i < derivative.size(); ++i) p[offset+i] -= factor*derivative[i];
            trim(p);
        }
        for (auto& c : p) c = -c;
        p.swap(derivative);
    }
    return changes[0] == changes[1];
}

// A time map keeps its orientation over its own interval: both endpoint determinants have one sign and the moving
// area has no root inside. K is zero for a map linear in time.
bool keepsOrientation(const Triangle& departure, const Triangle& arrival, const Triangle& k)
{
    const Rational old_det = orient(departure[0], departure[1], departure[2]);
    return old_det * orient(arrival[0], arrival[1], arrival[2]) > 0 && nonsingularMotion(departure, arrival, k, old_det);
}

struct Source {
    const PlanarMaterialTriangle& data;
    int publisher{-1};
    Triangle coordinates, departure, arrival;
    std::optional<QuadraticMotion> motion;
    WideGradient scaled_velocity_gradient;
    Bounds bounds;
    Rational inverse_jacobian;
    Real jacobian;
    explicit Source(const PlanarMaterialTriangle& s)
        : data(s), coordinates(exactTriangle(s.source_coordinates)), departure(exactTriangle(s.departure)),
          arrival(exactTriangle(s.arrival)), bounds(s.arrivalBounds())
    {
        motion = restoreChart(s, coordinates, departure, arrival);
        const Rational old_det = orient(departure[0], departure[1], departure[2]);
        const Rational new_det = orient(arrival[0], arrival[1], arrival[2]);
        if (s.source_parent_global_id < 0 || !s.source_region || old_det * new_det <= 0 ||
            orient(coordinates[0], coordinates[1], coordinates[2]) == 0 || s.source_coordinates[0][2] != 0 ||
            s.arrival[0][2] != s.departure[0][2]) {
            throw std::invalid_argument(
                "invalid source identity, coordinates, or folded planar material map");
        }
        if (motion && !nonsingularMotion(departure, arrival, motion->k, old_det))
            throw std::invalid_argument("quadratic material trajectory folds inside the interval");
        for (const auto& v : coordinates) {
            if (v.x < 0 || v.y < 0 || Real(v.x + v.y) > 1) {
                throw std::invalid_argument("planar material coordinates lie outside the source triangle");
            }
        }
        // Differentiate the displacement on the original exact image, before
        // triangulation or rounding of a narrow fan on a receiving parent.
        const Vertex e1{arrival[1].x - arrival[0].x, arrival[1].y - arrival[0].y};
        const Vertex e2{arrival[2].x - arrival[0].x, arrival[2].y - arrival[0].y};
        const auto rate_difference = [&](std::size_t j, const Vertex& edge) {
            Vertex h{edge.x - (departure[j].x - departure[0].x), edge.y - (departure[j].y - departure[0].y)};
            if (motion) {
                h.x += motion->k[j].x - motion->k[0].x;
                h.y += motion->k[j].y - motion->k[0].y;
            }
            return h;
        };
        const auto h1 = rate_difference(1, e1), h2 = rate_difference(2, e2);
        const auto row = [&](const Rational& d1, const Rational& d2) {
            return wide({(d1 * e2.y - d2 * e1.y) / new_det, (e1.x * d2 - e2.x * d1) / new_det});
        };
        scaled_velocity_gradient = {row(h1.x, h2.x), row(h1.y, h2.y)};
        inverse_jacobian = old_det / new_det;
        jacobian = Real(new_det / old_det);
        if (!(jacobian > 0) || !std::isfinite(jacobian)) {
            throw std::invalid_argument("planar material Jacobian is unrepresentable");
        }
    }
};

struct Parent {
    MeshIndex local;
    GlobalIndex global;
    int owner;
    bool owned;
    std::array<GlobalIndex, 3> nodes;
    std::array<bool, 3> exterior;
    Triangle physical;
    Real elevation;
    Bounds bounds;
};

struct Piece {
    Polygon polygon;
    const Source* source{};
    Triangle image_in_parent{};
    std::size_t neighbor{};
};

// Each input polygon is convex. A connected union can wrap around a hole.
std::vector<std::vector<std::size_t>> components(const std::vector<PreparedPolygon>& pieces)
{
    std::vector<std::vector<std::size_t>> groups;
    std::vector<bool> visited(pieces.size());
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        if (visited[i])
            continue;
        auto& group = groups.emplace_back();
        group.push_back(i);
        visited[i] = true;
        for (std::size_t k = 0; k < group.size(); ++k) {
            for (std::size_t j = i + 1; j < pieces.size(); ++j) {
                if (!visited[j] && connected(pieces[group[k]], pieces[j])) {
                    group.push_back(j);
                    visited[j] = true;
                }
            }
        }
    }
    return groups;
}

// Subtract the wet polygon from the as-yet unclaimed dry part. Exact area
// equality detects positive-measure overlap even for thin overlapping tips.
void subtractMaterial(std::vector<Piece>& dry, const Polygon& wet)
{
    Rational removed = 0;
    std::vector<Piece> next;
    for (auto& piece : dry) {
        std::vector<Polygon> outside;
        const auto common = intersect(piece.polygon, wet, &outside);
        if (common.empty()) {
            next.push_back(std::move(piece));
        } else {
            removed += doubleArea(common);
            for (auto& remainder : outside)
                next.push_back({std::move(remainder)});
        }
    }
    if (removed != doubleArea(wet)) {
        throw PlanarMaterialImageConflict("overlapping images of planar material triangles");
    }
    dry = std::move(next);
}

struct Segment {
    Vertex a, b;
    std::uint64_t source_edge;
};

struct IncidentSegment {
    Segment geometry;
    CutInterfaceVolumeIncidence incidence;
};

// Split only where an adjacent region changes. A quadrature subdivision of
// the same region on either side must leave the original trace whole.
std::vector<IncidentSegment> incidentSegments(const Segment& segment, const std::vector<PreparedPolygon>& wet,
                                              const std::vector<std::uint64_t>& wet_ids,
                                              const std::vector<PreparedPolygon>& dry,
                                              const std::vector<std::uint64_t>& dry_ids)
{
    using Hit = std::pair<Interval, std::uint64_t>;
    std::set<Rational> endpoints{0, 1};
    const PreparedEdge subject{segment.a, segment.b, pointBounds(segment.a), pointBounds(segment.b)};
    const auto box = hull(subject.first, subject.last);
    const auto collect = [&](const std::vector<PreparedPolygon>& pieces, const std::vector<std::uint64_t>& ids) {
        std::vector<Hit> hits;
        for (std::size_t i = 0; i < pieces.size(); ++i) {
            const auto& p = pieces[i];
            if (separated(box, p.box)) continue;
            for (std::size_t j = 0; j < p.vertices.size(); ++j) {
                if (const auto span = filteredSpan(subject, p.edge(j))) {
                    const auto interval = span->parameters();
                    endpoints.insert(interval.first);
                    endpoints.insert(interval.last);
                    hits.emplace_back(interval, ids[i]);
                }
            }
        }
        return hits;
    };
    const auto negative = collect(wet, wet_ids), positive = collect(dry, dry_ids);
    const auto incident = [](const std::vector<Hit>& hits, const Rational& t) {
        std::uint64_t id = 0;
        for (const auto& [span, region] : hits) {
            if (span.first < t && t < span.last) {
                if (id && id != region)
                    throw std::invalid_argument("ambiguous planar interface incidence");
                id = region;
            }
        }
        return id;
    };
    std::vector<IncidentSegment> pieces;
    for (auto it = endpoints.begin(), next = std::next(it); next != endpoints.end(); ++it, ++next) {
        const Rational middle = (*it + *next) / 2;
        const CutInterfaceVolumeIncidence sides{incident(negative, middle), incident(positive, middle)};
        if (!sides.negative)
            throw std::invalid_argument("exposed material segment lacks its source region");
        const auto end = interpolate(segment.a, segment.b, *next);
        if (!pieces.empty() && pieces.back().incidence.negative == sides.negative &&
            pieces.back().incidence.positive == sides.positive)
            pieces.back().geometry.b = end;
        else
            pieces.push_back({{interpolate(segment.a, segment.b, *it), end, segment.source_edge}, sides});
    }
    return pieces;
}

// Divide an accepted integration triangle where an exposed interface
// starts or ends partway along one of its edges. Otherwise advecting that
// edge would project a wall or a joined seam onto the free boundary.
struct BoundaryInterval {
    Vertex a, b;
    std::uint64_t id;
};

std::vector<BoundaryInterval> sourceEdges(const Triangle& triangle, const std::vector<Segment>& surface,
                                          const std::vector<Vertex>& neighbors)
{
    std::vector<BoundaryInterval> edges;
    for (std::size_t i = 0; i < 3; ++i) {
        const auto& a = triangle[i];
        const auto& b = triangle[(i + 1) % 3];
        std::vector<std::pair<Interval, std::uint64_t>> assigned;
        for (const auto& edge : surface) {
            if (auto interval = sharedInterval(a, b, edge.a, edge.b))
                assigned.emplace_back(*interval, edge.source_edge);
        }
        std::sort(assigned.begin(), assigned.end(),
                  [](const auto& l, const auto& r) { return l.first.first < r.first.first; });
        std::set<Rational> breaks;
        for (const auto& v : neighbors) {
            if (orient(a, b, v) != 0)
                continue;
            Rational t =
                a.x != b.x ? Rational((v.x - a.x) / (b.x - a.x)) : Rational((v.y - a.y) / (b.y - a.y));
            if (t > 0 && t < 1)
                breaks.insert(std::move(t));
        }
        const auto append = [&](Rational lo, const Rational& hi, std::uint64_t id) {
            for (auto it = breaks.upper_bound(lo); it != breaks.end() && *it < hi; ++it) {
                edges.push_back({interpolate(a, b, lo), interpolate(a, b, *it), id});
                lo = *it;
            }
            if (lo < hi)
                edges.push_back({interpolate(a, b, lo), interpolate(a, b, hi), id});
        };
        Rational end = 0;
        for (std::size_t j = 0; j < assigned.size(); ++j) {
            const auto id = assigned[j].second;
            auto interval = assigned[j].first;
            while (j + 1 < assigned.size() && assigned[j + 1].second == id &&
                   assigned[j + 1].first.first == interval.last)
                interval.last = assigned[++j].first.last;
            if (interval.first < end)
                throw std::invalid_argument("multiple source interfaces on one material edge");
            append(end, interval.first, 0);
            append(interval.first, interval.last, id);
            end = interval.last;
        }
        append(end, 1, 0);
    }
    return edges;
}

// Each interval follows its original, directed triangle edge. A fan to the
// strict interior preserves every interval and places its label on the boundary.
template<class Emit>
void emitSourceTriangles(const Triangle& triangle, const std::vector<BoundaryInterval>& edges, Emit&& append)
{
    if (edges.size() == 3) {
        append(triangle, {edges[0].id, edges[1].id, edges[2].id});
        return;
    }
    const Vertex center{(triangle[0].x + triangle[1].x + triangle[2].x) / 3,
                        (triangle[0].y + triangle[1].y + triangle[2].y) / 3};
    for (const auto& edge : edges)
        append({center, edge.a, edge.b}, {0, edge.id, 0});
}

struct Image {
    Triangle vertices; // counterclockwise in the receiving chart
    std::array<std::uint64_t, 3> edge_ids;
    bool has_area;
};

// A neighboring image can cover part of an edge while its interior is
// wholly in the next background cell. Only opposite material covers a seam.
std::vector<Interval> exposedIntervals(const PreparedEdge& edge, std::size_t source_neighbor,
                                       const std::vector<PreparedPolygon>& neighbors)
{
    std::vector<Interval> covered;
    const auto box = hull(edge.first, edge.last);
    for (std::size_t i = 0; i < neighbors.size(); ++i) {
        const auto& neighbor = neighbors[i];
        if (i == source_neighbor || separated(box, neighbor.box)) continue;
        for (std::size_t j = 0; j < 3; ++j) {
            if (const auto span = filteredSpan(edge, neighbor.edge(j)); span && span->opposed)
                covered.push_back(span->parameters());
        }
    }
    std::sort(covered.begin(), covered.end(), [](const auto& l, const auto& r) { return l.first < r.first; });
    std::vector<Interval> result;
    Rational end = 0;
    for (const auto& span : covered) {
        if (end < span.first)
            result.push_back({end, span.first});
        end = std::max(end, span.last);
    }
    if (end < 1)
        result.push_back({end, 1});
    return result;
}

std::vector<Segment> exposedSegments(const Parent& parent, const std::vector<Piece>& wet,
                                     const std::vector<PreparedPolygon>& polygons, const std::vector<Image>& neighbors,
                                     const std::vector<PreparedPolygon>& images)
{
    std::vector<Segment> segments;
    for (std::size_t k = 0; k < wet.size(); ++k) {
        const auto n = wet[k].neighbor;
        const auto& p = polygons[k];
        for (std::size_t i = 0; i < p.vertices.size(); ++i) {
            const auto edge = p.edge(i);
            std::optional<std::uint64_t> source_edge;
            bool exterior = false;
            for (std::size_t j = 0; j < 3; ++j) {
                if (filteredSpan(edge, images[n].edge(j)))
                    source_edge = neighbors[n].edge_ids[j];
                if (parent.exterior[j] && filteredSpan(edge, referenceEdge(j)))
                    exterior = true;
            }
            if (!source_edge)
                continue; // created by clipping, inside this source triangle
            for (const auto& span : exposedIntervals(edge, n, images)) {
                if (*source_edge) {
                    segments.push_back(
                        {interpolate(edge.a, edge.b, span.first), interpolate(edge.a, edge.b, span.last), *source_edge});
                } else if (!exterior) {
                    throw PlanarMaterialImageConflict("unpaired planar material edge has no interface identity");
                }
            }
        }
    }
    return segments;
}

// Publish an aligned segment only on the material owner. Both parents still
// evaluate the same zero set on their common face.
void appendNeighborTraces(std::vector<Segment>& traces, const std::vector<Image>& neighbors,
                          const std::vector<PreparedPolygon>& images)
{
    for (std::size_t n = 0; n < neighbors.size(); ++n) {
        const auto& image = neighbors[n];
        if (image.has_area)
            continue;
        for (std::size_t i = 0; i < 3; ++i) {
            if (!image.edge_ids[i])
                continue;
            const auto& a = image.vertices[i];
            const auto& b = image.vertices[(i + 1) % 3];
            for (std::size_t j = 0; j < 3; ++j) {
                const auto edge = filteredSpan(images[n].edge(i), referenceEdge(j));
                if (!edge)
                    continue;
                const auto interval = edge->parameters();
                const auto l = interpolate(a, b, interval.first), r = interpolate(a, b, interval.last);
                const PreparedEdge clipped{l, r, pointBounds(l), pointBounds(r)};
                for (const auto& span : exposedIntervals(clipped, n, images)) {
                    traces.push_back(
                        {interpolate(l, r, span.first), interpolate(l, r, span.last), image.edge_ids[i]});
                }
            }
        }
    }
}

// Geometry indexed by the producer's immutable fan order. Physical vertices
// arrive in the source record even when the receiving rank has zero halo.
struct TrajectoryPiece {
    std::size_t overlap_index, polygon_index;
    WideTriangle old_position, new_position, scaled_velocity;
    WideGradient scaled_velocity_gradient;
    Real timed_interval{};
    Real elevation, reference_area;
    long double old_area, new_area;
};

// Exact inverse of an incoming source simplex in the stage parent's
// coordinate system. Only its receiving owner emits endpoint sources.
struct StagePullback {
    PlanarMaterialSourceId source;
    Triangle image_in_parent, old_physical;
    std::optional<QuadraticMotion> motion;
    int publisher;
    std::array<std::uint64_t,3> interface_edges;
};

constexpr unsigned all_chart_vertices = 7u;

struct ChartVertices {
    std::array<GlobalIndex, 3> ids;
    unsigned global_mask{};
    bool operator==(const ChartVertices&) const = default;
};

struct ParentChart {
    GlobalIndex global;
    int owner;
    ChartVertices vertices;
    PlanarTriangleCoordinates coordinates;
    bool operator==(const ParentChart&) const = default;

    std::uint64_t digest() const
    {
        WordDigest content(kBytesStandardAvalanche);
        content.append(static_cast<std::uint64_t>(global));
        content.append(static_cast<std::uint64_t>(owner));
        if (vertices.global_mask != all_chart_vertices)
            content.append(vertices.global_mask);
        for (std::size_t j = 0; j < 3; ++j) {
            content.append(static_cast<std::uint64_t>(vertices.ids[j]));
            for (const auto x : coordinates[j])
                content.append(std::bit_cast<std::uint64_t>(x == 0 ? Real{0} : x));
        }
        return content.value();
    }
};

ChartVertices chartVertices(const assembly::IMeshAccess& mesh, const std::array<GlobalIndex, 3>& nodes)
{
    ChartVertices vertices{nodes};
#if SVMP_FE_WITH_MESH
    if (const auto* native = dynamic_cast<const assembly::MeshAccess*>(&mesh)) {
        for (std::size_t i = 0; i < nodes.size(); ++i)
            if (const auto id = native->assignedVertexGlobalId(nodes[i])) {
                vertices.ids[i] = *id;
                vertices.global_mask |= 1u << i;
            }
    }
#else
    (void)mesh;
#endif
    return vertices;
}

ParentChart currentChart(const assembly::IMeshAccess& mesh, MeshIndex cell, unsigned frozen_mask,
                         ChartVertices& current_vertices)
{
    std::vector<GlobalIndex> nodes;
    std::vector<Point> coordinates;
    mesh.getCellNodes(cell, nodes);
    mesh.getCellCoordinates(cell, coordinates);
    if (mesh.getCellType(cell) != ElementType::Triangle3 || nodes.size() != 3 || coordinates.size() != 3)
        throw std::invalid_argument("invalid planar receiving parent chart");
    current_vertices = chartVertices(mesh, {nodes[0], nodes[1], nodes[2]});
    auto vertices = current_vertices;
    // A later layout may have acquired explicit vertex IDs. Verify the producer
    // in the numbering actually available when each corner was frozen.
    for (std::size_t i = 0; i < nodes.size(); ++i)
        if (!(frozen_mask & (1u << i)))
            vertices.ids[i] = nodes[i];
    vertices.global_mask &= frozen_mask;
    return {mesh.getCellGlobalId(cell), mesh.getCellOwnerRank(cell), vertices,
            {coordinates[0], coordinates[1], coordinates[2]}};
}

// Indices into the exact owned wet polygon already retained for region operations.
struct OriginalVertex {
    detail::PlanarMaterialSourceId source;
    std::size_t vertex, polygon, corner;
    MeshIndex parent;
    GlobalIndex parent_global;
};

struct DistanceSegment {
    Point a;
    Real length, tx, ty;
    explicit DistanceSegment(const Segment& segment)
        : a(rounded(segment.a))
    {
        const auto b = rounded(segment.b);
        const Real dx = b[0] - a[0], dy = b[1] - a[1];
        length = std::hypot(dx, dy);
        tx = length == 0 ? 0 : dx / length;
        ty = length == 0 ? 0 : dy / length;
    }
};

struct RepresentedCell {
    bool owned{false};
    bool clockwise_parent{false};
    std::uint8_t exterior_facets{};
    ParentChart chart{};
    std::map<std::uint64_t, std::vector<TrajectoryPiece>> trajectories;
    // Ghost reference points are expressed in this rank's own corner order.
    // Conservative transfer uses only the receiving owner's registered fan.
    std::vector<PlanarMaterialOverlap> ghost_overlaps;
    std::vector<Polygon> material;
    std::vector<StagePullback> stage_pullbacks;
    std::vector<std::uint64_t> regions;
    std::vector<Segment> segments;
    std::map<std::uint64_t, Point> surface_normals;

    bool fully_wet{};
    std::vector<std::vector<DirectedHalfPlane>> wet_boundaries;
    std::vector<DistanceSegment> distance_segments;

    void prepareDistanceQueries(bool dry_complement_empty)
    {
        fully_wet = dry_complement_empty;
        if (!fully_wet) {
            wet_boundaries.reserve(material.size());
            for (const auto& polygon : material) {
                auto& boundary = wet_boundaries.emplace_back();
                boundary.reserve(polygon.size());
                HomogeneousPoint previous(polygon.back());
                for (const auto& v : polygon) {
                    HomogeneousPoint current(v);
                    boundary.emplace_back(previous, current);
                    previous = std::move(current);
                }
            }
        }
        distance_segments.reserve(segments.size());
        for (const auto& segment : segments)
            distance_segments.emplace_back(segment);
    }

    bool contains(const Vertex& x) const
    {
        if (material.empty()) return false;
        const HomogeneousPoint p(x);
        if (fully_wet)
            return p.x >= 0 && p.y >= 0 && p.x + p.y <= p.weight;
        return std::any_of(wet_boundaries.begin(), wet_boundaries.end(), [&](const auto& boundary) {
            return std::all_of(boundary.begin(), boundary.end(), [&](const auto& edge) { return edge.contains(p); });
        });
    }

    // Reference-chart signed distance to the represented segments. Region
    // membership is tested against the actual material, including any holes.
    std::pair<Real, Point> distanceAndNormal(const Point& x) const
    {
        const bool inside = contains(exact(x));
        Real distance = std::numeric_limits<Real>::infinity();
        Point normal{};
        for (const auto& [a, length, tx, ty] : distance_segments) {
            if (length == 0) continue;
            const Real rx = x[0] - a[0], ry = x[1] - a[1];
            const Real t = std::clamp(rx * tx + ry * ty, Real(0), length);
            const Real d = std::hypot(rx - t * tx, ry - t * ty);
            if (d < distance) {
                distance = d;
                if (d > 0 && (t == 0 || t == length)) {
                    const Real sign = inside ? -1 : 1;
                    normal = {sign * (rx - t * tx) / d, sign * (ry - t * ty) / d, 0};
                } else {
                    normal = {ty, -tx, 0};
                }
            }
        }
        if (segments.empty())
            distance = 1;
        return {inside ? -distance : distance, normal};
    }
};

using RepresentedDomain = std::map<MeshIndex, RepresentedCell>;

void appendTriangle(CutInterfaceVolumeRegion& region, const Triangle& vertices, Real area, Real jacobian,
                    const quadrature::QuadratureRule& rule)
{
    CutInterfaceReferenceSimplex simplex;
    simplex.vertex_count = 3;
    simplex.reference_jacobian = jacobian;
    // Each subcell is an exact piece of the region's side, so the sign of that
    // side classifies it. The snapshot certifies the phase of the region's rule
    // from these values and compares the evaluator with them.
    simplex.has_represented_signed_values = true;
    const Real side_sign = region.side == Side::Negative ? -1 : 1;
    for (std::size_t i = 0; i < 3; ++i) {
        simplex.vertices[i] = referencePoint(vertices[i]);
        simplex.parent_facet_masks[i] = parentFacetMask(vertices[i]);
        simplex.represented_signed_values[i] = side_sign;
    }
    region.reference_subcells.push_back(simplex);
    const auto& a = simplex.vertices[0];
    const auto& b = simplex.vertices[1];
    const auto& c = simplex.vertices[2];
    for (std::size_t q = 0; q < rule.num_points(); ++q) {
        const auto xi = rule.point(q);
        Point point{a[0] + xi[0] * (b[0] - a[0]) + xi[1] * (c[0] - a[0]),
                    a[1] + xi[0] * (b[1] - a[1]) + xi[1] * (c[1] - a[1]), 0};
        region.quadrature_points.push_back({.point = point,
                                            .normal = region.normal,
                                            .weight = jacobian * rule.weight(q),
                                            .parent_coordinate = point,
                                            .reference_measure_factor = area});
    }
}

// Order disconnected portions geometrically so their within-parent ordinals do
// not follow incoming simplex IDs, which include the accepted value revision.
// At the leftmost x, compare the lowest y and the lower boundary slope just
// to its right. Components with the same extreme point have disjoint wedges.
using RegionOrder = std::tuple<Rational, Rational, Rational>;
RegionOrder regionOrder(const std::vector<std::size_t>& group, const std::vector<Piece>& pieces,
                        const Triangle& physical)
{
    std::optional<RegionOrder> least;
    for (auto piece : group) {
        const auto& polygon = pieces[piece].polygon;
        for (std::size_t i = 0; i < polygon.size(); ++i) {
            auto a = affinePoint(physical, polygon[i]);
            auto b = affinePoint(physical, polygon[(i + 1) % polygon.size()]);
            if (a.x == b.x)
                continue;
            if (b.x < a.x)
                std::swap(a, b);
            RegionOrder candidate{a.x, a.y, (b.y - a.y) / (b.x - a.x)};
            if (!least || candidate < *least)
                least = std::move(candidate);
        }
    }
    return least.value();
}

// Clipping the same source against cyclically permuted target corners can
// produce a different start vertex. Anchor the overlap fan in physical space
// so all row owners use the same internal diagonals for nonlinear integration.
std::size_t materialFanOrigin(const Polygon& polygon, const Triangle& parent)
{
    std::size_t origin = 0;
    auto first = affinePoint(parent, polygon.front());
    for (std::size_t j = 1; j < polygon.size(); ++j) {
        auto candidate = affinePoint(parent, polygon[j]);
        if (std::tie(candidate.x, candidate.y) < std::tie(first.x, first.y)) {
            first = std::move(candidate);
            origin = j;
        }
    }
    return origin;
}

void appendRegions(PlanarMaterialCut& result, const Parent& parent, const std::vector<Piece>& pieces,
                   const std::vector<PreparedPolygon>& polygons, Side side, std::uint64_t topology,
                   const quadrature::QuadratureRule& rule,
                   std::vector<std::uint64_t>& region_ids, RepresentedCell& field,
                   std::vector<OriginalVertex>& original_vertices)
{
    const auto& req = result.domain.request();
    LocalIndex number = 0;
    region_ids.resize(pieces.size());
    auto groups = components(polygons);
    if (side == Side::Negative && groups.size() > 1) {
        std::map<RegionOrder, std::vector<std::size_t>> sorted;
        for (auto& group : groups) {
            auto key = regionOrder(group, pieces, parent.physical);
            if (!sorted.emplace(std::move(key), std::move(group)).second)
                throw std::logic_error("ambiguous planar material region boundary");
        }
        groups.clear();
        for (auto& entry : sorted)
            groups.push_back(std::move(entry.second));
    }
    for (const auto& group : groups) {
        CutInterfaceVolumeRegion region;
        region.side = side;
        region.interface_marker = req.interface_marker;
        region.parent_cell = parent.local;
        region.parent_cell_global_id = parent.global;
        region.owner_rank = parent.owner;
        region.local_region_index = number++;
        region.parent_corner_topology_key = topology;
        region.parent_measure = .5;
        region.topology_id = (side == Side::Negative ? "material-negative-" : "material-positive-") +
                             std::to_string(parent.global) + "-" + std::to_string(region.local_region_index);
        region.stable_id = cutVolumeStableId(req.interface_marker, parent.global, region.local_region_index,
                                             side, req.source.value_revision);
        Rational area2 = 0, moment_x = 0, moment_y = 0;
        for (const auto index : group)
            area2 += doubleArea(pieces[index].polygon);
        region.full_cell_equivalent = area2 == 1;
        if (region.full_cell_equivalent) {
            const auto full_rule = quadrature::QuadratureFactory::create_pinned(
                ElementType::Triangle3, std::max(1, req.resolvedVolumeQuadratureOrder()));
            appendTriangle(region, reference, .5, 1., *full_rule);
        }
        region.achieved_quadrature_order = region.full_cell_equivalent
                                               ? req.resolvedVolumeQuadratureOrder()
                                               : req.resolvedClippedVolumeQuadratureOrder();
        for (const auto index : group) {
            region_ids[index] = region.stable_id;
            const auto& piece = pieces[index];
            const auto& p = piece.polygon;
            if (parent.owned && piece.source) {
                for (std::size_t v = 0; v < 3; ++v) {
                    const auto hit = std::find(p.begin(), p.end(), piece.image_in_parent[v]);
                    if (hit != p.end())
                        original_vertices.push_back({detail::sourceId(piece.source->data), v, index,
                                                     static_cast<std::size_t>(hit - p.begin()),
                                                     parent.local, parent.global});
                }
            }
            const auto origin = piece.source ? materialFanOrigin(p, parent.physical) : 0;
            for (std::size_t i = 1; i + 1 < p.size(); ++i) {
                Triangle vertices{p[origin], p[(origin + i) % p.size()], p[(origin + i + 1) % p.size()]};
                const Rational det = orient(vertices[0], vertices[1], vertices[2]);
                if (det == 0)
                    continue; // a redundant collinear polygon vertex
                const Real area = Real(det / 2);
                if (!(area > 0))
                    throw std::invalid_argument("unrepresentable planar material subcell area");
                moment_x += det * (vertices[0].x + vertices[1].x + vertices[2].x);
                moment_y += det * (vertices[0].y + vertices[1].y + vertices[2].y);
                if (!region.full_cell_equivalent)
                    appendTriangle(region, vertices, area, Real(det), rule);
                if (!piece.source)
                    continue;
                const auto& source = *piece.source;
                PlanarMaterialOverlap overlap;
                overlap.source_parent_global_id = source.data.source_parent_global_id;
                overlap.source_region = source.data.source_region;
                overlap.source_simplex = source.data.source_simplex;
                overlap.target_parent = parent.local;
                overlap.target_region = region.stable_id;
                overlap.jacobian = source.jacobian;
                const Rational new_area =
                    det * abs(orient(parent.physical[0], parent.physical[1], parent.physical[2])) / 2;
                const Rational old_area = new_area * source.inverse_jacobian;
                overlap.source_measure = Real(old_area);
                auto& partition = parent.owned ? result.overlaps : field.ghost_overlaps;
                auto& motion = field.trajectories[region.stable_id].emplace_back();
                motion.overlap_index = partition.size();
                motion.polygon_index = index;
                motion.reference_area = area;
                motion.old_area = trajectoryValue(old_area);
                motion.new_area = trajectoryValue(new_area);
                motion.scaled_velocity_gradient = source.scaled_velocity_gradient;
                motion.timed_interval = source.motion ? source.motion->elapsed : 0;
                motion.elevation = parent.elevation;
                for (std::size_t j = 0; j < 3; ++j) {
                    const auto local = inversePoint(piece.image_in_parent, vertices[j]);
                    overlap.target_coordinates[j] = referencePoint(vertices[j]);
                    overlap.source_coordinates[j] = rounded(affinePoint(source.coordinates, local));
                    const auto old_x = affinePoint(source.departure, local);
                    const auto new_x = affinePoint(parent.physical, vertices[j]);
                    motion.old_position[j] = wide(old_x);
                    motion.new_position[j] = wide(new_x);
                    Vertex rate{new_x.x - old_x.x, new_x.y - old_x.y};
                    if (source.motion) {
                        const auto k = affinePoint(source.motion->k, local);
                        rate.x += k.x;
                        rate.y += k.y;
                    }
                    motion.scaled_velocity[j] = wide(rate);
                }
                partition.push_back(overlap);
            }
        }
        region.measure = Real(area2 / 2);
        region.volume_fraction = Real(area2);
        region.centroid = {Real(moment_x / (3 * area2)), Real(moment_y / (3 * area2)), 0};
        result.domain.addVolumeRegion(std::move(region));
    }
}

// Only the prefix of an owned parent's exact segments is published. The
// suffix consists of neighboring traces used for local phase evaluation.
// Keep just the additional incidence breakpoints that divide a published edge.
// A part whose end points round to one point has no fragment; untraced keeps
// its negative region under the number it would have had.
struct OwnedSurfaceParent {
    MeshIndex cell;
    std::size_t segments;
    std::map<std::size_t, std::vector<Vertex>> breaks;
    std::map<LocalIndex, std::uint64_t> untraced;
};

void appendCell(PlanarMaterialCut& result, RepresentedCell& field, const Parent& parent,
                const std::vector<Source>& sources, const std::set<std::size_t>& candidates,
                const quadrature::QuadratureRule& rule, std::vector<OriginalVertex>& original_vertices,
                std::vector<OwnedSurfaceParent>& owned_surface)
{
    const auto& req = result.domain.request();
    field.owned = parent.owned;
    field.clockwise_parent = orient(parent.physical[0], parent.physical[1], parent.physical[2]) < 0;
    std::vector<Piece> wet;
    std::vector<Image> neighbors;
    std::vector<Piece> dry{{Polygon(reference.begin(), reference.end())}};
    Rational wet_fraction = 0;
    for (const auto index : candidates) {
        const auto& source = sources[index];
        if (!parent.bounds.intersects(source.bounds))
            continue;
        if (source.data.arrival[0][2] != parent.elevation) {
            throw std::invalid_argument("material image and receiving parent are in different planes");
        }
        Triangle image;
        for (std::size_t j = 0; j < 3; ++j)
            image[j] = inversePoint(parent.physical, source.arrival[j]);
        auto ccw = image;
        auto edge_ids = source.data.interface_edges;
        if (orient(ccw[0], ccw[1], ccw[2]) < 0) {
            std::swap(ccw[1], ccw[2]);
            std::swap(edge_ids[0], edge_ids[2]);
        }
        auto inside = intersect(Polygon(ccw.begin(), ccw.end()), reference);
        neighbors.push_back({ccw, edge_ids, !inside.empty()});
        if (inside.empty())
            continue;
        subtractMaterial(dry, inside);
        wet_fraction += doubleArea(inside);
        wet.push_back({std::move(inside), &source, std::move(image), neighbors.size() - 1});
    }
    const auto polygons = preparePolygons(wet, &Piece::polygon);
    const auto complement = preparePolygons(dry, &Piece::polygon);
    const auto images = preparePolygons(neighbors, &Image::vertices);
    field.segments = exposedSegments(parent, wet, polygons, neighbors, images);
    const auto published = field.segments.size();
    if (parent.owned && published)
        owned_surface.push_back({parent.local, published, {}, {}});
    appendNeighborTraces(field.segments, neighbors, images);
    for (const auto& piece : wet) {
        field.material.push_back(piece.polygon);
        if (parent.owned)
            field.stage_pullbacks.push_back({detail::sourceId(piece.source->data),piece.image_in_parent, piece.source->departure, piece.source->motion,
                                            piece.source->publisher,piece.source->data.interface_edges});
    }
    field.prepareDistanceQueries(dry.empty());
    LevelSetCellCutInput corners;
    corners.parent_cell = parent.local;
    corners.element_type = ElementType::Triangle3;
    for (const auto& v : reference) {
        const auto x = rounded(v);
        corners.node_coordinates.push_back(x);
        corners.level_set_values.push_back(req.isovalue + field.distanceAndNormal(x).first);
    }
    const auto topology = levelSetParentCornerTopologyKey(req, corners);
    std::vector<std::uint64_t> dry_regions;
    appendRegions(result, parent, wet, polygons, Side::Negative, topology, rule, field.regions, field, original_vertices);
    appendRegions(result, parent, dry, complement, Side::Positive, topology, rule, dry_regions, field, original_vertices);
    std::vector<IncidentSegment> traces;
    for (std::size_t j = 0; j < published; ++j) {
        const auto parts = incidentSegments(field.segments[j], polygons, field.regions, complement, dry_regions);
        if (parent.owned && parts.size() > 1) {
            auto& breaks = owned_surface.back().breaks[j];
            for (std::size_t i = 1; i < parts.size(); ++i)
                breaks.push_back(parts[i].geometry.a);
        }
        traces.insert(traces.end(), parts.begin(), parts.end());
    }
    LocalIndex number = 0;
    for (const auto& trace : traces) {
        const auto& segment = trace.geometry;
        const auto index = number++;
        const auto a = referencePoint(segment.a), b = referencePoint(segment.b);
        const Real dx = b[0] - a[0], dy = b[1] - a[1];
        const Real measure = std::hypot(dx, dy);
        if (!std::isfinite(measure))
            throw std::invalid_argument("unrepresentable planar material segment");
        // An exact trace shorter than the rounding of its end points touches
        // the parent at one represented point: an edge touch, with no fragment,
        // as a cut collapsed below its measure has none.
        if (measure == 0) {
            if (parent.owned)
                owned_surface.back().untraced.emplace(index, trace.incidence.negative);
            continue;
        }
        CutInterfaceFragment fragment;
        fragment.volume_incidence = trace.incidence;
        fragment.parent_cell = parent.local;
        fragment.parent_cell_global_id = parent.global;
        fragment.owner_rank = parent.owner;
        fragment.local_fragment_index = index;
        fragment.parent_corner_topology_key = topology;
        fragment.branch_id = "material-edge-" + std::to_string(segment.source_edge);
        fragment.topology_id = fragment.branch_id + "-parent-" + std::to_string(parent.global) + "-part-" +
                               std::to_string(fragment.local_fragment_index);
        fragment.negative_volume_fraction = Real(wet_fraction);
        fragment.positive_volume_fraction = Real(1 - wet_fraction);
        fragment.min_level_set_value =
            *std::min_element(corners.level_set_values.begin(), corners.level_set_values.end()) -
            req.isovalue;
        fragment.max_level_set_value =
            *std::max_element(corners.level_set_values.begin(), corners.level_set_values.end()) -
            req.isovalue;
        fragment.degeneracy =
            wet_fraction == 1 ? CutInterfaceDegeneracy::EdgeTouch : CutInterfaceDegeneracy::None;
        fragment.measure = measure;
        fragment.normal = {dy / fragment.measure, -dx / fragment.measure, 0};
        fragment.stable_id = cutInterfaceStableId(req.interface_marker, parent.global,
                                                  fragment.local_fragment_index, req.source.value_revision);
        field.surface_normals.emplace(fragment.stable_id, fragment.normal);
        fragment.vertices = {{a, a, req.isovalue, 0, parentFacetMask(segment.a)},
                             {b, b, req.isovalue, 0, parentFacetMask(segment.b)}};
        const auto midpoint = rounded(interpolate(segment.a, segment.b, Rational(1) / 2));
        fragment.quadrature_points.push_back({.point = midpoint,
                                              .parent_coordinate = midpoint,
                                              .normal = fragment.normal,
                                              .weight = fragment.measure,
                                              .reference_measure_factor = fragment.measure,
                                              .gradient_norm = 1});
        result.interface_edges.push_back(segment.source_edge);
        result.domain.addFragment(std::move(fragment));
    }
}

} // namespace

struct PlanarMaterialCut::Storage {
    int receiving_rank{}, receiving_size{};
    std::uint64_t source_digest{};
    std::optional<std::uint64_t> distributed_mesh_digest;
    detail::PlanarMaterialCutBuilder::SourceSignatures owned_sources;
    std::vector<std::uint64_t> owned_trajectory_words;
    struct Arrival {
        Triangle vertices;
        Real elevation;
    };
    std::map<detail::PlanarMaterialSourceId, Arrival> caller_arrivals;
    LevelSetInterfaceDomain registered_domain;
    RepresentedDomain cells;
    std::vector<OwnedSurfaceParent> owned_surface;
    std::vector<OriginalVertex> original_vertices;
    std::map<MeshIndex, GlobalIndex> owned_vertex_parents;
    std::uint64_t visible_chart_digest{};
    std::size_t visible_wet_parents{};
    std::vector<PlanarMaterialOverlap> registered_overlaps;
    std::vector<std::uint64_t> registered_interface_edges;
};

std::vector<std::uint64_t> detail::PlanarMaterialCutBuilder::ownedContactTraces(
    const PlanarMaterialCut& cut, const PlanarMaterialContactEvidence& evidence,
    const assembly::IMeshAccess& mesh,
    const std::function<std::array<GlobalIndex,3>(GlobalIndex,std::uint64_t)>& rows)
{
    (void)validateLayoutCharts(cut,mesh);
    std::map<PlanarMaterialSourceId,std::vector<std::pair<std::size_t,unsigned>>> wanted;
    for (std::size_t j=0; j<evidence.spans.size(); ++j)
        for (unsigned side=0; side<2; ++side) wanted[evidence.spans[j].sources[side]].emplace_back(j,side);

    std::vector<std::uint64_t> words;
    const auto& geometry=*cut.geometry_;
    for (const auto& [local,cell] : geometry.cells) {
        if (!cell.owned) continue;
        const auto parent=exactTriangle(cell.chart.coordinates);
        for (const auto& [region,fans] : cell.trajectories) {
            std::optional<std::size_t> previous;
            for (const auto& fan : fans) {
                if (previous==fan.polygon_index) continue;
                previous=fan.polygon_index;
                const auto& o=geometry.registered_overlaps.at(fan.overlap_index);
                const auto it=wanted.find({o.source_parent_global_id,o.source_region,o.source_simplex});
                if (it==wanted.end()) continue;
                const auto& polygon=cell.material.at(fan.polygon_index);
                const auto& chart=cell.stage_pullbacks.at(fan.polygon_index);
                for (const auto& [j,side] : it->second) {
                    const auto& w=evidence.spans[j];
                    if (w.elevation!=cell.chart.coordinates[0][2]) continue;
                    const Vertex a{w.location[0][0],w.location[0][1]}, b{w.location[1][0],w.location[1][1]};
                    // Restrict the witness first to its original tagged simplex
                    // edge, then to the boundary of its positive-area clipped polygon.
                    for (unsigned k=0; k<3; ++k) {
                        if (chart.interface_edges[k]!=w.edges[side]) continue;
                        const auto c=affinePoint(parent,chart.image_in_parent[k]);
                        const auto d=affinePoint(parent,chart.image_in_parent[(k+1)%3]);
                        const auto original=sharedEdgeSpan(a,b,c,d);
                        if (!original) continue;
                        // Pull both reported span endpoints through this immutable
                        // receiving simplex to the accepted material time. Equality
                        // at two points certifies the affine pairing along the span.
                        bool matches = true;
                        for (unsigned j = 0; j < 2; ++j) {
                            const auto& x = j ? b : a;
                            const auto xi = inversePoint(chart.image_in_parent,inversePoint(parent,x));
                            const auto old = affinePoint(chart.old_physical,xi);
                            const auto curvature = chart.motion ? affinePoint(chart.motion->k,xi) : Vertex{};
                            const auto& s = w.step_origin;
                            const auto& material = w.departure[side][j];
                            matches &= old.x+s*(x.x-old.x+(s-1)*curvature.x) == material[0] &&
                                       old.y+s*(x.y-old.y+(s-1)*curvature.y) == material[1];
                        }
                        if (!matches) continue;
                        const auto tip=affinePoint(parent,chart.image_in_parent[(k+2)%3]);
                        const bool left=orient(a,b,tip)>0;
                        const auto& material=w.departure[side];
                        if ((material[0]<material[1] ? left : !left)!=w.wet_left[side]) continue;
                        for (std::size_t n=0; n<polygon.size(); ++n) {
                            const auto& u=polygon[n];
                            const auto& v=polygon[(n+1)%polygon.size()];
                            const auto x=affinePoint(parent,u), y=affinePoint(parent,v);
                            const auto clipped=sharedEdgeSpan(a,b,x,y);
                            if (!clipped) continue;
                            const Rational lo=std::max(original->first,clipped->first);
                            const Rational hi=std::min(original->last,clipped->last);
                            if (lo>=hi) continue;
                            const unsigned mask=parentFacetMask(u)&parentFacetMask(v);
                            std::array<std::uint64_t,3> support{0,std::uint64_t(cell.chart.global),region};
                            if (mask) {
                                // Distinct parents must actually share the two
                                // regional basis rows on this background facet.
                                const unsigned facet=std::countr_zero(mask);
                                const auto row=rows(cell.chart.global,region);
                                const auto ids=std::minmax(row[facet],row[(facet+1)%3]);
                                support={1,std::uint64_t(ids.first),std::uint64_t(ids.second)};
                            }
                            words.insert(words.end(),{j,side,left});
                            words.insert(words.end(),support.begin(),support.end());
                            appendPlanarRational(words,lo);
                            appendPlanarRational(words,hi);
                        }
                    }
                }
            }
        }
    }
    return words;
}

std::string PlanarMaterialSourceId::description() const
{
    return "source parent " + std::to_string(parent) + ", region " + std::to_string(region) +
           ", simplex " + std::to_string(simplex);
}

std::string PlanarMaterialContact::description() const
{
    std::ostringstream message;
    message << std::setprecision(std::numeric_limits<Real>::max_digits10)
            << (positive_span && time[0] == time[1] && step_elapsed[0] == step_elapsed[1]
                    ? "shared material contact"
                    : "unresolved material contact")
            << " between " << sources[0].description() << " and " << sources[1].description() << " at time ["
            << time[0] << ", " << time[1] << "], step duration [" << step_elapsed[0] << ", " << step_elapsed[1]
            << "] in swept box [" << bounds[0] << ", " << bounds[1] << ", " << bounds[2] << ", " << bounds[3]
            << "]";
    return message.str();
}

std::shared_ptr<const void> detail::PlanarMaterialCutBuilder::producer(const PlanarMaterialCut& cut)
{
    return cut.geometry_;
}

const detail::PlanarMaterialCutBuilder::SourceSignatures&
detail::PlanarMaterialCutBuilder::ownedSources(const PlanarMaterialCut& cut)
{
    return cut.geometry_->owned_sources;
}

std::span<const std::uint64_t> detail::PlanarMaterialCutBuilder::ownedTrajectoryWords(
    const PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh, const ExteriorEdges* exterior)
{
    if (!cut.matchesTrajectoryDomain(cut.domain) ||
        &cut.domain.fragments() != &cut.geometry_->registered_domain.fragments())
        throw std::invalid_argument("a material checkpoint requires the frozen trajectory domain");
    cut.validateRegisteredOverlaps();
    const auto& cells = cut.geometry_->cells;
    if (static_cast<std::size_t>(mesh.numCells()) != cells.size())
        throw std::invalid_argument("material checkpoint receiving parent count changed");
    std::set<GlobalIndex> owned_parents;
    mesh.forEachCell([&](GlobalIndex cell) {
        const auto local = static_cast<MeshIndex>(cell);
        const auto it = cells.find(local);
        if (it == cells.end())
            throw std::invalid_argument("material checkpoint receiving parent changed");
        const auto& frozen = it->second;
        ChartVertices current;
        const auto chart = currentChart(mesh, local, frozen.chart.vertices.global_mask, current);
        if (chart != frozen.chart || mesh.isOwnedCell(cell) != frozen.owned)
            throw std::invalid_argument("material checkpoint receiving chart changed on parent " +
                                        std::to_string(chart.global));
        if (!frozen.owned) return;
        owned_parents.insert(chart.global);
        if (exterior) {
            std::uint8_t touched = 0;
            for (const auto& piece : frozen.material)
                for (const auto& vertex : piece) touched |= parentFacetMask(vertex);
            for (std::size_t i = 0; i < 3; ++i) {
                if (!(touched & (1u << i))) continue;
                const auto edge = std::minmax(current.ids[i], current.ids[(i + 1) % 3]);
                if (exterior->contains(edge) != bool(frozen.exterior_facets & (1u << i)))
                    throw std::invalid_argument("material checkpoint changes wet wall incidence on parent " +
                                                std::to_string(chart.global));
            }
        }
    });
    for (const auto& [source, signature] : cut.geometry_->owned_sources)
        if (!owned_parents.contains(source.parent))
            throw std::invalid_argument("material checkpoint source has no owned parent: " + source.description());
    return cut.geometry_->owned_trajectory_words;
}

void detail::PlanarMaterialCutBuilder::appendCallerRoutedArrival(const PlanarMaterialCut& cut,
    const PlanarMaterialSourceId& id, std::vector<std::uint64_t>& words)
{
    const auto& image = cut.geometry_->caller_arrivals.at(id);
    words.insert(words.end(), {static_cast<std::uint64_t>(id.parent), id.region, static_cast<std::uint64_t>(id.simplex),
                               std::bit_cast<std::uint64_t>(image.elevation)});
    const auto length = words.size();
    words.push_back(0);
    for (const auto& p : image.vertices) {
        appendPlanarRational(words, p.x);
        appendPlanarRational(words, p.y);
    }
    words[length] = words.size() - length - 1;
}

void detail::PlanarMaterialCutBuilder::validateCallerRoutedVisibility(const PlanarMaterialCut& cut,
                                                                      std::span<const std::uint64_t> words)
{
    struct MissingImage {
        PlanarMaterialSourceId id;
        Real elevation;
        Bounds bounds;
        Polygon vertices;
    };
    std::vector<MissingImage> missing;
    while (!words.empty()) {
        if (words.size() < 5 || words[4] > words.size() - 5)
            throw std::invalid_argument("truncated caller-routed material image");
        const PlanarMaterialSourceId id{static_cast<GlobalIndex>(words[0]), words[1], static_cast<LocalIndex>(words[2])};
        const auto elevation = std::bit_cast<Real>(words[3]);
        auto coordinates = words.subspan(5, static_cast<std::size_t>(words[4]));
        words = words.subspan(5 + coordinates.size());
        if (cut.geometry_->owned_sources.contains(id)) continue;
        Polygon image(3);
        for (auto& p : image) {
            p.x = readPlanarRational(coordinates);
            p.y = readPlanarRational(coordinates);
        }
        if (!coordinates.empty()) throw std::invalid_argument("trailing caller-routed material coordinates");
        // Parent extrema are mesh doubles. An inclusive box test preserves
        // candidates even when an exact image extremum rounds to a parent edge.
        const Bounds bounds(PlanarTriangleCoordinates{rounded(image[0]), rounded(image[1]), rounded(image[2])});
        missing.push_back({id, elevation, bounds, std::move(image)});
    }
    if (missing.empty()) return;

    struct Receiver {
        Real elevation;
        Bounds bounds;
        Polygon vertices;
    };
    std::vector<Receiver> parents;
    for (const auto& [id, cell] : cut.geometry_->cells) {
        const auto& x = cell.chart.coordinates;
        auto triangle = exactTriangle(x);
        if (cell.clockwise_parent) std::swap(triangle[1], triangle[2]);
        parents.push_back({x[0][2], Bounds(x), Polygon(triangle.begin(), triangle.end())});
    }
    std::sort(parents.begin(), parents.end(), [](const auto& a, const auto& b) { return a.bounds.xmin < b.bounds.xmin; });
    visitMaterialCandidates(missing, parents, [&](const Receiver& parent, const auto& candidates) {
        for (const auto i : candidates) {
            const auto& image = missing[i];
            if (image.elevation != parent.elevation || !image.bounds.intersects(parent.bounds)) continue;
            // A positive-area piece contributes volume. A shared edge of positive
            // length can publish an aligned trace or cover a neighboring material seam.
            if (!intersect(image.vertices, parent.vertices).empty() || connected(image.vertices, parent.vertices))
                throw std::invalid_argument("caller omitted material reaching a visible parent from " + image.id.description());
        }
    });
}

namespace {
using ChartWord = std::uint64_t;
using ChartPoint = std::array<ChartWord, 3>;
constexpr ChartWord unassigned_chart_id = std::numeric_limits<ChartWord>::max();
constexpr ChartWord vertex_record_size = 5, parent_record_size = 16;

struct RegisteredCorner {
    ChartPoint point;
    ChartWord vertex;
    auto operator<=>(const RegisteredCorner&) const = default;
};

void registerCallerVertex(std::map<ChartWord, ChartPoint>& vertices, ChartWord id, const ChartPoint& point)
{
    if (vertices.emplace(id, point).first->second != point)
        throw std::invalid_argument("conflicting caller-routed coordinates for planar vertex " + std::to_string(id));
}
} // namespace

std::vector<std::uint64_t> detail::PlanarMaterialCutBuilder::callerRoutedChartWords(
    const PlanarMaterialCut& cut, std::span<int> counts)
{
    const auto& geometry = *cut.geometry_;
    std::vector<std::vector<ChartWord>> destinations(counts.size());
    std::map<ChartWord, ChartPoint> vertices;
    for (const auto& [local, cell] : geometry.cells) {
        const auto& chart = cell.chart;
        if (chart.global < 0 || chart.owner < -1 || chart.owner >= geometry.receiving_size ||
            (chart.owner >= 0 && cell.owned != (chart.owner == geometry.receiving_rank)))
            throw std::invalid_argument("invalid caller-routed planar parent owner");
        std::array<RegisteredCorner, 3> corners;
        for (std::size_t j = 0; j < corners.size(); ++j) {
            auto& corner = corners[j];
            for (std::size_t k = 0; k < corner.point.size(); ++k) {
                const auto x = chart.coordinates[j][k];
                corner.point[k] = std::bit_cast<ChartWord>(x == 0 ? Real{0} : x);
            }
            corner.vertex = unassigned_chart_id;
            if (chart.vertices.global_mask & (1u << j)) {
                corner.vertex = static_cast<ChartWord>(chart.vertices.ids[j]);
                registerCallerVertex(vertices, corner.vertex, corner.point);
            }
        }
        // A halo may use a different corner orientation or only know some
        // vertex IDs. Physical points are distinct within a valid triangle.
        std::sort(corners.begin(), corners.end());
        const auto parent = static_cast<ChartWord>(chart.global);
        auto& packet = destinations[parent % destinations.size()];
        // A generic ghost adapter may leave its owner rank unspecified.
        const auto owner = cell.owned ? geometry.receiving_rank : chart.owner;
        packet.insert(packet.end(), {parent_record_size, parent, static_cast<ChartWord>(owner), cell.owned});
        for (const auto& corner : corners) {
            packet.insert(packet.end(), corner.point.begin(), corner.point.end());
            packet.push_back(corner.vertex);
        }
    }
    for (const auto& [id, point] : vertices) {
        auto& packet = destinations[id % destinations.size()];
        packet.insert(packet.end(), {vertex_record_size, id, point[0], point[1], point[2]});
    }
    std::size_t total = 0;
    for (std::size_t rank = 0; rank < destinations.size(); ++rank) {
        const auto size = destinations[rank].size();
        if (size > static_cast<std::size_t>(std::numeric_limits<int>::max()) - total)
            throw std::length_error("caller-routed planar chart exchange exceeds MPI count range");
        counts[rank] = static_cast<int>(size);
        total += size;
    }
    std::vector<ChartWord> words;
    words.reserve(total);
    for (const auto& packet : destinations) words.insert(words.end(), packet.begin(), packet.end());
    return words;
}

void detail::PlanarMaterialCutBuilder::validateCallerRoutedChartWords(std::span<const std::uint64_t> words)
{
    struct Parent {
        ChartWord owner;
        bool has_owner;
        std::array<RegisteredCorner, 3> corners;
    };
    std::map<ChartWord, Parent> parents;
    std::map<ChartWord, ChartPoint> vertices;
    while (!words.empty()) {
        const auto size = words.front();
        if ((size != vertex_record_size && size != parent_record_size) || size > words.size())
            throw std::logic_error("invalid caller-routed planar chart record");
        const auto record = words.first(size);
        words = words.subspan(size);
        const auto id = record[1];
        if (size == vertex_record_size) {
            registerCallerVertex(vertices, id, {record[2], record[3], record[4]});
            continue;
        }
        Parent observed{record[2], record[3] != 0, {}};
        auto data = record.subspan(4);
        for (auto& corner : observed.corners) {
            corner = {{data[0], data[1], data[2]}, data[3]};
            data = data.subspan(4);
        }
        auto [it, inserted] = parents.try_emplace(id, observed);
        if (inserted) continue;
        auto& parent = it->second;
        if ((parent.owner != unassigned_chart_id && observed.owner != unassigned_chart_id && parent.owner != observed.owner) ||
            (parent.has_owner && observed.has_owner))
            throw std::invalid_argument("conflicting owners of caller-routed planar parent " + std::to_string(id));
        if (parent.owner == unassigned_chart_id) parent.owner = observed.owner;
        parent.has_owner |= observed.has_owner;
        for (std::size_t j = 0; j < parent.corners.size(); ++j) {
            auto& old = parent.corners[j];
            const auto& seen = observed.corners[j];
            if (old.point != seen.point ||
                (old.vertex != unassigned_chart_id && seen.vertex != unassigned_chart_id && old.vertex != seen.vertex))
                throw std::invalid_argument("conflicting caller-routed chart for planar parent " + std::to_string(id));
            if (old.vertex == unassigned_chart_id) old.vertex = seen.vertex;
        }
    }
    for (const auto& [id, parent] : parents)
        if (!parent.has_owner)
            throw std::invalid_argument("caller-routed planar parent " + std::to_string(id) + " has no owning chart");
}

std::uint64_t detail::PlanarMaterialCutBuilder::receivingParentDigest(const assembly::IMeshAccess& mesh,
                                                                     GlobalIndex cell)
{
    ChartVertices vertices;
    return currentChart(mesh, static_cast<MeshIndex>(cell), all_chart_vertices, vertices).digest();
}

bool detail::PlanarMaterialCutBuilder::matchesProducerPartition(const PlanarMaterialCut& cut, int rank, int size)
{
    return cut.geometry_ && cut.geometry_->receiving_rank == rank && cut.geometry_->receiving_size == size;
}

std::optional<std::uint64_t> detail::PlanarMaterialCutBuilder::distributedMeshDigest(const PlanarMaterialCut& cut)
{
    return cut.geometry_->distributed_mesh_digest;
}

std::uint64_t detail::PlanarMaterialCutBuilder::validateLayoutCharts(const PlanarMaterialCut& cut,
                                                                     const assembly::IMeshAccess& mesh)
{
    if (!cut.matchesTrajectoryDomain(cut.domain))
        throw std::invalid_argument("planar P1 layout requires the frozen receiving domain");
    const auto& geometry = *cut.geometry_;
    std::uint64_t visible = 0, owned = 0;
    std::size_t count = 0;
    mesh.forEachCell([&](GlobalIndex cell) {
        const auto local = static_cast<MeshIndex>(cell);
        const auto it = geometry.cells.find(local);
        if (it == geometry.cells.end() || it->second.regions.empty())
            return;
        ChartVertices current;
        const auto& registered = it->second.chart;
        auto chart = currentChart(mesh, local, registered.vertices.global_mask, current);
        if (chart != registered)
            throw std::invalid_argument("stale receiving material chart on parent " + std::to_string(chart.global));
        const auto signature = chart.digest();
        visible += signature;
        if (it->second.owned) {
            if (current.global_mask == chart.vertices.global_mask) {
                owned += signature;
            } else {
                // The P1 owner record binds the global IDs used by the current
                // layout even if only local numbering existed during clipping.
                chart.vertices = current;
                owned += chart.digest();
            }
        }
        ++count;
    });
    if (count != geometry.visible_wet_parents || visible != geometry.visible_chart_digest)
        throw std::invalid_argument("planar P1 layout mesh differs from the frozen receiving charts");
    return owned;
}

detail::ExactPlanarPoint detail::readBoundaryPoint(std::span<const std::uint64_t>& words)
{
    ExactPlanarPoint p;
    for (auto& coordinate : p) {
        const auto n = readInteger(words), d = readInteger(words);
        if (d <= 0)
            throw std::invalid_argument("invalid carried boundary coordinate denominator");
        coordinate = Rational(n, d);
    }
    return p;
}

std::uint8_t detail::PlanarMaterialCutBuilder::exteriorFacetMask(const PlanarMaterialCut& cut, MeshIndex parent)
{
    if (!cut.geometry_)
        throw std::invalid_argument("carried boundary requires a registered receiving mesh");
    return cut.geometry_->cells.at(parent).exterior_facets;
}

std::vector<std::uint64_t> detail::PlanarMaterialCutBuilder::ownedBoundaryEndpointWords(
    const PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh,
    const std::function<std::uint64_t(MeshIndex, std::uint8_t)>& endpoint_tag)
{
    (void)validateLayoutCharts(cut, mesh);
    if (&cut.domain.fragments() != &cut.geometry_->registered_domain.fragments())
        throw std::invalid_argument("carried signed distance requires the registered exposed fragments");
    std::vector<std::uint64_t> words;
    std::vector<Point> coordinates;
    for (const auto& surface : cut.geometry_->owned_surface) {
        const auto& segments = cut.geometry_->cells.at(surface.cell).segments;
        mesh.getCellCoordinates(surface.cell, coordinates);
        const auto physical = exactTriangle({coordinates[0], coordinates[1], coordinates[2]});
        const auto append = [&](const Vertex& xi) {
            words.push_back(endpoint_tag(surface.cell, parentFacetMask(xi)));
            const auto x = affinePoint(physical, xi);
            for (const auto* value : {&x.x, &x.y}) {
                packInteger(words, numerator(*value));
                packInteger(words, denominator(*value));
            }
        };
        for (std::size_t i = 0; i < surface.segments; ++i) {
            append(segments[i].a);
            if (const auto split = surface.breaks.find(i); split != surface.breaks.end()) {
                for (const auto& xi : split->second) {
                    append(xi);
                    append(xi);
                }
            }
            append(segments[i].b);
        }
    }
    return words;
}

void detail::PlanarMaterialCutBuilder::validateVertexCharts(const PlanarMaterialCut& cut,
                                                            const assembly::IMeshAccess& mesh,
                                                            const RegionalIndices& layout_vertices)
{
    const auto& parents = cut.geometry_->owned_vertex_parents;
    const auto check = [&](MeshIndex local) {
        const auto& expected = cut.geometry_->cells.at(local).chart;
        ChartVertices current;
        if (!mesh.isOwnedCell(local) || currentChart(mesh, local, expected.vertices.global_mask, current) != expected)
            throw std::invalid_argument("stale receiving material chart on parent " + std::to_string(expected.global));
        if (expected.vertices.global_mask != all_chart_vertices) {
            const auto region = cut.geometry_->cells.at(local).regions.front();
            if ((mesh.parallelSize() > 1 && current.global_mask != all_chart_vertices) ||
                current.ids != layout_vertices(expected.global, region))
                throw std::invalid_argument("stale regional P1 vertex identities on parent " +
                                            std::to_string(expected.global));
        }
    };
    if (mesh.cellIdsAreDense()) {
        for (const auto& [local, global] : parents) {
            if (local < 0 || local >= mesh.numCells())
                throw std::invalid_argument("missing receiving material parent " + std::to_string(global));
            check(local);
        }
    } else if (!parents.empty()) {
        std::set<MeshIndex> found;
        mesh.forEachOwnedCell([&](GlobalIndex cell) {
            const auto local = static_cast<MeshIndex>(cell);
            if (parents.contains(local)) {
                check(local);
                found.insert(local);
            }
        });
        for (const auto& [local, global] : parents)
            if (!found.contains(local))
                throw std::invalid_argument("missing receiving material parent " + std::to_string(global));
    }
}

std::vector<std::uint64_t> detail::PlanarMaterialCutBuilder::ownedVertexStencils(
    const PlanarMaterialCut& cut, const RegionalIndices& rows, std::size_t word_limit)
{
    const auto& geometry = *cut.geometry_;
    std::vector<std::uint64_t> words;
    for (const auto& hit : geometry.original_vertices) {
        if (word_limit - words.size() < 5)
            throw std::length_error("material vertex trace exceeds its owner record limit");
        words.insert(words.end(), {static_cast<std::uint64_t>(hit.source.parent), hit.source.region,
                                   hit.source.simplex, hit.vertex, 0});
        const auto start = words.size();
        const auto& cell = geometry.cells.at(hit.parent);
        const auto& x = cell.material[hit.polygon][hit.corner];
        const std::array<Rational, 3> basis{1 - x.x - x.y, x.x, x.y};
        const auto indices = rows(hit.parent_global, cell.regions[hit.polygon]);
        std::array<std::size_t, 3> order{0, 1, 2};
        std::sort(order.begin(), order.end(), [&](auto a, auto b) { return indices[a] < indices[b]; });
        for (const auto i : order) {
            if (basis[i] == 0)
                continue;
            const auto n = numerator(basis[i]), d = denominator(basis[i]);
            // One row and two length-prefixed positive integers.
            const auto length = 5u + std::size_t(boost::multiprecision::msb(n)) / 64 +
                                     std::size_t(boost::multiprecision::msb(d)) / 64;
            if (length > word_limit - words.size())
                throw std::length_error("material vertex trace exceeds its owner record limit");
            words.push_back(static_cast<std::uint64_t>(indices[i]));
            packInteger(words, n);
            packInteger(words, d);
        }
        words[start - 1] = words.size() - start;
    }
    return words;
}

namespace {
// Keep the affine combination exact for geometric updates. The scalar sampler
// rounds each result only upon delivery to its caller.
template<class Emit>
void evaluateStencil(std::span<const std::uint64_t> stencil, std::span<const Real> field,
                     std::size_t channels, Emit emit)
{
    std::array<std::size_t, 3> offsets;
    std::array<Rational, 3> basis;
    std::size_t count = 0;
    while (!stencil.empty()) {
        const auto row = stencil.front();
        if (count == basis.size() || row >= field.size() / channels)
            throw std::invalid_argument("invalid receiving material vertex stencil");
        stencil = stencil.subspan(1);
        const auto n = readInteger(stencil), d = readInteger(stencil);
        if (n <= 0 || d < n)
            throw std::invalid_argument("invalid receiving material vertex weight");
        offsets[count] = row * channels;
        basis[count++] = Rational(n, d);
    }
    if (!count)
        throw std::invalid_argument("empty receiving material vertex stencil");
    for (std::size_t k = 0; k < channels; ++k) {
        const auto origin = field[offsets[0] + k];
        bool constant = true;
        Rational increment;
        for (std::size_t i = 1; i < count; ++i) {
            const auto value = field[offsets[i] + k];
            if (value != origin) {
                increment += basis[i] * (Rational(value) - origin);
                constant = false;
            }
        }
        emit(k, origin, increment, constant);
    }
}

// Use the ordinary wide norm away from the representability limits. Near
// either end a rounded component or hypot can land exactly on a midpoint
// while the rational norm is still strictly on one side.
Real velocityChangeNorm(const Rational& x, const Rational& y)
{
    const long double norm = std::hypot(static_cast<long double>(x), static_cast<long double>(y));
    const Real unit = std::numeric_limits<Real>::denorm_min();
    if (norm <= unit) {
        const Rational squared = x*x + y*y;
        const Rational half_unit_squared = Rational(unit)*unit/4;
        if (squared <= half_unit_squared) return 0;
        // Even with binary64 intermediate arithmetic, each input rounding
        // to at most one unit is within 1.5 units. Two units is the largest
        // possible rounded norm here. Break midpoint ties to even.
        return squared < 9*half_unit_squared ? unit : 2*unit;
    }
    const Real largest = std::numeric_limits<Real>::max();
    if (norm >= largest) {
        const Rational ulp = largest - std::nextafter(largest, Real{0});
        const Rational overflow_midpoint = Rational(largest) + ulp/2;
        return x*x + y*y < overflow_midpoint*overflow_midpoint
            ? largest : std::numeric_limits<Real>::infinity();
    }
    return static_cast<Real>(norm);
}
} // namespace

void detail::PlanarMaterialCutBuilder::evaluateVertexStencil(std::span<const std::uint64_t> stencil,
                                                              std::span<const Real> field,
                                                              std::span<Real> sample)
{
    evaluateStencil(stencil, field, sample.size(), [&](std::size_t k, Real origin, const Rational& increment,
                                                       bool constant) {
        sample[k] = constant ? origin : Real(increment + origin);
    });
}

bool detail::PlanarMaterialCutBuilder::correctVertexTrajectory(
    const PlanarMaterialTriangle& t, const std::array<std::span<const std::uint64_t>, 3>& stencils,
    std::span<const Real> field, Real elapsed, PlanarMaterialTriangle& next, Real& maximum_rate_change,
    bool& any_rate_change)
{
    const Source source(t);
    if (source.motion && source.motion->elapsed != elapsed)
        throw std::invalid_argument("material correction belongs to a different trajectory interval");
    const Rational interval(elapsed);
    Triangle image, curvature{};
    for (std::size_t j = 0; j < 3; ++j) {
        std::array<Rational, 2> end;
        evaluateStencil(stencils[j], field, 2, [&](std::size_t d, Real origin, const Rational& increment, bool) {
            end[d] = origin + increment;
        });
        const auto& x = source.departure[j];
        const auto& y = source.arrival[j];
        const auto k = source.motion ? source.motion->k[j] : Vertex{};
        const Vertex delta{interval * end[0] - (y.x - x.x + k.x),
                           interval * end[1] - (y.y - x.y + k.y)};
        if (delta.x != 0 || delta.y != 0) {
            any_rate_change = true;
            maximum_rate_change = std::max(maximum_rate_change,
                                               velocityChangeNorm(delta.x / interval, delta.y / interval));
            if (!std::isfinite(maximum_rate_change)) return false;
        }
        if (source.motion) {
            // Half the endpoint-velocity change enters each of Y and K.
            // Consequently (Y-X-K)/elapsed, the initial velocity, is unchanged.
            image[j] = {y.x + delta.x/2, y.y + delta.y/2};
            curvature[j] = {k.x + delta.x/2, k.y + delta.y/2};
        } else {
            image[j] = {y.x + delta.x, y.y + delta.y};
        }
    }
    if (!keepsOrientation(source.departure, image, curvature)) return false;
    next = t;
    next.source_chart_words.clear();
    for (std::size_t j = 0; j < 3; ++j) {
        next.arrival[j] = rounded(image[j]);
        next.arrival[j][2] = t.departure[j][2];
    }
    const QuadraticMotion motion{curvature, elapsed};
    retainChart(next, source.coordinates, source.departure, &image, source.motion ? &motion : nullptr);
    return true;
}

std::uint64_t PlanarMaterialCut::trajectorySourceDigest() const
{
    return geometry_->source_digest;
}

bool PlanarMaterialCut::matchesTrajectoryDomain(const LevelSetInterfaceDomain& frozen) const
{
    if (!geometry_)
        return false;
    // Copies in the lifecycle and snapshot share the immutable region array.
    // Distinct maps can have identical receiving coordinates and stable IDs.
    const auto& registered = geometry_->registered_domain;
    return frozen.request() == registered.request() && domain.request() == registered.request() &&
           &frozen.volumeRegions() == &registered.volumeRegions() &&
           &domain.volumeRegions() == &registered.volumeRegions();
}

void PlanarMaterialCut::validateRegisteredOverlaps() const
{
    if (!geometry_ || overlaps.size() != geometry_->registered_overlaps.size())
        throw std::invalid_argument("material projection overlap count differs from the registered partition");
    const auto& registered = geometry_->registered_overlaps;
    if (overlaps == registered)
        return;
    // A source Triangle3 intersects a target Triangle3 in a convex polygon
    // with at most six vertices. Search only its fan, and consume each piece
    // once. All geometric and source fields must match a producer record.
    const auto key = [](const PlanarMaterialOverlap& o) {
        return std::tuple{o.source_parent_global_id, o.source_region, o.source_simplex,
                          o.target_parent, o.target_region};
    };
    using FanKey = decltype(key(PlanarMaterialOverlap{}));
    std::map<FanKey, std::vector<const PlanarMaterialOverlap*>> remaining;
    for (const auto& o : registered)
        remaining[key(o)].push_back(&o);
    for (const auto& o : overlaps) {
        const auto group = remaining.find(key(o));
        if (group == remaining.end())
            throw std::invalid_argument("material projection overlap has an unregistered source or target");
        auto& fan = group->second;
        const auto match = std::find_if(fan.begin(), fan.end(), [&](const auto* piece) { return *piece == o; });
        if (match == fan.end())
            throw std::invalid_argument("material projection overlaps differ from the registered partition");
        *match = fan.back();
        fan.pop_back();
    }
}

std::vector<PlanarMaterialTrajectoryRule>
PlanarMaterialCut::trajectoryQuadrature(Real map_elapsed, Real assembly_elapsed,
                                      PlanarMaterialTrajectoryScope scope) const
{
    if (!(map_elapsed > 0) || !std::isfinite(map_elapsed) || map_elapsed != assembly_elapsed)
        throw std::invalid_argument("inconsistent or invalid planar material elapsed time");
    validateRegisteredOverlaps();
    const auto checked = [](long double value) {
        const Real result = static_cast<Real>(value);
        if (!std::isfinite(result) || (result == 0 && value != 0))
            throw std::range_error("unrepresentable planar material trajectory sample");
        return result;
    };
    std::vector<PlanarMaterialTrajectoryRule> rules;
    for (const auto& region : domain.volumeRegions()) {
        if (region.side != Side::Negative)
            continue;
        const auto& cell = geometry_->cells.at(region.parent_cell);
        if (!cell.owned && scope == PlanarMaterialTrajectoryScope::Owned)
            continue;
        const auto& fan = cell.trajectories.at(region.stable_id);
        const auto& partition = cell.owned ? geometry_->registered_overlaps : cell.ghost_overlaps;
        auto& [receiving, samples] = rules.emplace_back();
        receiving = region.toCutQuadratureRuleWithoutPoints(domain.request());
        const auto rule = quadrature::QuadratureFactory::create_pinned(
            ElementType::Triangle3, std::max(1, receiving.provenance.requested_quadrature_order));
        // A full parent can contain multiple maps. Prevent the assembly path
        // from replacing their explicitly paired points by a whole-parent rule.
        receiving.full_cell_equivalent = false;
        for (const auto& motion : fan) {
            const auto& overlap = partition[motion.overlap_index];
            if (motion.timed_interval > 0 && map_elapsed != motion.timed_interval)
                throw std::invalid_argument("material stage velocity belongs to a different time interval");
            std::array<std::array<Real, 2>, 2> gradient;
            for (std::size_t i = 0; i < 2; ++i)
                for (std::size_t j = 0; j < 2; ++j)
                    gradient[i][j] = checked(motion.scaled_velocity_gradient[i][j] / map_elapsed);
            for (std::size_t q = 0; q < rule->num_points(); ++q) {
                const auto uv = rule->point(q);
                // Integrate each triangle in physical counterclockwise order,
                // including for a non-symmetric native quadrature rule.
                const std::size_t b = cell.clockwise_parent ? 2u : 1u;
                const std::size_t c = cell.clockwise_parent ? 1u : 2u;
                const long double u = uv[0], v = uv[1], a = 1.L - u - v;
                const auto component = [&](const auto& vertices, std::size_t d) {
                    return a * vertices[0][d] + u * vertices[b][d] + v * vertices[c][d];
                };
                auto& p = samples.emplace_back();
                Point xi{};
                for (std::size_t d = 0; d < 2; ++d) {
                    xi[d] = checked(component(overlap.target_coordinates, d));
                    p.source_coordinate[d] = checked(component(overlap.source_coordinates, d));
                    p.old_position[d] = checked(component(motion.old_position, d));
                    p.new_position[d] = checked(component(motion.new_position, d));
                    p.velocity[d] = checked(component(motion.scaled_velocity, d) / map_elapsed);
                }
                p.old_position[2] = p.new_position[2] = motion.elevation;
                p.velocity_gradient = gradient;
                p.source_parent_global_id = overlap.source_parent_global_id;
                p.source_region = overlap.source_region;
                p.source_simplex = overlap.source_simplex;
                p.jacobian = overlap.jacobian;
                const long double fraction = 2.L * rule->weight(q);
                p.old_weight = checked(fraction * motion.old_area);
                p.new_weight = checked(fraction * motion.new_area);
                receiving.points.push_back({.point = xi, .normal = region.normal,
                                            .weight = checked(fraction * motion.reference_area),
                                            .parent_coordinate = xi,
                                            .reference_measure_factor = motion.reference_area});
            }
        }
    }
    return rules;
}

Real PlanarMaterialCut::maximumP1TrajectoryRateMismatch(
    Real elapsed, const PlanarMaterialP1Coefficients& receiving_velocity) const
{
    return measureTrajectoryMismatch(elapsed, receiving_velocity, 0, nullptr);
}

std::vector<std::uint64_t> PlanarMaterialCut::trajectoryCorrectionKnots(
    Real elapsed, Real velocity_tolerance, const PlanarMaterialP1Coefficients& receiving_velocity) const
{
    if (!std::isfinite(velocity_tolerance) || velocity_tolerance < 0)
        throw std::invalid_argument("invalid material trajectory refinement tolerance");
    std::vector<std::uint64_t> knots;
    measureTrajectoryMismatch(elapsed, receiving_velocity, velocity_tolerance, &knots);
    return knots;
}

namespace {
struct CorrectionFacets {
    std::set<std::tuple<Real, Rational, Rational>> knots;
    MaterialFacets facets;

    void add(const Polygon& polygon, const StagePullback& pullback, Real elevation,
             const detail::PlanarMaterialSourceId& id)
    {
        for (std::size_t j = 0; j < polygon.size(); ++j) {
            const auto& xi = polygon[j];
            if (!parentFacetMask(xi)) continue;
            const auto local = inversePoint(pullback.image_in_parent, xi);
            const auto& other = polygon[(j+1) % polygon.size()];
            if (parentFacetMask(xi) & parentFacetMask(other)) {
                const auto end = inversePoint(pullback.image_in_parent, other);
                if (!(parentFacetMask(local) & parentFacetMask(end))) {
                    FacetEndpoints edge{local.x, local.y, end.x, end.y};
                    if (std::tie(edge[2], edge[3]) < std::tie(edge[0], edge[1])) {
                        std::swap(edge[0], edge[2]);
                        std::swap(edge[1], edge[3]);
                    }
                    facets[id].insert(std::move(edge));
                }
            }
            if (std::find(reference.begin(), reference.end(), local) != reference.end()) continue;
            const auto departure = affinePoint(pullback.old_physical, local);
            knots.emplace(elevation, departure.x, departure.y);
        }
    }

    std::vector<std::uint64_t> words() const
    {
        std::vector<std::uint64_t> result;
        for (const auto& [z, x, y] : knots) {
            result.push_back(std::bit_cast<std::uint64_t>(z));
            packInteger(result, numerator(x));
            packInteger(result, denominator(x));
            packInteger(result, numerator(y));
            packInteger(result, denominator(y));
        }
        for (const auto& [id, edges] : facets)
            for (const auto& edge : edges) {
                result.insert(result.end(), {material_facet_record, static_cast<std::uint64_t>(id.parent),
                                             id.region, id.simplex});
                for (const auto& coordinate : edge) detail::appendPlanarRational(result, coordinate);
            }
        return result;
    }
};
} // namespace

std::vector<std::uint64_t> detail::PlanarMaterialCutBuilder::correctionFacets(
    const PlanarMaterialCut& cut, std::span<const std::uint64_t> source_ids)
{
    std::set<PlanarMaterialSourceId> selected;
    for (; !source_ids.empty(); source_ids = source_ids.subspan(3)) {
        if (source_ids.size() < 3 || source_ids[0] > std::numeric_limits<GlobalIndex>::max() ||
            !source_ids[1] || source_ids[2] > std::numeric_limits<LocalIndex>::max())
            throw std::invalid_argument("invalid folded material source identity");
        selected.insert({static_cast<GlobalIndex>(source_ids[0]), source_ids[1], static_cast<LocalIndex>(source_ids[2])});
    }
    CorrectionFacets result;
    for (const auto& region : cut.domain.volumeRegions()) {
        if (region.side != Side::Negative) continue;
        const auto& cell = cut.geometry_->cells.at(region.parent_cell);
        if (!cell.owned) continue;
        std::optional<std::size_t> previous;
        for (const auto& fan : cell.trajectories.at(region.stable_id)) {
            if (previous == fan.polygon_index) continue;
            previous = fan.polygon_index;
            const auto& overlap = cut.geometry_->registered_overlaps.at(fan.overlap_index);
            const PlanarMaterialSourceId id{overlap.source_parent_global_id, overlap.source_region, overlap.source_simplex};
            if (selected.contains(id))
                result.add(cell.material.at(fan.polygon_index), cell.stage_pullbacks.at(fan.polygon_index),
                           cell.chart.coordinates[0][2], id);
        }
    }
    return result.words();
}

Real PlanarMaterialCut::measureTrajectoryMismatch(
    Real elapsed, const PlanarMaterialP1Coefficients& receiving_velocity, Real velocity_tolerance,
    std::vector<std::uint64_t>* knots) const
{
    if (!(elapsed > 0) || !std::isfinite(elapsed) || !receiving_velocity)
        throw std::invalid_argument("invalid planar material velocity comparison");
    CorrectionFacets constraints;
    long double maximum = 0;
    for (const auto& region : domain.volumeRegions()) {
        if (region.side != Side::Negative)
            continue;
        const auto& cell = geometry_->cells.at(region.parent_cell);
        if (!cell.owned)
            continue;
        const auto values = receiving_velocity(region);
        const auto field = exactTriangle(values);
        if (values.front()[2] != 0)
            throw std::invalid_argument("invalid receiving planar P1 velocity");
        const auto physical = exactTriangle(cell.chart.coordinates);
        const Rational interval(elapsed);
        std::optional<std::size_t> previous_polygon;
        for (const auto& fan : cell.trajectories.at(region.stable_id)) {
            if (previous_polygon == fan.polygon_index)
                continue;
            previous_polygon = fan.polygon_index;
            const auto& pullback = cell.stage_pullbacks.at(fan.polygon_index);
            if (pullback.motion && pullback.motion->elapsed != elapsed)
                throw std::invalid_argument("material stage velocity belongs to a different time interval");

            // The mismatch is affine in this single source simplex. Compute
            // its vertex values on the exact charts before clipping or rounding.
            Triangle mismatch;
            for (std::size_t j = 0; j < 3; ++j) {
                const auto& xi = pullback.image_in_parent[j];
                const auto u = affinePoint(field, xi), x = affinePoint(physical, xi);
                const auto& old = pullback.old_physical[j];
                const auto k = pullback.motion ? pullback.motion->k[j] : Vertex{};
                mismatch[j] = {u.x - (x.x - old.x + k.x) / interval,
                               u.y - (x.y - old.y + k.y) / interval};
            }
            // A norm of an affine field attains its maximum on a polygon
            // vertex. Even vertices that round to the same Real stay distinct.
            const auto& polygon = cell.material.at(fan.polygon_index);
            long double polygon_max = 0;
            for (const auto& xi : polygon) {
                const auto difference = affinePoint(mismatch, inversePoint(pullback.image_in_parent, xi));
                polygon_max = std::max(polygon_max,
                    std::hypot(trajectoryValue(difference.x), trajectoryValue(difference.y)));
            }
            maximum = std::max(maximum, polygon_max);
            if (knots && polygon_max > velocity_tolerance) {
                const auto& overlap = geometry_->registered_overlaps.at(fan.overlap_index);
                constraints.add(polygon, pullback, cell.chart.coordinates[0][2],
                                {overlap.source_parent_global_id, overlap.source_region, overlap.source_simplex});
            }
        }
    }
    if (knots) *knots = constraints.words();
    const Real result = static_cast<Real>(maximum);
    if (!std::isfinite(result) || (result == 0 && maximum != 0))
        throw std::range_error("unrepresentable planar material velocity mismatch");
    return result;
}

namespace {
struct MaterialKnot {
    Vertex physical;
    Point approximate;
};

std::vector<MaterialKnot> readMaterialKnots(std::span<const std::uint64_t> words, MaterialFacets& facets)
{
    std::set<std::tuple<Real, Rational, Rational>> points;
    while (!words.empty()) {
        if (words.front() == material_facet_record) {
            if (words.size() < 4 || words[1] > std::numeric_limits<GlobalIndex>::max() || !words[2] ||
                words[3] > std::numeric_limits<LocalIndex>::max())
                throw std::invalid_argument("invalid material correction facet identity");
            const detail::PlanarMaterialSourceId id{static_cast<GlobalIndex>(words[1]), words[2],
                                                    static_cast<LocalIndex>(words[3])};
            words = words.subspan(4);
            FacetEndpoints edge;
            for (auto& coordinate : edge) coordinate = detail::readPlanarRational(words);
            if (edge[0] < 0 || edge[1] < 0 || edge[0] + edge[1] > 1 ||
                edge[2] < 0 || edge[3] < 0 || edge[2] + edge[3] > 1 ||
                (edge[0] == edge[2] && edge[1] == edge[3]))
                throw std::invalid_argument("invalid material correction facet endpoints");
            facets[id].insert(std::move(edge));
            continue;
        }
        const auto z = std::bit_cast<Real>(words.front());
        words = words.subspan(1);
        const auto nx = readInteger(words), dx = readInteger(words);
        const auto ny = readInteger(words), dy = readInteger(words);
        if (!std::isfinite(z) || dx <= 0 || dy <= 0)
            throw std::invalid_argument("invalid material trajectory refinement knot");
        points.emplace(z, Rational(nx, dx), Rational(ny, dy));
    }
    std::vector<MaterialKnot> result;
    for (const auto& [z, x, y] : points)
        result.push_back({{x, y}, {Real(x), Real(y), z}});
    return result;
}

// Each current triangle is counterclockwise in the original source chart.
// Splitting all incident triangles also preserves an earlier interior seam.
void insertMaterialKnot(std::vector<Triangle>& parts, const Vertex& point)
{
    const auto count = parts.size();
    for (std::size_t i = 0; i < count; ++i) {
        const auto part = parts[i];
        if (std::find(part.begin(), part.end(), point) != part.end()) continue;
        std::array<int, 3> signs;
        for (std::size_t j = 0; j < 3; ++j) signs[j] = sign(orient(part[j], part[(j+1)%3], point));
        if (std::find(signs.begin(), signs.end(), -1) != signs.end()) continue;
        bool first = true;
        for (std::size_t j = 0; j < 3; ++j) {
            if (!signs[j]) continue;
            Triangle child{part[j], part[(j+1)%3], point};
            if (first) parts[i] = std::move(child);
            else parts.push_back(std::move(child));
            first = false;
        }
    }
}

// Both endpoints are already vertices. Cut precisely the triangles traversed
// by this finite receiving facet. Crossing an existing interior diagonal can
// introduce a shared Steiner vertex, but never a new point on the source rim.
void insertMaterialFacet(std::vector<Triangle>& parts, const FacetEndpoints& edge)
{
    const Vertex a{edge[0],edge[1]}, b{edge[2],edge[3]};
    const auto count = parts.size();
    for (std::size_t i = 0; i < count; ++i) {
        auto [left, right] = split(Polygon(parts[i].begin(), parts[i].end()), a, b);
        if (left.empty() || right.empty()) continue;
        bool crossed = false;
        for (std::size_t j = 0; j < left.size(); ++j)
            crossed |= sharedEdgeSpan(a, b, left[j], left[(j+1) % left.size()]).has_value();
        if (!crossed) continue;
        bool first = true;
        for (const auto* polygon : {&left, &right})
            for (std::size_t j = 1; j+1 < polygon->size(); ++j) {
                Triangle face{polygon->front(), (*polygon)[j], (*polygon)[j+1]};
                if (orient(face[0], face[1], face[2]) == 0) continue;
                if (first) parts[i] = std::move(face);
                else parts.push_back(std::move(face));
                first = false;
            }
    }
}

PlanarMaterialTriangle restrictTrajectory(const Source& source, const Triangle& part, LocalIndex id)
{
    PlanarMaterialTriangle child;
    child.source_parent_global_id = source.data.source_parent_global_id;
    child.source_region = source.data.source_region;
    child.source_simplex = id;
    Triangle reference_chart, departure, arrival;
    std::optional<QuadraticMotion> motion;
    if (source.motion) motion = QuadraticMotion{{}, source.motion->elapsed};
    for (std::size_t j = 0; j < 3; ++j) {
        reference_chart[j] = affinePoint(source.coordinates, part[j]);
        departure[j] = affinePoint(source.departure, part[j]);
        arrival[j] = affinePoint(source.arrival, part[j]);
        child.source_coordinates[j] = referencePoint(reference_chart[j]);
        child.departure[j] = rounded(departure[j]);
        child.arrival[j] = rounded(arrival[j]);
        child.departure[j][2] = child.arrival[j][2] = source.data.departure[0][2];
        if (motion) motion->k[j] = affinePoint(source.motion->k, part[j]);
        const auto rim = parentFacetMask(part[j]) & parentFacetMask(part[(j+1)%3]);
        for (std::size_t edge = 0; edge < 3; ++edge)
            if (rim & (1u << edge)) child.interface_edges[j] = source.data.interface_edges[edge];
    }
    retainChart(child, reference_chart, departure, &arrival, motion ? &*motion : nullptr);
    return child;
}
} // namespace

std::vector<PlanarMaterialTriangle> refinePlanarMaterialTrajectories(
    std::span<const PlanarMaterialTriangle> trajectories, std::span<const std::uint64_t> words)
{
    MaterialFacets facets;
    const auto knots = readMaterialKnots(words, facets);
    using Region = std::pair<GlobalIndex, std::uint64_t>;
    std::map<Region, LocalIndex> last;
    std::set<std::tuple<GlobalIndex, std::uint64_t, LocalIndex>> ids;
    for (const auto& t : trajectories) {
        if (t.source_simplex < 0 || !ids.emplace(t.source_parent_global_id, t.source_region, t.source_simplex).second)
            throw std::invalid_argument("invalid material trajectory identity during refinement");
        auto& maximum = last[{t.source_parent_global_id, t.source_region}];
        maximum = std::max(maximum, t.source_simplex);
    }
    std::vector<PlanarMaterialTriangle> result;
    result.reserve(trajectories.size());
    for (const auto& t : trajectories) {
        std::optional<Source> source;
        std::vector<Triangle> parts{reference};
        for (const auto& knot : knots) {
            if (knot.approximate[2] != t.departure[0][2]) continue;
            bool outside = false;
            for (std::size_t d = 0; d < 2; ++d) {
                const auto a=t.departure[0][d], b=t.departure[1][d], c=t.departure[2][d];
                outside |= knot.approximate[d] < std::min({a,b,c}) || knot.approximate[d] > std::max({a,b,c});
            }
            if (outside) continue;
            if (!source) source.emplace(t);
            const auto xi = inversePoint(source->departure, knot.physical);
            if (xi.x >= 0 && xi.y >= 0 && xi.x+xi.y <= 1) insertMaterialKnot(parts, xi);
        }
        if (const auto found = facets.find(detail::sourceId(t)); found != facets.end()) {
            if (!source) source.emplace(t);
            for (const auto& edge : found->second) {
                insertMaterialKnot(parts, {edge[0], edge[1]});
                insertMaterialKnot(parts, {edge[2], edge[3]});
                insertMaterialFacet(parts, edge);
            }
        }
        if (parts.size() == 1) {
            result.push_back(t);
            continue;
        }
        auto& maximum = last[{t.source_parent_global_id, t.source_region}];
        for (std::size_t i = 0; i < parts.size(); ++i) {
            if (i && maximum == std::numeric_limits<LocalIndex>::max())
                throw std::overflow_error("material trajectory refinement exhausted source indices");
            result.push_back(restrictTrajectory(*source, parts[i], i ? ++maximum : t.source_simplex));
        }
    }
    return result;
}

std::array<std::vector<std::uint64_t>, 3> PlanarMaterialCut::negativeCornerRegions(MeshIndex parent) const
{
    std::array<std::vector<std::uint64_t>, 3> result;
    const auto& cell = geometry_->cells.at(parent);
    for (std::size_t i = 0; i < cell.material.size(); ++i) {
        const auto& polygon = cell.material[i];
        // A parent corner is an extreme point. A clipped polygon contains it
        // exactly when one of its vertices coincides with that corner.
        for (std::size_t k = 0; k < 3; ++k)
            if (std::find(polygon.begin(), polygon.end(), reference[k]) != polygon.end())
                result[k].push_back(cell.regions[i]);
    }
    for (auto& regions : result) {
        std::sort(regions.begin(), regions.end());
        regions.erase(std::unique(regions.begin(), regions.end()), regions.end());
    }
    return result;
}

std::vector<PlanarMaterialFacetInterval>
PlanarMaterialCut::negativeFacetIntervals(MeshIndex parent, LocalIndex facet, bool reversed) const
{
    if (facet >= 3)
        throw std::out_of_range("invalid planar material triangle facet");
    const auto& cell = geometry_->cells.at(parent);
    const auto& a = reference[reversed ? (facet + 1) % 3 : facet];
    const auto& b = reference[reversed ? facet : (facet + 1) % 3];
    std::map<std::uint64_t, std::vector<Interval>> intervals;
    for (std::size_t j = 0; j < cell.material.size(); ++j) {
        const auto& p = cell.material[j];
        for (std::size_t i = 0; i < p.size(); ++i) {
            const auto& c = p[i];
            const auto& d = p[(i + 1) % p.size()];
            if ((parentFacetMask(c) & parentFacetMask(d) & (1u << facet)) == 0)
                continue;
            if (auto overlap = sharedInterval(a, b, c, d))
                intervals[cell.regions[j]].push_back(std::move(*overlap));
        }
    }
    std::vector<PlanarMaterialFacetInterval> result;
    for (auto& [region, parts] : intervals) {
        std::sort(parts.begin(), parts.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
        for (std::size_t i = 0; i < parts.size();) {
            auto merged = parts[i++];
            while (i < parts.size() && parts[i].first <= merged.last)
                merged.last = std::max(merged.last, parts[i++].last);
            auto& interval = result.emplace_back();
            interval.volume_region = region;
            for (const auto& x : {merged.first, merged.last}) {
                packInteger(interval.endpoint_words, numerator(x));
                packInteger(interval.endpoint_words, denominator(x));
            }
        }
    }
    return result;
}

namespace
{
Interval decodeFacetInterval(std::span<const std::uint64_t> words)
{
    const auto read = [&] {
        const auto num = readInteger(words);
        const auto den = readInteger(words);
        if (den <= 0)
            throw std::invalid_argument("invalid planar material facet denominator");
        return Rational(num, den);
    };
    const Interval interval{read(), read()};
    if (!words.empty() || interval.first < 0 || interval.last > 1 || interval.first >= interval.last)
        throw std::invalid_argument("invalid planar material facet interval");
    return interval;
}
} // namespace

bool PlanarMaterialFacetInterval::sharesPositiveLength(const PlanarMaterialFacetInterval& other) const
{
    const auto a = decodeFacetInterval(endpoint_words), b = decodeFacetInterval(other.endpoint_words);
    return a.first < b.last && b.first < a.last;
}

std::array<long double, 2> PlanarMaterialFacetInterval::linearTraceMoments() const
{
    const auto [a, b] = decodeFacetInterval(endpoint_words);
    const Rational length = b - a, first = length * (a + b) / 2;
    return {static_cast<long double>(length - first), static_cast<long double>(first)};
}

std::array<Real, 4> PlanarMaterialTriangle::arrivalBounds() const
{
    constexpr auto inf = std::numeric_limits<Real>::infinity();
    std::array<Real, 4> box{inf, inf, -inf, -inf};
    for (std::size_t j = 0; j < 3; ++j)
        for (std::size_t d = 0; d < 2; ++d) {
            const auto x = arrival[j][d];
            if (!std::isfinite(x))
                throw std::invalid_argument("nonfinite planar material arrival");
            Real lo = x, hi = x;
            if (!source_chart_words.empty()) {
                const auto origin = std::abs(departure[j][d]);
                const auto radius = std::nextafter(origin, inf) - origin;
                lo = std::nextafter(x - radius, -inf);
                hi = std::nextafter(x + radius, inf);
            }
            box[d] = std::min(box[d], lo);
            box[2 + d] = std::max(box[2 + d], hi);
        }
    return box;
}

std::array<detail::ExactPlanarPoint,3> detail::materialTriangleAtStepOrigin(const PlanarMaterialTriangle& t,
    const Rational& s)
{
    auto xi=exactTriangle(t.source_coordinates), old=exactTriangle(t.departure), end=exactTriangle(t.arrival);
    const auto motion=restoreChart(t,xi,old,end);
    std::array<ExactPlanarPoint,3> result;
    for (unsigned j=0; j<3; ++j) {
        const auto k=motion ? motion->k[j] : Vertex{};
        result[j]={old[j].x+s*(end[j].x-old[j].x+(s-1)*k.x),
                   old[j].y+s*(end[j].y-old[j].y+(s-1)*k.y)};
    }
    return result;
}

void detail::appendPlanarMaterialSweptEdges(const PlanarMaterialTriangle& t, Real elapsed,
                                            std::vector<PlanarMaterialSweptEdge>& edges)
{
    if (std::ranges::none_of(t.interface_edges, [](auto id) { return id != 0; })) return;
    auto xi = exactTriangle(t.source_coordinates), old = exactTriangle(t.departure), end = exactTriangle(t.arrival);
    const auto motion = restoreChart(t, xi, old, end);
    if (motion && motion->elapsed != elapsed)
        throw std::invalid_argument("material sweep duration differs from the recorded trajectory");
    std::array<PlanarVertexPath, 3> paths;
    for (unsigned j = 0; j < 3; ++j) {
        const auto k = motion ? motion->k[j] : Vertex{};
        paths[j] = {{{old[j].x, old[j].y}, {end[j].x - old[j].x - k.x, end[j].y - old[j].y - k.y},
                     {k.x, k.y}}};
    }
    const bool clockwise=orient(old[0],old[1],old[2])<0;
    for (unsigned i = 0; i < 3; ++i) {
        if (!t.interface_edges[i]) continue;
        auto& e = edges.emplace_back(PlanarMaterialSweptEdge{{t.source_parent_global_id, t.source_region,
            t.source_simplex}, {std::uint64_t(t.source_parent_global_id), t.source_region}, t.departure[i][2], {paths[i], paths[(i+1)%3]}, {}, t.interface_edges[i]});
        if (clockwise) std::swap(e.vertices[0],e.vertices[1]); // wet material is on the left
        // A quadratic Bézier curve stays in its control hull at every time.
        for (unsigned d = 0; d < 2; ++d) {
            Rational lo = e.vertices[0][0][d], hi = lo;
            for (const auto& path : e.vertices) {
                for (const Rational& x : std::array<Rational,3>{path[0][d], path[0][d] + path[1][d]/2,
                        path[0][d] + path[1][d] + path[2][d]}) {
                    lo = std::min(lo, x);
                    hi = std::max(hi, x);
                }
            }
            constexpr auto inf = std::numeric_limits<Real>::infinity();
            e.bounds[d] = std::nextafter(Real(lo), -inf);
            e.bounds[d+2] = std::nextafter(Real(hi), inf);
        }
    }
}

void PlanarMaterialTriangle::validate() const
{
    (void)Source{*this};
}

PlanarTriangleCoordinates PlanarMaterialTriangle::sourceP1VertexValues(const PlanarTriangleCoordinates& field) const
{
    const Source source(*this);
    const auto values = exactTriangle(field);
    if (field.front()[2] != 0)
        throw std::invalid_argument("transverse material velocity on a planar mesh");
    PlanarTriangleCoordinates result{};
    for (std::size_t j = 0; j < 3; ++j)
        result[j] = rounded(affinePoint(values, source.coordinates[j]));
    return result;
}

PlanarMaterialTriangle PlanarMaterialTriangle::withLinearRateInTime(
    Real elapsed, const PlanarTriangleCoordinates& initial, const PlanarTriangleCoordinates& final) const
{
    if (!std::isfinite(elapsed) || elapsed <= 0 || initial[0][2] != 0 || final[0][2] != 0)
        throw std::invalid_argument("invalid planar material trajectory interval or transverse velocity");
    const Source source(*this);
    const auto a = exactTriangle(initial), b = exactTriangle(final);
    const Rational half = Rational(elapsed) / 2;
    auto next = *this;
    next.source_chart_words.clear();
    Triangle image;
    QuadraticMotion motion{{}, elapsed};
    for (std::size_t j = 0; j < 3; ++j) {
        image[j] = {source.departure[j].x + half*(a[j].x+b[j].x),
                    source.departure[j].y + half*(a[j].y+b[j].y)};
        motion.k[j] = {half*(b[j].x-a[j].x), half*(b[j].y-a[j].y)};
        next.arrival[j] = rounded(image[j]);
        next.arrival[j][2] = departure[j][2];
    }
    retainChart(next, source.coordinates, source.departure, &image, &motion);
    return next;
}

PlanarMaterialTriangle PlanarMaterialTriangle::withVertexDisplacements(const PlanarTriangleCoordinates& dx) const
{
    const Source source(*this);
    const auto delta = exactTriangle(dx);
    if (dx[0][2] != 0)
        throw std::invalid_argument("vertex displacement leaves the planar mesh");
    auto next = *this;
    next.source_chart_words.clear();
    Triangle image;
    for (std::size_t i = 0; i < 3; ++i) {
        image[i] = {source.departure[i].x + delta[i].x, source.departure[i].y + delta[i].y};
        next.arrival[i] = rounded(image[i]);
        next.arrival[i][2] = departure[i][2];
    }
    retainChart(next, source.coordinates, source.departure, &image);
    next.validate();
    return next;
}

PlanarMaterialP1Transfer planarMaterialP1Transfer(const PlanarMaterialOverlap& overlap, int order,
                                                  const std::function<Real(const Point&)>& source_weight)
{
    if (order < 2 || order > kMaximumSimplexSubdivisionCutVolumeOrder || !(overlap.source_measure > 0) ||
        !std::isfinite(overlap.source_measure)) {
        throw std::invalid_argument(
            "material P1 projection requires positive source area and degree at least two");
    }
    const auto rule = quadrature::QuadratureFactory::create_pinned(ElementType::Triangle3, order);
    std::array<long double, 9> receiving_mass{}, source_coupling{};
    // A very small density can carry a finite field moment after multiplication
    // by an accepted coefficient. An overlap block must preserve its moments
    // or report that its Real interface cannot represent them.
    const auto multiply = [](long double a, long double b) {
        const long double v = a * b;
        if (!std::isfinite(v) || (a != 0 && b != 0 && std::abs(v) < std::numeric_limits<long double>::min()))
            throw std::range_error("material P1 quadrature product exceeds representable range");
        return v;
    };
    for (std::size_t q = 0; q < rule->num_points(); ++q) {
        const auto uv = rule->point(q);
        const auto in_parent = [&](const PlanarTriangleCoordinates& p) {
            const auto x = p[0][0] + uv[0] * (p[1][0] - p[0][0]) + uv[1] * (p[2][0] - p[0][0]);
            const auto y = p[0][1] + uv[0] * (p[1][1] - p[0][1]) + uv[1] * (p[2][1] - p[0][1]);
            return std::array<Real, 3>{1 - x - y, x, y};
        };
        const auto source = in_parent(overlap.source_coordinates);
        const auto target = in_parent(overlap.target_coordinates);
        const Real density = source_weight ? source_weight({source[1], source[2], 0}) : 1;
        if (density < 0 || !std::isfinite(density))
            throw std::invalid_argument("invalid material projection weight");
        const long double weight = multiply(multiply(2.L * rule->weight(q), overlap.source_measure), density);
        for (std::size_t i = 0; i < 3; ++i) {
            const long double tested_weight = multiply(weight, target[i]);
            for (std::size_t j = 0; j < 3; ++j) {
                receiving_mass[3 * i + j] += multiply(tested_weight, target[j]);
                source_coupling[3 * i + j] += multiply(tested_weight, source[j]);
            }
        }
    }
    const auto narrow = [](long double value) {
        const Real v = static_cast<Real>(value);
        if (!std::isfinite(v) ||
            (std::abs(v) < std::numeric_limits<Real>::min() && value != 0 &&
             std::abs((static_cast<long double>(v) - value) / value) > std::numeric_limits<Real>::epsilon()))
            throw std::range_error("material P1 overlap moment exceeds representable range");
        return v;
    };
    PlanarMaterialP1Transfer block;
    std::transform(receiving_mass.begin(), receiving_mass.end(), block.receiving_mass.begin(), narrow);
    std::transform(source_coupling.begin(), source_coupling.end(), block.source_coupling.begin(), narrow);
    return block;
}

namespace
{
using EdgeNodes = std::pair<GlobalIndex, GlobalIndex>;
using RimEdgeCharts = std::map<EdgeNodes, std::array<Point, 2>>;
using ParentNodes = std::array<GlobalIndex, 3>;
// Background edges whose points both incident parents keep exact, by their two vertex identifiers.
using ExactFacetSet = std::set<EdgeNodes>;

struct LinearSeed {
    const CutInterfaceFragment* fragment{};
    std::array<std::optional<Real>, 3> values{};
    std::array<bool, 3> wet{};
    Segment surface{};
    std::vector<Triangle> triangles{};
};

// LinearCorner constructs its quadrature decomposition and its surface
// separately. Resolve each root from its declared background edge once,
// then use that same vertex for the surface and both parent charts.
std::map<MeshIndex, LinearSeed> linearSeeds(const LevelSetInterfaceDomain& domain,
                                            const assembly::IMeshAccess& mesh)
{
    std::map<MeshIndex, LinearSeed> cells;
    for (const auto& f : domain.fragments()) {
        if (!f.active() || !f.linear_corner_surface || f.linear_corner_surface->count != 2 ||
            mesh.getCellType(f.parent_cell) != ElementType::Triangle3)
            continue;
        if (f.vertices.size() != 2 || !cells.emplace(f.parent_cell, LinearSeed{&f}).second)
            throw std::invalid_argument("ambiguous initial linear material segment");
    }
    for (const auto& r : domain.volumeRegions()) {
        auto entry = cells.find(r.parent_cell);
        if (entry == cells.end() || !r.active())
            continue;
        auto& cell = entry->second;
        if (r.full_cell_equivalent && r.side == Side::Negative)
            cell.wet.fill(true);
        for (const auto& t : r.reference_subcells) {
            for (std::size_t j = 0; j < t.vertex_count; ++j) {
                const auto v = exact(t.vertices[j]);
                const auto corner = std::find(reference.begin(), reference.end(), v);
                if (corner == reference.end())
                    continue;
                const auto k = static_cast<std::size_t>(corner - reference.begin());
                if (r.side == Side::Negative)
                    cell.wet[k] = true;
                if (t.has_represented_signed_values)
                    cell.values[k] = t.represented_signed_values[j];
            }
        }
    }
    // Older or one-sided inputs may retain just the negative volume cells.
    // In that case use the published surface root from the lowest global
    // parent incident on the edge, so chart rounding still agrees across it.
    struct EdgeRoot {
        bool from_values;
        GlobalIndex cell;
        Rational t;
    };
    std::map<EdgeNodes, EdgeRoot> roots;
    std::vector<GlobalIndex> nodes;
    for (const auto& [parent, cell] : cells) {
        mesh.getCellNodes(parent, nodes);
        for (std::size_t j = 0; j < 2; ++j) {
            auto [a, b] = cell.fragment->linear_corner_surface->edges[j];
            if (a >= 3 || b >= 3 || nodes.size() != 3)
                throw std::invalid_argument("invalid initial material edge origin");
            if (a == b)
                continue;
            if (nodes[a] > nodes[b])
                std::swap(a, b);
            const auto v = exact(cell.fragment->vertices[j].parent_coordinate);
            const std::array<Rational, 3> w{1 - v.x - v.y, v.x, v.y};
            const bool have_values = cell.values[a] && cell.values[b];
            Rational t = w[b];
            if (have_values) {
                const Rational left = *cell.values[a], right = *cell.values[b];
                if (left == right)
                    throw std::invalid_argument("constant field on a declared material crossing");
                t = left / (left - right);
            }
            if (t < 0 || t > 1)
                throw std::invalid_argument("initial material root lies outside its source edge");
            const EdgeRoot root{have_values, mesh.getCellGlobalId(parent), t};
            auto [it, inserted] = roots.emplace(EdgeNodes{nodes[a], nodes[b]}, root);
            if (!inserted) {
                if (have_values && it->second.from_values && t != it->second.t)
                    throw std::invalid_argument(
                        "inconsistent accepted linear field on a shared material edge");
                if ((have_values && !it->second.from_values) ||
                    (have_values == it->second.from_values && root.cell < it->second.cell))
                    it->second = root;
            }
        }
    }
    for (auto& [parent, cell] : cells) {
        mesh.getCellNodes(parent, nodes);
        std::array<std::optional<Vertex>, 3> crossing;
        std::array<Vertex, 2> surface;
        for (std::size_t j = 0; j < 2; ++j) {
            const auto [a, b] = cell.fragment->linear_corner_surface->edges[j];
            surface[j] = reference[a];
            if (a == b) {
                cell.wet[a] = true;
                continue;
            }
            auto t = roots.at(std::minmax(nodes[a], nodes[b])).t;
            if (nodes[a] > nodes[b])
                t = 1 - t;
            surface[j] = interpolate(reference[a], reference[b], t);
            crossing[(a + 1) % 3 == b ? a : b] = surface[j];
        }
        cell.surface = {surface[0], surface[1], cell.fragment->stable_id};
        Polygon p;
        for (std::size_t k = 0; k < 3; ++k) {
            if (cell.wet[k])
                p.push_back(reference[k]);
            if (crossing[k])
                p.push_back(*crossing[k]);
        }
        for (std::size_t k = 1; k + 1 < p.size(); ++k)
            if (orient(p[0], p[k], p[k + 1]) != 0)
                cell.triangles.push_back({p[0], p[k], p[k + 1]});
    }
    return cells;
}

std::vector<Triangle> acceptedTriangles(const CutInterfaceVolumeRegion& r, const RepresentedCell* cell,
                                        std::vector<std::size_t>* pullbacks = nullptr)
{
    std::vector<Triangle> triangles;
    if (cell) {
        for (std::size_t k = 0; k < cell->material.size(); ++k) {
            if (cell->regions[k] != r.stable_id)
                continue;
            const auto& p = cell->material[k];
            for (std::size_t j = 1; j + 1 < p.size(); ++j) {
                if (orient(p[0], p[j], p[j + 1]) != 0) {
                    triangles.push_back({p[0], p[j], p[j + 1]});
                    if (pullbacks)
                        pullbacks->push_back(k);
                }
            }
        }
    } else if (r.full_cell_equivalent) {
        triangles.push_back(reference);
    } else {
        for (const auto& simplex : r.reference_subcells) {
            if (simplex.vertex_count != 3 || simplex.measure_scale != 1) {
                throw std::invalid_argument("planar material map requires unscaled reference triangles");
            }
            triangles.push_back(
                {exact(simplex.vertices[0]), exact(simplex.vertices[1]), exact(simplex.vertices[2])});
        }
    }
    if (triangles.empty())
        throw std::invalid_argument("planar material source region has no reference triangulation");
    return triangles;
}

// The supporting line of an edge: y = slope * x + intercept, or x = intercept when vertical. The non-vertical
// lines order first, by slope and intercept.
struct AffineLine {
    bool vertical{};
    Rational slope, intercept;
    friend bool operator==(const AffineLine&, const AffineLine&) = default;
    bool operator<(const AffineLine& other) const
    {
        return std::tie(vertical, slope, intercept) < std::tie(other.vertical, other.slope, other.intercept);
    }
};
AffineLine affineLine(const Vertex& a, const Vertex& b)
{
    if (a.x == b.x) return {true, 0, a.x};
    Rational slope = (b.y - a.y) / (b.x - a.x);
    Rational intercept = a.y - slope * a.x;
    return {false, std::move(slope), std::move(intercept)};
}
// A point's parameter along its line: x, or y on a vertical line.
const Rational& lineParameter(const AffineLine& line, const Vertex& v)
{
    return line.vertical ? v.y : v.x;
}
Vertex linePoint(const AffineLine& line, const Rational& s)
{
    return line.vertical ? Vertex{line.intercept, s} : Vertex{s, line.slope * s + line.intercept};
}

// Directed edges summed per supporting line, in the line parameter: the net boundary of a set of triangles,
// independent of how it is triangulated.
using AffineLineChanges = std::map<AffineLine, std::map<Rational, int>>;

void addAffineEdge(AffineLineChanges& changes, const Vertex& a, const Vertex& b)
{
    if (a == b) return;
    const auto line = affineLine(a, b);
    auto& marks = changes[line];
    ++marks[lineParameter(line, a)];
    --marks[lineParameter(line, b)];
}
AffineLineChanges withoutCancelledMarks(AffineLineChanges changes)
{
    for (auto it = changes.begin(); it != changes.end();) {
        std::erase_if(it->second, [](const auto& change) { return change.second == 0; });
        it = it->second.empty() ? changes.erase(it) : std::next(it);
    }
    return changes;
}

// The oriented boundary defines disjoint vertical trapezoids, including on either side of a hole. Vertical
// edges only close the trapezoids at their cuts, so they are skipped.
std::vector<Triangle> triangulateAffineSlabs(const AffineLineChanges& changes, const Rational& conserved_area)
{
    struct Edge {
        AffineLine line;
        Rational begin, end;
        int sign;
    };
    std::vector<Edge> outline;
    std::set<Rational> cuts;
    for (const auto& [line, marks] : changes) {
        if (line.vertical)
            continue;
        int sign = 0;
        Rational start = 0;
        for (const auto& [x, change] : marks) {
            if (change == 0)
                continue;
            if (sign) {
                outline.push_back({line, start, x, sign});
                cuts.insert(start);
                cuts.insert(x);
            }
            sign += change;
            if (std::abs(sign) > 1)
                throw std::invalid_argument("overlapping edges in an accepted affine material region");
            start = x;
        }
        if (sign)
            throw std::invalid_argument("unclosed affine material edge");
    }
    struct Crossing {
        Rational left, right, mid_sum;
        int sign;
    };
    std::vector<Triangle> triangles;
    Rational area = 0;
    const auto append = [&](const Vertex& a, const Vertex& b, const Vertex& c) {
        const auto det = orient(a, b, c);
        if (det < 0)
            throw std::invalid_argument("crossed affine material boundary");
        if (det > 0) {
            triangles.push_back({a, b, c});
            area += det;
        }
    };
    for (auto it = cuts.begin(); it != cuts.end(); ++it) {
        const auto next = std::next(it);
        if (next == cuts.end())
            break;
        std::vector<Crossing> crossings;
        for (const auto& edge : outline) {
            if (edge.begin > *it || edge.end < *next)
                continue;
            const auto& m = edge.line.slope;
            const auto& q = edge.line.intercept;
            const Rational left = m * (*it) + q, right = m * (*next) + q;
            crossings.push_back({left, right, left + right, edge.sign});
        }
        std::sort(crossings.begin(), crossings.end(),
                  [](const Crossing& a, const Crossing& b) { return a.mid_sum < b.mid_sum; });
        if (crossings.size() % 2)
            throw std::invalid_argument("open affine material boundary");
        for (std::size_t k = 0; k < crossings.size(); k += 2) {
            const auto& lo = crossings[k];
            const auto& hi = crossings[k + 1];
            if (lo.sign != 1 || hi.sign != -1)
                throw std::invalid_argument("invalid affine material winding");
            const Vertex a{*it, lo.left}, b{*next, lo.right}, c{*next, hi.right}, d{*it, hi.left};
            append(a, b, c);
            append(a, c, d);
        }
    }
    if (triangles.empty() || area != conserved_area)
        throw std::invalid_argument("affine material partition changed the accepted area");
    return triangles;
}

// Cancel internal directed edges, including partial matches at T junctions.
std::vector<Triangle> triangulateAffineRegion(const std::vector<Triangle>& pieces)
{
    if (pieces.size() == 1) return pieces;
    AffineLineChanges changes;
    Rational area = 0;
    for (const auto& p : pieces) {
        area += orient(p[0], p[1], p[2]);
        for (std::size_t j = 0; j < 3; ++j) addAffineEdge(changes, p[j], p[(j + 1) % 3]);
    }
    return triangulateAffineSlabs(changes, area);
}

using RegionTriangles = std::map<std::uint64_t, std::vector<Triangle>>;
using DirectedEdges = std::vector<std::pair<Vertex, Vertex>>;

// One positive clipped polygon keeps the legacy fan and its cyclic anchor.
// With multiple polygons, the ordinary affine source always uses the slab rule.
bool hasInteriorSeams(const std::vector<TrajectoryPiece>& fans)
{
    return !fans.empty() && fans.front().polygon_index != fans.back().polygon_index;
}

std::vector<Triangle> triangulateRegisteredBoundary(const RepresentedCell& cell,
    const std::vector<TrajectoryPiece>& fans, DirectedEdges edges)
{
    Rational registered_area = 0;
    std::array<std::vector<Interval>, 3> facet_spans;
    std::optional<std::size_t> previous;
    for (const auto& fan : fans) {
        if (previous == fan.polygon_index) continue;
        previous = fan.polygon_index;
        const auto& polygon = cell.material.at(fan.polygon_index);
        registered_area += doubleArea(polygon);
        auto prior_mask = parentFacetMask(polygon.back());
        for (std::size_t i = 0; i < polygon.size(); ++i) {
            const auto& b = polygon[i];
            const auto mask = parentFacetMask(b);
            const auto common = prior_mask & mask;
            prior_mask = mask;
            if (!common) continue;
            const auto& a = polygon[i ? i - 1 : polygon.size() - 1];
            for (unsigned facet = 0; facet < 3; ++facet) {
                if (!(common & (1u << facet))) continue;
                const auto parameter = [facet](const Vertex& v) -> Rational {
                    if (facet == 0) return v.x;
                    if (facet == 1) return v.y;
                    return 1 - v.y;
                };
                auto lo = parameter(a), hi = parameter(b);
                if (lo > hi) return {};
                if (lo < hi) facet_spans[facet].push_back({std::move(lo), std::move(hi)});
            }
        }
    }
    for (std::size_t j = 0; j < 3; ++j) {
        auto& spans = facet_spans[j];
        std::sort(spans.begin(), spans.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (std::size_t i = 0; i < spans.size();) {
            auto span = spans[i++];
            while (i < spans.size() && spans[i].first <= span.last) {
                if (spans[i].first < span.last) return {};
                span.last = spans[i++].last;
            }
            const auto point = [j](const Rational& t) {
                return interpolate(reference[j], reference[(j + 1) % 3], t);
            };
            edges.emplace_back(point(span.first), point(span.last));
        }
    }

    // A simple directed circuit ensures all traced edges belong to one loop.
    // Holes, branched contacts and ambiguous incidences use the polygon union.
    const auto less = [](const Vertex* a, const Vertex* b) {
        return std::tie(a->x, a->y) < std::tie(b->x, b->y);
    };
    std::map<const Vertex*, const Vertex*, decltype(less)> successor(less);
    Rational boundary_area = 0;
    for (const auto& [a, b] : edges) {
        if (!successor.emplace(&a, &b).second) return {};
        boundary_area += a.x * b.y - a.y * b.x;
    }
    if (successor.empty() || boundary_area != registered_area) return {};
    const auto* first = successor.begin()->first;
    auto* vertex = first;
    for (std::size_t i = 0; i < successor.size(); ++i) {
        const auto it = successor.find(vertex);
        if (it == successor.end()) return {};
        vertex = it->second;
        if (*vertex == *first && i + 1 != successor.size()) return {};
    }
    if (*vertex != *first) return {};
    AffineLineChanges changes;
    for (const auto& [a, b] : edges) addAffineEdge(changes, a, b);
    try {
        return triangulateAffineSlabs(changes, registered_area);
    } catch (const std::invalid_argument&) {
        return {}; // The slab winding/area certificate failed. Rebuild from the original polygons.
    }
}

RegionTriangles registeredSourceTriangles(const LevelSetInterfaceDomain& domain, const RepresentedDomain& cells,
                                         const std::vector<OwnedSurfaceParent>& surfaces)
{
    std::map<std::uint64_t, DirectedEdges> edges;
    std::set<MeshIndex> parents;
    for (const auto& [local, cell] : cells) {
        if (!cell.owned || cell.fully_wet) continue;
        for (const auto& [id, fans] : cell.trajectories)
            if (hasInteriorSeams(fans)) {
                parents.insert(local);
                edges.try_emplace(id);
            }
    }
    if (edges.empty()) return {};

    // appendCell numbers fragments in order of the published surface prefix,
    // splitting at the stored exact incidence breaks. Use its negative region
    // even when independent sheets meet at the same coordinate. An untraced
    // part keeps its number and closes the exact boundary without a fragment.
    std::map<std::pair<MeshIndex, LocalIndex>, std::uint64_t> incidence;
    for (const auto& f : domain.fragments()) {
        if (!parents.contains(f.parent_cell)) continue;
        if (!f.volume_incidence || !f.volume_incidence->negative) return {};
        const auto key = std::pair{f.parent_cell, f.local_fragment_index};
        if (!incidence.emplace(key, f.volume_incidence->negative).second) return {};
    }
    for (const auto& surface : surfaces) {
        if (!parents.contains(surface.cell)) continue;
        for (const auto& [part, region] : surface.untraced)
            if (!region || !incidence.emplace(std::pair{surface.cell, part}, region).second) return {};
    }
    for (const auto& surface : surfaces) {
        if (!parents.contains(surface.cell)) continue;
        const auto& cell = cells.at(surface.cell);
        LocalIndex part = 0;
        for (std::size_t i = 0; i < surface.segments; ++i) {
            const auto& s = cell.segments[i];
            const Vertex* start = &s.a;
            const auto append = [&](const Vertex& end) {
                const auto it = incidence.find({surface.cell, part++});
                if (it == incidence.end()) return false;
                const auto region = edges.find(it->second);
                if (region != edges.end() && !(parentFacetMask(*start) & parentFacetMask(end)))
                    region->second.emplace_back(*start, end);
                incidence.erase(it);
                start = &end;
                return true;
            };
            if (const auto split = surface.breaks.find(i); split != surface.breaks.end())
                for (const auto& end : split->second)
                    if (!append(end)) return {};
            if (!append(s.b)) return {};
        }
    }
    if (!incidence.empty()) return {};

    RegionTriangles result;
    for (const auto parent : parents) {
        const auto& cell = cells.at(parent);
        for (const auto& [id, fans] : cell.trajectories) {
            const auto it = edges.find(id);
            if (it == edges.end()) continue;
            auto triangles = triangulateRegisteredBoundary(cell, fans, std::move(it->second));
            if (!triangles.empty()) result.emplace(id, std::move(triangles));
        }
    }
    return result;
}

// Use the weight of the larger-numbered endpoint to identify a point on a
// shared edge in either parent chart. Include ghost triangulations: only an
// owner emits a trajectory, but the neighbor can introduce a shared vertex.
class SharedEdgeVertices
{
  public:
    void insert(const ParentNodes& nodes, const Vertex& v)
    {
        const std::array<Rational, 3> weights{1 - v.x - v.y, v.x, v.y};
        for (std::size_t i = 0; i < 3; ++i) {
            const auto j = (i + 1) % 3;
            if (weights[(i + 2) % 3] == 0 && weights[i] > 0 && weights[j] > 0)
                points_[std::minmax(nodes[i], nodes[j])].insert(nodes[i] > nodes[j] ? weights[i]
                                                                                    : weights[j]);
        }
    }

    void packRim(const RimEdgeCharts& rim, std::vector<std::uint64_t>& words) const
    {
        for (const auto& [edge, endpoints] : rim) {
            const auto knots = points_.find(edge);
            if (knots == points_.end()) continue;
            // A record opens with a vertex identifier, so it cannot open with material_facet_record.
            if (edge.first < 0 || edge.second < 0)
                throw std::invalid_argument("material source edges require nonnegative vertex identifiers");
            words.push_back(static_cast<std::uint64_t>(edge.first));
            words.push_back(static_cast<std::uint64_t>(edge.second));
            const auto length = words.size();
            words.push_back(0);
            for (const auto& p : endpoints)
                for (const auto x : p) words.push_back(std::bit_cast<std::uint64_t>(x));
            const auto begin = words.size();
            for (const auto& t : knots->second) detail::appendPlanarRational(words, t);
            words[length] = words.size() - begin;
        }
    }

    // Merge the knot records of the rim edges. A facet record (material_facet_record and the two vertex
    // identifiers, smaller first) names a facet kept exact on both sides; report it when asked.
    void mergeRim(const RimEdgeCharts& rim, std::span<const std::uint64_t> words, ExactFacetSet* facets = nullptr)
    {
        constexpr std::size_t header = 9; // two vertex IDs, knot payload size, two ordered xyz endpoints
        while (!words.empty()) {
            if (words[0] == material_facet_record) {
                if (words.size() < 3 || words[1] > words[2])
                    throw std::invalid_argument("truncated or unordered material facet record");
                if (facets) facets->emplace(static_cast<GlobalIndex>(words[1]), static_cast<GlobalIndex>(words[2]));
                words = words.subspan(3);
                continue;
            }
            if (words.size() < header || words[2] > words.size() - header)
                throw std::invalid_argument("truncated material source edge");
            const EdgeNodes edge{static_cast<GlobalIndex>(words[0]), static_cast<GlobalIndex>(words[1])};
            auto knots = words.subspan(header, static_cast<std::size_t>(words[2]));
            const auto record_size = header + knots.size();
            const auto peer = rim.find(edge);
            if (peer != rim.end()) {
                std::size_t i = 3;
                for (const auto& p : peer->second)
                    for (const auto x : p)
                        if (x != std::bit_cast<Real>(words[i++]))
                            throw std::invalid_argument("inconsistent material edge endpoints across owners");
                auto& local = points_[edge];
                while (!knots.empty()) local.insert(detail::readPlanarRational(knots));
            }
            words = words.subspan(record_size);
        }
    }

    void append(const ParentNodes& nodes, std::vector<Vertex>& vertices) const
    {
        for (std::size_t i = 0; i < 3; ++i) {
            const auto j = (i + 1) % 3;
            const auto edge = points_.find(std::minmax(nodes[i], nodes[j]));
            if (edge == points_.end())
                continue;
            for (const auto& t : edge->second)
                vertices.push_back(
                    interpolate(reference[i], reference[j], nodes[i] < nodes[j] ? t : Rational(1 - t)));
        }
    }

  private:
    std::map<EdgeNodes, std::set<Rational>> points_;
};

struct ContinuationInterval {
    std::vector<PlanarMaterialSourceId>* origins;
    Real stage, tail;
    Rational ratio;
    std::set<PlanarMaterialSourceId>* folded; // the donors whose continued maps fold
};

std::vector<PlanarMaterialTriangle> traceMaterialVertices(const LevelSetInterfaceDomain& accepted,
                                                          const assembly::IMeshAccess& mesh,
                                                          const PlanarMaterialPositionMap& map,
                                                          const RepresentedDomain* represented,
                                                          const PlanarMaterialP1Displacement& p1 = {},
                                                          const ContinuationInterval* continuation = nullptr,
                                                          RegionTriangles* fresh_regions = nullptr)
{
    if ((!map && !p1 && !continuation) || mesh.dimension() != 2 ||
        accepted.request().frame != geometry::CutGeometryFrame::Reference ||
        (mesh.parallelSize() > 1 && !mesh.globalCellIdsAvailable())) {
        throw std::invalid_argument("invalid accepted planar material geometry or position map");
    }
    const auto& req = accepted.request();
    if (mesh.revisionTrackingAvailable() && (req.mesh_geometry_revision != mesh.geometryRevision() ||
                                             req.mesh_topology_revision != mesh.topologyRevision() ||
                                             req.ownership_revision != mesh.ownershipRevision()))
        throw std::invalid_argument("stale accepted planar material mesh revision");
    const auto is_owned = [&](const auto& item) {
        if ((item.parent_cell_global_id != INVALID_GLOBAL_INDEX &&
             item.parent_cell_global_id != mesh.getCellGlobalId(item.parent_cell)) ||
            (item.owner_rank >= 0 && item.owner_rank != mesh.getCellOwnerRank(item.parent_cell)) ||
            (mesh.parallelSize() > 1 &&
             (item.parent_cell_global_id == INVALID_GLOBAL_INDEX || item.owner_rank < 0))) {
            throw std::invalid_argument("accepted planar material has stale parent or ownership identity");
        }
        return mesh.isOwnedCell(item.parent_cell);
    };
    const auto initial = represented ? std::map<MeshIndex, LinearSeed>{} : linearSeeds(accepted, mesh);
    std::map<MeshIndex, std::vector<Segment>> surfaces;
    for (std::size_t i = 0; i < accepted.fragments().size(); ++i) {
        const auto& f = accepted.fragments()[i];
        if (!f.active() || !is_owned(f) || represented)
            continue;
        if (f.kind != CutInterfaceFragmentKind::Segment || f.vertices.size() != 2) {
            throw std::invalid_argument("planar material transport requires oriented segment sources");
        }
        const auto id = f.stable_id;
        if (!id)
            throw std::invalid_argument("planar material source edge has no identity");
        const auto seed = initial.find(f.parent_cell);
        surfaces[f.parent_cell].push_back(
            seed == initial.end()
                ? Segment{exact(f.vertices[0].parent_coordinate), exact(f.vertices[1].parent_coordinate), id}
                : seed->second.surface);
    }
    std::map<MeshIndex, ParentNodes> parent_nodes;
    std::map<std::uint64_t, std::vector<Triangle>> region_triangles;
    std::map<std::uint64_t, std::vector<std::size_t>> pullbacks;
    SharedEdgeVertices face_vertices;
    for (const auto& r : accepted.volumeRegions()) {
        if (!r.active() || r.side != Side::Negative)
            continue;
        const bool owned = is_owned(r);
        // Only owners emit P1 sources; the collective rim exchange supplies remote knots.
        if (fresh_regions && !owned) continue;
        auto [parent, inserted] = parent_nodes.try_emplace(r.parent_cell);
        if (inserted) {
            std::vector<GlobalIndex> nodes;
            mesh.getCellNodes(r.parent_cell, nodes);
            if (mesh.getCellType(r.parent_cell) != ElementType::Triangle3 || nodes.size() != 3)
                throw std::invalid_argument("planar material source requires a fixed Triangle3 parent");
            std::copy(nodes.begin(), nodes.end(), parent->second.begin());
        }
        const auto seed = initial.find(r.parent_cell);
        std::vector<Triangle> triangles;
        if (fresh_regions && r.full_cell_equivalent) {
            triangles.push_back(reference);
        } else if (fresh_regions && fresh_regions->contains(r.stable_id)) {
            triangles = std::move(fresh_regions->at(r.stable_id));
        } else {
            triangles = (seed == initial.end() || r.full_cell_equivalent)
                            ? acceptedTriangles(r, represented ? &represented->at(r.parent_cell) : nullptr,
                                                continuation && is_owned(r) ? &pullbacks[r.stable_id] : nullptr)
                            : seed->second.triangles;
            if (triangles.empty()) throw std::invalid_argument("initial material has no positive-area source");
            if (p1) triangles = r.full_cell_equivalent ? std::vector<Triangle>{reference}
                                                       : triangulateAffineRegion(triangles);
        }
        if (!p1 && !continuation) {
            for (const auto& t : triangles)
                for (const auto& v : t)
                    face_vertices.insert(parent->second, v);
        }
        if (!region_triangles.emplace(r.stable_id, std::move(triangles)).second)
            throw std::invalid_argument("duplicate accepted planar material region identity");
    }
    std::vector<PlanarMaterialTriangle> result;
    for (const auto& r : accepted.volumeRegions()) {
        if (!r.active() || r.side != Side::Negative || !is_owned(r))
            continue;
        std::vector<Point> nodes;
        mesh.getCellCoordinates(r.parent_cell, nodes);
        if (mesh.getCellType(r.parent_cell) != ElementType::Triangle3 || nodes.size() != 3) {
            throw std::invalid_argument("planar material source requires a fixed Triangle3 parent");
        }
        const auto physical = exactTriangle({nodes[0], nodes[1], nodes[2]});
        const auto* cell = represented ? &represented->at(r.parent_cell) : nullptr;
        const auto& surface = cell ? cell->segments : surfaces[r.parent_cell];
        const auto& triangles = region_triangles.at(r.stable_id);
        std::vector<Vertex> neighbors;
        std::optional<Triangle> displacement;
        if (p1) {
            const auto field = p1(r);
            if (field[0][2] != 0)
                throw std::invalid_argument("planar P1 displacement leaves the mesh plane");
            displacement = exactTriangle(field);
        } else if (!continuation) {
            face_vertices.append(parent_nodes.at(r.parent_cell), neighbors);
            for (const auto& t : triangles)
                neighbors.insert(neighbors.end(), t.begin(), t.end());
        }
        std::map<std::pair<Point, Point>, Point> saved_vertices;
        LocalIndex source_simplex = 0;
        const StagePullback* pullback = nullptr;
        const auto append = [&](const Triangle& vertices, std::array<std::uint64_t, 3> tags) {
            PlanarMaterialTriangle destination;
            destination.source_parent_global_id = mesh.getCellGlobalId(r.parent_cell);
            destination.source_region = r.stable_id;
            destination.source_simplex = source_simplex++;
            destination.interface_edges = tags;
            Triangle exact_departure, exact_image;
            std::optional<QuadraticMotion> tail;
            if (pullback && pullback->motion) {
                if (continuation->stage != pullback->motion->elapsed)
                    throw std::invalid_argument("material continuation does not match the velocity stage");
                if (continuation->tail > 0) tail = QuadraticMotion{{}, continuation->tail};
            }
            for (std::size_t j = 0; j < 3; ++j) {
                const auto xi = referencePoint(vertices[j]);
                exact_departure[j] = affinePoint(physical, vertices[j]);
                auto x = rounded(exact_departure[j]);
                x[2] = nodes[0][2];
                destination.source_coordinates[j] = xi;
                destination.departure[j] = x;
                if (displacement || pullback) {
                    if (pullback) {
                        const auto local = inversePoint(pullback->image_in_parent, vertices[j]);
                        const auto old = affinePoint(pullback->old_physical, local);
                        const auto& ratio = continuation->ratio;
                        exact_image[j] = interpolate(old, exact_departure[j], ratio);
                        if (tail) {
                            const auto k = affinePoint(pullback->motion->k, local);
                            const Rational rest = ratio - 1;
                            exact_image[j].x += ratio * rest * k.x;
                            exact_image[j].y += ratio * rest * k.y;
                            tail->k[j] = {rest * rest * k.x, rest * rest * k.y};
                        }
                    } else {
                        const auto dx = affinePoint(*displacement, vertices[j]);
                        exact_image[j] = {exact_departure[j].x + dx.x, exact_departure[j].y + dx.y};
                    }
                    destination.arrival[j] = rounded(exact_image[j]);
                    destination.arrival[j][2] = x[2];
                } else {
                    auto [it, inserted] = saved_vertices.try_emplace(std::pair{xi, x});
                    if (inserted)
                        it->second = map(r, xi, x);
                    destination.arrival[j] = it->second;
                }
            }
            // A continued map is checked over its own interval before any build reads it.
            if (pullback && !keepsOrientation(exact_departure, exact_image, tail ? tail->k : Triangle{})) {
                continuation->folded->insert(pullback->source);
                return;
            }
            retainChart(destination, vertices, exact_departure, (displacement || pullback) ? &exact_image : nullptr,
                        tail ? &*tail : nullptr);
            if (continuation && continuation->origins) continuation->origins->push_back(pullback->source);
            result.push_back(destination);
        };
        for (std::size_t j = 0; j < triangles.size(); ++j) {
            if (continuation)
                pullback = &cell->stage_pullbacks.at(pullbacks.at(r.stable_id).at(j));
            const auto& triangle = triangles[j];
            emitSourceTriangles(triangle, sourceEdges(triangle, surface, neighbors), append);
        }
    }
    return result;
}
} // namespace

std::vector<PlanarMaterialTriangle> mapPlanarMaterialVertices(const LevelSetInterfaceDomain& accepted,
                                                              const assembly::IMeshAccess& mesh,
                                                              const PlanarMaterialPositionMap& map)
{
    if (accepted.request().implicit_quadrature_backend == "PlanarMaterial")
        throw std::invalid_argument("use the carried cut to trace its exact material geometry");
    return traceMaterialVertices(accepted, mesh, map, nullptr);
}

std::vector<PlanarMaterialTriangle> PlanarMaterialCut::mapVertices(const assembly::IMeshAccess& mesh,
                                                                   const PlanarMaterialPositionMap& map) const
{
    return traceMaterialVertices(domain, mesh, map, &geometry_->cells);
}

std::vector<PlanarMaterialTriangle>
PlanarMaterialCut::mapP1Displacement(const assembly::IMeshAccess& mesh,
                                     const PlanarMaterialP1Displacement& displacement) const
{
    return traceMaterialVertices(domain, mesh, {}, &geometry_->cells, displacement);
}

namespace
{
// The representable form of the material each interval departs from. Its exact vertices are moved onto
// machine numbers and exact facet incidence, parent by parent, so the length of the exact coordinates no
// longer grows from one interval to the next. Every rule reads one parent's exact triangles, its physical
// corners and the facets kept exact on both sides, never a numbering, a rank or a halo:
//   V1 a background corner is kept;
//   V2 a point of one facet stays on it, at its facet parameter rounded to the grid 2^-52, which is symmetric
//      under reversal, so both incident parents give the same point; within the capture distance of a
//      corner it is that corner; on a facet kept exact it is kept;
//   V4 a point strictly inside one straight run of one region's boundary follows the represented run, at its
//      run parameter rounded to the same grid;
//   V3 any other point goes to its nearest machine-number position. Within the capture distance of a facet
//      it is captured onto it instead: into the represented point of a neighbour on that facet when one is
//      that close, else into the corner of two such facets, else to its foot on the facet.
// The first rule that applies is used, in the order V1, V2, V4, V3. A parent is then checked exactly: I0
// every point lies in it; I1 each region is a valid triangulation of its represented boundary; I2 the
// contacts of each region with each facet are the facet images of its exact contacts; I3 no two regions
// join; I4 no region vanishes. A parent that fails keeps its interior exact (level 1); one that still fails
// keeps all of its exact geometry and asks for its facets to be kept exact on both sides (level 2).
struct SourcePiece {
    Triangle vertices;
    std::array<std::uint64_t, 3> tags;
};
using RegionPieces = std::map<std::uint64_t, std::vector<SourcePiece>>;

struct VertexOrder {
    bool operator()(const Vertex& a, const Vertex& b) const { return std::tie(a.x, a.y) < std::tie(b.x, b.y); }
};
using VertexMap = std::map<Vertex, Vertex, VertexOrder>;

// Facet j joins the reference corners j and j + 1; it is the zero set of barycentric weight (j + 2) % 3.
std::array<Rational, 3> barycentric(const Vertex& v)
{
    return {1 - v.x - v.y, v.x, v.y};
}
constexpr std::size_t facetWeight(std::size_t facet)
{
    return (facet + 2) % 3;
}
// The parameter of a point of facet j, from corner j toward corner j + 1.
Rational facetParameter(const Vertex& v, std::size_t facet)
{
    return facet == 0 ? v.x : (facet == 1 ? v.y : Rational(1 - v.y));
}
bool insideParent(const Vertex& v)
{
    return v.x >= 0 && v.y >= 0 && v.x + v.y <= 1;
}

// The nearest multiple of 2^-52 to t in [0, 1], ties to even. The grid and the tie rule are symmetric under
// t -> 1 - t, so a facet point or a run point is the same measured from either end.
Rational onRepresentableGrid(const Rational& t)
{
    const Integer unit = Integer(1) << (std::numeric_limits<Real>::digits - 1);
    Integer quotient, remainder;
    boost::multiprecision::divide_qr(Integer(numerator(t) * unit), denominator(t), quotient, remainder);
    const Integer twice = 2 * remainder;
    if (twice > denominator(t) || (twice == denominator(t) && (quotient & 1) != 0)) ++quotient;
    return Rational(quotient, unit);
}

// V2 for a point of an unmarked facet.
Vertex facetRepresentation(const Vertex& v, std::size_t facet, const Rational& capture)
{
    const auto t = onRepresentableGrid(facetParameter(v, facet));
    if (t < capture) return reference[facet];
    if (1 - t < capture) return reference[(facet + 1) % 3];
    return interpolate(reference[facet], reference[(facet + 1) % 3], t);
}

bool facetMarked(const ParentNodes& nodes, std::size_t facet, const ExactFacetSet& marks)
{
    return marks.contains(std::minmax(nodes[facet], nodes[(facet + 1) % 3]));
}

struct BoundaryPiece {
    Vertex a, b;
    std::uint64_t tag;
};
struct BoundaryRun {
    Vertex first, last; // in increasing line parameter
    std::vector<Vertex> inner;
};
struct NetBoundary {
    std::vector<BoundaryPiece> pieces; // cut at every edge end on its supporting line
    std::vector<BoundaryRun> runs;     // maximal straight pieces of one orientation
};

// The net oriented boundary of positive triangles: every part of an edge that no opposite edge covers,
// with that edge's interface tag. Two triangles that cover one side of an edge overlap, which throws.
NetBoundary netBoundary(const std::vector<SourcePiece>& triangles)
{
    struct Covering {
        Rational lo, hi;
        int sign;
        std::uint64_t tag;
    };
    std::map<AffineLine, std::vector<Covering>> lines;
    for (const auto& t : triangles)
        for (std::size_t i = 0; i < 3; ++i) {
            const auto& a = t.vertices[i];
            const auto& b = t.vertices[(i + 1) % 3];
            if (a == b) continue;
            const auto line = affineLine(a, b);
            const Rational s = lineParameter(line, a), e = lineParameter(line, b);
            lines[line].push_back(s < e ? Covering{s, e, 1, t.tags[i]} : Covering{e, s, -1, t.tags[i]});
        }
    NetBoundary result;
    for (const auto& [line, coverings] : lines) {
        std::set<Rational> cuts;
        for (const auto& c : coverings) {
            cuts.insert(c.lo);
            cuts.insert(c.hi);
        }
        std::optional<BoundaryRun> run;
        int run_sign = 0;
        for (auto it = cuts.begin(), next = std::next(it); next != cuts.end(); it = next++) {
            int net = 0;
            for (const auto& c : coverings)
                if (c.lo <= *it && *next <= c.hi) net += c.sign;
            if (net == 0) {
                if (run) result.runs.push_back(std::move(*run));
                run.reset();
                continue;
            }
            std::size_t covering = 0;
            std::uint64_t tag = 0;
            for (const auto& c : coverings)
                if (c.sign == net && c.lo <= *it && *next <= c.hi) {
                    ++covering;
                    tag = c.tag;
                }
            if ((net != 1 && net != -1) || covering != 1)
                throw std::invalid_argument("overlapping planar material triangles");
            auto lo = linePoint(line, *it), hi = linePoint(line, *next);
            result.pieces.push_back(net > 0 ? BoundaryPiece{lo, hi, tag} : BoundaryPiece{hi, lo, tag});
            if (run && run_sign == net && run->last == lo) {
                run->inner.push_back(std::move(lo));
                run->last = std::move(hi);
            } else {
                if (run) result.runs.push_back(std::move(*run));
                run = BoundaryRun{std::move(lo), std::move(hi), {}};
                run_sign = net;
            }
        }
        if (run) result.runs.push_back(std::move(*run));
    }
    return result;
}

struct FacetContact {
    std::uint64_t tag;
    Rational first, last;
    friend bool operator==(const FacetContact&, const FacetContact&) = default;
};
using FacetContacts = std::array<std::vector<FacetContact>, 3>;

// The intervals of each facet that boundary pieces lying along it cover, in its facet parameter, merged per
// tag. With an image, the piece ends are mapped first: the facet images of the contacts.
FacetContacts representedFacetContacts(const std::vector<BoundaryPiece>& pieces, const VertexMap* image)
{
    FacetContacts contacts;
    for (const auto& p : pieces) {
        const unsigned common = static_cast<unsigned>(parentFacetMask(p.a)) & static_cast<unsigned>(parentFacetMask(p.b));
        for (std::size_t facet = 0; facet < 3; ++facet) {
            if (!((common >> facet) & 1u)) continue;
            const auto& a = image ? image->at(p.a) : p.a;
            const auto& b = image ? image->at(p.b) : p.b;
            auto s = facetParameter(a, facet), e = facetParameter(b, facet);
            if (s == e) continue;
            if (e < s) std::swap(s, e);
            contacts[facet].push_back({p.tag, std::move(s), std::move(e)});
        }
    }
    for (auto& list : contacts) {
        std::sort(list.begin(), list.end(), [](const auto& l, const auto& r) {
            return std::tie(l.first, l.last, l.tag) < std::tie(r.first, r.last, r.tag);
        });
        std::vector<FacetContact> merged;
        for (auto& c : list) {
            if (!merged.empty() && merged.back().tag == c.tag && merged.back().last == c.first)
                merged.back().last = std::move(c.last);
            else
                merged.push_back(std::move(c));
        }
        list = std::move(merged);
    }
    return contacts;
}

// The exact and represented triangles of one owned parent, region by region.
struct RepresentablePartition {
    ParentNodes nodes;
    Triangle physical;
    RegionPieces exact, represented;
    std::map<std::uint64_t, NetBoundary> outline; // of each exact region
    unsigned level{};
};

// The images of the vertices of a parent's exact triangles: every rule at level 0, corners and facets only
// at level 1 (the interior stays exact).
VertexMap representableVertices(const RepresentablePartition& parent, unsigned level, const ExactFacetSet& marks,
                                const Rational& capture)
{
    std::map<Vertex, std::set<Vertex, VertexOrder>, VertexOrder> neighbours;
    std::map<Vertex, std::set<std::uint64_t>, VertexOrder> regions;
    for (const auto& [id, pieces] : parent.exact)
        for (const auto& t : pieces)
            for (std::size_t i = 0; i < 3; ++i) {
                regions[t.vertices[i]].insert(id);
                auto& n = neighbours[t.vertices[i]];
                n.insert(t.vertices[(i + 1) % 3]);
                n.insert(t.vertices[(i + 2) % 3]);
            }
    VertexMap image;
    std::vector<const Vertex*> interior;
    for (const auto& [v, ids] : regions) {
        const auto w = barycentric(v);
        const int zeros = (w[0] == 0) + (w[1] == 0) + (w[2] == 0);
        if (zeros >= 2) {
            image.emplace(v, v); // V1
        } else if (zeros == 1) {
            std::size_t facet = 0;
            while (w[facetWeight(facet)] != 0) ++facet;
            image.emplace(v, facetMarked(parent.nodes, facet, marks) ? v : facetRepresentation(v, facet, capture));
        } else if (level > 0) {
            image.emplace(v, v);
        } else {
            interior.push_back(&v);
        }
    }
    if (interior.empty()) return image;

    // A point strictly inside one run of one region, and nowhere a run end, follows that run (V4).
    std::map<Vertex, unsigned, VertexOrder> ends, inner;
    std::map<Vertex, const BoundaryRun*, VertexOrder> run_of;
    for (const auto& [id, boundary] : parent.outline)
        for (const auto& run : boundary.runs) {
            ++ends[run.first];
            ++ends[run.last];
            for (const auto& v : run.inner) {
                ++inner[v];
                run_of[v] = &run;
            }
        }
    const auto follows_run = [&](const Vertex& v) {
        const auto it = inner.find(v);
        return it != inner.end() && it->second == 1 && !ends.contains(v) && regions.at(v).size() == 1;
    };

    // V3, with capture onto an unmarked facet. A captured vertex merges into a neighbour whose represented point
    // lies on that facet: a facet point, a corner, or a vertex captured before it. Vertices nearer their facet are
    // captured first, so a chain of near-facet vertices follows its first link. A neighbour joined by an edge of the
    // region's boundary (a trace) is preferred, so that edge collapses instead of being laid along the facet.
    std::map<Vertex, std::set<Vertex, VertexOrder>, VertexOrder> along_boundary;
    for (const auto& [id, boundary] : parent.outline)
        for (const auto& p : boundary.pieces) {
            along_boundary[p.a].insert(p.b);
            along_boundary[p.b].insert(p.a);
        }
    const Rational twice = 2 * capture;
    const auto physical_less = [&](const Vertex& a, const Vertex& b) {
        const auto pa = affinePoint(parent.physical, a), pb = affinePoint(parent.physical, b);
        return std::tie(pa.x, pa.y) < std::tie(pb.x, pb.y);
    };
    struct NearFacet {
        const Vertex* v;
        Rational weight;
    };
    std::vector<NearFacet> near_facets;
    const auto machine_or_captured = [&](const Vertex& v, bool deferred) -> std::optional<Vertex> {
        const auto w = barycentric(v);
        std::array<bool, 3> near{};
        std::size_t count = 0, facet = 0;
        for (std::size_t f = 0; f < 3; ++f) {
            near[f] = w[facetWeight(f)] < capture;
            if (!near[f]) continue;
            if (facetMarked(parent.nodes, f, marks)) return v; // no capture onto a facet kept exact
            if (count++ == 0 || w[facetWeight(f)] < w[facetWeight(facet)]) facet = f;
        }
        if (count == 0) {
            const auto xi = inversePoint(parent.physical, exact(rounded(affinePoint(parent.physical, v))));
            return insideParent(xi) ? xi : v;
        }
        if (!deferred) {
            near_facets.push_back({&v, w[facetWeight(facet)]});
            return std::nullopt;
        }
        // Merge into the nearest such neighbour, a boundary neighbour first. A tie of the two smallest weights is
        // a corner.
        bool tied = false;
        for (std::size_t f = 0; f < 3; ++f)
            tied |= f != facet && near[f] && w[facetWeight(f)] == w[facetWeight(facet)];
        if (!tied) {
            const Vertex* best = nullptr;
            Rational best_distance;
            bool best_on_boundary = false;
            const auto boundary = along_boundary.find(v);
            for (const auto& u : neighbours.at(v)) {
                const auto mapped = image.find(u);
                if (mapped == image.end() || barycentric(mapped->second)[facetWeight(facet)] != 0) continue;
                // The largest difference of the barycentric weights: exact, and within a factor sqrt(2) of the
                // reference distance either way (|dw|_inf <= |dxi|_1 <= sqrt(2) |dxi|_2 <= 2 |dw|_inf).
                const auto wu = barycentric(u);
                Rational distance = 0;
                for (std::size_t i = 0; i < 3; ++i) distance = std::max(distance, Rational(abs(wu[i] - w[i])));
                if (!(distance < twice)) continue;
                const bool on_boundary = boundary != along_boundary.end() && boundary->second.contains(u);
                if (!best || (on_boundary && !best_on_boundary) ||
                    (on_boundary == best_on_boundary &&
                     (distance < best_distance ||
                      (distance == best_distance && physical_less(mapped->second, image.at(*best)))))) {
                    best = &u;
                    best_distance = std::move(distance);
                    best_on_boundary = on_boundary;
                }
            }
            if (best) return image.at(*best);
        }
        if (count >= 2)
            for (std::size_t corner = 0; corner < 3; ++corner)
                if (near[corner] && near[(corner + 2) % 3]) return reference[corner];
        auto foot = w;
        foot[facetWeight(facet)] = 0;
        const Rational sum = foot[0] + foot[1] + foot[2];
        return facetRepresentation(Vertex{foot[1] / sum, foot[2] / sum}, facet, capture);
    };
    for (const auto* v : interior)
        if (!follows_run(*v))
            if (auto x = machine_or_captured(*v, false)) image.emplace(*v, std::move(*x));
    std::sort(near_facets.begin(), near_facets.end(), [&](const NearFacet& a, const NearFacet& b) {
        if (a.weight != b.weight) return a.weight < b.weight;
        return physical_less(*a.v, *b.v);
    });
    for (const auto& n : near_facets) image.emplace(*n.v, *machine_or_captured(*n.v, true));
    for (const auto* v : interior) {
        if (!follows_run(*v)) continue;
        const auto& run = *run_of.at(*v);
        const auto line = affineLine(run.first, run.last);
        const auto& start = lineParameter(line, run.first);
        const Rational s = (lineParameter(line, *v) - start) / (lineParameter(line, run.last) - start);
        image.emplace(*v, interpolate(image.at(run.first), image.at(run.last), onRepresentableGrid(s)));
    }
    return image;
}

// I0, I2 and I3 for a candidate representation of a parent (I1 and I4 hold by construction of each region).
bool representationHolds(const RepresentablePartition& parent, const RegionPieces& represented,
                         const VertexMap& image)
{
    for (const auto& [id, pieces] : represented)
        for (const auto& t : pieces)
            if (!std::all_of(t.vertices.begin(), t.vertices.end(), insideParent)) return false;
    for (const auto& [id, pieces] : represented)
        if (representedFacetContacts(netBoundary(pieces).pieces, nullptr) !=
            representedFacetContacts(parent.outline.at(id).pieces, &image))
            return false;
    if (represented.size() < 2) return true;
    std::vector<std::uint64_t> owners;
    std::vector<Polygon> polygons;
    for (const auto& [id, pieces] : represented)
        for (const auto& t : pieces) {
            owners.push_back(id);
            polygons.emplace_back(t.vertices.begin(), t.vertices.end());
        }
    std::vector<PreparedPolygon> prepared;
    prepared.reserve(polygons.size());
    for (const auto& p : polygons) prepared.emplace_back(p);
    for (std::size_t i = 0; i < polygons.size(); ++i)
        for (std::size_t j = i + 1; j < polygons.size(); ++j)
            if (owners[i] != owners[j] && !separated(prepared[i].box, prepared[j].box) &&
                !intersect(polygons[i], polygons[j]).empty())
                return false;
    for (const auto& group : components(prepared))
        for (const auto k : group)
            if (owners[k] != owners[group.front()]) return false;
    return true;
}

// The representation of a parent at one level, or nothing when a check fails.
std::optional<RegionPieces> representAt(const RepresentablePartition& parent, unsigned level,
                                        const ExactFacetSet& marks, const Rational& capture)
{
    const auto image = representableVertices(parent, level, marks, capture);
    if (std::all_of(image.begin(), image.end(), [](const auto& entry) { return entry.first == entry.second; }))
        return parent.exact;
    RegionPieces result;
    try {
        for (const auto& [id, pieces] : parent.exact) {
            AffineLineChanges changes;
            Rational area = 0;
            std::vector<Segment> traces;
            for (const auto& p : parent.outline.at(id).pieces) {
                const auto& a = image.at(p.a);
                const auto& b = image.at(p.b);
                if (a == b) continue;
                addAffineEdge(changes, a, b);
                area += a.x * b.y - a.y * b.x;
                if (p.tag) traces.push_back({a, b, p.tag});
            }
            // The certificate of the represented boundary: winding, no crossing, the area it encloses (I1);
            // an empty region throws (I4).
            auto triangles = triangulateAffineSlabs(changes, area);
            // Keep the exact triangulation, mapped vertex by vertex, where its directed edges sum to the same
            // marks as that boundary on every supporting line.
            std::vector<Triangle> mapped;
            AffineLineChanges tiled;
            bool tiles = true;
            for (const auto& t : pieces) {
                const Triangle r{image.at(t.vertices[0]), image.at(t.vertices[1]), image.at(t.vertices[2])};
                const auto det = orient(r[0], r[1], r[2]);
                if (det < 0) {
                    tiles = false;
                    break;
                }
                if (det == 0) continue;
                for (std::size_t j = 0; j < 3; ++j) addAffineEdge(tiled, r[j], r[(j + 1) % 3]);
                mapped.push_back(r);
            }
            if (tiles && withoutCancelledMarks(std::move(tiled)) == withoutCancelledMarks(std::move(changes)))
                triangles = std::move(mapped);
            // The interface tags follow the represented traces (a collapsed trace leaves none).
            auto& out = result[id];
            for (const auto& t : triangles)
                emitSourceTriangles(t, sourceEdges(t, traces, {}),
                                    [&](const Triangle& v, const std::array<std::uint64_t, 3>& tags) {
                                        out.push_back({v, tags});
                                    });
        }
        if (!representationHolds(parent, result, image)) return std::nullopt;
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
    return result;
}

void representParent(RepresentablePartition& parent, const ExactFacetSet& marks, const Rational& capture)
{
    try {
        if (parent.outline.empty())
            for (const auto& [id, pieces] : parent.exact) parent.outline.emplace(id, netBoundary(pieces));
        for (unsigned level = 0; level < 2; ++level)
            if (auto pieces = representAt(parent, level, marks, capture)) {
                parent.represented = std::move(*pieces);
                parent.level = level;
                return;
            }
    } catch (const std::invalid_argument&) {
        parent.outline.clear();
    }
    parent.represented = parent.exact;
    parent.level = 2;
}

// The facets that hold a vertex of the parent's exact triangles (a corner lies on two).
ExactFacetSet touchedFacets(const RepresentablePartition& parent)
{
    ExactFacetSet facets;
    for (const auto& [id, pieces] : parent.exact)
        for (const auto& t : pieces)
            for (const auto& v : t.vertices) {
                const auto w = barycentric(v);
                for (std::size_t f = 0; f < 3; ++f)
                    if (w[facetWeight(f)] == 0) facets.insert(std::minmax(parent.nodes[f], parent.nodes[(f + 1) % 3]));
            }
    return facets;
}
} // namespace

namespace detail
{
struct PlanarMaterialSourcePartition {
    using Piece = SourcePiece;
    struct Region {
        GlobalIndex parent;
        ParentNodes nodes;
        Triangle physical;
        Real elevation;
        std::vector<Piece> pieces;
        std::vector<Vertex> knots;
    };
    std::map<std::uint64_t, Region> regions;
    SharedEdgeVertices faces;
    RimEdgeCharts rim;
    // Each owned parent's exact and represented triangles, by global identifier; the facets kept exact on
    // both sides (the marks of the gathers so far); the capture distance (the cut request's tolerance).
    std::map<GlobalIndex, RepresentablePartition> parents;
    ExactFacetSet exact_facets;
    Rational capture;
};
} // namespace detail

namespace
{
// The represented triangles of every owned parent enter their regions, their vertices the region knots and
// their facet edges the face knots, all from empty sets. The rim knots follow, then one facet record for each
// facet that a parent kept exact touches and that is not yet kept exact on both sides.
void stageRepresentedSources(detail::PlanarMaterialSourcePartition& partition, std::vector<std::uint64_t>& words)
{
    partition.faces = SharedEdgeVertices{};
    for (auto& [id, region] : partition.regions) {
        region.pieces.clear();
        region.knots.clear();
    }
    ExactFacetSet requested;
    for (const auto& [global, parent] : partition.parents) {
        for (const auto& [id, pieces] : parent.represented) {
            auto& region = partition.regions.at(id);
            for (const auto& piece : pieces) {
                const auto& xi = piece.vertices;
                region.knots.insert(region.knots.end(), xi.begin(), xi.end());
                for (std::size_t i = 0; i < 3; ++i) {
                    const auto& a = xi[i];
                    const auto& b = xi[(i + 1) % 3];
                    // A lone vertex touching a different support contributes no face interval.
                    if (parentFacetMask(a) & parentFacetMask(b)) {
                        partition.faces.insert(region.nodes, a);
                        partition.faces.insert(region.nodes, b);
                    }
                }
                region.pieces.push_back(piece);
            }
        }
        if (parent.level == 2)
            for (const auto& facet : touchedFacets(parent))
                if (!partition.exact_facets.contains(facet)) requested.insert(facet);
    }
    partition.faces.packRim(partition.rim, words);
    for (const auto& [lo, hi] : requested)
        words.insert(words.end(), {material_facet_record, static_cast<std::uint64_t>(lo), static_cast<std::uint64_t>(hi)});
}
} // namespace

bool detail::PlanarMaterialCutBuilder::hasSourceInteriorSeams(const PlanarMaterialCut& cut)
{
    if (!cut.matchesTrajectoryDomain(cut.domain))
        throw std::invalid_argument("conforming sources require the registered material domain");
    for (const auto& [parent, cell] : cut.geometry_->cells)
        if (cell.owned && !cell.fully_wet)
            for (const auto& [id, fans] : cell.trajectories)
                if (hasInteriorSeams(fans)) return true;
    return false;
}

std::vector<std::uint64_t> detail::PlanarMaterialCutBuilder::sourceCoverageWords(const PlanarMaterialCut& cut,
                                                                                 std::span<int> counts)
{
    std::fill(counts.begin(), counts.end(), 0);
    std::map<std::pair<int, PlanarMaterialSourceId>, Rational> fractions;
    const auto& geometry = *cut.geometry_;
    for (const auto& [local, cell] : geometry.cells) {
        if (!cell.owned) continue;
        for (const auto& [region, fans] : cell.trajectories) {
            std::optional<std::size_t> previous;
            for (const auto& fan : fans) {
                if (previous == fan.polygon_index) continue;
                previous = fan.polygon_index;
                const auto& overlap = geometry.registered_overlaps.at(fan.overlap_index);
                const auto& pullback = cell.stage_pullbacks.at(fan.polygon_index);
                if (pullback.publisher < 0 || static_cast<std::size_t>(pullback.publisher) >= counts.size())
                    throw std::invalid_argument("missing original material source publisher");
                auto& fraction = fractions[{pullback.publisher,
                    {overlap.source_parent_global_id, overlap.source_region, overlap.source_simplex}}];
                const auto& polygon = cell.material.at(fan.polygon_index);
                const auto& image = pullback.image_in_parent;
                if (polygon.size() == 3 && std::all_of(image.begin(), image.end(), [&](const Vertex& p) {
                        return std::find(polygon.begin(), polygon.end(), p) != polygon.end();
                    })) {
                    fraction += 1;
                } else {
                    fraction += doubleArea(polygon) / abs(orient(image[0], image[1], image[2]));
                }
            }
        }
    }
    std::vector<std::uint64_t> words;
    for (const auto& [destination, fraction] : fractions) {
        const auto& [publisher, id] = destination;
        const auto start = words.size();
        words.insert(words.end(), {static_cast<std::uint64_t>(id.parent), id.region,
                                   static_cast<std::uint64_t>(id.simplex), 0});
        if (fraction != 1) { // Whole images need no rational payload.
            appendPlanarRational(words, fraction);
            words[start + 3] = words.size() - start - 4;
        }
        if (words.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::length_error("material source coverage exceeds MPI count range");
        counts[publisher] += static_cast<int>(words.size() - start);
    }
    return words;
}

bool detail::PlanarMaterialCutBuilder::ownedSourcesFullyCovered(const PlanarMaterialCut& cut,
                                                               std::span<const std::uint64_t> words)
{
    const auto& owned = cut.geometry_->owned_sources;
    std::map<PlanarMaterialSourceId, Rational> fractions;
    while (!words.empty()) {
        if (words.size() < 4 || words[3] > words.size() - 4)
            throw std::invalid_argument("truncated material source coverage");
        const PlanarMaterialSourceId id{static_cast<GlobalIndex>(words[0]), words[1], static_cast<LocalIndex>(words[2])};
        auto payload = words.subspan(4, words[3]);
        words = words.subspan(4 + payload.size());
        if (!owned.contains(id)) return false;
        if (payload.empty()) {
            fractions[id] += 1;
        } else {
            fractions[id] += readPlanarRational(payload);
            if (!payload.empty()) throw std::invalid_argument("trailing material source coverage");
        }
    }
    // Missing records include entire material charts lying outside the receiving mesh.
    return fractions.size() == owned.size() && std::all_of(fractions.begin(), fractions.end(),
                                                           [](const auto& entry) { return entry.second == 1; });
}

std::shared_ptr<detail::PlanarMaterialSourcePartition>
detail::PlanarMaterialCutBuilder::prepareConformingSources(const PlanarMaterialCut& cut,
    const assembly::IMeshAccess& mesh, std::vector<std::uint64_t>& rim_words)
{
    return prepareConformingSources(cut, mesh, rim_words, false);
}

std::shared_ptr<detail::PlanarMaterialSourcePartition>
detail::PlanarMaterialCutBuilder::prepareConformingSources(const PlanarMaterialCut& cut,
    const assembly::IMeshAccess& mesh, std::vector<std::uint64_t>& rim_words, bool all_sources_covered)
{
    if (!cut.matchesTrajectoryDomain(cut.domain))
        throw std::invalid_argument("conforming sources require the registered material domain");
    const auto& geometry = *cut.geometry_;
    std::size_t visible = 0;
    mesh.forEachCell([&](GlobalIndex cell) {
        const auto local = static_cast<MeshIndex>(cell);
        const auto it = geometry.cells.find(local);
        if (it == geometry.cells.end() || mesh.isOwnedCell(cell) != it->second.owned)
            throw std::invalid_argument("conforming sources require the registered receiving partition");
        ChartVertices current;
        const auto& registered = it->second.chart;
        if (currentChart(mesh, local, registered.vertices.global_mask, current) != registered)
            throw std::invalid_argument("conforming sources require the registered chart of parent " +
                                        std::to_string(registered.global));
        ++visible;
    });
    if (visible != geometry.cells.size())
        throw std::invalid_argument("conforming sources require all registered receiving parents");
    if (&cut.domain.fragments() != &geometry.registered_domain.fragments() ||
        cut.interface_edges != geometry.registered_interface_edges)
        throw std::invalid_argument("conforming sources require the registered material boundary");
    cut.validateRegisteredOverlaps();
    RegionTriangles regions;
    if (all_sources_covered) regions = registeredSourceTriangles(cut.domain, geometry.cells, geometry.owned_surface);
    const auto zero = [](const auto&) { return PlanarTriangleCoordinates{}; };
    const auto compact = traceMaterialVertices(cut.domain, mesh, {}, &geometry.cells, zero, nullptr, &regions);
    auto partition = std::make_shared<PlanarMaterialSourcePartition>();
    // Count only owner incidences in local mesh numbering. A one-sided wet edge
    // can meet another owner's partition even when no remote parent is visible.
    std::map<EdgeNodes, unsigned> incidences;
    std::map<GlobalIndex, GlobalIndex> local_node_by_gid;
    std::vector<GlobalIndex> nodes;
    if (mesh.parallelSize() > 1 && !compact.empty())
        mesh.forEachOwnedCell([&](GlobalIndex cell) {
            mesh.getCellNodes(cell, nodes);
            if (nodes.size() != 3) throw std::invalid_argument("invalid planar material parent");
            for (std::size_t i = 0; i < 3; ++i) ++incidences[std::minmax(nodes[i], nodes[(i + 1) % 3])];
        });
    for (const auto& r : cut.domain.volumeRegions()) {
        if (!r.active() || r.side != Side::Negative || !mesh.isOwnedCell(r.parent_cell)) continue;
        const auto& cell = cut.geometry_->cells.at(r.parent_cell);
        mesh.getCellNodes(r.parent_cell, nodes);
        ParentNodes ids{nodes.at(0), nodes.at(1), nodes.at(2)};
        if (mesh.parallelSize() > 1) {
            const auto numbered = chartVertices(mesh, ids);
            if (numbered.global_mask != all_chart_vertices)
                throw std::invalid_argument("distributed material source edges require global vertex identifiers");
            ids = numbered.ids;
            for (std::size_t i = 0; i < 3; ++i) {
                const auto [it, inserted] = local_node_by_gid.emplace(ids[i], nodes[i]);
                if (!inserted && it->second != nodes[i])
                    throw std::invalid_argument("ambiguous global vertex identifier on wet material parents");
                const auto j = (i + 1) % 3;
                // A caller-routed cut or partly numbered dry mesh can have only
                // local boundary flags. Match the two declared wet endpoints.
                if (incidences.at(std::minmax(nodes[i], nodes[j])) == 1) {
                    const auto lo = ids[i] < ids[j] ? i : j, hi = lo == i ? j : i;
                    partition->rim.try_emplace(std::pair{ids[lo], ids[hi]},
                        std::array{cell.chart.coordinates[lo], cell.chart.coordinates[hi]});
                }
            }
        }
        partition->regions.emplace(r.stable_id, PlanarMaterialSourcePartition::Region{
            mesh.getCellGlobalId(r.parent_cell), ids, exactTriangle(cell.chart.coordinates),
            cell.chart.coordinates[0][2], {}, {}});
    }
    // The next interval departs from the representable form of these exact triangles, parent by parent.
    partition->capture = Rational(cut.domain.request().tolerance);
    for (const auto& t : compact) {
        const auto& region = partition->regions.at(t.source_region);
        auto [entry, first] = partition->parents.try_emplace(region.parent);
        if (first) {
            entry->second.nodes = region.nodes;
            entry->second.physical = region.physical;
        }
        auto xi = exactTriangle(t.source_coordinates);
        auto departure = exactTriangle(t.departure), arrival = exactTriangle(t.arrival);
        restoreChart(t, xi, departure, arrival);
        entry->second.exact[t.source_region].push_back({std::move(xi), t.interface_edges});
    }
    for (auto& [global, parent] : partition->parents)
        representParent(parent, partition->exact_facets, partition->capture);
    stageRepresentedSources(*partition, rim_words);
    return partition;
}

bool detail::PlanarMaterialCutBuilder::representWithExactFacets(PlanarMaterialSourcePartition& partition,
    std::span<const std::uint64_t> gathered, std::vector<std::uint64_t>& rim_words)
{
    // Every rank reads the same gathered words and holds the same facets kept exact, so all take the same
    // branch. A mark takes effect only once it has come back through a gather, on its own rank as on any other.
    ExactFacetSet marks;
    partition.faces.mergeRim(partition.rim, gathered, &marks);
    ExactFacetSet added;
    std::set_difference(marks.begin(), marks.end(), partition.exact_facets.begin(), partition.exact_facets.end(),
                        std::inserter(added, added.end()));
    if (added.empty()) return false;
    partition.exact_facets.insert(added.begin(), added.end());
    for (auto& [global, parent] : partition.parents) {
        bool touched = false;
        for (std::size_t f = 0; f < 3; ++f)
            touched |= added.contains(std::minmax(parent.nodes[f], parent.nodes[(f + 1) % 3]));
        if (touched) representParent(parent, partition.exact_facets, partition.capture);
    }
    stageRepresentedSources(partition, rim_words);
    return true;
}

std::vector<PlanarMaterialTriangle> detail::PlanarMaterialCutBuilder::conformingSources(
    PlanarMaterialSourcePartition& partition, std::span<const std::uint64_t> rim_words)
{
    partition.faces.mergeRim(partition.rim, rim_words);
    std::vector<PlanarMaterialTriangle> result;
    for (auto& [id, region] : partition.regions) {
        partition.faces.append(region.nodes, region.knots);
        std::sort(region.knots.begin(), region.knots.end(), [](const Vertex& a, const Vertex& b) {
            return std::tie(a.x, a.y) < std::tie(b.x, b.y);
        });
        region.knots.erase(std::unique(region.knots.begin(), region.knots.end()), region.knots.end());
        LocalIndex simplex = 0;
        const auto append = [&](const Triangle& xi, const std::array<std::uint64_t, 3>& tags) {
            auto& t = result.emplace_back();
            t.source_parent_global_id = region.parent;
            t.source_region = id;
            t.source_simplex = simplex++;
            t.interface_edges = tags;
            Triangle physical;
            for (std::size_t i = 0; i < 3; ++i) {
                physical[i] = affinePoint(region.physical, xi[i]);
                t.source_coordinates[i] = referencePoint(xi[i]);
                t.departure[i] = rounded(physical[i]);
                t.departure[i][2] = region.elevation;
            }
            t.arrival = t.departure;
            retainChart(t, xi, physical, &physical);
        };
        for (const auto& [vertices, tags] : region.pieces) {
            std::vector<Segment> surface;
            for (std::size_t i = 0; i < 3; ++i)
                if (tags[i]) surface.push_back({vertices[i], vertices[(i + 1) % 3], tags[i]});
            emitSourceTriangles(vertices, sourceEdges(vertices, surface, region.knots), append);
        }
    }
    return result;
}

std::vector<PlanarMaterialTriangle> PlanarMaterialCut::continueTrajectory(
    const assembly::IMeshAccess& mesh, Real stage_elapsed, Real endpoint_elapsed) const
{
    return continueTrajectory(mesh,stage_elapsed,endpoint_elapsed,nullptr);
}

std::vector<PlanarMaterialTriangle> PlanarMaterialCut::continueTrajectory(
    const assembly::IMeshAccess& mesh, Real stage_elapsed, Real endpoint_elapsed,
    std::vector<PlanarMaterialSourceId>* original_sources, std::vector<PlanarMaterialSourceId>* folded_sources) const
{
    if (!(stage_elapsed > 0) || !std::isfinite(stage_elapsed) || !std::isfinite(endpoint_elapsed) ||
        endpoint_elapsed < stage_elapsed)
        throw std::invalid_argument("invalid material continuation intervals");
    if (!matchesTrajectoryDomain(domain))
        throw std::invalid_argument("material continuation requires its frozen stage geometry");
    std::vector<PlanarMaterialSourceId> origins;
    std::set<PlanarMaterialSourceId> folded;
    const ContinuationInterval interval{original_sources ? &origins : nullptr,stage_elapsed, endpoint_elapsed - stage_elapsed,
                                        Rational(endpoint_elapsed) / Rational(stage_elapsed), &folded};
    auto result=traceMaterialVertices(domain, mesh, {}, &geometry_->cells, {}, &interval);
    if (folded_sources) folded_sources->assign(folded.begin(), folded.end());
    if (!folded.empty()) {
        if (!folded_sources)
            throw std::invalid_argument("continued planar material map of " + folded.begin()->description() +
                                        " folds inside its interval");
        if (original_sources) original_sources->clear();
        return {};
    }
    if (original_sources) *original_sources=std::move(origins);
    return result;
}


PlanarMaterialCut buildPlanarMaterialCut(CutInterfaceDomainRequest request, const assembly::IMeshAccess& mesh,
                                         std::span<const PlanarMaterialTriangle> trajectories)
{
    using Builder = detail::PlanarMaterialCutBuilder;
    Builder::SourceSignatures signatures;
    const auto digest = Builder::sourceDigest(trajectories, &signatures);
    return Builder::build(std::move(request), mesh, trajectories, digest, std::move(signatures), trajectories, std::nullopt);
}

namespace
{
detail::ExactPlanarMoments triangleMoments(const Vertex& a, const Vertex& b, const Vertex& c)
{
    const Rational area = abs(orient(a, b, c)) / 2;
    return {area, area * (a.x + b.x + c.x) / 3, area * (a.y + b.y + c.y) / 3};
}

// The centroid rule is exact for the area and both first moments of a physical
// triangle. Keep every vertex of the clipped polygon in its retained exact chart.
template<class Map>
detail::ExactPlanarMoments polygonMoments(const Polygon& polygon, const Map& physical)
{
    detail::ExactPlanarMoments moments{};
    const auto first = physical(polygon[0]);
    auto previous = physical(polygon[1]);
    for (std::size_t j = 2; j < polygon.size(); ++j) {
        const auto next = physical(polygon[j]);
        detail::addMoments(moments, triangleMoments(first, previous, next));
        previous = next;
    }
    return moments;
}
} // namespace

void detail::appendPlanarRational(std::vector<std::uint64_t>& words, const PlanarRational& value)
{
    packInteger(words, numerator(value));
    if (value != 0) packInteger(words, denominator(value));
}

detail::PlanarRational detail::readPlanarRational(std::span<const std::uint64_t>& words)
{
    const auto n = readInteger(words);
    if (n == 0) return 0;
    const auto d = readInteger(words);
    if (d <= 0) throw std::invalid_argument("invalid planar material balance denominator");
    return Rational(n, d);
}

std::vector<detail::PlanarMaterialRegionMeasures> detail::PlanarMaterialCutBuilder::ownedRegionMeasures(
    const PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh)
{
    std::vector<PlanarMaterialRegionMeasures> measures;
    for (const auto& [local, cell] : cut.geometry_->cells) {
        if (!cell.owned || cell.material.empty()) continue;
        const auto parent = exactTriangle(cell.chart.coordinates);
        const auto physical = [&](const Vertex& xi) { return affinePoint(parent, xi); };
        std::map<std::uint64_t, ExactPlanarMoments> regions;
        for (std::size_t k = 0; k < cell.material.size(); ++k)
            addMoments(regions[cell.regions[k]], polygonMoments(cell.material[k], physical));
        for (auto& [region, sum] : regions)
            measures.push_back({mesh.getCellGlobalId(local), region, std::move(sum)});
    }
    return measures;
}

std::vector<detail::PlanarMaterialOverlapMeasures> detail::PlanarMaterialCutBuilder::ownedOverlapMeasures(
    const PlanarMaterialCut& cut)
{
    cut.validateRegisteredOverlaps();
    std::vector<PlanarMaterialOverlapMeasures> measures;
    for (const auto& r : cut.domain.volumeRegions()) {
        if (r.side != Side::Negative || !r.active()) continue;
        const auto& cell = cut.geometry_->cells.at(r.parent_cell);
        if (!cell.owned) continue;
        const auto parent = exactTriangle(cell.chart.coordinates);
        std::optional<std::size_t> previous_polygon;
        for (const auto& fan : cell.trajectories.at(r.stable_id)) {
            // appendRegions emits consecutive fan triangles for each convex polygon.
            if (previous_polygon == fan.polygon_index) continue;
            previous_polygon = fan.polygon_index;
            const auto& p = cell.material[fan.polygon_index];
            const auto& pullback = cell.stage_pullbacks[fan.polygon_index];
            const auto& overlap = cut.geometry_->registered_overlaps[fan.overlap_index];
            measures.push_back({{overlap.source_parent_global_id, overlap.source_region, overlap.source_simplex},
                r.parent_cell_global_id, r.stable_id,
                polygonMoments(p, [&](const Vertex& xi) {
                    return affinePoint(pullback.old_physical, inversePoint(pullback.image_in_parent, xi));
                }),
                polygonMoments(p, [&](const Vertex& xi) { return affinePoint(parent, xi); })});
        }
    }
    return measures;
}

detail::PlanarMaterialChartMeasures detail::PlanarMaterialCutBuilder::chartMeasures(
    const PlanarMaterialTriangle& triangle, Real elapsed, std::span<const Point> publisher_corners,
    std::vector<std::uint64_t>& departure_words)
{
    const Source source(triangle);
    if (!(elapsed > 0) || !std::isfinite(elapsed) || (source.motion && elapsed != source.motion->elapsed))
        throw std::invalid_argument("inconsistent planar material balance interval");
    // The publisher and the accepted owner may be different ranks. Only that
    // owner has the complete native geometry of the named predecessor region.
    bool in_publisher_chart = false;
    if (publisher_corners.size() == 3 && publisher_corners[0][2] == triangle.departure[0][2]) {
        const auto chart = exactTriangle({publisher_corners[0], publisher_corners[1], publisher_corners[2]});
        in_publisher_chart = std::equal(source.coordinates.begin(), source.coordinates.end(), source.departure.begin(),
            [&](const Vertex& xi, const Vertex& x) { return affinePoint(chart, xi) == x; });
    }
    const auto start = departure_words.size();
    departure_words.insert(departure_words.end(), {0, static_cast<std::uint64_t>(triangle.source_parent_global_id),
        triangle.source_region, std::bit_cast<std::uint64_t>(triangle.departure[0][2]), in_publisher_chart});
    for (const auto* chart : {&source.coordinates, &source.departure})
        for (const auto& v : *chart) {
            appendPlanarRational(departure_words, v.x);
            appendPlanarRational(departure_words, v.y);
        }
    departure_words[start] = departure_words.size() - start;
    const auto& d = source.departure;
    const auto p = areaPolynomial(d, source.arrival, source.motion ? source.motion->k : Triangle{},
                                  orient(d[0], d[1], d[2]));
    // Simpson integrates the cubic derivative of the retained moving-area
    // polynomial exactly, including the acceleration along a timed trajectory.
    const auto rate = [&](const Rational& s) -> Rational {
        return (p[1] + s * (2 * p[2] + s * (3 * p[3] + s * 4 * p[4]))) / 2;
    };
    const auto& image = source.arrival;
    return {triangleMoments(d[0], d[1], d[2]), triangleMoments(image[0], image[1], image[2]),
            (rate(0) + 4 * rate(Rational(1)/2) + rate(1)) / 6};
}

void detail::PlanarMaterialCutBuilder::validateBalanceDepartures(const PlanarMaterialCut& cut,
    const assembly::IMeshAccess& mesh, std::span<const std::uint64_t> words,
    std::span<const PlanarMaterialTriangle> accepted_sources)
{
    if (words.empty()) return;
    std::map<GlobalIndex, MeshIndex> owned;
    mesh.forEachOwnedCell([&](GlobalIndex local) {
        owned.emplace(mesh.getCellGlobalId(local), static_cast<MeshIndex>(local));
    });
    // The caller's sources of each owned region, in the owner's parent chart: the representable form the
    // motion departs from.
    std::map<std::pair<GlobalIndex, std::uint64_t>, std::vector<Polygon>> sources;
    for (const auto& t : accepted_sources) {
        const auto owner = owned.find(t.source_parent_global_id);
        if (owner == owned.end()) continue;
        const auto parent = exactTriangle(cut.geometry_->cells.at(owner->second).chart.coordinates);
        auto xi = exactTriangle(t.source_coordinates);
        auto departure = exactTriangle(t.departure), arrival = exactTriangle(t.arrival);
        restoreChart(t, xi, departure, arrival);
        Polygon polygon{inversePoint(parent, departure[0]), inversePoint(parent, departure[1]),
                        inversePoint(parent, departure[2])};
        if (doubleArea(polygon) < 0) std::swap(polygon[1], polygon[2]);
        sources[{t.source_parent_global_id, t.source_region}].push_back(std::move(polygon));
    }
    std::map<std::pair<MeshIndex, std::uint64_t>, std::vector<Polygon>> claimed;
    while (!words.empty()) {
        const auto size = words[0];
        if (size < 5 || size > words.size()) throw std::invalid_argument("invalid planar departure chart length");
        auto record = words.first(size);
        words = words.subspan(size);
        const auto owner = owned.find(static_cast<GlobalIndex>(record[1]));
        if (owner == owned.end()) continue;
        const auto& cell = cut.geometry_->cells.at(owner->second);
        const auto region = record[2];
        if (cell.material.empty() || std::bit_cast<Real>(record[3]) != cell.chart.coordinates[0][2])
            throw std::invalid_argument("planar material departure lacks its accepted wet parent");
        const bool in_publisher_chart = record[4] != 0;
        record = record.subspan(5);
        Triangle coordinates, physical;
        for (auto* chart : {&coordinates, &physical})
            for (auto& vertex : *chart)
                vertex = {readPlanarRational(record), readPlanarRational(record)};
        if (!record.empty()) throw std::invalid_argument("unexpected planar departure chart words");
        const auto parent = exactTriangle(cell.chart.coordinates);
        Triangle declared_parent;
        Polygon departure;
        for (std::size_t j = 0; j < 3; ++j) {
            declared_parent[j] = affinePoint(physical, inversePoint(coordinates, reference[j]));
            departure.push_back(inversePoint(parent, physical[j]));
        }
        // A repartition may reorder the publisher's parent corners. The affine
        // source chart must still map the reference triangle to the same physical parent.
        if (declared_parent != parent &&
            !(in_publisher_chart && std::is_permutation(declared_parent.begin(), declared_parent.end(), parent.begin())))
            throw std::invalid_argument("planar departure chart differs from its accepted physical parent");
        if (doubleArea(departure) < 0) std::swap(departure[1], departure[2]);
        const auto area = doubleArea(departure);
        Rational covered = 0;
        for (std::size_t j = 0; j < cell.material.size(); ++j)
            if (cell.regions[j] == region)
                covered += doubleArea(intersect(departure, cell.material[j]));
        if (covered != area) {
            const auto represented = sources.find({owner->first, region});
            covered = 0;
            if (represented != sources.end())
                for (const auto& p : represented->second) covered += doubleArea(intersect(departure, p));
        }
        if (covered != area)
            throw std::invalid_argument("planar departure chart extends outside its accepted wet region");
        auto& previous = claimed[{owner->second, region}];
        for (const auto& p : previous)
            if (!intersect(departure, p).empty())
                throw std::invalid_argument("published planar charts claim the same accepted material twice");
        previous.push_back(std::move(departure));
    }
}

std::uint64_t detail::PlanarMaterialCutBuilder::sourceDigest(std::span<const PlanarMaterialTriangle> owned,
                                                              SourceSignatures* signatures)
{
    std::uint64_t sum = 0;
    for (const auto& t : owned) {
        WordDigest content(kBytesStandardAvalanche);
        forEachSourceWord(t, [&](std::uint64_t word) { content.append(word); });
        const auto digest = content.value();
        if (signatures && !signatures->emplace(sourceId(t), digest).second)
            throw std::invalid_argument("duplicate " + sourceId(t).description());
        sum += digest;
    }
    return sum;
}

PlanarMaterialCut detail::PlanarMaterialCutBuilder::build(
    CutInterfaceDomainRequest request, const assembly::IMeshAccess& mesh,
    std::span<const PlanarMaterialTriangle> trajectories, std::uint64_t source_digest,
    SourceSignatures owned_sources, std::span<const PlanarMaterialTriangle> owned,
    std::optional<std::uint64_t> distributed_mesh_digest, const ExteriorEdges* exterior, const UnnumberedExterior* fallback,
    std::span<const int> publishers)
{
    if (!publishers.empty() && publishers.size() != trajectories.size())
        throw std::invalid_argument("incorrect number of original material publishers");
    request.implicit_geometry_mode = "PlanarMaterial";
    request.implicit_quadrature_backend = "PlanarMaterial";
    if (mesh.revisionTrackingAvailable()) {
        const auto revision = [](std::uint64_t supplied, std::uint64_t current) {
            if (supplied && supplied != current)
                throw std::invalid_argument("stale planar material mesh revision");
            return current;
        };
        request.mesh_geometry_revision = revision(request.mesh_geometry_revision, mesh.geometryRevision());
        request.mesh_topology_revision = revision(request.mesh_topology_revision, mesh.topologyRevision());
        request.ownership_revision = revision(request.ownership_revision, mesh.ownershipRevision());
    }
    if (request.aligned_zero_interface_parent_side == Side::Positive) {
        throw std::invalid_argument("the tracked negative material supplies aligned interface traces");
    }
    request.aligned_zero_interface_parent_side = Side::Negative;
    if (!request.valid() || request.frame != geometry::CutGeometryFrame::Reference || mesh.dimension() != 2 ||
        (mesh.parallelSize() > 1 && !mesh.globalCellIdsAvailable()) ||
        request.resolvedClippedVolumeQuadratureOrder() > kMaximumSimplexSubdivisionCutVolumeOrder) {
        throw std::invalid_argument(
            "invalid planar material cut request, fixed background, or global identities");
    }
    PlanarMaterialCut result(request);
    std::vector<const PlanarMaterialTriangle*> ordered;
    for (const auto& t : trajectories)
        ordered.push_back(&t);
    const auto key = [](const PlanarMaterialTriangle* t) {
        return std::tie(t->source_parent_global_id, t->source_region, t->source_simplex);
    };
    std::sort(ordered.begin(), ordered.end(), [&](auto a, auto b) { return key(a) < key(b); });
    std::vector<Source> sources;
    for (std::size_t i = 0; i < ordered.size(); ++i) {
        if (i && key(ordered[i - 1]) == key(ordered[i])) {
            throw std::invalid_argument("duplicate planar material source identity");
        }
        sources.emplace_back(*ordered[i]);
        if (!publishers.empty())
            sources.back().publisher = publishers[ordered[i] - trajectories.data()];
        else if (mesh.parallelSize() == 1)
            sources.back().publisher = 0;
    }
    auto represented = std::make_shared<PlanarMaterialCut::Storage>();
    result.geometry_ = represented;
    std::vector<Parent> parents;
    mesh.forEachCell([&](GlobalIndex cell) {
        if (mesh.getCellType(cell) != ElementType::Triangle3) {
            throw std::invalid_argument("planar material cut requires a Triangle3 background");
        }
        std::vector<Point> coords;
        mesh.getCellCoordinates(cell, coords);
        if (coords.size() != 3)
            throw std::invalid_argument("missing planar background coordinates");
        const PlanarTriangleCoordinates vertices{coords[0], coords[1], coords[2]};
        const auto physical = exactTriangle(vertices);
        if (orient(physical[0], physical[1], physical[2]) == 0) {
            throw std::invalid_argument("singular planar background triangle");
        }
        std::vector<GlobalIndex> nodes;
        mesh.getCellNodes(cell, nodes);
        if (nodes.size() != 3)
            throw std::invalid_argument("invalid planar background vertex count");
        const auto global = mesh.getCellGlobalId(cell);
        const auto owner = mesh.getCellOwnerRank(cell);
        const std::array<GlobalIndex, 3> corners{nodes[0], nodes[1], nodes[2]};
        const ParentChart chart{global, owner, chartVertices(mesh, corners), vertices};
        auto& frozen = represented->cells[static_cast<MeshIndex>(cell)];
        // A change to a dry parent can bring a retained exterior source back
        // into the mesh. Bind that chart even when it has no integration rule.
        frozen.chart = chart;
        parents.push_back({static_cast<MeshIndex>(cell),
                           global,
                           owner,
                           mesh.isOwnedCell(cell),
                           corners,
                           {},
                           physical,
                           coords[0][2],
                           Bounds(vertices)});
    });
    using Edge = std::pair<GlobalIndex, GlobalIndex>;
    const auto edge_key = [](const Parent& p, std::size_t side) -> Edge {
        return std::minmax(p.nodes[side], p.nodes[(side + 1) % 3]);
    };
    std::map<Edge, unsigned> incidences;
    std::set<std::pair<GlobalIndex, LocalIndex>> physical_faces;
    if (!exterior && !fallback) {
        for (const auto& p : parents)
            for (std::size_t i = 0; i < 3; ++i)
                ++incidences[edge_key(p, i)];
        if (mesh.parallelSize() > 1) {
            mesh.forEachBoundaryFace(-1, [&](GlobalIndex face, GlobalIndex cell) {
                physical_faces.emplace(cell, mesh.getLocalFaceIndex(face, cell));
            });
        }
    }
    for (auto& p : parents) {
        if (exterior) {
            const auto vertices = chartVertices(mesh, p.nodes);
            if (vertices.global_mask != all_chart_vertices)
                throw std::invalid_argument("missing planar background edge identifiers");
            for (std::size_t i = 0; i < 3; ++i)
                p.exterior[i] = exterior->contains(std::minmax(vertices.ids[i], vertices.ids[(i + 1) % 3]));
            continue;
        }
        for (LocalIndex i = 0; i < 3; ++i) {
            if (fallback)
                p.exterior[i] = fallback->contains({p.local, i});
            else
                p.exterior[i] = incidences.at(edge_key(p, i)) == 1 &&
                                (mesh.parallelSize() == 1 || !p.owned || physical_faces.contains({p.local, i}));
        }
    }
    std::sort(parents.begin(), parents.end(), [](const Parent& a, const Parent& b) {
        return std::tie(a.bounds.xmin, a.global) < std::tie(b.bounds.xmin, b.global);
    });
    const auto rule = quadrature::QuadratureFactory::create_pinned(
        ElementType::Triangle3, std::max(1, request.resolvedClippedVolumeQuadratureOrder()));
    visitMaterialCandidates(sources, parents, [&](const Parent& parent, const auto& candidates) {
        auto& cell = represented->cells[parent.local];
        for (unsigned i = 0; i < 3; ++i)
            if (parent.exterior[i])
                cell.exterior_facets |= static_cast<std::uint8_t>(1u << i);
        const auto prior_hits = represented->original_vertices.size();
        appendCell(result, cell, parent, sources, candidates, *rule, represented->original_vertices,
                   represented->owned_surface);
        if (!cell.regions.empty()) {
            represented->visible_chart_digest += cell.chart.digest();
            ++represented->visible_wet_parents;
            if (represented->original_vertices.size() != prior_hits)
                represented->owned_vertex_parents.emplace(parent.local, parent.global);
        }
    });
    if (!distributed_mesh_digest && mesh.parallelSize() > 1) {
        for (auto& source : sources)
            represented->caller_arrivals.emplace(sourceId(source.data),
                PlanarMaterialCut::Storage::Arrival{std::move(source.arrival), source.data.arrival[0][2]});
    }
    represented->source_digest = source_digest;
    represented->distributed_mesh_digest = distributed_mesh_digest;
    represented->receiving_rank = mesh.parallelRank();
    represented->receiving_size = mesh.parallelSize();
    represented->owned_sources = std::move(owned_sources);
    for (const auto& triangle : owned)
        detail::forEachSourceWord(triangle, [&](auto word) { represented->owned_trajectory_words.push_back(word); });
    represented->registered_domain = result.domain;
    represented->registered_overlaps = result.overlaps;
    represented->registered_interface_edges = result.interface_edges;
    result.evaluator.value = [represented, iso = request.isovalue](GlobalIndex cell, const Point& xi,
                                                                   const auto&) {
        return iso + represented->cells.at(static_cast<MeshIndex>(cell)).distanceAndNormal(xi).first;
    };
    result.evaluator.reference_gradient = [represented](GlobalIndex cell, const Point& xi,
                                                        const auto& provenance) {
        const auto& field = represented->cells.at(static_cast<MeshIndex>(cell));
        const auto n = field.surface_normals.find(provenance.source_stable_id);
        if (n != field.surface_normals.end())
            return n->second;
        return field.distanceAndNormal(xi).second;
    };
    return result;
}

} // namespace svmp::FE::interfaces
