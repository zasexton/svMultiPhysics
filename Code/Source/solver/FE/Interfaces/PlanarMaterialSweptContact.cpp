/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Interfaces/detail/PlanarMaterialSweptEdge.h"

#include "Interfaces/detail/PlanarMaterialBalanceGeometry.h"
#include <boost/math/tools/polynomial.hpp>
#include <bit>
#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>

namespace svmp::FE::interfaces::detail
{
namespace
{
using R = boost::multiprecision::cpp_rational;
using Poly = boost::math::tools::polynomial<R>;
using XY = std::array<Poly, 2>;

int signOf(const R& x) { return (x > 0) - (x < 0); }

Poly gcd(Poly a, Poly b)
{
    while (b.size()) {
        auto rest = a % b;
        a = std::move(b);
        b = std::move(rest);
    }
    if (a.size()) a /= R(a[a.size()-1]);
    return a;
}

// Sturm variations on the indicated open side of a rational endpoint.
// Taking the first nonzero Taylor coefficient also handles multiple zeros.
int sideSign(Poly p, const R& x, int side)
{
    int factor = 1;
    while (p.size()) {
        if (const int s = signOf(p(x))) return factor * s;
        p = p.prime();
        factor *= side;
    }
    return 0;
}

struct Sturm {
    std::vector<Poly> sequence;
    explicit Sturm(const Poly& p) {
        if (!p.size()) return;
        sequence.push_back(p);
        auto next = p.prime();
        while (next.size()) {
            auto rest = -(sequence.back() % next);
            sequence.push_back(std::move(next));
            next = std::move(rest);
        }
    }
    int variations(const R& x, int side) const {
        int prior = 0, count = 0;
        for (const auto& p : sequence) {
            const int s = sideSign(p, x, side);
            if (s && prior && s != prior) ++count;
            if (s) prior = s;
        }
        return count;
    }
    int interior(const R& lo, const R& hi) const {
        return variations(lo, 1) - variations(hi, -1);
    }
};

struct Root {
    const Sturm& defining;
    R lo, hi; // Singleton, or exactly one root strictly between the endpoints.
    void bisect() {
        const R mid = (lo + hi)/2;
        if (defining.sequence.front()(mid) == 0) lo = hi = mid;
        else if (defining.interior(lo, mid)) hi = mid;
        else lo = mid;
    }
    int signAt(const Poly& p) {
        if (!p.size()) return 0;
        if (lo == hi) return signOf(p(lo));
        if (p.size() == 1) return signOf(p[0]);
        if (Sturm(gcd(defining.sequence.front(), p)).interior(lo, hi)) return 0;
        const Sturm test(p);
        while (lo != hi && test.interior(lo, hi)) bisect();
        return signOf(p(R((lo + hi)/2)));
    }
    // Signs on each open side and at the root itself.
    std::array<int, 3> signs(Poly p) {
        int parity = 1;
        bool zero = false;
        while (p.size()) {
            if (const int s = signAt(p)) return {parity*s, zero ? 0 : s, s};
            zero = true;
            parity = -parity;
            p = p.prime();
        }
        return {};
    }
    std::array<Real, 2> clock(const R& offset, const R& duration) {
        // Enclose the algebraic root in consecutive native clocks. Normalized
        // time can be non-dyadic even when the physical event is exact.
        for (; ; ) {
            Real t = Real(offset + duration * (lo+hi)/2);
            if (!std::isfinite(t)) t = std::copysign(std::numeric_limits<Real>::max(), t);
            const auto compare = [&](Real x) {
                const R s = (R(x)-offset)/duration;
                if (lo == hi) return signOf(lo-s);
                if (s <= lo) return 1;
                if (s >= hi) return -1;
                if (defining.sequence.front()(s) == 0) return 0;
                return defining.interior(lo, s) ? -1 : 1;
            };
            const int direction = compare(t);
            if (!direction) return {t, t};
            const Real neighbor = std::nextafter(t, direction*std::numeric_limits<Real>::infinity());
            const int beyond = std::isfinite(neighbor) ? compare(neighbor) : -direction;
            if (!beyond) return {neighbor, neighbor};
            if (direction != beyond) return {std::min(t, neighbor), std::max(t, neighbor)};
            bisect();
        }
    }
};

Poly orient(const XY& a, const XY& b, const XY& c)
{
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]);
}

enum class Incidence { Separate, Point, Span, Crossing };
struct SegmentPredicates {
    std::array<Poly, 4> orientation;
    std::array<std::array<std::array<Poly, 2>, 4>, 4> order;
    explicit SegmentPredicates(const std::array<XY, 4>& p)
        : orientation{orient(p[0], p[1], p[2]), orient(p[0], p[1], p[3]),
                      orient(p[2], p[3], p[0]), orient(p[2], p[3], p[1])} {
        for (unsigned a = 0; a<4; ++a)
            for (unsigned b = a+1; b<4; ++b)
                for (unsigned d = 0; d < 2; ++d) order[a][b][d] = p[a][d] - p[b][d];
    }
    std::array<Incidence, 3> classify(Root& root) const {
        std::array<std::array<int, 3>, 4> sides;
        for (unsigned j = 0; j < 4; ++j) sides[j] = root.signs(orientation[j]);
        std::array<Incidence, 3> result{};
        for (unsigned k = 0; k < 3; ++k) {
            const int a = sides[0][k]*sides[1][k], b = sides[2][k]*sides[3][k];
            if (a > 0 || b > 0) continue;
            if (a < 0 && b < 0) { result[k] = Incidence::Crossing; continue; }
            bool span = false, separated = false;
            for (unsigned d = 0; d < 2; ++d) {
                const auto cmp = [&](unsigned i, unsigned j) {
                    if (i == j) return 0;
                    return (i<j ? 1 : -1)*root.signs(order[std::min(i, j)][std::max(i, j)][d])[k];
                };
                const unsigned lo1 = cmp(0, 1) <= 0 ? 0 : 1, lo2 = cmp(2, 3) <= 0 ? 2 : 3;
                const unsigned hi1 = 1-lo1, hi2 = 5-lo2;
                const int overlap = cmp(cmp(hi1, hi2)<0 ? hi1 : hi2, cmp(lo1, lo2)>0 ? lo1 : lo2);
                separated |= overlap < 0;
                span |= overlap > 0;
            }
            const bool collinear = std::ranges::all_of(sides, [&](const auto& s) {return s[k] == 0; });
            if (!separated) result[k] = collinear && span ? Incidence::Span : Incidence::Point;
        }
        return result;
    }
};
}

void appendSweptContact(std::vector<std::uint64_t>& words, const SweptContactFinding& f)
{
    const auto& e = f.event;
    for (const auto& id : e.sources)
        words.insert(words.end(), {std::uint64_t(id.parent), id.region, std::uint64_t(id.simplex)});
    for (const auto& component : f.components) words.insert(words.end(), component.begin(), component.end());
    words.insert(words.end(), {e.positive_span, e.at_leg_end, f.polynomial.size(), f.geometry.size()});
    for (Real t : e.time) words.push_back(std::bit_cast<std::uint64_t>(t));
    for (Real t : e.step_elapsed) words.push_back(std::bit_cast<std::uint64_t>(t));
    for (Real x : e.bounds) words.push_back(std::bit_cast<std::uint64_t>(x));
    for (const auto& x : f.isolation) appendPlanarRational(words, x);
    for (const auto& x : f.polynomial) appendPlanarRational(words, x);
    for (const auto& p : f.geometry)
        for (const auto& x : p) appendPlanarRational(words, x);
}

SweptContactFinding readSweptContact(std::span<const std::uint64_t>& words)
{
    if (words.size()<22 || words[12]>5 || words[13]>2) throw std::invalid_argument("invalid material contact record");
    SweptContactFinding f;
    auto& e = f.event;
    for (unsigned j = 0; j < 2; ++j) {
        e.sources[j] = {GlobalIndex(words[3*j]), words[3*j+1], LocalIndex(words[3*j+2])};
        f.components[j] = {words[6+2*j], words[7+2*j]};
        e.time[j] = std::bit_cast<Real>(words[14+j]);
        e.step_elapsed[j] = std::bit_cast<Real>(words[16+j]);
    }
    e.positive_span = words[10]; e.at_leg_end = words[11];
    f.polynomial.resize(words[12]); f.geometry.resize(words[13]);
    for (unsigned j = 0; j < 4; ++j) e.bounds[j] = std::bit_cast<Real>(words[18+j]);
    words = words.subspan(22);
    for (auto& x : f.isolation) x = readPlanarRational(words);
    for (auto& x : f.polynomial) x = readPlanarRational(words);
    for (auto& p : f.geometry)
        for (auto& x : p) x = readPlanarRational(words);
    return f;
}

int compareSweptContactTime(const SweptContactFinding& a, const SweptContactFinding& b)
{
    const auto ak = std::tie(a.event.time, a.event.step_elapsed);
    const auto bk = std::tie(b.event.time, b.event.step_elapsed);
    if (ak != bk) return ak < bk ? -1 : 1;
    if (a.event.step_elapsed[0] == a.event.step_elapsed[1] || a.event.time[0] == a.event.time[1]) return 0;
    const Sturm pa(Poly(a.polynomial.begin(), a.polynomial.end()));
    const Sturm pb(Poly(b.polynomial.begin(), b.polynomial.end()));
    Root x{pa, a.isolation[0], a.isolation[1]}, y{pb, b.isolation[0], b.isolation[1]};
    for (; ; ) {
        if (x.lo == x.hi && y.lo == y.hi) return signOf(x.lo-y.lo);
        if (x.hi <= y.lo) return -1;
        if (y.hi <= x.lo) return 1;
        if (x.lo == x.hi && pb.sequence.front()(x.lo) == 0) return 0;
        if (y.lo == y.hi && pa.sequence.front()(y.lo) == 0) return 0;
        if (x.lo<x.hi && y.lo<y.hi && Sturm(gcd(pa.sequence.front(), pb.sequence.front())).interior(
                std::max(x.lo, y.lo), std::min(x.hi, y.hi))) return 0;
        if (x.hi-x.lo > y.hi-y.lo) x.bisect();
        else y.bisect();
    }
}

namespace
{
bool onSegment(const ExactPlanarPoint& p, const ExactPlanarPoint& a, const ExactPlanarPoint& b)
{
    for (unsigned d = 0; d < 2; ++d)
        if (p[d]<std::min(a[d], b[d]) || p[d]>std::max(a[d], b[d])) return false;
    return (p[0]-a[0])*(b[1]-a[1]) == (p[1]-a[1])*(b[0]-a[0]);
}
}

PlanarMaterialContact resolveSimultaneousContacts(std::span<const SweptContactFinding> events)
{
    const auto precedes = [](const auto& a, const auto& b) {
        return std::tie(a.event.sources, a.event.bounds)<std::tie(b.event.sources, b.event.bounds);
    };
    const SweptContactFinding *unresolved = nullptr, *span = nullptr;
    for (const auto& f : events) {
        if (f.event.positive_span) {
            if (!span || precedes(f, *span)) span = &f;
            continue;
        }
        // When two faces meet, adjacent edge pairs report a point followed by
        // a crossing at an endpoint of the very same face. A concurrent crossing
        // elsewhere, even in these same bodies, still needs a physical resolution.
        const bool covered = f.geometry.size() == 1 && std::ranges::any_of(events, [&](const auto& g) {
            return g.event.positive_span && g.components == f.components && g.geometry.size() == 2 &&
                onSegment(f.geometry.front(), g.geometry.front(), g.geometry.back());
        });
        if (!covered && (!unresolved || precedes(f, *unresolved))) unresolved = &f;
    }
    return (unresolved ? unresolved : span)->event;
}

std::optional<SweptContactFinding> firstPlanarMaterialEdgeContact(
    const PlanarMaterialSweptEdge& a, const PlanarMaterialSweptEdge& b,
    Real start, Real leg_begin, Real leg_end)
{
    if (a.elevation != b.elevation || a.source == b.source) return {};
    std::array<Real, 4> bounds;
    for (unsigned d = 0; d < 2; ++d) {
        bounds[d] = std::max(a.bounds[d], b.bounds[d]);
        bounds[d+2] = std::min(a.bounds[d+2], b.bounds[d+2]);
        if (bounds[d] > bounds[d+2]) return {};
    }
    std::array<const PlanarVertexPath*, 4> vertices{&a.vertices[0], &a.vertices[1], &b.vertices[0], &b.vertices[1]};
    // A common translation (including acceleration) preserves all incidences.
    const bool common_translation = std::ranges::all_of(vertices, [&](auto v) {
        return (*v)[1] == (*vertices[0])[1] && (*v)[2] == (*vertices[0])[2]; });
    if (common_translation) {
        const auto side = [&](unsigned i, unsigned j, unsigned k) {
            const auto &a = (*vertices[i])[0], &b = (*vertices[j])[0], &c = (*vertices[k])[0];
            return signOf((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]));
        };
        if (side(0, 1, 2)*side(0, 1, 3) >= 0 || side(2, 3, 0)*side(2, 3, 1) >= 0) return {};
    }
    std::array<XY, 4> paths;
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned d = 0; d < 2; ++d) {
            const auto& v = *vertices[i];
            paths[i][d] = Poly{v[0][d], v[1][d], v[2][d]};
        }
    const SegmentPredicates predicates(paths);
    std::optional<SweptContactFinding> first;
    const R duration = R(leg_end)-R(leg_begin);
    const auto examine = [&](Root root, bool begin, bool end) {
        const auto [before, at, after] = predicates.classify(root);
        const bool span = !begin && at == Incidence::Span && before != Incidence::Span;
        const bool enters = !end && ((after == Incidence::Crossing && (begin || before != after)) ||
                                     (after == Incidence::Span && at != Incidence::Span));
        if (!span && !enters && !(begin && at == Incidence::Crossing)) return;
        const auto time = root.clock(R(start)+leg_begin, duration);
        SweptContactFinding finding{{time, root.clock(R(leg_begin), duration), span, end, {a.source, b.source}, bounds},
                                    {a.component, b.component}, {}, {root.lo, root.hi}, {}};
        std::sort(finding.components.begin(), finding.components.end());
        std::sort(finding.event.sources.begin(), finding.event.sources.end());
        if (root.lo != root.hi) finding.polynomial = root.defining.sequence.front().data();
        if (first) {
            const int cmp = compareSweptContactTime(finding, *first);
            if (cmp > 0 || (cmp == 0 && first->event.positive_span)) return;
        }
        if (root.lo == root.hi || time[0] == time[1] || finding.event.step_elapsed[0] == finding.event.step_elapsed[1]) {
            R s = root.lo;
            if (root.lo != root.hi)
                s = time[0] == time[1] ? R((R(time[0])-start-leg_begin)/duration)
                                     : R((R(finding.event.step_elapsed[0])-leg_begin)/duration);
            std::array<ExactPlanarPoint, 4> points;
            for (unsigned i = 0; i < 4; ++i) points[i] = {paths[i][0](s), paths[i][1](s)};
            std::set<ExactPlanarPoint> common;
            for (const auto& p : points)
                if (onSegment(p, points[0], points[1]) && onSegment(p, points[2], points[3])) common.insert(p);
            if (!common.empty()) {
                finding.geometry.push_back(*common.begin());
                if (*common.rbegin() != *common.begin()) finding.geometry.push_back(*common.rbegin());
                for (unsigned d = 0; d < 2; ++d) {
                    const auto& a = finding.geometry.front()[d];
                    const auto& b = finding.geometry.back()[d];
                    constexpr auto inf = std::numeric_limits<Real>::infinity();
                    finding.event.bounds[d] = std::nextafter(Real(std::min(a, b)), -inf);
                    finding.event.bounds[d+2] = std::nextafter(Real(std::max(a, b)), inf);
                }
            }
        }
        first = std::move(finding);
    };
    const Sturm endpoint(Poly{0, 1});
    examine({endpoint, 0, 0}, true, false);
    examine({endpoint, 1, 1}, false, true);
    // A segment's incidence can change only at an orientation zero, or
    // when collinear endpoints exchange coordinate order. An identically
    // zero orientation contributes no isolated root.
    std::set<std::vector<R>> unique;
    const auto rootsOf = [&](Poly p) {
        if (p.size()<2) return;
        p /= R(p[p.size()-1]);
        if (!unique.insert(p.data()).second) return;
        if (p.size() == 2) {
            const R s = -p[0];
            if (s>0 && s<1) examine({endpoint, s, s}, false, false);
            return;
        }
        const Sturm polynomial(p / gcd(p, p.prime()));
        std::vector<std::pair<R, R>> pending{{0, 1}};
        while (!pending.empty()) {
            const auto [lo, hi] = std::move(pending.back());
            pending.pop_back();
            const int n = polynomial.interior(lo, hi);
            if (n == 1) examine({polynomial, lo, hi}, false, false);
            if (n <= 1) continue;
            const R mid = (lo+hi)/2;
            if (p(mid) == 0) examine({polynomial, mid, mid}, false, false);
            pending.emplace_back(lo, mid);
            pending.emplace_back(mid, hi);
        }
    };
    for (const auto& p : predicates.orientation) rootsOf(p);
    // A projected endpoint exchange can change incidence only when all
    // four endpoints are collinear. Isolated collinearities are already
    // covered by the orientation roots.
    if (std::ranges::all_of(predicates.orientation, [](const auto& p) {return !p.size(); }))
        for (unsigned i = 0; i < 4; ++i)
            for (unsigned j = i+1; j < 4; ++j)
                for (const auto& p : predicates.order[i][j]) rootsOf(p);
    return first;
}
}
