/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Interfaces/detail/PlanarMaterialSweptEdge.h"

#include "Interfaces/detail/PlanarMaterialBalanceGeometry.h"
#include <boost/math/tools/polynomial.hpp>
#include <algorithm>
#include <bit>
#include <map>
#include <ranges>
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
    words.push_back(bool(f.material));
    if (f.material) {
        for (const auto& donor : f.material->donors) words.insert(words.end(),donor.begin(),donor.end());
        words.insert(words.end(),{f.material->edges[0],f.material->edges[1],std::bit_cast<std::uint64_t>(f.material->elevation)});
        words.insert(words.end(),{f.material->wet_left[0],f.material->wet_left[1]});
        appendPlanarRational(words,f.material->step_origin);
        for (const auto& side : f.material->departure)
            for (const auto& point : side)
                for (const auto& x : point) appendPlanarRational(words,x);
    }
    for (const auto& x : f.isolation) appendPlanarRational(words, x);
    for (const auto& x : f.polynomial) appendPlanarRational(words, x);
    for (const auto& p : f.geometry)
        for (const auto& x : p) appendPlanarRational(words, x);
}

SweptContactFinding readSweptContact(std::span<const std::uint64_t>& words)
{
    if (words.size()<23 || words[12]>5 || words[13]>2) throw std::invalid_argument("invalid material contact record");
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
    const bool has_material = words[22];
    words = words.subspan(23);
    if (has_material) {
        if (words.size()<9 || f.geometry.empty()) throw std::invalid_argument("truncated material contact span");
        auto& span = f.material.emplace();
        span.sources = e.sources;
        for (auto& donor : span.donors) {
            donor = {words[0],words[1]};
            words = words.subspan(2);
        }
        span.edges = {words[0],words[1]};
        span.elevation = std::bit_cast<Real>(words[2]);
        words = words.subspan(3);
        span.wet_left={bool(words[0]),bool(words[1])};
        words=words.subspan(2);
        span.step_origin = readPlanarRational(words);
        for (auto& side : span.departure)
            for (auto& point : side)
                for (auto& x : point) x = readPlanarRational(words);
    }
    for (auto& x : f.isolation) x = readPlanarRational(words);
    for (auto& x : f.polynomial) x = readPlanarRational(words);
    for (auto& p : f.geometry)
        for (auto& x : p) x = readPlanarRational(words);
    if (f.material) f.material->location = {f.geometry.front(),f.geometry.back()};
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

bool sameMaterialPoint(const SweptContactFinding& point, const SweptContactFinding& face)
{
    if (!point.material || !face.material || point.material->elevation != face.material->elevation ||
        point.components != face.components || point.geometry.size() != 1 || face.geometry.size() != 2)
        return false;
    const auto& p = point.geometry.front();
    const auto& a = face.geometry.front();
    const auto& b = face.geometry.back();
    if (!onSegment(p,a,b)) return false;
    // Every nondegenerate source simplex has a unique material preimage of p.
    if (point.event.sources == face.event.sources) return true;
    const unsigned axis = a[0] != b[0] ? 0 : 1;
    const R u = (p[axis]-a[axis])/(b[axis]-a[axis]);
    std::array<ExactPlanarPoint,2> incoming, on_face;
    for (unsigned side = 0; side < 2; ++side) {
        incoming[side] = point.material->departure[side][0];
        const auto& edge = face.material->departure[side];
        for (unsigned d = 0; d < 2; ++d)
            on_face[side][d] = edge[0][d]+u*(edge[1][d]-edge[0][d]);
    }
    std::sort(incoming.begin(),incoming.end());
    std::sort(on_face.begin(),on_face.end());
    return incoming == on_face;
}

}

PlanarMaterialContact resolveSimultaneousContacts(std::span<const SweptContactFinding> events, bool stable_donors)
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
            return g.event.positive_span && sameMaterialPoint(f,g);
        });
        if (!covered && (!unresolved || precedes(f, *unresolved))) unresolved = &f;
    }
    if (unresolved) return unresolved->event;
    auto result = span->event;
    auto evidence = std::make_shared<PlanarMaterialContactEvidence>();
    evidence->stable_donors = stable_donors;
    for (const auto& f : events)
        if (f.event.positive_span && f.material) evidence->spans.push_back(*f.material);
    const auto key=[](const auto& w){ return std::tie(w.sources,w.donors,w.edges,w.elevation,w.location,w.departure,w.wet_left,w.junction); };
    std::sort(evidence->spans.begin(),evidence->spans.end(),[&](const auto& a,const auto& b){return key(a)<key(b);});
    evidence->spans.erase(std::unique(evidence->spans.begin(),evidence->spans.end(),
        [&](const auto& a,const auto& b){return key(a)==key(b);}),evidence->spans.end());
    result.evidence = std::move(evidence);
    return result;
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
                if (points[0] != points[1] && points[2] != points[3]) {
                    auto& witness = finding.material.emplace();
                    witness.sources = finding.event.sources;
                    witness.elevation = a.elevation;
                    witness.location = {finding.geometry.front(),finding.geometry.back()};
                    witness.step_origin = -R(leg_begin)/duration;
                    for (unsigned side=0; side<2; ++side) {
                        const unsigned first=2*side, last=first+1;
                        const unsigned slot = a.source < b.source ? side : 1-side;
                        witness.donors[slot] = side ? b.component : a.component;
                        witness.edges[slot] = side ? b.edge_id : a.edge_id;
                        const ExactPlanarPoint old_a{paths[first][0](witness.step_origin),paths[first][1](witness.step_origin)};
                        const ExactPlanarPoint old_b{paths[last][0](witness.step_origin),paths[last][1](witness.step_origin)};
                        witness.wet_left[slot]=old_a<old_b;
                        const unsigned axis = points[first][0]!=points[last][0] ? 0 : 1;
                        for (unsigned j=0; j<2; ++j) {
                            const R u=(witness.location[j][axis]-points[first][axis]) /
                                (points[last][axis]-points[first][axis]);
                            for (unsigned d=0; d<2; ++d) {
                                witness.departure[slot][j][d]=old_a[d]+u*(old_b[d]-old_a[d]);
                            }
                        }
                    }
                }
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


namespace svmp::FE::interfaces {
namespace {
using R = boost::multiprecision::cpp_rational;
using Interval = std::pair<R,R>;
using MaterialSpanGroups = std::multimap<std::pair<std::vector<R>,Interval>,std::vector<std::size_t>>;

enum class SpanCoordinates { ReceivingAndMaterial, Material };

MaterialSpanGroups materialSpans(const detail::PlanarMaterialContactEvidence& evidence,
                                 SpanCoordinates coordinates)
{
    using DonorPair = decltype(detail::PlanarContactSpan::donors);
    using Fragment = std::tuple<Interval,std::size_t,bool,bool>;
    std::map<std::pair<std::vector<R>,DonorPair>,std::vector<Fragment>> spans;
    for (std::size_t index = 0; index < evidence.spans.size(); ++index) {
        const auto& w = evidence.spans[index];
        // The material segment lives in the product of its two departure faces.
        // Its four coordinates retain the correspondence between the particles
        // on opposing sides. A common physical displacement changes none of them.
        for (unsigned first = 0; first < 2; ++first) {
            if (w.edges[first] > w.edges[1-first]) continue;
            std::array<std::vector<R>,2> points;
            for (unsigned end = 0; end < 2; ++end) {
                auto& p = points[end];
                if (coordinates == SpanCoordinates::ReceivingAndMaterial)
                    p.insert(p.end(),w.location[end].begin(),w.location[end].end());
                for (auto side : {first,1-first}) {
                    const auto& xy = w.departure[side][end];
                    p.insert(p.end(),xy.begin(),xy.end());
                }
            }
            const auto& [a,b] = points;
            const auto axis = std::mismatch(a.begin(),a.end(),b.begin()).first-a.begin();
            if (axis == static_cast<std::ptrdiff_t>(a.size()))
                throw std::invalid_argument("degenerate exact material contact interval");
            std::vector<R> key{w.elevation,w.edges[first],w.edges[1-first],w.wet_left[first],w.wet_left[1-first],axis};
            for (std::size_t k = 0; k < a.size(); ++k) {
                const R slope = (b[k]-a[k])/(b[axis]-a[axis]);
                key.push_back(slope);
                key.push_back(a[k]-slope*a[axis]);
            }
            // Equal tags can identify two disjoint branches of one interface.
            // Include both side orders so neither source numbering nor subdivision
            // decides which incoming material coordinate parameterizes the line.
            const DonorPair donors{w.donors[first],w.donors[1-first]};
            // Local parent-region names separate independent encounters within a
            // sweep. A caller-supplied accepted component also survives a refit
            // or a new source namespace and can participate in cross-sweep identity.
            if (evidence.stable_donors) for (const auto& donor : donors)
                key.insert(key.end(),donor.begin(),donor.end());
            const unsigned lo = a[axis] < b[axis] ? 0 : 1;
            spans[{std::move(key),donors}].emplace_back(Interval{points[lo][axis],points[1-lo][axis]},index,
                                                        w.junction[lo],w.junction[1-lo]);
        }
    }
    // Independent material encounters can share a clock or an entire line.
    // Only overlapping or adjoining pieces on the same pair of material maps
    // belong to one span, even when a refit changes its simplex numbering.
    MaterialSpanGroups result;
    for (auto& [key,parts] : spans) {
        std::sort(parts.begin(),parts.end());
        for (auto it = parts.begin(); it != parts.end();) {
            auto [range,index,begin_junction,end_junction] = *it++;
            std::vector<std::size_t> members{index};
            while (it != parts.end()) {
                const auto& [next,member,stop_lo,stop_hi]=*it;
                if (next.first>range.second || (next.first==range.second && (end_junction || stop_lo))) break;
                if (next.second>=range.second) {
                    end_junction=(next.second==range.second && end_junction) || stop_hi;
                    range.second=next.second;
                }
                members.push_back(member);
                ++it;
            }
            result.emplace(std::make_pair(key.first,range),std::move(members));
        }
    }
    return result;
}
}

void detail::PlanarMaterialContactEvidence::appendWetInterval(const PlanarContactSpan& span, const R& lo, const R& hi)
{
    const unsigned axis = span.location[0][0] != span.location[1][0] ? 0 : 1;
    const R start = span.location[0][axis], width = span.location[1][axis]-start;
    const auto restrict = [&](const std::array<ExactPlanarPoint,2>& points) {
        std::array<ExactPlanarPoint,2> endpoints;
        for (unsigned end = 0; end < 2; ++end) {
            const R u = ((end ? hi : lo)-start)/width;
            for (unsigned d = 0; d < 2; ++d)
                endpoints[end][d] = points[0][d]+u*(points[1][d]-points[0][d]);
        }
        return endpoints;
    };
    auto& wet = spans.emplace_back(span);
    wet.location = restrict(span.location);
    wet.junction={span.junction[0] && lo==start,span.junction[1] && hi==span.location[1][axis]};
    for (unsigned side = 0; side < 2; ++side) wet.departure[side] = restrict(span.departure[side]);
}

std::optional<std::size_t> detail::PlanarMaterialContactEvidence::firstUnsupportedSpan(
    const std::vector<bool>& joined) const
{
    for (const auto& [span,members] : materialSpans(*this,SpanCoordinates::ReceivingAndMaterial))
        if (std::ranges::none_of(members,[&](auto i) { return joined.at(i); }))
            return members.front();
    return {};
}

namespace {
enum class MaterialMatch { Containment, PositiveIntersection };

bool matchesMaterialSpans(const PlanarMaterialContact& contact, const PlanarMaterialContact& required,
                         MaterialMatch match)
{
    if (!contact.positive_span || !required.positive_span || contact.time != required.time ||
        contact.step_elapsed != required.step_elapsed || !contact.evidence || !required.evidence ||
        contact.evidence->spans.empty() || required.evidence->spans.empty() ||
        contact.evidence->stable_donors != required.evidence->stable_donors) return false;

    const auto actual = materialSpans(*contact.evidence,SpanCoordinates::Material);
    const auto expected = materialSpans(*required.evidence,SpanCoordinates::Material);
    auto next = actual.begin();
    const std::vector<R>* previous_line=nullptr;
    std::optional<R> furthest;
    for (const auto& [span,members] : expected) {
        const auto& [line,interval]=span;
        if (!previous_line || *previous_line!=line) {
            while (next!=actual.end() && next->first.first<line) ++next;
            previous_line=&line;
            furthest.reset();
        }
        // Each candidate remains one donor-specific interval, even when the
        // local parent/region names differ across two unlabelled queries.
        while (next!=actual.end() && next->first.first==line && next->first.second.first<=interval.first) {
            const auto& end=next++->first.second.second;
            if (!furthest || end>*furthest) furthest=end;
        }
        if (match==MaterialMatch::Containment) {
            if (!furthest || *furthest<interval.second) return false;
        } else if ((!furthest || *furthest<=interval.first) &&
                   (next==actual.end() || next->first.first!=line || next->first.second.first>=interval.second)) {
            return false;
        }
    }
    return true;
}
}

bool PlanarMaterialContact::coversMaterialEvent(const PlanarMaterialContact& required) const
{
    return matchesMaterialSpans(*this,required,MaterialMatch::Containment);
}

bool PlanarMaterialContact::intersectsEachMaterialSpan(const PlanarMaterialContact& required) const
{
    return matchesMaterialSpans(*this,required,MaterialMatch::PositiveIntersection);
}

bool PlanarMaterialContact::sameMaterialEvent(const PlanarMaterialContact& other) const
{
    return coversMaterialEvent(other) && other.coversMaterialEvent(*this);
}
}
