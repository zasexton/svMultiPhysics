/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "Interfaces/PlanarMaterialCut.h"
#include "Interfaces/detail/PlanarMaterialBoundaryPoint.h"

namespace svmp::FE::interfaces::detail
{
// X(s) = path[0] + s path[1] + s² path[2], 0 <= s <= 1 on this leg.
using PlanarVertexPath = std::array<ExactPlanarPoint, 3>;
struct PlanarMaterialSweptEdge {
    PlanarMaterialSourceId source;
    std::array<std::uint64_t, 2> component;
    Real elevation;
    std::array<PlanarVertexPath, 2> vertices;
    std::array<Real, 4> bounds;
    std::uint64_t edge_id{};
};

std::array<ExactPlanarPoint,3> materialTriangleAtStepOrigin(const PlanarMaterialTriangle& triangle,
    const boost::multiprecision::cpp_rational& origin);

void appendPlanarMaterialSweptEdges(const PlanarMaterialTriangle& triangle, Real elapsed,
                                     std::vector<PlanarMaterialSweptEdge>& edges);

struct PlanarContactSpan {
    std::array<PlanarMaterialSourceId, 2> sources; // current leg only
    std::array<std::array<std::uint64_t,2>,2> donors; // same side order as sources and departure
    std::array<std::uint64_t, 2> edges;
    Real elevation;
    std::array<ExactPlanarPoint, 2> location;
    std::array<bool,2> wet_left{}; // material lies left of the lexicographically directed original face
    std::array<bool,2> junction{}; // separate boundary branches meet at this material vertex
    boost::multiprecision::cpp_rational step_origin; // normalized time of the accepted state on this leg
    // For each incoming edge, the material coordinates of the two span
    // endpoints at physical step start, including a stage continuation's pullback.
    std::array<std::array<ExactPlanarPoint, 2>, 2> departure;
};
struct PlanarMaterialContactEvidence {
    bool stable_donors{};
    std::vector<PlanarContactSpan> spans;
    void appendWetInterval(const PlanarContactSpan& span, const boost::multiprecision::cpp_rational& lo,
                           const boost::multiprecision::cpp_rational& hi);
    [[nodiscard]] std::optional<std::size_t> firstUnsupportedSpan(const std::vector<bool>& joined) const;
};

struct SweptContactFinding {
    PlanarMaterialContact event;
    std::array<std::array<std::uint64_t, 2>, 2> components;
    // A singleton or one root of this polynomial strictly inside the interval.
    std::vector<boost::multiprecision::cpp_rational> polynomial;
    std::array<boost::multiprecision::cpp_rational, 2> isolation;
    // For exact native clocks, the common point or both endpoints of the span.
    std::vector<ExactPlanarPoint> geometry;
    // A point incidence stores its one material point twice on each side.
    std::optional<PlanarContactSpan> material;
};

void appendSweptContact(std::vector<std::uint64_t>& words, const SweptContactFinding&);
[[nodiscard]] SweptContactFinding readSweptContact(std::span<const std::uint64_t>& words);
[[nodiscard]] int compareSweptContactTime(const SweptContactFinding&, const SweptContactFinding&);
[[nodiscard]] PlanarMaterialContact resolveSimultaneousContacts(std::span<const SweptContactFinding>,
                                                                    bool stable_donors = false);

[[nodiscard]] std::optional<SweptContactFinding> firstPlanarMaterialEdgeContact(
    const PlanarMaterialSweptEdge& a, const PlanarMaterialSweptEdge& b,
    Real start, Real leg_begin, Real leg_end);
}
