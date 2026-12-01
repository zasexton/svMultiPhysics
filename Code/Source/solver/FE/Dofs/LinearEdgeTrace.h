/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "Core/Types.h"
#include "Geometry/CutQuadrature.h"

#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace svmp::FE::dofs
{
/// Trace of one field support on a straight P1 edge. The two moments are
/// integrals of the endpoint basis functions divided by the full edge length.
struct LinearEdgeTrace {
    std::uint64_t region;
    std::array<long double, 2> endpoint_moments;
};

struct LinearEdgeTraces {
    int interface_marker{-1};
    geometry::CutIntegrationSide side{geometry::CutIntegrationSide::Negative};
    /// The facet is in this rank's local vertex order in the given global parent.
    std::map<std::pair<GlobalIndex, LocalIndex>, std::vector<LinearEdgeTrace>> incident;
    /// Distinct pairs of material regions sharing positive edge length, in
    /// increasing global parent order. Point contact contributes no pair.
    std::map<std::pair<GlobalIndex, GlobalIndex>, std::set<std::array<std::uint64_t, 2>>> connections;
};
} // namespace svmp::FE::dofs
