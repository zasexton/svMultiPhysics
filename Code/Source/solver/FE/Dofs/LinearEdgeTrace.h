/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "Core/Types.h"

#include <array>
#include <cstdint>
#include <map>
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

/// The facet is in this rank's local vertex order in the given global parent.
using LinearEdgeTraces = std::map<std::pair<GlobalIndex, LocalIndex>, std::vector<LinearEdgeTrace>>;
} // namespace svmp::FE::dofs
