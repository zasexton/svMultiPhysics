/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "Core/Types.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace svmp::FE::level_set::detail
{
using Point2 = std::array<Real, 2>;

struct Ray {
    Point2 origin{};
    Point2 direction{};
};

// A nondegenerate segment end is open when it is the sole incidence at its
// position and lies on a physical boundary. Query point identity in the
// producer's representation, which can be exact even when nodal output is Real.
template <class Position, class Mark>
void forEachOpenSegmentEnd(std::size_t segment_count, Position position,
                           std::span<const std::uint8_t> boundary_ends, Mark mark)
{
    std::vector<std::size_t> ends;
    ends.reserve(2 * segment_count);
    for (std::size_t i = 0; i < 2 * segment_count; i += 2) {
        if (position(i) != position(i + 1)) {
            ends.push_back(i);
            ends.push_back(i + 1);
        }
    }
    std::sort(ends.begin(), ends.end(), [&](auto a, auto b) { return position(a) < position(b); });
    for (std::size_t i = 0; i < ends.size();) {
        std::size_t j = i + 1;
        while (j < ends.size() && position(ends[j]) == position(ends[i]))
            ++j;
        if (j == i + 1 && (boundary_ends.empty() || boundary_ends[ends[i]]))
            mark(ends[i]);
        i = j;
    }
}

[[nodiscard]] std::vector<Ray> openEnds(const std::vector<Real>& segments);
[[nodiscard]] Real distanceToSegments(const Point2& x, const std::vector<Real>& segments,
                                      const std::vector<Ray>& rays);
} // namespace svmp::FE::level_set::detail
