/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "Core/Types.h"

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

// For a carried boundary, boundary_ends has one physical-wall flag per segment
// endpoint. A nodal zero polygon infers its open ends from segment incidence.
[[nodiscard]] std::vector<Ray> openEnds(const std::vector<Real>& segments,
                                        std::span<const std::uint8_t> boundary_ends = {});
[[nodiscard]] Real distanceToSegments(const Point2& x, const std::vector<Real>& segments,
                                      const std::vector<Ray>& rays);
} // namespace svmp::FE::level_set::detail
