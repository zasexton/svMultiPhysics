/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include <boost/multiprecision/cpp_int.hpp>

#include <array>
#include <cstdint>
#include <span>

namespace svmp::FE::interfaces::detail
{
using ExactPlanarPoint = std::array<boost::multiprecision::cpp_rational, 2>;

/// Consume one exact physical xy point from ownedBoundaryEndpointWords.
[[nodiscard]] ExactPlanarPoint readBoundaryPoint(std::span<const std::uint64_t>& words);
} // namespace svmp::FE::interfaces::detail
