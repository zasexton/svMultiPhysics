/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "Interfaces/detail/PlanarMaterialCutBuilder.h"
#include <boost/multiprecision/cpp_int.hpp>

namespace svmp::FE::interfaces::detail
{
using PlanarRational = boost::multiprecision::cpp_rational;
using ExactPlanarMoments = std::array<PlanarRational, 3>; // area, integral x, integral y

inline void addMoments(ExactPlanarMoments& sum, const ExactPlanarMoments& part)
{
    for (std::size_t j = 0; j < sum.size(); ++j) sum[j] += part[j];
}

struct PlanarMaterialChartMeasures {
    ExactPlanarMoments departure, image;
    PlanarRational integrated_area_change;
};

struct PlanarMaterialRegionMeasures {
    GlobalIndex parent;
    std::uint64_t region;
    ExactPlanarMoments moments;
};

struct PlanarMaterialOverlapMeasures {
    PlanarMaterialSourceId source;
    GlobalIndex target_parent;
    std::uint64_t target_region;
    ExactPlanarMoments departure, arrival;
};

void appendPlanarRational(std::vector<std::uint64_t>& words, const PlanarRational& value);
[[nodiscard]] PlanarRational readPlanarRational(std::span<const std::uint64_t>& words);
} // namespace svmp::FE::interfaces::detail
