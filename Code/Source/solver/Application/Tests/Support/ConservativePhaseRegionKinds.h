/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for details.
 */

#pragma once

// The region kinds of the fixed conservative phase-region boxes the
// free-surface tests declare, with the morphology synonyms of the original
// qualification inputs, as data for FE::level_set::parseLevelSetPhaseRegionBoxes
// (no input path of the application reads region boxes).

#include "FE/Core/OptionSchema.h"

#include <string>

namespace application_test {

inline const svmp::FE::options::EnumCodec<std::string> conservativePhaseRegionKinds{
    .tokens = {{.value = "wall_film", .canonical = "wall_film"},
               {.value = "resolved_satellite", .canonical = "resolved_satellite", .synonyms = {"satellite"}},
               {.value = "sheet", .canonical = "sheet"},
               {.value = "rim", .canonical = "rim"},
               {.value = "observer", .canonical = "observer"}}};

} // namespace application_test
