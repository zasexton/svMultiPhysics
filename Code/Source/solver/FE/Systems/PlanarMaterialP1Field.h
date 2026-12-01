/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "Assembly/CutFieldDofMaps.h"
#include "Dofs/DofHandler.h"
#include "Dofs/PlanarMaterialP1Layout.h"

namespace svmp::FE::systems
{

/// One coefficient per connected scalar support and component. The handler
/// owns the symbolic cell union and the partition. Each integration layer
/// references just the three P1 supports incident to the quadrature rule.
struct PlanarMaterialP1Field {
    std::shared_ptr<const dofs::DofHandler> handler;
    LocalIndex components{};
    std::vector<assembly::CutFieldDofLayer> layers;
    std::shared_ptr<const dofs::PlanarMaterialP1Layout> scalar_layout;

    void registerMaps(assembly::CutFieldDofMaps& maps, FieldId field = INVALID_FIELD_ID) const;
};

/// Collective. Reuse the cut's scalar layout for every componentwise H1 field.
/// Global DOFs interleave components, while a ProductSpace element groups its
/// three basis functions by component.
[[nodiscard]] PlanarMaterialP1Field
buildPlanarMaterialP1Field(std::shared_ptr<const dofs::PlanarMaterialP1Layout> layout,
                           const interfaces::PlanarMaterialCut& cut, const assembly::IMeshAccess& mesh,
                           LocalIndex components, const CollectiveCommunicator& comm = {});

} // namespace svmp::FE::systems
