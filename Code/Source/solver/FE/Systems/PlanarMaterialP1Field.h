/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "Assembly/CutFieldDofMaps.h"
#include "Dofs/DofHandler.h"
#include "Dofs/PlanarMaterialP1Layout.h"
#include "Systems/PlanarMaterialComponentBalance.h"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace svmp::FE::assembly
{
class CutIntegrationContext;
} // namespace svmp::FE::assembly

namespace svmp::FE::backends
{
class GenericVector;
} // namespace svmp::FE::backends

namespace svmp::FE::systems
{
class FESystem;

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

/// The owner's texts of a material region's services, supplied as data (as
/// level_set::LevelSetRecordLabels are). Each must outlive the region.
struct PlanarMaterialRegionTexts {
    PlanarMaterialFieldBalanceTexts balance; ///< the interval balance of the region's fields
    std::string_view stage_refusal;    ///< std::invalid_argument: no cut context, or the cut is not the region's
    std::string_view region_agreement; ///< label of the rank agreement of that check
    std::string_view layout_agreement; ///< label of the rank agreement of the material P1 layout
    std::string_view stage_agreement;  ///< label of the rank agreement of the field maps and the bound context
    std::string_view field_family;     ///< std::invalid_argument of planarMaterialFieldCellMap for these fields
};

/// One restricted field of a material region and its number of scalar components.
struct PlanarMaterialRestrictedField {
    FieldId field{INVALID_FIELD_ID};
    LocalIndex components{};
};

/**
 * One carried material region of a system, held as its FESystem attachment.
 *
 * Its restricted fields live on the material P1 support of each frozen material
 * map, in this order; the transport field, one of them, carries the values that
 * move the region. The identity members keep the names of
 * interfaces::CutInterfaceDomainRequest. transfer_weight weights the restricted
 * fields' transfers and balances between material epochs. Like the rest of the
 * planar family, a region lives on a fixed Triangle3 background with
 * componentwise P1 fields.
 */
struct PlanarMaterialRegion {
    FieldId level_set{INVALID_FIELD_ID};
    int interface_marker{-1};
    std::string generated_domain_id{};
    std::vector<PlanarMaterialRestrictedField> fields{};
    FieldId transport_field{INVALID_FIELD_ID};
    Real transfer_weight{};
    Real displacement_tolerance{1.e-9};
    PlanarMaterialRegionTexts texts{};
};

/// The material P1 layout of one frozen material map and the system's cut
/// context bound to that trajectory.
struct PlanarMaterialStage {
    std::shared_ptr<const dofs::PlanarMaterialP1Layout> layout;
    std::shared_ptr<const assembly::CutIntegrationContext> context;
};

/**
 * Collective on the system's communicator. For the frozen material map `cut` of
 * the system's region, build the material P1 layout and the restricted DOF maps
 * of every field of the region, in its order, and derive the system's current
 * cut context bound to that trajectory
 * (assembly::CutIntegrationContext::withPlanarMaterialTrajectory). The bound
 * context keeps the current context's other field maps. Every rank throws when
 * a rank has no cut context or a cut of another marker or domain, with the
 * region's texts, or has no region, with an FE text.
 */
[[nodiscard]] PlanarMaterialStage preparePlanarMaterialStage(const FESystem& system,
                                                             const interfaces::PlanarMaterialCut& cut,
                                                             Real map_elapsed, Real assembly_elapsed);

/**
 * Collective. The values that `vector` (FE order) holds for the restricted
 * field `field` of the system's region on the material layout `layout`: the
 * field's components of each layout row in turn, the region's component count
 * per row. Every rank throws when a rank's region does not list the field.
 */
[[nodiscard]] std::vector<Real> restrictedFieldComponentValues(const FESystem& system,
                                                               const backends::GenericVector* vector,
                                                               FieldId field,
                                                               const dofs::PlanarMaterialP1Layout& layout,
                                                               const CollectiveCommunicator& comm);

/**
 * The planar family's check of one field: an unknown volume-cell field of the
 * fixed Triangle3 background in a continuous degree-one space with `components`
 * scalar components and three cell DOFs per component. Returns the field's
 * background cell map; throws std::invalid_argument with `refusal` otherwise.
 * Rank-local.
 */
[[nodiscard]] const dofs::DofMap& planarMaterialFieldCellMap(const FESystem& system, FieldId field,
                                                             LocalIndex components, std::string_view refusal);

} // namespace svmp::FE::systems
