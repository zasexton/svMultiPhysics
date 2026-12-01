/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_CONSTRAINTS_BOUNDARY_FIELD_TRACE_H
#define SVMP_FE_CONSTRAINTS_BOUNDARY_FIELD_TRACE_H

#include "Assembly/CutFieldDofMaps.h"
#include "Geometry/CutQuadrature.h"
#include "Spaces/FaceRestriction.h"
#include "Spaces/ProductSpace.h"

#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

namespace svmp::FE::systems { class FESystem; }

namespace svmp::FE::constraints::detail {

using BoundaryRules = std::vector<const geometry::CutQuadratureRule*>;
using BoundaryRulesByFace = std::unordered_map<GlobalIndex, BoundaryRules>;

/// Positive-measure rules on the requested subset, grouped by local boundary face.
std::optional<BoundaryRulesByFace> activeBoundaryRules(
    const systems::FESystem& system, FieldId field, int physical_marker, int active_marker);

template<class Visit>
void visitBoundaryFieldTraces(const assembly::CutFieldDofMaps* maps, const dofs::DofMap& field,
                              GlobalIndex global_cell, LocalIndex facet, const BoundaryRules* selected,
                              Visit visit)
{
    const auto traces = maps ? maps->edgeTraces(&field, global_cell, facet) : std::nullopt;
    if (!traces) {
        visit(field, nullptr, selected);
        return;
    }
    BoundaryRules matching;
    for (const auto& trace : *traces) {
        if (selected) {
            matching.clear();
            for (const auto* rule : *selected) {
                if (rule->provenance.source_stable_id == trace.region)
                    matching.push_back(rule);
            }
            if (matching.empty())
                continue;
        }
        visit(*maps->select(&field, trace.region), &trace, selected ? &matching : nullptr);
    }
}


inline const spaces::FunctionSpace& scalarBoundarySpace(const spaces::FunctionSpace& space)
{
    const auto* product = dynamic_cast<const spaces::ProductSpace*>(&space);
    return product ? *product->base_space() : space;
}

/// The actual scalar field's trace layout on each visited cell. The per-call
/// cache also distinguishes hp levels whose geometry uses the same cell type.
class BoundaryFieldTraces {
public:
    const spaces::FaceRestriction& get(const spaces::FunctionSpace& scalar_space, ElementType cell_type)
    {
        const auto key = std::pair{cell_type, &scalar_space};
        const auto found = restrictions_.find(key);
        if (found != restrictions_.end()) return found->second;
        if (to_mesh_family(cell_type) == to_mesh_family(scalar_space.element_type()))
            return restrictions_.try_emplace(key, scalar_space).first->second;
        return restrictions_.try_emplace(key, cell_type, scalar_space.polynomial_order(), scalar_space.continuity(),
                                         scalar_space.element().basis().basis_type()).first->second;
    }

private:
    std::map<std::pair<ElementType, const spaces::FunctionSpace*>, spaces::FaceRestriction> restrictions_;
};

} // namespace svmp::FE::constraints::detail

#endif
