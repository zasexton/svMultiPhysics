/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Constraints/LevelSetActiveSideVertexDirichletConstraint.h"

#include "Constraints/BoundaryDofOwnerCompletion.h"

#include "Assembly/CutIntegrationContext.h"
#include "Dofs/EntityDofMap.h"
#include "Core/Logger.h"
#include "Core/LogRecord.h"
#include "Core/WordDigest.h"
#include "Spaces/FunctionSpace.h"
#include "Systems/FESystem.h"
#include "Systems/SystemCollectives.h"
#include "Core/EnvironmentNames.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#  include "Mesh/Fields/MeshFields.h"
#  include "Mesh/Mesh.h"
#endif

namespace svmp {
namespace FE {
namespace constraints {

namespace {

[[nodiscard]] bool activeSideSupportEnvFlag(const char* name)
{
    const char* env = environment::value(name);
    return env != nullptr && env[0] != '\0' && std::string(env) != "0";
}

[[nodiscard]] const char* sideName(LevelSetConstraintSide side) noexcept
{
    return side == LevelSetConstraintSide::Negative ? "Negative" : "Positive";
}

[[nodiscard]] bool isActive(Real phi, Real isovalue, LevelSetConstraintSide side) noexcept
{
    return side == LevelSetConstraintSide::Negative ? phi <= isovalue : phi >= isovalue;
}

[[nodiscard]] bool hasPositiveActiveSideMeasure(
    Real phi,
    Real isovalue,
    LevelSetConstraintSide side) noexcept
{
    return side == LevelSetConstraintSide::Negative ? phi < isovalue : phi > isovalue;
}

[[nodiscard]] geometry::CutIntegrationSide toCutIntegrationSide(
    LevelSetConstraintSide side) noexcept
{
    return side == LevelSetConstraintSide::Negative
               ? geometry::CutIntegrationSide::Negative
               : geometry::CutIntegrationSide::Positive;
}

[[nodiscard]] std::string formatRuns(const std::vector<GlobalIndex>& values,
                                     std::size_t max_runs = 8u)
{
    if (values.empty()) {
        return "none";
    }

    std::ostringstream oss;
    std::size_t emitted = 0u;
    std::size_t i = 0u;
    while (i < values.size() && emitted < max_runs) {
        const auto begin = values[i];
        auto end = begin;
        ++i;
        while (i < values.size() && values[i] == end + 1) {
            end = values[i];
            ++i;
        }
        if (emitted > 0u) {
            oss << '|';
        }
        oss << begin;
        if (end != begin) {
            oss << '-' << end;
        }
        ++emitted;
    }
    if (i < values.size()) {
        oss << "|...";
    }
    return oss.str();
}

[[nodiscard]] std::string formatDofList(std::span<const GlobalIndex> values)
{
    if (values.empty()) {
        return "none";
    }
    std::ostringstream oss;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0u) {
            oss << '|';
        }
        oss << values[i];
    }
    return oss.str();
}

[[nodiscard]] const char* entityKindName(dofs::EntityKind kind) noexcept
{
    switch (kind) {
    case dofs::EntityKind::Vertex:
        return "Vertex";
    case dofs::EntityKind::Edge:
        return "Edge";
    case dofs::EntityKind::Face:
        return "Face";
    case dofs::EntityKind::Cell:
        return "Cell";
    }
    return "Unknown";
}

void appendSampleDofsFromEnv(const char* raw, std::vector<GlobalIndex>& out)
{
    if (raw == nullptr || raw[0] == '\0') {
        return;
    }

    std::string text(raw);
    for (auto& ch : text) {
        if (ch == ',' || ch == '|' || ch == ';') {
            ch = ' ';
        }
    }

    std::istringstream stream(text);
    std::string token;
    while (stream >> token) {
        const auto dash_pos = token.find('-', token[0] == '-' ? 1u : 0u);
        try {
            if (dash_pos != std::string::npos) {
                const auto first = static_cast<GlobalIndex>(
                    std::stoll(token.substr(0u, dash_pos)));
                const auto last = static_cast<GlobalIndex>(
                    std::stoll(token.substr(dash_pos + 1u)));
                const auto step = first <= last ? GlobalIndex{1} : GlobalIndex{-1};
                for (GlobalIndex value = first;; value += step) {
                    out.push_back(value);
                    if (value == last) {
                        break;
                    }
                }
            } else {
                out.push_back(static_cast<GlobalIndex>(std::stoll(token)));
            }
        } catch (const std::exception&) {
            svmp::FE::logRecord(
                svmp::FE::LogRecord("LevelSetActiveSideVertexDirichletConstraint", "sample DOF token skipped")
                    .diagnostic("level_set_active_side_vertex_constraint_sample_parse")
                    .quoted("skipped_token", token));
        }
    }
}

[[nodiscard]] std::vector<GlobalIndex> sampledConstraintDofs()
{
    std::vector<GlobalIndex> out;
    appendSampleDofsFromEnv(
        environment::value("SVMP_LEVEL_SET_ACTIVE_CONSTRAINT_SAMPLE_DOFS"), out);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

struct EntityDofSupportCounts {
    std::size_t vertex{0u};
    std::size_t edge{0u};
    std::size_t face{0u};
    std::size_t cell{0u};
    std::size_t unknown{0u};
};

void incrementEntityDofCount(EntityDofSupportCounts& counts,
                             const dofs::EntityDofMap& entity_map,
                             GlobalIndex local_dof)
{
    const auto entity = entity_map.getDofEntity(local_dof);
    if (!entity.has_value()) {
        ++counts.unknown;
        return;
    }

    switch (entity->kind) {
    case dofs::EntityKind::Vertex:
        ++counts.vertex;
        break;
    case dofs::EntityKind::Edge:
        ++counts.edge;
        break;
    case dofs::EntityKind::Face:
        ++counts.face;
        break;
    case dofs::EntityKind::Cell:
        ++counts.cell;
        break;
    }
}

struct LevelSetVertexView {
    const Real* values{nullptr};
    std::size_t components{0};
    std::size_t entity_count{0};
};

[[nodiscard]] LevelSetVertexView levelSetVertexView(
    const systems::FESystem& system,
    const std::string& field_name,
    GlobalIndex min_vertices)
{
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    const auto* native_mesh = system.mesh();
    if (native_mesh == nullptr) {
        throw std::runtime_error(
            "LevelSetActiveSideVertexDirichletConstraint: native mesh support is required");
    }

    const auto& mesh = native_mesh->local_mesh();
    if (!MeshFields::has_field(mesh, EntityKind::Vertex, field_name)) {
        throw std::runtime_error(
            "LevelSetActiveSideVertexDirichletConstraint: missing vertex level-set field '" +
            field_name + "'");
    }

    const auto handle = MeshFields::get_field_handle(mesh, EntityKind::Vertex, field_name);
    if (MeshFields::field_type(mesh, handle) != FieldScalarType::Float64) {
        throw std::runtime_error(
            "LevelSetActiveSideVertexDirichletConstraint: vertex level-set field '" +
            field_name + "' must be Float64");
    }

    const auto components = MeshFields::field_components(mesh, handle);
    if (components < 1u) {
        throw std::runtime_error(
            "LevelSetActiveSideVertexDirichletConstraint: vertex level-set field '" +
            field_name + "' has no scalar component");
    }

    const auto entity_count = MeshFields::field_entity_count(mesh, handle);
    if (entity_count < static_cast<std::size_t>(min_vertices)) {
        throw std::runtime_error(
            "LevelSetActiveSideVertexDirichletConstraint: vertex level-set field '" +
            field_name + "' has fewer entries than the constrained field");
    }

    const auto* values = MeshFields::field_data_as<Real>(mesh, handle);
    if (values == nullptr) {
        throw std::runtime_error(
            "LevelSetActiveSideVertexDirichletConstraint: vertex level-set field '" +
            field_name + "' has no data");
    }
    return LevelSetVertexView{values, components, entity_count};
#else
    (void)system;
    (void)field_name;
    (void)min_vertices;
    throw std::runtime_error(
        "LevelSetActiveSideVertexDirichletConstraint: native mesh support is required");
#endif
}

} // namespace

LevelSetActiveSideVertexDirichletConstraint::
    LevelSetActiveSideVertexDirichletConstraint(FieldId field,
                                                std::string level_set_field_name,
                                                LevelSetConstraintSide active_side,
                                                Real isovalue,
                                                Real inactive_value,
                                                int interface_marker)
    : field_(field)
    , level_set_field_name_(std::move(level_set_field_name))
    , active_side_(active_side)
    , isovalue_(isovalue)
    , inactive_value_(inactive_value)
    , interface_marker_(interface_marker)
{
    if (field_ == INVALID_FIELD_ID) {
        throw std::invalid_argument(
            "LevelSetActiveSideVertexDirichletConstraint: invalid FieldId");
    }
    if (level_set_field_name_.empty()) {
        throw std::invalid_argument(
            "LevelSetActiveSideVertexDirichletConstraint: level-set field name is required");
    }
}

void LevelSetActiveSideVertexDirichletConstraint::apply(
    const systems::FESystem& system,
    AffineConstraints& constraints)
{
    last_record_.reset();
    const auto& rec = system.fieldRecord(field_);
    if (!rec.space) {
        throw std::invalid_argument(
            "LevelSetActiveSideVertexDirichletConstraint: field has no function space");
    }
    const bool scalar_or_product_h1 =
        rec.space->space_type() == spaces::SpaceType::H1 ||
        rec.space->space_type() == spaces::SpaceType::Product;
    if (!scalar_or_product_h1 ||
        rec.space->continuity() != Continuity::C0 ||
        rec.space->value_dimension() != rec.components ||
        rec.space->element().basis().is_vector_valued()) {
        throw std::invalid_argument(
            "LevelSetActiveSideVertexDirichletConstraint requires an H1/C0 scalar field or Product H1 vector field");
    }

    const auto& dh = system.fieldDofHandler(field_);
    const auto* entity_map = dh.getEntityDofMap();
    if (entity_map == nullptr) {
        throw std::invalid_argument(
            "LevelSetActiveSideVertexDirichletConstraint: field DofHandler has no EntityDofMap");
    }

    const auto n_vertices = entity_map->numVertices();
    const auto level_set = levelSetVertexView(system, level_set_field_name_, n_vertices);
    const auto offset = system.fieldDofOffset(field_);
    const auto& owned = system.dofHandler().getPartition().locallyOwned();
    const auto n_field_dofs = dh.getNumDofs();
    std::vector<unsigned char> routed_dof_support(
        static_cast<std::size_t>(n_field_dofs), static_cast<unsigned char>(0));

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    const auto& mesh = system.mesh()->local_mesh();
    std::vector<unsigned char> has_active_support(
        static_cast<std::size_t>(n_vertices), static_cast<unsigned char>(0));
    std::vector<unsigned char> has_active_dof_support(
        static_cast<std::size_t>(n_field_dofs), static_cast<unsigned char>(0));
    std::vector<Real> active_dof_retained_measure(
        static_cast<std::size_t>(n_field_dofs), Real{0.0});
    std::vector<Real> active_dof_min_volume_fraction(
        static_cast<std::size_t>(n_field_dofs),
        std::numeric_limits<Real>::infinity());
    std::vector<Real> active_dof_max_volume_fraction(
        static_cast<std::size_t>(n_field_dofs),
        -std::numeric_limits<Real>::infinity());
    std::vector<std::size_t> active_dof_retained_rule_count(
        static_cast<std::size_t>(n_field_dofs), std::size_t{0u});
    std::size_t active_support_cells = 0u;
    std::size_t active_support_cells_from_volume_support = 0u;
    std::size_t active_support_cells_from_cut_adjacent_facets = 0u;
    std::string support_mode = "cell_patch";
    std::vector<unsigned char> active_cell_seen(
        mesh.n_cells(), static_cast<unsigned char>(0));
    // Owner-routed support: a cell's activity counts only on the rank that
    // owns it (or, for a cut-adjacent facet, on a rank owning either cell);
    // the marks of DOFs a rank does not own reach their owners below.  This
    // keeps the owned DOFs' decisions independent of ghost cut data.
    const auto& mesh_access = system.meshAccess();
    std::vector<unsigned char> routed_cell_seen(
        mesh.n_cells(), static_cast<unsigned char>(0));
    const auto routed_mark_cell = [&](GlobalIndex cell) {
        if (cell < 0 || static_cast<std::size_t>(cell) >= mesh.n_cells() ||
            routed_cell_seen[static_cast<std::size_t>(cell)] != static_cast<unsigned char>(0)) {
            return;
        }
        routed_cell_seen[static_cast<std::size_t>(cell)] = static_cast<unsigned char>(1);
        for (const auto local_dof : dh.getCellDofs(cell)) {
            if (local_dof >= 0 && local_dof < n_field_dofs) {
                routed_dof_support[static_cast<std::size_t>(local_dof)] =
                    static_cast<unsigned char>(1);
            }
        }
    };
    const auto mark_local_dof_active = [&](GlobalIndex local_dof,
                                           const char* entity_name,
                                           GlobalIndex entity_id) {
        if (local_dof < 0 || local_dof >= n_field_dofs) {
            std::ostringstream oss;
            oss << "LevelSetActiveSideVertexDirichletConstraint: "
                << entity_name << ' ' << entity_id
                << " references field DOF " << local_dof
                << " outside field '" << rec.name << "'";
            throw std::runtime_error(oss.str());
        }
        has_active_dof_support[static_cast<std::size_t>(local_dof)] =
            static_cast<unsigned char>(1);
    };
    const auto mark_vertex_support = [&](GlobalIndex vertex) {
        if (vertex < 0 || vertex >= n_vertices) {
            return;
        }
        has_active_support[static_cast<std::size_t>(vertex)] =
            static_cast<unsigned char>(1);
        for (const auto local_dof : entity_map->getVertexDofs(vertex)) {
            mark_local_dof_active(local_dof, "vertex", vertex);
        }
    };
    const auto mark_cell_active = [&](GlobalIndex cell) -> bool {
        if (cell < 0 || static_cast<std::size_t>(cell) >= mesh.n_cells()) {
            std::ostringstream oss;
            oss << "LevelSetActiveSideVertexDirichletConstraint: active support references cell "
                << cell << " outside the mesh";
            throw std::runtime_error(oss.str());
        }
        if (active_cell_seen[static_cast<std::size_t>(cell)] !=
            static_cast<unsigned char>(0)) {
            return false;
        }
        active_cell_seen[static_cast<std::size_t>(cell)] =
            static_cast<unsigned char>(1);
        ++active_support_cells;

        for (const auto local_dof : dh.getCellDofs(cell)) {
            mark_local_dof_active(local_dof, "cell", cell);
        }

        const auto [vertices, count] =
            mesh.cell_vertices_span(static_cast<index_t>(cell));
        if (vertices == nullptr || count == 0u) {
            return true;
        }
        for (std::size_t i = 0; i < count; ++i) {
            mark_vertex_support(static_cast<GlobalIndex>(vertices[i]));
        }
        return true;
    };
    const auto record_retained_rule_support =
        [&](GlobalIndex cell, const geometry::CutQuadratureRule& rule) {
        if (cell < 0 || static_cast<std::size_t>(cell) >= mesh.n_cells()) {
            return;
        }
        const Real measure =
            std::isfinite(rule.measure) && rule.measure > Real{0.0}
                ? rule.measure
                : Real{0.0};
        const bool have_volume_fraction =
            std::isfinite(rule.volume_fraction);
        for (const auto local_dof : dh.getCellDofs(cell)) {
            if (local_dof < 0 || local_dof >= n_field_dofs) {
                continue;
            }
            const auto idx = static_cast<std::size_t>(local_dof);
            active_dof_retained_measure[idx] += measure;
            ++active_dof_retained_rule_count[idx];
            if (have_volume_fraction) {
                active_dof_min_volume_fraction[idx] =
                    std::min(active_dof_min_volume_fraction[idx],
                             rule.volume_fraction);
                active_dof_max_volume_fraction[idx] =
                    std::max(active_dof_max_volume_fraction[idx],
                             rule.volume_fraction);
            }
        }
    };
    const auto* cut_context = system.cutIntegrationContext();
    if (cut_context != nullptr) {
        cut_context->assertAllLevelSetGeometrySnapshotsCurrent(
            system.meshAccess());
    }
    const bool has_retained_generated_volume_support =
        interface_marker_ >= 0 && cut_context != nullptr &&
        cut_context->hasGeneratedVolumeMarker(interface_marker_);
    if (has_retained_generated_volume_support) {
        support_mode = "retained_cut_volume";
        const auto active_rule_indices =
            cut_context->generatedVolumeRuleIndexSpanForMarkerAndSide(
                interface_marker_,
                toCutIntegrationSide(active_side_));
        const auto& metadata = cut_context->metadata();
        const auto& volume_rules = cut_context->volumeRules();
        for (const auto index : active_rule_indices) {
            if (index >= metadata.size()) {
                continue;
            }
            const auto& rule_metadata = metadata[index];
            const auto cell = rule_metadata.parent_entity >= 0
                                  ? rule_metadata.parent_entity
                                  : rule_metadata.cell;
            if (index < volume_rules.size()) {
                record_retained_rule_support(
                    static_cast<GlobalIndex>(cell), volume_rules[index]);
            }
            if (mark_cell_active(static_cast<GlobalIndex>(cell))) {
                ++active_support_cells_from_volume_support;
            }
            if (mesh_access.isOwnedCell(static_cast<GlobalIndex>(cell))) {
                routed_mark_cell(static_cast<GlobalIndex>(cell));
            }
        }
    } else {
        for (GlobalIndex cell = 0;
             cell < static_cast<GlobalIndex>(mesh.n_cells());
             ++cell) {
            const auto [vertices, count] =
                mesh.cell_vertices_span(static_cast<index_t>(cell));
            if (vertices == nullptr || count == 0u) {
                continue;
            }

            bool cell_has_active_measure = false;
            for (std::size_t i = 0; i < count; ++i) {
                const auto vertex = static_cast<GlobalIndex>(vertices[i]);
                if (vertex < 0 ||
                    static_cast<std::size_t>(vertex) >= level_set.entity_count) {
                    std::ostringstream oss;
                    oss << "LevelSetActiveSideVertexDirichletConstraint: cell "
                        << cell << " references vertex " << vertex
                        << " outside level-set field '" << level_set_field_name_
                        << "'";
                    throw std::runtime_error(oss.str());
                }
                const auto phi = level_set.values[
                    static_cast<std::size_t>(vertex) * level_set.components];
                if (hasPositiveActiveSideMeasure(phi, isovalue_, active_side_)) {
                    cell_has_active_measure = true;
                    break;
                }
            }
            if (cell_has_active_measure) {
                if (mark_cell_active(cell)) {
                    ++active_support_cells_from_volume_support;
                }
                if (mesh_access.isOwnedCell(cell)) {
                    routed_mark_cell(cell);
                }
            }
        }
    }

    if (has_retained_generated_volume_support) {
        const auto* facet_set =
            cut_context->facetSetHandleForMarkerAndSide(
                interface_marker_, toCutIntegrationSide(active_side_));
        if (facet_set != nullptr && facet_set->hasFacetMetadata()) {
            support_mode += "+cut_adjacent_facets";
            // A facet gradient jump evaluates the complete bases from both
            // adjacent cells, so its support cannot be limited to trace DOFs.
            for (const auto& facet : facet_set->facet_metadata) {
                if (facet.first_cell >= static_cast<MeshIndex>(0) &&
                    mark_cell_active(
                        static_cast<GlobalIndex>(facet.first_cell))) {
                    ++active_support_cells_from_cut_adjacent_facets;
                }
                if (facet.second_cell >= static_cast<MeshIndex>(0) &&
                    mark_cell_active(
                        static_cast<GlobalIndex>(facet.second_cell))) {
                    ++active_support_cells_from_cut_adjacent_facets;
                }
                const bool first_owned =
                    facet.first_cell >= static_cast<MeshIndex>(0) &&
                    mesh_access.isOwnedCell(static_cast<GlobalIndex>(facet.first_cell));
                const bool second_owned =
                    facet.second_cell >= static_cast<MeshIndex>(0) &&
                    mesh_access.isOwnedCell(static_cast<GlobalIndex>(facet.second_cell));
                if (first_owned || second_owned) {
                    routed_mark_cell(static_cast<GlobalIndex>(facet.first_cell));
                    routed_mark_cell(static_cast<GlobalIndex>(facet.second_cell));
                }
            }
        }
    } else if (interface_marker_ >= 0 && cut_context != nullptr &&
               cut_context->facetSetHandleForMarkerAndSide(
                   interface_marker_,
                   toCutIntegrationSide(active_side_)) != nullptr) {
        support_mode += "+cut_adjacent_facets_skipped_no_retained_volume";
    }
#else
    std::vector<unsigned char> has_active_support(
        static_cast<std::size_t>(n_vertices), static_cast<unsigned char>(0));
    std::vector<unsigned char> has_active_dof_support(
        static_cast<std::size_t>(n_field_dofs), static_cast<unsigned char>(0));
    std::vector<Real> active_dof_retained_measure(
        static_cast<std::size_t>(n_field_dofs), Real{0.0});
    std::vector<Real> active_dof_min_volume_fraction(
        static_cast<std::size_t>(n_field_dofs),
        std::numeric_limits<Real>::infinity());
    std::vector<Real> active_dof_max_volume_fraction(
        static_cast<std::size_t>(n_field_dofs),
        -std::numeric_limits<Real>::infinity());
    std::vector<std::size_t> active_dof_retained_rule_count(
        static_cast<std::size_t>(n_field_dofs), std::size_t{0u});
    std::size_t active_support_cells = 0u;
    std::size_t active_support_cells_from_volume_support = 0u;
    std::size_t active_support_cells_from_cut_adjacent_facets = 0u;
    std::string support_mode = "cell_patch";
#endif

    // Owned DOFs take their support from the owner-routed marks: the owner
    // of every marked cell (or facet) sends the marks of DOFs it does not own
    // to their owners.  With complete ghost cut data this equals the local
    // marking of every local cell (bitwise); it no longer depends on ghost
    // cells beyond the owned DOFs' own cells.  SVMP_ACTIVE_SIDE_LOCAL_SUPPORT=1
    // keeps the local marking; SVMP_ACTIVE_SIDE_SUPPORT_CHECK=1 compares both.
    {
        std::vector<GlobalIndex> marked;
        for (GlobalIndex local_dof = 0; local_dof < n_field_dofs; ++local_dof) {
            if (routed_dof_support[static_cast<std::size_t>(local_dof)] !=
                static_cast<unsigned char>(0)) {
                marked.push_back(offset + local_dof);
            }
        }
        std::vector<Real> no_payload;
        (void)completeOwnedBoundaryDofs(system, marked, no_payload, 0u, {});
        for (const auto dof : marked) {
            const auto local_dof = dof - offset;
            if (owned.contains(dof) && local_dof >= 0 && local_dof < n_field_dofs) {
                routed_dof_support[static_cast<std::size_t>(local_dof)] =
                    static_cast<unsigned char>(1);
            }
        }

        if (activeSideSupportEnvFlag("SVMP_ACTIVE_SIDE_SUPPORT_CHECK")) {
            long long mismatches = 0;
            GlobalIndex first_mismatch = INVALID_GLOBAL_INDEX;
            for (GlobalIndex local_dof = 0; local_dof < n_field_dofs; ++local_dof) {
                if (!owned.contains(offset + local_dof)) {
                    continue;
                }
                const bool local = has_active_dof_support[static_cast<std::size_t>(local_dof)] !=
                                   static_cast<unsigned char>(0);
                const bool routed = routed_dof_support[static_cast<std::size_t>(local_dof)] !=
                                    static_cast<unsigned char>(0);
                if (local != routed) {
                    if (mismatches == 0) {
                        first_mismatch = offset + local_dof;
                    }
                    ++mismatches;
                }
            }
            const auto total = systems::collectiveSumSize(
                static_cast<std::size_t>(mismatches),
                systems::activeCollectiveCommunicator(system.dofHandler()));
            if (total != 0) {
                std::ostringstream oss;
                oss << "LevelSetActiveSideVertexDirichletConstraint: SVMP_ACTIVE_SIDE_SUPPORT_CHECK: "
                    << total << " owned DOF support decisions differ between the local and the "
                    << "owner-routed marking (field '" << rec.name << "'";
                if (mismatches > 0) {
                    oss << ", first here: DOF " << first_mismatch;
                }
                oss << ")";
                throw std::runtime_error(oss.str());
            }
        }
        if (!activeSideSupportEnvFlag("SVMP_ACTIVE_SIDE_LOCAL_SUPPORT")) {
            for (GlobalIndex local_dof = 0; local_dof < n_field_dofs; ++local_dof) {
                if (owned.contains(offset + local_dof)) {
                    has_active_dof_support[static_cast<std::size_t>(local_dof)] =
                        routed_dof_support[static_cast<std::size_t>(local_dof)];
                }
            }
        }
    }

    // The INFO diagnostic at the end is built only when the logger prints
    // it; the per-entity counts and inactive lists exist only for it.
    const bool log_constraint_diagnostic =
        Logger::instance().get_level() <= LogLevel::INFO;
    std::vector<GlobalIndex> inactive_vertices;
    inactive_vertices.reserve(static_cast<std::size_t>(n_vertices));
    std::vector<GlobalIndex> inactive_dofs;
    inactive_dofs.reserve(static_cast<std::size_t>(n_field_dofs));
    std::size_t active_sign_vertices = 0u;
    std::size_t active_support_vertices = 0u;
    std::size_t active_support_dofs = 0u;
    std::size_t inactive_sign_vertices_with_support = 0u;
    std::size_t active_sign_vertices_without_support = 0u;
    std::size_t constrained_dofs = 0u;
    EntityDofSupportCounts active_support_by_entity;
    EntityDofSupportCounts inactive_by_entity;
    EntityDofSupportCounts constrained_owned_by_entity;

    for (GlobalIndex vertex = 0; vertex < n_vertices; ++vertex) {
        const auto phi = level_set.values[
            static_cast<std::size_t>(vertex) * level_set.components];
        const bool active_sign = isActive(phi, isovalue_, active_side_);
        const bool active_support =
            has_active_support[static_cast<std::size_t>(vertex)] !=
            static_cast<unsigned char>(0);
        if (active_sign) {
            ++active_sign_vertices;
        }
        if (active_support) {
            ++active_support_vertices;
            if (!active_sign) {
                ++inactive_sign_vertices_with_support;
            }
            continue;
        }
        if (isActive(phi, isovalue_, active_side_)) {
            ++active_sign_vertices_without_support;
        }

        if (log_constraint_diagnostic) {
            inactive_vertices.push_back(vertex);
        }
    }

    for (GlobalIndex local_dof = 0; local_dof < n_field_dofs; ++local_dof) {
        if (has_active_dof_support[static_cast<std::size_t>(local_dof)] !=
            static_cast<unsigned char>(0)) {
            ++active_support_dofs;
            if (log_constraint_diagnostic) {
                incrementEntityDofCount(
                    active_support_by_entity, *entity_map, local_dof);
            }
            continue;
        }

        if (log_constraint_diagnostic) {
            inactive_dofs.push_back(local_dof);
            incrementEntityDofCount(inactive_by_entity, *entity_map, local_dof);
        }
        const GlobalIndex dof = offset + local_dof;
        if (owned.contains(dof)) {
            // Precedence: a DOF already slaved by another constraint (e.g.
            // small-cut aggregation to an active-side polynomial) is fully
            // determined by its masters, so this inactive-side pin has no
            // singular mode left to remove. Later strong Dirichlet callers
            // may still replace master-bearing lines explicitly.
            if (constraints.isConstrained(dof)) {
                continue;
            }
            constraints.addDirichlet(dof, inactive_value_);
            ++constrained_dofs;
            if (log_constraint_diagnostic) {
                incrementEntityDofCount(
                    constrained_owned_by_entity, *entity_map, local_dof);
            }
        }
    }

    for (const auto local_dof : sampledConstraintDofs()) {
        svmp::FE::LogRecord sample("LevelSetActiveSideVertexDirichletConstraint", "active-side vertex constraint sample");
        sample.diagnostic("level_set_active_side_vertex_constraint_sample")
            .quoted("field", rec.name)
            .quoted("level_set_field", level_set_field_name_)
            .value("local_dof", local_dof);
        if (local_dof < 0 || local_dof >= n_field_dofs) {
            sample.text("status", "out_of_range")
                .value("total_dofs", n_field_dofs);
            svmp::FE::logRecord(sample);
            continue;
        }

        const GlobalIndex global_dof = offset + local_dof;
        const bool owned_dof = owned.contains(global_dof);
        const bool active_dof_support =
            has_active_dof_support[static_cast<std::size_t>(local_dof)] !=
            static_cast<unsigned char>(0);
        sample.text("status", "ok")
            .value("global_dof", global_dof)
            .value("owned", (owned_dof ? 1 : 0))
            .value("active_dof_support", (active_dof_support ? 1 : 0))
            .value("inactive_constraint", (active_dof_support ? 0 : 1))
            .value("constrained_owned", ((!active_dof_support && owned_dof) ? 1 : 0))
            .value("retained_rule_count", active_dof_retained_rule_count[static_cast<std::size_t>(local_dof)])
            .value("retained_measure", active_dof_retained_measure[static_cast<std::size_t>(local_dof)]);
        if (active_dof_retained_rule_count[
                static_cast<std::size_t>(local_dof)] > 0u &&
            std::isfinite(active_dof_min_volume_fraction[
                static_cast<std::size_t>(local_dof)])) {
            sample.value("retained_min_volume_fraction", active_dof_min_volume_fraction[static_cast<std::size_t>(local_dof)])
                .value("retained_max_volume_fraction", active_dof_max_volume_fraction[static_cast<std::size_t>(local_dof)]);
        } else {
            sample.text("retained_min_volume_fraction", "none")
                .text("retained_max_volume_fraction", "none");
        }

        const auto entity = entity_map->getDofEntity(local_dof);
        if (!entity.has_value()) {
            sample.text("entity_kind", "Unknown")
                .text("entity_id", "-1")
                .text("entity_dofs", "none");
            svmp::FE::logRecord(sample);
            continue;
        }

        sample.value("entity_kind", entityKindName(entity->kind))
            .value("entity_id", entity->id)
            .value("entity_dofs", formatDofList(entity_map->getEntityDofs(entity->kind, entity->id)));
        if (entity->kind == dofs::EntityKind::Vertex &&
            entity->id >= 0 && entity->id < n_vertices) {
            const auto vertex = entity->id;
            const auto phi = level_set.values[
                static_cast<std::size_t>(vertex) * level_set.components];
            const bool active_sign = isActive(phi, isovalue_, active_side_);
            const bool active_support =
                has_active_support[static_cast<std::size_t>(vertex)] !=
                static_cast<unsigned char>(0);
            sample.value("vertex_phi", phi)
                .value("vertex_active_sign", (active_sign ? 1 : 0))
                .value("vertex_active_support", (active_support ? 1 : 0));
        }
        svmp::FE::logRecord(sample);
    }

    if (!log_constraint_diagnostic) {
        return;
    }
    last_record_.emplace(
        svmp::FE::LogRecord("LevelSetActiveSideVertexDirichletConstraint", "active-side vertex constraint")
            .diagnostic("level_set_active_side_vertex_constraint")
            .quoted("field", rec.name)
            .quoted("level_set_field", level_set_field_name_)
            .value("active_side", sideName(active_side_))
            .value("isovalue", isovalue_)
            .value("support_mode", support_mode)
            .value("interface_marker", interface_marker_)
            .value("total_vertices", n_vertices)
            .value("active_sign_vertices", active_sign_vertices)
            .value("active_support_cells", active_support_cells)
            .value("active_support_cells_from_volume_support", active_support_cells_from_volume_support)
            .value("active_support_cells_from_cut_adjacent_facets", active_support_cells_from_cut_adjacent_facets)
            .value("active_support_vertices", active_support_vertices)
            .value("total_dofs", n_field_dofs)
            .value("active_support_dofs", active_support_dofs)
            .value("active_support_vertex_dofs", active_support_by_entity.vertex)
            .value("active_support_edge_dofs", active_support_by_entity.edge)
            .value("active_support_face_dofs", active_support_by_entity.face)
            .value("active_support_cell_dofs", active_support_by_entity.cell)
            .value("active_support_unknown_dofs", active_support_by_entity.unknown)
            .value("active_sign_vertices_without_support", active_sign_vertices_without_support)
            .value("inactive_sign_vertices_with_support", inactive_sign_vertices_with_support)
            .value("inactive_vertices", inactive_vertices.size())
            .value("inactive_dofs", inactive_dofs.size())
            .value("inactive_vertex_dofs", inactive_by_entity.vertex)
            .value("inactive_edge_dofs", inactive_by_entity.edge)
            .value("inactive_face_dofs", inactive_by_entity.face)
            .value("inactive_cell_dofs", inactive_by_entity.cell)
            .value("inactive_unknown_dofs", inactive_by_entity.unknown)
            .value("constrained_owned_dofs", constrained_dofs)
            .value("constrained_owned_vertex_dofs", constrained_owned_by_entity.vertex)
            .value("constrained_owned_edge_dofs", constrained_owned_by_entity.edge)
            .value("constrained_owned_face_dofs", constrained_owned_by_entity.face)
            .value("constrained_owned_cell_dofs", constrained_owned_by_entity.cell)
            .value("constrained_owned_unknown_dofs", constrained_owned_by_entity.unknown)
            .value("inactive_vertex_runs", formatRuns(inactive_vertices))
            .value("inactive_dof_runs", formatRuns(inactive_dofs)));
    svmp::FE::logRecord(*last_record_);
}

std::optional<ConstraintInputKey> LevelSetActiveSideVertexDirichletConstraint::inputKey(
    const systems::FESystem& system)
{
    if (!sampledConstraintDofs().empty() ||
        activeSideSupportEnvFlag("SVMP_ACTIVE_SIDE_SUPPORT_CHECK")) {
        return std::nullopt;
    }
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    const auto* entity_map = system.fieldDofHandler(field_).getEntityDofMap();
    if (entity_map == nullptr) {
        return std::nullopt;
    }
    const auto level_set =
        levelSetVertexView(system, level_set_field_name_, entity_map->numVertices());
    WordPairDigest key(kWordsStandardBasis);
    key.append(activeSideSupportEnvFlag("SVMP_ACTIVE_SIDE_LOCAL_SUPPORT") ? 1u : 0u);
    key.append(Logger::instance().get_level() <= LogLevel::INFO ? 1u : 0u);
    key.append(static_cast<std::uint64_t>(level_set.components));
    key.append(static_cast<std::uint64_t>(level_set.entity_count));
    // Two bits per vertex, 32 vertices per word: the non-strict sign test of
    // the record and the strict one of the cell-patch support both follow.
    std::uint64_t packed = 0u;
    for (std::size_t vertex = 0u; vertex < level_set.entity_count; ++vertex) {
        const auto phi = level_set.values[vertex * level_set.components];
        const std::uint64_t sign = phi < isovalue_    ? 0u
                                   : phi > isovalue_  ? 2u
                                   : phi == isovalue_ ? 1u
                                                      : 3u;
        packed |= sign << (2u * (vertex % 32u));
        if (vertex % 32u == 31u) {
            key.append(packed);
            packed = 0u;
        }
    }
    key.append(packed);

    const auto* cut_context = system.cutIntegrationContext();
    if (cut_context != nullptr) {
        cut_context->assertAllLevelSetGeometrySnapshotsCurrent(system.meshAccess());
    }
    const bool has_retained_generated_volume_support =
        interface_marker_ >= 0 && cut_context != nullptr &&
        cut_context->hasGeneratedVolumeMarker(interface_marker_);
    key.append(has_retained_generated_volume_support ? 1u : 0u);
    if (has_retained_generated_volume_support) {
        const auto active_rule_indices =
            cut_context->generatedVolumeRuleIndexSpanForMarkerAndSide(
                interface_marker_, toCutIntegrationSide(active_side_));
        const auto& metadata = cut_context->metadata();
        key.append(static_cast<std::uint64_t>(active_rule_indices.size()));
        for (const auto index : active_rule_indices) {
            if (index >= metadata.size()) {
                key.append(~std::uint64_t{0u});
                continue;
            }
            const auto& rule_metadata = metadata[index];
            const auto cell = rule_metadata.parent_entity >= 0 ? rule_metadata.parent_entity
                                                               : rule_metadata.cell;
            key.append(static_cast<std::uint64_t>(cell));
        }
        const auto* facet_set = cut_context->facetSetHandleForMarkerAndSide(
            interface_marker_, toCutIntegrationSide(active_side_));
        const bool facets = facet_set != nullptr && facet_set->hasFacetMetadata();
        key.append(facets ? 1u : 0u);
        if (facets) {
            key.append(static_cast<std::uint64_t>(facet_set->facet_metadata.size()));
            for (const auto& facet : facet_set->facet_metadata) {
                key.append(static_cast<std::uint64_t>(facet.first_cell));
                key.append(static_cast<std::uint64_t>(facet.second_cell));
            }
        }
    } else {
        key.append(interface_marker_ >= 0 && cut_context != nullptr &&
                           cut_context->facetSetHandleForMarkerAndSide(
                               interface_marker_, toCutIntegrationSide(active_side_)) != nullptr
                       ? 1u
                       : 0u);
    }
    return ConstraintInputKey{key.value()};
#else
    (void)system;
    return std::nullopt;
#endif
}

void LevelSetActiveSideVertexDirichletConstraint::onLinesKept(
    const systems::FESystem& /*system*/,
    const AffineConstraints& /*closed*/)
{
    if (last_record_.has_value() && Logger::instance().get_level() <= LogLevel::INFO) {
        svmp::FE::logRecord(*last_record_);
    }
}

bool LevelSetActiveSideVertexDirichletConstraint::updateValues(
    const systems::FESystem& system,
    AffineConstraints& constraints,
    double time,
    double dt)
{
    (void)system;
    (void)constraints;
    (void)time;
    (void)dt;
    // Level-set value changes can change which DOFs are constrained, so this
    // constraint must be structurally rebuilt instead of value-updated in place.
    return false;
}

ConstraintDependencyDeclaration
LevelSetActiveSideVertexDirichletConstraint::dependencyDeclaration() const
{
    ConstraintDependencyDeclaration out = ISystemConstraint::dependencyDeclaration();
    out.structural.fe_constraint_layout = true;
    out.structural.mesh_field_layout = true;
    out.structural.mesh_field_values = true;
    out.structural.active_configuration = true;
    // apply() reads the values of the level-set vertex field only; writes to
    // other mesh fields (e.g. output fields) do not change its lines.
    out.mesh_field_values_scoped = true;
    out.mesh_field_value_names = {level_set_field_name_};
    return out;
}

systems::SetupStorageRequirements
LevelSetActiveSideVertexDirichletConstraint::storageRequirements() const noexcept
{
    systems::SetupStorageRequirements req;
    req.entity_dof_map = true;
    req.vertex_topology = true;
    req.cell_topology = true;
    return req;
}

std::string LevelSetActiveSideVertexDirichletConstraint::manifestDescription() const
{
    std::ostringstream oss;
    oss << std::hexfloat
        << "field=" << field_
        << " level_set='" << level_set_field_name_ << "'"
        << " active_side="
        << (active_side_ == LevelSetConstraintSide::Positive ? "Positive" : "Negative")
        << " isovalue=" << isovalue_
        << " inactive_value=" << inactive_value_
        << " interface_marker=" << interface_marker_;
    return oss.str();
}

} // namespace constraints
} // namespace FE
} // namespace svmp
