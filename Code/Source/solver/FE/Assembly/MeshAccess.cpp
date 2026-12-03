/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "MeshAccess.h"

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH

#include "Core/FEException.h"
#include "Dofs/MeshTopologyBuilder.h"
#include "Elements/ReferenceElement.h"
#include "Geometry/MappingFactory.h"

#include "Mesh/Core/MeshBase.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace svmp {
namespace FE {
namespace assembly {

namespace {

ElementType element_type_from_mesh_cell(const svmp::MeshBase& mesh, GlobalIndex cell_id) {
    const auto c = static_cast<svmp::index_t>(cell_id);
    const auto& shape = mesh.cell_shape(c);
    const auto [ptr, count] = mesh.cell_vertices_span(c);
    (void)ptr;
    const auto n = count;

    using svmp::CellFamily;

    switch (shape.family) {
        case CellFamily::Point:
            if (n == 1u) return ElementType::Point1;
            break;
        case CellFamily::Line:
            if (n == 2u) return ElementType::Line2;
            if (n == 3u) return ElementType::Line3;
            if (shape.order > 2 && static_cast<int>(n) == shape.expected_vertices()) return ElementType::Line2;
            break;
        case CellFamily::Triangle:
            if (n == 3u) return ElementType::Triangle3;
            if (n == 6u) return ElementType::Triangle6;
            if (shape.order > 2 && static_cast<int>(n) == shape.expected_vertices()) return ElementType::Triangle3;
            break;
        case CellFamily::Quad:
            if (n == 4u) return ElementType::Quad4;
            if (n == 8u) return ElementType::Quad8;
            if (n == 9u) return ElementType::Quad9;
            if (shape.order > 2 && static_cast<int>(n) == shape.expected_vertices()) return ElementType::Quad4;
            break;
        case CellFamily::Tetra:
            if (n == 4u) return ElementType::Tetra4;
            if (n == 10u) return ElementType::Tetra10;
            if (shape.order > 2 && static_cast<int>(n) == shape.expected_vertices()) return ElementType::Tetra4;
            break;
        case CellFamily::Hex:
            if (n == 8u) return ElementType::Hex8;
            if (n == 20u) return ElementType::Hex20;
            if (n == 27u) return ElementType::Hex27;
            if (shape.order > 2 && static_cast<int>(n) == shape.expected_vertices()) return ElementType::Hex8;
            break;
        case CellFamily::Wedge:
            if (n == 6u) return ElementType::Wedge6;
            if (n == 15u) return ElementType::Wedge15;
            if (n == 18u) return ElementType::Wedge18;
            if (shape.order > 2 && static_cast<int>(n) == shape.expected_vertices()) return ElementType::Wedge6;
            break;
        case CellFamily::Pyramid:
            if (n == 5u) return ElementType::Pyramid5;
            if (n == 13u) return ElementType::Pyramid13;
            if (n == 14u) return ElementType::Pyramid14;
            if (shape.order > 2 && static_cast<int>(n) == shape.expected_vertices()) return ElementType::Pyramid5;
            break;
        default:
            break;
    }

    throw FEException("MeshAccess: unsupported cell type for assembly",
                      __FILE__, __LINE__, __func__, FEStatus::InvalidElement);
}

std::optional<LocalIndex> local_face_index_from_stored_face(const svmp::MeshBase& mesh,
                                                            GlobalIndex face_id,
                                                            GlobalIndex cell_id)
{
    if (face_id < 0 || cell_id < 0 ||
        face_id >= static_cast<GlobalIndex>(mesh.n_faces()) ||
        cell_id >= static_cast<GlobalIndex>(mesh.n_cells())) {
        return std::nullopt;
    }

    const auto [face_ptr, face_count] =
        mesh.face_vertices_span(static_cast<svmp::index_t>(face_id));
    const auto [cell_ptr, cell_count] =
        mesh.cell_vertices_span(static_cast<svmp::index_t>(cell_id));
    if (face_ptr == nullptr || cell_ptr == nullptr || face_count == 0u ||
        cell_count == 0u) {
        return std::nullopt;
    }

    std::size_t face_corner_count = face_count;
    bool high_order_line_face = false;
    const auto& face_shapes = mesh.face_shapes();
    if (static_cast<std::size_t>(face_id) < face_shapes.size()) {
        const auto& shape = face_shapes[static_cast<std::size_t>(face_id)];
        high_order_line_face =
            shape.family == svmp::CellFamily::Line &&
            shape.num_corners == 2 &&
            face_count >= 2u;
        if (shape.num_corners > 0) {
            face_corner_count = std::min(
                face_count,
                static_cast<std::size_t>(shape.num_corners));
        }
    } else if (mesh.dim() == 2 && face_count > 2u) {
        high_order_line_face = true;
        face_corner_count = 2u;
    } else if (mesh.dim() == 3) {
        if (face_count == 6u) {
            face_corner_count = 3u;
        } else if (face_count == 8u || face_count == 9u) {
            face_corner_count = 4u;
        }
    }

    if (face_corner_count == 0u || face_corner_count > 4u) {
        return std::nullopt;
    }

    std::array<MeshIndex, 4> face_key{MeshIndex{0}, MeshIndex{0}, MeshIndex{0}, MeshIndex{0}};
    if (high_order_line_face) {
        face_key[0] = static_cast<MeshIndex>(face_ptr[0]);
        face_key[1] = static_cast<MeshIndex>(face_ptr[face_count - 1u]);
    } else {
        for (std::size_t i = 0; i < face_corner_count; ++i) {
            face_key[i] = static_cast<MeshIndex>(face_ptr[i]);
        }
    }
    std::sort(face_key.begin(),
              face_key.begin() + static_cast<std::ptrdiff_t>(face_corner_count));

    const ElementType cell_type = element_type_from_mesh_cell(mesh, cell_id);
    const auto& ref = elements::ReferenceElement::shared(cell_type);
    for (std::size_t lf = 0; lf < ref.num_faces(); ++lf) {
        const auto& ref_face = ref.face_nodes(lf);
        if (ref_face.size() != face_corner_count || ref_face.size() > 4u) {
            continue;
        }

        std::array<MeshIndex, 4> cell_face_key{MeshIndex{0}, MeshIndex{0}, MeshIndex{0}, MeshIndex{0}};
        bool valid = true;
        for (std::size_t i = 0; i < ref_face.size(); ++i) {
            const auto local_vertex = static_cast<std::size_t>(ref_face[i]);
            if (local_vertex >= cell_count) {
                valid = false;
                break;
            }
            cell_face_key[i] = static_cast<MeshIndex>(cell_ptr[local_vertex]);
        }
        if (!valid) {
            continue;
        }
        std::sort(cell_face_key.begin(),
                  cell_face_key.begin() + static_cast<std::ptrdiff_t>(ref_face.size()));
        if (std::equal(cell_face_key.begin(),
                       cell_face_key.begin() + static_cast<std::ptrdiff_t>(ref_face.size()),
                       face_key.begin())) {
            return static_cast<LocalIndex>(lf);
        }
    }

    return std::nullopt;
}

std::array<Real, 3> vertex_coords_from_mesh(const svmp::MeshBase& mesh,
                                            GlobalIndex node_id,
                                            bool coord_cfg_override_enabled,
                                            svmp::Configuration coord_cfg_override) {
    if (node_id < 0) {
        throw FEException("MeshAccess: node_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }

    const auto v = static_cast<std::size_t>(node_id);
    if (v >= mesh.n_vertices()) {
        throw FEException("MeshAccess: node_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }

    const auto cfg = coord_cfg_override_enabled ? coord_cfg_override : mesh.active_configuration();
    const bool use_current = (cfg == svmp::Configuration::Current ||
                              cfg == svmp::Configuration::Deformed) &&
                             mesh.has_current_coords();
    const auto& coords = use_current ? mesh.X_cur() : mesh.X_ref();

    const int dim = mesh.dim();
    const std::size_t stride = static_cast<std::size_t>(std::max(1, dim));
    const std::size_t base = v * stride;
    if (base + stride > coords.size()) {
        throw FEException("MeshAccess: coordinate buffer out of range",
                          __FILE__, __LINE__, __func__, FEStatus::AssemblyError);
    }

    std::array<Real, 3> x{Real(0), Real(0), Real(0)};
    for (int d = 0; d < dim && d < 3; ++d) {
        x[static_cast<std::size_t>(d)] = coords[base + static_cast<std::size_t>(d)];
    }
    return x;
}

svmp::Configuration effective_coordinate_configuration(const svmp::MeshBase& mesh,
                                                       bool coord_cfg_override_enabled,
                                                       svmp::Configuration coord_cfg_override) noexcept
{
    return coord_cfg_override_enabled ? coord_cfg_override : mesh.active_configuration();
}

svmp::Configuration configuration_from_coordinate_frame(
    CoordinateFrame frame,
    const svmp::MeshBase& mesh,
    bool coord_cfg_override_enabled,
    svmp::Configuration coord_cfg_override) noexcept
{
    switch (frame) {
        case CoordinateFrame::Active:
            return effective_coordinate_configuration(mesh, coord_cfg_override_enabled, coord_cfg_override);
        case CoordinateFrame::Reference:
            return svmp::Configuration::Reference;
        case CoordinateFrame::Current:
            return svmp::Configuration::Current;
    }
    return svmp::Configuration::Reference;
}

} // namespace

std::shared_ptr<geometry::GeometryMapping> meshCellGeometryMapping(
    const svmp::MeshBase& mesh, GlobalIndex cell, svmp::Configuration configuration)
{
    const auto [vertices, count] = mesh.cell_vertices_span(cell);
    std::vector<math::Vector<Real, 3>> nodes;
    nodes.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto x = vertex_coords_from_mesh(mesh, vertices[i], true, configuration);
        nodes.push_back({x[0], x[1], x[2]});
    }
    geometry::MappingRequest request;
    request.element_type = element_type_from_mesh_cell(mesh, cell);
    request.geometry_order = mesh.geometry_order(cell);
    return geometry::MappingFactory::create(request, nodes);
}

MeshAccess::MeshAccess(const svmp::Mesh& mesh)
    : mesh_(mesh), coord_cfg_override_enabled_(false), coord_cfg_override_(svmp::Configuration::Reference) {}

MeshAccess::MeshAccess(const svmp::Mesh& mesh, svmp::Configuration cfg_override)
    : mesh_(mesh), coord_cfg_override_enabled_(true), coord_cfg_override_(cfg_override) {}

GlobalIndex MeshAccess::numCells() const {
    return static_cast<GlobalIndex>(mesh_.n_cells());
}

GlobalIndex MeshAccess::numOwnedCells() const {
    return static_cast<GlobalIndex>(mesh_.n_owned_cells());
}

GlobalIndex MeshAccess::numVertices() const {
    return static_cast<GlobalIndex>(mesh_.n_vertices());
}

GlobalIndex MeshAccess::numOwnedVertices() const {
    return static_cast<GlobalIndex>(mesh_.n_owned_vertices());
}

GlobalIndex MeshAccess::numBoundaryFaces() const {
    const auto& f2c = mesh_.base().face2cell();
    GlobalIndex count = 0;
    for (std::size_t f = 0; f < f2c.size(); ++f) {
        const auto& fc = f2c[f];
        const bool c0_valid = (fc[0] != svmp::INVALID_INDEX);
        const bool c1_valid = (fc[1] != svmp::INVALID_INDEX);
        if (c0_valid == c1_valid) continue; // interior or invalid
        ++count;
    }
    return count;
}

GlobalIndex MeshAccess::numInteriorFaces() const {
    const auto& f2c = mesh_.base().face2cell();
    GlobalIndex count = 0;
    for (std::size_t f = 0; f < f2c.size(); ++f) {
        const auto& fc = f2c[f];
        if (fc[0] == svmp::INVALID_INDEX || fc[1] == svmp::INVALID_INDEX) continue;
        ++count;
    }
    return count;
}

int MeshAccess::dimension() const {
    return mesh_.dim();
}

std::uint64_t MeshAccess::geometryRevision() const {
    const auto cfg = effective_coordinate_configuration(mesh_.base(),
                                                        coord_cfg_override_enabled_,
                                                        coord_cfg_override_);
    const bool use_current = (cfg == svmp::Configuration::Current ||
                              cfg == svmp::Configuration::Deformed) &&
                             mesh_.has_current_coords();
    return use_current ? mesh_.current_geometry_revision()
                       : mesh_.reference_geometry_revision();
}

std::uint64_t MeshAccess::topologyRevision() const {
    return mesh_.topology_revision();
}

std::uint64_t MeshAccess::ownershipRevision() const {
    return mesh_.ownership_revision();
}

std::uint64_t MeshAccess::numberingRevision() const {
    return mesh_.numbering_revision();
}

std::uint64_t MeshAccess::fieldLayoutRevision() const {
    return mesh_.field_layout_revision();
}

std::uint64_t MeshAccess::labelRevision() const {
    return mesh_.label_revision();
}

std::uint64_t MeshAccess::activeConfigurationEpoch() const {
    return coord_cfg_override_enabled_ ? std::uint64_t{0} : mesh_.active_configuration_epoch();
}

std::uint64_t MeshAccess::coordinateConfigurationKey() const {
    const auto cfg = effective_coordinate_configuration(mesh_.base(),
                                                        coord_cfg_override_enabled_,
                                                        coord_cfg_override_);
    const bool use_current = (cfg == svmp::Configuration::Current ||
                              cfg == svmp::Configuration::Deformed) &&
                             mesh_.has_current_coords();
    std::uint64_t key = 1469598103934665603ull;
    auto mix = [&key](std::uint64_t value) {
        key ^= value;
        key *= 1099511628211ull;
    };
    mix(static_cast<std::uint64_t>(cfg));
    mix(use_current ? 1u : 0u);
    return key;
}

bool MeshAccess::globalEntityIdsAvailable() const {
    return globalIdsAvailable(true);
}

bool MeshAccess::globalCellIdsAvailable() const {
    return globalIdsAvailable(false);
}

bool MeshAccess::globalIdsAvailable(bool include_faces) const {
    const auto& cells = mesh_.cell_gids();
    const auto& faces = mesh_.face_gids();
    const auto revisions = mesh_.revision_state();
    const std::size_t n_cells = mesh_.n_cells();
    const std::size_t n_faces = mesh_.n_faces();

    auto& cache = global_entity_id_cache_;
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.valid &&
        cache.topology_revision == revisions.topology &&
        cache.numbering_revision == revisions.numbering &&
        cache.ownership_revision == revisions.ownership &&
        cache.n_cells == n_cells && cache.n_faces == n_faces &&
        cache.cell_ids == static_cast<const void*>(cells.data()) &&
        cache.face_ids == static_cast<const void*>(faces.data()) &&
        cache.cell_id_count == cells.size() &&
        cache.face_id_count == faces.size()) {
        return include_faces ? cache.available : cache.cells_available;
    }

    cache.cells_available = cells.size() == n_cells &&
        std::find(cells.begin(), cells.end(), svmp::INVALID_GID) == cells.end();
    cache.available = cache.cells_available && faces.size() == n_faces &&
        std::find(faces.begin(), faces.end(), svmp::INVALID_GID) == faces.end();
    cache.valid = true;
    cache.topology_revision = revisions.topology;
    cache.numbering_revision = revisions.numbering;
    cache.ownership_revision = revisions.ownership;
    cache.n_cells = n_cells;
    cache.n_faces = n_faces;
    cache.cell_ids = static_cast<const void*>(cells.data());
    cache.face_ids = static_cast<const void*>(faces.data());
    cache.cell_id_count = cells.size();
    cache.face_id_count = faces.size();
    return include_faces ? cache.available : cache.cells_available;
}

std::optional<GlobalIndex> MeshAccess::assignedFaceGlobalId(GlobalIndex face) const {
    if (face < 0 || static_cast<std::size_t>(face) >= mesh_.n_faces())
        throw std::out_of_range("MeshAccess face is out of range");
    const auto id = mesh_.base().assigned_face_gid(static_cast<std::size_t>(face));
    if (id == svmp::INVALID_GID) return std::nullopt;
    return static_cast<GlobalIndex>(id);
}

std::optional<GlobalIndex> MeshAccess::assignedVertexGlobalId(GlobalIndex vertex) const {
    if (vertex < 0 || vertex >= numVertices()) {
        throw std::out_of_range("MeshAccess vertex is out of range");
    }
    const auto& ids = mesh_.vertex_gids();
    if (static_cast<std::size_t>(vertex) < ids.size() &&
        ids[static_cast<std::size_t>(vertex)] != svmp::INVALID_GID) {
        return static_cast<GlobalIndex>(ids[static_cast<std::size_t>(vertex)]);
    }
    return std::nullopt;
}

GlobalIndex MeshAccess::vertexGlobalId(GlobalIndex vertex) const {
    if (const auto id = assignedVertexGlobalId(vertex)) return *id;
    if (parallelSize() == 1) return vertex;
    throw std::invalid_argument("distributed contact geometry requires global vertex identifiers");
}

GlobalIndex MeshAccess::getCellGlobalId(GlobalIndex cell_id) const {
    if (cell_id < 0 || cell_id >= numCells()) {
        throw FEException("MeshAccess: cell_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }
    const auto& ids = mesh_.cell_gids();
    if (static_cast<std::size_t>(cell_id) >= ids.size() ||
        ids[static_cast<std::size_t>(cell_id)] == svmp::INVALID_GID) {
        throw FEException("MeshAccess: globally unique cell id is unavailable",
                          __FILE__, __LINE__, __func__, FEStatus::AssemblyError);
    }
    return static_cast<GlobalIndex>(ids[static_cast<std::size_t>(cell_id)]);
}

GlobalIndex MeshAccess::getBoundaryFaceGlobalId(GlobalIndex face_id) const {
    if (face_id < 0 || face_id >= static_cast<GlobalIndex>(mesh_.n_faces())) {
        throw FEException("MeshAccess: face_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }
    const auto& ids = mesh_.face_gids();
    if (static_cast<std::size_t>(face_id) >= ids.size() ||
        ids[static_cast<std::size_t>(face_id)] == svmp::INVALID_GID) {
        throw FEException("MeshAccess: globally unique face id is unavailable",
                          __FILE__, __LINE__, __func__, FEStatus::AssemblyError);
    }
    return static_cast<GlobalIndex>(ids[static_cast<std::size_t>(face_id)]);
}

int MeshAccess::parallelRank() const {
    return static_cast<int>(mesh_.rank());
}

int MeshAccess::parallelSize() const {
    return mesh_.world_size();
}

int MeshAccess::getCellOwnerRank(GlobalIndex cell_id) const {
    if (cell_id < 0 || cell_id >= numCells()) {
        throw FEException("MeshAccess: cell_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }
    return static_cast<int>(
        mesh_.owner_rank_cell(static_cast<svmp::index_t>(cell_id)));
}

int MeshAccess::getBoundaryFaceOwnerRank(GlobalIndex face_id,
                                         GlobalIndex parent_cell) const {
    (void)parent_cell;
    if (face_id < 0 || face_id >= static_cast<GlobalIndex>(mesh_.n_faces())) {
        throw FEException("MeshAccess: face_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }
    return static_cast<int>(
        mesh_.owner_rank_face(static_cast<svmp::index_t>(face_id)));
}

bool MeshAccess::isOwnedCell(GlobalIndex cell_id) const {
    if (cell_id < 0 || cell_id >= numCells()) return false;
    return mesh_.is_owned_cell(static_cast<svmp::index_t>(cell_id));
}

ElementType MeshAccess::getCellType(GlobalIndex cell_id) const {
    if (cell_id < 0 || cell_id >= numCells()) {
        throw FEException("MeshAccess: cell_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }
    return element_type_from_mesh_cell(mesh_.base(), cell_id);
}

int MeshAccess::getCellGeometryOrder(GlobalIndex cell_id) const {
    if (cell_id < 0 || cell_id >= numCells()) {
        throw FEException("MeshAccess: cell_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }
    return mesh_.geometry_order(static_cast<svmp::index_t>(cell_id));
}

int MeshAccess::getCellDomainId(GlobalIndex cell_id) const {
    if (cell_id < 0 || cell_id >= numCells()) {
        throw FEException("MeshAccess: cell_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }
    const auto c = static_cast<svmp::index_t>(cell_id);
    return static_cast<int>(mesh_.region_label(c));
}

void MeshAccess::getCellNodes(GlobalIndex cell_id, std::vector<GlobalIndex>& nodes) const {
    if (cell_id < 0 || cell_id >= numCells()) {
        throw FEException("MeshAccess: cell_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }

    const auto c = static_cast<svmp::index_t>(cell_id);
    const auto [ptr, count] = mesh_.base().cell_vertices_span(c);
    nodes.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        nodes[i] = static_cast<GlobalIndex>(ptr[i]);
    }
}

std::array<Real, 3> MeshAccess::getNodeCoordinates(GlobalIndex node_id) const {
    return vertex_coords_from_mesh(mesh_.base(), node_id,
                                   coord_cfg_override_enabled_,
                                   coord_cfg_override_);
}

void MeshAccess::getCellCoordinates(GlobalIndex cell_id,
                                    std::vector<std::array<Real, 3>>& coords) const {
    if (cell_id < 0 || cell_id >= numCells()) {
        throw FEException("MeshAccess: cell_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }

    const auto c = static_cast<svmp::index_t>(cell_id);
    const auto [ptr, count] = mesh_.base().cell_vertices_span(c);
    coords.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        coords[i] = vertex_coords_from_mesh(mesh_.base(), static_cast<GlobalIndex>(ptr[i]),
                                            coord_cfg_override_enabled_,
                                            coord_cfg_override_);
    }
}

bool MeshAccess::supportsCoordinateFrame(CoordinateFrame frame) const
{
    switch (frame) {
        case CoordinateFrame::Active:
        case CoordinateFrame::Reference:
        case CoordinateFrame::Current:
            return true;
    }
    return false;
}

void MeshAccess::getCellCoordinates(GlobalIndex cell_id,
                                    CoordinateFrame frame,
                                    std::vector<std::array<Real, 3>>& coords) const
{
    if (cell_id < 0 || cell_id >= numCells()) {
        throw FEException("MeshAccess: cell_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }

    const auto cfg = configuration_from_coordinate_frame(frame,
                                                         mesh_.base(),
                                                         coord_cfg_override_enabled_,
                                                         coord_cfg_override_);
    const auto c = static_cast<svmp::index_t>(cell_id);
    const auto [ptr, count] = mesh_.base().cell_vertices_span(c);
    coords.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        coords[i] = vertex_coords_from_mesh(mesh_.base(), static_cast<GlobalIndex>(ptr[i]),
                                            true,
                                            cfg);
    }
}

void MeshAccess::ensureCellToFace() const {
    if (cell2face_ready_) return;

    if (mesh_.dim() < 1) {
        cell2face_ready_ = true;
        return;
    }
    if (mesh_.n_faces() == 0) {
        throw FEException("MeshAccess: mesh has no faces; call MeshBase::finalize() first",
                          __FILE__, __LINE__, __func__, FEStatus::AssemblyError);
    }

    const auto& base = mesh_.base();
    const auto csr = dofs::buildCellToFacesRefOrder(
        base.dim(),
        std::span<const MeshOffset>(base.cell2vertex_offsets().data(),
                                    base.cell2vertex_offsets().size()),
        std::span<const MeshIndex>(base.cell2vertex().data(),
                                   base.cell2vertex().size()),
        std::span<const MeshOffset>(base.face2vertex_offsets().data(),
                                    base.face2vertex_offsets().size()),
        std::span<const MeshIndex>(base.face2vertex().data(),
                                   base.face2vertex().size()));

    cell2face_offsets_ = csr.offsets;
    cell2face_data_ = csr.data;
    cell2face_ready_ = true;
}

LocalIndex MeshAccess::getLocalFaceIndex(GlobalIndex face_id, GlobalIndex cell_id) const {
    if (face_id < 0 || face_id >= static_cast<GlobalIndex>(mesh_.n_faces())) {
        throw FEException("MeshAccess: face_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }
    if (cell_id < 0 || cell_id >= numCells()) {
        throw FEException("MeshAccess: cell_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }

    if (auto local_face = local_face_index_from_stored_face(mesh_.base(), face_id, cell_id)) {
        return *local_face;
    }

    ensureCellToFace();

    const auto cid = static_cast<std::size_t>(cell_id);
    if (cid + 1 >= cell2face_offsets_.size()) {
        throw FEException("MeshAccess: cell2face offsets out of range",
                          __FILE__, __LINE__, __func__, FEStatus::AssemblyError);
    }

    const auto begin = static_cast<std::size_t>(cell2face_offsets_[cid]);
    const auto end = static_cast<std::size_t>(cell2face_offsets_[cid + 1]);
    if (begin > end || end > cell2face_data_.size()) {
        throw FEException("MeshAccess: cell2face CSR out of range",
                          __FILE__, __LINE__, __func__, FEStatus::AssemblyError);
    }

    const auto fid = static_cast<MeshIndex>(face_id);
    for (std::size_t i = begin; i < end; ++i) {
        if (cell2face_data_[i] == fid) {
            return static_cast<LocalIndex>(i - begin);
        }
    }

    throw FEException("MeshAccess: face is not incident to cell",
                      __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
}

int MeshAccess::getBoundaryFaceMarker(GlobalIndex face_id) const {
    if (face_id < 0 || face_id >= static_cast<GlobalIndex>(mesh_.n_faces())) {
        throw FEException("MeshAccess: face_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }
    const auto f = static_cast<svmp::index_t>(face_id);
    return static_cast<int>(mesh_.base().boundary_label(f));
}

std::pair<GlobalIndex, GlobalIndex> MeshAccess::getInteriorFaceCells(GlobalIndex face_id) const {
    if (face_id < 0 || face_id >= static_cast<GlobalIndex>(mesh_.n_faces())) {
        throw FEException("MeshAccess: face_id out of range",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }

    const auto f = static_cast<std::size_t>(face_id);
    const auto& fc = mesh_.base().face2cell().at(f);
    if (fc[0] == svmp::INVALID_INDEX || fc[1] == svmp::INVALID_INDEX) {
        throw FEException("MeshAccess: face is not an interior face",
                          __FILE__, __LINE__, __func__, FEStatus::InvalidArgument);
    }
    return {static_cast<GlobalIndex>(fc[0]), static_cast<GlobalIndex>(fc[1])};
}

void MeshAccess::forEachCell(std::function<void(GlobalIndex)> callback) const {
    const auto n_cells = numCells();
    for (GlobalIndex c = 0; c < n_cells; ++c) {
        callback(c);
    }
}

void MeshAccess::forEachOwnedCell(std::function<void(GlobalIndex)> callback) const {
    const auto n_cells = numCells();
    for (GlobalIndex c = 0; c < n_cells; ++c) {
        if (!isOwnedCell(c)) continue;
        callback(c);
    }
}

void MeshAccess::forEachBoundaryFace(
    int marker,
    std::function<void(GlobalIndex, GlobalIndex)> callback) const {
    const auto& f2c = mesh_.base().face2cell();
    const bool match_all = (marker < 0);

    for (std::size_t f = 0; f < f2c.size(); ++f) {
        const auto& fc = f2c[f];
        const bool c0_valid = (fc[0] != svmp::INVALID_INDEX);
        const bool c1_valid = (fc[1] != svmp::INVALID_INDEX);
        if (c0_valid == c1_valid) continue;

        const auto adj_cell = static_cast<GlobalIndex>(c0_valid ? fc[0] : fc[1]);
        if (!isOwnedCell(adj_cell)) continue;

        if (!match_all) {
            const auto lbl = mesh_.base().boundary_label(static_cast<svmp::index_t>(f));
            if (static_cast<int>(lbl) != marker) continue;
        }

        callback(static_cast<GlobalIndex>(f), adj_cell);
    }
}

void MeshAccess::forEachInteriorFace(
    std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> callback) const {
    const auto& f2c = mesh_.base().face2cell();
    for (std::size_t f = 0; f < f2c.size(); ++f) {
        const auto& fc = f2c[f];
        if (fc[0] == svmp::INVALID_INDEX || fc[1] == svmp::INVALID_INDEX) continue;
        callback(static_cast<GlobalIndex>(f),
                 static_cast<GlobalIndex>(fc[0]),
                 static_cast<GlobalIndex>(fc[1]));
    }
}

} // namespace assembly
} // namespace FE
} // namespace svmp

#endif // defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
