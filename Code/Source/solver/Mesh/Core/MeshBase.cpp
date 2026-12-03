/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject
 * to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
 * IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
 * TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
 * PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
 * OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
 * LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
 * NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "MeshBase.h"
#include "../Geometry/MeshGeometry.h"
#include "../Geometry/MeshQuality.h"
#include "../Topology/MeshTopology.h"
#include "../Topology/CellTopology.h"
#include "../Search/MeshSearch.h"
#include "../Validation/MeshValidation.h"
#include "../Labels/MeshLabels.h"
#include "../Fields/MeshFields.h"
#include "../Motion/MotionFields.h"
#include "../Boundary/BoundaryKey.h"
#include "../IO/GmshReader.h"
#include "../IO/MFEMReader.h"
#include "../IO/MovingMeshRestart.h"

#ifdef MESH_HAS_VTK
#include "../IO/VTKReader.h"
#include "../IO/VTKWriter.h"
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <numeric>
#include <iostream>
#include <sstream>
#include <cstring>

namespace {
std::atomic<std::uint64_t> next_mesh_id{0};

std::string make_mesh_id() {
  return "MeshBase#" + std::to_string(++next_mesh_id);
}
} // namespace

namespace svmp {

namespace {
class SearchAccelInvalidator final : public MeshObserver {
public:
  explicit SearchAccelInvalidator(SearchAccel* accel) : accel_(accel) {}

  void on_mesh_event(MeshEvent event) override {
    if (!accel_) {
      return;
    }

    if (event == MeshEvent::TopologyChanged ||
        event == MeshEvent::GeometryChanged ||
        event == MeshEvent::PartitionChanged ||
        event == MeshEvent::LabelsChanged ||
        event == MeshEvent::NumberingChanged ||
        event == MeshEvent::AdaptivityApplied) {
      accel_->invalidate();
    }
  }

  const char* observer_name() const override { return "SearchAccelInvalidator"; }

private:
  SearchAccel* accel_ = nullptr;
};

struct GeometryOrderInfo {
  int order = 1;
  CellTopology::HighOrderKind kind = CellTopology::HighOrderKind::Lagrange;
};

int cell_topological_dimension(CellFamily family) noexcept {
  switch (family) {
    case CellFamily::Line:
      return 1;
    case CellFamily::Triangle:
    case CellFamily::Quad:
    case CellFamily::Polygon:
      return 2;
    case CellFamily::Tetra:
    case CellFamily::Hex:
    case CellFamily::Wedge:
    case CellFamily::Pyramid:
    case CellFamily::Polyhedron:
      return 3;
    default:
      return 0;
  }
}

int infer_line_order(size_t node_count) noexcept {
  if (node_count >= 2) {
    return static_cast<int>(node_count) - 1;
  }
  return -1;
}

GeometryOrderInfo infer_geometry_order_info(
    CellFamily family,
    int declared_order,
    int num_corners,
    size_t node_count) {
  GeometryOrderInfo info;
  info.order = std::max(1, declared_order);

  const int corners = std::max(0, num_corners);
  if (node_count <= static_cast<size_t>(corners)) {
    return info;
  }

  if (family == CellFamily::Line) {
    const int p = infer_line_order(node_count);
    if (p > 0) {
      info.order = p;
    }
    return info;
  }

  const int p_lag = CellTopology::infer_lagrange_order(family, node_count);
  const int p_ser = CellTopology::infer_serendipity_order(family, node_count);
  if (p_lag > 0 && (declared_order <= 1 || p_lag == declared_order || p_ser != declared_order)) {
    info.order = p_lag;
    info.kind = CellTopology::HighOrderKind::Lagrange;
  } else if (p_ser > 0) {
    info.order = p_ser;
    info.kind = CellTopology::HighOrderKind::Serendipity;
  } else if (p_lag > 0) {
    info.order = p_lag;
    info.kind = CellTopology::HighOrderKind::Lagrange;
  }

  return info;
}

std::array<real_t,3> read_geometry_coords(
    const std::vector<real_t>& coords,
    int spatial_dim,
    index_t v) {
  if (v < 0) {
    throw std::out_of_range("geometry DOF index is negative");
  }
  const int d = std::max(1, spatial_dim);
  const size_t base = static_cast<size_t>(v) * static_cast<size_t>(d);
  if (base + static_cast<size_t>(d) > coords.size()) {
    throw std::out_of_range("geometry DOF coordinate index out of range");
  }

  std::array<real_t,3> out{0, 0, 0};
  for (int i = 0; i < d && i < 3; ++i) {
    out[static_cast<size_t>(i)] = coords[base + static_cast<size_t>(i)];
  }
  return out;
}

void write_geometry_coords(
    std::vector<real_t>& coords,
    int spatial_dim,
    index_t v,
    const std::array<real_t,3>& xyz) {
  if (v < 0) {
    throw std::out_of_range("geometry DOF index is negative");
  }
  const int d = std::max(1, spatial_dim);
  const size_t base = static_cast<size_t>(v) * static_cast<size_t>(d);
  if (base + static_cast<size_t>(d) > coords.size()) {
    throw std::out_of_range("geometry DOF coordinate index out of range");
  }
  for (int i = 0; i < d && i < 3; ++i) {
    coords[base + static_cast<size_t>(i)] = xyz[static_cast<size_t>(i)];
  }
}

FieldHandle find_standard_motion_field(MeshBase& mesh, motion::MotionFieldRole role) {
  const auto name = motion::standard_motion_field_name(role);
  if (!MeshFields::has_field(mesh, EntityKind::Vertex, name)) {
    return {};
  }
  return MeshFields::get_field_handle(mesh, EntityKind::Vertex, name);
}

real_t* standard_motion_field_values(
    MeshBase& mesh,
    motion::MotionFieldRole role,
    size_t& n_entities,
    size_t& n_components) {
  const auto handle = find_standard_motion_field(mesh, role);
  if (handle.id == 0) {
    return nullptr;
  }
  if (MeshFields::field_type(mesh, handle) != FieldScalarType::Float64) {
    return nullptr;
  }
  n_entities = MeshFields::field_entity_count(mesh, handle);
  n_components = MeshFields::field_components(mesh, handle);
  if (n_entities != mesh.n_vertices() ||
      n_components < static_cast<size_t>(std::max(1, mesh.dim()))) {
    return nullptr;
  }
  return MeshFields::field_data_as<real_t>(mesh, handle);
}

void zero_standard_motion_field(MeshBase& mesh, motion::MotionFieldRole role) {
  size_t n_entities = 0;
  size_t n_components = 0;
  auto* values = standard_motion_field_values(mesh, role, n_entities, n_components);
  if (!values) {
    return;
  }
  std::fill(values, values + n_entities * n_components, real_t{0});
}

void copy_reference_to_previous_coordinates(MeshBase& mesh) {
  size_t n_entities = 0;
  size_t n_components = 0;
  auto* values = standard_motion_field_values(
      mesh, motion::MotionFieldRole::PreviousCoordinates, n_entities, n_components);
  if (!values) {
    return;
  }

  const auto& X_ref = mesh.X_ref();
  const size_t dim = static_cast<size_t>(std::max(1, mesh.dim()));
  for (size_t v = 0; v < n_entities; ++v) {
    const size_t coord_base = v * dim;
    const size_t field_base = v * n_components;
    for (size_t d = 0; d < dim; ++d) {
      values[field_base + d] = X_ref[coord_base + d];
    }
    for (size_t d = dim; d < n_components; ++d) {
      values[field_base + d] = real_t{0};
    }
  }
}

void apply_rebase_motion_policy(MeshBase& mesh, const ReferenceRebaseOptions& options) {
  if (options.motion_policy == ReferenceRebaseMotionPolicy::LeaveFieldsUnchanged) {
    return;
  }

  zero_standard_motion_field(mesh, motion::MotionFieldRole::Displacement);
  zero_standard_motion_field(mesh, motion::MotionFieldRole::PreviousDisplacement);
  if (options.update_previous_coordinates) {
    copy_reference_to_previous_coordinates(mesh);
  }

  if (options.motion_policy == ReferenceRebaseMotionPolicy::ResetAllStandardMotionFields) {
    zero_standard_motion_field(mesh, motion::MotionFieldRole::Velocity);
    zero_standard_motion_field(mesh, motion::MotionFieldRole::Acceleration);
    zero_standard_motion_field(mesh, motion::MotionFieldRole::PreviousVelocity);
  }
}

ReferenceConfigurationMode rebase_mode_for_source(ReferenceRebaseSource source) noexcept {
  return source == ReferenceRebaseSource::RemeshedReference
      ? ReferenceConfigurationMode::RemeshRebased
      : ReferenceConfigurationMode::UpdatedLagrangianRebased;
}

void apply_rebase_active_configuration(MeshBase& mesh, Configuration cfg) {
  if (cfg == Configuration::Current || cfg == Configuration::Deformed) {
    mesh.use_current_configuration();
  } else {
    mesh.use_reference_configuration();
  }
}

size_t validate_build_from_arrays_inputs(
    int spatial_dim,
    const std::vector<real_t>& X_ref,
    const std::vector<offset_t>& cell2vertex_offsets,
    const std::vector<CellShape>& cell_shape) {
  if (spatial_dim < 1 || spatial_dim > 3) {
    throw std::invalid_argument("build_from_arrays: invalid spatial dimension");
  }

  if (cell2vertex_offsets.empty() || cell2vertex_offsets[0] != 0) {
    throw std::invalid_argument("build_from_arrays: invalid offsets array");
  }

  if (cell_shape.size() != cell2vertex_offsets.size() - 1) {
    throw std::invalid_argument("build_from_arrays: shape and offset sizes don't match");
  }

  const size_t n_vertices = X_ref.size() / static_cast<size_t>(spatial_dim);
  if (X_ref.size() != n_vertices * static_cast<size_t>(spatial_dim)) {
    throw std::invalid_argument("build_from_arrays: coordinate array size mismatch");
  }

  return n_vertices;
}

void validate_set_faces_from_arrays_inputs(
    const std::vector<CellShape>& face_shape,
    const std::vector<offset_t>& face2vertex_offsets,
    const std::vector<std::array<index_t,2>>& face2cell) {
  if (face_shape.size() != face2vertex_offsets.size() - 1) {
    throw std::invalid_argument("set_faces_from_arrays: shape and offset sizes don't match");
  }

  if (face_shape.size() != face2cell.size()) {
    throw std::invalid_argument("set_faces_from_arrays: shape and face2cell sizes don't match");
  }
}

struct CompactFaceRecord {
  std::array<index_t, 4> key = {{INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, INVALID_INDEX}};
  std::array<index_t, 4> oriented = {{INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, INVALID_INDEX}};
  index_t cell = INVALID_INDEX;
  std::uint8_t n_vertices = 0;
};

bool same_compact_face_key(const CompactFaceRecord& a, const CompactFaceRecord& b) noexcept {
  if (a.n_vertices != b.n_vertices) {
    return false;
  }
  for (std::uint8_t i = 0; i < a.n_vertices; ++i) {
    if (a.key[static_cast<size_t>(i)] != b.key[static_cast<size_t>(i)]) {
      return false;
    }
  }
  return true;
}

CellFamily compact_face_family(int spatial_dim, std::uint8_t n_vertices) noexcept {
  if (spatial_dim == 2) {
    return CellFamily::Line;
  }
  if (n_vertices == 3) {
    return CellFamily::Triangle;
  }
  if (n_vertices == 4) {
    return CellFamily::Quad;
  }
  return CellFamily::Polygon;
}
} // namespace

// ==========================================
// Constructors and Lifecycle
// ==========================================

MeshBase::MeshBase()
    : spatial_dim_(0),
      mesh_id_(make_mesh_id()),
      active_config_(Configuration::Reference),
      next_field_id_(1),
      search_accel_(std::make_unique<SearchAccel>()) {
  event_bus_.subscribe(std::make_shared<SearchAccelInvalidator>(search_accel_.get()));
}

MeshBase::MeshBase(int spatial_dim)
    : spatial_dim_(spatial_dim),
      mesh_id_(make_mesh_id()),
      active_config_(Configuration::Reference),
      next_field_id_(1),
      search_accel_(std::make_unique<SearchAccel>()) {
    if (spatial_dim < 0 || spatial_dim > 3) {
        throw std::invalid_argument("MeshBase: spatial dimension must be 0, 1, 2, or 3");
    }
    event_bus_.subscribe(std::make_shared<SearchAccelInvalidator>(search_accel_.get()));
}

MeshBase::MeshBase(MeshBase&&) noexcept = default;

MeshBase::~MeshBase() {
  MeshLabels::clear_refinement_provenance(*this);
}

MeshBase& MeshBase::operator=(MeshBase&& other) noexcept {
    if (this == &other) {
        return *this;
    }

    spatial_dim_ = other.spatial_dim_;
    mesh_id_ = std::move(other.mesh_id_);
    active_config_ = other.active_config_;
    rebase_info_ = other.rebase_info_;

    X_ref_ = std::move(other.X_ref_);
    X_cur_ = std::move(other.X_cur_);

    cell_shape_ = std::move(other.cell_shape_);
    cell2vertex_offsets_ = std::move(other.cell2vertex_offsets_);
    cell2vertex_ = std::move(other.cell2vertex_);

    face_shape_ = std::move(other.face_shape_);
    face2vertex_offsets_ = std::move(other.face2vertex_offsets_);
    face2vertex_ = std::move(other.face2vertex_);
    face2cell_ = std::move(other.face2cell_);
    codim1_storage_mode_ = other.codim1_storage_mode_;
    cell2face_offsets_ = std::move(other.cell2face_offsets_);
    cell2face_ = std::move(other.cell2face_);
    cell2face_sense_ = std::move(other.cell2face_sense_);
    cell2face_perm_ = std::move(other.cell2face_perm_);

    edge2vertex_ = std::move(other.edge2vertex_);

    vertex_gid_ = std::move(other.vertex_gid_);
    cell_gid_ = std::move(other.cell_gid_);
    face_gid_ = std::move(other.face_gid_);
    local_face_gid_count_ = std::exchange(other.local_face_gid_count_, 0);
    edge_gid_ = std::move(other.edge_gid_);
    edge_gids_assigned_ = std::exchange(other.edge_gids_assigned_, false);

    vertex_owner_ = std::move(other.vertex_owner_);
    cell_owner_ = std::move(other.cell_owner_);
    face_gid_supplied_ = std::move(other.face_gid_supplied_);
    edge_gid_supplied_ = std::move(other.edge_gid_supplied_);

    vertex_label_id_ = std::move(other.vertex_label_id_);
    cell_region_id_ = std::move(other.cell_region_id_);
    face_boundary_id_ = std::move(other.face_boundary_id_);
    edge_label_id_ = std::move(other.edge_label_id_);
    cell_refinement_level_ = std::move(other.cell_refinement_level_);
    for (int i = 0; i < 4; ++i) {
        entity_sets_[i] = std::move(other.entity_sets_[i]);
        attachments_[i] = std::move(other.attachments_[i]);
    }
    label_from_name_ = std::move(other.label_from_name_);
    name_from_label_ = std::move(other.name_from_label_);

    next_field_id_ = other.next_field_id_;
    field_index_ = std::move(other.field_index_);
    field_descriptors_ = std::move(other.field_descriptors_);

    vertex2cell_offsets_ = std::move(other.vertex2cell_offsets_);
    vertex2cell_ = std::move(other.vertex2cell_);
    vertex2face_offsets_ = std::move(other.vertex2face_offsets_);
    vertex2face_ = std::move(other.vertex2face_);
    cell2cell_offsets_ = std::move(other.cell2cell_offsets_);
    cell2cell_ = std::move(other.cell2cell_);

    global2local_cell_ = std::move(other.global2local_cell_);
    global2local_vertex_ = std::move(other.global2local_vertex_);
    global2local_face_ = std::move(other.global2local_face_);
    global2local_edge_ = std::move(other.global2local_edge_);

    if (search_accel_) {
        search_accel_->invalidate();
    } else {
        search_accel_ = std::make_unique<SearchAccel>();
        event_bus_.subscribe(std::make_shared<SearchAccelInvalidator>(search_accel_.get()));
    }

    return *this;
}

// ==========================================
// Builder Methods
// ==========================================

void MeshBase::clear() {
    // Clear coordinates
    X_ref_.clear();
    X_cur_.clear();

    // Clear topology
    cell_shape_.clear();
    cell2vertex_offsets_.clear();
    cell2vertex_.clear();

    face_shape_.clear();
    face2vertex_offsets_.clear();
    face2vertex_.clear();
    face2cell_.clear();
    codim1_storage_mode_ = MeshCodim1StorageMode::None;
    cell2face_offsets_.clear();
    cell2face_.clear();
    cell2face_sense_.clear();

    edge2vertex_.clear();

    // Clear IDs
    vertex_gid_.clear();
    cell_gid_.clear();
    face_gid_.clear();
    local_face_gid_count_ = 0;
    edge_gid_.clear();
    edge_gids_assigned_ = false;

    // Clear ownership
    vertex_owner_.clear();
    cell_owner_.clear();
    face_gid_supplied_.clear();
    edge_gid_supplied_.clear();

	    // Clear labels
	    vertex_label_id_.clear();
	    cell_region_id_.clear();
	    face_boundary_id_.clear();
	    edge_label_id_.clear();
	    cell_refinement_level_.clear();
	    for (int i = 0; i < 4; ++i) {
	        entity_sets_[i].clear();
	    }
	    label_from_name_.clear();
    name_from_label_.clear();

    // Clear fields
    for (int i = 0; i < 4; ++i) {
        attachments_[i].by_name.clear();
    }
    field_index_.clear();
    field_descriptors_.clear();
    next_field_id_ = 1;

    // Clear adjacency caches
    invalidate_caches();

    // Clear global to local maps
    global2local_cell_.clear();
    global2local_vertex_.clear();
    global2local_face_.clear();
    global2local_edge_.clear();

    // Clear search structure
    clear_search_structure();

    // Reset dimension
    spatial_dim_ = 0;
    active_config_ = Configuration::Reference;
    rebase_info_ = {};

    // Notify observers
    event_bus_.notify(MeshEvent::TopologyChanged);
    event_bus_.notify_geometry_changed(GeometryRevisionDomain::All);
    event_bus_.notify(MeshEvent::FieldsChanged);
}

std::shared_ptr<MeshBase> MeshBase::copy_for_halo_validation() const {
    auto copy = std::make_shared<MeshBase>(spatial_dim_);
    // Packet discovery and cleanup must start at the exact published rows,
    // including sparse source numbers and the last published face assignment.
    copy->X_ref_ = X_ref_;
    copy->cell_shape_ = cell_shape_;
    copy->cell2vertex_offsets_ = cell2vertex_offsets_;
    copy->cell2vertex_ = cell2vertex_;
    copy->face_shape_ = face_shape_;
    copy->face2vertex_offsets_ = face2vertex_offsets_;
    copy->face2vertex_ = face2vertex_;
    copy->face2cell_ = face2cell_;
    copy->codim1_storage_mode_ = codim1_storage_mode_;
    copy->cell2face_offsets_ = cell2face_offsets_;
    copy->cell2face_ = cell2face_;
    copy->cell2face_sense_ = cell2face_sense_;
    copy->cell2face_perm_ = cell2face_perm_;
    copy->edge2vertex_ = edge2vertex_;
    copy->vertex_gid_ = vertex_gid_;
    copy->cell_gid_ = cell_gid_;
    copy->face_gid_ = face_gid_;
    copy->edge_gid_ = edge_gid_;
    copy->local_face_gid_count_ = local_face_gid_count_;
    copy->face_gid_supplied_ = face_gid_supplied_;
    copy->edge_gids_assigned_ = edge_gids_assigned_;
    copy->edge_gid_supplied_ = edge_gid_supplied_;
    copy->vertex_owner_ = vertex_owner_;
    copy->cell_owner_ = cell_owner_;
    for (const auto& name : field_names(EntityKind::Edge)) {
        copy->attach_field(EntityKind::Edge, name, field_type_by_name(EntityKind::Edge, name),
                           field_components_by_name(EntityKind::Edge, name),
                           field_bytes_per_component_by_name(EntityKind::Edge, name));
    }
    return copy;
}

void MeshBase::replace_with_rebuilt_mesh(MeshBase&& mesh) {
    mesh.mesh_id_ = std::move(mesh_id_);
    *this = std::move(mesh);
    event_bus_.notify(MeshEvent::TopologyChanged);
    event_bus_.notify_geometry_changed(GeometryRevisionDomain::All);
    event_bus_.notify(MeshEvent::FieldsChanged);
    event_bus_.notify(MeshEvent::NumberingChanged);
}

void MeshBase::reserve(index_t n_vertices, index_t n_cells, index_t n_faces) {
    // Reserve coordinate storage
    X_ref_.reserve(n_vertices * spatial_dim_);

    // Reserve cell storage
    cell_shape_.reserve(n_cells);
    cell2vertex_offsets_.reserve(n_cells + 1);
    // Estimate connectivity (8 vertices per cell average)
    cell2vertex_.reserve(n_cells * 8);

    // Reserve face storage if specified
    if (n_faces > 0) {
        face_shape_.reserve(n_faces);
        face2vertex_offsets_.reserve(n_faces + 1);
        face2vertex_.reserve(n_faces * 4);
        face2cell_.reserve(n_faces);
    }

	    // Reserve labels
	    vertex_label_id_.reserve(n_vertices);
	    cell_region_id_.reserve(n_cells);
	    if (n_faces > 0) {
	        face_boundary_id_.reserve(n_faces);
	    }

    // Reserve global IDs
    vertex_gid_.reserve(n_vertices);
    cell_gid_.reserve(n_cells);
}

//
// Connectivity storage note (cell2vertex_offsets / cell2vertex):
// We use a CSR-style layout to store variable-length vertex lists per cell.
// - The array `cell2vertex_offsets` has length n_cells + 1 and starts at 0.
// - For cell c, its vertices are in `cell2vertex[start:end]` where
//     start = cell2vertex_offsets[c]
//     end   = cell2vertex_offsets[c+1]
// Example:
//   offsets = [0, 3, 7, 10]
//   cell2vertex = [0,1,2,  0,3,2,4,  5,6,7]
//   => cell 0 -> [0,1,2]
//      cell 1 -> [0,3,2,4]
//      cell 2 -> [5,6,7]
// This compact scheme supports mixed element types without padding and scales
// to very large meshes (offset_t is 64-bit for >2B entries).
void MeshBase::build_from_arrays(
    int spatial_dim,
    const std::vector<real_t>& X_ref,
    const std::vector<offset_t>& cell2vertex_offsets,
    const std::vector<index_t>& cell2vertex,
    const std::vector<CellShape>& cell_shape) {
    auto X_ref_copy = X_ref;
    auto offsets_copy = cell2vertex_offsets;
    auto connectivity_copy = cell2vertex;
    auto shapes_copy = cell_shape;
    build_from_arrays(spatial_dim,
                      std::move(X_ref_copy),
                      std::move(offsets_copy),
                      std::move(connectivity_copy),
                      std::move(shapes_copy));
}

void MeshBase::build_from_arrays(
    int spatial_dim,
    std::vector<real_t>&& X_ref,
    std::vector<offset_t>&& cell2vertex_offsets,
    std::vector<index_t>&& cell2vertex,
    std::vector<CellShape>&& cell_shape) {

    const size_t n_vertices =
        validate_build_from_arrays_inputs(spatial_dim, X_ref, cell2vertex_offsets, cell_shape);

    // Clear existing data
    clear();

    // Set dimension
    spatial_dim_ = spatial_dim;

    // Move data
    X_ref_ = std::move(X_ref);
    cell2vertex_offsets_ = std::move(cell2vertex_offsets);
    cell2vertex_ = std::move(cell2vertex);
    cell_shape_ = std::move(cell_shape);

	    // Initialize region labels to 0
	    cell_region_id_.resize(cell_shape_.size(), 0);
	    cell_refinement_level_.resize(cell_shape_.size(), 0);

	    // Initialize vertex labels to INVALID_LABEL (unlabeled)
	    vertex_label_id_.resize(n_vertices, INVALID_LABEL);

    // Build global IDs (default to local indices)
    vertex_gid_.resize(n_vertices);
    std::iota(vertex_gid_.begin(), vertex_gid_.end(), 0);

    cell_gid_.resize(cell_shape_.size());
    std::iota(cell_gid_.begin(), cell_gid_.end(), 0);

    global2local_vertex_.clear();
    global2local_cell_.clear();

    // Notify observers
    event_bus_.notify(MeshEvent::TopologyChanged);
    mark_reference_geometry_changed();
}

void MeshBase::set_faces_from_arrays(
    const std::vector<CellShape>& face_shape,
    const std::vector<offset_t>& face2vertex_offsets,
    const std::vector<index_t>& face2vertex,
    const std::vector<std::array<index_t,2>>& face2cell) {
    auto face_shape_copy = face_shape;
    auto offsets_copy = face2vertex_offsets;
    auto connectivity_copy = face2vertex;
    auto face2cell_copy = face2cell;
    set_faces_from_arrays(std::move(face_shape_copy),
                          std::move(offsets_copy),
                          std::move(connectivity_copy),
                          std::move(face2cell_copy));
}

void MeshBase::set_faces_from_arrays(
    std::vector<CellShape>&& face_shape,
    std::vector<offset_t>&& face2vertex_offsets,
    std::vector<index_t>&& face2vertex,
    std::vector<std::array<index_t,2>>&& face2cell) {
    set_faces_from_arrays(std::move(face_shape),
                          std::move(face2vertex_offsets),
                          std::move(face2vertex),
                          std::move(face2cell),
                          MeshCodim1StorageMode::Explicit);
}

void MeshBase::set_faces_from_arrays(
    std::vector<CellShape>&& face_shape,
    std::vector<offset_t>&& face2vertex_offsets,
    std::vector<index_t>&& face2vertex,
    std::vector<std::array<index_t,2>>&& face2cell,
    MeshCodim1StorageMode storage_mode) {

    validate_set_faces_from_arrays_inputs(face_shape, face2vertex_offsets, face2cell);

    // Move face data
    face_shape_ = std::move(face_shape);
    face2vertex_offsets_ = std::move(face2vertex_offsets);
    face2vertex_ = std::move(face2vertex);
    face2cell_ = std::move(face2cell);
    codim1_storage_mode_ = storage_mode;

    // Build cell->face adjacency if cell count is known. Orientation (sense) is unknown here,
    // unless provided explicitly via set_cell_faces_from_arrays().
    cell2face_offsets_.assign(cell_shape_.size() + 1, 0);
    if (!cell_shape_.empty() && !face2cell_.empty()) {
        for (const auto& fc : face2cell_) {
            if (fc[0] != INVALID_INDEX) cell2face_offsets_[static_cast<size_t>(fc[0]) + 1]++;
            if (fc[1] != INVALID_INDEX) cell2face_offsets_[static_cast<size_t>(fc[1]) + 1]++;
        }
        for (size_t i = 0; i + 1 < cell2face_offsets_.size(); ++i) {
            cell2face_offsets_[i + 1] += cell2face_offsets_[i];
        }
        cell2face_.assign(static_cast<size_t>(cell2face_offsets_.back()), INVALID_INDEX);
        cell2face_sense_.assign(cell2face_.size(), 0);
        std::vector<offset_t> cursor = cell2face_offsets_;
        for (index_t f = 0; f < static_cast<index_t>(face2cell_.size()); ++f) {
            const auto& fc = face2cell_[static_cast<size_t>(f)];
            if (fc[0] != INVALID_INDEX) {
                const size_t pos = static_cast<size_t>(cursor[static_cast<size_t>(fc[0])]++);
                cell2face_[pos] = f;
            }
            if (fc[1] != INVALID_INDEX) {
                const size_t pos = static_cast<size_t>(cursor[static_cast<size_t>(fc[1])]++);
                cell2face_[pos] = f;
            }
        }
    }

    // Initialize boundary labels to INVALID_LABEL (unlabeled)
    face_boundary_id_.resize(face_shape_.size(), INVALID_LABEL);

    // Build face global IDs
    face_gid_.resize(face_shape_.size());
    std::iota(face_gid_.begin(), face_gid_.end(), 0);
    face_gid_supplied_.clear();
    local_face_gid_count_ = static_cast<std::uint32_t>(face_gid_.size());

    global2local_face_.clear();

    // Keep face-attached fields consistent with the new face count.
    resize_fields(EntityKind::Face, face_shape_.size());

    // Topology changed -> invalidate caches and notify observers
    invalidate_caches();
    event_bus_.notify(MeshEvent::TopologyChanged);
}

void MeshBase::set_cell_faces_from_arrays(
    const std::vector<offset_t>& cell2face_offsets,
    const std::vector<index_t>& cell2face,
    const std::vector<int8_t>& cell2face_sense) {

    if (cell2face_offsets.size() != cell_shape_.size() + 1) {
        throw std::invalid_argument("set_cell_faces_from_arrays: offsets size mismatch with n_cells");
    }
    if (!cell2face_offsets.empty() && cell2face_offsets.front() != 0) {
        throw std::invalid_argument("set_cell_faces_from_arrays: offsets must start at 0");
    }
    if (cell2face_offsets.empty() && !cell_shape_.empty()) {
        throw std::invalid_argument("set_cell_faces_from_arrays: empty offsets for non-empty cell list");
    }
    if (!cell2face_offsets.empty() && static_cast<size_t>(cell2face_offsets.back()) != cell2face.size()) {
        throw std::invalid_argument("set_cell_faces_from_arrays: offsets back != connectivity size");
    }
    if (cell2face.size() != cell2face_sense.size()) {
        throw std::invalid_argument("set_cell_faces_from_arrays: sense size mismatch");
    }

    cell2face_offsets_ = cell2face_offsets;
    cell2face_ = cell2face;
    cell2face_sense_ = cell2face_sense;

    invalidate_caches();
    event_bus_.notify(MeshEvent::TopologyChanged);
}

void MeshBase::set_edges_from_arrays(const std::vector<std::array<index_t,2>>& edge2vertex) {
    auto edge2vertex_copy = edge2vertex;
    set_edges_from_arrays(std::move(edge2vertex_copy));
}

void MeshBase::set_edges_from_arrays(std::vector<std::array<index_t,2>>&& edge2vertex) {
    edge2vertex_ = std::move(edge2vertex);

	    // Initialize edge labels to INVALID_LABEL (unlabeled)
	    edge_label_id_.resize(edge2vertex_.size(), INVALID_LABEL);

    // Build edge global IDs
    edge_gids_assigned_ = false;
    edge_gid_supplied_.clear();
    edge_gid_.resize(edge2vertex_.size());
    std::iota(edge_gid_.begin(), edge_gid_.end(), 0);

    global2local_edge_.clear();

    // Keep edge-attached fields consistent with the new edge count.
    resize_fields(EntityKind::Edge, edge2vertex_.size());

    // Topology changed -> invalidate caches and notify observers
    invalidate_caches();
    event_bus_.notify(MeshEvent::TopologyChanged);
}

void MeshBase::finalize() {
    finalize(MeshFinalizeOptions{});
}

void MeshBase::finalize(const MeshFinalizeOptions& options) {
    // Build face connectivity if not provided. Faces are (n-1)-entities:
    // - In 3D meshes: polygonal faces
    // - In 2D meshes: edges (lines)
    if (options.codim1_storage != MeshCodim1StorageMode::None &&
        face_shape_.empty() && !cell_shape_.empty() && spatial_dim_ >= 2) {
        const auto build_compact_linear_faces = [&]() -> bool {
            size_t record_count = 0;
            for (index_t c = 0; c < static_cast<index_t>(cell_shape_.size()); ++c) {
                auto [vertices_ptr, n_vertices] = cell_vertices_span(c);
                if (!vertices_ptr) {
                    return false;
                }

                const auto& cshape = cell_shape(c);
                const auto face_view = CellTopology::get_oriented_boundary_faces_view(cshape.family);
                if (!face_view.indices || !face_view.offsets || face_view.face_count <= 0) {
                    return false;
                }
                if (cshape.order > 1 || n_vertices > static_cast<size_t>(std::max(0, cshape.num_corners))) {
                    return false;
                }

                for (int f = 0; f < face_view.face_count; ++f) {
                    const int begin = face_view.offsets[f];
                    const int end = face_view.offsets[f + 1];
                    const int face_vertices = end - begin;
                    if (face_vertices < 2 || face_vertices > 4) {
                        return false;
                    }
                    for (int j = begin; j < end; ++j) {
                        const auto local_v = face_view.indices[j];
                        if (local_v < 0 || static_cast<size_t>(local_v) >= n_vertices) {
                            return false;
                        }
                    }
                    ++record_count;
                }
            }

            if (record_count == 0) {
                return false;
            }

            std::vector<CompactFaceRecord> records;
            records.reserve(record_count);
            for (index_t c = 0; c < static_cast<index_t>(cell_shape_.size()); ++c) {
                auto [vertices_ptr, n_vertices] = cell_vertices_span(c);
                (void)n_vertices;
                const auto face_view = CellTopology::get_oriented_boundary_faces_view(cell_shape(c).family);
                for (int f = 0; f < face_view.face_count; ++f) {
                    const int begin = face_view.offsets[f];
                    const int end = face_view.offsets[f + 1];

                    CompactFaceRecord record;
                    record.cell = c;
                    record.n_vertices = static_cast<std::uint8_t>(end - begin);
                    for (int j = 0; j < static_cast<int>(record.n_vertices); ++j) {
                        const auto local_v = face_view.indices[begin + j];
                        const auto vertex = vertices_ptr[local_v];
                        record.oriented[static_cast<size_t>(j)] = vertex;
                        record.key[static_cast<size_t>(j)] = vertex;
                    }
                    std::sort(record.key.begin(), record.key.begin() + record.n_vertices);
                    records.push_back(record);
                }
            }

            std::sort(records.begin(), records.end(),
                      [](const CompactFaceRecord& a, const CompactFaceRecord& b) {
                          if (a.n_vertices != b.n_vertices) {
                              return a.n_vertices < b.n_vertices;
                          }
                          for (std::uint8_t i = 0; i < a.n_vertices; ++i) {
                              const auto av = a.key[static_cast<size_t>(i)];
                              const auto bv = b.key[static_cast<size_t>(i)];
                              if (av != bv) {
                                  return av < bv;
                              }
                          }
                          return a.cell < b.cell;
                      });

            const bool keep_boundary_only =
                options.codim1_storage == MeshCodim1StorageMode::BoundaryOnly;

            std::vector<CellShape> new_face_shape;
            std::vector<offset_t> new_face2vertex_offsets;
            std::vector<index_t> new_face2vertex;
            std::vector<std::array<index_t,2>> new_face2cell;

            new_face_shape.reserve(records.size());
            new_face2vertex_offsets.reserve(records.size() + 1);
            new_face2vertex.reserve(records.size() * 4);
            new_face2cell.reserve(records.size());
            new_face2vertex_offsets.push_back(0);

            size_t i = 0;
            while (i < records.size()) {
                const auto& first = records[i];
                std::array<index_t,2> adj = {{first.cell, INVALID_INDEX}};

                size_t j = i + 1;
                while (j < records.size() && same_compact_face_key(first, records[j])) {
                    if (records[j].cell != adj[0] && adj[1] == INVALID_INDEX) {
                        adj[1] = records[j].cell;
                    }
                    ++j;
                }

                if (keep_boundary_only && adj[1] != INVALID_INDEX) {
                    i = j;
                    continue;
                }

                for (std::uint8_t k = 0; k < first.n_vertices; ++k) {
                    new_face2vertex.push_back(first.oriented[static_cast<size_t>(k)]);
                }
                new_face2vertex_offsets.push_back(static_cast<offset_t>(new_face2vertex.size()));

                CellShape fshape;
                fshape.family = compact_face_family(spatial_dim_, first.n_vertices);
                fshape.num_corners = static_cast<int>(first.n_vertices);
                fshape.order = 1;
                fshape.is_mixed_order = false;
                new_face_shape.push_back(fshape);
                new_face2cell.push_back(adj);

                i = j;
            }

            set_faces_from_arrays(std::move(new_face_shape),
                                  std::move(new_face2vertex_offsets),
                                  std::move(new_face2vertex),
                                  std::move(new_face2cell),
                                  options.codim1_storage);
            return true;
        };

        if (!build_compact_linear_faces()) {
        struct FaceAcc {
            std::vector<index_t> oriented_vertices;
            std::vector<index_t> incident_cells;
            CellFamily family = CellFamily::Polygon;
            int num_corners = 0;
            int order = 1;
            bool family_set = false;
        };

        std::unordered_map<BoundaryKey, FaceAcc, BoundaryKey::Hash> face_map;

        // Enumerate (n-1)-entities from each cell using CellTopology definitions
        for (index_t c = 0; c < static_cast<index_t>(cell_shape_.size()); ++c) {
            auto [vertices_ptr, n_vertices] = cell_vertices_span(c);
            const auto& cshape = cell_shape(c);

            // Handle standard families via CellTopology; handle 2D polygons explicitly.
            if ((cshape.family == CellFamily::Triangle) ||
                (cshape.family == CellFamily::Quad)     ||
                (cshape.family == CellFamily::Tetra)    ||
                (cshape.family == CellFamily::Hex)      ||
                (cshape.family == CellFamily::Wedge)    ||
                (cshape.family == CellFamily::Pyramid)) {
                auto face_defs = CellTopology::get_boundary_faces(cshape.family);
                auto oriented_defs = CellTopology::get_oriented_boundary_faces(cshape.family);

                // Deduce p and high-order kind from the cell's node count (VTK-like ordering).
                int p = 1;
                CellTopology::HighOrderKind kind = CellTopology::HighOrderKind::Lagrange;
                if (n_vertices > static_cast<size_t>(cshape.num_corners)) {
                    const int p_ser = CellTopology::infer_serendipity_order(cshape.family, n_vertices);
                    const int p_lag = CellTopology::infer_lagrange_order(cshape.family, n_vertices);
                    if (p_ser > 0) {
                        p = p_ser;
                        kind = CellTopology::HighOrderKind::Serendipity;
                    } else if (p_lag > 0) {
                        p = p_lag;
                        kind = CellTopology::HighOrderKind::Lagrange;
                    } else if (cshape.order > 1) {
                        // Fallback to declared order (best-effort).
                        p = cshape.order;
                    }
                }

                // CellTopology provides canonical (sorted) face definitions and oriented face
                // definitions, but their ordering is not guaranteed to match (e.g., tetrahedra).
                // Build a mapping so the oriented definition used for connectivity corresponds to
                // the same canonical face key.
                std::unordered_map<BoundaryKey, int, BoundaryKey::Hash> oriented_face_id;
                oriented_face_id.reserve(oriented_defs.size());
                for (int oi = 0; oi < static_cast<int>(oriented_defs.size()); ++oi) {
                    oriented_face_id.emplace(BoundaryKey(oriented_defs[static_cast<size_t>(oi)]), oi);
                }

                for (size_t i = 0; i < face_defs.size(); ++i) {
                    // Canonical key (sorted vertices)
                    std::vector<index_t> face_vertices;
                    face_vertices.reserve(face_defs[i].size());
                    for (index_t li : face_defs[i]) face_vertices.push_back(vertices_ptr[li]);
                    BoundaryKey key(face_vertices);

                    int oriented_face = static_cast<int>(i);
                    {
                        const auto it = oriented_face_id.find(BoundaryKey(face_defs[i]));
                        if (it != oriented_face_id.end()) {
                            oriented_face = it->second;
                        }
                    }

                    // Oriented face nodes (corners + high-order nodes when p>1).
                    std::vector<index_t> orn;
                    if (p <= 1) {
                        const auto& odef = (oriented_face >= 0 &&
                                            oriented_face < static_cast<int>(oriented_defs.size()))
                                               ? oriented_defs[static_cast<size_t>(oriented_face)]
                                               : face_defs[i];
                        orn.reserve(odef.size());
                        for (index_t li : odef) orn.push_back(vertices_ptr[li]);
                    } else {
                        const auto local = CellTopology::high_order_face_local_nodes(cshape.family, p,
                                                                                      oriented_face, kind);
                        orn.reserve(local.size());
                        for (index_t li : local) {
                            const size_t idx = static_cast<size_t>(li);
                            if (idx >= n_vertices) {
                                throw std::runtime_error("MeshBase::finalize: high-order face index out of range");
                            }
                            orn.push_back(vertices_ptr[idx]);
                        }
                    }

                    auto& acc = face_map[key];
                    if (acc.oriented_vertices.empty()) acc.oriented_vertices = std::move(orn);
                    acc.incident_cells.push_back(c);

                    // Derive face family from mesh dimension and cell topology
                    if (!acc.family_set) {
                        if (spatial_dim_ == 2) {
                            acc.family = CellFamily::Line;  // faces of 2D cells are edges
                        } else {
                            const size_t fsize = face_defs[i].size();
                            acc.family = (fsize == 3) ? CellFamily::Triangle
                                        : (fsize == 4) ? CellFamily::Quad
                                                       : CellFamily::Polygon;
                        }
                        acc.num_corners = static_cast<int>(face_defs[i].size());
                        acc.order = std::max(1, p);
                        acc.family_set = true;
                    }
                }
            } else if (cshape.family == CellFamily::Polygon && spatial_dim_ == 2) {
                // Build edges as codim-1 entities for a 2D polygon by connecting consecutive vertices
                const int nc = (cshape.num_corners > 0) ? cshape.num_corners : static_cast<int>(n_vertices);
                if (nc >= 2) {
                    for (int i = 0; i < nc; ++i) {
                        index_t a = vertices_ptr[i];
                        index_t b = vertices_ptr[(i + 1) % nc];
                        std::vector<index_t> face_vertices = {a, b};
                        BoundaryKey key(face_vertices);

                        std::vector<index_t> orn = {a, b};
                        auto& acc = face_map[key];
                        if (acc.oriented_vertices.empty()) acc.oriented_vertices = std::move(orn);
                        acc.incident_cells.push_back(c);
                        if (!acc.family_set) {
                            acc.family = CellFamily::Line;
                            acc.num_corners = 2;
                            acc.family_set = true;
                        }
                    }
                }
            } else {
                // Unsupported for codim-1 extraction (e.g., 3D polyhedra without explicit face lists)
                // Skip gracefully.
                continue;
            }
        }

        // Finalize arrays
        std::vector<CellShape> new_face_shape;
        std::vector<offset_t>  new_face2vertex_offsets;
        std::vector<index_t>   new_face2vertex;
        std::vector<std::array<index_t,2>> new_face2cell;

        new_face2vertex_offsets.reserve(face_map.size() + 1);
        new_face2vertex_offsets.push_back(0);
        new_face_shape.reserve(face_map.size());
        new_face2cell.reserve(face_map.size());

        const bool keep_boundary_only =
            options.codim1_storage == MeshCodim1StorageMode::BoundaryOnly;

        for (const auto& kv : face_map) {
            const auto& acc = kv.second;
            if (keep_boundary_only && acc.incident_cells.size() > 1u) {
                continue;
            }

            // Connectivity
            for (index_t v : acc.oriented_vertices) new_face2vertex.push_back(v);
            new_face2vertex_offsets.push_back(static_cast<offset_t>(new_face2vertex.size()));

            // Shape
            CellShape fshape;
            fshape.family = acc.family;
            fshape.num_corners = acc.num_corners;
            fshape.order = acc.order;
            fshape.is_mixed_order = false;
            new_face_shape.push_back(fshape);

            // Adjacent cells (up to 2)
            std::array<index_t,2> adj = {{INVALID_INDEX, INVALID_INDEX}};
            if (!acc.incident_cells.empty()) adj[0] = acc.incident_cells[0];
            if (acc.incident_cells.size() > 1) adj[1] = acc.incident_cells[1];
            new_face2cell.push_back(adj);
        }

        set_faces_from_arrays(std::move(new_face_shape),
                              std::move(new_face2vertex_offsets),
                              std::move(new_face2vertex),
                              std::move(new_face2cell),
                              options.codim1_storage);
        }
    }

    // Build edge connectivity for 2D/3D meshes if not provided
    if (options.edge_storage && edge2vertex_.empty() && spatial_dim_ >= 2 && !cell_shape_.empty()) {
        bool polyhedron_requires_faces = false;
        for (index_t c = 0; c < static_cast<index_t>(cell_shape_.size()); ++c) {
            if (cell_shape_[static_cast<size_t>(c)].family != CellFamily::Polyhedron) {
                continue;
            }
            // For generic polyhedra, edges are not well-defined without explicit face lists.
            if (cell_faces(c).empty()) {
                polyhedron_requires_faces = true;
                break;
            }
        }

        if (!polyhedron_requires_faces) {
            auto edges = MeshTopology::extract_edges(*this);
            set_edges_from_arrays(std::move(edges));
        }
    }

    // Validate basic mesh consistency
    validate_basic();

    // No event: finalize() is a check; mutating calls already notified

    // Populate num_faces_hint for polyhedra when face connectivity is available
    if (!face2cell_.empty()) {
        std::vector<int> face_count_per_cell(cell_shape_.size(), 0);
        for (const auto& fc : face2cell_) {
            if (fc[0] != INVALID_INDEX) face_count_per_cell[static_cast<size_t>(fc[0])]++;
            if (fc[1] != INVALID_INDEX) face_count_per_cell[static_cast<size_t>(fc[1])]++;
        }
        for (size_t c = 0; c < cell_shape_.size(); ++c) {
            if (cell_shape_[c].family == CellFamily::Polyhedron) {
                cell_shape_[c].num_faces_hint = face_count_per_cell[c];
            }
        }
    }
}

// ==========================================
// Coordinate Management
// ==========================================

void MeshBase::ensure_current_coords_buffer() {
    if (X_cur_.size() != X_ref_.size()) {
        X_cur_ = X_ref_;
    }
}

void MeshBase::mark_geometry_changed() {
    mark_current_geometry_changed();
}

void MeshBase::mark_reference_geometry_changed() {
    event_bus_.notify_geometry_changed(GeometryRevisionDomain::Reference);
}

void MeshBase::mark_current_geometry_changed() {
    event_bus_.notify_geometry_changed(GeometryRevisionDomain::Current);
}

void MeshBase::set_current_coords(const std::vector<real_t>& Xcur) {
    if (Xcur.size() != X_ref_.size()) {
        throw std::invalid_argument("set_current_coords: size mismatch with reference coordinates");
    }
    X_cur_ = Xcur;
    mark_geometry_changed();
}

void MeshBase::clear_current_coords() {
    X_cur_.clear();
    mark_geometry_changed();
}

void MeshBase::rebase_reference_to_current(const ReferenceRebaseOptions& options) {
    if (!has_current_coords()) {
        throw std::invalid_argument("rebase_reference_to_current: current coordinates are not available");
    }
    if (X_cur_.size() != X_ref_.size()) {
        throw std::invalid_argument("rebase_reference_to_current: current/reference coordinate size mismatch");
    }

    ReferenceRebaseOptions effective = options;
    effective.source = ReferenceRebaseSource::CurrentConfiguration;
    X_ref_ = X_cur_;

    switch (effective.current_policy) {
      case ReferenceRebaseCurrentPolicy::ClearCurrent:
        X_cur_.clear();
        break;
      case ReferenceRebaseCurrentPolicy::PreserveCurrent:
        break;
      case ReferenceRebaseCurrentPolicy::SetCurrentToReference:
        X_cur_ = X_ref_;
        break;
    }

    rebase_info_.mode = ReferenceConfigurationMode::UpdatedLagrangianRebased;
    rebase_info_.last_source = effective.source;
    ++rebase_info_.epoch;

    apply_rebase_motion_policy(*this, effective);
    event_bus_.notify_reference_rebased();
    apply_rebase_active_configuration(*this, effective.active_configuration_after);
}

void MeshBase::rebase_reference_coordinates(
    std::vector<real_t> Xref,
    const ReferenceRebaseOptions& options) {
    if (Xref.size() != X_ref_.size()) {
        throw std::invalid_argument("rebase_reference_coordinates: size mismatch with existing reference coordinates");
    }

    ReferenceRebaseOptions effective = options;
    if (effective.source == ReferenceRebaseSource::CurrentConfiguration) {
        effective.source = ReferenceRebaseSource::ExplicitCoordinates;
    }
    X_ref_ = std::move(Xref);

    switch (effective.current_policy) {
      case ReferenceRebaseCurrentPolicy::ClearCurrent:
        X_cur_.clear();
        break;
      case ReferenceRebaseCurrentPolicy::PreserveCurrent:
        if (!X_cur_.empty() && X_cur_.size() != X_ref_.size()) {
          X_cur_.clear();
        }
        break;
      case ReferenceRebaseCurrentPolicy::SetCurrentToReference:
        X_cur_ = X_ref_;
        break;
    }

    rebase_info_.mode = rebase_mode_for_source(effective.source);
    rebase_info_.last_source = effective.source;
    ++rebase_info_.epoch;

    apply_rebase_motion_policy(*this, effective);
    event_bus_.notify_reference_rebased();
    apply_rebase_active_configuration(*this, effective.active_configuration_after);
}

void MeshBase::rebase_reference_after_remesh(std::vector<real_t> Xref,
                                             ReferenceRebaseOptions options) {
    options.source = ReferenceRebaseSource::RemeshedReference;
    rebase_reference_coordinates(std::move(Xref), options);
}

void MeshBase::restore_restart_revision_metadata(ReferenceRebaseInfo rebase_info,
                                                 MeshRevisionState revisions) {
    rebase_info_ = rebase_info;
    event_bus_.restore_revision_state(revisions);
}

void MeshBase::use_reference_configuration() {
    if (active_config_ != Configuration::Reference) {
        active_config_ = Configuration::Reference;
        event_bus_.mark_active_configuration_changed();
    }
}

void MeshBase::use_current_configuration() {
    if (active_config_ != Configuration::Current) {
        active_config_ = Configuration::Current;
        event_bus_.mark_active_configuration_changed();
    }
}

std::array<real_t,3> MeshBase::get_vertex_coords(index_t v) const {
    std::array<real_t,3> pt{0,0,0};
    if (v < 0 || static_cast<size_t>(v) >= n_vertices()) return pt;
    const std::vector<real_t>& coords = (has_current_coords()) ? X_cur_ : X_ref_;
    int d = std::max(1, spatial_dim_);
    for (int i = 0; i < d && i < 3; ++i) {
        pt[i] = coords[static_cast<size_t>(v) * d + i];
    }
    return pt;
}

void MeshBase::set_vertex_coords(index_t v, const std::array<real_t,3>& xyz) {
    if (v < 0 || static_cast<size_t>(v) >= n_vertices()) return;
    int d = std::max(1, spatial_dim_);
    if (X_cur_.size() != X_ref_.size()) {
        X_cur_ = X_ref_;
    }
    for (int i = 0; i < d && i < 3; ++i) {
        X_cur_[static_cast<size_t>(v) * d + i] = xyz[i];
    }
    mark_geometry_changed();
}

GeometryOrderDescriptor MeshBase::geometry_order_descriptor() const {
    GeometryOrderDescriptor descriptor;
    descriptor.storage = GeometryDofStorage::VertexCoordinates;
    descriptor.max_order = 1;
    descriptor.reference_dofs = n_vertices();
    descriptor.current_dofs = has_current_coords() ? n_vertices() : 0u;

    bool first = true;
    int first_order = 1;
    for (index_t c = 0; c < static_cast<index_t>(n_cells()); ++c) {
        const int order = geometry_order(c);
        descriptor.max_order = std::max(descriptor.max_order, order);
        if (first) {
            first_order = order;
            first = false;
        } else if (order != first_order) {
            descriptor.has_mixed_order = true;
        }
        if (cell_shape_[static_cast<size_t>(c)].is_mixed_order) {
            descriptor.has_mixed_order = true;
        }
    }

    descriptor.has_high_order = descriptor.max_order > 1;
    return descriptor;
}

int MeshBase::geometry_order(index_t c) const {
    auto [ptr, count] = cell_vertices_span(c);
    (void)ptr;
    const auto& shape = cell_shape_.at(static_cast<size_t>(c));
    return infer_geometry_order_info(shape.family, shape.order, shape.num_corners, count).order;
}

bool MeshBase::has_high_order_geometry() const {
    return geometry_order_descriptor().has_high_order;
}

std::vector<index_t> MeshBase::cell_geometry_dofs(index_t c) const {
    return cell_vertices(c);
}

std::vector<index_t> MeshBase::cell_edge_geometry_dofs(index_t c, int edge_id) const {
    auto [ptr, count] = cell_vertices_span(c);
    const auto& shape = cell_shape_.at(static_cast<size_t>(c));
    const auto info = infer_geometry_order_info(shape.family, shape.order, shape.num_corners, count);

    if (shape.family == CellFamily::Line) {
        if (edge_id != 0) {
            throw std::out_of_range("cell_edge_geometry_dofs: invalid line edge id");
        }
        return std::vector<index_t>(ptr, ptr + count);
    }

    if (shape.family == CellFamily::Polygon) {
        const int corner_count =
            shape.num_corners > 0
                ? std::min<int>(shape.num_corners, static_cast<int>(count))
                : static_cast<int>(count);
        if (corner_count < 2) {
            return {};
        }
        const auto eview = CellTopology::get_polygon_edges_view(corner_count);
        if (edge_id < 0 || edge_id >= eview.edge_count || !eview.pairs_flat) {
            throw std::out_of_range("cell_edge_geometry_dofs: invalid polygon edge id");
        }

        int order = std::max(1, info.order);
        if (count <= static_cast<size_t>(corner_count)) {
            order = 1;
        } else if (order <= 1) {
            const size_t edge_node_count =
                count - static_cast<size_t>(corner_count);
            if (edge_node_count % static_cast<size_t>(corner_count) == 0u) {
                order = static_cast<int>(
                    edge_node_count / static_cast<size_t>(corner_count)) + 1;
            }
        }

        std::vector<index_t> out;
        out.reserve(static_cast<size_t>(order + 1));
        out.push_back(ptr[static_cast<size_t>(eview.pairs_flat[2 * edge_id])]);
        for (int k = 0; k < order - 1; ++k) {
            const size_t local =
                static_cast<size_t>(corner_count) +
                static_cast<size_t>(edge_id) *
                    static_cast<size_t>(std::max(0, order - 1)) +
                static_cast<size_t>(k);
            if (local >= count) {
                throw std::runtime_error(
                    "cell_edge_geometry_dofs: polygon high-order edge node index out of range");
            }
            out.push_back(ptr[local]);
        }
        out.push_back(ptr[static_cast<size_t>(eview.pairs_flat[2 * edge_id + 1])]);
        return out;
    }

    std::vector<index_t> local;
    try {
        local = CellTopology::high_order_edge_local_nodes(shape.family, info.order, edge_id, info.kind);
    } catch (const std::exception&) {
        return {};
    }

    std::vector<index_t> out;
    out.reserve(local.size());
    for (const index_t li : local) {
        const size_t idx = static_cast<size_t>(li);
        if (idx >= count) {
            throw std::runtime_error("cell_edge_geometry_dofs: local high-order edge node index out of range");
        }
        out.push_back(ptr[idx]);
    }
    return out;
}

std::vector<index_t> MeshBase::cell_face_geometry_dofs(index_t c, int face_id) const {
    auto [ptr, count] = cell_vertices_span(c);
    const auto& shape = cell_shape_.at(static_cast<size_t>(c));
    const auto info = infer_geometry_order_info(shape.family, shape.order, shape.num_corners, count);

    if (shape.family == CellFamily::Line) {
        if (face_id < 0 || face_id >= 2 || count < 2u) {
            throw std::out_of_range("cell_face_geometry_dofs: invalid line face id");
        }
        return {ptr[static_cast<size_t>(face_id)]};
    }

    std::vector<index_t> local;
    try {
        local = CellTopology::high_order_face_local_nodes(shape.family, info.order, face_id, info.kind);
    } catch (const std::exception&) {
        return {};
    }

    std::vector<index_t> out;
    out.reserve(local.size());
    for (const index_t li : local) {
        const size_t idx = static_cast<size_t>(li);
        if (idx >= count) {
            throw std::runtime_error("cell_face_geometry_dofs: local high-order face node index out of range");
        }
        out.push_back(ptr[idx]);
    }
    return out;
}

std::vector<index_t> MeshBase::cell_interior_geometry_dofs(index_t c) const {
    auto [ptr, count] = cell_vertices_span(c);
    const auto& shape = cell_shape_.at(static_cast<size_t>(c));
    const int topo_dim = cell_topological_dimension(shape.family);
    if (count == 0u || topo_dim == 0) {
        return {};
    }

    const auto info = infer_geometry_order_info(shape.family, shape.order, shape.num_corners, count);
    std::vector<bool> on_boundary(count, false);

    if (shape.family == CellFamily::Line) {
        if (count >= 1u) on_boundary[0] = true;
        if (count >= 2u) on_boundary[1] = true;
    } else if (topo_dim == 2) {
        const auto fview = CellTopology::get_oriented_boundary_faces_view(shape.family);
        if (fview.face_count <= 0) {
            const int nc = std::min<int>(std::max(0, shape.num_corners), static_cast<int>(count));
            for (int i = 0; i < nc; ++i) {
                on_boundary[static_cast<size_t>(i)] = true;
            }
        } else {
            for (int f = 0; f < fview.face_count; ++f) {
                for (const index_t li : CellTopology::high_order_face_local_nodes(shape.family, info.order, f, info.kind)) {
                    const size_t idx = static_cast<size_t>(li);
                    if (idx < count) {
                        on_boundary[idx] = true;
                    }
                }
            }
        }
    } else if (topo_dim == 3) {
        const auto fview = CellTopology::get_oriented_boundary_faces_view(shape.family);
        if (fview.face_count <= 0) {
            const int nc = std::min<int>(std::max(0, shape.num_corners), static_cast<int>(count));
            for (int i = 0; i < nc; ++i) {
                on_boundary[static_cast<size_t>(i)] = true;
            }
        } else {
            for (int f = 0; f < fview.face_count; ++f) {
                for (const index_t li : CellTopology::high_order_face_local_nodes(shape.family, info.order, f, info.kind)) {
                    const size_t idx = static_cast<size_t>(li);
                    if (idx < count) {
                        on_boundary[idx] = true;
                    }
                }
            }
        }
    }

    std::vector<index_t> out;
    for (size_t li = 0; li < count; ++li) {
        if (!on_boundary[li]) {
            out.push_back(ptr[li]);
        }
    }
    return out;
}

std::array<real_t,3> MeshBase::geometry_dof_coords(index_t dof, Configuration cfg) const {
    if (dof < 0 || static_cast<size_t>(dof) >= n_vertices()) {
        throw std::out_of_range("geometry_dof_coords: geometry DOF index out of range");
    }
    const bool use_current =
        (cfg == Configuration::Current || cfg == Configuration::Deformed) && has_current_coords();
    return read_geometry_coords(use_current ? X_cur_ : X_ref_, spatial_dim_, dof);
}

void MeshBase::set_reference_geometry_dof_coords(index_t dof, const std::array<real_t,3>& xyz) {
    if (dof < 0 || static_cast<size_t>(dof) >= n_vertices()) {
        throw std::out_of_range("set_reference_geometry_dof_coords: geometry DOF index out of range");
    }
    write_geometry_coords(X_ref_, spatial_dim_, dof, xyz);
    mark_reference_geometry_changed();
}

void MeshBase::set_current_geometry_dof_coords(index_t dof, const std::array<real_t,3>& xyz) {
    if (dof < 0 || static_cast<size_t>(dof) >= n_vertices()) {
        throw std::out_of_range("set_current_geometry_dof_coords: geometry DOF index out of range");
    }
    ensure_current_coords_buffer();
    write_geometry_coords(X_cur_, spatial_dim_, dof, xyz);
    mark_current_geometry_changed();
}

// ==========================================
// Topology Access
// ==========================================

std::pair<const index_t*, size_t> MeshBase::cell_vertices_span(index_t c) const {
    if (c < 0 || c >= static_cast<index_t>(cell_shape_.size())) {
        throw std::out_of_range("cell_vertices_span: invalid cell index");
    }

    offset_t start = cell2vertex_offsets_[c];
    offset_t end = cell2vertex_offsets_[c + 1];
    size_t count = static_cast<size_t>(end - start);

    return {&cell2vertex_[start], count};
}

std::pair<const index_t*, size_t> MeshBase::cell_corner_vertices_span(index_t c) const {
    auto [ptr, count] = cell_vertices_span(c);
    const auto& shape = cell_shape(c);
    const auto corners = static_cast<size_t>(std::max(0, shape.num_corners));
    if (corners == 0u || corners > count) {
        return {ptr, count};
    }
    return {ptr, corners};
}

std::vector<index_t> MeshBase::cell_vertices(index_t c) const {
    auto [ptr, count] = cell_vertices_span(c);
    return std::vector<index_t>(ptr, ptr + count);
}

std::vector<index_t> MeshBase::cell_corner_vertices(index_t c) const {
    auto [ptr, count] = cell_corner_vertices_span(c);
    return std::vector<index_t>(ptr, ptr + count);
}

std::pair<const index_t*, size_t> MeshBase::face_vertices_span(index_t f) const {
    if (f < 0 || f >= static_cast<index_t>(face_shape_.size())) {
        throw std::out_of_range("face_vertices_span: invalid face index");
    }

    offset_t start = face2vertex_offsets_[f];
    offset_t end = face2vertex_offsets_[f + 1];
    size_t count = static_cast<size_t>(end - start);

    return {&face2vertex_[start], count};
}

std::vector<index_t> MeshBase::face_vertices(index_t f) const {
    auto [ptr, count] = face_vertices_span(f);
    return std::vector<index_t>(ptr, ptr + count);
}

std::vector<index_t> MeshBase::cell_faces(index_t c) const {
    auto [ptr, count] = cell_faces_span(c);
    if (ptr && count > 0) {
        return std::vector<index_t>(ptr, ptr + count);
    }
    std::vector<index_t> faces;
    for (index_t f = 0; f < static_cast<index_t>(face2cell_.size()); ++f) {
        const auto& fc = face2cell_[f];
        if (fc[0] == c || fc[1] == c) {
            faces.push_back(f);
        }
    }
    return faces;
}

std::pair<const index_t*, size_t> MeshBase::cell_faces_span(index_t c) const {
    if (c < 0 || c >= static_cast<index_t>(cell_shape_.size())) {
        throw std::out_of_range("cell_faces_span: invalid cell index");
    }
    if (cell2face_offsets_.size() != cell_shape_.size() + 1 || cell2face_.empty()) {
        return {nullptr, 0};
    }
    const offset_t start = cell2face_offsets_[static_cast<size_t>(c)];
    const offset_t end = cell2face_offsets_[static_cast<size_t>(c) + 1];
    const size_t count = static_cast<size_t>(end - start);
    return {&cell2face_[static_cast<size_t>(start)], count};
}

std::pair<const int8_t*, size_t> MeshBase::cell_face_senses_span(index_t c) const {
    if (c < 0 || c >= static_cast<index_t>(cell_shape_.size())) {
        throw std::out_of_range("cell_face_senses_span: invalid cell index");
    }
    if (cell2face_sense_.size() != cell2face_.size()) {
        return {nullptr, 0};
    }
    auto [faces_ptr, count] = cell_faces_span(c);
    if (!faces_ptr || count == 0) return {nullptr, 0};

    const offset_t start = cell2face_offsets_[static_cast<size_t>(c)];
    return {&cell2face_sense_[static_cast<size_t>(start)], count};
}

	void MeshBase::add_vertex(index_t id, const std::array<real_t,3>& xyz) {
    // Initialize dimension if unknown
    if (spatial_dim_ == 0) spatial_dim_ = 3;
    // Append coordinates (assume ids are sequential for testing convenience)
    for (int i = 0; i < std::max(1, spatial_dim_); ++i) {
        X_ref_.push_back(xyz[i]);
    }
	    // IDs
	    vertex_gid_.push_back(id);
      if (!global2local_vertex_.empty()) {
          global2local_vertex_[id] = static_cast<index_t>(vertex_gid_.size() - 1);
      }

	    // Keep vertex labels in sync with vertices (default = INVALID_LABEL)
	    if (vertex_label_id_.size() < n_vertices()) {
	        vertex_label_id_.resize(n_vertices(), INVALID_LABEL);
	    }

    // Keep vertex-attached fields consistent for incremental building workflows.
    resize_fields(EntityKind::Vertex, n_vertices());
}

void MeshBase::add_cell(index_t id, CellFamily family, const std::vector<index_t>& vertices) {
    if (cell2vertex_offsets_.empty()) cell2vertex_offsets_.push_back(0);
    // Append connectivity
    for (auto v : vertices) {
        cell2vertex_.push_back(v);
    }
    cell2vertex_offsets_.push_back(static_cast<offset_t>(cell2vertex_.size()));
    // Shape
    CellShape shape;
    shape.family = family;
    shape.order = 1;
    shape.num_corners = static_cast<int>(vertices.size());
    cell_shape_.push_back(shape);
    cell_gid_.push_back(id);
    if (!global2local_cell_.empty()) {
        global2local_cell_[id] = static_cast<index_t>(cell_gid_.size() - 1);
    }

    // Keep region labels in sync with cells (default region = 0)
    if (cell_region_id_.size() < cell_shape_.size()) {
        cell_region_id_.resize(cell_shape_.size(), 0);
    }
    if (cell_refinement_level_.size() < cell_shape_.size()) {
        cell_refinement_level_.resize(cell_shape_.size(), 0);
    }

    // Keep cell-attached fields consistent for incremental building workflows.
    resize_fields(EntityKind::Volume, n_cells());
}

void MeshBase::add_boundary_face(index_t id, const std::vector<index_t>& vertices) {
    if (face_gid_.empty()) local_face_gid_count_ = 0;
    if (face2vertex_offsets_.empty()) face2vertex_offsets_.push_back(0);
    for (auto v : vertices) face2vertex_.push_back(v);
    face2vertex_offsets_.push_back(static_cast<offset_t>(face2vertex_.size()));
    // Shape inference (tri/quad/poly)
    CellShape fshape;
    if (vertices.size() == 3) fshape.family = CellFamily::Triangle;
    else if (vertices.size() == 4) fshape.family = CellFamily::Quad;
    else fshape.family = CellFamily::Polygon;
    fshape.num_corners = static_cast<int>(vertices.size());
    if (face_gid_.size() != n_faces()) {
        face_gid_.resize(n_faces(), INVALID_GID);
        global2local_face_.clear();
    }
    face_shape_.push_back(fshape);
    face_gid_supplied_.resize(face_gid_.size());
    face_gid_supplied_.push_back({id == INVALID_GID ? GeneratedFaceGid : LocalFaceGid, INVALID_GID});
    face_gid_.push_back(id);
    if (!global2local_face_.empty()) {
        global2local_face_[id] = static_cast<index_t>(face_gid_.size() - 1);
    }
    // Mark as boundary by setting second incident to INVALID_INDEX
    face2cell_.push_back({INVALID_INDEX, INVALID_INDEX});

    // Keep boundary labels in sync with faces (default = INVALID_LABEL)
    if (face_boundary_id_.size() < face_shape_.size()) {
        face_boundary_id_.resize(face_shape_.size(), INVALID_LABEL);
    }

    // Keep face-attached fields consistent for incremental building workflows.
    resize_fields(EntityKind::Face, n_faces());
}

// ==========================================
// Global to Local ID Mapping
// ==========================================

index_t MeshBase::global_to_local_cell(gid_t gid) const {
    ensure_global2local_cell();
    auto it = global2local_cell_.find(gid);
    if (it != global2local_cell_.end()) {
        return it->second;
    }
    return INVALID_INDEX;
}

index_t MeshBase::global_to_local_vertex(gid_t gid) const {
    ensure_global2local_vertex();
    auto it = global2local_vertex_.find(gid);
    if (it != global2local_vertex_.end()) {
        return it->second;
    }
    return INVALID_INDEX;
}

index_t MeshBase::global_to_local_face(gid_t gid) const {
    ensure_global2local_face();
    auto it = global2local_face_.find(gid);
    if (it != global2local_face_.end()) {
        return it->second;
    }
    return INVALID_INDEX;
}

index_t MeshBase::global_to_local_edge(gid_t gid) const {
    ensure_global2local_edge();
    auto it = global2local_edge_.find(gid);
    if (it != global2local_edge_.end()) {
        return it->second;
    }
    return INVALID_INDEX;
}

bool MeshBase::has_global_lookup_map(EntityKind kind) const noexcept {
    switch (kind) {
        case EntityKind::Vertex: return !global2local_vertex_.empty();
        case EntityKind::Volume: return !global2local_cell_.empty();
        case EntityKind::Face: return !global2local_face_.empty();
        case EntityKind::Edge: return !global2local_edge_.empty();
    }
    return false;
}

size_t MeshBase::global_lookup_map_size(EntityKind kind) const noexcept {
    switch (kind) {
        case EntityKind::Vertex: return global2local_vertex_.size();
        case EntityKind::Volume: return global2local_cell_.size();
        case EntityKind::Face: return global2local_face_.size();
        case EntityKind::Edge: return global2local_edge_.size();
    }
    return 0;
}

// ==========================================
// Adaptivity metadata
// ==========================================

size_t MeshBase::refinement_level(index_t cell) const {
    if (cell < 0 || cell >= static_cast<index_t>(cell_shape_.size())) {
        return 0;
    }
    if (cell_refinement_level_.size() != cell_shape_.size()) {
        return 0;
    }
    return cell_refinement_level_[static_cast<size_t>(cell)];
}

void MeshBase::set_refinement_level(index_t cell, size_t level) {
    if (cell < 0 || cell >= static_cast<index_t>(cell_shape_.size())) {
        throw std::out_of_range("set_refinement_level: invalid cell index");
    }
    if (cell_refinement_level_.size() != cell_shape_.size()) {
        cell_refinement_level_.resize(cell_shape_.size(), 0);
    }
    cell_refinement_level_[static_cast<size_t>(cell)] = level;
}

void MeshBase::set_cell_refinement_levels(std::vector<size_t> levels) {
    if (!levels.empty() && levels.size() != cell_shape_.size()) {
        throw std::invalid_argument("set_cell_refinement_levels: size mismatch");
    }
    if (levels.empty()) {
        cell_refinement_level_.assign(cell_shape_.size(), 0);
        return;
    }
    cell_refinement_level_ = std::move(levels);
}

// ==========================================
// Labels and Sets
// ==========================================

void MeshBase::set_region_label(index_t cell, label_t label) {
    if (cell < 0 || cell >= static_cast<index_t>(cell_shape_.size())) {
        throw std::out_of_range("set_region_label: invalid cell index");
    }
    if (cell_region_id_.size() != cell_shape_.size()) {
        cell_region_id_.resize(cell_shape_.size(), 0);
    }
    cell_region_id_[cell] = label;
    event_bus_.notify(MeshEvent::LabelsChanged);
}

label_t MeshBase::region_label(index_t cell) const {
    if (cell < 0 || cell >= static_cast<index_t>(cell_region_id_.size())) {
        return INVALID_LABEL;
    }
    return cell_region_id_[cell];
}

std::vector<index_t> MeshBase::cells_with_label(label_t label) const {
    std::vector<index_t> cells;
    for (index_t i = 0; i < static_cast<index_t>(cell_region_id_.size()); ++i) {
        if (cell_region_id_[i] == label) {
            cells.push_back(i);
        }
    }
    return cells;
}

void MeshBase::set_boundary_label(index_t face, label_t label) {
    if (face < 0 || face >= static_cast<index_t>(face_shape_.size())) {
        throw std::out_of_range("set_boundary_label: invalid face index");
    }
    if (face_boundary_id_.size() != face_shape_.size()) {
        face_boundary_id_.resize(face_shape_.size(), INVALID_LABEL);
    }
    face_boundary_id_[face] = label;
    event_bus_.notify(MeshEvent::LabelsChanged);
}

label_t MeshBase::boundary_label(index_t face) const {
    if (face < 0 || face >= static_cast<index_t>(face_boundary_id_.size())) {
        return INVALID_LABEL;
    }
    return face_boundary_id_[face];
}

	std::vector<index_t> MeshBase::faces_with_label(label_t label) const {
	    std::vector<index_t> faces;
	    for (index_t i = 0; i < static_cast<index_t>(face_boundary_id_.size()); ++i) {
	        if (face_boundary_id_[i] == label) {
	            faces.push_back(i);
	        }
	    }
	    return faces;
	}

	void MeshBase::set_edge_label(index_t edge, label_t label) {
	    if (edge < 0 || edge >= static_cast<index_t>(edge2vertex_.size())) {
	        throw std::out_of_range("set_edge_label: invalid edge index");
	    }
	    if (edge_label_id_.size() != edge2vertex_.size()) {
	        edge_label_id_.resize(edge2vertex_.size(), INVALID_LABEL);
	    }
	    edge_label_id_[edge] = label;
	    event_bus_.notify(MeshEvent::LabelsChanged);
	}

	label_t MeshBase::edge_label(index_t edge) const {
	    if (edge < 0 || edge >= static_cast<index_t>(edge_label_id_.size())) {
	        return INVALID_LABEL;
	    }
	    return edge_label_id_[edge];
	}

	std::vector<index_t> MeshBase::edges_with_label(label_t label) const {
	    std::vector<index_t> edges;
	    for (index_t i = 0; i < static_cast<index_t>(edge_label_id_.size()); ++i) {
	        if (edge_label_id_[i] == label) {
	            edges.push_back(i);
	        }
	    }
	    return edges;
	}

	void MeshBase::set_vertex_label(index_t vertex, label_t label) {
	    if (vertex < 0 || static_cast<size_t>(vertex) >= n_vertices()) {
	        throw std::out_of_range("set_vertex_label: invalid vertex index");
	    }
	    if (vertex_label_id_.size() != n_vertices()) {
	        vertex_label_id_.resize(n_vertices(), INVALID_LABEL);
	    }
	    vertex_label_id_[vertex] = label;
	    event_bus_.notify(MeshEvent::LabelsChanged);
	}

	label_t MeshBase::vertex_label(index_t vertex) const {
	    if (vertex < 0 || vertex >= static_cast<index_t>(vertex_label_id_.size())) {
	        return INVALID_LABEL;
	    }
	    return vertex_label_id_[vertex];
	}

	std::vector<index_t> MeshBase::vertices_with_label(label_t label) const {
	    std::vector<index_t> vertices;
	    for (index_t i = 0; i < static_cast<index_t>(vertex_label_id_.size()); ++i) {
	        if (vertex_label_id_[i] == label) {
	            vertices.push_back(i);
	        }
	    }
	    return vertices;
	}

	void MeshBase::add_to_set(EntityKind kind, const std::string& name, index_t id) {
	    int kind_idx = static_cast<int>(kind);
	    auto& vec = entity_sets_[kind_idx][name];
	    if (std::find(vec.begin(), vec.end(), id) == vec.end()) {
	        vec.push_back(id);
	    }
	    event_bus_.notify(MeshEvent::LabelsChanged);
	}

void MeshBase::remove_from_set(EntityKind kind, const std::string& name, index_t id) {
    int kind_idx = static_cast<int>(kind);
    auto it = entity_sets_[kind_idx].find(name);
    if (it == entity_sets_[kind_idx].end()) {
        return;
    }

    auto& vec = it->second;
    const auto before = vec.size();
    vec.erase(std::remove(vec.begin(), vec.end(), id), vec.end());
    if (vec.size() != before) {
        event_bus_.notify(MeshEvent::LabelsChanged);
    }
}

void MeshBase::remove_set(EntityKind kind, const std::string& name) {
    int kind_idx = static_cast<int>(kind);
    if (entity_sets_[kind_idx].erase(name) > 0) {
        event_bus_.notify(MeshEvent::LabelsChanged);
    }
}

std::vector<std::string> MeshBase::list_sets(EntityKind kind) const {
    int kind_idx = static_cast<int>(kind);
    std::vector<std::string> names;
    names.reserve(entity_sets_[kind_idx].size());
    for (const auto& kv : entity_sets_[kind_idx]) {
        names.push_back(kv.first);
    }
    std::sort(names.begin(), names.end());
    return names;
}

const std::vector<index_t>& MeshBase::get_set(EntityKind kind, const std::string& name) const {
    static const std::vector<index_t> empty;
    int kind_idx = static_cast<int>(kind);
    auto it = entity_sets_[kind_idx].find(name);
    if (it != entity_sets_[kind_idx].end()) {
        return it->second;
    }
    return empty;
}

bool MeshBase::has_set(EntityKind kind, const std::string& name) const {
    int kind_idx = static_cast<int>(kind);
    return entity_sets_[kind_idx].find(name) != entity_sets_[kind_idx].end();
}

void MeshBase::register_label(const std::string& name, label_t label) {
    if (label < 0) {
        throw std::invalid_argument("register_label: label must be non-negative");
    }

    // If this name was previously associated with a different label, clear that back-reference.
    auto existing = label_from_name_.find(name);
    if (existing != label_from_name_.end() && existing->second != label) {
        const label_t old_label = existing->second;
        if (old_label >= 0 && old_label < static_cast<label_t>(name_from_label_.size()) &&
            name_from_label_[old_label] == name) {
            name_from_label_[old_label].clear();
        }
    }

    // If this label already has a different registered name, remove its name->label mapping.
    if (label < static_cast<label_t>(name_from_label_.size())) {
        const auto& old_name = name_from_label_[label];
        if (!old_name.empty() && old_name != name) {
            label_from_name_.erase(old_name);
        }
    }

    // Clean up any additional names pointing to this label (legacy state).
    for (auto it = label_from_name_.begin(); it != label_from_name_.end(); ) {
        if (it->second == label && it->first != name) {
            it = label_from_name_.erase(it);
        } else {
            ++it;
        }
    }

    label_from_name_[name] = label;
    if (label >= static_cast<label_t>(name_from_label_.size())) {
        name_from_label_.resize(static_cast<size_t>(label) + 1);
    }
    name_from_label_[label] = name;
    event_bus_.notify(MeshEvent::LabelsChanged);
}

std::string MeshBase::label_name(label_t label) const {
    if (label >= 0 && label < static_cast<label_t>(name_from_label_.size())) {
        return name_from_label_[label];
    }
    return "";
}

label_t MeshBase::label_from_name(const std::string& name) const {
    auto it = label_from_name_.find(name);
    if (it != label_from_name_.end()) {
        return it->second;
    }
    return INVALID_LABEL;
}

std::unordered_map<label_t, std::string> MeshBase::list_label_names() const {
    std::unordered_map<label_t, std::string> out;
    out.reserve(name_from_label_.size());
    for (size_t i = 0; i < name_from_label_.size(); ++i) {
        const auto& name = name_from_label_[i];
        if (!name.empty()) {
            out[static_cast<label_t>(i)] = name;
        }
    }
    return out;
}

void MeshBase::clear_label_registry() {
    if (label_from_name_.empty() && name_from_label_.empty()) {
        return;
    }
    label_from_name_.clear();
    name_from_label_.clear();
    event_bus_.notify(MeshEvent::LabelsChanged);
}

// ==========================================
// Field Attachment System
// ==========================================

FieldHandle MeshBase::attach_field(EntityKind kind, const std::string& name,
                                  FieldScalarType type, size_t components,
                                  size_t custom_bytes_per_component) {
    int kind_idx = static_cast<int>(kind);

    // Check if field already exists
    if (attachments_[kind_idx].by_name.find(name) != attachments_[kind_idx].by_name.end()) {
        throw std::runtime_error("attach_field: field '" + name + "' already exists");
    }

    if (components == 0) {
        throw std::invalid_argument("attach_field: components must be positive");
    }

    // Determine bytes per component
    size_t bytes_per_comp = (type == FieldScalarType::Custom)
        ? custom_bytes_per_component
        : bytes_per(type);

    if (bytes_per_comp == 0) {
        throw std::invalid_argument("attach_field: invalid bytes per component");
    }

    // Get entity count
    size_t n_entities = entity_count(kind);

    // Allocate a stable ID for this field
    const uint32_t field_id = next_field_id_++;

    // Create field info
    FieldInfo info;
    info.id = field_id;
    info.type = type;
    info.components = components;
    info.bytes_per_component = bytes_per_comp;
    info.data.resize(n_entities * components * bytes_per_comp, 0);

    // Store field
    attachments_[kind_idx].by_name[name] = std::move(info);

    // Create handle
    FieldHandle handle;
    handle.id = field_id;
    handle.kind = kind;
    handle.name = name;

    // Register in index
    field_index_[handle.id] = {kind, name};

    // Notify
    event_bus_.notify(MeshEvent::FieldsChanged);

    return handle;
}

FieldHandle MeshBase::attach_field_with_descriptor(EntityKind kind, const std::string& name,
                                                  FieldScalarType type, const FieldDescriptor& descriptor) {
    if (descriptor.location != kind) {
        throw std::invalid_argument("attach_field_with_descriptor: descriptor location mismatch for field '" + name + "'");
    }
    FieldHandle handle = attach_field(kind, name, type, descriptor.components);
    field_descriptors_[handle.id] = descriptor;
    return handle;
}

bool MeshBase::has_field(EntityKind kind, const std::string& name) const {
    int kind_idx = static_cast<int>(kind);
    return attachments_[kind_idx].by_name.find(name) != attachments_[kind_idx].by_name.end();
}

FieldHandle MeshBase::field_handle(EntityKind kind, const std::string& name) const {
    FieldHandle handle;
    handle.kind = kind;
    handle.name = name;

    int kind_idx = static_cast<int>(kind);
    auto it = attachments_[kind_idx].by_name.find(name);
    if (it == attachments_[kind_idx].by_name.end()) {
        return handle;  // id remains 0
    }
    handle.id = it->second.id;
    return handle;
}

void MeshBase::remove_field(const FieldHandle& h) {
    auto it = field_index_.find(h.id);
    if (it == field_index_.end()) {
        return;  // Field doesn't exist
    }

    EntityKind kind = it->second.first;
    const std::string& name = it->second.second;
    int kind_idx = static_cast<int>(kind);

    // Remove from attachments
    attachments_[kind_idx].by_name.erase(name);

    // Remove from indices
    field_index_.erase(h.id);
    field_descriptors_.erase(h.id);

    // Notify
    event_bus_.notify(MeshEvent::FieldsChanged);
}

void* MeshBase::field_data(const FieldHandle& h) {
    auto it = field_index_.find(h.id);
    if (it == field_index_.end()) {
        return nullptr;
    }

    EntityKind kind = it->second.first;
    const std::string& name = it->second.second;
    int kind_idx = static_cast<int>(kind);

    auto field_it = attachments_[kind_idx].by_name.find(name);
    if (field_it == attachments_[kind_idx].by_name.end()) {
        return nullptr;
    }

    return field_it->second.data.data();
}

const void* MeshBase::field_data(const FieldHandle& h) const {
    return const_cast<MeshBase*>(this)->field_data(h);
}

size_t MeshBase::field_components(const FieldHandle& h) const {
    auto it = field_index_.find(h.id);
    if (it == field_index_.end()) {
        return 0;
    }

    EntityKind kind = it->second.first;
    const std::string& name = it->second.second;
    int kind_idx = static_cast<int>(kind);

    auto field_it = attachments_[kind_idx].by_name.find(name);
    if (field_it == attachments_[kind_idx].by_name.end()) {
        return 0;
    }

    return field_it->second.components;
}

FieldScalarType MeshBase::field_type(const FieldHandle& h) const {
    auto it = field_index_.find(h.id);
    if (it == field_index_.end()) {
        return FieldScalarType::Custom;
    }

    EntityKind kind = it->second.first;
    const std::string& name = it->second.second;
    int kind_idx = static_cast<int>(kind);

    auto field_it = attachments_[kind_idx].by_name.find(name);
    if (field_it == attachments_[kind_idx].by_name.end()) {
        return FieldScalarType::Custom;
    }

    return field_it->second.type;
}

size_t MeshBase::field_entity_count(const FieldHandle& h) const {
    auto it = field_index_.find(h.id);
    if (it == field_index_.end()) {
        return 0;
    }

    return entity_count(it->second.first);
}

size_t MeshBase::field_bytes_per_entity(const FieldHandle& h) const {
    auto it = field_index_.find(h.id);
    if (it == field_index_.end()) {
        return 0;
    }

    EntityKind kind = it->second.first;
    const std::string& name = it->second.second;
    int kind_idx = static_cast<int>(kind);

    auto field_it = attachments_[kind_idx].by_name.find(name);
    if (field_it == attachments_[kind_idx].by_name.end()) {
        return 0;
    }

    return field_it->second.components * field_it->second.bytes_per_component;
}

const FieldDescriptor* MeshBase::field_descriptor(const FieldHandle& h) const {
    auto it = field_descriptors_.find(h.id);
    if (it == field_descriptors_.end()) {
        return nullptr;
    }
    return &it->second;
}

void MeshBase::set_field_descriptor(const FieldHandle& h, const FieldDescriptor& descriptor) {
    auto it = field_index_.find(h.id);
    if (it == field_index_.end()) {
        throw std::invalid_argument("set_field_descriptor: invalid field handle");
    }

    const EntityKind kind = it->second.first;
    if (descriptor.location != kind) {
        throw std::invalid_argument("set_field_descriptor: descriptor location mismatch");
    }

    if (field_components(h) != descriptor.components) {
        throw std::invalid_argument("set_field_descriptor: descriptor components mismatch");
    }

    field_descriptors_[h.id] = descriptor;
    event_bus_.notify(MeshEvent::FieldsChanged);
}

void MeshBase::resize_fields(EntityKind kind, size_t new_count) {
    int kind_idx = static_cast<int>(kind);
    bool changed = false;

    for (auto& [name, info] : attachments_[kind_idx].by_name) {
        const size_t bytes_per_entity = info.components * info.bytes_per_component;
        const size_t new_size = new_count * bytes_per_entity;
        if (info.data.size() != new_size) {
            info.data.resize(new_size, 0);
            changed = true;
        }
    }

    if (changed) {
        event_bus_.notify(MeshEvent::FieldsChanged);
    }
}

std::vector<std::string> MeshBase::field_names(EntityKind kind) const {
    std::vector<std::string> names;
    int kind_idx = static_cast<int>(kind);

    for (const auto& [name, info] : attachments_[kind_idx].by_name) {
        names.push_back(name);
    }

    return names;
}

void* MeshBase::field_data_by_name(EntityKind kind, const std::string& name) {
    int kind_idx = static_cast<int>(kind);

    auto it = attachments_[kind_idx].by_name.find(name);
    if (it == attachments_[kind_idx].by_name.end()) {
        return nullptr;
    }

    return it->second.data.data();
}

const void* MeshBase::field_data_by_name(EntityKind kind, const std::string& name) const {
    return const_cast<MeshBase*>(this)->field_data_by_name(kind, name);
}

size_t MeshBase::field_components_by_name(EntityKind kind, const std::string& name) const {
    int kind_idx = static_cast<int>(kind);

    auto it = attachments_[kind_idx].by_name.find(name);
    if (it == attachments_[kind_idx].by_name.end()) {
        return 0;
    }

    return it->second.components;
}

FieldScalarType MeshBase::field_type_by_name(EntityKind kind, const std::string& name) const {
    int kind_idx = static_cast<int>(kind);

    auto it = attachments_[kind_idx].by_name.find(name);
    if (it == attachments_[kind_idx].by_name.end()) {
        return FieldScalarType::Custom;
    }

    return it->second.type;
}

size_t MeshBase::field_bytes_per_component_by_name(EntityKind kind, const std::string& name) const {
    int kind_idx = static_cast<int>(kind);

    auto it = attachments_[kind_idx].by_name.find(name);
    if (it == attachments_[kind_idx].by_name.end()) {
        return 0;
    }

    return it->second.bytes_per_component;
}

// ==========================================
// Geometry Operations (Delegated)
// ==========================================

std::array<real_t,3> MeshBase::cell_center(index_t c, Configuration cfg) const {
    return MeshGeometry::cell_center(*this, c, cfg);
}

std::array<real_t,3> MeshBase::cell_centroid(index_t c, Configuration cfg) const {
    return MeshGeometry::cell_centroid(*this, c, cfg);
}

std::array<real_t,3> MeshBase::face_center(index_t f, Configuration cfg) const {
    return MeshGeometry::face_center(*this, f, cfg);
}

std::array<real_t,3> MeshBase::face_normal(index_t f, Configuration cfg) const {
    return MeshGeometry::face_normal(*this, f, cfg);
}

real_t MeshBase::face_area(index_t f, Configuration cfg) const {
    return MeshGeometry::face_area(*this, f, cfg);
}

real_t MeshBase::cell_measure(index_t c, Configuration cfg) const {
    return MeshGeometry::cell_measure(*this, c, cfg);
}

BoundingBox MeshBase::bounding_box(Configuration cfg) const {
    return MeshGeometry::bounding_box(*this, cfg);
}

// ==========================================
// Quality Metrics (Delegated)
// ==========================================

real_t MeshBase::compute_quality(index_t cell, const std::string& metric) const {
    return MeshQuality::compute(*this, cell, metric);
}

std::pair<real_t,real_t> MeshBase::global_quality_range(const std::string& metric) const {
    return MeshQuality::global_range(*this, MeshQuality::metric_from_name(metric));
}

// ==========================================
// Adjacency Queries
// ==========================================

std::vector<index_t> MeshBase::cell_neighbors(index_t c) const {
    // Build cell2cell if not cached
    if (cell2cell_offsets_.empty()) {
        const_cast<MeshBase*>(this)->build_cell2cell();
    }

    std::vector<index_t> neighbors;
    if (c >= 0 && c < static_cast<index_t>(cell2cell_offsets_.size() - 1)) {
        offset_t start = cell2cell_offsets_[c];
        offset_t end = cell2cell_offsets_[c + 1];
        neighbors.reserve(end - start);
        for (offset_t i = start; i < end; ++i) {
            neighbors.push_back(cell2cell_[i]);
        }
    }

    return neighbors;
}

std::vector<index_t> MeshBase::vertex_cells(index_t n) const {
    // Build vertex2cell if not cached
    if (vertex2cell_offsets_.empty()) {
        const_cast<MeshBase*>(this)->build_vertex2cell();
    }

    std::vector<index_t> cells;
    if (n >= 0 && n < static_cast<index_t>(vertex2cell_offsets_.size() - 1)) {
        offset_t start = vertex2cell_offsets_[n];
        offset_t end = vertex2cell_offsets_[n + 1];
        cells.reserve(end - start);
        for (offset_t i = start; i < end; ++i) {
            cells.push_back(vertex2cell_[i]);
    }
    }

    return cells;
}

std::vector<index_t> MeshBase::face_neighbors(index_t f) const {
    std::vector<index_t> neighbors;
    if (f >= 0 && f < static_cast<index_t>(face2cell_.size())) {
        const auto& fc = face2cell_[f];
        if (fc[0] != INVALID_INDEX) neighbors.push_back(fc[0]);
        if (fc[1] != INVALID_INDEX) neighbors.push_back(fc[1]);
    }
    return neighbors;
}

std::vector<index_t> MeshBase::boundary_faces() const {
    std::vector<index_t> bfaces;
    for (index_t f = 0; f < static_cast<index_t>(face2cell_.size()); ++f) {
        if (face2cell_[f][1] == INVALID_INDEX) {
            bfaces.push_back(f);
        }
    }
    return bfaces;
}

std::vector<index_t> MeshBase::boundary_cells() const {
    std::unordered_set<index_t> bcells_set;
    for (index_t f = 0; f < static_cast<index_t>(face2cell_.size()); ++f) {
        if (face2cell_[f][1] == INVALID_INDEX && face2cell_[f][0] != INVALID_INDEX) {
            bcells_set.insert(face2cell_[f][0]);
        }
    }
    return std::vector<index_t>(bcells_set.begin(), bcells_set.end());
}

void MeshBase::build_vertex2cell() {
    MeshTopology::build_vertex2volume(*this, vertex2cell_offsets_, vertex2cell_);
}

void MeshBase::build_vertex2face() {
    MeshTopology::build_vertex2codim1(*this, vertex2face_offsets_, vertex2face_);
}

void MeshBase::build_cell2cell() {
    MeshTopology::build_cell2cell(*this, cell2cell_offsets_, cell2cell_);
}

// ==========================================
// Submesh Extraction
// ==========================================

MeshBase MeshBase::extract_submesh_by_region(label_t region_label) const {
    return extract_submesh_by_regions({region_label});
}

MeshBase MeshBase::extract_submesh_by_regions(const std::vector<label_t>& region_labels) const {
    // Create set of target labels for fast lookup
    std::unordered_set<label_t> target_labels(region_labels.begin(), region_labels.end());

    // Find cells with target labels
    std::vector<index_t> selected_cells;
    for (index_t c = 0; c < static_cast<index_t>(cell_region_id_.size()); ++c) {
        if (target_labels.count(cell_region_id_[c]) > 0) {
            selected_cells.push_back(c);
        }
    }

    // Extract unique vertices
    std::unordered_set<index_t> selected_vertices_set;
    for (index_t c : selected_cells) {
        auto [vertices_ptr, n_vertices] = cell_vertices_span(c);
        for (size_t i = 0; i < n_vertices; ++i) {
            selected_vertices_set.insert(vertices_ptr[i]);
        }
    }

    std::vector<index_t> selected_vertices(selected_vertices_set.begin(), selected_vertices_set.end());
    std::sort(selected_vertices.begin(), selected_vertices.end());

    // Build vertex renumbering map
    std::unordered_map<index_t, index_t> old2new_vertex;
    for (size_t i = 0; i < selected_vertices.size(); ++i) {
        old2new_vertex[selected_vertices[i]] = static_cast<index_t>(i);
    }

    // Build submesh coordinates
    std::vector<real_t> sub_X_ref;
    sub_X_ref.reserve(selected_vertices.size() * spatial_dim_);
    for (index_t n : selected_vertices) {
        for (int d = 0; d < spatial_dim_; ++d) {
            sub_X_ref.push_back(X_ref_[n * spatial_dim_ + d]);
        }
    }

    // Build submesh cells
    std::vector<offset_t> sub_cell2vertex_offsets;
    std::vector<index_t> sub_cell2vertex;
    std::vector<CellShape> sub_cell_shape;

    sub_cell2vertex_offsets.push_back(0);
    for (index_t c : selected_cells) {
        auto [vertices_ptr, n_vertices] = cell_vertices_span(c);
        for (size_t i = 0; i < n_vertices; ++i) {
            sub_cell2vertex.push_back(old2new_vertex[vertices_ptr[i]]);
        }
        sub_cell2vertex_offsets.push_back(static_cast<offset_t>(sub_cell2vertex.size()));
        sub_cell_shape.push_back(cell_shape_[c]);
    }

    // Create submesh
    MeshBase submesh;
    submesh.build_from_arrays(spatial_dim_, sub_X_ref, sub_cell2vertex_offsets,
                             sub_cell2vertex, sub_cell_shape);

    // Copy region labels
    for (size_t i = 0; i < selected_cells.size(); ++i) {
        submesh.set_region_label(static_cast<index_t>(i), cell_region_id_[selected_cells[i]]);
    }

    return submesh;
}

MeshBase MeshBase::extract_submesh_by_boundary(label_t boundary_label) const {
    // Find boundary faces with target label
    std::vector<index_t> boundary_faces_list = faces_with_label(boundary_label);

    // Collect unique cells adjacent to these faces
    std::unordered_set<index_t> selected_cells_set;
    for (index_t f : boundary_faces_list) {
        if (face2cell_[f][0] != INVALID_INDEX) {
            selected_cells_set.insert(face2cell_[f][0]);
        }
    }

    std::vector<index_t> selected_cells(selected_cells_set.begin(), selected_cells_set.end());

    // Extract as with regions (reuse logic)
    if (selected_cells.empty()) {
        return MeshBase();  // Return empty mesh
    }

    // Similar extraction logic as extract_submesh_by_regions
    // (code reuse - could factor out common extraction logic)
    std::unordered_set<index_t> selected_vertices_set;
    for (index_t c : selected_cells) {
        auto [vertices_ptr, n_vertices] = cell_vertices_span(c);
        for (size_t i = 0; i < n_vertices; ++i) {
            selected_vertices_set.insert(vertices_ptr[i]);
        }
    }

    std::vector<index_t> selected_vertices(selected_vertices_set.begin(), selected_vertices_set.end());
    std::sort(selected_vertices.begin(), selected_vertices.end());

    std::unordered_map<index_t, index_t> old2new_vertex;
    for (size_t i = 0; i < selected_vertices.size(); ++i) {
        old2new_vertex[selected_vertices[i]] = static_cast<index_t>(i);
    }

    std::vector<real_t> sub_X_ref;
    sub_X_ref.reserve(selected_vertices.size() * spatial_dim_);
    for (index_t n : selected_vertices) {
        for (int d = 0; d < spatial_dim_; ++d) {
            sub_X_ref.push_back(X_ref_[n * spatial_dim_ + d]);
        }
    }

    std::vector<offset_t> sub_cell2vertex_offsets;
    std::vector<index_t> sub_cell2vertex;
    std::vector<CellShape> sub_cell_shape;

    sub_cell2vertex_offsets.push_back(0);
    for (index_t c : selected_cells) {
        auto [vertices_ptr, n_vertices] = cell_vertices_span(c);
        for (size_t i = 0; i < n_vertices; ++i) {
            sub_cell2vertex.push_back(old2new_vertex[vertices_ptr[i]]);
        }
        sub_cell2vertex_offsets.push_back(static_cast<offset_t>(sub_cell2vertex.size()));
        sub_cell_shape.push_back(cell_shape_[c]);
    }

    MeshBase submesh;
    submesh.build_from_arrays(spatial_dim_, sub_X_ref, sub_cell2vertex_offsets,
                             sub_cell2vertex, sub_cell_shape);

    return submesh;
}

// ==========================================
// Search & Point Location
// ==========================================

PointLocateResult MeshBase::locate_point(const std::array<real_t,3>& x, Configuration cfg) const {
    return MeshSearch::locate_point(*this, x, cfg);
}

std::vector<PointLocateResult> MeshBase::locate_points(const std::vector<std::array<real_t,3>>& X,
                                                       Configuration cfg) const {
    return MeshSearch::locate_points(*this, X, cfg);
}

RayIntersectResult MeshBase::intersect_ray(const std::array<real_t,3>& origin,
                                          const std::array<real_t,3>& direction,
                                          Configuration cfg) const {
    return MeshSearch::intersect_ray(*this, origin, direction, cfg);
}

void MeshBase::build_search_structure(Configuration cfg) const {
    MeshSearch::SearchConfig config;
    build_search_structure(config, cfg);
}

void MeshBase::build_search_structure(const MeshSearch::SearchConfig& config, Configuration cfg) const {
    if (config.type == MeshSearch::AccelType::None) {
        clear_search_structure();
        return;
    }

    // Treat Deformed as Current (compatibility alias).
    if (cfg == Configuration::Deformed) {
        cfg = Configuration::Current;
    }
    if (cfg == Configuration::Current && !has_current_coords()) {
        cfg = Configuration::Reference;
    }

    if (!search_accel_) {
        search_accel_ = std::make_unique<SearchAccel>();
    } else {
        // Drop any previous structure/configuration.
        search_accel_->invalidate();
    }

    search_accel_->accel = AccelFactory::create(config.type);
    if (!search_accel_->accel) {
        // Defensive: factory returns nullptr only for AccelType::None (handled above).
        clear_search_structure();
        return;
    }

    search_accel_->accel->build(*this, cfg, config);
    search_accel_->built_cfg = cfg;

    const auto bbox = bounding_box(cfg);
    search_accel_->bounds = {bbox.min[0], bbox.min[1], bbox.min[2],
                             bbox.max[0], bbox.max[1], bbox.max[2]};
    search_accel_->stats = search_accel_->accel->get_stats();
}

void MeshBase::clear_search_structure() const {
    if (search_accel_) {
        search_accel_->invalidate();
    }
}

// ==========================================
// Validation & Diagnostics
// ==========================================

void MeshBase::validate_basic() const {
    MeshValidation::validate_basic(*this);
}

void MeshBase::validate_topology() const {
    MeshValidation::validate_topology(*this);
}

void MeshBase::validate_geometry() const {
    MeshValidation::validate_geometry(*this);
}

void MeshBase::report_statistics() const {
    std::cout << "Mesh Statistics:\n";
    std::cout << "  Dimension: " << spatial_dim_ << "\n";
    std::cout << "  Vertices: " << n_vertices() << "\n";
    std::cout << "  Cells: " << n_cells() << "\n";
    std::cout << "  Faces: " << n_faces() << "\n";
    std::cout << "  Edges: " << n_edges() << "\n";

    if (!cell_shape_.empty()) {
        std::unordered_map<CellFamily, size_t> shape_counts;
        for (const auto& shape : cell_shape_) {
            shape_counts[shape.family]++;
        }
        std::cout << "  Cell types:\n";
        for (const auto& [family, count] : shape_counts) {
            std::cout << "    " << static_cast<int>(family) << ": " << count << "\n";
        }
    }

    auto bbox = bounding_box();
    std::cout << "  Bounding box:\n";
    std::cout << "    Min: [" << bbox.min[0] << ", " << bbox.min[1] << ", " << bbox.min[2] << "]\n";
    std::cout << "    Max: [" << bbox.max[0] << ", " << bbox.max[1] << ", " << bbox.max[2] << "]\n";
}

void MeshBase::write_debug(const std::string& prefix, const std::string& format) const {
    // Delegate to MeshIO when available
    // For now, just print statistics
    std::cout << "Debug output for " << prefix << " (format: " << format << ")\n";
    report_statistics();
}

// ==========================================
// Memory Management
// ==========================================

void MeshBase::shrink_to_fit() {
    X_ref_.shrink_to_fit();
    X_cur_.shrink_to_fit();

    cell_shape_.shrink_to_fit();
    cell2vertex_offsets_.shrink_to_fit();
    cell2vertex_.shrink_to_fit();

    face_shape_.shrink_to_fit();
    face2vertex_offsets_.shrink_to_fit();
    face2vertex_.shrink_to_fit();
    face2cell_.shrink_to_fit();

    edge2vertex_.shrink_to_fit();

    vertex_gid_.shrink_to_fit();
    cell_gid_.shrink_to_fit();
    face_gid_.shrink_to_fit();
    edge_gid_.shrink_to_fit();

    vertex_owner_.shrink_to_fit();
    cell_owner_.shrink_to_fit();
    face_gid_supplied_.shrink_to_fit();
    edge_gid_supplied_.shrink_to_fit();

	    cell_region_id_.shrink_to_fit();
	    face_boundary_id_.shrink_to_fit();
	    edge_label_id_.shrink_to_fit();
	    vertex_label_id_.shrink_to_fit();

    vertex2cell_offsets_.shrink_to_fit();
    vertex2cell_.shrink_to_fit();
    vertex2face_offsets_.shrink_to_fit();
    vertex2face_.shrink_to_fit();
    cell2cell_offsets_.shrink_to_fit();
    cell2cell_.shrink_to_fit();
}

size_t MeshBase::memory_usage_bytes() const {
    size_t total = 0;

    auto unordered_map_bytes = [](const auto& map) -> size_t {
        using Map = std::decay_t<decltype(map)>;
        using NodeValue = typename Map::value_type;
        return map.bucket_count() * sizeof(void*) +
               map.size() * (sizeof(NodeValue) + sizeof(void*) * 2u);
    };

    // Coordinates
    total += X_ref_.capacity() * sizeof(real_t);
    total += X_cur_.capacity() * sizeof(real_t);

    // Cell topology
    total += cell_shape_.capacity() * sizeof(CellShape);
    total += cell2vertex_offsets_.capacity() * sizeof(offset_t);
    total += cell2vertex_.capacity() * sizeof(index_t);

    // Face topology
    total += face_shape_.capacity() * sizeof(CellShape);
    total += face2vertex_offsets_.capacity() * sizeof(offset_t);
    total += face2vertex_.capacity() * sizeof(index_t);
    total += face2cell_.capacity() * sizeof(std::array<index_t,2>);

    // Edge topology
    total += edge2vertex_.capacity() * sizeof(std::array<index_t,2>);

    // Global IDs
    total += vertex_gid_.capacity() * sizeof(gid_t);
    total += cell_gid_.capacity() * sizeof(gid_t);
    total += face_gid_.capacity() * sizeof(gid_t);
    total += edge_gid_.capacity() * sizeof(gid_t);
    total += unordered_map_bytes(global2local_vertex_);
    total += unordered_map_bytes(global2local_cell_);
    total += unordered_map_bytes(global2local_face_);
    total += unordered_map_bytes(global2local_edge_);

    // Ownership
    total += vertex_owner_.capacity() * sizeof(Ownership);
    total += cell_owner_.capacity() * sizeof(Ownership);
    total += face_gid_supplied_.capacity() * sizeof(FaceAssignment);
    total += edge_gid_supplied_.capacity() * sizeof(std::uint8_t);

	    // Labels
	    total += vertex_label_id_.capacity() * sizeof(label_t);
	    total += cell_region_id_.capacity() * sizeof(label_t);
	    total += face_boundary_id_.capacity() * sizeof(label_t);
	    total += edge_label_id_.capacity() * sizeof(label_t);

    // Adjacency caches
    total += vertex2cell_offsets_.capacity() * sizeof(offset_t);
    total += vertex2cell_.capacity() * sizeof(index_t);
    total += vertex2face_offsets_.capacity() * sizeof(offset_t);
    total += vertex2face_.capacity() * sizeof(index_t);
    total += cell2cell_offsets_.capacity() * sizeof(offset_t);
    total += cell2cell_.capacity() * sizeof(index_t);

    // Field attachments
    for (int i = 0; i < 4; ++i) {
        for (const auto& [name, info] : attachments_[i].by_name) {
            total += info.data.capacity();
        }
    }

    return total;
}

// ==========================================
// IO Registry
// ==========================================

std::unordered_map<std::string, MeshBase::LoadFn>& MeshBase::readers_() {
    static std::unordered_map<std::string, LoadFn> registry;
    return registry;
}

std::unordered_map<std::string, MeshBase::SaveFn>& MeshBase::writers_() {
    static std::unordered_map<std::string, SaveFn> registry;
    return registry;
}

namespace {
void ensure_meshbase_io_registered() {
    static std::once_flag once;
    std::call_once(once, []() {
#ifdef MESH_HAS_VTK
        VTKReader::register_with_mesh();
        VTKWriter::register_with_mesh();
#endif
        GmshReader::register_with_mesh_io();
        MFEMReader::register_with_mesh_io();
        moving_mesh_restart::register_with_mesh();
    });
}
} // namespace

void MeshBase::register_reader(const std::string& format, LoadFn fn) {
    readers_()[format] = fn;
}

void MeshBase::register_writer(const std::string& format, SaveFn fn) {
    writers_()[format] = fn;
}

MeshBase MeshBase::load(const MeshIOOptions& opts) {
    ensure_meshbase_io_registered();
    auto it = readers_().find(opts.format);
    if (it == readers_().end()) {
        throw std::runtime_error("MeshBase::load: no reader for format '" + opts.format + "'");
    }
    return it->second(opts);
}

void MeshBase::save(const MeshIOOptions& opts) const {
    ensure_meshbase_io_registered();
    auto it = writers_().find(opts.format);
    if (it == writers_().end()) {
        throw std::runtime_error("MeshBase::save: no writer for format '" + opts.format + "'");
    }
    it->second(*this, opts);
}

std::vector<std::string> MeshBase::registered_readers() {
    ensure_meshbase_io_registered();
    std::vector<std::string> formats;
    for (const auto& [format, fn] : readers_()) {
        formats.push_back(format);
    }
    std::sort(formats.begin(), formats.end());
    return formats;
}

std::vector<std::string> MeshBase::registered_writers() {
    ensure_meshbase_io_registered();
    std::vector<std::string> formats;
    for (const auto& [format, fn] : writers_()) {
        formats.push_back(format);
    }
    std::sort(formats.begin(), formats.end());
    return formats;
}

// ==========================================
// Helper Methods
// ==========================================

size_t MeshBase::entity_count(EntityKind k) const noexcept {
    switch (k) {
        case EntityKind::Vertex: return n_vertices();
        case EntityKind::Edge:   return n_edges();
        case EntityKind::Face:   return n_faces();
        case EntityKind::Volume: return n_cells();
    }
    return 0;
}

void MeshBase::invalidate_caches() {
    vertex2cell_offsets_.clear();
    vertex2cell_.clear();
    vertex2face_offsets_.clear();
    vertex2face_.clear();
    cell2cell_offsets_.clear();
    cell2cell_.clear();
}

// ---- GID setters and rebuilders ----

void MeshBase::set_vertex_gids(std::vector<gid_t> gids) {
    vertex_gid_ = std::move(gids);
    global2local_vertex_.clear();
    event_bus_.notify(MeshEvent::NumberingChanged);
}

void MeshBase::set_cell_gids(std::vector<gid_t> gids) {
    cell_gid_ = std::move(gids);
    global2local_cell_.clear();
    event_bus_.notify(MeshEvent::NumberingChanged);
}

void MeshBase::set_face_gids(std::vector<gid_t> gids) {
    // Keep prior publications long enough to withdraw assignments omitted from a shorter table.
    face_gid_supplied_.resize(std::max(gids.size(), face_gid_supplied_.size()));
    for (size_t f = 0; f < face_gid_supplied_.size(); ++f) {
        const bool supplied = f < gids.size() && gids[f] != INVALID_GID;
        auto& assignment = face_gid_supplied_[f];
        // Omitting a copy only clears this row. A new explicit write can identify
        // the previously agreed face even if its original supplier has moved.
        if (!supplied && assignment.source == InheritedFaceGid) assignment.published = INVALID_GID;
        assignment.source = supplied ? LocalFaceGid : GeneratedFaceGid;
    }
    update_generated_face_gids(std::move(gids));
}

void MeshBase::set_rebuilt_face_gids(std::vector<gid_t> gids, std::vector<std::uint8_t> supplied) {
    set_rebuilt_face_gids(std::move(gids), std::move(supplied), 0);
}

void MeshBase::set_rebuilt_face_gids(std::vector<gid_t> gids, std::vector<std::uint8_t> supplied, size_t local_count) {
    face_gid_supplied_.resize(supplied.size());
    for (size_t f = 0; f < supplied.size(); ++f) {
        face_gid_supplied_[f] = {static_cast<FaceGidSource>(supplied[f]), INVALID_GID};
    }
    update_generated_face_gids(std::move(gids), local_count);
}

void MeshBase::mark_face_gids_published() noexcept {
    for (size_t f = 0; f < face_gid_supplied_.size(); ++f) {
        auto& assignment = face_gid_supplied_[f];
        assignment.published = assignment.source == GeneratedFaceGid ? INVALID_GID : assigned_face_gid(f);
    }
}

void MeshBase::update_generated_face_gids(std::vector<gid_t> gids, size_t local_count) {
    face_gid_ = std::move(gids);
    local_face_gid_count_ = static_cast<std::uint32_t>(local_count);
    global2local_face_.clear();
    event_bus_.notify(MeshEvent::NumberingChanged);
}

void MeshBase::set_edge_gids(std::vector<gid_t> gids) {
    std::vector<std::uint8_t> supplied(gids.size());
    std::transform(gids.begin(), gids.end(), supplied.begin(), [](gid_t gid) { return gid != INVALID_GID; });
    set_rebuilt_edge_gids(std::move(gids), std::move(supplied));
}

void MeshBase::set_rebuilt_edge_gids(std::vector<gid_t> gids, std::vector<std::uint8_t> supplied) {
    edge_gid_supplied_ = std::move(supplied);
    edge_gid_ = std::move(gids);
    edge_gids_assigned_ = true;
    global2local_edge_.clear();
    event_bus_.notify(MeshEvent::NumberingChanged);
}

void MeshBase::rebuild_gid_maps() {
    global2local_vertex_.clear();
    global2local_cell_.clear();
    global2local_face_.clear();
    global2local_edge_.clear();
    ensure_global2local_vertex();
    ensure_global2local_cell();
    ensure_global2local_face();
    ensure_global2local_edge();
}

void MeshBase::ensure_global2local_vertex() const {
    if (!global2local_vertex_.empty() || vertex_gid_.empty()) {
        return;
    }
    global2local_vertex_.clear();
    global2local_vertex_.reserve(vertex_gid_.size());
    for (index_t i = 0; i < static_cast<index_t>(vertex_gid_.size()); ++i) {
        global2local_vertex_[vertex_gid_[i]] = i;
    }
}

void MeshBase::ensure_global2local_cell() const {
    if (!global2local_cell_.empty() || cell_gid_.empty()) {
        return;
    }
    global2local_cell_.clear();
    global2local_cell_.reserve(cell_gid_.size());
    for (index_t i = 0; i < static_cast<index_t>(cell_gid_.size()); ++i) {
        global2local_cell_[cell_gid_[i]] = i;
    }
}

void MeshBase::ensure_global2local_face() const {
    if (!global2local_face_.empty() || face_gid_.empty()) {
        return;
    }
    global2local_face_.clear();
    global2local_face_.reserve(face_gid_.size());
    for (index_t i = 0; i < static_cast<index_t>(face_gid_.size()); ++i) {
        if (face_gid_[i] != INVALID_GID) global2local_face_[face_gid_[i]] = i;
    }
}

void MeshBase::ensure_global2local_edge() const {
    if (!global2local_edge_.empty() || edge_gid_.empty()) {
        return;
    }
    global2local_edge_.clear();
    global2local_edge_.reserve(edge_gid_.size());
    for (index_t i = 0; i < static_cast<index_t>(edge_gid_.size()); ++i) {
        global2local_edge_[edge_gid_[i]] = i;
    }
}

} // namespace svmp
