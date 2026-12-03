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

#ifndef SVMP_MESH_BASE_H
#define SVMP_MESH_BASE_H

#include "MeshTypes.h"
#include "../Topology/CellShape.h"
#include "../Observer/MeshObserver.h"
#include "../Fields/MeshFieldDescriptor.h"
#include "../Search/SearchAccel.h"

#include <memory>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <utility>
#include <string>

namespace svmp {

/**
 * @brief Core mesh container class
 *
 * This class provides the fundamental mesh data structure with:
 * - Topology storage (volumes, faces, edges, vertices)
 * - Coordinate storage (reference and current configurations)
 * - Field attachment system
 * - Label and set management
 * - IO registry
 *
 * Specialized functionality is delegated to component classes:
 * - MeshGeometry: Geometric computations
 * - MeshQuality: Quality metrics
 * - MeshTopology: Adjacency and topology operations
 * - MeshSearch: Point location and search
 * - MeshFields: Field management
 * - MeshLabels: Label and set operations
 */
class MeshBase {
public:
  // ---- Lifecycle ----
  MeshBase();
  explicit MeshBase(int spatial_dim);
  ~MeshBase();

  // Copy and move constructors
  MeshBase(const MeshBase&) = delete;
  MeshBase& operator=(const MeshBase&) = delete;
  MeshBase(MeshBase&&) noexcept;
  MeshBase& operator=(MeshBase&& other) noexcept;

  // ---- Builders ----
  void clear();
  // Publish a prepared rebuild while retaining the mesh identity and its observers.
  void replace_with_rebuilt_mesh(MeshBase&& mesh);
  void reserve(index_t n_vertices, index_t n_cells, index_t n_faces = 0);

  void build_from_arrays(
      int spatial_dim,
      const std::vector<real_t>& X_ref,
      const std::vector<offset_t>& cell2vertex_offsets,
      const std::vector<index_t>& cell2vertex,
      const std::vector<CellShape>& cell_shape);
  void build_from_arrays(
      int spatial_dim,
      std::vector<real_t>&& X_ref,
      std::vector<offset_t>&& cell2vertex_offsets,
      std::vector<index_t>&& cell2vertex,
      std::vector<CellShape>&& cell_shape);

  void set_faces_from_arrays(
      const std::vector<CellShape>& face_shape,
      const std::vector<offset_t>& face2vertex_offsets,
      const std::vector<index_t>& face2vertex,
      const std::vector<std::array<index_t,2>>& face2cell);
  void set_faces_from_arrays(
      std::vector<CellShape>&& face_shape,
      std::vector<offset_t>&& face2vertex_offsets,
      std::vector<index_t>&& face2vertex,
      std::vector<std::array<index_t,2>>&& face2cell);
  void set_faces_from_arrays(
      std::vector<CellShape>&& face_shape,
      std::vector<offset_t>&& face2vertex_offsets,
      std::vector<index_t>&& face2vertex,
      std::vector<std::array<index_t,2>>&& face2cell,
      MeshCodim1StorageMode storage_mode);
  void set_cell_faces_from_arrays(
      const std::vector<offset_t>& cell2face_offsets,
      const std::vector<index_t>& cell2face,
      const std::vector<int8_t>& cell2face_sense);
  void set_cell_faces_from_arrays(
      const std::vector<offset_t>& cell2face_offsets,
      const std::vector<index_t>& cell2face,
      const std::vector<int8_t>& cell2face_sense,
      const std::vector<int8_t>& cell2face_perm);
  void set_edges_from_arrays(const std::vector<std::array<index_t,2>>& edge2vertex);
  void set_edges_from_arrays(std::vector<std::array<index_t,2>>&& edge2vertex);

  void finalize();
  void finalize(const MeshFinalizeOptions& options);

	  // ---- Basic queries ----
	  int dim() const noexcept { return spatial_dim_; }
	  const std::string& mesh_id() const noexcept { return mesh_id_; }
	  size_t n_vertices() const noexcept {
	    const size_t spatial_dim = spatial_dim_ > 0 ? static_cast<size_t>(spatial_dim_) : size_t{1};
	    return X_ref_.size() / spatial_dim;
	  }
	  size_t n_cells() const noexcept { return cell_shape_.size(); }
	  size_t n_faces() const noexcept { return face_shape_.size(); }
	  size_t n_edges() const noexcept { return edge2vertex_.size(); }
  // Number of boundary faces (faces with a single incident cell or explicitly marked)
  size_t n_boundary_faces() const { return boundary_faces().size(); }

  // ---- Coordinates ----
  const std::vector<real_t>& X_ref() const noexcept { return X_ref_; }
  const std::vector<real_t>& X_cur() const noexcept { return X_cur_; }
  bool has_current_coords() const noexcept { return !X_cur_.empty(); }
  /// @brief Mutable pointer to current coordinates (advanced use).
  ///
  /// This is intended for internal Mesh-library routines that need to update
  /// a subset of vertex coordinates in-place (e.g., MPI ghost synchronization)
  /// without copying the full coordinate array. Callers are responsible for
  /// calling mark_geometry_changed() after mutating this buffer.
  real_t* X_cur_data_mutable() noexcept { return X_cur_.empty() ? nullptr : X_cur_.data(); }
  /// Ensure X_cur storage exists by copying X_ref without emitting an event.
  /// Intended for compound internal mutations that emit one geometry event when
  /// the logical update is complete.
  void ensure_current_coords_buffer();
  void mark_geometry_changed();
  void mark_reference_geometry_changed();
  void mark_current_geometry_changed();
  void set_current_coords(const std::vector<real_t>& Xcur);
  void clear_current_coords();
  void rebase_reference_to_current(const ReferenceRebaseOptions& options = {});
  void rebase_reference_coordinates(
      std::vector<real_t> Xref,
      const ReferenceRebaseOptions& options = {});
  void rebase_reference_after_remesh(std::vector<real_t> Xref,
                                     ReferenceRebaseOptions options = {});
  void restore_restart_revision_metadata(ReferenceRebaseInfo rebase_info,
                                         MeshRevisionState revisions);
  Configuration active_configuration() const noexcept { return active_config_; }
  void use_reference_configuration();
  void use_current_configuration();
  [[nodiscard]] ReferenceRebaseInfo reference_rebase_info() const noexcept { return rebase_info_; }
  [[nodiscard]] ReferenceConfigurationMode reference_configuration_mode() const noexcept {
    return rebase_info_.mode;
  }
  [[nodiscard]] MeshRevisionState revision_state() const { return event_bus_.revision_state(); }
  [[nodiscard]] std::uint64_t geometry_revision() const { return event_bus_.geometry_revision(); }
  [[nodiscard]] std::uint64_t reference_geometry_revision() const { return event_bus_.reference_geometry_revision(); }
  [[nodiscard]] std::uint64_t current_geometry_revision() const { return event_bus_.current_geometry_revision(); }
  [[nodiscard]] std::uint64_t reference_rebase_epoch() const { return event_bus_.reference_rebase_epoch(); }
  [[nodiscard]] std::uint64_t topology_revision() const { return event_bus_.topology_revision(); }
  [[nodiscard]] std::uint64_t ownership_revision() const { return event_bus_.ownership_revision(); }
  [[nodiscard]] std::uint64_t numbering_revision() const { return event_bus_.numbering_revision(); }
  [[nodiscard]] std::uint64_t field_layout_revision() const { return event_bus_.field_layout_revision(); }
  [[nodiscard]] std::uint64_t label_revision() const { return event_bus_.label_revision(); }
  [[nodiscard]] std::uint64_t active_configuration_epoch() const { return event_bus_.active_configuration_epoch(); }

  // Convenience vertex coordinate accessors (for small testing workflows)
  std::array<real_t,3> get_vertex_coords(index_t v) const;
  void set_vertex_coords(index_t v, const std::array<real_t,3>& xyz);
  void set_vertex_deformed_coords(index_t v, const std::array<real_t,3>& xyz) { set_vertex_coords(v, xyz); }

  // ---- Geometry DOF access ----
  //
  // Current high-order geometry support stores geometric DOFs as vertex
  // coordinates.  For high-order cells, edge/face/interior control points are
  // the additional vertex ids carried by that cell's high-order connectivity.
  [[nodiscard]] GeometryOrderDescriptor geometry_order_descriptor() const;
  [[nodiscard]] int geometry_order(index_t c) const;
  [[nodiscard]] bool has_high_order_geometry() const;
  [[nodiscard]] size_t geometry_dof_count() const noexcept { return n_vertices(); }
  [[nodiscard]] std::vector<index_t> cell_geometry_dofs(index_t c) const;
  [[nodiscard]] std::vector<index_t> cell_edge_geometry_dofs(index_t c, int edge_id) const;
  [[nodiscard]] std::vector<index_t> cell_face_geometry_dofs(index_t c, int face_id) const;
  [[nodiscard]] std::vector<index_t> cell_interior_geometry_dofs(index_t c) const;
  [[nodiscard]] std::array<real_t,3> geometry_dof_coords(
      index_t dof, Configuration cfg = Configuration::Reference) const;
  void set_reference_geometry_dof_coords(index_t dof, const std::array<real_t,3>& xyz);
  void set_current_geometry_dof_coords(index_t dof, const std::array<real_t,3>& xyz);

  // ---- Topology access ----
  const std::vector<CellShape>& cell_shapes() const noexcept { return cell_shape_; }
  const CellShape& cell_shape(index_t c) const { return cell_shape_.at(static_cast<size_t>(c)); }
  std::pair<const index_t*, size_t> cell_vertices_span(index_t c) const;
  std::pair<const index_t*, size_t> cell_corner_vertices_span(index_t c) const;
  // Convenience: return cell vertices as a vector
  std::vector<index_t> cell_vertices(index_t c) const;
  std::vector<index_t> cell_corner_vertices(index_t c) const;
  // Legacy/compat: get full connectivity for a cell
  std::vector<index_t> get_cell_connectivity(index_t c) const { return cell_vertices(c); }
  const std::vector<offset_t>& cell2vertex_offsets() const noexcept { return cell2vertex_offsets_; }
  const std::vector<index_t>& cell2vertex() const noexcept { return cell2vertex_; }

  const std::vector<CellShape>& face_shapes() const noexcept { return face_shape_; }
  std::pair<const index_t*, size_t> face_vertices_span(index_t f) const;
  // Convenience: return face vertices as a vector
  std::vector<index_t> face_vertices(index_t f) const;
  // Faces incident to a cell.
  // - If cell->face adjacency is available, this is O(1) + O(n_faces(cell)).
  // - Otherwise, it falls back to a linear scan of face2cell_.
  std::vector<index_t> cell_faces(index_t c) const;
  std::pair<const index_t*, size_t> cell_faces_span(index_t c) const;
  std::pair<const int8_t*, size_t> cell_face_senses_span(index_t c) const;
  std::pair<const int8_t*, size_t> cell_face_permutations_span(index_t c) const;
  // Zero-copy access to face connectivity in CSR form
  const std::vector<offset_t>& face2vertex_offsets() const noexcept { return face2vertex_offsets_; }
  const std::vector<index_t>& face2vertex() const noexcept { return face2vertex_; }
  // Incident cell IDs for each face (size = n_faces)
  const std::vector<std::array<index_t,2>>& face2cell() const noexcept { return face2cell_; }
  // Boundary labels per face (size = n_faces, INVALID_LABEL = unlabeled)
  const std::vector<label_t>& face_boundary_ids() const noexcept { return face_boundary_id_; }
  [[nodiscard]] MeshCodim1StorageMode codim1_storage_mode() const noexcept { return codim1_storage_mode_; }

  // ---- Incremental builders (testing convenience; not optimized for large meshes) ----
  void add_vertex(index_t id, const std::array<real_t,3>& xyz);
  void add_cell(index_t id, CellFamily family, const std::vector<index_t>& vertices);
  void add_boundary_face(index_t id, const std::vector<index_t>& vertices);
  const std::array<index_t,2>& face_cells(index_t f) const { return face2cell_.at(static_cast<size_t>(f)); }

  const std::vector<std::array<index_t,2>>& edge2vertex() const noexcept { return edge2vertex_; }
  const std::array<index_t,2>& edge_vertices(index_t e) const { return edge2vertex_.at(static_cast<size_t>(e)); }

  // ---- IDs / ownership ----
  const std::vector<gid_t>& vertex_gids() const noexcept { return vertex_gid_; }
  const std::vector<gid_t>& cell_gids() const noexcept { return cell_gid_; }
  const std::vector<gid_t>& face_gids() const noexcept { return face_gid_; }
  // Local ordinals have no global meaning. A usable global ID can be supplied
  // by the caller or generated from the numbered vertices of the face.
  size_t local_face_gid_count() const noexcept {
    return face_gid_.empty() ? 0 : local_face_gid_count_;
  }
  gid_t assigned_face_gid(size_t f) const noexcept {
    return f >= local_face_gid_count_ && f < face_gid_.size() ? face_gid_[f] : INVALID_GID;
  }
  bool face_gid_is_supplied(size_t f) const noexcept {
    return face_gid_source(f) != GeneratedFaceGid;
  }
  // An inherited assignment follows changes made by the provider.
  enum FaceGidSource : std::uint8_t { GeneratedFaceGid = 0, LocalFaceGid = 1, InheritedFaceGid = 2 };
  FaceGidSource face_gid_source(size_t f) const noexcept {
    return f < face_gid_supplied_.size() ? face_gid_supplied_[f].source : GeneratedFaceGid;
  }
  // A provider can change its number while the endpoints are only partly visible.
  gid_t published_face_gid(size_t f) const noexcept {
    return f < face_gid_supplied_.size() ? face_gid_supplied_[f].published : INVALID_GID;
  }
  void mark_face_gids_published() noexcept;
  const std::vector<gid_t>& edge_gids() const noexcept { return edge_gid_; }

  void set_vertex_gids(std::vector<gid_t> gids);
  void set_cell_gids(std::vector<gid_t> gids);
  void set_face_gids(std::vector<gid_t> gids);
  // Rebuilds keep each supplied assignment separate from the generated rows.
  void set_rebuilt_face_gids(std::vector<gid_t> gids, std::vector<std::uint8_t> supplied);
  void set_rebuilt_face_gids(std::vector<gid_t> gids, std::vector<std::uint8_t> supplied, size_t local_count);
  void update_generated_face_gids(std::vector<gid_t> gids, size_t local_count = 0);
  void set_edge_gids(std::vector<gid_t> gids);
  void set_rebuilt_edge_gids(std::vector<gid_t> gids, std::vector<std::uint8_t> supplied);
  bool edge_gid_is_supplied(size_t e) const noexcept {
    return e < edge_gid_supplied_.size() && edge_gid_supplied_[e] != 0;
  }
  bool has_assigned_edge_gids() const noexcept { return edge_gids_assigned_; }

  index_t global_to_local_cell(gid_t gid) const;
  index_t global_to_local_vertex(gid_t gid) const;
  index_t global_to_local_face(gid_t gid) const;
  index_t global_to_local_edge(gid_t gid) const;
  [[nodiscard]] bool has_global_lookup_map(EntityKind kind) const noexcept;
  [[nodiscard]] size_t global_lookup_map_size(EntityKind kind) const noexcept;

  // ---- Adaptivity metadata ----
  /// @brief Per-cell h-refinement level (0 = original/coarsest).
  size_t refinement_level(index_t cell) const;
  void set_refinement_level(index_t cell, size_t level);
  const std::vector<size_t>& cell_refinement_levels() const noexcept { return cell_refinement_level_; }
  void set_cell_refinement_levels(std::vector<size_t> levels);

  // ---- Labels & sets ----
  void set_region_label(index_t cell, label_t label);
  label_t region_label(index_t cell) const;
  std::vector<index_t> cells_with_label(label_t label) const;
  const std::vector<label_t>& cell_region_ids() const noexcept { return cell_region_id_; }

  void set_boundary_label(index_t face, label_t label);
  label_t boundary_label(index_t face) const;
  std::vector<index_t> faces_with_label(label_t label) const;

  void set_edge_label(index_t edge, label_t label);
  label_t edge_label(index_t edge) const;
  std::vector<index_t> edges_with_label(label_t label) const;
  const std::vector<label_t>& edge_label_ids() const noexcept { return edge_label_id_; }

  void set_vertex_label(index_t vertex, label_t label);
  label_t vertex_label(index_t vertex) const;
  std::vector<index_t> vertices_with_label(label_t label) const;
  const std::vector<label_t>& vertex_label_ids() const noexcept { return vertex_label_id_; }

  void add_to_set(EntityKind kind, const std::string& name, index_t id);
  const std::vector<index_t>& get_set(EntityKind kind, const std::string& name) const;
  bool has_set(EntityKind kind, const std::string& name) const;
  void remove_from_set(EntityKind kind, const std::string& name, index_t id);
  void remove_set(EntityKind kind, const std::string& name);
  std::vector<std::string> list_sets(EntityKind kind) const;

  void register_label(const std::string& name, label_t label);
  std::string label_name(label_t label) const;
  label_t label_from_name(const std::string& name) const;
  std::unordered_map<label_t, std::string> list_label_names() const;
  void clear_label_registry();

  // ---- Field attachment ----
  FieldHandle attach_field(EntityKind kind, const std::string& name, FieldScalarType type,
                          size_t components, size_t custom_bytes_per_component = 0);
  FieldHandle attach_field_with_descriptor(EntityKind kind, const std::string& name,
                                          FieldScalarType type, const FieldDescriptor& descriptor);
  bool has_field(EntityKind kind, const std::string& name) const;
  FieldHandle field_handle(EntityKind kind, const std::string& name) const;
  void remove_field(const FieldHandle& h);
  void* field_data(const FieldHandle& h);
  const void* field_data(const FieldHandle& h) const;
  size_t field_components(const FieldHandle& h) const;
  FieldScalarType field_type(const FieldHandle& h) const;
  size_t field_entity_count(const FieldHandle& h) const;
  size_t field_bytes_per_entity(const FieldHandle& h) const;
  const FieldDescriptor* field_descriptor(const FieldHandle& h) const;
  void set_field_descriptor(const FieldHandle& h, const FieldDescriptor& descriptor);
  void resize_fields(EntityKind kind, size_t new_count);

  // Field enumeration
  std::vector<std::string> field_names(EntityKind kind) const;
  void* field_data_by_name(EntityKind kind, const std::string& name);
  const void* field_data_by_name(EntityKind kind, const std::string& name) const;
  size_t field_components_by_name(EntityKind kind, const std::string& name) const;
  FieldScalarType field_type_by_name(EntityKind kind, const std::string& name) const;
  size_t field_bytes_per_component_by_name(EntityKind kind, const std::string& name) const;

  template <typename T>
  T* field_data_as(const FieldHandle& h) { return reinterpret_cast<T*>(field_data(h)); }

  template <typename T>
  const T* field_data_as(const FieldHandle& h) const { return reinterpret_cast<const T*>(field_data(h)); }

  // ---- Geometry operations (delegated) ----
  std::array<real_t,3> cell_center(index_t c, Configuration cfg = Configuration::Reference) const;
  std::array<real_t,3> cell_centroid(index_t c, Configuration cfg = Configuration::Reference) const;
  std::array<real_t,3> face_center(index_t f, Configuration cfg = Configuration::Reference) const;
  std::array<real_t,3> face_normal(index_t f, Configuration cfg = Configuration::Reference) const;
  real_t face_area(index_t f, Configuration cfg = Configuration::Reference) const;
  real_t cell_measure(index_t c, Configuration cfg = Configuration::Reference) const;
  BoundingBox bounding_box(Configuration cfg = Configuration::Reference) const;

  // ---- Quality metrics (delegated) ----
  real_t compute_quality(index_t cell, const std::string& metric = "aspect_ratio") const;
  std::pair<real_t,real_t> global_quality_range(const std::string& metric = "aspect_ratio") const;

  // ---- Adjacency queries ----
  std::vector<index_t> cell_neighbors(index_t c) const;
  std::vector<index_t> vertex_cells(index_t v) const;
  std::vector<index_t> face_neighbors(index_t f) const;
  std::vector<index_t> boundary_faces() const;
  std::vector<index_t> boundary_cells() const;

  void build_vertex2cell();
  void build_vertex2face();
  void build_cell2cell();

  // ---- Submesh extraction ----
  MeshBase extract_submesh_by_region(label_t region_label) const;
  MeshBase extract_submesh_by_regions(const std::vector<label_t>& region_labels) const;
  MeshBase extract_submesh_by_boundary(label_t boundary_label) const;

  // ---- Search & point location ----
  PointLocateResult locate_point(const std::array<real_t,3>& x,
                                Configuration cfg = Configuration::Reference) const;
  std::vector<PointLocateResult> locate_points(const std::vector<std::array<real_t,3>>& X,
                                              Configuration cfg = Configuration::Reference) const;
  RayIntersectResult intersect_ray(const std::array<real_t,3>& origin,
                                  const std::array<real_t,3>& direction,
                                  Configuration cfg = Configuration::Reference) const;
  void build_search_structure(Configuration cfg = Configuration::Reference) const;
  void build_search_structure(const MeshSearch::SearchConfig& config,
                              Configuration cfg = Configuration::Reference) const;
  void clear_search_structure() const;
  bool has_search_structure() const { return search_accel_ && search_accel_->is_valid(); }
  const SearchAccel* search_accel() const noexcept { return search_accel_.get(); }

  // ---- Validation & diagnostics ----
  void validate_basic() const;
  void validate_topology() const;
  void validate_geometry() const;
  void report_statistics() const;
  void write_debug(const std::string& prefix, const std::string& format = "vtu") const;

  // ---- Memory management ----
  void shrink_to_fit();
  size_t memory_usage_bytes() const;

  // ---- Event system ----
  MeshEventBus& event_bus() { return event_bus_; }
  MeshEventBus& event_bus() const { return event_bus_; }

  // ---- IO registry ----
  using LoadFn = std::function<MeshBase(const MeshIOOptions&)>;
  using SaveFn = std::function<void(const MeshBase&, const MeshIOOptions&)>;

  static void register_reader(const std::string& format, LoadFn fn);
  static void register_writer(const std::string& format, SaveFn fn);
  static MeshBase load(const MeshIOOptions& opts);
  void save(const MeshIOOptions& opts) const;
  static std::vector<std::string> registered_readers();
  static std::vector<std::string> registered_writers();

private:
  friend class DistributedMesh;
  std::shared_ptr<MeshBase> copy_for_halo_validation() const;

  // Core data
  int spatial_dim_ = 0;
  std::string mesh_id_;
  Configuration active_config_ = Configuration::Reference;
  ReferenceRebaseInfo rebase_info_{};

  // Coordinates
  std::vector<real_t> X_ref_;
  std::vector<real_t> X_cur_;

  // Cell topology
  std::vector<CellShape> cell_shape_;
  std::vector<offset_t> cell2vertex_offsets_;
  std::vector<index_t> cell2vertex_;

  // Face topology
  std::vector<CellShape> face_shape_;
  std::vector<offset_t> face2vertex_offsets_;
  std::vector<index_t> face2vertex_;
  std::vector<std::array<index_t,2>> face2cell_;
  MeshCodim1StorageMode codim1_storage_mode_{MeshCodim1StorageMode::None};
  bool edge_gids_assigned_ = false;
  std::uint32_t local_face_gid_count_{0};
  // Optional cell->face adjacency (parallel arrays).
  std::vector<offset_t> cell2face_offsets_;
  std::vector<index_t> cell2face_;
  std::vector<int8_t> cell2face_sense_;
  std::vector<int8_t> cell2face_perm_;

  // Edge topology
  std::vector<std::array<index_t,2>> edge2vertex_;

  // Global IDs
  std::vector<gid_t> vertex_gid_;
  std::vector<gid_t> cell_gid_;
  std::vector<gid_t> face_gid_;
  std::vector<gid_t> edge_gid_;

  // Ownership
  std::vector<Ownership> vertex_owner_;
  std::vector<Ownership> cell_owner_;
  struct FaceAssignment {
    FaceGidSource source = GeneratedFaceGid;
    gid_t published = INVALID_GID;
  };
  std::vector<FaceAssignment> face_gid_supplied_;  // An empty array means all rows are generated.
  std::vector<std::uint8_t> edge_gid_supplied_;

  // Labels
  std::vector<label_t> vertex_label_id_;
  std::vector<label_t> cell_region_id_;
  std::vector<label_t> face_boundary_id_;
  std::vector<label_t> edge_label_id_;
  std::vector<size_t> cell_refinement_level_;
  std::unordered_map<std::string, std::vector<index_t>> entity_sets_[4];
  std::unordered_map<std::string, label_t> label_from_name_;
  std::vector<std::string> name_from_label_;

  // Field attachments
  struct FieldInfo {
    uint32_t id = 0;
    FieldScalarType type;
    size_t components;
    size_t bytes_per_component;
    std::vector<uint8_t> data;
  };
  struct AttachTable { std::unordered_map<std::string, FieldInfo> by_name; };
  AttachTable attachments_[4];
  uint32_t next_field_id_ = 1;
  std::unordered_map<uint32_t, std::pair<EntityKind, std::string>> field_index_;
  std::unordered_map<uint32_t, FieldDescriptor> field_descriptors_;

  // Adjacency caches (mutable for lazy building)
  mutable std::vector<offset_t> vertex2cell_offsets_;
  mutable std::vector<index_t> vertex2cell_;
  mutable std::vector<offset_t> vertex2face_offsets_;
  mutable std::vector<index_t> vertex2face_;
  mutable std::vector<offset_t> cell2cell_offsets_;
  mutable std::vector<index_t> cell2cell_;

  // Global to local maps
  mutable std::unordered_map<gid_t, index_t> global2local_cell_;
  mutable std::unordered_map<gid_t, index_t> global2local_vertex_;
  mutable std::unordered_map<gid_t, index_t> global2local_face_;
  mutable std::unordered_map<gid_t, index_t> global2local_edge_;

  // Search acceleration
  mutable std::unique_ptr<SearchAccel> search_accel_;

  // Event bus
  mutable MeshEventBus event_bus_;

  // Helper methods
  size_t entity_count(EntityKind k) const noexcept;
  void invalidate_caches();
  void rebuild_gid_maps();
  void ensure_global2local_cell() const;
  void ensure_global2local_vertex() const;
  void ensure_global2local_face() const;
  void ensure_global2local_edge() const;

  // IO registry storage
  static std::unordered_map<std::string, LoadFn>& readers_();
  static std::unordered_map<std::string, SaveFn>& writers_();
};

} // namespace svmp

#endif // SVMP_MESH_BASE_H
