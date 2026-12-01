#pragma once

/**
 * @file
 * @ingroup fe_level_set
 * @brief Generated interface domain lifecycle for level-set fields.
 */

#include "Core/Types.h"
#include "Interfaces/LevelSetInterfaceDomain.h"
#include "Systems/FESystem.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace svmp::FE::interfaces { class PlanarMaterialCut; }

namespace svmp::FE::level_set {

enum class GeneratedInterfaceGeometryMode {
    LinearCorner,
    HighOrderImplicit,
};

enum class ImplicitCutQuadratureBackend {
    LinearCorner,
    SayeHyperrectangle,
    HighOrderSubcell,
    MomentFit,
    Auto,
};

enum class ImplicitCutFallbackPolicy {
    Fail,
    LinearCorner,
};

enum class GeometryTangentPolicy {
    RefreshedFrozenQuadrature,
    DifferentiatedQuadrature,
};

struct GeometryQuadratureSensitivitySupport {
    GeometryTangentPolicy policy{
        GeometryTangentPolicy::RefreshedFrozenQuadrature};
    bool point_location_sensitivity_available{false};
    bool quadrature_weight_sensitivity_available{false};
    bool measure_sensitivity_available{false};
    bool normal_sensitivity_available{false};
    bool topology_transition_sensitivity_available{false};
    std::string diagnostic{};

    [[nodiscard]] bool complete() const noexcept
    {
        return point_location_sensitivity_available &&
               quadrature_weight_sensitivity_available &&
               measure_sensitivity_available &&
               normal_sensitivity_available &&
               topology_transition_sensitivity_available;
    }
};

[[nodiscard]] const char* generatedInterfaceGeometryModeName(
    GeneratedInterfaceGeometryMode mode) noexcept;

[[nodiscard]] const char* implicitCutQuadratureBackendName(
    ImplicitCutQuadratureBackend backend) noexcept;

[[nodiscard]] const char* implicitCutFallbackPolicyName(
    ImplicitCutFallbackPolicy policy) noexcept;

[[nodiscard]] const char* geometryTangentPolicyName(
    GeometryTangentPolicy policy) noexcept;

[[nodiscard]] GeometryQuadratureSensitivitySupport
geometryQuadratureSensitivitySupport(GeometryTangentPolicy policy);

[[nodiscard]] std::string levelSetImplicitCutBackendCellDiagnostic(
    ImplicitCutQuadratureBackend backend,
    GlobalIndex cell_id,
    ElementType type,
    const std::string& diagnostic);

struct LevelSetGeneratedInterfaceOptions {
    std::string level_set_field_name{"level_set"};
    std::string domain_id{"interface"};
    int requested_interface_marker{-1};
    Real isovalue{0.0};
    Real tolerance{1.0e-12};
    interfaces::LevelSetCoefficientClassificationPolicy
        coefficient_classification_policy{
            interfaces::LevelSetCoefficientClassificationPolicy::LegacyAbsoluteBand};
    int quadrature_order{interfaces::defaultLevelSetCutVolumeQuadratureOrder(
        /*geometry_order=*/1,
        /*field_order=*/1,
        /*form_order=*/1)};
    int interface_quadrature_order{-1};
    int volume_quadrature_order{interfaces::defaultLevelSetCutVolumeQuadratureOrder(
        /*geometry_order=*/1,
        /*field_order=*/1,
        /*form_order=*/2)};
    GeneratedInterfaceGeometryMode geometry_mode{
        GeneratedInterfaceGeometryMode::LinearCorner};
    ImplicitCutQuadratureBackend implicit_cut_quadrature_backend{
        ImplicitCutQuadratureBackend::LinearCorner};
    ImplicitCutFallbackPolicy implicit_cut_fallback_policy{
        ImplicitCutFallbackPolicy::Fail};
    Real implicit_cut_root_tolerance{1.0e-10};
    Real implicit_cut_root_coordinate_tolerance{1.0e-12};
    int implicit_cut_root_max_iterations{48};
    int implicit_cut_max_subdivision_depth{16};
    bool keep_degenerate_fragments{false};
    geometry::CutIntegrationSide aligned_zero_interface_parent_side{
        geometry::CutIntegrationSide::Interface};
    bool allow_corner_linearized_geometry{false};
    bool require_production_qualified_implicit_cut_backend{false};
    int affected_cell_neighborhood_layers{0};
    GeometryTangentPolicy geometry_tangent_policy{
        GeometryTangentPolicy::RefreshedFrozenQuadrature};
};

struct LevelSetGeneratedInterfaceResult {
    bool success{false};
    int interface_marker{-1};
    std::uint64_t value_revision{0};
    // The generated domain and the unqualified summary/counters below retain
    // every rank-local cell, including ghosts, because halo rules are needed
    // by distributed assembly and cache refresh.  Physical/global reductions
    // must use owned_summary and the owned_* counters instead.
    interfaces::LevelSetInterfaceDomain domain{};
    interfaces::CutInterfaceDomainSummary summary{};
    interfaces::CutInterfaceDomainSummary owned_summary{};
    std::string diagnostic{};
    std::size_t cell_count{0};
    std::size_t owned_cell_count{0};
    std::size_t corner_linearized_cell_count{0};
    std::size_t owned_corner_linearized_cell_count{0};
    std::size_t max_cell_node_count{0};
    std::size_t max_corner_node_count{0};
    ImplicitCutQuadratureBackend implicit_cut_quadrature_backend{
        ImplicitCutQuadratureBackend::LinearCorner};
    int achieved_interface_quadrature_order{0};
    int achieved_volume_quadrature_order{0};
    std::size_t implicit_cut_fallback_cell_count{0};
    std::size_t owned_implicit_cut_fallback_cell_count{0};
    std::array<std::size_t, 5> selected_implicit_cut_quadrature_backend_counts{};
    std::array<std::size_t, 5>
        owned_selected_implicit_cut_quadrature_backend_counts{};
    std::size_t backend_volume_quadrature_point_count{0};
    std::size_t backend_interface_quadrature_point_count{0};
    std::size_t owned_backend_volume_quadrature_point_count{0};
    std::size_t owned_backend_interface_quadrature_point_count{0};
    double backend_elapsed_seconds{0.0};
    std::size_t cell_cache_hits{0};
    std::size_t cell_cache_misses{0};
    std::size_t cell_cache_unchanged_dof_hits{0};
    std::size_t cell_refresh_candidate_count{0};
    int affected_cell_neighborhood_layers{0};
    std::size_t directly_affected_cell_count{0};
    std::size_t affected_cell_neighborhood_count{0};
    std::size_t domain_cache_hits{0};
    std::size_t linear_full_cell_fast_path_count{0};
    std::size_t owned_linear_full_cell_fast_path_count{0};
    // Cells computed on geometry threads and recomputed serially for the
    // SVMP_GEOMETRY_THREADS_SELF_CHECK comparison (all identical, otherwise
    // the build throws).
    std::size_t thread_self_checked_cell_count{0};
    GeometryTangentPolicy geometry_tangent_policy{
        GeometryTangentPolicy::RefreshedFrozenQuadrature};
};

/** Approximate heap bytes retained by the lifecycle caches. */
struct LevelSetGeneratedInterfaceLifecycleStorage {
    std::size_t cell_cache_bytes{0};
    std::size_t cell_cache_region_points{0};
    std::size_t domain_cache_bytes{0};
    std::size_t domain_cache_region_points{0};
    std::size_t adjacency_bytes{0};
    std::size_t transaction_backup_bytes{0};
};

class LevelSetGeneratedInterfaceLifecycle {
public:
    struct Cache;

    explicit LevelSetGeneratedInterfaceLifecycle(int marker_base = 1000000,
                                                 int marker_range = 1000000);
    ~LevelSetGeneratedInterfaceLifecycle();

    LevelSetGeneratedInterfaceLifecycle(
        LevelSetGeneratedInterfaceLifecycle&&) noexcept;
    LevelSetGeneratedInterfaceLifecycle& operator=(
        LevelSetGeneratedInterfaceLifecycle&&) noexcept;

    LevelSetGeneratedInterfaceLifecycle(
        const LevelSetGeneratedInterfaceLifecycle&) = delete;
    LevelSetGeneratedInterfaceLifecycle& operator=(
        const LevelSetGeneratedInterfaceLifecycle&) = delete;

    [[nodiscard]] LevelSetGeneratedInterfaceResult build(
        const systems::FESystem& system,
        const LevelSetGeneratedInterfaceOptions& options,
        std::span<const Real> solution);

    [[nodiscard]] std::uint64_t valueRevision() const noexcept { return value_revision_; }
    [[nodiscard]] LevelSetGeneratedInterfaceLifecycleStorage storage() const;
    [[nodiscard]] std::shared_ptr<const interfaces::PlanarMaterialCut>
    materialSource(const std::string& domain_id) const;
    void restoreValueRevision(std::uint64_t value_revision) noexcept;

    void beginTransaction();
    void commitTransaction();
    void rollbackTransaction();
    [[nodiscard]] bool transactionActive() const noexcept {
        return transaction_active_;
    }

private:
    friend class LevelSetGeometryService;
    std::shared_ptr<const interfaces::PlanarMaterialCut>& materialSourceSlot(const std::string& domain_id);
    interfaces::GeneratedInterfaceMarkerRegistry marker_registry_;
    std::uint64_t value_revision_{0};
    std::unique_ptr<Cache> cache_;
    bool transaction_active_{false};
    std::optional<interfaces::GeneratedInterfaceMarkerRegistry>
        transaction_marker_registry_backup_{};
    std::uint64_t transaction_value_revision_backup_{0};
    std::unique_ptr<Cache> transaction_cache_backup_{};
};

} // namespace svmp::FE::level_set
