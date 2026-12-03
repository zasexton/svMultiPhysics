#include "LevelSet/LevelSetInterfaceLifecycle.h"
#include "Interfaces/PlanarMaterialCut.h"
#include "Core/DeterministicParallel.h"
#include "Assembly/CutGeometryMemoryReport.h"

#include "Basis/NodeOrderingConventions.h"
#include "Dofs/EntityDofMap.h"
#include "Geometry/CutQuadratureMapping.h"
#include "Geometry/GeometryMapping.h"
#include "Quadrature/QuadratureFactory.h"
#include "Interfaces/LevelSetInterfaceBuilder.h"
#include "LevelSet/LevelSetCellEvaluator.h"
#include "LevelSet/LevelSetImplicitCutQuadratureBackend.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <cstddef>
#include <exception>
#include <span>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace svmp::FE::level_set {

const char* generatedInterfaceGeometryModeName(
    GeneratedInterfaceGeometryMode mode) noexcept
{
    switch (mode) {
    case GeneratedInterfaceGeometryMode::LinearCorner:
        return "LinearCorner";
    case GeneratedInterfaceGeometryMode::HighOrderImplicit:
        return "HighOrderImplicit";
    }
    return "Unknown";
}

const char* implicitCutQuadratureBackendName(
    ImplicitCutQuadratureBackend backend) noexcept
{
    switch (backend) {
    case ImplicitCutQuadratureBackend::LinearCorner:
        return "LinearCorner";
    case ImplicitCutQuadratureBackend::SayeHyperrectangle:
        return "SayeHyperrectangle";
    case ImplicitCutQuadratureBackend::HighOrderSubcell:
        return "HighOrderSubcell";
    case ImplicitCutQuadratureBackend::MomentFit:
        return "MomentFit";
    case ImplicitCutQuadratureBackend::Auto:
        return "Auto";
    }
    return "Unknown";
}

const char* implicitCutFallbackPolicyName(
    ImplicitCutFallbackPolicy policy) noexcept
{
    switch (policy) {
    case ImplicitCutFallbackPolicy::Fail:
        return "Fail";
    case ImplicitCutFallbackPolicy::LinearCorner:
        return "LinearCorner";
    }
    return "Unknown";
}

const char* geometryTangentPolicyName(GeometryTangentPolicy policy) noexcept
{
    switch (policy) {
    case GeometryTangentPolicy::RefreshedFrozenQuadrature:
        return "RefreshedFrozenQuadrature";
    case GeometryTangentPolicy::DifferentiatedQuadrature:
        return "DifferentiatedQuadrature";
    }
    return "Unknown";
}

GeometryQuadratureSensitivitySupport geometryQuadratureSensitivitySupport(
    GeometryTangentPolicy policy)
{
    GeometryQuadratureSensitivitySupport support;
    support.policy = policy;
    if (policy == GeometryTangentPolicy::RefreshedFrozenQuadrature) {
        support.point_location_sensitivity_available = true;
        support.measure_sensitivity_available = true;
        support.normal_sensitivity_available = true;
        support.diagnostic =
            "RefreshedFrozenQuadrature refreshes generated quadrature before assembly and supports first-order Hadamard cut-volume/interface point-location, interface-measure, and normal shape terms where explicitly installed, but treats quadrature weights beyond the measure term, curvature, and topology transitions as fixed during tangent assembly";
        return support;
    }
    support.point_location_sensitivity_available = true;
    support.quadrature_weight_sensitivity_available = true;
    support.measure_sensitivity_available = true;
    support.normal_sensitivity_available = true;
    support.diagnostic =
        "DifferentiatedQuadrature is implemented for LinearCorner generated cut geometry using exact first-order cut-volume, interface point-location, interface-measure, normal, and quadrature-weight shape terms away from topology transitions; high-order implicit regenerated-rule, curvature, and topology-transition sensitivities remain unavailable";
    return support;
}

namespace {

struct GeneratedInterfaceCellDiagnostics {
    std::size_t node_count{0};
    std::size_t corner_count{0};
    bool corner_linearized{false};
    ImplicitCutQuadratureBackend selected_backend{
        ImplicitCutQuadratureBackend::LinearCorner};
    int achieved_interface_quadrature_order{0};
    int achieved_volume_quadrature_order{0};
    bool fallback_used{false};
    std::size_t volume_quadrature_point_count{0};
    std::size_t interface_quadrature_point_count{0};
    double backend_elapsed_seconds{0.0};
    bool linear_full_cell_fast_path{false};
    std::string backend_diagnostic{};
    std::size_t interface_fragment_count{0};
    std::string same_sign_high_order_component_diagnostic{};
};

[[nodiscard]] std::size_t implicitCutQuadratureBackendIndex(
    ImplicitCutQuadratureBackend backend) noexcept
{
    switch (backend) {
    case ImplicitCutQuadratureBackend::LinearCorner:
        return 0u;
    case ImplicitCutQuadratureBackend::SayeHyperrectangle:
        return 1u;
    case ImplicitCutQuadratureBackend::HighOrderSubcell:
        return 2u;
    case ImplicitCutQuadratureBackend::MomentFit:
        return 3u;
    case ImplicitCutQuadratureBackend::Auto:
        return 4u;
    }
    return 0u;
}

[[nodiscard]] std::string validateRuleProvenance(
    const geometry::CutQuadratureRule& rule)
{
    const auto& provenance = rule.provenance;
    if (provenance.embedded_geometry_id.empty()) {
        return "missing embedded geometry id";
    }
    if (provenance.cut_topology_id.empty()) {
        return "missing cut topology id";
    }
    if (provenance.parent_entity < static_cast<MeshIndex>(0)) {
        return "missing parent entity";
    }
    if (provenance.marker < 0) {
        return "missing interface marker";
    }
    if (provenance.cut_topology_revision == 0u) {
        return "missing cut topology revision";
    }
    if (provenance.implicit_geometry_mode.empty()) {
        return "missing implicit geometry mode";
    }
    if (provenance.implicit_quadrature_backend.empty()) {
        return "missing implicit quadrature backend";
    }
    if (provenance.selected_implicit_quadrature_backend.empty()) {
        return "missing selected implicit quadrature backend";
    }
    if (provenance.implicit_fallback_policy.empty()) {
        return "missing implicit fallback policy";
    }
    if (provenance.implicit_fallback_status.empty() ||
        provenance.implicit_fallback_status == "Unknown") {
        return "missing resolved implicit fallback status";
    }
    if (provenance.geometry_tangent_policy.empty()) {
        return "missing geometry tangent policy";
    }
    if (provenance.implicit_cut_root_tolerance <= Real{0.0}) {
        return "missing implicit cut root tolerance";
    }
    if (provenance.implicit_cut_root_coordinate_tolerance <= Real{0.0}) {
        return "missing implicit cut root coordinate tolerance";
    }
    if (provenance.implicit_cut_root_max_iterations <= 0) {
        return "missing implicit cut root max iterations";
    }
    if (provenance.requested_quadrature_order < 0) {
        return "missing requested quadrature order";
    }
    if (provenance.achieved_quadrature_order < 0) {
        return "missing achieved quadrature order";
    }
    if (provenance.achieved_quadrature_order >
        provenance.requested_quadrature_order) {
        return "achieved quadrature order exceeds requested order";
    }
    return {};
}

void validateGeneratedInterfaceRuleProvenance(
    const interfaces::LevelSetInterfaceDomain& domain)
{
    // validateRuleProvenance() reads only provenance fields.  Check every
    // volume rule without materializing its points or sorting; when every
    // rule passes nothing is thrown either way, and otherwise the sorted
    // check below reports the same first failure as before.
    bool volume_rules_valid = true;
    try {
        for (const auto& region : domain.volumeRegions()) {
            if (region.active() &&
                !validateRuleProvenance(
                     region.toCutQuadratureRuleWithoutPoints(
                         domain.request()))
                     .empty()) {
                volume_rules_valid = false;
                break;
            }
        }
    } catch (...) {
        // Let the original order of checks raise it.
        volume_rules_valid = false;
    }
    const auto interface_rules = domain.interfaceQuadratureRules();
    for (const auto& rule : interface_rules) {
        const auto diagnostic = validateRuleProvenance(rule);
        if (!diagnostic.empty()) {
            throw std::invalid_argument(
                "generated level-set interface produced incomplete interface "
                "quadrature provenance: " + diagnostic);
        }
    }

    if (volume_rules_valid) {
        return;
    }
    const auto volume_rules = domain.volumeQuadratureRules();
    for (const auto& rule : volume_rules) {
        const auto diagnostic = validateRuleProvenance(rule);
        if (!diagnostic.empty()) {
            throw std::invalid_argument(
                "generated level-set interface produced incomplete volume "
                "quadrature provenance: " + diagnostic);
        }
    }
}

[[nodiscard]] std::size_t cornerCount(ElementType type)
{
    switch (type) {
    case ElementType::Triangle3:
    case ElementType::Triangle6:
        return 3u;
    case ElementType::Quad4:
    case ElementType::Quad8:
    case ElementType::Quad9:
    case ElementType::Tetra4:
    case ElementType::Tetra10:
        return 4u;
    case ElementType::Hex8:
    case ElementType::Hex20:
    case ElementType::Hex27:
        return 8u;
    case ElementType::Wedge6:
    case ElementType::Wedge15:
    case ElementType::Wedge18:
        return 6u;
    case ElementType::Pyramid5:
    case ElementType::Pyramid13:
    case ElementType::Pyramid14:
        return 5u;
    default:
        return 0u;
    }
}

[[nodiscard]] const char* elementTypeDiagnosticName(ElementType type) noexcept
{
    switch (type) {
    case ElementType::Triangle3:
        return "Triangle3";
    case ElementType::Triangle6:
        return "Triangle6";
    case ElementType::Quad4:
        return "Quad4";
    case ElementType::Quad8:
        return "Quad8";
    case ElementType::Quad9:
        return "Quad9";
    case ElementType::Tetra4:
        return "Tetra4";
    case ElementType::Tetra10:
        return "Tetra10";
    case ElementType::Hex8:
        return "Hex8";
    case ElementType::Hex20:
        return "Hex20";
    case ElementType::Hex27:
        return "Hex27";
    case ElementType::Wedge6:
        return "Wedge6";
    case ElementType::Wedge15:
        return "Wedge15";
    case ElementType::Wedge18:
        return "Wedge18";
    case ElementType::Pyramid5:
        return "Pyramid5";
    case ElementType::Pyramid13:
        return "Pyramid13";
    case ElementType::Pyramid14:
        return "Pyramid14";
    default:
        return "Unsupported";
    }
}

[[nodiscard]] std::string backendCellDiagnostic(
    const ImplicitCutQuadratureBackendDriver& backend,
    GlobalIndex cell_id,
    ElementType type,
    const std::string& diagnostic)
{
    return levelSetImplicitCutBackendCellDiagnostic(
        backend.kind(), cell_id, type, diagnostic);
}

[[nodiscard]] bool isExplicitGlobalHighOrderBackend(
    ImplicitCutQuadratureBackend backend) noexcept
{
    return backend == ImplicitCutQuadratureBackend::SayeHyperrectangle ||
           backend == ImplicitCutQuadratureBackend::HighOrderSubcell ||
           backend == ImplicitCutQuadratureBackend::MomentFit;
}

[[nodiscard]] bool requestAllowsLinearCornerFallback(
    const interfaces::CutInterfaceDomainRequest& request) noexcept
{
    return request.implicit_fallback_policy ==
           implicitCutFallbackPolicyName(
               ImplicitCutFallbackPolicy::LinearCorner);
}

[[nodiscard]] bool linearCornerSupportsCell(int mesh_dimension,
                                            ElementType type) noexcept
{
    return implicitCutQuadratureBackendDriver(
               ImplicitCutQuadratureBackend::LinearCorner)
        .supports(mesh_dimension, type);
}

[[nodiscard]] std::string unsupportedGlobalBackendDiagnostic(
    const ImplicitCutQuadratureBackendCapability& capability,
    const interfaces::CutInterfaceDomainRequest& request,
    GlobalIndex cell_id,
    ElementType type)
{
    const bool fallback_requested = requestAllowsLinearCornerFallback(request);
    const bool fallback_supported =
        capability.implemented &&
        fallback_requested &&
        linearCornerSupportsCell(capability.mesh_dimension, type);
    std::string diagnostic =
        "global high-order backend validation rejected unsupported cut cell"
        "; backend=" +
        std::string(implicitCutQuadratureBackendName(capability.backend)) +
        "; cell=" + std::to_string(cell_id) +
        "; element_type=" + elementTypeDiagnosticName(type) +
        "; fallback_policy=" + request.implicit_fallback_policy +
        "; linear_corner_fallback_supported=" +
        std::string(fallback_supported ? "true" : "false") +
        "; capability_state=" +
        implicitCutQuadratureBackendQualificationName(capability.qualification) +
        "; production_qualified=" +
        std::string(
            capability.qualification ==
                    ImplicitCutQuadratureBackendQualification::ProductionQualified
                ? "true"
                : "false") +
        "; possible_interface_order=" +
        std::to_string(capability.maximum_reported_interface_order) +
        "; possible_volume_order=" +
        std::to_string(capability.maximum_reported_volume_order);
    if (!fallback_requested) {
        diagnostic +=
            "; use implicit_cut_quadrature_backend=Auto for mixed supported "
            "meshes or configure Implicit_cut_fallback_policy=LinearCorner "
            "for counted linear fallback on supported linear cell families";
    }
    return diagnostic;
}

[[nodiscard]] std::string insufficientBackendQualificationDiagnostic(
    const ImplicitCutQuadratureBackendCapability& capability,
    const interfaces::CutInterfaceDomainRequest& request,
    GlobalIndex cell_id,
    ElementType type)
{
    return "global high-order backend validation rejected non-production "
           "qualified cut cell; required=ProductionQualified; backend=" +
           std::string(implicitCutQuadratureBackendName(capability.backend)) +
           "; cell=" + std::to_string(cell_id) +
           "; element_type=" + elementTypeDiagnosticName(type) +
           "; fallback_policy=" + request.implicit_fallback_policy +
           "; capability_state=" +
           implicitCutQuadratureBackendQualificationName(capability.qualification) +
           "; diagnostic=" + capability.qualification_diagnostic;
}

void validateGlobalHighOrderBackendCellSupport(
    const assembly::IMeshAccess& mesh,
    ImplicitCutQuadratureBackend backend,
    const interfaces::CutInterfaceDomainRequest& request,
    bool require_production_qualified_backend)
{
    const bool validate_support = isExplicitGlobalHighOrderBackend(backend);
    const bool validate_qualification = require_production_qualified_backend;
    if (!validate_support && !validate_qualification) {
        return;
    }

    std::string first_error;
    mesh.forEachCell([&](GlobalIndex cell_id) {
        if (!first_error.empty()) {
            return;
        }
        const auto type = mesh.getCellType(cell_id);
        const auto capability =
            implicitCutQuadratureBackendCapability(
                backend, mesh.dimension(), type);
        const bool supported =
            capability.implemented && capability.supports_element_type;
        const bool fallback_supported =
            capability.implemented &&
            requestAllowsLinearCornerFallback(request) &&
            linearCornerSupportsCell(mesh.dimension(), type);
        if (validate_support && !supported && !fallback_supported) {
            first_error =
                backendCellDiagnostic(
                    implicitCutQuadratureBackendDriver(backend),
                    cell_id,
                    type,
                    unsupportedGlobalBackendDiagnostic(
                        capability, request, cell_id, type));
            return;
        }
        if (validate_qualification &&
            (!supported ||
             capability.qualification !=
                 ImplicitCutQuadratureBackendQualification::ProductionQualified)) {
            first_error =
                backendCellDiagnostic(
                    implicitCutQuadratureBackendDriver(backend),
                    cell_id,
                    type,
                    insufficientBackendQualificationDiagnostic(
                        capability, request, cell_id, type));
            return;
        }
    });

    if (!first_error.empty()) {
        throw std::invalid_argument(first_error);
    }
}

void stampSelectedImplicitBackend(
    interfaces::LevelSetCellCutResult& cut,
    ImplicitCutQuadratureBackend backend)
{
    const std::string backend_name = implicitCutQuadratureBackendName(backend);
    for (auto& fragment : cut.fragments) {
        fragment.implicit_quadrature_backend = backend_name;
    }
    for (auto& region : cut.volume_regions) {
        region.implicit_quadrature_backend = backend_name;
    }
}

void stampImplicitFallbackStatus(
    interfaces::LevelSetCellCutResult& cut,
    bool fallback_used)
{
    const std::string fallback_status = fallback_used ? "Used" : "None";
    for (auto& fragment : cut.fragments) {
        fragment.implicit_fallback_status = fallback_status;
    }
    for (auto& region : cut.volume_regions) {
        region.implicit_fallback_status = fallback_status;
    }
}

[[nodiscard]] Real coefficientAtVertex(const dofs::EntityDofMap& entity_map,
                                       GlobalIndex vertex,
                                       std::span<const Real> coefficients)
{
    const auto dofs = entity_map.getVertexDofs(vertex);
    if (dofs.size() != 1u) {
        throw std::invalid_argument(
            "generated level-set interface requires one scalar DOF per mesh vertex");
    }
    const auto dof = dofs.front();
    if (dof < 0 || static_cast<std::size_t>(dof) >= coefficients.size()) {
        throw std::invalid_argument(
            "generated level-set interface found a vertex DOF outside the coefficient span");
    }
    return coefficients[static_cast<std::size_t>(dof)];
}

[[nodiscard]] std::array<Real, 3> referenceCornerCoordinate(ElementType type,
                                                           std::size_t local_node)
{
    const auto point = basis::ReferenceNodeLayout::get_node_coords(type, local_node);
    return {{point[0], point[1], point[2]}};
}

void appendUniqueReferenceSample(std::vector<std::array<Real, 3>>& samples,
                                 const std::array<Real, 3>& point,
                                 Real tolerance)
{
    const Real tol_sq = tolerance * tolerance;
    const auto duplicate =
        std::find_if(samples.begin(), samples.end(), [&](const auto& existing) {
            const Real dx = existing[0] - point[0];
            const Real dy = existing[1] - point[1];
            const Real dz = existing[2] - point[2];
            return dx * dx + dy * dy + dz * dz <= tol_sq;
        });
    if (duplicate == samples.end()) {
        samples.push_back(point);
    }
}

[[nodiscard]] ElementType completeFamilyCanonicalType(ElementType type) noexcept
{
    switch (type) {
    case ElementType::Line2:
    case ElementType::Line3:
        return ElementType::Line2;
    case ElementType::Triangle3:
    case ElementType::Triangle6:
        return ElementType::Triangle3;
    case ElementType::Quad4:
    case ElementType::Quad9:
        return ElementType::Quad4;
    case ElementType::Tetra4:
    case ElementType::Tetra10:
        return ElementType::Tetra4;
    case ElementType::Hex8:
    case ElementType::Hex27:
        return ElementType::Hex8;
    case ElementType::Wedge6:
    case ElementType::Wedge18:
        return ElementType::Wedge6;
    case ElementType::Pyramid5:
    case ElementType::Pyramid14:
        return ElementType::Pyramid5;
    default:
        return ElementType::Unknown;
    }
}

[[nodiscard]] bool serendipityOnlyReferenceOrdering(ElementType type) noexcept
{
    switch (type) {
    case ElementType::Quad8:
    case ElementType::Hex20:
    case ElementType::Wedge15:
    case ElementType::Pyramid13:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] std::array<Real, 3> referenceInteriorProbeCoordinate(
    ElementType type) noexcept
{
    switch (type) {
    case ElementType::Triangle3:
    case ElementType::Triangle6:
        return {{Real{1.0} / Real{3.0},
                 Real{1.0} / Real{3.0},
                 Real{0.0}}};
    case ElementType::Tetra4:
    case ElementType::Tetra10:
        return {{Real{0.25}, Real{0.25}, Real{0.25}}};
    case ElementType::Wedge6:
    case ElementType::Wedge15:
    case ElementType::Wedge18:
        return {{Real{1.0} / Real{3.0},
                 Real{1.0} / Real{3.0},
                 Real{0.0}}};
    case ElementType::Pyramid5:
    case ElementType::Pyramid13:
    case ElementType::Pyramid14:
        return {{Real{0.0}, Real{0.0}, Real{0.25}}};
    default:
        return {{Real{0.0}, Real{0.0}, Real{0.0}}};
    }
}

[[nodiscard]] std::vector<std::array<Real, 3>> highOrderReferenceSamplePoints(
    ElementType type,
    const dofs::DofHandler& level_set_dofs,
    const LevelSetCellEvaluator& evaluator,
    GlobalIndex cell_id,
    std::size_t corner_count)
{
    const auto cell_dofs = level_set_dofs.getCellDofs(cell_id);
    if (cell_dofs.size() <= corner_count) {
        return {};
    }

    constexpr Real duplicate_tolerance = Real{1.0e-12};
    std::vector<std::array<Real, 3>> samples;
    samples.reserve(cell_dofs.size() - corner_count + 1u);

    if (serendipityOnlyReferenceOrdering(type)) {
        const std::size_t node_count =
            std::min(cell_dofs.size(), basis::ReferenceNodeLayout::num_nodes(type));
        for (std::size_t i = corner_count; i < node_count; ++i) {
            appendUniqueReferenceSample(
                samples, referenceCornerCoordinate(type, i), duplicate_tolerance);
        }
    } else {
        const auto canonical_type = completeFamilyCanonicalType(type);
        if (canonical_type != ElementType::Unknown) {
            const auto nodes =
                basis::ReferenceNodeLayout::get_lagrange_node_coords(
                    canonical_type, evaluator.interpolationOrder(cell_id));
            const std::size_t node_count =
                std::min(cell_dofs.size(), nodes.size());
            for (std::size_t i = corner_count; i < node_count; ++i) {
                appendUniqueReferenceSample(
                    samples,
                    std::array<Real, 3>{{nodes[i][0], nodes[i][1], nodes[i][2]}},
                    duplicate_tolerance);
            }
        }
    }

    appendUniqueReferenceSample(
        samples,
        referenceInteriorProbeCoordinate(type),
        duplicate_tolerance);
    return samples;
}

struct LinearCornerSensitivityShape {
    std::vector<Real> values{};
    std::vector<std::array<Real, 3>> gradients{};
};

[[nodiscard]] LinearCornerSensitivityShape linearCornerSensitivityShape(
    ElementType type,
    const std::array<Real, 3>& xi)
{
    const Real x = xi[0];
    const Real y = xi[1];
    const Real z = xi[2];
    LinearCornerSensitivityShape shape;
    switch (type) {
    case ElementType::Triangle3:
    case ElementType::Triangle6:
        shape.values = {Real{1.0} - x - y, x, y};
        shape.gradients = {
            std::array<Real, 3>{{Real{-1.0}, Real{-1.0}, Real{0.0}}},
            std::array<Real, 3>{{Real{1.0}, Real{0.0}, Real{0.0}}},
            std::array<Real, 3>{{Real{0.0}, Real{1.0}, Real{0.0}}}};
        return shape;
    case ElementType::Quad4:
    case ElementType::Quad8:
    case ElementType::Quad9: {
        const Real lx = Real{1.0} - x;
        const Real ux = Real{1.0} + x;
        const Real ly = Real{1.0} - y;
        const Real uy = Real{1.0} + y;
        shape.values = {
            Real{0.25} * lx * ly,
            Real{0.25} * ux * ly,
            Real{0.25} * ux * uy,
            Real{0.25} * lx * uy};
        shape.gradients = {
            std::array<Real, 3>{{Real{-0.25} * ly,
                                 Real{-0.25} * lx,
                                 Real{0.0}}},
            std::array<Real, 3>{{Real{0.25} * ly,
                                 Real{-0.25} * ux,
                                 Real{0.0}}},
            std::array<Real, 3>{{Real{0.25} * uy,
                                 Real{0.25} * ux,
                                 Real{0.0}}},
            std::array<Real, 3>{{Real{-0.25} * uy,
                                 Real{0.25} * lx,
                                 Real{0.0}}}};
        return shape;
    }
    case ElementType::Tetra4:
    case ElementType::Tetra10:
        shape.values = {Real{1.0} - x - y - z, x, y, z};
        shape.gradients = {
            std::array<Real, 3>{{Real{-1.0}, Real{-1.0}, Real{-1.0}}},
            std::array<Real, 3>{{Real{1.0}, Real{0.0}, Real{0.0}}},
            std::array<Real, 3>{{Real{0.0}, Real{1.0}, Real{0.0}}},
            std::array<Real, 3>{{Real{0.0}, Real{0.0}, Real{1.0}}}};
        return shape;
    default:
        throw std::invalid_argument(
            "linear-corner generated-interface sensitivity metadata does not support element type " +
            std::string(elementTypeDiagnosticName(type)));
    }
}

[[nodiscard]] std::vector<MeshIndex> linearCornerSensitivityDofs(
    const assembly::IMeshAccess& mesh,
    const dofs::EntityDofMap& entity_map,
    std::size_t field_dof_offset,
    GlobalIndex cell_id)
{
    const auto type = mesh.getCellType(cell_id);
    const auto count = cornerCount(type);
    if (count == 0u) {
        throw std::invalid_argument(
            "linear-corner generated-interface sensitivity metadata encountered unsupported element type " +
            std::string(elementTypeDiagnosticName(type)));
    }

    std::vector<GlobalIndex> cell_nodes;
    mesh.getCellNodes(cell_id, cell_nodes);
    if (cell_nodes.size() < count) {
        throw std::invalid_argument(
            "linear-corner generated-interface sensitivity metadata found incomplete cell geometry");
    }

    std::vector<MeshIndex> parent_dofs;
    parent_dofs.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto dofs = entity_map.getVertexDofs(cell_nodes[i]);
        if (dofs.size() != 1u) {
            throw std::invalid_argument(
                "linear-corner generated-interface sensitivity metadata requires one scalar vertex DOF");
        }
        const auto dof = dofs.front();
        if (dof < 0) {
            throw std::invalid_argument(
                "linear-corner generated-interface sensitivity metadata found a negative vertex DOF");
        }
        parent_dofs.push_back(static_cast<MeshIndex>(
            field_dof_offset + static_cast<std::size_t>(dof)));
    }
    return parent_dofs;
}

[[nodiscard]] std::uint64_t generatedInterfaceSensitivitySourceId(
    const interfaces::CutInterfaceDomainRequest& request,
    const std::string& provenance_id)
{
    if (request.source.kind == interfaces::CutInterfaceSourceKind::Field) {
        return static_cast<std::uint64_t>(
            std::max<FieldId>(0, request.source.field_id));
    }
    interfaces::GeneratedInterfaceMarkerKey key;
    key.source = request.source;
    key.domain_id = provenance_id;
    key.isovalue = request.isovalue;
    key.requested_marker = request.interface_marker;
    return interfaces::stableMarkerHash(key);
}

[[nodiscard]] interfaces::GeneratedInterfaceSensitivityRecord
makeGeneratedInterfaceSensitivityRecord(
    const assembly::IMeshAccess& mesh,
    const dofs::EntityDofMap& entity_map,
    std::size_t field_dof_offset,
    const interfaces::CutInterfaceDomainRequest& request,
    const geometry::CutQuadratureRule& rule,
    std::string target_kind,
    bool location_available,
    bool normal_available)
{
    const auto parent_cell = rule.provenance.parent_entity;
    const auto parent_dofs =
        linearCornerSensitivityDofs(mesh, entity_map, field_dof_offset, parent_cell);

    interfaces::GeneratedInterfaceSensitivityRecord record;
    record.parent_cell = parent_cell;
    record.target_kind = std::move(target_kind);
    record.construction_policy =
        rule.policy.name.empty() ? request.geometry_tangent_policy
                                 : rule.policy.name;
    record.provenance_id = rule.provenance.embedded_geometry_id;
    record.source_stable_id =
        generatedInterfaceSensitivitySourceId(request, record.provenance_id);
    record.cut_topology_revision = rule.provenance.cut_topology_revision;
    record.quadrature_policy_key = rule.provenance.predicate_policy_key;
    record.ad_compatible = true;
    record.location_sensitivity_available = location_available;
    record.jacobian_sensitivity_available = false;
    record.measure_sensitivity_available = true;
    record.normal_sensitivity_available = normal_available;
    record.quadrature_weight_sensitivity_available = true;
    record.parent_geometry_dofs = parent_dofs;
    record.samples.reserve(rule.points.size());
    for (const auto& point : rule.points) {
        const auto shape =
            linearCornerSensitivityShape(mesh.getCellType(parent_cell),
                                         point.parent_coordinate);
        if (shape.values.size() != record.parent_geometry_dofs.size() ||
            shape.gradients.size() != record.parent_geometry_dofs.size()) {
            throw std::invalid_argument(
                "linear-corner generated-interface sensitivity metadata shape size mismatch");
        }
        interfaces::GeneratedInterfaceSensitivitySample sample;
        sample.parent_parametric_coordinate = point.parent_coordinate;
        sample.influencing_parent_geometry_dofs = record.parent_geometry_dofs;
        sample.shape_values = shape.values;
        sample.shape_gradients = shape.gradients;
        record.samples.push_back(std::move(sample));
    }
    return record;
}

void populateLinearCornerDifferentiatedSensitivityRecords(
    interfaces::LevelSetInterfaceDomain& domain,
    const assembly::IMeshAccess& mesh,
    const dofs::EntityDofMap& entity_map,
    std::size_t field_dof_offset)
{
    domain.clearSensitivityRecords();
    const auto& request = domain.request();
    if (request.geometry_tangent_policy != "DifferentiatedQuadrature" ||
        request.implicit_geometry_mode != "LinearCorner" ||
        request.implicit_quadrature_backend != "LinearCorner") {
        return;
    }

    for (const auto& rule : domain.volumeQuadratureRules()) {
        domain.addSensitivityRecord(
            makeGeneratedInterfaceSensitivityRecord(
                mesh,
                entity_map,
                field_dof_offset,
                request,
                rule,
                "generated_level_set_cut_volume",
                /*location_available=*/false,
                /*normal_available=*/false));
    }
    for (const auto& rule : domain.interfaceQuadratureRules()) {
        domain.addSensitivityRecord(
            makeGeneratedInterfaceSensitivityRecord(
                mesh,
                entity_map,
                field_dof_offset,
                request,
                rule,
                "generated_level_set_interface",
                /*location_available=*/true,
                /*normal_available=*/true));
    }
}

[[nodiscard]] std::array<Real, 3> minReferenceCoordinate(
    const std::vector<std::array<Real, 3>>& coordinates) noexcept
{
    std::array<Real, 3> out{{0.0, 0.0, 0.0}};
    if (coordinates.empty()) {
        return out;
    }
    out = coordinates.front();
    for (const auto& point : coordinates) {
        out[0] = std::min(out[0], point[0]);
        out[1] = std::min(out[1], point[1]);
        out[2] = std::min(out[2], point[2]);
    }
    return out;
}

[[nodiscard]] std::array<Real, 3> maxReferenceCoordinate(
    const std::vector<std::array<Real, 3>>& coordinates) noexcept
{
    std::array<Real, 3> out{{1.0, 1.0, 1.0}};
    if (coordinates.empty()) {
        return out;
    }
    out = coordinates.front();
    for (const auto& point : coordinates) {
        out[0] = std::max(out[0], point[0]);
        out[1] = std::max(out[1], point[1]);
        out[2] = std::max(out[2], point[2]);
    }
    return out;
}

[[nodiscard]] bool linearFullCellFastPathApplies(
    const LevelSetCellEvaluator& evaluator,
    GlobalIndex cell_id,
    const interfaces::LevelSetCellCutInput& input,
    Real isovalue,
    Real tolerance) noexcept
{
    if (evaluator.interpolationOrder(cell_id) > 1) {
        return false;
    }
    bool strictly_negative = true;
    bool strictly_positive = true;
    for (const auto value : input.level_set_values) {
        const auto signed_value = value - isovalue;
        strictly_negative = strictly_negative && signed_value < -tolerance;
        strictly_positive = strictly_positive && signed_value > tolerance;
    }
    return strictly_negative || strictly_positive;
}

// A Pp tetrahedral map has a Jacobian determinant of degree 3*(p-1).
// Integrate that metric as well as the advertised reference monomials on
// the retained source tetrahedra. Affine parents use the original rule.
void integrateCurvedTetrahedronMetric(
    const assembly::IMeshAccess& mesh, GlobalIndex cell,
    std::vector<interfaces::CutInterfaceVolumeRegion>& regions,
    std::size_t& point_count)
{
    const auto type = mesh.getCellType(cell);
    const int geometry_order = mesh.getCellGeometryOrder(cell);
    if (regions.empty() || geometry_order <= 1 ||
        (type != ElementType::Tetra4 && type != ElementType::Tetra10) ||
        geometry::makeCutCellGeometryMapping(mesh, cell)->isAffine()) {
        return;
    }

    point_count = 0;
    for (auto& region : regions) {
        const auto order = std::max(0, region.achieved_quadrature_order) +
                           3 * (geometry_order - 1);
        const auto rule = quadrature::QuadratureFactory::create_pinned(ElementType::Tetra4, order);
        constexpr interfaces::CutInterfaceReferenceSimplex whole{
            .vertex_count = 4, .vertices = {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}};
        const auto subcells = region.full_cell_equivalent
            ? std::span(&whole, 1) : std::span<const interfaces::CutInterfaceReferenceSimplex>(region.reference_subcells);
        if (subcells.empty()) {
            throw std::invalid_argument("a curved tetrahedron cut volume requires its retained source tetrahedra");
        }
        std::vector<geometry::CutQuadraturePoint> points;
        points.reserve(subcells.size() * rule->num_points());
        for (const auto& subcell : subcells) {
            if (subcell.vertex_count != 4) {
                throw std::invalid_argument("a tetrahedral cut has an invalid source tetrahedron");
            }
            const auto& a = subcell.vertices[0];
            math::Matrix<Real, 3, 3> jacobian;
            for (std::size_t d = 0; d < 3; ++d) {
                for (std::size_t edge = 0; edge < 3; ++edge) {
                    jacobian(d, edge) = subcell.vertices[edge + 1][d] - a[d];
                }
            }
            const auto scale = std::abs(jacobian.determinant()) * subcell.measure_scale;
            for (std::size_t q = 0; q < rule->num_points(); ++q) {
                const math::Vector<Real, 3> offset = jacobian * rule->point(q);
                const std::array<Real, 3> parent{a[0] + offset[0], a[1] + offset[1], a[2] + offset[2]};
                points.push_back({.point = parent, .normal = region.normal, .weight = scale * rule->weight(q),
                                  .parent_coordinate = parent, .reference_measure_factor = scale});
            }
        }
        point_count += points.size();
        region.quadrature_points = std::move(points);
    }
}

// The regions a full LinearCorner cell adds to the domain, in order.
[[nodiscard]] std::optional<GeneratedInterfaceCellDiagnostics>
computeLinearFullCellFastPath(
    const interfaces::CutInterfaceDomainRequest& request,
    std::vector<interfaces::CutInterfaceVolumeRegion>& regions_out,
    const assembly::IMeshAccess& mesh,
    ElementType type,
    const interfaces::LevelSetCellCutInput& input,
    const LevelSetCellEvaluator& evaluator,
    GlobalIndex cell_id,
    std::size_t node_count,
    std::size_t corner_count,
    ImplicitCutQuadratureBackend selected_backend)
{
    if (!linearFullCellFastPathApplies(
            evaluator, cell_id, input, request.isovalue,
            request.resolvedCoefficientClassificationBand())) {
        return std::nullopt;
    }

    interfaces::LevelSetCellCutResult cut;
    if (mesh.dimension() == 2 && interfaces::supportsLinearLevelSetCellCut2D(type)) {
        cut = interfaces::cutLinearLevelSetCell2D(request, input);
    } else if (mesh.dimension() == 3 &&
               interfaces::supportsLinearLevelSetCellCut3D(type)) {
        cut = interfaces::cutLinearLevelSetCell3D(request, input);
    } else {
        return std::nullopt;
    }
    if (!cut.supported || !cut.fragments.empty() || cut.volume_regions.empty()) {
        return std::nullopt;
    }

    std::size_t volume_quadrature_point_count = 0u;
    int achieved_volume_quadrature_order =
        request.resolvedVolumeQuadratureOrder();
    for (auto& region : cut.volume_regions) {
        region.parent_cell_global_id = mesh.globalEntityIdsAvailable()
                                           ? mesh.getCellGlobalId(cell_id)
                                           : cell_id;
        region.owner_rank = mesh.getCellOwnerRank(cell_id);
        region.stable_id = 0u;
        region.implicit_quadrature_backend =
            implicitCutQuadratureBackendName(selected_backend);
        region.implicit_fallback_status = "None";
        volume_quadrature_point_count += region.quadraturePointCount();
        const int region_order =
            region.achieved_quadrature_order >= 0
                ? std::min(request.resolvedVolumeQuadratureOrder(),
                           region.achieved_quadrature_order)
                : interfaces::implementedLevelSetCutVolumeExactOrder(
                      request.resolvedVolumeQuadratureOrder());
        achieved_volume_quadrature_order =
            std::min(achieved_volume_quadrature_order, region_order);
        regions_out.push_back(std::move(region));
    }

    return GeneratedInterfaceCellDiagnostics{
        .node_count = node_count,
        .corner_count = corner_count,
        .corner_linearized = false,
        .selected_backend = selected_backend,
        .achieved_interface_quadrature_order =
            request.resolvedInterfaceQuadratureOrder(),
        .achieved_volume_quadrature_order =
            achieved_volume_quadrature_order,
        .fallback_used = false,
        .volume_quadrature_point_count = volume_quadrature_point_count,
        .interface_quadrature_point_count = 0u,
        .backend_elapsed_seconds = 0.0,
        .linear_full_cell_fast_path = true,
        .backend_diagnostic = {}};
}

[[nodiscard]] FieldId resolveLevelSetField(
    const systems::FESystem& system,
    const LevelSetGeneratedInterfaceOptions& options)
{
    const auto field = system.findFieldByName(options.level_set_field_name);
    if (field == INVALID_FIELD_ID) {
        throw std::invalid_argument(
            "generated level-set interface references unknown field '" +
            options.level_set_field_name + "'");
    }
    const auto& rec = system.fieldRecord(field);
    if (rec.components != 1 || !rec.space || rec.space->value_dimension() != 1) {
        throw std::invalid_argument(
            "generated level-set interface field '" +
            options.level_set_field_name + "' must be scalar");
    }
    if (rec.space->space_type() != spaces::SpaceType::H1) {
        throw std::invalid_argument(
            "generated level-set interface field '" +
            options.level_set_field_name + "' must use a scalar H1/C0 space");
    }
    if (rec.space->polynomial_order() < 1) {
        throw std::invalid_argument(
            "generated level-set interface field '" +
            options.level_set_field_name + "' must have polynomial order at least one");
    }
    return field;
}

[[nodiscard]] std::uint64_t generatedInterfaceQuadraturePolicyKey(
    const LevelSetGeneratedInterfaceOptions& options,
    int interface_quadrature_order,
    int volume_quadrature_order,
    int clipped_volume_quadrature_order) noexcept
{
    std::uint64_t h = 1469598103934665603ull;
    const auto mix = [&h](std::uint64_t value) noexcept {
        h ^= value;
        h *= 1099511628211ull;
    };
    const auto mix_real = [&mix](Real value) noexcept {
        std::uint64_t bits = 0u;
        static_assert(sizeof(value) <= sizeof(bits));
        std::memcpy(&bits, &value, sizeof(value));
        mix(bits);
    };

    mix(static_cast<std::uint64_t>(options.geometry_mode));
    mix(static_cast<std::uint64_t>(options.implicit_cut_quadrature_backend));
    mix(static_cast<std::uint64_t>(options.implicit_cut_fallback_policy));
    mix(static_cast<std::uint64_t>(options.geometry_tangent_policy));
    mix(static_cast<std::uint64_t>(options.quadrature_order));
    mix(static_cast<std::uint64_t>(interface_quadrature_order));
    mix(static_cast<std::uint64_t>(volume_quadrature_order));
    mix_real(options.tolerance);
    mix_real(options.implicit_cut_root_tolerance);
    mix_real(options.implicit_cut_root_coordinate_tolerance);
    mix(static_cast<std::uint64_t>(options.implicit_cut_root_max_iterations));
    mix(static_cast<std::uint64_t>(options.implicit_cut_max_subdivision_depth));
    mix(options.keep_degenerate_fragments ? 1u : 0u);
    mix(static_cast<std::uint64_t>(
        options.aligned_zero_interface_parent_side));
    mix(options.allow_corner_linearized_geometry ? 1u : 0u);
    mix(options.require_production_qualified_implicit_cut_backend ? 1u : 0u);
    mix(static_cast<std::uint64_t>(
        std::max(0, options.affected_cell_neighborhood_layers)));
    if (options.coefficient_classification_policy !=
        interfaces::LevelSetCoefficientClassificationPolicy::LegacyAbsoluteBand) {
        // Preserve existing legacy keys while separating the opt-in policy.
        mix(0x4c53434f45465031ull); // "LSCOEFP1"
        mix(static_cast<std::uint64_t>(options.coefficient_classification_policy));
    }
    if (clipped_volume_quadrature_order >= 0) {
        mix(0x4c53434c49505631ull); // "LSCLIPV1"
        mix(static_cast<std::uint64_t>(clipped_volume_quadrature_order));
    }
    return h;
}

[[nodiscard]] std::optional<std::string>
detectUnqualifiedSameSignHighOrderComponentForCell(
    const assembly::IMeshAccess& mesh,
    const dofs::DofHandler& level_set_dofs,
    const LevelSetCellEvaluator& evaluator,
    Real isovalue,
    Real tolerance,
    std::span<const Real> coefficients,
    GlobalIndex cell_id,
    std::size_t interface_fragment_count)
{
    if (interface_fragment_count > 0u) {
        return std::nullopt;
    }
    const auto* entity_map = level_set_dofs.getEntityDofMap();
    if (entity_map == nullptr) {
        return std::nullopt;
    }

    const auto type = mesh.getCellType(cell_id);
    const std::size_t count = cornerCount(type);
    if (count == 0u) {
        return std::nullopt;
    }

    const auto cell_dofs = level_set_dofs.getCellDofs(cell_id);
    if (cell_dofs.size() <= count) {
        return std::nullopt;
    }

    std::vector<GlobalIndex> cell_nodes;
    mesh.getCellNodes(cell_id, cell_nodes);
    if (cell_nodes.size() < count) {
        return std::nullopt;
    }

    std::vector<Real> corner_values;
    corner_values.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto dofs = entity_map->getVertexDofs(cell_nodes[i]);
        if (dofs.size() != 1u || dofs.front() < 0 ||
            static_cast<std::size_t>(dofs.front()) >= coefficients.size()) {
            return std::nullopt;
        }
        corner_values.push_back(
            coefficients[static_cast<std::size_t>(dofs.front())] - isovalue);
    }

    bool corners_strictly_negative = true;
    bool corners_strictly_positive = true;
    for (const auto value : corner_values) {
        corners_strictly_negative =
            corners_strictly_negative && value < -tolerance;
        corners_strictly_positive =
            corners_strictly_positive && value > tolerance;
    }
    if (!corners_strictly_negative && !corners_strictly_positive) {
        return std::nullopt;
    }

    bool opposite_interior_sample = false;
    for (const auto dof : entity_map->getCellInteriorDofs(cell_id)) {
        if (dof < 0 ||
            static_cast<std::size_t>(dof) >= coefficients.size()) {
            continue;
        }
        const auto value =
            coefficients[static_cast<std::size_t>(dof)] - isovalue;
        const bool interior_opposite =
            (corners_strictly_positive && value < -tolerance) ||
            (corners_strictly_negative && value > tolerance);
        if (interior_opposite) {
            opposite_interior_sample = true;
            break;
        }
    }
    if (!opposite_interior_sample) {
        const auto interior_probe = referenceInteriorProbeCoordinate(type);
        const auto probe_value =
            evaluator.evaluate(cell_id, interior_probe).value - isovalue;
        opposite_interior_sample =
            (corners_strictly_positive && probe_value < -tolerance) ||
            (corners_strictly_negative && probe_value > tolerance);
    }
    if (!opposite_interior_sample) {
        return std::nullopt;
    }

    return "production-qualified generated-interface cut context encountered "
           "a high-order same-sign-corner cell with opposite-sign interior "
           "DOFs/probes but no interface fragments were generated for that "
           "cell; fully interior component discovery remains unqualified for "
           "active cut-domain assembly; cell=" +
           std::to_string(cell_id);
}

// One cell's generated geometry: its diagnostics and the fragments and
// regions it adds to the domain, in order.  Computing it reads only the
// request, the mesh, the level-set values and the cell evaluator, so cells
// can be computed concurrently (each thread with its own evaluator, which
// caches the last cell's coefficients) and appended in cell order.
struct GeneratedInterfaceCellOutput {
    GeneratedInterfaceCellDiagnostics diagnostics{};
    std::vector<interfaces::CutInterfaceFragment> fragments{};
    std::vector<interfaces::CutInterfaceVolumeRegion> volume_regions{};
};

[[nodiscard]] GeneratedInterfaceCellDiagnostics computeGeneratedInterfaceCell(
    const interfaces::CutInterfaceDomainRequest& request,
    GeneratedInterfaceCellOutput& output,
    const assembly::IMeshAccess& mesh,
    const dofs::EntityDofMap& entity_map,
    const dofs::DofHandler& level_set_dofs,
    const ImplicitCutQuadratureBackendDriver& backend,
    const LevelSetCellEvaluator& evaluator,
    std::span<const Real> coefficients,
    GlobalIndex cell_id)
{
    const auto type = mesh.getCellType(cell_id);
    const std::size_t count = cornerCount(type);
    if (count == 0u) {
        throw std::invalid_argument(
            backendCellDiagnostic(
                backend,
                cell_id,
                type,
                "unsupported element type"));
    }

    std::vector<GlobalIndex> cell_nodes;
    mesh.getCellNodes(cell_id, cell_nodes);
    if (cell_nodes.size() < count) {
        throw std::invalid_argument(
            "generated level-set interface found incomplete cell geometry");
    }

    interfaces::LevelSetCellCutInput input{};
    input.parent_cell = cell_id;
    input.element_type = type;
    input.node_coordinates.reserve(count);
    input.level_set_values.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        input.node_coordinates.push_back(referenceCornerCoordinate(type, i));
        input.level_set_values.push_back(
            coefficientAtVertex(entity_map, cell_nodes[i], coefficients));
    }

    if (mesh.dimension() != 2 && mesh.dimension() != 3) {
        throw std::invalid_argument(
            "generated level-set interface requires a 2D or 3D mesh");
    }
    ImplicitCutQuadratureBackendCellInput backend_input{};
    backend_input.linearized_input = input;
    backend_input.evaluator = &evaluator;
    backend_input.isovalue = request.isovalue;
    backend_input.reference_min =
        minReferenceCoordinate(input.node_coordinates);
    backend_input.reference_max =
        maxReferenceCoordinate(input.node_coordinates);
    backend_input.high_order_sample_points =
        highOrderReferenceSamplePoints(
            type, level_set_dofs, evaluator, cell_id, count);

    if (auto full_cell_fast_path =
            computeLinearFullCellFastPath(request,
                                         output.volume_regions,
                                         mesh,
                                         type,
                                         input,
                                         evaluator,
                                         cell_id,
                                         cell_nodes.size(),
                                         count,
                                         backend.kind())) {
        integrateCurvedTetrahedronMetric(mesh, cell_id, output.volume_regions,
                                         full_cell_fast_path->volume_quadrature_point_count);
        return *full_cell_fast_path;
    }

    auto backend_result =
        backend.cut(mesh.dimension(), request, backend_input);
    const auto validation =
        validateImplicitCutQuadratureBackendCellResult(
            request, backend_input, backend_result);
    if (!validation.ok) {
        throw std::invalid_argument(
            backendCellDiagnostic(
                backend, cell_id, type, validation.diagnostic));
    }
    if (!backend_result.cut.supported &&
        backend_result.diagnostic_status ==
            ImplicitCutQuadratureDiagnosticStatus::Unsupported &&
        backend.kind() != ImplicitCutQuadratureBackend::LinearCorner &&
        backend.kind() != ImplicitCutQuadratureBackend::MomentFit &&
        requestAllowsLinearCornerFallback(request) &&
        linearCornerSupportsCell(mesh.dimension(), type)) {
        const auto& fallback_backend =
            implicitCutQuadratureBackendDriver(
                ImplicitCutQuadratureBackend::LinearCorner);
        auto fallback_result =
            fallback_backend.cut(mesh.dimension(), request, backend_input);
        const auto fallback_validation =
            validateImplicitCutQuadratureBackendCellResult(
                request, backend_input, fallback_result);
        if (!fallback_validation.ok) {
            throw std::invalid_argument(
                backendCellDiagnostic(
                    fallback_backend,
                    cell_id,
                    type,
                    fallback_validation.diagnostic));
        }
        if (!fallback_result.cut.supported) {
            throw std::invalid_argument(
                backendCellDiagnostic(
                    fallback_backend,
                    cell_id,
                    type,
                    fallback_result.cut.diagnostic));
        }
        fallback_result.fallback_used = true;
        fallback_result.fallback_reason =
            "explicit LinearCorner fallback for unsupported " +
            std::string(backend.name()) + " element type";
        fallback_result.requested_high_order_downgrade = true;
        fallback_result.selected_backend =
            ImplicitCutQuadratureBackend::LinearCorner;
        fallback_result.cut.diagnostic =
            "fallback_from_backend=" + std::string(backend.name()) +
            "; fallback_reason=" + fallback_result.fallback_reason +
            "; " + fallback_result.cut.diagnostic;
        backend_result = std::move(fallback_result);
    }
    if (!backend_result.cut.supported) {
        throw std::invalid_argument(
            backendCellDiagnostic(
                backend, cell_id, type, backend_result.cut.diagnostic));
    }
    if (backend_result.fallback_used &&
        request.implicit_fallback_policy ==
            implicitCutFallbackPolicyName(ImplicitCutFallbackPolicy::Fail)) {
        throw std::invalid_argument(
            backendCellDiagnostic(
                backend,
                cell_id,
                type,
                "implicit cut fallback policy Fail rejected backend fallback; " +
                    backend_result.cut.diagnostic));
    }
    const auto interface_fragment_count = backend_result.cut.fragments.size();
    std::string same_sign_high_order_component_diagnostic;
    if (request.implicit_geometry_mode ==
            generatedInterfaceGeometryModeName(
                GeneratedInterfaceGeometryMode::HighOrderImplicit) &&
        request.required_implicit_cut_backend_qualification ==
            "ProductionQualified") {
        if (const auto diagnostic =
                detectUnqualifiedSameSignHighOrderComponentForCell(
                    mesh,
                    level_set_dofs,
                    evaluator,
                    request.isovalue,
                    request.resolvedCoefficientClassificationBand(),
                    coefficients,
                    cell_id,
                    interface_fragment_count)) {
            same_sign_high_order_component_diagnostic = *diagnostic;
        }
    }
    integrateCurvedTetrahedronMetric(mesh, cell_id, backend_result.cut.volume_regions,
                                     backend_result.volume_quadrature_point_count);
    stampSelectedImplicitBackend(
        backend_result.cut,
        backend_result.selected_backend);
    stampImplicitFallbackStatus(
        backend_result.cut,
        backend_result.fallback_used);
    const auto parent_corner_topology_key =
        interfaces::levelSetParentCornerTopologyKey(request, input);
    for (auto& fragment : backend_result.cut.fragments) {
        fragment.parent_cell_global_id = mesh.globalEntityIdsAvailable()
                                             ? mesh.getCellGlobalId(cell_id)
                                             : cell_id;
        fragment.owner_rank = mesh.getCellOwnerRank(cell_id);
        fragment.parent_corner_topology_key = parent_corner_topology_key;
        fragment.stable_id = 0u;
        output.fragments.push_back(std::move(fragment));
    }
    for (auto& region : backend_result.cut.volume_regions) {
        region.parent_cell_global_id = mesh.globalEntityIdsAvailable()
                                           ? mesh.getCellGlobalId(cell_id)
                                           : cell_id;
        region.owner_rank = mesh.getCellOwnerRank(cell_id);
        region.parent_corner_topology_key = parent_corner_topology_key;
        region.stable_id = 0u;
        output.volume_regions.push_back(std::move(region));
    }

    return GeneratedInterfaceCellDiagnostics{
        .node_count = cell_nodes.size(),
        .corner_count = count,
        .corner_linearized =
            backend_result.selected_backend ==
                ImplicitCutQuadratureBackend::LinearCorner &&
            cell_nodes.size() > count,
        .selected_backend = backend_result.selected_backend,
        .achieved_interface_quadrature_order =
            backend_result.achieved_interface_quadrature_order,
        .achieved_volume_quadrature_order =
            backend_result.achieved_volume_quadrature_order,
        .fallback_used = backend_result.fallback_used,
        .volume_quadrature_point_count =
            backend_result.volume_quadrature_point_count,
        .interface_quadrature_point_count =
            backend_result.interface_quadrature_point_count,
        .backend_elapsed_seconds = backend_result.backend_elapsed_seconds,
        .backend_diagnostic = backend_result.cut.diagnostic,
        .interface_fragment_count = interface_fragment_count,
        .same_sign_high_order_component_diagnostic =
            same_sign_high_order_component_diagnostic};
}


// Appends a computed cell to the domain, as the cell computation used to.
[[nodiscard]] GeneratedInterfaceCellDiagnostics appendGeneratedInterfaceCellOutput(
    interfaces::LevelSetInterfaceDomain& domain,
    GeneratedInterfaceCellOutput&& output)
{
    for (auto& fragment : output.fragments) {
        domain.addFragment(std::move(fragment));
    }
    for (auto& region : output.volume_regions) {
        domain.addVolumeRegion(std::move(region));
    }
    return std::move(output.diagnostics);
}

[[nodiscard]] GeneratedInterfaceCellDiagnostics appendGeneratedInterfaceCell(
    interfaces::LevelSetInterfaceDomain& domain,
    const assembly::IMeshAccess& mesh,
    const dofs::EntityDofMap& entity_map,
    const dofs::DofHandler& level_set_dofs,
    const ImplicitCutQuadratureBackendDriver& backend,
    const LevelSetCellEvaluator& evaluator,
    std::span<const Real> coefficients,
    GlobalIndex cell_id)
{
    GeneratedInterfaceCellOutput output;
    output.diagnostics = computeGeneratedInterfaceCell(domain.request(),
                                                       output,
                                                       mesh,
                                                       entity_map,
                                                       level_set_dofs,
                                                       backend,
                                                       evaluator,
                                                       coefficients,
                                                       cell_id);
    return appendGeneratedInterfaceCellOutput(domain, std::move(output));
}
} // namespace

struct LevelSetGeneratedInterfaceLifecycle::Cache {
    std::map<std::string,std::shared_ptr<const interfaces::PlanarMaterialCut>> material_sources;
    struct Context {
        FieldId field{INVALID_FIELD_ID};
        int marker{-1};
        Real isovalue{0.0};
        std::uint64_t source_layout_revision{0};
        std::uint64_t mesh_geometry_revision{0};
        std::uint64_t mesh_topology_revision{0};
        std::uint64_t mesh_ownership_revision{0};
        std::uint64_t field_dof_state_revision{0};
        std::uint64_t quadrature_policy_key{0};

        [[nodiscard]] bool operator==(const Context& other) const noexcept
        {
            return field == other.field &&
                   marker == other.marker &&
                   isovalue == other.isovalue &&
                   source_layout_revision == other.source_layout_revision &&
                   mesh_geometry_revision == other.mesh_geometry_revision &&
                   mesh_topology_revision == other.mesh_topology_revision &&
                   mesh_ownership_revision == other.mesh_ownership_revision &&
                   field_dof_state_revision == other.field_dof_state_revision &&
                   quadrature_policy_key == other.quadrature_policy_key;
        }
    };

    struct Cell {
        std::uint64_t signature{0};
        std::vector<GlobalIndex> dofs{};
        GeneratedInterfaceCellDiagnostics diagnostics{};
        std::vector<interfaces::CutInterfaceFragment> fragments{};
        std::vector<interfaces::CutInterfaceVolumeRegion> volume_regions{};
    };

    struct CellSlot {
        bool valid{false};
        Cell cell{};
    };

    struct DomainSlot {
        bool valid{false};
        std::vector<Real> coefficients{};
        LevelSetGeneratedInterfaceResult result{};
    };

    std::optional<Context> context{};
    std::vector<CellSlot> cells{};
    std::vector<std::vector<GlobalIndex>> dof_to_cells{};
    std::vector<std::vector<GlobalIndex>> cell_neighbors{};
    DomainSlot domain{};
};

namespace {

constexpr std::uint64_t kGeneratedCellCacheHashOffset = 1469598103934665603ull;
constexpr std::uint64_t kGeneratedCellCacheHashPrime = 1099511628211ull;

void mixGeneratedCellCacheHash(std::uint64_t& h, std::uint64_t value) noexcept
{
    h ^= value;
    h *= kGeneratedCellCacheHashPrime;
}

void mixGeneratedCellCacheReal(std::uint64_t& h, Real value) noexcept
{
    std::uint64_t bits = 0u;
    static_assert(sizeof(value) <= sizeof(bits));
    std::memcpy(&bits, &value, sizeof(value));
    mixGeneratedCellCacheHash(h, bits);
}

[[nodiscard]] GlobalIndex stableParentCellIdentity(
    const interfaces::CutInterfaceFragment& fragment) noexcept
{
    return fragment.parent_cell_global_id != INVALID_GLOBAL_INDEX
               ? fragment.parent_cell_global_id
               : static_cast<GlobalIndex>(fragment.parent_cell);
}

[[nodiscard]] GlobalIndex stableParentCellIdentity(
    const interfaces::CutInterfaceVolumeRegion& region) noexcept
{
    return region.parent_cell_global_id != INVALID_GLOBAL_INDEX
               ? region.parent_cell_global_id
               : static_cast<GlobalIndex>(region.parent_cell);
}

[[nodiscard]] interfaces::CutInterfaceDomainSummary summarizeOwnedDomain(
    const interfaces::LevelSetInterfaceDomain& domain,
    const assembly::IMeshAccess& mesh)
{
    interfaces::CutInterfaceDomainSummary summary;
    summary.interface_marker = domain.request().interface_marker;
    const auto is_owned_parent = [&](MeshIndex parent_cell) {
        const auto cell = static_cast<GlobalIndex>(parent_cell);
        return cell >= 0 && cell < mesh.numCells() && mesh.isOwnedCell(cell);
    };

    for (const auto& fragment : domain.fragments()) {
        if (!is_owned_parent(fragment.parent_cell)) {
            continue;
        }
        ++summary.fragment_count;
        if (fragment.degeneracy != interfaces::CutInterfaceDegeneracy::None) {
            ++summary.degenerate_fragment_count;
        }
        if (!fragment.active()) {
            continue;
        }
        ++summary.active_fragment_count;
        summary.quadrature_point_count +=
            fragment.quadraturePointCount(domain.request());
        summary.measure += fragment.measure;
    }
    for (const auto& region : domain.volumeRegions()) {
        if (!is_owned_parent(region.parent_cell)) {
            continue;
        }
        ++summary.volume_region_count;
        if (!region.active()) {
            continue;
        }
        ++summary.active_volume_region_count;
        summary.volume_quadrature_point_count +=
            region.quadraturePointCount();
        if (region.side == geometry::CutIntegrationSide::Negative) {
            summary.negative_volume_measure += region.measure;
        } else if (region.side == geometry::CutIntegrationSide::Positive) {
            summary.positive_volume_measure += region.measure;
        }
    }
    summary.total_quadrature_point_count =
        summary.quadrature_point_count +
        summary.volume_quadrature_point_count;
    return summary;
}

void populateOwnedGeneratedInterfaceMetrics(
    LevelSetGeneratedInterfaceResult& result,
    const assembly::IMeshAccess& mesh,
    const std::vector<LevelSetGeneratedInterfaceLifecycle::Cache::CellSlot>&
        cached_cells)
{
    result.owned_summary = summarizeOwnedDomain(result.domain, mesh);
    result.owned_cell_count = 0u;
    result.owned_corner_linearized_cell_count = 0u;
    result.owned_implicit_cut_fallback_cell_count = 0u;
    result.owned_selected_implicit_cut_quadrature_backend_counts = {};
    result.owned_backend_volume_quadrature_point_count = 0u;
    result.owned_backend_interface_quadrature_point_count = 0u;
    result.owned_linear_full_cell_fast_path_count = 0u;

    mesh.forEachOwnedCell([&](GlobalIndex cell_id) {
        ++result.owned_cell_count;
        if (cell_id < 0 ||
            static_cast<std::size_t>(cell_id) >= cached_cells.size() ||
            !cached_cells[static_cast<std::size_t>(cell_id)].valid) {
            return;
        }
        const auto& diagnostics =
            cached_cells[static_cast<std::size_t>(cell_id)].cell.diagnostics;
        ++result.owned_selected_implicit_cut_quadrature_backend_counts[
            implicitCutQuadratureBackendIndex(diagnostics.selected_backend)];
        if (diagnostics.corner_linearized) {
            ++result.owned_corner_linearized_cell_count;
        }
        if (diagnostics.fallback_used) {
            ++result.owned_implicit_cut_fallback_cell_count;
        }
        if (diagnostics.linear_full_cell_fast_path) {
            ++result.owned_linear_full_cell_fast_path_count;
        }
        result.owned_backend_volume_quadrature_point_count +=
            diagnostics.volume_quadrature_point_count;
        result.owned_backend_interface_quadrature_point_count +=
            diagnostics.interface_quadrature_point_count;
    });
}

struct GeneratedInterfaceCellSignature {
    std::uint64_t value{0};
    Real min_level_set_value{0.0};
    Real max_level_set_value{0.0};
};

[[nodiscard]] GeneratedInterfaceCellSignature generatedInterfaceCellSignature(
    const assembly::IMeshAccess& mesh,
    const dofs::DofHandler& field_dofs,
    const LevelSetCellEvaluator& evaluator,
    std::span<const Real> coefficients,
    Real isovalue,
    Real tolerance,
    GlobalIndex cell_id)
{
    std::uint64_t h = kGeneratedCellCacheHashOffset;
    mixGeneratedCellCacheHash(h, static_cast<std::uint64_t>(cell_id));
    mixGeneratedCellCacheHash(
        h, static_cast<std::uint64_t>(mesh.getCellType(cell_id)));

    const auto dofs = field_dofs.getCellDofs(cell_id);
    if (dofs.empty()) {
        throw std::invalid_argument(
            "generated level-set interface cache found a cell without level-set DOFs");
    }
    Real min_value = std::numeric_limits<Real>::infinity();
    Real max_value = -std::numeric_limits<Real>::infinity();
    mixGeneratedCellCacheHash(h, static_cast<std::uint64_t>(dofs.size()));
    for (const auto dof : dofs) {
        if (dof < 0 || static_cast<std::size_t>(dof) >= coefficients.size()) {
            throw std::invalid_argument(
                "generated level-set interface cache found a cell DOF outside the coefficient span");
        }
        const auto value = coefficients[static_cast<std::size_t>(dof)];
        min_value = std::min(min_value, value);
        max_value = std::max(max_value, value);
    }

    const auto interpolation_order = evaluator.interpolationOrder(cell_id);
    const bool linear_full_negative =
        interpolation_order <= 1 && max_value < isovalue - tolerance;
    const bool linear_full_positive =
        interpolation_order <= 1 && min_value > isovalue + tolerance;
    if (linear_full_negative || linear_full_positive) {
        mixGeneratedCellCacheHash(h, linear_full_negative ? 1u : 2u);
    } else {
        mixGeneratedCellCacheHash(h, 0u);
        for (const auto dof : dofs) {
            mixGeneratedCellCacheHash(h, static_cast<std::uint64_t>(dof));
            mixGeneratedCellCacheReal(
                h, coefficients[static_cast<std::size_t>(dof)]);
        }
    }

    // Reused fragments and regions carry the extrema of phi - isovalue, as
    // freshly cut ones do.
    return GeneratedInterfaceCellSignature{
        .value = h,
        .min_level_set_value = min_value - isovalue,
        .max_level_set_value = max_value - isovalue,
    };
}

[[nodiscard]] LevelSetGeneratedInterfaceLifecycle::Cache::Context
generatedInterfaceCellCacheContext(
    const interfaces::CutInterfaceDomainRequest& request,
    const dofs::DofHandler& field_dofs)
{
    LevelSetGeneratedInterfaceLifecycle::Cache::Context context;
    context.field = request.source.field_id;
    context.marker = request.interface_marker;
    context.isovalue = request.isovalue;
    context.source_layout_revision = request.source.layout_revision;
    context.mesh_geometry_revision = request.mesh_geometry_revision;
    context.mesh_topology_revision = request.mesh_topology_revision;
    context.mesh_ownership_revision = request.ownership_revision;
    context.field_dof_state_revision = field_dofs.getDofStateRevision();
    context.quadrature_policy_key = request.quadrature_policy_key;
    return context;
}

void appendCachedGeneratedInterfaceCell(
    interfaces::LevelSetInterfaceDomain& domain,
    const LevelSetGeneratedInterfaceLifecycle::Cache::Cell& cached,
    const interfaces::CutInterfaceDomainRequest& request,
    const GeneratedInterfaceCellSignature& signature)
{
    for (auto fragment : cached.fragments) {
        fragment.interface_marker = request.interface_marker;
        fragment.min_level_set_value = signature.min_level_set_value;
        fragment.max_level_set_value = signature.max_level_set_value;
        fragment.stable_id = interfaces::cutInterfaceStableId(
            fragment.interface_marker,
            stableParentCellIdentity(fragment),
            fragment.local_fragment_index,
            request.source.value_revision);
        domain.addFragment(std::move(fragment));
    }
    for (auto region : cached.volume_regions) {
        region.interface_marker = request.interface_marker;
        region.min_level_set_value = signature.min_level_set_value;
        region.max_level_set_value = signature.max_level_set_value;
        region.stable_id = interfaces::cutVolumeStableId(
            region.interface_marker,
            stableParentCellIdentity(region),
            region.local_region_index,
            region.side,
            request.source.value_revision);
        domain.addVolumeRegion(std::move(region));
    }
}

void appendUnchangedCachedGeneratedInterfaceCell(
    interfaces::LevelSetInterfaceDomain& domain,
    const LevelSetGeneratedInterfaceLifecycle::Cache::Cell& cached,
    const interfaces::CutInterfaceDomainRequest& request)
{
    for (auto fragment : cached.fragments) {
        fragment.interface_marker = request.interface_marker;
        fragment.stable_id = interfaces::cutInterfaceStableId(
            fragment.interface_marker,
            stableParentCellIdentity(fragment),
            fragment.local_fragment_index,
            request.source.value_revision);
        domain.addFragment(std::move(fragment));
    }
    for (auto region : cached.volume_regions) {
        region.interface_marker = request.interface_marker;
        region.stable_id = interfaces::cutVolumeStableId(
            region.interface_marker,
            stableParentCellIdentity(region),
            region.local_region_index,
            region.side,
            request.source.value_revision);
        domain.addVolumeRegion(std::move(region));
    }
}

[[nodiscard]] bool coefficientSnapshotMatches(
    const std::vector<Real>& snapshot,
    std::span<const Real> coefficients)
{
    return snapshot.size() == coefficients.size() &&
           std::equal(snapshot.begin(), snapshot.end(), coefficients.begin());
}

[[nodiscard]] bool cachedCellCoefficientSnapshotMatches(
    std::span<const GlobalIndex> dofs,
    const std::vector<Real>& snapshot,
    std::span<const Real> coefficients)
{
    if (snapshot.size() != coefficients.size() || dofs.empty()) {
        return false;
    }
    for (const auto dof : dofs) {
        if (dof < 0 ||
            static_cast<std::size_t>(dof) >= snapshot.size()) {
            return false;
        }
        const auto index = static_cast<std::size_t>(dof);
        if (snapshot[index] != coefficients[index]) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] std::vector<std::vector<GlobalIndex>>
buildGeneratedInterfaceDofCellAdjacency(
    const assembly::IMeshAccess& mesh,
    const dofs::DofHandler& field_dofs,
    std::size_t field_dof_count)
{
    std::vector<std::vector<GlobalIndex>> adjacency(field_dof_count);
    mesh.forEachCell([&](GlobalIndex cell_id) {
        const auto cell_dof_span = field_dofs.getCellDofs(cell_id);
        std::vector<GlobalIndex> cell_dofs(cell_dof_span.begin(),
                                           cell_dof_span.end());
        std::sort(cell_dofs.begin(), cell_dofs.end());
        cell_dofs.erase(std::unique(cell_dofs.begin(), cell_dofs.end()),
                        cell_dofs.end());
        for (const auto dof : cell_dofs) {
            if (dof < 0 || static_cast<std::size_t>(dof) >= adjacency.size()) {
                throw std::invalid_argument(
                    "generated level-set interface cache found a cell DOF outside the field span");
            }
            adjacency[static_cast<std::size_t>(dof)].push_back(cell_id);
        }
    });
    return adjacency;
}

[[nodiscard]] std::vector<std::vector<GlobalIndex>>
buildGeneratedInterfaceCellNeighbors(
    const std::vector<std::vector<GlobalIndex>>& dof_to_cells,
    std::size_t cell_count)
{
    std::vector<std::vector<GlobalIndex>> neighbors(cell_count);
    for (const auto& cells : dof_to_cells) {
        for (const auto cell_id : cells) {
            if (cell_id < 0 ||
                static_cast<std::size_t>(cell_id) >= neighbors.size()) {
                throw std::invalid_argument(
                    "generated level-set interface cache found a cell id outside the mesh cell range");
            }
            auto& cell_neighbors =
                neighbors[static_cast<std::size_t>(cell_id)];
            for (const auto neighbor_id : cells) {
                if (neighbor_id == cell_id) {
                    continue;
                }
                if (neighbor_id < 0 ||
                    static_cast<std::size_t>(neighbor_id) >=
                        neighbors.size()) {
                    throw std::invalid_argument(
                        "generated level-set interface cache found a neighbor cell id outside the mesh cell range");
                }
                cell_neighbors.push_back(neighbor_id);
            }
        }
    }

    for (auto& cell_neighbors : neighbors) {
        std::sort(cell_neighbors.begin(), cell_neighbors.end());
        cell_neighbors.erase(
            std::unique(cell_neighbors.begin(), cell_neighbors.end()),
            cell_neighbors.end());
    }
    return neighbors;
}

struct GeneratedInterfaceChangedCell {
    GlobalIndex cell_id{0};
    GeneratedInterfaceCellSignature signature{};
};

struct GeneratedInterfaceChangedCells {
    std::vector<unsigned char> affected_flags{};
    std::vector<GlobalIndex> affected_cells{};
    std::size_t directly_affected_cell_count{0};
    std::size_t affected_cell_neighborhood_count{0};
    std::vector<GeneratedInterfaceChangedCell> cached_cells{};
    std::vector<GeneratedInterfaceChangedCell> refresh_cells{};
};

[[nodiscard]] std::optional<GeneratedInterfaceChangedCells>
changedGeneratedInterfaceCells(
    const assembly::IMeshAccess& mesh,
    const dofs::DofHandler& field_dofs,
    const LevelSetCellEvaluator& evaluator,
    const std::vector<Real>& snapshot,
    std::span<const Real> coefficients,
    const std::vector<std::vector<GlobalIndex>>& dof_to_cells,
    const std::vector<std::vector<GlobalIndex>>& cell_neighbors,
    std::span<const LevelSetGeneratedInterfaceLifecycle::Cache::CellSlot> cache_cells,
    Real isovalue,
    Real tolerance,
    int affected_cell_neighborhood_layers,
    std::size_t cell_count)
{
    if (snapshot.size() != coefficients.size() ||
        snapshot.size() != dof_to_cells.size() ||
        cache_cells.size() != cell_count ||
        (affected_cell_neighborhood_layers > 0 &&
         cell_neighbors.size() != cell_count)) {
        return std::nullopt;
    }

    GeneratedInterfaceChangedCells changed;
    changed.affected_flags.assign(cell_count, static_cast<unsigned char>(0));
    std::vector<GlobalIndex> frontier;
    const auto mark_affected_cell = [&](GlobalIndex cell_id) -> bool {
        if (cell_id < 0 ||
            static_cast<std::size_t>(cell_id) >=
                changed.affected_flags.size()) {
            return false;
        }
        auto& flag =
            changed.affected_flags[static_cast<std::size_t>(cell_id)];
        if (flag != 0u) {
            return true;
        }
        flag = 1u;
        changed.affected_cells.push_back(cell_id);
        frontier.push_back(cell_id);
        return true;
    };

    for (std::size_t dof = 0; dof < coefficients.size(); ++dof) {
        if (snapshot[dof] == coefficients[dof]) {
            continue;
        }
        for (const auto cell_id : dof_to_cells[dof]) {
            if (!mark_affected_cell(cell_id)) {
                return std::nullopt;
            }
        }
    }
    changed.directly_affected_cell_count = changed.affected_cells.size();

    for (int layer = 0; layer < affected_cell_neighborhood_layers &&
                        !frontier.empty();
         ++layer) {
        std::vector<GlobalIndex> next_frontier;
        for (const auto cell_id : frontier) {
            if (cell_id < 0 ||
                static_cast<std::size_t>(cell_id) >= cell_neighbors.size()) {
                return std::nullopt;
            }
            for (const auto neighbor_id :
                 cell_neighbors[static_cast<std::size_t>(cell_id)]) {
                if (neighbor_id < 0 ||
                    static_cast<std::size_t>(neighbor_id) >=
                        changed.affected_flags.size()) {
                    return std::nullopt;
                }
                auto& flag =
                    changed.affected_flags[static_cast<std::size_t>(neighbor_id)];
                if (flag == 0u) {
                    flag = 1u;
                    changed.affected_cells.push_back(neighbor_id);
                    next_frontier.push_back(neighbor_id);
                }
            }
        }
        frontier = std::move(next_frontier);
    }
    changed.affected_cell_neighborhood_count = changed.affected_cells.size();
    std::sort(changed.affected_cells.begin(), changed.affected_cells.end());

    for (const auto cell_id : changed.affected_cells) {
        const auto index = static_cast<std::size_t>(cell_id);
        if (!cache_cells[index].valid) {
            return std::nullopt;
        }
        auto signature = generatedInterfaceCellSignature(mesh,
                                                         field_dofs,
                                                         evaluator,
                                                         coefficients,
                                                         isovalue,
                                                         tolerance,
                                                         cell_id);
        GeneratedInterfaceChangedCell cell{
            .cell_id = cell_id,
            .signature = signature,
        };
        if (cache_cells[index].cell.signature == signature.value) {
            changed.cached_cells.push_back(std::move(cell));
        } else {
            changed.refresh_cells.push_back(std::move(cell));
        }
    }
    return changed;
}

[[nodiscard]] const GeneratedInterfaceCellSignature*
findChangedGeneratedInterfaceCellSignature(
    std::span<const GeneratedInterfaceChangedCell> changed_cells,
    GlobalIndex parent_cell)
{
    const auto it =
        std::lower_bound(changed_cells.begin(),
                         changed_cells.end(),
                         parent_cell,
                         [](const GeneratedInterfaceChangedCell& cell,
                            GlobalIndex value) {
                             return cell.cell_id < value;
                         });
    if (it == changed_cells.end() || it->cell_id != parent_cell) {
        return nullptr;
    }
    return &it->signature;
}

[[nodiscard]] LevelSetGeneratedInterfaceResult retargetCachedGeneratedInterfaceResult(
    const LevelSetGeneratedInterfaceResult& cached,
    const interfaces::CutInterfaceDomainRequest& request,
    std::uint64_t revision,
    std::span<const GeneratedInterfaceChangedCell> changed_cells = {})
{
    auto result = cached;
    auto domain_request = request;
    domain_request.achieved_interface_quadrature_order =
        cached.domain.request().achieved_interface_quadrature_order;
    domain_request.achieved_volume_quadrature_order =
        cached.domain.request().achieved_volume_quadrature_order;
    domain_request.implicit_fallback_status =
        cached.domain.request().implicit_fallback_status;

    interfaces::LevelSetInterfaceDomain domain(domain_request);
    for (const auto& fragment : cached.domain.fragments()) {
        auto copied = fragment;
        copied.interface_marker = request.interface_marker;
        if (const auto* signature =
                findChangedGeneratedInterfaceCellSignature(changed_cells,
                                                           copied.parent_cell);
            signature != nullptr) {
            copied.min_level_set_value = signature->min_level_set_value;
            copied.max_level_set_value = signature->max_level_set_value;
        }
        copied.stable_id =
            interfaces::cutInterfaceStableId(copied.interface_marker,
                                             stableParentCellIdentity(copied),
                                             copied.local_fragment_index,
                                             revision);
        domain.addFragment(std::move(copied));
    }
    for (const auto& region : cached.domain.volumeRegions()) {
        auto copied = region;
        copied.interface_marker = request.interface_marker;
        if (const auto* signature =
                findChangedGeneratedInterfaceCellSignature(changed_cells,
                                                           copied.parent_cell);
            signature != nullptr) {
            copied.min_level_set_value = signature->min_level_set_value;
            copied.max_level_set_value = signature->max_level_set_value;
        }
        copied.stable_id =
            interfaces::cutVolumeStableId(copied.interface_marker,
                                          stableParentCellIdentity(copied),
                                          copied.local_region_index,
                                          copied.side,
                                          revision);
        domain.addVolumeRegion(std::move(copied));
    }

    result.interface_marker = request.interface_marker;
    result.value_revision = revision;
    result.domain = std::move(domain);
    result.summary = result.domain.summary();
    result.cell_cache_hits = result.cell_count;
    result.cell_cache_misses = 0u;
    result.cell_cache_unchanged_dof_hits = 0u;
    result.cell_refresh_candidate_count = 0u;
    result.directly_affected_cell_count = 0u;
    result.affected_cell_neighborhood_count = 0u;
    result.domain_cache_hits = 1u;
    result.backend_elapsed_seconds = 0.0;
    validateGeneratedInterfaceRuleProvenance(result.domain);
    return result;
}

[[nodiscard]] interfaces::LevelSetInterfaceDomain
retargetCachedGeneratedInterfaceDomainExcludingCells(
    const interfaces::LevelSetInterfaceDomain& cached,
    const interfaces::CutInterfaceDomainRequest& request,
    std::uint64_t revision,
    std::span<const unsigned char> excluded_cells)
{
    auto domain_request = request;
    domain_request.achieved_interface_quadrature_order =
        cached.request().achieved_interface_quadrature_order;
    domain_request.achieved_volume_quadrature_order =
        cached.request().achieved_volume_quadrature_order;
    domain_request.implicit_fallback_status =
        cached.request().implicit_fallback_status;

    interfaces::LevelSetInterfaceDomain domain(domain_request);
    for (const auto& fragment : cached.fragments()) {
        const auto parent = fragment.parent_cell;
        if (parent >= 0 &&
            static_cast<std::size_t>(parent) < excluded_cells.size() &&
            excluded_cells[static_cast<std::size_t>(parent)] != 0u) {
            continue;
        }
        auto copied = fragment;
        copied.interface_marker = request.interface_marker;
        copied.stable_id =
            interfaces::cutInterfaceStableId(copied.interface_marker,
                                             stableParentCellIdentity(copied),
                                             copied.local_fragment_index,
                                             revision);
        domain.addFragment(std::move(copied));
    }
    for (const auto& region : cached.volumeRegions()) {
        const auto parent = region.parent_cell;
        if (parent >= 0 &&
            static_cast<std::size_t>(parent) < excluded_cells.size() &&
            excluded_cells[static_cast<std::size_t>(parent)] != 0u) {
            continue;
        }
        auto copied = region;
        copied.interface_marker = request.interface_marker;
        copied.stable_id =
            interfaces::cutVolumeStableId(copied.interface_marker,
                                          stableParentCellIdentity(copied),
                                          copied.local_region_index,
                                          copied.side,
                                          revision);
        domain.addVolumeRegion(std::move(copied));
    }
    return domain;
}


// ---------------------------------------------------------------------------
// Concurrent per-cell computation
// ---------------------------------------------------------------------------

// One cell of a build computed ahead of the ordered append: the outcome of
// the cache checks the serial loop makes for it and, for a cell that is
// (re)computed, its output.  An exception is kept and raised where the
// serial loop would have raised it.
struct PrecomputedGeneratedCell {
    bool coefficients_unchanged{false};
    bool signature_computed{false};
    GeneratedInterfaceCellSignature signature{};
    std::exception_ptr signature_error{};
    bool output_computed{false};
    GeneratedInterfaceCellOutput output{};
    std::exception_ptr error{};
};

// Threads for the per-cell computation of one build.  LinearCorner geometry
// with the LinearCorner backend reads only corner values, reference
// geometry and the mesh; the high-order backends evaluate the field through
// the function space and stay serial.
[[nodiscard]] int generatedCellThreads(
    const systems::FESystem& system,
    const LevelSetGeneratedInterfaceOptions& options) noexcept
{
    if (options.geometry_mode != GeneratedInterfaceGeometryMode::LinearCorner ||
        options.implicit_cut_quadrature_backend !=
            ImplicitCutQuadratureBackend::LinearCorner) {
        return 1;
    }
    return geometryThreadCount(system.assemblyThreadCount());
}

[[nodiscard]] bool sameBits(Real a, Real b) noexcept
{
    return std::memcmp(&a, &b, sizeof(Real)) == 0;
}

template <std::size_t N>
[[nodiscard]] bool sameBits(const std::array<Real, N>& a,
                            const std::array<Real, N>& b) noexcept
{
    return std::memcmp(a.data(), b.data(), N * sizeof(Real)) == 0;
}

// The comparisons name every field; these sizes make a new field fail to
// compile until it is compared too.
static_assert(sizeof(interfaces::CutInterfaceVertex) == 72u);
static_assert(sizeof(interfaces::CutInterfaceQuadraturePoint) == 104u);
static_assert(sizeof(interfaces::CutInterfaceReferenceSimplex) == 176u);
static_assert(sizeof(geometry::CutQuadraturePoint) == 152u);
static_assert(sizeof(interfaces::CutInterfaceFragment) == 456u);
static_assert(sizeof(interfaces::CutInterfaceVolumeRegion) == 304u);
static_assert(sizeof(GeneratedInterfaceCellDiagnostics) == 144u);

[[nodiscard]] bool sameVertex(const interfaces::CutInterfaceVertex& a,
                              const interfaces::CutInterfaceVertex& b) noexcept
{
    return sameBits(a.point, b.point) &&
           sameBits(a.parent_coordinate, b.parent_coordinate) &&
           sameBits(a.level_set_value, b.level_set_value) &&
           a.parent_facet_mask == b.parent_facet_mask &&
           a.stable_id == b.stable_id;
}

[[nodiscard]] bool sameInterfacePoint(
    const interfaces::CutInterfaceQuadraturePoint& a,
    const interfaces::CutInterfaceQuadraturePoint& b) noexcept
{
    return sameBits(a.point, b.point) &&
           sameBits(a.parent_coordinate, b.parent_coordinate) &&
           sameBits(a.normal, b.normal) && sameBits(a.weight, b.weight) &&
           sameBits(a.reference_measure_factor, b.reference_measure_factor) &&
           sameBits(a.level_set_residual, b.level_set_residual) &&
           sameBits(a.gradient_norm, b.gradient_norm);
}

[[nodiscard]] bool sameCutPoint(const geometry::CutQuadraturePoint& a,
                                const geometry::CutQuadraturePoint& b) noexcept
{
    return sameBits(a.point, b.point) && sameBits(a.normal, b.normal) &&
           sameBits(a.boundary_normal, b.boundary_normal) &&
           sameBits(a.tangent, b.tangent) && sameBits(a.weight, b.weight) &&
           sameBits(a.parent_coordinate, b.parent_coordinate) &&
           sameBits(a.reference_measure_factor, b.reference_measure_factor) &&
           sameBits(a.level_set_residual, b.level_set_residual) &&
           sameBits(a.gradient_norm, b.gradient_norm);
}

[[nodiscard]] bool sameSimplex(
    const interfaces::CutInterfaceReferenceSimplex& a,
    const interfaces::CutInterfaceReferenceSimplex& b) noexcept
{
    if (a.vertex_count != b.vertex_count ||
        a.parent_facet_masks != b.parent_facet_masks ||
        a.reference_jacobian.has_value() != b.reference_jacobian.has_value() ||
        (a.reference_jacobian && !sameBits(*a.reference_jacobian, *b.reference_jacobian)) ||
        a.has_represented_signed_values != b.has_represented_signed_values ||
        !sameBits(a.represented_signed_values, b.represented_signed_values) ||
        !sameBits(a.measure_scale, b.measure_scale)) {
        return false;
    }
    for (std::size_t i = 0; i < a.vertices.size(); ++i) {
        if (!sameBits(a.vertices[i], b.vertices[i])) {
            return false;
        }
    }
    return true;
}

template <typename T, typename Same>
[[nodiscard]] bool sameRange(const T& a, const T& b, Same same)
{
    if (a.size() != b.size()) {
        return false;
    }
    auto ia = a.begin();
    auto ib = b.begin();
    for (; ia != a.end(); ++ia, ++ib) {
        if (!same(*ia, *ib)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool sameFragment(const interfaces::CutInterfaceFragment& a,
                                const interfaces::CutInterfaceFragment& b)
{
    return a.construction_observation == b.construction_observation &&
           a.interface_marker == b.interface_marker &&
           a.parent_cell == b.parent_cell &&
           a.parent_cell_global_id == b.parent_cell_global_id &&
           a.owner_rank == b.owner_rank &&
           a.local_fragment_index == b.local_fragment_index &&
           a.volume_incidence == b.volume_incidence &&
           a.stable_id == b.stable_id && a.kind == b.kind &&
           a.degeneracy == b.degeneracy && a.minus_side == b.minus_side &&
           a.plus_side == b.plus_side && sameBits(a.normal, b.normal) &&
           sameBits(a.measure, b.measure) &&
           sameBits(a.curvature_estimate, b.curvature_estimate) &&
           sameBits(a.negative_volume_fraction, b.negative_volume_fraction) &&
           sameBits(a.positive_volume_fraction, b.positive_volume_fraction) &&
           sameBits(a.min_level_set_value, b.min_level_set_value) &&
           sameBits(a.max_level_set_value, b.max_level_set_value) &&
           a.topology_id == b.topology_id &&
           a.parent_corner_topology_key == b.parent_corner_topology_key &&
           a.linear_corner_surface == b.linear_corner_surface &&
           a.implicit_quadrature_backend == b.implicit_quadrature_backend &&
           a.implicit_fallback_status == b.implicit_fallback_status &&
           a.branch_id == b.branch_id &&
           a.conditioning_diagnostic == b.conditioning_diagnostic &&
           a.root_finder_iterations == b.root_finder_iterations &&
           sameBits(a.max_root_residual, b.max_root_residual) &&
           sameBits(a.min_gradient_norm, b.min_gradient_norm) &&
           a.root_polished == b.root_polished &&
           sameRange(a.vertices, b.vertices, sameVertex) &&
           sameRange(a.quadrature_points, b.quadrature_points,
                     sameInterfacePoint) &&
           a.moment_certificate_order == b.moment_certificate_order &&
           sameRange(a.moment_certificate_points, b.moment_certificate_points,
                     sameInterfacePoint);
}

[[nodiscard]] bool sameRegion(const interfaces::CutInterfaceVolumeRegion& a,
                              const interfaces::CutInterfaceVolumeRegion& b)
{
    return a.construction_observation == b.construction_observation &&
           a.interface_marker == b.interface_marker &&
           a.parent_cell == b.parent_cell &&
           a.parent_cell_global_id == b.parent_cell_global_id &&
           a.owner_rank == b.owner_rank &&
           a.local_region_index == b.local_region_index &&
           a.stable_id == b.stable_id && a.side == b.side &&
           sameBits(a.centroid, b.centroid) && sameBits(a.normal, b.normal) &&
           sameBits(a.parent_measure, b.parent_measure) &&
           sameBits(a.measure, b.measure) &&
           sameBits(a.volume_fraction, b.volume_fraction) &&
           sameBits(a.min_level_set_value, b.min_level_set_value) &&
           sameBits(a.max_level_set_value, b.max_level_set_value) &&
           a.topology_id == b.topology_id &&
           a.parent_corner_topology_key == b.parent_corner_topology_key &&
           a.implicit_quadrature_backend == b.implicit_quadrature_backend &&
           a.implicit_fallback_status == b.implicit_fallback_status &&
           a.full_cell_equivalent == b.full_cell_equivalent &&
           a.achieved_quadrature_order == b.achieved_quadrature_order &&
           sameRange(a.reference_subcells, b.reference_subcells, sameSimplex) &&
           sameRange(a.boundary_moments, b.boundary_moments, [](const auto& lhs, const auto& rhs) {
               return lhs.exponents == rhs.exponents && sameBits(lhs.value, rhs.value);
           }) &&
           sameRange(a.quadrature_points, b.quadrature_points, sameCutPoint);
}

// Everything but the measured backend time.
[[nodiscard]] bool sameDiagnostics(const GeneratedInterfaceCellDiagnostics& a,
                                   const GeneratedInterfaceCellDiagnostics& b)
{
    return a.node_count == b.node_count && a.corner_count == b.corner_count &&
           a.corner_linearized == b.corner_linearized &&
           a.selected_backend == b.selected_backend &&
           a.achieved_interface_quadrature_order ==
               b.achieved_interface_quadrature_order &&
           a.achieved_volume_quadrature_order ==
               b.achieved_volume_quadrature_order &&
           a.fallback_used == b.fallback_used &&
           a.volume_quadrature_point_count == b.volume_quadrature_point_count &&
           a.interface_quadrature_point_count ==
               b.interface_quadrature_point_count &&
           a.linear_full_cell_fast_path == b.linear_full_cell_fast_path &&
           a.backend_diagnostic == b.backend_diagnostic &&
           a.interface_fragment_count == b.interface_fragment_count &&
           a.same_sign_high_order_component_diagnostic ==
               b.same_sign_high_order_component_diagnostic;
}

[[nodiscard]] bool sameCellOutput(const GeneratedInterfaceCellOutput& a,
                                  const GeneratedInterfaceCellOutput& b)
{
    return sameDiagnostics(a.diagnostics, b.diagnostics) &&
           sameRange(a.fragments, b.fragments, sameFragment) &&
           sameRange(a.volume_regions, b.volume_regions, sameRegion);
}

// Computes the given cells concurrently into their slots (participant p
// uses evaluators[p]).  With the self-check, every computed cell is
// computed again on the calling thread and must be identical bit for bit.
[[nodiscard]] std::size_t computeGeneratedCellsConcurrently(
    std::span<const GlobalIndex> cells,
    std::span<PrecomputedGeneratedCell> slots,
    std::span<const unsigned char> compute,
    int threads,
    const interfaces::CutInterfaceDomainRequest& request,
    const assembly::IMeshAccess& mesh,
    const dofs::EntityDofMap& entity_map,
    const dofs::DofHandler& field_dofs,
    const ImplicitCutQuadratureBackendDriver& backend,
    const LevelSetCellEvaluator& evaluator,
    std::span<const Real> coefficients)
{
    std::vector<LevelSetCellEvaluator> evaluators(
        static_cast<std::size_t>(std::max(threads, 1)), evaluator);
    deterministicParallelFor(
        cells.size(),
        threads,
        [&](std::size_t k, int participant) {
            if (compute[k] == 0u) {
                return;
            }
            auto& slot = slots[k];
            try {
                slot.output.diagnostics = computeGeneratedInterfaceCell(
                    request,
                    slot.output,
                    mesh,
                    entity_map,
                    field_dofs,
                    backend,
                    evaluators[static_cast<std::size_t>(participant)],
                    coefficients,
                    cells[k]);
                slot.output_computed = true;
            } catch (...) {
                slot.output = GeneratedInterfaceCellOutput{};
                slot.error = std::current_exception();
            }
        },
        /*block_size=*/8u,
        /*min_parallel_items=*/32u);
    if (threads <= 1 || !geometryThreadsSelfCheckEnabled()) {
        return 0u;
    }
    std::size_t checked = 0u;
    for (std::size_t k = 0; k < cells.size(); ++k) {
        if (compute[k] == 0u || !slots[k].output_computed) {
            continue;
        }
        ++checked;
        GeneratedInterfaceCellOutput serial;
        serial.diagnostics = computeGeneratedInterfaceCell(request,
                                                           serial,
                                                           mesh,
                                                           entity_map,
                                                           field_dofs,
                                                           backend,
                                                           evaluator,
                                                           coefficients,
                                                           cells[k]);
        if (!sameCellOutput(serial, slots[k].output)) {
            throw std::logic_error(
                "generated level-set interface geometry-thread self-check: cell " +
                std::to_string(cells[k]) + " differs from its serial computation");
        }
    }
    return checked;
}

// The serial loop's append of a precomputed cell.
[[nodiscard]] GeneratedInterfaceCellDiagnostics appendPrecomputedGeneratedCell(
    interfaces::LevelSetInterfaceDomain& domain,
    PrecomputedGeneratedCell& slot)
{
    if (slot.error) {
        std::rethrow_exception(slot.error);
    }
    if (!slot.output_computed) {
        throw std::logic_error(
            "generated level-set interface cell was not precomputed");
    }
    return appendGeneratedInterfaceCellOutput(domain, std::move(slot.output));
}

} // namespace

LevelSetGeneratedInterfaceLifecycle::LevelSetGeneratedInterfaceLifecycle(
    int marker_base,
    int marker_range)
    : marker_registry_(marker_base, marker_range)
    , cache_(std::make_unique<Cache>())
{
}

LevelSetGeneratedInterfaceLifecycle::~LevelSetGeneratedInterfaceLifecycle() =
    default;

std::shared_ptr<const interfaces::PlanarMaterialCut>
LevelSetGeneratedInterfaceLifecycle::materialSource(const std::string& domain_id) const
{
    const auto it = cache_->material_sources.find(domain_id);
    return it == cache_->material_sources.end() ? nullptr : it->second;
}

std::shared_ptr<const interfaces::PlanarMaterialCut>&
LevelSetGeneratedInterfaceLifecycle::materialSourceSlot(const std::string& domain_id)
{
    return cache_->material_sources[domain_id];
}

LevelSetGeneratedInterfaceLifecycle::LevelSetGeneratedInterfaceLifecycle(
    LevelSetGeneratedInterfaceLifecycle&&) noexcept = default;

LevelSetGeneratedInterfaceLifecycle& LevelSetGeneratedInterfaceLifecycle::operator=(
    LevelSetGeneratedInterfaceLifecycle&&) noexcept = default;

void LevelSetGeneratedInterfaceLifecycle::restoreValueRevision(
    std::uint64_t value_revision) noexcept
{
    value_revision_ = value_revision;
}

void LevelSetGeneratedInterfaceLifecycle::beginTransaction()
{
    if (transaction_active_) {
        throw std::logic_error(
            "generated level-set interface lifecycle transaction is already active");
    }
    auto marker_registry_backup = marker_registry_;
    auto cache_backup =
        cache_ ? std::make_unique<Cache>(*cache_) : std::unique_ptr<Cache>{};
    transaction_marker_registry_backup_ =
        std::move(marker_registry_backup);
    transaction_value_revision_backup_ = value_revision_;
    transaction_cache_backup_ = std::move(cache_backup);
    transaction_active_ = true;
}

void LevelSetGeneratedInterfaceLifecycle::commitTransaction()
{
    if (!transaction_active_) {
        throw std::logic_error(
            "generated level-set interface lifecycle transaction is not active");
    }
    transaction_marker_registry_backup_.reset();
    transaction_cache_backup_.reset();
    transaction_value_revision_backup_ = 0;
    transaction_active_ = false;
}

void LevelSetGeneratedInterfaceLifecycle::rollbackTransaction()
{
    if (!transaction_active_ ||
        !transaction_marker_registry_backup_.has_value()) {
        throw std::logic_error(
            "generated level-set interface lifecycle transaction is not active");
    }
    marker_registry_ =
        std::move(*transaction_marker_registry_backup_);
    value_revision_ = transaction_value_revision_backup_;
    cache_ = std::move(transaction_cache_backup_);
    transaction_marker_registry_backup_.reset();
    transaction_value_revision_backup_ = 0;
    transaction_active_ = false;
}

namespace {

void accumulateLifecycleCacheStorage(
    const LevelSetGeneratedInterfaceLifecycle::Cache& cache,
    std::size_t& cell_bytes,
    std::size_t& cell_points,
    std::size_t& domain_bytes,
    std::size_t& domain_points,
    std::size_t& adjacency_bytes)
{
    namespace report = assembly::memory_report;
    cell_bytes += report::vectorBytes(cache.cells);
    for (const auto& slot : cache.cells) {
        cell_bytes += report::vectorBytes(slot.cell.dofs) +
                      report::vectorBytes(slot.cell.fragments) +
                      report::vectorBytes(slot.cell.volume_regions);
        for (const auto& fragment : slot.cell.fragments) {
            cell_bytes += report::fragmentHeapBytes(fragment);
        }
        for (const auto& region : slot.cell.volume_regions) {
            cell_bytes += report::regionHeapBytes(region);
            cell_points += region.quadrature_points.size();
        }
    }
    for (const auto& list : cache.dof_to_cells) {
        adjacency_bytes += report::vectorBytes(list);
    }
    for (const auto& list : cache.cell_neighbors) {
        adjacency_bytes += report::vectorBytes(list);
    }
    adjacency_bytes += report::vectorBytes(cache.dof_to_cells) +
                       report::vectorBytes(cache.cell_neighbors);
    const auto domain = report::domainStorage(cache.domain.result.domain);
    domain_bytes += domain.bytes() +
                    report::vectorBytes(cache.domain.coefficients);
    for (const auto& side : domain.regions.classes) {
        for (const auto& entry : side) {
            domain_points += entry.points;
        }
    }
}

} // namespace

LevelSetGeneratedInterfaceLifecycleStorage
LevelSetGeneratedInterfaceLifecycle::storage() const
{
    LevelSetGeneratedInterfaceLifecycleStorage result;
    if (cache_) {
        accumulateLifecycleCacheStorage(*cache_,
                                        result.cell_cache_bytes,
                                        result.cell_cache_region_points,
                                        result.domain_cache_bytes,
                                        result.domain_cache_region_points,
                                        result.adjacency_bytes);
    }
    if (transaction_cache_backup_) {
        std::size_t points = 0u;
        std::size_t domain_points = 0u;
        std::size_t domain_bytes = 0u;
        std::size_t adjacency_bytes = 0u;
        accumulateLifecycleCacheStorage(*transaction_cache_backup_,
                                        result.transaction_backup_bytes,
                                        points,
                                        domain_bytes,
                                        domain_points,
                                        adjacency_bytes);
        result.transaction_backup_bytes += domain_bytes + adjacency_bytes;
    }
    return result;
}

std::string levelSetImplicitCutBackendCellDiagnostic(
    ImplicitCutQuadratureBackend backend,
    GlobalIndex cell_id,
    ElementType type,
    const std::string& diagnostic)
{
    return "generated level-set interface backend failure"
           "; backend=" +
           std::string(implicitCutQuadratureBackendDriver(backend).name()) +
           "; cell=" + std::to_string(cell_id) +
           "; element_type=" + elementTypeDiagnosticName(type) +
           "; diagnostic=" + diagnostic;
}

LevelSetGeneratedInterfaceResult LevelSetGeneratedInterfaceLifecycle::build(
    const systems::FESystem& system,
    const LevelSetGeneratedInterfaceOptions& options,
    std::span<const Real> solution)
{
    if (options.domain_id.empty()) {
        throw std::invalid_argument("generated level-set interface requires a non-empty domain_id");
    }
    if (!(options.tolerance > 0.0)) {
        throw std::invalid_argument("generated level-set interface requires a positive tolerance");
    }
    if (!interfaces::validLevelSetCoefficientClassificationPolicy(
            options.coefficient_classification_policy)) {
        throw std::invalid_argument(
            "generated level-set interface requires a valid coefficient_classification_policy");
    }
    if (options.coefficient_classification_policy ==
            interfaces::LevelSetCoefficientClassificationPolicy::ExactRepresentedZero &&
        (options.geometry_mode != GeneratedInterfaceGeometryMode::LinearCorner ||
         options.implicit_cut_quadrature_backend !=
             ImplicitCutQuadratureBackend::LinearCorner)) {
        throw std::invalid_argument(
            "generated level-set interface coefficient_classification_policy=ExactRepresentedZero requires LinearCorner geometry with the LinearCorner backend");
    }
    if (options.quadrature_order < 0) {
        throw std::invalid_argument("generated level-set interface requires nonnegative quadrature_order");
    }
    if (!(options.implicit_cut_root_tolerance > Real{0.0})) {
        throw std::invalid_argument(
            "generated level-set interface requires a positive implicit_cut_root_tolerance");
    }
    if (!(options.implicit_cut_root_coordinate_tolerance > Real{0.0})) {
        throw std::invalid_argument(
            "generated level-set interface requires a positive implicit_cut_root_coordinate_tolerance");
    }
    if (options.implicit_cut_root_max_iterations <= 0) {
        throw std::invalid_argument(
            "generated level-set interface requires positive implicit_cut_root_max_iterations");
    }
    if (options.implicit_cut_max_subdivision_depth < 0) {
        throw std::invalid_argument(
            "generated level-set interface requires nonnegative implicit_cut_max_subdivision_depth");
    }
    if (options.affected_cell_neighborhood_layers < 0) {
        throw std::invalid_argument(
            "generated level-set interface requires nonnegative affected_cell_neighborhood_layers");
    }
    if (options.geometry_tangent_policy ==
            GeometryTangentPolicy::DifferentiatedQuadrature &&
        (options.geometry_mode != GeneratedInterfaceGeometryMode::LinearCorner ||
         options.implicit_cut_quadrature_backend !=
             ImplicitCutQuadratureBackend::LinearCorner)) {
        throw std::invalid_argument(
            "generated level-set interface geometry_tangent_policy=DifferentiatedQuadrature currently requires LinearCorner geometry with the LinearCorner backend; high-order implicit regenerated-rule, curvature, and topology sensitivities remain unavailable");
    }
    if (options.geometry_mode == GeneratedInterfaceGeometryMode::LinearCorner &&
        options.implicit_cut_quadrature_backend !=
            ImplicitCutQuadratureBackend::LinearCorner) {
        throw std::invalid_argument(
            "generated level-set interface LinearCorner geometry requires the LinearCorner implicit cut quadrature backend");
    }
    if (options.geometry_mode == GeneratedInterfaceGeometryMode::HighOrderImplicit &&
        options.implicit_cut_quadrature_backend ==
            ImplicitCutQuadratureBackend::LinearCorner) {
        throw std::invalid_argument(
            "high-order implicit generated level-set interface geometry requires a high-order implicit cut quadrature backend");
    }
    const auto& backend = implicitCutQuadratureBackendDriver(
        options.implicit_cut_quadrature_backend);
    const int interface_quadrature_order =
        options.interface_quadrature_order >= 0 ? options.interface_quadrature_order
                                                : options.quadrature_order;
    int volume_quadrature_order =
        options.volume_quadrature_order >= 0 ? options.volume_quadrature_order
                                             : options.quadrature_order;
    if (interface_quadrature_order < 0) {
        throw std::invalid_argument(
            "generated level-set interface requires nonnegative interface_quadrature_order");
    }
    if (volume_quadrature_order < 0) {
        throw std::invalid_argument(
            "generated level-set interface requires nonnegative volume_quadrature_order");
    }

    const auto field = resolveLevelSetField(system, options);
    const auto& field_dofs = system.fieldDofHandler(field);
    const auto n_field_dofs = static_cast<std::size_t>(field_dofs.getNumDofs());
    const auto offset = static_cast<std::size_t>(system.fieldDofOffset(field));
    if (offset + n_field_dofs > solution.size()) {
        throw std::invalid_argument(
            "generated level-set interface received an incompatible system solution span");
    }
    const auto* entity_map = field_dofs.getEntityDofMap();
    if (entity_map == nullptr) {
        throw std::invalid_argument(
            "generated level-set interface requires a scalar nodal field");
    }
    const auto& mesh = system.meshAccess();
    if (mesh.parallelSize() < 1 || mesh.parallelRank() < 0 ||
        mesh.parallelRank() >= mesh.parallelSize()) {
        throw std::invalid_argument(
            "generated level-set interface requires valid mesh communicator metadata");
    }
    if (mesh.parallelSize() > 1 && !mesh.globalEntityIdsAvailable()) {
        throw std::invalid_argument(
            "distributed generated level-set geometry requires globally unique cell and face ids");
    }
    if (entity_map->numVertices() != mesh.numVertices()) {
        throw std::invalid_argument(
            "generated level-set interface requires field and mesh vertex counts to match");
    }

    const auto marker_source = interfaces::LevelSetInterfaceSource::fromField(field);
    interfaces::GeneratedInterfaceMarkerKey marker_key{};
    marker_key.source = marker_source;
    marker_key.domain_id = options.domain_id;
    marker_key.isovalue = options.isovalue;
    marker_key.requested_marker = options.requested_interface_marker;
    const int marker = marker_registry_.assign(marker_key);

    // The cut-volume kernels over this interface may ask for a cell rule of
    // higher polynomial exactness than the configured volume order; the
    // generated rules reach it.  A clipped region of a cell that is not a
    // simplex is a union of simplices and needs the dimension times that
    // degree to match the cell's own rule.
    const int form_volume_order = system.cutVolumeMinimumQuadratureOrder(marker);
    volume_quadrature_order = std::max(volume_quadrature_order, form_volume_order);
    const int clipped_volume_quadrature_order =
        form_volume_order > 0 ? mesh.dimension() * form_volume_order : -1;
    const auto policy_key = generatedInterfaceQuadraturePolicyKey(
        options, interface_quadrature_order, volume_quadrature_order, clipped_volume_quadrature_order);

    if (const auto carried = materialSource(options.domain_id)) {
        const auto& req = carried->domain.request();
        if (req.interface_marker != marker || req.source.kind != interfaces::CutInterfaceSourceKind::Field ||
            req.source.field_id != field || req.source.layout_revision != field_dofs.getDofStateRevision() ||
            req.mesh_geometry_revision != mesh.geometryRevision() ||
            req.mesh_topology_revision != mesh.topologyRevision() ||
            req.ownership_revision != mesh.ownershipRevision() || req.isovalue != options.isovalue ||
            req.tolerance != options.tolerance ||
            req.coefficient_classification_policy != options.coefficient_classification_policy ||
            req.quadrature_policy_key != policy_key ||
            options.aligned_zero_interface_parent_side == geometry::CutIntegrationSide::Positive ||
            req.resolvedInterfaceQuadratureOrder() < interface_quadrature_order ||
            req.resolvedVolumeQuadratureOrder() < volume_quadrature_order ||
            req.resolvedClippedVolumeQuadratureOrder() < clipped_volume_quadrature_order) {
            throw std::invalid_argument(
                "carried material does not match the active cut field, mesh, or quadrature request");
        }
        if (options.geometry_tangent_policy == GeometryTangentPolicy::DifferentiatedQuadrature ||
            options.require_production_qualified_implicit_cut_backend)
            throw std::invalid_argument(
                "carried material does not supply this implicit cut qualification or shape tangent");
        LevelSetGeneratedInterfaceResult result;
        result.domain = carried->domain;
        result.success = true;
        result.interface_marker = marker;
        result.value_revision = req.source.value_revision;
        result.summary = result.domain.summary();
        result.owned_summary = summarizeOwnedDomain(result.domain, mesh);
        result.cell_count = static_cast<std::size_t>(mesh.numCells());
        result.owned_cell_count = static_cast<std::size_t>(mesh.numOwnedCells());
        result.max_cell_node_count = result.max_corner_node_count = 3;
        result.achieved_interface_quadrature_order = req.resolvedInterfaceQuadratureOrder();
        result.achieved_volume_quadrature_order = req.resolvedVolumeQuadratureOrder();
        result.backend_interface_quadrature_point_count = result.summary.quadrature_point_count;
        result.backend_volume_quadrature_point_count = result.summary.volume_quadrature_point_count;
        result.owned_backend_interface_quadrature_point_count = result.owned_summary.quadrature_point_count;
        result.owned_backend_volume_quadrature_point_count =
            result.owned_summary.volume_quadrature_point_count;
        result.geometry_tangent_policy = options.geometry_tangent_policy;
        value_revision_ = std::max(value_revision_, result.value_revision);
        return result;
    }
    const auto revision = ++value_revision_;
    interfaces::CutInterfaceDomainRequest request{};
    request.source =
        interfaces::LevelSetInterfaceSource::fromField(field, field_dofs.getDofStateRevision(), revision);
    request.generated_domain_id = options.domain_id;
    request.interface_marker = marker;
    request.isovalue = options.isovalue;
    request.tolerance = options.tolerance;
    request.coefficient_classification_policy =
        options.coefficient_classification_policy;
    request.quadrature_order = options.quadrature_order;
    request.interface_quadrature_order = interface_quadrature_order;
    request.volume_quadrature_order = volume_quadrature_order;
    request.clipped_volume_quadrature_order = clipped_volume_quadrature_order;
    request.mesh_geometry_revision = mesh.geometryRevision();
    request.mesh_topology_revision = mesh.topologyRevision();
    request.ownership_revision = mesh.ownershipRevision();
    request.quadrature_policy_key = policy_key;
    request.implicit_geometry_mode =
        generatedInterfaceGeometryModeName(options.geometry_mode);
    request.implicit_quadrature_backend =
        backend.name();
    request.implicit_fallback_policy =
        implicitCutFallbackPolicyName(options.implicit_cut_fallback_policy);
    request.implicit_fallback_status = "Unknown";
    request.geometry_tangent_policy =
        geometryTangentPolicyName(options.geometry_tangent_policy);
    request.implicit_cut_root_tolerance =
        options.implicit_cut_root_tolerance;
    request.implicit_cut_root_coordinate_tolerance =
        options.implicit_cut_root_coordinate_tolerance;
    request.implicit_cut_root_max_iterations =
        options.implicit_cut_root_max_iterations;
    request.implicit_cut_max_subdivision_depth =
        options.implicit_cut_max_subdivision_depth;
    request.keep_degenerate_fragments = options.keep_degenerate_fragments;
    request.aligned_zero_interface_parent_side =
        options.aligned_zero_interface_parent_side;
    request.required_implicit_cut_backend_qualification =
        options.require_production_qualified_implicit_cut_backend
            ? "ProductionQualified"
            : "";

    validateGlobalHighOrderBackendCellSupport(
        mesh,
        options.implicit_cut_quadrature_backend,
        request,
        options.require_production_qualified_implicit_cut_backend);

    interfaces::LevelSetInterfaceDomain domain(request);
    const auto coefficients = solution.subspan(offset, n_field_dofs);
    const auto evaluator = makeLevelSetCellEvaluator(system, field, solution);
    // Threads for the per-cell computation (FE/Core/DeterministicParallel.h):
    // results do not depend on their number.
    const int cell_threads = generatedCellThreads(system, options);
    std::size_t thread_self_checked_cells = 0u;
    if (!cache_) {
        cache_ = std::make_unique<Cache>();
    }
    const auto cache_context =
        generatedInterfaceCellCacheContext(request, field_dofs);
    if (!cache_->context.has_value() ||
        !(*cache_->context == cache_context)) {
        cache_->cells.clear();
        cache_->cells.resize(static_cast<std::size_t>(mesh.numCells()));
        cache_->dof_to_cells =
            buildGeneratedInterfaceDofCellAdjacency(
                mesh, field_dofs, n_field_dofs);
        // Built on first use: only an affected-cell neighborhood of at
        // least one layer reads it.
        cache_->cell_neighbors.clear();
        cache_->domain = Cache::DomainSlot{};
        cache_->context = cache_context;
    }
    if (options.affected_cell_neighborhood_layers > 0 &&
        cache_->cell_neighbors.size() !=
            static_cast<std::size_t>(mesh.numCells())) {
        cache_->cell_neighbors =
            buildGeneratedInterfaceCellNeighbors(
                cache_->dof_to_cells,
                static_cast<std::size_t>(mesh.numCells()));
    }
    if (cache_->domain.valid &&
        coefficientSnapshotMatches(cache_->domain.coefficients, coefficients)) {
        auto cached_result = retargetCachedGeneratedInterfaceResult(
            cache_->domain.result, request, revision);
        populateLinearCornerDifferentiatedSensitivityRecords(
            cached_result.domain, mesh, *entity_map, offset);
        cached_result.affected_cell_neighborhood_layers =
            options.affected_cell_neighborhood_layers;
        populateOwnedGeneratedInterfaceMetrics(
            cached_result, mesh, cache_->cells);
        return cached_result;
    }
    std::size_t cell_count = 0u;
    std::size_t corner_linearized_cell_count = 0u;
    std::size_t max_cell_node_count = 0u;
    std::size_t max_corner_node_count = 0u;
    int achieved_interface_quadrature_order =
        request.resolvedInterfaceQuadratureOrder();
    int achieved_volume_quadrature_order =
        request.resolvedVolumeQuadratureOrder();
    std::size_t implicit_cut_fallback_cell_count = 0u;
    std::size_t backend_volume_quadrature_point_count = 0u;
    std::size_t backend_interface_quadrature_point_count = 0u;
    double backend_elapsed_seconds = 0.0;
    std::size_t backend_diagnostic_cell_count = 0u;
    std::string first_backend_diagnostic;
    std::array<std::size_t, 5> selected_backend_counts{};
    std::size_t cell_cache_hits = 0u;
    std::size_t cell_cache_misses = 0u;
    std::size_t cell_cache_unchanged_dof_hits = 0u;
    std::size_t cell_refresh_candidate_count = 0u;
    std::size_t directly_affected_cell_count = 0u;
    std::size_t affected_cell_neighborhood_count = 0u;
    std::size_t linear_full_cell_fast_path_count = 0u;
    std::optional<std::string> same_sign_high_order_component_diagnostic;
    const auto accumulate_diagnostics =
        [&](const GeneratedInterfaceCellDiagnostics& diagnostics,
            bool include_elapsed) {
            ++selected_backend_counts[
                implicitCutQuadratureBackendIndex(diagnostics.selected_backend)];
            if (diagnostics.corner_linearized) {
                ++corner_linearized_cell_count;
            }
            achieved_interface_quadrature_order =
                std::min(achieved_interface_quadrature_order,
                         diagnostics.achieved_interface_quadrature_order);
            achieved_volume_quadrature_order =
                std::min(achieved_volume_quadrature_order,
                         diagnostics.achieved_volume_quadrature_order);
            if (diagnostics.fallback_used) {
                ++implicit_cut_fallback_cell_count;
            }
            if (diagnostics.linear_full_cell_fast_path) {
                ++linear_full_cell_fast_path_count;
            }
            backend_volume_quadrature_point_count +=
                diagnostics.volume_quadrature_point_count;
            backend_interface_quadrature_point_count +=
                diagnostics.interface_quadrature_point_count;
            if (include_elapsed) {
                backend_elapsed_seconds += diagnostics.backend_elapsed_seconds;
            }
            if (!diagnostics.backend_diagnostic.empty()) {
                ++backend_diagnostic_cell_count;
                if (first_backend_diagnostic.empty()) {
                    first_backend_diagnostic = diagnostics.backend_diagnostic;
                }
            }
            if (!diagnostics.same_sign_high_order_component_diagnostic.empty() &&
                !same_sign_high_order_component_diagnostic.has_value()) {
                same_sign_high_order_component_diagnostic =
                    diagnostics.same_sign_high_order_component_diagnostic;
            }
            max_cell_node_count =
                std::max(max_cell_node_count, diagnostics.node_count);
            max_corner_node_count =
                std::max(max_corner_node_count, diagnostics.corner_count);
        };
    const auto subtract_cached_diagnostics =
        [&](const GeneratedInterfaceCellDiagnostics& diagnostics) {
            auto subtract = [](std::size_t& value, std::size_t amount) {
                value = amount <= value ? value - amount : 0u;
            };
            const auto backend_index =
                implicitCutQuadratureBackendIndex(diagnostics.selected_backend);
            subtract(selected_backend_counts[backend_index], 1u);
            if (diagnostics.corner_linearized) {
                subtract(corner_linearized_cell_count, 1u);
            }
            if (diagnostics.fallback_used) {
                subtract(implicit_cut_fallback_cell_count, 1u);
            }
            if (diagnostics.linear_full_cell_fast_path) {
                subtract(linear_full_cell_fast_path_count, 1u);
            }
            subtract(backend_volume_quadrature_point_count,
                     diagnostics.volume_quadrature_point_count);
            subtract(backend_interface_quadrature_point_count,
                     diagnostics.interface_quadrature_point_count);
        };

    bool used_incremental_cell_refresh = false;
    if (cache_->domain.valid && cache_->domain.result.success &&
        cache_->domain.result.diagnostic.empty()) {
        const auto changed_cells = changedGeneratedInterfaceCells(
            mesh,
            field_dofs,
            evaluator,
            cache_->domain.coefficients,
            coefficients,
            cache_->dof_to_cells,
            cache_->cell_neighbors,
            std::span<const Cache::CellSlot>(cache_->cells.data(),
                                             cache_->cells.size()),
            request.isovalue,
            request.resolvedCoefficientClassificationBand(),
            options.affected_cell_neighborhood_layers,
            static_cast<std::size_t>(mesh.numCells()));
        if (changed_cells.has_value() &&
            !changed_cells->affected_cells.empty() &&
            changed_cells->refresh_cells.empty()) {
            auto cached_result = retargetCachedGeneratedInterfaceResult(
                cache_->domain.result,
                request,
                revision,
                std::span<const GeneratedInterfaceChangedCell>(
                    changed_cells->cached_cells.data(),
                    changed_cells->cached_cells.size()));
            populateLinearCornerDifferentiatedSensitivityRecords(
                cached_result.domain, mesh, *entity_map, offset);
            cached_result.cell_cache_hits = cached_result.cell_count;
            cached_result.cell_cache_misses = 0u;
            cached_result.cell_cache_unchanged_dof_hits =
                cached_result.cell_count >=
                        changed_cells->directly_affected_cell_count
                    ? cached_result.cell_count -
                          changed_cells->directly_affected_cell_count
                    : 0u;
            cached_result.cell_refresh_candidate_count = 0u;
            cached_result.affected_cell_neighborhood_layers =
                options.affected_cell_neighborhood_layers;
            cached_result.directly_affected_cell_count =
                changed_cells->directly_affected_cell_count;
            cached_result.affected_cell_neighborhood_count =
                changed_cells->affected_cell_neighborhood_count;
            cached_result.backend_elapsed_seconds = 0.0;
            populateOwnedGeneratedInterfaceMetrics(
                cached_result, mesh, cache_->cells);
            cache_->domain.coefficients.assign(coefficients.begin(),
                                               coefficients.end());
            cache_->domain.result = cached_result;
            return cached_result;
        }
        if (changed_cells.has_value() &&
            !changed_cells->affected_cells.empty() &&
            changed_cells->refresh_cells.size() <
                static_cast<std::size_t>(mesh.numCells())) {
            used_incremental_cell_refresh = true;
            domain = retargetCachedGeneratedInterfaceDomainExcludingCells(
                cache_->domain.result.domain,
                request,
                revision,
                std::span<const unsigned char>(
                    changed_cells->affected_flags.data(),
                    changed_cells->affected_flags.size()));
            cell_count = cache_->domain.result.cell_count;
            corner_linearized_cell_count =
                cache_->domain.result.corner_linearized_cell_count;
            max_cell_node_count = cache_->domain.result.max_cell_node_count;
            max_corner_node_count =
                cache_->domain.result.max_corner_node_count;
            achieved_interface_quadrature_order =
                cache_->domain.result.achieved_interface_quadrature_order;
            achieved_volume_quadrature_order =
                cache_->domain.result.achieved_volume_quadrature_order;
            implicit_cut_fallback_cell_count =
                cache_->domain.result.implicit_cut_fallback_cell_count;
            backend_volume_quadrature_point_count =
                cache_->domain.result.backend_volume_quadrature_point_count;
            backend_interface_quadrature_point_count =
                cache_->domain.result.backend_interface_quadrature_point_count;
            selected_backend_counts =
                cache_->domain.result
                    .selected_implicit_cut_quadrature_backend_counts;
            linear_full_cell_fast_path_count =
                cache_->domain.result.linear_full_cell_fast_path_count;
            directly_affected_cell_count =
                changed_cells->directly_affected_cell_count;
            affected_cell_neighborhood_count =
                changed_cells->affected_cell_neighborhood_count;
            cell_refresh_candidate_count = changed_cells->refresh_cells.size();
            cell_cache_hits =
                cell_count >= cell_refresh_candidate_count
                    ? cell_count - cell_refresh_candidate_count
                    : 0u;
            cell_cache_unchanged_dof_hits =
                cell_count >= changed_cells->directly_affected_cell_count
                    ? cell_count -
                          changed_cells->directly_affected_cell_count
                    : 0u;
            backend_elapsed_seconds = 0.0;

            for (const auto& changed_cell : changed_cells->cached_cells) {
                const auto cell_id = changed_cell.cell_id;
                if (cell_id < 0 ||
                    static_cast<std::size_t>(cell_id) >= cache_->cells.size()) {
                    throw std::invalid_argument(
                        "generated level-set interface incremental refresh encountered a cell id outside the mesh cell range");
                }
                auto& cached_slot =
                    cache_->cells[static_cast<std::size_t>(cell_id)];
                subtract_cached_diagnostics(cached_slot.cell.diagnostics);
                auto diagnostics = cached_slot.cell.diagnostics;
                diagnostics.backend_elapsed_seconds = 0.0;
                appendCachedGeneratedInterfaceCell(
                    domain,
                    cached_slot.cell,
                    request,
                    changed_cell.signature);
                accumulate_diagnostics(diagnostics, /*include_elapsed=*/false);
            }

            // With geometry threads the refreshed cells are computed
            // concurrently first and appended below in refresh order.
            std::vector<PrecomputedGeneratedCell> refresh_slots;
            if (cell_threads > 1) {
                std::vector<GlobalIndex> refresh_cell_ids;
                std::vector<unsigned char> compute;
                refresh_cell_ids.reserve(changed_cells->refresh_cells.size());
                compute.reserve(changed_cells->refresh_cells.size());
                for (const auto& changed_cell : changed_cells->refresh_cells) {
                    refresh_cell_ids.push_back(changed_cell.cell_id);
                    // An out-of-range id is rejected by the loop below.
                    compute.push_back(
                        changed_cell.cell_id >= 0 &&
                                static_cast<std::size_t>(changed_cell.cell_id) <
                                    cache_->cells.size()
                            ? 1u
                            : 0u);
                }
                refresh_slots.resize(refresh_cell_ids.size());
                thread_self_checked_cells = computeGeneratedCellsConcurrently(
                                                  refresh_cell_ids,
                                                  refresh_slots,
                                                  compute,
                                                  cell_threads,
                                                  request,
                                                  mesh,
                                                  *entity_map,
                                                  field_dofs,
                                                  backend,
                                                  evaluator,
                                                  coefficients);
            }
            std::size_t refresh_index = 0u;
            for (const auto& changed_cell : changed_cells->refresh_cells) {
                const auto slot_index = refresh_index++;
                const auto cell_id = changed_cell.cell_id;
                if (cell_id < 0 ||
                    static_cast<std::size_t>(cell_id) >= cache_->cells.size()) {
                    throw std::invalid_argument(
                        "generated level-set interface incremental refresh encountered a cell id outside the mesh cell range");
                }
                auto& cached_slot =
                    cache_->cells[static_cast<std::size_t>(cell_id)];
                subtract_cached_diagnostics(cached_slot.cell.diagnostics);
                const auto fragment_begin = domain.fragments().size();
                const auto volume_begin = domain.volumeRegions().size();
                auto diagnostics =
                    refresh_slots.empty()
                        ? appendGeneratedInterfaceCell(
                              domain,
                              mesh,
                              *entity_map,
                              field_dofs,
                              backend,
                              evaluator,
                              coefficients,
                              cell_id)
                        : appendPrecomputedGeneratedCell(
                              domain, refresh_slots[slot_index]);

                Cache::Cell cell_cache_entry;
                cell_cache_entry.signature = changed_cell.signature.value;
                const auto cell_dofs = field_dofs.getCellDofs(cell_id);
                cell_cache_entry.dofs.assign(cell_dofs.begin(),
                                             cell_dofs.end());
                cell_cache_entry.diagnostics = diagnostics;
                const auto& fragments = domain.fragments();
                const auto& volume_regions = domain.volumeRegions();
                cell_cache_entry.fragments.assign(
                    fragments.begin() +
                        static_cast<std::ptrdiff_t>(fragment_begin),
                    fragments.end());
                cell_cache_entry.volume_regions.assign(
                    volume_regions.begin() +
                        static_cast<std::ptrdiff_t>(volume_begin),
                    volume_regions.end());
                cached_slot.cell = std::move(cell_cache_entry);
                cached_slot.valid = true;
                ++cell_cache_misses;
                accumulate_diagnostics(diagnostics, /*include_elapsed=*/true);
            }
        }
    }

    if (!used_incremental_cell_refresh) {
        cell_count = 0u;
        corner_linearized_cell_count = 0u;
        max_cell_node_count = 0u;
        max_corner_node_count = 0u;
        achieved_interface_quadrature_order =
            request.resolvedInterfaceQuadratureOrder();
        achieved_volume_quadrature_order =
            request.resolvedVolumeQuadratureOrder();
        implicit_cut_fallback_cell_count = 0u;
        backend_volume_quadrature_point_count = 0u;
        backend_interface_quadrature_point_count = 0u;
        backend_elapsed_seconds = 0.0;
        backend_diagnostic_cell_count = 0u;
        first_backend_diagnostic.clear();
        selected_backend_counts = {};
        cell_cache_hits = 0u;
        cell_cache_misses = 0u;
        cell_cache_unchanged_dof_hits = 0u;
        cell_refresh_candidate_count = static_cast<std::size_t>(mesh.numCells());
        directly_affected_cell_count = static_cast<std::size_t>(mesh.numCells());
        affected_cell_neighborhood_count =
            static_cast<std::size_t>(mesh.numCells());
        linear_full_cell_fast_path_count = 0u;
        domain = interfaces::LevelSetInterfaceDomain(request);
        const auto coefficients_unchanged_for =
            [&](const Cache::CellSlot& cached_slot) {
                return cached_slot.valid && cache_->domain.valid &&
                       cachedCellCoefficientSnapshotMatches(
                           std::span<const GlobalIndex>(
                               cached_slot.cell.dofs.data(),
                               cached_slot.cell.dofs.size()),
                           cache_->domain.coefficients,
                           coefficients);
            };
        // With geometry threads every cell's cache checks (which read only
        // its own slot, unchanged until the loop below reaches the cell) and
        // the computation of the cells to rebuild run concurrently first.
        std::vector<PrecomputedGeneratedCell> cell_slots;
        if (cell_threads > 1) {
            std::vector<GlobalIndex> cell_ids;
            cell_ids.reserve(static_cast<std::size_t>(mesh.numCells()));
            mesh.forEachCell(
                [&cell_ids](GlobalIndex cell_id) { cell_ids.push_back(cell_id); });
            cell_slots.resize(cell_ids.size());
            std::vector<unsigned char> compute(cell_ids.size(), 0u);
            std::vector<LevelSetCellEvaluator> evaluators(
                static_cast<std::size_t>(cell_threads), evaluator);
            deterministicParallelFor(
                cell_ids.size(),
                cell_threads,
                [&](std::size_t k, int participant) {
                    const auto cell_id = cell_ids[k];
                    if (cell_id < 0 ||
                        static_cast<std::size_t>(cell_id) >=
                            cache_->cells.size()) {
                        return;  // rejected by the loop below
                    }
                    auto& slot = cell_slots[k];
                    const auto& cached_slot =
                        cache_->cells[static_cast<std::size_t>(cell_id)];
                    slot.coefficients_unchanged =
                        coefficients_unchanged_for(cached_slot);
                    if (slot.coefficients_unchanged) {
                        return;
                    }
                    try {
                        slot.signature = generatedInterfaceCellSignature(
                            mesh,
                            field_dofs,
                            evaluators[static_cast<std::size_t>(participant)],
                            coefficients,
                            request.isovalue,
                            request.resolvedCoefficientClassificationBand(),
                            cell_id);
                        slot.signature_computed = true;
                    } catch (...) {
                        slot.signature_error = std::current_exception();
                        return;
                    }
                    compute[k] = !(cached_slot.valid &&
                                   cached_slot.cell.signature ==
                                       slot.signature.value)
                                     ? 1u
                                     : 0u;
                },
                /*block_size=*/256u,
                /*min_parallel_items=*/1024u);
            thread_self_checked_cells = computeGeneratedCellsConcurrently(
                                              cell_ids,
                                              cell_slots,
                                              compute,
                                              cell_threads,
                                              request,
                                              mesh,
                                              *entity_map,
                                              field_dofs,
                                              backend,
                                              evaluator,
                                              coefficients);
        }
        std::size_t cell_slot_index = 0u;
        mesh.forEachCell([&](GlobalIndex cell_id) {
        PrecomputedGeneratedCell* const precomputed =
            cell_slots.empty() ? nullptr : &cell_slots[cell_slot_index++];
        if (cell_id < 0 ||
            static_cast<std::size_t>(cell_id) >= cache_->cells.size()) {
            throw std::invalid_argument(
                "generated level-set interface cache encountered a cell id outside the mesh cell range");
        }
        GeneratedInterfaceCellDiagnostics diagnostics;
        auto& cached_slot = cache_->cells[static_cast<std::size_t>(cell_id)];
        const bool cached_cell_coefficients_unchanged =
            precomputed != nullptr ? precomputed->coefficients_unchanged
                                   : coefficients_unchanged_for(cached_slot);
        if (cached_cell_coefficients_unchanged) {
            diagnostics = cached_slot.cell.diagnostics;
            diagnostics.backend_elapsed_seconds = 0.0;
            appendUnchangedCachedGeneratedInterfaceCell(
                domain, cached_slot.cell, request);
            ++cell_cache_hits;
            ++cell_cache_unchanged_dof_hits;
        } else {
            if (precomputed != nullptr && precomputed->signature_error) {
                std::rethrow_exception(precomputed->signature_error);
            }
            const auto cell_signature =
                precomputed != nullptr && precomputed->signature_computed
                    ? precomputed->signature
                    : generatedInterfaceCellSignature(
                          mesh,
                          field_dofs,
                          evaluator,
                          coefficients,
                          request.isovalue,
                          request.resolvedCoefficientClassificationBand(),
                          cell_id);
            if (cached_slot.valid &&
                cached_slot.cell.signature == cell_signature.value) {
                diagnostics = cached_slot.cell.diagnostics;
                diagnostics.backend_elapsed_seconds = 0.0;
                appendCachedGeneratedInterfaceCell(
                    domain, cached_slot.cell, request, cell_signature);
                ++cell_cache_hits;
            } else {
                const auto fragment_begin = domain.fragments().size();
                const auto volume_begin = domain.volumeRegions().size();
                diagnostics =
                    precomputed != nullptr
                        ? appendPrecomputedGeneratedCell(domain, *precomputed)
                        : appendGeneratedInterfaceCell(
                              domain,
                              mesh,
                              *entity_map,
                              field_dofs,
                              backend,
                              evaluator,
                              coefficients,
                              cell_id);

                Cache::Cell cell_cache_entry;
                cell_cache_entry.signature = cell_signature.value;
                const auto cell_dofs = field_dofs.getCellDofs(cell_id);
                cell_cache_entry.dofs.assign(cell_dofs.begin(), cell_dofs.end());
                cell_cache_entry.diagnostics = diagnostics;
                const auto& fragments = domain.fragments();
                const auto& volume_regions = domain.volumeRegions();
                cell_cache_entry.fragments.assign(
                    fragments.begin() + static_cast<std::ptrdiff_t>(fragment_begin),
                    fragments.end());
                cell_cache_entry.volume_regions.assign(
                    volume_regions.begin() + static_cast<std::ptrdiff_t>(volume_begin),
                    volume_regions.end());
                cached_slot.cell = std::move(cell_cache_entry);
                cached_slot.valid = true;
                ++cell_cache_misses;
            }
        }
        ++cell_count;
        accumulate_diagnostics(diagnostics, /*include_elapsed=*/true);
        });
    }
    if (!options.allow_corner_linearized_geometry &&
        corner_linearized_cell_count > 0u) {
        throw std::invalid_argument(
            "generated level-set interface would corner-linearize high-order cell geometry; "
            "set allow_corner_linearized_geometry=true only for explicitly linearized test cases");
    }

    LevelSetGeneratedInterfaceResult result;
    result.interface_marker = marker;
    result.value_revision = revision;
    result.domain = std::move(domain);
    result.cell_count = cell_count;
    result.corner_linearized_cell_count = corner_linearized_cell_count;
    result.max_cell_node_count = max_cell_node_count;
    result.max_corner_node_count = max_corner_node_count;
    result.implicit_cut_quadrature_backend =
        options.implicit_cut_quadrature_backend;
    result.geometry_tangent_policy =
        options.geometry_tangent_policy;
    result.achieved_interface_quadrature_order =
        achieved_interface_quadrature_order;
    result.achieved_volume_quadrature_order =
        achieved_volume_quadrature_order;
    result.domain.mutableRequest().achieved_interface_quadrature_order =
        achieved_interface_quadrature_order;
    result.domain.mutableRequest().achieved_volume_quadrature_order =
        achieved_volume_quadrature_order;
    result.domain.mutableRequest().implicit_fallback_status =
        implicit_cut_fallback_cell_count > 0u ? "Used" : "None";
    populateLinearCornerDifferentiatedSensitivityRecords(
        result.domain, mesh, *entity_map, offset);
    validateGeneratedInterfaceRuleProvenance(result.domain);
    result.summary = result.domain.summary();
    result.implicit_cut_fallback_cell_count =
        implicit_cut_fallback_cell_count;
    result.selected_implicit_cut_quadrature_backend_counts =
        selected_backend_counts;
    result.backend_volume_quadrature_point_count =
        backend_volume_quadrature_point_count;
    result.backend_interface_quadrature_point_count =
        backend_interface_quadrature_point_count;
    result.backend_elapsed_seconds = backend_elapsed_seconds;
    result.cell_cache_hits = cell_cache_hits;
    result.cell_cache_misses = cell_cache_misses;
    result.cell_cache_unchanged_dof_hits = cell_cache_unchanged_dof_hits;
    result.cell_refresh_candidate_count = cell_refresh_candidate_count;
    result.affected_cell_neighborhood_layers =
        options.affected_cell_neighborhood_layers;
    result.directly_affected_cell_count = directly_affected_cell_count;
    result.affected_cell_neighborhood_count =
        affected_cell_neighborhood_count;
    result.linear_full_cell_fast_path_count =
        linear_full_cell_fast_path_count;
    result.thread_self_checked_cell_count = thread_self_checked_cells;
    populateOwnedGeneratedInterfaceMetrics(result, mesh, cache_->cells);
    result.success =
        result.summary.active_fragment_count > 0u ||
        result.summary.active_volume_region_count > 0u;
    if (same_sign_high_order_component_diagnostic.has_value()) {
        result.success = false;
        result.diagnostic = *same_sign_high_order_component_diagnostic;
    } else if (!result.success) {
        result.diagnostic = "generated level-set interface has no active fragments or volume regions";
    } else if (!first_backend_diagnostic.empty() &&
               options.implicit_cut_quadrature_backend !=
                   ImplicitCutQuadratureBackend::LinearCorner) {
        result.diagnostic =
            "generated level-set interface backend diagnostics: cells=" +
            std::to_string(backend_diagnostic_cell_count) + "; first_cell=" +
                first_backend_diagnostic;
    }
    cache_->domain.valid = true;
    cache_->domain.coefficients.assign(coefficients.begin(), coefficients.end());
    cache_->domain.result = result;
    return result;
}

} // namespace svmp::FE::level_set
