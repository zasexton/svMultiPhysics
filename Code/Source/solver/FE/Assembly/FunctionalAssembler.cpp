/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "FunctionalAssembler.h"
#include "CutIntegrationContext.h"
#include "GlobalSystemView.h"
#include "StandardAssembler.h"
#include "Dofs/DofMap.h"
#include "Spaces/FunctionSpace.h"
#include "Elements/Element.h"
#include "Elements/ReferenceElement.h"
#include "Quadrature/QuadratureFactory.h"
#include "Quadrature/QuadratureRule.h"
#include "Geometry/MappingFactory.h"
#include "Geometry/GeometryMapping.h"
#include "Geometry/FrameGeometry.h"
#include "Assembly/MeshAccess.h"
#include "Math/Vector.h"
#include "Basis/BasisCache.h"
#include "Basis/BasisFunction.h"
#include "Core/EnvironmentNames.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace svmp {
namespace FE {
namespace assembly {

namespace {

struct InverseMappingHessian {
    std::array<AssemblyContext::Matrix3x3, 3> derivatives{};
    bool zero{false};
};

struct ContextScratch {
    std::vector<std::array<Real, 3>> cell_coords;
    std::vector<math::Vector<Real, 3>> node_coords;
    std::shared_ptr<geometry::GeometryMapping> mapping;
    ElementType mapping_type{ElementType::Unknown};
    int mapping_order{-1};

    std::vector<AssemblyContext::Point3D> quad_points;
    std::vector<Real> quad_weights;
    std::vector<AssemblyContext::Point3D> phys_points;
    std::vector<AssemblyContext::Matrix3x3> jacobians;
    std::vector<AssemblyContext::Matrix3x3> inv_jacobians;
    std::vector<Real> jac_dets;
    std::vector<Real> integration_weights;
    geometry::FaceGeometryData face_geometry;
    std::vector<InverseMappingHessian> inverse_mapping_hessians;

    std::vector<Real> basis_values;
    std::vector<AssemblyContext::Vector3D> ref_gradients;
    std::vector<AssemblyContext::Vector3D> phys_gradients;

    ElementType cached_quad_type{ElementType::Unknown};
    int cached_quad_order{-1};
    std::shared_ptr<const quadrature::QuadratureRule> cached_quad_rule;
    const basis::BasisFunction* cached_basis{nullptr};
    const quadrature::QuadratureRule* cached_basis_quad{nullptr};
    bool cached_basis_hessians{false};
    const basis::BasisCacheEntry* cached_basis_entry{nullptr};
};

ContextScratch& scratchStorage()
{
    static thread_local ContextScratch scratch;
    return scratch;
}

bool needsBasisHessians(RequiredData required)
{
    return hasFlag(required, RequiredData::BasisHessians) ||
           hasFlag(required, RequiredData::SolutionHessians) ||
           hasFlag(required, RequiredData::SolutionLaplacians);
}

void prepareInverseMappingHessians(const geometry::GeometryMapping& mapping, int dim,
                                   std::span<const AssemblyContext::Point3D> points,
                                   std::span<const AssemblyContext::Matrix3x3> inverse_jacobians,
                                   std::vector<InverseMappingHessian>& out)
{
    out.resize(points.size());
    for (std::size_t q = 0; q < points.size(); ++q) {
        const math::Vector<Real, 3> xi{points[q][0], points[q][1], points[q][2]};
        out[q].zero = detail::inverseMappingSecondDerivatives(
            inverse_jacobians[q], mapping.mapping_hessian(xi), dim, out[q].derivatives);
    }
}

void gatherVectorCoefficients(std::span<const GlobalIndex> dofs,
                              const GlobalSystemView* view,
                              std::span<const Real> raw_values,
                              std::vector<Real>& out,
                              const char* error_prefix)
{
    out.resize(dofs.size());

    if (view != nullptr) {
        for (const auto dof : dofs) {
            FE_THROW_IF(dof < 0, FEException,
                        std::string(error_prefix) + ": negative DOF index");
        }
        view->getVectorEntries(dofs, std::span<Real>(out));
        return;
    }

    for (std::size_t i = 0; i < dofs.size(); ++i) {
        const auto dof = dofs[i];
        FE_THROW_IF(dof < 0 || static_cast<std::size_t>(dof) >= raw_values.size(), FEException,
                    std::string(error_prefix) + ": solution vector too small for DOF " +
                        std::to_string(dof));
        out[i] = raw_values[static_cast<std::size_t>(dof)];
    }

    if (environment::isSet("SVMP_MONO_AUX_TRACE_DOF_GATHER")) {
        static thread_local int trace_budget = 64;
        if (trace_budget > 0) {
            Real l2 = 0.0;
            for (const auto value : out) {
                l2 += value * value;
            }
            const auto n_trace = std::min<std::size_t>(dofs.size(), 12u);
            std::fprintf(stderr,
                         "[FunctionalAssemblerDofGather] prefix='%s' view=%d raw_size=%zu n_dofs=%zu l2=%.17g",
                         error_prefix ? error_prefix : "",
                         view != nullptr ? 1 : 0,
                         raw_values.size(),
                         dofs.size(),
                         static_cast<double>(std::sqrt(l2)));
            for (std::size_t i = 0; i < n_trace; ++i) {
                std::fprintf(stderr,
                             " dof[%zu]=%lld val=%.17g",
                             i,
                             static_cast<long long>(dofs[i]),
                             static_cast<double>(out[i]));
            }
            if (dofs.size() > n_trace) {
                std::fprintf(stderr, " ...");
            }
            std::fprintf(stderr, "\n");
            --trace_budget;
        }
    }
}

std::span<const GlobalIndex> gatherDofsWithOffset(std::span<const GlobalIndex> dofs,
                                                  GlobalIndex offset,
                                                  std::vector<GlobalIndex>& scratch)
{
    if (offset == 0) {
        return dofs;
    }

    scratch.resize(dofs.size());
    for (std::size_t i = 0; i < dofs.size(); ++i) {
        scratch[i] = dofs[i] + offset;
    }
    return std::span<const GlobalIndex>(scratch.data(), scratch.size());
}

/// Whether a functional's context evaluates the primary field's solution data
/// at the points: not for a vector basis (H(div), H(curl)), which has no tables
/// there; the other fields' data are bound apart (bindFieldSolutionData).
[[nodiscard]] bool bindsPrimarySolution(const spaces::FunctionSpace& space)
{
    return !space.element().basis().is_vector_valued();
}

/// Binds the primary field's local coefficients.  A vector basis keeps its
/// coefficients only: it has no tables to evaluate them with in a functional's
/// context, and its fields enter measured forms through their own data.
void bindPrimarySolution(AssemblyContext& context,
                         const spaces::FunctionSpace& space,
                         std::span<const Real> coefficients)
{
    if (bindsPrimarySolution(space)) {
        context.setSolutionCoefficients(coefficients);
    } else {
        context.setSolutionCoefficientsOnly(coefficients);
    }
}

void prepareCellContext(AssemblyContext& context,
                        const IMeshAccess& mesh,
                        GlobalIndex cell_id,
                        const spaces::FunctionSpace& space,
                        RequiredData required_data)
{
    auto& scratch = scratchStorage();

    const ElementType cell_type = mesh.getCellType(cell_id);
    const int dim = mesh.dimension();

    const auto& element = space.getElement(cell_type, cell_id);

    std::shared_ptr<const quadrature::QuadratureRule> quad_rule = element.quadrature();
    if (!quad_rule) {
        const int quad_order = quadrature::QuadratureFactory::recommended_order(
            element.polynomial_order(), false);
        if (!scratch.cached_quad_rule ||
            scratch.cached_quad_type != cell_type ||
            scratch.cached_quad_order != quad_order) {
            scratch.cached_quad_rule = quadrature::QuadratureFactory::create(cell_type, quad_order);
            scratch.cached_quad_type = cell_type;
            scratch.cached_quad_order = quad_order;
            scratch.cached_basis_entry = nullptr;
            scratch.cached_basis_quad = nullptr;
        }
        quad_rule = scratch.cached_quad_rule;
    }

    const auto n_qpts = static_cast<LocalIndex>(quad_rule->num_points());
    const auto n_dofs = static_cast<LocalIndex>(space.dofs_per_element());
    const auto n_scalar_dofs = static_cast<LocalIndex>(element.num_dofs());
    const bool is_product = (space.space_type() == spaces::SpaceType::Product);
    if (is_product) {
        FE_CHECK_ARG(space.field_type() == FieldType::Vector,
                     "FunctionalAssembler::prepareCellContext: ProductSpace must be vector-valued");
        FE_CHECK_ARG(space.value_dimension() > 0,
                     "FunctionalAssembler::prepareCellContext: invalid ProductSpace value_dimension");
        FE_CHECK_ARG(
            n_dofs ==
                static_cast<LocalIndex>(n_scalar_dofs * static_cast<LocalIndex>(space.value_dimension())),
            "FunctionalAssembler::prepareCellContext: ProductSpace DOF count mismatch");
    } else {
        FE_CHECK_ARG(n_dofs == n_scalar_dofs,
                     "FunctionalAssembler::prepareCellContext: non-Product space DOF count mismatch");
    }
    const bool need_basis_hessians = needsBasisHessians(required_data);

    mesh.getCellCoordinates(cell_id, scratch.cell_coords);

    scratch.node_coords.resize(scratch.cell_coords.size());
    for (std::size_t i = 0; i < scratch.cell_coords.size(); ++i) {
        scratch.node_coords[i] = math::Vector<Real, 3>{
            scratch.cell_coords[i][0],
            scratch.cell_coords[i][1],
            scratch.cell_coords[i][2]};
    }

    const int geometry_order = mesh.getCellGeometryOrder(cell_id);
    if (!scratch.mapping ||
        scratch.mapping_type != cell_type ||
        scratch.mapping_order != geometry_order) {
        geometry::MappingRequest map_request;
        map_request.element_type = cell_type;
        map_request.geometry_order = geometry_order;
        map_request.use_affine = (map_request.geometry_order <= 1);
        scratch.mapping = geometry::MappingFactory::create(map_request, scratch.node_coords);
        scratch.mapping_type = cell_type;
        scratch.mapping_order = geometry_order;
    } else {
        scratch.mapping->resetNodes(scratch.node_coords);
    }
    auto& mapping = scratch.mapping;

    scratch.quad_points.resize(n_qpts);
    scratch.quad_weights.resize(n_qpts);
    scratch.phys_points.resize(n_qpts);
    scratch.jacobians.resize(n_qpts);
    scratch.inv_jacobians.resize(n_qpts);
    scratch.jac_dets.resize(n_qpts);
    scratch.integration_weights.resize(n_qpts);

    scratch.basis_values.resize(static_cast<std::size_t>(n_dofs * n_qpts));
    scratch.ref_gradients.resize(static_cast<std::size_t>(n_dofs * n_qpts));
    scratch.phys_gradients.resize(static_cast<std::size_t>(n_dofs * n_qpts));

    std::vector<AssemblyContext::Matrix3x3> ref_hessians;
    std::vector<AssemblyContext::Matrix3x3> phys_hessians;
    if (need_basis_hessians) {
        ref_hessians.resize(static_cast<std::size_t>(n_dofs * n_qpts));
        phys_hessians.resize(static_cast<std::size_t>(n_dofs * n_qpts));
    }

    const auto& quad_points = quad_rule->points();
    const auto& quad_weights = quad_rule->weights();

    const bool need_physical_points = hasFlag(required_data, RequiredData::PhysicalPoints);
    if (mapping->isAffine() && n_qpts > 0 && dim == 3) {
        const auto& qpt0 = quad_points[0];
        const math::Vector<Real, 3> xi0{qpt0[0], qpt0[1], qpt0[2]};
        const auto J = mapping->jacobian(xi0);
        const auto J_inv = geometry::scaleConditionedJacobianInverse(J);
        const Real det_J = J.determinant();
        const Real abs_det_J = std::abs(det_J);

        AssemblyContext::Matrix3x3 J_arr{};
        AssemblyContext::Matrix3x3 J_inv_arr{};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                J_arr[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = J(i, j);
                J_inv_arr[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = J_inv(i, j);
            }
        }

        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const auto& qpt = quad_points[q];
            scratch.quad_points[q] = {qpt[0], qpt[1], qpt[2]};
            scratch.quad_weights[q] = quad_weights[q];
            if (need_physical_points) {
                const math::Vector<Real, 3> xi{qpt[0], qpt[1], qpt[2]};
                const auto x_phys = mapping->map_to_physical(xi);
                scratch.phys_points[q] = {x_phys[0], x_phys[1], x_phys[2]};
            } else {
                scratch.phys_points[q] = {0.0, 0.0, 0.0};
            }
            scratch.jacobians[q] = J_arr;
            scratch.inv_jacobians[q] = J_inv_arr;
            scratch.jac_dets[q] = det_J;
            scratch.integration_weights[q] = quad_weights[q] * abs_det_J;
        }
    } else {
        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const auto& qpt = quad_points[q];
            scratch.quad_points[q] = {qpt[0], qpt[1], qpt[2]};
            scratch.quad_weights[q] = quad_weights[q];

            const math::Vector<Real, 3> xi{qpt[0], qpt[1], qpt[2]};
            if (need_physical_points) {
                const auto x_phys = mapping->map_to_physical(xi);
                scratch.phys_points[q] = {x_phys[0], x_phys[1], x_phys[2]};
            } else {
                scratch.phys_points[q] = {0.0, 0.0, 0.0};
            }

            const auto J = mapping->jacobian(xi);
            const auto J_inv = geometry::scaleConditionedJacobianInverse(J);
            const Real det_J = mapping->jacobian_determinant(xi);

            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    scratch.jacobians[q][i][j] = J(i, j);
                    scratch.inv_jacobians[q][i][j] = J_inv(i, j);
                }
            }
            scratch.jac_dets[q] = det_J;
            scratch.integration_weights[q] = quad_weights[q] * std::abs(det_J);
        }
    }

    if (need_basis_hessians) {
        prepareInverseMappingHessians(*mapping, dim, scratch.quad_points, scratch.inv_jacobians,
                                      scratch.inverse_mapping_hessians);
    }
    const auto& basis = element.basis();
    if (basis.is_vector_valued()) {
        // A functional has no test function: a vector basis (H(div), H(curl))
        // gives no scalar tables, and its fields enter through their own
        // solution data.
    } else {
        if (scratch.cached_basis_entry == nullptr ||
            scratch.cached_basis != &basis ||
            scratch.cached_basis_quad != quad_rule.get() ||
            scratch.cached_basis_hessians != need_basis_hessians) {
            scratch.cached_basis_entry = &basis::BasisCache::instance().get_or_compute(
                basis, *quad_rule, /*gradients=*/true, need_basis_hessians);
            scratch.cached_basis = &basis;
            scratch.cached_basis_quad = quad_rule.get();
            scratch.cached_basis_hessians = need_basis_hessians;
        }
        const auto& basis_cache = *scratch.cached_basis_entry;

        for (LocalIndex q = 0; q < n_qpts; ++q) {
            for (LocalIndex i = 0; i < n_dofs; ++i) {
                const LocalIndex si = is_product ? static_cast<LocalIndex>(i % n_scalar_dofs) : i;
                const std::size_t idx = static_cast<std::size_t>(i * n_qpts + q);
                const std::size_t idx_phys = static_cast<std::size_t>(q * n_dofs + i);
                const auto sisz = static_cast<std::size_t>(si);
                const auto qsz = static_cast<std::size_t>(q);
                scratch.basis_values[idx] = basis_cache.scalarValue(sisz, qsz);
                scratch.ref_gradients[idx] = {
                    basis_cache.gradientValue(sisz, 0u, qsz),
                    basis_cache.gradientValue(sisz, 1u, qsz),
                    basis_cache.gradientValue(sisz, 2u, qsz)};

                const auto& grad_ref = scratch.ref_gradients[idx];
                const auto& J_inv = scratch.inv_jacobians[q];
                AssemblyContext::Vector3D grad_phys = {0.0, 0.0, 0.0};
                for (int d1 = 0; d1 < dim; ++d1) {
                    for (int d2 = 0; d2 < dim; ++d2) {
                        grad_phys[d1] += J_inv[d2][d1] * grad_ref[d2];
                    }
                }
                scratch.phys_gradients[idx_phys] = grad_phys;

                if (need_basis_hessians) {
                    AssemblyContext::Matrix3x3 H_ref{};
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            H_ref[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] =
                                basis_cache.hessianValue(sisz,
                                                         static_cast<std::size_t>(r),
                                                         static_cast<std::size_t>(c),
                                                         qsz);
                        }
                    }
                    ref_hessians[idx] = H_ref;

                    const auto& curvature = scratch.inverse_mapping_hessians[q];
                    phys_hessians[idx] = detail::physicalBasisHessian(
                        J_inv, H_ref, grad_ref, curvature.derivatives, dim, curvature.zero);
                }
            }
        }
    }

    context.reserve(n_dofs, n_qpts, dim);
    context.configure(cell_id, space, space, required_data);
    context.setCellDomainId(mesh.getCellDomainId(cell_id));
    context.setQuadratureData(scratch.quad_points, scratch.quad_weights);
    context.setPhysicalPoints(scratch.phys_points);
    context.setJacobianData(scratch.jacobians, scratch.inv_jacobians, scratch.jac_dets);
    context.setIntegrationWeights(scratch.integration_weights);
    if (!basis.is_vector_valued()) {
        context.setTestBasisData(n_dofs, scratch.basis_values, scratch.ref_gradients);
        context.setPhysicalGradients(scratch.phys_gradients, scratch.phys_gradients);

        if (need_basis_hessians) {
            context.setTestBasisHessians(n_dofs, ref_hessians);
            context.setPhysicalHessians(phys_hessians, phys_hessians);
        }
    }

    if (hasFlag(required_data, RequiredData::EntityMeasures)) {
        Real cell_volume = 0.0;
        for (LocalIndex q = 0; q < n_qpts; ++q) {
            cell_volume += scratch.integration_weights[static_cast<std::size_t>(q)];
        }

        Real h = 0.0;
        for (std::size_t a = 0; a < scratch.node_coords.size(); ++a) {
            for (std::size_t b = a + 1; b < scratch.node_coords.size(); ++b) {
                const Real dx = scratch.node_coords[a][0] - scratch.node_coords[b][0];
                const Real dy = scratch.node_coords[a][1] - scratch.node_coords[b][1];
                const Real dz = scratch.node_coords[a][2] - scratch.node_coords[b][2];
                const Real dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (dist > h) h = dist;
            }
        }

        context.setEntityMeasures(h, cell_volume, /*facet_area=*/0.0);
    }

    // The explicit reference and current frames of the cell (the reference
    // and current coordinates, their Jacobians and measures), as
    // StandardAssembler prepares them for ordinary cells.
    const bool need_reference =
        hasFlag(required_data, RequiredData::ReferencePhysicalPoints) ||
        hasFlag(required_data, RequiredData::ReferenceJacobians) ||
        hasFlag(required_data, RequiredData::ReferenceMeasures) ||
        hasFlag(required_data, RequiredData::ConfigurationTransforms);
    const bool need_current =
        hasFlag(required_data, RequiredData::CurrentPhysicalPoints) ||
        hasFlag(required_data, RequiredData::CurrentJacobians) ||
        hasFlag(required_data, RequiredData::CurrentMeasures) ||
        hasFlag(required_data, RequiredData::ConfigurationTransforms);
    if (!need_reference && !need_current && !hasFlag(required_data, RequiredData::SurfaceJacobians)) {
        return;
    }
    const auto evaluate_frame = [&](CoordinateFrame frame) {
        FE_THROW_IF(!mesh.supportsCoordinateFrame(frame), FEException,
                    "FunctionalAssembler::prepareCellContext: mesh adapter cannot provide the requested "
                    "coordinate frame");
        std::vector<std::array<Real, 3>> coordinates;
        mesh.getCellCoordinates(cell_id, frame, coordinates);
        return geometry::evaluateCellFrame(cell_type, *quad_rule, coordinates);
    };
    std::optional<geometry::FrameGeometryData> reference_frame;
    std::optional<geometry::FrameGeometryData> current_frame;
    if (need_reference) {
        reference_frame.emplace(evaluate_frame(CoordinateFrame::Reference));
        context.setReferenceGeometry(reference_frame->points, reference_frame->jacobians,
                                     reference_frame->inverse_jacobians, reference_frame->measures);
    }
    if (need_current) {
        current_frame.emplace(evaluate_frame(CoordinateFrame::Current));
        context.setCurrentGeometry(current_frame->points, current_frame->jacobians,
                                   current_frame->inverse_jacobians, current_frame->measures);
    }
    if (hasFlag(required_data, RequiredData::ConfigurationTransforms)) {
        std::vector<AssemblyContext::Matrix3x3> transforms(static_cast<std::size_t>(n_qpts));
        for (LocalIndex q = 0; q < n_qpts; ++q) {
            transforms[static_cast<std::size_t>(q)] = geometry::configurationTransform(
                current_frame->jacobians[static_cast<std::size_t>(q)],
                reference_frame->inverse_jacobians[static_cast<std::size_t>(q)]);
        }
        context.setConfigurationTransforms(transforms);
    }
    if (hasFlag(required_data, RequiredData::SurfaceJacobians)) {
        if (current_frame.has_value()) {
            context.setSurfaceJacobians(current_frame->jacobians);
        } else if (reference_frame.has_value()) {
            context.setSurfaceJacobians(reference_frame->jacobians);
        } else {
            context.setSurfaceJacobians(scratch.jacobians);
        }
    }
}

void prepareBoundaryFaceContext(AssemblyContext& context,
                                const IMeshAccess& mesh,
                                GlobalIndex face_id,
                                GlobalIndex cell_id,
                                LocalIndex local_face_id,
                                const spaces::FunctionSpace& space,
                                RequiredData required_data)
{
    auto& scratch = scratchStorage();

    const ElementType cell_type = mesh.getCellType(cell_id);
    const int dim = mesh.dimension();

    const auto& element = space.getElement(cell_type, cell_id);

    const auto n_dofs = static_cast<LocalIndex>(space.dofs_per_element());
    const auto n_scalar_dofs = static_cast<LocalIndex>(element.num_dofs());
    const bool is_product = (space.space_type() == spaces::SpaceType::Product);
    if (is_product) {
        FE_CHECK_ARG(space.field_type() == FieldType::Vector,
                     "FunctionalAssembler::prepareBoundaryFaceContext: ProductSpace must be vector-valued");
        FE_CHECK_ARG(space.value_dimension() > 0,
                     "FunctionalAssembler::prepareBoundaryFaceContext: invalid ProductSpace value_dimension");
        FE_CHECK_ARG(
            n_dofs ==
                static_cast<LocalIndex>(n_scalar_dofs * static_cast<LocalIndex>(space.value_dimension())),
            "FunctionalAssembler::prepareBoundaryFaceContext: ProductSpace DOF count mismatch");
    } else {
        FE_CHECK_ARG(n_dofs == n_scalar_dofs,
                     "FunctionalAssembler::prepareBoundaryFaceContext: non-Product space DOF count mismatch");
    }
    const bool need_basis_hessians = needsBasisHessians(required_data);
    const bool need_reference_face =
        hasFlag(required_data, RequiredData::ReferencePhysicalPoints) ||
        hasFlag(required_data, RequiredData::ReferenceJacobians) ||
        hasFlag(required_data, RequiredData::ReferenceMeasures) ||
        hasFlag(required_data, RequiredData::ReferenceNormals) ||
        hasFlag(required_data, RequiredData::ConfigurationTransforms);
    const bool need_current_face =
        hasFlag(required_data, RequiredData::CurrentPhysicalPoints) ||
        hasFlag(required_data, RequiredData::CurrentJacobians) ||
        hasFlag(required_data, RequiredData::CurrentMeasures) ||
        hasFlag(required_data, RequiredData::CurrentNormals) ||
        hasFlag(required_data, RequiredData::ConfigurationTransforms);
    const bool need_surface_jacobians =
        hasFlag(required_data, RequiredData::SurfaceJacobians);

    elements::ReferenceElement ref = elements::ReferenceElement::create(cell_type);
    const auto& face_nodes = ref.face_nodes(static_cast<std::size_t>(local_face_id));

    ElementType face_type = ElementType::Unknown;
    switch (face_nodes.size()) {
        case 2: face_type = ElementType::Line2; break;
        case 3: face_type = ElementType::Triangle3; break;
        case 4: face_type = ElementType::Quad4; break;
        default:
            throw std::runtime_error("FunctionalAssembler::prepareBoundaryFaceContext: unsupported face topology");
    }

    const int quad_order = quadrature::QuadratureFactory::recommended_order(
        element.polynomial_order(), false);
    auto quad_rule = quadrature::QuadratureFactory::create(face_type, quad_order);

    const auto n_qpts = static_cast<LocalIndex>(quad_rule->num_points());

    mesh.getCellCoordinates(cell_id, scratch.cell_coords);
    const auto node_coords = geometry::toGeometryNodes(scratch.cell_coords);
    geometry::MappingRequest map_request;
    map_request.element_type = cell_type;
    map_request.geometry_order = mesh.getCellGeometryOrder(cell_id);
    map_request.use_affine = (map_request.geometry_order <= 1);
    const auto mapping = geometry::MappingFactory::create(map_request, node_coords);

    auto& face = scratch.face_geometry;
    geometry::evaluateFaceFrameInto(
        face, *mapping, cell_type, local_face_id, face_type, *quad_rule, {},
        need_surface_jacobians && !need_reference_face && !need_current_face,
        /*compute_mean_curvatures=*/false);
    const auto& cell = face.cell_geometry;
    scratch.integration_weights.resize(n_qpts);
    for (LocalIndex q = 0; q < n_qpts; ++q) {
        scratch.integration_weights[q] = quad_rule->weight(q) * face.surface_measures[q];
    }

    scratch.basis_values.resize(static_cast<std::size_t>(n_dofs * n_qpts));
    scratch.ref_gradients.resize(static_cast<std::size_t>(n_dofs * n_qpts));
    scratch.phys_gradients.resize(static_cast<std::size_t>(n_dofs * n_qpts));

    std::vector<basis::Hessian> hessians_at_pt;
    std::vector<AssemblyContext::Matrix3x3> ref_hessians;
    std::vector<AssemblyContext::Matrix3x3> phys_hessians;
    if (need_basis_hessians) {
        ref_hessians.resize(static_cast<std::size_t>(n_dofs * n_qpts));
        phys_hessians.resize(static_cast<std::size_t>(n_dofs * n_qpts));
    }

    if (need_basis_hessians) {
        prepareInverseMappingHessians(*mapping, dim, face.cell_reference_points, cell.inverse_jacobians,
                                      scratch.inverse_mapping_hessians);
    }
    const auto& basis = element.basis();
    std::vector<Real> values_at_pt;
    std::vector<basis::Gradient> gradients_at_pt;

    // A vector basis (H(div), H(curl)) has no scalar tables: its fields enter
    // through their own solution data, as in prepareCellContext.
    if (!basis.is_vector_valued()) {
        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const math::Vector<Real, 3> xi{
                face.cell_reference_points[q][0],
                face.cell_reference_points[q][1],
                face.cell_reference_points[q][2]};

            const auto& J_inv = cell.inverse_jacobians[q];

            basis.evaluate_values(xi, values_at_pt);
            basis.evaluate_gradients(xi, gradients_at_pt);
            if (need_basis_hessians) {
                basis.evaluate_hessians(xi, hessians_at_pt);
            }

            for (LocalIndex i = 0; i < n_dofs; ++i) {
                const LocalIndex si = is_product ? static_cast<LocalIndex>(i % n_scalar_dofs) : i;
                const std::size_t idx = static_cast<std::size_t>(i * n_qpts + q);
                const std::size_t idx_phys = static_cast<std::size_t>(q * n_dofs + i);
                scratch.basis_values[idx] = values_at_pt[static_cast<std::size_t>(si)];
                scratch.ref_gradients[idx] = {
                    gradients_at_pt[static_cast<std::size_t>(si)][0],
                    gradients_at_pt[static_cast<std::size_t>(si)][1],
                    gradients_at_pt[static_cast<std::size_t>(si)][2]};

                const auto& grad_ref = scratch.ref_gradients[idx];
                AssemblyContext::Vector3D grad_phys = {0.0, 0.0, 0.0};
                for (int d1 = 0; d1 < dim; ++d1) {
                    for (int d2 = 0; d2 < dim; ++d2) {
                        grad_phys[d1] += J_inv[d2][d1] * grad_ref[d2];
                    }
                }
                scratch.phys_gradients[idx_phys] = grad_phys;

                if (need_basis_hessians) {
                    AssemblyContext::Matrix3x3 H_ref{};
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            H_ref[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] =
                                hessians_at_pt[static_cast<std::size_t>(si)](
                                    static_cast<std::size_t>(r), static_cast<std::size_t>(c));
                        }
                    }
                    ref_hessians[idx] = H_ref;

                    const auto& curvature = scratch.inverse_mapping_hessians[q];
                    phys_hessians[idx] = detail::physicalBasisHessian(
                        J_inv, H_ref, grad_ref, curvature.derivatives, dim, curvature.zero);
                }
            }
        }
    }

    const auto evaluate_frame =
        [&](CoordinateFrame frame,
            bool compute_surface_jacobians,
            bool compute_mean_curvatures) {
            FE_THROW_IF(
                !mesh.supportsCoordinateFrame(frame),
                FEException,
                "FunctionalAssembler::prepareBoundaryFaceContext: mesh adapter "
                "cannot provide the requested coordinate frame");
            std::vector<std::array<Real, 3>> coordinates;
            mesh.getCellCoordinates(cell_id, frame, coordinates);
            return geometry::evaluateFaceFrame(
                cell_type,
                local_face_id,
                face_type,
                *quad_rule,
                coordinates,
                {},
                compute_surface_jacobians,
                compute_mean_curvatures);
        };

    std::optional<geometry::FaceGeometryData> reference_geometry;
    std::optional<geometry::FaceGeometryData> current_geometry;
    if (need_reference_face) {
        reference_geometry.emplace(evaluate_frame(
            CoordinateFrame::Reference,
            need_surface_jacobians && !need_current_face,
            /*compute_mean_curvatures=*/false));
    }
    if (need_current_face) {
        current_geometry.emplace(evaluate_frame(
            CoordinateFrame::Current,
            need_surface_jacobians,
            hasFlag(required_data, RequiredData::CurrentNormals)));
    }

    context.reserve(n_dofs, n_qpts, dim);
    context.configureFace(face_id, cell_id, local_face_id, space, space, required_data, ContextType::BoundaryFace);
    context.setCellDomainId(mesh.getCellDomainId(cell_id));
    context.setQuadratureData(face.cell_reference_points, quad_rule->weights());
    context.setPhysicalPoints(cell.points);
    context.setJacobianData(cell.jacobians, cell.inverse_jacobians, cell.jacobian_determinants);
    context.setIntegrationWeights(scratch.integration_weights);
    if (!basis.is_vector_valued()) {
        context.setTestBasisData(n_dofs, scratch.basis_values, scratch.ref_gradients);
        context.setPhysicalGradients(scratch.phys_gradients, scratch.phys_gradients);
    }
    context.setNormals(face.normals);

    if (reference_geometry.has_value()) {
        const auto& frame = *reference_geometry;
        context.setReferenceGeometry(
            frame.cell_geometry.points,
            frame.cell_geometry.jacobians,
            frame.cell_geometry.inverse_jacobians,
            frame.surface_measures);
        if (hasFlag(required_data, RequiredData::ReferenceNormals)) {
            context.setReferenceNormals(frame.normals);
        }
    }
    if (current_geometry.has_value()) {
        const auto& frame = *current_geometry;
        context.setCurrentGeometry(
            frame.cell_geometry.points,
            frame.cell_geometry.jacobians,
            frame.cell_geometry.inverse_jacobians,
            frame.surface_measures);
        if (hasFlag(required_data, RequiredData::CurrentNormals)) {
            context.setCurrentNormals(frame.normals);
            context.setCurrentMeanCurvatures(frame.mean_curvatures);
        }
    }
    if (need_surface_jacobians) {
        if (current_geometry.has_value()) {
            context.setSurfaceJacobians(
                current_geometry->surface_jacobians);
        } else if (reference_geometry.has_value()) {
            context.setSurfaceJacobians(
                reference_geometry->surface_jacobians);
        } else {
            context.setSurfaceJacobians(face.surface_jacobians);
        }
    }
    if (hasFlag(required_data, RequiredData::ConfigurationTransforms)) {
        FE_CHECK_NOT_NULL(
            reference_geometry.has_value() ? &*reference_geometry : nullptr,
            "FunctionalAssembler::prepareBoundaryFaceContext: reference geometry");
        FE_CHECK_NOT_NULL(
            current_geometry.has_value() ? &*current_geometry : nullptr,
            "FunctionalAssembler::prepareBoundaryFaceContext: current geometry");
        std::vector<AssemblyContext::Matrix3x3> transforms(
            static_cast<std::size_t>(n_qpts));
        for (LocalIndex q = 0; q < n_qpts; ++q) {
            transforms[static_cast<std::size_t>(q)] =
                geometry::configurationTransform(
                    current_geometry->cell_geometry.jacobians[
                        static_cast<std::size_t>(q)],
                    reference_geometry->cell_geometry.inverse_jacobians[
                        static_cast<std::size_t>(q)]);
        }
        context.setConfigurationTransforms(transforms);
    }

    if (need_basis_hessians && !basis.is_vector_valued()) {
        context.setTestBasisHessians(n_dofs, ref_hessians);
        context.setPhysicalHessians(phys_hessians, phys_hessians);
    }

    if (hasFlag(required_data, RequiredData::EntityMeasures)) {
        Real facet_area = 0.0;
        for (LocalIndex q = 0; q < n_qpts; ++q) {
            facet_area += scratch.integration_weights[static_cast<std::size_t>(q)];
        }

        Real h = 0.0;
        for (std::size_t a = 0; a < node_coords.size(); ++a) {
            for (std::size_t b = a + 1; b < node_coords.size(); ++b) {
                const Real dx = node_coords[a][0] - node_coords[b][0];
                const Real dy = node_coords[a][1] - node_coords[b][1];
                const Real dz = node_coords[a][2] - node_coords[b][2];
                const Real dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (dist > h) h = dist;
            }
        }
        context.setEntityMeasures(h, /*cell_volume=*/0.0, facet_area);
    }
}

/// What several functional kernels read on one prepared context.
struct KernelRequirements {
    RequiredData data{RequiredData::None};
    std::vector<FieldRequirement> fields{};
};

/**
 * The union of the requirements of @p kernels: their required data, and one
 * field requirement per field, in the order the fields first appear, with
 * the union of its data.  A field that the kernels request on different
 * traces is requested on both.
 */
[[nodiscard]] KernelRequirements requirementsOf(std::span<FunctionalKernel* const> kernels, const char* where)
{
    KernelRequirements out;
    for (auto* kernel : kernels) {
        FE_CHECK_NOT_NULL(kernel, where);
        out.data |= kernel->getRequiredData();
        for (const auto& fr : kernel->fieldRequirements()) {
            auto it = std::find_if(out.fields.begin(), out.fields.end(),
                                   [&](const FieldRequirement& existing) {
                                       return existing.field == fr.field;
                                   });
            if (it == out.fields.end()) {
                out.fields.push_back(fr);
            } else {
                it->required |= fr.required;
                if (it->interface_side != fr.interface_side) {
                    it->interface_side = FieldEvaluationSide::Both;
                }
            }
        }
    }
    return out;
}

/**
 * Accumulates cell or facet quadrature of several functional kernels on the
 * same contexts as an assembled form: every kernel, in order, on the one
 * context prepared for the union of their requirements, each into its own
 * compensated total.  On interface rules every kernel reads one trace or
 * every kernel reads both.  No algebraic entries are emitted.
 */
class RuleFunctionalAdapter final : public AssemblyKernel {
public:
    enum class Rules : std::uint8_t {
        Volume,
        GeneratedInterface,
        FittedInterface
    };

    RuleFunctionalAdapter(std::span<FunctionalKernel* const> kernels, Rules rules)
        : kernels_(kernels)
        , rules_(rules)
        , requirements_(requirementsOf(kernels, "FunctionalAssembler: kernel of a rule pass"))
        , reads_plus_(readsBothTraces(kernels, rules))
        , totals_(kernels.size())
    {
    }

    [[nodiscard]] RequiredData getRequiredData() const noexcept override
    {
        return requirements_.data;
    }

    [[nodiscard]] std::vector<FieldRequirement>
    fieldRequirements() const override
    {
        return requirements_.fields;
    }

    [[nodiscard]] bool hasCell() const noexcept override
    {
        return rules_ == Rules::Volume;
    }
    [[nodiscard]] bool hasBoundaryFace() const noexcept override
    {
        return rules_ != Rules::Volume;
    }
    [[nodiscard]] bool hasSingleSidedInterfaceFace() const noexcept override
    {
        return rules_ != Rules::Volume;
    }

    [[nodiscard]] bool hasInterfaceFace() const noexcept override
    {
        return rules_ == Rules::FittedInterface || reads_plus_;
    }
    [[nodiscard]] bool requiresTwoSidedInterfaceFace() const noexcept override { return reads_plus_; }

    void computeCell(const AssemblyContext& context,
                     KernelOutput& output) override
    {
        if (rules_ != Rules::Volume) {
            output.reserve(0, 0, false, false);
            return;
        }
        for (std::size_t k = 0; k < kernels_.size(); ++k) {
            totals_[k].add(kernels_[k]->evaluateCellTotal(context));
        }
        output.reserve(context.numTestDofs(),
                       context.numTrialDofs(),
                       false,
                       false);
    }

    void computeBoundaryFace(const AssemblyContext& context,
                             int marker,
                             KernelOutput& output) override
    {
        for (std::size_t k = 0; k < kernels_.size(); ++k) {
            totals_[k].add(kernels_[k]->evaluateBoundaryFaceTotal(context, marker));
        }
        output.reserve(context.numTestDofs(),
                       context.numTrialDofs(),
                       false,
                       false);
    }

    void computeInterfaceFace(const AssemblyContext& minus, const AssemblyContext& plus, int marker,
                              KernelOutput& mm, KernelOutput& pp, KernelOutput& mp, KernelOutput& pm) override
    {
        for (std::size_t k = 0; k < kernels_.size(); ++k) {
            totals_[k].add(kernels_[k]->evaluateInterfaceFaceTotal(minus, plus, marker));
        }
        for (auto* output : {&mm, &pp, &mp, &pm}) output->reserve(0, 0, false, false);
    }

    /// The total of kernel @p k.
    [[nodiscard]] Real value(std::size_t k) const noexcept { return totals_[k].get(); }

    /// Whether @p kernels read both traces of interface rules; kernels that
    /// differ in this are refused (the caller passes them apart).
    [[nodiscard]] static bool readsBothTraces(std::span<FunctionalKernel* const> kernels, Rules rules)
    {
        if (rules == Rules::Volume || kernels.empty()) {
            return false;
        }
        const bool both = kernels.front()->requiresTwoSidedInterfaceFace();
        for (const auto* kernel : kernels) {
            FE_THROW_IF(kernel->requiresTwoSidedInterfaceFace() != both, InvalidArgumentException,
                        "FunctionalAssembler: the kernels of one pass of interface rules must all read one trace or "
                        "all read both");
        }
        return both;
    }

private:
    std::span<FunctionalKernel* const> kernels_;
    Rules rules_;
    KernelRequirements requirements_;
    bool reads_plus_;
    std::vector<FunctionalAssembler::KahanAccumulator> totals_;
};

} // namespace

// ============================================================================
// Construction
// ============================================================================

FunctionalAssembler::FunctionalAssembler()
    : options_{}
{
}

FunctionalAssembler::FunctionalAssembler(const FunctionalAssemblyOptions& options)
    : options_(options)
{
}

FunctionalAssembler::~FunctionalAssembler() = default;

FunctionalAssembler::FunctionalAssembler(FunctionalAssembler&& other) noexcept = default;

FunctionalAssembler& FunctionalAssembler::operator=(FunctionalAssembler&& other) noexcept = default;

// ============================================================================
// Configuration
// ============================================================================

void FunctionalAssembler::setMesh(const IMeshAccess& mesh)
{
    mesh_ = &mesh;
#if FE_HAS_MPI
    communicator_ = MPI_COMM_NULL;
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH && defined(MESH_HAS_MPI)
    if (const auto* native_mesh = dynamic_cast<const MeshAccess*>(&mesh)) {
        communicator_ = native_mesh->communicator();
    }
#endif
#endif
}

void FunctionalAssembler::setDofMap(const dofs::DofMap& dof_map)
{
    dof_map_ = &dof_map;
}

void FunctionalAssembler::setSpace(const spaces::FunctionSpace& space)
{
    space_ = &space;
}

void FunctionalAssembler::setPrimaryField(FieldId field) noexcept
{
    primary_field_ = field;
}

void FunctionalAssembler::registerFieldBinding(const FieldSolutionBinding& binding)
{
    FE_THROW_IF(binding.field == INVALID_FIELD_ID, InvalidArgumentException,
                "FunctionalAssembler::registerFieldBinding: invalid field ID");
    FE_CHECK_NOT_NULL(binding.space, "FunctionalAssembler::registerFieldBinding: space");

    // Replace existing binding for the same field, or add new
    for (auto& existing : field_bindings_) {
        if (existing.field == binding.field) {
            existing = binding;
            return;
        }
    }
    field_bindings_.push_back(binding);
}

void FunctionalAssembler::setDofPerNode(int dof_per_node) noexcept
{
    dof_per_node_ = dof_per_node;
}

void FunctionalAssembler::clearFieldBindings() noexcept
{
    field_bindings_.clear();
    dof_per_node_ = 0;
}

void FunctionalAssembler::setSolution(std::span<const Real> solution)
{
    solution_.assign(solution.begin(), solution.end());
    solution_view_ = nullptr;
}

void FunctionalAssembler::setPrimaryFieldDofOffset(GlobalIndex offset) noexcept
{
    primary_field_dof_offset_ = offset;
}

void FunctionalAssembler::setSolutionView(const GlobalSystemView* solution_view) noexcept
{
    solution_view_ = solution_view;
}

void FunctionalAssembler::setPreviousSolution(std::span<const Real> solution)
{
    setPreviousSolutionK(1, solution);
}

void FunctionalAssembler::setPreviousSolution2(std::span<const Real> solution)
{
    setPreviousSolutionK(2, solution);
}

void FunctionalAssembler::setPreviousSolutionK(int k, std::span<const Real> solution)
{
    FE_THROW_IF(k <= 0, InvalidArgumentException,
                "FunctionalAssembler::setPreviousSolutionK: k must be >= 1");
    if (previous_solutions_.size() < static_cast<std::size_t>(k)) {
        previous_solutions_.resize(static_cast<std::size_t>(k));
    }
    previous_solutions_[static_cast<std::size_t>(k - 1)].assign(solution.begin(), solution.end());

    if (previous_solution_views_.size() < static_cast<std::size_t>(k)) {
        previous_solution_views_.resize(static_cast<std::size_t>(k), nullptr);
    }
    previous_solution_views_[static_cast<std::size_t>(k - 1)] = nullptr;
}

void FunctionalAssembler::setPreviousSolutionView(const GlobalSystemView* solution_view) noexcept
{
    setPreviousSolutionViewK(1, solution_view);
}

void FunctionalAssembler::setPreviousSolution2View(const GlobalSystemView* solution_view) noexcept
{
    setPreviousSolutionViewK(2, solution_view);
}

void FunctionalAssembler::setPreviousSolutionViewK(int k, const GlobalSystemView* solution_view)
{
    FE_THROW_IF(k <= 0, InvalidArgumentException,
                "FunctionalAssembler::setPreviousSolutionViewK: k must be >= 1");
    if (previous_solution_views_.size() < static_cast<std::size_t>(k)) {
        previous_solution_views_.resize(static_cast<std::size_t>(k), nullptr);
    }
    previous_solution_views_[static_cast<std::size_t>(k - 1)] = solution_view;

    if (previous_solutions_.size() < static_cast<std::size_t>(k)) {
        previous_solutions_.resize(static_cast<std::size_t>(k));
    }
}

const FieldSolutionBinding* FunctionalAssembler::findFieldBinding(FieldId field) const noexcept
{
    for (const auto& binding : field_bindings_) {
        if (binding.field == field) {
            return &binding;
        }
    }
    return nullptr;
}

bool FunctionalAssembler::usesComponentBlockedFieldOrdering(
    const FieldSolutionBinding& binding) const noexcept
{
    return binding.field_type == FieldType::Vector &&
           binding.space != nullptr &&
           binding.space->space_type() == spaces::SpaceType::Product;
}

void FunctionalAssembler::gatherFieldCoefficients(GlobalIndex cell_id,
                                                  const FieldSolutionBinding& binding,
                                                  const GlobalSystemView* view,
                                                  std::span<const Real> raw_values,
                                                  std::vector<Real>& out,
                                                  const char* error_prefix)
{
    FE_CHECK_NOT_NULL(dof_map_, "FunctionalAssembler::gatherFieldCoefficients: dof_map");
    FE_CHECK_NOT_NULL(binding.space,
                      "FunctionalAssembler::gatherFieldCoefficients: field binding space");

    const auto all_dofs = dof_map_->getCellDofs(cell_id);
    const int dpn = dof_per_node_;
    const bool block_mode = (dpn == 0);
    const auto field_dof_count = binding.space->dofs_per_element(cell_id);

    FE_THROW_IF(field_dof_count == 0, InvalidArgumentException,
                "FunctionalAssembler::gatherFieldCoefficients: empty field DOF count");

    std::vector<GlobalIndex> field_dofs(field_dof_count);

    if (block_mode && binding.field_global_size > 0) {
        const GlobalIndex field_begin = binding.dof_offset;
        const GlobalIndex field_end = binding.dof_offset + binding.field_global_size;
        std::size_t count = 0;
        for (const auto dof : all_dofs) {
            if (dof >= field_begin && dof < field_end) {
                FE_THROW_IF(count >= field_dofs.size(), FEException,
                            std::string(error_prefix) +
                                ": monolithic field range gather overflow");
                field_dofs[count++] = dof;
            }
        }
        FE_THROW_IF(count != field_dofs.size(), FEException,
                    std::string(error_prefix) +
                        ": monolithic field range gather size mismatch");
        gatherVectorCoefficients(field_dofs, view, raw_values, out, error_prefix);
        return;
    }

    if (binding.dof_map != nullptr) {
        const auto field_local_dofs = binding.dof_map->getCellDofs(cell_id);
        FE_THROW_IF(field_local_dofs.size() != field_dof_count, FEException,
                    std::string(error_prefix) + ": field-local DOF count mismatch");
        for (std::size_t i = 0; i < field_local_dofs.size(); ++i) {
            field_dofs[i] = field_local_dofs[i] + binding.dof_offset;
        }
        gatherVectorCoefficients(field_dofs, view, raw_values, out, error_prefix);
        return;
    }

    if (block_mode) {
        const auto start = static_cast<std::size_t>(binding.component_offset);
        const auto end = start + field_dof_count;
        FE_THROW_IF(end > all_dofs.size(), FEException,
                    std::string(error_prefix) + ": block field DOF slice out of bounds");
        std::copy(all_dofs.begin() + static_cast<std::ptrdiff_t>(start),
                  all_dofs.begin() + static_cast<std::ptrdiff_t>(end),
                  field_dofs.begin());
        gatherVectorCoefficients(field_dofs, view, raw_values, out, error_prefix);
        return;
    }

    FE_THROW_IF(dpn < 0, InvalidArgumentException,
                "FunctionalAssembler::gatherFieldCoefficients: dof_per_node must be >= 0");

    if (usesComponentBlockedFieldOrdering(binding)) {
        const int n_comp = std::max(binding.n_components, 1);
        FE_THROW_IF((field_dof_count % static_cast<std::size_t>(n_comp)) != 0,
                    InvalidArgumentException,
                    "FunctionalAssembler::gatherFieldCoefficients: ProductSpace DOFs not divisible by component count");

        const auto scalar_dofs_per_component =
            field_dof_count / static_cast<std::size_t>(n_comp);
        for (int comp = 0; comp < n_comp; ++comp) {
            for (std::size_t j = 0; j < scalar_dofs_per_component; ++j) {
                const auto mono_idx =
                    static_cast<std::size_t>(j) * static_cast<std::size_t>(dpn) +
                    static_cast<std::size_t>(binding.component_offset + comp);
                FE_THROW_IF(mono_idx >= all_dofs.size(), FEException,
                            std::string(error_prefix) +
                                ": interleaved ProductSpace DOF index out of bounds");
                field_dofs[static_cast<std::size_t>(comp) * scalar_dofs_per_component + j] =
                    all_dofs[mono_idx];
            }
        }
        gatherVectorCoefficients(field_dofs, view, raw_values, out, error_prefix);
        return;
    }

    const int n_comp = std::max(binding.n_components, 1);
    FE_THROW_IF((field_dof_count % static_cast<std::size_t>(n_comp)) != 0,
                InvalidArgumentException,
                "FunctionalAssembler::gatherFieldCoefficients: field DOFs not divisible by component count");

    const auto nodes_per_component = field_dof_count / static_cast<std::size_t>(n_comp);
    for (std::size_t node = 0; node < nodes_per_component; ++node) {
        for (int comp = 0; comp < n_comp; ++comp) {
            const auto mono_idx =
                node * static_cast<std::size_t>(dpn) +
                static_cast<std::size_t>(binding.component_offset + comp);
            FE_THROW_IF(mono_idx >= all_dofs.size(), FEException,
                        std::string(error_prefix) + ": interleaved field DOF index out of bounds");
            field_dofs[node * static_cast<std::size_t>(n_comp) + static_cast<std::size_t>(comp)] =
                all_dofs[mono_idx];
        }
    }

    gatherVectorCoefficients(field_dofs, view, raw_values, out, error_prefix);
}

void FunctionalAssembler::gatherPrimaryFieldCoefficients(GlobalIndex cell_id,
                                                         const GlobalSystemView* view,
                                                         std::span<const Real> raw_values,
                                                         std::vector<Real>& out,
                                                         const char* error_prefix)
{
    const auto* binding = findFieldBinding(primary_field_);
    if (binding == nullptr) {
        const auto dofs = gatherDofsWithOffset(dof_map_->getCellDofs(cell_id),
                                               primary_field_dof_offset_,
                                               cell_dofs_);
        gatherVectorCoefficients(dofs, view, raw_values, out, error_prefix);
        return;
    }

    gatherFieldCoefficients(cell_id, *binding, view, raw_values, out, error_prefix);
}

void FunctionalAssembler::setTimeIntegrationContext(const TimeIntegrationContext* ctx) noexcept
{
    time_integration_ = ctx;
}

void FunctionalAssembler::setTime(Real time) noexcept
{
    time_ = time;
}

void FunctionalAssembler::setTimeStep(Real dt) noexcept
{
    dt_ = dt;
}

void FunctionalAssembler::setRealParameterGetter(
    const std::function<std::optional<Real>(std::string_view)>* get_real_param) noexcept
{
    get_real_param_ = get_real_param;
}

void FunctionalAssembler::setParameterGetter(
    const std::function<std::optional<params::Value>(std::string_view)>* get_param) noexcept
{
    get_param_ = get_param;
}

void FunctionalAssembler::setUserData(const void* user_data) noexcept
{
    user_data_ = user_data;
}

void FunctionalAssembler::setJITConstants(std::span<const Real> constants) noexcept
{
    setSystemJITConstants(constants, 0);
}

void FunctionalAssembler::setSystemJITConstants(std::span<const Real> constants,
                                                std::size_t positional_aliases) noexcept
{
    jit_constants_ = constants;
    jit_positional_aliases_ = positional_aliases;
}

void FunctionalAssembler::setCoupledValues(std::span<const Real> integrals,
                                          std::span<const Real> aux_state) noexcept
{
    coupled_integrals_ = integrals;
    coupled_aux_state_ = aux_state;
    auxiliary_inputs_ = integrals;
    auxiliary_state_ = aux_state;
}

void FunctionalAssembler::setAuxiliaryValues(std::span<const Real> inputs,
                                             std::span<const Real> state,
                                             std::span<const Real> outputs) noexcept
{
    auxiliary_inputs_ = inputs;
    auxiliary_state_ = state;
    auxiliary_outputs_ = outputs;
    if (coupled_integrals_.empty()) {
        coupled_integrals_ = inputs;
    }
    if (coupled_aux_state_.empty()) {
        coupled_aux_state_ = state;
    }
}

void FunctionalAssembler::setAuxiliaryOutputBindings(
    std::span<const AuxiliaryOutputBinding> bindings) noexcept
{
    auxiliary_output_bindings_ = bindings;
}

void FunctionalAssembler::setHistoryWeights(std::span<const Real> weights) noexcept
{
    history_weights_ = weights;
}

void FunctionalAssembler::setRuleBridge(StandardAssembler* bridge) noexcept
{
    rule_bridge_ = bridge;
}

void FunctionalAssembler::bindFieldSolutionData(AssemblyContext& context,
                                                std::span<const FieldRequirement> reqs)
{
    context.clearFieldSolutionData();
    if (reqs.empty()) {
        return;
    }

    const auto n_qpts = context.numQuadraturePoints();

    // Scratch vectors (reused across fields)
    std::vector<Real> scalar_values;
    std::vector<AssemblyContext::Vector3D> scalar_gradients;
    std::vector<AssemblyContext::Matrix3x3> scalar_hessians;
    std::vector<Real> scalar_laplacians;

    std::vector<AssemblyContext::Vector3D> vector_values;
    std::vector<AssemblyContext::Matrix3x3> vector_jacobians;
    std::vector<AssemblyContext::Matrix3x3> vector_component_hessians;
    std::vector<Real> vector_component_laplacians;

    for (const auto& fr : reqs) {
        // --- Primary field: copy from already-prepared context ---
        if (fr.field == primary_field_) {
            FE_CHECK_NOT_NULL(space_, "FunctionalAssembler::bindFieldSolutionData: space");
            const auto field_type = space_->field_type();

            if (field_type == FieldType::Scalar) {
                scalar_values.resize(static_cast<std::size_t>(n_qpts));
                for (LocalIndex q = 0; q < n_qpts; ++q) {
                    scalar_values[static_cast<std::size_t>(q)] = context.solutionValue(q);
                }

                std::span<const AssemblyContext::Vector3D> grads{};
                if (hasFlag(fr.required, RequiredData::SolutionGradients)) {
                    scalar_gradients.resize(static_cast<std::size_t>(n_qpts));
                    for (LocalIndex q = 0; q < n_qpts; ++q) {
                        scalar_gradients[static_cast<std::size_t>(q)] = context.solutionGradient(q);
                    }
                    grads = scalar_gradients;
                } else {
                    scalar_gradients.clear();
                }

                std::span<const AssemblyContext::Matrix3x3> hessians{};
                if (hasFlag(fr.required, RequiredData::SolutionHessians)) {
                    scalar_hessians.resize(static_cast<std::size_t>(n_qpts));
                    for (LocalIndex q = 0; q < n_qpts; ++q) {
                        scalar_hessians[static_cast<std::size_t>(q)] = context.solutionHessian(q);
                    }
                    hessians = scalar_hessians;
                } else {
                    scalar_hessians.clear();
                }

                std::span<const Real> laps{};
                if (hasFlag(fr.required, RequiredData::SolutionLaplacians)) {
                    scalar_laplacians.resize(static_cast<std::size_t>(n_qpts));
                    for (LocalIndex q = 0; q < n_qpts; ++q) {
                        scalar_laplacians[static_cast<std::size_t>(q)] = context.solutionLaplacian(q);
                    }
                    laps = scalar_laplacians;
                } else {
                    scalar_laplacians.clear();
                }

                context.setFieldSolutionScalar(primary_field_, scalar_values, grads, hessians, laps);

                const auto history_count = context.previousSolutionHistoryCount();
                for (std::size_t kk = 0; kk < history_count; ++kk) {
                    const int k = static_cast<int>(kk + 1u);
                    scalar_values.resize(static_cast<std::size_t>(n_qpts));
                    for (LocalIndex q = 0; q < n_qpts; ++q) {
                        scalar_values[static_cast<std::size_t>(q)] = context.previousSolutionValue(q, k);
                    }

                    std::span<const AssemblyContext::Vector3D> prev_grads{};
                    if (hasFlag(fr.required, RequiredData::SolutionGradients)) {
                        scalar_gradients.resize(static_cast<std::size_t>(n_qpts));
                        for (LocalIndex q = 0; q < n_qpts; ++q) {
                            scalar_gradients[static_cast<std::size_t>(q)] =
                                context.previousSolutionGradient(q, k);
                        }
                        prev_grads = scalar_gradients;
                    } else {
                        scalar_gradients.clear();
                    }

                    context.setFieldPreviousSolutionScalarK(primary_field_, k, scalar_values, prev_grads);
                }
            } else if (field_type == FieldType::Vector) {
                const int vd = space_->value_dimension();
                FE_THROW_IF(vd <= 0 || vd > 3, InvalidArgumentException,
                            "FunctionalAssembler: invalid primary vector value_dimension");

                vector_values.resize(static_cast<std::size_t>(n_qpts));
                for (LocalIndex q = 0; q < n_qpts; ++q) {
                    vector_values[static_cast<std::size_t>(q)] = context.solutionVectorValue(q);
                }

                std::span<const AssemblyContext::Matrix3x3> jacobians{};
                if (hasFlag(fr.required, RequiredData::SolutionGradients)) {
                    vector_jacobians.resize(static_cast<std::size_t>(n_qpts));
                    for (LocalIndex q = 0; q < n_qpts; ++q) {
                        vector_jacobians[static_cast<std::size_t>(q)] = context.solutionJacobian(q);
                    }
                    jacobians = vector_jacobians;
                } else {
                    vector_jacobians.clear();
                }

                std::span<const AssemblyContext::Matrix3x3> component_hessians{};
                if (hasFlag(fr.required, RequiredData::SolutionHessians)) {
                    vector_component_hessians.resize(static_cast<std::size_t>(n_qpts) * static_cast<std::size_t>(vd));
                    for (LocalIndex q = 0; q < n_qpts; ++q) {
                        for (int comp = 0; comp < vd; ++comp) {
                            vector_component_hessians[
                                static_cast<std::size_t>(q) * static_cast<std::size_t>(vd) + static_cast<std::size_t>(comp)] =
                                context.solutionComponentHessian(q, comp);
                        }
                    }
                    component_hessians = vector_component_hessians;
                } else {
                    vector_component_hessians.clear();
                }

                std::span<const Real> component_laps{};
                if (hasFlag(fr.required, RequiredData::SolutionLaplacians)) {
                    vector_component_laplacians.resize(static_cast<std::size_t>(n_qpts) * static_cast<std::size_t>(vd));
                    for (LocalIndex q = 0; q < n_qpts; ++q) {
                        for (int comp = 0; comp < vd; ++comp) {
                            vector_component_laplacians[
                                static_cast<std::size_t>(q) * static_cast<std::size_t>(vd) + static_cast<std::size_t>(comp)] =
                                context.solutionComponentLaplacian(q, comp);
                        }
                    }
                    component_laps = vector_component_laplacians;
                } else {
                    vector_component_laplacians.clear();
                }

                context.setFieldSolutionVector(primary_field_, vd, vector_values, jacobians,
                                               component_hessians, component_laps);

                const auto history_count = context.previousSolutionHistoryCount();
                for (std::size_t kk = 0; kk < history_count; ++kk) {
                    const int k = static_cast<int>(kk + 1u);
                    vector_values.resize(static_cast<std::size_t>(n_qpts));
                    for (LocalIndex q = 0; q < n_qpts; ++q) {
                        vector_values[static_cast<std::size_t>(q)] =
                            context.previousSolutionVectorValue(q, k);
                    }

                    std::span<const AssemblyContext::Matrix3x3> prev_jacobians{};
                    if (hasFlag(fr.required, RequiredData::SolutionGradients)) {
                        vector_jacobians.resize(static_cast<std::size_t>(n_qpts));
                        for (LocalIndex q = 0; q < n_qpts; ++q) {
                            vector_jacobians[static_cast<std::size_t>(q)] =
                                context.previousSolutionJacobian(q, k);
                        }
                        prev_jacobians = vector_jacobians;
                    } else {
                        vector_jacobians.clear();
                    }

                    context.setFieldPreviousSolutionVectorK(primary_field_, k, vd, vector_values,
                                                            prev_jacobians);
                }
            } else {
                FE_THROW(NotImplementedException,
                         "FunctionalAssembler: primary field type not supported");
            }
            continue;
        }

        // --- Secondary field: evaluate from monolithic solution + field binding ---
        const FieldSolutionBinding* binding = nullptr;
        for (const auto& fb : field_bindings_) {
            if (fb.field == fr.field) {
                binding = &fb;
                break;
            }
        }

        FE_THROW_IF(binding == nullptr, NotImplementedException,
                    "FunctionalAssembler: field " + std::to_string(fr.field) +
                    " not registered (primary=" + std::to_string(primary_field_) +
                    "). Register via registerFieldBinding() for multi-field functionals.");

        // dof_per_node_ == 0 means block DOF layout mode (component_offset
        // is a direct index into getCellDofs(), not per-node interleaved).
        FE_THROW_IF(dof_per_node_ < 0, InvalidArgumentException,
                    "FunctionalAssembler: dof_per_node must be >= 0 for multi-field evaluation");

        // Gather this field's coefficients from the monolithic solution
        const auto& sol = solution_;
        const auto* sol_view = solution_view_;
        FE_THROW_IF(sol_view == nullptr && sol.empty(), FEException,
                    "FunctionalAssembler: solution not set for secondary field evaluation");

        const auto cell_id = context.cellId();
        const int n_comp = binding->n_components;

        std::vector<Real> field_coeffs;
        gatherFieldCoefficients(cell_id, *binding, sol_view, sol, field_coeffs,
                                "FunctionalAssembler: secondary field gather");

        // Evaluate basis functions for this field's space at the current QPs
        const auto& field_space = *binding->space;
        const auto field_elem_type = field_space.element_type();
        const auto& field_element = field_space.getElement(field_elem_type, cell_id);
        const auto& field_basis = field_element.basis();
        FE_THROW_IF(field_basis.is_vector_valued(), NotImplementedException,
                    "FunctionalAssembler: the measured form reads field " + std::to_string(fr.field) +
                        ", whose basis is a vector basis (H(div) or H(curl)); measured forms do not "
                        "evaluate such fields");
        const int dim = context.dimension();
        const bool component_blocked = usesComponentBlockedFieldOrdering(*binding);

        const bool scalar = binding->field_type == FieldType::Scalar;
        FE_THROW_IF(!scalar && binding->field_type != FieldType::Vector, NotImplementedException,
                    "FunctionalAssembler: unsupported secondary field type");
        const int components = scalar ? 1 : binding->value_dimension;
        const auto n_nodes = field_element.num_dofs();
        const bool hessians = hasFlag(fr.required, RequiredData::SolutionHessians);
        const bool laplacians = hasFlag(fr.required, RequiredData::SolutionLaplacians);
        const bool second = hessians || laplacians;
        const bool gradients = hasFlag(fr.required, RequiredData::SolutionGradients) || second;
        std::vector<Real> basis_vals;
        std::vector<basis::Gradient> basis_grads;
        std::vector<basis::Hessian> basis_hessians;
        auto& field_hessians = scalar ? scalar_hessians : vector_component_hessians;
        auto& field_laplacians = scalar ? scalar_laplacians : vector_component_laplacians;
        field_hessians.resize(hessians ? n_qpts * components : 0);
        field_laplacians.resize(laplacians ? n_qpts * components : 0);
        if (scalar) {
            scalar_values.resize(n_qpts);
            scalar_gradients.resize(gradients ? n_qpts : 0);
        } else {
            vector_values.assign(n_qpts, {});
            vector_jacobians.assign(gradients ? n_qpts : 0, {});
        }

        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const auto& point = context.quadraturePoint(q);
            const math::Vector<Real, 3> xi{point[0], point[1], point[2]};
            field_basis.evaluate_values(xi, basis_vals);
            if (gradients) field_basis.evaluate_gradients(xi, basis_grads);
            if (second) field_basis.evaluate_hessians(xi, basis_hessians);
            const auto& J_inv = context.inverseJacobian(q);
            for (int component = 0; component < components; ++component) {
                Real value = 0.0;
                AssemblyContext::Vector3D grad_ref{};
                AssemblyContext::Matrix3x3 H_ref{};
                for (std::size_t i = 0; i < n_nodes; ++i) {
                    const std::size_t index = component_blocked ? component * n_nodes + i :
                                                       i * n_comp + component;
                    const Real coefficient = field_coeffs[index];
                    value += coefficient * basis_vals[i];
                    if (gradients) {
                        for (int d = 0; d < dim; ++d) grad_ref[d] += coefficient * basis_grads[i][d];
                    }
                    if (second) {
                        for (int a = 0; a < dim; ++a)
                            for (int b = 0; b < dim; ++b) H_ref[a][b] += coefficient * basis_hessians[i](a, b);
                    }
                }
                if (scalar) scalar_values[q] = value;
                else vector_values[q][component] = value;
                if (gradients) {
                    AssemblyContext::Vector3D grad{};
                    for (int r = 0; r < dim; ++r)
                        for (int a = 0; a < dim; ++a) grad[r] += J_inv[a][r] * grad_ref[a];
                    if (scalar) scalar_gradients[q] = grad;
                    else vector_jacobians[q][component] = grad;
                }
                if (second) {
                    const auto& curvature = scratchStorage().inverse_mapping_hessians[q];
                    const auto H = detail::physicalBasisHessian(
                        J_inv, H_ref, grad_ref, curvature.derivatives, dim, curvature.zero);
                    const auto index = static_cast<std::size_t>(q * components + component);
                    if (hessians) field_hessians[index] = H;
                    if (laplacians) field_laplacians[index] = H[0][0] + H[1][1] + H[2][2];
                }
            }
        }
        if (scalar) {
            context.setFieldSolutionScalar(fr.field, scalar_values, scalar_gradients,
                                           field_hessians, field_laplacians);
        } else {
            context.setFieldSolutionVector(fr.field, components, vector_values, vector_jacobians,
                                           field_hessians, field_laplacians);
        }
    }
}

void FunctionalAssembler::setOptions(const FunctionalAssemblyOptions& options)
{
    options_ = options;
}

const FunctionalAssemblyOptions& FunctionalAssembler::getOptions() const noexcept
{
    return options_;
}

// ============================================================================
// Scalar Assembly
// ============================================================================

void FunctionalAssembler::finishIntegrals(FunctionalReduction reduction, std::span<FunctionalKernel* const> kernels,
                                         std::span<Real> values, const std::function<void()>& integrate)
{
    last_result_ = {};
    std::exception_ptr failure;
    try {
        integrate();
    } catch (...) {
        failure = std::current_exception();
    }
#if FE_HAS_MPI
    if (reduction == FunctionalReduction::Global) {
        FE_THROW_IF(communicator_ == MPI_COMM_NULL && mesh_ && mesh_->parallelSize() > 1, InvalidArgumentException,
                    "FunctionalAssembler: set the communicator of this distributed mesh adapter");
        int size = 1;
        if (communicator_ != MPI_COMM_NULL && communicator_ != MPI_COMM_SELF) {
            int initialized = 0, finalized = 0;
            MPI_Initialized(&initialized);
            if (initialized) MPI_Finalized(&finalized);
            FE_THROW_IF((!initialized || finalized) && mesh_ && mesh_->parallelSize() > 1, FEException,
                        "FunctionalAssembler: MPI is inactive on a distributed mesh");
            if (initialized && !finalized) MPI_Comm_size(communicator_, &size);
        }
        if (size > 1) {
            // All ranks, even empty slices, must agree on the count before
            // summing the batch. Coordinate local exceptions in the same vote.
            const int count = values.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())
                ? -1 : static_cast<int>(values.size());
            int metadata[3] = {failure ? 2 : (last_result_.success ? 0 : 1), count, -count};
            MPI_Allreduce(MPI_IN_PLACE, metadata, 3, MPI_INT, MPI_MAX, communicator_);
            FE_CHECK_ARG(metadata[1] == -metadata[2] && metadata[1] >= 0,
                         "FunctionalAssembler: collective functional batch counts differ or exceed the MPI count");
            const int status = metadata[0];
            if (status == 2 && !failure) {
                FE_THROW(FEException, "FunctionalAssembler: integration threw on another communicator rank");
            }
            if (status == 1 && last_result_.success) {
                last_result_.success = false;
                last_result_.error_message = "Functional integration failed on another communicator rank";
            }
            if (status == 0 && count > 0) {
                const auto type = sizeof(Real) == sizeof(float) ? MPI_FLOAT :
                                  (sizeof(Real) == sizeof(double) ? MPI_DOUBLE : MPI_LONG_DOUBLE);
                MPI_Allreduce(MPI_IN_PLACE, values.data(), count, type, MPI_SUM, communicator_);
            }
        }
    }
#else
    FE_THROW_IF(reduction == FunctionalReduction::Global && mesh_ && mesh_->parallelSize() > 1, NotImplementedException,
                "FunctionalAssembler: distributed global integrals require MPI");
#endif
    if (failure) std::rethrow_exception(failure);
    if (!last_result_.success) {
        std::fill(values.begin(), values.end(), 0.);
    } else if (reduction == FunctionalReduction::Global) {
        for (std::size_t i = 0; i < values.size(); ++i) values[i] = kernels[i]->postProcess(values[i]);
    }
    if (values.size() == 1) last_result_.value = values.front();
}

Real FunctionalAssembler::scalarIntegral(FunctionalKernel& kernel, FunctionalReduction reduction,
                                        const std::function<Real(FunctionalResult&)>& integrate)
{
    Real value = 0.;
    FunctionalKernel* pointer = &kernel;
    finishIntegrals(reduction, {&pointer, 1}, {&value, 1}, [&] { value = integrate(last_result_); });
    return value;
}

Real FunctionalAssembler::assembleScalar(FunctionalKernel& kernel, FunctionalReduction reduction)
{
    return scalarIntegral(kernel, reduction, [&](FunctionalResult& result) { return assembleCellsCore(kernel, result); });
}

Real FunctionalAssembler::assembleScalarOverCells(FunctionalKernel& kernel, std::span<const GlobalIndex> cell_ids,
                                                 FunctionalReduction reduction)
{
    return scalarIntegral(kernel, reduction, [&](FunctionalResult& result) {
        return cell_ids.empty() ? Real(0) : assembleCellsCore(kernel, result, cell_ids);
    });
}

FunctionalResult FunctionalAssembler::assembleScalarDetailed(FunctionalKernel& kernel, FunctionalReduction reduction)
{
    (void)assembleScalar(kernel, reduction);
    return last_result_;
}

Real FunctionalAssembler::assembleBoundaryScalar(FunctionalKernel& kernel, int boundary_marker,
                                               FunctionalReduction reduction)
{
    return scalarIntegral(kernel, reduction, [&](FunctionalResult& result) {
        return assembleBoundaryCore(kernel, boundary_marker, result);
    });
}

Real FunctionalAssembler::assembleCutInterfaceScalar(FunctionalKernel& kernel,
                                                    const CutIntegrationContext& cut_context,
                                                    int generated_interface_marker, FunctionalReduction reduction)
{
    return scalarIntegral(kernel, reduction, [&](FunctionalResult& result) {
        FE_THROW_IF(generated_interface_marker < 0 || !cut_context.hasGeneratedActiveBoundaryMarker(generated_interface_marker),
                    InvalidArgumentException, "FunctionalAssembler::assembleCutInterfaceScalar: marker " +
                        std::to_string(generated_interface_marker) + " is not a generated active-boundary marker");
        return localCutIntegral(kernel, cut_context, generated_interface_marker, geometry::CutIntegrationSide::Interface, result);
    });
}

Real FunctionalAssembler::assembleCutVolumeScalar(FunctionalKernel& kernel, const CutIntegrationContext& cut_context,
                                                 int interface_marker, geometry::CutIntegrationSide side,
                                                 FunctionalReduction reduction)
{
    return scalarIntegral(kernel, reduction, [&](FunctionalResult& result) {
        FE_THROW_IF(side == geometry::CutIntegrationSide::Interface, InvalidArgumentException,
                    "FunctionalAssembler::assembleCutVolumeScalar: the side must be Negative or Positive");
        return localCutIntegral(kernel, cut_context, interface_marker, side, result);
    });
}

Real FunctionalAssembler::assembleGeneratedInterfaceScalar(FunctionalKernel& kernel,
                                                          const CutIntegrationContext& cut_context,
                                                          int interface_marker, FunctionalReduction reduction)
{
    return scalarIntegral(kernel, reduction, [&](FunctionalResult& result) {
        FE_THROW_IF(interface_marker < 0, InvalidArgumentException,
                    "FunctionalAssembler::assembleGeneratedInterfaceScalar: the marker must be nonnegative");
        return localCutIntegral(kernel, cut_context, interface_marker, geometry::CutIntegrationSide::Interface, result);
    });
}

std::vector<Real> FunctionalAssembler::assembleCutVolumeMultiple(std::span<FunctionalKernel* const> kernels,
                                                                 const CutIntegrationContext& cut_context,
                                                                 int interface_marker,
                                                                 geometry::CutIntegrationSide side,
                                                                 FunctionalReduction reduction)
{
    std::vector<Real> values(kernels.size(), Real{0.0});
    finishIntegrals(reduction, kernels, values, [&] {
        FE_THROW_IF(side == geometry::CutIntegrationSide::Interface, InvalidArgumentException,
                    "FunctionalAssembler::assembleCutVolumeMultiple: the side must be Negative or Positive");
        localCutIntegrals(kernels, cut_context, interface_marker, side, last_result_, values);
    });
    return values;
}

std::vector<Real> FunctionalAssembler::assembleGeneratedInterfaceMultiple(std::span<FunctionalKernel* const> kernels,
                                                                          const CutIntegrationContext& cut_context,
                                                                          int interface_marker,
                                                                          FunctionalReduction reduction)
{
    std::vector<Real> values(kernels.size(), Real{0.0});
    finishIntegrals(reduction, kernels, values, [&] {
        FE_THROW_IF(interface_marker < 0, InvalidArgumentException,
                    "FunctionalAssembler::assembleGeneratedInterfaceMultiple: the marker must be nonnegative");
        localCutIntegrals(kernels, cut_context, interface_marker, geometry::CutIntegrationSide::Interface,
                          last_result_, values);
    });
    return values;
}

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
Real FunctionalAssembler::assembleFittedInterfaceScalar(FunctionalKernel& kernel, const svmp::InterfaceMesh& mesh,
                                                       int marker, FunctionalReduction reduction)
{
    return scalarIntegral(kernel, reduction, [&](FunctionalResult& result) {
        FE_CHECK_ARG(marker >= 0, "FunctionalAssembler: a fitted interface requires a nonnegative marker");
        FE_CHECK_ARG(isConfigured() && kernel.hasBoundaryFace(),
                     "FunctionalAssembler: fitted interface integration requires a configured boundary integrand");
        FunctionalKernel* const pointer = &kernel;
        RuleFunctionalAdapter adapter({&pointer, 1}, RuleFunctionalAdapter::Rules::FittedInterface);
        const auto assembly = runRuleBridge(nullptr, [&](StandardAssembler& bridge) {
            // The functional adapter emits no matrix or vector entries.
            DenseMatrixView unused(0);
            return bridge.assembleInterfaceFaces(*mesh_, mesh, marker, *space_, *space_, adapter, unused, nullptr);
        });
        result.success = assembly.success;
        result.error_message = assembly.error_message;
        result.faces_processed = assembly.interface_faces_assembled;
        result.elapsed_seconds = assembly.elapsed_time_seconds;
        return adapter.value(0);
    });
}
#endif

Real FunctionalAssembler::localCutIntegral(FunctionalKernel& kernel, const CutIntegrationContext& cut_context,
                                          int marker, geometry::CutIntegrationSide side, FunctionalResult& result)
{
    FunctionalKernel* const pointer = &kernel;
    Real value = 0.;
    localCutIntegrals({&pointer, 1}, cut_context, marker, side, result, {&value, 1});
    return value;
}

void FunctionalAssembler::localCutIntegrals(std::span<FunctionalKernel* const> kernels,
                                            const CutIntegrationContext& cut_context, int marker,
                                            geometry::CutIntegrationSide side, FunctionalResult& result,
                                            std::span<Real> values)
{
    if (!isConfigured()) {
        result.success = false;
        result.error_message = "FunctionalAssembler not configured";
        return;
    }
    const bool surface = side == geometry::CutIntegrationSide::Interface;
    for (const auto* kernel : kernels) {
        FE_CHECK_NOT_NULL(kernel, "FunctionalAssembler: kernel of a cut pass");
        if (surface ? !kernel->hasBoundaryFace() : !kernel->hasCell()) {
            result.success = false;
            result.error_message = surface ? "Kernel does not support boundary face integration"
                                           : "Kernel does not support cell integration";
            return;
        }
    }
    using Rules = RuleFunctionalAdapter::Rules;
    const auto rules = surface ? Rules::GeneratedInterface : Rules::Volume;
    (void)RuleFunctionalAdapter::readsBothTraces(kernels, rules);

    // A kernel that reads moving-domain data takes the configuration frame
    // that the union of a pass selects, so each such kernel has a pass of its
    // own, as the fused cell paths of StandardAssembler assemble them one term
    // at a time; the other kernels share one pass.
    std::vector<FunctionalKernel*> shared;
    std::vector<std::size_t> shared_index;
    std::vector<std::size_t> alone;
    for (std::size_t k = 0; k < kernels.size(); ++k) {
        if (requiresMovingDomainData(kernels[k]->getRequiredData())) {
            alone.push_back(k);
        } else {
            shared.push_back(kernels[k]);
            shared_index.push_back(k);
        }
    }
    double elapsed = 0.0;
    const auto pass = [&](std::span<FunctionalKernel* const> pass_kernels, std::span<const std::size_t> index) {
        RuleFunctionalAdapter adapter(pass_kernels, rules);
        const auto assembly = runRuleBridge(&cut_context, [&](StandardAssembler& bridge) {
            if (surface) {
                return bridge.assembleCutInterfaces(*mesh_, cut_context, marker, *space_, *space_, adapter,
                                                    nullptr, nullptr, false, false);
            }
            return bridge.assembleCutVolumes(*mesh_, cut_context, marker, side, *space_, *space_, adapter,
                                            nullptr, nullptr, false, false);
        });
        elapsed += assembly.elapsed_time_seconds;
        result.success = assembly.success;
        result.error_message = assembly.error_message;
        // The times of the passes add up.  Every pass visits the same rules, so
        // the count of the last pass is the count of each.
        result.elapsed_seconds = elapsed;
        if (surface) result.faces_processed = assembly.interface_faces_assembled;
        else result.elements_processed = assembly.elements_assembled;
        for (std::size_t k = 0; k < pass_kernels.size(); ++k) {
            values[index[k]] = adapter.value(k);
        }
        return assembly.success;
    };
    if (!shared.empty() && !pass(shared, shared_index)) {
        return;
    }
    for (const auto k : alone) {
        if (!pass(kernels.subspan(k, 1), std::span<const std::size_t>(&k, 1))) {
            return;
        }
    }
}

AssemblyResult FunctionalAssembler::runRuleBridge(
    const CutIntegrationContext* cut_context,
    const std::function<AssemblyResult(StandardAssembler&)>& loop)
{
    AssemblyOptions bridge_options;
    bridge_options.deterministic = options_.deterministic;
    bridge_options.use_constraints = false;
    bridge_options.allow_unowned_row_accumulation = true;
    bridge_options.use_batching = false;

    // One bridge serves every integral, so the caches it keeps across
    // assemblies persist; everything it reads is set below, each time.
    if (rule_bridge_ == nullptr && !own_rule_bridge_) {
        own_rule_bridge_ = std::make_unique<StandardAssembler>(bridge_options);
    }
    StandardAssembler& bridge = rule_bridge_ != nullptr ? *rule_bridge_ : *own_rule_bridge_;
    bridge.setOptions(bridge_options);

    const dofs::DofMap* primary_map = dof_map_;
    GlobalIndex primary_offset = primary_field_dof_offset_;
    if (const auto* binding = findFieldBinding(primary_field_);
        binding != nullptr && binding->dof_map != nullptr) {
        primary_map = binding->dof_map;
        primary_offset = binding->dof_offset;
    }
    FE_CHECK_NOT_NULL(primary_map,
                      "FunctionalAssembler: primary dof map of the cut-rule bridge");
    FE_CHECK_NOT_NULL(space_,
                      "FunctionalAssembler: primary space of the cut-rule bridge");
    bridge.setRowDofMap(*primary_map, primary_offset);
    bridge.setColDofMap(*primary_map, primary_offset);

    std::vector<FieldSolutionAccess> field_access;
    field_access.reserve(field_bindings_.size());
    for (const auto& binding : field_bindings_) {
        FieldSolutionAccess access;
        access.field = binding.field;
        access.space = binding.space;
        access.dof_map = binding.dof_map;
        access.dof_offset = binding.dof_offset;
        access.coefficient_source =
            FieldSolutionAccess::CoefficientSource::GlobalSolution;
        field_access.push_back(access);
    }
    bridge.setFieldSolutionAccess(field_access);

    bridge.setCurrentSolution(solution_);
    if (solution_view_ != nullptr) {
        bridge.setCurrentSolutionView(solution_view_);
    }
    bridge.clearPreviousSolutions();
    for (std::size_t k = 0; k < previous_solutions_.size(); ++k) {
        const auto& previous = previous_solutions_[k];
        const auto* previous_view =
            k < previous_solution_views_.size()
                ? previous_solution_views_[k]
                : nullptr;
        if (!previous.empty()) {
            bridge.setPreviousSolutionK(static_cast<int>(k + 1u), previous);
        }
        if (previous_view != nullptr) {
            bridge.setPreviousSolutionViewK(static_cast<int>(k + 1u),
                                            previous_view);
        }
    }

    bridge.setTimeIntegrationContext(time_integration_);
    bridge.setHistoryWeights(history_weights_);
    bridge.setTime(time_);
    bridge.setTimeStep(dt_);
    bridge.setRealParameterGetter(get_real_param_);
    bridge.setParameterGetter(get_param_);
    bridge.setUserData(user_data_);
    bridge.setSystemJITConstants(jit_constants_, jit_positional_aliases_);
    bridge.setCutIntegrationContext(cut_context);
    bridge.setCoupledValues(coupled_integrals_, coupled_aux_state_);
    bridge.setAuxiliaryValues(auxiliary_inputs_,
                              auxiliary_state_,
                              auxiliary_outputs_);
    bridge.setAuxiliaryOutputBindings(auxiliary_output_bindings_);

    return loop(bridge);
}

// ============================================================================
// Multiple Functionals
// ============================================================================

std::vector<Real> FunctionalAssembler::assembleMultiple(
    std::span<FunctionalKernel* const> kernels, FunctionalReduction reduction)
{
    std::vector<Real> totals(kernels.size(), 0.0);
    finishIntegrals(reduction, kernels, totals, [&] {
        std::vector<KahanAccumulator> accumulators(kernels.size());
        evaluateCellFunctionals(kernels, [&](GlobalIndex, std::span<const Real> cell_values, Real) {
            for (std::size_t k = 0; k < kernels.size(); ++k) {
                if (options_.use_kahan_summation) accumulators[k].add(cell_values[k]);
                else totals[k] += cell_values[k];
            }
        });
        if (options_.use_kahan_summation) {
            for (std::size_t k = 0; k < kernels.size(); ++k) totals[k] = accumulators[k].get();
        }
    });
    return totals;
}

void FunctionalAssembler::evaluateCellFunctionals(std::span<FunctionalKernel* const> kernels,
                                                  const CellFunctionalVisitor& visitor)
{
    if (!isConfigured()) {
        throw std::runtime_error("FunctionalAssembler: not configured");
    }
    if (kernels.empty()) {
        return;
    }
    if (!visitor) {
        throw std::invalid_argument("FunctionalAssembler::evaluateCellFunctionals: null visitor");
    }

    auto start_time = std::chrono::steady_clock::now();

    const auto requirements = requirementsOf(kernels, "FunctionalAssembler::evaluateCellFunctionals: kernel");
    const RequiredData required = requirements.data;
    const std::vector<FieldRequirement>& field_reqs = requirements.fields;

    RequiredData context_required = required;
    if (!field_reqs.empty()) {
        RequiredData field_required = RequiredData::None;
        for (const auto& fr : field_reqs) {
            field_required |= fr.required;
        }
        context_required |= field_required;
        if (hasFlag(field_required, RequiredData::SolutionHessians) ||
            hasFlag(field_required, RequiredData::SolutionLaplacians)) {
            context_required |= RequiredData::BasisHessians;
        }
    }

    const bool need_solution =
        hasFlag(required, RequiredData::SolutionCoefficients) ||
        hasFlag(required, RequiredData::SolutionValues) ||
        hasFlag(required, RequiredData::SolutionGradients) ||
        hasFlag(required, RequiredData::SolutionHessians) ||
        hasFlag(required, RequiredData::SolutionLaplacians) ||
        !field_reqs.empty();

    const std::size_t requested_batch_size = std::max<std::size_t>(options_.cell_batch_size, 1u);
    const std::size_t batch_size = std::min<std::size_t>(requested_batch_size, 256u);
    std::vector<AssemblyContext> contexts(batch_size);
    std::vector<const AssemblyContext*> context_ptrs(batch_size, nullptr);
    std::vector<GlobalIndex> cell_ids(batch_size, 0);
    std::vector<Real> cell_measures(batch_size, Real(0.0));
    std::vector<Real> kernel_totals(batch_size, Real(0.0));
    std::vector<Real> values(batch_size * kernels.size(), Real(0.0));
    std::vector<Real> local_solution;
    std::vector<Real> local_prev_solution;
    std::size_t batch_count = 0u;
    GlobalIndex elements_processed = 0;

    auto prepare_context = [&](AssemblyContext& ctx, GlobalIndex cell_id) {
        prepareCellContext(ctx, *mesh_, cell_id, *space_, context_required);
        ctx.clearAllPreviousSolutionData();
        ctx.setTimeIntegrationContext(time_integration_);
        ctx.setTime(time_);
        ctx.setTimeStep(dt_);
        ctx.setRealParameterGetter(get_real_param_);
        ctx.setParameterGetter(get_param_);
        ctx.setUserData(user_data_);
        ctx.setJITConstants(jit_constants_);
        ctx.setAuxiliaryValues(auxiliary_inputs_, auxiliary_state_, auxiliary_outputs_);
        ctx.setLegacyCoupledValues(coupled_integrals_, coupled_aux_state_);
        ctx.setAuxiliaryOutputBindings(auxiliary_output_bindings_);
        ctx.setHistoryWeights(history_weights_);

        if (need_solution) {
            FE_THROW_IF(solution_view_ == nullptr && solution_.empty(), FEException,
                        "FunctionalAssembler::evaluateCellFunctionals: kernel requires solution but no solution was set");
            gatherPrimaryFieldCoefficients(cell_id,
                                           solution_view_,
                                           solution_,
                                           local_solution,
                                           "FunctionalAssembler::evaluateCellFunctionals");
            bindPrimarySolution(ctx, *space_, local_solution);
        }

        if (bindsPrimarySolution(*space_) && !previous_solutions_.empty()) {
            for (std::size_t k = 0; k < previous_solutions_.size(); ++k) {
                const auto& prev = previous_solutions_[k];
                const auto* prev_view = (k < previous_solution_views_.size())
                                            ? previous_solution_views_[k]
                                            : nullptr;
                if (prev_view == nullptr && prev.empty()) {
                    continue;
                }
                gatherPrimaryFieldCoefficients(cell_id,
                                               prev_view,
                                               prev,
                                               local_prev_solution,
                                               "FunctionalAssembler::evaluateCellFunctionals");
                ctx.setPreviousSolutionCoefficientsK(static_cast<int>(k + 1u),
                                                     local_prev_solution);
            }
        }

        if (!field_reqs.empty()) {
            bindFieldSolutionData(ctx, field_reqs);
        }

        Real cell_measure = 0.0;
        for (const auto w : ctx.integrationWeights()) {
            cell_measure += w;
        }
        return cell_measure;
    };

    auto flush_batch = [&]() {
        if (batch_count == 0u) {
            return;
        }

        const auto context_span =
            std::span<const AssemblyContext* const>(context_ptrs.data(), batch_count);
        for (std::size_t k = 0; k < kernels.size(); ++k) {
            if (!kernels[k]->hasCell()) {
                std::fill_n(kernel_totals.begin(), batch_count, Real(0.0));
            } else {
                kernels[k]->evaluateCellTotalBatch(
                    context_span,
                    std::span<Real>(kernel_totals.data(), batch_count));
            }
            for (std::size_t i = 0; i < batch_count; ++i) {
                values[i * kernels.size() + k] = kernel_totals[i];
            }
        }

        for (std::size_t i = 0; i < batch_count; ++i) {
            visitor(cell_ids[i],
                    std::span<const Real>(values.data() + i * kernels.size(), kernels.size()),
                    cell_measures[i]);
        }
        elements_processed += static_cast<GlobalIndex>(batch_count);
        batch_count = 0u;
    };

    mesh_->forEachCell([&](GlobalIndex cell_id) {
        if (!mesh_->isOwnedCell(cell_id)) {
            return;
        }

        auto& ctx = contexts[batch_count];
        cell_ids[batch_count] = cell_id;
        cell_measures[batch_count] = prepare_context(ctx, cell_id);
        context_ptrs[batch_count] = &ctx;
        ++batch_count;

        if (batch_count == batch_size) {
            flush_batch();
        }
    });

    flush_batch();

    auto end_time = std::chrono::steady_clock::now();
    last_result_ = FunctionalResult{};
    last_result_.success = true;
    last_result_.elements_processed = elements_processed;
    last_result_.elapsed_seconds = std::chrono::duration<double>(end_time - start_time).count();
}

// ============================================================================
// Goal-Oriented Error Estimation
// ============================================================================

std::vector<Real> FunctionalAssembler::computeGoalOrientedIndicators(
    std::span<const Real> primal_solution,
    std::span<const Real> dual_solution,
    FunctionalKernel& kernel)
{
    if (!isConfigured()) {
        throw std::runtime_error("FunctionalAssembler: not configured");
    }

    // Store original solution
    auto original_solution = std::move(solution_);

    // We need both solutions; store primal for now
    solution_.assign(primal_solution.begin(), primal_solution.end());

    // Store dual solution separately
    std::vector<Real> dual(dual_solution.begin(), dual_solution.end());

    // Get number of cells
    GlobalIndex num_cells = mesh_->numCells();
    std::vector<Real> indicators(static_cast<std::size_t>(num_cells), 0.0);

    RequiredData required = kernel.getRequiredData() | RequiredData::SolutionValues;

    GlobalIndex cell_idx = 0;
    std::vector<Real> local_solution;
    mesh_->forEachCell([&](GlobalIndex cell_id) {
        prepareContext(cell_id, required);

        gatherPrimaryFieldCoefficients(cell_id,
                                       /*view=*/nullptr,
                                       solution_,
                                       local_solution,
                                       "FunctionalAssembler::computeGoalOrientedIndicators");
        bindPrimarySolution(context_, *space_, local_solution);

        // Compute DWR indicator: R(u_h) * z_h integrated over element
        // Simplified: we use the kernel evaluation weighted by dual solution
        Real indicator = 0.0;

        for (LocalIndex q = 0; q < context_.numQuadraturePoints(); ++q) {
            Real residual_contribution = kernel.evaluateCell(context_, q);
            // In a full implementation, we'd evaluate the dual solution at this point
            // For now, use element-average dual value
            Real jxw = context_.integrationWeight(q);
            indicator += residual_contribution * jxw;
        }

        indicators[static_cast<std::size_t>(cell_idx)] = std::abs(indicator);
        cell_idx++;
    });

    // Restore original solution
    solution_ = std::move(original_solution);

    return indicators;
}

// ============================================================================
// Convenience Norm Computations
// ============================================================================

Real FunctionalAssembler::computeL2Norm()
{
    L2NormKernel kernel;
    return assembleScalar(kernel);
}

Real FunctionalAssembler::computeH1Seminorm()
{
    H1SeminormKernel kernel;
    return assembleScalar(kernel);
}

Real FunctionalAssembler::computeL2Error(
    std::function<Real(Real, Real, Real)> exact_solution)
{
    L2ErrorKernel kernel(std::move(exact_solution));
    return assembleScalar(kernel);
}

Real FunctionalAssembler::computeH1Error(
    std::function<std::array<Real, 3>(Real, Real, Real)> exact_gradient)
{
    H1ErrorKernel kernel(std::move(exact_gradient));
    return assembleScalar(kernel);
}

Real FunctionalAssembler::computeEnergy()
{
    EnergyKernel kernel;
    return assembleScalar(kernel);
}

Real FunctionalAssembler::computeVolume()
{
    VolumeKernel kernel;
    return assembleScalar(kernel);
}

// ============================================================================
// Query
// ============================================================================

bool FunctionalAssembler::isConfigured() const noexcept
{
    return mesh_ != nullptr && dof_map_ != nullptr && space_ != nullptr;
}

const FunctionalResult& FunctionalAssembler::getLastResult() const noexcept
{
    return last_result_;
}

// ============================================================================
// Internal Implementation
// ============================================================================

Real FunctionalAssembler::assembleCellsCore(
    FunctionalKernel& kernel,
    FunctionalResult& result,
    std::span<const GlobalIndex> selected_cells)
{
    if (!isConfigured()) {
        result.success = false;
        result.error_message = "FunctionalAssembler not configured";
        return 0.0;
    }

    auto start_time = std::chrono::steady_clock::now();

    const RequiredData required = kernel.getRequiredData();
    const auto field_reqs = kernel.fieldRequirements();

    RequiredData context_required = required;
    if (!field_reqs.empty()) {
        RequiredData field_required = RequiredData::None;
        for (const auto& fr : field_reqs) {
            field_required |= fr.required;
        }
        context_required |= field_required;
        if (hasFlag(field_required, RequiredData::SolutionHessians) ||
            hasFlag(field_required, RequiredData::SolutionLaplacians)) {
            context_required |= RequiredData::BasisHessians;
        }
    }
    const bool need_solution =
        hasFlag(required, RequiredData::SolutionCoefficients) ||
        hasFlag(required, RequiredData::SolutionValues) ||
        hasFlag(required, RequiredData::SolutionGradients) ||
        hasFlag(required, RequiredData::SolutionHessians) ||
        hasFlag(required, RequiredData::SolutionLaplacians) ||
        !field_reqs.empty();

    Real total = 0.0;
    KahanAccumulator accumulator;

    std::vector<GlobalIndex> selected_cells_sorted;
    selected_cells_sorted.assign(selected_cells.begin(), selected_cells.end());
    std::sort(selected_cells_sorted.begin(), selected_cells_sorted.end());
    selected_cells_sorted.erase(
        std::unique(selected_cells_sorted.begin(), selected_cells_sorted.end()),
        selected_cells_sorted.end());
    auto accepts_cell = [&](GlobalIndex cell_id) {
        return selected_cells_sorted.empty() ||
               std::binary_search(selected_cells_sorted.begin(),
                                  selected_cells_sorted.end(),
                                  cell_id);
    };

    const int num_threads = options_.num_threads;
    const bool use_parallel = (num_threads > 1);

    if (use_parallel && options_.deterministic) {
        // Deterministic parallel: gather local contributions then reduce
        std::vector<Real> local_values;
#ifdef _OPENMP
        std::mutex values_mutex;

        #pragma omp parallel num_threads(num_threads)
        {
            AssemblyContext thread_context;
            thread_context.reserve(dof_map_->getMaxDofsPerCell(), 27,
                                   mesh_->dimension());
            thread_context.preAllocateFieldSolutionData(8, 27, 3);

            std::vector<Real> my_values;
            std::vector<Real> local_solution;
            std::vector<Real> local_prev_solution;

            #pragma omp for schedule(static)
            for (GlobalIndex cell_id = 0; cell_id < mesh_->numCells(); ++cell_id) {
                if (!mesh_->isOwnedCell(cell_id)) {
                    continue;
                }
                if (!accepts_cell(cell_id)) {
                    continue;
                }
                prepareCellContext(thread_context, *mesh_, cell_id, *space_, context_required);
	                thread_context.clearAllPreviousSolutionData();
	                thread_context.setTimeIntegrationContext(time_integration_);
	                thread_context.setTime(time_);
	                thread_context.setTimeStep(dt_);
	                thread_context.setRealParameterGetter(get_real_param_);
	                thread_context.setParameterGetter(get_param_);
	                thread_context.setUserData(user_data_);
	                thread_context.setJITConstants(jit_constants_);
	                thread_context.setAuxiliaryValues(auxiliary_inputs_, auxiliary_state_, auxiliary_outputs_);
	                thread_context.setLegacyCoupledValues(coupled_integrals_, coupled_aux_state_);
	                thread_context.setAuxiliaryOutputBindings(auxiliary_output_bindings_);
		                thread_context.setHistoryWeights(history_weights_);
		                if (need_solution) {
		                    FE_THROW_IF(solution_view_ == nullptr && solution_.empty(), FEException,
		                                "FunctionalAssembler::assembleCellsCore: kernel requires solution but no solution was set");
		                    gatherPrimaryFieldCoefficients(cell_id,
		                                                  solution_view_,
		                                                  solution_,
		                                                  local_solution,
		                                                  "FunctionalAssembler::assembleCellsCore");
		                    bindPrimarySolution(thread_context, *space_, local_solution);
		                }
		                if (bindsPrimarySolution(*space_) && !previous_solutions_.empty()) {
		                    for (std::size_t k = 0; k < previous_solutions_.size(); ++k) {
		                        const auto& prev = previous_solutions_[k];
		                        const auto* prev_view = (k < previous_solution_views_.size()) ? previous_solution_views_[k] : nullptr;
		                        if (prev_view == nullptr && prev.empty()) continue;
		                        gatherPrimaryFieldCoefficients(cell_id,
		                                                      prev_view,
		                                                      prev,
		                                                      local_prev_solution,
		                                                      "FunctionalAssembler::assembleCellsCore");
		                        thread_context.setPreviousSolutionCoefficientsK(static_cast<int>(k + 1u), local_prev_solution);
		                    }
		                }
		                if (!field_reqs.empty()) {
	                    bindFieldSolutionData(thread_context, field_reqs);
	                }

	                Real cell_value = kernel.evaluateCellTotal(thread_context);
	                my_values.push_back(cell_value);
	            }

            // Merge results
            {
                std::lock_guard<std::mutex> lock(values_mutex);
                local_values.insert(local_values.end(),
                                    my_values.begin(), my_values.end());
            }
        }
#else
	        // Sequential fallback
	        std::vector<Real> local_solution;
	        std::vector<Real> local_prev_solution;
	        mesh_->forEachCell([&](GlobalIndex cell_id) {
                if (!mesh_->isOwnedCell(cell_id)) {
                    return;
                }
                if (!accepts_cell(cell_id)) {
                    return;
                }
		            prepareContext(cell_id, context_required);
		            if (need_solution) {
		                FE_THROW_IF(solution_view_ == nullptr && solution_.empty(), FEException,
		                            "FunctionalAssembler::assembleCellsCore: kernel requires solution but no solution was set");
		                gatherPrimaryFieldCoefficients(cell_id,
		                                              solution_view_,
		                                              solution_,
		                                              local_solution,
		                                              "FunctionalAssembler::assembleCellsCore");
		                bindPrimarySolution(context_, *space_, local_solution);
		            }
		            if (bindsPrimarySolution(*space_) && !previous_solutions_.empty()) {
		                for (std::size_t k = 0; k < previous_solutions_.size(); ++k) {
		                    const auto& prev = previous_solutions_[k];
		                    const auto* prev_view = (k < previous_solution_views_.size()) ? previous_solution_views_[k] : nullptr;
		                    if (prev_view == nullptr && prev.empty()) continue;
		                    gatherPrimaryFieldCoefficients(cell_id,
		                                                  prev_view,
		                                                  prev,
		                                                  local_prev_solution,
		                                                  "FunctionalAssembler::assembleCellsCore");
		                    context_.setPreviousSolutionCoefficientsK(static_cast<int>(k + 1u), local_prev_solution);
		                }
		            }
		            if (!field_reqs.empty()) {
	                bindFieldSolutionData(context_, field_reqs);
	            }
	            Real cell_value = kernel.evaluateCellTotal(context_);
	            local_values.push_back(cell_value);
	            result.elements_processed++;
	        });
#endif

        // Deterministic reduction: sort by element order then sum
        // (Parallel execution may produce out-of-order results)
        // For truly deterministic results, we rely on stable per-element order
        total = parallelReduce(local_values, options_.use_kahan_summation);
        result.elements_processed = static_cast<GlobalIndex>(local_values.size());

    } else {
        // Sequential assembly
        std::vector<Real> local_solution;
        std::vector<Real> local_prev_solution;
	        mesh_->forEachCell([&](GlobalIndex cell_id) {
                if (!mesh_->isOwnedCell(cell_id)) {
                    return;
                }
                if (!accepts_cell(cell_id)) {
                    return;
                }
	            prepareContext(cell_id, context_required);
	            if (need_solution) {
	                FE_THROW_IF(solution_view_ == nullptr && solution_.empty(), FEException,
	                            "FunctionalAssembler::assembleCellsCore: kernel requires solution but no solution was set");
	                gatherPrimaryFieldCoefficients(cell_id,
	                                              solution_view_,
	                                              solution_,
	                                              local_solution,
	                                              "FunctionalAssembler::assembleCellsCore");
	                bindPrimarySolution(context_, *space_, local_solution);
	            }
	            if (bindsPrimarySolution(*space_) && !previous_solutions_.empty()) {
	                for (std::size_t k = 0; k < previous_solutions_.size(); ++k) {
	                    const auto& prev = previous_solutions_[k];
	                    const auto* prev_view = (k < previous_solution_views_.size()) ? previous_solution_views_[k] : nullptr;
	                    if (prev_view == nullptr && prev.empty()) continue;
	                    gatherPrimaryFieldCoefficients(cell_id,
	                                                  prev_view,
	                                                  prev,
	                                                  local_prev_solution,
	                                                  "FunctionalAssembler::assembleCellsCore");
	                    context_.setPreviousSolutionCoefficientsK(static_cast<int>(k + 1u), local_prev_solution);
	                }
	            }
	            if (!field_reqs.empty()) {
                bindFieldSolutionData(context_, field_reqs);
            }

            Real cell_value = kernel.evaluateCellTotal(context_);

            if (options_.use_kahan_summation) {
                accumulator.add(cell_value);
            } else {
                total += cell_value;
            }

            result.elements_processed++;
        });

        if (options_.use_kahan_summation) {
            total = accumulator.get();
        }
    }

    auto end_time = std::chrono::steady_clock::now();
    result.elapsed_seconds = std::chrono::duration<double>(end_time - start_time).count();
    result.success = true;

    return total;
}

Real FunctionalAssembler::assembleBoundaryCore(
    FunctionalKernel& kernel,
    int boundary_marker,
    FunctionalResult& result)
{
    if (!isConfigured()) {
        result.success = false;
        result.error_message = "FunctionalAssembler not configured";
        return 0.0;
    }

    if (!kernel.hasBoundaryFace()) {
        result.success = false;
        result.error_message = "Kernel does not support boundary face integration";
        return 0.0;
    }

    auto start_time = std::chrono::steady_clock::now();

    const RequiredData required = kernel.getRequiredData();
    const auto field_reqs = kernel.fieldRequirements();

    RequiredData context_required = required;
    if (!field_reqs.empty()) {
        RequiredData field_required = RequiredData::None;
        for (const auto& fr : field_reqs) {
            field_required |= fr.required;
        }
        context_required |= field_required;
        if (hasFlag(field_required, RequiredData::SolutionHessians) ||
            hasFlag(field_required, RequiredData::SolutionLaplacians)) {
            context_required |= RequiredData::BasisHessians;
        }
    }

    const bool need_solution =
        hasFlag(required, RequiredData::SolutionCoefficients) ||
        hasFlag(required, RequiredData::SolutionValues) ||
        hasFlag(required, RequiredData::SolutionGradients) ||
        hasFlag(required, RequiredData::SolutionHessians) ||
        hasFlag(required, RequiredData::SolutionLaplacians) ||
        !field_reqs.empty();

    Real total = 0.0;
    KahanAccumulator accumulator;

    std::vector<Real> local_solution;
    std::vector<Real> local_prev_solution;
    mesh_->forEachBoundaryFace(boundary_marker,
	        [&](GlobalIndex face_id, GlobalIndex cell_id) {
                if (!mesh_->isOwnedCell(cell_id)) {
                    return;
                }
	            // Prepare face context
	            const LocalIndex local_face_id = mesh_->getLocalFaceIndex(face_id, cell_id);
	            prepareBoundaryFaceContext(context_, *mesh_, face_id, cell_id, local_face_id, *space_, context_required);
	            context_.clearAllPreviousSolutionData();

	            context_.setTimeIntegrationContext(time_integration_);
	            context_.setTime(time_);
	            context_.setTimeStep(dt_);
	            context_.setRealParameterGetter(get_real_param_);
            context_.setParameterGetter(get_param_);
            context_.setUserData(user_data_);
            context_.setJITConstants(jit_constants_);
	            context_.setAuxiliaryValues(auxiliary_inputs_, auxiliary_state_, auxiliary_outputs_);
	            context_.setLegacyCoupledValues(coupled_integrals_, coupled_aux_state_);
	            context_.setAuxiliaryOutputBindings(auxiliary_output_bindings_);
	            context_.setHistoryWeights(history_weights_);
	            context_.setBoundaryMarker(boundary_marker);

	            if (need_solution) {
	                FE_THROW_IF(solution_view_ == nullptr && solution_.empty(), FEException,
	                            "FunctionalAssembler::assembleBoundaryCore: kernel requires solution but no solution was set");
	                gatherPrimaryFieldCoefficients(cell_id,
	                                              solution_view_,
	                                              solution_,
	                                              local_solution,
	                                              "FunctionalAssembler::assembleBoundaryCore");
	                bindPrimarySolution(context_, *space_, local_solution);
                    if (environment::isSet("SVMP_MONO_AUX_TRACE") && result.faces_processed < 8) {
                        Real coeff_sq = 0.0;
                        for (const auto value : local_solution) {
                            coeff_sq += value * value;
                        }
                        std::fprintf(stderr,
                                     "[FunctionalAssembler] boundary_marker=%d face_id=%lld cell_id=%lld owned_cell=%d n_dofs=%zu coeff_l2=%.17g",
                                     boundary_marker,
                                     static_cast<long long>(face_id),
                                     static_cast<long long>(cell_id),
                                     mesh_->isOwnedCell(cell_id) ? 1 : 0,
                                     local_solution.size(),
                                     static_cast<double>(std::sqrt(coeff_sq)));
                        const std::size_t n_coeff_trace =
                            std::min<std::size_t>(local_solution.size(), 8u);
                        std::fprintf(stderr, " coeffs=[");
                        for (std::size_t i = 0; i < n_coeff_trace; ++i) {
                            std::fprintf(stderr,
                                         "%s%.17g",
                                         (i == 0 ? "" : ","),
                                         static_cast<double>(local_solution[i]));
                        }
                        if (local_solution.size() > n_coeff_trace) {
                            std::fprintf(stderr, ",...");
                        }
                        std::fprintf(stderr, "]");
                        if (context_.numQuadraturePoints() > 0) {
                            if (context_.trialFieldType() == FieldType::Scalar) {
                                std::fprintf(stderr,
                                             " q0_scalar=%.17g",
                                             static_cast<double>(context_.solutionValue(0)));
                            } else if (context_.trialFieldType() == FieldType::Vector) {
                                const auto uq = context_.solutionVectorValue(0);
                                std::fprintf(stderr,
                                             " q0_vector=(%.17g,%.17g,%.17g)",
                                             static_cast<double>(uq[0]),
                                             static_cast<double>(uq[1]),
                                             static_cast<double>(uq[2]));
                            }
                        }
                        const auto mono_trace_dofs = gatherDofsWithOffset(dof_map_->getCellDofs(cell_id),
                                                                          primary_field_dof_offset_,
                                                                          cell_dofs_);
                        std::vector<GlobalIndex> primary_trace_storage;
                        std::span<const GlobalIndex> primary_trace_dofs = mono_trace_dofs;
                        const auto* primary_binding = findFieldBinding(primary_field_);
                        if (primary_binding != nullptr && primary_binding->dof_map != nullptr) {
                            const auto bound_local_dofs = primary_binding->dof_map->getCellDofs(cell_id);
                            primary_trace_storage.resize(bound_local_dofs.size());
                            for (std::size_t i = 0; i < bound_local_dofs.size(); ++i) {
                                primary_trace_storage[i] =
                                    bound_local_dofs[i] + primary_binding->dof_offset;
                            }
                            primary_trace_dofs = std::span<const GlobalIndex>(
                                primary_trace_storage.data(), primary_trace_storage.size());
                        }
                        if (solution_view_ != nullptr && !primary_trace_dofs.empty()) {
                            const std::size_t n_trace = std::min<std::size_t>(primary_trace_dofs.size(), 6u);
                            std::vector<GlobalIndex> resolved(n_trace, INVALID_GLOBAL_INDEX);
                            solution_view_->resolveVectorEntries(
                                std::span<const GlobalIndex>(primary_trace_dofs.data(), n_trace),
                                std::span<GlobalIndex>(resolved.data(), resolved.size()));
                            std::fprintf(stderr, " primary_binding=%d primary_dofs=[",
                                         primary_binding != nullptr ? 1 : 0);
                            for (std::size_t i = 0; i < n_trace; ++i) {
                                std::fprintf(stderr, "%s%lld", (i == 0 ? "" : ","),
                                             static_cast<long long>(primary_trace_dofs[i]));
                            }
                            std::fprintf(stderr, "] primary_resolved=[");
                            for (std::size_t i = 0; i < n_trace; ++i) {
                                std::fprintf(stderr, "%s%lld", (i == 0 ? "" : ","),
                                             static_cast<long long>(resolved[i]));
                            }
                            std::fprintf(stderr, "]");
                            if (!mono_trace_dofs.empty() &&
                                (mono_trace_dofs.size() != primary_trace_dofs.size() ||
                                 !std::equal(mono_trace_dofs.begin(), mono_trace_dofs.end(),
                                             primary_trace_dofs.begin()))) {
                                const std::size_t n_mono_trace = std::min<std::size_t>(mono_trace_dofs.size(), 6u);
                                std::vector<GlobalIndex> mono_resolved(n_mono_trace, INVALID_GLOBAL_INDEX);
                                solution_view_->resolveVectorEntries(
                                    std::span<const GlobalIndex>(mono_trace_dofs.data(), n_mono_trace),
                                    std::span<GlobalIndex>(mono_resolved.data(), mono_resolved.size()));
                                std::fprintf(stderr, " mono_dofs=[");
                                for (std::size_t i = 0; i < n_mono_trace; ++i) {
                                    std::fprintf(stderr, "%s%lld", (i == 0 ? "" : ","),
                                                 static_cast<long long>(mono_trace_dofs[i]));
                                }
                                std::fprintf(stderr, "] mono_resolved=[");
                                for (std::size_t i = 0; i < n_mono_trace; ++i) {
                                    std::fprintf(stderr, "%s%lld", (i == 0 ? "" : ","),
                                                 static_cast<long long>(mono_resolved[i]));
                                }
                                std::fprintf(stderr, "]");
                            }
                        }
                        std::fprintf(stderr, "\n");
                    }
	            }
	            if (bindsPrimarySolution(*space_) && !previous_solutions_.empty()) {
		                for (std::size_t k = 0; k < previous_solutions_.size(); ++k) {
		                    const auto& prev = previous_solutions_[k];
		                    const auto* prev_view = (k < previous_solution_views_.size()) ? previous_solution_views_[k] : nullptr;
		                    if (prev_view == nullptr && prev.empty()) continue;
		                    gatherPrimaryFieldCoefficients(cell_id,
		                                                  prev_view,
		                                                  prev,
		                                                  local_prev_solution,
		                                                  "FunctionalAssembler::assembleBoundaryCore");
		                    context_.setPreviousSolutionCoefficientsK(static_cast<int>(k + 1u), local_prev_solution);
		                }
		            }
		            if (!field_reqs.empty()) {
	                bindFieldSolutionData(context_, field_reqs);
	            }

	            const Real face_value = kernel.evaluateBoundaryFaceTotal(context_, boundary_marker);

	            if (options_.use_kahan_summation) {
                accumulator.add(face_value);
            } else {
                total += face_value;
            }

            result.faces_processed++;
        });

    if (options_.use_kahan_summation) {
        total = accumulator.get();
    }

    auto end_time = std::chrono::steady_clock::now();
    result.elapsed_seconds = std::chrono::duration<double>(end_time - start_time).count();
    result.success = true;

    return total;
}

void FunctionalAssembler::prepareContext(
    GlobalIndex cell_id,
    RequiredData required_data)
{
    prepareCellContext(context_, *mesh_, cell_id, *space_, required_data);

    context_.clearAllPreviousSolutionData();

    context_.setTimeIntegrationContext(time_integration_);
    context_.setTime(time_);
    context_.setTimeStep(dt_);
    context_.setRealParameterGetter(get_real_param_);
    context_.setParameterGetter(get_param_);
    context_.setUserData(user_data_);
    context_.setJITConstants(jit_constants_);
    context_.setAuxiliaryValues(auxiliary_inputs_, auxiliary_state_, auxiliary_outputs_);
    context_.setLegacyCoupledValues(coupled_integrals_, coupled_aux_state_);
    context_.setAuxiliaryOutputBindings(auxiliary_output_bindings_);
    context_.setHistoryWeights(history_weights_);
}

Real FunctionalAssembler::parallelReduce(
    const std::vector<Real>& local_values,
    bool use_kahan)
{
    if (local_values.empty()) {
        return 0.0;
    }

    if (use_kahan) {
        KahanAccumulator acc;
        for (Real v : local_values) {
            acc.add(v);
        }
        return acc.get();
    } else {
        return std::accumulate(local_values.begin(), local_values.end(), Real{0.0});
    }
}

// ============================================================================
// Factory Functions
// ============================================================================

std::unique_ptr<FunctionalAssembler> createFunctionalAssembler()
{
    return std::make_unique<FunctionalAssembler>();
}

std::unique_ptr<FunctionalAssembler> createFunctionalAssembler(
    const FunctionalAssemblyOptions& options)
{
    return std::make_unique<FunctionalAssembler>(options);
}

} // namespace assembly
} // namespace FE
} // namespace svmp
