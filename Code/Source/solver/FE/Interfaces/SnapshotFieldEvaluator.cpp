/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Interfaces/SnapshotFieldEvaluator.h"

#include "PostProcessing/Reduction.h"
#include "Systems/SummationRounding.h"
#include "Systems/SystemCollectives.h"

#include "Assembly/Assembler.h"
#include "Basis/BasisFunction.h"
#include "Elements/Element.h"
#include "Geometry/CutQuadratureMapping.h"
#include "Geometry/GeometryMapping.h"
#include "Geometry/LinearMapping.h"
#include "Geometry/MappingFactory.h"
#include "Math/Matrix.h"
#include "Math/Vector.h"
#include "Spaces/FunctionSpace.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace interfaces {

namespace {

std::shared_ptr<svmp::FE::geometry::GeometryMapping> createCellGeometryMapping(
    const svmp::FE::assembly::IMeshAccess& mesh,
    svmp::FE::GlobalIndex cell)
{
  if (cell < 0 || cell >= mesh.numCells()) {
    return nullptr;
  }

  std::vector<std::array<svmp::FE::Real, 3>> coords;
  mesh.getCellCoordinates(cell, coords);
  if (coords.empty()) {
    return nullptr;
  }

  std::vector<svmp::FE::math::Vector<svmp::FE::Real, 3>> nodes;
  nodes.reserve(coords.size());
  for (const auto& coord : coords) {
    svmp::FE::math::Vector<svmp::FE::Real, 3> node{};
    node[0] = coord[0];
    node[1] = coord[1];
    node[2] = coord[2];
    nodes.push_back(node);
  }

  svmp::FE::geometry::MappingRequest map_request;
  map_request.element_type = mesh.getCellType(cell);
  map_request.geometry_order = mesh.getCellGeometryOrder(cell);
  map_request.use_affine = map_request.geometry_order <= 1;
  return svmp::FE::geometry::MappingFactory::create(map_request, nodes);
}

} // namespace

svmp::FE::interfaces::SnapshotVectorEvaluator
makeSnapshotVectorFieldEvaluator(
    const SnapshotFieldAccess& record,
    std::span<const svmp::FE::Real> solution,
    std::string_view diagnostic_context,
    bool allow_scalar_product_fast_path,
    std::string_view field_name)
{
  const std::string context(diagnostic_context);
  const auto offset = record.dof_offset;
  const std::string name(field_name);
  const auto& field_mesh = record.mesh();
  const int dimension = field_mesh.dimension();
  if (!record.space || offset < 0 ||
      record.components < dimension ||
      record.space->value_dimension() < dimension) {
    throw std::runtime_error(
        context + " " + name + " field is incompatible with its level-set declaration.");
  }

  const auto cell_dofs_of = record.cell_dofs;
  auto* const mesh_access = &field_mesh;
  const auto space = record.space;

  // The diagnostic loops visit all points of one parent cell in a row.  The
  // scratch below keeps that cell's coefficients and geometry mapping, the
  // inverse Jacobian of an affine LinearMapping (whose Jacobian ignores the
  // reference point), and reusable basis buffers, so a point no longer
  // allocates.  Every returned value keeps its exact arithmetic.  Like the
  // mapping cache before it, the scratch makes the evaluator single-threaded.
  struct VectorEvaluationScratch {
    bool coefficients_valid{false};
    svmp::FE::GlobalIndex coefficient_cell{-1};
    std::vector<svmp::FE::Real> coefficients{};
    std::map<svmp::FE::GlobalIndex,
             std::shared_ptr<svmp::FE::geometry::GeometryMapping>>
        mappings{};
    bool mapping_valid{false};
    svmp::FE::GlobalIndex mapping_cell{-1};
    const svmp::FE::geometry::GeometryMapping* mapping{nullptr};
    bool mapping_affine{false};
    bool affine_inverse_valid{false};
    svmp::FE::math::Matrix<svmp::FE::Real, 3, 3> affine_inverse{};
    std::vector<svmp::FE::Real> basis_values{};
    std::vector<svmp::FE::basis::Gradient> basis_gradients{};
  };
  auto scratch = std::make_shared<VectorEvaluationScratch>();
  const auto cell_coefficients =
      [cell_dofs_of, offset, solution, context, name, scratch](
          svmp::FE::GlobalIndex cell,
          bool gradient)
      -> const std::vector<svmp::FE::Real>& {
        auto& state = *scratch;
        if (state.coefficients_valid && state.coefficient_cell == cell) {
          return state.coefficients;
        }
        state.coefficients_valid = false;
        const auto cell_dofs = cell_dofs_of(cell);
        state.coefficients.clear();
        state.coefficients.reserve(cell_dofs.size());
        for (const auto dof : cell_dofs) {
          if (dof < 0) {
            throw std::runtime_error(
                context + " " + name +
                (gradient ? "-gradient cell has a negative DOF." : " cell has a negative DOF."));
          }
          const auto index =
              static_cast<std::size_t>(offset + dof);
          if (index >= solution.size()) {
            throw std::runtime_error(
                context + " solution is too small for the " + name +
                (gradient ? " gradient." : " field."));
          }
          state.coefficients.push_back(solution[index]);
        }
        state.coefficient_cell = cell;
        state.coefficients_valid = true;
        return state.coefficients;
      };

  // A product of a plain H1 scalar space is evaluated exactly as
  // ProductSpace::evaluate / evaluate_jacobian do through the scalar
  // FunctionSpace::evaluate / evaluate_jacobian: the same basis call and the
  // same accumulation order per component, with one basis evaluation shared
  // by the components.  Any other space takes the generic path.
  std::shared_ptr<const svmp::FE::elements::Element> scalar_element;
  std::size_t scalar_dofs = 0u;
  std::size_t product_components = 0u;
  if (allow_scalar_product_fast_path) {
    const auto* product =
        dynamic_cast<const svmp::FE::spaces::ProductSpace*>(
            space.get());
    if (product != nullptr &&
        typeid(*product) == typeid(svmp::FE::spaces::ProductSpace) &&
        product->base_space() != nullptr) {
      const auto& base = *product->base_space();
      auto element = base.element_ptr();
      if (typeid(base) == typeid(svmp::FE::spaces::H1Space) &&
          element != nullptr && !element->basis().is_vector_valued() &&
          element->num_dofs() > 0u &&
          element->num_dofs() == product->scalar_dofs_per_component() &&
          product->value_dimension() >= 1 &&
          product->value_dimension() <= 3) {
        scalar_dofs = element->num_dofs();
        product_components =
            static_cast<std::size_t>(product->value_dimension());
        scalar_element = std::move(element);
      }
    }
  }

  SnapshotVectorEvaluator evaluator;
  evaluator.value =
      [space,
       scratch,
       cell_coefficients,
       scalar_element,
       scalar_dofs,
       product_components](
          svmp::FE::GlobalIndex cell,
          const std::array<svmp::FE::Real, 3>& reference_point,
          const svmp::FE::geometry::CutQuadratureProvenance&) {
        const auto& coefficients = cell_coefficients(cell, /*gradient=*/false);
        const svmp::FE::spaces::FunctionSpace::Value reference_value{
            reference_point[0], reference_point[1], reference_point[2]};
        if (scalar_element != nullptr &&
            coefficients.size() == scalar_dofs * product_components) {
          auto& values = scratch->basis_values;
          values.assign(scalar_dofs, svmp::FE::Real{0.0});
          scalar_element->basis().evaluate_values(reference_value, values);
          std::array<svmp::FE::Real, 3> result{};
          for (std::size_t component = 0u;
               component < product_components;
               ++component) {
            const svmp::FE::Real* component_coefficients =
                coefficients.data() + component * scalar_dofs;
            svmp::FE::Real component_value{0.0};
            for (std::size_t i = 0u; i < scalar_dofs; ++i) {
              component_value += values[i] * component_coefficients[i];
            }
            result[component] = component_value;
          }
          return result;
        }
        const auto value =
            space->element_space(cell).evaluate(reference_value, coefficients);
        return std::array<svmp::FE::Real, 3>{
            value[0], value[1], value[2]};
      };
  evaluator.physical_gradient =
      [mesh_access,
       space,
       context,
       name,
       scratch,
       cell_coefficients,
       scalar_element,
       scalar_dofs,
       product_components](
          svmp::FE::GlobalIndex cell,
          const std::array<svmp::FE::Real, 3>& reference_point,
          const svmp::FE::geometry::CutQuadratureProvenance&) {
        const auto& coefficients = cell_coefficients(cell, /*gradient=*/true);
        const svmp::FE::spaces::FunctionSpace::Value reference_value{
            reference_point[0], reference_point[1], reference_point[2]};
        std::array<std::array<svmp::FE::Real, 3>, 3> reference_jacobian{};
        if (scalar_element != nullptr &&
            coefficients.size() == scalar_dofs * product_components) {
          auto& gradients = scratch->basis_gradients;
          gradients.assign(scalar_dofs, svmp::FE::basis::Gradient{});
          scalar_element->basis().evaluate_gradients(
              reference_value, gradients);
          for (std::size_t component = 0u;
               component < product_components;
               ++component) {
            const svmp::FE::Real* component_coefficients =
                coefficients.data() + component * scalar_dofs;
            std::array<svmp::FE::Real, 3> row{};
            for (std::size_t i = 0u; i < scalar_dofs; ++i) {
              for (std::size_t direction = 0u; direction < 3u;
                   ++direction) {
                row[direction] +=
                    gradients[i][direction] * component_coefficients[i];
              }
            }
            reference_jacobian[component] = row;
          }
        } else {
          const auto jacobian = space->element_space(cell).evaluate_jacobian(
              reference_value, coefficients);
          for (std::size_t row = 0u; row < 3u; ++row) {
            for (std::size_t column = 0u; column < 3u; ++column) {
              reference_jacobian[row][column] = jacobian(row, column);
            }
          }
        }
        auto& state = *scratch;
        if (!state.mapping_valid || state.mapping_cell != cell) {
          state.mapping_valid = false;
          state.affine_inverse_valid = false;
          auto mapping = state.mappings.find(cell);
          if (mapping == state.mappings.end()) {
            mapping =
                state.mappings
                    .emplace(cell,
                             createCellGeometryMapping(*mesh_access, cell))
                    .first;
          }
          if (!mapping->second) {
            throw std::runtime_error(
                context + " could not construct the " + name + "-gradient geometry mapping.");
          }
          const auto& cell_mapping = *mapping->second;
          state.mapping = &cell_mapping;
          state.mapping_affine =
              typeid(cell_mapping) ==
              typeid(svmp::FE::geometry::LinearMapping);
          state.mapping_cell = cell;
          state.mapping_valid = true;
        }
        svmp::FE::math::Vector<svmp::FE::Real, 3> xi{};
        xi[0] = reference_point[0];
        xi[1] = reference_point[1];
        xi[2] = reference_point[2];
        if (state.mapping_affine && !state.affine_inverse_valid) {
          state.affine_inverse = state.mapping->jacobian_inverse(xi);
          state.affine_inverse_valid = true;
        }
        const auto inverse_jacobian = state.mapping_affine
            ? state.affine_inverse
            : state.mapping->jacobian_inverse(xi);
        svmp::FE::interfaces::
            SnapshotVectorGradient
                physical_gradient{};
        for (std::size_t component = 0u; component < 3u;
             ++component) {
          for (std::size_t physical_direction = 0u;
               physical_direction < 3u; ++physical_direction) {
            for (std::size_t reference_direction = 0u;
                 reference_direction < 3u;
                 ++reference_direction) {
              physical_gradient[component][physical_direction] +=
                  reference_jacobian[component][reference_direction] *
                  inverse_jacobian(
                      reference_direction, physical_direction);
            }
          }
        }
        return physical_gradient;
      };
  return evaluator;
}

svmp::FE::interfaces::LevelSetGeometryScalarEvaluator
makeSnapshotScalarFieldEvaluator(
    const SnapshotFieldAccess& record,
    std::span<const svmp::FE::Real> solution,
    std::string_view diagnostic_context)
{
  const std::string context(diagnostic_context);
  const auto offset = record.dof_offset;
  if (!record.space || offset < 0 || record.components != 1 ||
      record.space->value_dimension() != 1) {
    throw std::runtime_error(
        context +
        " scalar field is incompatible with its diagnostic declaration.");
  }
  const auto cell_dofs_of = record.cell_dofs;
  const auto space = record.space;
  const auto coefficients_for_cell =
      [cell_dofs_of,
       offset,
       solution,
       context](svmp::FE::GlobalIndex cell) {
        const auto cell_dofs = cell_dofs_of(cell);
        std::vector<svmp::FE::Real> coefficients;
        coefficients.reserve(cell_dofs.size());
        for (const auto dof : cell_dofs) {
          if (dof < 0) {
            throw std::runtime_error(
                context +
                " scalar cell has a negative DOF.");
          }
          const auto index = static_cast<std::size_t>(offset + dof);
          if (index >= solution.size()) {
            throw std::runtime_error(
                context +
                " solution is too small for the scalar field.");
          }
          coefficients.push_back(solution[index]);
        }
        return coefficients;
      };
  svmp::FE::interfaces::LevelSetGeometryScalarEvaluator evaluator;
  evaluator.value =
      [space, coefficients_for_cell](
          svmp::FE::GlobalIndex cell,
          const std::array<svmp::FE::Real, 3>& reference_point,
          const svmp::FE::geometry::CutQuadratureProvenance&) {
        const auto coefficients = coefficients_for_cell(cell);
        const svmp::FE::spaces::FunctionSpace::Value point{
            reference_point[0], reference_point[1], reference_point[2]};
        const auto value = space->element_space(cell).evaluate(point, coefficients);
        return value[0];
      };
  evaluator.reference_gradient =
      [space, coefficients_for_cell](
          svmp::FE::GlobalIndex cell,
          const std::array<svmp::FE::Real, 3>& reference_point,
          const svmp::FE::geometry::CutQuadratureProvenance&) {
        const auto coefficients = coefficients_for_cell(cell);
        const svmp::FE::spaces::FunctionSpace::Value point{
            reference_point[0], reference_point[1], reference_point[2]};
        const auto gradient = space->element_space(cell).evaluate_gradient(point, coefficients);
        return std::array<svmp::FE::Real, 3>{
            gradient[0], gradient[1], gradient[2]};
      };
  return evaluator;
}


namespace {

[[nodiscard]] bool finitePoint(const std::array<svmp::FE::Real, 3>& point) noexcept
{
  return std::isfinite(point[0]) && std::isfinite(point[1]) &&
         std::isfinite(point[2]);
}

[[nodiscard]] svmp::FE::Real dot(const std::array<svmp::FE::Real, 3>& a,
                                 const std::array<svmp::FE::Real, 3>& b) noexcept
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

[[nodiscard]] std::array<svmp::FE::Real, 3> crossPoint(
    const std::array<svmp::FE::Real, 3>& a,
    const std::array<svmp::FE::Real, 3>& b) noexcept
{
  return {{
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
  }};
}

[[nodiscard]] svmp::FE::Real norm(const std::array<svmp::FE::Real, 3>& point) noexcept
{
  return std::sqrt(dot(point, point));
}

[[noreturn]] void throwText(std::string_view text)
{
  throw std::invalid_argument(std::string(text));
}

// The frame of point @p point_index of the BoundarySubset rule @p record.
BoundarySubsetPointFrame boundarySubsetFrame(
    const LevelSetGeometryRuleRecord& record,
    std::size_t point_index,
    svmp::FE::geometry::CutIntegrationSide active_side,
    const SnapshotVectorEvaluator& field,
    const SnapshotSampleTexts& texts)
{
  using svmp::FE::Real;
  const auto& physical = record.physical_rule.points[point_index];
  const auto& reference = record.reference_rule.points[point_index];
  BoundarySubsetPointFrame frame;
  frame.weight = physical.physical_weight;
  if (!std::isfinite(frame.weight) || !(frame.weight > Real{0.0}) ||
      !finitePoint(physical.normal) ||
      !finitePoint(physical.boundary_normal)) {
    throwText(texts.invalid_boundary_subset_geometry);
  }
  frame.point = physical.physical_point;
  auto normal = physical.normal;
  if (active_side == svmp::FE::geometry::CutIntegrationSide::Positive) {
    for (auto& component : normal) {
      component = -component;
    }
  }
  const auto boundary_normal = physical.boundary_normal;
  const Real normal_norm = norm(normal);
  const Real boundary_normal_norm = norm(boundary_normal);
  if (!(normal_norm > Real{0.0}) || !(boundary_normal_norm > Real{0.0}) ||
      !std::isfinite(normal_norm) || !std::isfinite(boundary_normal_norm)) {
    throwText(texts.degenerate_boundary_subset_normal);
  }
  for (auto& component : normal) {
    component /= normal_norm;
  }
  std::array<Real, 3> unit_boundary_normal = boundary_normal;
  for (auto& component : unit_boundary_normal) {
    component /= boundary_normal_norm;
  }
  frame.normal = normal;
  frame.boundary_normal = unit_boundary_normal;
  frame.cosine = std::clamp(dot(normal, unit_boundary_normal), Real{-1.0}, Real{1.0});
  frame.interior_cosine = -frame.cosine;
  frame.interior_angle =
      std::acos(std::clamp(frame.interior_cosine, Real{-1.0}, Real{1.0}));
  std::array<Real, 3> conormal{};
  for (std::size_t component = 0; component < 3u; ++component) {
    conormal[component] =
        normal[component] - frame.cosine * unit_boundary_normal[component];
  }
  const Real conormal_norm = norm(conormal);
  if (!(conormal_norm > Real{0.0}) || !std::isfinite(conormal_norm)) {
    throwText(texts.degenerate_conormal);
  }
  for (auto& component : conormal) {
    component /= conormal_norm;
  }
  auto tangent = crossPoint(unit_boundary_normal, conormal);
  const Real tangent_norm = norm(tangent);
  if (!(tangent_norm > Real{0.0}) || !std::isfinite(tangent_norm)) {
    throwText(texts.degenerate_tangent);
  }
  for (auto& component : tangent) {
    component /= tangent_norm;
  }
  frame.conormal = conormal;
  frame.tangent = tangent;
  frame.field_value = field.value(record.reference_rule.provenance.parent_entity,
                                  reference.parent_coordinate,
                                  record.reference_rule.provenance);
  if (!finitePoint(frame.field_value)) {
    throwText(texts.nonfinite_boundary_subset_field);
  }
  frame.conormal_component = dot(frame.field_value, conormal);
  return frame;
}

// The frame of point @p point_index of the ExteriorBoundary rule @p record.
ExteriorBoundaryPointFrame exteriorBoundaryFrame(
    const LevelSetGeometryRuleRecord& record,
    std::size_t point_index,
    const SnapshotVectorEvaluator& field,
    const SnapshotSampleTexts& texts)
{
  using svmp::FE::Real;
  const auto& physical = record.physical_rule.points[point_index];
  const auto& reference = record.reference_rule.points[point_index];
  ExteriorBoundaryPointFrame frame;
  frame.weight = physical.physical_weight;
  if (!std::isfinite(frame.weight) || !(frame.weight > Real{0.0}) ||
      !finitePoint(physical.boundary_normal)) {
    throwText(texts.invalid_exterior_boundary_geometry);
  }
  frame.point = physical.physical_point;
  auto boundary_normal = physical.boundary_normal;
  const Real boundary_normal_norm = norm(boundary_normal);
  if (!(boundary_normal_norm > Real{0.0}) || !std::isfinite(boundary_normal_norm)) {
    throwText(texts.degenerate_exterior_boundary_normal);
  }
  for (auto& component : boundary_normal) {
    component /= boundary_normal_norm;
  }
  frame.boundary_normal = boundary_normal;
  frame.field_value = field.value(record.reference_rule.provenance.parent_entity,
                                  reference.parent_coordinate,
                                  record.reference_rule.provenance);
  if (!finitePoint(frame.field_value)) {
    throwText(texts.nonfinite_exterior_boundary_field);
  }
  frame.normal_component = dot(frame.field_value, boundary_normal);
  Real tangential_squared = Real{0.0};
  for (std::size_t component = 0; component < 3u; ++component) {
    frame.tangential_part[component] =
        frame.field_value[component] -
        frame.normal_component * boundary_normal[component];
    tangential_squared +=
        frame.tangential_part[component] * frame.tangential_part[component];
  }
  if (!std::isfinite(tangential_squared) || tangential_squared < Real{0.0}) {
    throwText(texts.nonfinite_tangential_part);
  }
  frame.tangential_squared = tangential_squared;
  frame.tangential_magnitude = std::sqrt(tangential_squared);
  return frame;
}

// The frame kinds a frame quantity belongs to (bit 0: BoundarySubset, bit 1:
// ExteriorBoundary) and its component count.
struct FrameQuantityShape {
  std::uint8_t frames{0};
  std::uint8_t components{1};
};

[[nodiscard]] std::optional<FrameQuantityShape> frameQuantityShape(std::uint16_t index) noexcept
{
  constexpr std::uint8_t kSubset = 1u;
  constexpr std::uint8_t kExterior = 2u;
  switch (static_cast<SnapshotFrameQuantity>(index)) {
  case SnapshotFrameQuantity::Point:
  case SnapshotFrameQuantity::BoundaryNormal:
  case SnapshotFrameQuantity::FieldValue:
    return FrameQuantityShape{kSubset | kExterior, 3u};
  case SnapshotFrameQuantity::Normal:
  case SnapshotFrameQuantity::Conormal:
  case SnapshotFrameQuantity::Tangent:
    return FrameQuantityShape{kSubset, 3u};
  case SnapshotFrameQuantity::Cosine:
  case SnapshotFrameQuantity::InteriorCosine:
  case SnapshotFrameQuantity::InteriorAngle:
  case SnapshotFrameQuantity::ConormalComponent:
    return FrameQuantityShape{kSubset, 1u};
  case SnapshotFrameQuantity::TangentialPart:
    return FrameQuantityShape{kExterior, 3u};
  case SnapshotFrameQuantity::NormalComponent:
  case SnapshotFrameQuantity::TangentialSquared:
  case SnapshotFrameQuantity::TangentialMagnitude:
    return FrameQuantityShape{kExterior, 1u};
  }
  return std::nullopt;
}

[[nodiscard]] std::size_t frameIndex(SnapshotFrameKind kind) noexcept
{
  return static_cast<std::size_t>(kind);
}

// The values of @p quantity at a point of @p frame (law outputs in
// @p law_outputs).
[[nodiscard]] std::span<const svmp::FE::Real> quantityValues(
    const SnapshotPointFrame& frame,
    const SampleQuantity& quantity,
    std::span<const svmp::FE::Real> law_outputs) noexcept
{
  using Q = SnapshotFrameQuantity;
  if (quantity.source == SampleQuantity::Source::Law) {
    return law_outputs.subspan(quantity.index, 1u);
  }
  const auto q = static_cast<Q>(quantity.index);
  if (frame.kind == SnapshotFrameKind::BoundarySubset) {
    const auto& f = *frame.boundary_subset;
    switch (q) {
    case Q::Point: return f.point;
    case Q::BoundaryNormal: return f.boundary_normal;
    case Q::FieldValue: return f.field_value;
    case Q::Normal: return f.normal;
    case Q::Cosine: return {&f.cosine, 1u};
    case Q::InteriorCosine: return {&f.interior_cosine, 1u};
    case Q::InteriorAngle: return {&f.interior_angle, 1u};
    case Q::Conormal: return f.conormal;
    case Q::Tangent: return f.tangent;
    case Q::ConormalComponent: return {&f.conormal_component, 1u};
    default: return {};
    }
  }
  const auto& f = *frame.exterior_boundary;
  switch (q) {
  case Q::Point: return f.point;
  case Q::BoundaryNormal: return f.boundary_normal;
  case Q::FieldValue: return f.field_value;
  case Q::NormalComponent: return {&f.normal_component, 1u};
  case Q::TangentialPart: return f.tangential_part;
  case Q::TangentialSquared: return {&f.tangential_squared, 1u};
  case Q::TangentialMagnitude: return {&f.tangential_magnitude, 1u};
  default: return {};
  }
}

[[nodiscard]] bool quantityInFrame(const SampleQuantity& quantity,
                                   SnapshotFrameKind frame,
                                   std::size_t law_output_count,
                                   bool has_law) noexcept
{
  if (quantity.source == SampleQuantity::Source::Law) {
    return has_law && quantity.components == 1u &&
           quantity.index < law_output_count;
  }
  const auto shape = frameQuantityShape(quantity.index);
  return shape.has_value() && shape->components == quantity.components &&
         (shape->frames & (1u << frameIndex(frame))) != 0u;
}

// Structural checks of a sample specification (a caller's programming error).
void requireWellFormed(const SnapshotSampleSpec& spec)
{
  for (std::size_t index = 1; index < spec.markers.size(); ++index) {
    if (!(spec.markers[index - 1].marker < spec.markers[index].marker)) {
      throw std::invalid_argument(
          "snapshot sample specification requires strictly ascending boundary markers");
    }
  }
  const bool has_law = spec.law != nullptr;
  for (const auto& moment : spec.moments) {
    if (!quantityInFrame(moment.quantity, moment.frame, spec.law_output_count, has_law) ||
        (moment.kind == SampleMomentKind::AbsoluteIntegral &&
         moment.quantity.components != 1u)) {
      throw std::invalid_argument(
          "snapshot sample specification has a moment whose quantity its frame or law does not provide");
    }
  }
  if (spec.census_quantity.has_value() &&
      (!quantityInFrame(*spec.census_quantity, spec.census_frame, spec.law_output_count, has_law) ||
       spec.census_quantity->components != 1u)) {
    throw std::invalid_argument(
        "snapshot sample specification has a census quantity that is not one component of its frame or law");
  }
}

} // namespace

SampleQuantity frameQuantity(SnapshotFrameQuantity quantity) noexcept
{
  const auto index = static_cast<std::uint16_t>(quantity);
  const auto shape = frameQuantityShape(index);
  return SampleQuantity{SampleQuantity::Source::Frame, index,
                        shape.has_value() ? shape->components : std::uint8_t{0}};
}

SnapshotSampleAccumulators sampleSnapshot(
    const LevelSetGeometrySnapshot& snapshot,
    const SnapshotSampleSpec& spec)
{
  using svmp::FE::Real;
  const auto& texts = spec.texts;
  if (!snapshot.revision().complete()) {
    throwText(texts.incomplete_revision);
  }
  if (spec.active_side != svmp::FE::geometry::CutIntegrationSide::Negative &&
      spec.active_side != svmp::FE::geometry::CutIntegrationSide::Positive) {
    throwText(texts.inactive_side);
  }
  if (!spec.markers.empty() &&
      (spec.field == nullptr || !spec.field->canEvaluateValue())) {
    throwText(texts.missing_field);
  }
  requireWellFormed(spec);

  std::size_t width = 0u;
  for (const auto& moment : spec.moments) {
    width += sampleMomentWidth(moment);
  }
  SnapshotSampleAccumulators samples;
  samples.moments = spec.moments;
  if (spec.census_quantity.has_value()) {
    samples.census_frame = spec.census_frame;
  }
  samples.markers.reserve(spec.markers.size());
  for (const auto& marker : spec.markers) {
    SnapshotSampleAccumulators::Marker entry;
    entry.marker = marker.marker;
    entry.sums.assign(width, Real{0.0});
    samples.markers.push_back(std::move(entry));
  }

  // The census counts are threshold counts of the census quantity at zero
  // (unweighted): above, below, and the remainder (zero or NaN) as zero.
  post::ThresholdReductionDefinition above_zero;
  above_zero.sense = post::ThresholdSense::Above;
  above_zero.threshold = Real{0.0};
  above_zero.weighted = false;
  auto below_zero = above_zero;
  below_zero.sense = post::ThresholdSense::Below;
  std::vector<post::ThresholdReductionResult> above(spec.markers.size());
  std::vector<post::ThresholdReductionResult> below(spec.markers.size());

  std::vector<Real> law_outputs(spec.law_output_count, Real{0.0});
  const auto add_point = [&](std::size_t marker_index,
                             const SnapshotPointFrame& frame,
                             Real weight) {
    const auto& marker = spec.markers[marker_index];
    if (spec.law != nullptr) {
      std::fill(law_outputs.begin(), law_outputs.end(), Real{0.0});
      const std::span<const Real> field_values =
          frame.kind == SnapshotFrameKind::BoundarySubset
              ? std::span<const Real>(frame.boundary_subset->field_value)
              : std::span<const Real>(frame.exterior_boundary->field_value);
      spec.law(frame,
               SnapshotLawInputs{marker.tags, field_values, marker.coefficients},
               law_outputs);
    }
    auto& entry = samples.markers[marker_index];
    const auto kind = frameIndex(frame.kind);
    ++entry.point_counts[kind];
    entry.measures[kind] += weight;
    std::size_t offset = 0u;
    for (const auto& moment : spec.moments) {
      if (moment.frame == frame.kind) {
        const auto values = quantityValues(frame, moment.quantity, law_outputs);
        switch (moment.kind) {
        case SampleMomentKind::Integral:
          for (std::size_t component = 0u; component < values.size(); ++component) {
            entry.sums[offset + component] += values[component] * weight;
          }
          break;
        case SampleMomentKind::SquaredNorm: {
          Real squared = values[0] * values[0];
          for (std::size_t component = 1u; component < values.size(); ++component) {
            squared += values[component] * values[component];
          }
          entry.sums[offset] += squared * weight;
          break;
        }
        case SampleMomentKind::AbsoluteIntegral:
          entry.sums[offset] += std::abs(values[0]) * weight;
          break;
        }
      }
      offset += sampleMomentWidth(moment);
    }
    if (spec.census_quantity.has_value() && spec.census_frame == frame.kind) {
      post::ReductionSample sample;
      sample.value = quantityValues(frame, *spec.census_quantity, law_outputs)[0];
      sample.weight = weight;
      post::ReductionEvaluator::accumulateThreshold(above_zero, sample, above[marker_index]);
      post::ReductionEvaluator::accumulateThreshold(below_zero, sample, below[marker_index]);
    }
  };

  const auto exterior_role = activeExteriorBoundaryRole(spec.active_side);
  forEachOwnedRetainedRule(snapshot, [&](const LevelSetGeometryRuleRecord& record) {
    if (record.role != LevelSetGeometryRuleRole::Contact &&
        record.role != exterior_role) {
      return;
    }
    const auto found = std::lower_bound(
        spec.markers.begin(), spec.markers.end(), record.physical_boundary_marker,
        [](const SnapshotSampleMarker& marker, int value) { return marker.marker < value; });
    if (found == spec.markers.end() ||
        found->marker != record.physical_boundary_marker) {
      return;
    }
    const auto marker_index =
        static_cast<std::size_t>(std::distance(spec.markers.begin(), found));
    if (record.reference_rule.points.size() != record.physical_rule.points.size()) {
      throwText(texts.mismatched_rule_points);
    }
    if (record.role == exterior_role) {
      for (std::size_t point_index = 0; point_index < record.physical_rule.points.size();
           ++point_index) {
        const auto point = exteriorBoundaryFrame(record, point_index, *spec.field, texts);
        add_point(marker_index,
                  SnapshotPointFrame{SnapshotFrameKind::ExteriorBoundary, nullptr, &point},
                  point.weight);
      }
      return;
    }
    for (std::size_t point_index = 0; point_index < record.physical_rule.points.size();
         ++point_index) {
      const auto point = boundarySubsetFrame(record, point_index, spec.active_side,
                                             *spec.field, texts);
      add_point(marker_index,
                SnapshotPointFrame{SnapshotFrameKind::BoundarySubset, &point, nullptr},
                point.weight);
    }
  });
  for (std::size_t index = 0; index < samples.markers.size(); ++index) {
    samples.markers[index].census_above = above[index].matching_count;
    samples.markers[index].census_below = below[index].matching_count;
  }
  return samples;
}

void reduceSnapshotSamples(SnapshotSampleAccumulators& samples,
                           const systems::CollectiveCommunicator& comm)
{
  const auto sum_count = [&comm](std::uint64_t local) {
    return static_cast<std::uint64_t>(
        systems::collectiveSumSize(static_cast<std::size_t>(local), comm));
  };
  const auto sum_real = [&comm](svmp::FE::Real local) {
    return static_cast<svmp::FE::Real>(
        systems::collectiveSumDouble(static_cast<double>(local), comm));
  };
  for (auto& marker : samples.markers) {
    for (auto& count : marker.point_counts) {
      count = sum_count(count);
    }
    for (auto& measure : marker.measures) {
      measure = sum_real(measure);
    }
    for (auto& sum : marker.sums) {
      sum = sum_real(sum);
    }
    marker.census_above = sum_count(marker.census_above);
    marker.census_below = sum_count(marker.census_below);
  }
}

SignCensus signCensusOf(svmp::FE::Real measure, std::uint64_t above, std::uint64_t below) noexcept
{
  if (!(measure > svmp::FE::Real{0.0})) {
    return SignCensus::Absent;
  }
  if (above != 0u && below != 0u) {
    return SignCensus::Mixed;
  }
  if (above != 0u) {
    return SignCensus::Positive;
  }
  if (below != 0u) {
    return SignCensus::Negative;
  }
  return SignCensus::Zero;
}

SnapshotSampleSummary finalizeSnapshotSamples(
    const SnapshotSampleAccumulators& samples)
{
  using svmp::FE::Real;
  SnapshotSampleSummary summary;
  summary.markers.reserve(samples.markers.size());
  for (const auto& marker : samples.markers) {
    SnapshotSampleSummary::Marker entry;
    entry.marker = marker.marker;
    entry.point_counts = marker.point_counts;
    entry.measures = marker.measures;
    entry.means.reserve(marker.sums.size());
    std::size_t offset = 0u;
    for (const auto& moment : samples.moments) {
      const Real measure = marker.measures[frameIndex(moment.frame)];
      const auto width = sampleMomentWidth(moment);
      if (measure > Real{0.0}) {
        const Real inverse_measure = Real{1.0} / measure;
        for (std::size_t component = 0u; component < width; ++component) {
          entry.means.emplace_back(marker.sums.at(offset + component) * inverse_measure);
        }
      } else {
        entry.means.insert(entry.means.end(), width, std::nullopt);
      }
      offset += width;
    }
    if (samples.census_frame.has_value()) {
      entry.census = signCensusOf(marker.measures[frameIndex(*samples.census_frame)],
                                  marker.census_above, marker.census_below);
    }
    summary.markers.push_back(std::move(entry));
  }
  return summary;
}

std::vector<CentroidSecantKinematics> deriveCentroidSecantKinematics(
    const CentroidSecantEndpoint& previous,
    std::uint64_t current_step,
    svmp::FE::Real current_stage_time,
    std::span<const CentroidSample> current)
{
  using svmp::FE::Real;
  std::vector<CentroidSecantKinematics> result;
  if (current_step <= previous.accepted_step) {
    return result;
  }
  const Real stage_time_interval = current_stage_time - previous.stage_time;
  if (!std::isfinite(previous.accepted_time) ||
      !std::isfinite(previous.stage_time) ||
      !std::isfinite(current_stage_time) ||
      !std::isfinite(stage_time_interval) ||
      !(stage_time_interval > Real{0.0}) ||
      previous.stage_state_revision == 0u ||
      previous.snapshot_revision_key == 0u) {
    return result;
  }

  const Real direction_tolerance =
      Real{64.0} * std::numeric_limits<Real>::epsilon();
  result.reserve(current.size());
  for (const auto& sample : current) {
    const auto earlier = std::find_if(
        previous.samples.begin(), previous.samples.end(),
        [&](const CentroidSample& candidate) { return candidate.marker == sample.marker; });
    if (earlier == previous.samples.end() ||
        !(sample.measure > Real{0.0}) ||
        !(earlier->measure > Real{0.0}) ||
        !sample.mean_field_speed.has_value() ||
        !earlier->mean_field_speed.has_value() ||
        !finitePoint(sample.mean_position) ||
        !finitePoint(earlier->mean_position) ||
        !finitePoint(sample.mean_direction) ||
        !finitePoint(earlier->mean_direction)) {
      continue;
    }
    const Real current_direction_norm = norm(sample.mean_direction);
    const Real previous_direction_norm = norm(earlier->mean_direction);
    if (!std::isfinite(current_direction_norm) ||
        !std::isfinite(previous_direction_norm) ||
        !(current_direction_norm > direction_tolerance) ||
        !(previous_direction_norm > direction_tolerance)) {
      continue;
    }
    Real direction_alignment = Real{0.0};
    for (std::size_t component = 0u; component < 3u; ++component) {
      direction_alignment +=
          sample.mean_direction[component] / current_direction_norm *
          earlier->mean_direction[component] / previous_direction_norm;
    }
    if (!std::isfinite(direction_alignment) ||
        !(direction_alignment > Real{0.0})) {
      continue;
    }
    std::array<Real, 3> projection_direction{};
    for (std::size_t component = 0u; component < 3u; ++component) {
      projection_direction[component] =
          sample.mean_direction[component] / current_direction_norm +
          earlier->mean_direction[component] / previous_direction_norm;
    }
    const Real projection_norm = norm(projection_direction);
    if (!std::isfinite(projection_norm) ||
        !(projection_norm > direction_tolerance)) {
      continue;
    }
    Real projected_displacement = Real{0.0};
    for (std::size_t component = 0u; component < 3u; ++component) {
      projection_direction[component] /= projection_norm;
      projected_displacement +=
          (sample.mean_position[component] - earlier->mean_position[component]) *
          projection_direction[component];
    }
    const Real geometric_speed = projected_displacement / stage_time_interval;
    const Real field_speed = *sample.mean_field_speed;
    const Real mismatch = field_speed - geometric_speed;
    if (!std::isfinite(geometric_speed) || !std::isfinite(field_speed) ||
        !std::isfinite(mismatch)) {
      continue;
    }
    result.push_back(CentroidSecantKinematics{
        .boundary_marker = sample.marker,
        .previous_accepted_step = previous.accepted_step,
        .previous_accepted_time = previous.accepted_time,
        .previous_stage_time = previous.stage_time,
        .previous_stage_state_revision = previous.stage_state_revision,
        .previous_snapshot_revision_key = previous.snapshot_revision_key,
        .stage_time_interval = stage_time_interval,
        .previous_mean_position = earlier->mean_position,
        .projection_direction = projection_direction,
        .projected_centroid_speed = geometric_speed,
        .mean_field_speed = field_speed,
        .field_minus_geometric_speed = mismatch,
    });
  }
  return result;
}

std::optional<std::size_t> centroidSecantKinematicsFailure(
    const CentroidSecantKinematics& secant,
    const CentroidSample& current,
    svmp::FE::Real current_stage_time,
    svmp::FE::Real factor) noexcept
{
  using svmp::FE::Real;
  Real direction_norm_squared = Real{0.0};
  Real projected_displacement = Real{0.0};
  for (std::size_t component = 0u; component < 3u; ++component) {
    direction_norm_squared +=
        secant.projection_direction[component] * secant.projection_direction[component];
    projected_displacement +=
        (current.mean_position[component] - secant.previous_mean_position[component]) *
        secant.projection_direction[component];
  }
  if (!systems::finiteValuesAgree(std::sqrt(direction_norm_squared), Real{1.0}, factor)) {
    return 0u;
  }
  if (!systems::finiteValuesAgree(secant.stage_time_interval,
                                  current_stage_time - secant.previous_stage_time, factor)) {
    return 1u;
  }
  if (!systems::finiteValuesAgree(secant.projected_centroid_speed,
                                  projected_displacement / secant.stage_time_interval, factor)) {
    return 2u;
  }
  if (!current.mean_field_speed.has_value() ||
      !systems::finiteValuesAgree(secant.mean_field_speed, *current.mean_field_speed, factor)) {
    return 3u;
  }
  if (!systems::finiteValuesAgree(secant.field_minus_geometric_speed,
                                  secant.mean_field_speed - secant.projected_centroid_speed, factor)) {
    return 4u;
  }
  return std::nullopt;
}

} // namespace interfaces
} // namespace FE
} // namespace svmp
