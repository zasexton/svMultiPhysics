/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/FunctionalForms.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"

#include "Core/FEException.h"
#include "Systems/EnergyBalanceLedger.h"
#include "Systems/FESystem.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>

namespace svmp {
namespace FE {
namespace systems {

namespace {

[[nodiscard]] bool isBlank(std::string_view text) noexcept
{
    return text.find_first_not_of(" \t\r\n") == std::string_view::npos;
}

/// The number of integrals of a sum (+, -, unary -) of integrals; none when
/// the tree is not such a sum.
[[nodiscard]] std::optional<std::size_t> integralCount(const forms::FormExprNode& node)
{
    const auto children = node.childrenShared();
    switch (node.type()) {
    case forms::FormExprType::Add:
    case forms::FormExprType::Subtract: {
        if (children.size() != 2u || !children[0] || !children[1]) {
            return std::nullopt;
        }
        const auto left = integralCount(*children[0]);
        const auto right = left ? integralCount(*children[1]) : std::nullopt;
        if (!right) {
            return std::nullopt;
        }
        return *left + *right;
    }
    case forms::FormExprType::Negate:
        if (children.size() != 1u || !children[0]) {
            return std::nullopt;
        }
        return integralCount(*children[0]);
    case forms::FormExprType::CellIntegral:
    case forms::FormExprType::BoundaryIntegral:
    case forms::FormExprType::InteriorFaceIntegral:
    case forms::FormExprType::InterfaceIntegral:
    case forms::FormExprType::CutVolumeIntegral:
        return std::size_t{1};
    default:
        return std::nullopt;
    }
}

/// Whether a sum of integrals has an interior-facet (dS) term.
[[nodiscard]] bool hasInteriorFaceIntegral(const forms::FormExprNode& node)
{
    if (node.type() == forms::FormExprType::InteriorFaceIntegral) {
        return true;
    }
    if (node.type() != forms::FormExprType::Add && node.type() != forms::FormExprType::Subtract &&
        node.type() != forms::FormExprType::Negate) {
        return false;
    }
    for (const auto& child : node.childrenShared()) {
        if (child && hasInteriorFaceIntegral(*child)) {
            return true;
        }
    }
    return false;
}

/// Whether the tree has an integral (a measure).
[[nodiscard]] bool hasIntegral(const forms::FormExprNode& node)
{
    switch (node.type()) {
    case forms::FormExprType::CellIntegral:
    case forms::FormExprType::BoundaryIntegral:
    case forms::FormExprType::InteriorFaceIntegral:
    case forms::FormExprType::InterfaceIntegral:
    case forms::FormExprType::CutVolumeIntegral:
        return true;
    default:
        break;
    }
    for (const auto& child : node.childrenShared()) {
        if (child && hasIntegral(*child)) {
            return true;
        }
    }
    return false;
}

} // namespace

const char* functionalKindName(FunctionalKind kind) noexcept
{
    switch (kind) {
    case FunctionalKind::Stored:
        return "stored";
    case FunctionalKind::Power:
        return "power";
    case FunctionalKind::DissipationRate:
        return "dissipation_rate";
    case FunctionalKind::Measure:
        return "measure";
    case FunctionalKind::Integral:
        return "integral";
    }
    return "unknown";
}

bool isSumOfIntegrals(const forms::FormExpr& form)
{
    return form.isValid() && form.node() != nullptr && integralCount(*form.node()).has_value();
}

bool isSingleIntegral(const forms::FormExpr& form)
{
    return form.isValid() && form.node() != nullptr && integralCount(*form.node()) == std::size_t{1};
}

namespace {

/// Throws unless @p kind is valid and @p form is a measured 0-form.
void requireMeasuredZeroForm(const std::string& where, FunctionalKind kind, const forms::FormExpr& form)
{
    FE_THROW_IF(std::string_view(functionalKindName(kind)) == "unknown", InvalidArgumentException,
                where + "the kind is invalid");
    FE_THROW_IF(!isSumOfIntegrals(form), InvalidArgumentException,
                where + "the form must be a sum of integrals (state it with a measure: dx, ds, dI, dL, "
                        "dCutVolume)");
    FE_THROW_IF(hasInteriorFaceIntegral(*form.node()), InvalidArgumentException,
                where + "the form has an interior-facet integral (dS), which a functional evaluator does not "
                        "integrate; state the functional with dx, ds, dI, dL or dCutVolume");
    FE_THROW_IF(form.hasTest() || form.hasTrial(), InvalidArgumentException,
                where + "the form must not contain a test or trial function (a functional is a 0-form)");
}

/// The measure of one integral node, as an author writes it.
[[nodiscard]] const char* measureName(const forms::FormExprNode& node)
{
    switch (node.type()) {
    case forms::FormExprType::CellIntegral:
        return "dx";
    case forms::FormExprType::BoundaryIntegral:
        return "ds";
    case forms::FormExprType::InteriorFaceIntegral:
        return "dS";
    case forms::FormExprType::InterfaceIntegral:
        return node.exteriorBoundaryMeasure() != nullptr ? "ds(BoundaryDomain)" : "dI or dL";
    case forms::FormExprType::CutVolumeIntegral:
        return "dCutVolume";
    default:
        return "a sum of integrals";
    }
}

} // namespace

Quantity quantity(std::string name, FunctionalKind kind, forms::FormExpr measured_form)
{
    requireMeasuredZeroForm("FE::systems::quantity('" + name + "'): ", kind, measured_form);
    Quantity out;
    out.name_ = std::move(name);
    out.kind_ = kind;
    out.form_ = std::move(measured_form);
    return out;
}

forms::BoundaryFunctional inputFunctional(const Quantity& quantity)
{
    const std::string where = "FE::systems::inputFunctional('" + quantity.name() + "'): ";
    FE_THROW_IF(!quantity.isValid(), InvalidArgumentException, where + "invalid quantity");
    const auto& node = *quantity.form().node();
    if (node.type() == forms::FormExprType::CellIntegral) {
        forms::BoundaryFunctional functional;
        functional.integrand = forms::FormExpr(node.childrenShared().at(0));
        functional.boundary_marker = -1;
        functional.name = quantity.name();
        functional.reduction = forms::BoundaryFunctional::Reduction::Sum;
        functional.is_domain_functional = true;
        return functional;
    }
    const bool boundary = node.type() == forms::FormExprType::BoundaryIntegral ||
                          (node.type() == forms::FormExprType::InterfaceIntegral &&
                           node.exteriorBoundaryMeasure() != nullptr);
    FE_THROW_IF(!boundary, InvalidArgumentException,
                where + "an auxiliary input is one integral over the exterior boundary or the cells, "
                        "integrand.ds(marker), integrand.ds(BoundaryDomain) or integrand.dx(); the form is " +
                    std::string(measureName(node)));
    FE_THROW_IF(node.type() == forms::FormExprType::BoundaryIntegral && node.boundaryMarker().value_or(-1) < 0,
                InvalidArgumentException,
                where + "ds() over every boundary names no marker; integrate over ds(marker)");
    return forms::boundaryFunctional(quantity.form(), quantity.name());
}

void declareFunctionalForm(FESystem& system, FunctionalFormDeclaration declaration)
{
    const std::string where = "FE::systems::declareFunctionalForm('" + declaration.name + "'): ";
    FE_THROW_IF(system.isSetup(), InvalidArgumentException,
                where + "functionals cannot be declared after setup");
    FE_THROW_IF(isBlank(declaration.name), InvalidArgumentException, where + "the name must be nonempty");
    FE_THROW_IF(isBlank(declaration.owner), InvalidArgumentException, where + "the owner must be nonempty");
    requireMeasuredZeroForm(where, declaration.kind, declaration.form);
    auto& store = system.attachment<FunctionalFormStore>();
    FE_THROW_IF(std::any_of(store.declarations.begin(), store.declarations.end(),
                            [&](const FunctionalFormDeclaration& existing) {
                                return existing.name == declaration.name;
                            }),
                InvalidArgumentException, where + "a functional of this name is already declared");
    store.declarations.push_back(std::move(declaration));
}

std::span<const FunctionalFormDeclaration> functionalForms(const FESystem& system) noexcept
{
    const auto* store = system.findAttachment<FunctionalFormStore>();
    if (store == nullptr) {
        return {};
    }
    return store->declarations;
}

std::optional<forms::FormExpr> functionalForm(const FESystem& system, std::string_view prefix, std::string_view name)
{
    for (const auto& declaration : functionalForms(system)) {
        const std::string_view declared(declaration.name);
        if (declared.size() == prefix.size() + name.size() && declared.substr(0, prefix.size()) == prefix &&
            declared.substr(prefix.size()) == name) {
            return declaration.form;
        }
    }
    return std::nullopt;
}

void declareBoundaryFunctionalForm(FESystem& system, BoundaryFunctionalFormDeclaration declaration)
{
    const std::string where = "FE::systems::declareWallFunctionalForm('" + declaration.prefix + "wall.<b>." +
                              declaration.quantity + "'): ";
    FE_THROW_IF(system.isSetup(), InvalidArgumentException,
                where + "functionals cannot be declared after setup");
    FE_THROW_IF(isBlank(declaration.prefix) || isBlank(declaration.quantity), InvalidArgumentException,
                where + "the prefix and the quantity must be nonempty");
    FE_THROW_IF(declaration.boundary_entry.find("{}") == std::string::npos, InvalidArgumentException,
                where + "the boundary entry must hold {}");
    FE_THROW_IF(isBlank(declaration.owner), InvalidArgumentException, where + "the owner must be nonempty");
    FE_THROW_IF(std::string_view(functionalKindName(declaration.kind)) == "unknown", InvalidArgumentException,
                where + "the kind is invalid");
    FE_THROW_IF(!declaration.integrand.isValid() && declaration.by_boundary.empty(), InvalidArgumentException,
                where + "no integrand is given");
    const auto require_integrand = [&](const forms::FormExpr& integrand, const std::string& which) {
        FE_THROW_IF(!integrand.isValid() || integrand.node() == nullptr, InvalidArgumentException,
                    where + "the integrand of " + which + " is invalid");
        FE_THROW_IF(hasIntegral(*integrand.node()), InvalidArgumentException,
                    where + "the integrand of " + which +
                        " has a measure; the evaluator integrates it over the wall's domains");
        FE_THROW_IF(integrand.hasTest() || integrand.hasTrial(), InvalidArgumentException,
                    where + "the integrand of " + which +
                        " must not contain a test or trial function (a functional is a 0-form)");
    };
    if (declaration.integrand.isValid()) {
        require_integrand(declaration.integrand, "every wall");
    }
    for (std::size_t i = 0; i < declaration.by_boundary.size(); ++i) {
        const int boundary = declaration.by_boundary[i].first;
        require_integrand(declaration.by_boundary[i].second, "wall " + std::to_string(boundary));
        for (std::size_t j = 0; j < i; ++j) {
            FE_THROW_IF(declaration.by_boundary[j].first == boundary, InvalidArgumentException,
                        where + "wall " + std::to_string(boundary) + " is listed twice");
        }
    }
    auto& store = system.attachment<BoundaryFunctionalFormStore>();
    FE_THROW_IF(std::any_of(store.declarations.begin(), store.declarations.end(),
                            [&](const BoundaryFunctionalFormDeclaration& existing) {
                                return existing.prefix == declaration.prefix &&
                                       existing.quantity == declaration.quantity;
                            }),
                InvalidArgumentException, where + "a wall functional of this name is already declared");
    store.declarations.push_back(std::move(declaration));
    (void)system.attachment<DeclaredBoundaryFunctionalFormCache>();
}

std::span<const BoundaryFunctionalFormDeclaration> boundaryFunctionalForms(const FESystem& system) noexcept
{
    const auto* store = system.findAttachment<BoundaryFunctionalFormStore>();
    if (store == nullptr) {
        return {};
    }
    return store->declarations;
}

std::string boundaryFunctionalName(const BoundaryFunctionalFormDeclaration& declaration, int boundary)
{
    return catalogueEntryName(declaration.boundary_entry + declaration.quantity, declaration.prefix,
                              std::to_string(boundary));
}

forms::FormExpr boundaryFunctionalForm(const BoundaryFunctionalFormDeclaration& declaration,
                                   int boundary,
                                   std::span<const forms::ContactLineDomain> contact_lines,
                                   std::span<const forms::BoundaryDomain> active_boundary_subsets)
{
    const auto listed = std::find_if(declaration.by_boundary.begin(), declaration.by_boundary.end(),
                                     [&](const auto& entry) { return entry.first == boundary; });
    const forms::FormExpr& integrand =
        listed != declaration.by_boundary.end() ? listed->second : declaration.integrand;
    forms::FormExpr sum{};
    if (!integrand.isValid()) {
        return sum;
    }
    const auto add = [&sum](forms::FormExpr term) { sum = sum.isValid() ? sum + term : std::move(term); };
    if (declaration.measure == BoundaryFunctionalMeasure::ContactLines) {
        for (const auto& line : contact_lines) {
            add(integrand.dL(line));
        }
    } else {
        for (const auto& part : active_boundary_subsets) {
            add(integrand.ds(part));
        }
    }
    return sum;
}

std::vector<DeclaredBoundaryFunctionalForm> declaredBoundaryFunctionalForms(
    const svmp::FE::systems::FESystem& system,
    std::string_view prefix,
    const interfaces::LevelSetGeometrySnapshot& snapshot,
    std::span<const int> boundaries,
    geometry::CutIntegrationSide active_side,
    std::span<const std::string_view> quantities)
{
  std::vector<DeclaredBoundaryFunctionalForm> out;
  const auto declarations = svmp::FE::systems::boundaryFunctionalForms(system);
  if (declarations.empty()) {
    return out;
  }
  const auto* cache = system.findAttachment<DeclaredBoundaryFunctionalFormCache>();
  if (cache != nullptr && cache->built.size() > DeclaredBoundaryFunctionalFormCache::kMaxBuilt) {
    cache->built.clear();
  }
  for (const int boundary : boundaries) {
    std::vector<svmp::FE::forms::ContactLineDomain> contact_lines;
    std::vector<int> intersection_markers;
    for (const auto& domain : snapshot.contactDomains()) {
      if (domain.boundaryMarker() == boundary) {
        contact_lines.emplace_back(domain.marker(), boundary);
        intersection_markers.push_back(domain.marker());
      }
    }
    std::vector<svmp::FE::forms::BoundaryDomain> active_parts;
    std::vector<int> active_part_markers;
    for (const auto& domain : snapshot.activeBoundaryDomains()) {
      if (domain.request().boundary_marker == boundary &&
          domain.request().side == active_side) {
        active_parts.push_back(
            svmp::FE::forms::BoundaryDomain::generatedActiveSubset(boundary, domain.marker()));
        active_part_markers.push_back(domain.marker());
      }
    }
    for (const auto& declaration : declarations) {
      if (declaration.prefix != prefix ||
          std::find(quantities.begin(), quantities.end(),
                    std::string_view(declaration.quantity)) == quantities.end()) {
        continue;
      }
      using Built = DeclaredBoundaryFunctionalFormCache::Built;
      const auto index = static_cast<std::size_t>(&declaration - declarations.data());
      if (cache != nullptr) {
        // The form built before for the same inputs is returned, not built again.
        const auto kept = std::find_if(cache->built.begin(), cache->built.end(), [&](const Built& entry) {
          return entry.declaration == index && entry.boundary == boundary &&
                 entry.intersection_markers == intersection_markers &&
                 entry.active_part_markers == active_part_markers;
        });
        if (kept != cache->built.end()) {
          if (kept->result.has_value()) {
            out.push_back(*kept->result);
          }
          continue;
        }
      }
      const std::size_t listed = out.size();
      auto form = svmp::FE::systems::boundaryFunctionalForm(
          declaration, boundary, contact_lines, active_parts);
      if (form.isValid()) {
        out.push_back(DeclaredBoundaryFunctionalForm{
            .boundary = boundary,
            .quantity = declaration.quantity,
            .name = svmp::FE::systems::boundaryFunctionalName(declaration, boundary),
            .form = std::move(form)});
      }
      if (cache != nullptr) {
        cache->built.push_back(Built{
            .declaration = index,
            .boundary = boundary,
            .intersection_markers = intersection_markers,
            .active_part_markers = active_part_markers,
            .result = out.size() > listed ? std::optional(out.back()) : std::nullopt});
      }
    }
  }
  return out;
}

} // namespace systems
} // namespace FE
} // namespace svmp
