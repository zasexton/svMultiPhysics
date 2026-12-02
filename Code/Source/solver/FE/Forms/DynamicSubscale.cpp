/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Forms/DynamicSubscale.h"

#include <set>
#include <stdexcept>
#include <string>

namespace svmp::FE::forms {

namespace {

constexpr const char* kOwner = "dynamicSubscaleForms";

[[noreturn]] void refuse(const std::string& message)
{
    throw std::invalid_argument(std::string(kOwner) + ": " + message);
}

bool isIntegral(FormExprType type) noexcept
{
    switch (type) {
    case FormExprType::CellIntegral:
    case FormExprType::BoundaryIntegral:
    case FormExprType::InteriorFaceIntegral:
    case FormExprType::InterfaceIntegral:
    case FormExprType::CutVolumeIntegral:
    case FormExprType::GlobalIntegral:
        return true;
    default:
        return false;
    }
}

struct Holdings {
    bool time_derivative{false};
    bool integral{false};
    bool unbound_test{false};
    std::set<FieldId> test_fields{};
    std::set<FieldId> fields{};   ///< state, trial and discrete fields
};

void collect(const FormExprNode& node, Holdings& out)
{
    const auto type = node.type();
    if (type == FormExprType::TimeDerivative) {
        out.time_derivative = true;
    }
    if (isIntegral(type)) {
        out.integral = true;
    }
    if (type == FormExprType::TestFunction) {
        if (const auto id = node.fieldId(); id && *id != INVALID_FIELD_ID) {
            out.test_fields.insert(*id);
        } else {
            out.unbound_test = true;
        }
    }
    if (type == FormExprType::StateField || type == FormExprType::TrialFunction ||
        type == FormExprType::DiscreteField) {
        if (const auto id = node.fieldId(); id && *id != INVALID_FIELD_ID) {
            out.fields.insert(*id);
        }
    }
    for (const auto* child : node.children()) {
        if (child != nullptr) {
            collect(*child, out);
        }
    }
}

Holdings holdings(const FormExpr& expr)
{
    Holdings out;
    if (expr.isValid()) {
        collect(*expr.node(), out);
    }
    return out;
}

FieldId fieldOf(const FormExpr& expr, FormExprType expected, const char* role)
{
    if (!expr.isValid()) {
        refuse(std::string(role) + " is not given");
    }
    const auto id = expr.node()->fieldId();
    if (expr.node()->type() != expected || !id || *id == INVALID_FIELD_ID) {
        refuse(std::string(role) + " must be a field-bound " +
               (expected == FormExprType::StateField ? "StateField" : "TestField") + ", but it is '" +
               expr.toString() + "'");
    }
    return *id;
}

/// R_s, rho and beta: data of the rows, no rate, no test function, no measure.
void requireData(const FormExpr& expr, const char* role, FieldId subscale, bool may_hold_subscale)
{
    const auto h = holdings(expr);
    if (h.time_derivative) {
        refuse(std::string(role) + " holds dt(); the closure writes the rate terms itself from the rate weight: '" +
               expr.toString() + "'");
    }
    if (h.integral) {
        refuse(std::string(role) + " holds an integral; give the integrand: '" + expr.toString() + "'");
    }
    if (!h.test_fields.empty() || h.unbound_test) {
        refuse(std::string(role) + " holds a test function: '" + expr.toString() + "'");
    }
    if (!may_hold_subscale && h.fields.count(subscale) != 0) {
        refuse(std::string(role) + " holds the subscale; it is a function of the resolved unknowns and data: '" +
               expr.toString() + "'");
    }
}

FormExpr rated(const FormExpr& weight, const FormExpr& field)
{
    return weight.isValid() ? weight * dt(field) : dt(field);
}

} // namespace

std::vector<FormExpr> DynamicSubscaleForms::terms() const
{
    std::vector<FormExpr> out;
    out.push_back(coarse_rate);
    out.insert(out.end(), coarse_correction.begin(), coarse_correction.end());
    out.push_back(subscale_resolved_rate);
    out.push_back(subscale_rate);
    out.push_back(subscale_residual);
    out.push_back(subscale_damping);
    return out;
}

FormExpr DynamicSubscaleForms::residual() const
{
    FormExpr sum;
    for (const auto& term : terms()) {
        sum = sum.isValid() ? sum + term : term;
    }
    return sum;
}

DynamicSubscaleForms dynamicSubscaleForms(const DynamicSubscaleInput& input)
{
    const auto resolved = fieldOf(input.resolved, FormExprType::StateField, "the resolved field");
    const auto resolved_test = fieldOf(input.resolved_test, FormExprType::TestFunction, "the resolved test function");
    const auto subscale = fieldOf(input.subscale, FormExprType::StateField, "the subscale");
    const auto subscale_test = fieldOf(input.subscale_test, FormExprType::TestFunction, "the subscale test function");
    if (resolved_test != resolved) {
        refuse("the resolved test function belongs to field " + std::to_string(resolved_test) +
               ", the resolved field is field " + std::to_string(resolved));
    }
    if (subscale_test != subscale) {
        refuse("the subscale test function belongs to field " + std::to_string(subscale_test) +
               ", the subscale is field " + std::to_string(subscale));
    }
    if (subscale == resolved) {
        refuse("the subscale and the resolved field are the same field " + std::to_string(subscale));
    }
    if (!input.spatial_residual.isValid()) {
        refuse("the spatial residual R_s is not given");
    }
    if (!input.damping.isValid()) {
        refuse("the damping beta is not given");
    }
    if (input.adjoint.empty()) {
        refuse("the adjoint-applied coarse test operator L* has no entry");
    }
    requireData(input.spatial_residual, "the spatial residual R_s", subscale, false);
    requireData(input.damping, "the damping beta", subscale, true);
    if (input.rate_weight.isValid()) {
        requireData(input.rate_weight, "the rate weight", subscale, false);
    }

    std::set<FieldId> adjoint_fields;
    for (std::size_t c = 0; c < input.adjoint.size(); ++c) {
        const auto& entry = input.adjoint[c];
        const std::string role = "adjoint entry " + std::to_string(c);
        if (!entry.isValid()) {
            refuse(role + " is not given");
        }
        const auto h = holdings(entry);
        if (h.time_derivative) {
            refuse(role + " holds dt(): '" + entry.toString() + "'");
        }
        if (h.integral) {
            refuse(role + " holds an integral; give the integrand: '" + entry.toString() + "'");
        }
        if (h.unbound_test || h.test_fields.size() != 1) {
            refuse(role + " must hold the test function of exactly one coarse field: '" + entry.toString() + "'");
        }
        const auto field = *h.test_fields.begin();
        if (field == subscale) {
            refuse(role + " holds the subscale test function; L* acts on the coarse test functions: '" +
                   entry.toString() + "'");
        }
        if (!adjoint_fields.insert(field).second) {
            refuse(role + " repeats coarse field " + std::to_string(field) + "; give one entry per coarse field");
        }
        if (h.fields.count(subscale) != 0) {
            refuse(role + " holds the subscale: '" + entry.toString() + "'");
        }
    }

    const auto& u = input.resolved;
    const auto& v = input.resolved_test;
    const auto& z = input.subscale;
    const auto& w = input.subscale_test;
    const auto& rho = input.rate_weight;

    DynamicSubscaleForms out;
    // Each dt() term is its own integral holding only rho, the derivative and the test function.
    out.coarse_rate = inner(rated(rho, z), v).dx();
    for (const auto& entry : input.adjoint) {
        out.coarse_correction.push_back(inner(z, entry).dx());
    }
    out.subscale_resolved_rate = inner(rated(rho, u), w).dx();
    out.subscale_rate = inner(rated(rho, z), w).dx();
    out.subscale_residual = inner(input.spatial_residual, w).dx();
    out.subscale_damping = inner(input.damping * z, w).dx();
    return out;
}

} // namespace svmp::FE::forms
