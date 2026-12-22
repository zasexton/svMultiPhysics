#ifndef SVMP_FE_CORE_PARAMETER_VALUE_H
#define SVMP_FE_CORE_PARAMETER_VALUE_H

#include "Core/NumericValidation.h"
#include "Core/Types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace svmp {
namespace FE {
namespace params {

using Vector3 = std::array<Real, 3>;
using Matrix3x3 = std::array<std::array<Real, 3>, 3>;

struct DenseMatrix {
    std::size_t rows{0};
    std::size_t cols{0};
    std::vector<Real> data{};

    [[nodiscard]] bool empty() const noexcept { return rows == 0u || cols == 0u; }
};

[[nodiscard]] inline bool operator==(const DenseMatrix& a, const DenseMatrix& b) noexcept
{
    return a.rows == b.rows && a.cols == b.cols && a.data == b.data;
}

[[nodiscard]] inline bool operator!=(const DenseMatrix& a, const DenseMatrix& b) noexcept
{
    return !(a == b);
}

struct Object {
    virtual ~Object() = default;
};

using ObjectPtr = std::shared_ptr<const Object>;

using Value = std::variant<Real, int, bool, Vector3, Matrix3x3, std::string, std::vector<Real>, DenseMatrix, ObjectPtr>;

enum class ValueType : std::uint8_t {
    Any,
    Real,
    Int,
    Bool,
    Vec3,
    Mat3x3,
    String,
    RealVector,
    DenseMatrix,
    Object,
};

[[nodiscard]] inline ValueType typeOf(const Value& v) noexcept
{
    if (std::holds_alternative<Real>(v)) return ValueType::Real;
    if (std::holds_alternative<int>(v)) return ValueType::Int;
    if (std::holds_alternative<bool>(v)) return ValueType::Bool;
    if (std::holds_alternative<Vector3>(v)) return ValueType::Vec3;
    if (std::holds_alternative<Matrix3x3>(v)) return ValueType::Mat3x3;
    if (std::holds_alternative<std::string>(v)) return ValueType::String;
    if (std::holds_alternative<std::vector<Real>>(v)) return ValueType::RealVector;
    if (std::holds_alternative<DenseMatrix>(v)) return ValueType::DenseMatrix;
    if (std::holds_alternative<ObjectPtr>(v)) return ValueType::Object;
    return ValueType::Any;
}

[[nodiscard]] inline std::string_view typeName(ValueType t) noexcept
{
    switch (t) {
        case ValueType::Any:
            return "Any";
        case ValueType::Real:
            return "Real";
        case ValueType::Int:
            return "Int";
        case ValueType::Bool:
            return "Bool";
        case ValueType::Vec3:
            return "Vector3";
        case ValueType::Mat3x3:
            return "Matrix3x3";
        case ValueType::String:
            return "String";
        case ValueType::RealVector:
            return "RealVector";
        case ValueType::DenseMatrix:
            return "DenseMatrix";
        case ValueType::Object:
            return "Object";
        default:
            return "Unknown";
    }
}

struct Spec {
    std::string key{};
    ValueType type{ValueType::Any};
    bool required{true};
    std::optional<Value> default_value{};
    std::string doc{};
    std::optional<Real> lower_bound{};
    std::optional<Real> upper_bound{};
    std::string units{};
    std::string scale_role{};
    std::string theorem_id{};
    std::string admissible_range_scope{};
    /// An exclusive lower or upper bound (as options::RealCodec's open_minimum
    /// and open_maximum).
    bool lower_bound_open{false};
    bool upper_bound_open{false};
    /// Every real the value holds is finite (as options::RealCodec::require_finite).
    bool require_finite{false};
    /// A Vector3 or real-vector value holds exactly zero (+0.0 or -0.0) in
    /// every component at an index at or beyond the spatial dimension.
    bool zero_beyond_dimension{false};

    bool operator==(const Spec&) const = default;
};

template <class T>
[[nodiscard]] inline std::optional<T> get(const Value& v)
{
    if (const auto* p = std::get_if<T>(&v)) return *p;
    return std::nullopt;
}

/// Whether a value of type @p actual fills a slot of type @p expected: Any on
/// either side, or the same type.
[[nodiscard]] inline bool valueTypesCompatible(ValueType expected, ValueType actual) noexcept
{
    if (expected == ValueType::Any || actual == ValueType::Any) return true;
    return expected == actual;
}

namespace detail {

/// Whether every real @p value holds is finite; a value without reals is.
[[nodiscard]] inline bool realsFinite(const Value& value) noexcept
{
    const auto finite = [](Real x) { return numeric::isFinite(x); };
    if (const auto* x = std::get_if<Real>(&value)) return finite(*x);
    if (const auto* v = std::get_if<Vector3>(&value)) return std::all_of(v->begin(), v->end(), finite);
    if (const auto* m = std::get_if<Matrix3x3>(&value)) {
        return std::all_of(m->begin(), m->end(),
                           [&](const auto& row) { return std::all_of(row.begin(), row.end(), finite); });
    }
    if (const auto* v = std::get_if<std::vector<Real>>(&value)) return std::all_of(v->begin(), v->end(), finite);
    if (const auto* d = std::get_if<DenseMatrix>(&value)) return std::all_of(d->data.begin(), d->data.end(), finite);
    return true;
}

} // namespace detail

namespace detail {

/// Whether every component of a vector value at an index at or beyond
/// @p dimension (a negative dimension read as zero) is zero; a value of
/// another kind has none.
[[nodiscard]] inline bool zeroBeyondDimension(const Value& value, int dimension) noexcept
{
    const auto first = static_cast<std::size_t>(std::max(dimension, 0));
    const auto zero_from = [first](const auto& components) {
        for (std::size_t k = first; k < components.size(); ++k) {
            if (components[k] != Real{0.0}) return false;
        }
        return true;
    };
    if (const auto* v = std::get_if<Vector3>(&value)) return zero_from(*v);
    if (const auto* v = std::get_if<std::vector<Real>>(&value)) return zero_from(*v);
    return true;
}

} // namespace detail

/**
 * @brief Whether the present value @p value is admissible under @p spec;
 *        false with @p error set at the first rule that fails.
 *
 * The rules, in order: the value's type is the spec's (valueTypesCompatible:
 * any type when the spec expects Any); every real it holds is finite when the
 * spec requires it; a Real or Int value lies within the spec's bounds
 * (numeric::withinBounds with the bounds' open flags); a vector value of a
 * spec with zero_beyond_dimension is zero in every component at an index at
 * or beyond the spatial dimension @p dimension (every component when it is
 * zero).  Presence is the caller's rule, checked before.
 */
[[nodiscard]] inline bool admits(const Spec& spec, const Value& value, int dimension, std::string& error)
{
    const ValueType type = typeOf(value);
    if (!valueTypesCompatible(spec.type, type)) {
        error = "'" + spec.key + "' holds a " + std::string(typeName(type)) + " where its spec expects a " +
                std::string(typeName(spec.type));
        return false;
    }
    if (spec.require_finite && !detail::realsFinite(value)) {
        error = "'" + spec.key + "' holds a value that is not finite";
        return false;
    }
    std::optional<Real> number;
    if (const auto* x = std::get_if<Real>(&value)) {
        number = *x;
    } else if (const auto* i = std::get_if<int>(&value)) {
        number = static_cast<Real>(*i);
    }
    if (number.has_value() &&
        !numeric::withinBounds(*number, spec.lower_bound, spec.lower_bound_open, spec.upper_bound,
                               spec.upper_bound_open)) {
        error = "'" + spec.key + "' lies outside the bounds of its spec";
        return false;
    }
    if (spec.zero_beyond_dimension && !detail::zeroBeyondDimension(value, dimension)) {
        error = "'" + spec.key + "' holds a nonzero component beyond the spatial dimension";
        return false;
    }
    return true;
}

/// The effective value of a slot: @p value when present, otherwise the
/// spec's default (std::nullopt when the spec has none).
[[nodiscard]] inline std::optional<Value> valueOrDefault(const Spec& spec, const std::optional<Value>& value)
{
    return value.has_value() ? value : spec.default_value;
}

} // namespace params
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_CORE_PARAMETER_VALUE_H
