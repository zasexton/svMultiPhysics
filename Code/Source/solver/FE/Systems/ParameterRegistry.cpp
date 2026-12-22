/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/ParameterRegistry.h"

#include "Forms/CutCellForms.h"

#include <algorithm>
#include <limits>

namespace svmp {
namespace FE {
namespace systems {

void ParameterRegistry::clear()
{
    specs_.clear();
    by_key_.clear();
    time_functions_.clear();
    slot_cache_valid_ = false;
    slot_keys_.clear();
    key_to_slot_.clear();
}

const params::Spec* ParameterRegistry::find(std::string_view key) const noexcept
{
    const auto it = by_key_.find(std::string(key));
    if (it == by_key_.end()) return nullptr;
    return &it->second.spec;
}

void ParameterRegistry::validateDefaultType(const params::Spec& spec)
{
    if (!spec.default_value.has_value()) return;
    if (spec.type == params::ValueType::Any) return;
    const auto t = params::typeOf(*spec.default_value);
    FE_THROW_IF(!params::valueTypesCompatible(spec.type, t), InvalidArgumentException,
                "ParameterRegistry: default for '" + spec.key + "' has type " +
                    std::string(params::typeName(t)) + " but Spec expects " +
                    std::string(params::typeName(spec.type)));
}

void ParameterRegistry::mergeInto(params::Spec& dst, const params::Spec& src)
{
    if (dst.type == params::ValueType::Any) {
        dst.type = src.type;
    } else if (src.type != params::ValueType::Any) {
        FE_THROW_IF(dst.type != src.type, InvalidArgumentException,
                    "ParameterRegistry: conflicting types for '" + dst.key +
                        "' (" + std::string(params::typeName(dst.type)) + " vs " +
                        std::string(params::typeName(src.type)) + ")");
    }

    dst.required = dst.required || src.required;

    if (!dst.default_value.has_value() && src.default_value.has_value()) {
        dst.default_value = src.default_value;
    } else if (dst.default_value.has_value() && src.default_value.has_value()) {
        const auto td = params::typeOf(*dst.default_value);
        const auto ts = params::typeOf(*src.default_value);
        if (td != ts || *dst.default_value != *src.default_value) {
            FE_THROW(InvalidArgumentException,
                     "ParameterRegistry: conflicting defaults for '" + dst.key + "'");
        }
    }

    if (dst.doc.empty() && !src.doc.empty()) {
        dst.doc = src.doc;
    }

    // The tighter bound keeps its own open flag; equal bounds are open when
    // either is.
    if (src.lower_bound.has_value()) {
        if (!dst.lower_bound.has_value() || *dst.lower_bound < *src.lower_bound) {
            dst.lower_bound = src.lower_bound;
            dst.lower_bound_open = src.lower_bound_open;
        } else if (*dst.lower_bound == *src.lower_bound) {
            dst.lower_bound_open = dst.lower_bound_open || src.lower_bound_open;
        }
    }
    if (src.upper_bound.has_value()) {
        if (!dst.upper_bound.has_value() || *src.upper_bound < *dst.upper_bound) {
            dst.upper_bound = src.upper_bound;
            dst.upper_bound_open = src.upper_bound_open;
        } else if (*dst.upper_bound == *src.upper_bound) {
            dst.upper_bound_open = dst.upper_bound_open || src.upper_bound_open;
        }
    }
    dst.require_finite = dst.require_finite || src.require_finite;
    dst.zero_beyond_dimension = dst.zero_beyond_dimension || src.zero_beyond_dimension;
    if (dst.units.empty() && !src.units.empty()) {
        dst.units = src.units;
    }
    if (dst.scale_role.empty() && !src.scale_role.empty()) {
        dst.scale_role = src.scale_role;
    }
    if (dst.theorem_id.empty() && !src.theorem_id.empty()) {
        dst.theorem_id = src.theorem_id;
    }
    if (dst.admissible_range_scope.empty() &&
        !src.admissible_range_scope.empty()) {
        dst.admissible_range_scope = src.admissible_range_scope;
    }
}

void ParameterRegistry::add(params::Spec spec, std::string source)
{
    FE_THROW_IF(spec.key.empty(), InvalidArgumentException, "ParameterRegistry::add: empty Spec.key");
    validateDefaultType(spec);

    auto it = by_key_.find(spec.key);
    if (it == by_key_.end()) {
        Entry entry;
        entry.spec = std::move(spec);
        entry.source = std::move(source);
        specs_.push_back(entry.spec);
        by_key_.emplace(specs_.back().key, std::move(entry));
        slot_cache_valid_ = false;
        return;
    }

    // Merge into existing canonical spec (and update list copy).
    auto& entry = it->second;
    mergeInto(entry.spec, spec);
    validateDefaultType(entry.spec);

    for (auto& s : specs_) {
        if (s.key == entry.spec.key) {
            s = entry.spec;
            break;
        }
    }

    slot_cache_valid_ = false;
}

void ParameterRegistry::addAll(const std::vector<params::Spec>& specs, std::string source)
{
    for (const auto& s : specs) {
        add(s, source);
    }
}

void ParameterRegistry::addTimeFunction(std::string key, std::function<Real(Real)> f, std::string source)
{
    FE_THROW_IF(!f, InvalidArgumentException,
                "ParameterRegistry::addTimeFunction: empty function for '" + key + "'");
    add(params::Spec{.key = key, .type = params::ValueType::Real, .required = true}, std::move(source));
    time_functions_[std::move(key)] = std::move(f);
}

std::optional<Real> ParameterRegistry::timeFunctionValue(std::string_view key, const SystemStateView& state) const
{
    const auto it = time_functions_.find(std::string(key));
    if (it == time_functions_.end()) return std::nullopt;
    return it->second(static_cast<Real>(state.time));
}

void ParameterRegistry::validate(const SystemStateView& state) const
{
    for (const auto& spec : specs_) {
        // Fast accept if optional with no defaults.
        if (!spec.required && !spec.default_value.has_value()) continue;

        std::optional<params::Value> v;
        if (state.getParam) {
            v = state.getParam(spec.key);
        }

        if (!v && spec.type == params::ValueType::Real && state.getRealParam) {
            if (const auto r = state.getRealParam(spec.key)) {
                v = params::Value{*r};
            }
        }

        if (!v) {
            if (time_functions_.count(spec.key) != 0) continue;
            if (spec.default_value.has_value()) continue;
            if (!spec.required) continue;
            FE_THROW(InvalidArgumentException,
                     "ParameterRegistry: missing required parameter '" + spec.key + "'");
        }

        if (spec.type == params::ValueType::Any) continue;
        const auto actual = params::typeOf(*v);
        FE_THROW_IF(!params::valueTypesCompatible(spec.type, actual), InvalidArgumentException,
                    "ParameterRegistry: parameter '" + spec.key + "' has type " +
                        std::string(params::typeName(actual)) + " but expected " +
                        std::string(params::typeName(spec.type)));
    }
}

std::function<std::optional<params::Value>(std::string_view)>
ParameterRegistry::makeParamGetter(const SystemStateView& state) const
{
    return [&state, this](std::string_view key) -> std::optional<params::Value> {
        if (state.getParam) {
            if (auto v = state.getParam(key)) return v;
        }

        const params::Spec* spec = find(key);
        if (spec == nullptr) return std::nullopt;

        if (spec->type == params::ValueType::Real && state.getRealParam) {
            if (const auto r = state.getRealParam(key)) return params::Value{*r};
        }

        if (const auto r = timeFunctionValue(key, state)) return params::Value{*r};
        if (spec->default_value.has_value()) return *spec->default_value;
        return std::nullopt;
    };
}

std::function<std::optional<Real>(std::string_view)>
ParameterRegistry::makeRealGetter(const SystemStateView& state) const
{
    return [&state, this](std::string_view key) -> std::optional<Real> {
        if (state.getRealParam) {
            if (auto r = state.getRealParam(key)) return r;
        }

        if (state.getParam) {
            if (auto v = state.getParam(key)) {
                if (auto r = params::get<Real>(*v)) return r;
            }
        }

        const params::Spec* spec = find(key);
        if (spec == nullptr) return std::nullopt;
        if (const auto r = timeFunctionValue(key, state)) return r;
        if (spec->default_value.has_value()) {
            if (auto r = params::get<Real>(*spec->default_value)) return r;
        }

        return std::nullopt;
    };
}

void ParameterRegistry::rebuildSlotCache() const
{
    slot_keys_.clear();
    slot_keys_.reserve(by_key_.size());
    for (const auto& kv : by_key_) {
        if (kv.second.spec.type != params::ValueType::Real) {
            continue;
        }
        slot_keys_.push_back(kv.first);
    }
    std::sort(slot_keys_.begin(), slot_keys_.end());

    key_to_slot_.clear();
    key_to_slot_.reserve(slot_keys_.size());
    for (std::size_t i = 0; i < slot_keys_.size(); ++i) {
        key_to_slot_.emplace(slot_keys_[i], static_cast<std::uint32_t>(i));
    }

    slot_cache_valid_ = true;
}

std::size_t ParameterRegistry::slotCount() const
{
    if (!slot_cache_valid_) {
        rebuildSlotCache();
    }
    return slot_keys_.size();
}

std::optional<std::uint32_t> ParameterRegistry::slotOf(std::string_view key) const
{
    if (!slot_cache_valid_) {
        rebuildSlotCache();
    }
    const auto it = key_to_slot_.find(std::string(key));
    if (it == key_to_slot_.end()) return std::nullopt;
    return it->second;
}

std::optional<std::string_view>
ParameterRegistry::keyForSlot(std::uint32_t slot) const
{
    if (!slot_cache_valid_) {
        rebuildSlotCache();
    }
    if (static_cast<std::size_t>(slot) >= slot_keys_.size()) {
        return std::nullopt;
    }
    return std::string_view(slot_keys_[slot]);
}

std::vector<Real> ParameterRegistry::evaluateRealSlots(const SystemStateView& state) const
{
    if (!slot_cache_valid_) {
        rebuildSlotCache();
    }

    // Validate required-ness and types first so evaluation has clear diagnostics.
    validate(state);

    auto getter = makeRealGetter(state);

    std::vector<Real> out;
    out.resize(slot_keys_.size(), 0.0);
    for (std::size_t i = 0; i < slot_keys_.size(); ++i) {
        const auto& key = slot_keys_[i];
        const auto v = getter(key);
        FE_THROW_IF(!v.has_value(), InvalidArgumentException,
                    "ParameterRegistry: missing Real value for parameter '" + key + "'");
        out[i] = *v;
    }
    return out;
}
namespace {

std::size_t namedKernelSlotBase(std::size_t count)
{
    // Keep both the public positional parameters and the cut geometry lanes.
    return std::max<std::size_t>(count, forms::cutCellParameterCount());
}

} // namespace

std::optional<std::uint32_t> ParameterRegistry::kernelSlotOf(std::string_view key) const
{
    const auto slot = slotOf(key);
    if (!slot) return std::nullopt;
    const auto index = namedKernelSlotBase(slotCount()) + *slot;
    FE_THROW_IF(index > std::numeric_limits<std::uint32_t>::max(), InvalidArgumentException,
                "ParameterRegistry: too many real parameter slots");
    return static_cast<std::uint32_t>(index);
}

std::optional<std::string_view> ParameterRegistry::keyForKernelSlot(std::uint32_t slot) const
{
    if (slot < forms::cutCellParameterCount()) return std::nullopt;
    const auto base = namedKernelSlotBase(slotCount());
    if (slot < base) return keyForSlot(slot);
    return keyForSlot(static_cast<std::uint32_t>(slot - base));
}

std::vector<Real> ParameterRegistry::evaluateKernelSlots(const SystemStateView& state) const
{
    auto values = evaluateRealSlots(state);
    const auto count = values.size();
    if (count > 0) {
        const auto base = namedKernelSlotBase(count);
        values.resize(base + count, Real{0});
        std::copy_n(values.begin(), count, values.begin() + base);
    }
    return values;
}


} // namespace systems
} // namespace FE
} // namespace svmp
