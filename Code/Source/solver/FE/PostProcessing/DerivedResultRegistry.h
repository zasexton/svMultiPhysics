#ifndef SVMP_FE_POSTPROCESSING_DERIVED_RESULT_REGISTRY_H
#define SVMP_FE_POSTPROCESSING_DERIVED_RESULT_REGISTRY_H

/**
 * @file DerivedResultRegistry.h
 * @brief Ordered registry for physics-agnostic derived result definitions.
 */

#include "PostProcessing/DerivedResultTypes.h"

#include <cstddef>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace svmp {
namespace FE {
namespace post {

struct DerivedResultHandle {
    std::size_t id{static_cast<std::size_t>(-1)};

    [[nodiscard]] bool valid() const noexcept
    {
        return id != static_cast<std::size_t>(-1);
    }
};

class DerivedResultRegistry {
public:
    [[nodiscard]] DerivedResultHandle registerDefinition(DerivedResultDefinition def);

    [[nodiscard]] const DerivedResultDefinition& get(DerivedResultHandle handle) const;
    [[nodiscard]] const DerivedResultDefinition& get(std::string_view name) const;

    [[nodiscard]] bool contains(std::string_view name) const noexcept;
    [[nodiscard]] std::span<const DerivedResultDefinition> all() const noexcept
    {
        return definitions_;
    }

private:
    std::vector<DerivedResultDefinition> definitions_{};
    std::unordered_map<std::string, std::size_t> name_to_id_{};
};

/// The field reads of a form: the ids of its StateField and DiscreteField
/// nodes, and the two reads that name no id.
struct FieldReads {
    /// Field ids in pre-order of their first occurrence.
    std::vector<FieldId> fields{};
    /// A StateField or DiscreteField node without an id.
    bool unidentified_field{false};
    /// A PreviousSolutionRef node: a read of the previous solution, which
    /// names no field.
    bool previous_solution{false};

    /// Whether the form reads any field, the previous solution included.
    [[nodiscard]] bool any() const noexcept
    {
        return !fields.empty() || unidentified_field || previous_solution;
    }
};

/// The field reads of the tree under @p root, walked through children();
/// records every read and never throws.
[[nodiscard]] FieldReads collectFieldReads(const forms::FormExprNode& root);

/// The ids of the fields @p expr reads (FieldReads::fields).  Throws when
/// @p expr is invalid or holds a field node without an id; a read of the
/// previous solution is not a field id and is not listed.
[[nodiscard]] std::vector<FieldId> collectReferencedFields(const forms::FormExpr& expr);
void validateDerivedResultDefinition(DerivedResultDefinition& def);

} // namespace post
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_POSTPROCESSING_DERIVED_RESULT_REGISTRY_H
