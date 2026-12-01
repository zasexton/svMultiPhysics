/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "Dofs/DofHandler.h"
#include "Dofs/FieldDofMap.h"
#include "Dofs/LinearEdgeTrace.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace svmp::FE::assembly
{

/// Each map covers the geometric parents in the regular field map's
/// numbering. Rules in the same layer use that map for every gather and
/// scatter. Background fields keep their regular map.
struct CutFieldDofLayer {
    std::shared_ptr<const dofs::DofMap> dofs;
    std::vector<std::uint64_t> rule_sources;
};

class CutFieldDofMaps
{
  public:
    struct FieldBinding {
        std::shared_ptr<const dofs::DofHandler> handler;
        LocalIndex components;
        std::optional<dofs::FieldLayout> component_layout;
        /// Fields built on this same scalar support can share backend nodes.
        std::shared_ptr<const void> scalar_support;
        bool operator==(const FieldBinding&) const = default;
    };

    /// Bind a registered FE field to its already prepared cell and rule maps.
    void bindField(FieldId id, FieldBinding binding)
    {
        if (id == INVALID_FIELD_ID || binding.components == 0 || !binding.handler ||
            !binding.handler->isFinalized() || !contains(&binding.handler->getDofMap()))
            throw std::invalid_argument("cut field binding requires its registered, finalized handler");
        if (!bindings_.emplace(id, std::move(binding)).second)
            throw std::invalid_argument("cut field ID already bound");
    }

    [[nodiscard]] const std::map<FieldId, FieldBinding>& bindings() const noexcept
    {
        return bindings_;
    }

    /// Remove a previous field binding while preparing a replacement registry.
    /// A handler shared with another field keeps its rule and trace selectors.
    void removeBinding(FieldId id)
    {
        const auto it = bindings_.find(id);
        if (it == bindings_.end())
            return;
        const auto* base = &it->second.handler->getDofMap();
        bindings_.erase(it);
        if (std::none_of(bindings_.begin(), bindings_.end(), [base](const auto& entry) {
                return &entry.second.handler->getDofMap() == base;
            }))
            fields_.erase(base);
    }

    /// Changing rule identities alone can reuse the algebraic system when all
    /// field handlers still own the same canonical maps and partitions.
    [[nodiscard]] static bool sameFieldLayout(const CutFieldDofMaps* a, const CutFieldDofMaps* b) noexcept
    {
        if (a == b)
            return true;
        if (!a || !b)
            return (a ? a : b)->bindings_.empty();
        return a->bindings_ == b->bindings_;
    }
    void addField(std::shared_ptr<const dofs::DofMap> field, std::vector<CutFieldDofLayer> layers,
                  std::shared_ptr<const dofs::LinearEdgeTraces> edge_traces = {})
    {
        if (!field || !field->isFinalized())
            throw std::invalid_argument("cut assembly requires a finalized field map");
        Field entry;
        for (auto& layer : layers) {
            if (!layer.dofs || layer.dofs == field || !layer.dofs->isFinalized() ||
                layer.dofs->getNumCells() != field->getNumCells() ||
                layer.dofs->getNumDofs() != field->getNumDofs())
                throw std::invalid_argument(
                    "cut field and integration maps require the same cells and global numbering");
            for (const auto id : layer.rule_sources)
                if (!id || !entry.sources.emplace(id, layer.dofs.get()).second)
                    throw std::invalid_argument("a cut rule requires one field map per source");
            entry.maps.push_back(std::move(layer.dofs));
        }
        entry.base = field;
        entry.edge_traces = std::move(edge_traces);
        if (!fields_.emplace(field.get(), std::move(entry)).second)
            throw std::invalid_argument("cut field map already registered");
    }

    [[nodiscard]] std::span<const std::shared_ptr<const dofs::DofMap>> layers(const dofs::DofMap* field) const
    {
        const auto it = fields_.find(field);
        if (it == fields_.end())
            return {};
        return it->second.maps;
    }

    [[nodiscard]] const dofs::DofMap* select(const dofs::DofMap* field, std::uint64_t source) const
    {
        const auto it = fields_.find(field);
        if (it == fields_.end())
            return field;
        const auto rule = it->second.sources.find(source);
        if (rule == it->second.sources.end())
            throw std::invalid_argument("no field support for the selected cut rule source");
        return rule->second;
    }
    /// An empty list has zero trace. A field without a facet restriction
    /// uses its regular cell map.
    [[nodiscard]] std::optional<std::span<const dofs::LinearEdgeTrace>>
    edgeTraces(const dofs::DofMap* field, GlobalIndex global_cell, LocalIndex local_facet) const
    {
        const auto* topology = edgeTopology(field);
        if (!topology)
            return std::nullopt;
        const auto& facets = topology->incident;
        const auto sources = facets.find({global_cell, local_facet});
        return sources == facets.end() ? std::span<const dofs::LinearEdgeTrace>{} : std::span(sources->second);
    }

    [[nodiscard]] const dofs::LinearEdgeTraces* edgeTopology(const dofs::DofMap* field) const
    {
        const auto it = fields_.find(field);
        return it == fields_.end() ? nullptr : it->second.edge_traces.get();
    }

    [[nodiscard]] bool contains(const dofs::DofMap* field) const
    {
        return fields_.contains(field);
    }

  private:
    struct Field {
        std::shared_ptr<const dofs::DofMap> base;
        std::vector<std::shared_ptr<const dofs::DofMap>> maps;
        std::unordered_map<std::uint64_t, const dofs::DofMap*> sources;
        std::shared_ptr<const dofs::LinearEdgeTraces> edge_traces;
    };
    std::unordered_map<const dofs::DofMap*, Field> fields_;
    std::map<FieldId, FieldBinding> bindings_;
};
} // namespace svmp::FE::assembly
