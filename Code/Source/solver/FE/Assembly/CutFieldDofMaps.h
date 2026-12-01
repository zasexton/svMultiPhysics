/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "Dofs/DofMap.h"

#include <cstdint>
#include <memory>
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
    void addField(std::shared_ptr<const dofs::DofMap> field, std::vector<CutFieldDofLayer> layers)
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
    [[nodiscard]] bool contains(const dofs::DofMap* field) const
    {
        return fields_.contains(field);
    }

  private:
    struct Field {
        std::shared_ptr<const dofs::DofMap> base;
        std::vector<std::shared_ptr<const dofs::DofMap>> maps;
        std::unordered_map<std::uint64_t, const dofs::DofMap*> sources;
    };
    std::unordered_map<const dofs::DofMap*, Field> fields_;
};
} // namespace svmp::FE::assembly
