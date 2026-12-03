/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TESTS_ASSEMBLY_DISTRIBUTED_LAYOUT_TEST_HELPERS_H
#define SVMP_FE_TESTS_ASSEMBLY_DISTRIBUTED_LAYOUT_TEST_HELPERS_H

/**
 * @file DistributedLayoutTestHelpers.h
 * @brief Partitioned grids and entity-keyed DOF values for the distributed
 *        backend layout tests: the same problem on MPI_COMM_WORLD and on
 *        MPI_COMM_SELF, compared through keys that do not depend on the
 *        partition (field, vertex or cell global id, index on the entity).
 */

#include "Assembly/GlobalSystemView.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Dofs/EntityDofMap.h"
#include "Mesh/Mesh.h"
#include "Systems/FESystem.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace svmp::FE::test::layout {

/// The arrays of a structured grid of the unit square (Triangle3) or cube (Hexahedron8).
struct GridArrays {
    int dim{2};
    ElementType type{ElementType::Triangle3};
    std::vector<svmp::real_t> X;
    std::vector<svmp::offset_t> offsets{0};
    std::vector<svmp::index_t> cells;
    std::vector<svmp::CellShape> shapes;
};

inline GridArrays squareTri3(int n)
{
    GridArrays g;
    g.dim = 2;
    g.type = ElementType::Triangle3;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            g.X.push_back(static_cast<svmp::real_t>(i) / n);
            g.X.push_back(static_cast<svmp::real_t>(j) / n);
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const svmp::index_t sw = j * (n + 1) + i;
            const svmp::index_t nw = sw + n + 1;
            for (const auto& tri : {std::vector<svmp::index_t>{sw, sw + 1, nw + 1}, std::vector<svmp::index_t>{sw, nw + 1, nw}}) {
                g.cells.insert(g.cells.end(), tri.begin(), tri.end());
                g.offsets.push_back(static_cast<svmp::offset_t>(g.cells.size()));
                g.shapes.push_back(svmp::CellShape{svmp::CellFamily::Triangle, 3, 1});
            }
        }
    }
    return g;
}

inline GridArrays squareQuad4(int n)
{
    GridArrays g;
    g.dim = 2;
    g.type = ElementType::Quad4;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            g.X.push_back(static_cast<svmp::real_t>(i) / n);
            g.X.push_back(static_cast<svmp::real_t>(j) / n);
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const svmp::index_t sw = j * (n + 1) + i;
            const svmp::index_t nw = sw + n + 1;
            for (const auto v : {sw, sw + 1, nw + 1, nw}) g.cells.push_back(v);
            g.offsets.push_back(static_cast<svmp::offset_t>(g.cells.size()));
            g.shapes.push_back(svmp::CellShape{svmp::CellFamily::Quad, 4, 1});
        }
    }
    return g;
}

inline GridArrays cubeHex8(int n)
{
    GridArrays g;
    g.dim = 3;
    g.type = ElementType::Hex8;
    const auto id = [n](int i, int j, int k) { return static_cast<svmp::index_t>((k * (n + 1) + j) * (n + 1) + i); };
    for (int k = 0; k <= n; ++k) {
        for (int j = 0; j <= n; ++j) {
            for (int i = 0; i <= n; ++i) {
                g.X.push_back(static_cast<svmp::real_t>(i) / n);
                g.X.push_back(static_cast<svmp::real_t>(j) / n);
                g.X.push_back(static_cast<svmp::real_t>(k) / n);
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const std::vector<svmp::index_t> hex{id(i, j, k),         id(i + 1, j, k),
                                                     id(i + 1, j + 1, k), id(i, j + 1, k),
                                                     id(i, j, k + 1),     id(i + 1, j, k + 1),
                                                     id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)};
                g.cells.insert(g.cells.end(), hex.begin(), hex.end());
                g.offsets.push_back(static_cast<svmp::offset_t>(g.cells.size()));
                g.shapes.push_back(svmp::CellShape{svmp::CellFamily::Hex, 8, 1});
            }
        }
    }
    return g;
}

/// The grid partitioned over MPI_COMM_WORLD (block partition, one ghost
/// layer), or whole on MPI_COMM_SELF.
inline std::shared_ptr<svmp::Mesh> buildMesh(const GridArrays& g, bool partitioned)
{
    if (partitioned) {
        auto mesh = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
        mesh->build_from_arrays_global_and_partition(g.dim, g.X, g.offsets, g.cells, g.shapes,
                                                     svmp::PartitionHint::Cells, /*ghost_layers=*/1,
                                                     {{"partition_method", "block"}});
        return mesh;
    }
    auto base = std::make_shared<svmp::MeshBase>();
    base->build_from_arrays(g.dim, g.X, g.offsets, g.cells, g.shapes);
    base->finalize();
    return svmp::create_mesh(std::move(base), svmp::MeshComm(MPI_COMM_SELF));
}

inline systems::SetupOptions setupOptions(bool partitioned)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    systems::SetupOptions setup;
    setup.dof_options.my_rank = partitioned ? rank : 0;
    setup.dof_options.world_size = partitioned ? size : 1;
    setup.dof_options.mpi_comm = partitioned ? MPI_COMM_WORLD : MPI_COMM_SELF;
    return setup;
}

/// A DOF named by what it is: field, global id of its vertex or cell, index
/// on that entity (the component of a vertex DOF, the position of a cell DOF).
using DofKey = std::tuple<int, long long, int>;

/// The key of every DOF of the rank's vertices (for @p vertex_fields) and
/// cells (for @p cell_fields), by monolithic DOF index; and whether the
/// entity is owned by the mesh partition.
struct KeyedDofs {
    std::unordered_map<GlobalIndex, DofKey> key_of;
    std::vector<std::pair<GlobalIndex, DofKey>> owned_entity_dofs;
};

inline KeyedDofs keyDofs(const systems::FESystem& system, const svmp::Mesh& mesh, bool partitioned,
                         const std::vector<FieldId>& vertex_fields, const std::vector<FieldId>& cell_fields)
{
    KeyedDofs out;
    const auto& local = mesh.local_mesh();
    for (const auto field : vertex_fields) {
        const auto& handler = system.fieldDofHandler(field);
        const auto offset = system.fieldDofOffset(field);
        for (svmp::index_t v = 0; v < static_cast<svmp::index_t>(local.n_vertices()); ++v) {
            const auto dofs = handler.getEntityDofMap()->getVertexDofs(static_cast<GlobalIndex>(v));
            for (std::size_t c = 0; c < dofs.size(); ++c) {
                const DofKey key{static_cast<int>(field), static_cast<long long>(local.vertex_gids()[static_cast<std::size_t>(v)]),
                                 static_cast<int>(c)};
                out.key_of[offset + dofs[c]] = key;
                if (!partitioned || mesh.is_owned_vertex(v)) {
                    out.owned_entity_dofs.emplace_back(offset + dofs[c], key);
                }
            }
        }
    }
    for (const auto field : cell_fields) {
        const auto& handler = system.fieldDofHandler(field);
        const auto offset = system.fieldDofOffset(field);
        for (svmp::index_t c = 0; c < static_cast<svmp::index_t>(local.n_cells()); ++c) {
            const auto dofs = handler.getCellDofs(static_cast<GlobalIndex>(c));
            for (std::size_t i = 0; i < dofs.size(); ++i) {
                const DofKey key{static_cast<int>(field), static_cast<long long>(local.cell_gids()[static_cast<std::size_t>(c)]),
                                 static_cast<int>(i)};
                out.key_of[offset + dofs[i]] = key;
                if (!partitioned || mesh.is_owned_cell(c)) {
                    out.owned_entity_dofs.emplace_back(offset + dofs[i], key);
                }
            }
        }
    }
    return out;
}

/// A value that depends on the key only.
inline Real keyedValue(const DofKey& key, double seed)
{
    const auto [field, entity, index] = key;
    return static_cast<Real>(0.3 + 0.2 * std::sin(1.3 * field + 0.71 * static_cast<double>(entity) + 0.37 * index + seed) +
                             0.05 * std::cos(0.23 * static_cast<double>(entity) * (index + 1) + 2.0 * seed));
}

/// Write @p value(key) into the rows the vector owns; with @p poison the
/// rank's ghost entries (stored after the owned ones) hold NaN until the
/// ghost update replaces them.
inline void fillKeyed(backends::GenericVector& vec, const KeyedDofs& keys,
                      const std::function<Real(const DofKey&)>& value, bool poison)
{
    vec.zero();
    const auto owned = vec.ownedGlobalRows();
    auto view = vec.createAssemblyView();
    view->beginAssemblyPhase();
    for (const auto row : owned) {
        const auto it = keys.key_of.find(row);
        if (it != keys.key_of.end()) {
            view->addVectorEntry(row, value(it->second), assembly::AddMode::Insert);
        }
    }
    view->finalizeAssembly();
    if (poison) {
        auto local = vec.localSpan();
        for (std::size_t i = owned.size(); i < local.size(); ++i) {
            local[i] = std::numeric_limits<Real>::quiet_NaN();
        }
    }
    vec.updateGhosts();
}

/// The values of the DOFs of the mesh-owned entities of every rank, by key.
inline std::map<DofKey, double> readKeyed(backends::GenericVector& vec, const KeyedDofs& keys, bool partitioned)
{
    vec.updateGhosts();
    auto view = vec.createGhostedReadView();
    std::vector<long long> flat_keys;
    std::vector<double> values;
    for (const auto& [row, key] : keys.owned_entity_dofs) {
        flat_keys.insert(flat_keys.end(), {std::get<0>(key), std::get<1>(key), std::get<2>(key)});
        values.push_back(static_cast<double>(view->getVectorEntry(row)));
    }
    if (partitioned) {
        int size = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        int count = static_cast<int>(values.size());
        std::vector<int> counts(static_cast<std::size_t>(size)), displs(static_cast<std::size_t>(size), 0);
        MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        for (int r = 1; r < size; ++r) {
            displs[static_cast<std::size_t>(r)] = displs[static_cast<std::size_t>(r - 1)] + counts[static_cast<std::size_t>(r - 1)];
        }
        const int total = displs.back() + counts.back();
        std::vector<double> all_values(static_cast<std::size_t>(total));
        MPI_Allgatherv(values.data(), count, MPI_DOUBLE, all_values.data(), counts.data(), displs.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);
        std::vector<int> key_counts(counts), key_displs(displs);
        for (auto& k : key_counts) k *= 3;
        for (auto& k : key_displs) k *= 3;
        std::vector<long long> all_keys(static_cast<std::size_t>(3 * total));
        MPI_Allgatherv(flat_keys.data(), 3 * count, MPI_LONG_LONG, all_keys.data(), key_counts.data(), key_displs.data(),
                       MPI_LONG_LONG, MPI_COMM_WORLD);
        flat_keys = std::move(all_keys);
        values = std::move(all_values);
    }
    std::map<DofKey, double> out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        out[{static_cast<int>(flat_keys[3 * i]), flat_keys[3 * i + 1], static_cast<int>(flat_keys[3 * i + 2])}] = values[i];
    }
    return out;
}

/// The largest difference of @p a from @p b per field, relative to the
/// field's largest |b| (a key missing on either side counts as a difference of 1).
inline std::map<int, double> relativeDifferences(const std::map<DofKey, double>& a, const std::map<DofKey, double>& b)
{
    std::map<int, double> scale;
    std::map<int, double> worst;
    for (const auto& [key, value] : b) {
        auto& s = scale[std::get<0>(key)];
        s = std::max(s, std::abs(value));
        worst[std::get<0>(key)] = 0.0;
    }
    for (const auto& [key, value] : b) {
        const auto field = std::get<0>(key);
        const auto it = a.find(key);
        const double d = it == a.end() ? 1.0
                                       : std::abs(it->second - value) / std::max(scale[field], 1e-300);
        worst[field] = std::max(worst[field], std::isfinite(d) ? d : 1.0);
    }
    if (a.size() != b.size()) {
        for (auto& [field, w] : worst) w = std::max(w, 1.0);
    }
    return worst;
}

/// FNV-1a over raw bytes.
inline std::uint64_t fnv1a(const void* data, std::size_t bytes, std::uint64_t h = 1469598103934665603ULL)
{
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

template <class T>
std::uint64_t hashVector(const std::vector<T>& v, std::uint64_t h = 1469598103934665603ULL)
{
    return v.empty() ? fnv1a("", 0, h) : fnv1a(v.data(), v.size() * sizeof(T), h);
}

/// Every rank's 64-bit words, concatenated in rank order on every rank.
inline std::vector<long long> gatherWords(const std::vector<long long>& local)
{
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int count = static_cast<int>(local.size());
    std::vector<int> counts(static_cast<std::size_t>(size)), displs(static_cast<std::size_t>(size), 0);
    MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for (int r = 1; r < size; ++r) {
        displs[static_cast<std::size_t>(r)] = displs[static_cast<std::size_t>(r - 1)] + counts[static_cast<std::size_t>(r - 1)];
    }
    std::vector<long long> all(static_cast<std::size_t>(displs.back() + counts.back()));
    MPI_Allgatherv(local.data(), count, MPI_LONG_LONG, all.data(), counts.data(), displs.data(), MPI_LONG_LONG,
                   MPI_COMM_WORLD);
    return all;
}

}  // namespace svmp::FE::test::layout

#endif  // SVMP_FE_TESTS_ASSEMBLY_DISTRIBUTED_LAYOUT_TEST_HELPERS_H
