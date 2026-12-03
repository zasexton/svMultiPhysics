/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TESTS_SYSTEMS_FIELD_STATE_TEST_SUPPORT_H
#define SVMP_FE_TESTS_SYSTEMS_FIELD_STATE_TEST_SUPPORT_H

/**
 * @file FieldStateTestSupport.h
 * @brief Meshes, systems and an independent DOF identity for the field-state record tests.
 *
 * The expected value of a DOF is computed from its physical node (the image of
 * its basis node under the cell's geometry), its component and, for DOFs that
 * belong to one cell, that cell's centroid. This identity does not use the
 * keys of FieldStateRecords, so a wrong key, slot or mode map shows as a wrong
 * value.
 */

#include "Assembly/Assembler.h"
#include "Basis/LagrangeBasis.h"
#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"
#include "Elements/ReferenceElement.h"
#include "Spaces/GlobalSpace.h"
#include "Spaces/SpaceFactory.h"
#include "Systems/FESystem.h"
#include "Systems/FieldRegistry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <vector>

namespace svmp::FE::field_state_test {

struct MeshData {
    ElementType type{ElementType::Triangle3};
    int dim{2};
    std::vector<std::array<Real, 3>> nodes{};
    std::vector<std::vector<GlobalIndex>> cells{};
    std::vector<GlobalIndex> vertex_gids{};
    std::vector<GlobalIndex> cell_gids{};
    std::vector<int> cell_owner{};          // owning rank per cell (all 0 in serial)
    bool explicit_faces{false};             // give the DofHandler faces in first-cell order
};

/// A replicated mesh access: every rank sees every cell; ownership from MeshData::cell_owner.
class MeshDataAccess final : public assembly::IMeshAccess {
public:
    MeshDataAccess(MeshData data, int rank) : data_(std::move(data)), rank_(rank) {}

    [[nodiscard]] GlobalIndex numCells() const override { return static_cast<GlobalIndex>(data_.cells.size()); }
    [[nodiscard]] GlobalIndex numOwnedCells() const override
    {
        return static_cast<GlobalIndex>(std::count(data_.cell_owner.begin(), data_.cell_owner.end(), rank_));
    }
    [[nodiscard]] GlobalIndex numVertices() const override { return static_cast<GlobalIndex>(data_.nodes.size()); }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return data_.dim; }
    [[nodiscard]] bool isOwnedCell(GlobalIndex c) const override
    {
        return data_.cell_owner.at(static_cast<std::size_t>(c)) == rank_;
    }
    [[nodiscard]] int getCellOwnerRank(GlobalIndex c) const override
    {
        return data_.cell_owner.at(static_cast<std::size_t>(c));
    }
    [[nodiscard]] ElementType getCellType(GlobalIndex) const override { return data_.type; }
    void getCellNodes(GlobalIndex c, std::vector<GlobalIndex>& nodes) const override
    {
        nodes = data_.cells.at(static_cast<std::size_t>(c));
    }
    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex v) const override
    {
        return data_.nodes.at(static_cast<std::size_t>(v));
    }
    void getCellCoordinates(GlobalIndex c, std::vector<std::array<Real, 3>>& coords) const override
    {
        const auto& cell = data_.cells.at(static_cast<std::size_t>(c));
        coords.resize(cell.size());
        for (std::size_t i = 0; i < cell.size(); ++i) {
            coords[i] = data_.nodes.at(static_cast<std::size_t>(cell[i]));
        }
    }
    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex, GlobalIndex) const override { return 0; }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override { return -1; }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex) const override
    {
        return {0, 0};
    }
    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c) callback(c);
    }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c) {
            if (isOwnedCell(c)) callback(c);
        }
    }
    void forEachBoundaryFace(int, std::function<void(GlobalIndex, GlobalIndex)>) const override {}
    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)>) const override {}

    [[nodiscard]] const MeshData& data() const noexcept { return data_; }

private:
    MeshData data_;
    int rank_{0};
};

[[nodiscard]] inline int cornerCountOf(ElementType t)
{
    switch (t) {
        case ElementType::Triangle3: return 3;
        case ElementType::Quad4: return 4;
        case ElementType::Tetra4: return 4;
        case ElementType::Hex8: return 8;
        default: return 0;
    }
}

[[nodiscard]] inline dofs::MeshTopologyInfo topologyOf(const MeshData& m, int rank, int world)
{
    dofs::MeshTopologyInfo topo;
    topo.n_cells = static_cast<GlobalIndex>(m.cells.size());
    topo.n_vertices = static_cast<GlobalIndex>(m.nodes.size());
    topo.dim = m.dim;
    topo.cell2vertex_offsets.push_back(0);
    for (const auto& c : m.cells) {
        for (const auto v : c) topo.cell2vertex_data.push_back(static_cast<MeshIndex>(v));
        topo.cell2vertex_offsets.push_back(static_cast<MeshOffset>(topo.cell2vertex_data.size()));
    }
    for (const auto g : m.vertex_gids) topo.vertex_gids.push_back(static_cast<dofs::gid_t>(g));
    for (const auto g : m.cell_gids) topo.cell_gids.push_back(static_cast<dofs::gid_t>(g));
    topo.cell_owner_ranks = m.cell_owner;
    for (int r = 0; r < world; ++r) {
        if (r != rank) topo.neighbor_ranks.push_back(r);
    }
    if (m.explicit_faces) {
        // Faces in the vertex order of the first cell that has them.
        const auto ref = elements::ReferenceElement::create(m.type);
        std::map<std::vector<GlobalIndex>, GlobalIndex> face_id;
        topo.cell2face_offsets.push_back(0);
        topo.face2vertex_offsets.push_back(0);
        for (const auto& c : m.cells) {
            for (std::size_t lf = 0; lf < ref.num_faces(); ++lf) {
                std::vector<GlobalIndex> fv;
                for (const auto ln : ref.face_nodes(lf)) fv.push_back(c[static_cast<std::size_t>(ln)]);
                auto key = fv;
                std::sort(key.begin(), key.end());
                auto it = face_id.find(key);
                if (it == face_id.end()) {
                    it = face_id.emplace(key, static_cast<GlobalIndex>(face_id.size())).first;
                    for (const auto v : fv) topo.face2vertex_data.push_back(static_cast<MeshIndex>(v));
                    topo.face2vertex_offsets.push_back(static_cast<MeshOffset>(topo.face2vertex_data.size()));
                }
                topo.cell2face_data.push_back(static_cast<MeshIndex>(it->second));
            }
            topo.cell2face_offsets.push_back(static_cast<MeshOffset>(topo.cell2face_data.size()));
        }
        topo.n_faces = static_cast<GlobalIndex>(face_id.size());
    }
    return topo;
}

[[nodiscard]] inline double perturbation(int i, int j, int k)
{
    const auto h = static_cast<std::uint32_t>(i * 73856093 ^ j * 19349663 ^ k * 83492791);
    return 0.06 * (static_cast<double>(h % 1000u) / 1000.0 - 0.5);
}

/// Structured triangles on [0,1]^2 with distorted interior nodes and sparse gids.
[[nodiscard]] inline MeshData triMesh(int n)
{
    MeshData m;
    m.type = ElementType::Triangle3;
    m.dim = 2;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            const bool interior = i > 0 && j > 0 && i < n && j < n;
            const double dx = interior ? perturbation(i, j, 0) / n : 0.0;
            const double dy = interior ? perturbation(j, i, 1) / n : 0.0;
            m.nodes.push_back({static_cast<double>(i) / n + dx, static_cast<double>(j) / n + dy, 0.0});
        }
    }
    auto id = [n](int i, int j) { return static_cast<GlobalIndex>(j * (n + 1) + i); };
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            m.cells.push_back({id(i, j), id(i + 1, j), id(i + 1, j + 1)});
            m.cells.push_back({id(i, j), id(i + 1, j + 1), id(i, j + 1)});
        }
    }
    for (std::size_t v = 0; v < m.nodes.size(); ++v) m.vertex_gids.push_back(1000 + 7 * static_cast<GlobalIndex>(v));
    for (std::size_t c = 0; c < m.cells.size(); ++c) m.cell_gids.push_back(50 + 13 * static_cast<GlobalIndex>(c));
    m.cell_owner.assign(m.cells.size(), 0);
    return m;
}

/// Structured hexahedra on [0,1]^3 with distorted interior nodes and sparse gids.
[[nodiscard]] inline MeshData hexMesh(int nx, int ny, int nz)
{
    MeshData m;
    m.type = ElementType::Hex8;
    m.dim = 3;
    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                const bool interior = i > 0 && j > 0 && k > 0 && i < nx && j < ny && k < nz;
                const double d = interior ? perturbation(i, j, k) : 0.0;
                m.nodes.push_back({static_cast<double>(i) / nx + d / nx, static_cast<double>(j) / ny - d / ny,
                                   static_cast<double>(k) / nz + 0.5 * d / nz});
            }
        }
    }
    auto id = [nx, ny](int i, int j, int k) {
        return static_cast<GlobalIndex>((k * (ny + 1) + j) * (nx + 1) + i);
    };
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                m.cells.push_back({id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k),
                                   id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)});
            }
        }
    }
    for (std::size_t v = 0; v < m.nodes.size(); ++v) m.vertex_gids.push_back(500 + 3 * static_cast<GlobalIndex>(v));
    for (std::size_t c = 0; c < m.cells.size(); ++c) m.cell_gids.push_back(9 + 5 * static_cast<GlobalIndex>(c));
    m.cell_owner.assign(m.cells.size(), 0);
    return m;
}

/// Each hexahedron of hexMesh(n, n, n) split into six tetrahedra around its main diagonal.
[[nodiscard]] inline MeshData tetMesh(int n)
{
    const auto h = hexMesh(n, n, n);
    MeshData m;
    m.type = ElementType::Tetra4;
    m.dim = 3;
    m.nodes = h.nodes;
    m.vertex_gids = h.vertex_gids;
    auto corner = [](int i, int j, int k) {
        static const int tab[2][2][2] = {{{0, 4}, {3, 7}}, {{1, 5}, {2, 6}}};
        return tab[i][j][k];
    };
    const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (const auto& hc : h.cells) {
        for (const auto& p : perms) {
            std::array<int, 3> b{0, 0, 0};
            std::vector<GlobalIndex> tet{hc[static_cast<std::size_t>(corner(0, 0, 0))]};
            for (int s = 0; s < 3; ++s) {
                b[static_cast<std::size_t>(p[s])] = 1;
                tet.push_back(hc[static_cast<std::size_t>(corner(b[0], b[1], b[2]))]);
            }
            m.cells.push_back(tet);
        }
    }
    for (std::size_t c = 0; c < m.cells.size(); ++c) m.cell_gids.push_back(77 + 11 * static_cast<GlobalIndex>(c));
    m.cell_owner.assign(m.cells.size(), 0);
    return m;
}

/// Structured quadrilaterals on [0, 0.9876543211]^2 with distorted interior nodes and sparse gids.
[[nodiscard]] inline MeshData quadMesh(int n)
{
    MeshData m;
    m.type = ElementType::Quad4;
    m.dim = 2;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            const bool interior = i > 0 && j > 0 && i < n && j < n;
            const double dx = interior ? perturbation(i, j, 0) / n : 0.0;
            const double dy = interior ? perturbation(j, i, 1) / n : 0.0;
            m.nodes.push_back({0.9876543211 * (static_cast<double>(i) / n + dx),
                               0.9876543211 * (static_cast<double>(j) / n + dy), 0.0});
        }
    }
    auto id = [n](int i, int j) { return static_cast<GlobalIndex>(j * (n + 1) + i); };
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) m.cells.push_back({id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)});
    }
    for (std::size_t v = 0; v < m.nodes.size(); ++v) m.vertex_gids.push_back(300 + 5 * static_cast<GlobalIndex>(v));
    for (std::size_t c = 0; c < m.cells.size(); ++c) m.cell_gids.push_back(20 + 3 * static_cast<GlobalIndex>(c));
    m.cell_owner.assign(m.cells.size(), 0);
    return m;
}

/// Reference-cell symmetries (vertex permutations) including reflections, ending with the identity.
[[nodiscard]] inline std::vector<std::vector<int>> referenceSymmetries(ElementType t)
{
    switch (t) {
        case ElementType::Tetra4: return {{1, 2, 3, 0}, {0, 2, 1, 3}, {2, 0, 1, 3}, {3, 2, 1, 0}, {1, 0, 3, 2}, {0, 1, 2, 3}};
        case ElementType::Hex8:
            return {{1, 0, 3, 2, 5, 4, 7, 6}, {3, 2, 1, 0, 7, 6, 5, 4}, {4, 5, 6, 7, 0, 1, 2, 3}, {0, 3, 2, 1, 4, 7, 6, 5},
                    {0, 1, 2, 3, 4, 5, 6, 7}};
        case ElementType::Quad4: return {{1, 0, 3, 2}, {0, 3, 2, 1}, {3, 2, 1, 0}, {1, 2, 3, 0}, {0, 1, 2, 3}};
        case ElementType::Triangle3: return {{0, 2, 1}, {1, 2, 0}, {2, 1, 0}, {0, 1, 2}};
        default: return {};
    }
}

/// Cell c lists its vertices by symmetries[c % size].
[[nodiscard]] inline MeshData permutedBy(const MeshData& m, const std::vector<std::vector<int>>& symmetries)
{
    MeshData out = m;
    for (std::size_t c = 0; c < m.cells.size(); ++c) {
        const auto& s = symmetries[c % symmetries.size()];
        for (std::size_t i = 0; i < s.size(); ++i) out.cells[c][i] = m.cells[c][static_cast<std::size_t>(s[i])];
    }
    return out;
}

/// The same mesh with its local vertex and cell order shuffled (gids carried along).
[[nodiscard]] inline MeshData shuffled(const MeshData& m, unsigned seed)
{
    const auto nv = m.nodes.size();
    const auto nc = m.cells.size();
    std::vector<std::size_t> vperm(nv);
    std::vector<std::size_t> cperm(nc);
    std::iota(vperm.begin(), vperm.end(), std::size_t{0});
    std::iota(cperm.begin(), cperm.end(), std::size_t{0});
    auto mix = [seed](std::size_t i) { return (i * 2654435761u + seed * 40503u) % 1000003u; };
    std::sort(vperm.begin(), vperm.end(), [&](std::size_t a, std::size_t b) { return mix(a) < mix(b); });
    std::sort(cperm.begin(), cperm.end(), [&](std::size_t a, std::size_t b) { return mix(a + 7) < mix(b + 7); });
    std::vector<GlobalIndex> new_of_old(nv);
    for (std::size_t i = 0; i < nv; ++i) new_of_old[vperm[i]] = static_cast<GlobalIndex>(i);
    MeshData out = m;
    for (std::size_t i = 0; i < nv; ++i) {
        out.nodes[i] = m.nodes[vperm[i]];
        out.vertex_gids[i] = m.vertex_gids[vperm[i]];
    }
    for (std::size_t i = 0; i < nc; ++i) {
        out.cells[i] = m.cells[cperm[i]];
        for (auto& v : out.cells[i]) v = new_of_old[static_cast<std::size_t>(v)];
        out.cell_gids[i] = m.cell_gids[cperm[i]];
        out.cell_owner[i] = m.cell_owner[cperm[i]];
    }
    return out;
}

/// The same mesh with every cell's vertices listed in another order (a symmetry of the reference cell).
[[nodiscard]] inline MeshData permutedCellVertices(const MeshData& m)
{
    std::vector<std::vector<int>> symmetries;
    switch (m.type) {
        case ElementType::Triangle3: symmetries = {{1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {2, 1, 0}, {1, 0, 2}}; break;
        case ElementType::Quad4: symmetries = {{1, 2, 3, 0}, {2, 3, 0, 1}, {3, 0, 1, 2}, {1, 0, 3, 2}}; break;
        case ElementType::Hex8:
            symmetries = {{1, 2, 3, 0, 5, 6, 7, 4}, {7, 6, 5, 4, 3, 2, 1, 0}, {4, 5, 1, 0, 7, 6, 2, 3}};
            break;
        default: break;
    }
    MeshData out = m;
    for (std::size_t c = 0; c < m.cells.size(); ++c) {
        const auto& s = symmetries[c % symmetries.size()];
        for (std::size_t i = 0; i < s.size(); ++i) {
            out.cells[c][i] = m.cells[c][static_cast<std::size_t>(s[i])];
        }
    }
    return out;
}

struct FieldDef {
    std::string name;
    spaces::SpaceType type{spaces::SpaceType::H1};
    int order{1};
    int components{1};
    bool global{false};
};

struct BuiltSystem {
    std::shared_ptr<MeshDataAccess> mesh;
    std::unique_ptr<systems::FESystem> sys;
    std::map<std::string, FieldId> ids;
};

[[nodiscard]] inline BuiltSystem buildSystem(const MeshData& m, const std::vector<FieldDef>& defs, bool reverse,
                                             bool spatial_ordering, int rank = 0, int world = 1
#if FE_HAS_MPI
                                             ,
                                             MPI_Comm comm = MPI_COMM_SELF
#endif
)
{
    BuiltSystem b;
    b.mesh = std::make_shared<MeshDataAccess>(m, rank);
    b.sys = std::make_unique<systems::FESystem>(b.mesh);
    auto order = defs;
    if (reverse) std::reverse(order.begin(), order.end());
    for (const auto& d : order) {
        std::shared_ptr<const spaces::FunctionSpace> space;
        if (d.global) {
            space = std::make_shared<spaces::GlobalSpace>(1);
        } else {
            space = spaces::Space(d.type, m.type, d.order, d.components);
        }
        b.ids[d.name] = b.sys->addField(systems::FieldSpec{.name = d.name, .space = space, .components = d.components});
    }
    systems::SetupOptions opts;
    opts.dof_options.enable_spatial_locality_ordering = spatial_ordering;
    opts.dof_options.my_rank = rank;
    opts.dof_options.world_size = world;
#if FE_HAS_MPI
    opts.dof_options.mpi_comm = comm;
#endif
    if (world > 1) {
        opts.dof_options.ownership = dofs::OwnershipStrategy::VertexGID;
    }
    systems::SetupInputs inputs;
    inputs.topology_override = topologyOf(m, rank, world);
    b.sys->setup(opts, inputs);
    return b;
}

/// Independent identity of a field-local DOF: (component, physical node, cell centroid for cell DOFs).
struct DofIdentity {
    int component{0};
    std::array<long long, 3> node{};
    std::array<long long, 3> cell{};
    bool cell_private{false};
    bool global{false};
};

/// A coordinate on a 1e-9 grid shifted by an irrational offset, so that nodes
/// at short decimal positions (exact half-grid points of an unshifted grid,
/// which round-off sends either way) stay away from grid midpoints.
[[nodiscard]] inline long long roundCoordinate(double x)
{
    return std::llround((x + 0.31830988618379067) * 1e9);
}

/// Identity of every DOF of @p field visible on this rank (field-local index -> identity).
[[nodiscard]] inline std::map<GlobalIndex, DofIdentity> dofIdentities(const systems::FESystem& sys, const MeshData& md,
                                                                       FieldId field)
{
    std::map<GlobalIndex, DofIdentity> out;
    const auto& rec = sys.fieldRecord(field);
    const auto& handler = sys.fieldDofHandler(field);
    if (rec.scope == systems::FieldScope::Global) {
        for (GlobalIndex d = 0; d < handler.getNumDofs(); ++d) {
            DofIdentity id;
            id.global = true;
            id.component = static_cast<int>(d);
            out[d] = id;
        }
        return out;
    }
    const auto* emap = handler.getEntityDofMap();
    const auto* nodal = dynamic_cast<const basis::LagrangeBasis*>(&rec.space->element().basis());
    basis::LagrangeBasis geometry(md.type, 1);
    const int comps = std::max(1, rec.space->value_dimension());
    for (GlobalIndex c = 0; c < static_cast<GlobalIndex>(md.cells.size()); ++c) {
        const auto dofs = handler.getCellDofs(c);
        const auto scalar = dofs.size() / static_cast<std::size_t>(comps);
        const auto& cell = md.cells[static_cast<std::size_t>(c)];
        std::array<double, 3> centroid{};
        for (const auto v : cell) {
            for (int k = 0; k < 3; ++k) centroid[static_cast<std::size_t>(k)] += md.nodes[static_cast<std::size_t>(v)][static_cast<std::size_t>(k)] / static_cast<double>(cell.size());
        }
        for (std::size_t s = 0; s < scalar; ++s) {
            std::array<double, 3> x{};
            if (nodal != nullptr) {
                std::vector<Real> n;
                geometry.evaluate_values(nodal->nodes()[s], n);
                for (std::size_t i = 0; i < cell.size(); ++i) {
                    for (int k = 0; k < 3; ++k) x[static_cast<std::size_t>(k)] += n[i] * md.nodes[static_cast<std::size_t>(cell[i])][static_cast<std::size_t>(k)];
                }
            }
            for (int comp = 0; comp < comps; ++comp) {
                const auto dof = dofs[static_cast<std::size_t>(comp) * scalar + s];
                DofIdentity id;
                id.component = comp;
                for (int k = 0; k < 3; ++k) {
                    id.node[static_cast<std::size_t>(k)] = roundCoordinate(x[static_cast<std::size_t>(k)]);
                }
                const auto entity = emap->getDofEntity(dof);
                id.cell_private = entity && entity->kind == dofs::EntityKind::Cell;
                if (id.cell_private) {
                    for (int k = 0; k < 3; ++k) id.cell[static_cast<std::size_t>(k)] = roundCoordinate(centroid[static_cast<std::size_t>(k)]);
                }
                out[dof] = id;
            }
        }
    }
    return out;
}

[[nodiscard]] inline std::map<GlobalIndex, DofIdentity> dofIdentities(const BuiltSystem& b, FieldId field)
{
    return dofIdentities(*b.sys, b.mesh->data(), field);
}

/// A value in [0, 1) determined by (field name, identity, level).
[[nodiscard]] inline double identityValue(const std::string& field, const DofIdentity& id, int level)
{
    std::uint64_t h = 1469598103934665603ULL;
    auto add = [&h](std::uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h *= 1099511628211ULL;
    };
    for (const char ch : field) add(static_cast<std::uint64_t>(static_cast<unsigned char>(ch)));
    add(static_cast<std::uint64_t>(id.component));
    add(id.global ? 1u : 0u);
    for (const auto x : id.node) add(static_cast<std::uint64_t>(x));
    add(id.cell_private ? 1u : 0u);
    for (const auto x : id.cell) add(static_cast<std::uint64_t>(x));
    add(static_cast<std::uint64_t>(level));
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

/// Expected value at each global row of the system (rows not visible on this rank are NaN).
/// Expected values of an H(curl)/H(div) field (oriented moments), keyed by the
/// physical entity: an edge by its end points from the lower-gid end (the
/// orientation of edge moments), a face by its centroid, the moment's place in
/// the face's list and, for a single normal moment, the side its face normal
/// points to (the normal follows the face's vertex order, so a face listed in
/// the other direction carries the opposite value); a cell by its centroid.
[[nodiscard]] inline std::map<GlobalIndex, double> vectorBasisValues(const BuiltSystem& b, const std::string& name,
                                                                     FieldId field, int level)
{
    std::map<GlobalIndex, double> out;
    const auto& md = b.mesh->data();
    const auto* emap = b.sys->fieldDofHandler(field).getEntityDofMap();
    std::map<GlobalIndex, std::array<Real, 3>> coords;
    for (std::size_t v = 0; v < md.nodes.size(); ++v) coords[md.vertex_gids[v]] = md.nodes[v];
    auto hash = [&](const char* kind, const std::vector<long long>& words, std::size_t slot) {
        DofIdentity id;
        id.component = static_cast<int>(slot);
        id.global = true;
        for (std::size_t k = 0; k < 3 && k < words.size(); ++k) id.node[k] = words[k];
        for (std::size_t k = 3; k < 6 && k < words.size(); ++k) id.cell[k - 3] = words[k];
        return identityValue(name + kind, id, level);
    };
    for (GlobalIndex e = 0; e < emap->numEdges(); ++e) {
        const auto dofs = emap->getEdgeDofs(e);
        const auto frame = emap->edgeFrame(e);
        if (dofs.empty() || frame.size() != 2u) continue;
        const auto& a = coords.at(frame[0]);
        const auto& c = coords.at(frame[1]);
        const std::vector<long long> words{roundCoordinate(a[0]), roundCoordinate(a[1]), roundCoordinate(a[2]),
                                           roundCoordinate(c[0]), roundCoordinate(c[1]), roundCoordinate(c[2])};
        for (std::size_t s = 0; s < dofs.size(); ++s) out[dofs[s]] = hash("|edge", words, s);
    }
    for (GlobalIndex f = 0; f < emap->numFaces(); ++f) {
        const auto dofs = emap->getFaceDofs(f);
        const auto frame = emap->faceFrame(f);
        if (dofs.empty() || frame.size() < 3u) continue;
        std::array<double, 3> centroid{};
        for (const auto g : frame) {
            for (int k = 0; k < 3; ++k) centroid[k] += coords.at(g)[k] / static_cast<double>(frame.size());
        }
        const auto& p0 = coords.at(frame[0]);
        const auto& p1 = coords.at(frame[1]);
        const auto& p2 = coords.at(frame[2]);
        const std::array<double, 3> u{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const std::array<double, 3> w{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        const std::array<double, 3> normal{u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        const double side = (0.3 * normal[0] + 0.5 * normal[1] + 0.8 * normal[2]) >= 0.0 ? 1.0 : -1.0;
        const std::vector<long long> words{roundCoordinate(centroid[0]), roundCoordinate(centroid[1]),
                                           roundCoordinate(centroid[2])};
        for (std::size_t s = 0; s < dofs.size(); ++s) {
            out[dofs[s]] = hash("|face", words, s) * (dofs.size() == 1u ? side : 1.0);
        }
    }
    for (GlobalIndex c = 0; c < static_cast<GlobalIndex>(md.cells.size()); ++c) {
        const auto dofs = emap->getCellInteriorDofs(c);
        if (dofs.empty()) continue;
        std::array<double, 3> centroid{};
        for (const auto v : md.cells[static_cast<std::size_t>(c)]) {
            for (int k = 0; k < 3; ++k) {
                centroid[k] += md.nodes[static_cast<std::size_t>(v)][k] / static_cast<double>(md.cells[static_cast<std::size_t>(c)].size());
            }
        }
        const std::vector<long long> words{roundCoordinate(centroid[0]), roundCoordinate(centroid[1]),
                                           roundCoordinate(centroid[2])};
        for (std::size_t s = 0; s < dofs.size(); ++s) out[dofs[s]] = hash("|cell", words, s);
    }
    return out;
}

[[nodiscard]] inline bool isVectorBasis(const systems::FESystem& sys, FieldId field)
{
    const auto c = sys.fieldRecord(field).space->continuity();
    return c == Continuity::H_curl || c == Continuity::H_div;
}

[[nodiscard]] inline std::vector<double> expectedValues(const BuiltSystem& b, int level)
{
    const auto n = b.sys->dofHandler().getNumDofs();
    std::vector<double> out(static_cast<std::size_t>(n), std::numeric_limits<double>::quiet_NaN());
    for (const auto& [name, id] : b.ids) {
        const auto offset = b.sys->fieldDofOffset(id);
        if (b.sys->fieldRecord(id).scope != systems::FieldScope::Global && isVectorBasis(*b.sys, id)) {
            for (const auto& [dof, value] : vectorBasisValues(b, name, id, level)) {
                out[static_cast<std::size_t>(offset + dof)] = value;
            }
            continue;
        }
        for (const auto& [dof, identity] : dofIdentities(b, id)) {
            out[static_cast<std::size_t>(offset + dof)] = identityValue(name, identity, level);
        }
    }
    return out;
}

} // namespace svmp::FE::field_state_test

#endif // SVMP_FE_TESTS_SYSTEMS_FIELD_STATE_TEST_SUPPORT_H
