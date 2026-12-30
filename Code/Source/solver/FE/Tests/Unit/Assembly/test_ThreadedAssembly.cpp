/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_ThreadedAssembly.cpp
 * @brief Threaded StandardAssembler loops give the serial system bitwise.
 *
 * The threaded path (FE/Docs/ThreadedAssembly.md) computes items on several
 * threads and inserts them in item order. These tests assemble the same
 * system with 1 and with several threads on a structured tetrahedral mesh
 * whose vertices are shared by many cells, so most global entries receive
 * many contributions and any change of summation order would show up, and
 * compare the matrix and vector bit for bit. They also cover the serial
 * continuation after lazy work deferred from a thread, constrained insertion,
 * and the thread pool itself. The mixed-block cell loop is also threaded by
 * OpenMP threads; its test sets them explicitly.
 */

#include <gtest/gtest.h>

#include "Assembly/AssemblyThreadPool.h"
#include "Assembly/ConcurrentCompute.h"
#include "Assembly/CutIntegrationContext.h"
#include "Assembly/GlobalSystemView.h"
#include "Assembly/MeshAccess.h"
#include "Assembly/StandardAssembler.h"
#include "Constraints/AffineConstraints.h"
#include "Core/DeterministicParallel.h"
#include "Dofs/DofMap.h"
#include "Elements/ReferenceElement.h"
#include "Forms/CutCellForms.h"
#include "Forms/FormCompiler.h"
#include "Forms/FormExpr.h"
#include "Forms/FormKernels.h"
#include "Forms/JIT/JITCompiler.h"
#include "Forms/JIT/JITKernelWrapper.h"
#include "Forms/MixedBlockKernelSet.h"
#include "Forms/MonolithicCellKernel.h"
#include "Forms/Vocabulary.h"
#include "Mesh/Mesh.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace svmp {
namespace FE {
namespace assembly {
namespace test {

namespace {

// Assembly threads are used only with one OpenMP thread (with more, the
// serial loops would split cell batches across OpenMP threads), so the tests
// run with one OpenMP thread whatever OMP_NUM_THREADS says.
class SingleOpenMPThreadEnvironment final : public ::testing::Environment {
public:
    void SetUp() override
    {
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
    }
};

[[maybe_unused]] ::testing::Environment* const kSingleOpenMPThread =
    ::testing::AddGlobalTestEnvironment(new SingleOpenMPThreadEnvironment);

// Structured tetrahedral mesh of the unit cube: n^3 cubes, six tetrahedra per
// cube (Freudenthal split along the main diagonal, conforming), with
// deterministically perturbed interior vertices so that no two cells are
// congruent.
class StructuredTetMesh final : public IMeshAccess {
public:
    explicit StructuredTetMesh(int n) : n_(n)
    {
        const int np = n + 1;
        const Real h = Real{1.0} / static_cast<Real>(n);
        coords_.resize(static_cast<std::size_t>(np * np * np));
        for (int k = 0; k < np; ++k) {
            for (int j = 0; j < np; ++j) {
                for (int i = 0; i < np; ++i) {
                    std::array<Real, 3> x{h * i, h * j, h * k};
                    const bool interior = i > 0 && j > 0 && k > 0 && i < n && j < n && k < n;
                    if (interior) {
                        x[0] += Real{0.11} * h * std::sin(Real{1.3} * i + Real{0.7} * j + Real{0.3} * k);
                        x[1] += Real{0.09} * h * std::cos(Real{0.4} * i + Real{1.1} * j + Real{0.5} * k);
                        x[2] += Real{0.07} * h * std::sin(Real{0.9} * i + Real{0.2} * j + Real{1.7} * k);
                    }
                    coords_[static_cast<std::size_t>(node(i, j, k))] = x;
                }
            }
        }
        static constexpr std::array<std::array<int, 3>, 6> perms{{
            {{0, 1, 2}}, {{0, 2, 1}}, {{1, 0, 2}}, {{1, 2, 0}}, {{2, 0, 1}}, {{2, 1, 0}},
        }};
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    for (const auto& p : perms) {
                        std::array<int, 3> c{i, j, k};
                        std::array<GlobalIndex, 4> tet{};
                        tet[0] = node(c[0], c[1], c[2]);
                        for (int s = 0; s < 3; ++s) {
                            c[static_cast<std::size_t>(p[static_cast<std::size_t>(s)])] += 1;
                            tet[static_cast<std::size_t>(s + 1)] = node(c[0], c[1], c[2]);
                        }
                        if (signedVolume(tet) < 0.0) {
                            std::swap(tet[1], tet[2]);
                        }
                        cells_.push_back(tet);
                    }
                }
            }
        }
        buildFaces();
    }

    [[nodiscard]] GlobalIndex numCells() const override
    {
        return static_cast<GlobalIndex>(cells_.size());
    }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return numCells(); }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override
    {
        return static_cast<GlobalIndex>(boundary_faces_.size());
    }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override
    {
        return static_cast<GlobalIndex>(interior_faces_.size());
    }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool isOwnedCell(GlobalIndex) const override { return true; }
    [[nodiscard]] ElementType getCellType(GlobalIndex) const override { return ElementType::Tetra4; }

    void getCellNodes(GlobalIndex cell_id, std::vector<GlobalIndex>& nodes) const override
    {
        const auto& c = cells_.at(static_cast<std::size_t>(cell_id));
        nodes.assign(c.begin(), c.end());
    }

    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return coords_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(GlobalIndex cell_id,
                            std::vector<std::array<Real, 3>>& coords) const override
    {
        const auto& c = cells_.at(static_cast<std::size_t>(cell_id));
        coords.clear();
        for (const auto v : c) {
            coords.push_back(coords_[static_cast<std::size_t>(v)]);
        }
    }

    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex face_id, GlobalIndex cell_id) const override
    {
        const auto& f = faces_.at(static_cast<std::size_t>(face_id));
        for (std::size_t s = 0; s < f.cells.size(); ++s) {
            if (f.cells[s] == cell_id) {
                return f.local[s];
            }
        }
        throw std::invalid_argument("StructuredTetMesh: cell is not adjacent to face");
    }

    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override { return 1; }

    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex face_id) const override
    {
        const auto& f = faces_.at(static_cast<std::size_t>(face_id));
        return {f.cells[0], f.cells.size() > 1 ? f.cells[1] : GlobalIndex{-1}};
    }

    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c) {
            callback(c);
        }
    }

    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override
    {
        forEachCell(std::move(callback));
    }

    void forEachBoundaryFace(int, std::function<void(GlobalIndex, GlobalIndex)> callback) const override
    {
        for (const auto f : boundary_faces_) {
            callback(f, faces_[static_cast<std::size_t>(f)].cells[0]);
        }
    }

    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)> callback) const override
    {
        for (const auto f : interior_faces_) {
            const auto& face = faces_[static_cast<std::size_t>(f)];
            callback(f, face.cells[0], face.cells[1]);
        }
    }

    [[nodiscard]] GlobalIndex numNodes() const { return static_cast<GlobalIndex>(coords_.size()); }
    [[nodiscard]] const std::array<GlobalIndex, 4>& cell(GlobalIndex c) const
    {
        return cells_[static_cast<std::size_t>(c)];
    }

private:
    struct Face {
        std::vector<GlobalIndex> cells;
        std::vector<LocalIndex> local;
    };

    [[nodiscard]] GlobalIndex node(int i, int j, int k) const
    {
        const int np = n_ + 1;
        return static_cast<GlobalIndex>(i + np * (j + np * k));
    }

    [[nodiscard]] Real signedVolume(const std::array<GlobalIndex, 4>& t) const
    {
        const auto& a = coords_[static_cast<std::size_t>(t[0])];
        std::array<std::array<Real, 3>, 3> e{};
        for (int r = 0; r < 3; ++r) {
            const auto& b = coords_[static_cast<std::size_t>(t[static_cast<std::size_t>(r + 1)])];
            for (int d = 0; d < 3; ++d) {
                e[static_cast<std::size_t>(r)][static_cast<std::size_t>(d)] =
                    b[static_cast<std::size_t>(d)] - a[static_cast<std::size_t>(d)];
            }
        }
        return e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) -
               e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) +
               e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
    }

    void buildFaces()
    {
        const auto& ref = elements::ReferenceElement::shared(ElementType::Tetra4);
        std::map<std::array<GlobalIndex, 3>, std::size_t> index;
        for (std::size_t c = 0; c < cells_.size(); ++c) {
            for (std::size_t lf = 0; lf < 4u; ++lf) {
                const auto& fn = ref.face_nodes(lf);
                std::array<GlobalIndex, 3> key{
                    cells_[c][static_cast<std::size_t>(fn[0])],
                    cells_[c][static_cast<std::size_t>(fn[1])],
                    cells_[c][static_cast<std::size_t>(fn[2])]};
                std::sort(key.begin(), key.end());
                auto [it, inserted] = index.emplace(key, faces_.size());
                if (inserted) {
                    faces_.emplace_back();
                }
                auto& face = faces_[it->second];
                face.cells.push_back(static_cast<GlobalIndex>(c));
                face.local.push_back(static_cast<LocalIndex>(lf));
            }
        }
        for (std::size_t f = 0; f < faces_.size(); ++f) {
            (faces_[f].cells.size() == 2u ? interior_faces_ : boundary_faces_)
                .push_back(static_cast<GlobalIndex>(f));
        }
    }

    int n_;
    std::vector<std::array<Real, 3>> coords_{};
    std::vector<std::array<GlobalIndex, 4>> cells_{};
    std::vector<Face> faces_{};
    std::vector<GlobalIndex> interior_faces_{};
    std::vector<GlobalIndex> boundary_faces_{};
};

// DOF map with `components` components per vertex: component c of vertex v is
// global DOF offset + c * n_nodes + v, element DOFs ordered component-major.
dofs::DofMap makeVertexDofMap(const IMeshAccess& mesh, GlobalIndex n_nodes, int components)
{
    std::vector<GlobalIndex> nodes;
    mesh.getCellNodes(0, nodes);
    const auto n_vertices = static_cast<int>(nodes.size());
    const auto per_cell = static_cast<LocalIndex>(n_vertices * components);
    dofs::DofMap dof_map(mesh.numCells(), n_nodes * components, per_cell);
    std::vector<GlobalIndex> dofs(static_cast<std::size_t>(per_cell));
    for (GlobalIndex c = 0; c < mesh.numCells(); ++c) {
        mesh.getCellNodes(c, nodes);
        for (int comp = 0; comp < components; ++comp) {
            for (int v = 0; v < n_vertices; ++v) {
                dofs[static_cast<std::size_t>(comp * n_vertices + v)] =
                    static_cast<GlobalIndex>(comp) * n_nodes + nodes[static_cast<std::size_t>(v)];
            }
        }
        dof_map.setCellDofs(c, dofs);
    }
    dof_map.setNumDofs(n_nodes * components);
    dof_map.setNumLocalDofs(n_nodes * components);
    dof_map.finalize();
    return dof_map;
}

dofs::DofMap makeVertexDofMap(const StructuredTetMesh& mesh, int components)
{
    return makeVertexDofMap(mesh, mesh.numNodes(), components);
}

// One partial cut-volume rule per cell, with points and weights that vary
// from cell to cell.
CutIntegrationContext makeCutContext(const StructuredTetMesh& mesh, int marker)
{
    CutIntegrationContext context;
    for (GlobalIndex c = 0; c < mesh.numCells(); ++c) {
        const Real s = Real{0.01} * static_cast<Real>(c % 7);
        const std::array<std::array<Real, 3>, 5> points{{
            {{Real{0.10} + s, Real{0.20}, Real{0.15}}},
            {{Real{0.30}, Real{0.10} + s, Real{0.20}}},
            {{Real{0.15}, Real{0.35}, Real{0.05} + s}},
            {{Real{0.20}, Real{0.20}, Real{0.30}}},
            {{Real{0.05} + s, Real{0.10}, Real{0.10}}},
        }};
        geometry::CutQuadratureRule rule;
        rule.kind = geometry::CutQuadratureKind::Volume;
        rule.side = geometry::CutIntegrationSide::Negative;
        for (std::size_t i = 0; i < points.size(); ++i) {
            geometry::CutQuadraturePoint qp;
            qp.point = points[i];
            qp.parent_coordinate = qp.point;
            qp.normal = {{Real{0.0}, Real{0.6}, Real{0.8}}};
            qp.weight = Real{0.01} + Real{0.002} * static_cast<Real>(i) +
                        Real{0.0001} * static_cast<Real>(c % 11);
            rule.measure += qp.weight;
            rule.points.push_back(qp);
        }
        rule.parent_measure = Real{1.0} / Real{6.0};
        rule.volume_fraction = rule.measure / rule.parent_measure;
        rule.exact_polynomial_order = 2;
        rule.provenance.parent_entity = static_cast<MeshIndex>(c);
        rule.provenance.marker = marker;
        rule.provenance.cut_topology_revision = 71u;
        rule.provenance.predicate_policy_key = 59u;
        rule.provenance.source_value_revision = 61u;

        CutCellAssemblyMetadata metadata;
        metadata.cell = static_cast<MeshIndex>(c);
        metadata.parent_entity = static_cast<MeshIndex>(c);
        metadata.volume_fraction = rule.volume_fraction;
        metadata.side = rule.side;
        metadata.provenance_id = "unit-threaded-assembly";
        metadata.cut_topology_id = "unit-threaded-assembly";
        metadata.revision_key = rule.provenance.cut_topology_revision;
        metadata.cut_topology_revision = rule.provenance.cut_topology_revision;
        metadata.quadrature_policy_key = rule.provenance.predicate_policy_key;
        metadata.source_value_revision = rule.provenance.source_value_revision;
        context.addGeneratedVolumeRule(marker, std::move(metadata), std::move(rule));
    }
    return context;
}

// Uses values, gradients and Hessians of test and trial bases, the solution
// coefficients and entity measures; `weight` makes the four blocks differ.
// With `defer_cell` >= 0 the kernel asks for serial work on that cell when it
// runs on an assembly thread (as a JIT compile would). Without `hessians` it
// requests no basis Hessians; with a `field` it also reads that field's values
// and gradients.
class ProbeKernel final : public AssemblyKernel {
public:
    explicit ProbeKernel(Real weight, GlobalIndex defer_cell = -1, GlobalIndex throw_cell = -1,
                         bool hessians = true, FieldId field = INVALID_FIELD_ID)
        : weight_(weight), defer_cell_(defer_cell), throw_cell_(throw_cell),
          hessians_(hessians), field_(field)
    {
    }

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        if (concurrentComputeActive()) {
            threaded_cells_.fetch_add(1, std::memory_order_relaxed);
        }
        if (defer_cell_ >= 0 && ctx.cellId() == defer_cell_) {
            deferral_checks_.fetch_add(1, std::memory_order_relaxed);
            requireSerial("unit-test deferred cell");
        }
        if (defer_cell_ >= 0 && concurrentComputeActive() && ctx.cellId() > defer_cell_ + 128) {
            threaded_after_deferral_.fetch_add(1, std::memory_order_relaxed);
        }
        if (throw_cell_ >= 0 && ctx.cellId() == throw_cell_) {
            throw std::runtime_error("unit-test kernel error");
        }
        const auto n_test = ctx.numTestDofs();
        const auto n_trial = ctx.numTrialDofs();
        const auto n_qpts = ctx.numQuadraturePoints();
        output.reserve(n_test, n_trial, /*need_matrix=*/true, /*need_vector=*/true);
        const Real h = ctx.cellDiameter();
        const auto coeffs = ctx.solutionCoefficients();
        for (LocalIndex q = 0; q < n_qpts; ++q) {
            const Real w = ctx.integrationWeight(q) * weight_;
            Real u = 0.0;
            for (LocalIndex j = 0; j < n_trial && static_cast<std::size_t>(j) < coeffs.size(); ++j) {
                u += coeffs[static_cast<std::size_t>(j)] * ctx.trialBasisValue(j, q);
            }
            Real f = 0.0;
            if (field_ != INVALID_FIELD_ID) {
                const auto fg = ctx.fieldGradient(field_, q);
                f = ctx.fieldValue(field_, q) + Real{0.1} * fg[0] - Real{0.2} * fg[1];
            }
            for (LocalIndex i = 0; i < n_test; ++i) {
                const Real phi = ctx.basisValue(i, q);
                const auto g = ctx.physicalGradient(i, q);
                const Real h00 = hessians_ ? ctx.physicalHessian(i, q)[0][0] : Real{0.0};
                output.local_vector[static_cast<std::size_t>(i)] +=
                    w * (phi * (Real{1.0} + u * u + h00 + f) +
                         Real{0.2} * (g[0] - g[1] + g[2]) + Real{0.01} * h * phi);
                for (LocalIndex j = 0; j < n_trial; ++j) {
                    const Real psi = ctx.trialBasisValue(j, q);
                    const auto tg = ctx.trialPhysicalGradient(j, q);
                    Real gg = 0.0;
                    for (std::size_t r = 0; r < 3u; ++r) {
                        gg += g[r] * tg[r];
                    }
                    output.local_matrix[static_cast<std::size_t>(i * n_trial + j)] +=
                        w * (phi * psi * (Real{1.0} + u) + Real{0.3} * gg);
                }
            }
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override
    {
        const auto data = RequiredData::BasisValues | RequiredData::PhysicalGradients |
                          RequiredData::IntegrationWeights | RequiredData::EntityMeasures |
                          RequiredData::SolutionCoefficients;
        return hessians_ ? data | RequiredData::BasisHessians : data;
    }

    [[nodiscard]] std::vector<FieldRequirement> fieldRequirements() const override
    {
        if (field_ == INVALID_FIELD_ID) {
            return {};
        }
        return {FieldRequirement{.field = field_,
                                 .required = RequiredData::SolutionValues |
                                             RequiredData::SolutionGradients}};
    }

    [[nodiscard]] int deferralChecks() const { return deferral_checks_.load(); }
    /// Cells well after defer_cell computed on an assembly thread.
    [[nodiscard]] int threadedAfterDeferral() const { return threaded_after_deferral_.load(); }
    /// Cells computed on an assembly thread.
    [[nodiscard]] int threadedCells() const { return threaded_cells_.load(); }

private:
    Real weight_;
    GlobalIndex defer_cell_;
    GlobalIndex throw_cell_;
    bool hessians_;
    FieldId field_;
    std::atomic<int> deferral_checks_{0};
    std::atomic<int> threaded_after_deferral_{0};
    std::atomic<int> threaded_cells_{0};
};

// Interior-face kernel coupling both sides (all four blocks and both vectors).
class FaceProbeKernel final : public AssemblyKernel {
public:
    [[nodiscard]] RequiredData getRequiredData() const override
    {
        return RequiredData::BasisValues | RequiredData::IntegrationWeights |
               RequiredData::Normals | RequiredData::PhysicalPoints |
               RequiredData::SolutionCoefficients;
    }
    void computeCell(const AssemblyContext&, KernelOutput&) override {}
    [[nodiscard]] bool hasInteriorFace() const noexcept override { return true; }

    void computeInteriorFace(const AssemblyContext& m,
                             const AssemblyContext& p,
                             KernelOutput& out_m,
                             KernelOutput& out_p,
                             KernelOutput& mp,
                             KernelOutput& pm) override
    {
        const auto nm = m.numTestDofs();
        const auto np = p.numTestDofs();
        out_m.reserve(nm, nm, true, true);
        out_p.reserve(np, np, true, true);
        mp.reserve(nm, np, true, false);
        pm.reserve(np, nm, true, false);
        const auto cm = m.solutionCoefficients();
        const auto cp = p.solutionCoefficients();
        for (LocalIndex q = 0; q < m.numQuadraturePoints(); ++q) {
            const Real w = m.integrationWeight(q);
            const auto n = m.normal(q);
            const auto x = m.physicalPoint(q);
            Real um = 0.0;
            Real up = 0.0;
            for (LocalIndex j = 0; j < nm && static_cast<std::size_t>(j) < cm.size(); ++j) {
                um += cm[static_cast<std::size_t>(j)] * m.basisValue(j, q);
            }
            for (LocalIndex j = 0; j < np && static_cast<std::size_t>(j) < cp.size(); ++j) {
                up += cp[static_cast<std::size_t>(j)] * p.basisValue(j, q);
            }
            const Real jump = um - up;
            const Real scale = w * (Real{1.0} + Real{0.1} * (n[0] + Real{2.0} * n[1]) + x[2]);
            for (LocalIndex i = 0; i < nm; ++i) {
                const Real phi = m.basisValue(i, q);
                out_m.local_vector[static_cast<std::size_t>(i)] += scale * jump * phi;
                for (LocalIndex j = 0; j < nm; ++j) {
                    out_m.local_matrix[static_cast<std::size_t>(i * nm + j)] +=
                        scale * phi * m.basisValue(j, q);
                }
                for (LocalIndex j = 0; j < np; ++j) {
                    mp.local_matrix[static_cast<std::size_t>(i * np + j)] -=
                        scale * phi * p.basisValue(j, q);
                }
            }
            for (LocalIndex i = 0; i < np; ++i) {
                const Real phi = p.basisValue(i, q);
                out_p.local_vector[static_cast<std::size_t>(i)] -= scale * jump * phi;
                for (LocalIndex j = 0; j < np; ++j) {
                    out_p.local_matrix[static_cast<std::size_t>(i * np + j)] +=
                        scale * phi * p.basisValue(j, q);
                }
                for (LocalIndex j = 0; j < nm; ++j) {
                    pm.local_matrix[static_cast<std::size_t>(i * nm + j)] -=
                        scale * phi * m.basisValue(j, q);
                }
            }
        }
    }
};

std::vector<Real> makeSolution(GlobalIndex n)
{
    std::vector<Real> u(static_cast<std::size_t>(n));
    for (GlobalIndex i = 0; i < n; ++i) {
        u[static_cast<std::size_t>(i)] = Real{0.3} * std::sin(Real{0.37} * static_cast<Real>(i)) + Real{0.1};
    }
    return u;
}

AssemblyOptions threadOptions(int threads)
{
    AssemblyOptions options;
    options.num_threads = threads;
    return options;
}

void expectBitwiseEqual(const DenseSystemView& actual,
                        const DenseSystemView& expected,
                        const std::string& label)
{
    const auto am = actual.matrixData();
    const auto em = expected.matrixData();
    const auto av = actual.vectorData();
    const auto ev = expected.vectorData();
    ASSERT_EQ(am.size(), em.size()) << label;
    ASSERT_EQ(av.size(), ev.size()) << label;
    std::size_t matrix_differences = 0;
    std::size_t vector_differences = 0;
    bool any_nonzero = false;
    for (std::size_t i = 0; i < am.size(); ++i) {
        matrix_differences += std::memcmp(&am[i], &em[i], sizeof(Real)) != 0 ? 1u : 0u;
        any_nonzero = any_nonzero || am[i] != Real{0.0};
    }
    for (std::size_t i = 0; i < av.size(); ++i) {
        vector_differences += std::memcmp(&av[i], &ev[i], sizeof(Real)) != 0 ? 1u : 0u;
    }
    EXPECT_EQ(matrix_differences, 0u) << label;
    EXPECT_EQ(vector_differences, 0u) << label;
    EXPECT_TRUE(any_nonzero) << label;
}

struct FusedSetup {
    StructuredTetMesh mesh{5};
    std::shared_ptr<spaces::H1Space> scalar{std::make_shared<spaces::H1Space>(ElementType::Tetra4, 1)};
    spaces::ProductSpace velocity{scalar, 3};
    spaces::H1Space pressure{ElementType::Tetra4, 1};
    dofs::DofMap u_map{makeVertexDofMap(mesh, 3)};
    dofs::DofMap p_map{makeVertexDofMap(mesh, 1)};
    GlobalIndex n_u{u_map.getNumDofs()};
    GlobalIndex n_total{u_map.getNumDofs() + p_map.getNumDofs()};
    std::vector<Real> solution{makeSolution(n_total)};
    static constexpr int marker = 417;
    CutIntegrationContext cut_context{makeCutContext(mesh, marker)};
};

template <class Kernel>
std::vector<FusedCellTerm> makeFusedTerms(FusedSetup& s,
                                          std::array<Kernel*, 4> kernels,
                                          DenseSystemView& system)
{
    const auto term = [&](const spaces::FunctionSpace& test,
                          const spaces::FunctionSpace& trial,
                          Kernel* kernel,
                          const dofs::DofMap& row_map,
                          GlobalIndex row_offset,
                          const dofs::DofMap& col_map,
                          GlobalIndex col_offset) {
        FusedCellTerm t;
        t.test_space = &test;
        t.trial_space = &trial;
        t.kernel = kernel;
        t.row_dof_map = &row_map;
        t.col_dof_map = &col_map;
        t.row_dof_offset = row_offset;
        t.col_dof_offset = col_offset;
        t.matrix_view = &system;
        t.vector_view = &system;
        t.assemble_matrix = true;
        t.assemble_vector = true;
        return t;
    };
    std::vector<FusedCellTerm> terms;
    terms.push_back(term(s.velocity, s.velocity, kernels[0], s.u_map, 0, s.u_map, 0));
    terms.push_back(term(s.velocity, s.pressure, kernels[1], s.u_map, 0, s.p_map, s.n_u));
    terms.push_back(term(s.pressure, s.velocity, kernels[2], s.p_map, s.n_u, s.u_map, 0));
    terms.push_back(term(s.pressure, s.pressure, kernels[3], s.p_map, s.n_u, s.p_map, s.n_u));
    return terms;
}

// Assembles the fused cut-volume system twice (second call: warm caches).
void assembleFused(FusedSetup& s, int threads, std::array<ProbeKernel*, 4> kernels,
                   DenseSystemView& first, DenseSystemView& second,
                   const constraints::AffineConstraints* constraints = nullptr)
{
    StandardAssembler assembler(threadOptions(threads));
    assembler.setDofMap(s.u_map);
    if (constraints != nullptr) {
        assembler.setConstraints(constraints);
    }
    assembler.setCurrentSolution(s.solution);
    auto first_terms = makeFusedTerms(s, kernels, first);
    auto result = assembler.assembleCutVolumesFused(
        s.mesh, s.cut_context, FusedSetup::marker, geometry::CutIntegrationSide::Negative, first_terms);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, s.mesh.numCells());
    auto second_terms = makeFusedTerms(s, kernels, second);
    result = assembler.assembleCutVolumesFused(
        s.mesh, s.cut_context, FusedSetup::marker, geometry::CutIntegrationSide::Negative, second_terms);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.elements_assembled, s.mesh.numCells());
}

// Structured mesh of the unit square (Quad4, dimension 2) or cube (Hex8,
// dimension 3) with n[0] x n[1] (x n[2]) cells, numbered x fastest.
// Interior vertices of the vertex rows j in [warp_rows.first,
// warp_rows.second] (the y index) are moved by a smooth amount that varies
// from vertex to vertex, so the cells next to them are not parallelograms
// (their Jacobian varies over the cell); the other cells stay rectangles.
struct TensorMesh {
    std::shared_ptr<Mesh> mesh;
    std::unique_ptr<MeshAccess> access;
    GlobalIndex n_nodes{0};
};

TensorMesh makeTensorMesh(int dim, std::array<int, 3> n, std::pair<int, int> warp_rows)
{
    const int px = n[0] + 1;
    const int py = n[1] + 1;
    const int pz = dim == 3 ? n[2] + 1 : 1;
    const auto node = [&](int i, int j, int k) {
        return static_cast<index_t>(i + px * (j + py * k));
    };
    std::vector<real_t> coords;
    for (int k = 0; k < pz; ++k) {
        for (int j = 0; j < py; ++j) {
            for (int i = 0; i < px; ++i) {
                std::array<Real, 3> x{Real(i) / n[0], Real(j) / n[1], dim == 3 ? Real(k) / n[2] : Real{0}};
                const bool interior = i > 0 && i < n[0] && j > 0 && j < n[1] &&
                                      (dim == 2 || (k > 0 && k < n[2]));
                if (interior && j >= warp_rows.first && j <= warp_rows.second) {
                    x[0] += Real{0.12} / n[0] * std::sin(Real{1.3} * i + Real{0.7} * j + Real{0.4} * k);
                    x[1] += Real{0.10} / n[1] * std::cos(Real{0.6} * i + Real{1.1} * j + Real{0.9} * k);
                    if (dim == 3) {
                        x[2] += Real{0.08} / n[2] * std::sin(Real{0.8} * i + Real{0.3} * j + Real{1.5} * k);
                    }
                }
                for (int d = 0; d < dim; ++d) {
                    coords.push_back(static_cast<real_t>(x[static_cast<std::size_t>(d)]));
                }
            }
        }
    }
    std::vector<index_t> connectivity;
    std::vector<offset_t> offsets{0};
    const int nz = dim == 3 ? n[2] : 1;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < n[1]; ++j) {
            for (int i = 0; i < n[0]; ++i) {
                for (int layer = 0; layer < (dim == 3 ? 2 : 1); ++layer) {
                    const int kk = k + layer;
                    for (const auto& [di, dj] : {std::pair{0, 0}, {1, 0}, {1, 1}, {0, 1}}) {
                        connectivity.push_back(node(i + di, j + dj, dim == 3 ? kk : 0));
                    }
                }
                offsets.push_back(static_cast<offset_t>(connectivity.size()));
            }
        }
    }
    const CellShape shape = dim == 3 ? CellShape{CellFamily::Hex, 8, 1} : CellShape{CellFamily::Quad, 4, 1};
    auto base = std::make_shared<MeshBase>();
    base->build_from_arrays(dim, coords, offsets, connectivity,
                            std::vector<CellShape>(offsets.size() - 1u, shape));
    base->finalize();
    TensorMesh result;
    result.n_nodes = static_cast<GlobalIndex>(px) * py * pz;
    result.mesh = create_mesh(std::move(base));
    result.access = std::make_unique<MeshAccess>(*result.mesh);
    return result;
}

// Threads of one assembly: OpenMP threads of the calling thread and the
// assembler's assembly threads.
struct ThreadSetting {
    int openmp{1};
    int assembly{1};
};

std::string describe(const ThreadSetting& t)
{
    return "OpenMP threads " + std::to_string(t.openmp) + ", assembly threads " +
           std::to_string(t.assembly);
}

// Sets the OpenMP thread count of the calling thread for a scope; this test
// binary runs with one otherwise.
class ScopedOpenMPThreads {
public:
    explicit ScopedOpenMPThreads(int threads)
    {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#else
        (void)threads;
#endif
    }
    ~ScopedOpenMPThreads()
    {
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
    }
    ScopedOpenMPThreads(const ScopedOpenMPThreads&) = delete;
    ScopedOpenMPThreads& operator=(const ScopedOpenMPThreads&) = delete;
};

// A dense system whose matrix also exposes a layout, so the cell loops take
// their resolved-slot insertion paths (the default slots fall back to the
// plain insertion).
class ResolvedDenseSystemView final : public DenseSystemView {
public:
    using DenseSystemView::DenseSystemView;
    [[nodiscard]] const void* matrixLayoutHandle() const noexcept override { return this; }
};

std::size_t countBitDifferences(std::span<const Real> a, std::span<const Real> b)
{
    std::size_t differences = a.size() == b.size() ? 0u : std::max(a.size(), b.size());
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        differences += std::memcmp(&a[i], &b[i], sizeof(Real)) != 0 ? 1u : 0u;
    }
    return differences;
}

enum class MixedMode { MatrixVector, MatrixOnly, VectorOnly, Constrained };
constexpr std::array<MixedMode, 4> kMixedModes{MixedMode::MatrixVector, MixedMode::MatrixOnly,
                                               MixedMode::VectorOnly, MixedMode::Constrained};
// One thread first: the reference of the others.
constexpr std::array<ThreadSetting, 5> kThreadSettings{{{1, 1}, {2, 1}, {4, 1}, {1, 2}, {1, 4}}};

// A mixed-block cell kernel of a vector field u (dim components) and a
// scalar field p on one scalar basis: probe blocks (u,u) with basis Hessians
// and a prescribed field, (u,p) and (p,u) without Hessians, (p,p) with
// Hessians, and a second (u,u) block that only adds to the vector.
struct MixedProbeProblem {
    static constexpr FieldId kField = 17;

    MixedProbeProblem(std::string label, const IMeshAccess& m, GlobalIndex n_nodes, ElementType type, int dim)
        : name(std::move(label)),
          mesh(m),
          scalar(std::make_shared<spaces::H1Space>(type, 1)),
          velocity(scalar, dim),
          u_map(makeVertexDofMap(m, n_nodes, dim)),
          p_map(makeVertexDofMap(m, n_nodes, 1)),
          n_u(u_map.getNumDofs()),
          n(n_u + p_map.getNumDofs()),
          solution(makeSolution(n)),
          field_values(static_cast<std::size_t>(n_nodes))
    {
        for (std::size_t i = 0; i < field_values.size(); ++i) {
            field_values[i] = Real{0.5} + Real{0.25} * std::cos(Real{0.29} * static_cast<Real>(i));
        }
        field_access = FieldSolutionAccess{
            .field = kField,
            .space = scalar.get(),
            .dof_map = &p_map,
            .coefficient_source = FieldSolutionAccess::CoefficientSource::PrescribedData,
            .prescribed_coefficients = field_values};
        for (GlobalIndex d = 0; d < 5; ++d) {
            constraints.addDirichlet(3 * d, Real{0.2});
            constraints.addDirichlet(n_u + 2 * d + 1, Real{-0.1});
        }
        constraints.close();
    }
    MixedProbeProblem(const MixedProbeProblem&) = delete;
    MixedProbeProblem& operator=(const MixedProbeProblem&) = delete;

    [[nodiscard]] std::array<ResolvedDenseSystemView, 2> makeSystems() const
    {
        return {ResolvedDenseSystemView(n), ResolvedDenseSystemView(n)};
    }

    // Assembles the system twice (into systems[0], then systems[1]) with one
    // assembler and fresh kernels; returns the cells computed on threads.
    int assemble(const ThreadSetting& t, MixedMode mode, std::array<ResolvedDenseSystemView, 2>& systems) const
    {
        const std::array<std::shared_ptr<ProbeKernel>, 5> kernels{
            std::make_shared<ProbeKernel>(Real{1.0}, -1, -1, true, kField),
            std::make_shared<ProbeKernel>(Real{-0.3}, -1, -1, false),
            std::make_shared<ProbeKernel>(Real{0.4}, -1, -1, false),
            std::make_shared<ProbeKernel>(Real{0.6}, -1, -1, true),
            std::make_shared<ProbeKernel>(Real{0.2}, -1, -1, false)};
        const auto block = [&](const std::shared_ptr<ProbeKernel>& kernel, bool test_u, bool trial_u,
                               bool want_matrix) {
            forms::MixedBlockKernelSet::BlockSpec b;
            b.test_field = test_u ? 0 : 1;
            b.trial_field = trial_u ? 0 : 1;
            b.want_matrix = want_matrix;
            b.want_vector = true;
            b.fallback_kernel = kernel;
            b.test_space = test_u ? static_cast<const spaces::FunctionSpace*>(&velocity) : scalar.get();
            b.trial_space = trial_u ? static_cast<const spaces::FunctionSpace*>(&velocity) : scalar.get();
            b.row_dof_map = test_u ? &u_map : &p_map;
            b.col_dof_map = trial_u ? &u_map : &p_map;
            b.row_dof_offset = test_u ? GlobalIndex{0} : n_u;
            b.col_dof_offset = trial_u ? GlobalIndex{0} : n_u;
            return b;
        };
        std::vector<forms::MixedBlockKernelSet::BlockSpec> blocks;
        blocks.push_back(block(kernels[0], true, true, true));
        blocks.push_back(block(kernels[1], true, false, true));
        blocks.push_back(block(kernels[2], false, true, true));
        blocks.push_back(block(kernels[3], false, false, true));
        blocks.push_back(block(kernels[4], true, true, false));
        forms::MixedBlockKernelSet kernel(std::move(blocks), nullptr, forms::JITOptions{});
        kernel.setResolved();
        const ScopedOpenMPThreads openmp(t.openmp);
        StandardAssembler assembler(threadOptions(t.assembly));
        assembler.setDofMap(u_map);
        if (mode == MixedMode::Constrained) {
            assembler.setConstraints(&constraints);
        }
        assembler.setCurrentSolution(solution);
        assembler.setFieldSolutionAccess(std::span(&field_access, 1));
        const bool matrix = mode != MixedMode::VectorOnly;
        const bool vector = mode != MixedMode::MatrixOnly;
        for (auto& system : systems) {
            const FusedCellTerm term{.test_space = &velocity,
                                     .trial_space = &velocity,
                                     .kernel = &kernel,
                                     .row_dof_map = &u_map,
                                     .col_dof_map = &u_map,
                                     .matrix_view = matrix ? &system : nullptr,
                                     .vector_view = vector ? &system : nullptr,
                                     .assemble_matrix = matrix,
                                     .assemble_vector = vector};
            const auto result = assembler.assembleCellsFused(mesh, std::span(&term, 1));
            EXPECT_TRUE(result.success);
        }
        int threaded = 0;
        for (const auto& k : kernels) {
            threaded += k->threadedCells();
        }
        return threaded;
    }

    std::string name;
    const IMeshAccess& mesh;
    std::shared_ptr<spaces::H1Space> scalar;
    spaces::ProductSpace velocity;
    dofs::DofMap u_map;
    dofs::DofMap p_map;
    GlobalIndex n_u;
    GlobalIndex n;
    std::vector<Real> solution;
    std::vector<Real> field_values;
    FieldSolutionAccess field_access{};
    constraints::AffineConstraints constraints{};
};

// A compressed-row system whose pattern couples every pair of DOFs of a cell
// (all fields), with resolved-slot insertion of the matrix: the insertion
// cost of a sparse backend, for the timing probe below.
class CsrSystemView final : public GlobalSystemView {
public:
    CsrSystemView(GlobalIndex n, const IMeshAccess& mesh, const std::vector<const dofs::DofMap*>& maps,
                  const std::vector<GlobalIndex>& offsets)
        : n_(n), row_ptr_(static_cast<std::size_t>(n) + 1u, 0), vector_(static_cast<std::size_t>(n), 0.0)
    {
        std::vector<std::vector<GlobalIndex>> rows(static_cast<std::size_t>(n));
        std::vector<GlobalIndex> cell;
        for (GlobalIndex c = 0; c < mesh.numCells(); ++c) {
            cell.clear();
            for (std::size_t f = 0; f < maps.size(); ++f) {
                for (const auto d : maps[f]->getCellDofs(c)) {
                    cell.push_back(d + offsets[f]);
                }
            }
            for (const auto r : cell) {
                auto& row = rows[static_cast<std::size_t>(r)];
                row.insert(row.end(), cell.begin(), cell.end());
            }
        }
        for (std::size_t r = 0; r < rows.size(); ++r) {
            auto& row = rows[r];
            std::sort(row.begin(), row.end());
            row.erase(std::unique(row.begin(), row.end()), row.end());
            row_ptr_[r + 1u] = row_ptr_[r] + static_cast<GlobalIndex>(row.size());
            cols_.insert(cols_.end(), row.begin(), row.end());
        }
        values_.assign(cols_.size(), 0.0);
    }

    [[nodiscard]] InsertionCapabilities insertionCapabilities() const noexcept override
    {
        return InsertionCapabilities{.resolved_matrix_entries = true,
                                     .resolved_vector_entries = true,
                                     .contiguous_combined_matrix_insert = true,
                                     .exact_rank_one_updates = false};
    }
    [[nodiscard]] const void* matrixLayoutHandle() const noexcept override { return this; }

    void resolveMatrixEntries(std::span<const GlobalIndex> row_dofs,
                              std::span<const GlobalIndex> col_dofs,
                              std::span<GlobalIndex> resolved) const override
    {
        std::size_t k = 0;
        for (const auto r : row_dofs) {
            for (const auto c : col_dofs) {
                resolved[k++] = slot(r, c);
            }
        }
    }
    void addMatrixEntriesResolved(std::span<const GlobalIndex>, std::span<const GlobalIndex>,
                                  std::span<const GlobalIndex> resolved, std::span<const Real> local_matrix,
                                  AddMode = AddMode::Add) override
    {
        for (std::size_t k = 0; k < resolved.size(); ++k) {
            values_[static_cast<std::size_t>(resolved[k])] += local_matrix[k];
        }
    }
    void addMatrixEntries(std::span<const GlobalIndex> dofs, std::span<const Real> local_matrix,
                          AddMode mode = AddMode::Add) override
    {
        addMatrixEntries(dofs, dofs, local_matrix, mode);
    }
    void addMatrixEntries(std::span<const GlobalIndex> row_dofs, std::span<const GlobalIndex> col_dofs,
                          std::span<const Real> local_matrix, AddMode = AddMode::Add) override
    {
        std::size_t k = 0;
        for (const auto r : row_dofs) {
            for (const auto c : col_dofs) {
                const Real v = local_matrix[k++];
                if (r >= 0 && c >= 0) {
                    values_[static_cast<std::size_t>(slot(r, c))] += v;
                }
            }
        }
    }
    void addMatrixEntry(GlobalIndex row, GlobalIndex col, Real value, AddMode = AddMode::Add) override
    {
        values_[static_cast<std::size_t>(slot(row, col))] += value;
    }
    void setDiagonal(std::span<const GlobalIndex> dofs, std::span<const Real> values) override
    {
        for (std::size_t i = 0; i < dofs.size(); ++i) setDiagonal(dofs[i], values[i]);
    }
    void setDiagonal(GlobalIndex dof, Real value) override
    {
        values_[static_cast<std::size_t>(slot(dof, dof))] = value;
    }
    void zeroRows(std::span<const GlobalIndex> rows, bool set_diagonal = true) override
    {
        for (const auto r : rows) {
            for (auto k = row_ptr_[static_cast<std::size_t>(r)]; k < row_ptr_[static_cast<std::size_t>(r) + 1u]; ++k) {
                values_[static_cast<std::size_t>(k)] = 0.0;
            }
            if (set_diagonal) setDiagonal(r, 1.0);
        }
    }
    void addVectorEntries(std::span<const GlobalIndex> dofs, std::span<const Real> local_vector,
                          AddMode = AddMode::Add) override
    {
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            if (dofs[i] >= 0) vector_[static_cast<std::size_t>(dofs[i])] += local_vector[i];
        }
    }
    void addVectorEntry(GlobalIndex dof, Real value, AddMode = AddMode::Add) override
    {
        vector_[static_cast<std::size_t>(dof)] += value;
    }
    void setVectorEntries(std::span<const GlobalIndex> dofs, std::span<const Real> values) override
    {
        for (std::size_t i = 0; i < dofs.size(); ++i) vector_[static_cast<std::size_t>(dofs[i])] = values[i];
    }
    void zeroVectorEntries(std::span<const GlobalIndex> dofs) override
    {
        for (const auto d : dofs) vector_[static_cast<std::size_t>(d)] = 0.0;
    }
    [[nodiscard]] Real getVectorEntry(GlobalIndex dof) const override
    {
        return vector_[static_cast<std::size_t>(dof)];
    }
    void beginAssemblyPhase() override { phase_ = AssemblyPhase::Building; }
    void endAssemblyPhase() override { phase_ = AssemblyPhase::Flushing; }
    void finalizeAssembly() override { phase_ = AssemblyPhase::Finalized; }
    [[nodiscard]] AssemblyPhase getPhase() const noexcept override { return phase_; }
    [[nodiscard]] bool hasMatrix() const noexcept override { return true; }
    [[nodiscard]] bool hasVector() const noexcept override { return true; }
    [[nodiscard]] GlobalIndex numRows() const noexcept override { return n_; }
    [[nodiscard]] GlobalIndex numCols() const noexcept override { return n_; }
    [[nodiscard]] std::string backendName() const override { return "CsrSystem"; }
    void zero() override
    {
        std::fill(values_.begin(), values_.end(), 0.0);
        std::fill(vector_.begin(), vector_.end(), 0.0);
    }
    [[nodiscard]] Real getMatrixEntry(GlobalIndex row, GlobalIndex col) const override
    {
        return values_[static_cast<std::size_t>(slot(row, col))];
    }
    [[nodiscard]] std::span<const Real> matrixData() const noexcept { return values_; }
    [[nodiscard]] std::span<const Real> vectorData() const noexcept { return vector_; }

private:
    [[nodiscard]] GlobalIndex slot(GlobalIndex row, GlobalIndex col) const
    {
        const auto first = cols_.begin() + row_ptr_[static_cast<std::size_t>(row)];
        const auto last = cols_.begin() + row_ptr_[static_cast<std::size_t>(row) + 1u];
        const auto it = std::lower_bound(first, last, col);
        if (it == last || *it != col) {
            throw std::out_of_range("CsrSystemView: entry outside the pattern");
        }
        return static_cast<GlobalIndex>(it - cols_.begin());
    }

    GlobalIndex n_;
    std::vector<GlobalIndex> row_ptr_;
    std::vector<GlobalIndex> cols_{};
    std::vector<Real> values_{};
    std::vector<Real> vector_;
    AssemblyPhase phase_{AssemblyPhase::NotStarted};
};

// FNV-1a digest of the bytes of a matrix and a vector.
std::uint64_t systemDigest(std::span<const Real> matrix, std::span<const Real> vector)
{
    std::uint64_t h = 1469598103934665603ull;
    for (const auto values : {matrix, vector}) {
        for (const Real v : values) {
            unsigned char bytes[sizeof(Real)];
            std::memcpy(bytes, &v, sizeof(Real));
            for (const unsigned char c : bytes) {
                h = (h ^ c) * 1099511628211ull;
            }
        }
    }
    return h;
}

} // namespace

TEST(AssemblyThreadPool, RunsEveryParticipantOnceAndRethrows)
{
    auto& pool = AssemblyThreadPool::global();
    for (int n : {1, 2, 3, 5, 8}) {
        std::vector<int> hits(static_cast<std::size_t>(n), 0);
        pool.run(n, [&](int p) { hits[static_cast<std::size_t>(p)] += 1; });
        for (int p = 0; p < n; ++p) {
            EXPECT_EQ(hits[static_cast<std::size_t>(p)], 1) << "n=" << n << " p=" << p;
        }
    }
    EXPECT_THROW(pool.run(4, [&](int p) {
                     if (p == 2) {
                         throw std::runtime_error("participant 2");
                     }
                 }),
                 std::runtime_error);
    // A nested run executes its participants serially on the calling thread.
    std::atomic<int> nested{0};
    pool.run(3, [&](int) {
        EXPECT_TRUE(AssemblyThreadPool::insideParallelRegion());
        pool.run(2, [&](int) { nested.fetch_add(1); });
    });
    EXPECT_EQ(nested.load(), 6);
    EXPECT_FALSE(AssemblyThreadPool::insideParallelRegion());
}

TEST(AssemblyThreadPool, SharesItsWorkersWithTheGeometryLoops)
{
    // The assembly pool and deterministicParallelFor use one team: workers
    // started by one are reused by the other, and a geometry loop inside an
    // assembly participant (or the reverse) runs serially.
    auto& pool = AssemblyThreadPool::global();
    ASSERT_TRUE(pool.reserveWorkers(3));
    EXPECT_GE(parallelTeamWorkerCount(), 3);
    EXPECT_EQ(pool.workerCount(), parallelTeamWorkerCount());
    const int before = parallelTeamWorkerCount();
    std::vector<int> owner(256, -1);
    deterministicParallelFor(
        owner.size(), 4,
        [&](std::size_t item, int participant) {
            EXPECT_TRUE(AssemblyThreadPool::insideParallelRegion());
            owner[item] = participant;
        },
        16u, 64u);
    EXPECT_EQ(parallelTeamWorkerCount(), before);
    for (std::size_t item = 0; item < owner.size(); ++item) {
        EXPECT_EQ(owner[item], static_cast<int>((item / 16u) % 4u)) << item;
    }
    std::atomic<int> nested_parallel{0};
    pool.run(3, [&](int) {
        deterministicParallelFor(
            128u, 4,
            [&](std::size_t, int participant) {
                if (participant != 0) {
                    nested_parallel.fetch_add(1);
                }
            },
            16u, 64u);
    });
    EXPECT_EQ(nested_parallel.load(), 0);
}

TEST(ConcurrentCompute, RequireSerialThrowsOnlyInsideScope)
{
    EXPECT_FALSE(concurrentComputeActive());
    EXPECT_NO_THROW(requireSerial("outside"));
    {
        ConcurrentComputeScope scope;
        EXPECT_TRUE(concurrentComputeActive());
        EXPECT_THROW(requireSerial("inside"), DeferredSerialWork);
    }
    EXPECT_FALSE(concurrentComputeActive());
}

TEST(ThreadedAssembly, FusedCutVolumesBitwiseEqualForAnyThreadCount)
{
    FusedSetup s;
    ProbeKernel uu(Real{1.0}), up(Real{0.7}), pu(Real{-0.4}), pp(Real{1.3});
    const std::array<ProbeKernel*, 4> kernels{&uu, &up, &pu, &pp};
    DenseSystemView ref_first(s.n_total), ref_second(s.n_total);
    assembleFused(s, 1, kernels, ref_first, ref_second);
    expectBitwiseEqual(ref_second, ref_first, "serial warm vs cold");
    for (int threads : {2, 3, 4, 8}) {
        DenseSystemView first(s.n_total), second(s.n_total);
        assembleFused(s, threads, kernels, first, second);
        expectBitwiseEqual(first, ref_first, "threads=" + std::to_string(threads) + " cold");
        expectBitwiseEqual(second, ref_first, "threads=" + std::to_string(threads) + " warm");
    }
}

TEST(ThreadedAssembly, ReversedItemOrderWouldChangeBits)
{
    // Guards the sensitivity of the bitwise tests: the mesh shares vertices
    // between many cells, so summing the same contributions in another order
    // changes some entries.
    FusedSetup s;
    ProbeKernel kernel(Real{1.0});
    StandardAssembler assembler;
    assembler.setDofMap(s.p_map);
    assembler.setCurrentSolution(s.solution);
    DenseSystemView forward(s.p_map.getNumDofs());
    auto result = assembler.assembleCutVolumes(
        s.mesh, s.cut_context, FusedSetup::marker, geometry::CutIntegrationSide::Negative,
        s.pressure, s.pressure, kernel, &forward, &forward, true, true);
    ASSERT_TRUE(result.success);

    // Same per-cell contributions inserted in reverse cell order.
    DenseSystemView reverse(s.p_map.getNumDofs());
    for (GlobalIndex c = s.mesh.numCells() - 1; c >= 0; --c) {
        DenseSystemView single(s.p_map.getNumDofs());
        CutIntegrationContext one;
        const auto& rule = s.cut_context.volumeRules()[static_cast<std::size_t>(c)];
        const auto& meta = s.cut_context.metadata()[static_cast<std::size_t>(c)];
        auto rule_copy = rule;
        auto meta_copy = meta;
        one.addGeneratedVolumeRule(FusedSetup::marker, std::move(meta_copy), std::move(rule_copy));
        StandardAssembler a;
        a.setDofMap(s.p_map);
        a.setCurrentSolution(s.solution);
        (void)a.assembleCutVolumes(s.mesh, one, FusedSetup::marker,
                                   geometry::CutIntegrationSide::Negative, s.pressure,
                                   s.pressure, kernel, &single, &single, true, true);
        const auto sm = single.matrixData();
        const auto sv = single.vectorData();
        const auto dofs = s.p_map.getCellDofs(c);
        for (const auto r : dofs) {
            reverse.addVectorEntry(r, sv[static_cast<std::size_t>(r)]);
            for (const auto col : dofs) {
                reverse.addMatrixEntry(
                    r, col,
                    sm[static_cast<std::size_t>(r) * static_cast<std::size_t>(s.p_map.getNumDofs()) +
                       static_cast<std::size_t>(col)]);
            }
        }
    }
    std::size_t differences = 0;
    const auto fm = forward.matrixData();
    const auto rm = reverse.matrixData();
    for (std::size_t i = 0; i < fm.size(); ++i) {
        differences += std::memcmp(&fm[i], &rm[i], sizeof(Real)) != 0 ? 1u : 0u;
    }
    EXPECT_GT(differences, 0u);
}

TEST(ThreadedAssembly, DeferredLazyWorkContinuesSeriallyWithSameBits)
{
    FusedSetup s;
    ProbeKernel uu(Real{1.0}), up(Real{0.7}), pp(Real{1.3});
    // Defer on a cell in a late block, so earlier blocks are inserted by the
    // threaded path and the rest by the serial continuation.
    const GlobalIndex defer_cell = s.mesh.numCells() - 40;
    ProbeKernel pu_deferring(Real{-0.4}, defer_cell);
    ProbeKernel pu(Real{-0.4});
    DenseSystemView ref_first(s.n_total), ref_second(s.n_total);
    assembleFused(s, 1, {&uu, &up, &pu, &pp}, ref_first, ref_second);
    EXPECT_EQ(pu_deferring.deferralChecks(), 0);
    DenseSystemView first(s.n_total), second(s.n_total);
    assembleFused(s, 4, {&uu, &up, &pu_deferring, &pp}, first, second);
    EXPECT_GT(pu_deferring.deferralChecks(), 0);
    expectBitwiseEqual(first, ref_first, "deferred cold");
    expectBitwiseEqual(second, ref_first, "deferred warm");
}

TEST(ThreadedAssembly, ThreadsResumeAfterADeferredBlock)
{
    // Lazy work on an early cell: its block runs serially, then the threads
    // resume, so cells well after it are computed on threads again.
    FusedSetup s;
    ProbeKernel uu(Real{1.0}), up(Real{0.7}), pp(Real{1.3});
    const GlobalIndex defer_cell = 40;
    ProbeKernel pu_deferring(Real{-0.4}, defer_cell);
    ProbeKernel pu(Real{-0.4});
    DenseSystemView ref_first(s.n_total), ref_second(s.n_total);
    assembleFused(s, 1, {&uu, &up, &pu, &pp}, ref_first, ref_second);
    DenseSystemView first(s.n_total), second(s.n_total);
    assembleFused(s, 4, {&uu, &up, &pu_deferring, &pp}, first, second);
    EXPECT_GT(pu_deferring.deferralChecks(), 0);
    EXPECT_GT(pu_deferring.threadedAfterDeferral(), 0);
    expectBitwiseEqual(first, ref_first, "resumed cold");
    expectBitwiseEqual(second, ref_first, "resumed warm");
}

TEST(ThreadedAssembly, KernelErrorIsRaisedByTheSerialContinuation)
{
    // An error on a thread stops the threaded part; the serial loop then
    // meets the same error at the same cell and raises it.
    FusedSetup s;
    ProbeKernel uu(Real{1.0}), up(Real{0.7}), pp(Real{1.3});
    ProbeKernel pu_throwing(Real{-0.4}, /*defer_cell=*/-1, /*throw_cell=*/s.mesh.numCells() / 2);
    for (int threads : {1, 4}) {
        StandardAssembler assembler(threadOptions(threads));
        assembler.setDofMap(s.u_map);
        assembler.setCurrentSolution(s.solution);
        DenseSystemView system(s.n_total);
        auto terms = makeFusedTerms<ProbeKernel>(s, {&uu, &up, &pu_throwing, &pp}, system);
        EXPECT_THROW((void)assembler.assembleCutVolumesFused(
                         s.mesh, s.cut_context, FusedSetup::marker,
                         geometry::CutIntegrationSide::Negative, terms),
                     std::runtime_error)
            << "threads=" << threads;
    }
}

TEST(ThreadedAssembly, RepeatedAssembliesStayBitwiseEqual)
{
    // Many calls on one assembler: worker caches warm up and the insertion
    // ring wraps around many times.
    FusedSetup s;
    ProbeKernel uu(Real{1.0}), up(Real{0.7}), pu(Real{-0.4}), pp(Real{1.3});
    const std::array<ProbeKernel*, 4> kernels{&uu, &up, &pu, &pp};
    DenseSystemView reference(s.n_total), unused(s.n_total);
    assembleFused(s, 1, kernels, reference, unused);
    StandardAssembler assembler(threadOptions(3));
    assembler.setDofMap(s.u_map);
    assembler.setCurrentSolution(s.solution);
    for (int repeat = 0; repeat < 6; ++repeat) {
        DenseSystemView system(s.n_total);
        auto terms = makeFusedTerms(s, kernels, system);
        auto result = assembler.assembleCutVolumesFused(
            s.mesh, s.cut_context, FusedSetup::marker, geometry::CutIntegrationSide::Negative, terms);
        ASSERT_TRUE(result.success);
        expectBitwiseEqual(system, reference, "repeat " + std::to_string(repeat));
    }
}

TEST(ThreadedAssembly, ConstrainedInsertionBitwiseEqual)
{
    FusedSetup s;
    // Dirichlet values on the first vertices of every field and an affine
    // tie of one pressure DOF to two others: constrained cells go through
    // insertLocalConstrained during replay.
    constraints::AffineConstraints constraints;
    for (GlobalIndex d = 0; d < 6; ++d) {
        constraints.addDirichlet(d, Real{0.1} * static_cast<Real>(d + 1));
    }
    const GlobalIndex tied = s.n_u + 20;
    constraints.addLine(tied);
    constraints.addEntry(tied, s.n_u + 21, Real{0.5});
    constraints.addEntry(tied, s.n_u + 22, Real{0.5});
    constraints.close();

    ProbeKernel uu(Real{1.0}), up(Real{0.7}), pu(Real{-0.4}), pp(Real{1.3});
    const std::array<ProbeKernel*, 4> kernels{&uu, &up, &pu, &pp};
    DenseSystemView ref_first(s.n_total), ref_second(s.n_total);
    assembleFused(s, 1, kernels, ref_first, ref_second, &constraints);
    for (int threads : {2, 4}) {
        DenseSystemView first(s.n_total), second(s.n_total);
        assembleFused(s, threads, kernels, first, second, &constraints);
        expectBitwiseEqual(first, ref_first, "constrained threads=" + std::to_string(threads));
        expectBitwiseEqual(second, ref_first, "constrained warm threads=" + std::to_string(threads));
    }
}

TEST(ThreadedAssembly, InteriorFacesBitwiseEqualForAnyThreadCount)
{
    StructuredTetMesh mesh(5);
    spaces::H1Space space(ElementType::Tetra4, 1);
    auto dof_map = makeVertexDofMap(mesh, 1);
    const auto n = dof_map.getNumDofs();
    const auto solution = makeSolution(n);
    FaceProbeKernel kernel;
    const auto assemble = [&](int threads, DenseSystemView& system) {
        StandardAssembler assembler(threadOptions(threads));
        assembler.setDofMap(dof_map);
        assembler.setCurrentSolution(solution);
        auto result = assembler.assembleInteriorFaces(mesh, space, space, kernel, system, &system);
        ASSERT_TRUE(result.success);
        EXPECT_EQ(result.interior_faces_assembled, mesh.numInteriorFaces());
    };
    DenseSystemView reference(n);
    assemble(1, reference);
    for (int threads : {2, 3, 4, 8}) {
        DenseSystemView system(n);
        assemble(threads, system);
        expectBitwiseEqual(system, reference, "interior faces threads=" + std::to_string(threads));
    }
}

TEST(ThreadedAssembly, MonolithicCellLoopsBitwiseEqualForAnyThreadCount)
{
    // Two scalar P1 fields coupled by a monolithic cell kernel of three
    // blocks: the batched path (matrix and vector) and the residual-only path
    // of assembleCellsFused. Constraints keep the per-block insertion, which
    // is the path the threads take.
    StructuredTetMesh mesh(5);
    spaces::H1Space space(ElementType::Tetra4, 1);
    auto field_map = makeVertexDofMap(mesh, 1);
    const auto n = field_map.getNumDofs();
    const auto solution = makeSolution(2 * n);
    constraints::AffineConstraints constraints;
    for (GlobalIndex d = 0; d < 6; ++d) {
        constraints.addDirichlet(d, Real{0.2});
        constraints.addDirichlet(n + d, Real{-0.1});
    }
    constraints.close();

    auto k00 = std::make_shared<ProbeKernel>(Real{1.0});
    auto k11 = std::make_shared<ProbeKernel>(Real{0.6});
    auto k01 = std::make_shared<ProbeKernel>(Real{-0.3});
    const auto block = [&](std::shared_ptr<AssemblyKernel> kernel, int test_field, int trial_field) {
        return forms::MonolithicCellKernel::BlockSpec{
            .test_field = static_cast<FieldId>(test_field),
            .trial_field = static_cast<FieldId>(trial_field),
            .want_matrix = true,
            .want_vector = true,
            .fallback_kernel = std::move(kernel),
            .test_space = &space,
            .trial_space = &space,
            .row_dof_map = &field_map,
            .col_dof_map = &field_map,
            .row_dof_offset = test_field == 0 ? GlobalIndex{0} : n,
            .col_dof_offset = trial_field == 0 ? GlobalIndex{0} : n,
        };
    };
    const auto assemble = [&](int threads, bool want_matrix, DenseSystemView& system) {
        std::vector<forms::MonolithicCellKernel::BlockSpec> blocks;
        blocks.push_back(block(k00, 0, 0));
        blocks.push_back(block(k11, 1, 1));
        blocks.push_back(block(k01, 0, 1));
        forms::MonolithicCellKernel kernel(
            std::move(blocks), std::shared_ptr<forms::jit::JITCompiler>{}, forms::JITOptions{});
        kernel.setResolved();
        StandardAssembler assembler(threadOptions(threads));
        assembler.setDofMap(field_map);
        assembler.setConstraints(&constraints);
        assembler.setCurrentSolution(solution);
        // The first call warms the worker caches; the second one is compared.
        DenseSystemView warm_up(system.numRows());
        for (auto* target : {&warm_up, &system}) {
            const FusedCellTerm term{
                .test_space = &space,
                .trial_space = &space,
                .kernel = &kernel,
                .row_dof_map = &field_map,
                .col_dof_map = &field_map,
                .row_dof_offset = 0,
                .col_dof_offset = 0,
                .matrix_view = want_matrix ? target : nullptr,
                .vector_view = target,
                .assemble_matrix = want_matrix,
                .assemble_vector = true,
            };
            auto result = assembler.assembleCellsFused(mesh, std::span<const FusedCellTerm>(&term, 1));
            ASSERT_TRUE(result.success);
        }
    };
    for (bool want_matrix : {true, false}) {
        DenseSystemView reference(2 * n);
        assemble(1, want_matrix, reference);
        for (int threads : {2, 3, 8}) {
            DenseSystemView system(2 * n);
            assemble(threads, want_matrix, system);
            const auto label = std::string(want_matrix ? "matrix+vector" : "vector only") +
                               " threads=" + std::to_string(threads);
            if (want_matrix) {
                expectBitwiseEqual(system, reference, label);
            } else {
                const auto v = system.vectorData();
                const auto rv = reference.vectorData();
                std::size_t differences = 0;
                for (std::size_t i = 0; i < v.size(); ++i) {
                    differences += std::memcmp(&v[i], &rv[i], sizeof(Real)) != 0 ? 1u : 0u;
                }
                EXPECT_EQ(differences, 0u) << label;
            }
        }
    }
}

TEST(ThreadedAssembly, MixedBlockCellLoopBitwiseEqualForAnyThreadCount)
{
    // A mixed-block cell kernel (vector field u, scalar field p, one scalar
    // basis) on meshes whose vertices are shared by many cells: perturbed
    // tetrahedra (affine), Quad4 cells with a band of non-parallelograms
    // between rectangles (affine and non-affine batches), and Hex8 cells that
    // are all non-affine. The blocks differ in their basis-Hessian requests
    // and one reads a prescribed field, so a batch that prepares its basis
    // per cell changes how the later batches evaluate that field. Each
    // system is assembled with one thread and with 2 and 4 OpenMP threads or
    // assembly threads, two calls each (the first meets the cold caches), and
    // compared bit for bit: matrix and vector (combined insertion), matrix
    // only (per-block insertion with resolved slots), vector only, and with
    // constraints (constrained insertion).
    StructuredTetMesh tets(5);
    const auto quads = makeTensorMesh(2, {20, 16, 0}, {6, 9});
    const auto hexes = makeTensorMesh(3, {7, 7, 6}, {0, 7});
    const MixedProbeProblem problems[] = {
        {"Tetra4", tets, tets.numNodes(), ElementType::Tetra4, 3},
        {"Quad4 band", *quads.access, quads.n_nodes, ElementType::Quad4, 2},
        {"Hex8", *hexes.access, hexes.n_nodes, ElementType::Hex8, 3},
    };
    for (const auto& problem : problems) {
        SCOPED_TRACE(problem.name);
        ASSERT_GE(problem.mesh.numCells(), 256);
        for (const MixedMode mode : kMixedModes) {
            SCOPED_TRACE(static_cast<int>(mode));
            auto reference = problem.makeSystems();
            problem.assemble(kThreadSettings[0], mode, reference);
            bool any_nonzero = false;
            for (const auto value : reference[1].matrixData()) any_nonzero = any_nonzero || value != 0.0;
            for (const auto value : reference[1].vectorData()) any_nonzero = any_nonzero || value != 0.0;
            EXPECT_TRUE(any_nonzero);
            for (std::size_t s = 1; s < kThreadSettings.size(); ++s) {
                SCOPED_TRACE(describe(kThreadSettings[s]));
                auto systems = problem.makeSystems();
                const int threaded = problem.assemble(kThreadSettings[s], mode, systems);
                for (std::size_t call = 0; call < systems.size(); ++call) {
                    SCOPED_TRACE(call == 0 ? "first call" : "second call");
                    EXPECT_EQ(countBitDifferences(systems[call].matrixData(), reference[call].matrixData()), 0u);
                    EXPECT_EQ(countBitDifferences(systems[call].vectorData(), reference[call].vectorData()), 0u);
                }
#ifdef _OPENMP
                // The threads computed cells: the comparison is not of two serial runs.
                EXPECT_GT(threaded, 0);
#else
                (void)threaded;
#endif
            }
        }
    }
}

TEST(ThreadedAssembly, MixedBlockCellLoopProbe)
{
    // Measurement probe, run only with SVMP_FE_RUN_PERF_TESTS=1: prints the
    // digest of every system of MixedBlockCellLoopBitwiseEqualForAnyThreadCount
    // (to compare builds) and the wall time of the mixed-block loop with
    // JIT-compiled blocks of a vector and a scalar field on larger meshes, for
    // 1 to 8 OpenMP threads and 2 to 8 assembly threads.
    const char* enabled = std::getenv("SVMP_FE_RUN_PERF_TESTS");
    if (enabled == nullptr || std::string(enabled) != "1") {
        GTEST_SKIP() << "Set SVMP_FE_RUN_PERF_TESTS=1 to enable";
    }
    {
        StructuredTetMesh tets(5);
        const auto quads = makeTensorMesh(2, {20, 16, 0}, {6, 9});
        const auto hexes = makeTensorMesh(3, {7, 7, 6}, {0, 7});
        const MixedProbeProblem problems[] = {
            {"Tetra4", tets, tets.numNodes(), ElementType::Tetra4, 3},
            {"Quad4_band", *quads.access, quads.n_nodes, ElementType::Quad4, 2},
            {"Hex8", *hexes.access, hexes.n_nodes, ElementType::Hex8, 3},
        };
        for (const auto& problem : problems) {
            for (const MixedMode mode : kMixedModes) {
                for (const auto& t : kThreadSettings) {
                    auto systems = problem.makeSystems();
                    (void)problem.assemble(t, mode, systems);
                    for (std::size_t call = 0; call < systems.size(); ++call) {
                        std::printf("[MIXED_BLOCK_DIGEST] %s mode=%d openmp=%d assembly=%d call=%zu digest=%016llx\n",
                                    problem.name.c_str(), static_cast<int>(mode), t.openmp, t.assembly, call,
                                    static_cast<unsigned long long>(
                                        systemDigest(systems[call].matrixData(), systems[call].vectorData())));
                    }
                }
            }
        }
    }
#if defined(SVMP_FE_ENABLE_LLVM_JIT) && SVMP_FE_ENABLE_LLVM_JIT
    StructuredTetMesh tets(16);
    const auto quads = makeTensorMesh(2, {160, 160, 0}, {40, 120});
    const auto hexes = makeTensorMesh(3, {28, 28, 28}, {0, 28});
    struct TimedMesh {
        const char* name;
        const IMeshAccess& mesh;
        GlobalIndex n_nodes;
        ElementType type;
        int dim;
    };
    const TimedMesh meshes[] = {
        {"Tetra4", tets, tets.numNodes(), ElementType::Tetra4, 3},
        {"Quad4_band", *quads.access, quads.n_nodes, ElementType::Quad4, 2},
        {"Hex8", *hexes.access, hexes.n_nodes, ElementType::Hex8, 3},
    };
    const std::array<ThreadSetting, 7> settings{{{1, 1}, {2, 1}, {4, 1}, {8, 1}, {1, 2}, {1, 4}, {1, 8}}};
    constexpr FieldId field = 17;
    constexpr int repeats = 5;
    for (const auto& m : meshes) {
        auto scalar = std::make_shared<spaces::H1Space>(m.type, 1);
        spaces::ProductSpace velocity(scalar, m.dim);
        const auto u_map = makeVertexDofMap(m.mesh, m.n_nodes, m.dim);
        const auto p_map = makeVertexDofMap(m.mesh, m.n_nodes, 1);
        const GlobalIndex n_u = u_map.getNumDofs();
        const GlobalIndex n = n_u + p_map.getNumDofs();
        const auto solution = makeSolution(n);
        std::vector<Real> field_values(static_cast<std::size_t>(m.n_nodes));
        for (std::size_t i = 0; i < field_values.size(); ++i) {
            field_values[i] = Real{0.5} + Real{0.25} * std::cos(Real{0.29} * static_cast<Real>(i));
        }
        const FieldSolutionAccess field_access{
            .field = field,
            .space = scalar.get(),
            .dof_map = &p_map,
            .coefficient_source = FieldSolutionAccess::CoefficientSource::PrescribedData,
            .prescribed_coefficients = field_values};
        CsrSystemView system(n, m.mesh, {&u_map, &p_map}, {0, n_u});
        std::uint64_t reference_digest = 0;
        for (const auto& t : settings) {
            forms::SymbolicOptions sym_opts;
            sym_opts.jit.enable = true;
            forms::FormCompiler compiler(sym_opts);
            forms::JITOptions jit;
            jit.enable = true;
            const auto u = forms::TrialFunction(velocity, "u");
            const auto v = forms::TestFunction(velocity, "v");
            const auto p = forms::TrialFunction(*scalar, "p");
            const auto q = forms::TestFunction(*scalar, "q");
            const auto y = forms::FormExpr::discreteField(field, *scalar, "y");
            const auto wrap = [&](auto ir) {
                return std::make_shared<forms::jit::JITKernelWrapper>(
                    std::make_shared<forms::FormKernel>(std::move(ir)), jit);
            };
            const auto block = [&](std::shared_ptr<AssemblyKernel> kernel, bool test_u, bool trial_u,
                                   bool want_matrix) {
                forms::MixedBlockKernelSet::BlockSpec b;
                b.test_field = test_u ? 0 : 1;
                b.trial_field = trial_u ? 0 : 1;
                b.want_matrix = want_matrix;
                b.want_vector = !want_matrix;
                b.fallback_kernel = std::move(kernel);
                b.test_space = test_u ? static_cast<const spaces::FunctionSpace*>(&velocity) : scalar.get();
                b.trial_space = trial_u ? static_cast<const spaces::FunctionSpace*>(&velocity) : scalar.get();
                b.row_dof_map = test_u ? &u_map : &p_map;
                b.col_dof_map = trial_u ? &u_map : &p_map;
                b.row_dof_offset = test_u ? GlobalIndex{0} : n_u;
                b.col_dof_offset = trial_u ? GlobalIndex{0} : n_u;
                return b;
            };
            std::vector<forms::MixedBlockKernelSet::BlockSpec> blocks;
            blocks.push_back(block(wrap(compiler.compileBilinear(
                                       (forms::inner(forms::grad(u), forms::grad(v)) +
                                        0.1 * forms::inner(u, v)).dx())),
                                   true, true, true));
            blocks.push_back(block(wrap(compiler.compileBilinear((-1.0 * p * forms::div(v)).dx())),
                                   true, false, true));
            blocks.push_back(block(wrap(compiler.compileBilinear((q * forms::div(u)).dx())),
                                   false, true, true));
            blocks.push_back(block(wrap(compiler.compileBilinear(
                                       (0.01 * forms::inner(forms::grad(p), forms::grad(q))).dx())),
                                   false, false, true));
            blocks.push_back(block(wrap(compiler.compileLinear((forms::inner(forms::grad(y), v)).dx())),
                                   true, true, false));
            blocks.push_back(block(wrap(compiler.compileLinear((y * q).dx())), false, false, false));
            forms::MixedBlockKernelSet kernel(std::move(blocks), forms::jit::JITCompiler::getOrCreate(jit), jit);
            kernel.setResolved();
            const ScopedOpenMPThreads openmp(t.openmp);
            StandardAssembler assembler(threadOptions(t.assembly));
            assembler.setDofMap(u_map);
            assembler.setCurrentSolution(solution);
            assembler.setFieldSolutionAccess(std::span(&field_access, 1));
            const FusedCellTerm term{.test_space = &velocity,
                                     .trial_space = &velocity,
                                     .kernel = &kernel,
                                     .row_dof_map = &u_map,
                                     .col_dof_map = &u_map,
                                     .matrix_view = &system,
                                     .vector_view = &system,
                                     .assemble_matrix = true,
                                     .assemble_vector = true};
            std::vector<double> seconds;
            for (int r = 0; r <= repeats; ++r) {
                system.zero();
                const auto t0 = std::chrono::steady_clock::now();
                const auto result = assembler.assembleCellsFused(m.mesh, std::span(&term, 1));
                const auto t1 = std::chrono::steady_clock::now();
                ASSERT_TRUE(result.success);
                if (r > 0) {
                    seconds.push_back(std::chrono::duration<double>(t1 - t0).count());
                }
            }
            std::sort(seconds.begin(), seconds.end());
            const auto digest = systemDigest(system.matrixData(), system.vectorData());
            if (t.openmp == 1 && t.assembly == 1) {
                reference_digest = digest;
            }
            std::printf("[MIXED_BLOCK_TIME] %s cells=%lld openmp=%d assembly=%d median=%.6f min=%.6f "
                        "max=%.6f digest=%016llx same_as_one_thread=%d\n",
                        m.name, static_cast<long long>(m.mesh.numCells()), t.openmp, t.assembly,
                        seconds[seconds.size() / 2], seconds.front(), seconds.back(),
                        static_cast<unsigned long long>(digest), digest == reference_digest ? 1 : 0);
            std::fflush(stdout);
        }
    }
#endif
}

#if defined(SVMP_FE_ENABLE_LLVM_JIT) && SVMP_FE_ENABLE_LLVM_JIT
TEST(ThreadedAssembly, JITMixedBlockCellLoopBitwiseEqualForAnyThreadCount)
{
    // JIT-compiled form blocks of two scalar fields a and b (one basis), with
    // a basis Hessian in one block and a prescribed field in the loads, on
    // the perturbed tetrahedra and the Quad4 band mesh, with 1, 2 and 4
    // OpenMP threads and 2 and 4 assembly threads: the kernels compile on the
    // first threaded call (deferred to the serial order), and both calls give
    // the one-thread system bit for bit. Assembling only the vector leaves the
    // first block (a matrix block) idle: the cells' field values still come
    // from the first block that assembles, so the vector equals the one of a
    // kernel made of the two load blocks alone.
    constexpr FieldId field = 17;
    StructuredTetMesh tets(5);
    const auto quads = makeTensorMesh(2, {20, 16, 0}, {6, 9});
    struct MeshCase {
        std::string name;
        const IMeshAccess* mesh;
        GlobalIndex n_nodes;
        ElementType type;
    };
    const std::vector<MeshCase> meshes{
        {"Tetra4", &tets, tets.numNodes(), ElementType::Tetra4},
        {"Quad4 band", quads.access.get(), quads.n_nodes, ElementType::Quad4},
    };
    const auto& settings = kThreadSettings;
    for (const auto& m : meshes) {
        SCOPED_TRACE(m.name);
        spaces::H1Space space(m.type, 1);
        const auto map = makeVertexDofMap(*m.mesh, m.n_nodes, 1);
        const GlobalIndex n1 = map.getNumDofs();
        const auto solution = makeSolution(2 * n1);
        std::vector<Real> field_values(static_cast<std::size_t>(m.n_nodes));
        for (std::size_t i = 0; i < field_values.size(); ++i) {
            field_values[i] = Real{0.5} + Real{0.25} * std::cos(Real{0.29} * static_cast<Real>(i));
        }
        const FieldSolutionAccess field_access{
            .field = field,
            .space = &space,
            .dof_map = &map,
            .coefficient_source = FieldSolutionAccess::CoefficientSource::PrescribedData,
            .prescribed_coefficients = field_values};
        const auto assemble = [&](const ThreadSetting& t, bool matrix,
                                  std::array<ResolvedDenseSystemView, 2>& systems, bool loads_only = false) {
            forms::SymbolicOptions sym_opts;
            sym_opts.jit.enable = true;
            forms::FormCompiler compiler(sym_opts);
            forms::JITOptions jit;
            jit.enable = true;
            const auto u = forms::TrialFunction(space, "u");
            const auto v = forms::TestFunction(space, "v");
            const auto y = forms::FormExpr::discreteField(field, space, "y");
            const auto w = forms::FormExpr::constant(1) + 0.5 * forms::x().component(0);
            const auto wrap = [&](auto ir) {
                return std::make_shared<forms::jit::JITKernelWrapper>(
                    std::make_shared<forms::FormKernel>(std::move(ir)), jit);
            };
            const auto block = [&](std::shared_ptr<AssemblyKernel> kernel, int test, int trial,
                                   bool want_matrix) {
                forms::MixedBlockKernelSet::BlockSpec b;
                b.test_field = static_cast<FieldId>(test);
                b.trial_field = static_cast<FieldId>(trial);
                b.want_matrix = want_matrix;
                b.want_vector = !want_matrix;
                b.fallback_kernel = std::move(kernel);
                b.test_space = b.trial_space = &space;
                b.row_dof_map = b.col_dof_map = &map;
                b.row_dof_offset = test == 0 ? GlobalIndex{0} : n1;
                b.col_dof_offset = trial == 0 ? GlobalIndex{0} : n1;
                return b;
            };
            std::vector<forms::MixedBlockKernelSet::BlockSpec> blocks;
            if (!loads_only) {
                blocks.push_back(block(wrap(compiler.compileBilinear(
                                           (forms::inner(forms::grad(u), forms::grad(v)) + u * v).dx())),
                                       0, 0, true));
                blocks.push_back(block(wrap(compiler.compileBilinear((w * u * v).dx())), 0, 1, true));
                blocks.push_back(block(wrap(compiler.compileBilinear(
                                           (0.3 * forms::inner(forms::grad(u), forms::grad(v))).dx())),
                                       1, 0, true));
                blocks.push_back(block(wrap(compiler.compileBilinear(
                                           (u * v + 0.1 * forms::hessian(v).component(0, 1) * u).dx())),
                                       1, 1, true));
            }
            blocks.push_back(block(wrap(compiler.compileLinear(
                                       (v * (forms::FormExpr::constant(1) + y)).dx())),
                                   0, 0, false));
            blocks.push_back(block(wrap(compiler.compileLinear(
                                       (w * forms::inner(forms::grad(y), forms::grad(v))).dx())),
                                   1, 1, false));
            forms::MixedBlockKernelSet kernel(std::move(blocks), forms::jit::JITCompiler::getOrCreate(jit), jit);
            kernel.setResolved();
            const ScopedOpenMPThreads openmp(t.openmp);
            StandardAssembler assembler(threadOptions(t.assembly));
            assembler.setDofMap(map);
            assembler.setCurrentSolution(solution);
            assembler.setFieldSolutionAccess(std::span(&field_access, 1));
            for (auto& system : systems) {
                const FusedCellTerm term{.test_space = &space,
                                         .trial_space = &space,
                                         .kernel = &kernel,
                                         .row_dof_map = &map,
                                         .col_dof_map = &map,
                                         .matrix_view = matrix ? &system : nullptr,
                                         .vector_view = &system,
                                         .assemble_matrix = matrix,
                                         .assemble_vector = true};
                const auto result = assembler.assembleCellsFused(*m.mesh, std::span(&term, 1));
                ASSERT_TRUE(result.success);
            }
        };
        for (const bool matrix : {true, false}) {
            SCOPED_TRACE(matrix ? "matrix and vector" : "vector only");
            std::array<ResolvedDenseSystemView, 2> reference{ResolvedDenseSystemView(2 * n1),
                                                             ResolvedDenseSystemView(2 * n1)};
            assemble(settings[0], matrix, reference);
            if (!matrix) {
                std::array<ResolvedDenseSystemView, 2> loads{ResolvedDenseSystemView(2 * n1),
                                                             ResolvedDenseSystemView(2 * n1)};
                assemble(settings[0], false, loads, /*loads_only=*/true);
                for (std::size_t call = 0; call < loads.size(); ++call) {
                    SCOPED_TRACE(call == 0 ? "loads only, first call" : "loads only, second call");
                    EXPECT_EQ(countBitDifferences(loads[call].vectorData(), reference[call].vectorData()), 0u);
                }
            }
            for (std::size_t s = 1; s < settings.size(); ++s) {
                SCOPED_TRACE(describe(settings[s]));
                std::array<ResolvedDenseSystemView, 2> systems{ResolvedDenseSystemView(2 * n1),
                                                               ResolvedDenseSystemView(2 * n1)};
                assemble(settings[s], matrix, systems);
                for (std::size_t call = 0; call < systems.size(); ++call) {
                    SCOPED_TRACE(call == 0 ? "first call" : "second call");
                    EXPECT_EQ(countBitDifferences(systems[call].matrixData(), reference[call].matrixData()), 0u);
                    EXPECT_EQ(countBitDifferences(systems[call].vectorData(), reference[call].vectorData()), 0u);
                }
            }
        }
    }
}
#endif

#if defined(SVMP_FE_ENABLE_LLVM_JIT) && SVMP_FE_ENABLE_LLVM_JIT
TEST(ThreadedAssembly, JITKernelDefersCompilesAndMatchesSerialBitwise)
{
    // A JIT-compiled form kernel shared by the threads: the first threaded
    // call meets the compile on a thread, defers it and continues serially
    // (compiles happen in the serial order); later calls run threaded.
    FusedSetup s;
    const auto make_kernel = [&]() {
        forms::SymbolicOptions sym_opts;
        sym_opts.jit.enable = true;
        forms::FormCompiler compiler(sym_opts);
        const auto u = forms::FormExpr::trialFunction(s.pressure, "u");
        const auto v = forms::FormExpr::testFunction(s.pressure, "v");
        const auto form = (u * v + forms::inner(forms::grad(u), forms::grad(v))).dx();
        auto fallback = std::make_shared<forms::FormKernel>(compiler.compileBilinear(form));
        forms::JITOptions jit_opts;
        jit_opts.enable = true;
        return std::make_unique<forms::jit::JITKernelWrapper>(fallback, jit_opts);
    };
    const auto assemble = [&](int threads, forms::jit::JITKernelWrapper& kernel,
                              DenseSystemView& system) {
        StandardAssembler assembler(threadOptions(threads));
        assembler.setDofMap(s.p_map);
        auto result = assembler.assembleCutVolumes(
            s.mesh, s.cut_context, FusedSetup::marker, geometry::CutIntegrationSide::Negative,
            s.pressure, s.pressure, kernel, &system, nullptr, true, false);
        ASSERT_TRUE(result.success);
    };
    const auto n = s.p_map.getNumDofs();
    auto serial_kernel = make_kernel();
    DenseSystemView reference(n);
    assemble(1, *serial_kernel, reference);

    auto threaded_kernel = make_kernel();
    DenseSystemView first(n), second(n);
    assemble(4, *threaded_kernel, first);
    assemble(4, *threaded_kernel, second);
    const auto rm = reference.matrixData();
    for (auto* system : {&first, &second}) {
        const auto m = system->matrixData();
        ASSERT_EQ(m.size(), rm.size());
        std::size_t differences = 0;
        for (std::size_t i = 0; i < m.size(); ++i) {
            differences += std::memcmp(&m[i], &rm[i], sizeof(Real)) != 0 ? 1u : 0u;
        }
        EXPECT_EQ(differences, 0u);
    }
}
#endif

// ---------------------------------------------------------------------------
// Whole cells of a cut-volume side through the batched cell kernels
// ---------------------------------------------------------------------------

namespace {

// ProbeKernel's integrand plus a term in the rule's cut-volume constants (its
// volume fraction and normal, which differ from rule to rule); it counts its
// batched calls, which compute each context as computeCell does.
class RuleProbeKernel final : public AssemblyKernel {
public:
    explicit RuleProbeKernel(Real weight, GlobalIndex defer_cell = -1) : probe_(weight, defer_cell) {}

    void computeCell(const AssemblyContext& ctx, KernelOutput& output) override
    {
        probe_.computeCell(ctx, output);
        const auto constants = ctx.jitConstants();
        if (constants.empty()) {
            return;
        }
        const forms::CutCellParameterSlots slots{};
        const Real rule_term = Real{1.0e8} * (constants[slots.volume_fraction] - Real{1.0}) +
                               Real{0.1} * constants[slots.embedded_normal[0]] +
                               Real{0.05} * constants[slots.embedded_normal[1]] +
                               Real{0.02} * constants[slots.embedded_normal[2]];
        for (LocalIndex q = 0; q < ctx.numQuadraturePoints(); ++q) {
            for (LocalIndex i = 0; i < ctx.numTestDofs(); ++i) {
                output.local_vector[static_cast<std::size_t>(i)] +=
                    ctx.integrationWeight(q) * ctx.basisValue(i, q) * rule_term;
            }
        }
    }

    [[nodiscard]] RequiredData getRequiredData() const override { return probe_.getRequiredData(); }
    [[nodiscard]] bool supportsCellBatch() const noexcept override { return true; }

    void computeCellBatch(std::span<const AssemblyContext* const> contexts,
                          std::span<KernelOutput> outputs) override
    {
        batch_calls_.fetch_add(1, std::memory_order_relaxed);
        AssemblyKernel::computeCellBatch(contexts, outputs);
    }

    [[nodiscard]] int cellBatchCalls() const { return batch_calls_.load(); }
    [[nodiscard]] int deferralChecks() const { return probe_.deferralChecks(); }

private:
    ProbeKernel probe_;
    std::atomic<int> batch_calls_{0};
};

// The context of `partial` (one rule per cell, cell c's rule at index c, as
// makeCutContext's) with the rules of the cells where `whole(c)` turned into
// whole cells of the side: full_cell_equivalent, the parent's measure and a
// volume fraction of one up to a few ulps (isFullSideVolumeRule), one point
// with a normal that varies from cell to cell.  The rule-by-rule loop
// integrates such a rule with the kernel's standard cell rule, and its volume
// fraction and normal reach the kernel as the rule's cut-volume constants.
// The partial rules advertise degree 4, so a kernel may ask for degree 3.
template <class Whole>
CutIntegrationContext withWholeCells(const CutIntegrationContext& partial, int marker, Whole whole)
{
    CutIntegrationContext context;
    const auto& rules = partial.volumeRules();
    const auto& metadata = partial.metadata();
    for (std::size_t c = 0; c < rules.size(); ++c) {
        auto rule = rules[c];
        auto meta = metadata[c];
        rule.exact_polynomial_order = std::max(rule.exact_polynomial_order, 4);
        if (whole(static_cast<GlobalIndex>(c))) {
            const auto centroid = rule.points.front().point;
            rule.full_cell_equivalent = true;
            rule.volume_fraction = Real{1.0} - static_cast<Real>(c % 5u) * std::numeric_limits<Real>::epsilon();
            rule.measure = rule.parent_measure * rule.volume_fraction;
            geometry::CutQuadraturePoint qp;
            qp.point = centroid;
            qp.parent_coordinate = centroid;
            const Real a = Real{0.37} * static_cast<Real>(c);
            qp.normal = {{std::cos(a), Real{0.6} * std::sin(a), Real{0.8} * std::sin(a)}};
            qp.weight = rule.measure;
            rule.points.assign(1u, qp);
            meta.volume_fraction = rule.volume_fraction;
        }
        context.addGeneratedVolumeRule(marker, std::move(meta), std::move(rule));
    }
    return context;
}

// Partial rules at cells with c % 7 in {2, 3} (pairs) and c % 11 == 5, whole
// cells elsewhere: runs of whole cells of several lengths between partial
// rules, inserted in cell order.
[[nodiscard]] bool wholeCellOfMixedContext(GlobalIndex c)
{
    return !(c % 7 == 2 || c % 7 == 3 || c % 11 == 5);
}

AssemblyOptions batchOptions(int threads, int batch_size)
{
    AssemblyOptions options = threadOptions(threads);
    options.use_batching = batch_size > 1;
    options.batch_size = batch_size;
    return options;
}

// The fused cut-volume system of makeFusedTerms on `context` with `options`;
// returns the number of elements assembled.
GlobalIndex assembleFusedWith(FusedSetup& s, const CutIntegrationContext& context,
                              const AssemblyOptions& options, std::array<RuleProbeKernel*, 4> kernels,
                              DenseSystemView& system)
{
    StandardAssembler assembler(options);
    assembler.setDofMap(s.u_map);
    assembler.setCurrentSolution(s.solution);
    auto terms = makeFusedTerms(s, kernels, system);
    const auto result = assembler.assembleCutVolumesFused(
        s.mesh, context, FusedSetup::marker, geometry::CutIntegrationSide::Negative, terms);
    EXPECT_TRUE(result.success);
    return result.elements_assembled;
}

// Structured mesh of n x n Quad4 cells of the unit square with perturbed
// interior vertices: no cell is a parallelogram, so every mapping is
// non-affine.  Cells only (the cut-volume loops need no faces).
class StructuredQuadMesh final : public IMeshAccess {
public:
    explicit StructuredQuadMesh(int n)
    {
        const int np = n + 1;
        const Real h = Real{1.0} / static_cast<Real>(n);
        coords_.resize(static_cast<std::size_t>(np * np));
        for (int j = 0; j < np; ++j) {
            for (int i = 0; i < np; ++i) {
                std::array<Real, 3> x{h * i, h * j, Real{0.0}};
                if (i > 0 && j > 0 && i < n && j < n) {
                    x[0] += Real{0.13} * h * std::sin(Real{1.3} * i + Real{0.7} * j);
                    x[1] += Real{0.11} * h * std::cos(Real{0.4} * i + Real{1.1} * j);
                }
                coords_[static_cast<std::size_t>(i + np * j)] = x;
            }
        }
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const auto v = [&](int a, int b) { return static_cast<GlobalIndex>(a + np * b); };
                cells_.push_back({v(i, j), v(i + 1, j), v(i + 1, j + 1), v(i, j + 1)});
            }
        }
    }

    [[nodiscard]] GlobalIndex numCells() const override { return static_cast<GlobalIndex>(cells_.size()); }
    [[nodiscard]] GlobalIndex numOwnedCells() const override { return numCells(); }
    [[nodiscard]] GlobalIndex numBoundaryFaces() const override { return 0; }
    [[nodiscard]] GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 2; }
    [[nodiscard]] bool isOwnedCell(GlobalIndex) const override { return true; }
    [[nodiscard]] ElementType getCellType(GlobalIndex) const override { return ElementType::Quad4; }
    void getCellNodes(GlobalIndex cell_id, std::vector<GlobalIndex>& nodes) const override
    {
        const auto& c = cells_.at(static_cast<std::size_t>(cell_id));
        nodes.assign(c.begin(), c.end());
    }
    [[nodiscard]] std::array<Real, 3> getNodeCoordinates(GlobalIndex node_id) const override
    {
        return coords_.at(static_cast<std::size_t>(node_id));
    }
    void getCellCoordinates(GlobalIndex cell_id, std::vector<std::array<Real, 3>>& coords) const override
    {
        coords.clear();
        for (const auto v : cells_.at(static_cast<std::size_t>(cell_id))) {
            coords.push_back(coords_[static_cast<std::size_t>(v)]);
        }
    }
    [[nodiscard]] LocalIndex getLocalFaceIndex(GlobalIndex, GlobalIndex) const override
    {
        throw std::invalid_argument("StructuredQuadMesh: no faces");
    }
    [[nodiscard]] int getBoundaryFaceMarker(GlobalIndex) const override { return 1; }
    [[nodiscard]] std::pair<GlobalIndex, GlobalIndex> getInteriorFaceCells(GlobalIndex) const override
    {
        throw std::invalid_argument("StructuredQuadMesh: no faces");
    }
    void forEachCell(std::function<void(GlobalIndex)> callback) const override
    {
        for (GlobalIndex c = 0; c < numCells(); ++c) {
            callback(c);
        }
    }
    void forEachOwnedCell(std::function<void(GlobalIndex)> callback) const override
    {
        forEachCell(std::move(callback));
    }
    void forEachBoundaryFace(int, std::function<void(GlobalIndex, GlobalIndex)>) const override {}
    void forEachInteriorFace(std::function<void(GlobalIndex, GlobalIndex, GlobalIndex)>) const override {}

    // DOF map with `components` components per vertex, as makeVertexDofMap's.
    [[nodiscard]] dofs::DofMap vertexDofMap(int components) const
    {
        const auto n_nodes = static_cast<GlobalIndex>(coords_.size());
        dofs::DofMap dof_map(numCells(), n_nodes * components, static_cast<LocalIndex>(4 * components));
        std::vector<GlobalIndex> dofs(static_cast<std::size_t>(4 * components));
        for (GlobalIndex c = 0; c < numCells(); ++c) {
            const auto& cell = cells_[static_cast<std::size_t>(c)];
            for (int comp = 0; comp < components; ++comp) {
                for (int v = 0; v < 4; ++v) {
                    dofs[static_cast<std::size_t>(comp * 4 + v)] =
                        static_cast<GlobalIndex>(comp) * n_nodes + cell[static_cast<std::size_t>(v)];
                }
            }
            dof_map.setCellDofs(c, dofs);
        }
        dof_map.setNumDofs(n_nodes * components);
        dof_map.setNumLocalDofs(n_nodes * components);
        dof_map.finalize();
        return dof_map;
    }

private:
    std::vector<std::array<Real, 3>> coords_{};
    std::vector<std::array<GlobalIndex, 4>> cells_{};
};

// One partial rule per Quad4 cell (reference square [-1, 1]^2), with points
// and weights that vary from cell to cell.
CutIntegrationContext makeQuadCutContext(const StructuredQuadMesh& mesh, int marker)
{
    CutIntegrationContext context;
    for (GlobalIndex c = 0; c < mesh.numCells(); ++c) {
        const Real s = Real{0.03} * static_cast<Real>(c % 5);
        const std::array<std::array<Real, 3>, 4> points{{
            {{Real{-0.5} + s, Real{-0.4}, Real{0.0}}},
            {{Real{0.3}, Real{-0.6} + s, Real{0.0}}},
            {{Real{0.2}, Real{0.4}, Real{0.0}}},
            {{Real{-0.3}, Real{0.1} + s, Real{0.0}}},
        }};
        geometry::CutQuadratureRule rule;
        rule.kind = geometry::CutQuadratureKind::Volume;
        rule.side = geometry::CutIntegrationSide::Negative;
        for (std::size_t i = 0; i < points.size(); ++i) {
            geometry::CutQuadraturePoint qp;
            qp.point = points[i];
            qp.parent_coordinate = qp.point;
            qp.normal = {{Real{0.6}, Real{0.8}, Real{0.0}}};
            qp.weight = Real{0.2} + Real{0.04} * static_cast<Real>(i) + Real{0.002} * static_cast<Real>(c % 11);
            rule.measure += qp.weight;
            rule.points.push_back(qp);
        }
        rule.parent_measure = Real{4.0};
        rule.volume_fraction = rule.measure / rule.parent_measure;
        rule.exact_polynomial_order = 4;
        rule.provenance.parent_entity = static_cast<MeshIndex>(c);
        rule.provenance.marker = marker;
        rule.provenance.cut_topology_revision = 71u;
        rule.provenance.predicate_policy_key = 59u;
        rule.provenance.source_value_revision = 61u;

        CutCellAssemblyMetadata metadata;
        metadata.cell = static_cast<MeshIndex>(c);
        metadata.parent_entity = static_cast<MeshIndex>(c);
        metadata.volume_fraction = rule.volume_fraction;
        metadata.side = rule.side;
        metadata.provenance_id = "unit-threaded-assembly";
        metadata.cut_topology_id = "unit-threaded-assembly";
        metadata.revision_key = rule.provenance.cut_topology_revision;
        metadata.cut_topology_revision = rule.provenance.cut_topology_revision;
        metadata.quadrature_policy_key = rule.provenance.predicate_policy_key;
        metadata.source_value_revision = rule.provenance.source_value_revision;
        context.addGeneratedVolumeRule(marker, std::move(metadata), std::move(rule));
    }
    return context;
}

} // namespace

TEST(ThreadedAssembly, WholeCellBatchesMatchTheRuleByRuleLoopBitwise)
{
    // Whole cells of the side go through the batched cell kernels, in runs of
    // the assembler's batch size between partial rules, and every rule is
    // inserted in rule order: the system equals that of an assembler that
    // integrates rule by rule (no batching) bit for bit, for any batch size
    // and thread count, on the fused path and on the single-kernel path.  The
    // kernels read the per-rule constants, and the u-p kernel asks for a
    // higher cell rule order than the first term, so its whole cells take a
    // cell rule and geometry of their own.
    FusedSetup s;
    const auto mixed = withWholeCells(s.cut_context, FusedSetup::marker, wholeCellOfMixedContext);
    RuleProbeKernel uu(Real{1.0}), up(Real{0.7}), pu(Real{-0.4}), pp(Real{1.3});
    up.setMinimumCellQuadratureOrder(3);
    const std::array<RuleProbeKernel*, 4> kernels{&uu, &up, &pu, &pp};
    const auto batch_calls = [&]() {
        return uu.cellBatchCalls() + up.cellBatchCalls() + pu.cellBatchCalls() + pp.cellBatchCalls();
    };

    DenseSystemView reference(s.n_total);
    EXPECT_EQ(assembleFusedWith(s, mixed, batchOptions(1, 1), kernels, reference), s.mesh.numCells());
    EXPECT_EQ(batch_calls(), 0);
    for (const int threads : {1, 2, 4}) {
        for (const int batch : {2, 3, 32}) {
            const std::string label = "fused threads=" + std::to_string(threads) +
                                      " batch=" + std::to_string(batch);
            const int before = batch_calls();
            DenseSystemView system(s.n_total);
            EXPECT_EQ(assembleFusedWith(s, mixed, batchOptions(threads, batch), kernels, system),
                      s.mesh.numCells())
                << label;
            EXPECT_GT(batch_calls(), before) << label;
            expectBitwiseEqual(system, reference, label);
        }
    }

    const auto assemble_single = [&](const AssemblyOptions& options, DenseSystemView& system) {
        StandardAssembler assembler(options);
        assembler.setDofMap(s.p_map);
        assembler.setCurrentSolution(s.solution);
        const auto result = assembler.assembleCutVolumes(
            s.mesh, mixed, FusedSetup::marker, geometry::CutIntegrationSide::Negative,
            s.pressure, s.pressure, pp, &system, &system, true, true);
        EXPECT_TRUE(result.success);
        EXPECT_EQ(result.elements_assembled, s.mesh.numCells());
    };
    const auto n_p = s.p_map.getNumDofs();
    DenseSystemView single_reference(n_p);
    const int single_before = pp.cellBatchCalls();
    assemble_single(batchOptions(1, 1), single_reference);
    EXPECT_EQ(pp.cellBatchCalls(), single_before);
    for (const int threads : {1, 4}) {
        DenseSystemView system(n_p);
        assemble_single(batchOptions(threads, 32), system);
        expectBitwiseEqual(system, single_reference, "single threads=" + std::to_string(threads));
    }
    EXPECT_GT(pp.cellBatchCalls(), single_before);
}

TEST(ThreadedAssembly, DeferredWorkInAWholeCellBatchContinuesSeriallyWithSameBits)
{
    // Lazy work met inside a batch on a thread (a JIT compile, say): the run
    // is redone serially and the threads resume, with the bits of the
    // rule-by-rule loop.
    FusedSetup s;
    const auto mixed = withWholeCells(s.cut_context, FusedSetup::marker, wholeCellOfMixedContext);
    RuleProbeKernel uu(Real{1.0}), up(Real{0.7}), pu(Real{-0.4}), pp(Real{1.3});
    // Cell 400 is a whole cell (400 % 7 == 1, 400 % 11 == 4).
    const GlobalIndex defer_cell = 400;
    ASSERT_TRUE(wholeCellOfMixedContext(defer_cell));
    RuleProbeKernel pu_deferring(Real{-0.4}, defer_cell);
    DenseSystemView reference(s.n_total);
    (void)assembleFusedWith(s, mixed, batchOptions(1, 1), {&uu, &up, &pu, &pp}, reference);
    DenseSystemView system(s.n_total);
    (void)assembleFusedWith(s, mixed, batchOptions(4, 8), {&uu, &up, &pu_deferring, &pp}, system);
    EXPECT_GT(pu_deferring.deferralChecks(), 0);
    EXPECT_GT(pu_deferring.cellBatchCalls(), 0);
    expectBitwiseEqual(system, reference, "deferred in a batch");
}

TEST(ThreadedAssembly, NonAffineWholeCellBatchesMatchTheRuleByRuleLoopBitwise)
{
    // Quad4 cells with perturbed vertices: every mapping is non-affine, so each
    // batch slot's basis Hessians need that slot's own mapping nodes, which the
    // batch restores before each term (restorePreparedCellGeometry).
    StructuredQuadMesh mesh(9);
    auto scalar = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    spaces::ProductSpace vector_space(scalar, 2);
    spaces::H1Space scalar_space(ElementType::Quad4, 1);
    const auto u_map = mesh.vertexDofMap(2);
    const auto p_map = mesh.vertexDofMap(1);
    const GlobalIndex n_u = u_map.getNumDofs();
    const GlobalIndex n_total = n_u + p_map.getNumDofs();
    const auto solution = makeSolution(n_total);
    constexpr int marker = 419;
    const auto context = withWholeCells(makeQuadCutContext(mesh, marker), marker, wholeCellOfMixedContext);
    RuleProbeKernel uu(Real{1.0}), up(Real{0.7}), pu(Real{-0.4}), pp(Real{1.3});
    const auto assemble = [&](const AssemblyOptions& options, DenseSystemView& system) {
        const auto term = [&](const spaces::FunctionSpace& test, const spaces::FunctionSpace& trial,
                              RuleProbeKernel& kernel, const dofs::DofMap& row_map, GlobalIndex row_offset,
                              const dofs::DofMap& col_map, GlobalIndex col_offset) {
            FusedCellTerm t;
            t.test_space = &test;
            t.trial_space = &trial;
            t.kernel = &kernel;
            t.row_dof_map = &row_map;
            t.col_dof_map = &col_map;
            t.row_dof_offset = row_offset;
            t.col_dof_offset = col_offset;
            t.matrix_view = &system;
            t.vector_view = &system;
            t.assemble_matrix = true;
            t.assemble_vector = true;
            return t;
        };
        const std::array<FusedCellTerm, 4> terms{{
            term(vector_space, vector_space, uu, u_map, 0, u_map, 0),
            term(vector_space, scalar_space, up, u_map, 0, p_map, n_u),
            term(scalar_space, vector_space, pu, p_map, n_u, u_map, 0),
            term(scalar_space, scalar_space, pp, p_map, n_u, p_map, n_u),
        }};
        StandardAssembler assembler(options);
        assembler.setDofMap(u_map);
        assembler.setCurrentSolution(solution);
        const auto result = assembler.assembleCutVolumesFused(
            mesh, context, marker, geometry::CutIntegrationSide::Negative, terms);
        EXPECT_TRUE(result.success);
        EXPECT_EQ(result.elements_assembled, mesh.numCells());
    };
    DenseSystemView reference(n_total);
    assemble(batchOptions(1, 1), reference);
    EXPECT_EQ(uu.cellBatchCalls(), 0);
    for (const int threads : {1, 3}) {
        for (const int batch : {4, 32}) {
            DenseSystemView system(n_total);
            assemble(batchOptions(threads, batch), system);
            expectBitwiseEqual(system, reference,
                               "threads=" + std::to_string(threads) + " batch=" + std::to_string(batch));
        }
    }
    EXPECT_GT(uu.cellBatchCalls(), 0);
}

#if defined(SVMP_FE_ENABLE_LLVM_JIT) && SVMP_FE_ENABLE_LLVM_JIT
TEST(ThreadedAssembly, CompiledWholeCellBatchesMatchTheRuleByRuleLoopBitwise)
{
    // A compiled kernel with a cell term and a cut-volume term that reads the
    // rule's volume fraction and normal (per-rule constants of each batch
    // slot): its batched whole cells give the rule-by-rule system bit for bit.
    FusedSetup s;
    const auto mixed = withWholeCells(s.cut_context, FusedSetup::marker, wholeCellOfMixedContext);
    const auto make_kernel = [&]() {
        forms::SymbolicOptions sym_opts;
        sym_opts.jit.enable = true;
        forms::FormCompiler compiler(sym_opts);
        const auto u = forms::FormExpr::trialFunction(s.pressure, "u");
        const auto v = forms::FormExpr::testFunction(s.pressure, "v");
        const auto form =
            (u * v + forms::inner(forms::grad(u), forms::grad(v))).dx() +
            ((Real{1.0} + Real{1.0e8} * (forms::cutVolumeFraction() - Real{1.0})) * u * v +
             forms::inner(forms::cutRuleNormal(), forms::grad(u)) * v)
                .dCutVolume(FusedSetup::marker, forms::CutVolumeSide::Negative);
        auto fallback = std::make_shared<forms::FormKernel>(compiler.compileBilinear(form));
        forms::JITOptions jit_opts;
        jit_opts.enable = true;
        return std::make_unique<forms::jit::JITKernelWrapper>(fallback, jit_opts);
    };
    const auto assemble = [&](const AssemblyOptions& options, forms::jit::JITKernelWrapper& kernel,
                              DenseSystemView& system) {
        StandardAssembler assembler(options);
        assembler.setDofMap(s.p_map);
        const auto result = assembler.assembleCutVolumes(
            s.mesh, mixed, FusedSetup::marker, geometry::CutIntegrationSide::Negative,
            s.pressure, s.pressure, kernel, &system, nullptr, true, false);
        ASSERT_TRUE(result.success);
        EXPECT_EQ(result.elements_assembled, s.mesh.numCells());
    };
    const auto n = s.p_map.getNumDofs();
    auto reference_kernel = make_kernel();
    DenseSystemView reference(n);
    assemble(batchOptions(1, 1), *reference_kernel, reference);
    ASSERT_TRUE(reference_kernel->isJITReady());
    for (const int threads : {1, 4}) {
        for (const int batch : {5, 32}) {
            auto kernel = make_kernel();
            DenseSystemView system(n);
            assemble(batchOptions(threads, batch), *kernel, system);
            const auto rm = reference.matrixData();
            const auto m = system.matrixData();
            ASSERT_EQ(m.size(), rm.size());
            std::size_t differences = 0;
            bool any_nonzero = false;
            for (std::size_t i = 0; i < m.size(); ++i) {
                differences += std::memcmp(&m[i], &rm[i], sizeof(Real)) != 0 ? 1u : 0u;
                any_nonzero = any_nonzero || m[i] != Real{0.0};
            }
            EXPECT_EQ(differences, 0u) << "threads=" << threads << " batch=" << batch;
            EXPECT_TRUE(any_nonzero);
        }
    }
}
#endif

} // namespace test
} // namespace assembly
} // namespace FE
} // namespace svmp
