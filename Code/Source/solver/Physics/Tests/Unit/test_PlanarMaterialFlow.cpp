/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <set>

#if SVMP_FE_WITH_MESH && FE_HAS_EIGEN
#include "FE/Systems/PlanarMaterialP1Field.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "FE/Assembly/CutFieldDofMaps.h"
#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Assembly/GlobalSystemView.h"
#include "FE/Auxiliary/AuxiliaryModelDSL.h"
#include "FE/Dofs/PlanarMaterialP1Layout.h"
#include "FE/Constraints/GaugeRegistry.h"
#include "FE/Constraints/NormalComponentConstraint.h"
#include "FE/Constraints/StrongDirichletConstraint.h"
#include "FE/Constitutive/ExpressionLaw.h"
#include "FE/Forms/Vocabulary.h"
#include "FE/LevelSet/LevelSetGeometryService.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/GlobalKernel.h"
#include "FE/Systems/SystemManifest.h"
#include "FE/Systems/TimeIntegrator.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "FE/TimeStepping/TimeLoop.h"
#include "Mesh/Mesh.h"

namespace svmp::Physics::test {
namespace {
namespace ns = formulations::navier_stokes;
namespace ts = FE::timestepping;

enum class WettedWalls { None, ClampedCorner, ClampedCornerWithPressure, ClampedCornerWithAffinePressure, SingleNormal };
enum class PackedOutput { None, Named, Bound, BoundAndNamed };
struct CertificateComparisons;
struct FlowCaseOptions {
    bool retry = false;
    PackedOutput packed = PackedOutput::None;
    /// When set, every certification of the case also compares the FE
    /// certificate with the reference kernel below and records it here.
    CertificateComparisons* verdicts = nullptr;
};
enum class ExteriorLoad {
    Constant, Pressure, PressureAndVelocity, Velocity, SpaceTimeLaw, CapturedFrozenPressure, PressureBodyForce,
    PressureNaturalTraction, PressureRobinTraction, PressureViscosity,
    PressureReduction, DerivedPressureReduction, VelocityReduction, MissingAuxiliaryDependency, CyclicAuxiliaryDependency,
    PressureOutput, AlgebraicPressureOutput, VelocityOutput, AlgebraicVelocityOutput, DifferentialVelocityOutput,
    CyclicStateOutput, OpaqueOutput, DamGrid
};

class OpaqueDatumModel final : public FE::systems::AuxiliaryStateModel {
public:
    std::string modelName() const override { return "opaque_datum"; }
    int dimension() const override { return 1; }
    FE::systems::AuxiliaryStructuralMetadata structuralMetadata() const override
    {
        return {.variable_kinds={FE::systems::AuxiliaryVariableKind::Differential}};
    }
    void evaluateResidual(const FE::systems::AuxiliaryLocalContext& context,
                          FE::systems::AuxiliaryResidualRequest& request) const override
    {
        request.residual[0] = context.xdot[0];
    }
    int outputCount() const override { return 1; }
    std::vector<std::string> outputNames() const override { return {"datum"}; }
    void evaluateOutputs(const FE::systems::AuxiliaryLocalContext&, std::span<FE::Real> values) const override
    {
        values[0] = 1.75;
    }
};

class CandidateConstraint final : public FE::constraints::ISystemConstraint {
public:
    using Apply = std::function<void(const FE::systems::FESystem&, FE::constraints::AffineConstraints&)>;
    explicit CandidateConstraint(Apply apply) : apply_(std::move(apply)) {}
    void apply(const FE::systems::FESystem& system, FE::constraints::AffineConstraints& rows) override
    {
        apply_(system, rows);
    }
    bool updateValues(const FE::systems::FESystem&, FE::constraints::AffineConstraints&, double, double) override
    {
        return false;
    }
    bool isTimeDependent() const noexcept override { return false; }
    FE::systems::SetupStorageRequirements storageRequirements() const noexcept override { return {}; }
private:
    Apply apply_;
};

// The Triangle3 kernel that FE::analysis::certifyConstantModeWork replaced
// (FS/PlanarMaterialFlowStage.cpp at 5dc147e76), kept as the reference of the
// identical-verdict test (M-OD5 (b)): closed-form P1 work on each wet region,
// interleaved velocity rows, and the same refusals with the same texts.
void referenceCarriedPressureWork(const FE::systems::FESystem& system, const FE::assembly::CutIntegrationContext& context,
                                  FE::FieldId u_, FE::FieldId p_, int marker_,
                                  const std::vector<FE::forms::ExteriorBoundaryMeasure>& weak_walls_)
{
    using FE::GlobalIndex;
    using FE::Real;
    namespace fs = FE::systems;
    using Coefficient = FE::constraints::BoundaryNormalFluxMoment;
    struct WetCellPressureWork {
        std::array<GlobalIndex, 3> support;
        std::array<std::array<Real, 2>, 3> work;
    };
    const auto pressureWorkOnTriangle = [](const FE::assembly::IMeshAccess& mesh, GlobalIndex cell, Real measure) {
        std::vector<std::array<Real, 3>> x;
        mesh.getCellCoordinates(cell, x);
        if (mesh.getCellType(cell) != FE::ElementType::Triangle3 || x.size() != 3)
            throw std::invalid_argument("carried pressure work requires an affine Triangle3");
        const Real ax = x[1][0] - x[0][0], ay = x[1][1] - x[0][1];
        const Real bx = x[2][0] - x[0][0], by = x[2][1] - x[0][1];
        const Real scale = -measure / (ax * by - ay * bx);
        return std::array<std::array<Real, 2>, 3>{{{scale * (ay - by), scale * (bx - ax)},
                                                   {scale * by, -scale * bx}, {-scale * ay, scale * ax}}};
    };
    const auto significant = [](Real work, Real scale) {
        return std::abs(work) > 64 * std::numeric_limits<Real>::epsilon() * scale;
    };
    const auto unavailable = [&](GlobalIndex root, std::string_view reason) {
        throw std::runtime_error("carried wet component at pressure support row " + std::to_string(root) +
            " (interface marker " + std::to_string(marker_) + "): " + std::string(reason));
    };

    const auto comm = fs::activeCollectiveCommunicator(system.dofHandler());
    const auto& mesh = system.meshAccess();
    const auto& pressure = system.fieldDofHandler(p_).getDofMap();
    const auto& velocity = system.fieldDofHandler(u_).getDofMap();
    const auto np = pressure.getNumDofs();
    const auto u0 = system.fieldDofOffset(u_), p0 = system.fieldDofOffset(p_);
    const auto& affine = system.constraints();
    std::vector<WetCellPressureWork> cells;
    std::vector<std::uint64_t> local_incidence;
    std::exception_ptr failure;
    try {
        const auto* maps = context.fieldDofMaps().get();
        if (!maps || !maps->contains(&pressure) || !maps->contains(&velocity) ||
            velocity.getNumDofs() != 2 * np)
            throw std::runtime_error("carried pressure solve requires matching P1 wet field maps");
        constexpr auto side = FE::geometry::CutIntegrationSide::Negative;
        for (const auto index : context.generatedVolumeRuleIndexSpanForMarkerAndSide(marker_, side)) {
            const auto& rule = context.volumeRules().at(index);
            const auto cell = rule.provenance.parent_entity;
            if (!mesh.isOwnedCell(cell)) continue;
            const auto* trajectory = context.materialTrajectory(index);
            if (!trajectory)
                throw std::runtime_error("missing trajectory quadrature for carried pressure work");
            const auto measure = context.physicalVolumeRuleMeasure(mesh, trajectory->rule);
            if (!(measure > 0) || !std::isfinite(measure))
                throw std::runtime_error("invalid positive-area rule for carried pressure work");
            const auto source = rule.provenance.source_stable_id;
            const auto p = maps->select(&pressure, source)->getCellDofs(cell);
            const auto u = maps->select(&velocity, source)->getCellDofs(cell);
            if (p.size() != 3 || u.size() != 6)
                throw std::runtime_error("carried pressure work requires P1 basis rows on each wet region");
            auto& entry = cells.emplace_back();
            entry.work = pressureWorkOnTriangle(mesh, cell, measure);
            for (std::size_t i = 0; i < p.size(); ++i) {
                if (u[i] != 2 * p[i] || u[3 + i] != 2 * p[i] + 1)
                    throw std::runtime_error("carried pressure and velocity use different scalar supports");
                entry.support[i] = p[i];
                local_incidence.push_back(static_cast<std::uint64_t>(p[i]));
            }
        }
    } catch (...) {
        failure = std::current_exception();
    }
    fs::requireCollectivePhasePreparation(failure, comm, "carried pressure support");

    const auto incidence = fs::collectiveGatherWords(local_incidence, comm, "carried pressure supports");
    if (incidence.empty())
        throw std::runtime_error("carried pressure solve has no positive-area wet component");
    std::vector<GlobalIndex> parents(static_cast<std::size_t>(np));
    std::iota(parents.begin(), parents.end(), GlobalIndex{0});
    auto root = [&](GlobalIndex row) {
        auto i = static_cast<std::size_t>(row);
        while (parents[i] != static_cast<GlobalIndex>(i)) {
            parents[i] = parents[static_cast<std::size_t>(parents[i])];
            i = static_cast<std::size_t>(parents[i]);
        }
        return static_cast<GlobalIndex>(i);
    };
    for (std::size_t i = 0; i < incidence.size(); i += 3) {
        for (std::size_t j = 1; j < 3; ++j) {
            const auto a = root(static_cast<GlobalIndex>(incidence[i]));
            const auto b = root(static_cast<GlobalIndex>(incidence[i + j]));
            parents[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
        }
    }
    std::set<GlobalIndex> components;
    for (GlobalIndex i = 0; i < np; ++i) components.insert(root(i));

    struct Moment { Real value{}, scale{}; };
    std::map<std::pair<GlobalIndex, GlobalIndex>, Moment> moments;
    std::vector<std::uint64_t> words;
    std::vector<std::size_t> prescribed;
    failure = {};
    try {
        const auto add = [&](const Coefficient& entry) {
            const auto component = root((entry.row - u0) / 2);
            const auto add_master = [&](GlobalIndex master, Real weight) {
                if (master < u0 || master >= u0 + 2 * np || root((master - u0) / 2) != component)
                    unavailable(component, "a velocity constraint couples different wet supports");
                auto& out = moments[{component, master}];
                out.value += weight * entry.value;
                out.scale += std::abs(weight) * entry.scale;
            };
            if (const auto line = affine.getConstraint(entry.row)) {
                for (const auto& master : line->entries) add_master(master.master_dof, master.weight);
            } else {
                add_master(entry.row, 1.);
            }
        };
        for (const auto& cell : cells) {
            for (std::size_t i = 0; i < cell.support.size(); ++i) {
                const auto row = u0 + 2 * cell.support[i];
                const auto& [x, y] = cell.work[i];
                const auto scale = std::hypot(x, y);
                if (!std::isfinite(scale))
                    unavailable(root(cell.support[i]), "nonfinite volume pressure work");
                add({row, x, scale});
                add({row + 1, y, scale});
            }
        }
        if (!weak_walls_.empty()) {
            for (const auto& moment : FE::constraints::boundaryNormalFluxMoments(system, u_, weak_walls_))
                add(moment);
        }
        for (const auto& [key, value] : moments) {
            words.insert(words.end(), {static_cast<std::uint64_t>(key.first),
                static_cast<std::uint64_t>(key.second), std::bit_cast<std::uint64_t>(value.value),
                std::bit_cast<std::uint64_t>(value.scale)});
        }
        const auto& owned = system.dofHandler().getPartition().locallyOwned();
        affine.forEach([&](const auto& line) {
            const auto row = line.slave_dof;
            if (row < p0 || row >= p0 + np || !owned.contains(row)) return;
            const auto component = root(row - p0);
            Real change = 1., scale = 1.;
            for (const auto& entry : line.entries) {
                const auto master = entry.master_dof;
                if (master < p0 || master >= p0 + np || root(master - p0) != component)
                    unavailable(component, "a pressure constraint couples different wet supports");
                change -= entry.weight;
                scale += std::abs(entry.weight);
            }
            if (significant(change, scale)) prescribed.push_back(static_cast<std::size_t>(component));
        });
    } catch (...) {
        failure = std::current_exception();
    }
    fs::requireCollectivePhasePreparation(failure, comm, "carried pressure work");
    const auto fixed = fs::collectiveIndexUnion(std::move(prescribed), static_cast<std::size_t>(np), comm,
                                                "carried pressure data");
    for (const auto region : fixed) components.erase(static_cast<GlobalIndex>(region));
    const auto all = fs::collectiveGatherWords(words, comm, "carried reduced pressure work");
    moments.clear();
    for (std::size_t i = 0; i < all.size(); i += 4) {
        auto& m = moments[{static_cast<GlobalIndex>(all[i]), static_cast<GlobalIndex>(all[i + 1])}];
        m.value += std::bit_cast<Real>(all[i + 2]);
        m.scale += std::bit_cast<Real>(all[i + 3]);
    }
    for (const auto& [key, m] : moments) {
        if (!std::isfinite(m.value) || !std::isfinite(m.scale))
            unavailable(key.first, "nonfinite reduced pressure work");
        if (significant(m.value, m.scale)) components.erase(key.first);
    }
    if (!components.empty())
        unavailable(*components.begin(), "constant pressure has zero work on all admissible test directions");
}

/// What the identical-verdict test saw for one case.
struct CertificateComparisons {
    int compared = 0;
    int refused = 0;
    std::vector<std::string> manifest;
};

/// The outcome of one certification: empty when it passes, else the
/// exception's kind and text.
template <class Certify>
std::string certificationOutcome(const Certify& certify)
{
    try {
        certify();
    } catch (const std::runtime_error& error) {
        return std::string("std::runtime_error: ") + error.what();
    } catch (const std::invalid_argument& error) {
        return std::string("std::invalid_argument: ") + error.what();
    } catch (const std::exception& error) {
        return std::string("std::exception: ") + error.what();
    }
    return {};
}

/// Registered before the module, so it runs before the module's certificate
/// at every setup and assembly: at each bound stage it certifies with the
/// reference kernel and with the FE certificate under the module's texts and
/// expects the same outcome, byte for byte.  It never throws itself.
class CertificateVerdictComparison final : public FE::systems::GlobalKernel {
public:
    static constexpr int marker = 27891;
    explicit CertificateVerdictComparison(CertificateComparisons& record) : record_(record) {}
    void addSparsityCouplings(const FE::systems::FESystem& system, FE::sparsity::SparsityPattern&) const override
    {
        compare(system);
    }
    FE::assembly::AssemblyResult assemble(const FE::systems::FESystem& system, const FE::systems::AssemblyRequest&,
        const FE::systems::SystemStateView&, FE::assembly::GlobalSystemView*, FE::assembly::GlobalSystemView*) override
    {
        compare(system);
        return {};
    }

private:
    void compare(const FE::systems::FESystem& system) const
    {
        const auto* context = system.cutIntegrationContext();
        if (!context || !context->materialTrajectoryBinding(marker)) return;
        const auto u = system.findFieldByName("u"), p = system.findFieldByName("p");
        const auto reference = certificationOutcome([&] {
            referenceCarriedPressureWork(system, *context, u, p, marker, {});
        });
        const auto generic = certificationOutcome([&] {
            FE::analysis::certifyConstantModeWork(system, *context,
                {.constraint_field = p, .primary_field = u, .interface_marker = marker,
                 .side = FE::geometry::CutIntegrationSide::Negative},
                ns::free_surface::constantModeWorkTexts);
        });
        EXPECT_EQ(generic, reference) << "certification " << record_.compared;
        ++record_.compared;
        if (!reference.empty()) ++record_.refused;
        if (record_.manifest.empty()) record_.manifest = FE::systems::kernelManifestLines(system);
    }

    CertificateComparisons& record_;
};

void checkConstraintRollback(FE::systems::FESystem& system, const FE::backends::BackendFactory& factory,
                             const FE::systems::CollectiveCommunicator& comm,
                             const std::shared_ptr<const FE::assembly::CutIntegrationContext>& context,
                             std::span<const std::size_t> wedge, bool& clamp, double dt, double exterior)
{
    const auto u0 = system.fieldDofOffset(system.findFieldByName("u"));
    const auto p0 = system.fieldDofOffset(system.findFieldByName("p"));
    const auto n = system.dofHandler().getNumDofs();
    std::vector<FE::Real> coefficients(n, 0.);
    std::fill(coefficients.begin() + p0, coefficients.end(), exterior);
    auto solution = factory.createVector(n);
    auto residual = factory.createVector(n);
    FE::systems::assignFeOrderedVectorCollectively(*solution, coefficients, comm);
    auto assemble = [&] {
        auto view = residual->createAssemblyView();
        FE::systems::SystemStateView state{.time=dt, .dt=dt, .u_vector=solution.get(), .u_prev_vector=solution.get()};
        const FE::systems::BackwardDifferenceIntegrator integrator;
        const auto time_context = integrator.buildContext(1, state);
        state.time_integration = &time_context;
        const FE::systems::AssemblyRequest request{.op="equations", .want_vector=true,
                                                  .suppress_constraint_inhomogeneity=true};
        (void)system.assemble(request, state, nullptr, view.get());
    };

    const auto accepted = system.feLayoutRevisionState().constraint_layout;
    system.beginCutIntegrationContextTransaction();
    system.setCutIntegrationContext(context);
    system.rebuildConstraintState();
    const auto trial = system.feLayoutRevisionState().constraint_layout;
    EXPECT_GT(trial, accepted);
    ASSERT_NO_THROW(assemble());
    system.rollbackCutIntegrationContextTransaction();
    EXPECT_EQ(system.feLayoutRevisionState().constraint_layout, accepted);

    clamp = true;
    system.beginCutIntegrationContextTransaction();
    system.setCutIntegrationContext(context);
    system.rebuildConstraintState();
    EXPECT_EQ(system.feLayoutRevisionState().constraint_layout, trial);
    const auto& owned = system.dofHandler().getPartition().locallyOwned();
    for (const auto scalar : wedge) {
        for (int axis = 0; axis < 2; ++axis) {
            const auto row = u0 + 2 * static_cast<FE::GlobalIndex>(scalar) + axis;
            if (owned.contains(row)) {
                const auto line = system.constraints().getConstraint(row);
                ASSERT_TRUE(line);
                EXPECT_TRUE(line->isDirichlet());
            }
        }
    }
    try {
        assemble();
        ADD_FAILURE() << "a retry at the same revision reused the free wedge's pressure certificate";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string_view(error.what()).find("zero work on all admissible test directions"),
                  std::string_view::npos) << error.what();
    }
    system.rollbackCutIntegrationContextTransaction();
    clamp = false;
    EXPECT_NO_THROW(assemble());
}

void checkPressureShift(FE::systems::FESystem& system, std::span<const std::size_t> support,
                        std::optional<FE::GlobalIndex> free_velocity_row, FE::Real expected_on_free_row,
                        double dt, double exterior_pressure, bool frozen_exterior = false,
                        bool refresh_auxiliary = false, bool expect_rest = true)
{
    const auto n = system.dofHandler().getNumDofs();
    const auto pressure = system.findFieldByName("p");
    const auto p0 = system.fieldDofOffset(pressure);
    const auto u0 = system.fieldDofOffset(system.findFieldByName("u"));
    std::vector<FE::Real> rest(static_cast<std::size_t>(n), 0.0);
    std::fill(rest.begin() + p0, rest.end(), exterior_pressure);
    FE::systems::SystemStateView state{.time=dt, .dt=dt, .u=rest, .u_prev=rest};
    const FE::systems::BackwardDifferenceIntegrator integrator;
    const auto time_context = integrator.buildContext(1, state);
    state.time_integration = &time_context;
    FE::systems::AssemblyRequest request{.op="equations", .want_vector=true,
                                        .suppress_constraint_inhomogeneity=true,
                                        .is_nonlinear_iteration=refresh_auxiliary};
    FE::assembly::DenseVectorView residual(n);
    (void)system.assemble(request, state, nullptr, &residual);
    if (expect_rest)
        for (FE::GlobalIndex i = 0; i < n; ++i)
            EXPECT_NEAR(residual.getVectorEntry(i), 0., 1.e-11);

    auto shifted = rest;
    for (const auto scalar_row : support) shifted.at(p0 + scalar_row) += 1.;
    state.u = shifted;
    FE::assembly::DenseVectorView shifted_residual(n);
    FE::assembly::DenseMatrixView jacobian(n);
    request.want_matrix = true;
    (void)system.assemble(request, state, &jacobian, &shifted_residual);
    FE::Real max_action = 0.;
    for (FE::GlobalIndex i = 0; i < n; ++i) {
        FE::Real derivative = 0.;
        for (const auto scalar_row : support) derivative += jacobian.getMatrixEntry(i, p0 + scalar_row);
        max_action = std::max(max_action, std::abs(derivative));
        const auto shift = shifted_residual.getVectorEntry(i) - residual.getVectorEntry(i);
        if (frozen_exterior) {
            EXPECT_NEAR(shift, 0., 1.e-11);
        } else {
            EXPECT_NEAR(shift, derivative, 1.e-11);
            if (!free_velocity_row || i >= p0 ||
                !std::binary_search(support.begin(), support.end(), (i - u0) / 2))
                EXPECT_NEAR(derivative, 0., 1.e-11);
        }
    }
    if (frozen_exterior)
        EXPECT_NEAR(max_action, 1./32., 1.e-11);
    if (free_velocity_row)
        EXPECT_NEAR(shifted_residual.getVectorEntry(*free_velocity_row) -
                    residual.getVectorEntry(*free_velocity_row), expected_on_free_row, 1.e-11);
}

void checkNativeNewton(const FE::systems::CollectiveCommunicator& comm,
                       WettedWalls walls = WettedWalls::None, bool add_ordinary_field = false,
                       ExteriorLoad load = ExteriorLoad::Constant, FlowCaseOptions options = {})
{
    const auto [retry, packed, verdicts] = options;
    constexpr double dt = .0125, applied_pressure = 1.75;
    const CellShape tri{CellFamily::Triangle, 3, 1};
    std::vector<FE::Real> coordinates{0, 0, 1, 0, 0, 1, 1, 1};
    std::vector<index_t> vertices{0, 1, 2, 1, 3, 2};
    std::vector<offset_t> offsets{0, 3, 6};
    std::vector<CellShape> shapes{tri, tri};
    if (add_ordinary_field) {
        coordinates.insert(coordinates.end(), {2, 0, 3, 0, 2, 1});
        vertices.insert(vertices.end(), {4, 5, 6});
        offsets.push_back(9);
        shapes.push_back(tri);
    }
    const bool single_parent = !comm.isParallel() && walls == WettedWalls::ClampedCorner;
    if (single_parent) {
        coordinates.resize(6);
        vertices.resize(3);
        offsets.resize(2);
        shapes.resize(1);
    }
    // Shear the single-wall case so its normal holds u_x in terms of u_y.
    const auto shear = [&](FE::Real x, FE::Real y) {
        if (walls == WettedWalls::SingleNormal)
            return std::array<FE::Real, 2>{x - .5*y, y};
        return std::array<FE::Real, 2>{x,y};
    };
    const auto to_chart = [&](FE::Real x, FE::Real y) {
        if (walls == WettedWalls::SingleNormal)
            return std::array<FE::Real, 2>{x + .5*y, y};
        return std::array<FE::Real, 2>{x,y};
    };
    for (std::size_t i = 0; i < coordinates.size(); i += 2) {
        const auto [x, y] = shear(coordinates[i], coordinates[i+1]);
        coordinates[i] = x;
        coordinates[i+1] = y;
    }
    std::shared_ptr<Mesh> mesh;
#if FE_HAS_MPI
    if (comm.isParallel()) {
        mesh = std::make_shared<Mesh>(MeshComm(comm.native()));
        mesh->build_from_arrays_global_and_partition(2, coordinates, offsets, vertices,
            shapes, PartitionHint::Cells, 1, {{"partition_method", "block"}});
    } else
#endif
    {
        auto base = std::make_shared<MeshBase>();
        base->build_from_arrays(2, coordinates, offsets, vertices, shapes);
        base->finalize();
        mesh = create_mesh(base);
    }
    constexpr int vertical_wall = 7, horizontal_wall = 8;
    for (index_t face = 0; face < static_cast<index_t>(mesh->n_faces()); ++face) {
        const auto [vertices, n] = mesh->face_vertices_span(face);
        if (n != 2) continue;
        const auto a = mesh->get_vertex_coords(vertices[0]);
        const auto b = mesh->get_vertex_coords(vertices[1]);
        const auto [ax, ay] = to_chart(a[0], a[1]);
        const auto [bx, by] = to_chart(b[0], b[1]);
        if (std::abs(ax) < 1.e-14 && std::abs(bx) < 1.e-14)
            mesh->set_boundary_label(face, vertical_wall);
        if (std::abs(ay) < 1.e-14 && std::abs(by) < 1.e-14)
            mesh->set_boundary_label(face, horizontal_wall);
    }
    std::vector<std::size_t> wedge_rows;
    bool clamp = false;
    FE::systems::FESystem system(mesh);
    const auto scalar = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
    const auto vector = std::make_shared<FE::spaces::ProductSpace>(scalar, 2);
    const auto phi = system.addField({.name="phi", .space=scalar, .source_kind=FE::systems::FieldSourceKind::PrescribedData});
    FE::FieldId ordinary = FE::INVALID_FIELD_ID;
    if (add_ordinary_field) {
        ordinary = system.addField({.name="ordinary", .space=scalar});
        system.gaugeRegistry().addCandidate({.field=ordinary,
            .family=FE::gauge::NullspaceModeFamily::ScalarConstant,
            .reason="an unrelated scalar field with a constant mode"});
        system.addSystemConstraint(std::make_unique<FE::constraints::StrongDirichletConstraint>(
            ordinary, vertical_wall, FE::forms::FormExpr::constant(0.0)));
    }
    constexpr int marker = 27891;
    auto geometry = FE::level_set::cutGeometry(system, *mesh, {.level_set_field_name="phi",
            .domain_id="drops", .interface_marker=marker});
    (void)geometry.side(FE::forms::CutVolumeSide::Negative);
    ns::IncompressibleNavierStokesVMSOptions physics;
    const bool affine_datum = walls == WettedWalls::ClampedCornerWithAffinePressure;
    if (walls == WettedWalls::ClampedCorner || walls == WettedWalls::ClampedCornerWithPressure || affine_datum) {
        physics.velocity_dirichlet.push_back({.boundary_marker=vertical_wall});
        physics.velocity_dirichlet.push_back({.boundary_marker=horizontal_wall});
    } else if (walls == WettedWalls::None) {
        physics.velocity_dirichlet.push_back({.boundary_marker=vertical_wall, .active_components={true,false,false}});
    }
    if (walls == WettedWalls::ClampedCornerWithPressure)
        physics.pressure_dirichlet.push_back({.boundary_marker=vertical_wall, .value=applied_pressure});
    physics.density = 1.1;
    physics.viscosity = .02;
    // A rigid rotation has zero viscous stress. With w equal to each
    // drop's translation, its relative convection is the centripetal
    // acceleration plus the rotation of the imposed velocity increment.
    constexpr double omega = .5, ax = .2, ay = -.1;
    const auto x = FE::forms::FormExpr::coordinate();
    physics.has_body_force_spacetime = walls == WettedWalls::None;
    physics.body_force_spacetime = {
        ax - omega * ay * dt - omega * omega * (FE::forms::component(x, 0) - .25),
        ay + omega * ax * dt - omega * omega * (FE::forms::component(x, 1) - .2), 0.};
    physics.jit_policy.enable = false;
    physics.jit_policy.enable_was_explicitly_set = true;
    ns::FreeSurfaceBoundary free_surface;
    free_surface.implementation = ns::FreeSurfaceImplementation::UnfittedLevelSet;
    free_surface.interface_marker = marker;
    free_surface.level_set_field_name = "phi";
    free_surface.generated_interface_domain_id = "drops";
    free_surface.active_domain = ns::FreeSurfaceActiveDomain::LevelSetNegative;
    free_surface.external_pressure = applied_pressure;
    const bool frozen_exterior = load == ExteriorLoad::CapturedFrozenPressure;
    const bool pressure_body_force = load == ExteriorLoad::PressureBodyForce;
    const bool pressure_natural_traction = load == ExteriorLoad::PressureNaturalTraction;
    const bool pressure_robin_traction = load == ExteriorLoad::PressureRobinTraction;
    const bool pressure_viscosity = load == ExteriorLoad::PressureViscosity;
    const bool derived_pressure_reduction = load == ExteriorLoad::DerivedPressureReduction;
    const bool pressure_reduction = load == ExteriorLoad::PressureReduction || derived_pressure_reduction;
    const bool velocity_reduction = load == ExteriorLoad::VelocityReduction;
    const bool pressure_output = load == ExteriorLoad::PressureOutput || load == ExteriorLoad::AlgebraicPressureOutput;
    const bool velocity_output = load == ExteriorLoad::VelocityOutput || load == ExteriorLoad::AlgebraicVelocityOutput ||
                                 load == ExteriorLoad::DifferentialVelocityOutput;
    const bool uses_model = pressure_output || velocity_output;
    const bool cyclic_model = load == ExteriorLoad::CyclicStateOutput;
    const bool opaque_model = load == ExteriorLoad::OpaqueOutput;
    const bool dam_grid = load == ExteriorLoad::DamGrid;
    const bool uses_reduction = pressure_reduction || velocity_reduction || uses_model;
    const bool single_wedge = uses_reduction && !comm.isParallel();
    const bool separate_parent_drop = uses_reduction && comm.isParallel();
    const bool missing_dependency = load == ExteriorLoad::MissingAuxiliaryDependency;
    const bool cyclic_dependency = load == ExteriorLoad::CyclicAuxiliaryDependency;
    const bool lowered_pressure_output = packed == PackedOutput::Named || packed == PackedOutput::BoundAndNamed;
    const bool cancels_pressure_work = load == ExteriorLoad::Pressure || load == ExteriorLoad::PressureAndVelocity ||
                                       frozen_exterior || pressure_body_force || pressure_reduction || pressure_output ||
                                       lowered_pressure_output;
    const bool pressure_dependent_load = cancels_pressure_work || pressure_natural_traction ||
                                         pressure_robin_traction || pressure_viscosity;
    if (load != ExteriorLoad::Constant) {
        const auto u = system.addField({.name="u", .space=vector, .components=2});
        const auto p = system.addField({.name="p", .space=scalar});
        const auto pressure = FE::forms::StateField(p, *scalar, "p");
        const auto ux = FE::forms::component(FE::forms::StateField(u, *vector, "u"), 0);
        if (load == ExteriorLoad::Pressure) free_surface.external_pressure = pressure;
        if (load == ExteriorLoad::PressureAndVelocity) free_surface.external_pressure = pressure + ux;
        if (load == ExteriorLoad::Velocity) free_surface.external_pressure = applied_pressure + ux;
        if (dam_grid) {
            // Literal coefficients from the production dam grid.
            physics.density = 997.;
            physics.viscosity = .00088733;
            physics.body_force = {0., -9.81, 0.};
            free_surface.external_pressure = 0.;
        }
        if (opaque_model) {
            using namespace FE::systems;
            const auto instance = system.deploy(use(std::make_shared<OpaqueDatumModel>()).name("wall_datum")
                .global().partitioned("BackwardEuler").initialize({0.}));
            free_surface.external_pressure = instance.output("datum");
        }
        if (cyclic_model) {
            using namespace FE::systems;
            const auto model = aux::model("cyclic_datum", [](ModelFacade& m) {
                const auto a = m.state("a", AuxiliaryVariableKind::Algebraic);
                const auto b = m.state("b", AuxiliaryVariableKind::Algebraic);
                m << alg(a) == a - b;
                m << alg(b) == b - a;
                m << out("datum") == a;
            });
            const auto instance = system.deploy(use(model).name("wall_datum")
                .global().partitioned("BackwardEuler").initialize({0., 0.}));
            free_surface.external_pressure = instance.output("datum");
        }
        if (uses_reduction || missing_dependency || cyclic_dependency) {
            using FE::forms::FormExpr;
            constexpr auto refresh = FE::systems::AuxiliaryInputUpdateSchedule::EachNonlinearIteration;
            if (uses_reduction) {
                // Use the same interpreted kernels as the flow operator.
                FE::forms::SymbolicOptions reduction_options;
                reduction_options.jit.enable = false;
                system.boundaryReductionService(p).setCompilerOptions(reduction_options);
                system.boundaryReductionService(u).setCompilerOptions(reduction_options);
                // The velocity-only coefficient never reads the pressure producer.
                system.registerBoundaryIntegralInput("wet_wall_pressure", FE::forms::frozen(pressure),
                    vertical_wall, FE::forms::BoundaryFunctional::Reduction::Average, refresh);
                if (uses_model) {
                    using namespace FE::systems;
                    system.registerBoundaryIntegralInput("wet_wall_velocity", FE::forms::frozen(ux),
                        vertical_wall, FE::forms::BoundaryFunctional::Reduction::Average, refresh);
                    (void)system.derivedInput("velocity_ambient_pressure",
                        applied_pressure + FormExpr::auxiliaryInput("wet_wall_velocity"), refresh);
                    const bool algebraic = load == ExteriorLoad::AlgebraicPressureOutput ||
                                           load == ExteriorLoad::AlgebraicVelocityOutput;
                    const bool differential = load == ExteriorLoad::DifferentialVelocityOutput;
                    const auto model = aux::model("wall_datum_model", [=](ModelFacade& m) {
                        if (packed != PackedOutput::None)
                            (void)m.optionalInput("offset", 0., 2);
                        const auto measurement = m.input("measurement");
                        const auto other_measurement = m.input("other_measurement");
                        if (algebraic) {
                            const auto z = m.state("datum_state", AuxiliaryVariableKind::Algebraic);
                            m << alg(z) == z - measurement;
                            m << out("datum") == z;
                        } else if (differential) {
                            const auto z = m.state("datum_state");
                            const auto memory = m.state("memory");
                            const auto unused = m.state("other_state");
                            m << ddt(z) == measurement + memory - 2. * z;
                            m << ddt(memory) == z - memory;
                            m << ddt(unused) == other_measurement - unused;
                            m << out("unused_state") == unused;
                            m << out("datum") == z;
                        } else {
                            const auto memory = m.state("memory");
                            m << ddt(memory) == FormExpr::constant(0.);
                            m << out("datum") == measurement;
                        }
                        m << out("unused_pressure") == other_measurement;
                    });
                    const auto instance = system.deploy(use(model).name("wall_datum").global()
                        .partitioned("BackwardEuler")
                        .bind("measurement", pressure_output ? "wet_wall_pressure" : "velocity_ambient_pressure")
                        .bind("other_measurement", pressure_output && packed == PackedOutput::Bound
                            ? "velocity_ambient_pressure" : "wet_wall_pressure")
                        .initialize(differential ? std::vector<FE::Real>{applied_pressure, applied_pressure, 0.}
                                                 : std::vector<FE::Real>{0.}));
                    const auto named = instance.output("datum");
                    auto datum = named;
                    if (packed == PackedOutput::Bound || packed == PackedOutput::BoundAndNamed) {
                        const auto id = system.auxiliaryOutputIdOf("wall_datum", "datum");
                        datum = FormExpr::auxiliaryOutputRef(static_cast<std::uint32_t>(id));
                        if (packed == PackedOutput::BoundAndNamed)
                            datum = datum + named - applied_pressure;
                    }
                    free_surface.external_pressure = algebraic ? datum + ux : datum;
                } else if (derived_pressure_reduction) {
                    const auto slot = system.auxiliaryInputRegistry().slotOf("wet_wall_pressure");
                    (void)system.derivedInput("pressure_ambient", FormExpr::auxiliaryInputRef(static_cast<std::uint32_t>(slot)),
                                              refresh);
                    system.auxiliaryInputRegistry().addDependency("pressure_ambient", "wet_wall_pressure");
                    free_surface.external_pressure = FormExpr::auxiliaryInput("pressure_ambient");
                } else if (pressure_reduction) {
                    free_surface.external_pressure = FormExpr::auxiliaryInput("wet_wall_pressure");
                } else {
                    system.registerBoundaryIntegralInput("wet_wall_velocity", FE::forms::frozen(ux),
                        vertical_wall, FE::forms::BoundaryFunctional::Reduction::Average, refresh);
                    (void)system.derivedInput("velocity_ambient_pressure",
                        applied_pressure + FormExpr::auxiliaryInput("wet_wall_velocity"), refresh);
                    free_surface.external_pressure = FormExpr::auxiliaryInput("velocity_ambient_pressure");
                }
            } else {
                (void)system.derivedInput("exterior_datum", FormExpr::auxiliaryInput("wall_datum"), refresh);
                if (cyclic_dependency)
                    (void)system.derivedInput("wall_datum", FormExpr::auxiliaryInput("exterior_datum"), refresh);
                free_surface.external_pressure = FormExpr::auxiliaryInput("exterior_datum");
            }
        }
        if (frozen_exterior || load == ExteriorLoad::SpaceTimeLaw) {
            const auto body = frozen_exterior
                ? FE::forms::frozen(pressure)
                : applied_pressure + (FE::forms::FormExpr::time() - dt) * FE::forms::component(x, 0);
            using Kind = FE::forms::Value<FE::Real>::Kind;
            const auto law = FE::forms::law("carried_exterior_load", Kind::Scalar, Kind::Scalar,
                [body](const FE::forms::FormExpr&, int) { return body; });
            free_surface.external_pressure = law(FE::forms::FormExpr::constant(0.));
        }
        if (pressure_body_force) {
            // The stationary physical triangle has centroid (-1/48, 5/24)
            // and position covariance inverse [[384, 384], [384, 672]].
            // This force cancels the full P1 pressure work on the wedge.
            const auto dx = FE::forms::component(x, 0) + 1./48.;
            const auto dy = FE::forms::component(x, 1) - 5./24.;
            const auto scale = -(pressure - applied_pressure) / physics.density;
            physics.enable_convection = false;
            physics.has_body_force_spacetime = true;
            physics.body_force_spacetime = {scale * (384.*dx + 384.*dy), scale * (384.*dx + 672.*dy), 0.};
        }
        if (pressure_natural_traction)
            physics.traction_neumann.push_back({.boundary_marker=vertical_wall, .traction={0., pressure, 0.}});
        if (pressure_robin_traction)
            physics.traction_robin.push_back({.boundary_marker=vertical_wall, .alpha=1., .rhs={0., pressure, 0.}});
        if (pressure_viscosity) {
            using Kind = FE::forms::Value<FE::Real>::Kind;
            const auto deviation = FE::forms::frozen(pressure) - applied_pressure;
            physics.viscosity_model = FE::forms::law("pressure_viscosity", Kind::Scalar, Kind::Scalar,
                [deviation](const FE::forms::FormExpr&, int) { return .02 + deviation * deviation; }).model();
        }
    }
    free_surface.cut_cell_stabilization.enabled = true;
    free_surface.carry_material_interface = true;
    physics.free_surface.push_back(free_surface);
    if (verdicts)
        system.addGlobalKernel(physics.operator_tag, std::make_shared<CertificateVerdictComparison>(*verdicts));
    try {
        ns::IncompressibleNavierStokesVMSModule(vector, scalar, physics).registerOn(system);
    } catch (const std::invalid_argument& error) {
        if (cyclic_model || opaque_model) {
            const auto reason = cyclic_model ? "cyclic auxiliary state" : "cannot establish pressure independence";
            EXPECT_NE(std::string_view(error.what()).find(reason), std::string_view::npos) << error.what();
            return;
        }
        if (missing_dependency || cyclic_dependency) {
            EXPECT_NE(std::string_view(error.what()).find(missing_dependency ? "unresolved auxiliary input" :
                                                                             "cyclic auxiliary input"),
                      std::string_view::npos) << error.what();
            return;
        }
        ASSERT_TRUE(pressure_dependent_load) << error.what();
        if (pressure_output || lowered_pressure_output)
            EXPECT_NE(std::string_view(error.what()).find("wet_wall_pressure"), std::string_view::npos) << error.what();
        if (!pressure_viscosity) EXPECT_FALSE(system.hasOperator("equations"));
        std::string_view subject = "exterior pressure";
        if (pressure_body_force) subject = "body force";
        if (pressure_natural_traction) subject = "natural traction";
        if (pressure_robin_traction) subject = "Robin traction";
        if (pressure_viscosity) subject = "residual coefficient";
        const auto reason = std::string(subject) + " reads the current liquid pressure";
        EXPECT_NE(std::string_view(error.what()).find(reason), std::string_view::npos) << error.what();
        return;
    }
    if (missing_dependency || cyclic_dependency || cyclic_model || opaque_model) {
        ADD_FAILURE() << "the exterior pressure certificate accepted an unresolved auxiliary dependency graph";
        return;
    }
    if (walls == WettedWalls::SingleNormal) {
        system.addSystemConstraint(std::make_unique<FE::constraints::NormalComponentConstraint>(
            system.findFieldByName("u"), std::vector<int>{vertical_wall}));
    }
    if (retry || affine_datum) {
        system.addSystemConstraint(std::make_unique<CandidateConstraint>(
            [&](const auto& candidate, auto& constraints) {
                if (wedge_rows.empty()) return;
                const auto& owned = candidate.dofHandler().getPartition().locallyOwned();
                if (affine_datum) {
                    const auto p0 = candidate.fieldDofOffset(candidate.findFieldByName("p"));
                    const auto slave = p0 + static_cast<FE::GlobalIndex>(wedge_rows[0]);
                    const auto master = p0 + static_cast<FE::GlobalIndex>(wedge_rows[1]);
                    if (owned.contains(slave)) {
                        constraints.addLine(slave);
                        constraints.addEntry(slave, master, .25);
                        constraints.setInhomogeneity(slave, .75 * applied_pressure);
                    }
                }
                if (clamp) {
                    const auto u0 = candidate.fieldDofOffset(candidate.findFieldByName("u"));
                    for (const auto scalar : wedge_rows) {
                        for (int axis = 0; axis < 2; ++axis) {
                            const auto row = u0 + 2 * static_cast<FE::GlobalIndex>(scalar) + axis;
                            if (owned.contains(row) && !constraints.isConstrained(row))
                                constraints.addDirichlet(row, 0.);
                        }
                    }
                }
            }));
    }
    system.setup();
    if (uses_model) system.finalizeAuxiliaryLayout();
    std::vector<FE::Real> phi_vertices(mesh->n_vertices());
    for (std::size_t i = 0; i < phi_vertices.size(); ++i) {
        const auto x = mesh->get_vertex_coords(static_cast<index_t>(i));
        const auto [ax, ay] = to_chart(x[0], x[1]);
        phi_vertices[i] = ax + ay - .2;
    }
    std::vector<FE::Real> phi_coefficients(system.fieldDofHandler(phi).getNumDofs());
    (void)system.projectMeshVertexValuesToFieldCoefficients(phi, phi_vertices, 1, phi_coefficients);
    system.setPrescribedFieldCoefficients(phi, phi_coefficients);
    (void)geometry.refresh();
    auto request = system.cutIntegrationContext()->levelSetGeometrySnapshots().front()->interfaceDomain().request();
    ++request.source.value_revision;
    std::vector<FE::interfaces::PlanarMaterialTriangle> drops(single_wedge ? 1u : 2u);
    for (std::size_t k = 0; k < drops.size(); ++k) {
        auto& t = drops[k];
        t.source_parent_global_id = 0;
        t.source_region = 1 + k;
        const double x = k == 0 ? .05 : (single_parent ? .45 : .5);
        const double y = k == 0 ? .05 : (walls == WettedWalls::SingleNormal || single_parent ? .25 : .3);
        const double edge = walls == WettedWalls::SingleNormal ? .25 : .2;
        t.source_coordinates = t.departure = {{{x,y,0}, {x+edge,y,0}, {x,y+edge,0}}};
        t.arrival = t.departure;
        for (auto& point : t.arrival) point[0] += k * dt;
        t.interface_edges = {10 + 3*k, 11 + 3*k, 12 + 3*k};
        if (separate_parent_drop && k == 1) {
            // Give each rank a liquid component and a single trace per
            // parent. The physical boundary reduction integrates cell 0.
            t.source_parent_global_id = 1;
            t.departure = t.arrival = {{{.625,.625,0}, {.875,.625,0}, {.625,.875,0}}};
            t.source_coordinates = {{{.25,.375,0}, {.5,.125,0}, {.5,.375,0}}};
        }
    }
    if (walls != WettedWalls::None) {
        drops[0].source_coordinates = drops[0].departure = drops[0].arrival =
            {{{0,0,0}, {.2,0,0}, {0,.2,0}}};
        drops[0].interface_edges = {0, 11, 0};
        if (walls == WettedWalls::SingleNormal) {
            drops[0].source_coordinates = drops[0].departure = drops[0].arrival =
                {{{0,.125,0}, {.25,.125,0}, {0,.375,0}}};
            drops[0].interface_edges[0] = 10;
        }
    }
    for (auto& drop : drops) {
        for (auto* points : {&drop.departure, &drop.arrival}) {
            for (auto& point : *points) {
                const auto [x, y] = shear(point[0], point[1]);
                point = {x,y,0.};
            }
        }
    }
    std::vector<FE::interfaces::PlanarMaterialTriangle> owned_drops;
    system.meshAccess().forEachOwnedCell([&](FE::GlobalIndex cell) {
        const auto parent = system.meshAccess().getCellGlobalId(cell);
        for (const auto& drop : drops)
            if (drop.source_parent_global_id == parent) owned_drops.push_back(drop);
    });
    const auto cut = std::make_shared<FE::interfaces::PlanarMaterialCut>(
        FE::systems::buildDistributedPlanarMaterialCut(request, system.meshAccess(), owned_drops, comm));
    geometry.service()->setMaterialSource("drops", cut);
    (void)geometry.refresh();
    auto background = std::make_shared<FE::dofs::DofMap>(system.meshAccess().numCells(), 0, 0);
    for (FE::GlobalIndex cell = 0; cell < system.meshAccess().numCells(); ++cell)
        background->setCellDofs(cell, std::span<const FE::GlobalIndex>{});
    background->finalize();
    auto other_fields = std::make_shared<FE::assembly::CutFieldDofMaps>();
    other_fields->addField(background, {});
    auto frozen = std::make_shared<FE::assembly::CutIntegrationContext>(*system.cutIntegrationContext());
    frozen->setFieldDofMaps(other_fields);
    system.setCutIntegrationContext(frozen);
    auto stage = FE::systems::preparePlanarMaterialStage(system, *cut, dt, dt);
    EXPECT_TRUE(stage.context->fieldDofMaps()->contains(background.get()));
    system.setCutIntegrationContext(stage.context);
    stage = FE::systems::preparePlanarMaterialStage(system, *cut, dt, dt);
    EXPECT_TRUE(stage.context->fieldDofMaps()->contains(background.get()));
    system.setCutIntegrationContext(stage.context);
    if (retry || affine_datum || cancels_pressure_work || velocity_output || dam_grid) {
        for (const auto& piece : cut->overlaps) {
            if (piece.source_region != 1) continue;
            const auto& rows = stage.layout->volumeRows(
                system.meshAccess().getCellGlobalId(piece.target_parent), piece.target_region);
            wedge_rows.insert(wedge_rows.end(), rows.begin(), rows.end());
        }
        wedge_rows = FE::systems::collectiveIndexUnion(std::move(wedge_rows), stage.layout->numRows(),
                                                       comm, "stationary wedge support");
        ASSERT_EQ(wedge_rows.size(), 3u);
    }
    if (walls == WettedWalls::ClampedCorner) {
        // The free edge has length sqrt(.08), but its pressure work vanishes
        // after the two walls clamp all three velocity basis nodes.
        FE::Real wedge_interface = 0.;
        for (const auto& segment : cut->domain.fragments()) {
            if (system.meshAccess().isOwnedCell(segment.parent_cell) &&
                std::any_of(cut->overlaps.begin(), cut->overlaps.end(), [&](const auto& overlap) {
                    return overlap.source_region == 1 && segment.volume_incidence &&
                           overlap.target_region == segment.volume_incidence->negative;
                }))
                wedge_interface += segment.measure;
        }
        EXPECT_NEAR(FE::systems::collectiveSumDouble(wedge_interface, comm), std::sqrt(.08), 1.e-12);
        try {
            system.setup();
            if (!comm.isParallel()) {
                const auto wedge = std::find_if(cut->overlaps.begin(), cut->overlaps.end(),
                    [](const auto& overlap) { return overlap.source_region == 1; });
                ASSERT_NE(wedge, cut->overlaps.end());
                const auto& rows = stage.layout->volumeRows(0, wedge->target_region);
                const std::vector<std::size_t> support(rows.begin(), rows.end());
                checkPressureShift(system, support, std::nullopt, 0., dt, applied_pressure);
            }
            ADD_FAILURE() << "the clamped wet wedge was certified by the detached drop";
        } catch (const std::runtime_error& e) {
            EXPECT_FALSE(system.isSetup());
            const std::string_view diagnostic(e.what());
            EXPECT_NE(diagnostic.find("wet component at pressure support row"), std::string_view::npos) << e.what();
            EXPECT_NE(diagnostic.find("zero work on all admissible test directions"), std::string_view::npos) << e.what();
        }
        return;
    }
    system.setup();
    ASSERT_EQ(stage.layout->numRows(), single_wedge ? 3 : (separate_parent_drop ? 6 : 7));
    if (uses_reduction) {
        EXPECT_FALSE(system.hasBorderedGlobalFields());
        EXPECT_EQ(system.fieldMap().totalDofs(), system.dofHandler().getNumDofs());
    }
    if (packed != PackedOutput::None)
        ASSERT_EQ(system.dofHandler().getNumDofs(), 9); // six velocity rows and three pressure rows
    if (pressure_dependent_load) {
        if (!comm.isParallel() && cancels_pressure_work)
            checkPressureShift(system, wedge_rows, std::nullopt, 0., dt, applied_pressure,
                               frozen_exterior || pressure_reduction || pressure_output || lowered_pressure_output,
                               uses_reduction);
        ADD_FAILURE() << "a pressure-dependent residual coefficient was certified";
        return;
    }
    if ((velocity_output && !comm.isParallel()) || dam_grid) {
        const auto u0 = system.fieldDofOffset(system.findFieldByName("u"));
        for (const auto row : wedge_rows) {
            if (stage.layout->key(row).vertex_global_id != 1) continue;
            checkPressureShift(system, wedge_rows, u0 + 2 * static_cast<FE::GlobalIndex>(row),
                               -1./32., dt, dam_grid ? 0. : applied_pressure, false, velocity_output, !dam_grid);
            return;
        }
        FAIL() << "the sheared wedge must have a free velocity row";
    }
    if (add_ordinary_field) {
        ASSERT_EQ(system.dofHandler().getEntityDofMap(), nullptr);
        std::map<int, FE::gauge::GaugeStatus> statuses;
        for (const auto& mode : system.gaugeRegistry().resolvedModes())
            if (mode.candidate.field == ordinary)
                statuses.emplace(mode.candidate.region, mode.status);
        EXPECT_EQ(statuses, (std::map<int, FE::gauge::GaugeStatus>{
            {0, FE::gauge::GaugeStatus::Anchored}, {1, FE::gauge::GaugeStatus::ExactNullspace}}));
        return;
    }
    if (walls == WettedWalls::None) ASSERT_EQ(system.constraints().numConstraints(), 0u);
    const auto u = system.findFieldByName("u"), p = system.findFieldByName("p");
    const auto u_field = system.fieldMap().getFieldIndex(system.fieldRecord(u).name);
    const auto p_field = system.fieldMap().getFieldIndex(system.fieldRecord(p).name);
    const auto u_row = [&](FE::GlobalIndex row, int axis) {
        return system.fieldMap().componentToGlobal(u_field, axis, row);
    };
    const auto p_row = [&](FE::GlobalIndex row) {
        return system.fieldMap().componentToGlobal(p_field, 0, row);
    };
    auto kind = FE::backends::BackendKind::Eigen;
    FE::backends::BackendFactory::CreateOptions backend_options;
    FE::backends::SolverOptions lin;
    lin.method = FE::backends::SolverMethod::Direct;
#if FE_HAS_MPI && defined(FE_HAS_FSILS)
    if (comm.isParallel()) {
        kind = FE::backends::BackendKind::FSILS;
        backend_options.mpi_comm = comm.native();
        backend_options.dof_permutation = system.dofPermutation();
        lin.method = FE::backends::SolverMethod::GMRES;
        lin.preconditioner = FE::backends::PreconditionerType::RowColumnScaling;
        lin.rel_tol = 1.e-12;
        lin.krylov_dim = 30;
    }
#endif
    const auto factory = FE::backends::BackendFactory::create(kind, backend_options);
    if (comm.isParallel()) {
        const auto* pattern = system.distributedSparsityIfAvailable("equations");
        ASSERT_NE(pattern, nullptr);
        (void)factory->createMatrix(*pattern);
    }
    if (retry) {
        checkConstraintRollback(system, *factory, comm, stage.context, wedge_rows, clamp, dt, applied_pressure);
        return;
    }
    auto linear = factory->createLinearSolver(lin);
    auto history = ts::TimeHistory::allocate(*factory, system.dofHandler().getNumDofs());
    // The two components share background vertices. Recover which rows
    // belong to the translating component by its material provenance.
    std::vector<std::size_t> translating;
    for (const auto& piece : cut->overlaps) {
        if (piece.source_region == 2) {
            const auto& rows = stage.layout->volumeRows(
                system.meshAccess().getCellGlobalId(piece.target_parent), piece.target_region);
            translating.insert(translating.end(), rows.begin(), rows.end());
        }
    }
    translating = FE::systems::collectiveIndexUnion(std::move(translating), stage.layout->numRows(),
                                                     comm, "translating droplet support");
    ASSERT_EQ(translating.size(), single_wedge ? 0u : (separate_parent_drop ? 3u : 4u));
    if (!comm.isParallel() && walls == WettedWalls::SingleNormal) {
        std::vector<std::size_t> wedge;
        FE::GlobalIndex free_row = -1;
        bool found_affine_normal = false;
        for (FE::GlobalIndex row = 0; row < stage.layout->numRows(); ++row) {
            if (std::binary_search(translating.begin(), translating.end(), row)) continue;
            wedge.push_back(static_cast<std::size_t>(row));
            const auto vertex = stage.layout->key(row).vertex_global_id;
            if (vertex == 1) free_row = u_row(row, 0);
            if (vertex == 0) {
                const auto line = system.constraints().getConstraint(u_row(row, 0));
                ASSERT_TRUE(line);
                ASSERT_EQ(line->entries.size(), 1u);
                EXPECT_EQ(line->entries.front().master_dof, u_row(row, 1));
                EXPECT_NEAR(line->entries.front().weight, -.5, 1.e-12);
                found_affine_normal = true;
            }
        }
        ASSERT_TRUE(found_affine_normal);
        ASSERT_GE(free_row, 0);
        // The free x test at background vertex (1,0) has div(v) = 1
        // on the sheared wedge of area 1/32.
        checkPressureShift(system, wedge, free_row, -1./32., dt, applied_pressure, false, velocity_reduction);
    }
    std::vector<FE::Real> initial(system.dofHandler().getNumDofs(), 0.);
    for (FE::GlobalIndex row = 0; row < stage.layout->numRows(); ++row) {
        const auto vertex = stage.layout->key(row).vertex_global_id;
        const auto translating_speed = std::binary_search(translating.begin(), translating.end(), row) ? 1. : 0.;
        if (walls != WettedWalls::None) continue;
        initial.at(u_row(row, 0)) = translating_speed - omega * (coordinates.at(2 * vertex + 1) - .2);
        initial.at(u_row(row, 1)) = omega * (coordinates.at(2 * vertex) - .25);
    }
    FE::systems::assignFeOrderedVectorCollectively(history.u(), initial, comm);
    for (int k = 1; k <= history.historyDepth(); ++k) history.uPrevK(k).copyFrom(history.u());
    history.primeDtHistory(dt);
    auto integrator = std::make_shared<FE::systems::BackwardDifferenceIntegrator>();
    FE::systems::TransientSystem transient(system, integrator);
    ts::TimeLoopOptions options;
    options.dt = options.t_end = dt;
    options.max_steps = 1;
    options.newton.abs_tolerance = 1.e-12;
    options.newton.rel_tolerance = 1.e-11;
    options.newton.residual_op = options.newton.jacobian_op = "equations";
    const auto report = ts::TimeLoop(options).run(transient, *factory, *linear, history);
    ASSERT_TRUE(report.success) << report.message;
    ASSERT_EQ(report.steps_taken, 1);
    const auto endpoint = FE::systems::captureFeOrderedVectorCollectively(history.uPrev(), comm);
    for (FE::GlobalIndex row = 0; row < stage.layout->numRows(); ++row) {
        const bool driven = walls == WettedWalls::None;
        EXPECT_NEAR(endpoint.at(u_row(row, 0)), initial.at(u_row(row, 0)) + (driven ? ax*dt : 0.), 1.e-9);
        EXPECT_NEAR(endpoint.at(u_row(row, 1)), initial.at(u_row(row, 1)) + (driven ? ay*dt : 0.), 1.e-9);
        EXPECT_NEAR(endpoint.at(p_row(row)), applied_pressure, 1.e-9);
    }

    auto transaction = geometry.service()->beginTransaction();
    const auto next = geometry.service()->stageMaterialDisplacement(
        *cut, [](const auto&) { return FE::interfaces::PlanarTriangleCoordinates{}; });
    (void)geometry.refresh();
    const auto rebound = FE::systems::preparePlanarMaterialStage(system, *next, dt, dt);
    system.setCutIntegrationContext(rebound.context);
    EXPECT_TRUE(system.rebindCutFieldLayout());
    EXPECT_EQ(rebound.layout->numRows(), stage.layout->numRows());
    transaction->rollback();
    EXPECT_EQ(system.cutIntegrationContext(), stage.context.get());
    EXPECT_TRUE(system.cutIntegrationContext()->fieldDofMaps()->contains(background.get()));
    EXPECT_FALSE(system.rebindCutFieldLayout());
}

TEST(PlanarMaterialFlow, NativeNewtonSolvesVelocityAndAbsolutePressureInTwoIndependentDrops)
{
    checkNativeNewton({});
}

TEST(PlanarMaterialFlow, RejectsUnboundRegionalBoundaryDataBeforeRegisteringFields)
{
    const CellShape tri{CellFamily::Triangle, 3, 1};
    auto base = std::make_shared<MeshBase>();
    base->build_from_arrays(2, {0., 0., 1., 0., 0., 1.}, {0, 3}, {0, 1, 2}, {tri});
    base->finalize();
    const auto mesh = create_mesh(base);
    const auto scalar = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
    const auto vector = std::make_shared<FE::spaces::ProductSpace>(scalar, 2);
    for (const std::string reason : {"weak velocity", "node pressure", "one carried liquid"}) {
        SCOPED_TRACE(reason);
        FE::systems::FESystem system(mesh);
        system.addField({.name="phi", .space=scalar, .source_kind=FE::systems::FieldSourceKind::PrescribedData});
        ns::IncompressibleNavierStokesVMSOptions options;
        ns::FreeSurfaceBoundary bc;
        bc.implementation = ns::FreeSurfaceImplementation::UnfittedLevelSet;
        bc.interface_marker = 27891;
        bc.level_set_field_name = "phi";
        bc.generated_interface_domain_id = "drops";
        bc.active_domain = ns::FreeSurfaceActiveDomain::LevelSetNegative;
        bc.carry_material_interface = true;
        options.free_surface.push_back(bc);
        if (reason == "weak velocity")
            options.velocity_dirichlet_weak.push_back({.boundary_marker=7});
        else if (reason == "node pressure")
            options.node_pressure_constraints.values.push_back({.node_id=0});
        else
            system.attachment<FE::systems::PlanarMaterialRegion>().generated_domain_id = "first";
        const auto manifest = system.constraintManifestLines();
        const ns::IncompressibleNavierStokesVMSModule module(vector, scalar, options);
        try {
            module.registerOn(system);
            ADD_FAILURE() << "accepted " << reason;
        } catch (const std::invalid_argument& error) {
            EXPECT_NE(std::string(error.what()).find(reason), std::string::npos) << error.what();
        }
        EXPECT_EQ(system.findFieldByName(options.velocity_field_name), FE::INVALID_FIELD_ID);
        EXPECT_EQ(system.findFieldByName(options.pressure_field_name), FE::INVALID_FIELD_ID);
        EXPECT_EQ(system.constraintManifestLines(), manifest);
        if (reason == "one carried liquid")
            EXPECT_EQ(system.findAttachment<FE::systems::PlanarMaterialRegion>()->generated_domain_id, "first");
    }
}

TEST(PlanarMaterialFlow, RejectsTheClampedWetWedgeDespiteTheDetachedDrop)
{
    checkNativeNewton({}, WettedWalls::ClampedCorner);
}

TEST(PlanarMaterialFlow, PrescribedPressureFixesTheClampedWetWedge)
{
    checkNativeNewton({}, WettedWalls::ClampedCornerWithPressure);
}

TEST(PlanarMaterialFlow, WallNormalConstraintLeavesFreeSurfacePressureWork)
{
    checkNativeNewton({}, WettedWalls::SingleNormal);
}

TEST(PlanarMaterialFlow, RejectsExteriorPressureThatReadsLiquidPressure)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::Pressure);
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::PressureAndVelocity);
}

TEST(PlanarMaterialFlow, VelocityDependentExteriorLoadRetainsAbsolutePressure)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::Velocity);
}

TEST(PlanarMaterialFlow, RejectsFrozenPressureCapturedByExteriorScalarLaw)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::CapturedFrozenPressure);
}

TEST(PlanarMaterialFlow, RejectsExteriorPressureFromCurrentWallPressureReduction)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::PressureReduction);
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::DerivedPressureReduction);
}

TEST(PlanarMaterialFlow, DerivedVelocityReductionRetainsAbsolutePressure)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::VelocityReduction);
}

TEST(PlanarMaterialFlow, RejectsCurrentPressureThroughDeployedOutputs)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::PressureOutput);
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::AlgebraicPressureOutput);
}

TEST(PlanarMaterialFlow, VelocityFedOutputsRetainAbsolutePressure)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::VelocityOutput);
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::AlgebraicVelocityOutput);
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::DifferentialVelocityOutput);
}

TEST(PlanarMaterialFlow, BoundVelocityOutputsRetainPressureWorkAfterVectorPort)
{
    for (const auto load : {ExteriorLoad::VelocityOutput, ExteriorLoad::AlgebraicVelocityOutput}) {
        SCOPED_TRACE(load == ExteriorLoad::VelocityOutput ? "direct output" : "algebraic state output");
        checkNativeNewton({}, WettedWalls::SingleNormal, false, load, {.packed=PackedOutput::Bound});
    }
}

TEST(PlanarMaterialFlow, BoundPressureOutputsRejectCurrentPressureAfterVectorPort)
{
    for (const auto load : {ExteriorLoad::PressureOutput, ExteriorLoad::AlgebraicPressureOutput}) {
        SCOPED_TRACE(load == ExteriorLoad::PressureOutput ? "direct output" : "algebraic state output");
        checkNativeNewton({}, WettedWalls::SingleNormal, false, load, {.packed=PackedOutput::Bound});
    }
}

TEST(PlanarMaterialFlow, NamedOutputLoweringReadsPressureAfterVectorPort)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::VelocityOutput, {.packed=PackedOutput::Named});
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::VelocityOutput, {.packed=PackedOutput::BoundAndNamed});
}

TEST(PlanarMaterialFlow, RejectsOpaqueAndCyclicDeployedOutputDependencies)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::OpaqueOutput);
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::CyclicStateOutput);
}

TEST(PlanarMaterialFlow, ProductionDamGridCoefficientsRetainAbsolutePressure)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::DamGrid);
}

TEST(PlanarMaterialFlow, RejectsUnresolvedExteriorPressureAuxiliaryDependencies)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::MissingAuxiliaryDependency);
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::CyclicAuxiliaryDependency);
}

TEST(PlanarMaterialFlow, RejectsBodyForceThatCancelsPressureWork)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::PressureBodyForce);
}

TEST(PlanarMaterialFlow, RejectsPressureReadsInBoundaryTractionAndViscosity)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::PressureNaturalTraction);
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::PressureRobinTraction);
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::PressureViscosity);
}

TEST(PlanarMaterialFlow, SpaceTimeExteriorScalarLawRetainsAbsolutePressure)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::SpaceTimeLaw);
}

TEST(PlanarMaterialFlow, AffinePressureDatumFixesTheClampedWetWedge)
{
    checkNativeNewton({}, WettedWalls::ClampedCornerWithAffinePressure);
}

TEST(PlanarMaterialFlow, RetriedConstraintLayoutRechecksPressureWork)
{
    checkNativeNewton({}, WettedWalls::SingleNormal, false, ExteriorLoad::Constant, {.retry=true});
}

TEST(PlanarMaterialFlow, OrdinaryGaugeUsesPhysicalRegionsAlongsideRestrictedFields)
{
    checkNativeNewton({}, WettedWalls::None, true);
}

/// One fixture of the identical-verdict test and whether some certification of
/// it refuses.
struct CertificateCase {
    const char* name;
    WettedWalls walls;
    bool ordinary_field;
    ExteriorLoad load;
    FlowCaseOptions options;
    bool refuses;
};

/// M-OD5 (b): at every certification of every case, the FE certificate gives
/// the outcome of the Triangle3 kernel it replaced (the same verdict, the same
/// failing component and the same text), and the module's kernel keeps the
/// kernel's manifest label.
void checkCertificateVerdicts(const FE::systems::CollectiveCommunicator& comm, std::vector<CertificateCase> cases)
{
    const std::string label = " type=svmp::Physics::formulations::navier_stokes::free_surface::(anonymous namespace)::"
                              "PlanarMaterialPressureWork name=PlanarMaterialPressureWork:27891";
    for (auto& c : cases) {
        SCOPED_TRACE(c.name);
        CertificateComparisons record;
        c.options.verdicts = &record;
        checkNativeNewton(comm, c.walls, c.ordinary_field, c.load, c.options);
        std::cout << "[ certificate verdicts rank " << comm.rank() << " ] " << c.name << ": compared="
                  << record.compared << " refused=" << record.refused << std::endl;
        EXPECT_GT(record.compared, 0);
        EXPECT_EQ(record.refused > 0, c.refuses);
        EXPECT_EQ(std::count_if(record.manifest.begin(), record.manifest.end(), [&](const std::string& line) {
            return line.size() > label.size() && line.compare(line.size() - label.size(), label.size(), label) == 0;
        }), 1);
    }
}

TEST(PlanarMaterialFlow, ConstantModeWorkCertificateMatchesTheTriangleKernelOnEveryFixture)
{
    using Load = ExteriorLoad;
    using Walls = WettedWalls;
    checkCertificateVerdicts({}, {
        {"two drops", Walls::None, false, Load::Constant, {}, false},
        {"clamped wedge", Walls::ClampedCorner, false, Load::Constant, {}, true},
        {"prescribed pressure", Walls::ClampedCornerWithPressure, false, Load::Constant, {}, false},
        {"affine pressure datum", Walls::ClampedCornerWithAffinePressure, false, Load::Constant, {}, false},
        {"wall normal", Walls::SingleNormal, false, Load::Constant, {}, false},
        {"retried constraint layout", Walls::SingleNormal, false, Load::Constant, {.retry = true}, true},
        {"velocity load", Walls::SingleNormal, false, Load::Velocity, {}, false},
        {"velocity reduction", Walls::SingleNormal, false, Load::VelocityReduction, {}, false},
        {"velocity output", Walls::SingleNormal, false, Load::VelocityOutput, {}, false},
        {"algebraic velocity output", Walls::SingleNormal, false, Load::AlgebraicVelocityOutput, {}, false},
        {"differential velocity output", Walls::SingleNormal, false, Load::DifferentialVelocityOutput, {}, false},
        {"bound velocity output", Walls::SingleNormal, false, Load::VelocityOutput,
         {.packed = PackedOutput::Bound}, false},
        {"bound algebraic velocity output", Walls::SingleNormal, false, Load::AlgebraicVelocityOutput,
         {.packed = PackedOutput::Bound}, false},
        {"space-time law", Walls::SingleNormal, false, Load::SpaceTimeLaw, {}, false},
        {"dam grid", Walls::SingleNormal, false, Load::DamGrid, {}, false},
        {"ordinary gauge", Walls::None, true, Load::Constant, {}, false}});
}

#if FE_HAS_MPI && defined(FE_HAS_FSILS)
TEST(PlanarMaterialFlowMPI, NativeNewtonSolvesAcrossTwoWetCellOwners)
{
    const FE::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "requires two cell owners";
    checkNativeNewton(comm);
}

TEST(PlanarMaterialFlowMPI, WallNormalConstraintLeavesFreeSurfacePressureWork)
{
    const FE::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "requires two cell owners";
    checkNativeNewton(comm, WettedWalls::SingleNormal);
}

TEST(PlanarMaterialFlowMPI, ResolvesExteriorLoadDependenciesOnBothRanks)
{
    const FE::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "requires two cell owners";
    checkNativeNewton(comm, WettedWalls::SingleNormal, false, ExteriorLoad::Pressure);
    checkNativeNewton(comm, WettedWalls::SingleNormal, false, ExteriorLoad::PressureAndVelocity);
    checkNativeNewton(comm, WettedWalls::SingleNormal, false, ExteriorLoad::Velocity);
}

TEST(PlanarMaterialFlowMPI, AffinePressureDatumFixesTheClampedWetWedge)
{
    const FE::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "requires two cell owners";
    checkNativeNewton(comm, WettedWalls::ClampedCornerWithAffinePressure);
}

TEST(PlanarMaterialFlowMPI, RejectsPressureDependentScalarLawAndBodyForce)
{
    const FE::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "requires two cell owners";
    checkNativeNewton(comm, WettedWalls::SingleNormal, false, ExteriorLoad::CapturedFrozenPressure);
    checkNativeNewton(comm, WettedWalls::SingleNormal, false, ExteriorLoad::PressureBodyForce);
    checkNativeNewton(comm, WettedWalls::SingleNormal, false, ExteriorLoad::SpaceTimeLaw);
}

TEST(PlanarMaterialFlowMPI, ResolvesExteriorPressureAuxiliaryDependenciesOnBothRanks)
{
    const FE::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2) GTEST_SKIP() << "two parent owners";
    checkNativeNewton(comm, WettedWalls::SingleNormal, false, ExteriorLoad::PressureReduction);
    checkNativeNewton(comm, WettedWalls::SingleNormal, false, ExteriorLoad::VelocityReduction);
}

TEST(PlanarMaterialFlowMPI, ResolvesDeployedExteriorPressureDependenciesOnBothRanks)
{
    const FE::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2) GTEST_SKIP() << "two parent owners";
    checkNativeNewton(comm, WettedWalls::SingleNormal, false, ExteriorLoad::PressureOutput);
    checkNativeNewton(comm, WettedWalls::SingleNormal, false, ExteriorLoad::AlgebraicPressureOutput);
    checkNativeNewton(comm, WettedWalls::SingleNormal, false, ExteriorLoad::VelocityOutput);
}

TEST(PlanarMaterialFlowMPI, RetriedConstraintLayoutRechecksPressureWork)
{
    const FE::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "requires two cell owners";
    checkNativeNewton(comm, WettedWalls::SingleNormal, false, ExteriorLoad::Constant, {.retry=true});
}

TEST(PlanarMaterialFlowMPI, RejectsTheClampedWetWedgeCollectively)
{
    const FE::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "requires two cell owners";
    checkNativeNewton(comm, WettedWalls::ClampedCorner);
}

TEST(PlanarMaterialFlowMPI, ConstantModeWorkCertificateMatchesTheTriangleKernelOnEveryRank)
{
    const FE::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "requires two cell owners";
    using Load = ExteriorLoad;
    using Walls = WettedWalls;
    checkCertificateVerdicts(comm, {
        {"two drops across two owners", Walls::None, false, Load::Constant, {}, false},
        {"clamped wedge", Walls::ClampedCorner, false, Load::Constant, {}, true},
        {"affine pressure datum", Walls::ClampedCornerWithAffinePressure, false, Load::Constant, {}, false},
        {"wall normal", Walls::SingleNormal, false, Load::Constant, {}, false},
        {"retried constraint layout", Walls::SingleNormal, false, Load::Constant, {.retry = true}, true},
        {"velocity load", Walls::SingleNormal, false, Load::Velocity, {}, false},
        {"velocity reduction", Walls::SingleNormal, false, Load::VelocityReduction, {}, false},
        {"velocity output", Walls::SingleNormal, false, Load::VelocityOutput, {}, false},
        {"space-time law", Walls::SingleNormal, false, Load::SpaceTimeLaw, {}, false}});
}
#endif
} // namespace
} // namespace svmp::Physics::test
#endif
