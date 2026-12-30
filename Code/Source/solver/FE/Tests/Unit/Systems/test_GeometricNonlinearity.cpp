/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Assembly/GeometricNonlinearityHooks.h"
#include "Assembly/AssemblyKernel.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"
#include "Systems/FESystem.h"
#include "Systems/GeometricNonlinearity.h"
#include "Systems/GeometryTransaction.h"

#include "Mesh/Fields/MeshFields.h"
#include "Mesh/Mesh.h"
#include "Mesh/Motion/MotionFields.h"
#include "Mesh/Topology/CellShape.h"

#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace systems {
namespace test {

namespace {

std::shared_ptr<svmp::Mesh> makeQuadMesh()
{
    auto base = std::make_shared<svmp::MeshBase>(2);
    const std::vector<svmp::real_t> x_ref = {
        0.0, 0.0,
        1.0, 0.0,
        1.0, 1.0,
        0.0, 1.0,
    };
    const std::vector<svmp::offset_t> offsets = {0, 4};
    const std::vector<svmp::index_t> conn = {0, 1, 2, 3};
    const std::vector<svmp::CellShape> shapes = {{svmp::CellFamily::Quad, 4, 1}};
    base->build_from_arrays(2, x_ref, offsets, conn, shapes);
    base->finalize();
    return svmp::create_mesh(std::move(base));
}

} // namespace

TEST(GeometricNonlinearity, TrialUpdatePolicySeparatesGeometryStressAndHistory)
{
    GeometricNonlinearityPolicy policy{};
    policy.enabled = true;
    policy.update_current_coordinates_on_trial = true;
    policy.update_strain_and_stress_on_trial = true;
    policy.history_updates_are_trial_until_commit = true;

    EXPECT_TRUE(shouldUpdateFieldAtPoint(policy,
                                         GeometricNonlinearityStateField::CurrentCoordinates,
                                         GeometricNonlinearityUpdatePoint::TrialIterate));
    EXPECT_TRUE(shouldUpdateFieldAtPoint(policy,
                                         GeometricNonlinearityStateField::Strain,
                                         GeometricNonlinearityUpdatePoint::TrialIterate));
    EXPECT_TRUE(shouldUpdateFieldAtPoint(policy,
                                         GeometricNonlinearityStateField::Stress,
                                         GeometricNonlinearityUpdatePoint::TrialIterate));
    EXPECT_FALSE(shouldUpdateFieldAtPoint(policy,
                                          GeometricNonlinearityStateField::HistoryState,
                                          GeometricNonlinearityUpdatePoint::TrialIterate));
    EXPECT_TRUE(shouldUpdateFieldAtPoint(policy,
                                         GeometricNonlinearityStateField::HistoryState,
                                         GeometricNonlinearityUpdatePoint::AcceptedNonlinearState));
}

TEST(GeometricNonlinearity, LineSearchRejectionRollsBackGeometryAndCoupledState)
{
    GeometricNonlinearityPolicy policy{};
    policy.enabled = true;
    policy.rollback_geometry_on_line_search_reject = true;
    policy.rollback_coupled_state_on_line_search_reject = true;

    GeometricNonlinearityTransactionEvent event{};
    event.geometry_state = GeometryTransactionState::Trial;
    event.line_search_rejected = true;

    EXPECT_TRUE(requiresLineSearchRollback(policy, event));
    EXPECT_TRUE(requiresCoupledStateRollback(policy, event));

    event.geometry_state = GeometryTransactionState::Accepted;
    EXPECT_FALSE(requiresLineSearchRollback(policy, event));
    EXPECT_FALSE(requiresCoupledStateRollback(policy, event));
}

TEST(GeometricNonlinearity, DiagnosticNamesIdentifyUpdatePointsAndStateFields)
{
    EXPECT_STREQ(geometricNonlinearityUpdatePointName(
                     GeometricNonlinearityUpdatePoint::AcceptedTimeStep),
                 "AcceptedTimeStep");
    EXPECT_STREQ(geometricNonlinearityStateFieldName(
                     GeometricNonlinearityStateField::DeformationGradient),
                 "DeformationGradient");
}

TEST(GeometricNonlinearity, AssemblyContributionPolicyRequiresConsistentTangents)
{
    assembly::GeometricNonlinearContributionPolicy policy{};
    policy.kind = assembly::GeometricNonlinearContributionKind::FollowerLoadSensitivity;
    policy.contributes_to_tangent = true;
    policy.tangent_is_consistent = true;
    EXPECT_TRUE(assembly::geometricContributionPolicyIsValid(policy));

    policy.tangent_is_consistent = false;
    EXPECT_FALSE(assembly::geometricContributionPolicyIsValid(policy));

    policy.kind = assembly::GeometricNonlinearContributionKind::MaterialStiffness;
    EXPECT_TRUE(assembly::geometricContributionPolicyIsValid(policy));
    EXPECT_STREQ(assembly::geometricNonlinearContributionKindName(
                     assembly::GeometricNonlinearContributionKind::InitialStressStiffness),
                 "InitialStressStiffness");
}

TEST(GeometricNonlinearity, SameOperatorRevisionsComparesEveryRevisionButTheTransactionState)
{
    OperatorRevisionSnapshot base{};
    base.valid = true;
    base.mesh.valid = true;
    base.mesh.geometry = 1u;
    base.mesh.reference_geometry = 2u;
    base.mesh.current_geometry = 3u;
    base.mesh.reference_rebase = 4u;
    base.mesh.topology = 5u;
    base.mesh.ownership = 6u;
    base.mesh.numbering = 7u;
    base.mesh.field_layout = 8u;
    base.mesh.labels = 9u;
    base.mesh.active_configuration = 10u;
    base.fe_layout = FELayoutRevisionState{11u, 12u, 13u, 14u};
    base.system_layout_key = 15u;
    base.geometry_state = GeometryTransactionState::Committed;
    base.geometry_use = GeometryConfigurationUse::CommittedCurrent;

    EXPECT_TRUE(sameOperatorRevisions(base, base));
    for (const auto state : {GeometryTransactionState::Trial, GeometryTransactionState::Accepted,
                             GeometryTransactionState::RolledBack}) {
        auto other = base;
        other.geometry_state = state;
        EXPECT_TRUE(sameOperatorRevisions(base, other));
        EXPECT_TRUE(decideOperatorInvalidation(base, other).transaction_state_changed);
    }

    using Change = void (*)(OperatorRevisionSnapshot&);
    const std::vector<std::pair<const char*, Change>> changes = {
        {"valid", [](OperatorRevisionSnapshot& s) { s.valid = false; }},
        {"mesh.valid", [](OperatorRevisionSnapshot& s) { s.mesh.valid = false; }},
        {"mesh.geometry", [](OperatorRevisionSnapshot& s) { ++s.mesh.geometry; }},
        {"mesh.reference_geometry", [](OperatorRevisionSnapshot& s) { ++s.mesh.reference_geometry; }},
        {"mesh.current_geometry", [](OperatorRevisionSnapshot& s) { ++s.mesh.current_geometry; }},
        {"mesh.reference_rebase", [](OperatorRevisionSnapshot& s) { ++s.mesh.reference_rebase; }},
        {"mesh.topology", [](OperatorRevisionSnapshot& s) { ++s.mesh.topology; }},
        {"mesh.ownership", [](OperatorRevisionSnapshot& s) { ++s.mesh.ownership; }},
        {"mesh.numbering", [](OperatorRevisionSnapshot& s) { ++s.mesh.numbering; }},
        {"mesh.field_layout", [](OperatorRevisionSnapshot& s) { ++s.mesh.field_layout; }},
        {"mesh.labels", [](OperatorRevisionSnapshot& s) { ++s.mesh.labels; }},
        {"mesh.active_configuration", [](OperatorRevisionSnapshot& s) { ++s.mesh.active_configuration; }},
        {"fe_layout.space", [](OperatorRevisionSnapshot& s) { ++s.fe_layout.space; }},
        {"fe_layout.dof_layout", [](OperatorRevisionSnapshot& s) { ++s.fe_layout.dof_layout; }},
        {"fe_layout.constraint_layout", [](OperatorRevisionSnapshot& s) { ++s.fe_layout.constraint_layout; }},
        {"fe_layout.block_layout", [](OperatorRevisionSnapshot& s) { ++s.fe_layout.block_layout; }},
        {"system_layout_key", [](OperatorRevisionSnapshot& s) { ++s.system_layout_key; }},
        {"geometry_use",
         [](OperatorRevisionSnapshot& s) { s.geometry_use = GeometryConfigurationUse::TrialCurrent; }},
    };
    for (const auto& [name, change] : changes) {
        auto other = base;
        change(other);
        EXPECT_FALSE(sameOperatorRevisions(base, other)) << name;
        EXPECT_FALSE(sameOperatorRevisions(other, base)) << name;
    }
}

TEST(GeometricNonlinearity, FESystemTrialAcceptRollbackLifecycleUpdatesMeshCoordinates)
{
    auto mesh = makeQuadMesh();
    const auto handles = svmp::motion::attach_motion_fields(*mesh, 2);
    auto* disp = svmp::MeshFields::field_data_as<svmp::real_t>(
        mesh->local_mesh(), handles.displacement);
    ASSERT_NE(disp, nullptr);
    const auto ncomp = svmp::MeshFields::field_components(
        mesh->local_mesh(), handles.displacement);
    ASSERT_EQ(ncomp, 2u);
    for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
        disp[v * ncomp + 0] = 0.10 + 0.01 * static_cast<Real>(v);
        disp[v * ncomp + 1] = -0.05;
    }

    auto scalar_space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    auto vector_space = std::make_shared<spaces::ProductSpace>(scalar_space, 2);

    FESystem sys(mesh);
    const auto displacement =
        sys.addMeshDisplacementUnknown("mesh_displacement", vector_space);
    sys.addOperator("mass");
    sys.addCellKernel("mass", displacement, std::make_shared<assembly::MassKernel>(1.0));
    sys.setup();

    GeometricNonlinearityPolicy policy{};
    policy.enabled = true;
    sys.setGeometricNonlinearityPolicy(policy);
    EXPECT_TRUE(sys.geometricNonlinearityEnabled());

    std::vector<Real> state(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), 0.0);
    ASSERT_EQ(sys.syncBoundMeshMotionFieldsToState(state), mesh->n_vertices() * 2u);
    SystemStateView view;
    view.u = state;

    const auto trial = sys.beginGeometricNonlinearityTrial(view);
    EXPECT_EQ(trial.update_point, GeometricNonlinearityUpdatePoint::TrialIterate);
    EXPECT_EQ(trial.geometry_state, GeometryTransactionState::Trial);
    ASSERT_TRUE(mesh->has_current_coords());
    EXPECT_TRUE(sys.meshCoordinateTransactionActive());

    const auto& X_ref = mesh->local_mesh().X_ref();
    const auto& X_cur = mesh->local_mesh().X_cur();
    ASSERT_EQ(X_cur.size(), X_ref.size());
    for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
        EXPECT_NEAR(X_cur[v * 2u + 0], X_ref[v * 2u + 0] + disp[v * ncomp + 0], 1.0e-12);
        EXPECT_NEAR(X_cur[v * 2u + 1], X_ref[v * 2u + 1] + disp[v * ncomp + 1], 1.0e-12);
    }

    const auto rolled_back = sys.rollbackGeometricNonlinearityTrial();
    EXPECT_EQ(rolled_back.geometry_state, GeometryTransactionState::RolledBack);
    EXPECT_FALSE(sys.meshCoordinateTransactionActive());
    EXPECT_FALSE(mesh->has_current_coords());

    (void)sys.beginGeometricNonlinearityTrial(view);
    const auto accepted = sys.acceptGeometricNonlinearityState(
        view, GeometricNonlinearityUpdatePoint::AcceptedNonlinearState);
    EXPECT_EQ(accepted.geometry_state, GeometryTransactionState::Accepted);
    EXPECT_FALSE(sys.meshCoordinateTransactionActive());
    EXPECT_TRUE(mesh->has_current_coords());

    const auto committed = sys.acceptGeometricNonlinearityState(
        view, GeometricNonlinearityUpdatePoint::AcceptedTimeStep);
    EXPECT_EQ(committed.update_point, GeometricNonlinearityUpdatePoint::AcceptedTimeStep);
    EXPECT_EQ(committed.geometry_state, GeometryTransactionState::Committed);
    EXPECT_FALSE(sys.meshCoordinateTransactionActive());

    policy.rollback_geometry_on_line_search_reject = false;
    sys.setGeometricNonlinearityPolicy(policy);
    (void)sys.beginGeometricNonlinearityTrial(view);
    ASSERT_TRUE(sys.meshCoordinateTransactionActive());
    (void)sys.rollbackGeometricNonlinearityTrial();
    EXPECT_TRUE(sys.meshCoordinateTransactionActive());
    const auto forced_rollback =
        sys.rollbackGeometricNonlinearityTrial(/*force=*/true);
    EXPECT_EQ(forced_rollback.geometry_state,
              GeometryTransactionState::RolledBack);
    EXPECT_FALSE(sys.meshCoordinateTransactionActive());
}

TEST(GeometricNonlinearity, AcceptanceCallbackFailureKeepsGeometryRollbackable)
{
    auto mesh = makeQuadMesh();
    const auto handles = svmp::motion::attach_motion_fields(*mesh, 2);
    auto* disp = svmp::MeshFields::field_data_as<svmp::real_t>(
        mesh->local_mesh(), handles.displacement);
    ASSERT_NE(disp, nullptr);
    const auto ncomp = svmp::MeshFields::field_components(
        mesh->local_mesh(), handles.displacement);
    ASSERT_EQ(ncomp, 2u);
    for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
        disp[v * ncomp + 0] = 0.10;
        disp[v * ncomp + 1] = -0.05;
    }

    auto scalar_space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    auto vector_space = std::make_shared<spaces::ProductSpace>(scalar_space, 2);

    FESystem sys(mesh);
    const auto displacement =
        sys.addMeshDisplacementUnknown("mesh_displacement", vector_space);
    sys.addOperator("mass");
    sys.addCellKernel("mass", displacement, std::make_shared<assembly::MassKernel>(1.0));
    sys.setup();

    GeometricNonlinearityPolicy policy{};
    policy.enabled = true;
    sys.setGeometricNonlinearityPolicy(policy);

    std::vector<Real> state(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), 0.0);
    ASSERT_EQ(sys.syncBoundMeshMotionFieldsToState(state), mesh->n_vertices() * 2u);
    SystemStateView view;
    view.u = state;

    std::vector<bool> transaction_active_during_accept_notifications;
    bool throw_on_direct_commit = false;
    sys.addGeometryTransactionCallback(GeometryTransactionCallback{
        .name = "throw-on-acceptance-commit-notification",
        .callback = [&](const GeometryTransactionDiagnostics& diagnostics) {
            if (diagnostics.last_event == "commit" &&
                throw_on_direct_commit) {
                EXPECT_TRUE(sys.meshCoordinateTransactionActive());
                throw std::runtime_error("direct commit callback failed");
            }
            if (diagnostics.last_event != "accepted-nonlinear-state") {
                return;
            }
            transaction_active_during_accept_notifications.push_back(
                sys.meshCoordinateTransactionActive());
            if (transaction_active_during_accept_notifications.size() == 2u) {
                throw std::runtime_error("acceptance commit callback failed");
            }
        },
    });

    (void)sys.beginGeometricNonlinearityTrial(view);
    ASSERT_TRUE(sys.meshCoordinateTransactionActive());
    ASSERT_TRUE(mesh->has_current_coords());

    EXPECT_THROW(
        sys.acceptGeometricNonlinearityState(
            view, GeometricNonlinearityUpdatePoint::AcceptedNonlinearState),
        std::runtime_error);
    ASSERT_EQ(transaction_active_during_accept_notifications.size(), 2u);
    EXPECT_TRUE(transaction_active_during_accept_notifications[0]);
    EXPECT_TRUE(transaction_active_during_accept_notifications[1]);
    EXPECT_TRUE(sys.meshCoordinateTransactionActive());
    EXPECT_EQ(sys.meshCoordinateTransactionState(), GeometryTransactionState::Accepted);

    const auto rolled_back =
        sys.rollbackGeometricNonlinearityTrial(/*force=*/true);
    EXPECT_EQ(rolled_back.geometry_state, GeometryTransactionState::RolledBack);
    EXPECT_FALSE(sys.meshCoordinateTransactionActive());
    EXPECT_FALSE(mesh->has_current_coords());

    // The lower-level public commit entry point must provide the same strong
    // exception guarantee as acceptGeometricNonlinearityState().
    (void)sys.beginGeometricNonlinearityTrial(view);
    ASSERT_TRUE(sys.meshCoordinateTransactionActive());
    ASSERT_TRUE(mesh->has_current_coords());
    throw_on_direct_commit = true;
    EXPECT_THROW(sys.commitMeshCoordinateTransaction(), std::runtime_error);
    EXPECT_TRUE(sys.meshCoordinateTransactionActive());
    const auto direct_rolled_back =
        sys.rollbackGeometricNonlinearityTrial(/*force=*/true);
    EXPECT_EQ(direct_rolled_back.geometry_state,
              GeometryTransactionState::RolledBack);
    EXPECT_FALSE(sys.meshCoordinateTransactionActive());
    EXPECT_FALSE(mesh->has_current_coords());
}

TEST(GeometricNonlinearity, UpdatedLagrangianRebaseCommitsReferenceAndClearsDisplacementField)
{
    auto mesh = makeQuadMesh();
    const auto handles = svmp::motion::attach_motion_fields(*mesh, 2);
    auto* disp = svmp::MeshFields::field_data_as<svmp::real_t>(
        mesh->local_mesh(), handles.displacement);
    ASSERT_NE(disp, nullptr);
    const auto ncomp = svmp::MeshFields::field_components(
        mesh->local_mesh(), handles.displacement);
    for (std::size_t v = 0; v < mesh->n_vertices(); ++v) {
        disp[v * ncomp + 0] = 0.20;
        disp[v * ncomp + 1] = 0.05 * static_cast<Real>(v);
    }

    auto scalar_space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    auto vector_space = std::make_shared<spaces::ProductSpace>(scalar_space, 2);

    FESystem sys(mesh);
    const auto displacement =
        sys.addMeshDisplacementUnknown("mesh_displacement", vector_space);
    sys.addOperator("mass");
    sys.addCellKernel("mass", displacement, std::make_shared<assembly::MassKernel>(1.0));
    sys.setup();

    GeometricNonlinearityPolicy policy{};
    policy.enabled = true;
    policy.reference_policy = geometry::FiniteDeformationReferencePolicy::UpdatedLagrangian;
    sys.setGeometricNonlinearityPolicy(policy);

    std::vector<Real> state(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), 0.0);
    ASSERT_EQ(sys.syncBoundMeshMotionFieldsToState(state), mesh->n_vertices() * 2u);
    SystemStateView view;
    view.u = state;
    (void)sys.acceptGeometricNonlinearityState(
        view, GeometricNonlinearityUpdatePoint::AcceptedNonlinearState);
    ASSERT_TRUE(mesh->has_current_coords());
    const auto committed_current = mesh->local_mesh().X_cur();

    EXPECT_TRUE(sys.rebaseGeometricNonlinearityReference());
    const auto& rebased_reference = mesh->local_mesh().X_ref();
    ASSERT_EQ(rebased_reference.size(), committed_current.size());
    for (std::size_t i = 0; i < rebased_reference.size(); ++i) {
        EXPECT_NEAR(rebased_reference[i], committed_current[i], 1.0e-12);
    }

    for (std::size_t i = 0; i < mesh->n_vertices() * ncomp; ++i) {
        EXPECT_NEAR(disp[i], 0.0, 1.0e-12);
    }

    std::vector<Real> reset_state(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), 1.0);
    ASSERT_EQ(sys.syncBoundMeshMotionFieldsToState(reset_state), mesh->n_vertices() * 2u);
    for (const auto value : reset_state) {
        EXPECT_NEAR(value, 0.0, 1.0e-12);
    }
}

} // namespace test
} // namespace systems
} // namespace FE
} // namespace svmp
