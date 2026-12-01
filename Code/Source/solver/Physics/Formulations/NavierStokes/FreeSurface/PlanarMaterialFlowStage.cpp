/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "PlanarMaterialFlowStage.h"
#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Interfaces/PlanarMaterialCut.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/PlanarMaterialP1Field.h"

namespace svmp::Physics::formulations::navier_stokes::free_surface {
PlanarMaterialFlowStage preparePlanarMaterialFlowStage(const FE::systems::FESystem& system,
    const FE::interfaces::PlanarMaterialCut& cut, FE::Real map_elapsed, FE::Real assembly_elapsed)
{
#if FE_HAS_MPI
    const FE::systems::CollectiveCommunicator comm(system.activeMpiCommunicator());
#else
    const FE::systems::CollectiveCommunicator comm;
#endif
    const auto* fluid = system.findAttachment<PlanarMaterialFlowDomain>();
    const auto* frozen = system.cutIntegrationContext();
    const auto& mesh = system.meshAccess();
    PlanarMaterialFlowStage stage;
    std::exception_ptr failure;
    try {
        if (!fluid || !frozen || fluid->marker != cut.domain.marker() ||
            fluid->domain_id != cut.domain.request().generated_domain_id)
            throw std::invalid_argument("material flow stage requires its registered liquid and frozen cut");
    } catch (...) {
        failure = std::current_exception();
    }
    FE::systems::requireCollectivePhasePreparation(failure, comm, "material flow domain");
    auto layout = FE::dofs::buildPlanarMaterialP1Layout(cut, mesh, comm);
    try {
        stage.layout = std::make_shared<FE::dofs::PlanarMaterialP1Layout>(std::move(layout));
    } catch (...) {
        failure = std::current_exception();
    }
    FE::systems::requireCollectivePhasePreparation(failure, comm, "material flow layout");
    const auto u = FE::systems::buildPlanarMaterialP1Field(stage.layout, cut, mesh, 2, comm);
    const auto p = FE::systems::buildPlanarMaterialP1Field(stage.layout, cut, mesh, 1, comm);
    try {
        auto fields = frozen->fieldDofMaps()
            ? std::make_shared<FE::assembly::CutFieldDofMaps>(*frozen->fieldDofMaps())
            : std::make_shared<FE::assembly::CutFieldDofMaps>();
        fields->removeBinding(fluid->velocity);
        fields->removeBinding(fluid->pressure);
        u.registerMaps(*fields, fluid->velocity);
        p.registerMaps(*fields, fluid->pressure);
        stage.context = frozen->withPlanarMaterialTrajectory(cut, map_elapsed, assembly_elapsed, std::move(fields));
    } catch (...) {
        failure = std::current_exception();
    }
    FE::systems::requireCollectivePhasePreparation(failure, comm, "material flow stage");
    return stage;
}
} // namespace svmp::Physics::formulations::navier_stokes::free_surface
