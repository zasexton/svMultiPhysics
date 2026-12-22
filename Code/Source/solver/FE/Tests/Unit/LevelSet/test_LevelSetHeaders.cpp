#include "LevelSet/LevelSet.h"
#include "LevelSet/LevelSetConservativePhaseOperator.h"
#include "LevelSet/LevelSetConservativePhaseTransport.h"
#include "LevelSet/LevelSetConservativePhaseWorkflow.h"
#include "LevelSet/LevelSetCutTopology.h"
#include "LevelSet/LevelSetCutVolumeMeasures.h"
#include "LevelSet/LevelSetDiagnostics.h"
#include "LevelSet/EnergyBalanceStepParticipant.h"
#include "LevelSet/LevelSetGeometry.h"
#include "LevelSet/LevelSetInterfaceLifecycle.h"
#include "LevelSet/LevelSetMaintenanceSchedule.h"
#include "LevelSet/LevelSetMaintenanceSubstage.h"
#include "LevelSet/Maintenance/LevelSetMaintenanceConfiguration.h"
#include "LevelSet/Maintenance/LevelSetMaintenancePipeline.h"
#include "LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h"
#include "LevelSet/Maintenance/LevelSetWallAwareMaintenance.h"
#include "LevelSet/Maintenance/MaintenanceSubstageLedger.h"
#include "LevelSet/LevelSetOptions.h"
#include "LevelSet/LevelSetPhaseGeometryReconciliation.h"
#include "LevelSet/LevelSetContactCellConstraint.h"
#include "LevelSet/LevelSetRestart.h"
#include "LevelSet/LevelSetTransport.h"
#include "LevelSet/LevelSetVolume.h"
#include "LevelSet/LevelSetVolumeConstrainedMinimizer.h"

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#include "LevelSet/Extension/LevelSetPdeVelocityExtension.h"
#include "LevelSet/Extension/LevelSetVelocityExtensionRefresh.h"
#include "LevelSet/Extension/LevelSetVelocityExtensionSeed.h"
#include "LevelSet/Extension/LevelSetVelocityExtensionWall.h"
#endif

#include <gtest/gtest.h>

TEST(LevelSetHeaders, PublicHeadersCompile)
{
    SUCCEED();
}

TEST(LevelSetHeaders, GeneratedInterfaceDefaultsShareTheNumericalDomain)
{
    namespace ls = svmp::FE::level_set;
    EXPECT_EQ(ls::ActiveCutVolumeRequest{}.domain_id, "interface");
    EXPECT_EQ(ls::LevelSetGeneratedInterfaceOptions{}.domain_id, "interface");
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    EXPECT_EQ(ls::LevelSetVelocityExtensionRequest{}.domain_id, "interface");
#endif
}
