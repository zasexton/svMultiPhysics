# Copyright (c) Stanford University, The Regents of the University of California, and others.
#
# All Rights Reserved.
#
# See Copyright-SimVascular.txt for additional details.
#
# CMakeLists.txt for svMultiPhysics Physics Infrastructure
# This file supports both standalone builds and integration with the main project.

cmake_minimum_required(VERSION 3.12)

# The top-level build adds -w (SV_SUPPRESS_WARNINGS) and -fpermissive for the
# legacy sources. They are removed here: -w hides diagnostics that are errors in
# this code (an ill-formed narrowing once disabled an error check), and
# -fpermissive turns errors into warnings.
remove_definitions("-w")
string(REPLACE "-fpermissive" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
string(REPLACE "-fpermissive" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")

#------------------------------------------------------------------------------
# Project setup for standalone vs integrated builds
#------------------------------------------------------------------------------

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    project(svMultiPhysicsPhysics
        VERSION 1.0.0
        DESCRIPTION "Physics formulations and constitutive models for svMultiPhysics"
        LANGUAGES CXX
    )
    set(PHYSICS_STANDALONE_BUILD ON)
    message(STATUS "Physics: Building in STANDALONE mode")
else()
    set(PHYSICS_STANDALONE_BUILD OFF)
    message(STATUS "Physics: Building as part of svMultiPhysics")
endif()

#------------------------------------------------------------------------------
# Compiler settings
#------------------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

#------------------------------------------------------------------------------
# Clang/libstdc++ compatibility (Ubuntu Clang 14 vs libstdc++ 13)
#
# FE applies the same workaround for its own targets. Physics also compiles
# Mesh-backed FE headers directly, so it needs the workaround on Physics targets
# as well when using older Clang with newer libstdc++ headers.
#------------------------------------------------------------------------------
set(_SVMP_PHYSICS_IS_CLANG FALSE)
set(_SVMP_PHYSICS_CLANG_MAJOR 0)
set(_SVMP_PHYSICS_LIBSTDCXX11_OPTIONS "")

if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(_SVMP_PHYSICS_IS_CLANG TRUE)
    if(CMAKE_CXX_COMPILER_VERSION MATCHES "^([0-9]+)\\.")
        set(_SVMP_PHYSICS_CLANG_MAJOR "${CMAKE_MATCH_1}")
    endif()
endif()

if(NOT _SVMP_PHYSICS_IS_CLANG AND NOT CMAKE_CROSSCOMPILING)
    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" "--version"
        RESULT_VARIABLE _svmp_physics_cxx_version_rc
        OUTPUT_VARIABLE _svmp_physics_cxx_version_out
        ERROR_VARIABLE _svmp_physics_cxx_version_err
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_STRIP_TRAILING_WHITESPACE
    )
    if(_svmp_physics_cxx_version_rc EQUAL 0)
        set(_svmp_physics_cxx_version_text
            "${_svmp_physics_cxx_version_out}\n${_svmp_physics_cxx_version_err}")
        if(_svmp_physics_cxx_version_text MATCHES "clang version")
            set(_SVMP_PHYSICS_IS_CLANG TRUE)
            if(_svmp_physics_cxx_version_text MATCHES "clang version ([0-9]+)\\.")
                set(_SVMP_PHYSICS_CLANG_MAJOR "${CMAKE_MATCH_1}")
            endif()
            message(STATUS "Physics: NOTE: CMake reports compiler ID '${CMAKE_CXX_COMPILER_ID}', but '${CMAKE_CXX_COMPILER}' identifies as Clang; consider deleting the build directory to refresh compiler detection")
        endif()
    endif()
endif()

if(_SVMP_PHYSICS_IS_CLANG AND _SVMP_PHYSICS_CLANG_MAJOR LESS 16 AND
   EXISTS "/usr/include/c++/11" AND
   EXISTS "/usr/include/x86_64-linux-gnu/c++/11")
    message(STATUS "Physics: Clang <16 detected; using libstdc++-11 headers to avoid <chrono> build failure with newer libstdc++")
    list(APPEND _SVMP_PHYSICS_LIBSTDCXX11_OPTIONS
        $<$<COMPILE_LANGUAGE:CXX>:-nostdinc++>
        $<$<COMPILE_LANGUAGE:CXX>:-isystem/usr/include/c++/11>
        $<$<COMPILE_LANGUAGE:CXX>:-isystem/usr/include/x86_64-linux-gnu/c++/11>
        $<$<COMPILE_LANGUAGE:CXX>:-isystem/usr/include/c++/11/backward>
    )
endif()

#------------------------------------------------------------------------------
# Build options
#------------------------------------------------------------------------------

option(PHYSICS_BUILD_SHARED "Build Physics as shared library" OFF)
option(PHYSICS_BUILD_TESTS "Build Physics unit tests" ${PHYSICS_STANDALONE_BUILD})
option(PHYSICS_WITH_MESH "Enable Mesh integration (link svmesh when available)" ON)
option(PHYSICS_USE_SYSTEM_GTEST "Use system-installed Google Test" ON)

#------------------------------------------------------------------------------
# Dependencies (FE is required; Mesh is optional)
#------------------------------------------------------------------------------

# If Mesh is enabled, ensure svmesh is available before enabling FE_WITH_MESH.
if(PHYSICS_WITH_MESH AND (NOT TARGET svmesh))
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../Mesh/CMakeLists.txt)
        # Make Mesh lightweight when built as a dependency of Physics.
        if(NOT DEFINED MESH_ENABLE_VTK)
            set(MESH_ENABLE_VTK OFF CACHE BOOL "Disable VTK for Mesh when building via Physics" FORCE)
        endif()
        if(NOT DEFINED MESH_BUILD_TESTS)
            set(MESH_BUILD_TESTS OFF CACHE BOOL "Disable Mesh tests when building via Physics" FORCE)
        endif()

        add_subdirectory(
            ${CMAKE_CURRENT_SOURCE_DIR}/../Mesh
            ${CMAKE_BINARY_DIR}/thirdparty/svmesh
        )
    else()
        find_package(svmesh QUIET)
    endif()
endif()

# Ensure FE is available; Physics requires FE/Assembly + FE/Systems + FE/Forms.
if(NOT TARGET svfe)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../FE/CMakeLists.txt)
        # Force-enable the FE modules required by Physics.
        set(FE_ENABLE_ASSEMBLY ON CACHE BOOL "Enable FE Assembly/Systems/Forms for Physics" FORCE)

        # If Physics is built with Mesh, enable FE's Mesh types/API to avoid
        # conflicting svmp::CellFamily/Configuration definitions in headers.
        if(PHYSICS_WITH_MESH AND TARGET svmesh AND (NOT DEFINED FE_WITH_MESH))
            set(FE_WITH_MESH ON CACHE BOOL "Enable FE Mesh integration for Physics dependency" FORCE)
        endif()

        # Keep standalone builds deterministic by avoiding optional heavyweight deps by default.
        if(NOT DEFINED FE_ENABLE_TRILINOS)
            set(FE_ENABLE_TRILINOS OFF CACHE BOOL "Disable Trilinos for Physics dependency" FORCE)
        endif()
        if(NOT DEFINED FE_ENABLE_PETSC)
            set(FE_ENABLE_PETSC OFF CACHE BOOL "Disable PETSc for Physics dependency" FORCE)
        endif()
        if(NOT DEFINED FE_ENABLE_SYMENGINE)
            set(FE_ENABLE_SYMENGINE OFF CACHE BOOL "Disable SymEngine for Physics dependency" FORCE)
        endif()
        if(NOT DEFINED FE_ENABLE_METIS)
            set(FE_ENABLE_METIS OFF CACHE BOOL "Disable internal METIS for Physics dependency" FORCE)
        endif()
        if(NOT DEFINED FE_ENABLE_PARMETIS)
            set(FE_ENABLE_PARMETIS OFF CACHE BOOL "Disable internal ParMETIS for Physics dependency" FORCE)
        endif()

        add_subdirectory(
            ${CMAKE_CURRENT_SOURCE_DIR}/../FE
            ${CMAKE_BINARY_DIR}/thirdparty/svfe
        )
    else()
        find_package(svfe REQUIRED)
    endif()
endif()

#------------------------------------------------------------------------------
# Library target
#------------------------------------------------------------------------------

set(PHYSICS_PUBLIC_HEADERS
    Physics.h
    Core/Domain.h
    Core/EquationModuleInput.h
    Core/EquationModuleRegistry.h
    Core/JITRuntimePolicy.h
    Core/PhysicsJITPolicy.h
    Core/PhysicsModule.h
    Core/TemporalValues.h
)

set(PHYSICS_SOURCES
    Physics.cpp
    Core/EquationModuleRegistry.cpp
    Core/PhysicsModule.cpp
    Core/TemporalValues.cpp
)

#------------------------------------------------------------------------------
# Auto-discover formulation/material sources so adding new physics does not
# require editing this top-level CMakeLists.txt.
#------------------------------------------------------------------------------

file(GLOB_RECURSE PHYSICS_FORMULATION_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/Formulations/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/Formulations/*.hpp"
)
file(GLOB_RECURSE PHYSICS_FORMULATION_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/Formulations/*.cpp"
)
list(FILTER PHYSICS_FORMULATION_HEADERS EXCLUDE REGEX ".*/(Tests|Examples)/.*")
list(FILTER PHYSICS_FORMULATION_SOURCES EXCLUDE REGEX ".*/(Tests|Examples)/.*")
if(NOT FE_WITH_MESH)
    list(REMOVE_ITEM PHYSICS_FORMULATION_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/Formulations/NavierStokes/FreeSurface/AcceptedFunctionalRecorder.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/Formulations/NavierStokes/FreeSurface/ContactStageParticipant.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/Formulations/NavierStokes/FreeSurface/FreeSurfaceEnergyParticipant.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/Formulations/NavierStokes/TwoFluid/TwoFluidAcceptedStage.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/Formulations/NavierStokes/TwoFluid/TwoFluidStageParticipant.cpp")
endif()

file(GLOB_RECURSE PHYSICS_MATERIAL_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/Materials/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/Materials/*.hpp"
)
file(GLOB_RECURSE PHYSICS_MATERIAL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/Materials/*.cpp"
)
list(FILTER PHYSICS_MATERIAL_HEADERS EXCLUDE REGEX ".*/(Tests|Examples)/.*")
list(FILTER PHYSICS_MATERIAL_SOURCES EXCLUDE REGEX ".*/(Tests|Examples)/.*")

# Option readers, schemas, rules and registration (decision D52): above
# Physics/Core, beside the formulations they resolve options for.
file(GLOB_RECURSE PHYSICS_OPTIONS_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/Options/*.h"
)
file(GLOB_RECURSE PHYSICS_OPTIONS_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/Options/*.cpp"
)

list(APPEND PHYSICS_PUBLIC_HEADERS
    ${PHYSICS_OPTIONS_HEADERS}
    ${PHYSICS_FORMULATION_HEADERS}
    ${PHYSICS_MATERIAL_HEADERS}
)
list(APPEND PHYSICS_SOURCES
    ${PHYSICS_OPTIONS_SOURCES}
    ${PHYSICS_FORMULATION_SOURCES}
    ${PHYSICS_MATERIAL_SOURCES}
)

if(PHYSICS_BUILD_SHARED)
    add_library(svphysics SHARED ${PHYSICS_PUBLIC_HEADERS} ${PHYSICS_SOURCES})
    set_target_properties(svphysics PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
    )
else()
    add_library(svphysics STATIC ${PHYSICS_PUBLIC_HEADERS} ${PHYSICS_SOURCES})
endif()

if(EXISTS
   "${CMAKE_CURRENT_SOURCE_DIR}/Formulations/Ustruct/UstructRegister.cpp")
    target_compile_definitions(svphysics
        PRIVATE SVMP_PHYSICS_HAS_USTRUCT_REGISTRATION=1)
endif()

add_library(svphysics::svphysics ALIAS svphysics)

set_target_properties(svphysics PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(svphysics
    PUBLIC
        # Include root is the solver/ directory so consumers can write:
        #   #include "Physics/..."
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
        $<INSTALL_INTERFACE:include/svphysics>
)

target_link_libraries(svphysics PUBLIC svfe::svfe)

if(_SVMP_PHYSICS_LIBSTDCXX11_OPTIONS)
    target_compile_options(svphysics PRIVATE ${_SVMP_PHYSICS_LIBSTDCXX11_OPTIONS})
endif()

if(PHYSICS_WITH_MESH AND TARGET svmesh)
    target_link_libraries(svphysics PUBLIC svmesh)
    target_compile_definitions(svphysics PUBLIC SVMP_PHYSICS_WITH_MESH=1)
else()
    target_compile_definitions(svphysics PUBLIC SVMP_PHYSICS_WITH_MESH=0)
endif()

#------------------------------------------------------------------------------
# Tests
#------------------------------------------------------------------------------

if(PHYSICS_BUILD_TESTS)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/EnableGTest.cmake)
    include(${CMAKE_CURRENT_LIST_DIR}/../../../CMake/SvmpTestEntries.cmake)

    set(PHYSICS_TEST_SOURCES
        Tests/Unit/test_main.cpp
        Tests/Unit/test_PoissonModule.cpp
        Tests/Unit/test_PoissonSquareSteady.cpp
        Tests/Unit/test_SpeciesTutorial.cpp
        Tests/Unit/test_FluidViscosityModels.cpp
        Tests/Unit/test_SolidMaterialModels.cpp
        Tests/Unit/test_FormIntegrationJacobian.cpp
        Tests/Unit/test_NavierStokesPressureGauge.cpp
        Tests/Unit/test_NavierStokesVMSManufactured.cpp
        Tests/Unit/test_NavierStokesLegacyBCs.cpp
        Tests/Unit/test_NavierStokesOutletFactory.cpp
        Tests/Unit/test_IncompressibleTwoFluidInterface.cpp
        Tests/Unit/test_TwoFluidStageRecords.cpp
        Tests/Unit/test_LevelSetMaintenanceWorkLedger.cpp
        Tests/Unit/test_FunctionalRecords.cpp
        Tests/Unit/test_FreeSurfaceSnapshotFunctionals.cpp
        Tests/Unit/test_OperatorStageCapture.cpp
        Tests/Unit/test_MovingDomainPhysics.cpp
        Tests/Unit/test_FittedFreeSurfaceALE.cpp
        Tests/Unit/test_SharpBoundaryOperatorMPI.cpp
        Tests/Unit/test_FreeSurfaceCutStability.cpp
        Tests/Unit/test_PlanarMaterialFlow.cpp
        Tests/Unit/test_FreeSurfaceSemiImplicitSurfaceTension.cpp
        Tests/Unit/test_FreeSurfaceWettedWalls.cpp
        Tests/Unit/test_PlanarMaterialFlowHistory.cpp
        Tests/Unit/test_PlanarMaterialSweptContact.cpp
        Tests/Unit/test_PlanarMaterialFlowStep.cpp
        Tests/Unit/test_CoreUtilities.cpp
        Tests/Unit/test_VtpMeshSupport.cpp
        Tests/Unit/test_FSIInterfaceForms.cpp
    )
    if(FE_WITH_MESH)
        list(APPEND PHYSICS_TEST_SOURCES Tests/Unit/test_AcceptedFunctionalRecorder.cpp)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/test_UstructModule.cpp")
        list(APPEND PHYSICS_TEST_SOURCES Tests/Unit/test_UstructModule.cpp)
    endif()

    add_executable(test_physics ${PHYSICS_TEST_SOURCES})
    target_link_libraries(test_physics PRIVATE svphysics ${GTEST_LIBRARIES})
    # In-tree FE exposes its mesh setting directly. Installed FE packages may
    # instead provide the mesh target requested by the standalone Physics build.
    if(FE_WITH_MESH OR (NOT DEFINED FE_WITH_MESH AND PHYSICS_WITH_MESH AND
                         (TARGET svmesh OR TARGET svmesh::svmesh)))
        target_sources(test_physics PRIVATE Tests/Unit/test_PlanarMaterialFlowRefinement.cpp)
        # This test compares exact FE chart measures.
        find_package(Boost 1.71 REQUIRED)
        if(TARGET Boost::headers)
            target_link_libraries(test_physics PRIVATE Boost::headers)
        elseif(TARGET Boost::boost)
            target_link_libraries(test_physics PRIVATE Boost::boost)
        else()
            target_include_directories(test_physics SYSTEM PRIVATE ${Boost_INCLUDE_DIRS})
        endif()
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Materials/Solid/IsochoricNeoHookeanPK1.h" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Materials/Solid/IsochoricNeoHookeanPK1.cpp")
        target_compile_definitions(test_physics
            PRIVATE SVMP_TEST_HAS_ISOCHORIC_NEOHOOKEAN_PK1=1)
    endif()
    if(_SVMP_PHYSICS_LIBSTDCXX11_OPTIONS)
        target_compile_options(test_physics PRIVATE ${_SVMP_PHYSICS_LIBSTDCXX11_OPTIONS})
    endif()

    set(_SVMP_WP0_CONFIGURATION_TESTS
        NavierStokesLegacyBCs.FittedFreeSurfacePrescribedTangentialMeshPolicyTranslation
        NavierStokesLegacyBCs.FittedFreeSurfacePrescribedAngleTranslationFailsClosed
        NavierStokesLegacyBCs.FreeSurfaceContactAliasesFailClosedWhenIncomplete
        NavierStokesLegacyBCs.FreeSurfaceContactConfigurationRejectsAmbiguityAndCrossModelFields
        NavierStokesLegacyBCs.FreeSurfaceContactNoneIsExplicitAndComplete
        NavierStokesLegacyBCs.FreeSurfacePinnedIsExplicitAndComplete
        NavierStokesLegacyBCs.UnfittedFreeSurfaceContactLinePluralMarkersTranslation_AddsGeneratedMarkers
        NavierStokesLegacyBCs.UnfittedDynamicContactAngleTranslationRoutesLineAndSharpWallGeometry
        MovingDomainPhysics.FittedFreeSurfaceKinematicPolicyOptionsAreExplicit
        MovingDomainPhysics.FittedFreeSurfaceTangentialPoliciesRegisterCoupledMeshOwnership
        MovingDomainPhysics.FittedFreeSurfacePrescribedTangentialVelocityRequiresCoupledDisplacement
        MovingDomainPhysics.FittedFreeSurfaceRejectsMeshMotionTangentialOwnerInEitherOrder
        MovingDomainPhysics.FittedFreeSurfacePrescribedTangentialVelocityProjectsOutNormalTarget
        MovingDomainPhysics.FittedFreeSurfaceTangentialPoliciesAreBoundaryLocal
        MovingDomainPhysics.FittedPrescribedContactAngleFailsClosedWithoutContactLineIntegration
        MovingDomainPhysics.NavierStokesFittedSurfaceStressFailsClosed
        MovingDomainPhysics.NavierStokesRejectsBoundaryConflictBeforeFluidMutation
        MovingDomainPhysics.NavierStokesEffectiveConfigurationSnapshotExpandsBoundaryDefaults
        MovingDomainPhysics.NavierStokesRejectsDuplicatePrescribedWallOwnershipWithUniqueMarkers
        MovingDomainPhysics.FreeSurfaceContactAlternativesExcludeCrossModelState
    )
    list(JOIN _SVMP_WP0_CONFIGURATION_TESTS ":" _SVMP_WP0_CONFIGURATION_FILTER)

    svmp_add_gtest(Physics_FreeSurfaceConfiguration_WP0
        TARGET test_physics
        FILTER "${_SVMP_WP0_CONFIGURATION_FILTER}"
        TIMEOUT 300
        LABELS physics free-surface qualification wp0
    )

    set(_SVMP_WP7_SERIAL_MATRIX_TEST
        "FreeSurfaceCutStability.FrozenFractionOrientationRefinementRegimeMatrixRecordsConditionAndIterations")

    set(_SVMP_NS_VMS_CONVERGENCE_TEST "NavierStokesVMSManufactured.SpatialConvergence")
    svmp_add_gtest(Physics_NavierStokesVMS_Convergence
        TARGET test_physics
        FILTER "${_SVMP_NS_VMS_CONVERGENCE_TEST}"
        SHARDS 1
        LABELS physics convergence
    )

    # COST: serial seconds of the whole entry (Xeon Gold 5118); sets the
    # shard count, see Code/CMake/SvmpTestEntries.cmake.
    svmp_add_gtest(Physics_Tests
        TARGET test_physics
        FILTER "-${_SVMP_WP7_SERIAL_MATRIX_TEST}:${_SVMP_NS_VMS_CONVERGENCE_TEST}"
        COST 790
    )

    svmp_add_gtest(Physics_FreeSurfaceCutStability_Serial_Matrix
        TARGET test_physics
        FILTER "${_SVMP_WP7_SERIAL_MATRIX_TEST}"
        COST 90
        SHARDS 1
        TIMEOUT 14400
        LABELS physics free-surface qualification
    )

    # Optional MPI-launched tests (requires mpiexec and building with MPI-enabled deps).
    find_program(MPIEXEC_EXECUTABLE NAMES mpiexec mpirun)
    if(MPIEXEC_EXECUTABLE)
        svmp_add_gtest(Physics_Tests_MPI_2
            TARGET test_physics
            MPI_RANKS 2
            FILTER "PoissonSquareSteadyMPI.*:PoissonModuleMPI.*:MovingDomainPhysicsMPI.*:NavierStokesLegacyBCsMPI.*:NavierStokesVMSManufacturedMPI.*:PlanarMaterialFlowMPI.*:PlanarMaterialFlowHistoryMPI.*:FunctionalRecordsMPI.*:AcceptedFunctionalRecorderMPI.*:LevelSetMaintenanceWorkLedgerMPI.*"
            TIMEOUT 180
            LABELS MPI physics
        )
        svmp_add_gtest(Physics_FreeSurfaceSharpBoundary_MPI_2
            TARGET test_physics
            MPI_RANKS 2
            FILTER "GeneratedActiveBoundaryDomainMPI.WetFractionSweepIsOwnershipUniqueAndPartitionIndependent:FreeSurfaceSharpBoundaryOperatorsMPI.OperatorWorkIsPartitionIndependent:FreeSurfaceSharpBoundaryOperatorsMPI.StructuredChannelWorkIsInvariantUnderActualRepartition"
            TIMEOUT 1800
            LABELS MPI physics free-surface sharp-boundary
        )
        # The cut-stability entries use one shard per case: SHARDS equals the
        # number of cases in FILTER.
        svmp_add_gtest(Physics_FreeSurfaceCutStability_MPI_2
            TARGET test_physics
            MPI_RANKS 2
            FILTER "FreeSurfaceCutStabilityMPI.TwoFluidPhaseIdentityIsInvariantAcrossSideAndPartitionChanges:FreeSurfaceCutStabilityMPI.TwoFluidAcceptedStageHistoryRejectsRankDivergence:FreeSurfaceCutStabilityMPI.TwoFluidAcceptedStageOneRankFailureRollsBackEveryRankAndTheRootPrints:FreeSurfaceCutStabilityMPI.PhysicalWetBlocksAndDisconnectedIslandsAreInvariantAcrossDryMPIData:FreeSurfaceCutStabilityMPI.DistributedMovingCutRemainsStableAcrossBlockAndMetisPartitions:FreeSurfaceCutStabilityMPI.LimitedMetisHaloFailsClosedOnIncompleteAggregationSupport:FreeSurfaceCutStabilityMPI.TwoRankFractionOrientationRegimeMatrixMatchesSerial"
            COST 270
            SHARDS 7
            TIMEOUT 43200
            LABELS MPI physics free-surface
        )
        svmp_add_gtest(Physics_FreeSurfaceCutStability_MPI_4
            TARGET test_physics
            MPI_RANKS 4
            FILTER "FreeSurfaceCutStabilityMPI.FourRankFixedCutIsInvariantAcrossBlockAndMetisPartitions:FreeSurfaceCutStabilityMPI.FourRankFractionOrientationRegimeMatrixMatchesSerial"
            COST 270
            SHARDS 2
            TIMEOUT 43200
            LABELS MPI physics free-surface
        )
    else()
        message(STATUS "Physics: MPI executor not found; MPI tests will not be registered")
    endif()
endif()

#------------------------------------------------------------------------------
# Installation (standalone builds)
#------------------------------------------------------------------------------

if(PHYSICS_STANDALONE_BUILD)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    install(TARGETS svphysics
        EXPORT svphysicsTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )

    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/svphysics/Physics
        FILES_MATCHING
            PATTERN "*.h"
            PATTERN "*.hpp"
        PATTERN "Tests" EXCLUDE
        PATTERN "cmake" EXCLUDE
        PATTERN "build" EXCLUDE
    )

    # CMake package export requires that link dependencies are either imported
    # targets (from find_package) or also exported. When Physics builds svfe
    # in-tree as a convenience dependency, it is not install-exportable here.
    get_target_property(_svphysics_svfe_imported svfe IMPORTED)
    if(_svphysics_svfe_imported)
        install(EXPORT svphysicsTargets
            FILE svphysicsTargets.cmake
            NAMESPACE svphysics::
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/svphysics
        )

        configure_package_config_file(
            ${CMAKE_CURRENT_SOURCE_DIR}/cmake/svphysicsConfig.cmake.in
            ${CMAKE_CURRENT_BINARY_DIR}/svphysicsConfig.cmake
            INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/svphysics
        )

        write_basic_package_version_file(
            ${CMAKE_CURRENT_BINARY_DIR}/svphysicsConfigVersion.cmake
            VERSION ${PROJECT_VERSION}
            COMPATIBILITY SameMajorVersion
        )

        install(FILES
            ${CMAKE_CURRENT_BINARY_DIR}/svphysicsConfig.cmake
            ${CMAKE_CURRENT_BINARY_DIR}/svphysicsConfigVersion.cmake
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/svphysics
        )
    else()
        message(STATUS "Physics: svfe is built in-tree; skipping svphysics CMake package export (install svfe separately and rebuild Physics to export).")
    endif()
endif()
