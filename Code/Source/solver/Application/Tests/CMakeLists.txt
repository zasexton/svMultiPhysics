cmake_minimum_required(VERSION 3.12)

find_package(GTest QUIET)
if(NOT GTest_FOUND AND NOT TARGET GTest::gtest)
  message(FATAL_ERROR "svapplication tests require GoogleTest")
endif()

enable_testing()
include(${CMAKE_CURRENT_LIST_DIR}/../../../../CMake/SvmpTestEntries.cmake)

add_executable(test_application
  Unit/test_ApplicationDriverLevelSetWorkflows.cpp
  Unit/test_ActiveDomainOutput.cpp
  Unit/test_EquationTranslator.cpp
  Unit/test_FreeSurfaceEnergyLedger.cpp
  Unit/test_LevelSetCutConfiguration.cpp
  Unit/test_LevelSetEquationTranslator.cpp
  Unit/test_LevelSetMaintenanceConfiguration.cpp
  Unit/test_LegacyParameterStubs.cpp
  Unit/test_MeshCollection.cpp
  Unit/test_MeshTranslator.cpp
  Unit/test_OpenVesselExamples.cpp
  Unit/test_OpenVesselStabilizationMetadata.cpp
  Unit/test_OutletModelAccuracy.cpp
  ../Core/ActiveDomainOutput.cpp
  ../Core/LevelSetCutConfiguration.cpp
  ../Core/LevelSetMaintenanceConfiguration.cpp
  ../Core/MeshCollection.cpp
  ../Core/PlanarMaterialResults.cpp
  ../Core/PlanarMaterialRestart.cpp
  ../Core/SimulationBuilder.cpp
  ../Translators/EquationTranslator.cpp
  ../Translators/LevelSetConfigurationParsing.cpp
  ../Translators/LevelSetEquationTranslator.cpp
  ../Translators/MeshTranslator.cpp
  ../../Parameters.cpp
  ../../consts.cpp
)

set_target_properties(test_application PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)

target_link_libraries(test_application
  PRIVATE
    svphysics
    ${TINYXML_LIBRARY_NAME}
)

# The repository, for the tests that read every deck of a module.
target_compile_definitions(test_application
  PRIVATE SVMP_REPOSITORY_ROOT="${CMAKE_SOURCE_DIR}/..")

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(test_application PRIVATE -ffunction-sections -fdata-sections)
  target_link_options(test_application PRIVATE -Wl,--gc-sections)
endif()

if(TARGET GTest::gtest_main)
  target_link_libraries(test_application PRIVATE GTest::gtest_main)
elseif(TARGET GTest::gtest)
  target_link_libraries(test_application PRIVATE GTest::gtest)
else()
  target_link_libraries(test_application PRIVATE ${GTEST_LIBRARIES})
endif()

# COST: serial seconds of the whole entry (Xeon Gold 5118); sets the shard
# count, see Code/CMake/SvmpTestEntries.cmake.
svmp_add_gtest(Application_Tests TARGET test_application COST 240)

find_package(Python3 COMPONENTS Interpreter QUIET)
set(_ale_test_mesh "${CMAKE_SOURCE_DIR}/../tests/cases/stokes/manufactured_solution/P1P1/mesh/N004")
if(Python3_Interpreter_FOUND AND TARGET ${SV_MULTIPHYSICS_EXE} AND
   FE_WITH_MESH AND MESH_ENABLE_VTK AND FE_ENABLE_EIGEN AND EXISTS "${_ale_test_mesh}")
  add_test(NAME Application_ALEMeshVelocityOutput
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/Support/ale_mesh_velocity_output.py
            --solver $<TARGET_FILE:${SV_MULTIPHYSICS_EXE}> --mesh ${_ale_test_mesh})
  set_tests_properties(Application_ALEMeshVelocityOutput PROPERTIES TIMEOUT 120)
endif()

# Self-test of Support/compare_run_outputs.py, the comparison of two runs of
# the same decks (within a tolerance, or byte for byte), on synthetic run
# directories (standard library only).
if(Python3_Interpreter_FOUND AND Python3_VERSION VERSION_GREATER_EQUAL 3.7)
  add_test(NAME Application_RunOutputComparison
    COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/Support/test_compare_run_outputs.py)
  set_tests_properties(Application_RunOutputComparison PROPERTIES TIMEOUT 120)
endif()

# Self-test of the benchmark-set mode of the open-vessel probe runner
# (tests/cases/fluid/open_vessel_free_surface/unfitted_level_set/run_validation_matrix.py,
# set file tests/cases/fluid/free_surface_benchmarks/benchmark_sets.json) on stub
# generators and canned results (standard library only).
set(_benchmark_set_selftest "${CMAKE_SOURCE_DIR}/../tests/test_benchmark_set_runner.py")
if(Python3_Interpreter_FOUND AND Python3_VERSION VERSION_GREATER_EQUAL 3.7 AND
   EXISTS "${_benchmark_set_selftest}")
  add_test(NAME Application_BenchmarkSetRunner
    COMMAND ${Python3_EXECUTABLE} -B ${_benchmark_set_selftest})
  set_tests_properties(Application_BenchmarkSetRunner PROPERTIES TIMEOUT 120)
endif()

if(FE_ENABLE_MPI AND MPIEXEC_EXECUTABLE)
  add_executable(test_application_mpi
    Unit/test_ApplicationDriverLevelSetWorkflowsMPI.cpp
    Unit/test_LevelSetInflowTableMPI.cpp
    Unit/test_LevelSetMaintenanceTransactionConsensusMPI.cpp
    Unit/test_MeshPartitionWeightingMPI.cpp
    Unit/test_LegacyParameterStubs.cpp
    ../Core/ActiveDomainOutput.cpp
    ../Core/LevelSetCutConfiguration.cpp
    ../Core/LevelSetMaintenanceConfiguration.cpp
    ../Core/MeshCollection.cpp
    ../Core/PlanarMaterialResults.cpp
    ../Core/PlanarMaterialRestart.cpp
    ../Core/SimulationBuilder.cpp
    ../Translators/EquationTranslator.cpp
    ../Translators/LevelSetConfigurationParsing.cpp
    ../Translators/LevelSetEquationTranslator.cpp
    ../Translators/MeshTranslator.cpp
    ../../Parameters.cpp
    ../../consts.cpp
  )

  set_target_properties(test_application_mpi PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
  )

  target_link_libraries(test_application_mpi
    PRIVATE
      svphysics
      ${TINYXML_LIBRARY_NAME}
  )
  if(TARGET MPI::MPI_CXX)
    target_link_libraries(test_application_mpi PRIVATE MPI::MPI_CXX)
  endif()

  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(test_application_mpi PRIVATE
      -ffunction-sections
      -fdata-sections
    )
    target_link_options(test_application_mpi PRIVATE -Wl,--gc-sections)
  endif()

  # The MPI test owns MPI_Init/MPI_Finalize, so intentionally omit gtest_main.
  if(TARGET GTest::gtest)
    target_link_libraries(test_application_mpi PRIVATE GTest::gtest)
  else()
    set(_application_mpi_gtest_libs ${GTEST_LIBRARIES})
    list(REMOVE_ITEM _application_mpi_gtest_libs gtest_main GTest::gtest_main)
    target_link_libraries(test_application_mpi PRIVATE
      ${_application_mpi_gtest_libs}
    )
  endif()

  set(_application_mpi_env
    OMPI_ALLOW_RUN_AS_ROOT=1
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
  )

  # The exhaustive two-rank hydrostatic matrix
  # (HydrostaticGravityWithFixedPressureGaugeMatchesAcrossTwoRankPartition,
  # 960 cases, about 2700 s) is excluded here; the covering matrices
  # HydrostaticFixedGaugeCoveringMatrix* run every case of its serial twin once
  # (60 cases, about 170 s, split over four tests so that the shards share them).
  set(_application_mpi_exhaustive_hydrostatic
    "ApplicationDriverLevelSetWorkflowsMPI.HydrostaticGravityWithFixedPressureGaugeMatchesAcrossTwoRankPartition")
  svmp_add_gtest(Application_MPI_2
    TARGET test_application_mpi
    MPI_RANKS 2
    COST 240
    SHARDS 4
    FILTER "-${_application_mpi_exhaustive_hydrostatic}"
    ENVIRONMENT ${_application_mpi_env}
  )

  option(SVMP_TEST_EXHAUSTIVE_MPI_MATRICES
    "Also register the exhaustive 960-case two-rank hydrostatic matrix (about 45 min on two ranks) as a CTest entry"
    OFF)
  if(SVMP_TEST_EXHAUSTIVE_MPI_MATRICES)
    svmp_add_gtest(Application_HydrostaticExhaustiveMatrix_MPI_2
      TARGET test_application_mpi
      MPI_RANKS 2
      COST 2700
      FILTER "${_application_mpi_exhaustive_hydrostatic}"
      TIMEOUT 7200
      ENVIRONMENT ${_application_mpi_env}
    )
  endif()

  svmp_add_gtest(Application_LevelSetMaintenanceConsensus_MPI_2
    TARGET test_application_mpi
    MPI_RANKS 2
    FILTER "LevelSetMaintenanceTransactionConsensusMPI.TwoRankCommitRejectAndContentRevisionAgreement"
    TIMEOUT 1200
    ENVIRONMENT ${_application_mpi_env}
  )

  svmp_add_gtest(Application_LevelSetMaintenanceConsensus_MPI_4
    TARGET test_application_mpi
    MPI_RANKS 4
    FILTER "LevelSetMaintenanceTransactionConsensusMPI.FourRankCommitRejectAndContentRevisionAgreement"
    TIMEOUT 1200
    ENVIRONMENT ${_application_mpi_env}
  )

  # Startup partition weighting on four ranks (the two-rank run is part of
  # Application_MPI_2).
  svmp_add_gtest(Application_PartitionWeighting_MPI_4
    TARGET test_application_mpi
    MPI_RANKS 4
    FILTER "MeshPartitionWeightingMPI.*"
    TIMEOUT 600
    ENVIRONMENT ${_application_mpi_env}
  )

  # End-to-end rank-count check of unfitted free-surface runs: generated
  # static-drop, capillary-wave and sessile-drop decks, a few steps of
  # svmultiphysics on 1, 2 and 4 ranks, fields and Newton counts compared
  # with the 1-rank run.  Exit code 77 (no numpy for the generators) is a skip.
  set(_free_surface_benchmarks
    "${CMAKE_SOURCE_DIR}/../tests/cases/fluid/free_surface_benchmarks")
  if(Python3_Interpreter_FOUND AND TARGET ${SV_MULTIPHYSICS_EXE} AND
     EXISTS "${_free_surface_benchmarks}")
    # SVMP_TEST_MPIEXEC_PREFLAGS (--bind-to none) keeps these ranks off the
    # cores of MPI entries that ctest -j runs at the same time.
    string(REPLACE ";" " " _free_surface_mpiexec_preflags
           "${SVMP_TEST_MPIEXEC_PREFLAGS} ${MPIEXEC_PREFLAGS}")
    string(STRIP "${_free_surface_mpiexec_preflags}" _free_surface_mpiexec_preflags)
    add_test(
      NAME Application_FreeSurfaceRankConsistency_MPI_4
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/Support/free_surface_rank_consistency.py
              --solver $<TARGET_FILE:${SV_MULTIPHYSICS_EXE}>
              --mpiexec ${MPIEXEC_EXECUTABLE}
              "--numproc-flag=${MPIEXEC_NUMPROC_FLAG}"
              "--mpiexec-preflags=${_free_surface_mpiexec_preflags}"
              --benchmarks ${_free_surface_benchmarks}
              --work-dir ${CMAKE_CURRENT_BINARY_DIR}/free_surface_rank_consistency
              --ranks 1 2 4
              --steps 2
    )
    set_tests_properties(
      Application_FreeSurfaceRankConsistency_MPI_4
      PROPERTIES
        PROCESSORS 4
        TIMEOUT 3600
        SKIP_RETURN_CODE 77
        LABELS MPI
        ENVIRONMENT
          "OMPI_ALLOW_RUN_AS_ROOT=1;OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1"
    )
  endif()
endif()
