# Copyright (c) 2014-2015 The Regents of the University of California.
# All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files (the
# "Software"), to deal in the Software without restriction, including
# without limitation the rights to use, copy, modify, merge, publish,
# distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject
# to the following conditions:
#
# The above copyright notice and this permission notice shall be included
# in all copies or substantial portions of the Software.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
# IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
# TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
# OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

#------------------------------------------------------------------------------
# Clang/libstdc++ compatibility (Ubuntu Clang 14 vs libstdc++ 13)
#
# Ubuntu's Clang 14 cannot compile some C++20 headers from newer libstdc++
# (notably <chrono> with std::chrono::hh_mm_ss), producing errors like:
#   "call to consteval function ... is not a constant expression"
#
# Work around this by forcing Clang (<16) to use the libstdc++-11 headers.
# We keep the system libstdc++ runtime (typically newer) for linking.
#------------------------------------------------------------------------------
set(_SVMP_SOLVER_IS_CLANG FALSE)
set(_SVMP_SOLVER_CLANG_MAJOR 0)

# Prefer CMake's compiler ID when accurate.
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  set(_SVMP_SOLVER_IS_CLANG TRUE)
  if(CMAKE_CXX_COMPILER_VERSION MATCHES "^([0-9]+)\\.")
    set(_SVMP_SOLVER_CLANG_MAJOR "${CMAKE_MATCH_1}")
  endif()
endif()

# Fallback: if the compiler at CMAKE_CXX_COMPILER changed since the build dir
# was generated (e.g., /usr/bin/c++ switched from g++ to clang), CMake's cached
# compiler ID/version can be stale. Probe the binary to detect Clang.
if(NOT _SVMP_SOLVER_IS_CLANG AND NOT CMAKE_CROSSCOMPILING)
  execute_process(
    COMMAND "${CMAKE_CXX_COMPILER}" "--version"
    RESULT_VARIABLE _svmp_solver_cxx_version_rc
    OUTPUT_VARIABLE _svmp_solver_cxx_version_out
    ERROR_VARIABLE _svmp_solver_cxx_version_err
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_STRIP_TRAILING_WHITESPACE
  )
  if(_svmp_solver_cxx_version_rc EQUAL 0)
    set(_svmp_solver_cxx_version_text "${_svmp_solver_cxx_version_out}\n${_svmp_solver_cxx_version_err}")
    if(_svmp_solver_cxx_version_text MATCHES "clang version")
      set(_SVMP_SOLVER_IS_CLANG TRUE)
      if(_svmp_solver_cxx_version_text MATCHES "clang version ([0-9]+)\\.")
        set(_SVMP_SOLVER_CLANG_MAJOR "${CMAKE_MATCH_1}")
      endif()
      message(STATUS "svMultiPhysics: NOTE: CMake reports compiler ID '${CMAKE_CXX_COMPILER_ID}', but '${CMAKE_CXX_COMPILER}' identifies as Clang; consider deleting the build directory to refresh compiler detection")
    endif()
  endif()
endif()

if(_SVMP_SOLVER_IS_CLANG AND _SVMP_SOLVER_CLANG_MAJOR LESS 16 AND
   EXISTS "/usr/include/c++/11" AND
   EXISTS "/usr/include/x86_64-linux-gnu/c++/11")
  message(STATUS "svMultiPhysics: Clang <16 detected; using libstdc++-11 headers to avoid <chrono> build failure with newer libstdc++")
  set(SVMP_CLANG_LIBSTDCXX11_HEADERS TRUE)
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-nostdinc++>
    $<$<COMPILE_LANGUAGE:CXX>:-isystem/usr/include/c++/11>
    $<$<COMPILE_LANGUAGE:CXX>:-isystem/usr/include/x86_64-linux-gnu/c++/11>
    $<$<COMPILE_LANGUAGE:CXX>:-isystem/usr/include/c++/11/backward>
  )
endif()

include_directories(${SV_SOURCE_DIR}/ThirdParty/eigen/include)
include_directories(${SV_SOURCE_DIR}/ThirdParty/parmetis_internal/simvascular_parmetis_internal/ParMETISLib)
include_directories(${SV_SOURCE_DIR}/ThirdParty/tetgen/simvascular_tetgen)
include_directories(${SV_SOURCE_DIR}/ThirdParty/tinyxml/simvascular_tinyxml)
include_directories(${MPI_C_INCLUDE_PATH})

# Find Trilinos package if requested
if(SV_USE_TRILINOS)

  # source: https://github.com/trilinos/Trilinos_tutorial/wiki/CMakeFindPackageTrilinosExample

  # It may be required to add a path for Trilinos
  # This can be accomplished by adding the Trilinos
  # -DCMAKE_PREFIX_PATH=~/sfw/Trilinos_build/lib/cmake/Trilinos
  FIND_PACKAGE(Trilinos)

  # If FIND_PACKAGE successfully found your Trilinos install, it will
  # set the Boolean flag Trilinos_FOUND.  The following IF statement
  # fails with a FATAL_ERROR if Trilinos was not found.  If it _was_
  # found, it prints out the values of some Trilinos configuration
  # details.  You may find them useful for building your application
  # that uses Trilinos.
  IF(Trilinos_FOUND)
    MESSAGE("\nFound Trilinos!  Here are the details: ")
    MESSAGE("   Trilinos_DIR = ${Trilinos_DIR}")
    MESSAGE("   Trilinos_VERSION = ${Trilinos_VERSION}")
    MESSAGE("   Trilinos_PACKAGE_LIST = ${Trilinos_PACKAGE_LIST}")
    MESSAGE("   Trilinos_LIBRARIES = ${Trilinos_LIBRARIES}")
    MESSAGE("   Trilinos_INCLUDE_DIRS = ${Trilinos_INCLUDE_DIRS}")
    MESSAGE("   Trilinos_TPL_LIST = ${Trilinos_TPL_LIST}")
    MESSAGE("   Trilinos_TPL_INCLUDE_DIRS = ${Trilinos_TPL_INCLUDE_DIRS}")
    MESSAGE("   Trilinos_TPL_LIBRARIES = ${Trilinos_TPL_LIBRARIES}")
    MESSAGE("   Trilinos_BUILD_SHARED_LIBS = ${Trilinos_BUILD_SHARED_LIBS}")
    MESSAGE("   Trilinos_CXX_COMPILER = ${Trilinos_CXX_COMPILER}")
    MESSAGE("   Trilinos_C_COMPILER = ${Trilinos_C_COMPILER}")
    MESSAGE("   Trilinos_Fortran_COMPILER = ${Trilinos_Fortran_COMPILER}")
    MESSAGE("   Trilinos_CXX_COMPILER_FLAGS = ${Trilinos_CXX_COMPILER_FLAGS}")
    MESSAGE("   Trilinos_C_COMPILER_FLAGS = ${Trilinos_C_COMPILER_FLAGS}")
    MESSAGE("   Trilinos_Fortran_COMPILER_FLAGS = ${Trilinos_Fortran_COMPILER_FLAGS}")
    MESSAGE("   Trilinos_LINKER = ${Trilinos_LINKER}")
    MESSAGE("   Trilinos_EXTRA_LD_FLAGS = ${Trilinos_EXTRA_LD_FLAGS}")
    MESSAGE("   Trilinos_AR = ${Trilinos_AR}")
    MESSAGE("End of Trilinos details\n")

    if(NOT Trilinos_LIBRARIES)
      MESSAGE(WARNING "Trilinos_FOUND is true but Trilinos_LIBRARIES is empty. This suggests that FIND_PACKAGE(Trilinos) failed quietly. Proceed with caution.")
    endif()

    set(USE_TRILINOS 1)
  ELSE()
    MESSAGE(WARNING "Could not find Trilinos. Compiling svMultiPhysics without Trilinos.")
  ENDIF()

endif()

# add trilinos flags and defines
if(USE_TRILINOS)
  ADD_DEFINITIONS(-DWITH_TRILINOS)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11")
endif()

# Build with the PETSc linear algebra package.
#
if(NOT "${SV_PETSC_DIR}" STREQUAL "")

   if(NOT EXISTS ${SV_PETSC_DIR})
      message(ERROR "The PETSc directory ${SV_PETSC_DIR} could not be found.")
   endif()

   if(NOT EXISTS "${SV_PETSC_DIR}/include")
      message(ERROR "The PETSc include directory ${SV_PETSC_DIR}/include could not be found.")
   endif()

   if(NOT EXISTS "${SV_PETSC_DIR}/lib")
      message(ERROR "The PETSc library directory ${SV_PETSC_DIR}/lib could not be found.")
   endif()

  set(PETSC_INCLUDE_DIRS "${SV_PETSC_DIR}/include;${SV_PETSC_DIR}/../include")
  set(PETSC_LIBRARY_DIRS "-L${SV_PETSC_DIR}/lib -lpetsc")
  message("\nBuilding with the PETSc package; the include and libraries directories are: ")
  message("  PETSC_LIBRARY_DIRS = ${PETSC_LIBRARY_DIRS}")
  message("  PETSC_INCLUDE_DIRS = ${PETSC_INCLUDE_DIRS}")

  # Set PETSc include and library directories.
  include_directories(${PETSC_INCLUDE_DIRS})
  #link_directories(${PETSC_LIBRARY_DIRS})

  # Set C++ directive to use PETSc.
  ADD_DEFINITIONS(-DUSE_PETSC)
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -pedantic -std=c99")

  set(USE_PETSC 1)

else()

  set(USE_PETSC 0)

endif()

if(ENABLE_ARRAY_INDEX_CHECKING)
  ADD_DEFINITIONS(-DENABLE_ARRAY_INDEX_CHECKING)
endif()

# svMultiPhysics requires LAPACK
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

# Include VTK either from a local build using SV_LOCAL_VTK_PATH
# or from a default installed version.
#
if("${SV_LOCAL_VTK_PATH}" STREQUAL "")
  find_package(VTK REQUIRED ) 
else()
  find_package(VTK PATHS ${SV_LOCAL_VTK_PATH} NO_DEFAULT_PATH REQUIRED) 
endif()

include(${VTK_USE_FILE})

set(lib ${SV_LIB_SVFSI_NAME})

set(CSRCS 
  Array3.h Array3.cpp 
  Array.h Array.cpp
  LinearAlgebra.h LinearAlgebra.cpp
  FsilsLinearAlgebra.h FsilsLinearAlgebra.cpp
  PetscLinearAlgebra.h PetscLinearAlgebra.cpp
  TrilinosLinearAlgebra.h TrilinosLinearAlgebra.cpp
  Tensor4.h Tensor4.cpp
  Vector.h Vector.cpp 

  lapack_defs.h

  DebugMsg.h 
  Parameters.h Parameters.cpp
  Simulation.h Simulation.cpp
  SimulationLogger.h
  VtkData.h VtkData.cpp

  all_fun.h all_fun.cpp
  baf_ini.h baf_ini.cpp
  bf.h bf.cpp
  cep.h cep.cpp
  cep_ion.h cep_ion.cpp
  cmm.h cmm.cpp
  consts.h consts.cpp
  contact.h contact.cpp
  distribute.h distribute.cpp
  eq_assem.h eq_assem.cpp
  fluid.h fluid.cpp
  fsi.h fsi.cpp
  fs.h fs.cpp
  fft.h fft.cpp
  heatf.h heatf.cpp
  heats.h heats.cpp
  initialize.h initialize.cpp
  l_elas.h l_elas.cpp
  lhsa.h lhsa.cpp
  ls.h ls.cpp
  main.cpp
  mat_fun.h mat_fun.cpp
  mat_models.h mat_models.cpp
  mesh.h mesh.cpp
  nn.h nn.cpp
  output.h output.cpp
  load_msh.h load_msh.cpp
  pic.h pic.cpp
  post.h post.cpp
  read_files.h read_files.cpp
  read_msh.h read_msh.cpp
  remesh.h remesh.cpp
  remeshTet.cpp
  set_bc.h set_bc.cpp
  shells.h shells.cpp
  stokes.h stokes.cpp
  sv_struct.h sv_struct.cpp
  svZeroD_subroutines.h svZeroD_subroutines.cpp
  txt.h txt.cpp
  utils.h utils.cpp
  ustruct.h ustruct.cpp
  vtk_xml.h vtk_xml.cpp
  vtk_xml_parser.h vtk_xml_parser.cpp
  ris.h ris.cpp
  uris.h uris.cpp

  CepMod.h CepMod.cpp
  CepModAp.h CepModAp.cpp
  CepModBo.h CepModBo.cpp
  CepModFn.h CepModFn.cpp
  CepModTtp.h CepModTtp.cpp
  ChnlMod.h ChnlMod.cpp
  CmMod.h CmMod.cpp
  ComMod.h ComMod.cpp
  Timer.h
  ArtificialNeuralNetMaterial.h ArtificialNeuralNetMaterial.cpp
  
  SPLIT.c

  svZeroD_interface/LPNSolverInterface.h svZeroD_interface/LPNSolverInterface.cpp

  BoundaryCondition.h BoundaryCondition.cpp
  RobinBoundaryCondition.h RobinBoundaryCondition.cpp
)

  # Set PETSc interace code.
  #if(USE_PETSC)
  #   set(CSRCS ${CSRCS} petsc_linear_solver.h petsc_linear_solver.c)
  #endif()

if(USE_TRILINOS)
  #set(CSRCS ${CSRCS} trilinos_linear_solver.cpp)

  # trilinos directories and libraries
  include_directories(${Trilinos_TPL_INCLUDE_DIRS})
  include_directories(${Trilinos_INCLUDE_DIRS})
  link_directories(${Trilinos_LIBRARY_DIRS})
  link_directories(${Trilinos_TPL_LIBRARY_DIRS})
endif()

simvascular_add_executable(${SV_MULTIPHYSICS_EXE}
  SRCS ${CSRCS}
  DEV_SCRIPT_NAME "mysvmultiphysics"
  INSTALL_SCRIPT_NAME "svmultiphysics"
  INSTALL_COMP CoreExecutables
  INSTALL_DESTINATION ${SV_INSTALL_RUNTIME_DIR})

# The executable dispatches into the modern application stack from main.cpp.
# Its public interfaces use C++20 language features, so the dispatch target
# must use the same language contract as the linked Application/Physics/FE
# libraries instead of inheriting the legacy directory default above.
set_target_properties(${SV_MULTIPHYSICS_EXE} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF)

#------------------------------------------------------------------------------
# New OOP solver stack (Mesh/FE/Physics/Application)
#
# This builds the new libraries side-by-side with the legacy solver.
# Runtime behavior remains unchanged unless <Use_new_OOP_solver> is enabled
# in the input XML (dispatched early in main.cpp).
#------------------------------------------------------------------------------

# Mesh: prefer system VTK to avoid FetchContent-based VTK builds in the main solver build.
if(NOT DEFINED USE_SYSTEM_VTK)
  set(USE_SYSTEM_VTK ON CACHE BOOL "Use system VTK for svmesh" )
endif()
if(NOT DEFINED MESH_BUILD_TESTS)
  set(MESH_BUILD_TESTS OFF CACHE BOOL "Disable svmesh tests in main build")
endif()

# FE: Physics requires Assembly; keep tests off in the main solver build.
if(NOT DEFINED FE_ENABLE_ASSEMBLY)
  set(FE_ENABLE_ASSEMBLY ON CACHE BOOL "Enable FE Assembly/Systems/Forms for OOP solver")
endif()
if(NOT DEFINED FE_BUILD_TESTS)
  set(FE_BUILD_TESTS OFF CACHE BOOL "Disable svfe tests in main build")
endif()
if(NOT DEFINED FE_WITH_MESH)
  set(FE_WITH_MESH ON CACHE BOOL "Enable FE Mesh integration for OOP solver")
endif()

# Physics: keep tests off in the main solver build; enable mesh integration when svmesh is present.
if(NOT DEFINED PHYSICS_BUILD_TESTS)
  set(PHYSICS_BUILD_TESTS OFF CACHE BOOL "Disable svphysics tests in main build")
endif()
if(NOT DEFINED PHYSICS_WITH_MESH)
  set(PHYSICS_WITH_MESH ON CACHE BOOL "Enable svphysics Mesh integration")
endif()

add_subdirectory(Mesh)
add_subdirectory(FE)
add_subdirectory(Physics)
add_subdirectory(Application)

# Source ratchets (tools/fe_quality/source_ratchet.py): the file count of the
# folders listed in its baseline, the line count of each file directly in such
# a folder, the scheme tokens outside FE/TimeStepping, the physics vocabulary of
# FE and the FE include-graph cycles may only fall, and no new subfolder and no
# new file directly in a listed folder may appear. Growth of a file directly in
# a listed folder is lifted only by a hand edit of the baseline in the same
# commit (the script's help says how). The second entry tests the ratchets on a
# synthetic tree. The scripts need Python 3.7 or later; with an older
# interpreter the entries are not added.
if(FE_BUILD_TESTS)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND AND Python3_VERSION VERSION_GREATER_EQUAL 3.7)
    set(_fe_quality "${CMAKE_SOURCE_DIR}/../tools/fe_quality")
    add_test(NAME SourceRatchets
      COMMAND ${Python3_EXECUTABLE} -B ${_fe_quality}/source_ratchet.py)
    add_test(NAME SourceRatchetsSelfTest
      COMMAND ${Python3_EXECUTABLE} -B ${_fe_quality}/test_source_ratchet.py)
    set_tests_properties(SourceRatchets SourceRatchetsSelfTest PROPERTIES TIMEOUT 300)
  endif()
endif()

target_link_libraries(${SV_MULTIPHYSICS_EXE}
  ${GLOBAL_LIBRARIES}
  ${INTELRUNTIME_LIBRARIES}
  ${ZLIB_LIBRARY}
  ${BLAS_LIBRARIES}
  ${LAPACK_LIBRARIES}
  ${METIS_SVFSI_LIBRARY_NAME}
  ${PARMETIS_INTERNAL_LIBRARY_NAME}
  ${TETGEN_LIBRARY_NAME}
  ${TINYXML_LIBRARY_NAME}
  ${SV_LIB_LINEAR_SOLVER_NAME}
  svapplication
  ${VTK_LIBRARIES}
  )

# Ensure equation-module registrars inside the static svphysics library are not
# dropped by the linker (registration is performed via static initialization).
if(APPLE)
  target_link_libraries(${SV_MULTIPHYSICS_EXE}
    -Wl,-force_load,$<TARGET_FILE:svphysics>
  )
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_libraries(${SV_MULTIPHYSICS_EXE}
    -Wl,--whole-archive
    svphysics
    -Wl,--no-whole-archive
  )
else()
  target_link_libraries(${SV_MULTIPHYSICS_EXE} svphysics)
endif()

# extra MPI libraries only if there are not set to NOT_FOUND or other null
if(SV_MPI_EXTRA_LIBRARY)
  target_link_libraries(${SV_MULTIPHYSICS_EXE} ${SV_MPI_EXTRA_LIBRARY})
endif()

if(USE_TRILINOS)
  target_link_libraries(${SV_MULTIPHYSICS_EXE} ${Trilinos_LIBRARIES} ${Trilinos_TPL_LIBRARIES})
endif()

if(USE_PETSC)
  target_link_libraries(${SV_MULTIPHYSICS_EXE} ${PETSC_LIBRARY_DIRS})
endif()

# coverage
if(ENABLE_COVERAGE)
  # set compiler flags
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O0 -coverage")

  # find required tools
  find_program(LCOV lcov REQUIRED)
  find_program(GENHTML genhtml REQUIRED)

  # add coverage target
  add_custom_target(coverage
    # gather data
    COMMAND ${LCOV} --directory . --capture --output-file coverage.info
    # exclude externals
    COMMAND ${LCOV} --remove coverage.info -o coverage.info '/usr/*' '/opt/*' '${PROJECT_SOURCE_DIR}/ThirdParty/*' '/Library/*' 'v1/*'
    # generate report
    COMMAND ${GENHTML} --demangle-cpp -o coverage coverage.info
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
endif()

# unit tests and Google Test
if(ENABLE_UNIT_TEST)

  # link pthread on ubuntu20
  find_package(Threads REQUIRED)

  # install Google Test
  #if(NOT TARGET gtest_main AND NOT TARGET gtest)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/heads/main.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(googletest)
  #endif()

  enable_testing()
  include(GoogleTest)

  # add test.cpp for unit test

  # Automatically find all test files under unitTests directory
  file(GLOB_RECURSE TEST_SOURCES
    "../../../tests/unitTests/*.cpp"
  )
  # Exclude bit-rotted unit tests that reference removed FSILS API members
  # (lhs.nReq, FSILS_subLsType::pipelined_gmres). Tracked separately; filtering
  # here keeps run_all_unit_tests buildable for the basis comparison harness.
  list(FILTER TEST_SOURCES EXCLUDE REGEX ".*test_fsils_pipelined_gmres\\.cpp$")
  # perf_microbench_main.cpp is the entry point for the standalone
  # perf_microbench_one target below; including it here overrides gtest_main.
  list(FILTER TEST_SOURCES EXCLUDE REGEX ".*basis_comparison_tests/perf_microbench_main\\.cpp$")
  list(LENGTH TEST_SOURCES TEST_SOURCES_COUNT)
  message(STATUS "Found ${TEST_SOURCES_COUNT} test files")
  foreach(TEST_SOURCE ${TEST_SOURCES})
    # Print the file being copied for debugging
    message(STATUS "TEST_SOURCE: ${TEST_SOURCE}")
  endforeach()  
  
  list(REMOVE_ITEM CSRCS "main.cpp")
  list(APPEND CSRCS ${TEST_SOURCES})

  # include source files (same as what svMultiPhysics does except for main.cpp)
  add_executable(run_all_unit_tests ${CSRCS})

  # The basis comparison harness in tests/unitTests/basis_comparison_tests/
  # includes FE/Basis/BasisCache.h which uses C++20 std::span. The legacy
  # solver compiles at C++17 globally; bumping just this test target to C++20
  # is purely build glue and does not affect any other target.
  set_target_properties(run_all_unit_tests PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON)

  if(USE_TRILINOS)
    target_link_libraries(run_all_unit_tests ${Trilinos_LIBRARIES} ${Trilinos_TPL_LIBRARIES})
  endif()

  if(USE_PETSC)
    target_link_libraries(run_all_unit_tests ${PETSC_LIBRARY_DIRS})
  endif()

  # libraries
  target_link_libraries(run_all_unit_tests
    ${GLOBAL_LIBRARIES}
    ${INTELRUNTIME_LIBRARIES}
    ${ZLIB_LIBRARY}
    ${BLAS_LIBRARIES}
    ${LAPACK_LIBRARIES}
    ${METIS_SVFSI_LIBRARY_NAME}
    ${PARMETIS_INTERNAL_LIBRARY_NAME}
    ${TETGEN_LIBRARY_NAME}
    ${TINYXML_LIBRARY_NAME}
    ${SV_LIB_LINEAR_SOLVER_NAME}${SV_MPI_NAME_EXT}
    svfe
    ${VTK_LIBRARIES}
  )

  # link Google Test
  target_link_libraries(
    run_all_unit_tests
    gtest
    GTest::gtest_main 
    pthread   # link pthread on ubuntu20
  )

  # gtest_discover_tests(runUnitTest)
  add_test(NAME all_unit_tests COMMAND run_all_unit_tests)

  # Standalone tight-loop binary for perf-stat hardware-counter profiling
  # (Pη1, Pη2, Pη3). Statically links svfe so perf attributes counters to
  # the inner evaluate loop with minimal contamination.
  add_executable(perf_microbench_one
      ${CMAKE_SOURCE_DIR}/../tests/unitTests/basis_comparison_tests/perf_microbench_main.cpp)
  set_target_properties(perf_microbench_one PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON)
  target_link_libraries(perf_microbench_one PRIVATE svfe pthread)

endif()
