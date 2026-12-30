# Copyright (c) 2014-2015 The Regents of the University of California.
# All Rights Reserved.
#
# CMakeLists.txt for svMultiPhysics Finite Element (FE) Infrastructure
# This file supports both standalone builds and integration with the main solver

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

# Set project and detect build mode
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    project(svMultiPhysicsFE
        VERSION 1.0.0
        DESCRIPTION "Finite Element Infrastructure for svMultiPhysics"
        LANGUAGES CXX
    )
    set(FE_STANDALONE_BUILD ON)
    message(STATUS "FE: Building in STANDALONE mode")
else()
    set(FE_STANDALONE_BUILD OFF)
    message(STATUS "FE: Building as part of svMultiPhysics")
endif()

#------------------------------------------------------------------------------
# CMake policies and settings
#------------------------------------------------------------------------------

# Set C++20 standard (required for std::span and other modern utilities)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CMake policies for modern behavior
if(POLICY CMP0074)
    cmake_policy(SET CMP0074 NEW)  # find_package() uses <PackageName>_ROOT variables
endif()
if(POLICY CMP0091)
    cmake_policy(SET CMP0091 NEW)  # MSVC runtime library flags abstraction
endif()

#------------------------------------------------------------------------------
# Build options
#------------------------------------------------------------------------------

# Core build options
option(FE_BUILD_SHARED "Build FE as shared library" OFF)
option(FE_BUILD_TESTS "Build FE unit tests" ${FE_STANDALONE_BUILD})
option(FE_BUILD_EXAMPLES "Build FE examples" OFF)
option(FE_BUILD_DOCS "Build FE documentation (requires Doxygen)" OFF)

# Fine-grained test toggles
option(FE_BUILD_DOFS_TESTS "Build FE Dofs module unit tests" OFF)

# Feature options
option(FE_ENABLE_MPI "Enable MPI support for distributed DOF maps" ON)
option(FE_ENABLE_EIGEN "Enable Eigen3 for optimized Math operations" OFF)
option(FE_ENABLE_TRILINOS "Enable Trilinos backend support" OFF)
option(FE_ENABLE_PETSC "Enable PETSc backend support" OFF)
option(FE_ENABLE_MUMPS "Enable distributed sparse direct solves with an external MUMPS build (SV_MUMPS_DIR)" OFF)
option(FE_ENABLE_ASSEMBLY "Enable Assembly module (work-in-progress)" OFF)
set(FE_ENABLE_LLVM_JIT "AUTO" CACHE STRING "LLVM OrcJIT backend for FE/Forms: AUTO, ON, or OFF")
set_property(CACHE FE_ENABLE_LLVM_JIT PROPERTY STRINGS AUTO ON OFF)
option(FE_WITH_MESH "Enable Mesh integration convenience APIs (requires linking Mesh)" OFF)
option(FE_ENABLE_METIS "Enable METIS reorderings (internal ThirdParty)" ON)
option(FE_ENABLE_PARMETIS "Enable ParMETIS reorderings (internal ThirdParty, requires MPI)" ON)
option(FE_ENABLE_PYTHON "Build Python bindings (pybind11)" OFF)

# Testing options
option(FE_ENABLE_COVERAGE "Enable code coverage analysis" OFF)
option(FE_ENABLE_VALGRIND "Enable memory checking with Valgrind" OFF)
option(FE_USE_SYSTEM_GTEST "Use system-installed Google Test" ON)
option(FE_USE_MPI_WRAPPERS "Use MPI compiler wrappers" OFF)

# Development options
option(FE_ENABLE_WARNINGS "Enable additional compiler warnings" ON)
option(FE_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)
option(FE_ENABLE_SANITIZERS "Enable address/undefined sanitizers" OFF)
option(FE_ENABLE_IPO "Enable release IPO/LTO for FE targets when supported" OFF)
option(FE_ENABLE_VECTORIZATION_REPORTS "Emit compiler vectorization diagnostics for FE targets" OFF)

string(TOUPPER "${FE_ENABLE_LLVM_JIT}" _SVMP_FE_ENABLE_LLVM_JIT_MODE)
if("${_SVMP_FE_ENABLE_LLVM_JIT_MODE}" STREQUAL "TRUE" OR
   "${_SVMP_FE_ENABLE_LLVM_JIT_MODE}" STREQUAL "YES" OR
   "${_SVMP_FE_ENABLE_LLVM_JIT_MODE}" STREQUAL "1")
    set(_SVMP_FE_ENABLE_LLVM_JIT_MODE "ON")
elseif("${_SVMP_FE_ENABLE_LLVM_JIT_MODE}" STREQUAL "FALSE" OR
       "${_SVMP_FE_ENABLE_LLVM_JIT_MODE}" STREQUAL "NO" OR
       "${_SVMP_FE_ENABLE_LLVM_JIT_MODE}" STREQUAL "0")
    set(_SVMP_FE_ENABLE_LLVM_JIT_MODE "OFF")
endif()

if(NOT "${_SVMP_FE_ENABLE_LLVM_JIT_MODE}" STREQUAL "AUTO" AND
   NOT "${_SVMP_FE_ENABLE_LLVM_JIT_MODE}" STREQUAL "ON" AND
   NOT "${_SVMP_FE_ENABLE_LLVM_JIT_MODE}" STREQUAL "OFF")
    message(FATAL_ERROR
        "FE_ENABLE_LLVM_JIT must be AUTO, ON, or OFF; got '${FE_ENABLE_LLVM_JIT}'")
endif()
set(FE_ENABLE_LLVM_JIT_MODE "${_SVMP_FE_ENABLE_LLVM_JIT_MODE}")
set(FE_ENABLE_LLVM_JIT_RESOLVED OFF CACHE BOOL
    "Resolved LLVM OrcJIT availability for FE/Forms" FORCE)

#------------------------------------------------------------------------------
# Compiler flags
#------------------------------------------------------------------------------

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
set(_SVMP_FE_IS_CLANG FALSE)
set(_SVMP_FE_CLANG_MAJOR 0)

# Prefer CMake's compiler ID when accurate.
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(_SVMP_FE_IS_CLANG TRUE)
    if(CMAKE_CXX_COMPILER_VERSION MATCHES "^([0-9]+)\\.")
        set(_SVMP_FE_CLANG_MAJOR "${CMAKE_MATCH_1}")
    endif()
endif()

# Fallback: if the compiler at CMAKE_CXX_COMPILER changed since the build dir
# was generated (e.g., /usr/bin/c++ switched from g++ to clang), CMake's cached
# compiler ID/version can be stale. Probe the binary to detect Clang.
if(NOT _SVMP_FE_IS_CLANG AND NOT CMAKE_CROSSCOMPILING)
    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" "--version"
        RESULT_VARIABLE _svmp_fe_cxx_version_rc
        OUTPUT_VARIABLE _svmp_fe_cxx_version_out
        ERROR_VARIABLE _svmp_fe_cxx_version_err
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_STRIP_TRAILING_WHITESPACE
    )
    if(_svmp_fe_cxx_version_rc EQUAL 0)
        set(_svmp_fe_cxx_version_text "${_svmp_fe_cxx_version_out}\n${_svmp_fe_cxx_version_err}")
        if(_svmp_fe_cxx_version_text MATCHES "clang version")
            set(_SVMP_FE_IS_CLANG TRUE)
            if(_svmp_fe_cxx_version_text MATCHES "clang version ([0-9]+)\\.")
                set(_SVMP_FE_CLANG_MAJOR "${CMAKE_MATCH_1}")
            endif()
            message(STATUS "FE: NOTE: CMake reports compiler ID '${CMAKE_CXX_COMPILER_ID}', but '${CMAKE_CXX_COMPILER}' identifies as Clang; consider deleting the build directory to refresh compiler detection")
        endif()
    endif()
endif()

if(_SVMP_FE_IS_CLANG AND _SVMP_FE_CLANG_MAJOR LESS 16 AND
   EXISTS "/usr/include/c++/11" AND
   EXISTS "/usr/include/x86_64-linux-gnu/c++/11")
    message(STATUS "FE: Clang <16 detected; using libstdc++-11 headers to avoid <chrono> build failure with newer libstdc++")
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-nostdinc++>
        $<$<COMPILE_LANGUAGE:CXX>:-isystem/usr/include/c++/11>
        $<$<COMPILE_LANGUAGE:CXX>:-isystem/usr/include/x86_64-linux-gnu/c++/11>
        $<$<COMPILE_LANGUAGE:CXX>:-isystem/usr/include/c++/11/backward>
    )
endif()

# Warning flags
#
# NOTE: Keep warnings scoped to FE targets only. This CMakeLists can bring in
# optional dependencies (Mesh, METIS/GKlib, GTest, etc.) via
# add_subdirectory(). Using directory-scope add_compile_options() would apply
# these flags to dependency targets and cause a flood of warnings from external
# code and system headers.
set(_SVMP_FE_WARNING_OPTIONS "")
if(FE_ENABLE_WARNINGS)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        set(_SVMP_FE_WARNING_OPTIONS
            $<$<COMPILE_LANGUAGE:CXX>:-Wall>
            $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
            $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
            $<$<COMPILE_LANGUAGE:CXX>:-Wcast-align>
            $<$<COMPILE_LANGUAGE:CXX>:-Wcast-qual>
            $<$<COMPILE_LANGUAGE:CXX>:-Wformat=2>
            $<$<COMPILE_LANGUAGE:CXX>:-Wformat-security>
            $<$<COMPILE_LANGUAGE:CXX>:-Wnon-virtual-dtor>
            $<$<COMPILE_LANGUAGE:CXX>:-Wold-style-cast>
            $<$<COMPILE_LANGUAGE:CXX>:-Woverloaded-virtual>
            $<$<COMPILE_LANGUAGE:CXX>:-Wshadow>
            $<$<COMPILE_LANGUAGE:CXX>:-Wsign-conversion>
            $<$<COMPILE_LANGUAGE:CXX>:-Wunused>
        )
        if(FE_WARNINGS_AS_ERRORS)
            list(APPEND _SVMP_FE_WARNING_OPTIONS $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
        endif()
    elseif(MSVC)
        set(_SVMP_FE_WARNING_OPTIONS $<$<COMPILE_LANGUAGE:CXX>:/W4>)
        if(FE_WARNINGS_AS_ERRORS)
            list(APPEND _SVMP_FE_WARNING_OPTIONS $<$<COMPILE_LANGUAGE:CXX>:/WX>)
        endif()
    endif()
endif()

function(_svmp_fe_target_enable_warnings target_name)
    if(_SVMP_FE_WARNING_OPTIONS AND TARGET ${target_name})
        target_compile_options(${target_name} PRIVATE ${_SVMP_FE_WARNING_OPTIONS})
    endif()
endfunction()

function(_svmp_fe_target_enable_developer_optimization_reports target_name)
    if(FE_ENABLE_VECTORIZATION_REPORTS AND TARGET ${target_name})
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            target_compile_options(${target_name} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-Rpass=loop-vectorize>
                $<$<COMPILE_LANGUAGE:CXX>:-Rpass-missed=loop-vectorize>
                $<$<COMPILE_LANGUAGE:CXX>:-Rpass-analysis=loop-vectorize>
            )
        elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_compile_options(${target_name} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-fopt-info-vec>
                $<$<COMPILE_LANGUAGE:CXX>:-fopt-info-vec-missed>
            )
        elseif(MSVC)
            target_compile_options(${target_name} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:/Qvec-report:2>
            )
        else()
            message(WARNING "FE: Vectorization reports are not configured for ${CMAKE_CXX_COMPILER_ID}")
        endif()
    endif()
endfunction()

function(_svmp_fe_target_enable_ipo target_name)
    if(FE_ENABLE_IPO AND TARGET ${target_name})
        include(CheckIPOSupported)
        check_ipo_supported(RESULT _svmp_fe_ipo_supported
                            OUTPUT _svmp_fe_ipo_error
                            LANGUAGES CXX)
        if(_svmp_fe_ipo_supported)
            set_property(TARGET ${target_name} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
            set_property(TARGET ${target_name} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO TRUE)
        else()
            message(WARNING "FE: IPO/LTO requested but not supported: ${_svmp_fe_ipo_error}")
        endif()
    endif()
endfunction()

# Optimization flags
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

# Sanitizer flags
if(FE_ENABLE_SANITIZERS)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_compile_options(-fsanitize=address -fsanitize=undefined)
        add_link_options(-fsanitize=address -fsanitize=undefined)
    else()
        message(WARNING "FE: Sanitizers not supported for ${CMAKE_CXX_COMPILER_ID}")
    endif()
endif()

# Coverage flags
if(FE_ENABLE_COVERAGE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_compile_options(--coverage -fprofile-arcs -ftest-coverage)
        add_link_options(--coverage)
    else()
        message(WARNING "FE: Coverage not supported for ${CMAKE_CXX_COMPILER_ID}")
    endif()
endif()

# Floating-point contraction in a standalone build
#
# The whole-stack build compiles every C and C++ target with GCC's
# -ffp-contract=off (Code/CMake/SimVascularBuildOptimization.cmake,
# Docs/BuildOptimization.md): GCC's default fuses multiply-adds wherever the
# target has FMA instructions, and the FE tests compare results bit for bit.
# A standalone build applies the same rule before its first target, so FE, Mesh
# and the third-party libraries compile as they do in the whole-stack build.
if(FE_STANDALONE_BUILD AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-ffp-contract=off>)
endif()

#------------------------------------------------------------------------------
# Include directories setup
#------------------------------------------------------------------------------

# Set up include paths for standalone builds
if(FE_STANDALONE_BUILD)
    # Need to access Mesh library headers
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../..)
endif()

#------------------------------------------------------------------------------
# Optional Mesh integration (build + link Mesh when enabled)
#------------------------------------------------------------------------------

if(FE_WITH_MESH)
    # In standalone FE builds, bring in the Mesh library as a subproject so the
    # Mesh-based convenience overloads can link successfully.
    if(NOT TARGET svmesh AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../Mesh/CMakeLists.txt)
        # Keep Mesh deterministic and lightweight by default when built as a dependency.
        if(NOT DEFINED MESH_ENABLE_VTK)
            set(MESH_ENABLE_VTK OFF CACHE BOOL "Disable VTK for Mesh when building via FE" )
        endif()
        if(NOT DEFINED MESH_ENABLE_EIGEN)
            set(MESH_ENABLE_EIGEN ON CACHE BOOL "Enable Eigen for Mesh when building via FE" )
        endif()
        if(NOT DEFINED USE_SYSTEM_EIGEN)
            set(USE_SYSTEM_EIGEN ON CACHE BOOL "Use system Eigen for Mesh when building via FE" )
        endif()
        if(NOT DEFINED MESH_ENABLE_MPI)
            set(MESH_ENABLE_MPI ${FE_ENABLE_MPI} CACHE BOOL "Enable MPI for Mesh when building via FE" )
        endif()
        if(NOT DEFINED MESH_BUILD_TESTS)
            set(MESH_BUILD_TESTS OFF CACHE BOOL "Disable Mesh tests when building via FE" )
        endif()
        if(NOT DEFINED MESH_BUILD_SHARED)
            set(MESH_BUILD_SHARED OFF CACHE BOOL "Build Mesh as static when building via FE" )
        endif()

        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../Mesh ${CMAKE_CURRENT_BINARY_DIR}/mesh-build)
    endif()
endif()

#------------------------------------------------------------------------------
# Source file organization (no sub-CMakeLists.txt files)
#------------------------------------------------------------------------------

# Core module sources
set(FE_CORE_HEADERS
    Core/Types.h
    Core/FEConfig.h
    Core/FEException.h
    Core/Logger.h
    Core/LogRecord.h
    Core/KernelTrace.h
    Core/StateVariableMetadata.h
    Core/DeterministicParallel.h
    Core/HaloDiagnostics.h
    Core/AggregationGuardDiagnostics.h
    Core/RankLog.h
    Core/OptionSchema.h
    Core/EnvironmentNames.h
    Core/WordDigest.h
)

set(FE_CORE_SOURCES
    Core/Logger.cpp
    Core/DeterministicParallel.cpp
    Core/HaloDiagnostics.cpp
    Core/AggregationGuardDiagnostics.cpp
    Core/EnvironmentNames.cpp
)

# Math module sources
set(FE_MATH_HEADERS
    Math/AlignedAllocator.h
    Math/TypeTraits.h
    Math/Vector.h
    Math/Matrix.h
    Math/VoigtNotation.h
    Math/Rotations.h
    Math/Eigensolvers.h
    Math/Interpolation.h
    Math/FiniteDifference.h
    Math/QuadratureSupport.h
    Math/SIMD.h
    Math/ExpressionOps.h
    Math/VectorExpr.h
    Math/MatrixExpr.h
    Math/Tensor.h
    Math/MathUtils.h
    Math/MathConstants.h
    Math/IntegerMath.h
    Math/PyramidTensorCoordinates.h
    Math/DenseLinearAlgebra.h
    Math/DenseTransformFallback.h
    Math/LU.h
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Math/DenseTransformKernels.h")
    list(APPEND FE_MATH_HEADERS Math/DenseTransformKernels.h)
endif()

set(FE_MATH_SOURCES
    Math/DenseLinearAlgebra.cpp
    Math/DenseExactDyadic.cpp
)

# NOTE: These modules are planned but not yet implemented
# They are commented out until the files are created

# Basis function sources
	set(FE_BASIS_HEADERS
	    Basis/BasisExceptions.h
	    Basis/BasisFunction.h
	    Basis/BasisIntegerMath.h
	    Basis/BasisTraits.h
	    Basis/LagrangeBasis.h
	    Basis/HierarchicalBasis.h
	    Basis/OrthogonalPolynomials.h
	    Basis/VectorBasis.h
	    Basis/VectorBasisModalPolynomial.h
	    Basis/CompatibleTensorVectorBasis.h
	    Basis/TensorBasis.h
	    Basis/BernsteinBasis.h
	    Basis/BSplineBasis.h
	    Basis/NURBSTensorBasis.h
	    Basis/SpectralBasis.h
	    Basis/SerendipityBasis.h
	    Basis/BasisCache.h
	    Basis/BatchEvaluator.h
	    Basis/BasisFactory.h
	    Basis/HermiteBasis.h
	    Basis/BubbleBasis.h
	    Basis/ModalTransform.h
	    Basis/NodeOrderingConventions.h
	)

    set(FE_BASIS_PRIVATE_HEADERS
        Basis/BasisTolerance.h
        Basis/DenseMatrixUtils.h
        Basis/LagrangeBasisFast.h
        Basis/LagrangeBasisPyramid.h
        Basis/PyramidModalBasis.h
        Basis/LagrangeBasisSimplex.h
        Basis/LagrangeBasisUtility.h
        Basis/ReferenceDerivativeJet.h
        Basis/VectorBasisDirectSeeds.h
        Basis/VectorBasisEvaluationHelpers.h
        Basis/VectorBasisRtConstruction.h
    )

	set(FE_BASIS_SOURCES
	    Basis/BasisFunction.cpp
	    Basis/LagrangeBasis.cpp
	    Basis/LagrangeBasisPyramid.cpp
	    Basis/LagrangeBasisSimplex.cpp
	    Basis/HierarchicalBasis.cpp
	    Basis/OrthogonalPolynomials.cpp
	    Basis/VectorBasis.cpp
	    Basis/VectorBasisBDM.cpp
	    Basis/VectorBasisDirectSeeds.cpp
	    Basis/VectorBasisDofAssociations.cpp
	    Basis/VectorBasisEvaluationHelpers.cpp
	    Basis/VectorBasisNedelec.cpp
	    Basis/VectorBasisRaviartThomas.cpp
	    Basis/VectorBasisRtConstruction.cpp
	    Basis/CompatibleTensorVectorBasis.cpp
	    Basis/TensorBasis.cpp
	    Basis/BernsteinBasis.cpp
	    Basis/BSplineBasis.cpp
	    Basis/NURBSTensorBasis.cpp
	    Basis/SpectralBasis.cpp
	    Basis/SerendipityBasis.cpp
	    Basis/BasisCache.cpp
	    Basis/BatchEvaluator.cpp
	    Basis/BasisFactory.cpp
	    Basis/HermiteBasis.cpp
	    Basis/BubbleBasis.cpp
	    Basis/ModalTransform.cpp
	    Basis/NodeOrderingConventions.cpp
	)
    set(_FE_VECTOR_BASIS_RUNTIME_SOURCES
        Basis/VectorBasisBDM_Runtime.cpp
        Basis/VectorBasisNedelec_Runtime.cpp
        Basis/VectorBasisRaviartThomas_Runtime.cpp
    )
    set(_FE_VECTOR_BASIS_RUNTIME_AVAILABLE TRUE)
    foreach(_fe_vector_basis_runtime_source
            IN LISTS _FE_VECTOR_BASIS_RUNTIME_SOURCES)
        if(NOT EXISTS
           "${CMAKE_CURRENT_SOURCE_DIR}/${_fe_vector_basis_runtime_source}")
            set(_FE_VECTOR_BASIS_RUNTIME_AVAILABLE FALSE)
        endif()
    endforeach()
    if(_FE_VECTOR_BASIS_RUNTIME_AVAILABLE)
        list(APPEND FE_BASIS_SOURCES ${_FE_VECTOR_BASIS_RUNTIME_SOURCES})
    else()
        list(APPEND FE_BASIS_SOURCES
            Basis/VectorBasisRuntimeUnavailable.cpp)
    endif()

# Quadrature sources
set(FE_QUADRATURE_HEADERS
    Quadrature/QuadratureRule.h
    Quadrature/GaussQuadrature.h
    Quadrature/GaussLobattoQuadrature.h
    Quadrature/TriangleQuadrature.h
    Quadrature/TetrahedronQuadrature.h
    Quadrature/QuadrilateralQuadrature.h
    Quadrature/HexahedronQuadrature.h
    Quadrature/WedgeQuadrature.h
    Quadrature/PyramidQuadrature.h
    Quadrature/CompositeQuadrature.h
    Quadrature/AdaptiveQuadrature.h
    Quadrature/SingularQuadrature.h
    Quadrature/SurfaceQuadrature.h
    Quadrature/QuadratureFactory.h
    Quadrature/QuadratureCache.h
    Quadrature/ReferenceMonomialIntegrals.h
    Quadrature/ImplicitBoundaryIntersectionQuadrature.h
    Quadrature/PositionBasedParams.h
    Quadrature/PositionBasedTriangleQuadrature.h
    Quadrature/PositionBasedTetrahedronQuadrature.h
    Quadrature/SymmetricTriangleQuadrature.h
    Quadrature/SymmetricTetrahedronQuadrature.h
)

set(FE_QUADRATURE_SOURCES
    Quadrature/GaussQuadrature.cpp
    Quadrature/GaussLobattoQuadrature.cpp
    Quadrature/TriangleQuadrature.cpp
    Quadrature/TetrahedronQuadrature.cpp
    Quadrature/QuadrilateralQuadrature.cpp
    Quadrature/HexahedronQuadrature.cpp
    Quadrature/WedgeQuadrature.cpp
    Quadrature/PyramidQuadrature.cpp
    Quadrature/CompositeQuadrature.cpp
    Quadrature/AdaptiveQuadrature.cpp
    Quadrature/SingularQuadrature.cpp
    Quadrature/SurfaceQuadrature.cpp
    Quadrature/QuadratureFactory.cpp
    Quadrature/QuadratureCache.cpp
    Quadrature/ReferenceMonomialIntegrals.cpp
    Quadrature/ImplicitBoundaryIntersectionQuadrature.cpp
    Quadrature/PositionBasedTriangleQuadrature.cpp
    Quadrature/PositionBasedTetrahedronQuadrature.cpp
    Quadrature/SymmetricTriangleQuadrature.cpp
    Quadrature/SymmetricTetrahedronQuadrature.cpp
)

# Element sources
set(FE_ELEMENTS_HEADERS
    Elements/Element.h
    Elements/ReferenceElement.h
    Elements/LagrangeElement.h
    Elements/DiscontinuousElement.h
    Elements/VectorElement.h
    Elements/SpectralElement.h
    Elements/GeneralBasisElement.h
    Elements/MixedElement.h
    Elements/CompositeElement.h
    Elements/ElementTransform.h
    Elements/ElementFactory.h
    Elements/ElementCache.h
    Elements/ElementValidator.h
)

set(FE_ELEMENTS_SOURCES
    Elements/ReferenceElement.cpp
    Elements/LagrangeElement.cpp
    Elements/VectorElement.cpp
    Elements/SpectralElement.cpp
    Elements/GeneralBasisElement.cpp
    Elements/MixedElement.cpp
    Elements/CompositeElement.cpp
    Elements/ElementTransform.cpp
    Elements/ElementFactory.cpp
    Elements/ElementCache.cpp
    Elements/ElementValidator.cpp
)

set(FE_SPACES_HEADERS
    Spaces/FunctionSpace.h
    Spaces/H1Space.h
    Spaces/C1Space.h
    Spaces/HCurlSpace.h
    Spaces/HDivSpace.h
    Spaces/L2Space.h
    Spaces/ProductSpace.h
    Spaces/MixedSpace.h
    Spaces/TraceSpace.h
    Spaces/MortarSpace.h
    Spaces/GlobalSpace.h
    Spaces/CompositeSpace.h
    Spaces/EnrichedSpace.h
    Spaces/AdaptiveSpace.h
    Spaces/SpaceFactory.h
    Spaces/SpaceInterpolation.h
    Spaces/SpaceCompatibility.h
    Spaces/VectorComponentExtractor.h
    Spaces/DGOperators.h
    Spaces/FaceRestriction.h
    Spaces/OrientationManager.h
    Spaces/SpaceCache.h
    Spaces/SpaceWorkspace.h
    Spaces/GenericBasisSpace.h
)

set(FE_SPACES_SOURCES
    Spaces/FunctionSpace.cpp
    Spaces/H1Space.cpp
    Spaces/C1Space.cpp
    Spaces/L2Space.cpp
    Spaces/HCurlSpace.cpp
    Spaces/HDivSpace.cpp
    Spaces/ProductSpace.cpp
    Spaces/MixedSpace.cpp
    Spaces/TraceSpace.cpp
    Spaces/MortarSpace.cpp
    Spaces/GlobalSpace.cpp
    Spaces/CompositeSpace.cpp
    Spaces/EnrichedSpace.cpp
    Spaces/AdaptiveSpace.cpp
    Spaces/SpaceFactory.cpp
    Spaces/SpaceInterpolation.cpp
    Spaces/SpaceCompatibility.cpp
    Spaces/VectorComponentExtractor.cpp
    Spaces/DGOperators.cpp
    Spaces/FaceRestriction.cpp
    Spaces/OrientationManager.cpp
    Spaces/SpaceCache.cpp
    Spaces/SpaceWorkspace.cpp
    Spaces/GenericBasisSpace.cpp
)

# DOF management sources
set(FE_DOFS_HEADERS
    Dofs/DofMap.h
    Dofs/DofIndexSet.h
    Dofs/DofHandler.h
    Dofs/DofConstraints.h
    Dofs/ConstrainedAssembly.h
    Dofs/EntityDofMap.h
    Dofs/DofTools.h
    Dofs/DofNumbering.h
    Dofs/MeshTopologyBuilder.h
    Dofs/FieldDofMap.h
    Dofs/SubspaceView.h
    Dofs/DofGraph.h
    Dofs/BlockDofMap.h
    Dofs/GhostDofManager.h
)

set(FE_DOFS_SOURCES
    Dofs/DofMap.cpp
    Dofs/DofIndexSet.cpp
    Dofs/DofHandler.cpp
    Dofs/DofConstraints.cpp
    Dofs/ConstrainedAssembly.cpp
    Dofs/EntityDofMap.cpp
    Dofs/DofTools.cpp
    Dofs/DofNumbering.cpp
    Dofs/MeshTopologyBuilder.cpp
    Dofs/FieldDofMap.cpp
    Dofs/SubspaceView.cpp
    Dofs/DofGraph.cpp
    Dofs/BlockDofMap.cpp
    Dofs/GhostDofManager.cpp
)

# Constraint sources
set(FE_CONSTRAINTS_HEADERS
    Constraints/AffineConstraints.h
    Constraints/Constraint.h
    Constraints/ConstraintDependency.h
    Constraints/DirichletBC.h
    Constraints/PeriodicBC.h
    Constraints/MultiPointConstraint.h
    Constraints/GlobalConstraint.h
    Constraints/ConstraintDistributor.h
    Constraints/ParallelConstraints.h
    Constraints/ConstraintTools.h
    Constraints/ConstraintTransform.h
    Constraints/GaugeDiagnostics.h
    Constraints/GaugeRegistry.h
    Constraints/CoupledFieldGaugeConstraint.h
    Constraints/SystemConstraint.h
    Constraints/SystemConstraints.h
    Constraints/ConstraintPlan.h
    Constraints/InterfaceMeasureGaugeAnchor.h
    Constraints/StrongDirichletConstraint.h
    Constraints/VertexDirichletConstraint.h
    Constraints/LevelSetActiveSideVertexDirichletConstraint.h
    Constraints/SupportRestrictionConstraint.h
    Constraints/AuxiliaryDrivenDirichletConstraint.h
    Constraints/HCurlTangentialConstraint.h
    Constraints/HDivNormalConstraint.h
    Constraints/NormalComponentConstraint.h
    Constraints/BoundaryDofOwnerCompletion.h
    Constraints/BoundaryFieldTrace.h
)

set(FE_CONSTRAINTS_SOURCES
    Constraints/AffineConstraints.cpp
    Constraints/ConstraintDependency.cpp
    Constraints/DirichletBC.cpp
    Constraints/PeriodicBC.cpp
    Constraints/MultiPointConstraint.cpp
    Constraints/GlobalConstraint.cpp
    Constraints/ConstraintDistributor.cpp
    Constraints/ParallelConstraints.cpp
    Constraints/ConstraintTools.cpp
    Constraints/ConstraintTransform.cpp
    Constraints/GaugeDiagnostics.cpp
    Constraints/GaugeRegistry.cpp
    Constraints/CoupledFieldGaugeConstraint.cpp
    Constraints/SystemConstraints.cpp
    Constraints/StrongDirichletConstraint.cpp
    Constraints/VertexDirichletConstraint.cpp
    Constraints/LevelSetActiveSideVertexDirichletConstraint.cpp
    Constraints/SupportRestrictionConstraint.cpp
    Constraints/AuxiliaryDrivenDirichletConstraint.cpp
    Constraints/HCurlTangentialConstraint.cpp
    Constraints/HDivNormalConstraint.cpp
    Constraints/NormalComponentConstraint.cpp
    Constraints/BoundaryDofOwnerCompletion.cpp
)

# Analysis sources (problem property inference)
set(FE_ANALYSIS_HEADERS
    Analysis/ProblemAnalysisTypes.h
    Analysis/AnalysisSummaryTypes.h
    Analysis/AnalysisSummaryMatching.h
    Analysis/AnalysisSummaryProducer.h
    Analysis/ProblemAnalysisContext.h
    Analysis/ProblemAnalyzer.h
    Analysis/FormulationRecord.h
    Analysis/ConstitutiveLawMetadata.h
    Analysis/FormRuntimeMetadata.h
    Analysis/FormAnalysisBridge.h
    Analysis/FormExprScanner.h
    Analysis/FormStructureAnalyzer.h
    Analysis/KernelAnalyzer.h
    Analysis/CouplingGraphAnalyzer.h
    Analysis/ConstraintRangeCertificate.h
    Analysis/ConstraintRangeRecordVocabulary.h
    Analysis/RowContributionObserver.h
    Analysis/ConstraintRankAnalyzer.h
    Analysis/MixedOperatorAnalyzer.h
    Analysis/OperatorClassAnalyzer.h
    Analysis/StabilizationAnalyzer.h
    Analysis/CompatibilityAnalyzer.h
    Analysis/TopologyScopeAnalyzer.h
    Analysis/InterfaceValidationAnalyzer.h
    Analysis/InfSupAnalyzer.h
    Analysis/ConservationAnalyzer.h
    Analysis/DAEStructureAnalyzer.h
    Analysis/SpaceCompatibilityAnalyzer.h
    Analysis/TransportCharacterAnalyzer.h
    Analysis/DiscreteMonotonicityAnalyzer.h
    Analysis/MeshGeometryAnalyzer.h
    Analysis/AdvancedStabilityAnalyzers.h
    Analysis/SolverCompatibilityAnalyzer.h
    Analysis/NumericSummaryPlanner.h
    Analysis/SparseMatrixSummaryScanner.h
    Analysis/FortinOperatorAutogeneration.h
    Analysis/ContributionDescriptor.h
    Analysis/FormContributionLowerer.h
    Analysis/BoundaryConditionDescriptor.h
    Analysis/TopologyAnalysisContext.h
    Analysis/InterfaceTopologyContext.h
    Analysis/ConstraintAnalysisSummary.h
    Analysis/DiscreteEnergyIdentity.h
    Analysis/RowConsistencyHarness.h
    Analysis/SaddlePointSchurSpectrum.h
    Analysis/GradientVisibilityCertificate.h
)

set(FE_ANALYSIS_SOURCES
    Analysis/ProblemAnalysisTypes.cpp
    Analysis/ProblemAnalysisContext.cpp
    Analysis/ProblemAnalyzer.cpp
    Analysis/FormAnalysisBridge.cpp
    Analysis/FormExprScanner.cpp
    Analysis/FormStructureAnalyzer.cpp
    Analysis/BoundaryConditionDescriptor.cpp
    Analysis/TopologyAnalysisContext.cpp
    Analysis/ConstraintAnalysisSummary.cpp
    Analysis/KernelAnalyzer.cpp
    Analysis/CouplingGraphAnalyzer.cpp
    Analysis/ConstraintRangeCertificate.cpp
    Analysis/ConstraintRangeCertificateLog.cpp
    Analysis/RowContributionObserver.cpp
    Analysis/ConstraintRankAnalyzer.cpp
    Analysis/MixedOperatorAnalyzer.cpp
    Analysis/OperatorClassAnalyzer.cpp
    Analysis/StabilizationAnalyzer.cpp
    Analysis/CompatibilityAnalyzer.cpp
    Analysis/TopologyScopeAnalyzer.cpp
    Analysis/InterfaceValidationAnalyzer.cpp
    Analysis/InfSupAnalyzer.cpp
    Analysis/ConservationAnalyzer.cpp
    Analysis/DAEStructureAnalyzer.cpp
    Analysis/SpaceCompatibilityAnalyzer.cpp
    Analysis/TransportCharacterAnalyzer.cpp
    Analysis/DiscreteMonotonicityAnalyzer.cpp
    Analysis/MeshGeometryAnalyzer.cpp
    Analysis/AdvancedStabilityAnalyzers.cpp
    Analysis/SolverCompatibilityAnalyzer.cpp
    Analysis/NumericSummaryPlanner.cpp
    Analysis/AnalysisSummaryProducer.cpp
    Analysis/SparseMatrixSummaryScanner.cpp
    Analysis/FortinOperatorAutogeneration.cpp
    Analysis/ContributionDescriptor.cpp
    Analysis/FormContributionLowerer.cpp
    Analysis/DiscreteEnergyIdentity.cpp
    Analysis/RowConsistencyHarness.cpp
    Analysis/SaddlePointSchurSpectrum.cpp
    Analysis/GradientVisibilityCertificate.cpp
)

# Assembly sources
set(FE_ASSEMBLY_HEADERS
    # Phase 1: CORE
    Assembly/Assembler.h
    Assembly/AssemblerSelection.h
    Assembly/GlobalSystemView.h
    Assembly/AssemblyKernel.h
    Assembly/AssemblyContext.h
    Assembly/ContactPairContext.h
    Assembly/CutDomainAssembler.h
    Assembly/CutIntegrationContext.h
    Assembly/CutFieldDofMaps.h
    Assembly/CutVolumeEpochCache.h
    Assembly/BackgroundEntityMeasures.h
    Assembly/BatchedProjection.h
    Assembly/BatchedStiffness.h
    Analysis/GeneratedBoundaryAggregateTraceCertificate.h
    Assembly/InterfacePairContext.h
    Assembly/GeometricNonlinearityHooks.h
    Assembly/JIT/KernelArgs.h
    Assembly/JIT/FieldSolutions.h
    Assembly/TimeIntegrationContext.h
    Assembly/StandardAssembler.h
    Assembly/AssemblyThreadPool.h
    Assembly/ConcurrentCompute.h
    Assembly/DeferredInsertBuffer.h
    Assembly/ParallelAssembler.h
    Assembly/GhostContributionManager.h
    # Phase 2: HIGH priority
    Assembly/AssemblyLoop.h
    Assembly/AssemblyConstraintDistributor.h
    Assembly/NonlinearAssemblyDriver.h
    Assembly/ColoredAssembler.h
    Assembly/MatrixFreeAssembler.h
    Assembly/BlockAssembler.h
    # Phase 3: MEDIUM priority
    Assembly/FunctionalAssembler.h
    Assembly/WorkStreamAssembler.h
    Assembly/CachedAssembler.h
    Assembly/DecoratorAssembler.h
    Assembly/ScheduledAssembler.h
    Assembly/VectorizedAssembler.h
    Assembly/VectorizationHelper.h
    Assembly/SymbolicAssembler.h
    Assembly/DeviceAssembler.h
    # Phase 4: LOW priority / Advanced
    Assembly/AssemblyScheduler.h
    Assembly/AssemblyStatistics.h
)

set(FE_ASSEMBLY_SOURCES
    # Phase 1: CORE
    Assembly/GlobalSystemView.cpp
    Assembly/AssemblyKernel.cpp
    Assembly/AssemblyContext.cpp
    Assembly/CutIntegrationContext.cpp
    Assembly/BackgroundEntityMeasures.cpp
    Assembly/BatchedProjection.cpp
    Assembly/BatchedStiffness.cpp
    Assembly/StandardAssembler.cpp
    Assembly/AssemblyThreadPool.cpp
    Constraints/SmallCutAggregationConstraint.cpp
    Constraints/ContactPointVelocityConstraint.cpp
    Constraints/ConstraintPlan.cpp
    Constraints/InterfaceMeasureGaugeAnchor.cpp
    Analysis/GeneratedBoundaryAggregateTraceCertificate.cpp
    Assembly/AssemblerFactory.cpp
    Assembly/ParallelAssembler.cpp
    Assembly/GhostContributionManager.cpp
    # Phase 2: HIGH priority
    Assembly/AssemblyLoop.cpp
    Assembly/AssemblyConstraintDistributor.cpp
    Assembly/NonlinearAssemblyDriver.cpp
    Assembly/ColoredAssembler.cpp
    Assembly/MatrixFreeAssembler.cpp
    Assembly/BlockAssembler.cpp
    # Phase 3: MEDIUM priority
    Assembly/FunctionalAssembler.cpp
    Assembly/WorkStreamAssembler.cpp
    Assembly/CachedAssembler.cpp
    Assembly/VectorizationHelper.cpp
    Assembly/SymbolicAssembler.cpp
    Assembly/DeviceAssembler.cpp
    # Phase 4: LOW priority / Advanced
    Assembly/AssemblyScheduler.cpp
    Assembly/AssemblyStatistics.cpp
)

if(FE_WITH_MESH)
    list(APPEND FE_ASSEMBLY_HEADERS
        Assembly/CompositeMeshAccess.h
        Assembly/MeshAccess.h
    )
    list(APPEND FE_ASSEMBLY_SOURCES
        Assembly/CompositeMeshAccess.cpp
        Assembly/MeshAccess.cpp
    )
endif()

# Geometry sources
set(FE_GEOMETRY_HEADERS
    Geometry/GeometryMapping.h
    Geometry/GeometryFrameUtils.h
    Geometry/CutQuadrature.h
    Geometry/CutQuadratureMapping.h
    Interfaces/CutInterfaceFieldEvaluation.h
    Interfaces/SnapshotFieldEvaluator.h
    Interfaces/LevelSetGeometrySnapshot.h
    Interfaces/MaterialInterfaceTransportVelocity.h
    Interfaces/GeneratedActiveBoundaryDomain.h
    Interfaces/GeneratedInterfaceBoundaryIntersectionDomain.h
    Interfaces/LevelSetInterfaceDiagnostics.h
    Interfaces/LevelSetInterfaceGeometryWriter.h
    Interfaces/LevelSetInterfaceBuilder.h
    Interfaces/PlanarMaterialCut.h
    Interfaces/detail/PlanarMaterialBalanceGeometry.h
    Interfaces/detail/PlanarMaterialSweptEdge.h
    Interfaces/detail/PlanarMaterialCutBuilder.h
    Interfaces/LevelSetInterfaceDomain.h
    Interfaces/detail/ProducerArithmeticAssessment.h
    Geometry/FrameAwareTransform.h
    Geometry/MovingFrame.h
    Geometry/RegionFrameBinding.h
    Geometry/FiniteDeformationKinematics.h
    Geometry/FrameGeometry.h
    Geometry/LinearMapping.h
    Geometry/IsoparametricMapping.h
    Geometry/SubparametricMapping.h
    Geometry/SuperparametricMapping.h
    Geometry/JacobianCache.h
    Geometry/MetricTensor.h
    Geometry/SurfaceGeometry.h
    Geometry/CurveGeometry.h
    Geometry/InverseMapping.h
    Geometry/GeometryValidator.h
    Geometry/MappingFactory.h
    Geometry/NearestPointIndex.h
    Geometry/PushForward.h
    Geometry/GeometryQuadrature.h
)

set(FE_GEOMETRY_SOURCES
    Geometry/FrameGeometry.cpp
    Geometry/CutQuadrature.cpp
    Geometry/CutQuadratureMapping.cpp
    Interfaces/CutInterfaceFieldEvaluation.cpp
    Interfaces/SnapshotFieldEvaluator.cpp
    Interfaces/LevelSetGeometrySnapshot.cpp
    Interfaces/MaterialInterfaceTransportVelocity.cpp
    Interfaces/GeneratedActiveBoundaryDomain.cpp
    Interfaces/GeneratedInterfaceBoundaryIntersectionDomain.cpp
    Interfaces/LevelSetInterfaceDiagnostics.cpp
    Interfaces/LevelSetInterfaceGeometryWriter.cpp
    Interfaces/LevelSetInterfaceBuilder.cpp
    Interfaces/PlanarMaterialCut.cpp
    Interfaces/PlanarMaterialSweptContact.cpp
    Interfaces/detail/ProducerArithmeticAssessment.cpp
    Geometry/FrameAwareTransform.cpp
    Geometry/MovingFrame.cpp
    Geometry/RegionFrameBinding.cpp
    Geometry/FiniteDeformationKinematics.cpp
    Geometry/LinearMapping.cpp
    Geometry/IsoparametricMapping.cpp
    Geometry/InverseMapping.cpp
    Geometry/JacobianCache.cpp
    Geometry/MetricTensor.cpp
    Geometry/SurfaceGeometry.cpp
    Geometry/CurveGeometry.cpp
    Geometry/GeometryValidator.cpp
    Geometry/MappingFactory.cpp
    Geometry/PushForward.cpp
    Geometry/GeometryQuadrature.cpp
)

set(FE_LEVELSET_HEADERS
    LevelSet/LevelSet.h
    LevelSet/LevelSetConservativePhaseOperator.h
    LevelSet/LevelSetConservativePhaseArtifact.h
    LevelSet/LevelSetConservativePhaseState.h
    LevelSet/LevelSetConservativePhaseTransport.h
    LevelSet/LevelSetConservativePhaseRegions.h
    LevelSet/LevelSetConservativePhaseWorkflow.h
    LevelSet/LevelSetOptions.h
    LevelSet/LevelSetRecordLabels.h
    LevelSet/ConservativePhaseRecordSchema.h
    LevelSet/LevelSetTransport.h
    LevelSet/LevelSetVelocityExtensionConstraint.h
    LevelSet/LevelSetCellEvaluator.h
    LevelSet/LevelSetCutVolumeMeasures.h
    LevelSet/LevelSetCutTopology.h
    LevelSet/LevelSetInterfaceLifecycle.h
    LevelSet/LevelSetMaintenanceSchedule.h
    LevelSet/LevelSetMaintenanceSubstage.h
    LevelSet/Maintenance/LevelSetMaintenanceConfiguration.h
    LevelSet/Maintenance/LevelSetMaintenancePipeline.h
    LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h
    LevelSet/Maintenance/MaintenanceSubstageLedger.h
    LevelSet/Maintenance/LevelSetWallAwareMaintenance.h
    LevelSet/LevelSetImplicitCutQuadratureBackend.h
    LevelSet/LevelSetVolume.h
    LevelSet/LevelSetVolumeConstrainedMinimizer.h
    LevelSet/LevelSetKinematicReconciliation.h
    LevelSet/LevelSetPhaseGeometryReconciliation.h
    LevelSet/LevelSetSignDefinitePatchBounds.h
    LevelSet/LevelSetInterfacePreservingRedistancing.h
    LevelSet/LevelSetInterfacePreservingRedistancing3D.h
    LevelSet/LevelSetContactCellConstraint.h
    LevelSet/LevelSetDiagnostics.h
    LevelSet/LevelSetGeometry.h
    LevelSet/AcceptedInterfaceRecords.h
    LevelSet/EnergyBalanceStepParticipant.h
    LevelSet/LevelSetSideSupport.h
    LevelSet/LevelSetRestart.h
)

set(FE_LEVELSET_SOURCES
    LevelSet/LevelSetConservativePhaseOperator.cpp
    LevelSet/LevelSetConservativePhaseArtifact.cpp
    LevelSet/LevelSetConservativePhaseState.cpp
    LevelSet/LevelSetConservativePhaseTransport.cpp
    LevelSet/LevelSetConservativePhaseRegions.cpp
    LevelSet/LevelSetConservativePhaseWorkflow.cpp
    LevelSet/LevelSetTransport.cpp
    LevelSet/LevelSetVelocityExtensionConstraint.cpp
    LevelSet/LevelSetCellEvaluator.cpp
    LevelSet/LevelSetCutVolumeMeasures.cpp
    LevelSet/LevelSetCutTopology.cpp
    LevelSet/LevelSetInterfaceLifecycle.cpp
    LevelSet/LevelSetImplicitCutQuadratureBackend.cpp
    LevelSet/LevelSetMaintenanceSchedule.cpp
    LevelSet/Maintenance/LevelSetMaintenancePipeline.cpp
    LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.cpp
    LevelSet/Maintenance/MaintenanceSubstageLedger.cpp
    LevelSet/Maintenance/LevelSetWallAwareMaintenance.cpp
    LevelSet/LevelSetVolume.cpp
    LevelSet/LevelSetVolumeConstrainedMinimizer.cpp
    LevelSet/LevelSetKinematicReconciliation.cpp
    LevelSet/LevelSetPhaseGeometryReconciliation.cpp
    LevelSet/LevelSetSignDefinitePatchBounds.cpp
    LevelSet/LevelSetInterfacePreservingRedistancing.cpp
    LevelSet/LevelSetInterfacePreservingRedistancing3D.cpp
    LevelSet/LevelSetDiagnostics.cpp
    LevelSet/LevelSetGeometry.cpp
    LevelSet/AcceptedInterfaceRecords.cpp
    LevelSet/EnergyBalanceStepParticipant.cpp
    LevelSet/LevelSetSideSupport.cpp
    LevelSet/LevelSetRestart.cpp
)

if(FE_WITH_MESH)
    # The generated cut-geometry lifecycle keeps the level set in a vertex
    # field of the primary mesh.
    list(APPEND FE_LEVELSET_HEADERS
        LevelSet/LevelSetGeometryService.h
    )
    list(APPEND FE_LEVELSET_SOURCES
        LevelSet/LevelSetGeometryService.cpp
    )
endif()

if(FE_WITH_MESH AND FE_ENABLE_ASSEMBLY)
    list(APPEND FE_LEVELSET_HEADERS LevelSet/PlanarMaterialSignedDistance.h)
    list(APPEND FE_LEVELSET_SOURCES LevelSet/PlanarMaterialSignedDistance.cpp)
endif()

# The PDE velocity extension works on the Mesh library's distributed mesh.
if(FE_WITH_MESH)
    list(APPEND FE_LEVELSET_HEADERS
        LevelSet/Extension/LevelSetPdeVelocityExtension.h
        LevelSet/Extension/LevelSetVelocityExtensionRefresh.h
        LevelSet/Extension/LevelSetVelocityExtensionSeed.h
        LevelSet/Extension/LevelSetVelocityExtensionWall.h
    )
    list(APPEND FE_LEVELSET_SOURCES
        LevelSet/Extension/LevelSetPdeVelocityExtension.cpp
        LevelSet/Extension/LevelSetVelocityExtensionRefresh.cpp
        LevelSet/Extension/LevelSetVelocityExtensionSeed.cpp
    )
endif()

# Auxiliary sources (auxiliary state subsystem, extracted from Systems)
set(FE_AUXILIARY_HEADERS
    Auxiliary/AuxiliaryState.h
    Auxiliary/AuxiliaryStateTypes.h
    Auxiliary/AuxiliaryStateStorage.h
    Auxiliary/AuxiliaryHistoryBuffer.h
    Auxiliary/AuxiliaryStateIndexing.h
    Auxiliary/AuxiliaryStateManager.h
    Auxiliary/AuxiliaryStateModel.h
    Auxiliary/AuxiliaryDerivativeProvider.h
    Auxiliary/AuxiliaryStateStepper.h
    Auxiliary/AuxiliaryInputRegistry.h
    Auxiliary/AuxiliaryCouplingGraph.h
    Auxiliary/AuxiliaryOperatorBuilder.h
    Auxiliary/AuxiliaryOperatorRegistry.h
    Auxiliary/AuxiliaryRowOwnership.h
    Auxiliary/AuxiliaryModelBuilder.h
    Auxiliary/AuxiliaryModelDSL.h
    Auxiliary/AuxiliaryBindings.h
    Auxiliary/AuxiliaryDAEAnalyzer.h
    Auxiliary/AuxiliaryInitializationSolver.h
    Auxiliary/AuxiliaryEventManager.h
    Auxiliary/AuxiliaryNonsmoothPolicy.h
    Auxiliary/AuxiliaryHistoryService.h
    Auxiliary/AuxiliaryTransferOperator.h
    Auxiliary/AuxiliaryMultirateScheduler.h
)

set(FE_AUXILIARY_SOURCES
    Auxiliary/AuxiliaryStateStorage.cpp
    Auxiliary/AuxiliaryHistoryBuffer.cpp
    Auxiliary/AuxiliaryStateIndexing.cpp
    Auxiliary/AuxiliaryStateManager.cpp
    Auxiliary/AuxiliaryDerivativeProvider.cpp
    Auxiliary/AuxiliaryStateStepper.cpp
    Auxiliary/AuxiliaryInputRegistry.cpp
    Auxiliary/AuxiliaryCouplingGraph.cpp
    Auxiliary/AuxiliaryOperatorBuilder.cpp
    Auxiliary/AuxiliaryOperatorRegistry.cpp
    Auxiliary/AuxiliaryRowOwnership.cpp
    Auxiliary/AuxiliaryModelBuilder.cpp
    Auxiliary/AuxiliaryBindings.cpp
    Auxiliary/AuxiliaryDAEAnalyzer.cpp
    Auxiliary/AuxiliaryInitializationSolver.cpp
    Auxiliary/AuxiliaryEventManager.cpp
    Auxiliary/AuxiliaryHistoryService.cpp
    Auxiliary/AuxiliaryTransferOperator.cpp
    Auxiliary/AuxiliaryMultirateScheduler.cpp
)

# Systems sources (requires FE/Assembly)
set(FE_SYSTEMS_HEADERS
    Systems/ALEBinding.h
    Systems/StageEndpointMap.h
    Systems/MeshDisplacementBinding.h
    Systems/ContactOperatorInvalidation.h
    Systems/CutIntegrationInvalidation.h
    Systems/ContactPenaltyKernel.h
    Systems/FEQuantityDefinition.h
    Systems/FEQuantityRegistry.h
    Systems/BoundaryConditionManager.h
    Systems/BoundaryReductionService.h
    Systems/AuxiliaryQuadratureLayout.h
    Systems/FEAdaptivityTransfer.h
    Systems/EnergyBalanceLedger.h
    Systems/ExactAccumulator.h
    Systems/FESystem.h
    Systems/FormsInstaller.h
    Systems/FormulationBuilder.h
    Systems/SummationRounding.h
    Systems/AcceptedStageRecords.h
    Systems/FunctionalForms.h
    Systems/FunctionalFormEvaluator.h
    Systems/MeshBoundaryKinematics.h
    Systems/VertexFieldInitialization.h
    Systems/MeshBoundaryRecordSupport.h
    Systems/MeshNormalConstraintStageMeasurements.h
    Systems/SnapshotFieldAccess.h
    Systems/FESystemHandle.h
    Systems/OperatorStageMetadata.h
    Systems/BoundedUpdatePolicy.h
    Systems/BoundaryDistanceService.h
    Interfaces/ContactLineGeometryCertificate.h
    Systems/DiagnosticRegistry.h
    Systems/FieldBinding.h
    Systems/FieldRegistry.h
    Systems/GeometricNonlinearity.h
    Systems/GeometryTransaction.h
    Systems/GlobalKernel.h
    Systems/GlobalKernelStateProvider.h
    Systems/GlobalRowKernel.h
    Systems/BorderedGlobalViews.h
    Systems/CellLocalCondensation.h
    Systems/InterfaceSideSplit.h
    Systems/MultiplierLowering.h
    Systems/MaterialStateProvider.h
    Systems/InterfaceOperators.h
    Systems/MeshSearchAccess.h
    Systems/MixedKernelPlan.h
    Systems/OperatorBackends.h
    Systems/OperatorRegistry.h
    Systems/SystemManifest.h
    Systems/PairedExchange.h
    Systems/ParameterRegistry.h
    Systems/TimeSeries.h
    Systems/SearchAccess.h
    Systems/SetupStoragePlan.h
    Systems/StateAdmissibility.h
    Systems/SurfaceContactKernel.h
    Systems/SystemAssembly.h
    Systems/SystemCollectives.h
    Dofs/PlanarMaterialP1Layout.h
    Dofs/LinearEdgeTrace.h
    Systems/PlanarMaterialP1Field.h
    Systems/PlanarMaterialComponentBalance.h
    Systems/PlanarMaterialP1Projection.h
    Systems/PlanarMaterialP1VertexTrace.h
    Systems/SystemSetup.h
    Systems/SystemState.h
    Systems/TimeIntegrator.h
    Systems/TransientSystem.h
    Systems/SystemsExceptions.h
)

set(FE_SYSTEMS_SOURCES
    Systems/ALEBinding.cpp
    Systems/MeshDisplacementBinding.cpp
    Systems/ContactOperatorInvalidation.cpp
    Systems/CutIntegrationInvalidation.cpp
    Systems/ContactPenaltyKernel.cpp
    Systems/FEAdaptivityTransfer.cpp
    Systems/AcceptedStageRecords.cpp
    Systems/EnergyBalanceLedger.cpp
    Systems/ExactAccumulator.cpp
    Systems/FunctionalForms.cpp
    Systems/FunctionalFormEvaluator.cpp
    Systems/FESystem.cpp
    Systems/MeshBoundaryKinematics.cpp
    Systems/VertexFieldInitialization.cpp
    Systems/MeshBoundaryRecordSupport.cpp
    Systems/MeshNormalConstraintStageMeasurements.cpp
    Systems/SnapshotFieldAccess.cpp
    Systems/FormsInstaller.cpp
    Systems/FormulationBuilder.cpp
    Systems/BoundedUpdatePolicy.cpp
    Systems/BoundaryDistanceService.cpp
    Interfaces/ContactLineGeometryCertificate.cpp
    Systems/DiagnosticRegistry.cpp
    Systems/FieldBinding.cpp
    Systems/FieldRegistry.cpp
    Systems/FieldStateRecords.cpp
    Systems/GeometryTransaction.cpp
    Systems/GlobalKernelStateProvider.cpp
    Systems/GlobalRowKernel.cpp
    Systems/BorderedGlobalViews.cpp
    Systems/CellLocalCondensation.cpp
    Systems/InterfaceSideSplit.cpp
    Systems/MaterialStateProvider.cpp
    Systems/InterfaceOperators.cpp
    Systems/MeshSearchAccess.cpp
    Systems/OperatorBackends.cpp
    Systems/OperatorRegistry.cpp
    Systems/SystemManifest.cpp
    Systems/PairedExchange.cpp
    Systems/ParameterRegistry.cpp
    Systems/TimeSeries.cpp
    Systems/StateAdmissibility.cpp
    Systems/SurfaceContactKernel.cpp
    Systems/SystemAssembly.cpp
    Systems/SystemCollectives.cpp
    Dofs/PlanarMaterialP1Layout.cpp
    Systems/PlanarMaterialP1Field.cpp
    Systems/PlanarMaterialTransport.cpp
    Systems/PlanarMaterialComponentBalance.cpp
    Systems/PlanarMaterialP1Projection.cpp
    Systems/PlanarMaterialP1VertexTrace.cpp
    Systems/SystemSetup.cpp
    Systems/TimeIntegrator.cpp
    Systems/BoundaryReductionService.cpp
    Systems/AuxiliaryQuadratureLayout.cpp
    Systems/FEQuantityRegistry.cpp
    Systems/TransientSystem.cpp
)

set(FE_POSTPROCESSING_HEADERS
    PostProcessing/DerivedResultTypes.h
    PostProcessing/DerivedResultBuilder.h
    PostProcessing/DerivedResultRegistry.h
    PostProcessing/DerivedResultEvaluator.h
    PostProcessing/DerivedResultOutput.h
    PostProcessing/ExposureAccumulator.h
    PostProcessing/Reduction.h
    PostProcessing/ScalarHistory.h
)

set(FE_POSTPROCESSING_SOURCES
    PostProcessing/DerivedResultTypes.cpp
    PostProcessing/DerivedResultRegistry.cpp
    PostProcessing/DerivedResultEvaluator.cpp
    PostProcessing/DerivedResultOutput.cpp
    PostProcessing/ExposureAccumulator.cpp
    PostProcessing/Reduction.cpp
    PostProcessing/ScalarHistory.cpp
)

# Forms sources (requires FE/Assembly; used by SymbolicAssembler)
set(FE_FORMS_HEADERS
    Forms/Forms.h
    Forms/Authoring.h
	    Forms/BoundaryConditions.h
	    Forms/BoundaryCondition.h
	    Forms/StandardBCs.h
	    Forms/NitscheBC.h
	    Forms/ConstraintBCs.h
    Forms/BoundaryFunctional.h
    Forms/NitscheTraceBilinearForm.h
	    Forms/AffineAnalysis.h
	    Forms/FormExpr.h
    Forms/CutCellForms.h
    Forms/IntegrationDomain.h
    Forms/FiniteDeformationForms.h
    Forms/CutSurfaceGeometry.h
    Forms/GeometrySensitivityEval.h
    Forms/MovingFrameForms.h
    Forms/MixedBlockKernelSet.h
    Forms/MonolithicCellKernel.h
    Forms/SymbolicDifferentiation.h
    Forms/Index.h
    Forms/Einsum.h
    Forms/Tensor/TensorIndex.h
    Forms/Tensor/TensorSymmetry.h
    Forms/Tensor/SpecialTensors.h
    Forms/Tensor/TensorContraction.h
    Forms/Tensor/TensorCanonicalize.h
    Forms/Tensor/TensorSimplify.h
    Forms/Tensor/TensorDifferentiation.h
	    Forms/Tensor/SymmetryOptimizer.h
	    Forms/Tensor/TensorCSE.h
	    Forms/Tensor/LoopStructure.h
	    Forms/Tensor/TensorAllocation.h
	    Forms/Tensor/TensorIR.h
	    Forms/Tensor/TensorInterpreter.h
    Forms/Tensor/SpectralEigen.h
	    Forms/Tensor/SpecialTensorDerivatives.h
    Forms/FormIR.h
    Forms/FormCompiler.h
    Forms/FormKernels.h
    Forms/Dual.h
    Forms/Value.h
    Forms/ConstitutiveModel.h
    Forms/BlockForm.h
	    Forms/Complex.h
	    Forms/PointEvaluator.h
	    Forms/JIT/ExternalCalls.h
	    Forms/JIT/InlinableConstitutiveModel.h
	    Forms/JIT/JITCacheKey.h
	    Forms/JIT/JITCompiler.h
	    Forms/JIT/JITEngine.h
	    Forms/JIT/JITObjectCacheFile.h
	    Forms/JIT/JITFormKernel.h
	    Forms/JIT/KernelIR.h
	    Forms/JIT/JITValidation.h
	    Forms/JIT/LLVMGen.h
	    Forms/JIT/LLVMTensorGen.h
	    Forms/JIT/LLVMJITBuildInfo.h
	    Forms/JIT/JITKernelWrapper.h
	    Forms/JIT/JITFunctionalKernelWrapper.h
	    Forms/Vocabulary.h
	    Forms/DynamicSubscale.h
		)

set(FE_FORMS_SOURCES
    Forms/FormExpr.cpp
	    Forms/DynamicSubscale.cpp
    Forms/Index.cpp
    Forms/Einsum.cpp
    Forms/Tensor/TensorIndex.cpp
    Forms/Tensor/TensorSymmetry.cpp
    Forms/Tensor/SpecialTensors.cpp
    Forms/Tensor/TensorContraction.cpp
    Forms/Tensor/TensorCanonicalize.cpp
    Forms/Tensor/TensorSimplify.cpp
    Forms/Tensor/TensorDifferentiation.cpp
	    Forms/Tensor/SymmetryOptimizer.cpp
	    Forms/Tensor/TensorCSE.cpp
	    Forms/Tensor/LoopStructure.cpp
	    Forms/Tensor/TensorAllocation.cpp
	    Forms/Tensor/TensorIR.cpp
	    Forms/Tensor/TensorInterpreter.cpp
    Forms/Tensor/SpectralEigen.cpp
	    Forms/Tensor/SpecialTensorDerivatives.cpp
    Forms/FormIR.cpp
    Forms/FormCompiler.cpp
    Forms/CutSurfaceGeometry.cpp
    Forms/GeometrySensitivityEval.cpp
    Forms/AffineAnalysis.cpp
	    Forms/BoundaryFunctional.cpp
    Forms/MixedBlockKernelSet.cpp
	    Forms/FormKernels.cpp
    Forms/MonolithicCellKernel.cpp
	    Forms/SymbolicDifferentiation.cpp
	    Forms/PointEvaluator.cpp
	    Forms/JIT/ExternalCalls.cpp
	    Forms/JIT/HardwareProfile.cpp
	    Forms/JIT/JITCacheKey.cpp
	    Forms/JIT/JITCompiler.cpp
	    Forms/JIT/JITEngine.cpp
	    Forms/JIT/JITObjectCacheFile.cpp
	    Forms/JIT/KernelIR.cpp
	    Forms/JIT/JITValidation.cpp
	    Forms/JIT/LLVMGen.cpp
	    Forms/JIT/LLVMTensorGen.cpp
	    Forms/JIT/LLVMJITBuildInfo.cpp
	    Forms/JIT/JITKernelWrapper.cpp
	    Forms/JIT/JITFunctionalKernelWrapper.cpp
		)

# TimeStepping sources (requires FE/Systems + FE/Assembly + FE/Backends)
	set(FE_TIMESTEPPING_HEADERS
	    TimeStepping/CollocationMethods.h
	    TimeStepping/FieldRepairPublication.h
	    TimeStepping/GeneratedState.h
	    TimeStepping/MovingMeshTimeIntegration.h
	    TimeStepping/TimeHistory.h
	    TimeStepping/MultiStageScheme.h
	    TimeStepping/NewtonSolver.h
	    TimeStepping/StepController.h
	    TimeStepping/VSVO_BDF_Controller.h
    TimeStepping/GeneralizedAlpha.h
    TimeStepping/DiscreteEnergyLaw.h
    TimeStepping/StepIntegration.h
    TimeStepping/OverlappingFieldInitialization.h
    TimeStepping/ConstantStepRequirement.h
    TimeStepping/NewmarkBeta.h
    TimeStepping/TimeSteppingUtils.h
    TimeStepping/TimeLoop.h
    TimeStepping/StepParticipants.h
    TimeStepping/MeshNormalStageParticipant.h
    TimeStepping/StepContext.h
)

	set(FE_TIMESTEPPING_SOURCES
	    TimeStepping/CollocationMethods.cpp
	    TimeStepping/FieldRepairPublication.cpp
	    TimeStepping/GeneratedState.cpp
	    TimeStepping/MovingMeshTimeIntegration.cpp
	    TimeStepping/TimeHistory.cpp
	    TimeStepping/TimeHistoryCheckpoint.cpp
	    TimeStepping/MultiStageScheme.cpp
	    TimeStepping/NewtonSolver.cpp
	    TimeStepping/StepController.cpp
	    TimeStepping/VSVO_BDF_Controller.cpp
    TimeStepping/GeneralizedAlpha.cpp
    TimeStepping/DiscreteEnergyLaw.cpp
    TimeStepping/StepIntegration.cpp
    TimeStepping/OverlappingFieldInitialization.cpp
    TimeStepping/NewmarkBeta.cpp
    TimeStepping/TimeLoop.cpp
    TimeStepping/StepParticipants.cpp
    TimeStepping/MeshNormalStageParticipant.cpp
)

# Constitutive sources (header-only; depends on FE/Forms boundary)
set(FE_CONSTITUTIVE_HEADERS
    Constitutive/ModelCRTP.h
    Constitutive/MetadataTaggedModel.h
    Constitutive/ValueChecks.h
    Constitutive/StateLayout.h
    Constitutive/StateView.h
    Constitutive/Parameters.h
    Constitutive/GlobalLaw.h
    Constitutive/StressTangentContract.h
)

# Sparsity pattern sources
set(FE_SPARSITY_HEADERS
    # Phase 1: CORE
    Sparsity/SparsityPattern.h
    Sparsity/DistributedSparsityPattern.h
    Sparsity/SparsityBuilder.h
    Sparsity/ParallelSparsity.h
    # Phase 2: HIGH priority
    Sparsity/ConstraintSparsityAugmenter.h
    Sparsity/DGSparsityBuilder.h
    Sparsity/SparsityPreallocation.h
    Sparsity/BlockSparsity.h
    Sparsity/CompressedSparsity.h
    Sparsity/SparsityFormat.h
    # Phase 3: MEDIUM priority
    Sparsity/SparsityTwoPassBuilder.h
    Sparsity/SparsityOps.h
    Sparsity/GraphSparsity.h
    Sparsity/SparsityOptimizer.h
    Sparsity/SparsityFactory.h
    # Phase 4: LOW priority / Advanced
    Sparsity/SparsityCache.h
    Sparsity/SparsityAnalyzer.h
    Sparsity/AdaptiveSparsity.h
)

set(FE_SPARSITY_SOURCES
    # Phase 1: CORE
    Sparsity/SparsityPattern.cpp
    Sparsity/DistributedSparsityPattern.cpp
    Sparsity/SparsityBuilder.cpp
    Sparsity/ParallelSparsity.cpp
    # Phase 2: HIGH priority
    Sparsity/ConstraintSparsityAugmenter.cpp
    Sparsity/DGSparsityBuilder.cpp
    Sparsity/SparsityPreallocation.cpp
    Sparsity/BlockSparsity.cpp
    Sparsity/CompressedSparsity.cpp
    Sparsity/SparsityFormat.cpp
    # Phase 3: MEDIUM priority
    Sparsity/SparsityTwoPassBuilder.cpp
    Sparsity/SparsityOps.cpp
    Sparsity/GraphSparsity.cpp
    Sparsity/SparsityOptimizer.cpp
    Sparsity/SparsityFactory.cpp
    # Phase 4: LOW priority / Advanced
    Sparsity/SparsityCache.cpp
    Sparsity/SparsityAnalyzer.cpp
    Sparsity/AdaptiveSparsity.cpp
)

# Backend interface sources (TODO: implement)
set(FE_BACKENDS_HEADERS
    Backends/Interfaces/BackendKind.h
    Backends/Interfaces/DofPermutation.h
    Backends/Interfaces/BackendFactory.h
    Backends/Interfaces/GenericVector.h
    Backends/Interfaces/GenericMatrix.h
    Backends/Interfaces/MatrixAssemblyError.h
    Backends/Interfaces/LinearSolver.h
    Backends/Interfaces/BlockVector.h
    Backends/Interfaces/BlockMatrix.h

    Backends/Utils/BackendOptions.h

    Backends/Eigen/EigenFactory.h
    Backends/Eigen/EigenVector.h
    Backends/Eigen/EigenMatrix.h
    Backends/Eigen/EigenLinearSolver.h

    Backends/FSILS/FsilsFactory.h
    Backends/FSILS/FsilsVector.h
    Backends/FSILS/FsilsMatrix.h
    Backends/FSILS/FsilsLinearSolver.h
    Backends/FSILS/FsilsSystemDump.h
    Backends/FSILS/FsilsAmg.h
    Backends/FSILS/FsilsBlockPreconditioners.h
    Backends/FSILS/FsilsDirectSolver.h
    Backends/MUMPS/MumpsDistributedSolver.h

    # Vendored FSILS linear solver (copy of Code/Source/liner_solver)
    Backends/FSILS/liner_solver/add_bc_mul.h
    Backends/FSILS/liner_solver/bcast.h
    Backends/FSILS/liner_solver/bicgs.h
    Backends/FSILS/liner_solver/block_schur_strategy_selector.h
    Backends/FSILS/liner_solver/cgrad.h
    Backends/FSILS/liner_solver/commu.h
    Backends/FSILS/liner_solver/dot.h
    Backends/FSILS/liner_solver/distributed_mpi_ops.h
    Backends/FSILS/liner_solver/distributed_low_rank_correction.h
    Backends/FSILS/liner_solver/distributed_solver_bundles.h
    Backends/FSILS/liner_solver/distributed_sparse_operator.h
    Backends/FSILS/liner_solver/fils_struct.hpp
    Backends/FSILS/liner_solver/fsils.hpp
    Backends/FSILS/liner_solver/fsils_api.hpp
    Backends/FSILS/liner_solver/fsils_std.h
    Backends/FSILS/liner_solver/ge.h
    Backends/FSILS/liner_solver/gmres.h
    Backends/FSILS/liner_solver/lhs.h
    Backends/FSILS/liner_solver/norm.h
    Backends/FSILS/liner_solver/ns_solver.h
    Backends/FSILS/liner_solver/omp_la.h
    Backends/FSILS/liner_solver/pc_gmres.h
    Backends/FSILS/liner_solver/precond.h
    Backends/FSILS/liner_solver/right_precond.h
    Backends/FSILS/liner_solver/spar_mul.h
    Backends/FSILS/liner_solver/two_lane.h

    Backends/PETSc/PetscUtils.h
    Backends/PETSc/PetscFactory.h
    Backends/PETSc/PetscVector.h
    Backends/PETSc/PetscMatrix.h
    Backends/PETSc/PetscLinearSolver.h

    Backends/Trilinos/TrilinosUtils.h
    Backends/Trilinos/TrilinosFactory.h
    Backends/Trilinos/TrilinosVector.h
    Backends/Trilinos/TrilinosMatrix.h
    Backends/Trilinos/TrilinosLinearSolver.h
)

set(FE_BACKENDS_SOURCES
    Backends/Interfaces/BackendKind.cpp
    Backends/Interfaces/BackendFactory.cpp
    Backends/Interfaces/BlockVector.cpp
    Backends/Interfaces/BlockMatrix.cpp

    Backends/Utils/BackendOptions.cpp

    Backends/Eigen/EigenFactory.cpp
    Backends/Eigen/EigenVector.cpp
    Backends/Eigen/EigenMatrix.cpp
    Backends/Eigen/EigenLinearSolver.cpp

    Backends/FSILS/FsilsFactory.cpp
    Backends/FSILS/FsilsVector.cpp
    Backends/FSILS/FsilsMatrix.cpp
    Backends/FSILS/FsilsLinearSolver.cpp
    Backends/FSILS/FsilsSystemDump.cpp
    Backends/FSILS/FsilsAmg.cpp
    Backends/FSILS/FsilsBlockPreconditioners.cpp
    Backends/FSILS/FsilsDirectSolver.cpp
    Backends/MUMPS/MumpsDistributedSolver.cpp
    Backends/FSILS/FsilsLegacyStatics.cpp

    # Vendored FSILS linear solver (copy of Code/Source/liner_solver)
    Backends/FSILS/liner_solver/add_bc_mul.cpp
    Backends/FSILS/liner_solver/bcast.cpp
    Backends/FSILS/liner_solver/bc.cpp
    Backends/FSILS/liner_solver/bicgs.cpp
    Backends/FSILS/liner_solver/block_schur_strategy_selector.cpp
    Backends/FSILS/liner_solver/cgrad.cpp
    Backends/FSILS/liner_solver/commu.cpp
    Backends/FSILS/liner_solver/cput.cpp
    Backends/FSILS/liner_solver/dot.cpp
    Backends/FSILS/liner_solver/distributed_mpi_ops.cpp
    Backends/FSILS/liner_solver/distributed_low_rank_correction.cpp
    Backends/FSILS/liner_solver/fils_struct.cpp
    Backends/FSILS/liner_solver/ge.cpp
    Backends/FSILS/liner_solver/gmres.cpp
    Backends/FSILS/liner_solver/in_commu.cpp
    Backends/FSILS/liner_solver/lhs.cpp
    Backends/FSILS/liner_solver/ls.cpp
    Backends/FSILS/liner_solver/norm.cpp
    Backends/FSILS/liner_solver/ns_solver.cpp
    Backends/FSILS/liner_solver/omp_la.cpp
    Backends/FSILS/liner_solver/pc_gmres.cpp
    Backends/FSILS/liner_solver/precond.cpp
    Backends/FSILS/liner_solver/solve.cpp
    Backends/FSILS/liner_solver/spar_mul.cpp

    Backends/PETSc/PetscFactory.cpp
    Backends/PETSc/PetscVector.cpp
    Backends/PETSc/PetscMatrix.cpp
    Backends/PETSc/PetscLinearSolver.cpp

    Backends/Trilinos/TrilinosFactory.cpp
    Backends/Trilinos/TrilinosVector.cpp
    Backends/Trilinos/TrilinosMatrix.cpp
    Backends/Trilinos/TrilinosLinearSolver.cpp
)

# Collect all sources
set(FE_ALL_HEADERS
    ${FE_CORE_HEADERS}
    ${FE_MATH_HEADERS}
    ${FE_BASIS_HEADERS}
    ${FE_QUADRATURE_HEADERS}
    ${FE_ELEMENTS_HEADERS}
    ${FE_SPACES_HEADERS}
    ${FE_DOFS_HEADERS}
    ${FE_CONSTRAINTS_HEADERS}
    ${FE_ANALYSIS_HEADERS}
    ${FE_GEOMETRY_HEADERS}
    ${FE_LEVELSET_HEADERS}
    ${FE_SPARSITY_HEADERS}
)

set(FE_ALL_SOURCES
    ${FE_CORE_SOURCES}
    ${FE_MATH_SOURCES}
    ${FE_BASIS_PRIVATE_HEADERS}
    ${FE_BASIS_SOURCES}
    ${FE_QUADRATURE_SOURCES}
    ${FE_ELEMENTS_SOURCES}
    ${FE_SPACES_SOURCES}
    ${FE_DOFS_SOURCES}
    ${FE_CONSTRAINTS_SOURCES}
    ${FE_ANALYSIS_SOURCES}
    ${FE_GEOMETRY_SOURCES}
    ${FE_LEVELSET_SOURCES}
    ${FE_SPARSITY_SOURCES}
)

if(NOT FE_ENABLE_ASSEMBLY)
    # BatchEvaluator tests and lightweight users rely on this standalone helper
    # even when the full Assembly module is intentionally disabled.
    list(APPEND FE_ALL_HEADERS Assembly/BatchedProjection.h)
    list(APPEND FE_ALL_SOURCES Assembly/BatchedProjection.cpp)
    list(APPEND FE_ALL_HEADERS Assembly/BatchedStiffness.h)
    list(APPEND FE_ALL_SOURCES Assembly/BatchedStiffness.cpp)
endif()

if(FE_ENABLE_ASSEMBLY)
    list(APPEND FE_ALL_HEADERS ${FE_BACKENDS_HEADERS})
    list(APPEND FE_ALL_SOURCES ${FE_BACKENDS_SOURCES})
    list(APPEND FE_ALL_HEADERS ${FE_ASSEMBLY_HEADERS})
    list(APPEND FE_ALL_SOURCES ${FE_ASSEMBLY_SOURCES})
    list(APPEND FE_ALL_HEADERS ${FE_AUXILIARY_HEADERS})
    list(APPEND FE_ALL_SOURCES ${FE_AUXILIARY_SOURCES})
    list(APPEND FE_ALL_HEADERS ${FE_SYSTEMS_HEADERS})
    list(APPEND FE_ALL_SOURCES ${FE_SYSTEMS_SOURCES})
    list(APPEND FE_ALL_HEADERS ${FE_POSTPROCESSING_HEADERS})
    list(APPEND FE_ALL_SOURCES ${FE_POSTPROCESSING_SOURCES})
    list(APPEND FE_ALL_HEADERS ${FE_FORMS_HEADERS})
    list(APPEND FE_ALL_SOURCES ${FE_FORMS_SOURCES})
    list(APPEND FE_ALL_HEADERS ${FE_TIMESTEPPING_HEADERS})
    list(APPEND FE_ALL_SOURCES ${FE_TIMESTEPPING_SOURCES})
    list(APPEND FE_ALL_HEADERS ${FE_CONSTITUTIVE_HEADERS})
endif()

#------------------------------------------------------------------------------
# Configure dependencies via modular CMake scripts
#------------------------------------------------------------------------------

# Include modular configuration scripts from cmake/ directory
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# Configure MPI if enabled
if(FE_ENABLE_MPI)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/EnableMPI.cmake)
endif()

# Configure Eigen if enabled
if(FE_ENABLE_EIGEN)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/EnableEigen.cmake)
endif()

# Configure MUMPS if enabled (external installation, never vendored)
if(FE_ENABLE_MUMPS)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/EnableMUMPS.cmake)
endif()


# Configure LLVM for the Forms OrcJIT backend when requested or auto-detected.
#
# Note: Forms/JIT sources are only built when FE_ENABLE_ASSEMBLY is enabled.
set(FE_LLVM_JIT_AVAILABLE OFF CACHE INTERNAL "Resolved FE LLVM JIT availability" FORCE)
if("${FE_ENABLE_LLVM_JIT_MODE}" STREQUAL "OFF")
    message(STATUS "FE: LLVM OrcJIT support disabled (FE_ENABLE_LLVM_JIT=OFF)")
elseif(FE_ENABLE_ASSEMBLY)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/EnableLLVMJIT.cmake)
else()
    if("${FE_ENABLE_LLVM_JIT_MODE}" STREQUAL "ON")
        message(FATAL_ERROR
            "FE_ENABLE_LLVM_JIT=ON requires FE_ENABLE_ASSEMBLY=ON because Forms/JIT is part of FE/Assembly.")
    endif()
    message(STATUS "FE: LLVM OrcJIT auto-detection skipped because FE_ENABLE_ASSEMBLY is OFF")
endif()
set(FE_ENABLE_LLVM_JIT_RESOLVED ${FE_LLVM_JIT_AVAILABLE} CACHE BOOL
    "Resolved LLVM OrcJIT availability for FE/Forms" FORCE)

# Configure Google Test if tests are enabled
if(FE_BUILD_TESTS)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/EnableGTest.cmake)
endif()

#------------------------------------------------------------------------------
# Create the FE library target
#------------------------------------------------------------------------------

# Determine library type
if(FE_BUILD_SHARED)
    add_library(svfe SHARED ${FE_ALL_HEADERS} ${FE_ALL_SOURCES})
    set_target_properties(svfe PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
    )
else()
    add_library(svfe STATIC ${FE_ALL_HEADERS} ${FE_ALL_SOURCES})
endif()

# Add an alias for consistency
add_library(svfe::svfe ALIAS svfe)

# Fingerprint of the compiled-kernel code generator (the sources under
# Forms/JIT and the kernel argument layout under Assembly/JIT). The JIT object
# cache folds it into its keys (LLVMJITBuildInfo.h, jitCodegenFingerprint()),
# so a cache directory shared by binaries of different code-generator sources
# never serves one binary the kernels another one generated. Regenerated at
# build time whenever one of these sources changes.
file(GLOB _svmp_fe_jit_codegen_files CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/Forms/JIT/*.h"
     "${CMAKE_CURRENT_SOURCE_DIR}/Forms/JIT/*.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/Assembly/JIT/*.h")
set(_svmp_fe_jit_codegen_relative "")
foreach(_svmp_fe_jit_codegen_file IN LISTS _svmp_fe_jit_codegen_files)
    file(RELATIVE_PATH _svmp_fe_jit_codegen_rel "${CMAKE_CURRENT_SOURCE_DIR}" "${_svmp_fe_jit_codegen_file}")
    list(APPEND _svmp_fe_jit_codegen_relative "${_svmp_fe_jit_codegen_rel}")
endforeach()
set(SVMP_FE_JIT_CODEGEN_FINGERPRINT_HEADER
    "${CMAKE_CURRENT_BINARY_DIR}/generated/Forms/JIT/JITCodegenFingerprint.h")
add_custom_command(
    OUTPUT "${SVMP_FE_JIT_CODEGEN_FINGERPRINT_HEADER}"
    COMMAND ${CMAKE_COMMAND}
            "-DFINGERPRINT_ROOT=${CMAKE_CURRENT_SOURCE_DIR}"
            "-DFINGERPRINT_SOURCES=${_svmp_fe_jit_codegen_relative}"
            "-DFINGERPRINT_OUTPUT=${SVMP_FE_JIT_CODEGEN_FINGERPRINT_HEADER}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/JITCodegenFingerprint.cmake"
    DEPENDS ${_svmp_fe_jit_codegen_files} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/JITCodegenFingerprint.cmake"
    COMMENT "Fingerprinting the FE JIT code generator"
    VERBATIM)
target_sources(svfe PRIVATE "${SVMP_FE_JIT_CODEGEN_FINGERPRINT_HEADER}")
target_include_directories(svfe PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(_SVMP_PRODUCER_ARITHMETIC_OPTIONS
        -fno-fast-math
        -ffp-contract=off
        -fno-lto
        -fno-plt
        -fno-tree-loop-distribute-patterns)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        list(APPEND _SVMP_PRODUCER_ARITHMETIC_OPTIONS
            -mfpmath=sse
            -msse2)
    endif()
    set_source_files_properties(
        Interfaces/detail/ProducerArithmeticAssessment.cpp
        PROPERTIES COMPILE_OPTIONS
        "${_SVMP_PRODUCER_ARITHMETIC_OPTIONS}")
    unset(_SVMP_PRODUCER_ARITHMETIC_OPTIONS)
endif()

_svmp_fe_target_enable_warnings(svfe)
_svmp_fe_target_enable_developer_optimization_reports(svfe)
_svmp_fe_target_enable_ipo(svfe)

#------------------------------------------------------------------------------
# Minimal FE library for DOFs (Core + Math + Quadrature + ReferenceElement +
# OrientationManager + Dofs). This enables building/testing Dofs independently
# of higher-level modules that may still be under active development.
#------------------------------------------------------------------------------

set(FE_DOFS_MINIMAL_HEADERS
    ${FE_CORE_HEADERS}
    ${FE_MATH_HEADERS}
    Basis/BasisExceptions.h
    Basis/BasisFunction.h
    Basis/LagrangeBasis.h
    Basis/OrthogonalPolynomials.h
    Basis/NodeOrderingConventions.h
    ${FE_QUADRATURE_HEADERS}
    Elements/ReferenceElement.h
    Spaces/OrientationManager.h
    ${FE_DOFS_HEADERS}
)

set(FE_DOFS_MINIMAL_SOURCES
	    ${FE_CORE_SOURCES}
        ${FE_MATH_SOURCES}
	    Basis/BasisFunction.cpp
	    Basis/OrthogonalPolynomials.cpp
	    Basis/LagrangeBasis.cpp
	    Basis/LagrangeBasisPyramid.cpp
	    Basis/LagrangeBasisSimplex.cpp
	    Basis/NodeOrderingConventions.cpp
	    ${FE_QUADRATURE_SOURCES}
	    Elements/ReferenceElement.cpp
    Spaces/OrientationManager.cpp
    ${FE_DOFS_SOURCES}
)

add_library(svfe_dofs STATIC ${FE_DOFS_MINIMAL_HEADERS} ${FE_DOFS_MINIMAL_SOURCES})
add_library(svfe::dofs ALIAS svfe_dofs)

_svmp_fe_target_enable_warnings(svfe_dofs)

set_target_properties(svfe_dofs PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(svfe_dofs
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../..>
        $<INSTALL_INTERFACE:include/svfe>
        $<INSTALL_INTERFACE:include>
)

target_compile_definitions(svfe_dofs PUBLIC SVMP_FE_WITH_MESH=$<BOOL:${FE_WITH_MESH}>)

if(FE_WITH_MESH)
    if(TARGET svmesh)
        target_link_libraries(svfe_dofs PUBLIC svmesh)
    else()
        message(WARNING "FE_WITH_MESH is ON but target 'svmesh' was not found; Mesh-based convenience APIs may fail to link.")
    endif()
endif()

	if(FE_ENABLE_MPI)
	    if(TARGET MPI::MPI_CXX)
	        target_link_libraries(svfe_dofs PUBLIC MPI::MPI_CXX)
	    elseif(DEFINED FE_MPI_CXX_LIBRARIES)
	        target_include_directories(svfe_dofs SYSTEM PUBLIC ${FE_MPI_CXX_INCLUDE_DIRS})
	        target_link_libraries(svfe_dofs PUBLIC ${FE_MPI_CXX_LIBRARIES})
	    endif()
	    target_compile_definitions(svfe_dofs PUBLIC FE_HAS_MPI MESH_ENABLE_MPI MPICH_SKIP_MPICXX OMPI_SKIP_MPICXX _MPICC_H)
	endif()

if(FE_ENABLE_EIGEN)
    if(DEFINED FE_EIGEN_INCLUDE_DIR AND NOT FE_EIGEN_INCLUDE_DIR STREQUAL "")
        target_include_directories(svfe_dofs PUBLIC ${FE_EIGEN_INCLUDE_DIR})
    endif()
    target_compile_definitions(svfe_dofs PUBLIC FE_HAS_EIGEN=1)
endif()

# Set target properties
set_target_properties(svfe PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

# Configure include directories
target_include_directories(svfe
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../..>
        $<INSTALL_INTERFACE:include/svfe>
        $<INSTALL_INTERFACE:include>
)

# Exact binary64/dyadic certification uses only Boost.Multiprecision's
# header-only cpp_int backend.  Keep the dependency private on both targets
# that compile FE_MATH_SOURCES because no installed FE header exposes a Boost
# type.
find_package(Boost 1.71 REQUIRED)
function(_svmp_fe_use_boost_headers target)
    if(TARGET Boost::headers)
        target_link_libraries(${target} PRIVATE Boost::headers)
    elseif(TARGET Boost::boost)
        target_link_libraries(${target} PRIVATE Boost::boost)
    else()
        target_include_directories(${target} SYSTEM PRIVATE ${Boost_INCLUDE_DIRS})
    endif()
endfunction()
_svmp_fe_use_boost_headers(svfe)
_svmp_fe_use_boost_headers(svfe_dofs)

target_compile_definitions(svfe PUBLIC SVMP_FE_WITH_MESH=$<BOOL:${FE_WITH_MESH}>)
target_compile_definitions(svfe PUBLIC SVMP_FE_ENABLE_LLVM_JIT=$<BOOL:${FE_ENABLE_LLVM_JIT_RESOLVED}>)
target_compile_definitions(svfe PRIVATE SVMP_FE_ASSEMBLY_TIMING)

if(FE_WITH_MESH)
    if(TARGET svmesh)
        target_link_libraries(svfe PUBLIC svmesh)
    else()
        message(WARNING "FE_WITH_MESH is ON but target 'svmesh' was not found; Mesh-based convenience APIs may fail to link.")
    endif()
endif()

# Link dependencies are configured by the Enable*.cmake scripts.
#
# MPI is a special case: EnableMPI.cmake is included before the `svfe` target
# exists, so we apply the discovered MPI configuration here.
	if(FE_ENABLE_MPI)
	    if(TARGET MPI::MPI_CXX)
	        target_link_libraries(svfe PUBLIC MPI::MPI_CXX)
	    elseif(DEFINED FE_MPI_CXX_LIBRARIES)
	        target_include_directories(svfe SYSTEM PUBLIC ${FE_MPI_CXX_INCLUDE_DIRS})
	        target_link_libraries(svfe PUBLIC ${FE_MPI_CXX_LIBRARIES})
	    endif()
	    # Disable removed MPI-2 C++ bindings in common MPI implementations to avoid
	    # pulling deprecated headers (and associated warnings) through <mpi.h>.
	    target_compile_definitions(svfe PUBLIC FE_HAS_MPI MESH_ENABLE_MPI MPICH_SKIP_MPICXX OMPI_SKIP_MPICXX _MPICC_H)
	endif()

# Eigen is configured before the `svfe` target exists (EnableEigen.cmake), so
# apply the discovered include directory + feature define here.
if(FE_ENABLE_EIGEN)
    if(DEFINED FE_EIGEN_INCLUDE_DIR AND NOT FE_EIGEN_INCLUDE_DIR STREQUAL "")
        target_include_directories(svfe PUBLIC ${FE_EIGEN_INCLUDE_DIR})
    endif()
    target_compile_definitions(svfe PUBLIC FE_HAS_EIGEN=1)
endif()

# MUMPS is configured before the `svfe` target exists (EnableMUMPS.cmake).
if(FE_ENABLE_MUMPS)
    target_include_directories(svfe SYSTEM PUBLIC ${FE_MUMPS_INCLUDE_DIR})
    target_link_libraries(svfe PUBLIC ${FE_MUMPS_LIBRARIES})
    target_compile_definitions(svfe PUBLIC FE_HAS_MUMPS=1)
endif()

# LLVM is configured before the `svfe` target exists (EnableLLVMJIT.cmake), so
# apply the discovered include directories + link libraries here.
if(FE_ENABLE_LLVM_JIT_RESOLVED AND FE_ENABLE_ASSEMBLY)
    if(DEFINED FE_LLVM_INCLUDE_DIRS AND NOT FE_LLVM_INCLUDE_DIRS STREQUAL "")
        target_include_directories(svfe SYSTEM PUBLIC ${FE_LLVM_INCLUDE_DIRS})
    endif()

    if(DEFINED FE_LLVM_JIT_COMPILE_DEFINITIONS AND NOT FE_LLVM_JIT_COMPILE_DEFINITIONS STREQUAL "")
        target_compile_definitions(svfe PUBLIC ${FE_LLVM_JIT_COMPILE_DEFINITIONS})
    endif()

    # JITEngine owns ObjectCache implementations supplied to LLVM.  When LLVM
    # was built without C++ RTTI, compile this translation unit the same way so
    # its derived-class metadata does not reference type information absent
    # from the LLVM libraries.  Keep the setting source-local because the rest
    # of svfe legitimately uses dynamic_cast.
    if(DEFINED FE_LLVM_ENABLE_RTTI AND NOT FE_LLVM_ENABLE_RTTI)
        if(MSVC)
            set_property(SOURCE Forms/JIT/JITEngine.cpp APPEND PROPERTY
                COMPILE_OPTIONS /GR-)
        else()
            set_property(SOURCE Forms/JIT/JITEngine.cpp APPEND PROPERTY
                COMPILE_OPTIONS -fno-rtti)
        endif()
    endif()

    if(DEFINED FE_LLVM_JIT_LIBRARIES AND NOT FE_LLVM_JIT_LIBRARIES STREQUAL "")
        target_link_libraries(svfe PUBLIC ${FE_LLVM_JIT_LIBRARIES})
    endif()

    if(DEFINED FE_LLVM_SYSTEM_LIBS AND NOT FE_LLVM_SYSTEM_LIBS STREQUAL "")
        target_link_libraries(svfe PUBLIC ${FE_LLVM_SYSTEM_LIBS})
    endif()
endif()

#------------------------------------------------------------------------------
# OpenMP (optional, enables threaded assembly kernels and BLAS-1 in FSILS)
#------------------------------------------------------------------------------

# std::thread team of the threaded assembly (Assembly/AssemblyThreadPool.cpp).
find_package(Threads REQUIRED)
target_link_libraries(svfe PUBLIC Threads::Threads)

find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
    target_link_libraries(svfe PUBLIC OpenMP::OpenMP_CXX)
    set(_FE_OMP_ENABLED ON)
    set(_FE_OMP_COMPILE_FLAG "")  # OpenMP::OpenMP_CXX handles flags
    message(STATUS "FE: OpenMP enabled (version ${OpenMP_CXX_VERSION})")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Clang without libomp-dev: use extracted libomp from /tmp/libomp14.
    # -fopenmp (NOT -fopenmp=libgomp) is required to define _OPENMP and
    # generate __kmpc_* calls.  Links against LLVM's libomp runtime.
    set(_FE_OMP_ENABLED OFF)

    # Search paths for libomp (extracted package or system install)
    set(_LIBOMP_SEARCH_DIRS
        "/tmp/libomp14/usr/lib/x86_64-linux-gnu"
        "/tmp/libomp14/usr/lib/llvm-14/lib"
        "/usr/lib/x86_64-linux-gnu"
        "/usr/lib/llvm-14/lib"
    )
    set(_LIBOMP_INC_SEARCH_DIRS
        "/tmp/libomp14/usr/lib/llvm-14/lib/clang/14.0.0/include"
        "/usr/lib/llvm-14/lib/clang/14.0.0/include"
    )

    set(_LIBOMP_LIB "")
    set(_LIBOMP_INC "")
    foreach(_dir ${_LIBOMP_SEARCH_DIRS})
        if(EXISTS "${_dir}/libomp.so" OR EXISTS "${_dir}/libomp5.so")
            set(_LIBOMP_LIB "${_dir}")
            break()
        endif()
    endforeach()
    foreach(_dir ${_LIBOMP_INC_SEARCH_DIRS})
        if(EXISTS "${_dir}/omp.h")
            set(_LIBOMP_INC "${_dir}")
            break()
        endif()
    endforeach()

    if(_LIBOMP_LIB AND _LIBOMP_INC)
        # -fopenmp defines _OPENMP and generates __kmpc_* runtime calls
        set(_FE_OMP_COMPILE_FLAG "-fopenmp")
        set(_FE_OMP_INCLUDE_FLAG "-isystem${_LIBOMP_INC}")
        target_link_libraries(svfe PUBLIC "-L${_LIBOMP_LIB}" "-lomp" "-Wl,-rpath,${_LIBOMP_LIB}")
        set(_FE_OMP_ENABLED ON)
        message(STATUS "FE: OpenMP enabled via libomp (lib=${_LIBOMP_LIB}, inc=${_LIBOMP_INC})")
    else()
        message(STATUS "FE: OpenMP not found (no libomp), threading disabled")
    endif()
else()
    set(_FE_OMP_ENABLED OFF)
    message(STATUS "FE: OpenMP not found, threading disabled")
endif()

# Export OpenMP compile flags for dependent targets (e.g. svapplication).
set(FE_OMP_ENABLED ${_FE_OMP_ENABLED} CACHE INTERNAL "")
if(_FE_OMP_ENABLED AND DEFINED _FE_OMP_COMPILE_FLAG)
    set(FE_OMP_COMPILE_FLAG "${_FE_OMP_COMPILE_FLAG}" CACHE INTERNAL "")
    if(DEFINED _FE_OMP_INCLUDE_FLAG AND NOT _FE_OMP_INCLUDE_FLAG STREQUAL "")
        set(FE_OMP_INCLUDE_FLAG "${_FE_OMP_INCLUDE_FLAG}" CACHE INTERNAL "")
    else()
        set(FE_OMP_INCLUDE_FLAG "" CACHE INTERNAL "")
    endif()
else()
    set(FE_OMP_COMPILE_FLAG "" CACHE INTERNAL "")
    set(FE_OMP_INCLUDE_FLAG "" CACHE INTERNAL "")
endif()

#------------------------------------------------------------------------------
# FSILS backend (vendored)
#------------------------------------------------------------------------------

# The FSILS backend is built from an in-tree copy of Code/Source/liner_solver and
# is always available when the Assembly/Backends module is enabled.
if(FE_ENABLE_ASSEMBLY)
    target_compile_definitions(svfe PUBLIC FE_HAS_FSILS=1)

    # The legacy solver-side containers used by FSILS (Vector/Array) require a
    # C-string header to be available before template definitions are parsed.
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(svfe PRIVATE -include cstring)
    endif()

    # FSILS depends on MPI even in "serial" mode (MPI_COMM_SELF).
    if(NOT TARGET MPI::MPI_CXX AND NOT DEFINED FE_MPI_CXX_LIBRARIES)
        find_package(MPI REQUIRED COMPONENTS CXX)
    endif()

	    if(TARGET MPI::MPI_CXX)
	        target_link_libraries(svfe PUBLIC MPI::MPI_CXX)
	    elseif(DEFINED MPI_CXX_INCLUDE_DIRS AND DEFINED MPI_CXX_LIBRARIES)
	        target_include_directories(svfe SYSTEM PUBLIC ${MPI_CXX_INCLUDE_DIRS})
	        target_link_libraries(svfe PUBLIC ${MPI_CXX_LIBRARIES})
	    elseif(DEFINED FE_MPI_CXX_INCLUDE_DIRS AND DEFINED FE_MPI_CXX_LIBRARIES)
	        target_include_directories(svfe SYSTEM PUBLIC ${FE_MPI_CXX_INCLUDE_DIRS})
	        target_link_libraries(svfe PUBLIC ${FE_MPI_CXX_LIBRARIES})
	    else()
	        message(FATAL_ERROR "FE: FSILS backend requires MPI, but no MPI configuration was found")
	    endif()
endif()

#------------------------------------------------------------------------------
# FSILS hot-path BLAS-1 files: ensure aggressive vectorization
#
# The default RelWithDebInfo flags use -O2 which does NOT enable GCC's
# auto-vectoriser for reductions (dot products). Force -O3 plus
# tree-vectorize on the handful of files that dominate GMRES runtime
# (dot product, axpy, SpMV, orthogonalization kernels).
# This does NOT touch the legacy solver copy in Code/Source/liner_solver.
#------------------------------------------------------------------------------
if(FE_ENABLE_ASSEMBLY AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(_FE_FSILS_BLAS1_O3_FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/Backends/FSILS/liner_solver/dot.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Backends/FSILS/liner_solver/omp_la.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Backends/FSILS/liner_solver/spar_mul.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Backends/FSILS/liner_solver/gmres.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Backends/FSILS/liner_solver/norm.cpp
    )
    # When full OpenMP is available, add -fopenmp to activate thread-parallel
    # BLAS-1 operations (dot, axpy, SpMV, norms).
    if(_FE_OMP_ENABLED AND DEFINED _FE_OMP_COMPILE_FLAG AND NOT _FE_OMP_COMPILE_FLAG STREQUAL "")
        set(_FE_FSILS_OMP_FLAG "${_FE_OMP_COMPILE_FLAG}")
    else()
        set(_FE_FSILS_OMP_FLAG "-fopenmp-simd")
    endif()

    # FSILS BLAS-1 files that include <omp.h> need the include path too.
    # gmres.cpp and spar_mul.cpp include <omp.h> for omp_get_max_threads().
    set(_FE_FSILS_BLAS1_OMP_FLAGS "${_FE_FSILS_OMP_FLAG}")
    if(_FE_OMP_ENABLED AND DEFINED _FE_OMP_INCLUDE_FLAG AND NOT _FE_OMP_INCLUDE_FLAG STREQUAL "")
        set(_FE_FSILS_BLAS1_OMP_FLAGS "${_FE_FSILS_OMP_FLAG};${_FE_OMP_INCLUDE_FLAG}")
    endif()

    # Files that DON'T include <omp.h> (only use #pragma omp):
    set(_FE_FSILS_PRAGMA_ONLY_FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/Backends/FSILS/liner_solver/omp_la.cpp
    )
    set_source_files_properties(${_FE_FSILS_PRAGMA_ONLY_FILES}
        PROPERTIES COMPILE_OPTIONS "-O3;-ftree-vectorize;-funroll-loops;${_FE_FSILS_OMP_FLAG}"
    )

    # Files that DO include <omp.h> (deterministic parallel reductions):
    set(_FE_FSILS_OMP_H_FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/Backends/FSILS/liner_solver/dot.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Backends/FSILS/liner_solver/norm.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Backends/FSILS/liner_solver/gmres.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Backends/FSILS/liner_solver/spar_mul.cpp
    )
    set_source_files_properties(${_FE_FSILS_OMP_H_FILES}
        PROPERTIES COMPILE_OPTIONS "-O3;-ftree-vectorize;-funroll-loops;${_FE_FSILS_BLAS1_OMP_FLAGS}"
    )

    # ns_solver and bicgs also have OpenMP pragmas for parallel operations.
    if(_FE_OMP_ENABLED AND DEFINED _FE_OMP_COMPILE_FLAG AND NOT _FE_OMP_COMPILE_FLAG STREQUAL "")
        set(_FE_FSILS_OMP_EXTRA_FILES
            ${CMAKE_CURRENT_SOURCE_DIR}/Backends/FSILS/liner_solver/ns_solver.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/Backends/FSILS/liner_solver/bicgs.cpp
        )
        set_source_files_properties(${_FE_FSILS_OMP_EXTRA_FILES}
            PROPERTIES COMPILE_OPTIONS "${_FE_OMP_COMPILE_FLAG}"
        )
    endif()

    # JITKernelWrapper needs -fopenmp + omp.h include for thread management.
    if(_FE_OMP_ENABLED AND DEFINED _FE_OMP_COMPILE_FLAG AND NOT _FE_OMP_COMPILE_FLAG STREQUAL "")
        set(_FE_JIT_OMP_FLAGS "${_FE_OMP_COMPILE_FLAG}")
        if(DEFINED _FE_OMP_INCLUDE_FLAG AND NOT _FE_OMP_INCLUDE_FLAG STREQUAL "")
            set(_FE_JIT_OMP_FLAGS "${_FE_OMP_COMPILE_FLAG};${_FE_OMP_INCLUDE_FLAG}")
        endif()
        set_source_files_properties(
            ${CMAKE_CURRENT_SOURCE_DIR}/Forms/JIT/JITKernelWrapper.cpp
            PROPERTIES COMPILE_OPTIONS "${_FE_JIT_OMP_FLAGS}"
        )
    endif()

    # Assembly hot-path files: upgrade from -O2 (RelWithDebInfo default) to -O3
    # StandardAssembler also needs -fopenmp for thread-parallel coupled assembly.
    set(_FE_ASSEMBLY_STD_FLAGS "-O3;-ftree-vectorize;-funroll-loops")
    if(_FE_OMP_ENABLED AND DEFINED _FE_OMP_COMPILE_FLAG AND NOT _FE_OMP_COMPILE_FLAG STREQUAL "")
        list(APPEND _FE_ASSEMBLY_STD_FLAGS "${_FE_OMP_COMPILE_FLAG}")
        if(DEFINED _FE_OMP_INCLUDE_FLAG AND NOT _FE_OMP_INCLUDE_FLAG STREQUAL "")
            list(APPEND _FE_ASSEMBLY_STD_FLAGS "${_FE_OMP_INCLUDE_FLAG}")
        endif()
    endif()
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/Assembly/StandardAssembler.cpp
        PROPERTIES COMPILE_OPTIONS "${_FE_ASSEMBLY_STD_FLAGS}"
    )
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/Assembly/AssemblyContext.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-ftree-vectorize;-funroll-loops"
    )
endif()

#------------------------------------------------------------------------------
# Basis hot-path files: enable optimized release vectorization.
#
# Basis evaluation is on the assembly critical path. Keep this targeted and avoid
# unsafe math flags so partition-of-unity and rational-basis denominator behavior
# remain governed by normal IEEE semantics.
#------------------------------------------------------------------------------
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(_FE_BASIS_HOT_FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/LagrangeBasis.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/LagrangeBasisPyramid.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/LagrangeBasisSimplex.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/SpectralBasis.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/VectorBasisBDM.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/VectorBasisDirectSeeds.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/VectorBasisEvaluationHelpers.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/VectorBasisNedelec.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/VectorBasisRaviartThomas.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/VectorBasisRtConstruction.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/BatchEvaluator.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Assembly/BatchedProjection.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/BernsteinBasis.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/BSplineBasis.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Basis/NURBSTensorBasis.cpp
    )
    if(_FE_VECTOR_BASIS_RUNTIME_AVAILABLE)
        foreach(_fe_vector_basis_runtime_source
                IN LISTS _FE_VECTOR_BASIS_RUNTIME_SOURCES)
            list(APPEND _FE_BASIS_HOT_FILES
                "${CMAKE_CURRENT_SOURCE_DIR}/${_fe_vector_basis_runtime_source}")
        endforeach()
    endif()

    set(_FE_BASIS_HOT_FLAGS)
    foreach(_fe_basis_flag -O3 -ftree-vectorize -funroll-loops)
        list(APPEND _FE_BASIS_HOT_FLAGS
            "$<$<CONFIG:Release>:${_fe_basis_flag}>"
            "$<$<CONFIG:RelWithDebInfo>:${_fe_basis_flag}>"
        )
    endforeach()

    set_source_files_properties(${_FE_BASIS_HOT_FILES}
        PROPERTIES COMPILE_OPTIONS "${_FE_BASIS_HOT_FLAGS}"
    )
endif()

#------------------------------------------------------------------------------
# Optional external solver backends: PETSc / Trilinos
#------------------------------------------------------------------------------

# The FE Backends module is only compiled when Assembly is enabled.
if((FE_ENABLE_PETSC OR FE_ENABLE_TRILINOS) AND NOT FE_ENABLE_ASSEMBLY)
    message(FATAL_ERROR "FE: FE_ENABLE_PETSC / FE_ENABLE_TRILINOS require FE_ENABLE_ASSEMBLY=ON")
endif()

if(FE_ENABLE_ASSEMBLY AND FE_ENABLE_PETSC)
    message(STATUS "FE: Configuring PETSc backend support")

    set(_fe_petsc_configured OFF)

    # Prefer a CMake package config if available (PETScConfig.cmake).
    find_package(PETSc CONFIG QUIET)
    if(PETSc_FOUND)
        if(TARGET PETSc::PETSc)
            target_link_libraries(svfe PUBLIC PETSc::PETSc)
            set(_fe_petsc_configured ON)
        elseif(TARGET PETSc::petsc)
            target_link_libraries(svfe PUBLIC PETSc::petsc)
            set(_fe_petsc_configured ON)
        elseif(DEFINED PETSc_LIBRARIES AND DEFINED PETSc_INCLUDE_DIRS)
            target_include_directories(svfe PUBLIC ${PETSc_INCLUDE_DIRS})
            target_link_libraries(svfe PUBLIC ${PETSc_LIBRARIES})
            set(_fe_petsc_configured ON)
        endif()
    endif()

    # Fallback: support the legacy SV_PETSC_DIR (points at PETSC_DIR/PETSC_ARCH).
    if(NOT _fe_petsc_configured)
        set(_fe_petsc_arch_dir "")
        if(DEFINED SV_PETSC_DIR AND NOT "${SV_PETSC_DIR}" STREQUAL "")
            set(_fe_petsc_arch_dir "${SV_PETSC_DIR}")
        elseif(DEFINED PETSC_DIR AND DEFINED PETSC_ARCH AND
               NOT "${PETSC_DIR}" STREQUAL "" AND NOT "${PETSC_ARCH}" STREQUAL "")
            set(_fe_petsc_arch_dir "${PETSC_DIR}/${PETSC_ARCH}")
        elseif(DEFINED PETSC_DIR AND NOT "${PETSC_DIR}" STREQUAL "")
            # Best-effort: PETSC_DIR may already be an arch-specific directory.
            set(_fe_petsc_arch_dir "${PETSC_DIR}")
        endif()

        if(_fe_petsc_arch_dir STREQUAL "")
            message(FATAL_ERROR "FE: FE_ENABLE_PETSC=ON but PETSc was not found. Provide PETScConfig.cmake or set SV_PETSC_DIR.")
        endif()

        if(NOT EXISTS "${_fe_petsc_arch_dir}/include")
            message(FATAL_ERROR "FE: PETSc include directory not found: ${_fe_petsc_arch_dir}/include")
        endif()
        if(NOT EXISTS "${_fe_petsc_arch_dir}/lib")
            message(FATAL_ERROR "FE: PETSc library directory not found: ${_fe_petsc_arch_dir}/lib")
        endif()

        set(_fe_petsc_include_dirs "${_fe_petsc_arch_dir}/include")
        get_filename_component(_fe_petsc_root_dir "${_fe_petsc_arch_dir}" DIRECTORY)
        if(EXISTS "${_fe_petsc_root_dir}/include")
            list(APPEND _fe_petsc_include_dirs "${_fe_petsc_root_dir}/include")
        endif()

        find_library(_fe_petsc_library
            NAMES petsc
            PATHS "${_fe_petsc_arch_dir}/lib"
            NO_DEFAULT_PATH
        )
        if(NOT _fe_petsc_library)
            message(FATAL_ERROR "FE: PETSc library 'petsc' not found under ${_fe_petsc_arch_dir}/lib")
        endif()

        target_include_directories(svfe PUBLIC ${_fe_petsc_include_dirs})
        target_link_libraries(svfe PUBLIC ${_fe_petsc_library})
        set(_fe_petsc_configured ON)

        message(STATUS "FE: PETSc configured via SV_PETSC_DIR/PETSC_DIR (${_fe_petsc_arch_dir})")
    endif()

    if(_fe_petsc_configured)
        target_compile_definitions(svfe PUBLIC FE_HAS_PETSC=1)
    endif()
endif()

if(FE_ENABLE_ASSEMBLY AND FE_ENABLE_TRILINOS)
    message(STATUS "FE: Configuring Trilinos backend support")

    find_package(Trilinos REQUIRED)
    if(NOT Trilinos_FOUND)
        message(FATAL_ERROR "FE: FE_ENABLE_TRILINOS=ON but Trilinos was not found")
    endif()

    # Prefer the imported aggregate target if available.
    if(TARGET Trilinos::all_selected_libs)
        target_link_libraries(svfe PUBLIC Trilinos::all_selected_libs)
    else()
        target_include_directories(svfe PUBLIC ${Trilinos_INCLUDE_DIRS} ${Trilinos_TPL_INCLUDE_DIRS})
        target_link_libraries(svfe PUBLIC ${Trilinos_LIBRARIES} ${Trilinos_TPL_LIBRARIES})
    endif()

    target_compile_definitions(svfe PUBLIC FE_HAS_TRILINOS=1)
endif()

#------------------------------------------------------------------------------
# Optional internal graph reordering libraries (METIS / ParMETIS)
#------------------------------------------------------------------------------

set(_fe_use_internal_metis ${FE_ENABLE_METIS})
if(FE_ENABLE_MPI AND FE_ENABLE_PARMETIS)
    # ParMETIS depends on METIS+GKlib in the bundled ThirdParty stack.
    set(_fe_use_internal_metis ON)
endif()

if(_fe_use_internal_metis)
    enable_language(C)

    set(_fe_thirdparty_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../../ThirdParty")

    if(NOT GKLIB_INTERNAL_LIBRARY_NAME)
        set(GKLIB_INTERNAL_LIBRARY_NAME gklib_internal)
    endif()
    if(NOT METIS_INTERNAL_LIBRARY_NAME)
        set(METIS_INTERNAL_LIBRARY_NAME metis_internal)
    endif()
    if(NOT PARMETIS_INTERNAL_LIBRARY_NAME)
        set(PARMETIS_INTERNAL_LIBRARY_NAME parmetis_internal)
    endif()

    # Legacy ThirdParty CMake expects MPI_C_INCLUDE_PATH; map it from the
    # MPI configuration performed by EnableMPI.cmake when needed.
    if(FE_ENABLE_MPI AND (NOT DEFINED MPI_C_INCLUDE_PATH OR MPI_C_INCLUDE_PATH STREQUAL ""))
        if(DEFINED MPI_CXX_INCLUDE_DIRS)
            set(MPI_C_INCLUDE_PATH "${MPI_CXX_INCLUDE_DIRS}")
        elseif(DEFINED FE_MPI_CXX_INCLUDE_DIRS)
            set(MPI_C_INCLUDE_PATH "${FE_MPI_CXX_INCLUDE_DIRS}")
        endif()
    endif()

    if(NOT TARGET ${GKLIB_INTERNAL_LIBRARY_NAME})
        add_subdirectory(
            "${_fe_thirdparty_dir}/gklib_internal/simvascular_gklib_internal"
            "${CMAKE_BINARY_DIR}/thirdparty/gklib_internal"
        )
    endif()

    if(NOT TARGET ${METIS_INTERNAL_LIBRARY_NAME})
        add_subdirectory(
            "${_fe_thirdparty_dir}/metis_internal/simvascular_metis_internal"
            "${CMAKE_BINARY_DIR}/thirdparty/metis_internal"
        )
    endif()

    # METIS depends on GKlib symbols; link both (order matters for static libs).
    target_link_libraries(svfe PRIVATE ${METIS_INTERNAL_LIBRARY_NAME} ${GKLIB_INTERNAL_LIBRARY_NAME})
    target_include_directories(svfe PRIVATE
        "${_fe_thirdparty_dir}/metis_internal/simvascular_metis_internal/METISLib"
    )
    target_compile_definitions(svfe PRIVATE SVMP_HAS_METIS)

    if(FE_ENABLE_MPI AND FE_ENABLE_PARMETIS)
        if(NOT TARGET ${PARMETIS_INTERNAL_LIBRARY_NAME})
            add_subdirectory(
                "${_fe_thirdparty_dir}/parmetis_internal/simvascular_parmetis_internal"
                "${CMAKE_BINARY_DIR}/thirdparty/parmetis_internal"
            )
        endif()

        target_link_libraries(svfe PRIVATE ${PARMETIS_INTERNAL_LIBRARY_NAME})
        target_include_directories(svfe PRIVATE
            "${_fe_thirdparty_dir}/parmetis_internal/simvascular_parmetis_internal/ParMETISLib"
        )
        target_compile_definitions(svfe PRIVATE SVMP_HAS_PARMETIS)
    endif()
endif()

#------------------------------------------------------------------------------
# Build tests if enabled (no sub-CMakeLists.txt)
#------------------------------------------------------------------------------

if(FE_BUILD_TESTS)
    find_package(Threads REQUIRED)
    include(${CMAKE_CURRENT_LIST_DIR}/../../../CMake/SvmpTestEntries.cmake)

    # Math module tests
    file(GLOB_RECURSE FE_MATH_TEST_SOURCES CONFIGURE_DEPENDS
        Tests/Unit/Math/test_*.cpp)

    # Create Math test executable
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/Math/test_main.cpp)
        add_executable(test_fe_math ${FE_MATH_TEST_SOURCES})
        _svmp_fe_target_enable_warnings(test_fe_math)
        target_link_libraries(test_fe_math
            PRIVATE
                svfe
                ${GTEST_LIBRARIES}
        )
        svmp_add_gtest(FE_Math_Tests TARGET test_fe_math)
    endif()

    # Core module tests
    file(GLOB FE_CORE_TEST_SOURCES Tests/Unit/Core/test_*.cpp)
    if(FE_CORE_TEST_SOURCES)
        add_executable(test_fe_core ${FE_CORE_TEST_SOURCES})
        _svmp_fe_target_enable_warnings(test_fe_core)
        target_link_libraries(test_fe_core
            PRIVATE
                svfe
                ${GTEST_LIBRARIES}
        )
        # The environment-name test checks the solver sources against the
        # registry's catalogue.
        target_compile_definitions(test_fe_core PRIVATE
            SVMP_SOLVER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/..")
        svmp_add_gtest(FE_Core_Tests TARGET test_fe_core)
        # FE_LOG_LEVEL is read when the logger is first used, so the
        # environment-driven logger tests run in their own process.
        svmp_add_gtest(FE_Core_Logger_Environment_Tests TARGET test_fe_core
                       FILTER "LoggerEnvironment.*"
                       ENVIRONMENT "FE_LOG_LEVEL=WARNING")
    endif()

    # Quadrature module tests
    set(FE_QUAD_TEST_SOURCES
        Tests/Unit/Quadrature/test_GaussQuadrature.cpp
        Tests/Unit/Quadrature/test_GaussLobattoQuadrature.cpp
        Tests/Unit/Quadrature/test_TriangleQuadrature.cpp
        Tests/Unit/Quadrature/test_QuadrilateralQuadrature.cpp
        Tests/Unit/Quadrature/test_TetrahedronQuadrature.cpp
        Tests/Unit/Quadrature/test_HexahedronQuadrature.cpp
        Tests/Unit/Quadrature/test_WedgeQuadrature.cpp
        Tests/Unit/Quadrature/test_PyramidQuadrature.cpp
        Tests/Unit/Quadrature/test_QuadratureCache.cpp
        Tests/Unit/Quadrature/test_CompositeAdaptiveSingularSurface.cpp
        Tests/Unit/Quadrature/test_QuadratureFactory.cpp
        Tests/Unit/Quadrature/test_QuadraturePointCounts.cpp
        Tests/Unit/Quadrature/test_PolynomialExactnessSweep.cpp
        Tests/Unit/Quadrature/test_SurfaceQuadraturePermutations.cpp
        Tests/Unit/Quadrature/test_ImplicitBoundaryIntersectionQuadrature.cpp
        Tests/Unit/Quadrature/test_PositionBasedQuadrature.cpp
        Tests/Unit/Quadrature/test_SymmetricTriangleQuadrature.cpp
        Tests/Unit/Quadrature/test_SymmetricTetrahedronQuadrature.cpp
        Tests/Unit/Quadrature/test_main.cpp
    )
    add_executable(test_fe_quadrature ${FE_QUAD_TEST_SOURCES})
    _svmp_fe_target_enable_warnings(test_fe_quadrature)
    target_link_libraries(test_fe_quadrature
        PRIVATE
            svfe
            ${GTEST_LIBRARIES}
    )
    svmp_add_gtest(FE_Quadrature_Tests TARGET test_fe_quadrature)

    # Basis module tests
    set(FE_BASIS_TEST_SOURCES
        Tests/Unit/Basis/test_LagrangeBasis.cpp
        Tests/Unit/Basis/test_HierarchicalSpectralBasis.cpp
        Tests/Unit/Basis/test_BernsteinBasis.cpp
        Tests/Unit/Basis/test_BSplineBasis.cpp
        Tests/Unit/Basis/test_VectorBases.cpp
        Tests/Unit/Basis/test_RT_MinimalSimplex.cpp
        Tests/Unit/Basis/test_SerendipityTensorModal.cpp
        Tests/Unit/Basis/test_BasisCacheFactory.cpp
        Tests/Unit/Basis/test_BatchEvaluator.cpp
        Tests/Unit/Basis/test_OrthogonalPolynomials.cpp
        Tests/Unit/Basis/test_BasisHessians.cpp
        Tests/Unit/Basis/test_ConstexprBasis.cpp
        Tests/Unit/Basis/test_C1Basis.cpp
        Tests/Unit/Basis/test_HigherOrderWedgePyramid.cpp
        Tests/Unit/Basis/test_BasisErrorPaths.cpp
        Tests/Unit/Basis/test_BubbleBasis.cpp
        Tests/Unit/Basis/test_main.cpp
    )
    add_executable(test_fe_basis ${FE_BASIS_TEST_SOURCES})
    _svmp_fe_target_enable_warnings(test_fe_basis)
    _svmp_fe_target_enable_developer_optimization_reports(test_fe_basis)
    _svmp_fe_target_enable_ipo(test_fe_basis)
    target_link_libraries(test_fe_basis
        PRIVATE
            svfe
            ${GTEST_LIBRARIES}
            Threads::Threads
    )
    svmp_add_gtest(FE_Basis_Tests TARGET test_fe_basis)

    add_executable(basis_perf_microbench
        Tests/Benchmarks/basis_perf_microbench.cpp
    )
    _svmp_fe_target_enable_warnings(basis_perf_microbench)
    _svmp_fe_target_enable_developer_optimization_reports(basis_perf_microbench)
    _svmp_fe_target_enable_ipo(basis_perf_microbench)
    set_target_properties(basis_perf_microbench PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
    )
    target_link_libraries(basis_perf_microbench
        PRIVATE
            svfe
            Threads::Threads
    )

    # Geometry module tests
    set(FE_GEOMETRY_TEST_SOURCES
        Tests/Unit/Geometry/test_LinearMapping.cpp
        Tests/Unit/Geometry/test_FrameGeometry.cpp
        Tests/Unit/Geometry/test_CutQuadrature.cpp
        Tests/Unit/Geometry/test_CutInterfaceFieldEvaluation.cpp
        Tests/Unit/Geometry/test_GeneratedActiveBoundaryDomain.cpp
        Tests/Unit/Geometry/test_GeneratedInterfaceBoundaryIntersectionDomain.cpp
        Tests/Unit/Geometry/test_LevelSetInterfaceBuilder.cpp
        Tests/Unit/Geometry/test_LevelSetInterfaceDiagnostics.cpp
        Tests/Unit/Geometry/test_LevelSetInterfaceDomain.cpp
        Tests/Unit/Geometry/test_LevelSetInterfaceGeometryWriter.cpp
        Tests/Unit/Geometry/test_ProducerArithmeticAssessment.cpp
        Tests/Unit/Geometry/test_FrameAwareTransform.cpp
        Tests/Unit/Geometry/test_MovingFrame.cpp
        Tests/Unit/Geometry/test_FiniteDeformationKinematics.cpp
        Tests/Unit/Geometry/test_IsoparametricMapping.cpp
        Tests/Unit/Geometry/test_JacobianCacheGeometryQuadrature.cpp
        Tests/Unit/Geometry/test_MetricSurfacePushForward.cpp
        Tests/Unit/Geometry/test_HigherOrderMappings.cpp
        Tests/Unit/Geometry/test_ElementTypeCoverage.cpp
        Tests/Unit/Geometry/test_Pyramid14Mapping.cpp
        Tests/Unit/Geometry/test_InverseMapping.cpp
        Tests/Unit/Geometry/test_NearestPointIndex.cpp
        Tests/Unit/Geometry/test_main.cpp
    )
    if(FE_ENABLE_ASSEMBLY)
        list(APPEND FE_GEOMETRY_TEST_SOURCES
            Tests/Unit/Geometry/test_PlanarMaterialCut.cpp
            Tests/Unit/Geometry/test_PlanarMaterialSweptContact.cpp
            Tests/Unit/Geometry/test_PlanarMaterialSources.cpp
            Tests/Unit/Geometry/test_PlanarMaterialP1Layout.cpp
            Tests/Unit/Geometry/test_PlanarMaterialComponentBalance.cpp
            Tests/Unit/Geometry/test_PlanarMaterialP1Projection.cpp
            Tests/Unit/Geometry/test_PlanarMaterialP1VertexTrace.cpp
        )
    endif()
    add_executable(test_fe_geometry ${FE_GEOMETRY_TEST_SOURCES})
    _svmp_fe_target_enable_warnings(test_fe_geometry)
    target_link_libraries(test_fe_geometry
        PRIVATE
            svfe
            ${GTEST_LIBRARIES}
    )
    _svmp_fe_use_boost_headers(test_fe_geometry)
    svmp_add_gtest(FE_Geometry_Tests TARGET test_fe_geometry)

    # Level-set module tests
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/LevelSet/test_main.cpp)
        set(FE_LEVELSET_TEST_SOURCES
            Tests/Unit/LevelSet/test_LevelSetConservativePhaseArtifact.cpp
            Tests/Unit/LevelSet/test_LevelSetConservativePhaseBenchmarks.cpp
            Tests/Unit/LevelSet/test_LevelSetConservativePhaseOperator.cpp
            Tests/Unit/LevelSet/test_LevelSetConservativePhaseRegions.cpp
            Tests/Unit/LevelSet/test_LevelSetConservativePhaseState.cpp
            Tests/Unit/LevelSet/test_LevelSetConservativePhaseTransport.cpp
            Tests/Unit/LevelSet/test_LevelSetConservativePhaseWorkflow.cpp
            Tests/Unit/LevelSet/test_LevelSetDiagnostics.cpp
            Tests/Unit/LevelSet/test_LevelSetGeometry.cpp
            Tests/Unit/LevelSet/test_AcceptedInterfaceRecords.cpp
            Tests/Unit/LevelSet/test_EnergyBalanceStepParticipant.cpp
            Tests/Unit/LevelSet/test_LevelSetSnapshotCompactRecords.cpp
            Tests/Unit/LevelSet/test_LevelSetSnapshotReuse.cpp
            Tests/Unit/LevelSet/test_LevelSetCutTopology.cpp
            Tests/Unit/LevelSet/test_LevelSetGeometryService.cpp
            Tests/Unit/LevelSet/test_LevelSetHeaders.cpp
            Tests/Unit/LevelSet/test_LevelSetInterfaceLifecycle.cpp
            Tests/Unit/LevelSet/test_LevelSetKinematicReconciliation.cpp
            Tests/Unit/LevelSet/test_LevelSetMaintenanceRequestSchedule.cpp
            Tests/Unit/LevelSet/test_MaintenanceSubstageLedger.cpp
            Tests/Unit/LevelSet/test_LevelSetSignDefinitePatchBounds.cpp
            Tests/Unit/LevelSet/test_LevelSetInterfacePreservingRedistancing.cpp
            Tests/Unit/LevelSet/test_LevelSetInterfacePreservingRedistancing3D.cpp
            Tests/Unit/LevelSet/test_LevelSetOptions.cpp
            Tests/Unit/LevelSet/test_LevelSetRestart.cpp
            Tests/Unit/LevelSet/test_LevelSetTransport.cpp
            Tests/Unit/LevelSet/test_LevelSetVolume.cpp
            Tests/Unit/LevelSet/test_LevelSetVolumeConstrainedMinimizer.cpp
            Tests/Unit/LevelSet/test_LevelSetWallAwareMaintenance.cpp
            Tests/Unit/LevelSet/test_main.cpp
        )
        if(FE_WITH_MESH)
            list(APPEND FE_LEVELSET_TEST_SOURCES
                Tests/Unit/LevelSet/test_LevelSetPdeVelocityExtension.cpp
                Tests/Unit/LevelSet/test_LevelSetSideSupport.cpp
            )
        endif()
        if(FE_WITH_MESH AND FE_ENABLE_ASSEMBLY)
            list(APPEND FE_LEVELSET_TEST_SOURCES Tests/Unit/LevelSet/test_PlanarMaterialSignedDistance.cpp)
        endif()
        add_executable(test_fe_levelset ${FE_LEVELSET_TEST_SOURCES})
        _svmp_fe_target_enable_warnings(test_fe_levelset)
        target_link_libraries(test_fe_levelset
            PRIVATE
                svfe
                ${GTEST_LIBRARIES}
        )
        # COST: serial seconds of the whole executable (Xeon Gold 5118); sets
        # the shard count, see Code/CMake/SvmpTestEntries.cmake.
        svmp_add_gtest(FE_LevelSet_Tests TARGET test_fe_levelset COST 1010)
    endif()

    # Elements module tests
    set(FE_ELEMENTS_TEST_SOURCES
        Tests/Unit/Elements/test_ConvergenceRates.cpp
        Tests/Unit/Elements/test_ElementCacheThreadSafety.cpp
        Tests/Unit/Elements/test_ReferenceElement.cpp
        Tests/Unit/Elements/test_LagrangeAndDGElements.cpp
        Tests/Unit/Elements/test_Order0Elements.cpp
        Tests/Unit/Elements/test_VectorSpectralAndComposite.cpp
        Tests/Unit/Elements/test_SpectralElementCollocation.cpp
        Tests/Unit/Elements/test_ElementFactoryCacheValidator.cpp
        Tests/Unit/Elements/test_ElementErrorPaths.cpp
        Tests/Unit/Elements/test_InterfaceContinuity.cpp
        Tests/Unit/Elements/test_main.cpp
    )
    add_executable(test_fe_elements ${FE_ELEMENTS_TEST_SOURCES})
    _svmp_fe_target_enable_warnings(test_fe_elements)
    target_link_libraries(test_fe_elements
        PRIVATE
            svfe
            ${GTEST_LIBRARIES}
    )
    svmp_add_gtest(FE_Elements_Tests TARGET test_fe_elements)

    # Spaces module tests
    file(GLOB FE_SPACES_TEST_SOURCES Tests/Unit/Spaces/test_*.cpp)
    if(FE_SPACES_TEST_SOURCES)
        add_executable(test_fe_spaces ${FE_SPACES_TEST_SOURCES})
        _svmp_fe_target_enable_warnings(test_fe_spaces)
        target_link_libraries(test_fe_spaces
            PRIVATE
                svfe
                ${GTEST_LIBRARIES}
        )
        svmp_add_gtest(FE_Spaces_Tests TARGET test_fe_spaces)
    endif()

	# Dofs module tests
	if(FE_BUILD_DOFS_TESTS)
		    set(FE_DOFS_TEST_SOURCES
		        Tests/Unit/Dofs/test_DofIndexSet.cpp
		        Tests/Unit/Dofs/test_DofMap.cpp
		        Tests/Unit/Dofs/test_DofHandler.cpp
		        Tests/Unit/Dofs/test_EntityDofMap.cpp
		        Tests/Unit/Dofs/test_FieldDofMap.cpp
		        Tests/Unit/Dofs/test_DofConstraints.cpp
		        Tests/Unit/Dofs/test_ConstrainedAssembly.cpp
		        Tests/Unit/Dofs/test_DofGraph.cpp
	        Tests/Unit/Dofs/test_BlockDofMap.cpp
	        Tests/Unit/Dofs/test_SubspaceView.cpp
		        Tests/Unit/Dofs/test_DofNumbering.cpp
		        Tests/Unit/Dofs/test_DofTools.cpp
		        Tests/Unit/Dofs/test_MeshTopologyBuilder.cpp
		        Tests/Unit/Dofs/test_GhostDofManager.cpp
		        Tests/Unit/Dofs/test_main.cpp
		    )
		    if(FE_WITH_MESH)
		        list(APPEND FE_DOFS_TEST_SOURCES Tests/Unit/Dofs/test_DofHandlerMesh.cpp)
		    endif()
			    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/Dofs/test_main.cpp)
			        add_executable(test_fe_dofs ${FE_DOFS_TEST_SOURCES})
			        _svmp_fe_target_enable_warnings(test_fe_dofs)
			        if(FE_WITH_MESH)
			            target_link_libraries(test_fe_dofs
			                PRIVATE
			                    svfe
			                    ${GTEST_LIBRARIES}
		            )
		        else()
		            target_link_libraries(test_fe_dofs
		                PRIVATE
		                    svfe_dofs
		                    ${GTEST_LIBRARIES}
		            )
		        endif()
		        svmp_add_gtest(FE_Dofs_Tests TARGET test_fe_dofs)
		    endif()
		endif()

    # Constraints module tests
    set(FE_CONSTRAINTS_TEST_SOURCES
        Tests/Unit/Constraints/test_AffineConstraints.cpp
        Tests/Unit/Constraints/test_DirichletBC.cpp
        Tests/Unit/Constraints/test_ConstraintTransform.cpp
        Tests/Unit/Constraints/test_PeriodicBC.cpp
        Tests/Unit/Constraints/test_MultiPointConstraint.cpp
        Tests/Unit/Constraints/test_ConstraintDependency.cpp
        Tests/Unit/Constraints/test_GaugeRegistry.cpp
        Tests/Unit/Constraints/test_GlobalConstraint.cpp
        Tests/Unit/Constraints/test_ParallelConstraints.cpp
        Tests/Unit/Constraints/test_ConstraintDistributor.cpp
        Tests/Unit/Constraints/test_ConstraintTools.cpp
        Tests/Unit/Constraints/test_main.cpp
    )
    if(FE_WITH_MESH)
        list(APPEND FE_CONSTRAINTS_TEST_SOURCES
            Tests/Unit/Constraints/test_CoupledFieldGaugeConstraint.cpp
            Tests/Unit/Constraints/test_LevelSetActiveSideVertexDirichletConstraint.cpp
            Tests/Unit/Constraints/test_SmallCutAggregationConstraint.cpp
            Tests/Unit/Constraints/test_ContactPointVelocityConstraint.cpp
            Tests/Unit/Constraints/test_ConstraintPlan.cpp
        )
    endif()
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/Constraints/test_main.cpp)
        add_executable(test_fe_constraints ${FE_CONSTRAINTS_TEST_SOURCES})
        _svmp_fe_target_enable_warnings(test_fe_constraints)
        target_link_libraries(test_fe_constraints
            PRIVATE
                svfe
                ${GTEST_LIBRARIES}
        )
        # Avoid leaking environment-specific RUNPATHs into test executables.
        set_target_properties(test_fe_constraints PROPERTIES
            SKIP_BUILD_RPATH TRUE
            BUILD_RPATH ""
            INSTALL_RPATH ""
        )
        svmp_add_gtest(FE_Constraints_Tests TARGET test_fe_constraints)
    endif()

    # Sparsity module tests
    set(FE_SPARSITY_TEST_SOURCES
        # Phase 1: CORE tests
        Tests/Unit/Sparsity/test_SparsityPattern.cpp
        Tests/Unit/Sparsity/test_SparsityPattern_Optimization.cpp
        Tests/Unit/Sparsity/test_DistributedSparsityPattern.cpp
        Tests/Unit/Sparsity/test_ParallelSparsity.cpp
        Tests/Unit/Sparsity/test_SparsityBuilder.cpp
        # Phase 2: HIGH priority tests
        Tests/Unit/Sparsity/test_ConstraintSparsityAugmenter.cpp
        Tests/Unit/Sparsity/test_DGSparsityBuilder.cpp
        Tests/Unit/Sparsity/test_SparsityPreallocation.cpp
        Tests/Unit/Sparsity/test_BlockSparsity.cpp
        Tests/Unit/Sparsity/test_CompressedSparsity.cpp
        Tests/Unit/Sparsity/test_SparsityFormat.cpp
        # Phase 3: MEDIUM priority tests
        Tests/Unit/Sparsity/test_SparsityTwoPassBuilder.cpp
        Tests/Unit/Sparsity/test_SparsityOps.cpp
        Tests/Unit/Sparsity/test_GraphSparsity.cpp
        Tests/Unit/Sparsity/test_SparsityOptimizer.cpp
        Tests/Unit/Sparsity/test_SparsityFactory.cpp
        # Phase 4: LOW priority / Advanced tests
        Tests/Unit/Sparsity/test_SparsityCache.cpp
        Tests/Unit/Sparsity/test_SparsityAnalyzer.cpp
        Tests/Unit/Sparsity/test_AdaptiveSparsity.cpp
        Tests/Unit/Sparsity/test_main.cpp
    )
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/Sparsity/test_main.cpp)
        add_executable(test_fe_sparsity ${FE_SPARSITY_TEST_SOURCES})
        _svmp_fe_target_enable_warnings(test_fe_sparsity)
        target_link_libraries(test_fe_sparsity
            PRIVATE
                svfe
                ${GTEST_LIBRARIES}
        )
        svmp_add_gtest(FE_Sparsity_Tests TARGET test_fe_sparsity)
    endif()

    # Analysis module tests
    set(FE_ANALYSIS_TEST_SOURCES
        Tests/Unit/Analysis/test_ProblemAnalysisTypes.cpp
        Tests/Unit/Analysis/test_FormulationRecord.cpp
        Tests/Unit/Analysis/test_FormAnalysisBridge.cpp
        Tests/Unit/Analysis/test_FormStructureAnalyzer.cpp
        Tests/Unit/Analysis/test_BoundaryConditionDescriptor.cpp
        Tests/Unit/Analysis/test_TopologyAnalysisContext.cpp
        Tests/Unit/Analysis/test_ConstraintAnalysisSummary.cpp
        Tests/Unit/Analysis/test_AnalyzerPasses.cpp
        Tests/Unit/Analysis/test_Phase9Integration.cpp
        Tests/Unit/Analysis/test_ContributionDescriptor.cpp
        Tests/Unit/Analysis/test_FormContributionLowerer.cpp
        Tests/Unit/Analysis/test_InterfaceValidation.cpp
        Tests/Unit/Analysis/test_Phase19InterfaceAware.cpp
        Tests/Unit/Analysis/test_Phase24AdvancedClaims.cpp
        Tests/Unit/Analysis/test_NumericSummaryPlanner.cpp
        Tests/Unit/Analysis/test_Phase4CoreExtensions.cpp
        Tests/Unit/Analysis/test_Phase5SparseMatrixSummaryScanner.cpp
        Tests/Unit/Analysis/test_Phase6ExtendedAnalyzers.cpp
        Tests/Unit/Analysis/test_Phase7MathematicalIntegration.cpp
        Tests/Unit/Analysis/test_AnalysisEvidenceContracts.cpp
        Tests/Unit/Analysis/test_AnalysisSummaryProducer.cpp
        Tests/Unit/Analysis/test_FortinOperatorAutogeneration.cpp
        Tests/Unit/Analysis/test_SaddlePointSchurSpectrum.cpp
        Tests/Unit/Analysis/test_GradientVisibilityCertificate.cpp
        Tests/Unit/Analysis/test_main.cpp
    )
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/Analysis/test_main.cpp)
        add_executable(test_fe_analysis ${FE_ANALYSIS_TEST_SOURCES})
        _svmp_fe_target_enable_warnings(test_fe_analysis)
        target_link_libraries(test_fe_analysis
            PRIVATE
                svfe
                ${GTEST_LIBRARIES}
        )
        set_target_properties(test_fe_analysis PROPERTIES
            SKIP_BUILD_RPATH TRUE
            BUILD_RPATH ""
            INSTALL_RPATH ""
        )
        svmp_add_gtest(FE_Analysis_Tests TARGET test_fe_analysis)
    endif()

    if(FE_ENABLE_ASSEMBLY)
        # Backends module tests
	        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/Backends/test_main.cpp)
	            set(FE_BACKENDS_TEST_SOURCES
	                Tests/Unit/Backends/test_BackendOptions.cpp
	                Tests/Unit/Backends/test_BackendCapability.cpp
	                Tests/Unit/Backends/test_BackendKind.cpp
	                Tests/Unit/Backends/test_BackendFactory.cpp
	                Tests/Unit/Backends/test_BlockSystems.cpp
	                Tests/Unit/Backends/test_EigenBackend.cpp
	                Tests/Unit/Backends/test_FsilsBackend.cpp
	                Tests/Unit/Backends/test_LinearSolverConformance.cpp
	                Tests/Unit/Backends/test_PetscBackend.cpp
	                Tests/Unit/Backends/test_PetscNullspaceMPI.cpp
	                Tests/Unit/Backends/test_GaugeDiagnostics.cpp
	                Tests/Unit/Backends/test_FsilsBlockPreconditioners.cpp
	                Tests/Unit/Backends/test_LinearSolverReplay.cpp
	                Tests/Unit/Backends/test_main.cpp
		            )
		            add_executable(test_fe_backends ${FE_BACKENDS_TEST_SOURCES})
		            _svmp_fe_target_enable_warnings(test_fe_backends)
		            target_link_libraries(test_fe_backends
		                PRIVATE
		                    svfe
		                    ${GTEST_LIBRARIES}
	            )
	            svmp_add_gtest(FE_Backends_Tests TARGET test_fe_backends)
	        endif()

	        # Trilinos-specific backends tests (separate main for Tpetra init)
	        set(FE_TRILINOS_BACKENDS_TEST_SOURCES
	                Tests/Unit/Backends/test_TrilinosBackend.cpp
	                Tests/Unit/Backends/test_TrilinosMatrixAssembly.cpp
	                Tests/Unit/Backends/test_LinearSolverConformance_Trilinos.cpp
	                Tests/Unit/Backends/test_trilinos_main.cpp
		            )
	        if(FE_ENABLE_TRILINOS AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/Backends/test_trilinos_main.cpp)
		            add_executable(test_fe_backends_trilinos ${FE_TRILINOS_BACKENDS_TEST_SOURCES})
		            _svmp_fe_target_enable_warnings(test_fe_backends_trilinos)
		            target_link_libraries(test_fe_backends_trilinos
		                PRIVATE
		                    svfe
		                    ${GTEST_LIBRARIES}
	            )
	            svmp_add_gtest(FE_Trilinos_Backends_Tests TARGET test_fe_backends_trilinos)
	            if(MPIEXEC_EXECUTABLE AND "MPI" IN_LIST Trilinos_TPL_LIST)
	                svmp_add_gtest(FE_Trilinos_Matrix_Assembly_MPI
	                    TARGET test_fe_backends_trilinos MPI_RANKS 2 TIMEOUT 120
	                    LABELS MPI FILTER "TrilinosMatrixAssembly.*")
	            endif()
	        endif()

        # Forms module tests (depends on Assembly)
        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/Forms/test_main.cpp)
    file(GLOB_RECURSE FE_FORMS_TEST_SOURCES CONFIGURE_DEPENDS
        Tests/Unit/Forms/test_*.cpp)
	            add_executable(test_fe_forms ${FE_FORMS_TEST_SOURCES})
	            _svmp_fe_target_enable_warnings(test_fe_forms)
	            target_link_libraries(test_fe_forms
	                PRIVATE
	                    svfe
	                    ${GTEST_LIBRARIES}
            )
            svmp_add_gtest(FE_Forms_Tests TARGET test_fe_forms)
        endif()

        # PostProcessing module tests (derived output registration/evaluation)
        if(FE_WITH_MESH AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/PostProcessing/test_main.cpp)
            set(FE_POSTPROCESSING_TEST_SOURCES
                Tests/Unit/PostProcessing/test_DerivedResultPostProcessing.cpp
                Tests/Unit/PostProcessing/test_ExposureAccumulator.cpp
                Tests/Unit/PostProcessing/test_PostProcessingInfrastructureIntegration.cpp
                Tests/Unit/PostProcessing/test_Reduction.cpp
                Tests/Unit/PostProcessing/test_main.cpp
            )
            add_executable(test_fe_postprocessing ${FE_POSTPROCESSING_TEST_SOURCES})
            _svmp_fe_target_enable_warnings(test_fe_postprocessing)
            target_link_libraries(test_fe_postprocessing
                PRIVATE
                    svfe
                    ${GTEST_LIBRARIES}
            )
            svmp_add_gtest(FE_PostProcessing_Tests TARGET test_fe_postprocessing)
        endif()

        # Constitutive module tests (depends on Forms + Systems + Assembly)
        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/Constitutive/test_main.cpp)
            set(FE_CONSTITUTIVE_TEST_SOURCES
                Tests/Unit/Constitutive/test_ModelCRTP.cpp
                Tests/Unit/Constitutive/test_LawAdapters.cpp
                Tests/Unit/Constitutive/test_StateLayoutAndView.cpp
                Tests/Unit/Constitutive/test_MaterialStatePlumbing.cpp
                Tests/Unit/Constitutive/test_Parameters.cpp
                Tests/Unit/Constitutive/test_GlobalLaw.cpp
                Tests/Unit/Constitutive/test_StressTangentContract.cpp
	                Tests/Unit/Constitutive/test_main.cpp
	            )
	            add_executable(test_fe_constitutive ${FE_CONSTITUTIVE_TEST_SOURCES})
	            _svmp_fe_target_enable_warnings(test_fe_constitutive)
	            target_link_libraries(test_fe_constitutive
	                PRIVATE
	                    svfe
	                    ${GTEST_LIBRARIES}
            )
            svmp_add_gtest(FE_Constitutive_Tests TARGET test_fe_constitutive)
        endif()

        # Assembly module tests
        set(FE_ASSEMBLY_TEST_SOURCES
	            # Phase 1: CORE tests
	            Tests/Unit/Assembly/test_GlobalSystemView.cpp
	            Tests/Unit/Assembly/test_AssemblyKernel.cpp
	            Tests/Unit/Assembly/test_AssemblyPerformance.cpp
	            Tests/Unit/Assembly/test_TimeIntegrationContext.cpp
	            Tests/Unit/Integration/test_StiffnessMatrix.cpp
	            Tests/Unit/Assembly/test_AssemblyContext.cpp
            Tests/Unit/Assembly/test_JITKernelArgsPacking.cpp
            Tests/Unit/Assembly/test_StandardAssembler.cpp
            Tests/Unit/Assembly/test_VectorBasisOrientationAssembly.cpp
            Tests/Unit/Assembly/test_AssemblerSelection.cpp
	            Tests/Unit/Assembly/test_ParallelAssembler.cpp
	            Tests/Unit/Assembly/test_GhostContributionManager.cpp
            # Phase 2: HIGH priority tests
            Tests/Unit/Assembly/test_AssemblyLoop.cpp
            Tests/Unit/Assembly/test_AssemblyConstraintDistributor.cpp
            Tests/Unit/Assembly/test_AssemblyConstraintDistributor_Integration.cpp
            Tests/Unit/Assembly/test_NonlinearAssemblyDriver.cpp
            Tests/Unit/Assembly/test_NonlinearAssemblyDriver_EndToEnd.cpp
            Tests/Unit/Assembly/test_ColoredAssembler.cpp
            Tests/Unit/Assembly/test_MatrixFreeAssembler.cpp
            Tests/Unit/Assembly/test_BlockAssembler.cpp
            # Phase 3: MEDIUM priority tests
            Tests/Unit/Assembly/test_FunctionalAssembler.cpp
            Tests/Unit/Assembly/test_WorkStreamAssembler.cpp
            Tests/Unit/Assembly/test_CachedAssembler.cpp
            Tests/Unit/Assembly/test_VectorizationHelper.cpp
            Tests/Unit/Assembly/test_SymbolicAssembler.cpp
            Tests/Unit/Assembly/test_DeviceAssembler.cpp
            Tests/Unit/Assembly/test_ManufacturedSolutionConvergence.cpp
            Tests/Unit/Assembly/test_ManufacturedSolutionConvergence_ElementTypes.cpp
            # Phase 4: LOW priority / Advanced tests
            Tests/Unit/Assembly/test_AssemblyScheduler.cpp
            Tests/Unit/Assembly/test_AssemblyStatistics.cpp
            Tests/Unit/Assembly/test_main.cpp
        )
        if(FE_WITH_MESH)
            list(APPEND FE_ASSEMBLY_TEST_SOURCES
                Tests/Unit/Assembly/test_CompositeMeshAccess.cpp
                Tests/Unit/Assembly/test_GeneratedBoundaryAggregateTraceCertificate.cpp
                Tests/Unit/Assembly/test_MeshAccess.cpp
                Tests/Unit/Assembly/test_MeshAccess_HighOrder.cpp
            )
	        endif()
	        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/Assembly/test_main.cpp)
	            add_executable(test_fe_assembly ${FE_ASSEMBLY_TEST_SOURCES})
	            _svmp_fe_target_enable_warnings(test_fe_assembly)
	            target_link_libraries(test_fe_assembly
	                PRIVATE
	                    svfe
	                    ${GTEST_LIBRARIES}
            )
            svmp_add_gtest(FE_Assembly_Tests TARGET test_fe_assembly)

            # Threaded assembly: bitwise equality with the serial loops
            # (FE/Docs/ThreadedAssembly.md). A separate executable keeps it
            # quick to build alone, for example under ThreadSanitizer.
            add_executable(test_fe_threaded_assembly
                Tests/Unit/Assembly/test_ThreadedAssembly.cpp
                Tests/Unit/Assembly/test_main.cpp)
            _svmp_fe_target_enable_warnings(test_fe_threaded_assembly)
            target_link_libraries(test_fe_threaded_assembly
                PRIVATE
                    svfe
                    ${GTEST_LIBRARIES}
            )
            svmp_add_gtest(FE_ThreadedAssembly_Tests TARGET test_fe_threaded_assembly)
        endif()

        # Auxiliary module tests (auxiliary state subsystem)
        if(FE_WITH_MESH AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/Auxiliary/test_main.cpp)
            set(FE_AUXILIARY_TEST_SOURCES
                Tests/Unit/Auxiliary/test_AuxiliaryStateTypes.cpp
                Tests/Unit/Auxiliary/test_AuxiliaryStateStorage.cpp
                Tests/Unit/Auxiliary/test_AuxiliaryHistoryBuffer.cpp
                Tests/Unit/Auxiliary/test_AuxiliaryStateIndexing.cpp
                Tests/Unit/Auxiliary/test_AuxiliaryStateManager.cpp
                Tests/Unit/Auxiliary/test_AuxiliaryStateModel.cpp
                Tests/Unit/Auxiliary/test_AuxiliaryInputRegistry.cpp
                Tests/Unit/Auxiliary/test_AuxiliaryOperators.cpp
                Tests/Unit/Auxiliary/test_AuxiliaryModelBuilder.cpp
                Tests/Unit/Auxiliary/test_AuxiliaryScopeResolution.cpp
                Tests/Unit/Auxiliary/test_main.cpp
            )
            add_executable(test_fe_auxiliary ${FE_AUXILIARY_TEST_SOURCES})
            _svmp_fe_target_enable_warnings(test_fe_auxiliary)
            target_link_libraries(test_fe_auxiliary
                PRIVATE
                    svfe
                    ${GTEST_LIBRARIES}
            )
            svmp_add_gtest(FE_Auxiliary_Tests TARGET test_fe_auxiliary)
        endif()

        # Systems module tests (Systems depends on Assembly; tests also require Mesh)
        if(FE_WITH_MESH AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/Systems/test_main.cpp)
	            set(FE_SYSTEMS_TEST_SOURCES
		                Tests/Unit/Systems/test_ContactProximityInfrastructure.cpp
		                Tests/Unit/Systems/test_CutIntegrationInfrastructure.cpp
		                Tests/Unit/Systems/test_BoundaryDistanceService.cpp
		                Tests/Unit/Systems/test_FieldRegistry.cpp
		                Tests/Unit/Systems/test_FieldStateRecords.cpp
		                Tests/Unit/Systems/test_BoundedUpdatePolicy.cpp
		                Tests/Unit/Systems/test_PairedExchange.cpp
		                Tests/Unit/Systems/test_StateAdmissibility.cpp
		                Tests/Unit/Systems/test_FEInfrastructureIntegration.cpp
		                Tests/Unit/Systems/test_ContactPenaltyKernel.cpp
		                Tests/Unit/Systems/test_SurfaceContactKernel.cpp
		                Tests/Unit/Systems/test_SearchAccess.cpp
		                Tests/Unit/Systems/test_MultiMeshInterfaceOperators.cpp
		                Tests/Unit/Systems/test_SlidingInterfaceOperators.cpp
		                Tests/Unit/Systems/test_ParameterRegistry.cpp
		                Tests/Unit/Systems/test_FieldEvaluation.cpp
                Tests/Unit/Systems/test_PrescribedFieldCoefficientPairs.cpp
		                Tests/Unit/Systems/test_FEAdaptivityTransfer.cpp
		                Tests/Unit/Systems/test_FEMovingMeshRestart.cpp
		                Tests/Unit/Systems/test_GeometricNonlinearity.cpp
		                Tests/Unit/Systems/test_MaterialStateProvider.cpp
		                Tests/Unit/Systems/test_FESystem.cpp
		                Tests/Unit/Systems/test_FESystemAttachments.cpp
		                Tests/Unit/Systems/test_FESystemEdgeCases.cpp
		                Tests/Unit/Systems/test_GlobalKernelStateProvider.cpp
		                Tests/Unit/Systems/test_OperatorRegistry.cpp
		                Tests/Unit/Systems/test_SystemAssembly.cpp
		                Tests/Unit/Systems/test_SystemsExceptions.cpp
		                Tests/Unit/Systems/test_TimeIntegrator.cpp
		                Tests/Unit/Systems/test_TransientSystem.cpp
		                Tests/Unit/Systems/test_ExactAccumulator.cpp
		                Tests/Unit/Systems/test_AcceptedStageRecords.cpp
		                Tests/Unit/Systems/test_FunctionalFormEvaluator.cpp
		                Tests/Unit/Systems/test_EnergyBalanceLedger.cpp
		                Tests/Unit/Systems/test_MeshBoundaryKinematics.cpp
		                Tests/Unit/Systems/test_VertexFieldInitialization.cpp
		                Tests/Unit/Systems/test_MeshNormalConstraintStageMeasurements.cpp
		                Tests/Unit/Systems/test_SnapshotFieldEvaluator.cpp
		                Tests/Unit/Systems/test_FESystemMultiMesh.cpp
		                Tests/Unit/Systems/test_SummationRounding.cpp
		                Tests/Unit/Systems/test_AssemblerSelection.cpp
		                Tests/Unit/Systems/test_MultiFieldRectangularAssembly.cpp
                Tests/Unit/Systems/test_NavierStokesCoupled.cpp
                Tests/Unit/Systems/test_JacobianVerification.cpp
                Tests/Unit/Systems/test_ShapeDerivatives.cpp
                Tests/Unit/Systems/test_SystemConstraints.cpp
                Tests/Unit/Systems/test_SetupStoragePlan.cpp
                Tests/Unit/Systems/test_VectorBasisConstraints.cpp
                Tests/Unit/Systems/test_StrongDirichletConstraint.cpp
                Tests/Unit/Systems/test_FormsInstaller.cpp
                Tests/Unit/Systems/test_JITBasisBakingGeometry.cpp
                Tests/Unit/Systems/test_SystemManifest.cpp
                Tests/Unit/Systems/test_MixedManualParity.cpp
                Tests/Unit/Systems/test_MixedFormPerformance.cpp
                Tests/Unit/Systems/test_MortarHybridInterface.cpp
                Tests/Unit/Systems/test_InterfaceTraceConventions.cpp
                Tests/Unit/Systems/test_GlobalMultiplier.cpp
                Tests/Unit/Systems/test_InterfaceMultiplier.cpp
                Tests/Unit/Systems/test_InterfaceOrientation.cpp
	                Tests/Unit/Systems/test_BackendParity.cpp
	                Tests/Unit/Systems/test_CanonicalWorkflow.cpp
	                Tests/Unit/Systems/test_GaugeIntegration.cpp
	                Tests/Unit/Systems/test_BoundaryIntegralInput.cpp
	                Tests/Unit/Systems/test_OperatorBackends.cpp
                Tests/Unit/Systems/test_TransientDt.cpp
                Tests/Unit/Systems/test_GeneralityBenchmark.cpp
                Tests/Unit/Systems/test_GeneralityBenchmarkGaps.cpp
                Tests/Unit/Systems/test_main.cpp
	            )
	            add_executable(test_fe_systems ${FE_SYSTEMS_TEST_SOURCES})
	            _svmp_fe_target_enable_warnings(test_fe_systems)
	            target_link_libraries(test_fe_systems
	                PRIVATE
	                    svfe
	                    ${GTEST_LIBRARIES}
            )
            # The full sweep of the complete shape-derivative tests runs on demand
            # (test_ShapeDerivatives.cpp): --gtest_filter='CompleteShapeDerivativeSweep.*'.
            svmp_add_gtest(FE_Systems_Tests TARGET test_fe_systems COST 62
                           FILTER "-CompleteShapeDerivativeSweep.*")

            # Trace multipliers written as restricted volume fields (D54 LM3):
            # the support restriction, the multiplier rows at setup, the
            # multiplier enforcement of the Dirichlet condition and the B1, B2,
            # I3 cases, and its other weak traces (B4).
            add_executable(test_fe_trace_multipliers
                Tests/Unit/Constraints/test_SupportRestrictionConstraint.cpp
                Tests/Unit/Systems/test_TraceMultiplier.cpp
                Tests/Unit/Systems/test_main.cpp
            )
            _svmp_fe_target_enable_warnings(test_fe_trace_multipliers)
            target_link_libraries(test_fe_trace_multipliers
                PRIVATE
                    svfe
                    ${GTEST_LIBRARIES}
            )
            svmp_add_gtest(FE_TraceMultiplier_Tests TARGET test_fe_trace_multipliers)
        endif()

        # TimeStepping module tests (depends on Systems + Forms + Backends; no Mesh required)
	        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Tests/Unit/TimeStepping/test_main.cpp)
		            set(FE_TIMESTEPPING_TEST_SOURCES
		                Tests/Unit/TimeStepping/test_TimeHistory.cpp
		                Tests/Unit/TimeStepping/test_TimeIntegrators.cpp
		                Tests/Unit/TimeStepping/test_CollocationMethods.cpp
		                Tests/Unit/TimeStepping/test_FieldRepairPublication.cpp
		                Tests/Unit/TimeStepping/test_GeneratedState.cpp
		                Tests/Unit/TimeStepping/test_TimeLoopStability.cpp
		                Tests/Unit/TimeStepping/test_MovingMeshTimeIntegration.cpp
		                Tests/Unit/TimeStepping/test_TimeSteppingUtils.cpp
		                Tests/Unit/TimeStepping/test_StepControllers.cpp
		                Tests/Unit/TimeStepping/test_NewtonSolver.cpp
		                Tests/Unit/TimeStepping/test_MultiStageScheme.cpp
		                Tests/Unit/TimeStepping/test_StepController.cpp
		                Tests/Unit/TimeStepping/test_TimeLoopStageTimes.cpp
		                Tests/Unit/TimeStepping/test_TimeLoopConvergence.cpp
		                Tests/Unit/TimeStepping/test_MasterBearingConstraintTransient.cpp
		                Tests/Unit/TimeStepping/test_TimeLoopAcceptedState.cpp
		                Tests/Unit/TimeStepping/test_TimeLoopEndpointPressure.cpp
		                Tests/Unit/TimeStepping/test_CellLocalFieldTimeIntegration.cpp
		                Tests/Unit/TimeStepping/test_TimeHistoryCheckpoint.cpp
		                Tests/Unit/TimeStepping/test_OverlappingFieldInitialization.cpp
		                Tests/Unit/TimeStepping/test_TimeLoopDissipation.cpp
		                Tests/Unit/TimeStepping/test_DiscreteEnergyIdentity.cpp
		                Tests/Unit/TimeStepping/test_RowConsistencyHarness.cpp
		                Tests/Unit/TimeStepping/test_DynamicSubscaleAdvectionDiffusion.cpp
		                Tests/Unit/TimeStepping/test_DynamicSubscaleSaddlePoint.cpp
		                Tests/Unit/TimeStepping/test_CellLocalCondensation.cpp
	                Tests/Unit/TimeStepping/test_TimeLoopPerformance.cpp
	                Tests/Unit/TimeStepping/test_StepParticipants.cpp
		                Tests/Unit/TimeStepping/test_main.cpp
		            )
	            add_executable(test_fe_timestepping ${FE_TIMESTEPPING_TEST_SOURCES})
	            _svmp_fe_target_enable_warnings(test_fe_timestepping)
	            target_link_libraries(test_fe_timestepping
	                PRIVATE
	                    svfe
	                    ${GTEST_LIBRARIES}
            )
            svmp_add_gtest(FE_TimeStepping_Tests TARGET test_fe_timestepping)
        endif()
    endif()

    # Add MPI tests if MPI is enabled
    if(FE_ENABLE_MPI AND MPIEXEC_EXECUTABLE)

        file(GLOB FE_SPARSITY_MPI_TEST_SOURCES
            Tests/Unit/Sparsity/test_*MPI*.cpp
        )
        if(FE_SPARSITY_MPI_TEST_SOURCES)
            add_executable(test_fe_sparsity_mpi ${FE_SPARSITY_MPI_TEST_SOURCES})
            _svmp_fe_target_enable_warnings(test_fe_sparsity_mpi)
            if(TARGET GTest::gtest)
                target_link_libraries(test_fe_sparsity_mpi PRIVATE svfe GTest::gtest)
            else()
                set(_fe_sparsity_mpi_gtest_libs ${GTEST_LIBRARIES})
                list(REMOVE_ITEM _fe_sparsity_mpi_gtest_libs gtest_main GTest::gtest_main)
                target_link_libraries(test_fe_sparsity_mpi PRIVATE svfe ${_fe_sparsity_mpi_gtest_libs})
            endif()
            set_target_properties(test_fe_sparsity_mpi PROPERTIES
                SKIP_BUILD_RPATH TRUE
                BUILD_RPATH ""
                INSTALL_RPATH ""
            )
            add_fe_mpi_test(test_fe_sparsity_mpi 2)
        endif()

        file(GLOB FE_MPI_TEST_SOURCES
            Tests/Unit/Dofs/test_*MPI*.cpp
	        )
	        if(FE_MPI_TEST_SOURCES)
	            add_executable(test_fe_mpi ${FE_MPI_TEST_SOURCES})
	            _svmp_fe_target_enable_warnings(test_fe_mpi)
	            # MPI tests provide their own main() to call MPI_Init/MPI_Finalize,
	            # so do not link gtest_main here.
	            if(TARGET GTest::gtest)
                target_link_libraries(test_fe_mpi PRIVATE svfe GTest::gtest)
            else()
                set(_fe_mpi_gtest_libs ${GTEST_LIBRARIES})
                list(REMOVE_ITEM _fe_mpi_gtest_libs gtest_main GTest::gtest_main)
                target_link_libraries(test_fe_mpi PRIVATE svfe ${_fe_mpi_gtest_libs})
            endif()
            # Add MPI test with different processor counts
            add_fe_mpi_test(test_fe_mpi 2)
            add_fe_mpi_test(test_fe_mpi 4)
        endif()

        if(FE_ENABLE_ASSEMBLY)
            file(GLOB FE_SYSTEMS_MPI_TEST_SOURCES
                Tests/Unit/Systems/test_*MPI*.cpp
            )
            if(FE_SYSTEMS_MPI_TEST_SOURCES)
                add_executable(test_fe_systems_mpi ${FE_SYSTEMS_MPI_TEST_SOURCES})
                _svmp_fe_target_enable_warnings(test_fe_systems_mpi)
                # MPI tests provide their own main() to call MPI_Init/MPI_Finalize,
                # so do not link gtest_main here.
                if(TARGET GTest::gtest)
                    target_link_libraries(test_fe_systems_mpi PRIVATE svfe GTest::gtest)
                else()
                    set(_fe_systems_mpi_gtest_libs ${GTEST_LIBRARIES})
                    list(REMOVE_ITEM _fe_systems_mpi_gtest_libs gtest_main GTest::gtest_main)
                    target_link_libraries(test_fe_systems_mpi PRIVATE svfe ${_fe_systems_mpi_gtest_libs})
                endif()
                # Avoid leaking environment-specific RUNPATHs into test executables.
                set_target_properties(test_fe_systems_mpi PROPERTIES
                    SKIP_BUILD_RPATH TRUE
                    BUILD_RPATH ""
                    INSTALL_RPATH ""
                )
                add_fe_mpi_test(test_fe_systems_mpi 2)
                add_fe_mpi_test(test_fe_systems_mpi 4)
                # Field-state records written on one number of ranks and read on another, and time
                # stepping restarted across rank counts: one mpiexec launch per link of a fixture chain,
                # sharing a directory of the build tree (an FESystem runs on MPI_COMM_WORLD, so another
                # rank count needs another launch).
                set(_fs_root "${CMAKE_CURRENT_BINARY_DIR}/field_state_rank_change")
                foreach(_chain IN ITEMS "a;1;2;4" "b;4;1;2")
                    list(GET _chain 0 _tag)
                    list(GET _chain 1 _writers)
                    list(GET _chain 2 _reader1)
                    list(GET _chain 3 _reader2)
                    set(_name test_fe_systems_mpi_field_state_${_tag})
                    svmp_add_gtest(${_name}_write_np${_writers} TARGET test_fe_systems_mpi MPI_RANKS ${_writers}
                        TIMEOUT 300 LABELS MPI FILTER FieldStateRecordsMPI.WriteForRankCountChange
                        ENVIRONMENT "SVMP_FIELD_STATE_DIR=${_fs_root}/${_tag}")
                    set_tests_properties(${_name}_write_np${_writers} PROPERTIES FIXTURES_SETUP field_state_${_tag})
                    foreach(_readers IN ITEMS ${_reader1} ${_reader2})
                        svmp_add_gtest(${_name}_read_np${_readers} TARGET test_fe_systems_mpi MPI_RANKS ${_readers}
                            TIMEOUT 300 LABELS MPI FILTER FieldStateRecordsMPI.ReadAfterRankCountChange
                            ENVIRONMENT "SVMP_FIELD_STATE_DIR=${_fs_root}/${_tag}")
                        set_tests_properties(${_name}_read_np${_readers} PROPERTIES
                            FIXTURES_REQUIRED field_state_${_tag})
                    endforeach()
                endforeach()
                foreach(_scheme IN ITEMS GA BDF2)
                    set(_dir "${_fs_root}/time_chain_${_scheme}")
                    set(_name test_fe_systems_mpi_time_chain_${_scheme})
                    set(_fixture time_chain_${_scheme})
                    svmp_add_gtest(${_name}_reference_np1 TARGET test_fe_systems_mpi MPI_RANKS 1 TIMEOUT 300
                        LABELS MPI FILTER FieldStateRecordsMPI.TimeSteppingAcrossRankCounts
                        ENVIRONMENT "SVMP_CHAIN_SCHEME=${_scheme}" "SVMP_CHAIN_STOP=12"
                                    "SVMP_CHAIN_DUMP=${_dir}/reference")
                    set_tests_properties(${_name}_reference_np1 PROPERTIES FIXTURES_SETUP ${_fixture}_reference)
                    set(_from "")
                    set(_previous "")
                    foreach(_link IN ITEMS "a;1;3" "b;2;6" "c;4;9" "d;1;12")
                        list(GET _link 0 _tag)
                        list(GET _link 1 _ranks)
                        list(GET _link 2 _stop)
                        set(_env "SVMP_CHAIN_SCHEME=${_scheme}" "SVMP_CHAIN_STOP=${_stop}"
                                 "SVMP_CHAIN_FROM=${_from}" "SVMP_CHAIN_DUMP=${_dir}/chain")
                        if(NOT _stop EQUAL 12)
                            list(APPEND _env "SVMP_CHAIN_TO=${_dir}/checkpoint_${_stop}")
                        endif()
                        svmp_add_gtest(${_name}_${_tag}_np${_ranks} TARGET test_fe_systems_mpi MPI_RANKS ${_ranks}
                            TIMEOUT 300 LABELS MPI FILTER FieldStateRecordsMPI.TimeSteppingAcrossRankCounts
                            ENVIRONMENT ${_env})
                        set_tests_properties(${_name}_${_tag}_np${_ranks} PROPERTIES FIXTURES_SETUP ${_fixture}_${_tag})
                        if(_previous)
                            set_tests_properties(${_name}_${_tag}_np${_ranks} PROPERTIES
                                FIXTURES_REQUIRED ${_fixture}_${_previous})
                        endif()
                        set(_from "${_dir}/checkpoint_${_stop}")
                        set(_previous ${_tag})
                    endforeach()
                    svmp_add_gtest(${_name}_compare TARGET test_fe_systems_mpi MPI_RANKS 1 TIMEOUT 120 LABELS MPI
                        FILTER FieldStateRecordsMPI.TimeSteppingAcrossRankCountsMatchesTheUninterruptedRun
                        ENVIRONMENT "SVMP_CHAIN_COMPARE_REF=${_dir}/reference" "SVMP_CHAIN_COMPARE_CHAIN=${_dir}/chain")
                    set_tests_properties(${_name}_compare PROPERTIES
                        FIXTURES_REQUIRED "${_fixture}_reference;${_fixture}_d")
                endforeach()
            endif()
        endif()

        file(GLOB FE_CONSTRAINTS_MPI_TEST_SOURCES
            Tests/Unit/Constraints/test_*MPI*.cpp
	        )
        if(FE_CONSTRAINTS_MPI_TEST_SOURCES)
	            add_executable(test_fe_constraints_mpi ${FE_CONSTRAINTS_MPI_TEST_SOURCES})
	            _svmp_fe_target_enable_warnings(test_fe_constraints_mpi)
	            # MPI tests provide their own main() to call MPI_Init/MPI_Finalize,
	            # so do not link gtest_main here.
	            if(TARGET GTest::gtest)
                target_link_libraries(test_fe_constraints_mpi PRIVATE svfe GTest::gtest)
            else()
                set(_fe_constraints_mpi_gtest_libs ${GTEST_LIBRARIES})
                list(REMOVE_ITEM _fe_constraints_mpi_gtest_libs gtest_main GTest::gtest_main)
                target_link_libraries(test_fe_constraints_mpi PRIVATE svfe ${_fe_constraints_mpi_gtest_libs})
            endif()
            # Avoid leaking environment-specific RUNPATHs into test executables.
            set_target_properties(test_fe_constraints_mpi PROPERTIES
                SKIP_BUILD_RPATH TRUE
                BUILD_RPATH ""
                INSTALL_RPATH ""
            )
            add_fe_mpi_test(test_fe_constraints_mpi 2)
            add_fe_mpi_test(test_fe_constraints_mpi 4)
        endif()

        if(FE_ENABLE_ASSEMBLY)
            file(GLOB FE_ASSEMBLY_MPI_TEST_SOURCES
                Tests/Unit/Assembly/test_*MPI*.cpp
            )
            list(APPEND FE_ASSEMBLY_MPI_TEST_SOURCES
                Tests/Unit/Assembly/test_GhostContributionManagerMPI.cpp
            )
            list(REMOVE_DUPLICATES FE_ASSEMBLY_MPI_TEST_SOURCES)
            if(FE_ASSEMBLY_MPI_TEST_SOURCES)
                add_executable(test_fe_assembly_mpi ${FE_ASSEMBLY_MPI_TEST_SOURCES})
                _svmp_fe_target_enable_warnings(test_fe_assembly_mpi)
                # MPI tests provide their own main() to call MPI_Init/MPI_Finalize,
                # so do not link gtest_main here.
                if(TARGET GTest::gtest)
                    target_link_libraries(test_fe_assembly_mpi PRIVATE svfe GTest::gtest)
                else()
                    set(_fe_assembly_mpi_gtest_libs ${GTEST_LIBRARIES})
                    list(REMOVE_ITEM _fe_assembly_mpi_gtest_libs gtest_main GTest::gtest_main)
                    target_link_libraries(test_fe_assembly_mpi PRIVATE svfe ${_fe_assembly_mpi_gtest_libs})
                endif()
                # Avoid leaking environment-specific RUNPATHs into test executables.
                set_target_properties(test_fe_assembly_mpi PROPERTIES
                    SKIP_BUILD_RPATH TRUE
                    BUILD_RPATH ""
                    INSTALL_RPATH ""
                )
                add_fe_mpi_test(test_fe_assembly_mpi 2)
                add_fe_mpi_test(test_fe_assembly_mpi 4)
            endif()
        endif()

        file(GLOB FE_LEVELSET_MPI_TEST_SOURCES
            Tests/Unit/LevelSet/test_*MPI*.cpp
        )
        if(NOT FE_ENABLE_ASSEMBLY)
            list(FILTER FE_LEVELSET_MPI_TEST_SOURCES EXCLUDE
                REGEX "test_PlanarMaterial(Cut|P1Layout|P1Projection)MPI\\.cpp$")
        endif()
        if(NOT FE_WITH_MESH)
            list(FILTER FE_LEVELSET_MPI_TEST_SOURCES EXCLUDE
                REGEX "test_LevelSetPdeVelocityExtensionMPI\\.cpp$")
        endif()
        if(FE_WITH_MESH AND FE_ENABLE_ASSEMBLY)
            list(APPEND FE_LEVELSET_MPI_TEST_SOURCES
                Tests/Unit/LevelSet/test_PlanarMaterialSignedDistance.cpp
                Tests/Unit/Geometry/test_PlanarMaterialComponentBalance.cpp
                Tests/Unit/Geometry/test_PlanarMaterialSources.cpp)
        endif()
        if(FE_LEVELSET_MPI_TEST_SOURCES)
            add_executable(test_fe_levelset_mpi ${FE_LEVELSET_MPI_TEST_SOURCES})
            _svmp_fe_target_enable_warnings(test_fe_levelset_mpi)
            if(FE_WITH_MESH AND FE_ENABLE_ASSEMBLY)
                _svmp_fe_use_boost_headers(test_fe_levelset_mpi)
            endif()
            if(TARGET GTest::gtest)
                target_link_libraries(test_fe_levelset_mpi PRIVATE svfe GTest::gtest)
            else()
                set(_fe_levelset_mpi_gtest_libs ${GTEST_LIBRARIES})
                list(REMOVE_ITEM _fe_levelset_mpi_gtest_libs gtest_main GTest::gtest_main)
                target_link_libraries(test_fe_levelset_mpi PRIVATE svfe ${_fe_levelset_mpi_gtest_libs})
            endif()
            set_target_properties(test_fe_levelset_mpi PROPERTIES
                SKIP_BUILD_RPATH TRUE
                BUILD_RPATH ""
                INSTALL_RPATH ""
            )
            add_fe_mpi_test(test_fe_levelset_mpi 2)
            if(FE_WITH_MESH)
                # Distributed component solves of the PDE velocity extension
                # (component c on rank c) need at least three ranks; the cut
                # geometry and the interface-preserving redistancing are
                # compared with one rank on four as well.
                add_fe_mpi_test(test_fe_levelset_mpi 4
                    FILTER "LevelSetPdeVelocityExtensionMPI.FourRank*:CutGeometryMPI.FourRank*:LevelSetInterfacePreservingRedistancingMPI.*"
                    TIMEOUT 600)
            endif()
        endif()

	        if(FE_ENABLE_ASSEMBLY)
	            file(GLOB FE_BACKENDS_MPI_TEST_SOURCES
	                Tests/Unit/Backends/test_*MPI*.cpp
	            )
	            if(FE_BACKENDS_MPI_TEST_SOURCES)
	                add_executable(test_fe_backends_mpi ${FE_BACKENDS_MPI_TEST_SOURCES})
	                _svmp_fe_target_enable_warnings(test_fe_backends_mpi)
	                # MPI tests provide their own main() to call MPI_Init/MPI_Finalize,
	                # so do not link gtest_main here.
	                if(TARGET GTest::gtest)
	                    target_link_libraries(test_fe_backends_mpi PRIVATE svfe GTest::gtest)
	                else()
	                    set(_fe_backends_mpi_gtest_libs ${GTEST_LIBRARIES})
	                    list(REMOVE_ITEM _fe_backends_mpi_gtest_libs gtest_main GTest::gtest_main)
	                    target_link_libraries(test_fe_backends_mpi PRIVATE svfe ${_fe_backends_mpi_gtest_libs})
	                endif()
	                add_fe_mpi_test(test_fe_backends_mpi 2)
	                # A shared FSILS Dirichlet face that is empty on the middle
	                # rank of three (collective face reduction).
	                add_fe_mpi_test(test_fe_backends_mpi 3
	                    FILTER "FsilsBackendMPI.GmresWithDirichletFaceEmptyOnOneRank")
	                # Partition independence of the aggregation multigrid on
	                # one, three and four ranks (two ranks run with the rest).
	                if(MPIEXEC_EXECUTABLE)
	                    foreach(_fe_amg_np 1 3 4)
	                        svmp_add_gtest(test_fe_backends_amg_mpi_${_fe_amg_np}
	                            TARGET test_fe_backends_mpi
	                            MPI_RANKS ${_fe_amg_np}
	                            TIMEOUT 120
	                            LABELS MPI
	                            FILTER "FsilsAmgMPI.*")
	                    endforeach()
	                endif()
	            endif()
	        endif()
	    endif()
    # Mesh, assembly and MPI together provide the complete unit-test inventory.
    # The standalone configurations may build a subset of these modules.
    if(FE_WITH_MESH AND FE_ENABLE_ASSEMBLY AND FE_ENABLE_MPI AND MPIEXEC_EXECUTABLE)
        file(GLOB_RECURSE _fe_unregistered_tests CONFIGURE_DEPENDS
            RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "Tests/Unit/test_*.cpp")
        if(NOT FE_BUILD_DOFS_TESTS)
            list(FILTER _fe_unregistered_tests EXCLUDE REGEX "^Tests/Unit/Dofs/")
        endif()
        if(NOT TARGET test_fe_backends_trilinos)
            list(REMOVE_ITEM _fe_unregistered_tests ${FE_TRILINOS_BACKENDS_TEST_SOURCES})
        endif()
        get_property(_fe_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
        foreach(_target IN LISTS _fe_targets)
            if(_target MATCHES "^test_fe_")
                get_target_property(_sources ${_target} SOURCES)
                foreach(_source IN LISTS _sources)
                    if(IS_ABSOLUTE "${_source}")
                        file(RELATIVE_PATH _source "${CMAKE_CURRENT_SOURCE_DIR}" "${_source}")
                    endif()
                    list(REMOVE_ITEM _fe_unregistered_tests "${_source}")
                endforeach()
            endif()
        endforeach()
        if(_fe_unregistered_tests)
            list(JOIN _fe_unregistered_tests "\n  " _fe_missing)
            message(FATAL_ERROR "FE unit test sources missing from test targets:\n  ${_fe_missing}")
        endif()
    endif()

	endif()

#------------------------------------------------------------------------------
# Build examples if enabled
#------------------------------------------------------------------------------

if(FE_BUILD_EXAMPLES)
    # Add example subdirectory (if it exists)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Examples)
        file(GLOB FE_EXAMPLE_SOURCES Examples/*.cpp)
	        foreach(example_source ${FE_EXAMPLE_SOURCES})
	            get_filename_component(example_name ${example_source} NAME_WE)
	            add_executable(${example_name} ${example_source})
	            _svmp_fe_target_enable_warnings(${example_name})
	            target_link_libraries(${example_name} PRIVATE svfe)
	            set_target_properties(${example_name} PROPERTIES
	                RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples
	                FOLDER "Examples/FE"
            )
        endforeach()
    endif()
endif()

#------------------------------------------------------------------------------
# Installation (for standalone builds)
#------------------------------------------------------------------------------

if(FE_STANDALONE_BUILD)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    # Install the library
    install(TARGETS svfe
        EXPORT svfeTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )

    # When FE_WITH_MESH is enabled and Mesh is built as part of this build,
    # include svmesh in the export set so the generated package is consistent.
	    if(FE_WITH_MESH AND TARGET svmesh)
	        install(TARGETS svmesh
	            EXPORT svfeTargets
	            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
	            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
	            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
	            PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/svmesh
	        )
	    endif()

    # If Mesh (svmesh) pulled in bundled METIS/ParMETIS targets, ensure they are
    # part of the same export set so `install(EXPORT ...)` remains consistent.
    set(_fe_tp_targets
        ${GKLIB_INTERNAL_LIBRARY_NAME}
        ${METIS_INTERNAL_LIBRARY_NAME}
        ${PARMETIS_INTERNAL_LIBRARY_NAME}
        gklib_internal
        metis_internal
        parmetis_internal
    )
    list(REMOVE_DUPLICATES _fe_tp_targets)
    foreach(_fe_tp_target IN LISTS _fe_tp_targets)
        if(_fe_tp_target AND TARGET ${_fe_tp_target})
            install(TARGETS ${_fe_tp_target}
                EXPORT svfeTargets
                LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
                ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
                RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            )
        endif()
    endforeach()

    # Install headers preserving directory structure
    foreach(header ${FE_ALL_HEADERS})
        get_filename_component(dir ${header} DIRECTORY)
        install(FILES ${header}
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/svfe/${dir}
        )
    endforeach()

    # Generate and install export file
    install(EXPORT svfeTargets
        FILE svfeTargets.cmake
        NAMESPACE svfe::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/svfe
    )

    # Generate version file
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/svfeConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY AnyNewerVersion
    )

    # Configure and install config file
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/svfeConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/svfeConfig.cmake"
        @ONLY
    )

    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/svfeConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/svfeConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/svfe
    )

    # Install CMake modules if they might be useful for consumers
    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/cmake/
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/svfe/Modules
        FILES_MATCHING PATTERN "*.cmake"
        PATTERN "*.in" EXCLUDE
    )
endif()

#------------------------------------------------------------------------------
# Documentation
#------------------------------------------------------------------------------

if(FE_BUILD_DOCS)
    find_package(Doxygen)
    if(DOXYGEN_FOUND)
        set(DOXYGEN_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/docs)
        set(DOXYGEN_GENERATE_HTML YES)
        set(DOXYGEN_GENERATE_MAN NO)
        set(DOXYGEN_EXTRACT_ALL YES)
        set(DOXYGEN_EXTRACT_PRIVATE YES)
        set(DOXYGEN_RECURSIVE YES)
        set(DOXYGEN_USE_MDFILE_AS_MAINPAGE ${CMAKE_CURRENT_SOURCE_DIR}/README.md)

        doxygen_add_docs(fe_docs
            ${CMAKE_CURRENT_SOURCE_DIR}
            COMMENT "Generating FE library documentation"
        )
    else()
        message(WARNING "FE: Doxygen not found, documentation will not be built")
    endif()
endif()

#------------------------------------------------------------------------------
# Summary output
#------------------------------------------------------------------------------

if(FE_STANDALONE_BUILD)
    message(STATUS "")
    message(STATUS "========================================")
    message(STATUS " svMultiPhysics FE Library Configuration")
    message(STATUS "========================================")
    message(STATUS " Version:          ${PROJECT_VERSION}")
    message(STATUS " Build type:       ${CMAKE_BUILD_TYPE}")
    message(STATUS " Install prefix:   ${CMAKE_INSTALL_PREFIX}")
    message(STATUS "")
    message(STATUS " Options:")
    message(STATUS "   Shared library:   ${FE_BUILD_SHARED}")
    message(STATUS "   Build tests:      ${FE_BUILD_TESTS}")
    message(STATUS "   Build examples:   ${FE_BUILD_EXAMPLES}")
    message(STATUS "   Build docs:       ${FE_BUILD_DOCS}")
    message(STATUS "")
    message(STATUS " Features:")
    message(STATUS "   MPI support:      ${FE_ENABLE_MPI}")
    message(STATUS "   Eigen3:           ${FE_ENABLE_EIGEN}")
    message(STATUS "   Trilinos:         ${FE_ENABLE_TRILINOS}")
    message(STATUS "   PETSc:            ${FE_ENABLE_PETSC}")
    message(STATUS "   MUMPS:            ${FE_ENABLE_MUMPS}")
    message(STATUS "   Python bindings:  ${FE_ENABLE_PYTHON}")
    message(STATUS "")
    message(STATUS " Development:")
    message(STATUS "   Warnings:         ${FE_ENABLE_WARNINGS}")
    message(STATUS "   Warnings as err: ${FE_WARNINGS_AS_ERRORS}")
    message(STATUS "   Coverage:         ${FE_ENABLE_COVERAGE}")
    message(STATUS "   Valgrind:         ${FE_ENABLE_VALGRIND}")
    message(STATUS "   Sanitizers:       ${FE_ENABLE_SANITIZERS}")
    message(STATUS "   IPO/LTO:          ${FE_ENABLE_IPO}")
    message(STATUS "   Vector reports:   ${FE_ENABLE_VECTORIZATION_REPORTS}")
    message(STATUS "========================================")
    message(STATUS "")
endif()
