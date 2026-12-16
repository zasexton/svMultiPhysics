#-----------------------------------------------------------------------------
# Include Macros
#-----------------------------------------------------------------------------
include(InstallRequiredSystemLibraries)
include(CPackComponent)

#-----------------------------------------------------------------------------
# Install program
#-----------------------------------------------------------------------------
install(PROGRAMS ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS}
  DESTINATION ${SV_INSTALL_RUNTIME_DIR}
  COMPONENT CoreExecutables)

if(LINUX)
  set(SV_INSTALLER_TYPE DEB CACHE STRING "When distributing, specify the installer package type.")
    set_property(CACHE SV_INSTALLER_TYPE PROPERTY STRINGS DEB TGZ)
endif()

#-----------------------------------------------------------------------------
# Platform independent options
#-----------------------------------------------------------------------------
set(CPACK_PACKAGE_NAME "svMultiPhysics")
set(CPACK_PACKAGE_VENDOR "SimVascular.org")
set(CPACK_PACKAGE_CONTACT "SimVascular <sv@simvascular.org>")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "SimVascular Solvers")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/license.txt")
set(CPACK_PACKAGE_VERSION_MAJOR ${SV_MAJOR_VERSION})
set(CPACK_PACKAGE_VERSION_MINOR ${SV_MINOR_VERSION})
set(CPACK_PACKAGE_VERSION_PATCH ${SV_PATCH_VERSION})
if(SV_PACKAGE_VERSION)
  set(CPACK_PACKAGE_VERSION "${SV_PACKAGE_VERSION}")
endif()
set(INSTALL_TYPE_STR)
string(REPLACE "." "-" SV_INSTALL_VERSION_DIR ${SV_FULL_VERSION})

#-----------------------------------------------------------------------------
# WINDOWS
#-----------------------------------------------------------------------------
if(WIN32)
  # Package name
   set(CPACK_PACKAGE_FILE_NAME "svMultiPhysics-windows-win-x64-${SV_FULL_VERSION}${INSTALL_TYPE_STR}")

  set(SV_INSTALLER_TYPE ZIP CACHE STRING "Windows package generator")
  set(CPACK_GENERATOR "${SV_INSTALLER_TYPE}")
  set(SV_PACKAGE_EXTRA_LIBRARIES "" CACHE STRING "Additional dynamically loaded DLLs to package")
  set(SV_PACKAGE_EXTRA_LICENSES "" CACHE STRING "License files for additional packaged libraries")
  get_filename_component(compiler_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
  get_filename_component(compiler_prefix "${compiler_bin}" DIRECTORY)
  set(SV_PACKAGE_RUNTIME_DIRS "${compiler_bin}" CACHE STRING "Additional DLL search directories")
  # Refresh the default search path on each configure and preserve explicit overrides.
  if(MSVC AND SV_PACKAGE_RUNTIME_DIRS STREQUAL compiler_bin)
    file(TO_CMAKE_PATH "$ENV{CMAKE_PREFIX_PATH}" env_prefixes)
    foreach(prefix IN LISTS CMAKE_PREFIX_PATH env_prefixes)
      if(prefix AND IS_DIRECTORY "${prefix}/bin")
        list(APPEND SV_PACKAGE_RUNTIME_DIRS "${prefix}/bin")
      endif()
    endforeach()
    list(REMOVE_DUPLICATES SV_PACKAGE_RUNTIME_DIRS)
  endif()
  if(MINGW)
    set(toolchain_licenses "${compiler_prefix}/share/licenses/")
  endif()
  set(SV_PACKAGE_LICENSE_DIRS "${toolchain_licenses}" CACHE STRING "Directories of dependency license files to package")

  # Cpack install help
  set(CPACK_MONOLITHIC_INSTALL 1)
  set(CPACK_COMPONENTS_IGNORE_GROUPS 1)
  set(CPACK_INSTALL_CMAKE_PROJECTS "${CMAKE_BINARY_DIR};svMultiPhysics;CoreExecutables;/")

  # Run during both installation and CPack staging, after the binary is built.
  set(install_windows_runtime [==[
    if("@MINGW@")
      set(CMAKE_GET_RUNTIME_DEPENDENCIES_PLATFORM "windows+pe")
      set(CMAKE_GET_RUNTIME_DEPENDENCIES_TOOL "objdump")
      set(CMAKE_GET_RUNTIME_DEPENDENCIES_COMMAND "@CMAKE_OBJDUMP@")
    endif()
    set(extra_libraries "@SV_PACKAGE_EXTRA_LIBRARIES@")
    set(runtime_dirs "@SV_PACKAGE_RUNTIME_DIRS@")
    file(GET_RUNTIME_DEPENDENCIES
      EXECUTABLES "$<TARGET_FILE:svmultiphysics>"
      LIBRARIES ${extra_libraries}
      DIRECTORIES ${runtime_dirs}
      PRE_EXCLUDE_REGEXES "api-ms-.*" "ext-ms-.*" "[Mm][Ss][Mm][Pp][Ii]\\.[Dd][Ll][Ll]"
      POST_EXCLUDE_REGEXES [=[[/\\][Ss][Yy][Ss][Tt][Ee][Mm]32[/\\]]=]
      RESOLVED_DEPENDENCIES_VAR dependencies
      UNRESOLVED_DEPENDENCIES_VAR unresolved
      CONFLICTING_DEPENDENCIES_PREFIX conflicts)
    if(unresolved OR conflicts_FILENAMES)
      message(FATAL_ERROR "Unresolved DLLs: ${unresolved}; conflicting DLLs: ${conflicts_FILENAMES}")
    endif()
    file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/@SV_INSTALL_RUNTIME_DIR@"
      TYPE SHARED_LIBRARY FILES ${dependencies} ${extra_libraries})
  ]==])
  string(CONFIGURE "${install_windows_runtime}" install_windows_runtime @ONLY)
  install(CODE "${install_windows_runtime}" COMPONENT CoreExecutables)
  install(FILES "${SV_SOURCE_DIR}/../LICENSE.txt" "${SV_SOURCE_DIR}/../README.md"
    DESTINATION share/svMultiPhysics COMPONENT CoreExecutables)
  install(FILES ${SV_PACKAGE_EXTRA_LICENSES}
    DESTINATION share/svMultiPhysics/licenses/extra COMPONENT CoreExecutables)
  install(FILES "${SV_BINARY_DIR}/dependencies.txt" "${SV_BINARY_DIR}/toolchain.txt" "${SV_BINARY_DIR}/source-revision.txt"
    DESTINATION share/svMultiPhysics COMPONENT CoreExecutables OPTIONAL)
  install(DIRECTORY ${SV_PACKAGE_LICENSE_DIRS}
    DESTINATION share/svMultiPhysics/licenses COMPONENT CoreExecutables)
  # SV_PACKAGE_LICENSE_DIRS or SV_PACKAGE_EXTRA_LICENSES must provide the LGPL-2.1 text for gkregex. The bundled
  # Eigen and TinyXML-2 sources have no separate license files; these headers carry the notices.
  foreach(notice metis_internal/simvascular_metis_internal/LICENSE.txt parmetis_internal/simvascular_parmetis_internal/LICENSE.txt
      tetgen/simvascular_tetgen/LICENSE gklib_internal/simvascular_gklib_internal/gkregex.c
      gklib_internal/simvascular_gklib_internal/gkregex.h eigen/include/eigen3/Eigen/Core tinyxml/simvascular_tinyxml/tinyxml2.h)
    string(REGEX MATCH "^[a-z]+" dependency "${notice}")
    install(FILES "${SV_SOURCE_DIR}/ThirdParty/${notice}"
      DESTINATION "share/svMultiPhysics/licenses/${dependency}" COMPONENT CoreExecutables)
  endforeach()

  # Visual studios
  if(MSVC)
    set(CPACK_WIX_EXTENSIONS WixUtilExtension)
    set(CPACK_WIX_UI_BANNER ${CMAKE_CURRENT_SOURCE_DIR}/windows/msi-banner.jpg)
    set(CPACK_WIX_UI_DIALOG ${CMAKE_CURRENT_SOURCE_DIR}/windows/msi-dialog.jpg)
    if(SV_RELEASE_TYPE MATCHES "Release")
      set(CPACK_PACKAGE_INSTALL_DIRECTORY "SimVascular/Release")
      set(CPACK_WIX_PROGRAM_MENU_FOLDER "SimVascular")
      set(CPACK_WIX_PRODUCT_GUID "39068F8A-D4E9-405F-B22B-9B417849AEE6")
      set(CPACK_WIX_UPGRADE_GUID "2359EF69-C03F-401C-9BC3-C19B10297E3B")
      set(PACKAGE_NAME "svMultiPhysics")
    elseif(SV_RELEASE_TYPE MATCHES "Beta")
      set(CPACK_WIX_PROGRAM_MENU_FOLDER "SimVascular-Beta")
      set(PACKAGE_NAME "svMultiPhysics-beta")
      set(CPACK_PACKAGE_INSTALL_DIRECTORY "SimVascular/${TIMESTAMP}")
      set(CPACK_WIX_PRODUCT_GUID "9453BB7E-CD7E-46ED-AA9E-5514B56FC901")
      set(CPACK_WIX_UPGRADE_GUID "39C845FF-68E1-4AA7-B329-3407B47B3361")
    endif()
    set(CPACK_WIX_PATCH_FILE "${TEMP_DIR}/patch.xml")
    set(CPACK_WIX_PRODUCT_ICON "${CMAKE_CURRENT_SOURCE_DIR}/windows/SimVascular.ico")
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/windows/mywix.template-notargets.in" "${CMAKE_CURRENT_BINARY_DIR}/mywix.template")
    set(CPACK_WIX_TEMPLATE "${CMAKE_CURRENT_BINARY_DIR}/mywix.template")
  endif()
endif()

#-----------------------------------------------------------------------------
# LINUX
#-----------------------------------------------------------------------------
if(LINUX)
  # Package name
  set(CPACK_PACKAGE_FILE_NAME "svMultiPhysics-linux-x64-${SV_FULL_VERSION}${INSTALL_TYPE_STR}")
  set(CPACK_COMPONENTS_ALL CoreExecutables)

  if(SV_PACKAGE_VERSION AND LSB_DISTRIB STREQUAL "Ubuntu" AND LSB_VERSION MATCHES "^26\\.")
    if(SV_USE_TRILINOS AND SV_PETSC_DIR)
      set(_sv_solver_configuration "trilinos-petsc")
    elseif(SV_USE_TRILINOS)
      set(_sv_solver_configuration "trilinos")
    elseif(SV_PETSC_DIR)
      set(_sv_solver_configuration "petsc")
    else()
      set(_sv_solver_configuration "default")
    endif()
    set(CPACK_PACKAGE_FILE_NAME "svMultiPhysics-Ubuntu-26-${_sv_solver_configuration}-${SV_PACKAGE_VERSION}")
    set(CPACK_DEBIAN_PACKAGE_VERSION "${SV_PACKAGE_VERSION}")
  endif()

    if(SV_INSTALLER_TYPE STREQUAL DEB)
        set(CPACK_GENERATOR "DEB")
        set(CPACK_DEBIAN_PACKAGE_DEPENDS "liblapack3, openmpi-bin")
        set(CPACK_PACKAGING_INSTALL_PREFIX "/usr/local/sv/svMultiPhysics/${SV_INSTALL_VERSION_DIR}")
    elseif(SV_INSTALLER_TYPE STREQUAL TGZ)
      set(CPACK_GENERATOR "TGZ")
      set(CPACK_INCLUDE_TOPLEVEL_DIRECTORY ON)
    endif()
endif()

#-----------------------------------------------------------------------------
# APPLE
#-----------------------------------------------------------------------------
if(APPLE)
  if(CMAKE_VERSION VERSION_LESS 3.23)
    message(FATAL_ERROR "macOS packages require CMake 3.23 or newer")
  endif()

  if(SV_USE_TRILINOS AND SV_PETSC_DIR)
    set(_sv_solver_configuration "trilinos-petsc")
  elseif(SV_USE_TRILINOS)
    set(_sv_solver_configuration "trilinos")
  elseif(SV_PETSC_DIR)
    set(_sv_solver_configuration "petsc")
  else()
    set(_sv_solver_configuration "default")
  endif()

  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    set(_sv_macos_architecture "arm")
  else()
    set(_sv_macos_architecture "x64")
  endif()

  if(SV_OSX_MAJOR_VERSION STREQUAL "26")
    set(_sv_macos_release "Tahoe")
  else()
    set(_sv_macos_release "${SV_OSX_MAJOR_VERSION}")
  endif()

  set(CPACK_PACKAGE_DESCRIPTION_SUMMARY
    "svMultiPhysics finite element multiphysics solver (${_sv_solver_configuration})")
  set(CPACK_COMPONENT_COREEXECUTABLES_DISPLAY_NAME
    "svMultiPhysics (${_sv_solver_configuration})")
  set(CPACK_COMPONENT_COREEXECUTABLES_DESCRIPTION "${CPACK_PACKAGE_DESCRIPTION_SUMMARY}")
  set(CPACK_PACKAGE_FILE_NAME
    "svMultiPhysics-MacOS-${_sv_macos_release}-${_sv_macos_architecture}-${_sv_solver_configuration}-${SV_PACKAGE_VERSION}")
  set(CPACK_PRODUCTBUILD_IDENTIFIER
    "org.simvascular.svmultiphysics.${_sv_solver_configuration}")

  # Components. Just install the svMultiPhysics executable.
  set(CPACK_COMPONENTS_ALL CoreExecutables) 

  # Cpack install help
  set(CPACK_GENERATOR "productbuild")
  set(CPACK_POST_BUILD_SCRIPTS
    "${CMAKE_CURRENT_SOURCE_DIR}/OSX/AddArm64PackageArchitecture.cmake")
  #configure_file(${CMAKE_CURRENT_SOURCE_DIR}/OSX/Info.plist.in
  #  ${CMAKE_CURRENT_BINARY_DIR}/OSX/Info.plist @ONLY)

  # Install location
  set(CPACK_PACKAGING_INSTALL_PREFIX "/usr/local/sv/svMultiPhysics/${SV_PACKAGE_VERSION}")
endif()

if(CPACK_PACKAGE_FILENAME_TAG)
	set(CPACK_PACKAGE_FILE_NAME "${CPACK_PACKAGE_FILE_NAME}-${CPACK_PACKAGE_FILENAME_TAG}")
endif()
if(NOT SV_RELEASE_PACKAGE)
  set(CPACK_PACKAGE_FILE_NAME "${CPACK_PACKAGE_FILE_NAME}-local")
  if(LINUX AND SV_INSTALLER_TYPE STREQUAL DEB)
    set(CPACK_DEBIAN_PACKAGE_VERSION "${SV_PACKAGE_VERSION}~local")
  endif()
endif()

message(STATUS "Packname name: ${CPACK_PACKAGE_FILE_NAME}")
include(CPack)
