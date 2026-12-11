cmake_minimum_required(VERSION 3.28)
project(HeliosK VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Spatial dimension injected as a compile definition (AMREX_SPACEDIM style):
# a dim-2 binary has no z direction at all - no z flux pass, no z halo
# exchange, and no replicated z ghost memory.
set(HELIOSK_DIM 3 CACHE STRING "Spatial dimension of the solver (2 or 3)")
if(NOT HELIOSK_DIM STREQUAL "2" AND NOT HELIOSK_DIM STREQUAL "3")
  message(FATAL_ERROR "HELIOSK_DIM must be 2 or 3, got '${HELIOSK_DIM}'")
endif()

# Physical conservation model. The default Euler build contains no viscous
# code paths; navier_stokes instantiates the independent NSModel and enables
# runtime viscosity parsing from YAML.
set(HELIOSK_MODEL "euler" CACHE STRING "Physical model (euler, navier_stokes, two_phase, sharp_interface)")
if(NOT HELIOSK_MODEL MATCHES "^(euler|navier_stokes|two_phase|sharp_interface)$")
  message(FATAL_ERROR "Unknown HELIOSK_MODEL '${HELIOSK_MODEL}'")
endif()
if(HELIOSK_MODEL STREQUAL "sharp_interface" AND NOT HELIOSK_DIM STREQUAL "2")
  message(FATAL_ERROR "sharp_interface currently requires HELIOSK_DIM=2")
endif()

list(PREPEND CMAKE_PREFIX_PATH
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/install/kokkos"
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/install/cabana"
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/install/arborx"
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/install/silo"
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/install/yaml-cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/install/indicators"
)
if(DEFINED ENV{CONDA_PREFIX})
  list(PREPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
endif()

find_package(Kokkos REQUIRED CONFIG)
find_package(Cabana REQUIRED CONFIG)
find_package(ArborX REQUIRED CONFIG)
find_package(Silo REQUIRED CONFIG)
find_package(yaml-cpp REQUIRED CONFIG)
find_package(indicators REQUIRED CONFIG)
find_package(MPI REQUIRED COMPONENTS CXX)

# Project headers are included relative to src/, e.g. "model/euler_model.hpp",
# so that internal includes do not depend on file depth.
add_library(heliosk_core STATIC
  src/ibm/stl_surface.cpp
  src/io/input.cpp
  src/laser/input.cpp
  src/laser/beam.cpp
  src/laser/energy_deposition.cpp
  src/run/solver.cpp
)
target_include_directories(heliosk_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(heliosk_core SYSTEM PUBLIC "${SILO_INCLUDE_DIR}")
# Resolve vendored Cabana headers directly from the in-tree source tree ahead
# of extern_libs/install/cabana/include so header edits rebuild automatically;
# generated Cabana_*_Config.hpp headers still resolve from Cabana::Core.
target_include_directories(heliosk_core SYSTEM BEFORE PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/src/Cabana/grid/src"
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/src/Cabana/core/src"
)
target_link_libraries(
  heliosk_core
  PUBLIC Cabana::Core ArborX::ArborX Kokkos::kokkos MPI::MPI_CXX silo yaml-cpp::yaml-cpp indicators::indicators
)
target_compile_features(heliosk_core PUBLIC cxx_std_20)
target_compile_definitions(heliosk_core PUBLIC HELIOSK_DIM=${HELIOSK_DIM})
if(HELIOSK_MODEL STREQUAL "navier_stokes")
  target_compile_definitions(heliosk_core PUBLIC HELIOSK_MODEL_NAVIER_STOKES=1)
elseif(HELIOSK_MODEL STREQUAL "two_phase")
  target_compile_definitions(heliosk_core PUBLIC HELIOSK_MODEL_TWO_PHASE=1)
elseif(HELIOSK_MODEL STREQUAL "sharp_interface")
  target_compile_definitions(heliosk_core PUBLIC HELIOSK_MODEL_SHARP_INTERFACE=1
    CABANA_GRID_ADAPTIVE_MAX_COMPONENTS=16)
endif()

add_executable(heliosk src/main.cpp)
target_link_libraries(heliosk PRIVATE heliosk_core)

add_executable(analyze_oscillating_drop EXCLUDE_FROM_ALL tools/analyze_oscillating_drop.cpp)
target_include_directories(analyze_oscillating_drop SYSTEM PRIVATE "${SILO_INCLUDE_DIR}")
target_link_libraries(analyze_oscillating_drop PRIVATE silo)

enable_testing()
find_package(Catch2 3 REQUIRED)
file(GLOB_RECURSE heliosk_test_sources CONFIGURE_DEPENDS "test/*.cpp")
if(HELIOSK_MODEL STREQUAL "two_phase")
  # Single-material integration tests construct states/cases with that
  # model's component layout. Select the matching coupled-material suite.
  set(heliosk_test_sources test/test_runtime.cpp
    test/model/test_two_phase_model.cpp test/multiphase/test_level_set.cpp
    test/multiphase/test_interface_amr.cpp
    test/physics/test_ionization.cpp test/laser/test_metal_optics.cpp)
elseif(HELIOSK_MODEL STREQUAL "sharp_interface")
  set(heliosk_test_sources test/test_runtime.cpp test/multiphase/test_sharp_interface.cpp
    test/io/test_silo_time.cpp)
endif()
add_executable(heliosk_tests ${heliosk_test_sources})
target_link_libraries(heliosk_tests PRIVATE heliosk_core Catch2::Catch2WithMain)
include(Catch)
catch_discover_tests(heliosk_tests)

# A small target for optical/material/MPI regression tests without building
# unrelated IBM validation translation units.
file(GLOB heliosk_laser_test_sources CONFIGURE_DEPENDS "test/laser/*.cpp")
if(NOT HELIOSK_MODEL STREQUAL "two_phase" AND NOT HELIOSK_MODEL STREQUAL "sharp_interface")
  add_executable(heliosk_laser_tests test/test_runtime.cpp ${heliosk_laser_test_sources}
    test/physics/test_ionization.cpp)
  target_link_libraries(heliosk_laser_tests PRIVATE heliosk_core Catch2::Catch2WithMain)
endif()

if(NOT HELIOSK_MODEL STREQUAL "sharp_interface")
  add_executable(heliosk_multiphase_tests test/test_runtime.cpp
    test/model/test_two_phase_model.cpp test/multiphase/test_level_set.cpp
    test/multiphase/test_interface_amr.cpp
    test/physics/test_ionization.cpp test/laser/test_metal_optics.cpp)
  target_link_libraries(heliosk_multiphase_tests PRIVATE heliosk_core Catch2::Catch2WithMain)
endif()

# MPI smoke test of the bare heliosk binary.
find_program(MPIEXEC_EXECUTABLE mpiexec)
if(MPIEXEC_EXECUTABLE)
  add_test(NAME mpi_smoke COMMAND ${MPIEXEC_EXECUTABLE} -np 2 $<TARGET_FILE:heliosk>)
  set(heliosk_mpi_test_filter "[field],[equation],[run],[io],[case],[amr],[ibm]")
  if(HELIOSK_MODEL STREQUAL "two_phase")
    set(heliosk_mpi_test_filter "[multiphase]")
  elseif(HELIOSK_MODEL STREQUAL "sharp_interface")
    set(heliosk_mpi_test_filter "[sharp_interface]")
  endif()
  add_test(
    NAME mpi_solver
    COMMAND ${MPIEXEC_EXECUTABLE} -np 2 $<TARGET_FILE:heliosk_tests> "${heliosk_mpi_test_filter}" --order decl
  )
  set_tests_properties(mpi_smoke mpi_solver PROPERTIES ENVIRONMENT "OMP_PROC_BIND=false")
  if(TARGET heliosk_laser_tests)
    add_test(NAME laser_mpi COMMAND ${MPIEXEC_EXECUTABLE} -np 2 $<TARGET_FILE:heliosk_laser_tests> "[laser]" --order decl)
    set_tests_properties(laser_mpi PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endif()
  if(TARGET heliosk_multiphase_tests)
    add_test(NAME multiphase_mpi COMMAND ${MPIEXEC_EXECUTABLE} -np 2 $<TARGET_FILE:heliosk_multiphase_tests> "[multiphase]" --order decl)
    set_tests_properties(multiphase_mpi PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endif()
endif()
