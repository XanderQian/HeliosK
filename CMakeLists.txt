cmake_minimum_required(VERSION 3.28)
project(HeliosK VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Spatial dimension injected as a compile definition (AMREX_SPACEDIM style):
# a dim-2 binary has no z direction at all - no z flux pass, no z halo
# exchange, and no replicated z ghost memory.
set(HELIOSK_DIM 3 CACHE STRING "Spatial dimension of the solver (2 or 3)")
if(NOT HELIOSK_DIM STREQUAL "2" AND NOT HELIOSK_DIM STREQUAL "3")
  message(FATAL_ERROR "HELIOSK_DIM must be 2 or 3, got '${HELIOSK_DIM}'")
endif()

# Each executable has exactly one field layout and time integration scheme.
set(heliosk_models euler feos navier_stokes two_phase sharp_interface sharp_cut_cell ins_vof)
set(HELIOSK_MODEL "euler" CACHE STRING "Physical model compiled into heliosk")
set_property(CACHE HELIOSK_MODEL PROPERTY STRINGS ${heliosk_models})
if(NOT HELIOSK_MODEL IN_LIST heliosk_models)
  message(FATAL_ERROR "Unknown HELIOSK_MODEL '${HELIOSK_MODEL}'. Choose from ${heliosk_models}")
endif()
if(HELIOSK_MODEL MATCHES "^(feos|sharp_interface)$" AND NOT HELIOSK_DIM STREQUAL "2")
  message(FATAL_ERROR "${HELIOSK_MODEL} requires HELIOSK_DIM=2")
elseif(HELIOSK_MODEL STREQUAL "ins_vof" AND NOT HELIOSK_DIM STREQUAL "3")
  message(FATAL_ERROR "ins_vof requires HELIOSK_DIM=3")
endif()

set(heliosk_gas_schemes Weno7JS CharacteristicWeno5Z AllSpeedHLLC
  HybridCentralWeno KineticEnergyPreserving EntropyStable)
set(HELIOSK_GAS_SCHEME Weno7JS CACHE STRING "Euler/Navier-Stokes inviscid discretization")
set_property(CACHE HELIOSK_GAS_SCHEME PROPERTY STRINGS ${heliosk_gas_schemes})
if(NOT HELIOSK_GAS_SCHEME IN_LIST heliosk_gas_schemes)
  message(FATAL_ERROR "Unknown HELIOSK_GAS_SCHEME '${HELIOSK_GAS_SCHEME}'. Choose from ${heliosk_gas_schemes}")
elseif(NOT HELIOSK_GAS_SCHEME STREQUAL "Weno7JS" AND
       NOT HELIOSK_MODEL MATCHES "^(euler|navier_stokes)$")
  message(FATAL_ERROR "HELIOSK_GAS_SCHEME only applies to euler and navier_stokes")
endif()

set(heliosk_scalar_reconstructions
  Weno1 Linear Upwind3 Upwind5
  Weno3JS Weno3Z Weno3N Weno3FP Weno5JS Weno5Z
  Weno6CU Weno6CUM1 Weno6CUM2 Weno7JS Weno7Z Weno9JS
  Teno5 Teno5A Teno6 Teno6A)
if(HELIOSK_MODEL STREQUAL "two_phase")
  set(HELIOSK_TWO_PHASE_RECONSTRUCTION Weno1 CACHE STRING
    "Cell-to-face reconstruction for the compressible two_phase solver")
  set_property(CACHE HELIOSK_TWO_PHASE_RECONSTRUCTION PROPERTY STRINGS
    ${heliosk_scalar_reconstructions})
  if(NOT HELIOSK_TWO_PHASE_RECONSTRUCTION IN_LIST heliosk_scalar_reconstructions)
    message(FATAL_ERROR
      "Unknown HELIOSK_TWO_PHASE_RECONSTRUCTION '${HELIOSK_TWO_PHASE_RECONSTRUCTION}'. "
      "Choose from ${heliosk_scalar_reconstructions}")
  endif()
elseif(HELIOSK_MODEL MATCHES "^(sharp_interface|sharp_cut_cell)$")
  set(heliosk_sharp_reconstructions MusclMC ${heliosk_scalar_reconstructions}
    CharacteristicWeno5Z HybridCentralWeno)
  set(HELIOSK_SHARP_RECONSTRUCTION MusclMC CACHE STRING
    "Cell-to-face reconstruction for both sharp-interface materials")
  set_property(CACHE HELIOSK_SHARP_RECONSTRUCTION PROPERTY STRINGS
    ${heliosk_sharp_reconstructions})
  if(NOT HELIOSK_SHARP_RECONSTRUCTION IN_LIST heliosk_sharp_reconstructions)
    message(FATAL_ERROR
      "Unknown HELIOSK_SHARP_RECONSTRUCTION '${HELIOSK_SHARP_RECONSTRUCTION}'. "
      "Choose from ${heliosk_sharp_reconstructions}")
  endif()
endif()

list(PREPEND CMAKE_PREFIX_PATH
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/install/kokkos"
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/install/cabana"
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/install/silo"
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/install/yaml-cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/install/indicators"
  "${CMAKE_CURRENT_SOURCE_DIR}/extern_libs/install/catch2"
)
if(DEFINED ENV{CONDA_PREFIX})
  list(PREPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
endif()

find_package(Kokkos REQUIRED CONFIG)
set(CMAKE_CXX_STANDARD 23)
# CUDA 12 remains the toolchain for Volta. Its device compiler accepts
# C++20 at most, even when the underlying host compiler supports C++23.
if(Kokkos_ENABLE_CUDA)
  include(CheckCXXSourceCompiles)
  check_cxx_source_compiles("
    static_assert(__cplusplus > 202002L);
    int main() { return 0; }" HELIOSK_CUDA_CXX23)
  if(NOT HELIOSK_CUDA_CXX23)
    set(CMAKE_CXX_STANDARD 20)
    message(STATUS "CUDA compiler requires C++20 compatibility")
  endif()
endif()
find_package(Cabana REQUIRED CONFIG)
find_package(Silo REQUIRED CONFIG)
find_package(yaml-cpp REQUIRED CONFIG)
find_package(indicators REQUIRED CONFIG)
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(Threads REQUIRED)
option(HELIOSK_ENABLE_HDF5 "Write batched AMR fields with XDMF metadata" OFF)

# Both solvers use the same incident light. Only the compressible solver
# evolves total energy and can use the plasma deposition source.
add_library(heliosk_core STATIC src/laser/laser_input.cpp src/laser/beam.cpp
  src/io/plot_frame.cpp src/io/plot_series.cpp src/io/silo_writer.cpp)
target_link_libraries(heliosk_core PUBLIC Threads::Threads)
if(HELIOSK_ENABLE_HDF5)
  enable_language(C)
  find_package(HDF5 REQUIRED COMPONENTS C)
  target_sources(heliosk_core PRIVATE src/io/hdf5_writer.cpp)
  target_compile_definitions(heliosk_core PUBLIC HELIOSK_ENABLE_HDF5)
  target_link_libraries(heliosk_core PUBLIC HDF5::HDF5)
endif()
if(HELIOSK_MODEL STREQUAL "ins_vof")
  if(Kokkos_ENABLE_HIP OR Kokkos_ENABLE_SYCL)
    message(FATAL_ERROR "ins_vof supports host and CUDA Kokkos builds")
  endif()
  target_sources(heliosk_core PRIVATE src/solver/incompressible_vof.cpp
    src/vof/pressure_projection.cpp src/vof/pressure_multigrid.cpp
    src/linear_solver/multigrid.cpp src/linear_solver/octree_multigrid.cpp)
  if(NOT Kokkos_ENABLE_CUDA)
    target_sources(heliosk_core PRIVATE src/linear_solver/distributed_multigrid.cpp)
  endif()
  add_executable(extract_vof_slice tools/extract_vof_slice.cpp)
  target_include_directories(extract_vof_slice SYSTEM PRIVATE "${SILO_INCLUDE_DIR}")
  target_link_libraries(extract_vof_slice PRIVATE silo)
  target_compile_definitions(heliosk_core PUBLIC HELIOSK_MODEL_INS_VOF=1)
else()
  target_sources(heliosk_core PRIVATE
    src/ibm/stl_surface.cpp
    src/io/simulation_input.cpp
    src/io/compressible_checkpoint.cpp
    src/laser/energy_deposition.cpp
    src/solver/compressible_flow.cpp
  )
endif()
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
  PUBLIC Cabana::Core Kokkos::kokkos MPI::MPI_CXX silo yaml-cpp::yaml-cpp indicators::indicators
)
target_compile_features(heliosk_core PUBLIC cxx_std_${CMAKE_CXX_STANDARD})
if(Kokkos_ENABLE_CUDA AND Kokkos_CXX_COMPILER_ID STREQUAL "NVIDIA")
  # Fixed-size vector algebra accepts constexpr std::array access on the host
  # in addition to Kokkos::Array in device kernels.
  target_compile_options(heliosk_core PUBLIC --expt-relaxed-constexpr)
endif()
target_compile_definitions(heliosk_core PUBLIC HELIOSK_DIM=${HELIOSK_DIM})
if(HELIOSK_GAS_SCHEME STREQUAL "CharacteristicWeno5Z")
  target_compile_definitions(heliosk_core PUBLIC HELIOSK_GAS_RECONSTRUCTION=CharacteristicWeno5Z)
elseif(HELIOSK_GAS_SCHEME STREQUAL "AllSpeedHLLC" OR HELIOSK_GAS_SCHEME STREQUAL "HybridCentralWeno")
  target_compile_definitions(heliosk_core PUBLIC HELIOSK_GAS_FLUX=AllSpeedHLLC)
  if(HELIOSK_GAS_SCHEME STREQUAL "HybridCentralWeno")
    target_compile_definitions(heliosk_core PUBLIC HELIOSK_GAS_RECONSTRUCTION=HybridCentralWeno)
  endif()
elseif(HELIOSK_GAS_SCHEME STREQUAL "KineticEnergyPreserving" OR HELIOSK_GAS_SCHEME STREQUAL "EntropyStable")
  target_compile_definitions(heliosk_core PUBLIC HELIOSK_GAS_RECONSTRUCTION=Weno1
    HELIOSK_GAS_FLUX=${HELIOSK_GAS_SCHEME})
endif()
if(HELIOSK_MODEL STREQUAL "feos")
  target_sources(heliosk_core PRIVATE src/model/eos/feos.cpp
    src/radiation/opacity.cpp src/radiation/advection.cpp src/radiation/transport.cpp
    src/linear_solver/multigrid.cpp)
  target_compile_definitions(heliosk_core PUBLIC HELIOSK_MODEL_FEOS=1)
elseif(HELIOSK_MODEL STREQUAL "navier_stokes")
  target_compile_definitions(heliosk_core PUBLIC HELIOSK_MODEL_NAVIER_STOKES=1)
elseif(HELIOSK_MODEL STREQUAL "two_phase")
  target_compile_definitions(heliosk_core PUBLIC HELIOSK_MODEL_TWO_PHASE=1
    HELIOSK_TWO_PHASE_RECONSTRUCTION=${HELIOSK_TWO_PHASE_RECONSTRUCTION})
elseif(HELIOSK_MODEL MATCHES "^(sharp_interface|sharp_cut_cell)$")
  if(HELIOSK_MODEL STREQUAL "sharp_cut_cell")
    target_sources(heliosk_core PRIVATE src/model/eos/feos.cpp src/multiphase/sharp_cut_cell.cpp)
    target_compile_definitions(heliosk_core PUBLIC HELIOSK_MODEL_SHARP_CUT_CELL=1)
  else()
    target_compile_definitions(heliosk_core PUBLIC HELIOSK_MODEL_SHARP_INTERFACE=1)
  endif()
  target_compile_definitions(heliosk_core PUBLIC
    HELIOSK_SHARP_RECONSTRUCTION=${HELIOSK_SHARP_RECONSTRUCTION}
    CABANA_GRID_ADAPTIVE_MAX_COMPONENTS=16)
endif()

add_executable(heliosk src/main.cpp)
target_link_libraries(heliosk PRIVATE heliosk_core)

add_executable(analyze_oscillating_drop EXCLUDE_FROM_ALL tools/analyze_oscillating_drop.cpp)
target_include_directories(analyze_oscillating_drop SYSTEM PRIVATE "${SILO_INCLUDE_DIR}")
target_link_libraries(analyze_oscillating_drop PRIVATE silo)

enable_testing()
find_package(Catch2 3 REQUIRED)
# Build tests with the same state layout as their solver. The octree tests
# also exercise the VOF restart path and are shared with the Euler suite.
set(heliosk_multiphase_sources
  test/model/test_two_phase_model.cpp test/multiphase/test_conservative_level_set.cpp
  test/multiphase/test_interface_amr.cpp test/multiphase/test_reconstruction.cpp
  test/physics/test_ionization.cpp test/laser/test_metal_optics.cpp
  test/laser/test_laser_source.cpp)
set(heliosk_sharp_sources test/multiphase/test_ghost_fluid.cpp
  test/multiphase/test_sharp_reconstruction.cpp test/io/test_silo_time.cpp)
set(heliosk_cut_sources test/multiphase/test_sharp_cut_cell.cpp
  test/multiphase/test_cut_cell_reconstruction.cpp)
set(heliosk_feos_sources test/model/eos/test_feos.cpp test/radiation/test_transport.cpp
  test/solver/test_tin_ablation.cpp test/linear_solver/test_multigrid.cpp)
file(GLOB heliosk_vof_sources RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
  CONFIGURE_DEPENDS "test/vof/*.cpp" "test/linear_solver/*.cpp")
list(APPEND heliosk_vof_sources test/io/test_vof_checkpoint.cpp
  test/solver/test_incompressible_vof.cpp)

if(HELIOSK_MODEL STREQUAL "ins_vof")
  set(heliosk_test_sources ${heliosk_vof_sources} test/amr/test_octree.cpp
    test/laser/test_laser_source.cpp)
elseif(HELIOSK_MODEL STREQUAL "two_phase")
  set(heliosk_test_sources ${heliosk_multiphase_sources})
elseif(HELIOSK_MODEL STREQUAL "sharp_interface")
  set(heliosk_test_sources ${heliosk_sharp_sources})
elseif(HELIOSK_MODEL STREQUAL "sharp_cut_cell")
  set(heliosk_test_sources ${heliosk_cut_sources} test/ibm/test_marching_tetrahedra.cpp
    test/model/eos/test_stiffened_gas.cpp test/io/test_compressible_checkpoint.cpp)
elseif(HELIOSK_MODEL STREQUAL "feos")
  set(heliosk_test_sources ${heliosk_feos_sources} test/laser/test_helmholtz.cpp)
else()
  file(GLOB_RECURSE heliosk_test_sources RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
    CONFIGURE_DEPENDS "test/*.cpp")
  list(REMOVE_ITEM heliosk_test_sources ${heliosk_vof_sources} ${heliosk_sharp_sources} ${heliosk_cut_sources}
    ${heliosk_feos_sources} test/solver/test_parallel_execution.cpp)
endif()
list(APPEND heliosk_test_sources test/math/test_vector.cpp test/math/test_slope_limiter.cpp
  test/io/test_plot_frame.cpp test/io/test_plot_series.cpp test/io/test_hdf5_writer.cpp)
if(NOT HELIOSK_MODEL MATCHES "^(ins_vof|feos|sharp_cut_cell)$")
  list(APPEND heliosk_test_sources test/model/eos/test_stiffened_gas.cpp
    test/solver/test_ssprk3_graph.cpp
    test/io/test_compressible_checkpoint.cpp
    test/finite_volume/test_axisymmetric.cpp)
endif()
list(REMOVE_DUPLICATES heliosk_test_sources)
add_executable(heliosk_tests test/solver/test_parallel_execution.cpp ${heliosk_test_sources})
target_link_libraries(heliosk_tests PRIVATE heliosk_core Catch2::Catch2WithMain)
include(Catch)
if(HELIOSK_MODEL STREQUAL "sharp_cut_cell")
  target_compile_definitions(heliosk_tests PRIVATE HELIOSK_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  catch_discover_tests(heliosk_tests WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  if(MPIEXEC_EXECUTABLE AND NOT Kokkos_ENABLE_CUDA)
    add_test(NAME sharp_cut_cell_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
      $<TARGET_FILE:heliosk_tests> "[sharp_cut_cell],[checkpoint]" --order decl)
    set_tests_properties(sharp_cut_cell_mpi PROPERTIES PROCESSORS 2
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endif()
  return()
endif()
if(HELIOSK_MODEL STREQUAL "feos")
  target_compile_definitions(heliosk_tests PRIVATE HELIOSK_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  catch_discover_tests(heliosk_tests WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  return()
endif()
if(HELIOSK_MODEL STREQUAL "ins_vof")
  if(Kokkos_ENABLE_CUDA)
    add_test(NAME vof_cuda COMMAND heliosk_tests --order decl)
    add_test(NAME tin_cuda COMMAND heliosk "${CMAKE_CURRENT_SOURCE_DIR}/examples/tin_droplet_3d.yaml")
  elseif(MPIEXEC_EXECUTABLE)
    add_test(NAME vof_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 8
      $<TARGET_FILE:heliosk_tests> --order decl)
    add_test(NAME tin_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 8
      $<TARGET_FILE:heliosk> "${CMAKE_CURRENT_SOURCE_DIR}/examples/tin_droplet_3d.yaml")
    set_tests_properties(vof_mpi tin_mpi PROPERTIES PROCESSORS 8
      ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
  endif()
  return()
endif()
catch_discover_tests(heliosk_tests)

# A small target for optical/material/MPI regression tests without building
# unrelated IBM validation translation units.
file(GLOB heliosk_laser_test_sources CONFIGURE_DEPENDS "test/laser/*.cpp")
if(NOT HELIOSK_MODEL STREQUAL "two_phase" AND NOT HELIOSK_MODEL STREQUAL "sharp_interface")
  add_executable(heliosk_laser_tests test/solver/test_parallel_execution.cpp ${heliosk_laser_test_sources}
    test/physics/test_ionization.cpp)
  target_link_libraries(heliosk_laser_tests PRIVATE heliosk_core Catch2::Catch2WithMain)
endif()

if(NOT HELIOSK_MODEL STREQUAL "sharp_interface")
  add_executable(heliosk_multiphase_tests test/solver/test_parallel_execution.cpp ${heliosk_multiphase_sources})
  target_link_libraries(heliosk_multiphase_tests PRIVATE heliosk_core Catch2::Catch2WithMain)
endif()

# MPI smoke test of the bare heliosk binary.
if(MPIEXEC_EXECUTABLE)
  add_test(NAME mpi_smoke COMMAND ${MPIEXEC_EXECUTABLE} -np 2 $<TARGET_FILE:heliosk>)
  set(heliosk_mpi_test_filter "[field],[equation],[run],[io],[case],[amr],[ibm],[boundary],[time_integrator]")
  if(HELIOSK_MODEL STREQUAL "two_phase")
    set(heliosk_mpi_test_filter "[multiphase]")
  elseif(HELIOSK_MODEL STREQUAL "sharp_interface")
    set(heliosk_mpi_test_filter "[sharp_interface]")
  endif()
  string(APPEND heliosk_mpi_test_filter ",[axisymmetric],[checkpoint]")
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
