cmake_minimum_required(VERSION 3.25)

project(cumgkrl LANGUAGES CXX CUDA)

include(CTest)
find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CUMGKRL_CUDA_ARCHITECTURES "86" CACHE STRING
    "CUDA architectures to compile (set to the GPUs used for deployment)")
if(NOT CUMGKRL_CUDA_ARCHITECTURES)
  message(FATAL_ERROR "Set CUMGKRL_CUDA_ARCHITECTURES to an explicit CUDA architecture")
endif()

add_library(cumgkrl_cuda_smoke STATIC src/cuda/smoke.cu)
target_include_directories(cumgkrl_cuda_smoke PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
set_target_properties(cumgkrl_cuda_smoke PROPERTIES
  CUDA_ARCHITECTURES "${CUMGKRL_CUDA_ARCHITECTURES}"
  POSITION_INDEPENDENT_CODE ON)

add_executable(cumgkrl_smoke src/main.cpp)
target_link_libraries(cumgkrl_smoke PRIVATE cumgkrl_cuda_smoke CUDA::cudart)
target_compile_features(cumgkrl_smoke PRIVATE cxx_std_20)

add_library(cumgkrl_runtime STATIC src/runtime.cpp src/runtime_probe.cu
  src/persistent_dispatcher.cu src/memory/device_allocation.cpp)
target_include_directories(cumgkrl_runtime PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(cumgkrl_runtime PUBLIC CUDA::cudart)
set_target_properties(cumgkrl_runtime PROPERTIES
  CUDA_ARCHITECTURES "${CUMGKRL_CUDA_ARCHITECTURES}"
  POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
  add_library(cumgkrl_runtime_test STATIC src/runtime.cpp src/runtime_probe.cu
    src/persistent_dispatcher.cu src/memory/device_allocation.cpp src/runtime_test_hooks.cpp)
  target_include_directories(cumgkrl_runtime_test PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(cumgkrl_runtime_test PUBLIC CUDA::cudart)
  target_compile_definitions(cumgkrl_runtime_test PRIVATE MEGAKERNEL_TESTING=1)
  set_target_properties(cumgkrl_runtime_test PROPERTIES
    CUDA_ARCHITECTURES "${CUMGKRL_CUDA_ARCHITECTURES}"
    POSITION_INDEPENDENT_CODE ON)

  add_executable(cumgkrl_runtime_host_tests tests/runtime_host_tests.cpp)
  target_link_libraries(cumgkrl_runtime_host_tests PRIVATE cumgkrl_runtime)
  target_compile_features(cumgkrl_runtime_host_tests PRIVATE cxx_std_20)

  add_executable(cumgkrl_runtime_gpu_tests tests/runtime_gpu_tests.cpp)
  target_include_directories(cumgkrl_runtime_gpu_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(cumgkrl_runtime_gpu_tests PRIVATE MEGAKERNEL_TESTING=1)
  target_link_libraries(cumgkrl_runtime_gpu_tests PRIVATE cumgkrl_runtime_test)
  target_compile_features(cumgkrl_runtime_gpu_tests PRIVATE cxx_std_20)

  add_subdirectory(tests)
endif()
