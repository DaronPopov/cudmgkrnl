cmake_minimum_required(VERSION 3.25)

project(cudmgkrnl VERSION 0.1.0 LANGUAGES CXX CUDA)

include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(CUDAToolkit REQUIRED)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_custom_target(format
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/format.py"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Formatting C++ and CUDA sources")
  add_custom_target(format-check
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/format.py" --check
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Checking C++ and CUDA formatting")
endif()


set(CUDMGKRNL_TEST_TIMEOUT_SCALE "1" CACHE STRING
    "Positive integer multiplier for registered CTest deadlines on slower hardware")
if(NOT CUDMGKRNL_TEST_TIMEOUT_SCALE MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "CUDMGKRNL_TEST_TIMEOUT_SCALE must be a positive integer")
endif()
math(EXPR CUDMGKRNL_GPU_TIMEOUT_SHORT "60 * ${CUDMGKRNL_TEST_TIMEOUT_SCALE}")
math(EXPR CUDMGKRNL_GPU_TIMEOUT_MAPPING "90 * ${CUDMGKRNL_TEST_TIMEOUT_SCALE}")
math(EXPR CUDMGKRNL_GPU_TIMEOUT_RUNTIME "180 * ${CUDMGKRNL_TEST_TIMEOUT_SCALE}")
option(CUDMGKRNL_ENABLE_EXTENDED_STRESS "Register the long PASS 07 CUDA stress test" OFF)
option(CUDMGKRNL_BUILD_DIAGNOSTICS "Build isolated PASS 09 diagnostic probes and tests" OFF)
option(CUDMGKRNL_BUILD_TSAN_REPRODUCER "Build the host is_running/shutdown race reproducer" OFF)
set(CUDMGKRNL_SOAK_DURATION_SEC "0" CACHE STRING
    "Register a PASS 07 CUDA soak test for this many seconds (0 disables it)")
if(NOT CUDMGKRNL_SOAK_DURATION_SEC MATCHES "^[0-9]+$")
  message(FATAL_ERROR "CUDMGKRNL_SOAK_DURATION_SEC must be a non-negative integer")
endif()
if(CUDMGKRNL_SOAK_DURATION_SEC GREATER 86400)
  message(FATAL_ERROR "CUDMGKRNL_SOAK_DURATION_SEC must not exceed 86400")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CUDMGKRNL_CUDA_ARCHITECTURES "86" CACHE STRING
    "CUDA architectures to compile (set to the GPUs used for deployment)")
if(NOT CUDMGKRNL_CUDA_ARCHITECTURES)
  message(FATAL_ERROR "Set CUDMGKRNL_CUDA_ARCHITECTURES to an explicit CUDA architecture")
endif()

add_library(cudmgkrnl_cuda_smoke STATIC examples/smoke/smoke.cu)
target_include_directories(cudmgkrnl_cuda_smoke PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/examples/smoke)
set_target_properties(cudmgkrnl_cuda_smoke PROPERTIES
  CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
  POSITION_INDEPENDENT_CODE ON)

add_executable(cudmgkrnl_smoke examples/smoke/main.cpp)
target_link_libraries(cudmgkrnl_smoke PRIVATE cudmgkrnl_cuda_smoke CUDA::cudart)
target_compile_features(cudmgkrnl_smoke PRIVATE cxx_std_20)

set(CUDMGKRNL_RUNTIME_SOURCES src/runtime/runtime.cpp src/execution/submission_records.cpp src/execution/command_access.cpp
  src/execution/epoch_history.cpp src/cuda/kernels.cu
  src/cuda/persistent_dispatcher.cu src/memory/device_allocation.cpp)
add_library(cudmgkrnl_runtime STATIC ${CUDMGKRNL_RUNTIME_SOURCES})
add_library(cudmgkrnl::runtime ALIAS cudmgkrnl_runtime)
set_target_properties(cudmgkrnl_runtime PROPERTIES EXPORT_NAME runtime)
target_include_directories(cudmgkrnl_runtime PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(cudmgkrnl_runtime PUBLIC cxx_std_20 cuda_std_20)
target_link_libraries(cudmgkrnl_runtime PUBLIC CUDA::cudart)
set_target_properties(cudmgkrnl_runtime PROPERTIES
  CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
  CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS OFF
  POSITION_INDEPENDENT_CODE ON)

if(CUDMGKRNL_BUILD_DIAGNOSTICS)
  add_executable(cudmgkrnl_kernel_api_host_sleep_probe
    benchmarks/kernel_api/diagnostics/host_sleep_probe.cpp)
  target_compile_features(cudmgkrnl_kernel_api_host_sleep_probe PRIVATE cxx_std_20)
  add_library(cudmgkrnl_runtime_diagnostic STATIC ${CUDMGKRNL_RUNTIME_SOURCES})
  target_include_directories(cudmgkrnl_runtime_diagnostic PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/kernel_api/diagnostics)
  target_compile_features(cudmgkrnl_runtime_diagnostic PUBLIC cxx_std_20 cuda_std_20)
  target_compile_definitions(cudmgkrnl_runtime_diagnostic PUBLIC CUDMGKRNL_DIAGNOSTICS=1)
  target_link_libraries(cudmgkrnl_runtime_diagnostic PUBLIC CUDA::cudart)
  set_target_properties(cudmgkrnl_runtime_diagnostic PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS OFF
    POSITION_INDEPENDENT_CODE ON)
  add_executable(cudmgkrnl_kernel_api_attribution_benchmark
    benchmarks/kernel_api/diagnostics/attribution_benchmark.cu)
  target_include_directories(cudmgkrnl_kernel_api_attribution_benchmark PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(cudmgkrnl_kernel_api_attribution_benchmark PRIVATE
    cudmgkrnl_runtime_diagnostic CUDA::cudart)
  target_compile_features(cudmgkrnl_kernel_api_attribution_benchmark PRIVATE cxx_std_20 cuda_std_20)
  target_compile_definitions(cudmgkrnl_kernel_api_attribution_benchmark PRIVATE
    CUDMGKRNL_DIAGNOSTIC_CMAKE_VERSION="${CMAKE_VERSION}"
    CUDMGKRNL_DIAGNOSTIC_BUILD_TYPE="$<CONFIG>")
  set_target_properties(cudmgkrnl_kernel_api_attribution_benchmark PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  add_executable(cudmgkrnl_kernel_api_concurrency_benchmark
    benchmarks/kernel_api/diagnostics/concurrency_benchmark.cu)
  target_include_directories(cudmgkrnl_kernel_api_concurrency_benchmark PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(cudmgkrnl_kernel_api_concurrency_benchmark PRIVATE
    cudmgkrnl_runtime_diagnostic CUDA::cudart)
  target_compile_features(cudmgkrnl_kernel_api_concurrency_benchmark PRIVATE cxx_std_20 cuda_std_20)
  target_compile_definitions(cudmgkrnl_kernel_api_concurrency_benchmark PRIVATE
    CUDMGKRNL_DIAGNOSTIC_CMAKE_VERSION="${CMAKE_VERSION}"
    CUDMGKRNL_DIAGNOSTIC_BUILD_TYPE="$<CONFIG>")
  set_target_properties(cudmgkrnl_kernel_api_concurrency_benchmark PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  foreach(lock_variant IN ITEMS production diagnostic)
    add_executable(cudmgkrnl_lock_overhead_${lock_variant}
      benchmarks/kernel_api/diagnostics/lock_overhead.cu)
    if(lock_variant STREQUAL "diagnostic")
      target_link_libraries(cudmgkrnl_lock_overhead_${lock_variant} PRIVATE cudmgkrnl_runtime_diagnostic CUDA::cudart)
    else()
      target_link_libraries(cudmgkrnl_lock_overhead_${lock_variant} PRIVATE cudmgkrnl_runtime CUDA::cudart)
    endif()
    target_compile_features(cudmgkrnl_lock_overhead_${lock_variant} PRIVATE cxx_std_20 cuda_std_20)
    target_compile_definitions(cudmgkrnl_lock_overhead_${lock_variant} PRIVATE
      CUDMGKRNL_LOCK_VARIANT="${lock_variant}")
    set_target_properties(cudmgkrnl_lock_overhead_${lock_variant} PROPERTIES
      CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
      CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  endforeach()
  add_executable(cudmgkrnl_kernel_api_sync_probe
    benchmarks/kernel_api/diagnostics/sync_probe.cu)
  target_link_libraries(cudmgkrnl_kernel_api_sync_probe PRIVATE CUDA::cudart)
  target_compile_features(cudmgkrnl_kernel_api_sync_probe PRIVATE cxx_std_20 cuda_std_20)
  target_compile_definitions(cudmgkrnl_kernel_api_sync_probe PRIVATE
    CUDMGKRNL_DIAGNOSTIC_CMAKE_VERSION="${CMAKE_VERSION}")
  set_target_properties(cudmgkrnl_kernel_api_sync_probe PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endif()

install(TARGETS cudmgkrnl_runtime EXPORT cudmgkrnlTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/cudmgkrnl DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT cudmgkrnlTargets FILE cudmgkrnlTargets.cmake
  NAMESPACE cudmgkrnl:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cudmgkrnl)
configure_package_config_file(cmake/cudmgkrnlConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/cudmgkrnlConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cudmgkrnl)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/cudmgkrnlConfigVersion.cmake
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cudmgkrnlConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/cudmgkrnlConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cudmgkrnl)

add_executable(cudmgkrnl_concurrent_benchmark benchmarks/kernel_api/concurrent_benchmark.cu)
target_link_libraries(cudmgkrnl_concurrent_benchmark PRIVATE cudmgkrnl_runtime CUDA::cudart)
target_compile_features(cudmgkrnl_concurrent_benchmark PRIVATE cxx_std_20 cuda_std_20)
set_target_properties(cudmgkrnl_concurrent_benchmark PROPERTIES
  CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
  CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)

add_executable(cudmgkrnl_kernel_api_benchmark benchmarks/kernel_api/benchmark.cu)
target_link_libraries(cudmgkrnl_kernel_api_benchmark PRIVATE cudmgkrnl_runtime CUDA::cudart)
target_compile_features(cudmgkrnl_kernel_api_benchmark PRIVATE cxx_std_20 cuda_std_20)
target_compile_definitions(cudmgkrnl_kernel_api_benchmark PRIVATE
  CUDMGKRNL_BENCHMARK_BUILD_TYPE="$<CONFIG>")
set_target_properties(cudmgkrnl_kernel_api_benchmark PROPERTIES
  CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
  CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)

if(BUILD_TESTING)
  add_executable(cudmgkrnl_command_access_host_tests
    tests/host/command_access_tests.cpp src/execution/command_access.cpp)
  target_include_directories(cudmgkrnl_command_access_host_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_features(cudmgkrnl_command_access_host_tests PRIVATE cxx_std_20)
  add_test(NAME cudmgkrnl_command_access_host COMMAND cudmgkrnl_command_access_host_tests)
  add_executable(cudmgkrnl_command_window_gpu_tests tests/cuda/command_window_tests.cu)
  target_include_directories(cudmgkrnl_command_window_gpu_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(cudmgkrnl_command_window_gpu_tests PRIVATE CUDA::cudart)
  target_compile_features(cudmgkrnl_command_window_gpu_tests PRIVATE cxx_std_20 cuda_std_20)
  set_target_properties(cudmgkrnl_command_window_gpu_tests PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}")
  add_test(NAME cudmgkrnl_command_window_gpu COMMAND cudmgkrnl_command_window_gpu_tests)
  set_tests_properties(cudmgkrnl_command_window_gpu PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 60)

  add_executable(cudmgkrnl_submission_records_host_tests
    tests/host/submission_records_tests.cpp src/execution/submission_records.cpp)
  target_include_directories(cudmgkrnl_submission_records_host_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_features(cudmgkrnl_submission_records_host_tests PRIVATE cxx_std_20)
  target_link_libraries(cudmgkrnl_submission_records_host_tests PRIVATE Threads::Threads)
  add_test(NAME cudmgkrnl_submission_records_host COMMAND cudmgkrnl_submission_records_host_tests)

  add_executable(cudmgkrnl_generation_slots_host_tests
    tests/host/generation_slots_tests.cpp src/execution/generation_slots.cpp)
  target_include_directories(cudmgkrnl_generation_slots_host_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_features(cudmgkrnl_generation_slots_host_tests PRIVATE cxx_std_20)
  add_test(NAME cudmgkrnl_generation_slots_host COMMAND cudmgkrnl_generation_slots_host_tests)

  if(CUDMGKRNL_BUILD_TSAN_REPRODUCER)
    add_executable(cudmgkrnl_is_running_tsan_reproducer
      tests/host/is_running_tsan_reproducer.cpp)
    target_link_libraries(cudmgkrnl_is_running_tsan_reproducer PRIVATE cudmgkrnl_runtime)
    target_compile_features(cudmgkrnl_is_running_tsan_reproducer PRIVATE cxx_std_20)
  endif()

  add_executable(cudmgkrnl_mapping_gpu_tests
    tests/mapping/mapping_gpu_tests.cu src/mapping/experimental_dispatch.cu)
  target_include_directories(cudmgkrnl_mapping_gpu_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/mapping)
  target_link_libraries(cudmgkrnl_mapping_gpu_tests PRIVATE CUDA::cudart)
  target_compile_features(cudmgkrnl_mapping_gpu_tests PRIVATE cxx_std_20)
  set_target_properties(cudmgkrnl_mapping_gpu_tests PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}")
  add_test(NAME cudmgkrnl_mapping_gpu_tests COMMAND cudmgkrnl_mapping_gpu_tests)
  set_tests_properties(cudmgkrnl_mapping_gpu_tests PROPERTIES
    RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_SHORT})

  add_executable(cudmgkrnl_mapping_benchmark tests/mapping/mapping_benchmark.cpp)
  target_link_libraries(cudmgkrnl_mapping_benchmark PRIVATE cudmgkrnl_runtime)
  target_compile_features(cudmgkrnl_mapping_benchmark PRIVATE cxx_std_20)

  add_executable(cudmgkrnl_pass03_benchmark tests/mapping/pass03_benchmark.cpp)
  target_link_libraries(cudmgkrnl_pass03_benchmark PRIVATE cudmgkrnl_runtime)
  target_compile_features(cudmgkrnl_pass03_benchmark PRIVATE cxx_std_20)

  add_library(cudmgkrnl_runtime_test STATIC src/runtime/runtime.cpp src/execution/submission_records.cpp src/execution/command_access.cpp
    src/execution/epoch_history.cpp src/cuda/kernels.cu
    src/cuda/persistent_dispatcher.cu src/memory/device_allocation.cpp
    src/testing/runtime_probe.cu src/testing/runtime_test_hooks.cpp)
  target_include_directories(cudmgkrnl_runtime_test PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(cudmgkrnl_runtime_test PUBLIC CUDA::cudart)
  target_compile_definitions(cudmgkrnl_runtime_test PRIVATE CUDMGKRNL_TESTING=1)
  set_target_properties(cudmgkrnl_runtime_test PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS OFF
    POSITION_INDEPENDENT_CODE ON)

  add_executable(cudmgkrnl_runtime_host_tests tests/host/runtime_contract_tests.cpp)
  target_include_directories(cudmgkrnl_runtime_host_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(cudmgkrnl_runtime_host_tests PRIVATE cudmgkrnl_runtime)
  target_compile_features(cudmgkrnl_runtime_host_tests PRIVATE cxx_std_20)

  add_executable(cudmgkrnl_observation_controller_tests
    tests/host/observation_controller_tests.cpp)
  target_include_directories(cudmgkrnl_observation_controller_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime)
  target_compile_features(cudmgkrnl_observation_controller_tests PRIVATE cxx_std_20)
  target_compile_definitions(cudmgkrnl_observation_controller_tests PRIVATE CUDMGKRNL_DIAGNOSTICS=1)
  add_test(NAME cudmgkrnl_observation_controller
    COMMAND cudmgkrnl_observation_controller_tests)

  add_executable(cudmgkrnl_runtime_gpu_tests
    tests/gpu/runtime_gpu_tests.cpp
    tests/gpu/allocation_tests.cpp
    tests/gpu/submission_tests.cpp
    tests/gpu/epoch_tests.cpp
    tests/gpu/dispatcher_tests.cpp
    tests/faults/recovery_tests.cpp
    tests/faults/interleaving_tests.cpp)
  target_include_directories(cudmgkrnl_runtime_gpu_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/testing
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu)
  target_compile_definitions(cudmgkrnl_runtime_gpu_tests PRIVATE CUDMGKRNL_TESTING=1)
  target_link_libraries(cudmgkrnl_runtime_gpu_tests PRIVATE cudmgkrnl_runtime_test)
  target_compile_features(cudmgkrnl_runtime_gpu_tests PRIVATE cxx_std_20)

  add_executable(cudmgkrnl_runtime_mapping_gpu_tests
    tests/mapping/runtime_mapping_test_main.cpp tests/mapping/runtime_mapping_tests.cpp)
  target_include_directories(cudmgkrnl_runtime_mapping_gpu_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/testing ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu)
  target_compile_definitions(cudmgkrnl_runtime_mapping_gpu_tests PRIVATE CUDMGKRNL_TESTING=1)
  target_link_libraries(cudmgkrnl_runtime_mapping_gpu_tests PRIVATE cudmgkrnl_runtime_test)
  target_compile_features(cudmgkrnl_runtime_mapping_gpu_tests PRIVATE cxx_std_20)
  add_executable(cudmgkrnl_reduction_gpu_tests
    tests/mapping/reduction_test_main.cpp tests/mapping/reduction_tests.cpp)
  target_include_directories(cudmgkrnl_reduction_gpu_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu ${CMAKE_CURRENT_SOURCE_DIR}/src/testing)
  target_compile_definitions(cudmgkrnl_reduction_gpu_tests PRIVATE CUDMGKRNL_TESTING=1)
  target_link_libraries(cudmgkrnl_reduction_gpu_tests PRIVATE cudmgkrnl_runtime_test)
  target_compile_features(cudmgkrnl_reduction_gpu_tests PRIVATE cxx_std_20)
  add_test(NAME cudmgkrnl_reduction_gpu COMMAND cudmgkrnl_reduction_gpu_tests)
  set_tests_properties(cudmgkrnl_reduction_gpu PROPERTIES
    RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})
  add_executable(cudmgkrnl_reduction_benchmark tests/mapping/reduction_benchmark.cpp)
  target_link_libraries(cudmgkrnl_reduction_benchmark PRIVATE cudmgkrnl_runtime CUDA::cudart)
  target_compile_features(cudmgkrnl_reduction_benchmark PRIVATE cxx_std_20)
  add_executable(cudmgkrnl_racecheck_reproducer tests/mapping/racecheck_reproducer.cpp)
  target_include_directories(cudmgkrnl_racecheck_reproducer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/testing)
  target_compile_definitions(cudmgkrnl_racecheck_reproducer PRIVATE CUDMGKRNL_TESTING=1)
  target_link_libraries(cudmgkrnl_racecheck_reproducer PRIVATE cudmgkrnl_runtime_test)
  target_compile_features(cudmgkrnl_racecheck_reproducer PRIVATE cxx_std_20)
  add_test(NAME cudmgkrnl_mapping_focused_correctness
    COMMAND cudmgkrnl_racecheck_reproducer --single 2 257)
  set_tests_properties(cudmgkrnl_mapping_focused_correctness PROPERTIES
    RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})
  add_test(NAME cudmgkrnl_runtime_mapping_gpu COMMAND cudmgkrnl_runtime_mapping_gpu_tests)
  set_tests_properties(cudmgkrnl_runtime_mapping_gpu PROPERTIES
    RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_MAPPING})

  add_executable(cudmgkrnl_independent_admission_gpu_tests tests/cuda/independent_admission_tests.cu)
  target_include_directories(cudmgkrnl_independent_admission_gpu_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(cudmgkrnl_independent_admission_gpu_tests PRIVATE cudmgkrnl_runtime_test CUDA::cudart)
  target_compile_features(cudmgkrnl_independent_admission_gpu_tests PRIVATE cxx_std_20 cuda_std_20)
  target_compile_definitions(cudmgkrnl_independent_admission_gpu_tests PRIVATE CUDMGKRNL_TESTING=1)
  set_target_properties(cudmgkrnl_independent_admission_gpu_tests PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  add_test(NAME cudmgkrnl_independent_admission_gpu COMMAND cudmgkrnl_independent_admission_gpu_tests)
  set_tests_properties(cudmgkrnl_independent_admission_gpu PROPERTIES
    RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 180)

  add_executable(cudmgkrnl_kernel_api_gpu_tests tests/kernel_api/kernel_api_gpu_tests.cu)
  target_link_libraries(cudmgkrnl_kernel_api_gpu_tests PRIVATE cudmgkrnl_runtime CUDA::cudart)
  target_compile_features(cudmgkrnl_kernel_api_gpu_tests PRIVATE cxx_std_20)
  set_target_properties(cudmgkrnl_kernel_api_gpu_tests PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  add_test(NAME cudmgkrnl_kernel_api_gpu COMMAND cudmgkrnl_kernel_api_gpu_tests)
  set_tests_properties(cudmgkrnl_kernel_api_gpu PROPERTIES
    RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})

  add_executable(cudmgkrnl_kernel_api_stress tests/kernel_api/stress/stress_main.cu)
  target_link_libraries(cudmgkrnl_kernel_api_stress PRIVATE cudmgkrnl_runtime CUDA::cudart)
  target_compile_features(cudmgkrnl_kernel_api_stress PRIVATE cxx_std_20 cuda_std_20)
  target_compile_definitions(cudmgkrnl_kernel_api_stress PRIVATE
    CUDMGKRNL_STRESS_BUILD_TYPE="$<CONFIG>")
  set_target_properties(cudmgkrnl_kernel_api_stress PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  add_test(NAME cudmgkrnl_kernel_api_stress_fast
    COMMAND cudmgkrnl_kernel_api_stress --profile fast --seed 20261108)
  set_tests_properties(cudmgkrnl_kernel_api_stress_fast PROPERTIES
    RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
    TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})
  if(CUDMGKRNL_ENABLE_EXTENDED_STRESS)
    add_test(NAME cudmgkrnl_kernel_api_stress_extended
      COMMAND cudmgkrnl_kernel_api_stress --profile extended --seed 20261108)
    set_tests_properties(cudmgkrnl_kernel_api_stress_extended PROPERTIES
      RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
      TIMEOUT 3600)
  endif()
  if(CUDMGKRNL_SOAK_DURATION_SEC GREATER 0)
    add_test(NAME cudmgkrnl_kernel_api_stress_soak
      COMMAND cudmgkrnl_kernel_api_stress --profile soak --duration-sec ${CUDMGKRNL_SOAK_DURATION_SEC}
        --seed 20261108)
    math(EXPR CUDMGKRNL_SOAK_TIMEOUT "${CUDMGKRNL_SOAK_DURATION_SEC} + 180")
    set_tests_properties(cudmgkrnl_kernel_api_stress_soak PROPERTIES
      RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
      TIMEOUT ${CUDMGKRNL_SOAK_TIMEOUT})
  endif()

  add_executable(cudmgkrnl_kernel_api_resident_fault_tests
    tests/kernel_api/kernel_api_resident_fault_tests.cu)
  target_include_directories(cudmgkrnl_kernel_api_resident_fault_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/testing)
  target_compile_definitions(cudmgkrnl_kernel_api_resident_fault_tests PRIVATE
    CUDMGKRNL_TESTING=1)
  target_link_libraries(cudmgkrnl_kernel_api_resident_fault_tests PRIVATE
    cudmgkrnl_runtime_test CUDA::cudart)
  target_compile_features(cudmgkrnl_kernel_api_resident_fault_tests PRIVATE cxx_std_20)
  set_target_properties(cudmgkrnl_kernel_api_resident_fault_tests PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  add_test(NAME cudmgkrnl_kernel_api_resident_fault
    COMMAND cudmgkrnl_kernel_api_resident_fault_tests)
  set_tests_properties(cudmgkrnl_kernel_api_resident_fault PROPERTIES
    RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
    TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})

  # Isolated RDC/device-link experiment. Keep production Runtime targets unchanged.
  add_library(cudmgkrnl_kernel_api_probe_runtime STATIC
    tests/kernel_api/resident_probe/probe_dispatcher.cu)
  target_include_directories(cudmgkrnl_kernel_api_probe_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel_api/resident_probe)
  target_link_libraries(cudmgkrnl_kernel_api_probe_runtime PUBLIC CUDA::cudart)
  set_target_properties(cudmgkrnl_kernel_api_probe_runtime PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS OFF)

  add_library(cudmgkrnl_kernel_api_probe_client STATIC
    tests/kernel_api/resident_probe/probe_client.cu)
  target_include_directories(cudmgkrnl_kernel_api_probe_client PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel_api/resident_probe)
  target_link_libraries(cudmgkrnl_kernel_api_probe_client PUBLIC CUDA::cudart)
  set_target_properties(cudmgkrnl_kernel_api_probe_client PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS OFF)

  add_executable(cudmgkrnl_kernel_api_resident_probe
    tests/kernel_api/resident_probe/probe_main.cpp)
  target_include_directories(cudmgkrnl_kernel_api_resident_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel_api/resident_probe)
  target_link_libraries(cudmgkrnl_kernel_api_resident_probe PRIVATE
    cudmgkrnl_runtime cudmgkrnl_kernel_api_probe_runtime
    cudmgkrnl_kernel_api_probe_client CUDA::cudart)
  target_compile_features(cudmgkrnl_kernel_api_resident_probe PRIVATE cxx_std_20)
  set_target_properties(cudmgkrnl_kernel_api_resident_probe PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  add_test(NAME cudmgkrnl_kernel_api_resident_probe
    COMMAND cudmgkrnl_kernel_api_resident_probe)
  set_tests_properties(cudmgkrnl_kernel_api_resident_probe PROPERTIES
    RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
    TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})

  add_executable(cudmgkrnl_kernel_api_admission_fault_tests
    tests/kernel_api/kernel_api_admission_fault_tests.cu)
  target_include_directories(cudmgkrnl_kernel_api_admission_fault_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/testing)
  target_compile_definitions(cudmgkrnl_kernel_api_admission_fault_tests PRIVATE
    CUDMGKRNL_TESTING=1)
  target_link_libraries(cudmgkrnl_kernel_api_admission_fault_tests PRIVATE
    cudmgkrnl_runtime_test CUDA::cudart)
  target_compile_features(cudmgkrnl_kernel_api_admission_fault_tests PRIVATE cxx_std_20)
  set_target_properties(cudmgkrnl_kernel_api_admission_fault_tests PROPERTIES
    CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}")
  add_test(NAME cudmgkrnl_kernel_api_admission_fault
    COMMAND cudmgkrnl_kernel_api_admission_fault_tests)
  set_tests_properties(cudmgkrnl_kernel_api_admission_fault PROPERTIES
    RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
    TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})
  find_program(CUDMGKRNL_COMPUTE_SANITIZER NAMES compute-sanitizer
    HINTS "${CUDAToolkit_BIN_DIR}")
  if(CUDMGKRNL_COMPUTE_SANITIZER)
    foreach(CUDMGKRNL_SANITIZER IN ITEMS memcheck racecheck synccheck)
      add_test(NAME cudmgkrnl_independent_admission_${CUDMGKRNL_SANITIZER}
        COMMAND "${CUDMGKRNL_COMPUTE_SANITIZER}" --tool ${CUDMGKRNL_SANITIZER}
          --error-exitcode 99 $<TARGET_FILE:cudmgkrnl_independent_admission_gpu_tests>)
      set_tests_properties(cudmgkrnl_independent_admission_${CUDMGKRNL_SANITIZER} PROPERTIES
        RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 180)
    endforeach()
    foreach(CUDMGKRNL_SANITIZER IN ITEMS memcheck racecheck synccheck)
      add_test(NAME cudmgkrnl_command_window_${CUDMGKRNL_SANITIZER}
        COMMAND "${CUDMGKRNL_COMPUTE_SANITIZER}" --tool ${CUDMGKRNL_SANITIZER}
          --error-exitcode 99 $<TARGET_FILE:cudmgkrnl_command_window_gpu_tests>)
      set_tests_properties(cudmgkrnl_command_window_${CUDMGKRNL_SANITIZER} PROPERTIES
        RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
        TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})
    endforeach()
    foreach(CUDMGKRNL_SANITIZER IN ITEMS memcheck racecheck synccheck)
      add_test(NAME cudmgkrnl_kernel_api_${CUDMGKRNL_SANITIZER}
        COMMAND "${CUDMGKRNL_COMPUTE_SANITIZER}" --tool ${CUDMGKRNL_SANITIZER}
          --error-exitcode 99 $<TARGET_FILE:cudmgkrnl_kernel_api_gpu_tests>)
      set_tests_properties(cudmgkrnl_kernel_api_${CUDMGKRNL_SANITIZER} PROPERTIES
        RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
        TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})
    endforeach()
    foreach(CUDMGKRNL_SANITIZER IN ITEMS memcheck racecheck synccheck)
      add_test(NAME cudmgkrnl_kernel_api_stress_${CUDMGKRNL_SANITIZER}
        COMMAND "${CUDMGKRNL_COMPUTE_SANITIZER}" --tool ${CUDMGKRNL_SANITIZER}
          --error-exitcode 99 $<TARGET_FILE:cudmgkrnl_kernel_api_stress>
          --profile fast --seed 20261108)
      set_tests_properties(cudmgkrnl_kernel_api_stress_${CUDMGKRNL_SANITIZER} PROPERTIES
        RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
        TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})
    endforeach()
    foreach(CUDMGKRNL_SANITIZER IN ITEMS memcheck racecheck synccheck)
      add_test(NAME cudmgkrnl_kernel_api_resident_fault_${CUDMGKRNL_SANITIZER}
        COMMAND "${CUDMGKRNL_COMPUTE_SANITIZER}" --tool ${CUDMGKRNL_SANITIZER}
          --error-exitcode 99 $<TARGET_FILE:cudmgkrnl_kernel_api_resident_fault_tests>)
      set_tests_properties(cudmgkrnl_kernel_api_resident_fault_${CUDMGKRNL_SANITIZER} PROPERTIES
        RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
        TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})
    endforeach()
    foreach(CUDMGKRNL_SANITIZER IN ITEMS memcheck racecheck synccheck)
      add_test(NAME cudmgkrnl_kernel_api_resident_${CUDMGKRNL_SANITIZER}
        COMMAND "${CUDMGKRNL_COMPUTE_SANITIZER}" --tool ${CUDMGKRNL_SANITIZER}
          --error-exitcode 99 $<TARGET_FILE:cudmgkrnl_kernel_api_resident_probe>)
      set_tests_properties(cudmgkrnl_kernel_api_resident_${CUDMGKRNL_SANITIZER} PROPERTIES
        RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
        TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})
    endforeach()
  endif()

  add_executable(cudmgkrnl_e2e
    tests/e2e/main.cpp
    tests/e2e/support/scenario_support.cpp
    tests/e2e/scenarios/registry.cpp
    tests/e2e/scenarios/runtime_scenarios.cpp
    tests/e2e/scenarios/memory_scenarios.cpp
    tests/e2e/scenarios/submission_scenarios.cpp
    tests/e2e/scenarios/epoch_scenarios.cpp
    tests/e2e/scenarios/stress_scenarios.cpp
    tests/e2e/scenarios/reduction_scenarios.cpp
    tests/e2e/scenarios/performance_scenarios.cpp
    tests/e2e/report.cpp)
  target_include_directories(cudmgkrnl_e2e PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/e2e)
  target_link_libraries(cudmgkrnl_e2e PRIVATE cudmgkrnl_runtime CUDA::cudart)
  target_compile_features(cudmgkrnl_e2e PRIVATE cxx_std_20)
  target_compile_definitions(cudmgkrnl_e2e PRIVATE
    CUDMGKRNL_E2E_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
    CUDMGKRNL_E2E_SCHEMA_VERSION=1)

  add_subdirectory(tests)
  add_test(NAME cudmgkrnl_e2e_smoke COMMAND cudmgkrnl_e2e --suite smoke)
  set_tests_properties(cudmgkrnl_e2e_smoke PROPERTIES
    SKIP_RETURN_CODE 77 RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_SHORT})
endif()

add_subdirectory(examples/kernel_api)
if(BUILD_TESTING)
  add_test(NAME cudmgkrnl_kernel_api_external COMMAND cudmgkrnl_kernel_api_external)
  set_tests_properties(cudmgkrnl_kernel_api_external PROPERTIES
    RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
    TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})
  if(CUDMGKRNL_COMPUTE_SANITIZER)
    foreach(CUDMGKRNL_SANITIZER IN ITEMS memcheck racecheck synccheck)
      add_test(NAME cudmgkrnl_kernel_api_external_${CUDMGKRNL_SANITIZER}
        COMMAND "${CUDMGKRNL_COMPUTE_SANITIZER}" --tool ${CUDMGKRNL_SANITIZER}
          --error-exitcode 99 $<TARGET_FILE:cudmgkrnl_kernel_api_external>)
      set_tests_properties(cudmgkrnl_kernel_api_external_${CUDMGKRNL_SANITIZER} PROPERTIES
        RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
        TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})
    endforeach()
  endif()
endif()

if(BUILD_TESTING AND CUDMGKRNL_BUILD_DIAGNOSTICS)
  set(CUDMGKRNL_DIAGNOSTIC_BENCH $<TARGET_FILE:cudmgkrnl_kernel_api_attribution_benchmark>)
  add_test(NAME cudmgkrnl_kernel_api_diagnostic_correctness
    COMMAND ${CUDMGKRNL_DIAGNOSTIC_BENCH} --body minimal --n 1 --depth 1
      --iterations 20 --warmup 3 --repetitions 2 --diagnostics on)
  add_test(NAME cudmgkrnl_kernel_api_diagnostic_multicta
    COMMAND ${CUDMGKRNL_DIAGNOSTIC_BENCH} --body multi8 --n 4096 --ctas 4 --depth 8
      --iterations 32 --warmup 4 --repetitions 2 --diagnostics on)
  add_test(NAME cudmgkrnl_kernel_api_diagnostic_ring_reuse
    COMMAND ${CUDMGKRNL_DIAGNOSTIC_BENCH} --body minimal --n 1 --depth 64
      --iterations 1100 --warmup 0 --repetitions 1 --diagnostics on)
  add_test(NAME cudmgkrnl_kernel_api_diagnostic_predictive_ring_reuse
    COMMAND ${CUDMGKRNL_DIAGNOSTIC_BENCH} --body minimal --n 1 --depth 64
      --iterations 1100 --warmup 0 --repetitions 1 --wait predictive --diagnostics off)
  add_test(NAME cudmgkrnl_kernel_api_diagnostic_disabled
    COMMAND ${CUDMGKRNL_DIAGNOSTIC_BENCH} --body arithmetic --n 127 --depth 8
      --iterations 32 --warmup 4 --repetitions 2 --wait disabled --diagnostics off)
  add_test(NAME cudmgkrnl_kernel_api_sync_probe
    COMMAND cudmgkrnl_kernel_api_sync_probe --barriers 100 --repetitions 5)
  set_tests_properties(
    cudmgkrnl_kernel_api_diagnostic_correctness
    cudmgkrnl_kernel_api_diagnostic_multicta
    cudmgkrnl_kernel_api_diagnostic_ring_reuse
    cudmgkrnl_kernel_api_diagnostic_predictive_ring_reuse
    cudmgkrnl_kernel_api_diagnostic_disabled
    cudmgkrnl_kernel_api_sync_probe PROPERTIES
    RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
    TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})
  if(CUDMGKRNL_COMPUTE_SANITIZER)
    foreach(CUDMGKRNL_SANITIZER IN ITEMS memcheck racecheck synccheck)
      add_test(NAME cudmgkrnl_kernel_api_diagnostic_${CUDMGKRNL_SANITIZER}
        COMMAND "${CUDMGKRNL_COMPUTE_SANITIZER}" --tool ${CUDMGKRNL_SANITIZER}
          --error-exitcode 99 ${CUDMGKRNL_DIAGNOSTIC_BENCH} --body multi8 --n 4096
          --ctas 4 --depth 8 --iterations 20 --warmup 3 --repetitions 1 --wait predictive --diagnostics on)
      set_tests_properties(cudmgkrnl_kernel_api_diagnostic_${CUDMGKRNL_SANITIZER} PROPERTIES
        RESOURCE_LOCK cudmgkrnl_cuda_device RUN_SERIAL TRUE SKIP_RETURN_CODE 77
        TIMEOUT ${CUDMGKRNL_GPU_TIMEOUT_RUNTIME})
    endforeach()
  endif()
endif()
