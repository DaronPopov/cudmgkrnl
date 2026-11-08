cmake_minimum_required(VERSION 3.25)

project(cudmgkrnl_kernel_api_example LANGUAGES CXX CUDA)

if(NOT TARGET cudmgkrnl::runtime)
  find_package(cudmgkrnl CONFIG REQUIRED)
endif()

set(CUDMGKRNL_CUDA_ARCHITECTURES "86" CACHE STRING
    "CUDA architectures used by both this client and cudmgkrnl")
if(NOT CUDMGKRNL_CUDA_ARCHITECTURES)
  message(FATAL_ERROR "Set CUDMGKRNL_CUDA_ARCHITECTURES explicitly")
endif()

add_executable(cudmgkrnl_kernel_api_external main.cu)
target_link_libraries(cudmgkrnl_kernel_api_external PRIVATE cudmgkrnl::runtime)
target_compile_features(cudmgkrnl_kernel_api_external PRIVATE cxx_std_20 cuda_std_20)
set_target_properties(cudmgkrnl_kernel_api_external PROPERTIES
  CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
  CUDA_SEPARABLE_COMPILATION ON
  CUDA_RESOLVE_DEVICE_SYMBOLS ON)
