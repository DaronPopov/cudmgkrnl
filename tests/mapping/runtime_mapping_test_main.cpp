#include "cudmgkrnl/runtime.hpp"
#include <cuda_runtime_api.h>
#include <cstdio>
#include <exception>

namespace cudmgkrnl::tests { void test_runtime_mapped_operations(); }
namespace cudmgkrnl::tests { void test_multi_cta_resident_mapping(); }

int main() {
  int count = 0;
  const auto error = cudaGetDeviceCount(&count);
  if (error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver ||
      (error == cudaSuccess && count == 0)) return 77;
  if (error != cudaSuccess) {
    std::fprintf(stderr, "CUDA discovery failed: %s\n", cudaGetErrorString(error));
    return 1;
  }
  try {
    cudmgkrnl::tests::test_runtime_mapped_operations();
    cudmgkrnl::tests::test_multi_cta_resident_mapping();
    std::puts("PASS: Runtime-integrated mapped operations, cooperative multi-CTA dispatch, and recovery");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
