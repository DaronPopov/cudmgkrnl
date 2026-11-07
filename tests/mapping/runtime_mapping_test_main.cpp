#include "cudmgkrnl/runtime.hpp"
#include <cuda_runtime_api.h>
#include <cstdio>
#include <exception>
#include <string_view>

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
  std::string_view phase = "device discovery";
  try {
    phase = "ordinary mapped operations";
    std::fprintf(stderr, "[gpu-test] START %.*s\n", static_cast<int>(phase.size()), phase.data());
    std::fflush(stderr);
    cudmgkrnl::tests::test_runtime_mapped_operations();
    std::fprintf(stderr, "[gpu-test] PASS %.*s\n", static_cast<int>(phase.size()), phase.data());
    phase = "multi-CTA resident mapping";
    std::fprintf(stderr, "[gpu-test] START %.*s\n", static_cast<int>(phase.size()), phase.data());
    std::fflush(stderr);
    cudmgkrnl::tests::test_multi_cta_resident_mapping();
    std::fprintf(stderr, "[gpu-test] PASS %.*s\n", static_cast<int>(phase.size()), phase.data());
    std::puts("PASS: Runtime-integrated mapped operations, cooperative multi-CTA dispatch, and recovery");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL in phase '%.*s': %s\n", static_cast<int>(phase.size()), phase.data(), e.what());
    return 1;
  }
}
