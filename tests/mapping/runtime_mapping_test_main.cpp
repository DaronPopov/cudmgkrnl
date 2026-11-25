#include "cudmgkrnl/runtime.hpp"
#include <cstdio>
#include <cstring>
#include <cuda_runtime_api.h>
#include <exception>
#include <stdexcept>
#include <string_view>

namespace cudmgkrnl::tests {
void test_runtime_mapped_operations();
}
namespace cudmgkrnl::tests {
void test_multi_cta_resident_mapping();
}
namespace cudmgkrnl::tests {
void test_idle_active_transitions();
}
namespace cudmgkrnl::tests {
void test_candidate_cta_configurations();
}
namespace cudmgkrnl::tests {
void test_command_generation_stress();
}
namespace cudmgkrnl::tests {
void test_repeated_mapped_epochs();
}

int main(int argc, char **argv) {
  int count = 0;
  const auto error = cudaGetDeviceCount(&count);
  if (error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver ||
      (error == cudaSuccess && count == 0))
    return 77;
  if (error != cudaSuccess) {
    std::fprintf(stderr, "CUDA discovery failed: %s\n", cudaGetErrorString(error));
    return 1;
  }
  std::string_view phase = "device discovery";
  try {
    if (argc > 1) {
      if (argc != 2 || std::strcmp(argv[1], "--stress") != 0)
        throw std::invalid_argument("usage: cudmgkrnl_runtime_mapping_gpu_tests [--stress]");
      phase = "command-generation ring reuse stress";
      std::fprintf(stderr, "[gpu-test] START %.*s\n", static_cast<int>(phase.size()), phase.data());
      cudmgkrnl::tests::test_command_generation_stress();
      std::fprintf(stderr, "[gpu-test] PASS %.*s\n", static_cast<int>(phase.size()), phase.data());
      phase = "repeated mapped epoch stress";
      std::fprintf(stderr, "[gpu-test] START %.*s\n", static_cast<int>(phase.size()), phase.data());
      cudmgkrnl::tests::test_repeated_mapped_epochs();
      std::fprintf(stderr, "[gpu-test] PASS %.*s\n", static_cast<int>(phase.size()), phase.data());
      return 0;
    }
    phase = "ordinary mapped operations";
    std::fprintf(stderr, "[gpu-test] START %.*s\n", static_cast<int>(phase.size()), phase.data());
    std::fflush(stderr);
    cudmgkrnl::tests::test_runtime_mapped_operations();
    std::fprintf(stderr, "[gpu-test] PASS %.*s\n", static_cast<int>(phase.size()), phase.data());
    phase = "idle-active transition stress";
    std::fprintf(stderr, "[gpu-test] START %.*s\n", static_cast<int>(phase.size()), phase.data());
    std::fflush(stderr);
    cudmgkrnl::tests::test_idle_active_transitions();
    std::fprintf(stderr, "[gpu-test] PASS %.*s\n", static_cast<int>(phase.size()), phase.data());
    phase = "multi-CTA resident mapping";
    std::fprintf(stderr, "[gpu-test] START %.*s\n", static_cast<int>(phase.size()), phase.data());
    std::fflush(stderr);
    cudmgkrnl::tests::test_multi_cta_resident_mapping();
    std::fprintf(stderr, "[gpu-test] PASS %.*s\n", static_cast<int>(phase.size()), phase.data());
    phase = "candidate cooperative CTA configurations";
    std::fprintf(stderr, "[gpu-test] START %.*s\n", static_cast<int>(phase.size()), phase.data());
    std::fflush(stderr);
    cudmgkrnl::tests::test_candidate_cta_configurations();
    std::fprintf(stderr, "[gpu-test] PASS %.*s\n", static_cast<int>(phase.size()), phase.data());
    std::puts(
        "PASS: Runtime-integrated mapped operations, cooperative multi-CTA dispatch, and recovery");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL in phase '%.*s': %s\n", static_cast<int>(phase.size()), phase.data(),
                 e.what());
    return 1;
  }
}
