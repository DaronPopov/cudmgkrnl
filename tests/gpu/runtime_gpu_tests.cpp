#include "cudmgkrnl/runtime.hpp"
#include "support/gpu_test_support.hpp"
#include "test_cases.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

int main(int argc, char **argv) {
  using cudmgkrnl::test_support::rejects;
  using cudmgkrnl::test_support::require;
  constexpr int kSkipped = 77;
  int device_count = 0;
  const auto discovery = cudaGetDeviceCount(&device_count);
  if (discovery == cudaErrorNoDevice || discovery == cudaErrorInsufficientDriver ||
      (discovery == cudaSuccess && device_count == 0)) {
    std::puts("SKIP: no compatible CUDA device");
    return kSkipped;
  }
  if (discovery != cudaSuccess) {
    std::fprintf(stderr, "CUDA discovery failed: %s\n", cudaGetErrorString(discovery));
    return 1;
  }

  std::string_view phase = "device discovery";
  try {
    if (argc == 3 && std::string(argv[1]) == "--stress-activation-drain") {
      const auto cycles = static_cast<unsigned>(std::stoul(argv[2]));
      if (cycles == 0 || cycles > 200)
        throw std::invalid_argument("stress cycles must be 1..200");
      cudmgkrnl::tests::test_activation_drain_stress(cycles);
      std::printf("PASS: bounded activation/drain stress cycles=%u\n", cycles);
      return 0;
    }
    if (argc != 1)
      throw std::invalid_argument("unknown GPU test arguments");
    const auto run_phase = [&](std::string_view name, auto &&test) {
      phase = name;
      std::fprintf(stderr, "[gpu-test] START %.*s\n", static_cast<int>(name.size()), name.data());
      std::fflush(stderr);
      test();
      std::fprintf(stderr, "[gpu-test] PASS %.*s\n", static_cast<int>(name.size()), name.data());
    };
    run_phase("transfer confirmation recovery",
              cudmgkrnl::tests::test_transfer_confirmation_recovery);
    run_phase("fault recovery", cudmgkrnl::tests::test_fault_recovery);
    run_phase("host interleavings", cudmgkrnl::tests::test_host_interleavings);
    run_phase("epoch replacement", cudmgkrnl::tests::test_epoch_replacement);
    run_phase("epoch transitions", cudmgkrnl::tests::test_epoch_transitions_and_identity);
    int pools_supported = 0;
    auto error = cudaDeviceGetAttribute(&pools_supported, cudaDevAttrMemoryPoolsSupported, 0);
    if (error != cudaSuccess)
      throw std::runtime_error(std::string("Pool capability query: ") + cudaGetErrorString(error));
    require(pools_supported == 1, "RTX 3070 does not report CUDA memory pool support");
    int mapping_supported = 0;
    int native_host_atomics = 0;
    error = cudaDeviceGetAttribute(&mapping_supported, cudaDevAttrCanMapHostMemory, 0);
    if (error != cudaSuccess)
      throw std::runtime_error(std::string("Mapped-memory capability query: ") +
                               cudaGetErrorString(error));
    error = cudaDeviceGetAttribute(&native_host_atomics, cudaDevAttrHostNativeAtomicSupported, 0);
    if (error != cudaSuccess)
      throw std::runtime_error(std::string("Host-atomic capability query: ") +
                               cudaGetErrorString(error));
    require(mapping_supported == 1, "persistent dispatcher requires mapped host memory");
    std::printf("PERSISTENT_TRANSPORT: mapped_host=%d native_host_atomics=%d\n", mapping_supported,
                native_host_atomics);

    cudmgkrnl::Runtime invalid_device({device_count});
    rejects([&] { invalid_device.start(); }, "invalid device startup accepted");
    cudmgkrnl::Runtime invalid_arena({0, {64, 128}});
    rejects([&] { invalid_arena.start(); }, "inconsistent arena configuration accepted");

    phase = "allocation lifecycle";
    std::fprintf(stderr, "[gpu-test] START %.*s\n", static_cast<int>(phase.size()), phase.data());
    std::fflush(stderr);
    const auto input = cudmgkrnl::tests::test_allocation_lifecycle();
    std::fprintf(stderr, "[gpu-test] PASS %.*s\n", static_cast<int>(phase.size()), phase.data());
    run_phase("submission lifecycle", [&] { cudmgkrnl::tests::test_submission_lifecycle(input); });

    run_phase("ordinary destructor", [&] { cudmgkrnl::tests::test_ordinary_destructor(input); });

    run_phase("persistent dispatcher",
              [&] { cudmgkrnl::tests::test_persistent_dispatcher(input); });

    run_phase("shutdown and cleanup", [&] { cudmgkrnl::tests::test_shutdown_and_cleanup(input); });
    std::puts("PASS: CUDA pool arena, persistent dispatcher, EBU, cooperative drain, shutdown, and "
              "stress");
    return 0;
  } catch (const std::exception &failure) {
    std::fprintf(stderr, "FAIL in phase '%.*s': %s\n", static_cast<int>(phase.size()), phase.data(),
                 failure.what());
    return 1;
  }
}
