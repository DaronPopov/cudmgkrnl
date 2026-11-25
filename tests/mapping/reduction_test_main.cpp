#include <cstdio>
#include <cstring>
#include <cuda_runtime_api.h>
#include <exception>
#include <stdexcept>

namespace cudmgkrnl::tests {
void test_sum_float();
void test_sum_float_scratch_reuse();
void test_sum_float_fault_recovery();
void test_sum_float_shutdown_with_pending_work();
void test_sum_float_collective_hold();
void test_sum_float_numerical_datasets();
void test_sum_float_mixed_operations();
} // namespace cudmgkrnl::tests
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
  try {
    const auto run = [](const char *phase, auto &&test) {
      std::fprintf(stderr, "[sum-test] START %s\n", phase);
      test();
      std::fprintf(stderr, "[sum-test] PASS %s\n", phase);
    };
    if (argc > 2)
      throw std::invalid_argument("usage: cudmgkrnl_reduction_gpu_tests "
                                  "[--fault-only|--mixed-only|--scratch-only|--numerical-only|--"
                                  "hold-only|--baseline-only]");
    const char *selection = argc == 2 ? argv[1] : "--all";
    const bool all = std::strcmp(selection, "--all") == 0;
    if (all || std::strcmp(selection, "--baseline-only") == 0)
      run("ordinary and resident numerical matrix", cudmgkrnl::tests::test_sum_float);
    if (all || std::strcmp(selection, "--scratch-only") == 0)
      run("large-to-small scratch reuse", cudmgkrnl::tests::test_sum_float_scratch_reuse);
    if (all || std::strcmp(selection, "--fault-only") == 0)
      run("fault and recovery lifecycle", cudmgkrnl::tests::test_sum_float_fault_recovery);
    if (all || std::strcmp(selection, "--fault-only") == 0)
      run("shutdown with pending reduction",
          cudmgkrnl::tests::test_sum_float_shutdown_with_pending_work);
    if (all || std::strcmp(selection, "--hold-only") == 0)
      run("collective phase holds", cudmgkrnl::tests::test_sum_float_collective_hold);
    if (all || std::strcmp(selection, "--numerical-only") == 0)
      run("numerical datasets", cudmgkrnl::tests::test_sum_float_numerical_datasets);
    if (all || std::strcmp(selection, "--mixed-only") == 0)
      run("mixed-operation ordering", cudmgkrnl::tests::test_sum_float_mixed_operations);
    if (!all && std::strcmp(selection, "--baseline-only") != 0 &&
        std::strcmp(selection, "--scratch-only") != 0 &&
        std::strcmp(selection, "--fault-only") != 0 && std::strcmp(selection, "--hold-only") != 0 &&
        std::strcmp(selection, "--numerical-only") != 0 &&
        std::strcmp(selection, "--mixed-only") != 0)
      throw std::invalid_argument("unknown reduction test selection");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "SumFloat test failed: %s\n", e.what());
    return 1;
  }
  std::puts("PASS: SumFloat numerical, scratch, fault-recovery, and collective lifecycle");
  return 0;
}
