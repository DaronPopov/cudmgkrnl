#include <cuda_runtime_api.h>
#include <cstdio>
#include <exception>

namespace cudmgkrnl::tests { void test_sum_float(); }
int main() {
  int count = 0;
  const auto error = cudaGetDeviceCount(&count);
  if (error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver || (error == cudaSuccess && count == 0)) return 77;
  if (error != cudaSuccess) { std::fprintf(stderr, "CUDA discovery failed: %s\n", cudaGetErrorString(error)); return 1; }
  try { cudmgkrnl::tests::test_sum_float(); }
  catch (const std::exception& e) { std::fprintf(stderr, "SumFloat test failed: %s\n", e.what()); return 1; }
  std::puts("PASS: SumFloat ordinary and cooperative reductions");
  return 0;
}
