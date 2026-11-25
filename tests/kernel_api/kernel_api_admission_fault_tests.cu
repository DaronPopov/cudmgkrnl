#include "cudmgkrnl/kernel.hpp"
#include "runtime_test_hooks.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace {
using cudmgkrnl::mapping::IndependentContext;
using cudmgkrnl::mapping::IndependentContract;

struct ThreeReadBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext, const float *, const float *, float *) const {}
};
} // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    return 77;
  try {
    cudmgkrnl::Runtime runtime;
    runtime.start();
    const auto a = runtime.allocate(sizeof(float));
    const auto b = runtime.allocate(sizeof(float));
    const auto output = runtime.allocate(sizeof(float));
    cudmgkrnl::detail::testing::Gate gate(std::chrono::milliseconds(10));
    cudmgkrnl::detail::testing::set_gate(
        cudmgkrnl::detail::testing::Point::RegisteredReferenceAcquired, &gate);
    bool rolled_back = false;
    try {
      (void)runtime.submit(cudmgkrnl::mapping::make_kernel<ThreeReadBody>(),
                           cudmgkrnl::mapping::LogicalGeometry{1, 1}, cudmgkrnl::read<float>(a),
                           cudmgkrnl::read<float>(b), cudmgkrnl::write<float>(output));
    } catch (const std::runtime_error &) {
      rolled_back = true;
    }
    if (!rolled_back)
      throw std::runtime_error("reference-acquisition fault was not injected");
    runtime.release(a);
    runtime.release(b);
    runtime.release(output);
    runtime.shutdown();
    std::puts("PASS: partial registered-kernel reference acquisition rolled back");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
