#include "runtime_probe.hpp"

#include <cuda_runtime.h>

namespace cudmgkrnl::detail {
namespace {

__global__ void add_one_kernel(const float *input, float *output, std::size_t count) {
  const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count)
    output[index] = input[index] + 1.0F;
}

} // namespace

void launch_probe_kernel(cudaStream_t stream, const float *input, float *output,
                         std::size_t count) {
  constexpr unsigned int threads = 128;
  const auto blocks = static_cast<unsigned int>(count / threads + (count % threads != 0));
  add_one_kernel<<<blocks, threads, 0, stream>>>(input, output, count);
}

} // namespace cudmgkrnl::detail
