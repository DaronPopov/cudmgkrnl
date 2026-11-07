#include <cuda_runtime.h>

#include <cstddef>

namespace cudmgkrnl::detail {
namespace {

__global__ void add_float_kernel(const float* a, const float* b, float* output,
                                 std::size_t count) {
  const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) output[index] = a[index] + b[index];
}

}  // namespace

void launch_add_kernel(cudaStream_t stream, const float* a, const float* b, float* output,
                       std::size_t count) {
  constexpr unsigned int threads = 128;
  const auto blocks = static_cast<unsigned int>(count / threads + (count % threads != 0));
  add_float_kernel<<<blocks, threads, 0, stream>>>(a, b, output, count);
}

}  // namespace cudmgkrnl::detail
