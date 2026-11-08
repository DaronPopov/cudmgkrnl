#include <cuda_runtime.h>
#include "persistent_dispatcher.hpp"
#include "mapped_operations.cuh"
#include "reduction.cuh"

#include <cstddef>

namespace cudmgkrnl::detail {
namespace {

__global__ void add_float_kernel(const float* a, const float* b, float* output,
                                 std::size_t count) {
  const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) output[index] = a[index] + b[index];
}

__global__ void mapped_kernel(DeviceCommand command) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < command.element_count) execute_device_command(command, index);
}

__global__ void sum_float_kernel(const float* input, float* output, std::uint64_t count) {
  const auto partial = sum_float_block(input, count, threadIdx.x, blockDim.x);
  if (threadIdx.x == 0) output[0] = static_cast<float>(partial);
}

}  // namespace

void launch_add_kernel(cudaStream_t stream, const float* a, const float* b, float* output,
                       std::size_t count) {
  constexpr unsigned int threads = 128;
  const auto blocks = static_cast<unsigned int>(count / threads + (count % threads != 0));
  add_float_kernel<<<blocks, threads, 0, stream>>>(a, b, output, count);
}

void launch_mapped_kernel(cudaStream_t stream, DeviceCommand command) {
  constexpr unsigned int threads = 128;
  const auto blocks = static_cast<unsigned int>(command.element_count / threads +
                                               (command.element_count % threads != 0));
  mapped_kernel<<<blocks, threads, 0, stream>>>(command);
}

void launch_sum_float_kernel(cudaStream_t stream, const float* input, float* output,
                             std::uint64_t count) {
  sum_float_kernel<<<1, 128, 0, stream>>>(input, output, count);
}

}  // namespace cudmgkrnl::detail
