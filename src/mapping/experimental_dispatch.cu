#include "../cuda/mapped_operations.cuh"
#include "experimental_dispatch.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace cudmgkrnl::mapping::experimental {
namespace {

struct Saxpy {
  const float *x;
  float *y;
  float alpha;
  __device__ void operator()(IndependentContext ctx) const {
    detail::SaxpyBody{}(ctx, x, y, alpha);
  }
};
struct Transform {
  const float *x;
  float *y;
  float scale, bias, lower, upper;
  __device__ void operator()(IndependentContext ctx) const {
    detail::ClampedAffineBody{}(ctx, x, y, scale, bias, lower, upper);
  }
};

template <class Body>
__device__ void invoke_one(const Body &body, std::uint64_t i, std::uint32_t logical_block) {
  body(IndependentContext{i, logical_block});
}

__global__ void ordinary_kernel(Command command) {
  const auto i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= command.geometry.work_items)
    return;
  switch (command.operation) {
  case Operation::Saxpy:
    invoke_one(Saxpy{command.args.saxpy.x, command.args.saxpy.y, command.args.saxpy.alpha}, i,
               command.geometry.logical_block_size);
    break;
  case Operation::Transform: {
    const auto a = command.args.transform;
    invoke_one(Transform{a.x, a.y, a.scale, a.bias, a.lower, a.upper}, i,
               command.geometry.logical_block_size);
    break;
  }
  }
}

// Resident CTA owns scheduling; logical indices are striped over its physical threads.
__global__ void persistent_kernel(Command command) {
  for (std::uint64_t i = threadIdx.x; i < command.geometry.work_items; i += blockDim.x) {
    switch (command.operation) {
    case Operation::Saxpy:
      invoke_one(Saxpy{command.args.saxpy.x, command.args.saxpy.y, command.args.saxpy.alpha}, i,
                 command.geometry.logical_block_size);
      break;
    case Operation::Transform: {
      const auto a = command.args.transform;
      invoke_one(Transform{a.x, a.y, a.scale, a.bias, a.lower, a.upper}, i,
                 command.geometry.logical_block_size);
      break;
    }
    }
  }
}
} // namespace

void launch_ordinary(const Command &command, void *stream) {
  if (!command.geometry.valid() || command.geometry.work_items > 0x7fffffffULL)
    throw std::invalid_argument("invalid experimental mapped geometry");
  if (command.operation != Operation::Saxpy && command.operation != Operation::Transform)
    throw std::invalid_argument("unknown experimental mapping operation");
  if ((command.operation == Operation::Saxpy && (!command.args.saxpy.x || !command.args.saxpy.y)) ||
      (command.operation == Operation::Transform &&
       (!command.args.transform.x || !command.args.transform.y)))
    throw std::invalid_argument("null experimental device buffer");
  const auto blocks = static_cast<unsigned>((command.geometry.work_items + 255) / 256);
  ordinary_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(command);
}
void launch_persistent(const Command &command, void *stream) {
  if (!command.geometry.valid() || command.geometry.work_items > 0x7fffffffULL)
    throw std::invalid_argument("invalid experimental mapped geometry");
  if (command.operation != Operation::Saxpy && command.operation != Operation::Transform)
    throw std::invalid_argument("unknown experimental mapping operation");
  if ((command.operation == Operation::Saxpy && (!command.args.saxpy.x || !command.args.saxpy.y)) ||
      (command.operation == Operation::Transform &&
       (!command.args.transform.x || !command.args.transform.y)))
    throw std::invalid_argument("null experimental device buffer");
  persistent_kernel<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(command);
}
} // namespace cudmgkrnl::mapping::experimental
