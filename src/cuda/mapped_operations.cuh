#pragma once

#include "persistent_dispatcher.hpp"
#include "cudmgkrnl/mapping/context.hpp"

namespace cudmgkrnl::detail {

struct SaxpyBody {
  __device__ void operator()(mapping::IndependentContext ctx, const float* input,
                             float* output, float alpha) const {
    const auto i = ctx.global_index();
    output[i] = alpha * input[i] + output[i];
  }
};

struct ClampedAffineBody {
  __device__ void operator()(mapping::IndependentContext ctx, const float* input,
                             float* output, float scale, float bias,
                             float lower, float upper) const {
    const auto i = ctx.global_index();
    const float value = input[i] * scale + bias;
    output[i] = value < lower ? lower : (value > upper ? upper : value);
  }
};

struct AddFloatBody {
  __device__ void operator()(mapping::IndependentContext ctx, const float* input_a,
                             const float* input_b, float* output) const {
    const auto i = ctx.global_index();
    output[i] = input_a[i] + input_b[i];
  }
};

__device__ inline void execute_device_command(const DeviceCommand& command,
                                               std::uint64_t logical_index) {
  const mapping::IndependentContext ctx{logical_index, command.logical_block_size};
  switch (command.operation) {
    case DeviceOperation::AddFloat:
      AddFloatBody{}(ctx, command.arguments.add_float.input_a,
                     command.arguments.add_float.input_b,
                     command.arguments.add_float.output);
      break;
    case DeviceOperation::Saxpy:
      SaxpyBody{}(ctx, command.arguments.saxpy.input, command.arguments.saxpy.output,
                  command.arguments.saxpy.alpha);
      break;
    case DeviceOperation::ClampedAffine: {
      const auto a = command.arguments.clamped_affine;
      ClampedAffineBody{}(ctx, a.input, a.output, a.scale, a.bias, a.lower, a.upper);
      break;
    }
    case DeviceOperation::SumFloat:
      // SumFloat is a collective dispatcher operation, handled separately.
      break;
    case DeviceOperation::RegisteredIndependent:
      command.arguments.independent.entry(logical_index, command.logical_block_size,
                                           command.arguments.independent.payload);
      break;
  }
}

} // namespace cudmgkrnl::detail
