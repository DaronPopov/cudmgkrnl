#pragma once

#include "contract.hpp"
#include "geometry.hpp"
#include "cudmgkrnl/runtime.hpp"

namespace cudmgkrnl::mapping {

enum class Operation : std::uint32_t { Saxpy = 2, ClampedAffine = 3 };

// Typed schemas are selected by operation. Only the fields for that operation are read.
struct MappedWorkloadDescriptor {
  Operation operation = Operation::Saxpy;
  ExecutionScope scope = ExecutionScope::Independent;
  BufferHandle input{};
  BufferHandle output{};
  LogicalGeometry geometry{};
  float alpha = 1.0F;       // SAXPY: y[i] = alpha*x[i] + y[i]
  float scale = 1.0F;       // affine: clamp(x[i]*scale + bias, lower, upper)
  float bias = 0.0F;
  float lower = 0.0F;
  float upper = 1.0F;
};

} // namespace cudmgkrnl::mapping
