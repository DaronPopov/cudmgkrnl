#pragma once

#include <cstdint>

#include "cudmgkrnl/runtime.hpp"

namespace cudmgkrnl::mapping {

// Collective reduction contract; this is intentionally distinct from
// MappedWorkloadDescriptor/IndependentContext.
struct SumFloatDescriptor {
  BufferHandle input{};
  BufferHandle output{};
  std::uint64_t element_count = 0;
};

}  // namespace cudmgkrnl::mapping
