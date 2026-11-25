#pragma once

#include "cudmgkrnl/runtime.hpp"
#include <array>
#include <cstdint>
#include <span>

namespace cudmgkrnl::detail {

// Runtime resolves these identities only after validating live BufferHandles,
// under its mutex. This metadata describes whole allocations, not subranges.
struct BufferAccess {
  std::uint64_t owner = 0;
  std::uint32_t slot = 0;
  std::uint32_t generation = 0;
  AccessMode mode = AccessMode::Read;
};
struct CommandAccess {
  static constexpr unsigned capacity = 8;
  std::array<BufferAccess, capacity> buffers{};
  unsigned count = 0;
};
enum class BatchAccessResult { Independent, Conflict, Invalid };

// Pure bounded policy: no CUDA, pin acquisition, locks or mutation. This does not
// validate liveness: Runtime must validate and pin the actual handles before the
// metadata can authorize execution. No independence from undeclared globals/raw
// pointers can be inferred. Mixed runtimes/generations fail closed.
[[nodiscard]] BatchAccessResult independent_batch(std::span<const CommandAccess> commands);

} // namespace cudmgkrnl::detail
