#pragma once

#include "cudmgkrnl/mapping/kernel.hpp"
#include <cstdint>

namespace cudmgkrnl::mapping::experimental {

enum class Operation : std::uint32_t { Saxpy = 1, Transform = 2 };

// Fixed-layout experimental payload. Pointers are raw CUDA addresses and do not carry
// Runtime ownership, generation, or pinning authority.
struct Command {
  Operation operation;
  std::uint32_t reserved = 0;
  LogicalGeometry geometry;
  union Arguments {
    struct {
      const float *x;
      float *y;
      float alpha;
    } saxpy;
    struct {
      const float *x;
      float *y;
      float scale, bias, lower, upper;
    } transform;
    constexpr Arguments() : saxpy{} {}
  } args;
};

static_assert(std::is_trivially_copyable_v<Command>);
static_assert(sizeof(Command) <= 64);

void launch_ordinary(const Command &, void *stream);
void launch_persistent(const Command &, void *stream);

} // namespace cudmgkrnl::mapping::experimental
