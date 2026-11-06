#pragma once

#include <cstdint>

namespace megakernel::detail {

constexpr std::uint32_t kPersistentRingCapacity = 1024;

struct PersistentCommand {
  const float* input_a;
  const float* input_b;
  float* output;
  std::uint64_t element_count;
};

struct alignas(64) PersistentCommandRing {
  alignas(4) std::uint32_t published = 0;
  alignas(4) std::uint32_t completed = 0;
  alignas(4) std::uint32_t stop = 0;
  alignas(4) std::uint32_t kernel_state = 0;
  std::uint32_t capacity = kPersistentRingCapacity;
#ifdef MEGAKERNEL_TESTING
  alignas(4) std::uint32_t test_hold_exit = 0;
  alignas(4) std::uint32_t test_release_exit = 0;
  alignas(4) std::uint32_t test_exit_waiting = 0;
  alignas(4) std::uint32_t test_hold_command = 0;
  alignas(4) std::uint32_t test_release_command = 0;
  alignas(4) std::uint32_t test_command_waiting = 0;
#endif
  PersistentCommand commands[kPersistentRingCapacity]{};
};

void launch_persistent_dispatcher(void* device_ring, void* stream);

}  // namespace megakernel::detail
