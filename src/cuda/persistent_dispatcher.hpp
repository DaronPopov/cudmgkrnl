#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <cuda_runtime_api.h>

namespace cudmgkrnl::detail {

constexpr std::uint32_t kPersistentRingCapacity = 1024;

enum class DeviceOperation : std::uint32_t { AddFloat = 1, Saxpy = 2, ClampedAffine = 3 };

struct AddFloatArguments { const float* input_a; const float* input_b; float* output; };
struct SaxpyArguments { const float* input; float* output; float alpha; };
struct ClampedAffineArguments {
  const float* input; float* output; float scale; float bias; float lower; float upper;
};

struct alignas(8) DeviceCommand {
  DeviceOperation operation;
  std::uint32_t logical_block_size;
  std::uint64_t element_count;
  union Arguments {
    AddFloatArguments add_float;
    SaxpyArguments saxpy;
    ClampedAffineArguments clamped_affine;
  } arguments;
};

static_assert(std::is_trivially_copyable_v<DeviceCommand>);
static_assert(alignof(DeviceCommand) == 8 && sizeof(DeviceCommand) == 48);
static_assert(offsetof(DeviceCommand, operation) == 0);
static_assert(offsetof(DeviceCommand, logical_block_size) == 4);
static_assert(offsetof(DeviceCommand, element_count) == 8);
static_assert(offsetof(DeviceCommand, arguments) == 16);

struct alignas(64) PersistentCommandRing {
  alignas(4) std::uint32_t published = 0;
  alignas(4) std::uint32_t completed = 0;
  alignas(4) std::uint32_t stop = 0;
  alignas(4) std::uint32_t kernel_state = 0;
  std::uint32_t capacity = kPersistentRingCapacity;
  std::uint32_t idle_sleep_cycles = 1000;
  alignas(4) std::uint32_t dispatch_ticket = 0;
  alignas(4) std::uint32_t dispatch_exit = 0;
#ifdef CUDMGKRNL_TESTING
  alignas(4) std::uint32_t test_hold_exit = 0;
  alignas(4) std::uint32_t test_release_exit = 0;
  alignas(4) std::uint32_t test_exit_waiting = 0;
  alignas(4) std::uint32_t test_hold_command = 0;
  alignas(4) std::uint32_t test_release_command = 0;
  alignas(4) std::uint32_t test_command_waiting = 0;
  alignas(4) std::uint32_t test_worker_cta = 0;
  alignas(4) std::uint32_t test_hold_worker = 0;
  alignas(4) std::uint32_t test_release_worker = 0;
  alignas(4) std::uint32_t test_worker_waiting = 0;
#endif
  DeviceCommand commands[kPersistentRingCapacity]{};
};

static_assert(std::is_trivially_copyable_v<PersistentCommandRing>);
#ifdef CUDMGKRNL_TESTING
static_assert(sizeof(PersistentCommandRing) == 49280);
static_assert(offsetof(PersistentCommandRing, commands) == 72);
#else
static_assert(sizeof(PersistentCommandRing) == 49216);
static_assert(offsetof(PersistentCommandRing, commands) == 32);
#endif

cudaError_t launch_persistent_dispatcher(void* device_ring, void* stream,
                                         std::uint32_t worker_ctas);

}  // namespace cudmgkrnl::detail
