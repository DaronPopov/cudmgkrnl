#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cudmgkrnl::kernel_api_probe {

inline constexpr std::uint32_t kRingCapacity = 1;
inline constexpr std::size_t kPayloadBytes = 128;
inline constexpr std::size_t kPayloadAlignment = 16;
inline constexpr std::uint32_t kPhysicalThreads = 128;

// This is an experiment-only ABI. Runtime buffer handles never cross this boundary.
struct alignas(kPayloadAlignment) Payload {
  unsigned char bytes[kPayloadBytes]{};
};
using DeviceEntry = void (*)(std::uint64_t logical_index, std::uint32_t logical_block_size,
                             const unsigned char* payload);

struct ScaleArguments {
  const float* input;
  float* output;
  float scale;
  float bias;
};

struct alignas(16) QuantizedArguments {
  const float* input[7];
  float* output;
  double gain;
  std::int32_t offset;
  std::uint32_t tag;
};

static_assert(std::is_trivially_copyable_v<ScaleArguments>);
static_assert(sizeof(ScaleArguments) == 24 && alignof(ScaleArguments) == 8);
static_assert(std::is_trivially_copyable_v<QuantizedArguments>);
static_assert(sizeof(QuantizedArguments) == 80 && alignof(QuantizedArguments) == 16);

struct alignas(kPayloadAlignment) Command {
  DeviceEntry entry = nullptr;
  std::uint64_t work_items = 0;
  std::uint32_t logical_block_size = 0;
  std::uint32_t reserved = 0;
  Payload payload{};
};

struct alignas(64) Ring {
  alignas(4) std::uint32_t published = 0;
  alignas(4) std::uint32_t completed = 0;
  alignas(4) std::uint32_t stop = 0;
  alignas(4) std::uint32_t kernel_state = 0;
  alignas(4) std::uint32_t dispatch_ticket = 0;
  alignas(4) std::uint32_t dispatch_exit = 0;
  alignas(4) std::uint32_t hold_dispatch = 0;
  alignas(4) std::uint32_t dispatch_waiting = 0;
  alignas(8) std::uint64_t observed_entry_bits = 0;
  alignas(8) std::uint64_t observed_payload_address = 0;
  Command command{};
};

static_assert(std::is_trivially_copyable_v<Payload> && sizeof(Payload) == 128);
static_assert(alignof(Payload) == 16);
static_assert(std::is_trivially_copyable_v<Command> && alignof(Command) == 16);
static_assert(offsetof(Command, entry) == 0);
static_assert(offsetof(Command, payload) == 32);
static_assert(sizeof(Command) == 160);
static_assert(sizeof(DeviceEntry) == sizeof(void*));
static_assert(alignof(DeviceEntry) <= 16);

extern "C" cudaError_t cudmgkrnl_probe_get_device_entries(DeviceEntry* entries);
extern "C" cudaError_t cudmgkrnl_probe_launch_dispatcher(Ring* device_ring,
                                                           cudaStream_t stream,
                                                           std::uint32_t ctas);

}  // namespace cudmgkrnl::kernel_api_probe
