#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <type_traits>

namespace cudmgkrnl::detail {

constexpr std::uint32_t kPersistentRingCapacity = 1024;

enum class DeviceOperation : std::uint32_t {
  AddFloat = 1,
  Saxpy = 2,
  ClampedAffine = 3,
  SumFloat = 4,
  RegisteredIndependent = 5
};

using IndependentDeviceEntry = void (*)(std::uint64_t logical_index,
                                        std::uint32_t logical_block_size,
                                        const unsigned char *payload);
constexpr std::size_t kIndependentPayloadBytes = 128;
constexpr std::size_t kIndependentPayloadAlignment = 16;

struct alignas(16) IndependentKernelArguments {
  IndependentDeviceEntry entry;
  alignas(kIndependentPayloadAlignment) unsigned char payload[kIndependentPayloadBytes];
};

struct AddFloatArguments {
  const float *input_a;
  const float *input_b;
  float *output;
};
struct SaxpyArguments {
  const float *input;
  float *output;
  float alpha;
};
struct ClampedAffineArguments {
  const float *input;
  float *output;
  float scale;
  float bias;
  float lower;
  float upper;
};
struct SumFloatArguments {
  const float *input;
  float *output;
};

struct alignas(16) DeviceCommand {
  DeviceOperation operation;
  std::uint32_t logical_block_size;
  std::uint64_t element_count;
  union Arguments {
    AddFloatArguments add_float;
    SaxpyArguments saxpy;
    ClampedAffineArguments clamped_affine;
    SumFloatArguments sum_float;
    IndependentKernelArguments independent;
  } arguments;
};

#ifdef CUDMGKRNL_TESTING
constexpr std::uint32_t kTestObservationMaxCtas = 8;
constexpr std::uint32_t kTestObservationThreadsPerCta = 128;
constexpr std::uint32_t kTestObservationWorkerSlots =
    kTestObservationMaxCtas * kTestObservationThreadsPerCta;
struct alignas(4) TestWorkerObservation {
  std::uint32_t ready = 0;
  std::uint32_t record_sequence = 0;
  std::uint32_t execution_phase = 0;
  std::uint32_t logical_index = 0;
  std::uint32_t write_count = 0;
  std::uint32_t operation = 0;
  std::uint32_t ticket = 0;
  std::uint32_t element_count_low = 0;
  std::uint32_t element_count_high = 0;
  std::uint32_t logical_block_size = 0;
  std::uint32_t alpha_bits = 0;
  std::uint32_t input_pointer_low = 0;
  std::uint32_t input_pointer_high = 0;
  std::uint32_t output_pointer_low = 0;
  std::uint32_t output_pointer_high = 0;
  std::uint32_t cta = 0;
  std::uint32_t thread = 0;
  std::uint32_t input_bits = 0;
  std::uint32_t first_output_before_bits = 0;
  std::uint32_t first_output_after_bits = 0;
  std::uint32_t last_output_before_bits = 0;
  std::uint32_t last_output_after_bits = 0;
  std::uint32_t dispatch_iteration = 0;
  std::uint32_t logical_iteration = 0;
};

struct alignas(4) TestCtaProgress {
  std::uint32_t sequence = 0;
  std::uint32_t phase = 0;
  std::uint32_t ticket = 0;
  std::uint32_t consumed = 0;
  std::uint32_t dispatch_iteration = 0;
  std::uint32_t logical_iteration = 0;
};

struct alignas(4) TestDispatcherObservation {
  std::uint32_t dispatch_count = 0;
  std::uint32_t dispatch_ticket = 0;
  std::uint32_t dispatch_exit = 0;
  std::uint32_t published = 0;
  std::uint32_t completed = 0;
  std::uint32_t stop = 0;
  std::uint32_t kernel_state = 0;
  std::uint32_t exit_stage = 0;
  TestCtaProgress cta_progress[kTestObservationMaxCtas]{};
};
#endif

static_assert(std::is_trivially_copyable_v<DeviceCommand>);
static_assert(alignof(DeviceCommand) == 16 && sizeof(DeviceCommand) == 160);
static_assert(offsetof(DeviceCommand, operation) == 0);
static_assert(offsetof(DeviceCommand, logical_block_size) == 4);
static_assert(offsetof(DeviceCommand, element_count) == 8);
static_assert(offsetof(DeviceCommand, arguments) == 16);
static_assert(offsetof(IndependentKernelArguments, payload) == 16);
static_assert(sizeof(IndependentKernelArguments) == 144);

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
  alignas(4) std::uint32_t test_worker_hold_phase = 0;
  alignas(4) std::uint32_t test_sum_finalized_ticket = 0;
  alignas(4) std::uint32_t test_concurrent_executed[8]{};
  alignas(4) std::uint32_t test_observation_enabled = 0;
  alignas(4) std::uint32_t test_observed_index = 32;
  alignas(4) std::uint32_t test_diagnostic_readers = 0;
  TestWorkerObservation test_worker_observations[kTestObservationWorkerSlots]{};
  TestDispatcherObservation test_dispatcher_observation{};
#endif
  DeviceCommand commands[kPersistentRingCapacity]{};
  // Fixed bounded CTA partials; lifetime is the ring lifetime and therefore
  // extends through confirmed cooperative-kernel retirement.
  alignas(16) double reduction_partials[kPersistentRingCapacity]{};
#ifdef CUDMGKRNL_DIAGNOSTICS
  std::uint64_t diagnostic_epoch = 0;
  std::uint32_t diagnostic_enabled = 0;
  struct alignas(8) DiagnosticSlot {
    alignas(4) std::uint32_t valid_ticket = 0;
    std::uint32_t cta_count = 0;
    std::uint64_t epoch = 0;
    std::uint64_t element_count = 0;
    std::uint64_t device_globaltimer_ns[6]{};
  };
  DiagnosticSlot diagnostic_records[kPersistentRingCapacity]{};
#endif
};

static_assert(std::is_trivially_copyable_v<PersistentCommandRing>);
#if defined(CUDMGKRNL_TESTING) || defined(CUDMGKRNL_DIAGNOSTICS)
static_assert(sizeof(PersistentCommandRing) < 300000);
static_assert(offsetof(PersistentCommandRing, commands) < 200000);
#else
static_assert(sizeof(PersistentCommandRing) == 172096);
static_assert(offsetof(PersistentCommandRing, commands) == 32);
#endif

cudaError_t allocate_concurrent_dispatcher(void **storage, void *stream, void *pool);
cudaError_t launch_persistent_dispatcher(void *device_ring, void *stream, std::uint32_t worker_ctas,
                                         void *storage = nullptr, std::uint64_t epoch = 0);

} // namespace cudmgkrnl::detail
