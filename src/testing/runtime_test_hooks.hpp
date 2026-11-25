#pragma once

#ifdef CUDMGKRNL_TESTING
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace cudmgkrnl {
class Runtime;
}

namespace cudmgkrnl::detail::testing {
constexpr std::size_t kCommandObservationSlots = 1024;
struct PublishedCommandObservation {
  std::uint32_t operation = 0;
  std::uint32_t ticket = 0;
  std::uint32_t logical_block_size = 0;
  std::uint64_t element_count = 0;
  std::uint32_t alpha_bits = 0;
  std::uintptr_t input_pointer = 0;
  std::uintptr_t output_pointer = 0;
};
struct WorkerCommandObservation {
  bool ready = false;
  std::uint32_t record_sequence = 0;
  std::uint32_t execution_phase = 0;
  std::uint32_t logical_index = 0;
  std::uint32_t write_count = 0;
  std::uint32_t operation = 0;
  std::uint32_t ticket = 0;
  std::uint32_t logical_block_size = 0;
  std::uint64_t element_count = 0;
  std::uint32_t alpha_bits = 0;
  std::uintptr_t input_pointer = 0;
  std::uintptr_t output_pointer = 0;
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
struct CtaProgressObservation {
  std::uint32_t sequence = 0;
  std::uint32_t phase = 0;
  std::uint32_t ticket = 0;
  std::uint32_t consumed = 0;
  std::uint32_t dispatch_iteration = 0;
  std::uint32_t logical_iteration = 0;
};
struct DispatcherObservation {
  std::uint32_t dispatch_count = 0;
  std::uint32_t dispatch_ticket = 0;
  std::uint32_t dispatch_exit = 0;
  std::uint32_t published = 0;
  std::uint32_t completed = 0;
  std::uint32_t stop = 0;
  std::uint32_t kernel_state = 0;
  std::uint32_t exit_stage = 0;
  std::uint32_t exit_ctas = 0;
  std::array<CtaProgressObservation, 8> cta_progress{};
};
struct CommandObservation {
  PublishedCommandObservation host;
  std::uint32_t observed_index = 32;
  std::uint32_t worker_write_count = 0;
  std::array<WorkerCommandObservation, kCommandObservationSlots> workers{};
  DispatcherObservation dispatcher;
};
struct CommandObservationLease {
  void *ring = nullptr;
  std::uint32_t ticket = 0;
};

enum class Fault {
  HostAlloc,
  DeviceMap,
  LaunchBeforeExecution,
  StartupQuery,
  StartupTimeout,
  WaitQuery,
  DrainQuery,
  DrainTimeout,
  RecoverySync,
  HoldExitOnLaunch,
  TransferSync,
  WaitTimeout
};
enum class Point {
  WaitLocked,
  SubmitLocked,
  DrainLocked,
  DrainStopPublished,
  BeginReserved,
  RegisteredReferenceAcquired,
  WaitUnlocked
};

class Gate {
public:
  explicit Gate(std::chrono::milliseconds timeout = std::chrono::seconds(10)) : timeout_(timeout) {}
  bool wait_until_reached(std::chrono::milliseconds timeout);
  void release();

private:
  friend void checkpoint(Point);
  std::mutex mutex_;
  std::condition_variable cv_;
  bool reached_ = false;
  bool released_ = false;
  const std::chrono::milliseconds timeout_;
};

void arm(Fault fault);
void use_predictive_observation(Runtime &runtime);
void set_gate(Point point, Gate *gate);
bool consume(Fault fault);
void checkpoint(Point point);
void hold_kernel_exit(Runtime &runtime);
void release_kernel_exit(Runtime &runtime);
bool wait_for_kernel_exit_hold(Runtime &runtime, std::chrono::milliseconds timeout);
void hold_kernel_command(Runtime &runtime);
void release_kernel_command(Runtime &runtime);
bool wait_for_kernel_command_hold(Runtime &runtime, std::chrono::milliseconds timeout);
bool wait_for_published_commands_to_complete(Runtime &runtime, std::chrono::milliseconds timeout);
void hold_resident_worker(Runtime &runtime, std::uint32_t cta);
void hold_resident_worker_after_partial(Runtime &runtime, std::uint32_t cta);
void release_resident_worker(Runtime &runtime);
bool wait_for_resident_worker_hold(Runtime &runtime, std::chrono::milliseconds timeout);
bool persistent_ring_live(Runtime &runtime);
bool concurrent_execution_observed(Runtime &runtime, std::uint32_t ticket);
std::uint32_t reduction_finalized_ticket(Runtime &runtime);
void arm_command_observation(Runtime &runtime, std::uint32_t logical_index);
CommandObservation read_command_observation(Runtime &runtime, std::uint32_t ticket);
CommandObservationLease lease_command_observation(Runtime &runtime, std::uint32_t ticket);
CommandObservation read_command_observation(const CommandObservationLease &lease);
void release_command_observation(CommandObservationLease &lease);
void clear_mutex_contention();
void note_mutex_contention();
bool wait_for_mutex_contention(std::chrono::milliseconds timeout);
void set_next_epoch_generation(Runtime &runtime, std::uint64_t generation);
} // namespace cudmgkrnl::detail::testing
#endif
