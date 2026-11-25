#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#ifdef CUDMGKRNL_TESTING
#include <chrono>
#endif

namespace cudmgkrnl {

class Runtime;
class BufferHandle;
namespace mapping {
struct MappedWorkloadDescriptor;
}
namespace mapping {
struct SumFloatDescriptor;
}
namespace mapping {
struct LogicalGeometry;
template <class Body> class KernelDescriptor;
} // namespace mapping
namespace detail {
#ifdef CUDMGKRNL_DIAGNOSTICS
namespace diagnostics {
struct Record;
struct WaitMetrics;
struct WaitTraceRecord;
enum class WaitPolicy : std::uint8_t;
void enable(Runtime &runtime, bool enabled);
void set_wait_policy(Runtime &runtime, WaitPolicy policy);
void reset_wait_predictor(Runtime &runtime);
WaitMetrics wait_metrics(Runtime &runtime);
void enable_wait_trace(Runtime &runtime, bool enabled);
std::size_t snapshot_wait_trace(Runtime &runtime, WaitTraceRecord *destination,
                                std::size_t capacity);
std::size_t snapshot(Runtime &runtime, Record *destination, std::size_t capacity);
} // namespace diagnostics
#endif
#ifdef CUDMGKRNL_TESTING
void launch_runtime_buffer_probe(Runtime &runtime, BufferHandle input, BufferHandle output,
                                 std::size_t count);
namespace testing {
void use_predictive_observation(Runtime &runtime);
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
struct CommandObservation;
CommandObservation read_command_observation(Runtime &runtime, std::uint32_t ticket);
struct CommandObservationLease;
CommandObservationLease lease_command_observation(Runtime &runtime, std::uint32_t ticket);
void clear_mutex_contention();
void note_mutex_contention();
bool wait_for_mutex_contention(std::chrono::milliseconds timeout);
void set_next_epoch_generation(Runtime &runtime, std::uint64_t generation);
} // namespace testing
#endif
} // namespace detail

struct ArenaConfig {
  std::size_t budget_bytes = 0;
  std::uint64_t release_threshold_bytes = 0;
};

struct RuntimeConfig {
  int device_id = 0;
  ArenaConfig arena{};
  std::size_t submission_capacity = 16;
  // Experimental cooperative resident grid size. One CTA remains the default.
  std::uint32_t persistent_worker_ctas = 1;
  // Device idle backoff passed to __nanosleep; zero disables deliberate sleep.
  std::uint32_t persistent_idle_sleep_cycles = 1000;
  // Fixed remains the compatibility default; Adaptive is recommended when
  // low host-observed completion latency is preferred over lower host CPU use.
  enum class WaitPolicy : std::uint8_t { FixedSleep50us, Adaptive };
  WaitPolicy persistent_wait_policy = WaitPolicy::FixedSleep50us;
  // Experimental admission guard, not a concurrent GPU execution mode.
  // Reject conflicts against all pinned commands and bound active work to eight.
  bool persistent_require_independent_commands = false;
  // Opt-in concurrent GPU dispatch; requires the independent admission guard.
  bool persistent_concurrent_commands = false;
};

struct ArenaStats {
  std::uint64_t reserved_current_bytes = 0;
  std::uint64_t reserved_high_bytes = 0;
  std::uint64_t used_current_bytes = 0;
  std::uint64_t used_high_bytes = 0;
  std::size_t logical_live_bytes = 0;
  std::size_t logical_budget_bytes = 0;
  std::size_t live_allocation_count = 0;
};

class BufferHandle {
public:
  constexpr BufferHandle() noexcept = default;
  [[nodiscard]] constexpr bool valid() const noexcept {
    return generation_ != 0;
  }

private:
  friend class Runtime;
#ifdef CUDMGKRNL_TESTING
  friend void detail::launch_runtime_buffer_probe(Runtime &, BufferHandle, BufferHandle,
                                                  std::size_t);
#endif
  constexpr BufferHandle(std::uint32_t slot, std::uint32_t generation, std::uint64_t owner) noexcept
      : slot_(slot), generation_(generation), owner_(owner) {}
  std::uint32_t slot_ = 0;
  std::uint32_t generation_ = 0;
  std::uint64_t owner_ = 0;
};

enum class AccessMode : std::uint8_t { Read = 1, Write = 2, ReadWrite = 3 };
enum class WorkloadOperation : std::uint8_t { AddFloat = 1 };

struct WorkloadDescriptor {
  WorkloadOperation operation = static_cast<WorkloadOperation>(0);
  BufferHandle input_a{};
  BufferHandle input_b{};
  BufferHandle output{};
  std::size_t element_count = 0;
  AccessMode input_a_access = AccessMode::Read;
  AccessMode input_b_access = AccessMode::Read;
  AccessMode output_access = AccessMode::Write;
};

class SubmissionHandle {
public:
  constexpr SubmissionHandle() noexcept = default;
  [[nodiscard]] constexpr bool valid() const noexcept {
    return generation_ != 0;
  }

private:
  friend class Runtime;
  constexpr SubmissionHandle(std::uint32_t slot, std::uint32_t generation, std::uint64_t owner,
                             std::uint64_t epoch_generation = 0) noexcept
      : slot_(slot), generation_(generation), owner_(owner), epoch_generation_(epoch_generation) {}
  std::uint32_t slot_ = 0;
  std::uint32_t generation_ = 0;
  std::uint64_t owner_ = 0;
  std::uint64_t epoch_generation_ = 0;
};

class EpochHandle {
public:
  constexpr EpochHandle() noexcept = default;
  [[nodiscard]] constexpr bool valid() const noexcept {
    return generation_ != 0;
  }
  [[nodiscard]] constexpr std::uint64_t generation() const noexcept {
    return generation_;
  }
  friend constexpr bool operator==(EpochHandle, EpochHandle) noexcept = default;

private:
  friend class Runtime;
  constexpr EpochHandle(std::uint64_t generation, std::uint64_t owner) noexcept
      : generation_(generation), owner_(owner) {}
  std::uint64_t generation_ = 0;
  std::uint64_t owner_ = 0;
};

enum class EpochState : std::uint8_t { Starting, Active, Draining, Retired, Failed };

struct EpochStatus {
  EpochHandle handle{};
  EpochState state = EpochState::Failed;
  std::uint64_t commands_admitted = 0;
  std::uint64_t commands_completed = 0;
  std::size_t commands_outstanding = 0;
  std::string failure;
};

enum class SubmissionState : std::uint8_t {
  Submitted,
  Admitted,
  Executing,
  Completed,
  Failed,
  Cancelled
};

enum class DispatcherState : std::uint8_t { Inactive, Starting, Active, Draining, Stopped, Failed };

struct DispatcherStats {
  DispatcherState state = DispatcherState::Inactive;
  std::uint64_t epoch_generation = 0;
  std::uint64_t commands_published = 0;
  std::uint64_t commands_completed = 0;
  std::uint64_t kernel_launch_count = 0;
  std::size_t outstanding_commands = 0;
  std::uint64_t host_wait_poll_iterations = 0;
  std::uint64_t host_wait_requested_sleep_ns = 0;
  std::uint64_t host_wait_observed_sleep_ns = 0;
};

class Runtime {
public:
  explicit Runtime(RuntimeConfig config = {});
  ~Runtime() noexcept;

  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;
  Runtime(Runtime &&) = delete;
  Runtime &operator=(Runtime &&) = delete;

  void start();
  void synchronize();
  void shutdown();

  [[nodiscard]] BufferHandle allocate(std::size_t bytes);
  [[nodiscard]] ArenaStats arena_stats() const;
  void release(BufferHandle handle);
  void upload(BufferHandle handle, const void *source, std::size_t bytes);
  void download(BufferHandle handle, void *destination, std::size_t bytes);

  [[nodiscard]] SubmissionHandle submit(const WorkloadDescriptor &workload);
  [[nodiscard]] SubmissionHandle submit(EpochHandle epoch, const WorkloadDescriptor &workload);
  [[nodiscard]] SubmissionHandle submit(const mapping::MappedWorkloadDescriptor &workload);
  [[nodiscard]] SubmissionHandle submit(EpochHandle epoch,
                                        const mapping::MappedWorkloadDescriptor &workload);
  [[nodiscard]] SubmissionHandle submit(const mapping::SumFloatDescriptor &workload);
  [[nodiscard]] SubmissionHandle submit(EpochHandle epoch,
                                        const mapping::SumFloatDescriptor &workload);
  template <class Body, class... Arguments>
  void register_kernel(const mapping::KernelDescriptor<Body> &kernel, Arguments... arguments);
  template <class Body, class... Arguments>
  [[nodiscard]] SubmissionHandle submit(const mapping::KernelDescriptor<Body> &kernel,
                                        const mapping::LogicalGeometry &geometry,
                                        Arguments... arguments);
  [[nodiscard]] SubmissionState status(SubmissionHandle handle) const;
  void wait(SubmissionHandle handle);

  // Persistent execution is opt-in. Prepare buffers and transfers before activation.
  void activate_persistent_dispatcher();
  void drain_persistent_dispatcher();
  [[nodiscard]] DispatcherStats dispatcher_stats() const;

  // begin_epoch throws on failed startup; current_epoch() exposes that failed identity for
  // recovery.
  [[nodiscard]] EpochHandle begin_epoch();
  [[nodiscard]] EpochHandle current_epoch() const;
  [[nodiscard]] EpochStatus epoch_status(EpochHandle epoch) const;
  void drain_epoch(EpochHandle epoch);

  [[nodiscard]] bool is_running() const noexcept;
  [[nodiscard]] int device_id() const noexcept;

private:
#ifdef CUDMGKRNL_DIAGNOSTICS
  friend void detail::diagnostics::enable(Runtime &, bool);
  friend void detail::diagnostics::set_wait_policy(Runtime &, detail::diagnostics::WaitPolicy);
  friend void detail::diagnostics::reset_wait_predictor(Runtime &);
  friend detail::diagnostics::WaitMetrics detail::diagnostics::wait_metrics(Runtime &);
  friend void detail::diagnostics::enable_wait_trace(Runtime &, bool);
  friend std::size_t
  detail::diagnostics::snapshot_wait_trace(Runtime &, detail::diagnostics::WaitTraceRecord *,
                                           std::size_t);
  friend std::size_t detail::diagnostics::snapshot(Runtime &, detail::diagnostics::Record *,
                                                   std::size_t);
#endif
#ifdef CUDMGKRNL_TESTING
  friend void detail::launch_runtime_buffer_probe(Runtime &, BufferHandle, BufferHandle,
                                                  std::size_t);
  friend void detail::testing::use_predictive_observation(Runtime &);
  friend void detail::testing::hold_kernel_exit(Runtime &);
  friend void detail::testing::release_kernel_exit(Runtime &);
  friend bool detail::testing::wait_for_kernel_exit_hold(Runtime &, std::chrono::milliseconds);
  friend void detail::testing::hold_kernel_command(Runtime &);
  friend void detail::testing::release_kernel_command(Runtime &);
  friend bool detail::testing::wait_for_kernel_command_hold(Runtime &, std::chrono::milliseconds);
  friend bool detail::testing::wait_for_published_commands_to_complete(Runtime &,
                                                                       std::chrono::milliseconds);
  friend void detail::testing::hold_resident_worker(Runtime &, std::uint32_t);
  friend void detail::testing::hold_resident_worker_after_partial(Runtime &, std::uint32_t);
  friend void detail::testing::release_resident_worker(Runtime &);
  friend bool detail::testing::wait_for_resident_worker_hold(Runtime &, std::chrono::milliseconds);
  friend bool detail::testing::persistent_ring_live(Runtime &);
  friend bool detail::testing::concurrent_execution_observed(Runtime &, std::uint32_t);
  friend std::uint32_t detail::testing::reduction_finalized_ticket(Runtime &);
  friend void detail::testing::arm_command_observation(Runtime &, std::uint32_t);
  friend detail::testing::CommandObservation
  detail::testing::read_command_observation(Runtime &, std::uint32_t);
  friend detail::testing::CommandObservationLease
  detail::testing::lease_command_observation(Runtime &, std::uint32_t);
  friend void detail::testing::clear_mutex_contention();
  friend void detail::testing::note_mutex_contention();
  friend bool detail::testing::wait_for_mutex_contention(std::chrono::milliseconds);
  friend void detail::testing::set_next_epoch_generation(Runtime &, std::uint64_t);
#endif

  struct Impl;
  Impl *impl_;
  using KernelLaunchFunction = int (*)(void *stream, const void *host_arguments,
                                       void *const *resolved_buffers, std::uint64_t work_items,
                                       std::uint32_t logical_block_size) noexcept;
  using KernelEntryResolver = int (*)(int device_id, void *destination,
                                      std::size_t destination_size) noexcept;
  using KernelArgumentPacker = void (*)(const void *host_arguments, void *const *resolved_buffers,
                                        unsigned char *destination) noexcept;
  [[nodiscard]] SubmissionHandle submit_impl(const WorkloadDescriptor &workload,
                                             const EpochHandle *required_epoch);
  [[nodiscard]] SubmissionHandle
  submit_mapped_impl(const mapping::MappedWorkloadDescriptor &workload,
                     const EpochHandle *required_epoch);
  [[nodiscard]] SubmissionHandle submit_sum_float_impl(const mapping::SumFloatDescriptor &workload,
                                                       const EpochHandle *required_epoch);
  [[nodiscard]] SubmissionHandle submit_kernel_impl(
      const void *registration_key, std::uint64_t work_items, std::uint32_t logical_block_size,
      const BufferHandle *handles, const std::size_t *element_sizes, const AccessMode *access_modes,
      std::size_t binding_count, const void *host_arguments, std::size_t argument_size,
      std::size_t argument_alignment, KernelLaunchFunction launch,
      KernelEntryResolver resolve_entry, KernelArgumentPacker pack_arguments);
  void register_kernel_impl(const void *registration_key, KernelEntryResolver resolve_entry,
                            std::size_t entry_size);
};

} // namespace cudmgkrnl
