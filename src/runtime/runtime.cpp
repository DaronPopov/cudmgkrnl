#include "cudmgkrnl/runtime.hpp"
#include "adaptive_schedule.hpp"
#include "cuda/persistent_dispatcher.hpp"
#include "cudmgkrnl/mapping/reduction.hpp"
#include "cudmgkrnl/mapping/workload.hpp"
#include "execution/epoch_history.hpp"
#include "execution/submission_records.hpp"
#include "memory/device_allocation.hpp"
#if defined(CUDMGKRNL_DIAGNOSTICS) || defined(CUDMGKRNL_TESTING)
#include "observation_controller.hpp"
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
#include "diagnostic_hooks.hpp"
#endif
#ifdef CUDMGKRNL_TESTING
#include "testing/runtime_probe.hpp"
#include "testing/runtime_test_hooks.hpp"
#endif

#include <cuda/atomic>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cudmgkrnl {
namespace detail {
void launch_add_kernel(cudaStream_t, const float *, const float *, float *, std::size_t);
void launch_mapped_kernel(cudaStream_t, DeviceCommand);
void launch_sum_float_kernel(cudaStream_t, const float *, float *, std::uint64_t);
#ifdef CUDMGKRNL_TESTING
void launch_probe_kernel(cudaStream_t, const float *, float *, std::size_t);
#endif
} // namespace detail
#ifdef CUDMGKRNL_TESTING
namespace testing = detail::testing;
#endif
namespace {
std::atomic<std::uint64_t> next_runtime_id{1};
#ifdef CUDMGKRNL_DIAGNOSTICS
std::atomic<std::uint64_t> diagnostic_mutex_contentions{0};
std::atomic<std::uint64_t> diagnostic_mutex_acquire_wait_ns{0};
std::atomic<std::uint64_t> diagnostic_mutex_max_acquire_wait_ns{0};
std::atomic<std::uint64_t> diagnostic_mutex_hold_ns{0};
std::atomic<std::uint64_t> diagnostic_mutex_max_hold_ns{0};
std::atomic<std::uint64_t> diagnostic_mutex_calls{0};
std::atomic<std::uint64_t> diagnostic_mutex_hold_calls{0};
void diagnostic_max(std::atomic<std::uint64_t> &maximum, std::uint64_t value) noexcept {
  auto current = maximum.load(std::memory_order_relaxed);
  while (current < value &&
         !maximum.compare_exchange_weak(current, value, std::memory_order_relaxed,
                                        std::memory_order_relaxed)) {
  }
}
thread_local std::uint64_t diagnostic_next_wait_age_ns = 0;
struct DiagnosticMutexHoldTimer {
  std::chrono::steady_clock::time_point acquired = std::chrono::steady_clock::now();
  bool active = true;
  void pause() {
    if (!active)
      return;
    active = false;
    const auto held =
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - acquired)
                                       .count());
    diagnostic_mutex_hold_ns.fetch_add(held, std::memory_order_relaxed);
    diagnostic_max(diagnostic_mutex_max_hold_ns, held);
    diagnostic_mutex_hold_calls.fetch_add(1, std::memory_order_relaxed);
  }
  void resume() {
    acquired = std::chrono::steady_clock::now();
    active = true;
  }
  ~DiagnosticMutexHoldTimer() {
    pause();
  }
};
#endif
constexpr std::size_t kMaxSubmissionCapacity = 1024;
constexpr std::size_t kEpochHistoryCapacity = 64;
constexpr std::size_t kMaxAddElements = static_cast<std::size_t>(0x7fffffffU) * 128U;

std::runtime_error cuda_failure(const char *operation, cudaError_t error) {
  return std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}
void check_cuda(const char *operation, cudaError_t error) {
  if (error != cudaSuccess)
    throw cuda_failure(operation, error);
}
std::uint32_t system_load(const std::uint32_t &value) {
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> ref(
      const_cast<std::uint32_t &>(value));
  return ref.load(cuda::memory_order_acquire);
}
void system_store(std::uint32_t &value, std::uint32_t desired) {
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> ref(value);
  ref.store(desired, cuda::memory_order_release);
}
std::unique_lock<std::mutex> lock_runtime_mutex(std::mutex &mutex) {
#ifdef CUDMGKRNL_TESTING
  if (mutex.try_lock())
    return std::unique_lock<std::mutex>(mutex, std::adopt_lock);
  testing::note_mutex_contention();
  mutex.lock();
  return std::unique_lock<std::mutex>(mutex, std::adopt_lock);
#elif defined(CUDMGKRNL_DIAGNOSTICS)
  const auto started = std::chrono::steady_clock::now();
  const bool acquired = mutex.try_lock();
  if (!acquired) {
    diagnostic_mutex_contentions.fetch_add(1, std::memory_order_relaxed);
    mutex.lock();
  }
  const auto waited =
      static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - started)
                                     .count());
  diagnostic_mutex_acquire_wait_ns.fetch_add(waited, std::memory_order_relaxed);
  diagnostic_max(diagnostic_mutex_max_acquire_wait_ns, waited);
  diagnostic_mutex_calls.fetch_add(1, std::memory_order_relaxed);
  return std::unique_lock<std::mutex>(mutex, std::adopt_lock);
#else
  return std::unique_lock<std::mutex>(mutex);
#endif
}
#if defined(CUDMGKRNL_DIAGNOSTICS)
#define CUDMGKRNL_RUNTIME_LOCK(mutex)                                                              \
  auto lock = lock_runtime_mutex(mutex);                                                           \
  DiagnosticMutexHoldTimer mutex_hold_timer
#elif defined(CUDMGKRNL_TESTING)
#define CUDMGKRNL_RUNTIME_LOCK(mutex) auto lock = lock_runtime_mutex(mutex)
#else
#define CUDMGKRNL_RUNTIME_LOCK(mutex) std::lock_guard lock(mutex)
#endif
#ifdef CUDMGKRNL_TESTING
detail::testing::CommandObservation snapshot_command_ring(detail::PersistentCommandRing *ring,
                                                          std::uint32_t ticket) {
  if (!ring || ticket == 0 || ticket > system_load(ring->published))
    throw std::out_of_range("Command observation ticket has not been published");
  detail::testing::CommandObservation result{};
  const auto &command = ring->commands[(ticket - 1) % ring->capacity];
  result.host.operation = static_cast<std::uint32_t>(command.operation);
  result.host.ticket = ticket;
  result.host.logical_block_size = command.logical_block_size;
  result.host.element_count = command.element_count;
  result.observed_index = system_load(ring->test_observed_index);
  if (command.operation == detail::DeviceOperation::Saxpy) {
    result.host.alpha_bits = std::bit_cast<std::uint32_t>(command.arguments.saxpy.alpha);
    result.host.input_pointer = reinterpret_cast<std::uintptr_t>(command.arguments.saxpy.input);
    result.host.output_pointer = reinterpret_cast<std::uintptr_t>(command.arguments.saxpy.output);
  }

  result.worker_write_count = 0;
  for (std::size_t i = 0; i < result.workers.size(); ++i) {
    const auto &source = ring->test_worker_observations[i];
    auto &destination = result.workers[i];
    destination.ready = system_load(source.ready) != 0;
    if (!destination.ready)
      continue;
    destination.record_sequence = system_load(source.record_sequence);
    destination.execution_phase = system_load(source.execution_phase);
    destination.logical_index = system_load(source.logical_index);
    destination.write_count = system_load(source.write_count);
    result.worker_write_count += destination.write_count;
    destination.operation = system_load(source.operation);
    destination.ticket = system_load(source.ticket);
    destination.logical_block_size = system_load(source.logical_block_size);
    destination.element_count =
        system_load(source.element_count_low) |
        (static_cast<std::uint64_t>(system_load(source.element_count_high)) << 32);
    destination.alpha_bits = system_load(source.alpha_bits);
    destination.input_pointer =
        system_load(source.input_pointer_low) |
        (static_cast<std::uintptr_t>(system_load(source.input_pointer_high)) << 32);
    destination.output_pointer =
        system_load(source.output_pointer_low) |
        (static_cast<std::uintptr_t>(system_load(source.output_pointer_high)) << 32);
    destination.cta = system_load(source.cta);
    destination.thread = system_load(source.thread);
    destination.input_bits = system_load(source.input_bits);
    destination.first_output_before_bits = system_load(source.first_output_before_bits);
    destination.first_output_after_bits = system_load(source.first_output_after_bits);
    destination.last_output_before_bits = system_load(source.last_output_before_bits);
    destination.last_output_after_bits = system_load(source.last_output_after_bits);
    destination.dispatch_iteration = system_load(source.dispatch_iteration);
    destination.logical_iteration = system_load(source.logical_iteration);
  }
  const auto &source = ring->test_dispatcher_observation;
  auto &dispatcher = result.dispatcher;
  dispatcher.dispatch_count = system_load(source.dispatch_count);
  dispatcher.dispatch_ticket = system_load(source.dispatch_ticket);
  dispatcher.dispatch_exit = system_load(source.dispatch_exit);
  dispatcher.published = system_load(ring->published);
  dispatcher.completed = system_load(ring->completed);
  dispatcher.stop = system_load(ring->stop);
  dispatcher.kernel_state = system_load(ring->kernel_state);
  dispatcher.exit_stage = system_load(source.exit_stage);
  dispatcher.exit_ctas = 0;
  for (std::size_t i = 0; i < dispatcher.cta_progress.size(); ++i) {
    const auto &current = source.cta_progress[i];
    auto &observed = dispatcher.cta_progress[i];
    const auto sequence_before = system_load(current.sequence);
    if (sequence_before & 1U)
      continue;
    observed.sequence = sequence_before;
    observed.phase = system_load(current.phase);
    observed.ticket = system_load(current.ticket);
    observed.consumed = system_load(current.consumed);
    observed.dispatch_iteration = system_load(current.dispatch_iteration);
    observed.logical_iteration = system_load(current.logical_iteration);
    const auto sequence_after = system_load(current.sequence);
    if (sequence_after != sequence_before || (sequence_after & 1U))
      observed.phase = 0;
    if (observed.phase >= 9)
      ++dispatcher.exit_ctas;
  }
  return result;
}
#endif
std::uint64_t new_runtime_id() {
  auto id = next_runtime_id.load(std::memory_order_relaxed);
  for (;;) {
    if (id == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("Runtime identity space exhausted");
    if (next_runtime_id.compare_exchange_weak(id, id + 1, std::memory_order_relaxed))
      return id;
  }
}
void validate_arena_config(const ArenaConfig &config) {
  if (config.budget_bytes != 0 && config.release_threshold_bytes > config.budget_bytes)
    throw std::invalid_argument("Arena release threshold cannot exceed its finite logical budget");
}
std::size_t validate_workload_shape(const WorkloadDescriptor &workload) {
  if (workload.operation != WorkloadOperation::AddFloat)
    throw std::invalid_argument("Unsupported workload operation");
  if (workload.element_count == 0)
    throw std::invalid_argument("Workload element count must be nonzero");
  if (workload.element_count > std::numeric_limits<std::size_t>::max() / sizeof(float))
    throw std::overflow_error("Workload byte count overflow");
  if (workload.element_count > kMaxAddElements)
    throw std::out_of_range("Workload exceeds the bounded CUDA grid size");
  if (workload.input_a_access != AccessMode::Read || workload.input_b_access != AccessMode::Read ||
      workload.output_access != AccessMode::Write)
    throw std::invalid_argument("AddFloat requires Read, Read, Write access modes");
  if (!workload.input_a.valid() || !workload.input_b.valid() || !workload.output.valid())
    throw std::invalid_argument("Workload is missing a buffer handle");
  return workload.element_count * sizeof(float);
}
} // namespace

struct Runtime::Impl {
  static constexpr std::size_t kernel_registration_capacity = 64;
  struct KernelRegistration {
    const void *key = nullptr;
    detail::IndependentDeviceEntry entry = nullptr;
  };
  enum class Status { vacant, allocating, live, retiring, exhausted };
  struct Slot {
    std::uint32_t generation = 1;
    Status status = Status::vacant;
    std::size_t size = 0;
    std::size_t in_flight = 0;
    memory::DeviceAllocation allocation;
  };
  void release_references(detail::SubmissionRecord &record) {
    if (!record.references_held)
      return;
    for (std::size_t i = 0; i < record.reference_count; ++i) {
      const auto handle = record.references[i];
      auto &slot = slots[handle.slot_];
      if (slot.generation == handle.generation_ && slot.in_flight != 0)
        --slot.in_flight;
    }
    record.references_held = false;
    record.reference_count = 0;
  }
  std::string settle_submissions() {
    std::string first_failure;
    for (const auto index : queue) {
      auto &record = submissions.at(index);
      if (record.status == SubmissionState::Executing)
        record.status = SubmissionState::Completed;
      if (record.status == SubmissionState::Failed && first_failure.empty())
        first_failure = record.error;
      release_references(record);
    }
    queue.clear();
    return first_failure;
  }
  void fail_executing(const char *error) {
    for (const auto index : queue) {
      auto &record = submissions.at(index);
      if (record.status == SubmissionState::Executing) {
        record.status = SubmissionState::Failed;
        record.error = error;
      }
    }
  }
  void reap_retired() {
    for (auto &slot : slots) {
      if (slot.status != Status::retiring || !slot.allocation.free_enqueued())
        continue;
      slot.allocation.complete_free();
      slot.size = 0;
      if (slot.generation == std::numeric_limits<std::uint32_t>::max())
        slot.status = Status::exhausted;
      else {
        ++slot.generation;
        slot.status = Status::vacant;
      }
    }
  }
  explicit Impl(RuntimeConfig value) : config(value), identity(new_runtime_id()) {}
  RuntimeConfig config;
  const std::uint64_t identity;
  cudaStream_t stream = nullptr;
  cudaMemPool_t pool = nullptr;
  std::atomic<bool> admitted = false;
  bool stopped = false;
  bool transfer_unconfirmed = false;
  std::size_t logical_bytes = 0;
  std::size_t allocation_count = 0;
  detail::SubmissionRecords submissions;
  std::array<KernelRegistration, kernel_registration_capacity> kernel_registrations{};
  std::size_t kernel_registration_count = 0;
  std::vector<std::size_t> queue;
  detail::EpochHistory epochs{kEpochHistoryCapacity};
  mutable std::mutex mutex;
  std::vector<Slot> slots;
  void *concurrent_storage = nullptr;
  void release_concurrent_storage() {
    if (concurrent_storage) {
      check_cuda("Concurrent dispatcher storage release", cudaFree(concurrent_storage));
      concurrent_storage = nullptr;
    }
  }
  detail::PersistentCommandRing *host_ring = nullptr;
  detail::PersistentCommandRing *device_ring = nullptr;
#ifdef CUDMGKRNL_DIAGNOSTICS
  bool diagnostics_enabled = false;
  bool wait_trace_enabled = false;
  std::array<detail::diagnostics::WaitTraceRecord, 8192> wait_trace{};
  std::size_t wait_trace_count = 0;
  std::uint64_t wait_trace_dropped = 0;
  std::uint64_t wait_trace_sequence = 0;
#endif
#ifdef CUDMGKRNL_TESTING
  detail::testing::CommandObservation retired_test_observation{};
  bool retired_test_observation_valid = false;
#endif
  std::uint64_t ring_epoch_generation = 0;
  std::uint64_t commands_published = 0;
  std::uint64_t commands_completed = 0;
  std::uint64_t kernel_launch_count = 0;
  std::uint64_t host_wait_poll_iterations = 0;
  std::uint64_t host_wait_requested_sleep_ns = 0;
  std::uint64_t host_wait_observed_sleep_ns = 0;
#if defined(CUDMGKRNL_DIAGNOSTICS) || defined(CUDMGKRNL_TESTING)
  detail::ObservationPolicy observation_policy = detail::ObservationPolicy::Fixed;
  detail::ObservationController observation_controller;
#endif

  void set_epoch_state(EpochState state) {
    if (auto *epoch = epochs.current())
      epoch->state = state;
  }
  void fail_epoch(std::string failure) {
    set_epoch_state(EpochState::Failed);
    if (auto *epoch = epochs.current())
      epoch->failure = std::move(failure);
  }
  DispatcherState dispatcher_state() const {
    const auto *epoch = epochs.current();
    if (!epoch)
      return DispatcherState::Inactive;
    switch (epoch->state) {
    case EpochState::Starting:
      return DispatcherState::Starting;
    case EpochState::Active:
      return DispatcherState::Active;
    case EpochState::Draining:
      return DispatcherState::Draining;
    case EpochState::Retired:
      return DispatcherState::Stopped;
    case EpochState::Failed:
      return DispatcherState::Failed;
    }
    return DispatcherState::Failed;
  }

  void observe_persistent() {
    if (!host_ring)
      return;
    const auto completed = system_load(host_ring->completed);
    for (const auto index : queue) {
      auto &record = submissions.at(index);
      if (record.persistent && record.status == SubmissionState::Executing &&
          record.persistent_ticket <= completed) {
        record.status = SubmissionState::Completed;
        release_references(record);
        ++commands_completed;
        if (auto *epoch = epochs.find(record.epoch_generation))
          ++epoch->commands_completed;
      }
    }
    queue.erase(std::remove_if(queue.begin(), queue.end(),
                               [&](std::size_t index) {
                                 return submissions.at(index).persistent &&
                                        submissions.at(index).status == SubmissionState::Completed;
                               }),
                queue.end());
  }

  void check_independent_admission(const detail::CommandAccess &candidate, bool persistent) {
    if (!persistent || !config.persistent_require_independent_commands)
      return;
    observe_persistent();
    if (detail::independent_batch(std::span(&candidate, 1)) !=
        detail::BatchAccessResult::Independent)
      throw std::invalid_argument("Invalid independent command access metadata");
    std::size_t active = 0;
    for (auto index : queue) {
      const auto &record = submissions.at(index);
      // Failed-but-unsettled commands still own their buffers.
      if (!record.references_held)
        continue;
      std::array pair{record.accesses, candidate};
      if (detail::independent_batch(pair) != detail::BatchAccessResult::Independent)
        throw std::invalid_argument("Independent command conflicts with active buffer access");
      ++active;
    }
    if (active >= 8)
      throw std::length_error("Independent command window is full");
  }

  void require_memory_ops_available() const {
    const auto state = dispatcher_state();
    if (state == DispatcherState::Starting || state == DispatcherState::Active ||
        state == DispatcherState::Draining || state == DispatcherState::Failed)
      throw std::logic_error("Memory operations require the persistent dispatcher to be stopped");
  }

  void require_transfers_confirmed() const {
    if (transfer_unconfirmed)
      throw std::logic_error("A prior CUDA buffer transfer has unconfirmed completion; synchronize "
                             "or shut down to recover");
  }

  void recover_or_drain_dispatcher() {
    if (!host_ring) {
      if (dispatcher_state() == DispatcherState::Failed)
        set_epoch_state(EpochState::Retired);
      return;
    }
    if (!epochs.current() || epochs.current()->generation != ring_epoch_generation)
      throw std::logic_error("Persistent ring is not owned by the current epoch");
    if (dispatcher_state() == DispatcherState::Failed) {
      // Failed can originate in wait(), before any drain request was published.
      system_store(host_ring->stop, 1);
#ifdef CUDMGKRNL_TESTING
      if (testing::consume(testing::Fault::RecoverySync))
        throw std::runtime_error(
            "Injected recovery synchronization failure; kernel exit unconfirmed");
#endif
      const auto sync = cudaStreamSynchronize(stream);
      if (sync != cudaSuccess)
        throw cuda_failure(
            "Persistent dispatcher recovery synchronization (kernel exit unconfirmed)", sync);
      observe_persistent();
      if (system_load(host_ring->kernel_state) != 2) {
        const auto published = system_load(host_ring->published);
        const auto completed = system_load(host_ring->completed);
        if (published != completed || !queue.empty())
          throw std::runtime_error("Dispatcher stream retired without settling published commands");
        release_concurrent_storage();
        check_cuda("Persistent command ring release", cudaFreeHost(host_ring));
        host_ring = nullptr;
        device_ring = nullptr;
        ring_epoch_generation = 0;
        set_epoch_state(EpochState::Retired);
        return;
      }
    }
    drain_dispatcher();
  }

  void drain_dispatcher() {
    if (!host_ring) {
      const auto state = dispatcher_state();
      if (state == DispatcherState::Active || state == DispatcherState::Starting ||
          state == DispatcherState::Draining)
        throw std::logic_error("Persistent dispatcher state has no command ring");
      return;
    }
    if (!epochs.current() || epochs.current()->generation != ring_epoch_generation)
      throw std::logic_error("Persistent ring is not owned by the current epoch");
    if (dispatcher_state() == DispatcherState::Active)
      set_epoch_state(EpochState::Draining);
#ifdef CUDMGKRNL_TESTING
    testing::checkpoint(testing::Point::DrainLocked);
#endif
    system_store(host_ring->stop, 1);
#ifdef CUDMGKRNL_TESTING
    testing::checkpoint(testing::Point::DrainStopPublished);
    if (testing::consume(testing::Fault::DrainTimeout)) {
      fail_epoch("Injected drain timeout; GPU resources retained");
      throw std::runtime_error("Injected drain timeout; GPU resources retained");
    }
    if (testing::consume(testing::Fault::DrainQuery)) {
      fail_epoch("Injected stream query failure during drain; kernel exit unconfirmed");
      throw std::runtime_error(
          "Injected stream query failure during drain; kernel exit unconfirmed");
    }
#endif
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (system_load(host_ring->kernel_state) != 2) {
      const auto query = cudaStreamQuery(stream);
      if (query != cudaSuccess && query != cudaErrorNotReady) {
        fail_epoch(cudaGetErrorString(query));
        throw cuda_failure("Persistent dispatcher stream query (kernel exit unconfirmed)", query);
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        fail_epoch("Timed out waiting for cooperative dispatcher drain; GPU resources retained");
        throw std::runtime_error(
            "Timed out waiting for cooperative dispatcher drain; GPU resources retained");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    const auto sync = cudaStreamSynchronize(stream);
    if (sync != cudaSuccess) {
      fail_epoch(cudaGetErrorString(sync));
      throw cuda_failure("Persistent dispatcher stream synchronization (kernel exit unconfirmed)",
                         sync);
    }
    observe_persistent();
    const auto published = system_load(host_ring->published);
    const auto completed = system_load(host_ring->completed);
    if (published != completed) {
      fail_epoch("Persistent dispatcher exited with unsettled commands");
      throw std::runtime_error("Persistent dispatcher exited with unsettled commands (published=" +
                               std::to_string(published) +
                               ", completed=" + std::to_string(completed) + ")");
    }
    if (queue.size() != 0) {
      fail_epoch("Persistent dispatcher drain left outstanding submissions");
      throw std::runtime_error("Persistent dispatcher drain left outstanding submissions");
    }
#ifdef CUDMGKRNL_TESTING
    if (published != 0) {
      retired_test_observation = snapshot_command_ring(host_ring, published);
      retired_test_observation_valid = true;
    }
    while (system_load(host_ring->test_diagnostic_readers) != 0)
      std::this_thread::sleep_for(std::chrono::microseconds(50));
#endif
    release_concurrent_storage();
    const auto release = cudaFreeHost(host_ring);
    if (release != cudaSuccess) {
      fail_epoch(cudaGetErrorString(release));
      throw cuda_failure("Persistent command ring release", release);
    }
    host_ring = nullptr;
    device_ring = nullptr;
    ring_epoch_generation = 0;
    set_epoch_state(EpochState::Retired);
  }
};

Runtime::Runtime(RuntimeConfig config) : impl_(new Impl(config)) {}

Runtime::~Runtime() noexcept {
  if (!impl_)
    return;
  try {
    shutdown();
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Runtime destructor cleanup failed: %s\n", error.what());
  }
  {
    CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
    if (impl_->host_ring) {
      std::fprintf(stderr, "Runtime destructor retaining CUDA resources because dispatcher exit "
                           "was not confirmed\n");
      impl_ = nullptr;
      return;
    }
    bool has_allocations = false;
    for (const auto &slot : impl_->slots)
      has_allocations = has_allocations || slot.allocation.exists();
    if (impl_->stream || impl_->pool || has_allocations) {
      auto error = cudaSetDevice(impl_->config.device_id);
      if (error != cudaSuccess) {
        std::fprintf(stderr, "Runtime destructor could not select CUDA device: %s\n",
                     cudaGetErrorString(error));
      } else {
        bool drained = true;
        if (impl_->stream) {
          error = cudaStreamSynchronize(impl_->stream);
          drained = error == cudaSuccess;
          if (!drained)
            std::fprintf(stderr, "Runtime destructor could not drain stream: %s\n",
                         cudaGetErrorString(error));
        }
        if (drained) {
          bool all_enqueued = true;
          for (auto &slot : impl_->slots) {
            if (!slot.allocation.exists())
              continue;
            try {
              if (!slot.allocation.free_enqueued())
                slot.allocation.enqueue_free();
            } catch (const std::exception &failure) {
              all_enqueued = false;
              std::fprintf(stderr,
                           "Runtime destructor could not enqueue pool allocation release: %s\n",
                           failure.what());
            }
          }
          if (impl_->stream && all_enqueued) {
            error = cudaStreamSynchronize(impl_->stream);
            drained = error == cudaSuccess;
            if (!drained)
              std::fprintf(stderr, "Runtime destructor could not complete pool releases: %s\n",
                           cudaGetErrorString(error));
            if (drained)
              for (auto &slot : impl_->slots)
                slot.allocation.complete_free();
          } else if (!all_enqueued) {
            drained = false;
          }
        }
        if (impl_->pool && drained) {
          error = cudaMemPoolDestroy(impl_->pool);
          if (error != cudaSuccess)
            std::fprintf(stderr, "Runtime destructor could not destroy CUDA pool: %s\n",
                         cudaGetErrorString(error));
          else
            impl_->pool = nullptr;
        }
        if (impl_->stream && drained) {
          error = cudaStreamDestroy(impl_->stream);
          if (error != cudaSuccess)
            std::fprintf(stderr, "Runtime destructor could not destroy CUDA stream: %s\n",
                         cudaGetErrorString(error));
          else
            impl_->stream = nullptr;
        }
      }
    }
  }
  delete impl_;
}

void Runtime::start() {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (impl_->admitted)
    throw std::logic_error("Runtime is already running");
  if (impl_->stopped)
    throw std::logic_error("Runtime cannot be restarted after shutdown");
  if (impl_->stream || impl_->pool)
    throw std::logic_error("Runtime has CUDA resources awaiting cleanup");
  if (impl_->config.submission_capacity == 0)
    throw std::invalid_argument("Submission capacity must be nonzero");
  if (impl_->config.submission_capacity > kMaxSubmissionCapacity)
    throw std::invalid_argument("Submission capacity exceeds the fixed runtime limit");
  if (impl_->config.persistent_concurrent_commands &&
      !impl_->config.persistent_require_independent_commands)
    throw std::invalid_argument("Concurrent dispatch requires independent admission");
  if (impl_->config.persistent_worker_ctas == 0 || impl_->config.persistent_worker_ctas > 1024)
    throw std::invalid_argument("Persistent worker CTA count must be between 1 and 1024");
  if (impl_->config.persistent_idle_sleep_cycles > (1U << 20))
    throw std::invalid_argument("Persistent idle sleep exceeds the bounded device backoff");
  if (impl_->config.persistent_wait_policy != RuntimeConfig::WaitPolicy::FixedSleep50us &&
      impl_->config.persistent_wait_policy != RuntimeConfig::WaitPolicy::Adaptive)
    throw std::invalid_argument("Unknown persistent host wait policy");
  if (impl_->submissions.size() == 0) {
    impl_->submissions.initialize(impl_->config.submission_capacity);
    impl_->queue.reserve(impl_->config.submission_capacity);
  }
  validate_arena_config(impl_->config.arena);
  int count = 0;
  check_cuda("CUDA device discovery", cudaGetDeviceCount(&count));
  if (impl_->config.device_id < 0 || impl_->config.device_id >= count)
    throw std::out_of_range("Configured CUDA device id is unavailable");
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  int pools_supported = 0;
  check_cuda("CUDA memory pool capability query",
             cudaDeviceGetAttribute(&pools_supported, cudaDevAttrMemoryPoolsSupported,
                                    impl_->config.device_id));
  if (!pools_supported)
    throw std::runtime_error("Configured CUDA device does not support memory pools");

  cudaStream_t stream = nullptr;
  check_cuda("CUDA stream creation", cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  impl_->stream = stream;
  cudaMemPoolProps props{};
  props.allocType = cudaMemAllocationTypePinned;
  props.handleTypes = cudaMemHandleTypeNone;
  props.location.type = cudaMemLocationTypeDevice;
  props.location.id = impl_->config.device_id;
  check_cuda("CUDA memory pool creation", cudaMemPoolCreate(&impl_->pool, &props));
  auto threshold = impl_->config.arena.release_threshold_bytes;
  check_cuda("CUDA memory pool release threshold configuration",
             cudaMemPoolSetAttribute(impl_->pool, cudaMemPoolAttrReleaseThreshold, &threshold));
  impl_->admitted = true;
}

void Runtime::synchronize() {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (!impl_->admitted || !impl_->stream)
    throw std::logic_error("Runtime synchronization requires Running state");
  impl_->require_memory_ops_available();
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  const auto completion = cudaStreamSynchronize(impl_->stream);
  if (completion != cudaSuccess) {
    impl_->fail_executing(cudaGetErrorString(completion));
    throw cuda_failure("CUDA stream synchronization", completion);
  }
  impl_->transfer_unconfirmed = false;
  impl_->reap_retired();
  const auto submission_failure = impl_->settle_submissions();
  if (!submission_failure.empty())
    throw std::runtime_error(submission_failure);
}

BufferHandle Runtime::allocate(std::size_t bytes) {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (!impl_->admitted || !impl_->pool)
    throw std::logic_error("Allocation requires Running state and an arena");
  impl_->require_memory_ops_available();
  impl_->require_transfers_confirmed();
  if (bytes == 0)
    throw std::invalid_argument("Zero-byte allocations are not supported");
  if (bytes > std::numeric_limits<std::size_t>::max() - impl_->logical_bytes)
    throw std::overflow_error("Arena logical allocation accounting overflow");
  const auto budget = impl_->config.arena.budget_bytes;
  if (budget != 0 && (impl_->logical_bytes > budget || bytes > budget - impl_->logical_bytes))
    throw std::bad_alloc();
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  std::size_t index = 0;
  while (index < impl_->slots.size() && impl_->slots[index].status != Impl::Status::vacant)
    ++index;
  if (index >= std::numeric_limits<std::uint32_t>::max())
    throw std::overflow_error("Buffer slot space exhausted");
  if (index == impl_->slots.size())
    impl_->slots.emplace_back();
  auto &slot = impl_->slots[index];
  slot.allocation.allocate(impl_->config.device_id, impl_->pool, impl_->stream, bytes);
  slot.size = bytes;
  slot.status = Impl::Status::allocating;
  impl_->logical_bytes += bytes;
  ++impl_->allocation_count;
  // Pool allocation is stream ordered; wait before making the new handle usable.
  check_cuda("CUDA pool allocation readiness", cudaStreamSynchronize(impl_->stream));
  impl_->reap_retired();
  slot.status = Impl::Status::live;
  return BufferHandle(static_cast<std::uint32_t>(index), slot.generation, impl_->identity);
}

void Runtime::release(BufferHandle handle) {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (!impl_->admitted)
    throw std::logic_error("Release requires Running state");
  impl_->require_memory_ops_available();
  impl_->require_transfers_confirmed();
  if (!handle.valid())
    throw std::invalid_argument("Invalid buffer handle");
  if (handle.owner_ != impl_->identity)
    throw std::invalid_argument("Buffer belongs to another runtime");
  if (handle.slot_ >= impl_->slots.size())
    throw std::out_of_range("Unknown buffer slot");
  auto &slot = impl_->slots[handle.slot_];
  if (slot.status != Impl::Status::live || slot.generation != handle.generation_)
    throw std::logic_error("Stale, pending, or retired buffer handle");
  if (slot.in_flight != 0)
    throw std::logic_error("Buffer is referenced by an outstanding submission");
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  check_cuda("CUDA stream drain before release", cudaStreamSynchronize(impl_->stream));
  impl_->reap_retired();
  slot.allocation.enqueue_free();
  slot.status = Impl::Status::retiring;
  impl_->logical_bytes -= slot.size;
  --impl_->allocation_count;
}

void Runtime::upload(BufferHandle handle, const void *source, std::size_t bytes) {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (!impl_->admitted)
    throw std::logic_error("Upload requires Running state");
  impl_->require_memory_ops_available();
  impl_->require_transfers_confirmed();
  if (!handle.valid())
    throw std::invalid_argument("Invalid buffer handle");
  if (handle.owner_ != impl_->identity)
    throw std::invalid_argument("Buffer belongs to another runtime");
  if (handle.slot_ >= impl_->slots.size())
    throw std::out_of_range("Unknown buffer slot");
  auto &slot = impl_->slots[handle.slot_];
  if (slot.status != Impl::Status::live || slot.generation != handle.generation_)
    throw std::logic_error("Stale, pending, or retired buffer handle");
  if (bytes > slot.size)
    throw std::out_of_range("Upload exceeds buffer size");
  if (bytes && !source)
    throw std::invalid_argument("Upload source is null");
  if (!bytes)
    return;
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  check_cuda("CUDA stream drain before upload", cudaStreamSynchronize(impl_->stream));
  impl_->reap_retired();
  check_cuda("CUDA upload enqueue", cudaMemcpyAsync(slot.allocation.data(), source, bytes,
                                                    cudaMemcpyHostToDevice, impl_->stream));
  impl_->transfer_unconfirmed = true;
#ifdef CUDMGKRNL_TESTING
  if (testing::consume(testing::Fault::TransferSync))
    throw std::runtime_error("Injected upload completion unconfirmed; buffer use remains blocked");
#endif
  const auto completion = cudaStreamSynchronize(impl_->stream);
  if (completion != cudaSuccess)
    throw cuda_failure("CUDA upload completion (buffer use remains blocked)", completion);
  impl_->transfer_unconfirmed = false;
}

void Runtime::download(BufferHandle handle, void *destination, std::size_t bytes) {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (!impl_->admitted)
    throw std::logic_error("Download requires Running state");
  impl_->require_memory_ops_available();
  impl_->require_transfers_confirmed();
  if (!handle.valid())
    throw std::invalid_argument("Invalid buffer handle");
  if (handle.owner_ != impl_->identity)
    throw std::invalid_argument("Buffer belongs to another runtime");
  if (handle.slot_ >= impl_->slots.size())
    throw std::out_of_range("Unknown buffer slot");
  auto &slot = impl_->slots[handle.slot_];
  if (slot.status != Impl::Status::live || slot.generation != handle.generation_)
    throw std::logic_error("Stale, pending, or retired buffer handle");
  if (bytes > slot.size)
    throw std::out_of_range("Download exceeds buffer size");
  if (bytes && !destination)
    throw std::invalid_argument("Download destination is null");
  if (!bytes)
    return;
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  check_cuda("CUDA stream drain before download", cudaStreamSynchronize(impl_->stream));
  impl_->reap_retired();
  check_cuda("CUDA download enqueue", cudaMemcpyAsync(destination, slot.allocation.data(), bytes,
                                                      cudaMemcpyDeviceToHost, impl_->stream));
  impl_->transfer_unconfirmed = true;
  const auto completion = cudaStreamSynchronize(impl_->stream);
  if (completion != cudaSuccess)
    throw cuda_failure("CUDA download completion (buffer use remains blocked)", completion);
  impl_->transfer_unconfirmed = false;
}

SubmissionHandle Runtime::submit(const WorkloadDescriptor &workload) {
  return submit_impl(workload, nullptr);
}

SubmissionHandle Runtime::submit(const mapping::MappedWorkloadDescriptor &workload) {
  return submit_mapped_impl(workload, nullptr);
}

SubmissionHandle Runtime::submit(EpochHandle epoch,
                                 const mapping::MappedWorkloadDescriptor &workload) {
  return submit_mapped_impl(workload, &epoch);
}

SubmissionHandle Runtime::submit(EpochHandle epoch, const WorkloadDescriptor &workload) {
  return submit_impl(workload, &epoch);
}

SubmissionHandle Runtime::submit(const mapping::SumFloatDescriptor &workload) {
  return submit_sum_float_impl(workload, nullptr);
}

SubmissionHandle Runtime::submit(EpochHandle epoch, const mapping::SumFloatDescriptor &workload) {
  return submit_sum_float_impl(workload, &epoch);
}

SubmissionHandle Runtime::submit_sum_float_impl(const mapping::SumFloatDescriptor &workload,
                                                const EpochHandle *required_epoch) {
  if (workload.element_count == 0)
    throw std::invalid_argument("SumFloat requires at least one element");
  if (workload.element_count > kMaxAddElements ||
      workload.element_count > std::numeric_limits<std::size_t>::max() / sizeof(float))
    throw std::out_of_range("SumFloat exceeds the bounded element range");
  if (!workload.input.valid() || !workload.output.valid())
    throw std::invalid_argument("SumFloat is missing a buffer handle");
  const auto input_bytes = static_cast<std::size_t>(workload.element_count) * sizeof(float);
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (!impl_->admitted)
    throw std::logic_error("SumFloat submission requires Running state");
  impl_->require_transfers_confirmed();
  if (required_epoch) {
    if (!required_epoch->valid())
      throw std::invalid_argument("Invalid epoch handle");
    if (required_epoch->owner_ != impl_->identity)
      throw std::invalid_argument("Epoch belongs to another runtime");
    const auto *epoch = impl_->epochs.find(required_epoch->generation_);
    if (!epoch)
      throw std::logic_error("Stale or expired epoch handle");
    if (epoch != impl_->epochs.current() || epoch->state != EpochState::Active)
      throw std::logic_error("Epoch is not the active submission authority");
  }
  const auto dispatcher_state = impl_->dispatcher_state();
  if (!required_epoch && (dispatcher_state == DispatcherState::Starting ||
                          dispatcher_state == DispatcherState::Draining ||
                          dispatcher_state == DispatcherState::Failed))
    throw std::logic_error("Persistent dispatcher is not accepting submissions");
  if (required_epoch && dispatcher_state != DispatcherState::Active)
    throw std::logic_error("Epoch is not Active");
  const bool persistent = dispatcher_state == DispatcherState::Active;
  const auto epoch_generation = persistent ? impl_->epochs.current()->generation : 0;
  if (persistent && epoch_generation != impl_->ring_epoch_generation)
    throw std::logic_error("Active epoch does not own the persistent command ring");
  if (impl_->queue.size() >= impl_->config.submission_capacity)
    throw std::length_error("Workload submission queue is full");
  if (persistent &&
      system_load(impl_->host_ring->published) == std::numeric_limits<std::uint32_t>::max())
    throw std::overflow_error(
        "Persistent command sequence exhausted; drain and reactivate dispatcher");
  auto lookup = [&](BufferHandle handle, std::size_t minimum, const char *message) -> Impl::Slot & {
    if (handle.owner_ != impl_->identity)
      throw std::invalid_argument("SumFloat buffer belongs to another runtime");
    if (handle.slot_ >= impl_->slots.size())
      throw std::out_of_range("Unknown SumFloat buffer slot");
    auto &slot = impl_->slots[handle.slot_];
    if (slot.status != Impl::Status::live || slot.generation != handle.generation_ ||
        !slot.allocation.exists() || slot.allocation.free_enqueued())
      throw std::logic_error("SumFloat references a stale or unavailable buffer");
    if (slot.size < minimum)
      throw std::out_of_range(message);
    if (slot.in_flight == std::numeric_limits<std::size_t>::max())
      throw std::overflow_error("Buffer submission reference count overflow");
    return slot;
  };
  auto &input = lookup(workload.input, input_bytes, "SumFloat input is too small");
  auto &output = lookup(workload.output, sizeof(float), "SumFloat output must hold one float");
  if (workload.input.slot_ == workload.output.slot_ &&
      workload.input.generation_ == workload.output.generation_)
    throw std::invalid_argument("SumFloat input and output must not alias");
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  detail::CommandAccess accesses{};
  accesses.count = 2;
  accesses.buffers[0] = {workload.input.owner_, workload.input.slot_, workload.input.generation_,
                         AccessMode::Read};
  accesses.buffers[1] = {workload.output.owner_, workload.output.slot_, workload.output.generation_,
                         AccessMode::Write};
  if (persistent && impl_->config.persistent_require_independent_commands)
    throw std::invalid_argument("Independent command admission does not support reductions");
  impl_->check_independent_admission(accesses, persistent);
  const auto record_index = impl_->submissions.acquire_reusable();
  auto &record = impl_->submissions.at(record_index);
  record.accesses = accesses;
  record.references_held = true;
  record.status = SubmissionState::Submitted;
  record.workload = {};
  record.mapped_workload = {};
  record.mapped = false;
  record.references = {workload.input, workload.output, BufferHandle{}};
  record.reference_count = 2;
  record.error.clear();
  record.persistent = persistent;
  record.epoch_generation = epoch_generation;
  record.persistent_ticket = 0;
  ++input.in_flight;
  ++output.in_flight;
  record.status = SubmissionState::Admitted;
  impl_->queue.push_back(record_index);
  record.status = SubmissionState::Executing;
  if (persistent) {
    const auto ticket = system_load(impl_->host_ring->published) + 1;
    const auto slot_index = (ticket - 1) % impl_->host_ring->capacity;
    detail::DeviceCommand command{};
    command.operation = detail::DeviceOperation::SumFloat;
    command.logical_block_size = 128;
    command.element_count = workload.element_count;
    command.arguments.sum_float = {static_cast<const float *>(input.allocation.data()),
                                   static_cast<float *>(output.allocation.data())};
    impl_->host_ring->commands[slot_index] = command;
    record.persistent_ticket = ticket;
    system_store(impl_->host_ring->published, ticket);
    ++impl_->commands_published;
    ++impl_->epochs.current()->commands_admitted;
  } else {
    detail::launch_sum_float_kernel(
        impl_->stream, static_cast<const float *>(input.allocation.data()),
        static_cast<float *>(output.allocation.data()), workload.element_count);
    const auto launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess) {
      record.status = SubmissionState::Failed;
      record.error = cudaGetErrorString(launch_error);
    }
  }
  return SubmissionHandle(static_cast<std::uint32_t>(record_index), record.generation,
                          impl_->identity, epoch_generation);
}

SubmissionHandle Runtime::submit_impl(const WorkloadDescriptor &workload,
                                      const EpochHandle *required_epoch) {
  const auto required_bytes = validate_workload_shape(workload);
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
#ifdef CUDMGKRNL_TESTING
  testing::checkpoint(testing::Point::SubmitLocked);
#endif
  if (!impl_->admitted)
    throw std::logic_error("Workload submission requires Running state");
  impl_->require_transfers_confirmed();
  if (required_epoch) {
    if (!required_epoch->valid())
      throw std::invalid_argument("Invalid epoch handle");
    if (required_epoch->owner_ != impl_->identity)
      throw std::invalid_argument("Epoch belongs to another runtime");
    const auto *epoch = impl_->epochs.find(required_epoch->generation_);
    if (!epoch)
      throw std::logic_error("Stale or expired epoch handle");
    if (epoch != impl_->epochs.current() || epoch->state != EpochState::Active)
      throw std::logic_error("Epoch is not the active submission authority");
  }
  const auto dispatcher_state = impl_->dispatcher_state();
  if (!required_epoch && (dispatcher_state == DispatcherState::Starting ||
                          dispatcher_state == DispatcherState::Draining ||
                          dispatcher_state == DispatcherState::Failed))
    throw std::logic_error("Persistent dispatcher is not accepting submissions");
  if (required_epoch && dispatcher_state != DispatcherState::Active)
    throw std::logic_error("Epoch is not Active");
  const bool persistent = dispatcher_state == DispatcherState::Active;
  const auto epoch_generation = persistent ? impl_->epochs.current()->generation : 0;
  if (persistent && epoch_generation != impl_->ring_epoch_generation)
    throw std::logic_error("Active epoch does not own the persistent command ring");
  if (impl_->queue.size() >= impl_->config.submission_capacity)
    throw std::length_error("Workload submission queue is full");
  if (persistent &&
      system_load(impl_->host_ring->published) == std::numeric_limits<std::uint32_t>::max())
    throw std::overflow_error(
        "Persistent command sequence exhausted; drain and reactivate dispatcher");

  auto lookup = [&](std::uint32_t index, std::uint32_t generation,
                    std::uint64_t owner) -> Impl::Slot & {
    if (owner != impl_->identity)
      throw std::invalid_argument("Workload buffer belongs to another runtime");
    if (index >= impl_->slots.size())
      throw std::out_of_range("Unknown workload buffer slot");
    auto &slot = impl_->slots[index];
    if (slot.status != Impl::Status::live || slot.generation != generation ||
        !slot.allocation.exists() || slot.allocation.free_enqueued())
      throw std::logic_error("Workload references a stale or unavailable buffer");
    if (slot.size < required_bytes)
      throw std::out_of_range("Workload exceeds buffer size");
    if (slot.in_flight == std::numeric_limits<std::size_t>::max())
      throw std::overflow_error("Buffer submission reference count overflow");
    return slot;
  };
  if (workload.output.owner_ != impl_->identity || workload.input_a.owner_ != impl_->identity ||
      workload.input_b.owner_ != impl_->identity)
    throw std::invalid_argument("Workload contains a foreign-runtime buffer");
  if ((workload.output.slot_ == workload.input_a.slot_ &&
       workload.output.generation_ == workload.input_a.generation_) ||
      (workload.output.slot_ == workload.input_b.slot_ &&
       workload.output.generation_ == workload.input_b.generation_))
    throw std::invalid_argument("AddFloat output must not alias an input");
  auto &input_a =
      lookup(workload.input_a.slot_, workload.input_a.generation_, workload.input_a.owner_);
  auto &input_b =
      lookup(workload.input_b.slot_, workload.input_b.generation_, workload.input_b.owner_);
  auto &output = lookup(workload.output.slot_, workload.output.generation_, workload.output.owner_);
  const bool inputs_alias = workload.input_a.slot_ == workload.input_b.slot_ &&
                            workload.input_a.generation_ == workload.input_b.generation_;
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));

  detail::CommandAccess accesses{};
  accesses.count = 3;
  accesses.buffers[0] = {workload.input_a.owner_, workload.input_a.slot_,
                         workload.input_a.generation_, AccessMode::Read};
  accesses.buffers[1] = {workload.input_b.owner_, workload.input_b.slot_,
                         workload.input_b.generation_, AccessMode::Read};
  accesses.buffers[2] = {workload.output.owner_, workload.output.slot_, workload.output.generation_,
                         AccessMode::Write};
  impl_->check_independent_admission(accesses, persistent);
  const auto record_index = impl_->submissions.acquire_reusable();
  auto &record = impl_->submissions.at(record_index);
  record.accesses = accesses;
  record.references_held = true;
  record.status = SubmissionState::Submitted;
  record.workload = workload;
  record.references =
      inputs_alias
          ? std::array<BufferHandle, detail::SubmissionRecord::reference_capacity>{workload.input_a,
                                                                                   workload.output}
          : std::array<BufferHandle, detail::SubmissionRecord::reference_capacity>{
                workload.input_a, workload.input_b, workload.output};
  record.reference_count = static_cast<std::uint8_t>(inputs_alias ? 2 : 3);
  record.mapped = false;
  record.error.clear();
  record.persistent = persistent;
  record.epoch_generation = epoch_generation;
  record.persistent_ticket = 0;
  ++input_a.in_flight;
  if (!inputs_alias)
    ++input_b.in_flight;
  ++output.in_flight;
  record.status = SubmissionState::Admitted;
  impl_->queue.push_back(record_index);

  auto &a = impl_->slots[workload.input_a.slot_];
  auto &b = impl_->slots[workload.input_b.slot_];
  auto &out = impl_->slots[workload.output.slot_];
  record.status = SubmissionState::Executing;
  if (persistent) {
    const auto ticket = system_load(impl_->host_ring->published) + 1;
    const auto slot_index = (ticket - 1) % impl_->host_ring->capacity;
    detail::DeviceCommand command{};
    command.operation = detail::DeviceOperation::AddFloat;
    command.logical_block_size = 128;
    command.element_count = workload.element_count;
    command.arguments.add_float = {static_cast<const float *>(a.allocation.data()),
                                   static_cast<const float *>(b.allocation.data()),
                                   static_cast<float *>(out.allocation.data())};
    impl_->host_ring->commands[slot_index] = command;
    record.persistent_ticket = ticket;
    system_store(impl_->host_ring->published, ticket);
    ++impl_->commands_published;
    ++impl_->epochs.current()->commands_admitted;
  } else {
    detail::launch_add_kernel(impl_->stream, static_cast<const float *>(a.allocation.data()),
                              static_cast<const float *>(b.allocation.data()),
                              static_cast<float *>(out.allocation.data()), workload.element_count);
    const auto launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess) {
      record.status = SubmissionState::Failed;
      record.error = cudaGetErrorString(launch_error);
    }
  }
  return SubmissionHandle(static_cast<std::uint32_t>(record_index), record.generation,
                          impl_->identity, epoch_generation);
}

SubmissionHandle Runtime::submit_mapped_impl(const mapping::MappedWorkloadDescriptor &workload,
                                             const EpochHandle *required_epoch) {
  if (workload.scope != mapping::ExecutionScope::Independent)
    throw std::invalid_argument("Persistent mapped execution supports only Independent scope");
  if (workload.operation != mapping::Operation::Saxpy &&
      workload.operation != mapping::Operation::ClampedAffine)
    throw std::invalid_argument("Unsupported mapped operation");
  if (!workload.geometry.valid())
    throw std::invalid_argument("Mapped logical geometry must have positive work and block sizes");
  if (workload.geometry.work_items > kMaxAddElements ||
      workload.geometry.work_items > std::numeric_limits<std::size_t>::max() / sizeof(float))
    throw std::out_of_range("Mapped workload exceeds the bounded element range");
  if (!workload.input.valid() || !workload.output.valid())
    throw std::invalid_argument("Mapped workload is missing a buffer handle");
  if (workload.operation == mapping::Operation::Saxpy) {
    if (!std::isfinite(workload.alpha))
      throw std::invalid_argument("SAXPY alpha must be finite");
  } else if (!std::isfinite(workload.scale) || !std::isfinite(workload.bias) ||
             !std::isfinite(workload.lower) || !std::isfinite(workload.upper) ||
             workload.lower > workload.upper) {
    throw std::invalid_argument("Clamped affine arguments must be finite and ordered");
  }
  const auto required_bytes =
      static_cast<std::size_t>(workload.geometry.work_items) * sizeof(float);
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
#ifdef CUDMGKRNL_TESTING
  testing::checkpoint(testing::Point::SubmitLocked);
#endif
  if (!impl_->admitted)
    throw std::logic_error("Mapped workload submission requires Running state");
  impl_->require_transfers_confirmed();
  if (required_epoch) {
    if (!required_epoch->valid())
      throw std::invalid_argument("Invalid epoch handle");
    if (required_epoch->owner_ != impl_->identity)
      throw std::invalid_argument("Epoch belongs to another runtime");
    const auto *epoch = impl_->epochs.find(required_epoch->generation_);
    if (!epoch)
      throw std::logic_error("Stale or expired epoch handle");
    if (epoch != impl_->epochs.current() || epoch->state != EpochState::Active)
      throw std::logic_error("Epoch is not the active submission authority");
  }
  const auto dispatcher_state = impl_->dispatcher_state();
  if (!required_epoch && (dispatcher_state == DispatcherState::Starting ||
                          dispatcher_state == DispatcherState::Draining ||
                          dispatcher_state == DispatcherState::Failed))
    throw std::logic_error("Persistent dispatcher is not accepting submissions");
  if (required_epoch && dispatcher_state != DispatcherState::Active)
    throw std::logic_error("Epoch is not Active");
  const bool persistent = dispatcher_state == DispatcherState::Active;
  const auto epoch_generation = persistent ? impl_->epochs.current()->generation : 0;
  if (persistent && epoch_generation != impl_->ring_epoch_generation)
    throw std::logic_error("Active epoch does not own the persistent command ring");
  if (impl_->queue.size() >= impl_->config.submission_capacity)
    throw std::length_error("Workload submission queue is full");
  if (persistent &&
      system_load(impl_->host_ring->published) == std::numeric_limits<std::uint32_t>::max())
    throw std::overflow_error(
        "Persistent command sequence exhausted; drain and reactivate dispatcher");
  auto lookup = [&](BufferHandle handle) -> Impl::Slot & {
    if (handle.owner_ != impl_->identity)
      throw std::invalid_argument("Mapped workload buffer belongs to another runtime");
    if (handle.slot_ >= impl_->slots.size())
      throw std::out_of_range("Unknown mapped workload buffer slot");
    auto &slot = impl_->slots[handle.slot_];
    if (slot.status != Impl::Status::live || slot.generation != handle.generation_ ||
        !slot.allocation.exists() || slot.allocation.free_enqueued())
      throw std::logic_error("Mapped workload references a stale or unavailable buffer");
    if (slot.size < required_bytes)
      throw std::out_of_range("Mapped workload exceeds buffer size");
    if (slot.in_flight == std::numeric_limits<std::size_t>::max())
      throw std::overflow_error("Buffer submission reference count overflow");
    return slot;
  };
  auto &input = lookup(workload.input);
  auto &output = lookup(workload.output);
  const bool aliases = workload.input.slot_ == workload.output.slot_ &&
                       workload.input.generation_ == workload.output.generation_;
  if (aliases && workload.operation == mapping::Operation::ClampedAffine)
    throw std::invalid_argument("Clamped affine output must not alias its input");
  if (aliases && input.in_flight == std::numeric_limits<std::size_t>::max())
    throw std::overflow_error("Buffer submission reference count overflow");
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));

  detail::CommandAccess accesses{};
  if (aliases) {
    accesses.count = 1;
    accesses.buffers[0] = {workload.output.owner_, workload.output.slot_,
                           workload.output.generation_, AccessMode::ReadWrite};
  } else {
    accesses.count = 2;
    accesses.buffers[0] = {workload.input.owner_, workload.input.slot_, workload.input.generation_,
                           AccessMode::Read};
    accesses.buffers[1] = {workload.output.owner_, workload.output.slot_,
                           workload.output.generation_,
                           (workload.operation == mapping::Operation::Saxpy ? AccessMode::ReadWrite
                                                                            : AccessMode::Write)};
  }
  impl_->check_independent_admission(accesses, persistent);
  const auto record_index = impl_->submissions.acquire_reusable();
  auto &record = impl_->submissions.at(record_index);
  record.accesses = accesses;
  record.references_held = true;
  record.status = SubmissionState::Submitted;
  record.workload = {};
  record.mapped_workload = workload;
  record.mapped = true;
  record.references = {workload.input, workload.output, BufferHandle{}};
  record.reference_count = aliases ? 1 : 2;
  record.error.clear();
  record.persistent = persistent;
  record.epoch_generation = epoch_generation;
  record.persistent_ticket = 0;
  ++input.in_flight;
  if (!aliases)
    ++output.in_flight;
  record.status = SubmissionState::Admitted;
  impl_->queue.push_back(record_index);

  detail::DeviceCommand command{};
  command.operation = workload.operation == mapping::Operation::Saxpy
                          ? detail::DeviceOperation::Saxpy
                          : detail::DeviceOperation::ClampedAffine;
  command.logical_block_size = workload.geometry.logical_block_size;
  command.element_count = workload.geometry.work_items;
  if (workload.operation == mapping::Operation::Saxpy)
    command.arguments.saxpy = {static_cast<const float *>(input.allocation.data()),
                               static_cast<float *>(output.allocation.data()), workload.alpha};
  else
    command.arguments.clamped_affine = {static_cast<const float *>(input.allocation.data()),
                                        static_cast<float *>(output.allocation.data()),
                                        workload.scale,
                                        workload.bias,
                                        workload.lower,
                                        workload.upper};
  record.status = SubmissionState::Executing;
  if (persistent) {
    const auto ticket = system_load(impl_->host_ring->published) + 1;
    const auto slot_index = (ticket - 1) % impl_->host_ring->capacity;
    impl_->host_ring->commands[slot_index] = command;
    record.persistent_ticket = ticket;
    system_store(impl_->host_ring->published, ticket);
    ++impl_->commands_published;
    ++impl_->epochs.current()->commands_admitted;
  } else {
    detail::launch_mapped_kernel(impl_->stream, command);
    const auto launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess) {
      record.status = SubmissionState::Failed;
      record.error = cudaGetErrorString(launch_error);
    }
  }
  return SubmissionHandle(static_cast<std::uint32_t>(record_index), record.generation,
                          impl_->identity, epoch_generation);
}

SubmissionHandle Runtime::submit_kernel_impl(
    const void *registration_key, std::uint64_t work_items, std::uint32_t logical_block_size,
    const BufferHandle *handles, const std::size_t *element_sizes, const AccessMode *access_modes,
    std::size_t binding_count, const void *host_arguments, std::size_t argument_size,
    std::size_t argument_alignment, KernelLaunchFunction launch, KernelEntryResolver resolve_entry,
    KernelArgumentPacker pack_arguments) {
  constexpr std::uint64_t threads = 128;
  constexpr std::uint64_t max_grid_x = 0x7fffffffULL;
  if (work_items == 0 || logical_block_size == 0)
    throw std::invalid_argument("Registered kernel geometry must be positive");
  const auto blocks = work_items / threads + (work_items % threads != 0);
  if (blocks > max_grid_x)
    throw std::out_of_range("Registered kernel exceeds the bounded CUDA grid size");
  if (!handles || !element_sizes || !access_modes || binding_count == 0 ||
      binding_count > detail::SubmissionRecord::reference_capacity)
    throw std::invalid_argument("Registered kernels require one to eight buffer bindings");
  if (!host_arguments || !launch || !resolve_entry || !pack_arguments)
    throw std::invalid_argument("Registered kernel is missing its typed argument adapter");
  if (argument_size == 0 || argument_size > 128 || argument_alignment == 0 ||
      argument_alignment > 16 || (argument_alignment & (argument_alignment - 1)) != 0)
    throw std::invalid_argument("Registered kernel argument payload violates its bounded ABI");

  std::array<std::size_t, detail::SubmissionRecord::reference_capacity> required_bytes{};
  for (std::size_t i = 0; i < binding_count; ++i) {
    if (element_sizes[i] == 0 ||
        (access_modes[i] != AccessMode::Read && access_modes[i] != AccessMode::Write &&
         access_modes[i] != AccessMode::ReadWrite))
      throw std::invalid_argument("Registered kernel has an invalid buffer binding");
    if (work_items > std::numeric_limits<std::size_t>::max() / element_sizes[i])
      throw std::overflow_error("Registered kernel buffer extent overflow");
    required_bytes[i] = static_cast<std::size_t>(work_items) * element_sizes[i];
  }

  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (!impl_->admitted)
    throw std::logic_error("Registered kernel submission requires Running state");
  impl_->require_transfers_confirmed();
  const auto dispatcher_state = impl_->dispatcher_state();
  if (dispatcher_state == DispatcherState::Starting ||
      dispatcher_state == DispatcherState::Draining || dispatcher_state == DispatcherState::Failed)
    throw std::logic_error("Persistent dispatcher is not accepting registered kernels");
  const bool persistent = dispatcher_state == DispatcherState::Active;
  const auto epoch_generation = persistent ? impl_->epochs.current()->generation : 0;
  if (persistent && epoch_generation != impl_->ring_epoch_generation)
    throw std::logic_error("Active epoch does not own the persistent command ring");
  if (impl_->queue.size() >= impl_->config.submission_capacity)
    throw std::length_error("Workload submission queue is full");
  if (persistent &&
      system_load(impl_->host_ring->published) == std::numeric_limits<std::uint32_t>::max())
    throw std::overflow_error(
        "Persistent command sequence exhausted; drain and reactivate dispatcher");
  detail::IndependentDeviceEntry resident_entry = nullptr;
  if (persistent) {
    for (std::size_t i = 0; i < impl_->kernel_registration_count; ++i) {
      const auto &registration = impl_->kernel_registrations[i];
      if (registration.key == registration_key) {
        resident_entry = registration.entry;
        break;
      }
    }
    if (!resident_entry)
      throw std::logic_error("Registered kernel must be prepared before the active epoch");
  }

  std::array<Impl::Slot *, detail::SubmissionRecord::reference_capacity> slots{};
  std::array<BufferHandle, detail::SubmissionRecord::reference_capacity> references{};
  std::array<void *, detail::SubmissionRecord::reference_capacity> resolved{};
  detail::CommandAccess accesses{};
  accesses.count = static_cast<unsigned>(binding_count);
  std::size_t reference_count = 0;
  for (std::size_t i = 0; i < binding_count; ++i) {
    const auto handle = handles[i];
    if (!handle.valid())
      throw std::invalid_argument("Registered kernel has an invalid buffer handle");
    if (handle.owner_ != impl_->identity)
      throw std::invalid_argument("Registered kernel buffer belongs to another runtime");
    if (handle.slot_ >= impl_->slots.size())
      throw std::out_of_range("Unknown registered kernel buffer slot");
    auto &slot = impl_->slots[handle.slot_];
    if (slot.status != Impl::Status::live || slot.generation != handle.generation_ ||
        !slot.allocation.exists() || slot.allocation.free_enqueued())
      throw std::logic_error("Registered kernel references a stale or unavailable buffer");
    if (slot.size < required_bytes[i])
      throw std::out_of_range("Registered kernel buffer is too small for its logical extent");

    accesses.buffers[i] = {handle.owner_, handle.slot_, handle.generation_, access_modes[i]};
    std::size_t prior = 0;
    for (; prior < i; ++prior) {
      const auto earlier = handles[prior];
      const bool same = earlier.slot_ == handle.slot_ && earlier.generation_ == handle.generation_;
      if (!same)
        continue;
      const auto writes = [](AccessMode mode) {
        return mode == AccessMode::Write || mode == AccessMode::ReadWrite;
      };
      if (writes(access_modes[prior]) || writes(access_modes[i]))
        throw std::invalid_argument("Registered kernel write bindings must not alias");
      break;
    }
    if (prior != i) {
      resolved[i] = resolved[prior];
      continue;
    }
    if (slot.in_flight == std::numeric_limits<std::size_t>::max())
      throw std::overflow_error("Buffer submission reference count overflow");
    slots[reference_count] = &slot;
    references[reference_count] = handle;
    resolved[i] = slot.allocation.data();
    ++reference_count;
  }

  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  detail::DeviceCommand resident_command{};
  if (persistent) {
    resident_command.operation = detail::DeviceOperation::RegisteredIndependent;
    resident_command.logical_block_size = logical_block_size;
    resident_command.element_count = work_items;
    resident_command.arguments.independent.entry = resident_entry;
    pack_arguments(host_arguments, resolved.data(), resident_command.arguments.independent.payload);
  }
  impl_->check_independent_admission(accesses, persistent);
  const auto record_index = impl_->submissions.acquire_reusable();
  auto &record = impl_->submissions.at(record_index);
  record.accesses = accesses;
  record.references_held = false;
  record.status = SubmissionState::Submitted;
  record.workload = {};
  record.mapped_workload = {};
  record.mapped = false;
  record.references = references;
  record.reference_count = 0;
  record.error.clear();
  record.persistent = persistent;
  record.epoch_generation = epoch_generation;
  record.persistent_ticket = 0;
  // All handles, extents, aliases, queue capacity, record availability, and
  // counter overflow have been checked before the first pin is acquired. Keep
  // the acquired prefix in the record so every exception rolls it back through
  // the same Runtime-owned release path.
  try {
    for (std::size_t i = 0; i < reference_count; ++i) {
      ++slots[i]->in_flight;
      record.references_held = true;
      ++record.reference_count;
#ifdef CUDMGKRNL_TESTING
      testing::checkpoint(testing::Point::RegisteredReferenceAcquired);
#endif
    }
    record.status = SubmissionState::Admitted;
    impl_->queue.push_back(record_index);
  } catch (...) {
    impl_->release_references(record);
    record.status = SubmissionState::Cancelled;
    throw;
  }
  record.status = SubmissionState::Executing;

  if (persistent) {
    const auto ticket = system_load(impl_->host_ring->published) + 1;
    const auto slot_index = (ticket - 1) % impl_->host_ring->capacity;
    impl_->host_ring->commands[slot_index] = resident_command;
    record.persistent_ticket = ticket;
    system_store(impl_->host_ring->published, ticket);
    ++impl_->commands_published;
    ++impl_->epochs.current()->commands_admitted;
    return SubmissionHandle(static_cast<std::uint32_t>(record_index), record.generation,
                            impl_->identity, epoch_generation);
  }

  const auto launch_error =
      static_cast<cudaError_t>(launch(reinterpret_cast<void *>(impl_->stream), host_arguments,
                                      resolved.data(), work_items, logical_block_size));
  if (launch_error != cudaSuccess) {
    record.status = SubmissionState::Failed;
    record.error = cudaGetErrorString(launch_error);
  }
  return SubmissionHandle(static_cast<std::uint32_t>(record_index), record.generation,
                          impl_->identity);
}

void Runtime::register_kernel_impl(const void *registration_key, KernelEntryResolver resolve_entry,
                                   std::size_t entry_size) {
  if (!registration_key || !resolve_entry || entry_size != sizeof(detail::IndependentDeviceEntry))
    throw std::invalid_argument("Registered kernel entry metadata is invalid");
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (!impl_->admitted)
    throw std::logic_error("Kernel registration requires Running state");
  impl_->require_transfers_confirmed();
  const auto state = impl_->dispatcher_state();
  if (state == DispatcherState::Active || state == DispatcherState::Starting ||
      state == DispatcherState::Draining || state == DispatcherState::Failed)
    throw std::logic_error("Kernel registration requires the persistent dispatcher to be stopped");
  for (std::size_t i = 0; i < impl_->kernel_registration_count; ++i)
    if (impl_->kernel_registrations[i].key == registration_key)
      return;
  if (impl_->kernel_registration_count == Impl::kernel_registration_capacity)
    throw std::length_error("Runtime kernel registration capacity is full");
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  detail::IndependentDeviceEntry entry = nullptr;
  const auto error =
      static_cast<cudaError_t>(resolve_entry(impl_->config.device_id, &entry, sizeof(entry)));
  if (error != cudaSuccess)
    throw cuda_failure("Registered kernel device entrypoint resolution", error);
  if (!entry)
    throw std::invalid_argument("Registered kernel device entrypoint is null");
  impl_->kernel_registrations[impl_->kernel_registration_count++] = {registration_key, entry};
}

SubmissionState Runtime::status(SubmissionHandle handle) const {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  const_cast<Impl *>(impl_)->observe_persistent();
  if (!handle.valid())
    throw std::invalid_argument("Invalid submission handle");
  if (handle.owner_ != impl_->identity)
    throw std::invalid_argument("Submission belongs to another runtime");
  if (handle.slot_ >= impl_->submissions.size())
    throw std::out_of_range("Unknown submission slot");
  const auto &record =
      impl_->submissions.validate(handle.slot_, handle.generation_, handle.epoch_generation_);
  return record.status;
}

void Runtime::wait(SubmissionHandle handle) {
#ifdef CUDMGKRNL_DIAGNOSTICS
  const auto wait_call_entry = detail::ObservationController::Clock::now();
#endif
  auto lock = lock_runtime_mutex(impl_->mutex);
#ifdef CUDMGKRNL_DIAGNOSTICS
  DiagnosticMutexHoldTimer mutex_hold_timer;
#endif
#ifdef CUDMGKRNL_TESTING
  testing::checkpoint(testing::Point::WaitLocked);
#endif
  if (!handle.valid())
    throw std::invalid_argument("Invalid submission handle");
  if (handle.owner_ != impl_->identity)
    throw std::invalid_argument("Submission belongs to another runtime");
  if (handle.slot_ >= impl_->submissions.size())
    throw std::out_of_range("Unknown submission slot");
  auto observation =
      impl_->submissions.observe(handle.slot_, handle.generation_, handle.epoch_generation_);
  auto &requested =
      impl_->submissions.validate(handle.slot_, handle.generation_, handle.epoch_generation_);
#ifdef CUDMGKRNL_TESTING
  if (requested.persistent && requested.status == SubmissionState::Executing &&
      testing::consume(testing::Fault::WaitTimeout))
    throw std::runtime_error(
        "Timed out waiting for persistent command completion; resources remain pinned");
  if (requested.persistent && requested.status == SubmissionState::Executing &&
      testing::consume(testing::Fault::WaitQuery)) {
    impl_->fail_epoch("Injected stream query failure during wait; completion unconfirmed");
    throw std::runtime_error("Injected stream query failure during wait; completion unconfirmed");
  }
#endif
#if defined(CUDMGKRNL_DIAGNOSTICS) || defined(CUDMGKRNL_TESTING)
  const auto wait_start = detail::ObservationController::Clock::now();
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
  const auto submission_to_wait_ns = diagnostic_next_wait_age_ns;
  diagnostic_next_wait_age_ns = 0;
  const auto append_observation_trace = [&](std::size_t bucket, std::uint8_t before,
                                            std::uint8_t after, bool visible,
                                            std::chrono::steady_clock::time_point observed_at) {
    if (!impl_->wait_trace_enabled)
      return std::numeric_limits<std::size_t>::max();
    if (impl_->wait_trace_count == impl_->wait_trace.size()) {
      ++impl_->wait_trace_dropped;
      return std::numeric_limits<std::size_t>::max();
    }
    const auto index = impl_->wait_trace_count++;
    auto &entry = impl_->wait_trace[index];
    entry = {};
    entry.wait_sequence = ++impl_->wait_trace_sequence;
    entry.epoch_generation = requested.epoch_generation;
    entry.record_generation = requested.generation;
    entry.submission_to_wait_ns = submission_to_wait_ns;
    entry.elapsed_wait_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(observed_at - wait_call_entry)
            .count());
    entry.predictor_elapsed_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(observed_at - wait_start).count());
    entry.ticket = requested.persistent_ticket;
    entry.bucket = static_cast<std::uint8_t>(bucket);
    entry.counter_before = before;
    entry.counter_after = after;
    entry.completion_visible = visible;
    entry.cold_start = impl_->observation_controller.stats().predictor_updates <= 1;
    return index;
  };
  auto previous_observation_end = std::chrono::steady_clock::time_point{};
  auto previous_sleep_end = std::chrono::steady_clock::time_point{};
  auto last_trace_index = std::numeric_limits<std::size_t>::max();
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
  const auto first_observation_start = impl_->wait_trace_enabled
                                           ? detail::ObservationController::Clock::now()
                                           : detail::ObservationController::Clock::time_point{};
  const auto first_counters_before = impl_->wait_trace_enabled
                                         ? impl_->observation_controller.counters()
                                         : std::array<std::uint8_t, 4>{};
#endif
  impl_->observe_persistent();
#if defined(CUDMGKRNL_DIAGNOSTICS) || defined(CUDMGKRNL_TESTING)
  const auto first_observation_end = detail::ObservationController::Clock::now();
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
  const auto first_bucket =
      detail::ObservationController::bucket(first_observation_end - wait_start);
  const auto first_counter_before = first_counters_before[first_bucket];
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
  const auto first_update_start = impl_->wait_trace_enabled
                                      ? detail::ObservationController::Clock::now()
                                      : detail::ObservationController::Clock::time_point{};
#endif
#if defined(CUDMGKRNL_DIAGNOSTICS) || defined(CUDMGKRNL_TESTING)
  if (requested.persistent)
    impl_->observation_controller.observed(impl_->observation_policy,
                                           first_observation_end - wait_start,
                                           requested.status == SubmissionState::Completed);
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
  const auto first_update_end = impl_->wait_trace_enabled
                                    ? detail::ObservationController::Clock::now()
                                    : detail::ObservationController::Clock::time_point{};
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
  if (requested.persistent) {
    const auto first_counter_after = impl_->observation_controller.counter(first_bucket);
    last_trace_index = append_observation_trace(
        first_bucket, first_counter_before, first_counter_after,
        requested.status == SubmissionState::Completed, first_observation_start);
    if (last_trace_index != std::numeric_limits<std::size_t>::max()) {
      impl_->wait_trace[last_trace_index].inter_observation_ns = 0;
      impl_->wait_trace[last_trace_index].predictor_decision_ns =
          static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         first_update_end - first_update_start)
                                         .count());
    }
    previous_observation_end = first_observation_end;
  }
#endif
  if (requested.status == SubmissionState::Completed) {
#ifdef CUDMGKRNL_DIAGNOSTICS
    if (last_trace_index != std::numeric_limits<std::size_t>::max())
      impl_->wait_trace[last_trace_index].completion_to_return_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              detail::ObservationController::Clock::now() - first_observation_end)
              .count());
#endif
    return;
  }
  if (requested.status == SubmissionState::Cancelled)
    throw std::logic_error("Submission was cancelled during shutdown");
  if (!requested.references_held && requested.status == SubmissionState::Failed)
    throw std::runtime_error(requested.error);
  if (!impl_->stream)
    throw std::logic_error("Submission has no live runtime stream");

  if (requested.persistent) {
    check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    detail::AdaptiveSchedule adaptive_schedule;
    while (requested.status == SubmissionState::Executing) {
#ifdef CUDMGKRNL_DIAGNOSTICS
      const auto observation_start = impl_->wait_trace_enabled
                                         ? detail::ObservationController::Clock::now()
                                         : detail::ObservationController::Clock::time_point{};
      const auto observation_counters_before = impl_->wait_trace_enabled
                                                   ? impl_->observation_controller.counters()
                                                   : std::array<std::uint8_t, 4>{};
#endif
      impl_->observe_persistent();
#if defined(CUDMGKRNL_DIAGNOSTICS) || defined(CUDMGKRNL_TESTING)
      const auto now = detail::ObservationController::Clock::now();
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
      const auto observation_bucket = detail::ObservationController::bucket(now - wait_start);
      const auto observation_counter_before = observation_counters_before[observation_bucket];
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
      const auto update_start = impl_->wait_trace_enabled
                                    ? detail::ObservationController::Clock::now()
                                    : detail::ObservationController::Clock::time_point{};
#endif
#if defined(CUDMGKRNL_DIAGNOSTICS) || defined(CUDMGKRNL_TESTING)
      impl_->observation_controller.observed(impl_->observation_policy, now - wait_start,
                                             requested.status == SubmissionState::Completed);
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
      const auto update_end = impl_->wait_trace_enabled
                                  ? detail::ObservationController::Clock::now()
                                  : detail::ObservationController::Clock::time_point{};
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
      auto observation_trace_index = std::numeric_limits<std::size_t>::max();
      if (requested.persistent) {
        const auto counter_after = impl_->observation_controller.counter(observation_bucket);
        observation_trace_index = append_observation_trace(
            observation_bucket, observation_counter_before, counter_after,
            requested.status == SubmissionState::Completed, observation_start);
        if (observation_trace_index != std::numeric_limits<std::size_t>::max()) {
          auto &trace = impl_->wait_trace[observation_trace_index];
          trace.predictor_decision_ns = static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(update_end - update_start)
                  .count());
          if (previous_observation_end != std::chrono::steady_clock::time_point{})
            trace.inter_observation_ns =
                static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               observation_start - previous_observation_end)
                                               .count());
          if (previous_sleep_end != std::chrono::steady_clock::time_point{})
            trace.wake_to_observation_ns =
                static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               observation_start - previous_sleep_end)
                                               .count());
        }
        last_trace_index = observation_trace_index;
      }
      previous_observation_end = now;
#endif
      if (requested.status != SubmissionState::Executing)
        break;
      const auto query = cudaStreamQuery(impl_->stream);
      if (query != cudaSuccess && query != cudaErrorNotReady) {
        impl_->fail_epoch(cudaGetErrorString(query));
        throw cuda_failure("Persistent workload stream query (completion unconfirmed)", query);
      }
      if (std::chrono::steady_clock::now() >= deadline)
        throw std::runtime_error(
            "Timed out waiting for persistent command completion; resources remain pinned");
      ++impl_->host_wait_poll_iterations;
#if defined(CUDMGKRNL_DIAGNOSTICS) || defined(CUDMGKRNL_TESTING)
      auto policy = impl_->observation_policy;
      if (policy == detail::ObservationPolicy::Fixed &&
          impl_->config.persistent_wait_policy == RuntimeConfig::WaitPolicy::Adaptive)
        policy = detail::ObservationPolicy::Adaptive;
#ifdef CUDMGKRNL_DIAGNOSTICS
      const auto predictor_work_start = impl_->wait_trace_enabled
                                            ? detail::ObservationController::Clock::now()
                                            : detail::ObservationController::Clock::time_point{};
#endif
      const auto delay =
          impl_->observation_controller.next_delay(policy, now - wait_start, adaptive_schedule);
#ifdef CUDMGKRNL_DIAGNOSTICS
      const auto predictor_work_end = impl_->wait_trace_enabled
                                          ? detail::ObservationController::Clock::now()
                                          : detail::ObservationController::Clock::time_point{};
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
      if (policy == detail::ObservationPolicy::Predictive &&
          observation_trace_index != std::numeric_limits<std::size_t>::max()) {
        auto &trace = impl_->wait_trace[observation_trace_index];
        trace.recommended_delay_us = static_cast<std::uint32_t>(delay.count());
        trace.decision_made = true;
        trace.counter_after = impl_->observation_controller.counter(observation_bucket);
        trace.cold_start = impl_->observation_controller.stats().predictor_updates <= 2;
        trace.fallback = trace.counter_after == 0;
        trace.predictor_decision_ns +=
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           predictor_work_end - predictor_work_start)
                                           .count());
      }
#endif

#else
      auto delay = detail::AdaptiveSchedule::fixed_delay();
      if (impl_->config.persistent_wait_policy == RuntimeConfig::WaitPolicy::Adaptive) {
        delay = adaptive_schedule.next_delay();
      }
#endif
      // The observation pins this record generation. All record, ring, stream and
      // retirement access stays under the mutex; only cadence runs outside it.
#ifdef CUDMGKRNL_DIAGNOSTICS
      mutex_hold_timer.pause();
#endif
      lock.unlock();
#ifdef CUDMGKRNL_TESTING
      testing::checkpoint(testing::Point::WaitUnlocked);
#endif
      const auto requested_sleep = std::chrono::steady_clock::now();
      if (delay.count() != 0)
        std::this_thread::sleep_for(delay);
      const auto sleep_end = std::chrono::steady_clock::now();
      const auto observed_sleep = delay.count() != 0 ? sleep_end - requested_sleep
                                                     : std::chrono::steady_clock::duration::zero();
      lock = lock_runtime_mutex(impl_->mutex);
#ifdef CUDMGKRNL_DIAGNOSTICS
      mutex_hold_timer.resume();
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
      if (observation_trace_index != std::numeric_limits<std::size_t>::max()) {
        auto &trace = impl_->wait_trace[observation_trace_index];
        trace.requested_sleep_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(delay).count());
        trace.actual_sleep_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(observed_sleep).count());
      }
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
      previous_sleep_end = delay.count() != 0 ? sleep_end : std::chrono::steady_clock::time_point{};
#endif
      impl_->host_wait_requested_sleep_ns += static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(delay).count());
      impl_->host_wait_observed_sleep_ns += static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(observed_sleep).count());
    }
    if (requested.status == SubmissionState::Failed)
      throw std::runtime_error(requested.error);
    if (requested.status == SubmissionState::Cancelled)
      throw std::logic_error("Submission was cancelled during shutdown");
#ifdef CUDMGKRNL_DIAGNOSTICS
    if (last_trace_index != std::numeric_limits<std::size_t>::max() &&
        impl_->wait_trace[last_trace_index].completion_visible)
      impl_->wait_trace[last_trace_index].completion_to_return_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              detail::ObservationController::Clock::now() - previous_observation_end)
              .count());
#endif
    return;
  }

  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  const auto completion = cudaStreamSynchronize(impl_->stream);
  if (completion != cudaSuccess) {
    impl_->fail_executing(cudaGetErrorString(completion));
    throw cuda_failure("CUDA workload completion", completion);
  }
  impl_->transfer_unconfirmed = false;
  const auto failed = impl_->settle_submissions();
  if (requested.status == SubmissionState::Failed)
    throw std::runtime_error(requested.error);
  if (!failed.empty())
    throw std::runtime_error(failed);
}

EpochHandle Runtime::begin_epoch() {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (!impl_->admitted || !impl_->stream)
    throw std::logic_error("Epoch creation requires Running state");
  impl_->require_transfers_confirmed();
  if (impl_->host_ring ||
      (impl_->epochs.current() && impl_->epochs.current()->state != EpochState::Retired))
    throw std::logic_error("Previous epoch is active or requires explicit recovery and retirement");
  if (!impl_->queue.empty())
    throw std::logic_error("Epoch creation requires all submissions to be settled");
  const auto generation = impl_->epochs.reserve_starting().generation;
#if defined(CUDMGKRNL_DIAGNOSTICS) || defined(CUDMGKRNL_TESTING)
  impl_->observation_controller.reset();
#endif
#ifdef CUDMGKRNL_TESTING
  impl_->retired_test_observation_valid = false;
  testing::checkpoint(testing::Point::BeginReserved);
#endif
  void *host_memory = nullptr;
  bool launch_attempted = false;
  try {
    check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
    int mapping_supported = 0;
    check_cuda("Mapped host memory capability query",
               cudaDeviceGetAttribute(&mapping_supported, cudaDevAttrCanMapHostMemory,
                                      impl_->config.device_id));
    if (!mapping_supported)
      throw std::runtime_error("Persistent dispatcher requires mapped host memory support");
    check_cuda("CUDA stream drain before dispatcher activation",
               cudaStreamSynchronize(impl_->stream));
    const auto failure = impl_->settle_submissions();
    if (!failure.empty())
      throw std::runtime_error(failure);
#ifdef CUDMGKRNL_TESTING
    if (testing::consume(testing::Fault::HostAlloc))
      throw std::runtime_error("Injected mapped host allocation failure");
#endif
    check_cuda("Persistent command ring allocation",
               cudaHostAlloc(&host_memory, sizeof(detail::PersistentCommandRing),
                             cudaHostAllocMapped | cudaHostAllocPortable));
    impl_->host_ring = new (host_memory) detail::PersistentCommandRing{};
    impl_->host_ring->capacity = static_cast<std::uint32_t>(impl_->config.submission_capacity);
    impl_->host_ring->idle_sleep_cycles = impl_->config.persistent_idle_sleep_cycles;
#ifdef CUDMGKRNL_DIAGNOSTICS
    impl_->host_ring->diagnostic_epoch = generation;
    impl_->host_ring->diagnostic_enabled = impl_->diagnostics_enabled ? 1U : 0U;
#endif
    impl_->ring_epoch_generation = generation;
    void *device_memory = nullptr;
#ifdef CUDMGKRNL_TESTING
    if (testing::consume(testing::Fault::DeviceMap))
      throw std::runtime_error("Injected mapped device pointer failure");
#endif
    check_cuda("Persistent command ring device mapping",
               cudaHostGetDevicePointer(&device_memory, host_memory, 0));
    impl_->device_ring = static_cast<detail::PersistentCommandRing *>(device_memory);
#ifdef CUDMGKRNL_TESTING
    if (testing::consume(testing::Fault::HoldExitOnLaunch))
      system_store(impl_->host_ring->test_hold_exit, 1);
#endif
    if (impl_->config.persistent_concurrent_commands)
      check_cuda("Concurrent dispatcher storage allocation",
                 detail::allocate_concurrent_dispatcher(&impl_->concurrent_storage, impl_->stream,
                                                        impl_->pool));
    launch_attempted = true;
#ifdef CUDMGKRNL_TESTING
    if (testing::consume(testing::Fault::LaunchBeforeExecution))
      throw std::runtime_error("Injected launch rejection before kernel execution");
#endif
    check_cuda("Persistent dispatcher cooperative launch",
               detail::launch_persistent_dispatcher(impl_->device_ring, impl_->stream,
                                                    impl_->config.persistent_worker_ctas,
                                                    impl_->concurrent_storage, generation));
    ++impl_->kernel_launch_count;

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
#ifdef CUDMGKRNL_TESTING
    if (testing::consume(testing::Fault::StartupTimeout))
      throw std::runtime_error("Injected startup confirmation timeout; GPU resources retained");
    if (testing::consume(testing::Fault::StartupQuery))
      throw std::runtime_error("Injected startup stream query failure; kernel exit unconfirmed");
#endif
    while (system_load(impl_->host_ring->kernel_state) != 1) {
      const auto query = cudaStreamQuery(impl_->stream);
      if (query != cudaSuccess && query != cudaErrorNotReady)
        throw cuda_failure("Persistent dispatcher startup", query);
      if (std::chrono::steady_clock::now() >= deadline)
        throw std::runtime_error("Timed out waiting for persistent dispatcher startup");
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    impl_->set_epoch_state(EpochState::Active);
  } catch (const std::exception &error) {
    impl_->fail_epoch(error.what());
    if (launch_attempted) {
      // A timeout or launch error is not proof the device stopped using this mapping.
      if (impl_->host_ring)
        system_store(impl_->host_ring->stop, 1);
    } else {
      impl_->release_concurrent_storage();
      if (impl_->host_ring) {
        const auto freed = cudaFreeHost(impl_->host_ring);
        if (freed == cudaSuccess)
          impl_->host_ring = nullptr;
      }
      if (!impl_->host_ring) {
        impl_->device_ring = nullptr;
        impl_->ring_epoch_generation = 0;
      }
    }
    throw;
  } catch (...) {
    impl_->fail_epoch("Non-standard exception during epoch startup");
    if (launch_attempted && impl_->host_ring)
      system_store(impl_->host_ring->stop, 1);
    else if (impl_->host_ring) {
      impl_->release_concurrent_storage();
      if (cudaFreeHost(impl_->host_ring) != cudaSuccess)
        throw;
      impl_->host_ring = nullptr;
      impl_->device_ring = nullptr;
      impl_->ring_epoch_generation = 0;
    }
    throw;
  }
  return EpochHandle(generation, impl_->identity);
}

void Runtime::activate_persistent_dispatcher() {
  (void)begin_epoch();
}

EpochHandle Runtime::current_epoch() const {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  const auto *epoch = impl_->epochs.current();
  return epoch ? EpochHandle(epoch->generation, impl_->identity) : EpochHandle{};
}

EpochStatus Runtime::epoch_status(EpochHandle handle) const {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (!handle.valid())
    throw std::invalid_argument("Invalid epoch handle");
  if (handle.owner_ != impl_->identity)
    throw std::invalid_argument("Epoch belongs to another runtime");
  const auto *epoch = impl_->epochs.find(handle.generation_);
  if (!epoch)
    throw std::logic_error("Stale or expired epoch handle");
  EpochStatus result{};
  result.handle = handle;
  result.state = epoch->state;
  result.commands_admitted = epoch->commands_admitted;
  result.commands_completed = epoch->commands_completed;
  result.failure = epoch->failure;
  for (const auto index : impl_->queue) {
    const auto &record = impl_->submissions.at(index);
    if (record.epoch_generation == handle.generation_ && record.references_held)
      ++result.commands_outstanding;
  }
  return result;
}

void Runtime::drain_epoch(EpochHandle handle) {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (!handle.valid())
    throw std::invalid_argument("Invalid epoch handle");
  if (handle.owner_ != impl_->identity)
    throw std::invalid_argument("Epoch belongs to another runtime");
  auto *epoch = impl_->epochs.find(handle.generation_);
  if (!epoch)
    throw std::logic_error("Stale or expired epoch handle");
  if (epoch->state == EpochState::Retired)
    return;
  if (epoch != impl_->epochs.current())
    throw std::logic_error("Only the current epoch can be recovered or drained");
  if (!impl_->stream)
    throw std::logic_error("Persistent dispatcher has no runtime stream");
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
#ifdef CUDMGKRNL_TESTING
  testing::checkpoint(testing::Point::DrainLocked);
#endif
  impl_->recover_or_drain_dispatcher();
}

void Runtime::drain_persistent_dispatcher() {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  const auto *epoch = impl_->epochs.current();
  if (!epoch || epoch->state == EpochState::Retired)
    return;
  if (!impl_->stream)
    throw std::logic_error("Persistent dispatcher has no runtime stream");
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
#ifdef CUDMGKRNL_TESTING
  testing::checkpoint(testing::Point::DrainLocked);
#endif
  impl_->recover_or_drain_dispatcher();
}

DispatcherStats Runtime::dispatcher_stats() const {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  const_cast<Impl *>(impl_)->observe_persistent();
  DispatcherStats result{};
  result.state = impl_->dispatcher_state();
  if (const auto *epoch = impl_->epochs.current())
    result.epoch_generation = epoch->generation;
  result.commands_published = impl_->commands_published;
  result.commands_completed = impl_->commands_completed;
  result.kernel_launch_count = impl_->kernel_launch_count;
  result.host_wait_poll_iterations = impl_->host_wait_poll_iterations;
  result.host_wait_requested_sleep_ns = impl_->host_wait_requested_sleep_ns;
  result.host_wait_observed_sleep_ns = impl_->host_wait_observed_sleep_ns;
  result.outstanding_commands = static_cast<std::size_t>(
      std::count_if(impl_->queue.begin(), impl_->queue.end(), [&](std::size_t index) {
        return impl_->submissions.at(index).persistent &&
               impl_->submissions.at(index).status == SubmissionState::Executing;
      }));
  return result;
}

ArenaStats Runtime::arena_stats() const {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (!impl_->admitted || !impl_->pool)
    throw std::logic_error("Arena statistics require Running state");
  impl_->require_transfers_confirmed();
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  ArenaStats result{};
  check_cuda("CUDA pool reserved current query",
             cudaMemPoolGetAttribute(impl_->pool, cudaMemPoolAttrReservedMemCurrent,
                                     &result.reserved_current_bytes));
  check_cuda("CUDA pool reserved high watermark query",
             cudaMemPoolGetAttribute(impl_->pool, cudaMemPoolAttrReservedMemHigh,
                                     &result.reserved_high_bytes));
  check_cuda("CUDA pool used current query",
             cudaMemPoolGetAttribute(impl_->pool, cudaMemPoolAttrUsedMemCurrent,
                                     &result.used_current_bytes));
  check_cuda(
      "CUDA pool used high watermark query",
      cudaMemPoolGetAttribute(impl_->pool, cudaMemPoolAttrUsedMemHigh, &result.used_high_bytes));
  result.logical_live_bytes = impl_->logical_bytes;
  result.logical_budget_bytes = impl_->config.arena.budget_bytes;
  result.live_allocation_count = impl_->allocation_count;
  return result;
}

void Runtime::shutdown() {
  CUDMGKRNL_RUNTIME_LOCK(impl_->mutex);
  if (impl_->stopped)
    return;
  impl_->admitted = false;
  if (!impl_->stream) {
    if (impl_->pool) {
      check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
      check_cuda("CUDA memory pool destruction", cudaMemPoolDestroy(impl_->pool));
      impl_->pool = nullptr;
    }
    impl_->stopped = true;
    return;
  }
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  const auto dispatcher_state = impl_->dispatcher_state();
  if (impl_->host_ring || dispatcher_state == DispatcherState::Failed ||
      dispatcher_state == DispatcherState::Active)
    impl_->recover_or_drain_dispatcher();
  const auto completion = cudaStreamSynchronize(impl_->stream);
  if (completion != cudaSuccess) {
    impl_->fail_executing(cudaGetErrorString(completion));
    throw cuda_failure("CUDA stream drain", completion);
  }
  impl_->transfer_unconfirmed = false;
  for (const auto index : impl_->queue) {
    auto &record = impl_->submissions.at(index);
    if (record.status == SubmissionState::Admitted)
      record.status = SubmissionState::Cancelled;
    if (record.status == SubmissionState::Executing)
      record.status = SubmissionState::Completed;
    impl_->release_references(record);
  }
  impl_->queue.clear();
  impl_->reap_retired();
  for (auto &slot : impl_->slots) {
    if (!slot.allocation.exists() || slot.allocation.free_enqueued())
      continue;
    slot.allocation.enqueue_free();
    slot.status = Impl::Status::retiring;
  }
  check_cuda("CUDA pool allocation release drain", cudaStreamSynchronize(impl_->stream));
  for (auto &slot : impl_->slots) {
    if (!slot.allocation.exists())
      continue;
    slot.allocation.complete_free();
    slot.size = 0;
    slot.status = Impl::Status::exhausted;
  }
  impl_->logical_bytes = 0;
  impl_->allocation_count = 0;
  if (impl_->pool) {
    check_cuda("CUDA memory pool destruction", cudaMemPoolDestroy(impl_->pool));
    impl_->pool = nullptr;
  }
  check_cuda("CUDA stream release", cudaStreamDestroy(impl_->stream));
  impl_->stream = nullptr;
  impl_->stopped = true;
}

bool Runtime::is_running() const noexcept {
  return impl_->admitted;
}
int Runtime::device_id() const noexcept {
  return impl_->config.device_id;
}

namespace detail {
#ifdef CUDMGKRNL_TESTING
void launch_runtime_buffer_probe(Runtime &runtime, BufferHandle input, BufferHandle output,
                                 std::size_t count) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  if (!runtime.impl_->admitted || !runtime.impl_->stream)
    throw std::logic_error("Runtime probe requires Running state");
  runtime.impl_->require_memory_ops_available();
  runtime.impl_->require_transfers_confirmed();
  auto find = [&](std::uint32_t index, std::uint32_t generation,
                  std::uint64_t owner) -> Runtime::Impl::Slot & {
    if (owner != runtime.impl_->identity)
      throw std::invalid_argument("Buffer belongs to another runtime");
    if (index >= runtime.impl_->slots.size())
      throw std::out_of_range("Unknown buffer slot");
    auto &slot = runtime.impl_->slots[index];
    if (slot.status != Runtime::Impl::Status::live || slot.generation != generation)
      throw std::logic_error("Stale or retired buffer handle");
    return slot;
  };
  if (!input.valid() || !output.valid())
    throw std::invalid_argument("Invalid buffer handle");
  auto &in = find(input.slot_, input.generation_, input.owner_);
  auto &out = find(output.slot_, output.generation_, output.owner_);
  if (count > in.size / sizeof(float) || count > out.size / sizeof(float))
    throw std::out_of_range("Probe exceeds buffer size");
  check_cuda("CUDA device selection", cudaSetDevice(runtime.impl_->config.device_id));
  launch_probe_kernel(runtime.impl_->stream, static_cast<const float *>(in.allocation.data()),
                      static_cast<float *>(out.allocation.data()), count);
  check_cuda("Runtime probe kernel launch", cudaGetLastError());
}
namespace testing {
void use_predictive_observation(Runtime &runtime) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  if (runtime.impl_->host_ring)
    throw std::logic_error("Test observation policy must be selected before epoch activation");
  runtime.impl_->observation_policy = ObservationPolicy::Predictive;
  runtime.impl_->observation_controller.reset();
}

void hold_kernel_exit(Runtime &runtime) {
  auto *ring = runtime.impl_->host_ring;
  if (!ring)
    throw std::logic_error("Test exit hold requires an active dispatcher");
  system_store(ring->test_release_exit, 0);
  system_store(ring->test_hold_exit, 1);
}
void release_kernel_exit(Runtime &runtime) {
  auto *ring = runtime.impl_->host_ring;
  if (!ring)
    throw std::logic_error("Test exit release requires a retained dispatcher ring");
  system_store(ring->test_release_exit, 1);
  system_store(ring->test_hold_exit, 0);
}
bool wait_for_kernel_exit_hold(Runtime &runtime, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  auto *ring = runtime.impl_->host_ring;
  while (ring && system_load(ring->test_exit_waiting) == 0) {
    if (std::chrono::steady_clock::now() >= deadline)
      return false;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  return ring != nullptr;
}
void hold_kernel_command(Runtime &runtime) {
  auto *ring = runtime.impl_->host_ring;
  if (!ring)
    throw std::logic_error("Test command hold requires an active dispatcher");
  system_store(ring->test_release_command, 0);
  system_store(ring->test_hold_command, 1);
}
void release_kernel_command(Runtime &runtime) {
  auto *ring = runtime.impl_->host_ring;
  if (!ring)
    throw std::logic_error("Test command release requires a retained dispatcher ring");
  system_store(ring->test_release_command, 1);
  system_store(ring->test_hold_command, 0);
}
bool wait_for_kernel_command_hold(Runtime &runtime, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  auto *ring = runtime.impl_->host_ring;
  while (ring && system_load(ring->test_command_waiting) == 0) {
    if (std::chrono::steady_clock::now() >= deadline)
      return false;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  return ring != nullptr;
}
bool wait_for_published_commands_to_complete(Runtime &runtime, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  auto *ring = runtime.impl_->host_ring;
  if (!ring)
    return false;
  const auto target = system_load(ring->published);
  while (system_load(ring->completed) < target) {
    if (std::chrono::steady_clock::now() >= deadline)
      return false;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  return true;
}
void hold_resident_worker(Runtime &runtime, std::uint32_t cta) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  auto *ring = runtime.impl_->host_ring;
  if (!ring || cta >= runtime.impl_->config.persistent_worker_ctas)
    throw std::out_of_range("Test resident worker CTA is unavailable");
  ring->test_worker_cta = cta;
  ring->test_worker_hold_phase = 0;
  system_store(ring->test_worker_waiting, 0);
  system_store(ring->test_release_worker, 0);
  system_store(ring->test_hold_worker, 1);
}
void hold_resident_worker_after_partial(Runtime &runtime, std::uint32_t cta) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  auto *ring = runtime.impl_->host_ring;
  if (!ring || cta >= runtime.impl_->config.persistent_worker_ctas)
    throw std::out_of_range("Test resident worker CTA is unavailable");
  ring->test_worker_cta = cta;
  ring->test_worker_hold_phase = 1;
  system_store(ring->test_worker_waiting, 0);
  system_store(ring->test_release_worker, 0);
  system_store(ring->test_hold_worker, 1);
}
void release_resident_worker(Runtime &runtime) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  if (!runtime.impl_->host_ring)
    throw std::logic_error("Test worker release requires a retained command ring");
  system_store(runtime.impl_->host_ring->test_release_worker, 1);
  system_store(runtime.impl_->host_ring->test_hold_worker, 0);
}
bool wait_for_resident_worker_hold(Runtime &runtime, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  for (;;) {
    {
      CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
      if (!runtime.impl_->host_ring)
        return false;
      if (system_load(runtime.impl_->host_ring->test_worker_waiting) != 0)
        return true;
    }
    if (std::chrono::steady_clock::now() >= deadline)
      return false;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

bool concurrent_execution_observed(Runtime &runtime, std::uint32_t ticket) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  return ticket && runtime.impl_->host_ring &&
         system_load(runtime.impl_->host_ring->test_concurrent_executed[(ticket - 1) % 8]) ==
             ticket;
}
bool persistent_ring_live(Runtime &runtime) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  return runtime.impl_->host_ring != nullptr;
}
std::uint32_t reduction_finalized_ticket(Runtime &runtime) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  if (!runtime.impl_->host_ring)
    throw std::logic_error("Reduction finalization trace requires a live ring");
  return system_load(runtime.impl_->host_ring->test_sum_finalized_ticket);
}
void arm_command_observation(Runtime &runtime, std::uint32_t logical_index) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  auto *ring = runtime.impl_->host_ring;
  if (!ring)
    throw std::logic_error("Command observation requires an active dispatcher");
  if (runtime.impl_->config.persistent_worker_ctas > detail::kTestObservationMaxCtas)
    throw std::out_of_range("Command observation exceeds its bounded eight-CTA trace");
  if (system_load(ring->published) != system_load(ring->completed))
    throw std::logic_error("Command observation must be armed with no outstanding command");
  if (system_load(ring->test_observation_enabled) != 0)
    throw std::logic_error("Command observation is one-shot for each epoch");
  system_store(ring->test_observed_index, logical_index);
  system_store(ring->test_observation_enabled, 1);
}

CommandObservation read_command_observation(Runtime &runtime, std::uint32_t ticket) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  auto *ring = runtime.impl_->host_ring;
  if (ring)
    return snapshot_command_ring(ring, ticket);
  if (runtime.impl_->retired_test_observation_valid &&
      runtime.impl_->retired_test_observation.host.ticket == ticket)
    return runtime.impl_->retired_test_observation;
  throw std::logic_error("No live or retired command observation is available");
}
CommandObservationLease lease_command_observation(Runtime &runtime, std::uint32_t ticket) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  auto *ring = runtime.impl_->host_ring;
  if (!ring)
    throw std::logic_error("Diagnostic observation lease requires a live dispatcher");
  if (ticket == 0 || ticket > system_load(ring->published))
    throw std::out_of_range("Diagnostic observation ticket has not been published");
  if (system_load(ring->test_diagnostic_readers) != 0)
    throw std::logic_error("A diagnostic observation lease is already active");
  system_store(ring->test_diagnostic_readers, 1);
  return {ring, ticket};
}
CommandObservation read_command_observation(const CommandObservationLease &lease) {
  auto *ring = static_cast<detail::PersistentCommandRing *>(lease.ring);
  if (!ring)
    throw std::logic_error("Diagnostic observation lease is empty");
  return snapshot_command_ring(ring, lease.ticket);
}
void release_command_observation(CommandObservationLease &lease) {
  auto *ring = static_cast<detail::PersistentCommandRing *>(lease.ring);
  if (!ring)
    return;
  system_store(ring->test_diagnostic_readers, 0);
  lease.ring = nullptr;
  lease.ticket = 0;
}
void set_next_epoch_generation(Runtime &runtime, std::uint64_t generation) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  if (generation == 0)
    throw std::invalid_argument("Epoch generation zero is reserved");
  if (runtime.impl_->host_ring || (runtime.impl_->epochs.current() &&
                                   runtime.impl_->epochs.current()->state != EpochState::Retired))
    throw std::logic_error("Epoch generation can only be adjusted without a live epoch");
  if (runtime.impl_->epochs.current() && generation <= runtime.impl_->epochs.current()->generation)
    throw std::logic_error("Epoch generation override must not reuse an identity");
  runtime.impl_->epochs.set_next_generation(generation);
}
} // namespace testing
#endif
#ifdef CUDMGKRNL_DIAGNOSTICS
namespace diagnostics {
void enable(Runtime &runtime, bool enabled) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  if (!runtime.impl_->admitted)
    throw std::logic_error("Diagnostic mode requires a running Runtime");
  if (runtime.impl_->host_ring)
    throw std::logic_error("Diagnostic mode must be selected before epoch activation");
  runtime.impl_->diagnostics_enabled = enabled;
}

void set_wait_policy(Runtime &runtime, WaitPolicy policy) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  if (!runtime.impl_->admitted || runtime.impl_->host_ring)
    throw std::logic_error("Diagnostic wait policy must be selected before epoch activation");
  switch (policy) {
  case WaitPolicy::Fixed:
    runtime.impl_->observation_policy = ObservationPolicy::Fixed;
    break;
  case WaitPolicy::Adaptive:
    runtime.impl_->observation_policy = ObservationPolicy::Adaptive;
    break;
  case WaitPolicy::Predictive:
    runtime.impl_->observation_policy = ObservationPolicy::Predictive;
    break;
  case WaitPolicy::DisabledControl:
    runtime.impl_->observation_policy = ObservationPolicy::DisabledControl;
    break;
  }
  runtime.impl_->observation_controller.reset();
}

void reset_wait_predictor(Runtime &runtime) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  if (!runtime.impl_->queue.empty())
    throw std::logic_error("Diagnostic predictor reset requires settled submissions");
  runtime.impl_->observation_controller.reset();
  diagnostic_mutex_contentions.store(0, std::memory_order_relaxed);
  diagnostic_mutex_acquire_wait_ns.store(0, std::memory_order_relaxed);
  diagnostic_mutex_max_acquire_wait_ns.store(0, std::memory_order_relaxed);
  diagnostic_mutex_hold_ns.store(0, std::memory_order_relaxed);
  diagnostic_mutex_max_hold_ns.store(0, std::memory_order_relaxed);
  diagnostic_mutex_calls.store(0, std::memory_order_relaxed);
  diagnostic_mutex_hold_calls.store(0, std::memory_order_relaxed);
}

WaitMetrics wait_metrics(Runtime &runtime) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  const auto stats = runtime.impl_->observation_controller.stats();
  return {stats.observations,
          stats.hits,
          stats.misses,
          stats.predictor_updates,
          stats.fallback_observations,
          stats.table_hits,
          stats.table_misses,
          diagnostic_mutex_contentions.load(std::memory_order_relaxed),
          diagnostic_mutex_acquire_wait_ns.load(std::memory_order_relaxed),
          diagnostic_mutex_max_acquire_wait_ns.load(std::memory_order_relaxed),
          diagnostic_mutex_hold_ns.load(std::memory_order_relaxed),
          diagnostic_mutex_max_hold_ns.load(std::memory_order_relaxed),
          diagnostic_mutex_calls.load(std::memory_order_relaxed),
          diagnostic_mutex_hold_calls.load(std::memory_order_relaxed),
          runtime.impl_->wait_trace_count,
          runtime.impl_->wait_trace_dropped};
}

void enable_wait_trace(Runtime &runtime, bool enabled) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  if (!runtime.impl_->queue.empty())
    throw std::logic_error("Wait trace configuration requires settled submissions");
  runtime.impl_->wait_trace_count = 0;
  runtime.impl_->wait_trace_dropped = 0;
  runtime.impl_->wait_trace_sequence = 0;
  runtime.impl_->wait_trace_enabled = enabled;
}

std::size_t snapshot_wait_trace(Runtime &runtime, WaitTraceRecord *destination,
                                std::size_t capacity) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  const auto count = std::min(capacity, runtime.impl_->wait_trace_count);
  if (count && !destination)
    throw std::invalid_argument("Wait trace destination is null");
  std::copy_n(runtime.impl_->wait_trace.begin(), count, destination);
  return count;
}

void set_next_wait_submission_age(std::uint64_t age_ns) noexcept {
  diagnostic_next_wait_age_ns = age_ns;
}

std::size_t snapshot(Runtime &runtime, Record *destination, std::size_t capacity) {
  CUDMGKRNL_RUNTIME_LOCK(runtime.impl_->mutex);
  auto *ring = runtime.impl_->host_ring;
  if (!ring)
    throw std::logic_error("Diagnostic snapshot requires an active resident epoch");
  if (ring->diagnostic_enabled == 0)
    throw std::logic_error("Diagnostic record collection is disabled for this epoch");
  runtime.impl_->observe_persistent();
  const auto published = system_load(ring->published);
  if (system_load(ring->completed) != published || !runtime.impl_->queue.empty())
    throw std::logic_error("Diagnostic snapshot requires all published commands to complete");
  const auto count = std::min<std::size_t>(published, detail::kPersistentRingCapacity);
  if (count && (!destination || capacity < count))
    throw std::length_error("Diagnostic destination is smaller than the retained record window");
  const auto first = published - static_cast<std::uint32_t>(count) + 1;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
  for (std::size_t i = 0; i < count; ++i) {
    const auto ticket = first + static_cast<std::uint32_t>(i);
    const auto &source = ring->diagnostic_records[(ticket - 1) % detail::kPersistentRingCapacity];
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> valid(
        const_cast<std::uint32_t &>(source.valid_ticket));
    while (valid.load(cuda::memory_order_acquire) != ticket) {
      if (std::chrono::steady_clock::now() >= deadline)
        throw std::runtime_error("Timed out waiting for a completed diagnostic record");
      std::this_thread::yield();
    }
    destination[i] = {ticket,
                      source.cta_count,
                      source.epoch,
                      source.element_count,
                      {source.device_globaltimer_ns[0], source.device_globaltimer_ns[1],
                       source.device_globaltimer_ns[2], source.device_globaltimer_ns[3],
                       source.device_globaltimer_ns[4], source.device_globaltimer_ns[5]}};
    if (destination[i].epoch != runtime.impl_->ring_epoch_generation)
      throw std::runtime_error("Diagnostic epoch identity mismatch");
  }
  return count;
}
} // namespace diagnostics
#endif
} // namespace detail
} // namespace cudmgkrnl
