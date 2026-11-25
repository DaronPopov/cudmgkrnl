#include "concurrent_dispatcher.cuh"
#include "mapped_operations.cuh"
#include "persistent_dispatcher.hpp"
#include "reduction.cuh"

#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda_runtime.h>

namespace cudmgkrnl::detail {
namespace {
namespace cg = cooperative_groups;

#ifdef CUDMGKRNL_DIAGNOSTICS
__device__ __forceinline__ std::uint64_t diagnostic_globaltimer_ns() {
  std::uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
  return value;
}
#endif

#ifdef CUDMGKRNL_TESTING
__device__ inline void diagnostic_store(std::uint32_t &field, std::uint32_t value) {
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> ref(field);
  ref.store(value, cuda::memory_order_relaxed);
}

__device__ inline std::uint32_t diagnostic_load(std::uint32_t &field) {
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> ref(field);
  return ref.load(cuda::memory_order_acquire);
}

enum TestDispatcherPhase : std::uint32_t {
  kTestPhaseStarting = 1,
  kTestPhaseStarted = 2,
  kTestPhaseSelected = 3,
  kTestPhaseExecuting = 4,
  kTestPhaseBeforeWorkBarrier = 5,
  kTestPhaseWorkBarrierDone = 6,
  kTestPhaseCompletionBarrierDone = 7,
  kTestPhaseExitSelected = 8,
  kTestPhaseBeforeRetirementBarrier = 9,
  kTestPhaseRetired = 10,
};
constexpr std::uint32_t kTestWorkerPhaseBefore = 1;
constexpr std::uint32_t kTestWorkerPhaseAfter = 2;

__device__ inline void observe_cta_progress(PersistentCommandRing *ring, std::uint32_t phase,
                                            std::uint32_t ticket, std::uint32_t consumed,
                                            std::uint32_t dispatch_iteration,
                                            std::uint32_t logical_iteration) {
  if (threadIdx.x != 0 || blockIdx.x >= kTestObservationMaxCtas ||
      diagnostic_load(ring->test_observation_enabled) == 0)
    return;
  auto &progress = ring->test_dispatcher_observation.cta_progress[blockIdx.x];
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> sequence(progress.sequence);
  auto next_sequence = sequence.load(cuda::memory_order_relaxed);
  if (next_sequence & 1U)
    ++next_sequence;
  sequence.store(next_sequence + 1, cuda::memory_order_release);
  diagnostic_store(progress.ticket, ticket);
  diagnostic_store(progress.consumed, consumed);
  diagnostic_store(progress.dispatch_iteration, dispatch_iteration);
  diagnostic_store(progress.logical_iteration, logical_iteration);
  diagnostic_store(progress.phase, phase);
  sequence.store(next_sequence + 2, cuda::memory_order_release);
}

__device__ inline void diagnostic_store_pointer(std::uint32_t &low, std::uint32_t &high,
                                                const void *pointer) {
  const auto value = reinterpret_cast<std::uintptr_t>(pointer);
  diagnostic_store(low, static_cast<std::uint32_t>(value));
  diagnostic_store(high, static_cast<std::uint32_t>(value >> 32));
}

__device__ inline void observe_worker_command(PersistentCommandRing *ring,
                                              const DeviceCommand &command, std::uint32_t ticket,
                                              std::uint64_t logical_index, std::uint32_t slot,
                                              std::uint32_t write_count,
                                              std::uint32_t dispatch_iteration,
                                              std::uint32_t logical_iteration) {
  if (slot >= kTestObservationWorkerSlots)
    return;
  auto &observation = ring->test_worker_observations[slot];
  if (write_count == 1)
    diagnostic_store(observation.ready, 0);
  diagnostic_store(observation.record_sequence, write_count);
  diagnostic_store(observation.execution_phase, kTestWorkerPhaseBefore);
  diagnostic_store(observation.logical_index, static_cast<std::uint32_t>(logical_index));
  diagnostic_store(observation.write_count, write_count);
  diagnostic_store(observation.operation, static_cast<std::uint32_t>(command.operation));
  diagnostic_store(observation.ticket, ticket);
  diagnostic_store(observation.element_count_low,
                   static_cast<std::uint32_t>(command.element_count));
  diagnostic_store(observation.element_count_high,
                   static_cast<std::uint32_t>(command.element_count >> 32));
  diagnostic_store(observation.logical_block_size, command.logical_block_size);
  diagnostic_store(observation.dispatch_iteration, dispatch_iteration);
  diagnostic_store(observation.logical_iteration, logical_iteration);
  diagnostic_store(observation.cta, blockIdx.x);
  diagnostic_store(observation.thread, threadIdx.x);
  if (command.operation == DeviceOperation::Saxpy) {
    const auto &args = command.arguments.saxpy;
    diagnostic_store(observation.alpha_bits, __float_as_uint(args.alpha));
    diagnostic_store_pointer(observation.input_pointer_low, observation.input_pointer_high,
                             args.input);
    diagnostic_store_pointer(observation.output_pointer_low, observation.output_pointer_high,
                             args.output);
    diagnostic_store(observation.input_bits, __float_as_uint(args.input[logical_index]));
    const auto before = __float_as_uint(args.output[logical_index]);
    if (write_count == 1)
      diagnostic_store(observation.first_output_before_bits, before);
    diagnostic_store(observation.last_output_before_bits, before);
  }
}

__device__ inline void observe_worker_result(PersistentCommandRing *ring,
                                             const DeviceCommand &command,
                                             std::uint64_t logical_index, std::uint32_t slot,
                                             std::uint32_t write_count) {
  if (slot >= kTestObservationWorkerSlots || command.operation != DeviceOperation::Saxpy)
    return;
  auto &observation = ring->test_worker_observations[slot];
  const auto after = __float_as_uint(command.arguments.saxpy.output[logical_index]);
  if (write_count == 1)
    diagnostic_store(observation.first_output_after_bits, after);
  diagnostic_store(observation.last_output_after_bits, after);
  diagnostic_store(observation.execution_phase, kTestWorkerPhaseAfter);
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> ready(observation.ready);
  ready.store(1, cuda::memory_order_release);
}
#endif

__global__ void persistent_kernel(PersistentCommandRing *ring) {
  const auto grid = cg::this_grid();
  const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
#ifdef CUDMGKRNL_TESTING
  observe_cta_progress(ring, kTestPhaseStarting, 0, 0, 0, 0);
#endif
  if (leader) {
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> state(ring->kernel_state);
    state.store(1, cuda::memory_order_release);
#ifdef CUDMGKRNL_TESTING
    if (diagnostic_load(ring->test_observation_enabled) != 0)
      diagnostic_store(ring->test_dispatcher_observation.kernel_state, 1);
#endif
  }
  grid.sync();
#ifdef CUDMGKRNL_TESTING
  observe_cta_progress(ring, kTestPhaseStarted, 0, 0, 0, 0);
#endif

  std::uint32_t consumed = 0;
#ifdef CUDMGKRNL_DIAGNOSTICS
  const bool diagnostics_enabled = ring->diagnostic_enabled != 0;
#endif
#ifdef CUDMGKRNL_TESTING
  std::uint32_t diagnostic_dispatch_count = 0;
  std::uint32_t diagnostic_ticket = 0;
  std::uint32_t diagnostic_worker_write_count = 0;
  std::uint32_t diagnostic_dispatch_iteration = 0;
#endif
  for (;;) {
#ifdef CUDMGKRNL_DIAGNOSTICS
    std::uint64_t diagnostic_times[6]{};
#endif
#ifdef CUDMGKRNL_TESTING
    ++diagnostic_dispatch_iteration;
#endif
    if (leader) {
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> published(ring->published);
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> stop(ring->stop);
      auto limit = published.load(cuda::memory_order_acquire);
      const auto stopping = stop.load(cuda::memory_order_acquire) != 0;
      // Recheck publication after observing stop so every earlier host publication drains.
      if (stopping)
        limit = published.load(cuda::memory_order_acquire);
      if (consumed < limit) {
        ring->dispatch_ticket = consumed + 1;
        ring->dispatch_exit = 0;
#ifdef CUDMGKRNL_DIAGNOSTICS
        if (diagnostics_enabled)
          diagnostic_times[0] = diagnostic_globaltimer_ns();
#endif
#ifdef CUDMGKRNL_TESTING
        if (diagnostic_load(ring->test_observation_enabled) != 0) {
          ++diagnostic_dispatch_count;
          diagnostic_store(ring->test_dispatcher_observation.dispatch_count,
                           diagnostic_dispatch_count);
          diagnostic_store(ring->test_dispatcher_observation.dispatch_ticket, consumed + 1);
          diagnostic_store(ring->test_dispatcher_observation.dispatch_exit, 0);
          diagnostic_store(ring->test_dispatcher_observation.published, limit);
          diagnostic_store(ring->test_dispatcher_observation.completed, consumed);
          diagnostic_store(ring->test_dispatcher_observation.stop, stopping ? 1 : 0);
        }
#endif
      } else {
        ring->dispatch_ticket = 0;
        ring->dispatch_exit = stopping ? 1 : 0;
#ifdef CUDMGKRNL_TESTING
        if (stopping && diagnostic_load(ring->test_observation_enabled) != 0) {
          diagnostic_store(ring->test_dispatcher_observation.dispatch_ticket, 0);
          diagnostic_store(ring->test_dispatcher_observation.dispatch_exit, 1);
          diagnostic_store(ring->test_dispatcher_observation.published, limit);
          cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> completed(ring->completed);
          diagnostic_store(ring->test_dispatcher_observation.completed,
                           completed.load(cuda::memory_order_acquire));
          diagnostic_store(ring->test_dispatcher_observation.stop, 1);
          diagnostic_store(ring->test_dispatcher_observation.exit_stage, 1);
        }
#endif
        if (!stopping && ring->idle_sleep_cycles != 0)
          __nanosleep(ring->idle_sleep_cycles);
      }
    }
    grid.sync();
    const auto ticket = ring->dispatch_ticket;
    const auto dispatch_exit = ring->dispatch_exit;
#ifdef CUDMGKRNL_DIAGNOSTICS
    if (leader && ticket != 0 && diagnostics_enabled)
      diagnostic_times[1] = diagnostic_globaltimer_ns();
#endif
#ifdef CUDMGKRNL_TESTING
    observe_cta_progress(ring, kTestPhaseSelected, ticket, consumed, diagnostic_dispatch_iteration,
                         0);
#endif
    if (dispatch_exit != 0) {
#ifdef CUDMGKRNL_TESTING
      if (threadIdx.x == 0 && diagnostic_load(ring->test_observation_enabled) != 0) {
        if (leader)
          diagnostic_store(ring->test_dispatcher_observation.exit_stage, 2);
      }
      observe_cta_progress(ring, kTestPhaseExitSelected, 0, consumed, diagnostic_dispatch_iteration,
                           0);
#endif
#ifdef CUDMGKRNL_TESTING
      if (leader) {
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> hold(ring->test_hold_exit);
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> release(ring->test_release_exit);
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> waiting(ring->test_exit_waiting);
        waiting.store(1, cuda::memory_order_release);
        while (hold.load(cuda::memory_order_acquire) != 0 &&
               release.load(cuda::memory_order_acquire) == 0)
          __nanosleep(1000);
      }
#endif
#ifdef CUDMGKRNL_TESTING
      observe_cta_progress(ring, kTestPhaseBeforeRetirementBarrier, 0, consumed,
                           diagnostic_dispatch_iteration, 0);
#endif
      break;
    }
    if (ticket == 0) {
      // A zero-ticket decision has no work barrier to keep the leader from selecting
      // again. Acknowledge that every CTA consumed this decision before the leader
      // can reuse dispatch_ticket for the next generation.
      grid.sync();
      continue;
    }
    const DeviceCommand command = ring->commands[(ticket - 1) % ring->capacity];
#ifdef CUDMGKRNL_DIAGNOSTICS
    if (leader && diagnostics_enabled)
      diagnostic_times[2] = diagnostic_globaltimer_ns();
#endif
#ifdef CUDMGKRNL_TESTING
    if (leader) {
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> hold(ring->test_hold_command);
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> release(
          ring->test_release_command);
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> waiting(
          ring->test_command_waiting);
      waiting.store(1, cuda::memory_order_release);
      while (hold.load(cuda::memory_order_acquire) != 0 &&
             release.load(cuda::memory_order_acquire) == 0)
        __nanosleep(1000);
    }
    grid.sync();
#endif
#ifdef CUDMGKRNL_TESTING
    observe_cta_progress(ring, kTestPhaseExecuting, ticket, consumed, diagnostic_dispatch_iteration,
                         0);
    std::uint64_t diagnostic_logical_iteration = 0;
#endif
    if (command.operation == DeviceOperation::SumFloat) {
      const auto first = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      const auto reduction_stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
      const auto partial = sum_float_block(command.arguments.sum_float.input, command.element_count,
                                           first, reduction_stride);
#ifdef CUDMGKRNL_TESTING
      if (threadIdx.x == 0 && ring->test_worker_hold_phase == 0) {
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> hold(ring->test_hold_worker);
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> release(
            ring->test_release_worker);
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> waiting(
            ring->test_worker_waiting);
        if (hold.load(cuda::memory_order_acquire) != 0 && ring->test_worker_cta == blockIdx.x) {
          waiting.store(1, cuda::memory_order_release);
          while (release.load(cuda::memory_order_acquire) == 0)
            __nanosleep(1000);
        }
      }
#endif
      if (threadIdx.x == 0) {
        cuda::atomic_ref<double, cuda::thread_scope_system> destination(
            ring->reduction_partials[blockIdx.x]);
        destination.store(partial, cuda::memory_order_release);
      }
#ifdef CUDMGKRNL_TESTING
      if (threadIdx.x == 0 && ring->test_worker_hold_phase == 1) {
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> hold(ring->test_hold_worker);
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> release(
            ring->test_release_worker);
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> waiting(
            ring->test_worker_waiting);
        if (hold.load(cuda::memory_order_acquire) != 0 && ring->test_worker_cta == blockIdx.x) {
          waiting.store(1, cuda::memory_order_release);
          while (release.load(cuda::memory_order_acquire) == 0)
            __nanosleep(1000);
        }
      }
#endif
      // All CTAs publish one partial before the leader reads any contribution.
      grid.sync();
      if (leader) {
        double total = 0.0;
        for (std::uint32_t cta = 0; cta < gridDim.x; ++cta) {
          cuda::atomic_ref<double, cuda::thread_scope_system> source(ring->reduction_partials[cta]);
          total += source.load(cuda::memory_order_acquire);
        }
        command.arguments.sum_float.output[0] = static_cast<float>(total);
#ifdef CUDMGKRNL_TESTING
        diagnostic_store(ring->test_sum_finalized_ticket, ticket);
#endif
      }
    } else {
      const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
      for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           i < command.element_count; i += stride
#ifdef CUDMGKRNL_TESTING
                                      ,
                         ++diagnostic_logical_iteration
#endif
      ) {
#ifdef CUDMGKRNL_TESTING
        std::uint32_t observation_slot = 0;
        bool observation_armed = false;
        if (i == ring->test_observed_index &&
            diagnostic_load(ring->test_observation_enabled) != 0) {
          if (diagnostic_ticket != ticket) {
            diagnostic_ticket = ticket;
            diagnostic_worker_write_count = 0;
          }
          observation_slot = blockIdx.x * kTestObservationThreadsPerCta + threadIdx.x;
          ++diagnostic_worker_write_count;
          observation_armed = observation_slot < kTestObservationWorkerSlots;
          if (observation_armed)
            observe_worker_command(ring, command, ticket, i, observation_slot,
                                   diagnostic_worker_write_count, diagnostic_dispatch_iteration,
                                   static_cast<std::uint32_t>(diagnostic_logical_iteration));
        }
#endif
        execute_device_command(command, i);
#ifdef CUDMGKRNL_TESTING
        if (observation_armed)
          observe_worker_result(ring, command, i, observation_slot, diagnostic_worker_write_count);
#endif
      }
    }
#ifdef CUDMGKRNL_DIAGNOSTICS
    if (leader && diagnostics_enabled)
      diagnostic_times[3] = diagnostic_globaltimer_ns();
#endif
#ifdef CUDMGKRNL_TESTING
    observe_cta_progress(ring, kTestPhaseBeforeWorkBarrier, ticket, consumed,
                         diagnostic_dispatch_iteration,
                         static_cast<std::uint32_t>(diagnostic_logical_iteration));
#endif
#ifdef CUDMGKRNL_TESTING
    if (threadIdx.x == 0) {
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> hold(ring->test_hold_worker);
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> release(ring->test_release_worker);
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> waiting(ring->test_worker_waiting);
      if (hold.load(cuda::memory_order_acquire) != 0 && ring->test_worker_cta == blockIdx.x) {
        waiting.store(1, cuda::memory_order_release);
        while (release.load(cuda::memory_order_acquire) == 0)
          __nanosleep(1000);
      }
    }
#endif
    grid.sync();
#ifdef CUDMGKRNL_DIAGNOSTICS
    if (leader && diagnostics_enabled)
      diagnostic_times[4] = diagnostic_globaltimer_ns();
#endif
#ifdef CUDMGKRNL_TESTING
    observe_cta_progress(ring, kTestPhaseWorkBarrierDone, ticket, consumed,
                         diagnostic_dispatch_iteration,
                         static_cast<std::uint32_t>(diagnostic_logical_iteration));
#endif
    consumed = ticket;
    if (leader) {
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> completed(ring->completed);
      completed.store(consumed, cuda::memory_order_release);
#ifdef CUDMGKRNL_DIAGNOSTICS
      if (diagnostics_enabled)
        diagnostic_times[5] = diagnostic_globaltimer_ns();
#endif
#ifdef CUDMGKRNL_TESTING
      if (diagnostic_load(ring->test_observation_enabled) != 0)
        diagnostic_store(ring->test_dispatcher_observation.completed, consumed);
#endif
    }
    grid.sync();
#ifdef CUDMGKRNL_DIAGNOSTICS
    if (leader && diagnostics_enabled) {
      auto &record = ring->diagnostic_records[(ticket - 1) % kPersistentRingCapacity];
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> valid(record.valid_ticket);
      valid.store(0, cuda::memory_order_relaxed);
      record.cta_count = gridDim.x;
      record.epoch = ring->diagnostic_epoch;
      record.element_count = command.element_count;
      for (std::uint32_t event = 0; event < 6; ++event)
        record.device_globaltimer_ns[event] = diagnostic_times[event];
      valid.store(ticket, cuda::memory_order_release);
    }
#endif
#ifdef CUDMGKRNL_TESTING
    observe_cta_progress(ring, kTestPhaseCompletionBarrierDone, ticket, consumed,
                         diagnostic_dispatch_iteration, 0);
#endif
  }
#ifdef CUDMGKRNL_TESTING
  observe_cta_progress(ring, kTestPhaseBeforeRetirementBarrier, 0, consumed,
                       diagnostic_dispatch_iteration, 0);
#endif
  grid.sync();
#ifdef CUDMGKRNL_TESTING
  observe_cta_progress(ring, kTestPhaseRetired, 0, consumed, diagnostic_dispatch_iteration, 0);
#endif
  if (leader) {
#ifdef CUDMGKRNL_TESTING
    if (diagnostic_load(ring->test_observation_enabled) != 0)
      diagnostic_store(ring->test_dispatcher_observation.exit_stage, 3);
#endif
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> state(ring->kernel_state);
    state.store(2, cuda::memory_order_release);
#ifdef CUDMGKRNL_TESTING
    if (diagnostic_load(ring->test_observation_enabled) != 0)
      diagnostic_store(ring->test_dispatcher_observation.kernel_state, 2);
#endif
  }
}

} // namespace

cudaError_t allocate_concurrent_dispatcher(void **storage, void *stream, void *pool) {
  return cudaMallocFromPoolAsync(storage, sizeof(ConcurrentDispatcherStorage),
                                 static_cast<cudaMemPool_t>(pool),
                                 static_cast<cudaStream_t>(stream));
}
cudaError_t launch_persistent_dispatcher(void *device_ring, void *stream, std::uint32_t worker_ctas,
                                         void *storage, std::uint64_t epoch) {
  if (worker_ctas == 0)
    return cudaErrorInvalidConfiguration;
  int device = 0;
  auto error = cudaGetDevice(&device);
  if (error != cudaSuccess)
    return error;
  int cooperative = 0;
  error = cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device);
  if (error != cudaSuccess)
    return error;
  if (!cooperative)
    return cudaErrorNotSupported;
  const void *entry = storage ? reinterpret_cast<void *>(concurrent_persistent_kernel)
                              : reinterpret_cast<void *>(persistent_kernel);
  const auto grid_ctas = worker_ctas + (storage ? 1U : 0U);
  int active_blocks_per_sm = 0;
  error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks_per_sm, entry, 128, 0);
  if (error != cudaSuccess)
    return error;
  int multiprocessors = 0;
  error = cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
  if (error != cudaSuccess)
    return error;
  const auto max_grid = static_cast<std::uint64_t>(active_blocks_per_sm) * multiprocessors;
  if (grid_ctas > max_grid)
    return cudaErrorCooperativeLaunchTooLarge;
  auto *ring = static_cast<PersistentCommandRing *>(device_ring);
  void *arguments[] = {&ring, &storage, &epoch};
  return cudaLaunchCooperativeKernel(entry, dim3(grid_ctas), dim3(128), arguments, 0,
                                     static_cast<cudaStream_t>(stream));
}

} // namespace cudmgkrnl::detail
