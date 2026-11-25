#pragma once
#include "command_window.cuh"
#include "mapped_operations.cuh"
#include <cooperative_groups.h>

namespace cudmgkrnl::detail {
struct ConcurrentDispatcherStorage {
  CommandWindow window;
  unsigned done = 0;
};

__global__ void concurrent_persistent_kernel(PersistentCommandRing *ring,
                                             ConcurrentDispatcherStorage *storage,
                                             std::uint64_t epoch) {
  const auto grid = cooperative_groups::this_grid();
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *storage = ConcurrentDispatcherStorage{};
    storage->window.epoch = epoch;
  }
  grid.sync();
  auto &window = storage->window;
  if (blockIdx.x == 0) {
    if (threadIdx.x == 0) {
      cuda::atomic_ref<unsigned, cuda::thread_scope_system> state(ring->kernel_state);
      cuda::atomic_ref<unsigned, cuda::thread_scope_system> published(ring->published);
      cuda::atomic_ref<unsigned, cuda::thread_scope_system> completed(ring->completed);
      cuda::atomic_ref<unsigned, cuda::thread_scope_system> stop(ring->stop);
      state.store(1, cuda::memory_order_release);
      for (;;) {
        // Device acquire of each Finished slot precedes host-visible release.
        completed.store(window.retire(), cuda::memory_order_release);
        auto limit = published.load(cuda::memory_order_acquire);
        if (stop.load(cuda::memory_order_acquire)) {
          limit = published.load(cuda::memory_order_acquire);
          if (window.completed == limit)
            break;
        }
        if (window.issued < limit && window.issued - window.completed < window.capacity) {
          const auto next = window.issued + 1;
          window.publish({epoch, next}, ring->commands[(next - 1) % ring->capacity]);
        }
        if (ring->idle_sleep_cycles)
          __nanosleep(ring->idle_sleep_cycles);
      }
      cuda::atomic_ref<unsigned, cuda::thread_scope_device> done(storage->done);
      done.store(1, cuda::memory_order_release);
    }
  } else {
    __shared__ const DeviceCommand *command;
    __shared__ unsigned ticket;
    __shared__ bool exit;
    for (;;) {
      if (threadIdx.x == 0) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> done(storage->done);
        exit = done.load(cuda::memory_order_acquire) != 0;
        command = nullptr;
        if (!exit) {
          for (unsigned i = 0; i < window.capacity; ++i) {
            auto &slot = window.slots[(i + blockIdx.x - 1) % window.capacity];
            cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> control(slot.control);
            const auto value = control.load(cuda::memory_order_acquire);
            if ((value & 3) != CommandWindow::Ready)
              continue;
            ticket = static_cast<unsigned>(value >> 2);
            command = window.claim({epoch, ticket});
            if (command)
              break;
          }
        }
      }
      __syncthreads();
      if (exit)
        break;
#ifdef CUDMGKRNL_TESTING
      if (threadIdx.x == 0 && command && ticket == 1) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_system> hold(ring->test_hold_command);
        cuda::atomic_ref<unsigned, cuda::thread_scope_system> release(ring->test_release_command);
        cuda::atomic_ref<unsigned, cuda::thread_scope_system> waiting(ring->test_command_waiting);
        waiting.store(1, cuda::memory_order_release);
        while (hold.load(cuda::memory_order_acquire) && !release.load(cuda::memory_order_acquire))
          __nanosleep(1000);
      }
      __syncthreads();
#endif
      if (command) {
        for (std::uint64_t i = threadIdx.x; i < command->element_count; i += blockDim.x)
          execute_device_command(*command, i);
      }
      __syncthreads();
      if (threadIdx.x == 0 && command) {
#ifdef CUDMGKRNL_TESTING
        cuda::atomic_ref<unsigned, cuda::thread_scope_system> executed(
            ring->test_concurrent_executed[(ticket - 1) % window.capacity]);
        executed.store(ticket, cuda::memory_order_release);
#endif
        window.finish({epoch, ticket});
      }
      __syncthreads();
    }
  }
  grid.sync();
#ifdef CUDMGKRNL_TESTING
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_system> waiting(ring->test_exit_waiting);
    cuda::atomic_ref<unsigned, cuda::thread_scope_system> hold(ring->test_hold_exit);
    cuda::atomic_ref<unsigned, cuda::thread_scope_system> release(ring->test_release_exit);
    waiting.store(1, cuda::memory_order_release);
    while (hold.load(cuda::memory_order_acquire) && !release.load(cuda::memory_order_acquire))
      __nanosleep(1000);
  }
  grid.sync();
#endif
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_system> state(ring->kernel_state);
    state.store(2, cuda::memory_order_release);
  }
}
} // namespace cudmgkrnl::detail
