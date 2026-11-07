#include "persistent_dispatcher.hpp"
#include "mapped_operations.cuh"

#include <cuda/atomic>
#include <cuda_runtime.h>

namespace cudmgkrnl::detail {
namespace {

__global__ void persistent_kernel(PersistentCommandRing* ring) {
  __shared__ DeviceCommand command;
  __shared__ std::uint32_t ticket;
  __shared__ std::uint32_t should_exit;
  if (threadIdx.x == 0) {
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> state(ring->kernel_state);
    state.store(1, cuda::memory_order_release);
  }
  __syncthreads();

  std::uint32_t consumed = 0;
  for (;;) {
    if (threadIdx.x == 0) {
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> published(ring->published);
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> stop(ring->stop);
      auto limit = published.load(cuda::memory_order_acquire);
      should_exit = 0;
      const auto stopping = stop.load(cuda::memory_order_acquire) != 0;
      // Recheck publication after observing stop so every earlier host publication drains.
      if (stopping) limit = published.load(cuda::memory_order_acquire);
      if (consumed < limit) {
        ticket = consumed + 1;
        command = ring->commands[consumed % ring->capacity];
      } else {
        ticket = 0;
        if (stopping) should_exit = 1;
        else __nanosleep(1000);
      }
    }
    __syncthreads();
    if (should_exit != 0) {
#ifdef CUDMGKRNL_TESTING
      if (threadIdx.x == 0) {
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> hold(ring->test_hold_exit);
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> release(ring->test_release_exit);
        cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> waiting(ring->test_exit_waiting);
        waiting.store(1, cuda::memory_order_release);
        while (hold.load(cuda::memory_order_acquire) != 0 &&
               release.load(cuda::memory_order_acquire) == 0)
          __nanosleep(1000);
      }
#endif
      break;
    }
    if (ticket == 0) continue;
#ifdef CUDMGKRNL_TESTING
    if (threadIdx.x == 0) {
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> hold(ring->test_hold_command);
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> release(ring->test_release_command);
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> waiting(ring->test_command_waiting);
      waiting.store(1, cuda::memory_order_release);
      while (hold.load(cuda::memory_order_acquire) != 0 &&
             release.load(cuda::memory_order_acquire) == 0)
        __nanosleep(1000);
    }
    __syncthreads();
#endif
    for (std::uint64_t i = threadIdx.x; i < command.element_count; i += blockDim.x)
      execute_device_command(command, i);
    __syncthreads();
    if (threadIdx.x == 0) {
      consumed = ticket;
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> completed(ring->completed);
      completed.store(consumed, cuda::memory_order_release);
    }
    __syncthreads();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> state(ring->kernel_state);
    state.store(2, cuda::memory_order_release);
  }
}

}  // namespace

void launch_persistent_dispatcher(void* device_ring, void* stream) {
  persistent_kernel<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<PersistentCommandRing*>(device_ring));
}

}  // namespace cudmgkrnl::detail
