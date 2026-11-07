#include "persistent_dispatcher.hpp"
#include "mapped_operations.cuh"

#include <cuda/atomic>
#include <cooperative_groups.h>
#include <cuda_runtime.h>

namespace cudmgkrnl::detail {
namespace {
namespace cg = cooperative_groups;

__global__ void persistent_kernel(PersistentCommandRing* ring) {
  const auto grid = cg::this_grid();
  const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
  if (leader) {
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> state(ring->kernel_state);
    state.store(1, cuda::memory_order_release);
  }
  grid.sync();

  std::uint32_t consumed = 0;
  for (;;) {
    if (leader) {
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> published(ring->published);
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> stop(ring->stop);
      auto limit = published.load(cuda::memory_order_acquire);
      const auto stopping = stop.load(cuda::memory_order_acquire) != 0;
      // Recheck publication after observing stop so every earlier host publication drains.
      if (stopping) limit = published.load(cuda::memory_order_acquire);
      if (consumed < limit) {
        ring->dispatch_ticket = consumed + 1;
        ring->dispatch_exit = 0;
      } else {
        ring->dispatch_ticket = 0;
        ring->dispatch_exit = stopping ? 1 : 0;
        if (!stopping && ring->idle_sleep_cycles != 0)
          __nanosleep(ring->idle_sleep_cycles);
      }
    }
    grid.sync();
    if (ring->dispatch_exit != 0) {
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
      break;
    }
    const auto ticket = ring->dispatch_ticket;
    if (ticket == 0) continue;
    const DeviceCommand command = ring->commands[(ticket - 1) % ring->capacity];
#ifdef CUDMGKRNL_TESTING
    if (leader) {
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> hold(ring->test_hold_command);
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> release(ring->test_release_command);
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> waiting(ring->test_command_waiting);
      waiting.store(1, cuda::memory_order_release);
      while (hold.load(cuda::memory_order_acquire) != 0 &&
             release.load(cuda::memory_order_acquire) == 0)
        __nanosleep(1000);
    }
    grid.sync();
#endif
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < command.element_count; i += stride)
      execute_device_command(command, i);
#ifdef CUDMGKRNL_TESTING
    if (threadIdx.x == 0) {
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> hold(ring->test_hold_worker);
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> release(ring->test_release_worker);
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> waiting(ring->test_worker_waiting);
      if (hold.load(cuda::memory_order_acquire) != 0 &&
          ring->test_worker_cta == blockIdx.x) {
        waiting.store(1, cuda::memory_order_release);
        while (release.load(cuda::memory_order_acquire) == 0) __nanosleep(1000);
      }
    }
#endif
    grid.sync();
    consumed = ticket;
    if (leader) {
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> completed(ring->completed);
      completed.store(consumed, cuda::memory_order_release);
    }
    grid.sync();
  }
  grid.sync();
  if (leader) {
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> state(ring->kernel_state);
    state.store(2, cuda::memory_order_release);
  }
}

}  // namespace

cudaError_t launch_persistent_dispatcher(void* device_ring, void* stream,
                                         std::uint32_t worker_ctas) {
  if (worker_ctas == 0) return cudaErrorInvalidConfiguration;
  int device = 0;
  auto error = cudaGetDevice(&device);
  if (error != cudaSuccess) return error;
  int cooperative = 0;
  error = cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device);
  if (error != cudaSuccess) return error;
  if (!cooperative) return cudaErrorNotSupported;
  int active_blocks_per_sm = 0;
  error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks_per_sm,
                                                        persistent_kernel, 128, 0);
  if (error != cudaSuccess) return error;
  int multiprocessors = 0;
  error = cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
  if (error != cudaSuccess) return error;
  const auto max_grid = static_cast<std::uint64_t>(active_blocks_per_sm) * multiprocessors;
  if (worker_ctas > max_grid) return cudaErrorCooperativeLaunchTooLarge;
  auto* ring = static_cast<PersistentCommandRing*>(device_ring);
  void* arguments[] = {&ring};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void*>(persistent_kernel),
                                     dim3(worker_ctas), dim3(128), arguments, 0,
                                     static_cast<cudaStream_t>(stream));
}

}  // namespace cudmgkrnl::detail
