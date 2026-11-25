#include "probe_abi.hpp"

#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda_runtime.h>

namespace cudmgkrnl::kernel_api_probe {
namespace cg = cooperative_groups;
namespace {

__device__ std::uint32_t load_system(const std::uint32_t &value) {
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> ref(
      const_cast<std::uint32_t &>(value));
  return ref.load(cuda::memory_order_acquire);
}

__device__ void store_system(std::uint32_t &value, std::uint32_t desired) {
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> ref(value);
  ref.store(desired, cuda::memory_order_release);
}

__global__ void resident_probe_dispatcher(Ring *ring) {
  const auto grid = cg::this_grid();
  const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
  std::uint32_t consumed = 0;
  if (leader)
    store_system(ring->kernel_state, 1);
  grid.sync();

  for (;;) {
    if (leader) {
      auto published = load_system(ring->published);
      const auto stopping = load_system(ring->stop) != 0;
      if (stopping)
        published = load_system(ring->published);
      if (consumed < published) {
        ring->dispatch_ticket = consumed + 1;
        ring->dispatch_exit = 0;
      } else {
        ring->dispatch_ticket = 0;
        ring->dispatch_exit = stopping ? 1U : 0U;
        if (!stopping)
          __nanosleep(1000);
      }
    }
    grid.sync();
    const auto ticket = ring->dispatch_ticket;
    const auto should_exit = ring->dispatch_exit;
    if (should_exit != 0)
      break;
    if (ticket == 0) {
      // Match the production dispatcher's empty-decision acknowledgement before
      // the leader may reuse dispatch_ticket.
      grid.sync();
      continue;
    }

    if (leader && load_system(ring->hold_dispatch) != 0)
      store_system(ring->dispatch_waiting, 1);
    grid.sync();
    while (load_system(ring->hold_dispatch) != 0)
      __nanosleep(1000);
    grid.sync();

    // Capacity one means this slot cannot be overwritten before completed advances.
    const auto command = ring->command;
    grid.sync();
    if (leader) {
      ring->observed_entry_bits = reinterpret_cast<std::uintptr_t>(command.entry);
      ring->observed_payload_address = reinterpret_cast<std::uintptr_t>(command.payload.bytes);
    }
    const auto stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < command.work_items; i += stride)
      command.entry(i, command.logical_block_size, command.payload.bytes);

    // No completion is visible until every CTA has finished its assigned indices.
    grid.sync();
    consumed = ticket;
    if (leader) {
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> completed(ring->completed);
      completed.store(consumed, cuda::memory_order_release);
    }
    grid.sync();
  }

  grid.sync();
  if (leader)
    store_system(ring->kernel_state, 2);
}

} // namespace

extern "C" cudaError_t cudmgkrnl_probe_launch_dispatcher(Ring *device_ring, cudaStream_t stream,
                                                         std::uint32_t ctas) {
  if (!device_ring || ctas == 0)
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
  int active_blocks = 0;
  error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, resident_probe_dispatcher,
                                                        kPhysicalThreads, 0);
  if (error != cudaSuccess)
    return error;
  int multiprocessors = 0;
  error = cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
  if (error != cudaSuccess)
    return error;
  const auto maximum = static_cast<std::uint64_t>(active_blocks) * multiprocessors;
  if (ctas > maximum)
    return cudaErrorCooperativeLaunchTooLarge;
  void *arguments[] = {&device_ring};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void *>(resident_probe_dispatcher),
                                     dim3(ctas), dim3(kPhysicalThreads), arguments, 0, stream);
}

} // namespace cudmgkrnl::kernel_api_probe
