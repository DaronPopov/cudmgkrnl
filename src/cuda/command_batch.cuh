#pragma once
#include "command_window.cuh"
#include "mapped_operations.cuh"
#include <cooperative_groups.h>

namespace cudmgkrnl::detail {

// Experimental device executor. Caller supplies an immutable, prevalidated batch
// of mutually independent supported commands and a fresh window. Every CTA must
// be resident (cooperative launch). No host Runtime ownership is transferred.
// One scheduler CTA plus one or more worker CTAs; all threads call this function.
// done must start at zero; it becomes 1 on success or 2 for invalid metadata.
// Completion is device-local; caller must confirm kernel exit before reclamation.
__device__ inline void execute_command_batch(const DeviceCommand *commands, unsigned count,
                                             CommandWindow *window, unsigned *done) {
  const auto grid = cooperative_groups::this_grid();
  if (blockIdx.x == 0) {
    if (threadIdx.x == 0) {
      cuda::atomic_ref<unsigned, cuda::thread_scope_device> finished(*done);
      bool accepted = window->epoch != 0 && window->issued == 0 && window->completed == 0;
      for (unsigned i = 0; i < count && accepted; ++i) {
        const auto op = commands[i].operation;
        accepted = op == DeviceOperation::AddFloat || op == DeviceOperation::Saxpy ||
                   op == DeviceOperation::ClampedAffine ||
                   op == DeviceOperation::RegisteredIndependent;
      }
      while (accepted && window->completed != count) {
        window->retire();
        if (window->issued != count && window->issued - window->completed < window->capacity) {
          const auto next = window->issued + 1;
          window->publish({window->epoch, next}, commands[next - 1]);
        }
        __nanosleep(64);
      }
      finished.store(accepted ? 1 : 2, cuda::memory_order_release);
    }
  } else {
    __shared__ const DeviceCommand *command;
    __shared__ unsigned ticket;
    __shared__ bool exit;
    for (;;) {
      if (threadIdx.x == 0) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> finished(*done);
        exit = finished.load(cuda::memory_order_acquire) != 0;
        command = nullptr;
        if (!exit) {
          // Rotate the scan start by CTA to avoid concentrating every claimant
          // on the same slot. Only atomic slot control is read by workers.
          for (unsigned i = 0; i < window->capacity; ++i) {
            auto &slot = window->slots[(i + blockIdx.x - 1) % window->capacity];
            cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> control(slot.control);
            const auto value = control.load(cuda::memory_order_acquire);
            if ((value & 3) != CommandWindow::Ready)
              continue;
            ticket = static_cast<unsigned>(value >> 2);
            command = window->claim({window->epoch, ticket});
            if (command)
              break;
          }
        }
      }
      __syncthreads();
      if (exit)
        break;
      if (command) {
        for (std::uint64_t i = threadIdx.x; i < command->element_count; i += blockDim.x)
          execute_device_command(*command, i);
      }
      __syncthreads();
      if (threadIdx.x == 0 && command)
        window->finish({window->epoch, ticket});
      __syncthreads();
    }
  }
  grid.sync();
}
} // namespace cudmgkrnl::detail
