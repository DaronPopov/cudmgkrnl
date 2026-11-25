#pragma once

#include "persistent_dispatcher.hpp"
#include <cuda/atomic>
#include <limits>

namespace cudmgkrnl::detail {

// Device-local slots used by the opt-in concurrent ring dispatcher and batch tests.
// One scheduler publishes/retires; workers claim once and finish after all their
// command accesses. Inputs must be independent across active commands. No buffer
// ownership is transferred here. Initialize a new epoch only after all users exit.
struct CommandWindow {
  static constexpr unsigned capacity = 8;
  enum State : unsigned { Free, Ready, Running, Finished };
  struct Handle {
    std::uint64_t epoch;
    std::uint32_t ticket;
  };
  struct Slot {
    alignas(8) unsigned long long control = 0;
    DeviceCommand command{};
  };
  std::uint64_t epoch = 0;
  std::uint32_t issued = 0;
  std::uint32_t completed = 0;
  Slot slots[capacity]{};

  __device__ static unsigned long long word(std::uint32_t ticket, State state) {
    return (static_cast<unsigned long long>(ticket) << 2) | state;
  }
  __device__ bool valid(Handle handle) const {
    return epoch != 0 && handle.epoch == epoch && handle.ticket != 0;
  }
  // Scheduler only. Publication is contiguous and never wraps. Reductions need
  // the existing cooperative path; this seam only supports independent bodies.
  __device__ bool publish(Handle handle, const DeviceCommand &command) {
    if (!valid(handle) || issued == UINT32_MAX || handle.ticket != issued + 1 ||
        issued - completed == capacity ||
        (command.operation != DeviceOperation::AddFloat &&
         command.operation != DeviceOperation::Saxpy &&
         command.operation != DeviceOperation::ClampedAffine &&
         command.operation != DeviceOperation::RegisteredIndependent))
      return false;
    auto &slot = slots[(handle.ticket - 1) % capacity];
    cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> control(slot.control);
    if ((control.load(cuda::memory_order_acquire) & 3) != Free)
      return false;
    slot.command = command;
    control.store(word(handle.ticket, Ready), cuda::memory_order_release);
    issued = handle.ticket;
    return true;
  }
  // Only the successful claimant may read command and call finish. For a CTA,
  // its leader claims and broadcasts; all lanes must finish before its release.
  __device__ const DeviceCommand *claim(Handle handle) {
    if (!valid(handle))
      return nullptr;
    auto &slot = slots[(handle.ticket - 1) % capacity];
    cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> control(slot.control);
    auto expected = word(handle.ticket, Ready);
    if (!control.compare_exchange_strong(expected, word(handle.ticket, Running),
                                         cuda::memory_order_acq_rel))
      return nullptr;
    return &slot.command;
  }
  __device__ bool finish(Handle handle) {
    if (!valid(handle))
      return false;
    auto &slot = slots[(handle.ticket - 1) % capacity];
    cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> control(slot.control);
    auto expected = word(handle.ticket, Running);
    return control.compare_exchange_strong(expected, word(handle.ticket, Finished),
                                           cuda::memory_order_release, cuda::memory_order_relaxed);
  }
  // Scheduler only. Finished out-of-order commands stay occupied until every
  // earlier ticket finishes. This returns device-local progress, not host-visible
  // GPU settlement; integration must release-publish to the existing ring.
  __device__ std::uint32_t retire() {
    while (completed != issued) {
      const auto ticket = completed + 1;
      auto &slot = slots[(ticket - 1) % capacity];
      cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> control(slot.control);
      if (control.load(cuda::memory_order_acquire) != word(ticket, Finished))
        break;
      control.store(word(ticket, Free), cuda::memory_order_release);
      completed = ticket;
    }
    return completed;
  }
};

} // namespace cudmgkrnl::detail
