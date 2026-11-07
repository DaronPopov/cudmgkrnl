#pragma once

#ifdef CUDMGKRNL_TESTING
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <mutex>

namespace cudmgkrnl { class Runtime; }

namespace cudmgkrnl::detail::testing {
enum class Fault { HostAlloc, DeviceMap, LaunchBeforeExecution, StartupQuery, StartupTimeout,
                   WaitQuery, DrainQuery, DrainTimeout, RecoverySync, HoldExitOnLaunch,
                   TransferSync, WaitTimeout };
enum class Point { WaitLocked, SubmitLocked, DrainLocked, DrainStopPublished, BeginReserved };

class Gate {
 public:
  explicit Gate(std::chrono::milliseconds timeout = std::chrono::seconds(10))
      : timeout_(timeout) {}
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
void set_gate(Point point, Gate* gate);
bool consume(Fault fault);
void checkpoint(Point point);
void hold_kernel_exit(Runtime& runtime);
void release_kernel_exit(Runtime& runtime);
bool wait_for_kernel_exit_hold(Runtime& runtime, std::chrono::milliseconds timeout);
void hold_kernel_command(Runtime& runtime);
void release_kernel_command(Runtime& runtime);
bool wait_for_kernel_command_hold(Runtime& runtime, std::chrono::milliseconds timeout);
void hold_resident_worker(Runtime& runtime, std::uint32_t cta);
void release_resident_worker(Runtime& runtime);
bool wait_for_resident_worker_hold(Runtime& runtime, std::chrono::milliseconds timeout);
void clear_mutex_contention();
void note_mutex_contention();
bool wait_for_mutex_contention(std::chrono::milliseconds timeout);
void set_next_epoch_generation(Runtime& runtime, std::uint64_t generation);
}  // namespace cudmgkrnl::detail::testing
#endif
