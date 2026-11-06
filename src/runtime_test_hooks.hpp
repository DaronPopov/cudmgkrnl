#pragma once

#ifdef MEGAKERNEL_TESTING
#include <condition_variable>
#include <chrono>
#include <mutex>

namespace megakernel { class Runtime; }

namespace megakernel::detail::testing {
enum class Fault { HostAlloc, DeviceMap, LaunchBeforeExecution, StartupQuery, StartupTimeout,
                   WaitQuery, DrainQuery, DrainTimeout, RecoverySync, HoldExitOnLaunch };
enum class Point { WaitLocked, SubmitLocked, DrainLocked, DrainStopPublished };

class Gate {
 public:
  bool wait_until_reached(std::chrono::milliseconds timeout);
  void release();
 private:
  friend void checkpoint(Point);
  std::mutex mutex_;
  std::condition_variable cv_;
  bool reached_ = false;
  bool released_ = false;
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
void clear_mutex_contention();
void note_mutex_contention();
bool wait_for_mutex_contention(std::chrono::milliseconds timeout);
}  // namespace megakernel::detail::testing
#endif
