#include "support/gpu_test_support.hpp"
#include "test_cases.hpp"

#include "runtime_probe.hpp"
#include "runtime_test_hooks.hpp"
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include <chrono>
#include <exception>
#include <thread>
#include <vector>

namespace cudmgkrnl::tests {
using test_support::DispatcherFixture;
using test_support::rejects;
using test_support::require;
struct ReleaseTestExitHold {
  Runtime &runtime;
  ~ReleaseTestExitHold() {
    try {
      detail::testing::release_kernel_command(runtime);
    } catch (...) {
    }
    try {
      detail::testing::release_kernel_exit(runtime);
    } catch (...) {
    }
  }
};

void test_transfer_confirmation_recovery() {
  using namespace cudmgkrnl::detail::testing;
  DispatcherFixture f;
  std::vector<float> input(DispatcherFixture::count, 1.25F);
  std::vector<float> other(DispatcherFixture::count, 2.0F);
  std::vector<float> output(DispatcherFixture::count);
  arm(Fault::TransferSync);
  rejects([&] { f.runtime.upload(f.a, input.data(), input.size() * sizeof(float)); },
          "unconfirmed upload completion was accepted");
  rejects([&] { f.runtime.release(f.a); }, "unconfirmed transfer allowed buffer release");
  rejects([&] { (void)f.runtime.allocate(sizeof(float)); },
          "unconfirmed transfer allowed allocation");
  rejects([&] { (void)f.runtime.submit(f.work); },
          "unconfirmed transfer allowed workload submission");
  f.runtime.synchronize(); // This is real stream synchronization; it alone clears the guard.
  f.runtime.upload(f.b, other.data(), other.size() * sizeof(float));
  const auto submission = f.runtime.submit(f.work);
  f.runtime.wait(submission);
  f.runtime.download(f.out, output.data(), output.size() * sizeof(float));
  require(std::all_of(output.begin(), output.end(), [](float value) { return value == 3.25F; }),
          "stream-confirmed transfer recovery produced incorrect AddFloat output");
  f.runtime.shutdown();
}

void test_fault_recovery() {
  using namespace cudmgkrnl::detail::testing;
  using cudmgkrnl::DispatcherState;
  for (const auto fault : {Fault::HostAlloc, Fault::DeviceMap}) {
    DispatcherFixture f;
    arm(fault);
    rejects([&] { f.runtime.activate_persistent_dispatcher(); }, "prelaunch fault accepted");
    const auto failed_epoch = f.runtime.current_epoch();
    require(failed_epoch.valid() &&
                f.runtime.epoch_status(failed_epoch).state == cudmgkrnl::EpochState::Failed &&
                f.runtime.dispatcher_stats().kernel_launch_count == 0,
            "prelaunch failure did not retain its failed epoch identity");
    f.runtime.drain_epoch(failed_epoch);
    require(f.runtime.epoch_status(failed_epoch).state == cudmgkrnl::EpochState::Retired,
            "prelaunch epoch did not retire after safe no-launch recovery");
    f.runtime.shutdown();
  }

  {
    DispatcherFixture f;
    arm(Fault::LaunchBeforeExecution);
    rejects([&] { f.runtime.activate_persistent_dispatcher(); },
            "injected launch rejection accepted");
    require(f.runtime.dispatcher_stats().state == DispatcherState::Failed,
            "rejected launch did not remain failed pending stream proof");
    rejects([&] { (void)f.runtime.allocate(4); }, "failed startup allowed memory operation");
    f.runtime.drain_persistent_dispatcher();
    require(f.runtime.dispatcher_stats().state == DispatcherState::Stopped,
            "real stream completion did not recover rejected launch");
    f.runtime.shutdown();
  }

  for (const auto fault : {Fault::StartupTimeout, Fault::StartupQuery}) {
    DispatcherFixture f;
    ReleaseTestExitHold release_hold{f.runtime};
    arm(Fault::HoldExitOnLaunch);
    arm(fault);
    rejects([&] { f.runtime.activate_persistent_dispatcher(); },
            "startup confirmation fault accepted");
    require(wait_for_kernel_exit_hold(f.runtime, std::chrono::seconds(5)),
            "startup test kernel did not reach explicit exit hold");
    require(f.runtime.dispatcher_stats().state == DispatcherState::Failed,
            "startup fault falsely reported Active");
    rejects([&] { f.runtime.activate_persistent_dispatcher(); },
            "failed startup allowed reactivation");
    rejects([&] { f.runtime.release(f.a); }, "failed startup did not retain live buffer ownership");
    arm(Fault::RecoverySync);
    rejects([&] { f.runtime.drain_persistent_dispatcher(); },
            "injected recovery sync failure accepted");
    require(f.runtime.dispatcher_stats().state == DispatcherState::Failed,
            "failed recovery sync changed dispatcher state");
    release_kernel_exit(f.runtime);
    f.runtime.drain_persistent_dispatcher();
    require(f.runtime.dispatcher_stats().state == DispatcherState::Stopped,
            "real retry did not recover startup failure");
    f.runtime.shutdown();
  }

  for (const auto fault : {Fault::DrainTimeout, Fault::DrainQuery}) {
    DispatcherFixture f;
    ReleaseTestExitHold release_hold{f.runtime};
    f.runtime.activate_persistent_dispatcher();
    const auto epoch = f.runtime.current_epoch();
    hold_kernel_exit(f.runtime);
    hold_kernel_command(f.runtime);
    const auto submission = f.runtime.submit(f.work);
    arm(fault);
    rejects([&] { f.runtime.drain_persistent_dispatcher(); }, "drain fault accepted");
    require(wait_for_kernel_command_hold(f.runtime, std::chrono::seconds(5)),
            "drain test kernel did not reach explicit command hold");
    require(f.runtime.dispatcher_stats().state == DispatcherState::Failed,
            "drain fault did not enter Failed");
    require(f.runtime.status(submission) == cudmgkrnl::SubmissionState::Executing &&
                f.runtime.status(submission) == cudmgkrnl::SubmissionState::Executing,
            "uncompleted held command was reported terminal");
    rejects([&] { f.runtime.release(f.a); }, "failed drain unpinned a referenced buffer");
    rejects([&] { f.runtime.upload(f.a, nullptr, 0); }, "failed drain allowed memory operation");
    rejects([&] { f.runtime.activate_persistent_dispatcher(); },
            "failed dispatcher reactivation accepted");
    arm(Fault::RecoverySync);
    rejects([&] { f.runtime.drain_persistent_dispatcher(); },
            "injected recovery sync failure accepted");
    require(f.runtime.dispatcher_stats().state == DispatcherState::Failed,
            "unconfirmed recovery reported success");
    release_kernel_command(f.runtime);
    require(wait_for_kernel_exit_hold(f.runtime, std::chrono::seconds(5)),
            "drain test kernel did not reach explicit exit hold");
    release_kernel_exit(f.runtime);
    f.runtime.drain_persistent_dispatcher();
    require(f.runtime.dispatcher_stats().state == DispatcherState::Stopped &&
                f.runtime.status(submission) == cudmgkrnl::SubmissionState::Completed,
            "real recovery failed to settle and retire command");
    const auto retired = f.runtime.epoch_status(epoch);
    require(retired.state == cudmgkrnl::EpochState::Retired && retired.commands_admitted == 1 &&
                retired.commands_completed == 1 && retired.commands_outstanding == 0,
            "drain recovery did not settle epoch-owned work exactly once");
    require(f.runtime.status(submission) == cudmgkrnl::SubmissionState::Completed,
            "repeated status changed terminal completion");
    f.runtime.wait(submission);
    f.runtime.wait(submission);
    f.runtime.release(f.a);
    f.runtime.release(f.b);
    f.runtime.release(f.out);
    f.runtime.shutdown();
  }

  {
    DispatcherFixture f;
    ReleaseTestExitHold release_hold{f.runtime};
    f.runtime.activate_persistent_dispatcher();
    hold_kernel_exit(f.runtime);
    hold_kernel_command(f.runtime);
    const auto submission = f.runtime.submit(f.work);
    arm(Fault::DrainTimeout);
    rejects([&] { f.runtime.drain_persistent_dispatcher(); },
            "shutdown recovery setup did not fail drain");
    require(wait_for_kernel_command_hold(f.runtime, std::chrono::seconds(5)),
            "shutdown recovery kernel did not reach explicit command hold");
    arm(Fault::RecoverySync);
    rejects([&] { f.runtime.shutdown(); }, "injected shutdown synchronization failure accepted");
    require(!f.runtime.is_running(), "failed shutdown restored runtime admission");
    require(f.runtime.epoch_status(f.runtime.current_epoch()).state ==
                cudmgkrnl::EpochState::Failed,
            "failed shutdown lost the unresolved epoch state");
    rejects([&] { f.runtime.release(f.a); }, "failed shutdown released a live buffer pin");
    release_kernel_command(f.runtime);
    require(wait_for_kernel_exit_hold(f.runtime, std::chrono::seconds(5)),
            "shutdown recovery kernel did not reach explicit exit hold");
    release_kernel_exit(f.runtime);
    f.runtime.shutdown();
    require(f.runtime.dispatcher_stats().state == DispatcherState::Stopped &&
                f.runtime.status(submission) == cudmgkrnl::SubmissionState::Completed &&
                f.runtime.epoch_status(f.runtime.current_epoch()).state ==
                    cudmgkrnl::EpochState::Retired,
            "shutdown retry did not confirm exit and settle submission");
  }

  {
    DispatcherFixture f;
    ReleaseTestExitHold release_hold{f.runtime};
    f.runtime.activate_persistent_dispatcher();
    hold_kernel_exit(f.runtime);
    hold_kernel_command(f.runtime);
    const auto submission = f.runtime.submit(f.work);
    arm(Fault::WaitQuery);
    rejects([&] { f.runtime.wait(submission); }, "injected wait query failure accepted");
    rejects([&] { f.runtime.release(f.a); }, "wait query failure released a live reference");
    std::exception_ptr drain_error;
    std::thread drainer([&] {
      try {
        f.runtime.drain_persistent_dispatcher();
      } catch (...) {
        drain_error = std::current_exception();
      }
    });
    const bool command_held = wait_for_kernel_command_hold(f.runtime, std::chrono::seconds(5));
    if (!command_held) {
      release_kernel_command(f.runtime);
      release_kernel_exit(f.runtime);
      drainer.join();
      throw std::runtime_error("wait-fault kernel did not reach command hold");
    }
    release_kernel_command(f.runtime);
    const bool exit_held = wait_for_kernel_exit_hold(f.runtime, std::chrono::seconds(5));
    if (!exit_held) {
      release_kernel_exit(f.runtime);
      drainer.join();
      throw std::runtime_error("wait-fault kernel did not reach exit hold");
    }
    release_kernel_exit(f.runtime);
    drainer.join();
    if (drain_error)
      std::rethrow_exception(drain_error);
    require(f.runtime.status(submission) == cudmgkrnl::SubmissionState::Completed,
            "stream-confirmed completion was not recovered after wait query failure");
    f.runtime.shutdown();
  }
}
} // namespace cudmgkrnl::tests
