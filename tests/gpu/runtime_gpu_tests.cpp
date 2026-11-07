#include "cudmgkrnl/runtime.hpp"
#include "runtime_probe.hpp"
#include "runtime_test_hooks.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <atomic>
#include <chrono>
#include <exception>
#include <latch>
#include <optional>
#include <thread>
#include <vector>

namespace {
constexpr int kSkipped = 77;
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
template <class F>
void rejects(F&& operation, const char* message) {
  try { operation(); }
  catch (const std::exception&) { return; }
  throw std::runtime_error(message);
}

struct DispatcherFixture {
  static constexpr std::size_t count = 16384;
  cudmgkrnl::Runtime runtime{cudmgkrnl::RuntimeConfig{0, {}, 4}};
  cudmgkrnl::BufferHandle a, b, out;
  cudmgkrnl::WorkloadDescriptor work{};
  DispatcherFixture() {
    runtime.start();
    a = runtime.allocate(count * sizeof(float));
    b = runtime.allocate(count * sizeof(float));
    out = runtime.allocate(count * sizeof(float));
    work.operation = cudmgkrnl::WorkloadOperation::AddFloat;
    work.input_a = a;
    work.input_b = b;
    work.output = out;
    work.element_count = count;
  }
};

struct ReleaseTestExitHold {
  cudmgkrnl::Runtime& runtime;
  ~ReleaseTestExitHold() {
    try { cudmgkrnl::detail::testing::release_kernel_command(runtime); } catch (...) {}
    try { cudmgkrnl::detail::testing::release_kernel_exit(runtime); } catch (...) {}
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
  f.runtime.synchronize();  // This is real stream synchronization; it alone clears the guard.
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
    require(failed_epoch.valid() && f.runtime.epoch_status(failed_epoch).state == cudmgkrnl::EpochState::Failed &&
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
    rejects([&] { f.runtime.activate_persistent_dispatcher(); }, "injected launch rejection accepted");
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
    rejects([&] { f.runtime.activate_persistent_dispatcher(); }, "startup confirmation fault accepted");
    require(wait_for_kernel_exit_hold(f.runtime, std::chrono::seconds(5)),
            "startup test kernel did not reach explicit exit hold");
    require(f.runtime.dispatcher_stats().state == DispatcherState::Failed,
            "startup fault falsely reported Active");
    rejects([&] { f.runtime.activate_persistent_dispatcher(); }, "failed startup allowed reactivation");
    rejects([&] { f.runtime.release(f.a); }, "failed startup did not retain live buffer ownership");
    arm(Fault::RecoverySync);
    rejects([&] { f.runtime.drain_persistent_dispatcher(); }, "injected recovery sync failure accepted");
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
    rejects([&] { f.runtime.activate_persistent_dispatcher(); }, "failed dispatcher reactivation accepted");
    arm(Fault::RecoverySync);
    rejects([&] { f.runtime.drain_persistent_dispatcher(); }, "injected recovery sync failure accepted");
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
    require(retired.state == cudmgkrnl::EpochState::Retired &&
                retired.commands_admitted == 1 && retired.commands_completed == 1 &&
                retired.commands_outstanding == 0,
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
    rejects([&] { f.runtime.drain_persistent_dispatcher(); }, "shutdown recovery setup did not fail drain");
    require(wait_for_kernel_command_hold(f.runtime, std::chrono::seconds(5)),
            "shutdown recovery kernel did not reach explicit command hold");
    arm(Fault::RecoverySync);
    rejects([&] { f.runtime.shutdown(); }, "injected shutdown synchronization failure accepted");
    require(!f.runtime.is_running(), "failed shutdown restored runtime admission");
    require(f.runtime.epoch_status(f.runtime.current_epoch()).state == cudmgkrnl::EpochState::Failed,
            "failed shutdown lost the unresolved epoch state");
    rejects([&] { f.runtime.release(f.a); }, "failed shutdown released a live buffer pin");
    release_kernel_command(f.runtime);
    require(wait_for_kernel_exit_hold(f.runtime, std::chrono::seconds(5)),
            "shutdown recovery kernel did not reach explicit exit hold");
    release_kernel_exit(f.runtime);
    f.runtime.shutdown();
    require(f.runtime.dispatcher_stats().state == DispatcherState::Stopped &&
                f.runtime.status(submission) == cudmgkrnl::SubmissionState::Completed &&
                f.runtime.epoch_status(f.runtime.current_epoch()).state == cudmgkrnl::EpochState::Retired,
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
    std::thread drainer([&] { try { f.runtime.drain_persistent_dispatcher(); } catch (...) { drain_error = std::current_exception(); } });
    const bool command_held = wait_for_kernel_command_hold(f.runtime, std::chrono::seconds(5));
    if (!command_held) { release_kernel_command(f.runtime); release_kernel_exit(f.runtime); drainer.join(); throw std::runtime_error("wait-fault kernel did not reach command hold"); }
    release_kernel_command(f.runtime);
    const bool exit_held = wait_for_kernel_exit_hold(f.runtime, std::chrono::seconds(5));
    if (!exit_held) { release_kernel_exit(f.runtime); drainer.join(); throw std::runtime_error("wait-fault kernel did not reach exit hold"); }
    release_kernel_exit(f.runtime);
    drainer.join();
    if (drain_error) std::rethrow_exception(drain_error);
    require(f.runtime.status(submission) == cudmgkrnl::SubmissionState::Completed,
            "stream-confirmed completion was not recovered after wait query failure");
    f.runtime.shutdown();
  }
}

template <class F, class G>
void run_competing(cudmgkrnl::detail::testing::Point held_point, F&& held,
                   G&& contender, const char* message) {
  using namespace cudmgkrnl::detail::testing;
  Gate gate;
  set_gate(held_point, &gate);
  clear_mutex_contention();
  std::atomic<bool> contender_done = false;
  std::latch contender_started(1);
  std::exception_ptr first_error, second_error;
  std::thread first([&] { try { held(); } catch (...) { first_error = std::current_exception(); } });
  const bool reached = gate.wait_until_reached(std::chrono::seconds(5));
  if (!reached) { gate.release(); first.join(); throw std::runtime_error("lifecycle checkpoint not reached"); }
  std::thread second([&] {
    contender_started.count_down();
    try { contender(); } catch (...) { second_error = std::current_exception(); }
    contender_done = true;
  });
  contender_started.wait();
  const bool reached_contended_lock = wait_for_mutex_contention(std::chrono::seconds(5));
  const bool blocked_while_gate_owns_runtime = reached_contended_lock && !contender_done.load();
  gate.release();
  first.join();
  second.join();
  if (first_error) std::rethrow_exception(first_error);
  if (second_error) std::rethrow_exception(second_error);
  require(blocked_while_gate_owns_runtime, message);
}

void test_host_interleavings() {
  using namespace cudmgkrnl::detail::testing;
  {
    DispatcherFixture f;
    f.runtime.activate_persistent_dispatcher();
    const auto handle = f.runtime.submit(f.work);
    run_competing(Point::WaitLocked, [&] { f.runtime.wait(handle); }, [&] { (void)f.runtime.submit(f.work); },
                  "submit was not serialized behind persistent wait");
    f.runtime.drain_persistent_dispatcher();
    f.runtime.shutdown();
  }
  {
    DispatcherFixture f;
    f.runtime.activate_persistent_dispatcher();
    const auto handle = f.runtime.submit(f.work);
    run_competing(Point::WaitLocked, [&] { f.runtime.wait(handle); }, [&] { f.runtime.drain_persistent_dispatcher(); },
                  "drain was not serialized behind persistent wait");
    require(f.runtime.dispatcher_stats().state == cudmgkrnl::DispatcherState::Stopped &&
                f.runtime.status(handle) == cudmgkrnl::SubmissionState::Completed,
            "wait/drain terminal state mismatch");
    f.runtime.shutdown();
  }
  {
    DispatcherFixture f;
    f.runtime.activate_persistent_dispatcher();
    const auto handle = f.runtime.submit(f.work);
    run_competing(Point::WaitLocked, [&] { f.runtime.wait(handle); }, [&] { f.runtime.shutdown(); },
                  "shutdown was not serialized behind persistent wait");
    require(!f.runtime.is_running() && f.runtime.status(handle) == cudmgkrnl::SubmissionState::Completed,
            "wait/shutdown terminal outcome mismatch");
  }
  {
    DispatcherFixture f;
    f.runtime.activate_persistent_dispatcher();
    std::atomic<bool> published = false;
    Gate submit_gate;
    set_gate(Point::SubmitLocked, &submit_gate);
    clear_mutex_contention();
    std::exception_ptr submit_error, drain_error;
    std::thread submitter([&] { try { (void)f.runtime.submit(f.work); published = true; } catch (...) { submit_error = std::current_exception(); } });
    const bool reached = submit_gate.wait_until_reached(std::chrono::seconds(5));
    if (!reached) { submit_gate.release(); submitter.join(); throw std::runtime_error("submit checkpoint not reached"); }
    std::thread drainer([&] { try { f.runtime.drain_persistent_dispatcher(); } catch (...) { drain_error = std::current_exception(); } });
    const bool contended = wait_for_mutex_contention(std::chrono::seconds(5));
    submit_gate.release();
    submitter.join();
    drainer.join();
    require(contended, "drain did not contend with the held submission lock");
    if (submit_error) std::rethrow_exception(submit_error);
    if (drain_error) std::rethrow_exception(drain_error);
    require(published && f.runtime.dispatcher_stats().commands_published == 1 &&
                f.runtime.dispatcher_stats().commands_completed == 1,
            "submission admitted before drain was not completed exactly once");
    f.runtime.shutdown();
  }
  {
    DispatcherFixture f;
    f.runtime.activate_persistent_dispatcher();
    Gate drain_gate;
    set_gate(Point::DrainStopPublished, &drain_gate);
    clear_mutex_contention();
    std::exception_ptr drain_error, submit_error;
    std::thread drainer([&] { try { f.runtime.drain_persistent_dispatcher(); } catch (...) { drain_error = std::current_exception(); } });
    const bool reached = drain_gate.wait_until_reached(std::chrono::seconds(5));
    if (!reached) { drain_gate.release(); drainer.join(); throw std::runtime_error("drain stop checkpoint not reached"); }
    std::atomic<bool> ordinary_accepted = false;
    std::thread submitter([&] { try { (void)f.runtime.submit(f.work); ordinary_accepted = true; } catch (...) { submit_error = std::current_exception(); } });
    const bool contended = wait_for_mutex_contention(std::chrono::seconds(5));
    drain_gate.release();
    drainer.join();
    submitter.join();
    require(contended, "submit did not contend with the held drain lock");
    if (drain_error) std::rethrow_exception(drain_error);
    if (submit_error) std::rethrow_exception(submit_error);
    require(ordinary_accepted && f.runtime.dispatcher_stats().commands_published == 0,
            "post-drain submit did not follow documented ordinary dispatch policy");
    f.runtime.synchronize();
    f.runtime.shutdown();
  }
  {
    DispatcherFixture f;
    f.runtime.activate_persistent_dispatcher();
    Gate gate;
    set_gate(Point::DrainLocked, &gate);
    clear_mutex_contention();
    std::exception_ptr e1, e2;
    std::thread first([&] { try { f.runtime.drain_persistent_dispatcher(); } catch (...) { e1 = std::current_exception(); } });
    const bool reached = gate.wait_until_reached(std::chrono::seconds(5));
    if (!reached) { gate.release(); first.join(); throw std::runtime_error("first drain checkpoint not reached"); }
    std::thread second([&] { try { f.runtime.drain_persistent_dispatcher(); } catch (...) { e2 = std::current_exception(); } });
    const bool contended = wait_for_mutex_contention(std::chrono::seconds(5));
    gate.release();
    first.join();
    second.join();
    require(contended, "second drain did not contend with the first drain lock");
    if (e1) std::rethrow_exception(e1);
    if (e2) std::rethrow_exception(e2);
    require(f.runtime.dispatcher_stats().state == cudmgkrnl::DispatcherState::Stopped,
            "competing drains did not converge to Stopped");
    f.runtime.drain_persistent_dispatcher();
    f.runtime.shutdown();
  }
}

void test_activation_drain_stress(unsigned cycles) {
  constexpr std::size_t count = 256;
  constexpr std::size_t bytes = count * sizeof(float);
  cudmgkrnl::Runtime runtime({0, {bytes * 3, 64}, 2});
  runtime.start();
  const auto a = runtime.allocate(bytes);
  const auto b = runtime.allocate(bytes);
  const auto out = runtime.allocate(bytes);
  std::vector<float> left(count), right(count), result(count);
  for (std::size_t i = 0; i < count; ++i) {
    left[i] = static_cast<float>(i) * 0.25F;
    right[i] = static_cast<float>(i) * 0.5F + 1.0F;
  }
  runtime.upload(a, left.data(), bytes);
  runtime.upload(b, right.data(), bytes);
  cudmgkrnl::WorkloadDescriptor work{};
  work.operation = cudmgkrnl::WorkloadOperation::AddFloat;
  work.input_a = a;
  work.input_b = b;
  work.output = out;
  work.element_count = count;
  std::optional<cudmgkrnl::EpochHandle> first_epoch;
  std::optional<cudmgkrnl::EpochHandle> last_epoch;
  for (unsigned i = 0; i < cycles; ++i) {
    const auto epoch = runtime.begin_epoch();
    if (!first_epoch) first_epoch = epoch;
    last_epoch = epoch;
    const auto submission = runtime.submit(epoch, work);
    runtime.wait(submission);
    require(runtime.status(submission) == cudmgkrnl::SubmissionState::Completed,
            "activation/drain stress submission did not complete");
    runtime.drain_epoch(epoch);
  }
  const auto stats = runtime.dispatcher_stats();
  require(stats.state == cudmgkrnl::DispatcherState::Stopped &&
              stats.kernel_launch_count == cycles && stats.commands_published == cycles &&
              stats.commands_completed == cycles,
          "activation/drain stress lost or replayed commands");
  require(first_epoch && last_epoch && first_epoch->generation() != last_epoch->generation(),
          "sequential epoch stress reused an identity");
  if (cycles <= 64)
    require(runtime.epoch_status(*first_epoch).state == cudmgkrnl::EpochState::Retired,
            "bounded epoch history lost a recent retirement");
  else
    rejects([&] { (void)runtime.epoch_status(*first_epoch); },
            "bounded epoch history retained an expired oldest record");
  runtime.download(out, result.data(), bytes);
  for (std::size_t i = 0; i < count; ++i)
    require(std::abs(result[i] - (left[i] + right[i])) < 1e-6F,
            "activation/drain stress numerical result mismatch");
  runtime.shutdown();
}

void test_epoch_replacement() {
  constexpr std::size_t count = 257;
  constexpr std::size_t bytes = count * sizeof(float);
  cudmgkrnl::Runtime runtime({0, {bytes * 4, 64}, 4});
  runtime.start();
  const auto a = runtime.allocate(bytes);
  const auto b = runtime.allocate(bytes);
  const auto out_a = runtime.allocate(bytes);
  const auto out_b = runtime.allocate(bytes);
  std::array<float, count> left{}, right{}, result{};
  for (std::size_t i = 0; i < count; ++i) {
    left[i] = static_cast<float>(i) * 0.125F;
    right[i] = static_cast<float>(i) * 0.25F + 2.0F;
  }
  runtime.upload(a, left.data(), bytes);
  runtime.upload(b, right.data(), bytes);
  cudmgkrnl::WorkloadDescriptor first{};
  first.operation = cudmgkrnl::WorkloadOperation::AddFloat;
  first.input_a = a;
  first.input_b = b;
  first.output = out_a;
  first.element_count = count;
  auto chained = first;
  chained.input_a = out_a;
  chained.output = out_b;

  const auto epoch_a = runtime.begin_epoch();
  require(runtime.epoch_status(epoch_a).state == cudmgkrnl::EpochState::Active,
          "new epoch did not confirm Active");
  const auto a1 = runtime.submit(epoch_a, first);
  const auto a2 = runtime.submit(epoch_a, chained);
  require(runtime.epoch_status(epoch_a).commands_admitted == 2,
          "epoch-local admission count is wrong");
  runtime.wait(a1);
  runtime.wait(a2);
  require(runtime.status(a1) == cudmgkrnl::SubmissionState::Completed &&
              runtime.status(a2) == cudmgkrnl::SubmissionState::Completed,
          "epoch A work did not complete");
  runtime.drain_epoch(epoch_a);
  auto retired_a = runtime.epoch_status(epoch_a);
  require(retired_a.state == cudmgkrnl::EpochState::Retired &&
              retired_a.commands_admitted == 2 && retired_a.commands_completed == 2 &&
              retired_a.commands_outstanding == 0,
          "epoch A retirement accounting is inconsistent");
  runtime.drain_epoch(epoch_a);
  require(runtime.status(a1) == cudmgkrnl::SubmissionState::Completed,
          "retiring epoch A invalidated its completed submission");
  runtime.download(out_b, result.data(), bytes);
  for (std::size_t i = 0; i < count; ++i)
    require(std::abs(result[i] - (left[i] + 2.0F * right[i])) < 1e-6F,
            "epoch A FIFO result is incorrect");

  cudmgkrnl::Runtime foreign;
  foreign.start();
  rejects([&] { (void)foreign.epoch_status(epoch_a); }, "foreign runtime accepted epoch status");
  const auto epoch_b = runtime.begin_epoch();
  require(epoch_b.generation() != epoch_a.generation() &&
              runtime.epoch_status(epoch_a).state == cudmgkrnl::EpochState::Retired,
          "sequential epoch identity was reused or history lost");
  const auto before_stale = runtime.dispatcher_stats().commands_published;
  rejects([&] { (void)runtime.submit(epoch_a, first); }, "stale epoch authorized submission into B");
  rejects([&] { (void)foreign.submit(epoch_b, first); }, "foreign runtime accepted epoch submission");
  require(runtime.dispatcher_stats().commands_published == before_stale,
          "stale epoch rejection published a command");
  const auto b1 = runtime.submit(epoch_b, first);
  runtime.wait(b1);
  runtime.drain_epoch(epoch_b);
  require(runtime.epoch_status(epoch_b).state == cudmgkrnl::EpochState::Retired &&
              runtime.status(b1) == cudmgkrnl::SubmissionState::Completed,
          "epoch B did not retire with completion preserved");
  runtime.download(out_a, result.data(), bytes);
  for (std::size_t i = 0; i < count; ++i)
    require(std::abs(result[i] - (left[i] + right[i])) < 1e-6F,
            "reused allocation produced incorrect epoch B output");
  require(runtime.dispatcher_stats().kernel_launch_count == 2,
          "sequential epochs launched an unexpected number of persistent kernels");
  foreign.shutdown();
  runtime.shutdown();
}

void test_epoch_transitions_and_identity() {
  using namespace cudmgkrnl::detail::testing;
  {
    DispatcherFixture f;
    Gate gate;
    set_gate(Point::BeginReserved, &gate);
    clear_mutex_contention();
    std::optional<cudmgkrnl::EpochHandle> first;
    std::exception_ptr e1, e2;
    std::thread t1([&] { try { first = f.runtime.begin_epoch(); } catch (...) { e1 = std::current_exception(); } });
    const bool reached = gate.wait_until_reached(std::chrono::seconds(5));
    if (!reached) { gate.release(); t1.join(); throw std::runtime_error("epoch reservation checkpoint not reached"); }
    std::thread t2([&] { try { (void)f.runtime.begin_epoch(); } catch (...) { e2 = std::current_exception(); } });
    const bool contended = wait_for_mutex_contention(std::chrono::seconds(5));
    gate.release();
    t1.join();
    t2.join();
    if (e1) std::rethrow_exception(e1);
    require(contended && first.has_value() && e2 != nullptr,
            "competing begin calls did not serialize to one active epoch");
    require(f.runtime.dispatcher_stats().kernel_launch_count == 1 &&
                f.runtime.epoch_status(*first).state == cudmgkrnl::EpochState::Active,
            "competing begin launched more than one persistent epoch");
    f.runtime.drain_epoch(*first);
    f.runtime.shutdown();
  }

  {
    DispatcherFixture f;
    const auto epoch_a = f.runtime.begin_epoch();
    Gate gate;
    set_gate(Point::DrainStopPublished, &gate);
    clear_mutex_contention();
    std::exception_ptr drain_error, submit_error;
    std::atomic<bool> stale_submit_rejected = false;
    std::thread drainer([&] { try { f.runtime.drain_epoch(epoch_a); } catch (...) { drain_error = std::current_exception(); } });
    const bool reached = gate.wait_until_reached(std::chrono::seconds(5));
    if (!reached) { gate.release(); drainer.join(); throw std::runtime_error("epoch drain boundary not reached"); }
    std::thread submitter([&] {
      try { (void)f.runtime.submit(epoch_a, f.work); }
      catch (const std::logic_error&) { stale_submit_rejected = true; }
      catch (...) { submit_error = std::current_exception(); }
    });
    const bool contended = wait_for_mutex_contention(std::chrono::seconds(5));
    gate.release();
    drainer.join();
    submitter.join();
    if (drain_error) std::rethrow_exception(drain_error);
    if (submit_error) std::rethrow_exception(submit_error);
    require(contended && stale_submit_rejected &&
                f.runtime.epoch_status(epoch_a).state == cudmgkrnl::EpochState::Retired,
            "submission crossed the epoch drain boundary");
    const auto epoch_b = f.runtime.begin_epoch();
    require(epoch_b.generation() != epoch_a.generation(), "begin after drain reused epoch identity");
    rejects([&] { (void)f.runtime.submit(epoch_a, f.work); }, "retired epoch admitted into its successor");
    f.runtime.drain_epoch(epoch_b);
    f.runtime.shutdown();
  }

  {
    DispatcherFixture f;
    const auto epoch_a = f.runtime.begin_epoch();
    Gate gate;
    set_gate(Point::DrainStopPublished, &gate);
    clear_mutex_contention();
    std::exception_ptr drain_error, begin_error;
    std::optional<cudmgkrnl::EpochHandle> epoch_b;
    std::thread drainer([&] { try { f.runtime.drain_epoch(epoch_a); } catch (...) { drain_error = std::current_exception(); } });
    const bool reached = gate.wait_until_reached(std::chrono::seconds(5));
    if (!reached) { gate.release(); drainer.join(); throw std::runtime_error("epoch drain stop boundary not reached"); }
    std::thread beginner([&] { try { epoch_b = f.runtime.begin_epoch(); } catch (...) { begin_error = std::current_exception(); } });
    const bool contended = wait_for_mutex_contention(std::chrono::seconds(5));
    gate.release();
    drainer.join();
    beginner.join();
    if (drain_error) std::rethrow_exception(drain_error);
    if (begin_error) std::rethrow_exception(begin_error);
    require(contended && epoch_b.has_value() &&
                f.runtime.epoch_status(epoch_a).state == cudmgkrnl::EpochState::Retired &&
                f.runtime.epoch_status(*epoch_b).state == cudmgkrnl::EpochState::Active,
            "begin did not wait for confirmed retirement of the previous epoch");
    f.runtime.drain_epoch(*epoch_b);
    f.runtime.shutdown();
  }

  {
    DispatcherFixture f;
    const auto epoch = f.runtime.begin_epoch();
    Gate gate;
    set_gate(Point::DrainLocked, &gate);
    clear_mutex_contention();
    std::exception_ptr e1, e2;
    std::thread first([&] { try { f.runtime.drain_epoch(epoch); } catch (...) { e1 = std::current_exception(); } });
    const bool reached = gate.wait_until_reached(std::chrono::seconds(5));
    if (!reached) { gate.release(); first.join(); throw std::runtime_error("first epoch drain checkpoint not reached"); }
    std::thread second([&] { try { f.runtime.drain_epoch(epoch); } catch (...) { e2 = std::current_exception(); } });
    const bool contended = wait_for_mutex_contention(std::chrono::seconds(5));
    gate.release();
    first.join();
    second.join();
    if (e1) std::rethrow_exception(e1);
    if (e2) std::rethrow_exception(e2);
    require(contended && f.runtime.epoch_status(epoch).state == cudmgkrnl::EpochState::Retired,
            "competing epoch drains did not converge to Retired");
    f.runtime.drain_epoch(epoch);
    f.runtime.shutdown();
  }

  {
    DispatcherFixture f;
    arm(Fault::HoldExitOnLaunch);
    arm(Fault::StartupTimeout);
    rejects([&] { (void)f.runtime.begin_epoch(); }, "injected failed epoch startup returned active");
    const auto failed = f.runtime.current_epoch();
    require(failed.valid() && f.runtime.epoch_status(failed).state == cudmgkrnl::EpochState::Failed,
            "failed startup identity was not retained for diagnostics");
    require(!f.runtime.epoch_status(failed).failure.empty(),
            "failed startup diagnostic was not retained");
    rejects([&] { (void)f.runtime.begin_epoch(); }, "new epoch bypassed failed epoch recovery");
    rejects([&] { (void)f.runtime.submit(failed, f.work); }, "failed epoch admitted work");
    require(wait_for_kernel_exit_hold(f.runtime, std::chrono::seconds(5)),
            "failed epoch kernel did not reach its real exit handshake");
    arm(Fault::RecoverySync);
    rejects([&] { f.runtime.drain_epoch(failed); }, "failed epoch recovered without stream confirmation");
    require(f.runtime.epoch_status(failed).state == cudmgkrnl::EpochState::Failed,
            "failed recovery changed epoch identity state");
    release_kernel_exit(f.runtime);
    f.runtime.drain_epoch(failed);
    require(f.runtime.epoch_status(failed).state == cudmgkrnl::EpochState::Retired,
            "failed epoch did not retire after confirmed exit");
    const auto next = f.runtime.begin_epoch();
    require(next.generation() != failed.generation(), "recovery reused failed epoch identity");
    f.runtime.drain_epoch(next);
    f.runtime.shutdown();
  }

  {
    cudmgkrnl::Runtime runtime;
    runtime.start();
    set_next_epoch_generation(runtime, std::numeric_limits<std::uint64_t>::max());
    const auto last = runtime.begin_epoch();
    require(last.generation() == std::numeric_limits<std::uint64_t>::max(),
            "epoch identity exhaustion seam did not assign final identity");
    runtime.drain_epoch(last);
    rejects([&] { (void)runtime.begin_epoch(); }, "epoch identity silently wrapped");
    runtime.shutdown();
  }

  {
    DispatcherFixture f;
    const auto epoch = f.runtime.begin_epoch();
    const auto submitted = f.runtime.submit(epoch, f.work);
    f.runtime.shutdown();
    require(f.runtime.epoch_status(epoch).state == cudmgkrnl::EpochState::Retired &&
                f.runtime.status(submitted) == cudmgkrnl::SubmissionState::Completed,
            "shutdown did not retire active epoch and settle its work");
  }
}
}

int main(int argc, char** argv) {
  int device_count = 0;
  const auto discovery = cudaGetDeviceCount(&device_count);
  if (discovery == cudaErrorNoDevice || discovery == cudaErrorInsufficientDriver ||
      (discovery == cudaSuccess && device_count == 0)) {
    std::puts("SKIP: no compatible CUDA device");
    return kSkipped;
  }
  if (discovery != cudaSuccess) {
    std::fprintf(stderr, "CUDA discovery failed: %s\n", cudaGetErrorString(discovery));
    return 1;
  }

  try {
    if (argc == 3 && std::string(argv[1]) == "--stress-activation-drain") {
      const auto cycles = static_cast<unsigned>(std::stoul(argv[2]));
      if (cycles == 0 || cycles > 200) throw std::invalid_argument("stress cycles must be 1..200");
      test_activation_drain_stress(cycles);
      std::printf("PASS: bounded activation/drain stress cycles=%u\n", cycles);
      return 0;
    }
    if (argc != 1) throw std::invalid_argument("unknown GPU test arguments");
    test_transfer_confirmation_recovery();
    test_fault_recovery();
    test_host_interleavings();
    test_epoch_replacement();
    test_epoch_transitions_and_identity();
    int pools_supported = 0;
    auto error = cudaDeviceGetAttribute(&pools_supported, cudaDevAttrMemoryPoolsSupported, 0);
    if (error != cudaSuccess) throw std::runtime_error(std::string("Pool capability query: ") + cudaGetErrorString(error));
    require(pools_supported == 1, "RTX 3070 does not report CUDA memory pool support");
    int mapping_supported = 0;
    int native_host_atomics = 0;
    error = cudaDeviceGetAttribute(&mapping_supported, cudaDevAttrCanMapHostMemory, 0);
    if (error != cudaSuccess) throw std::runtime_error(std::string("Mapped-memory capability query: ") + cudaGetErrorString(error));
    error = cudaDeviceGetAttribute(&native_host_atomics, cudaDevAttrHostNativeAtomicSupported, 0);
    if (error != cudaSuccess) throw std::runtime_error(std::string("Host-atomic capability query: ") + cudaGetErrorString(error));
    require(mapping_supported == 1, "persistent dispatcher requires mapped host memory");
    std::printf("PERSISTENT_TRANSPORT: mapped_host=%d native_host_atomics=%d\n",
                mapping_supported, native_host_atomics);

    cudmgkrnl::Runtime invalid_device({device_count});
    rejects([&] { invalid_device.start(); }, "invalid device startup accepted");
    cudmgkrnl::Runtime invalid_arena({0, {64, 128}});
    rejects([&] { invalid_arena.start(); }, "inconsistent arena configuration accepted");

    constexpr std::size_t count = 193;
    constexpr std::size_t bytes = count * sizeof(float);
    cudmgkrnl::Runtime runtime({0, {bytes * 2, 64}});
    cudmgkrnl::BufferHandle invalid_handle;
    require(!invalid_handle.valid(), "default handle valid");
    rejects([&] { (void)runtime.allocate(4); }, "pre-start allocation accepted");
    runtime.start();
    rejects([&] { runtime.release(invalid_handle); }, "invalid release accepted");
    rejects([&] { runtime.upload(invalid_handle, nullptr, 0); }, "invalid upload accepted");
    rejects([&] { runtime.download(invalid_handle, nullptr, 0); }, "invalid download accepted");
    rejects([&] { (void)runtime.allocate(0); }, "zero allocation accepted");

    std::array<float, count> input{}, output{};
    for (std::size_t i = 0; i < count; ++i) input[i] = static_cast<float>(i) * 0.5F;
    auto a = runtime.allocate(bytes);
    auto b = runtime.allocate(bytes);
    rejects([&] { (void)runtime.allocate(1); }, "logical budget exhaustion accepted");
    rejects([&] { (void)runtime.allocate(std::numeric_limits<std::size_t>::max()); },
            "allocation accounting overflow accepted");
    auto stats = runtime.arena_stats();
    require(stats.logical_live_bytes == bytes * 2 && stats.logical_budget_bytes == bytes * 2 &&
                stats.live_allocation_count == 2,
            "logical pool accounting is incorrect");
    require(stats.used_current_bytes >= bytes * 2 && stats.reserved_current_bytes >= stats.used_current_bytes,
            "CUDA pool attributes do not reflect live pool allocations");
    require(stats.used_high_bytes >= stats.used_current_bytes &&
                stats.reserved_high_bytes >= stats.reserved_current_bytes,
            "CUDA pool high watermark is below current usage");
    std::printf("POOL: reserved=%llu high=%llu used=%llu high_used=%llu logical=%zu budget=%zu live=%zu\n",
                static_cast<unsigned long long>(stats.reserved_current_bytes),
                static_cast<unsigned long long>(stats.reserved_high_bytes),
                static_cast<unsigned long long>(stats.used_current_bytes),
                static_cast<unsigned long long>(stats.used_high_bytes), stats.logical_live_bytes,
                stats.logical_budget_bytes, stats.live_allocation_count);

    runtime.upload(a, nullptr, 0);
    runtime.download(a, nullptr, 0);
    runtime.upload(a, input.data(), bytes);
    rejects([&] { runtime.upload(a, nullptr, bytes); }, "null upload accepted");
    rejects([&] { runtime.download(a, nullptr, bytes); }, "null download accepted");
    rejects([&] { runtime.upload(a, input.data(), bytes + 1); }, "oversized upload accepted");
    rejects([&] { runtime.download(a, output.data(), bytes + 1); }, "oversized download accepted");

    cudmgkrnl::Runtime foreign;
    foreign.start();
    rejects([&] { foreign.download(a, output.data(), bytes); }, "foreign handle accepted");
    foreign.shutdown();

    cudmgkrnl::detail::launch_runtime_buffer_probe(runtime, a, b, count);
    runtime.download(b, output.data(), bytes);
    for (std::size_t i = 0; i < count; ++i)
      require(std::isfinite(output[i]) && std::abs(output[i] - input[i] - 1.0F) < 1e-6F,
              "pool-backed CUDA kernel returned an incorrect value");

    runtime.release(a);
    rejects([&] { runtime.release(a); }, "double release accepted");
    rejects([&] { runtime.download(a, output.data(), bytes); }, "stale handle accepted");
    stats = runtime.arena_stats();
    require(stats.logical_live_bytes == bytes && stats.live_allocation_count == 1,
            "pool did not persist after individual buffer release");
    auto reused = runtime.allocate(bytes);
    require(reused.valid(), "reallocated handle invalid");
    rejects([&] { runtime.download(a, output.data(), bytes); }, "old generation accepted after slot reuse");
    runtime.release(reused);
    runtime.release(b);

    stats = runtime.arena_stats();
    require(stats.logical_live_bytes == 0 && stats.live_allocation_count == 0,
            "logical arena accounting did not return to zero");
    for (int i = 0; i < 128; ++i) {
      auto handle = runtime.allocate(64);
      runtime.upload(handle, input.data(), 64);
      runtime.release(handle);
      rejects([&] { runtime.release(handle); }, "stress cycle stale release accepted");
    }
    auto live = runtime.allocate(32);
    runtime.shutdown();
    require(!runtime.is_running(), "shutdown left runtime running");
    rejects([&] { runtime.upload(live, input.data(), 32); }, "post-shutdown upload accepted");
    rejects([&] { (void)runtime.allocate(4); }, "post-shutdown allocation accepted");
    rejects([&] { (void)runtime.arena_stats(); }, "post-shutdown pool statistics accepted");
    runtime.shutdown();

    {
      cudmgkrnl::Runtime workloads({0, {bytes * 5, 64}, 2});
      workloads.start();
      std::array<float, count> rhs{}, first_out{}, second_out{};
      for (std::size_t i = 0; i < count; ++i) rhs[i] = static_cast<float>(i) * 0.25F + 2.0F;
      const auto a_buffer = workloads.allocate(bytes);
      const auto b_buffer = workloads.allocate(bytes);
      const auto first_buffer = workloads.allocate(bytes);
      const auto second_buffer = workloads.allocate(bytes);
      const auto small_buffer = workloads.allocate(sizeof(float));
      workloads.upload(a_buffer, input.data(), bytes);
      workloads.upload(b_buffer, rhs.data(), bytes);

      cudmgkrnl::WorkloadDescriptor first{};
      first.operation = cudmgkrnl::WorkloadOperation::AddFloat;
      first.input_a = a_buffer;
      first.input_b = b_buffer;
      first.output = first_buffer;
      first.element_count = count;
      auto invalid = first;
      invalid.operation = static_cast<cudmgkrnl::WorkloadOperation>(255);
      rejects([&] { (void)workloads.submit(invalid); }, "invalid operation accepted");
      invalid = first;
      invalid.input_a_access = static_cast<cudmgkrnl::AccessMode>(255);
      rejects([&] { (void)workloads.submit(invalid); }, "invalid access mode accepted");
      invalid = first;
      invalid.output_access = cudmgkrnl::AccessMode::ReadWrite;
      rejects([&] { (void)workloads.submit(invalid); }, "incompatible access accepted");
      invalid = first;
      invalid.element_count = 0;
      rejects([&] { (void)workloads.submit(invalid); }, "zero-work descriptor accepted");
      invalid = first;
      invalid.output = a_buffer;
      rejects([&] { (void)workloads.submit(invalid); }, "aliased output accepted");
      invalid = first;
      invalid.input_a = small_buffer;
      rejects([&] { (void)workloads.submit(invalid); }, "out-of-bounds workload accepted");
      invalid = first;
      invalid.input_a = {};
      rejects([&] { (void)workloads.submit(invalid); }, "missing buffer accepted");

      cudmgkrnl::WorkloadDescriptor second{};
      second.operation = cudmgkrnl::WorkloadOperation::AddFloat;
      second.input_a = first_buffer;
      second.input_b = b_buffer;
      second.output = second_buffer;
      second.element_count = count;
      const auto first_submission = workloads.submit(first);
      require(workloads.status(first_submission) == cudmgkrnl::SubmissionState::Executing &&
                  workloads.status(first_submission) == cudmgkrnl::SubmissionState::Executing,
              "submission execution status is not stable");
      const auto second_submission = workloads.submit(second);
      rejects([&] { (void)workloads.submit(first); }, "full submission queue accepted work");
      rejects([&] { workloads.release(a_buffer); }, "release accepted while work referenced buffer");
      cudmgkrnl::Runtime foreign;
      foreign.start();
      rejects([&] { (void)foreign.status(first_submission); }, "foreign submission handle accepted");
      foreign.shutdown();
      workloads.wait(second_submission);
      require(workloads.status(first_submission) == cudmgkrnl::SubmissionState::Completed &&
                  workloads.status(second_submission) == cudmgkrnl::SubmissionState::Completed,
              "FIFO batch did not reach completion");
      workloads.wait(first_submission);
      workloads.download(second_buffer, second_out.data(), bytes);
      for (std::size_t i = 0; i < count; ++i)
        require(std::abs(second_out[i] - (input[i] + 2.0F * rhs[i])) < 1e-6F,
                "FIFO chained workload produced incorrect output");

      const auto third_submission = workloads.submit(first);
      rejects([&] { (void)workloads.status(first_submission); }, "stale submission generation accepted");
      workloads.wait(third_submission);
      rejects([&] { workloads.wait(cudmgkrnl::SubmissionHandle{}); }, "invalid wait accepted");
      for (int i = 0; i < 128; ++i) {
        const auto repeated = workloads.submit(first);
        workloads.wait(repeated);
        require(workloads.status(repeated) == cudmgkrnl::SubmissionState::Completed,
                "repeated submission did not complete");
      }
      workloads.release(a_buffer);
      rejects([&] { (void)workloads.submit(first); }, "stale buffer accepted for workload");
      workloads.release(small_buffer);
      first.input_a = workloads.allocate(bytes);
      const auto queued_for_shutdown = workloads.submit(first);
      require(workloads.status(queued_for_shutdown) == cudmgkrnl::SubmissionState::Executing,
              "shutdown test submission was not executing");
      workloads.shutdown();
      require(workloads.status(queued_for_shutdown) == cudmgkrnl::SubmissionState::Completed,
              "shutdown did not drain outstanding work");
      workloads.wait(queued_for_shutdown);
    }

    {
      cudmgkrnl::Runtime destroyed_with_queue({0, {bytes * 4, 64}, 2});
      destroyed_with_queue.start();
      auto x = destroyed_with_queue.allocate(bytes);
      auto y = destroyed_with_queue.allocate(bytes);
      auto z = destroyed_with_queue.allocate(bytes);
      destroyed_with_queue.upload(x, input.data(), bytes);
      destroyed_with_queue.upload(y, input.data(), bytes);
      cudmgkrnl::WorkloadDescriptor queued{};
      queued.operation = cudmgkrnl::WorkloadOperation::AddFloat;
      queued.input_a = x;
      queued.input_b = y;
      queued.output = z;
      queued.element_count = count;
      (void)destroyed_with_queue.submit(queued);
    }

    {
      cudmgkrnl::Runtime persistent({0, {bytes * 5, 64}, 2});
      persistent.start();
      auto x = persistent.allocate(bytes);
      auto y = persistent.allocate(bytes);
      auto first_out = persistent.allocate(bytes);
      auto second_out = persistent.allocate(bytes);
      std::array<float, count> rhs{}, result{};
      for (std::size_t i = 0; i < count; ++i) rhs[i] = 3.0F + static_cast<float>(i) * 0.125F;
      persistent.upload(x, input.data(), bytes);
      persistent.upload(y, rhs.data(), bytes);
      cudmgkrnl::WorkloadDescriptor add{};
      add.operation = cudmgkrnl::WorkloadOperation::AddFloat;
      add.input_a = x;
      add.input_b = y;
      add.output = first_out;
      add.element_count = count;
      auto invalid = add;
      invalid.operation = static_cast<cudmgkrnl::WorkloadOperation>(255);
      rejects([&] { (void)persistent.submit(invalid); }, "persistent unsupported operation accepted");

      persistent.activate_persistent_dispatcher();
      require(persistent.dispatcher_stats().state == cudmgkrnl::DispatcherState::Active,
              "dispatcher failed to enter Active state");
      rejects([&] { (void)persistent.allocate(4); }, "allocation accepted while dispatcher active");
      rejects([&] { persistent.upload(x, input.data(), bytes); }, "upload accepted while dispatcher active");
      rejects([&] { persistent.download(first_out, result.data(), bytes); },
              "download accepted while dispatcher active");
      const auto one = persistent.submit(add);
      auto chained = add;
      chained.input_a = first_out;
      chained.output = second_out;
      const auto two = persistent.submit(chained);
      require(persistent.dispatcher_stats().outstanding_commands <= 2,
              "dispatcher diagnostics exceeded admitted queue capacity");
      rejects([&] { (void)persistent.submit(add); }, "persistent queue capacity was not enforced");
      rejects([&] { persistent.release(x); }, "release accepted while persistent work pinned buffer");
      cudmgkrnl::Runtime foreign;
      foreign.start();
      auto foreign_buffer = foreign.allocate(bytes);
      rejects([&] { (void)foreign.status(one); }, "foreign persistent submission handle accepted");
      invalid = add;
      invalid.input_a = foreign_buffer;
      rejects([&] { (void)persistent.submit(invalid); }, "foreign buffer accepted by persistent dispatcher");
      foreign.shutdown();

      persistent.wait(one);
      require(persistent.status(one) == cudmgkrnl::SubmissionState::Completed,
              "first persistent command did not complete");
      const auto stats_after_one = persistent.dispatcher_stats();
      require(stats_after_one.kernel_launch_count == 1 && stats_after_one.commands_completed >= 1 &&
                  stats_after_one.outstanding_commands <= 1,
              "first persistent completion did not come from the single active kernel");
      persistent.wait(two);
      require(persistent.status(two) == cudmgkrnl::SubmissionState::Completed,
              "second persistent command did not complete");
      require(persistent.dispatcher_stats().outstanding_commands <= 1,
              "dispatcher diagnostics exceeded the remaining outstanding work");
      cudmgkrnl::SubmissionHandle previous_persistent{};
      for (int i = 0; i < 128; ++i) {
        const auto repeated = persistent.submit(add);
        if (previous_persistent.valid())
          rejects([&] { (void)persistent.status(previous_persistent); },
                  "stale persistent submission generation accepted");
        persistent.wait(repeated);
        require(persistent.status(repeated) == cudmgkrnl::SubmissionState::Completed,
                "persistent ring stress command did not complete");
        previous_persistent = repeated;
      }
      const auto before_drain = persistent.dispatcher_stats();
      require(before_drain.kernel_launch_count == 1 &&
                  before_drain.commands_published == before_drain.commands_completed,
              "persistent stress relaunched kernel or lost a command completion");
      persistent.drain_persistent_dispatcher();
      require(persistent.dispatcher_stats().state == cudmgkrnl::DispatcherState::Stopped,
              "dispatcher did not cooperatively stop");
      persistent.download(second_out, result.data(), bytes);
      for (std::size_t i = 0; i < count; ++i)
        require(std::abs(result[i] - (input[i] + 2.0F * rhs[i])) < 1e-6F,
                "persistent FIFO chain produced incorrect output");
      persistent.release(x);
      auto stale_work = add;
      rejects([&] { (void)persistent.submit(stale_work); },
              "persistent submission accepted a stale buffer generation");
      persistent.release(y);
      persistent.release(first_out);
      persistent.release(second_out);

      // A second activation resets only the device ring sequence, not lifetime diagnostics.
      x = persistent.allocate(bytes);
      y = persistent.allocate(bytes);
      first_out = persistent.allocate(bytes);
      persistent.upload(x, input.data(), bytes);
      persistent.upload(y, rhs.data(), bytes);
      add.input_a = x;
      add.input_b = y;
      add.output = first_out;
      persistent.activate_persistent_dispatcher();
      const auto after_reactivation = persistent.submit(add);
      persistent.wait(after_reactivation);
      persistent.drain_persistent_dispatcher();
      require(persistent.dispatcher_stats().kernel_launch_count == 2,
              "repeated activation did not launch one new dispatcher");
      for (int cycle = 0; cycle < 8; ++cycle) {
        persistent.activate_persistent_dispatcher();
        const auto repeated_activation = persistent.submit(add);
        persistent.wait(repeated_activation);
        persistent.drain_persistent_dispatcher();
      }
      require(persistent.dispatcher_stats().kernel_launch_count == 10,
              "repeated activation/drain cycles did not settle cleanly");
      persistent.shutdown();
    }

    {
      cudmgkrnl::Runtime active_shutdown({0, {bytes * 3, 64}, 2});
      active_shutdown.start();
      auto x = active_shutdown.allocate(bytes);
      auto y = active_shutdown.allocate(bytes);
      auto z = active_shutdown.allocate(bytes);
      active_shutdown.upload(x, input.data(), bytes);
      active_shutdown.upload(y, input.data(), bytes);
      active_shutdown.activate_persistent_dispatcher();
      cudmgkrnl::WorkloadDescriptor work{};
      work.operation = cudmgkrnl::WorkloadOperation::AddFloat;
      work.input_a = x;
      work.input_b = y;
      work.output = z;
      work.element_count = count;
      const auto accepted = active_shutdown.submit(work);
      active_shutdown.shutdown();
      require(active_shutdown.status(accepted) == cudmgkrnl::SubmissionState::Completed,
              "shutdown did not drain active persistent work");
    }
    {
      cudmgkrnl::Runtime destroyed_while_active({0, {bytes * 3, 64}, 2});
      destroyed_while_active.start();
      const auto x = destroyed_while_active.allocate(bytes);
      const auto y = destroyed_while_active.allocate(bytes);
      const auto z = destroyed_while_active.allocate(bytes);
      destroyed_while_active.upload(x, input.data(), bytes);
      destroyed_while_active.upload(y, input.data(), bytes);
      destroyed_while_active.activate_persistent_dispatcher();
      cudmgkrnl::WorkloadDescriptor work{};
      work.operation = cudmgkrnl::WorkloadOperation::AddFloat;
      work.input_a = x;
      work.input_b = y;
      work.output = z;
      work.element_count = count;
      (void)destroyed_while_active.submit(work);
    }

    { cudmgkrnl::Runtime live_at_destruction; live_at_destruction.start(); (void)live_at_destruction.allocate(128); }
    for (int i = 0; i < 8; ++i) {
      cudmgkrnl::Runtime repeated;
      repeated.start();
      auto handle = repeated.allocate(16);
      repeated.release(handle);
      repeated.shutdown();
    }
    {
      cudmgkrnl::Runtime default_threshold;
      default_threshold.start();
      for (int i = 0; i < 128; ++i) {
        auto handle = default_threshold.allocate(64);
        default_threshold.upload(handle, input.data(), 64);
        default_threshold.release(handle);
      }
      default_threshold.shutdown();
    }
    std::puts("PASS: CUDA pool arena, persistent dispatcher, EBU, cooperative drain, shutdown, and stress");
    return 0;
  } catch (const std::exception& failure) {
    std::fprintf(stderr, "FAIL: %s\n", failure.what());
    return 1;
  }
}
