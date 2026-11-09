#include "support/gpu_test_support.hpp"
#include "test_cases.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include "runtime_test_hooks.hpp"

#include <atomic>
#include <chrono>
#include <exception>
#include <latch>
#include <limits>
#include <optional>
#include <thread>

namespace cudmgkrnl::tests {
using test_support::require;
using test_support::rejects;
using test_support::DispatcherFixture;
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
    const auto first_handle = f.runtime.submit(f.work);
    const auto second_handle = f.runtime.submit(f.work);
    Gate gate;
    set_gate(Point::WaitLocked, &gate);
    clear_mutex_contention();
    std::exception_ptr first_error, second_error;
    SubmissionState first_state = SubmissionState::Failed;
    SubmissionState second_state = SubmissionState::Failed;
    std::thread first([&] { try { f.runtime.wait(first_handle); } catch (...) { first_error = std::current_exception(); } });
    const bool reached = gate.wait_until_reached(std::chrono::seconds(5));
    if (!reached) { gate.release(); first.join(); throw std::runtime_error("first waiter checkpoint not reached"); }
    std::latch second_started(1);
    std::thread second([&] { second_started.count_down(); try { f.runtime.wait(second_handle); } catch (...) { second_error = std::current_exception(); } });
    second_started.wait();
    const bool contended = wait_for_mutex_contention(std::chrono::seconds(5));
    gate.release();
    first.join();
    second.join();
    if (first_error) std::rethrow_exception(first_error);
    if (second_error) std::rethrow_exception(second_error);
    first_state = f.runtime.status(first_handle);
    second_state = f.runtime.status(second_handle);
    require(contended && first_state == SubmissionState::Completed && second_state == SubmissionState::Completed,
            "waiters on different commands did not both observe completion");
    f.runtime.drain_persistent_dispatcher();
    f.runtime.shutdown();
  }
  {
    DispatcherFixture f;
    f.runtime.activate_persistent_dispatcher();
    const auto handle = f.runtime.submit(f.work);
    run_competing(Point::WaitLocked, [&] { f.runtime.wait(handle); },
                  [&] { f.runtime.wait(handle); },
                  "second waiter on the same command was not serialized");
    require(f.runtime.status(handle) == SubmissionState::Completed,
            "same-command waiters did not converge to Completed");
    f.runtime.drain_persistent_dispatcher();
    f.runtime.shutdown();
  }
  {
    DispatcherFixture f;
    f.runtime.activate_persistent_dispatcher();
    const auto handle = f.runtime.submit(f.work);
    SubmissionState observed = SubmissionState::Failed;
    run_competing(Point::WaitLocked, [&] { f.runtime.wait(handle); },
                  [&] { observed = f.runtime.status(handle); },
                  "status did not serialize behind a waiter");
    require(observed == SubmissionState::Completed,
            "status after competing wait did not return terminal completion");
    f.runtime.drain_persistent_dispatcher();
    f.runtime.shutdown();
  }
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
    hold_kernel_command(f.runtime);
    const auto first = f.runtime.submit(f.work);
    require(wait_for_kernel_command_hold(f.runtime, std::chrono::seconds(5)),
            "sustained-submission command did not reach the deterministic device hold");
    Gate gate;
    set_gate(Point::WaitLocked, &gate);
    clear_mutex_contention();
    std::exception_ptr wait_error, submit_error;
    std::thread waiter([&] { try { f.runtime.wait(first); } catch (...) { wait_error = std::current_exception(); } });
    const bool reached = gate.wait_until_reached(std::chrono::seconds(5));
    if (!reached) { gate.release(); waiter.join(); throw std::runtime_error("waiter did not hold lock during sustained-submission test"); }
    std::atomic<std::size_t> submitted = 0;
    std::thread submitter([&] {
      try { for (std::size_t i = 0; i < 3; ++i) { (void)f.runtime.submit(f.work); ++submitted; } }
      catch (...) { submit_error = std::current_exception(); }
    });
    const bool contended = wait_for_mutex_contention(std::chrono::seconds(5));
    release_kernel_command(f.runtime);
    require(wait_for_published_commands_to_complete(f.runtime, std::chrono::seconds(5)),
            "held command failed to complete while submissions waited for the Runtime lock");
    gate.release();
    waiter.join();
    submitter.join();
    if (wait_error) std::rethrow_exception(wait_error);
    if (submit_error) std::rethrow_exception(submit_error);
    f.runtime.drain_persistent_dispatcher();
    const auto stats = f.runtime.dispatcher_stats();
    require(contended && submitted == 3 && stats.commands_published == 4 &&
                stats.commands_completed == 4,
            "sustained submissions failed to make progress after waiter released the lock");
    f.runtime.shutdown();
  }
  {
    DispatcherFixture f;
    f.runtime.activate_persistent_dispatcher();
    hold_kernel_command(f.runtime);
    const auto handle = f.runtime.submit(f.work);
    require(wait_for_kernel_command_hold(f.runtime, std::chrono::seconds(5)),
            "command did not reach the deterministic device hold");
    bool timed_out = false;
    arm(Fault::WaitTimeout);
    Gate gate;
    set_gate(Point::WaitLocked, &gate);
    std::exception_ptr wait_error;
    std::thread waiter([&] {
      try { f.runtime.wait(handle); }
      catch (const std::runtime_error&) { timed_out = true; }
      catch (...) { wait_error = std::current_exception(); }
    });
    const bool reached = gate.wait_until_reached(std::chrono::seconds(5));
    if (!reached) { gate.release(); waiter.join(); throw std::runtime_error("timeout race wait checkpoint not reached"); }
    release_kernel_command(f.runtime);
    require(wait_for_published_commands_to_complete(f.runtime, std::chrono::seconds(5)),
            "device completion watermark did not advance before waiter timeout");
    gate.release();
    waiter.join();
    if (wait_error) std::rethrow_exception(wait_error);
    require(timed_out && f.runtime.status(handle) == SubmissionState::Completed,
            "timeout racing device completion did not defer authority to verified status");
    f.runtime.drain_persistent_dispatcher();
    f.runtime.shutdown();
  }
  {
    DispatcherFixture f;
    const auto epoch = f.runtime.begin_epoch();
    const auto handle = f.runtime.submit(epoch, f.work);
    SubmissionState observed = SubmissionState::Failed;
    run_competing(Point::DrainLocked, [&] { f.runtime.drain_epoch(epoch); },
                  [&] { observed = f.runtime.status(handle); },
                  "status did not serialize with recovery/drain");
    require(observed == SubmissionState::Completed &&
                f.runtime.epoch_status(epoch).state == cudmgkrnl::EpochState::Retired,
            "status/recovery interleaving did not retain a verified terminal record");
    f.runtime.shutdown();
  }
  {
    DispatcherFixture f;
    f.runtime.activate_persistent_dispatcher();
    hold_kernel_command(f.runtime);
    const auto handle = f.runtime.submit(f.work);
    require(wait_for_kernel_command_hold(f.runtime, std::chrono::seconds(5)),
            "buffer-retention command did not reach device hold");
    rejects([&] { f.runtime.release(f.a); },
            "buffer release succeeded while device command retained the input");
    release_kernel_command(f.runtime);
    f.runtime.wait(handle);
    f.runtime.drain_persistent_dispatcher();
    f.runtime.release(f.a);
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
}  // namespace cudmgkrnl::tests
