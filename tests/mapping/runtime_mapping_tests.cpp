#include "cudmgkrnl/mapping/workload.hpp"
#include "runtime_test_hooks.hpp"
#include "support/gpu_test_support.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace cudmgkrnl::tests {
using test_support::rejects;
using test_support::require;

void test_runtime_mapped_operations() {
  constexpr std::size_t maximum = 65536;
  constexpr std::size_t bytes = maximum * sizeof(float);
  Runtime runtime(RuntimeConfig{0, {}, 32});
  Runtime foreign(RuntimeConfig{0, {}, 4});
  runtime.start();
  foreign.start();
  const auto x = runtime.allocate(bytes);
  const auto y = runtime.allocate(bytes);
  const auto out = runtime.allocate(bytes);
  const auto foreign_x = foreign.allocate(bytes);
  const auto stale = runtime.allocate(sizeof(float));
  runtime.release(stale);
  std::vector<float> host_x(maximum), host_y(maximum), expected_y(maximum), expected_out(maximum),
      actual(maximum);
  for (std::size_t i = 0; i < maximum; ++i) {
    host_x[i] = static_cast<float>(static_cast<int>(i % 101) - 50) * 0.125F;
    host_y[i] = static_cast<float>(i % 17) * 0.25F - 1.0F;
    expected_y[i] = host_y[i];
    expected_out[i] = 0.0F;
  }
  runtime.upload(x, host_x.data(), bytes);
  runtime.upload(y, host_y.data(), bytes);
  runtime.upload(out, expected_out.data(), bytes);

  const std::array<std::size_t, 12> counts{1, 7, 31, 32, 33, 127, 128, 129, 777, 1024, 4097, 65536};
  std::uint32_t submit_order = 0;
  for (const auto count : counts) {
    mapping::MappedWorkloadDescriptor saxpy{};
    saxpy.operation = mapping::Operation::Saxpy;
    saxpy.input = x;
    saxpy.output = y;
    saxpy.geometry = {count, 37};
    saxpy.alpha = 0.5F + static_cast<float>(submit_order % 5) * 0.25F;
    auto sh = runtime.submit(saxpy);
    runtime.wait(sh);
    for (std::size_t i = 0; i < count; ++i)
      expected_y[i] = saxpy.alpha * host_x[i] + expected_y[i];
    runtime.download(y, actual.data(), count * sizeof(float));
    for (std::size_t i = 0; i < count; ++i)
      require(std::abs(actual[i] - expected_y[i]) < 1e-5F,
              "ordinary mapped SAXPY differs from CPU oracle");

    mapping::MappedWorkloadDescriptor transform{};
    transform.operation = mapping::Operation::ClampedAffine;
    transform.input = x;
    transform.output = out;
    transform.geometry = {count, 53};
    transform.scale = 1.25F;
    transform.bias = -0.5F;
    transform.lower = -2.0F;
    transform.upper = 3.0F;
    auto th = runtime.submit(transform);
    runtime.wait(th);
    for (std::size_t i = 0; i < count; ++i) {
      const auto value = host_x[i] * transform.scale + transform.bias;
      expected_out[i] = value < transform.lower   ? transform.lower
                        : value > transform.upper ? transform.upper
                                                  : value;
    }
    runtime.download(out, actual.data(), count * sizeof(float));
    for (std::size_t i = 0; i < count; ++i)
      require(std::abs(actual[i] - expected_out[i]) < 1e-5F,
              "ordinary mapped transform differs from CPU oracle");
    ++submit_order;
  }

  // Exact in-place SAXPY is supported; each logical item reads and writes only its own y[i].
  mapping::MappedWorkloadDescriptor inplace{};
  inplace.operation = mapping::Operation::Saxpy;
  inplace.input = y;
  inplace.output = y;
  inplace.geometry = {maximum, 128};
  inplace.alpha = -0.25F;
  auto inplace_handle = runtime.submit(inplace);
  runtime.wait(inplace_handle);
  for (std::size_t i = 0; i < maximum; ++i)
    expected_y[i] = inplace.alpha * expected_y[i] + expected_y[i];

  // All validation failures occur before ticket publication and pinning.
  const auto before_invalid = runtime.dispatcher_stats().commands_published;
  auto invalid = inplace;
  invalid.scope = mapping::ExecutionScope::Block;
  rejects([&] { (void)runtime.submit(invalid); }, "Block scope accepted by mapped runtime");
  invalid = inplace;
  invalid.geometry.work_items = 0;
  rejects([&] { (void)runtime.submit(invalid); }, "zero mapped geometry accepted");
  invalid = inplace;
  invalid.operation = static_cast<mapping::Operation>(99);
  rejects([&] { (void)runtime.submit(invalid); }, "unknown mapped operation accepted");
  invalid = inplace;
  invalid.alpha = std::numeric_limits<float>::infinity();
  rejects([&] { (void)runtime.submit(invalid); }, "non-finite mapped scalar accepted");
  mapping::MappedWorkloadDescriptor bad_transform{};
  bad_transform.operation = mapping::Operation::ClampedAffine;
  bad_transform.input = x;
  bad_transform.output = x;
  bad_transform.geometry = {16, 32};
  rejects([&] { (void)runtime.submit(bad_transform); }, "aliased clamped transform accepted");
  invalid = inplace;
  invalid.input = foreign_x;
  rejects([&] { (void)runtime.submit(invalid); }, "foreign mapped buffer accepted");
  invalid = inplace;
  invalid.input = stale;
  rejects([&] { (void)runtime.submit(invalid); }, "stale mapped buffer accepted");
  auto undersized = inplace;
  undersized.input = runtime.allocate(sizeof(float));
  rejects([&] { (void)runtime.submit(undersized); }, "undersized mapped buffer accepted");
  runtime.release(undersized.input);
  require(runtime.dispatcher_stats().commands_published == before_invalid,
          "rejected mapped submission published a command");
  const auto foreign_epoch = foreign.begin_epoch();
  rejects([&] { (void)runtime.submit(foreign_epoch, inplace); },
          "foreign epoch accepted mapped work");
  foreign.drain_epoch(foreign_epoch);
  foreign.shutdown();

  const auto epoch = runtime.begin_epoch();
  const auto launches = runtime.dispatcher_stats().kernel_launch_count;
  std::vector<SubmissionHandle> submissions;
  for (std::size_t n = 0; n < counts.size(); ++n) {
    const auto count = counts[n];
    mapping::MappedWorkloadDescriptor saxpy{};
    saxpy.operation = mapping::Operation::Saxpy;
    saxpy.input = x;
    saxpy.output = y;
    saxpy.geometry = {count, 37};
    saxpy.alpha = 0.75F + static_cast<float>(n % 3) * 0.125F;
    submissions.push_back(runtime.submit(epoch, saxpy));
    for (std::size_t i = 0; i < count; ++i)
      expected_y[i] = saxpy.alpha * host_x[i] + expected_y[i];

    mapping::MappedWorkloadDescriptor transform{};
    transform.operation = mapping::Operation::ClampedAffine;
    transform.input = x;
    transform.output = out;
    transform.geometry = {count, 53};
    transform.scale = 0.75F + static_cast<float>(n % 4) * 0.25F;
    transform.bias = -0.25F;
    transform.lower = -1.5F;
    transform.upper = 2.5F;
    submissions.push_back(runtime.submit(epoch, transform));
    for (std::size_t i = 0; i < count; ++i) {
      const auto value = host_x[i] * transform.scale + transform.bias;
      expected_out[i] = value < transform.lower   ? transform.lower
                        : value > transform.upper ? transform.upper
                                                  : value;
    }
  }
  require(runtime.dispatcher_stats().kernel_launch_count == launches,
          "mapped command launched another dispatcher kernel");
  for (std::size_t i = 0; i < submissions.size(); ++i) {
    try {
      runtime.wait(submissions[i]);
    } catch (const std::exception &e) {
      throw std::runtime_error("mapped wait " + std::to_string(i) + ": " + e.what());
    }
  }
  std::vector<SubmissionHandle> wrapped_submissions;
  for (std::size_t n = 0; n < counts.size(); ++n) {
    const auto count = counts[n];
    mapping::MappedWorkloadDescriptor saxpy{};
    saxpy.operation = mapping::Operation::Saxpy;
    saxpy.input = x;
    saxpy.output = y;
    saxpy.geometry = {count, 37};
    saxpy.alpha = 0.5F + static_cast<float>(n % 4) * 0.25F;
    wrapped_submissions.push_back(runtime.submit(epoch, saxpy));
    for (std::size_t i = 0; i < count; ++i)
      expected_y[i] = saxpy.alpha * host_x[i] + expected_y[i];
    mapping::MappedWorkloadDescriptor transform{};
    transform.operation = mapping::Operation::ClampedAffine;
    transform.input = x;
    transform.output = out;
    transform.geometry = {count, 53};
    transform.scale = 1.0F + static_cast<float>(n % 2) * 0.5F;
    transform.bias = 0.125F;
    transform.lower = -2.0F;
    transform.upper = 2.0F;
    wrapped_submissions.push_back(runtime.submit(epoch, transform));
    for (std::size_t i = 0; i < count; ++i) {
      const auto value = host_x[i] * transform.scale + transform.bias;
      expected_out[i] = value < transform.lower   ? transform.lower
                        : value > transform.upper ? transform.upper
                                                  : value;
    }
  }
  require(runtime.dispatcher_stats().kernel_launch_count == launches,
          "ring slot wrap launched another persistent kernel");
  for (const auto handle : wrapped_submissions)
    runtime.wait(handle);
  rejects([&] { (void)runtime.status(submissions.front()); },
          "reused mapped submission record accepted its old generation");
  runtime.drain_epoch(epoch);
  for (const auto handle : wrapped_submissions)
    require(runtime.status(handle) == SubmissionState::Completed,
            "mapped submission did not settle Completed");
  runtime.download(y, actual.data(), bytes);
  for (std::size_t i = 0; i < maximum; ++i)
    require(std::abs(actual[i] - expected_y[i]) < 1e-5F,
            "resident mapped SAXPY differs from CPU oracle");
  runtime.download(out, actual.data(), bytes);
  for (std::size_t i = 0; i < maximum; ++i)
    require(std::abs(actual[i] - expected_out[i]) < 1e-5F,
            "resident mapped transform differs from CPU oracle");
  const auto stats = runtime.dispatcher_stats();
  require(
      stats.kernel_launch_count == launches && stats.commands_published == 48 &&
          stats.commands_completed == 48 && stats.outstanding_commands == 0,
      "mapped commands did not share one resident dispatcher, bounded ring, and ticket sequence");
  rejects([&] { (void)runtime.submit(epoch, inplace); }, "retired epoch accepted mapped work");
  require(runtime.dispatcher_stats().commands_published == 48,
          "rejected retired-epoch submission published a mapped command");
  runtime.release(x);
  runtime.release(y);
  runtime.release(out);
  runtime.shutdown();

  {
    Runtime bounded(RuntimeConfig{0, {}, 2});
    bounded.start();
    auto a = bounded.allocate(bytes);
    auto b = bounded.allocate(bytes);
    mapping::MappedWorkloadDescriptor queued{};
    queued.operation = mapping::Operation::Saxpy;
    queued.input = a;
    queued.output = b;
    queued.geometry = {maximum, 128};
    auto first = bounded.submit(queued);
    auto second = bounded.submit(queued);
    rejects([&] { (void)bounded.submit(queued); }, "mapped submission capacity exceeded");
    rejects([&] { bounded.release(a); }, "in-flight mapped buffer released before observation");
    bounded.wait(first);
    bounded.wait(second);
    bounded.release(a);
    bounded.release(b);
    bounded.shutdown();
  }

  {
    Runtime shutdown_runtime(RuntimeConfig{0, {}, 2});
    shutdown_runtime.start();
    auto a = shutdown_runtime.allocate(bytes);
    auto b = shutdown_runtime.allocate(bytes);
    const auto shutdown_epoch = shutdown_runtime.begin_epoch();
    mapping::MappedWorkloadDescriptor queued{};
    queued.operation = mapping::Operation::Saxpy;
    queued.input = a;
    queued.output = b;
    queued.geometry = {maximum, 37};
    const auto pending = shutdown_runtime.submit(shutdown_epoch, queued);
    shutdown_runtime.shutdown();
    require(shutdown_runtime.status(pending) == SubmissionState::Completed,
            "shutdown did not settle mapped work");
    require(shutdown_runtime.epoch_status(shutdown_epoch).state == EpochState::Retired,
            "shutdown did not retire mapped epoch");
  }

  {
    using namespace detail::testing;
    Runtime timed(RuntimeConfig{0, {}, 2});
    timed.start();
    auto a = timed.allocate(bytes);
    auto b = timed.allocate(bytes);
    const auto timed_epoch = timed.begin_epoch();
    hold_kernel_command(timed);
    mapping::MappedWorkloadDescriptor queued{};
    queued.operation = mapping::Operation::Saxpy;
    queued.input = a;
    queued.output = b;
    queued.geometry = {maximum, 37};
    const auto pending = timed.submit(timed_epoch, queued);
    arm(Fault::WaitTimeout);
    rejects([&] { timed.wait(pending); }, "mapped wait timeout accepted as success");
    require(timed.status(pending) == SubmissionState::Executing &&
                timed.epoch_status(timed_epoch).state == EpochState::Active,
            "injected wait timeout falsely settled mapped work or failed the epoch");
    require(wait_for_kernel_command_hold(timed, std::chrono::seconds(5)),
            "mapped timeout command did not reach its hold");
    release_kernel_command(timed);
    timed.wait(pending);
    timed.drain_epoch(timed_epoch);
    require(timed.status(pending) == SubmissionState::Completed,
            "mapped timeout retry did not observe device completion");
    timed.release(a);
    timed.release(b);
    timed.shutdown();
  }

  {
    using namespace detail::testing;
    Runtime recovery(RuntimeConfig{0, {}, 2});
    recovery.start();
    auto a = recovery.allocate(bytes);
    auto b = recovery.allocate(bytes);
    const auto recovery_epoch = recovery.begin_epoch();
    hold_kernel_command(recovery);
    mapping::MappedWorkloadDescriptor queued{};
    queued.operation = mapping::Operation::Saxpy;
    queued.input = a;
    queued.output = b;
    queued.geometry = {maximum, 37};
    const auto pending = recovery.submit(recovery_epoch, queued);
    arm(Fault::DrainTimeout);
    rejects([&] { recovery.drain_epoch(recovery_epoch); }, "mapped drain timeout accepted");
    require(wait_for_kernel_command_hold(recovery, std::chrono::seconds(5)),
            "mapped command did not reach the resident command hold");
    require(recovery.status(pending) == SubmissionState::Executing,
            "held mapped command reported complete before device execution");
    rejects([&] { recovery.release(a); }, "failed mapped drain released a pinned buffer");
    arm(Fault::RecoverySync);
    rejects([&] { recovery.drain_epoch(recovery_epoch); }, "unconfirmed mapped recovery accepted");
    release_kernel_command(recovery);
    require(wait_for_kernel_exit_hold(recovery, std::chrono::seconds(5)),
            "mapped recovery did not reach resident exit hold");
    release_kernel_exit(recovery);
    recovery.drain_epoch(recovery_epoch);
    require(recovery.status(pending) == SubmissionState::Completed,
            "confirmed mapped recovery did not settle completion");
    recovery.release(a);
    recovery.release(b);
    recovery.shutdown();
  }

  {
    using namespace detail::testing;
    Runtime recovery(RuntimeConfig{0, {}, 2});
    recovery.start();
    auto a = recovery.allocate(bytes);
    auto b = recovery.allocate(bytes);
    const auto recovery_epoch = recovery.begin_epoch();
    hold_kernel_command(recovery);
    mapping::MappedWorkloadDescriptor queued{};
    queued.operation = mapping::Operation::ClampedAffine;
    queued.input = a;
    queued.output = b;
    queued.geometry = {maximum, 37};
    const auto pending = recovery.submit(recovery_epoch, queued);
    arm(Fault::WaitQuery);
    rejects([&] { recovery.wait(pending); }, "mapped wait query failure accepted");
    require(recovery.status(pending) == SubmissionState::Executing,
            "mapped query failure falsely completed its command");
    rejects([&] { recovery.release(a); }, "mapped query failure released a pinned buffer");
    require(wait_for_kernel_command_hold(recovery, std::chrono::seconds(5)),
            "mapped wait-fault command did not reach its hold");
    release_kernel_command(recovery);
    recovery.drain_epoch(recovery_epoch);
    require(recovery.status(pending) == SubmissionState::Completed,
            "mapped wait-query recovery did not observe confirmed completion");
    recovery.release(a);
    recovery.release(b);
    recovery.shutdown();
  }
}

void test_multi_cta_resident_mapping() {
  constexpr std::size_t maximum = 1U << 20;
  constexpr std::size_t bytes = maximum * sizeof(float);
  const std::array<std::uint32_t, 4> worker_counts{1, 2, 4, 8};
  const std::array<std::size_t, 34> counts{
      1,    7,    15,   16,   31,   32,    33,    63,    64,     65,     95,  96,
      97,   127,  128,  129,  255,  256,   257,   511,   512,    513,    777, 1023,
      1024, 1025, 4095, 4096, 4097, 65535, 65536, 65537, 262144, 1048576};
  std::vector<float> x(maximum), y(maximum), out(maximum), add_out(maximum), expected_y(maximum),
      expected_out(maximum), expected_add(maximum), actual(maximum);
  for (std::size_t i = 0; i < maximum; ++i) {
    x[i] = static_cast<float>(static_cast<int>(i % 251) - 125) * 0.03125F;
    y[i] = static_cast<float>(i % 37) * 0.0625F;
    out[i] = 0.0F;
    add_out[i] = 0.0F;
    expected_y[i] = y[i];
  }
  for (const auto workers : worker_counts) {
    expected_y = y;
    expected_out = out;
    expected_add = add_out;
    Runtime runtime(RuntimeConfig{0, {}, 16, workers});
    runtime.start();
    const auto xh = runtime.allocate(bytes);
    const auto yh = runtime.allocate(bytes);
    const auto oh = runtime.allocate(bytes);
    const auto ah = runtime.allocate(bytes);
    runtime.upload(xh, x.data(), bytes);
    runtime.upload(yh, y.data(), bytes);
    runtime.upload(oh, out.data(), bytes);
    runtime.upload(ah, add_out.data(), bytes);
    const auto epoch = runtime.begin_epoch();
    const auto launches = runtime.dispatcher_stats().kernel_launch_count;
    for (std::size_t n = 0; n < counts.size(); ++n) {
      const auto count = counts[n];
      mapping::MappedWorkloadDescriptor saxpy{};
      saxpy.operation = mapping::Operation::Saxpy;
      saxpy.input = xh;
      saxpy.output = yh;
      saxpy.geometry = {count, 128};
      saxpy.alpha = n % 2 == 0 ? 0.5F : -1.25F;
      const auto sh = runtime.submit(epoch, saxpy);

      mapping::MappedWorkloadDescriptor transform{};
      transform.operation = mapping::Operation::ClampedAffine;
      transform.input = xh;
      transform.output = oh;
      transform.geometry = {count, 128};
      transform.scale = 1.5F;
      transform.bias = -0.25F;
      transform.lower = -2.0F;
      transform.upper = 2.0F;
      const auto th = runtime.submit(epoch, transform);

      WorkloadDescriptor add{};
      add.operation = WorkloadOperation::AddFloat;
      add.input_a = xh;
      add.input_b = yh;
      add.output = ah;
      add.element_count = count;
      const auto add_handle = runtime.submit(epoch, add);
      runtime.wait(sh);
      runtime.wait(th);
      runtime.wait(add_handle);
      for (std::size_t i = 0; i < count; ++i) {
        expected_y[i] = saxpy.alpha * x[i] + expected_y[i];
        const auto value = x[i] * transform.scale + transform.bias;
        expected_out[i] = value < transform.lower   ? transform.lower
                          : value > transform.upper ? transform.upper
                                                    : value;
        expected_add[i] = x[i] + expected_y[i];
      }
    }
    if (workers == 2) {
      using namespace detail::testing;
      struct WorkerHoldCleanup {
        Runtime &runtime;
        bool armed = false;
        ~WorkerHoldCleanup() {
          if (armed) {
            try {
              release_resident_worker(runtime);
            } catch (...) {
            }
          }
        }
      } worker_hold_cleanup{runtime};
      const auto completed_before = runtime.epoch_status(epoch).commands_completed;
      hold_resident_worker(runtime, 1);
      worker_hold_cleanup.armed = true;
      mapping::MappedWorkloadDescriptor delayed{};
      delayed.operation = mapping::Operation::Saxpy;
      delayed.input = xh;
      delayed.output = yh;
      delayed.geometry = {maximum, 128};
      delayed.alpha = 0.0F;
      const auto pending = runtime.submit(epoch, delayed);
      require(wait_for_resident_worker_hold(runtime, std::chrono::seconds(5)),
              "nonleader CTA did not reach the injected completion hold");
      require(runtime.status(pending) == SubmissionState::Executing,
              "command completed before every participating CTA finished");
      require(runtime.epoch_status(epoch).commands_completed == completed_before,
              "epoch completion advanced while a worker CTA was held");
      arm(Fault::WaitTimeout);
      rejects([&] { runtime.wait(pending); }, "held multi-CTA command ignored its wait timeout");
      require(runtime.status(pending) == SubmissionState::Executing,
              "wait timeout falsely settled a held multi-CTA command");
      rejects([&] { runtime.release(yh); }, "held multi-CTA command released a pinned buffer");
      arm(Fault::DrainTimeout);
      rejects([&] { runtime.drain_epoch(epoch); }, "held multi-CTA drain timeout was accepted");
      require(runtime.epoch_status(epoch).state == EpochState::Failed,
              "multi-CTA drain timeout did not fence the failed epoch");
      release_resident_worker(runtime);
      worker_hold_cleanup.armed = false;
      runtime.drain_epoch(epoch);
      require(runtime.status(pending) == SubmissionState::Completed,
              "confirmed multi-CTA recovery did not settle its delayed command");
    }
    require(runtime.dispatcher_stats().kernel_launch_count == launches,
            "resident command stream launched another dispatcher kernel");
    runtime.drain_epoch(epoch);
    const auto next_epoch = runtime.begin_epoch();
    mapping::MappedWorkloadDescriptor next_work{};
    next_work.operation = mapping::Operation::Saxpy;
    next_work.input = xh;
    next_work.output = yh;
    next_work.geometry = {1, 128};
    next_work.alpha = 0.0F;
    const auto next_submission = runtime.submit(next_epoch, next_work);
    runtime.wait(next_submission);
    runtime.drain_epoch(next_epoch);
    require(runtime.dispatcher_stats().kernel_launch_count == launches + 1,
            "sequential multi-CTA epoch did not start one replacement resident grid");
    runtime.download(yh, actual.data(), bytes);
    for (std::size_t i = 0; i < maximum; ++i)
      if (std::abs(actual[i] - expected_y[i]) >= 1e-4F)
        throw std::runtime_error("multi-CTA SAXPY oracle mismatch at worker count " +
                                 std::to_string(workers) + " index " + std::to_string(i) + " got " +
                                 std::to_string(actual[i]) + " expected " +
                                 std::to_string(expected_y[i]));
    runtime.download(oh, actual.data(), bytes);
    for (std::size_t i = 0; i < maximum; ++i)
      if (std::abs(actual[i] - expected_out[i]) >= 1e-4F)
        throw std::runtime_error("multi-CTA transform oracle mismatch at worker count " +
                                 std::to_string(workers) + " index " + std::to_string(i));
    runtime.download(ah, actual.data(), bytes);
    for (std::size_t i = 0; i < maximum; ++i)
      if (std::abs(actual[i] - expected_add[i]) >= 1e-4F)
        throw std::runtime_error("multi-CTA AddFloat oracle mismatch at worker count " +
                                 std::to_string(workers) + " index " + std::to_string(i));
    runtime.release(xh);
    runtime.release(yh);
    runtime.release(oh);
    runtime.release(ah);
    runtime.shutdown();
  }
  {
    Runtime invalid(RuntimeConfig{0, {}, 16, 0});
    rejects([&] { invalid.start(); }, "zero resident worker count was accepted");
  }
  {
    Runtime too_large(RuntimeConfig{0, {}, 16, 1024});
    too_large.start();
    rejects([&] { (void)too_large.begin_epoch(); },
            "cooperative grid larger than available residency was accepted");
    const auto failed = too_large.current_epoch();
    too_large.drain_epoch(failed);
    too_large.shutdown();
  }
}

void test_candidate_cta_configurations() {
  for (const auto workers : {16U, 32U, 46U, 64U}) {
    Runtime runtime(RuntimeConfig{0, {}, 4, workers});
    runtime.start();
    const auto input = runtime.allocate(257 * sizeof(float));
    const auto output = runtime.allocate(257 * sizeof(float));
    std::vector<float> host_input(257), expected(257), actual(257);
    for (std::size_t i = 0; i < host_input.size(); ++i) {
      host_input[i] = static_cast<float>(i % 23) * 0.125F;
      expected[i] = static_cast<float>(i % 11) * 0.25F;
    }
    runtime.upload(input, host_input.data(), host_input.size() * sizeof(float));
    runtime.upload(output, expected.data(), expected.size() * sizeof(float));
    EpochHandle epoch;
    try {
      epoch = runtime.begin_epoch();
    } catch (const std::exception &) {
      epoch = runtime.current_epoch();
    }
    if (runtime.epoch_status(epoch).state == EpochState::Failed) {
      const auto status = runtime.epoch_status(epoch);
      const auto cooperative_failure = status.failure.find("cooperative") != std::string::npos &&
                                       status.failure.find("launch") != std::string::npos;
      if (!cooperative_failure)
        throw std::runtime_error(
            "candidate CTA startup failed outside cooperative launch validation: " +
            status.failure);
      std::fprintf(stderr, "[gpu-test] UNSUPPORTED resident_ctas=%u reason=%s\n", workers,
                   status.failure.c_str());
      runtime.drain_epoch(epoch);
      runtime.release(input);
      runtime.release(output);
      runtime.shutdown();
      continue;
    }
    mapping::MappedWorkloadDescriptor work{};
    work.operation = mapping::Operation::Saxpy;
    work.input = input;
    work.output = output;
    work.geometry = {257, 128};
    work.alpha = 0.5F;
    const auto submission = runtime.submit(epoch, work);
    runtime.wait(submission);
    for (std::size_t i = 0; i < expected.size(); ++i)
      expected[i] = work.alpha * host_input[i] + expected[i];
    runtime.drain_epoch(epoch);
    require(runtime.status(submission) == SubmissionState::Completed,
            "candidate CTA command did not complete");
    runtime.download(output, actual.data(), actual.size() * sizeof(float));
    for (std::size_t i = 0; i < expected.size(); ++i)
      if (std::abs(actual[i] - expected[i]) >= 1e-5F)
        throw std::runtime_error("candidate CTA CPU oracle mismatch at index " + std::to_string(i));
    const auto stats = runtime.dispatcher_stats();
    require(stats.commands_published == 1 && stats.commands_completed == 1 &&
                stats.outstanding_commands == 0 &&
                runtime.epoch_status(epoch).state == EpochState::Retired,
            "candidate CTA did not complete and retire collectively");
    std::fprintf(stderr, "[gpu-test] PASS resident_ctas=%u elements=257\n", workers);
    runtime.release(input);
    runtime.release(output);
    runtime.shutdown();
  }
}

void test_idle_active_transitions() {
  constexpr std::size_t count = 257;
  constexpr std::size_t bytes = count * sizeof(float);
  constexpr std::uint32_t seed = 0x08c0ffeeU;
  Runtime runtime(RuntimeConfig{0, {}, 16, 2});
  runtime.start();
  const auto input = runtime.allocate(bytes);
  const auto output = runtime.allocate(bytes);
  std::vector<float> x(count), expected(count), actual(count);
  for (std::size_t i = 0; i < count; ++i) {
    x[i] = static_cast<float>(static_cast<int>(i % 31) - 15) * 0.125F;
    expected[i] = static_cast<float>(i % 13) * 0.25F;
  }
  runtime.upload(input, x.data(), bytes);
  runtime.upload(output, expected.data(), bytes);
  const auto immediate_epoch = runtime.begin_epoch();
  mapping::MappedWorkloadDescriptor immediate{};
  immediate.operation = mapping::Operation::Saxpy;
  immediate.input = input;
  immediate.output = output;
  immediate.geometry = {count, 128};
  immediate.alpha = 0.5F;
  const auto immediate_submission = runtime.submit(immediate_epoch, immediate);
  runtime.wait(immediate_submission);
  for (std::size_t i = 0; i < count; ++i)
    expected[i] = immediate.alpha * x[i] + expected[i];
  runtime.drain_epoch(immediate_epoch);

  const auto epoch = runtime.begin_epoch();
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  std::mt19937 random(seed);
  std::vector<SubmissionHandle> handles;
  constexpr std::size_t commands = 64;
  require(runtime.epoch_status(epoch).state == EpochState::Active,
          "delayed-first-submit epoch did not become Active");
  for (std::size_t command = 1; command < commands; ++command) {
    if (command > 1 && command % 2 == 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(1 + random() % 4));
    mapping::MappedWorkloadDescriptor work{};
    work.operation = mapping::Operation::Saxpy;
    work.input = input;
    work.output = output;
    work.geometry = {count, 128};
    work.alpha = command % 3 == 0 ? 0.5F : -0.25F;
    handles.push_back(runtime.submit(epoch, work));
    for (std::size_t i = 0; i < count; ++i)
      expected[i] = work.alpha * x[i] + expected[i];
    // Batches of four cover FIFO back-to-back publication; waiting at each boundary
    // deliberately returns the dispatcher to its empty-ticket path between batches.
    if (handles.size() == 4 || command + 1 == commands) {
      for (const auto handle : handles)
        runtime.wait(handle);
      handles.clear();
    }
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  runtime.drain_epoch(epoch);
  runtime.download(output, actual.data(), bytes);
  for (std::size_t i = 0; i < count; ++i)
    if (std::abs(actual[i] - expected[i]) >= 1e-5F)
      throw std::runtime_error("idle-active seed=" + std::to_string(seed) +
                               " first mismatch index=" + std::to_string(i) +
                               " expected=" + std::to_string(expected[i]) +
                               " actual=" + std::to_string(actual[i]));
  const auto stats = runtime.dispatcher_stats();
  require(stats.commands_published == commands && stats.commands_completed == commands &&
              stats.kernel_launch_count == 2 && stats.outstanding_commands == 0 &&
              runtime.epoch_status(immediate_epoch).state == EpochState::Retired &&
              runtime.epoch_status(epoch).state == EpochState::Retired,
          "idle-active transitions lost a command or failed collective retirement");
  runtime.release(input);
  runtime.release(output);
  runtime.shutdown();
}

void test_command_generation_stress() {
  constexpr std::size_t count = 257;
  constexpr std::size_t bytes = count * sizeof(float);
  constexpr std::size_t commands = 10000;
  Runtime runtime(RuntimeConfig{0, {}, 16, 2});
  runtime.start();
  const auto input = runtime.allocate(bytes);
  const auto output = runtime.allocate(bytes);
  std::vector<float> x(count, 0.125F), expected(count, 0.0F), actual(count);
  runtime.upload(input, x.data(), bytes);
  runtime.upload(output, expected.data(), bytes);
  const auto epoch = runtime.begin_epoch();
  SubmissionHandle first{};
  std::size_t submitted = 0;
  while (submitted < commands) {
    const auto batch = std::min<std::size_t>(16, commands - submitted);
    std::array<SubmissionHandle, 16> handles{};
    for (std::size_t j = 0; j < batch; ++j) {
      mapping::MappedWorkloadDescriptor work{};
      work.operation = mapping::Operation::Saxpy;
      work.input = input;
      work.output = output;
      work.geometry = {count, 128};
      work.alpha = 0.5F;
      handles[j] = runtime.submit(epoch, work);
      if (submitted == 0 && j == 0)
        first = handles[j];
      for (auto &value : expected)
        value = 0.5F * 0.125F + value;
    }
    for (std::size_t j = 0; j < batch; ++j)
      runtime.wait(handles[j]);
    submitted += batch;
  }
  runtime.drain_epoch(epoch);
  rejects([&] { (void)runtime.status(first); },
          "submission record reuse accepted a stale generation after ring wraparound");
  runtime.download(output, actual.data(), bytes);
  for (std::size_t i = 0; i < count; ++i)
    if (std::abs(actual[i] - expected[i]) >= 1e-3F)
      throw std::runtime_error("command-generation ticket=" + std::to_string(commands) +
                               " first mismatch index=" + std::to_string(i) +
                               " expected=" + std::to_string(expected[i]) +
                               " actual=" + std::to_string(actual[i]));
  const auto stats = runtime.dispatcher_stats();
  require(stats.commands_published == commands && stats.commands_completed == commands &&
              stats.outstanding_commands == 0 &&
              runtime.epoch_status(epoch).commands_completed == commands &&
              runtime.epoch_status(epoch).state == EpochState::Retired,
          "10,000-command ring reuse lost completion accounting or retirement");
  runtime.release(input);
  runtime.release(output);
  runtime.shutdown();
}

void test_repeated_mapped_epochs() {
  constexpr std::size_t count = 257;
  constexpr std::size_t bytes = count * sizeof(float);
  constexpr std::size_t epochs = 100;
  Runtime runtime(RuntimeConfig{0, {}, 4, 2});
  runtime.start();
  const auto input = runtime.allocate(bytes);
  const auto output = runtime.allocate(bytes);
  std::vector<float> x(count, 0.25F), expected(count, 0.0F), actual(count);
  runtime.upload(input, x.data(), bytes);
  runtime.upload(output, expected.data(), bytes);
  std::uint64_t commands = 0;
  for (std::size_t i = 0; i < epochs; ++i) {
    const auto epoch = runtime.begin_epoch();
    if (i % 2 == 1) {
      mapping::MappedWorkloadDescriptor work{};
      work.operation = mapping::Operation::Saxpy;
      work.input = input;
      work.output = output;
      work.geometry = {count, 128};
      work.alpha = 0.5F;
      const auto submission = runtime.submit(epoch, work);
      if (i % 4 == 1)
        runtime.wait(submission);
      expected[0] = 0.5F * x[0] + expected[0];
      ++commands;
    }
    runtime.drain_epoch(epoch);
    require(runtime.epoch_status(epoch).state == EpochState::Retired,
            "repeated mapped epoch failed to retire");
  }
  runtime.download(output, actual.data(), bytes);
  for (std::size_t i = 0; i < count; ++i)
    if (std::abs(actual[i] - expected[0]) >= 1e-5F)
      throw std::runtime_error("repeated epoch oracle mismatch at index " + std::to_string(i));
  const auto stats = runtime.dispatcher_stats();
  require(stats.kernel_launch_count == epochs && stats.commands_published == commands &&
              stats.commands_completed == commands && stats.outstanding_commands == 0,
          "repeated mapped epochs leaked dispatcher or command state");
  runtime.release(input);
  runtime.release(output);
  runtime.shutdown();
}

} // namespace cudmgkrnl::tests
