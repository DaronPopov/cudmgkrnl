#include "../support/scenario_support.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace e2e::scenarios {
using namespace cudmgkrnl;
using namespace e2e::support;
ScenarioResult ordinary_correctness(const Config &config) {
  Runtime runtime(RuntimeConfig{0, ArenaConfig{64U * 1024U * 1024U, 0}, 16});
  runtime.start();
  const auto buffers = allocate_triple(runtime, kLargeElements);
  const std::array<std::size_t, 7> sizes{3, 127, 128, 129, 257, 4099, kLargeElements};
  for (std::size_t sample = 0; sample < sizes.size(); ++sample) {
    const auto count = sizes[sample];
    const auto a = make_values(count, config.seed + sample, 1);
    const auto b = make_values(count, config.seed + sample, 2);
    upload_inputs(runtime, buffers, a, b);
    const auto handle = runtime.submit(add_work(buffers.a, buffers.b, buffers.out, count));
    runtime.wait(handle);
    require(runtime.status(handle) == SubmissionState::Completed,
            "ordinary AddFloat status is not terminal Completed");
    compare_add(reference_add(a, b), download_output(runtime, buffers, count), count,
                "ordinary-add", config.seed + sample, &a, &b);
  }
  runtime.shutdown();
  return {};
}
ScenarioResult persistent_correctness(const Config &config) {
  Runtime runtime(RuntimeConfig{0, ArenaConfig{64U * 1024U * 1024U, 0}, 16});
  runtime.start();
  const auto buffers = allocate_triple(runtime, 4099);
  const auto a = make_values(4099, config.seed, 3);
  const auto b = make_values(4099, config.seed, 4);
  upload_inputs(runtime, buffers, a, b);
  const auto epoch = runtime.begin_epoch();
  require(runtime.epoch_status(epoch).state == EpochState::Active,
          "begin_epoch returned before public Active state");
  std::vector<SubmissionHandle> submissions;
  for (const auto count : {std::size_t{3}, std::size_t{129}, std::size_t{4099}})
    submissions.push_back(
        runtime.submit(epoch, add_work(buffers.a, buffers.b, buffers.out, count)));
  for (const auto submission : submissions) {
    runtime.wait(submission);
    require(runtime.status(submission) == SubmissionState::Completed,
            "persistent submission did not complete");
  }
  runtime.drain_epoch(epoch);
  require(runtime.epoch_status(epoch).state == EpochState::Retired,
          "persistent epoch did not retire");
  runtime.drain_epoch(epoch);
  for (const auto submission : submissions) {
    require(runtime.status(submission) == SubmissionState::Completed,
            "retired epoch invalidated completed submission status");
    runtime.wait(submission);
  }
  compare_add(reference_add(a, b), download_output(runtime, buffers, 4099), 4099, "persistent-add",
              config.seed);
  const auto stats = runtime.dispatcher_stats();
  require(stats.kernel_launch_count == 1 && stats.commands_published == 3 &&
              stats.commands_completed == 3 && stats.outstanding_commands == 0,
          "persistent public counters do not account for exactly three commands");
  runtime.shutdown();
  return {};
}
ScenarioResult invalid_operations(const Config &config) {
  Runtime runtime(RuntimeConfig{0, {}, 1});
  Runtime foreign;
  runtime.start();
  foreign.start();
  const auto buffers = allocate_triple(runtime, 129);
  const auto foreign_buffers = allocate_triple(foreign, 129);
  auto work = add_work(buffers.a, buffers.b, buffers.out, 129);
  expect_exception<std::invalid_argument>(
      [&] {
        auto invalid = work;
        invalid.element_count = 0;
        (void)runtime.submit(invalid);
      },
      "zero element workload");
  expect_exception<std::out_of_range>(
      [&] {
        auto invalid = work;
        invalid.element_count = 130;
        (void)runtime.submit(invalid);
      },
      "workload larger than buffers");
  expect_exception<std::invalid_argument>(
      [&] {
        (void)runtime.submit(
            add_work(foreign_buffers.a, foreign_buffers.b, foreign_buffers.out, 129));
      },
      "foreign buffer workload");
  expect_exception<std::overflow_error>(
      [&] {
        (void)runtime.submit(add_work(buffers.a, buffers.b, buffers.out,
                                      std::numeric_limits<std::size_t>::max() / sizeof(float) + 1));
      },
      "workload byte-size overflow");

  const auto a = make_values(129, config.seed, 1);
  const auto b = make_values(129, config.seed, 2);
  upload_inputs(runtime, buffers, a, b);
  const auto first = runtime.submit(work);
  expect_exception<std::length_error>([&] { (void)runtime.submit(work); },
                                      "bounded submission capacity");
  expect_exception<std::logic_error>([&] { runtime.release(buffers.a); },
                                     "buffer release while pinned");
  runtime.wait(first);
  compare_add(reference_add(a, b), download_output(runtime, buffers, 129), 129,
              "invalid-operations-recovery", config.seed);
  const auto replacement_submission = runtime.submit(work);
  expect_exception<std::logic_error>([&] { (void)runtime.status(first); },
                                     "reused submission record invalidates stale handle");
  runtime.wait(replacement_submission);

  const auto foreign_epoch = foreign.begin_epoch();
  expect_exception<std::invalid_argument>([&] { (void)runtime.submit(foreign_epoch, work); },
                                          "foreign epoch submission");
  foreign.drain_epoch(foreign_epoch);
  const auto epoch = runtime.begin_epoch();
  runtime.drain_epoch(epoch);
  const auto before = runtime.dispatcher_stats().commands_published;
  expect_exception<std::logic_error>([&] { (void)runtime.submit(epoch, work); },
                                     "submission after epoch admission closed");
  require(runtime.dispatcher_stats().commands_published == before,
          "rejected post-retirement submission was published");
  runtime.shutdown();
  foreign.shutdown();
  return {};
}
} // namespace e2e::scenarios
