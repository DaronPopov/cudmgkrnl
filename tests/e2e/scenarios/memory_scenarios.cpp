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
ScenarioResult buffer_lifecycle(const Config &config) {
  Runtime runtime;
  Runtime foreign;
  runtime.start();
  foreign.start();
  const auto buffers = allocate_triple(runtime, 129);
  const auto foreign_buffer = foreign.allocate(129 * sizeof(float));
  const auto a = make_values(129, config.seed, 1);
  runtime.upload(buffers.a, a.data(), a.size() * sizeof(float));
  expect_exception<std::invalid_argument>(
      [&] { runtime.upload(foreign_buffer, a.data(), a.size() * sizeof(float)); },
      "foreign runtime buffer upload");
  expect_exception<std::out_of_range>(
      [&] { runtime.upload(buffers.a, a.data(), (a.size() + 1) * sizeof(float)); },
      "out-of-bounds upload");
  runtime.release(buffers.out);
  runtime.synchronize();
  expect_exception<std::logic_error>([&] { runtime.upload(buffers.out, a.data(), sizeof(float)); },
                                     "stale buffer upload");
  const auto replacement = runtime.allocate(129 * sizeof(float));
  require(replacement.valid(), "reused allocation did not return a live handle");
  expect_exception<std::logic_error>([&] { runtime.release(buffers.out); },
                                     "stale buffer release after slot reuse");
  const auto stats = runtime.arena_stats();
  require(stats.live_allocation_count == 3 && stats.logical_live_bytes == 3 * 129 * sizeof(float),
          "logical arena accounting diverged after release and reuse");
  runtime.shutdown();
  foreign.shutdown();
  return {};
}
ScenarioResult runtime_reinitialization(const Config &config) {
  (void)buffer_lifecycle(config);
  Runtime runtime;
  runtime.start();
  const auto buffers = allocate_triple(runtime, 129);
  const auto a = make_values(129, config.seed, 77);
  const auto b = make_values(129, config.seed, 78);
  upload_inputs(runtime, buffers, a, b);
  const auto submission = runtime.submit(add_work(buffers.a, buffers.b, buffers.out, 129));
  runtime.wait(submission);
  compare_add(reference_add(a, b), download_output(runtime, buffers, 129), 129,
              "runtime-reinitialization", config.seed);
  runtime.shutdown();
  return {};
}
ScenarioResult resource_accounting(const Config &) {
  Runtime runtime(RuntimeConfig{0, ArenaConfig{8U * 1024U * 1024U, 0}, 8});
  runtime.start();
  const auto baseline = runtime.arena_stats();
  const auto buffers = allocate_triple(runtime, 257);
  auto stats = runtime.arena_stats();
  require(stats.live_allocation_count == baseline.live_allocation_count + 3 &&
              stats.logical_live_bytes == baseline.logical_live_bytes + 3 * 257 * sizeof(float),
          "allocation did not update documented logical arena counters");
  const auto a = make_values(257, 9, 1);
  const auto b = make_values(257, 9, 2);
  upload_inputs(runtime, buffers, a, b);
  const auto epoch = runtime.begin_epoch();
  const auto submission = runtime.submit(epoch, add_work(buffers.a, buffers.b, buffers.out, 257));
  const auto active = runtime.epoch_status(epoch);
  require(active.commands_admitted == 1 && active.commands_completed == 0 &&
              active.commands_outstanding == 1,
          "epoch counters did not expose the newly admitted outstanding command");
  runtime.wait(submission);
  runtime.drain_epoch(epoch);
  const auto retired = runtime.epoch_status(epoch);
  require(retired.commands_completed == 1 && retired.commands_outstanding == 0,
          "epoch completion and outstanding counters failed to settle");
  for (auto handle : {buffers.a, buffers.b, buffers.out})
    runtime.release(handle);
  runtime.synchronize();
  stats = runtime.arena_stats();
  require(stats.live_allocation_count == baseline.live_allocation_count &&
              stats.logical_live_bytes == baseline.logical_live_bytes,
          "logical allocation accounting did not return to baseline");
  // CUDA pool reserved bytes are observed for reporting only; cache retention is permitted.
  runtime.shutdown();
  return {};
}
} // namespace e2e::scenarios
