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
ScenarioResult sequential_epochs(const Config &config) {
  Runtime runtime(RuntimeConfig{0, ArenaConfig{32U * 1024U * 1024U, 0}, 8});
  runtime.start();
  const auto buffers = allocate_triple(runtime, 513);
  EpochHandle first;
  for (std::uint64_t generation = 0; generation < 2; ++generation) {
    const auto a = make_values(513, config.seed + generation, 5);
    const auto b = make_values(513, config.seed + generation, 6);
    upload_inputs(runtime, buffers, a, b);
    const auto epoch = runtime.begin_epoch();
    if (generation == 0)
      first = epoch;
    else
      require(epoch.generation() > first.generation(), "epoch identity did not advance");
    const auto submission = runtime.submit(epoch, add_work(buffers.a, buffers.b, buffers.out, 513));
    runtime.wait(submission);
    runtime.drain_epoch(epoch);
    require(runtime.epoch_status(epoch).state == EpochState::Retired,
            "sequential epoch did not retire");
    compare_add(reference_add(a, b), download_output(runtime, buffers, 513), 513,
                "sequential-epochs", config.seed + generation);
    if (generation == 1) {
      expect_exception<std::logic_error>(
          [&] { (void)runtime.submit(first, add_work(buffers.a, buffers.b, buffers.out, 513)); },
          "stale epoch submission into successor");
    }
  }
  const auto stats = runtime.dispatcher_stats();
  require(stats.kernel_launch_count == 2 && stats.commands_published == 2 &&
              stats.commands_completed == 2,
          "sequential epoch counters do not show one launch and completion per epoch");
  runtime.shutdown();
  return {};
}
ScenarioResult epoch_history_and_shutdown(const Config &) {
  Runtime runtime(RuntimeConfig{0, {}, 4});
  runtime.start();
  EpochHandle oldest;
  for (int i = 0; i < 66; ++i) {
    const auto epoch = runtime.begin_epoch();
    if (i == 0)
      oldest = epoch;
    runtime.drain_epoch(epoch);
  }
  expect_exception<std::logic_error>([&] { (void)runtime.epoch_status(oldest); },
                                     "expired bounded epoch history handle");
  const auto active = runtime.begin_epoch();
  runtime.shutdown();
  const auto stats = runtime.dispatcher_stats();
  require(!runtime.is_running() && runtime.epoch_status(active).state == EpochState::Retired &&
              stats.kernel_launch_count == 67 && stats.commands_published == 0 &&
              stats.commands_completed == 0 && stats.outstanding_commands == 0,
          "shutdown did not safely retire an active persistent dispatcher");
  return {};
}
} // namespace e2e::scenarios
