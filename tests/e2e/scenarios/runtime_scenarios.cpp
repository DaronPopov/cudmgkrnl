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
ScenarioResult runtime_lifecycle(const Config&) {
  Runtime runtime;
  require(!runtime.is_running(), "new runtime unexpectedly reports Running");
  runtime.start();
  require(runtime.is_running(), "start did not admit runtime operations");
  auto buffers = allocate_triple(runtime, 257);
  const auto a = make_values(257, 71, 1);
  const auto b = make_values(257, 71, 2);
  upload_inputs(runtime, buffers, a, b);
  const auto handle = runtime.submit(add_work(buffers.a, buffers.b, buffers.out, 257));
  runtime.wait(handle);
  require(runtime.status(handle) == SubmissionState::Completed,
          "ordinary submission did not become Completed after wait");
  compare_add(reference_add(a, b), download_output(runtime, buffers, 257), 257,
              "runtime-lifecycle", 71);
  runtime.synchronize();
  runtime.shutdown();
  require(!runtime.is_running(), "shutdown left runtime admitted");
  expect_exception<std::logic_error>([&] { runtime.synchronize(); },
                                    "synchronize after shutdown");
  expect_exception<std::logic_error>([&] { runtime.start(); },
                                    "restart after shutdown");
  return {};
}
ScenarioResult ordinary_smoke_add(const Config& config) {
  Runtime runtime;
  runtime.start();
  const auto buffers = allocate_triple(runtime, 129);
  const auto a = make_values(129, config.seed, 11);
  const auto b = make_values(129, config.seed, 12);
  upload_inputs(runtime, buffers, a, b);
  const auto submission = runtime.submit(add_work(buffers.a, buffers.b, buffers.out, 129));
  runtime.wait(submission);
  require(runtime.status(submission) == SubmissionState::Completed,
          "smoke ordinary submission did not become Completed");
  compare_add(reference_add(a, b), download_output(runtime, buffers, 129), 129,
              "ordinary-smoke", config.seed);
  runtime.shutdown();
  return {};
}
} // namespace e2e::scenarios
