#include "harness.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace e2e {
namespace {
using Clock = std::chrono::steady_clock;
using namespace cudmgkrnl;
constexpr std::size_t kLargeElements = 1U << 20;
constexpr std::size_t kBenchmarkElements = 1U << 18;

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

template <class Exception, class Function>
void expect_exception(Function&& function, const std::string& message) {
  try {
    function();
  } catch (const Exception&) {
    return;
  } catch (const std::exception& error) {
    throw std::runtime_error(message + ": wrong exception category: " + error.what());
  }
  throw std::runtime_error(message + ": operation unexpectedly succeeded");
}

struct Rng {
  explicit Rng(std::uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  std::uint64_t next() {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545F4914F6CDD1DULL;
  }
  std::uint64_t state;
};

std::vector<float> make_values(std::size_t count, std::uint64_t seed, std::uint64_t lane) {
  Rng rng(seed ^ (lane * 0x9e3779b97f4a7c15ULL));
  std::vector<float> values(count);
  constexpr std::array<float, 12> patterns{
      0.0F, -0.0F, -3.25F, 7.5F, 0.125F, -0.0625F,
      1024.0F, -2048.0F, 0.0009765625F, 31.0F, -0.5F, 2.0F};
  for (std::size_t i = 0; i < count; ++i) {
    const auto choice = static_cast<std::size_t>((rng.next() + i + lane) % patterns.size());
    values[i] = patterns[choice];
  }
  return values;
}

std::vector<float> reference_add(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "CPU oracle input sizes differ");
  std::vector<float> result(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) result[i] = a[i] + b[i];
  return result;
}

void compare_add(const std::vector<float>& expected, const std::vector<float>& actual,
                 std::size_t count, const std::string& scenario, std::uint64_t seed,
                 const std::vector<float>* input_a = nullptr,
                 const std::vector<float>* input_b = nullptr) {
  require(actual.size() >= count && expected.size() >= count,
          scenario + ": result buffer is smaller than expected");
  for (std::size_t i = 0; i < count; ++i) {
    const float e = expected[i];
    const float a = actual[i];
    const bool integer_like = std::trunc(e) == e && std::abs(e) < 16777216.0F;
    const bool equal = integer_like ? (a == e) :
        std::abs(a - e) <= 1.0e-6F + 1.0e-6F * std::abs(e);
    if (!equal) {
      std::ostringstream message;
      message << scenario << ": AddFloat mismatch index=" << i << " expected=" << e
              << " actual=" << a << " count=" << count << " seed=" << seed;
      if (input_a && input_b)
        message << " input_a=" << (*input_a)[i] << " input_b=" << (*input_b)[i];
      throw std::runtime_error(message.str());
    }
  }
}

WorkloadDescriptor add_work(BufferHandle a, BufferHandle b, BufferHandle out,
                            std::size_t count) {
  WorkloadDescriptor work{};
  work.operation = WorkloadOperation::AddFloat;
  work.input_a = a;
  work.input_b = b;
  work.output = out;
  work.element_count = count;
  return work;
}

struct Triple {
  BufferHandle a, b, out;
  std::size_t capacity = 0;
};

Triple allocate_triple(Runtime& runtime, std::size_t count) {
  const auto bytes = count * sizeof(float);
  return {runtime.allocate(bytes), runtime.allocate(bytes), runtime.allocate(bytes), count};
}

void upload_inputs(Runtime& runtime, const Triple& buffers, const std::vector<float>& a,
                   const std::vector<float>& b) {
  require(a.size() <= buffers.capacity && b.size() <= buffers.capacity,
          "input exceeds allocated E2E buffers");
  try {
    runtime.upload(buffers.a, a.data(), a.size() * sizeof(float));
  } catch (const std::exception& error) {
    throw std::runtime_error("upload input A (elements=" + std::to_string(a.size()) + "): " + error.what());
  }
  try {
    runtime.upload(buffers.b, b.data(), b.size() * sizeof(float));
  } catch (const std::exception& error) {
    throw std::runtime_error("upload input B (elements=" + std::to_string(b.size()) + "): " + error.what());
  }
}

std::vector<float> download_output(Runtime& runtime, const Triple& buffers, std::size_t count) {
  std::vector<float> output(count);
  runtime.download(buffers.out, output.data(), output.size() * sizeof(float));
  return output;
}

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

ScenarioResult buffer_lifecycle(const Config& config) {
  Runtime runtime;
  Runtime foreign;
  runtime.start();
  foreign.start();
  const auto buffers = allocate_triple(runtime, 129);
  const auto foreign_buffer = foreign.allocate(129 * sizeof(float));
  const auto a = make_values(129, config.seed, 1);
  runtime.upload(buffers.a, a.data(), a.size() * sizeof(float));
  expect_exception<std::invalid_argument>([&] {
    runtime.upload(foreign_buffer, a.data(), a.size() * sizeof(float));
  }, "foreign runtime buffer upload");
  expect_exception<std::out_of_range>([&] {
    runtime.upload(buffers.a, a.data(), (a.size() + 1) * sizeof(float));
  }, "out-of-bounds upload");
  runtime.release(buffers.out);
  runtime.synchronize();
  expect_exception<std::logic_error>([&] {
    runtime.upload(buffers.out, a.data(), sizeof(float));
  }, "stale buffer upload");
  const auto replacement = runtime.allocate(129 * sizeof(float));
  require(replacement.valid(), "reused allocation did not return a live handle");
  expect_exception<std::logic_error>([&] {
    runtime.release(buffers.out);
  }, "stale buffer release after slot reuse");
  const auto stats = runtime.arena_stats();
  require(stats.live_allocation_count == 3 && stats.logical_live_bytes == 3 * 129 * sizeof(float),
          "logical arena accounting diverged after release and reuse");
  runtime.shutdown();
  foreign.shutdown();
  return {};
}

ScenarioResult runtime_reinitialization(const Config& config) {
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

ScenarioResult ordinary_correctness(const Config& config) {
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

ScenarioResult persistent_correctness(const Config& config) {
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
    submissions.push_back(runtime.submit(epoch, add_work(buffers.a, buffers.b, buffers.out, count)));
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
  compare_add(reference_add(a, b), download_output(runtime, buffers, 4099), 4099,
              "persistent-add", config.seed);
  const auto stats = runtime.dispatcher_stats();
  require(stats.kernel_launch_count == 1 && stats.commands_published == 3 &&
              stats.commands_completed == 3 && stats.outstanding_commands == 0,
          "persistent public counters do not account for exactly three commands");
  runtime.shutdown();
  return {};
}

ScenarioResult sequential_epochs(const Config& config) {
  Runtime runtime(RuntimeConfig{0, ArenaConfig{32U * 1024U * 1024U, 0}, 8});
  runtime.start();
  const auto buffers = allocate_triple(runtime, 513);
  EpochHandle first;
  for (std::uint64_t generation = 0; generation < 2; ++generation) {
    const auto a = make_values(513, config.seed + generation, 5);
    const auto b = make_values(513, config.seed + generation, 6);
    upload_inputs(runtime, buffers, a, b);
    const auto epoch = runtime.begin_epoch();
    if (generation == 0) first = epoch;
    else require(epoch.generation() > first.generation(), "epoch identity did not advance");
    const auto submission = runtime.submit(epoch, add_work(buffers.a, buffers.b, buffers.out, 513));
    runtime.wait(submission);
    runtime.drain_epoch(epoch);
    require(runtime.epoch_status(epoch).state == EpochState::Retired,
            "sequential epoch did not retire");
    compare_add(reference_add(a, b), download_output(runtime, buffers, 513), 513,
                "sequential-epochs", config.seed + generation);
    if (generation == 1) {
      expect_exception<std::logic_error>([&] {
        (void)runtime.submit(first, add_work(buffers.a, buffers.b, buffers.out, 513));
      }, "stale epoch submission into successor");
    }
  }
  const auto stats = runtime.dispatcher_stats();
  require(stats.kernel_launch_count == 2 && stats.commands_published == 2 &&
              stats.commands_completed == 2,
          "sequential epoch counters do not show one launch and completion per epoch");
  runtime.shutdown();
  return {};
}

ScenarioResult invalid_operations(const Config& config) {
  Runtime runtime(RuntimeConfig{0, {}, 1});
  Runtime foreign;
  runtime.start();
  foreign.start();
  const auto buffers = allocate_triple(runtime, 129);
  const auto foreign_buffers = allocate_triple(foreign, 129);
  auto work = add_work(buffers.a, buffers.b, buffers.out, 129);
  expect_exception<std::invalid_argument>([&] {
    auto invalid = work;
    invalid.element_count = 0;
    (void)runtime.submit(invalid);
  }, "zero element workload");
  expect_exception<std::out_of_range>([&] {
    auto invalid = work;
    invalid.element_count = 130;
    (void)runtime.submit(invalid);
  }, "workload larger than buffers");
  expect_exception<std::invalid_argument>([&] {
    (void)runtime.submit(add_work(foreign_buffers.a, foreign_buffers.b,
                                 foreign_buffers.out, 129));
  }, "foreign buffer workload");
  expect_exception<std::overflow_error>([&] {
    (void)runtime.submit(add_work(buffers.a, buffers.b, buffers.out,
                                 std::numeric_limits<std::size_t>::max() / sizeof(float) + 1));
  }, "workload byte-size overflow");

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
  expect_exception<std::invalid_argument>([&] {
    (void)runtime.submit(foreign_epoch, work);
  }, "foreign epoch submission");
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

ScenarioResult resource_accounting(const Config&) {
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
  for (auto handle : {buffers.a, buffers.b, buffers.out}) runtime.release(handle);
  runtime.synchronize();
  stats = runtime.arena_stats();
  require(stats.live_allocation_count == baseline.live_allocation_count &&
              stats.logical_live_bytes == baseline.logical_live_bytes,
          "logical allocation accounting did not return to baseline");
  // CUDA pool reserved bytes are observed for reporting only; cache retention is permitted.
  runtime.shutdown();
  return {};
}

ScenarioResult epoch_history_and_shutdown(const Config&) {
  Runtime runtime(RuntimeConfig{0, {}, 4});
  runtime.start();
  EpochHandle oldest;
  for (int i = 0; i < 66; ++i) {
    const auto epoch = runtime.begin_epoch();
    if (i == 0) oldest = epoch;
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

std::string op_name(unsigned op) {
  switch (op) {
    case 0: return "allocate-release";
    case 1: return "upload";
    case 2: return "download";
    case 3: return "ordinary-submit";
    case 4: return "begin-epoch";
    case 5: return "epoch-submit";
    case 6: return "wait";
    case 7: return "status";
    case 8: return "drain";
    case 9: return "synchronize";
    case 10: return "stale-handle";
    case 11: return "expected-invalid";
    default: return "unknown";
  }
}

ScenarioResult seeded_state_machine(const Config& config, bool soak) {
  const std::size_t operations = soak ? std::max<std::size_t>(config.iterations, 10000)
                                      : config.iterations;
  require(operations <= 100000, "seeded state-machine bounded operation limit is 100000");
  Runtime runtime(RuntimeConfig{0, ArenaConfig{16U * 1024U * 1024U, 0}, 8});
  runtime.start();
  constexpr std::size_t count = 257;
  auto buffers = allocate_triple(runtime, count);
  auto a = make_values(count, config.seed, 101);
  auto b = make_values(count, config.seed, 202);
  upload_inputs(runtime, buffers, a, b);
  auto expected = reference_add(a, b);
  auto work = add_work(buffers.a, buffers.b, buffers.out, count);
  std::optional<EpochHandle> active_epoch;
  std::vector<EpochHandle> retired_epochs;
  std::vector<SubmissionHandle> pending;
  std::vector<std::string> history;
  std::size_t commands = 0;
  std::optional<BufferHandle> scratch;
  bool output_has_work = false;
  Rng random(config.seed);

  auto note = [&](const std::string& op) {
    history.push_back(op);
    if (history.size() > 12) history.erase(history.begin());
  };
  auto verify_output = [&](const std::string& where) {
    if (!output_has_work || active_epoch) return;
    compare_add(expected, download_output(runtime, buffers, count), count, where, config.seed);
    output_has_work = false;
  };
  auto collect_completed = [&] {
    pending.erase(std::remove_if(pending.begin(), pending.end(), [&](SubmissionHandle handle) {
      const auto state = runtime.status(handle);
      require(state == SubmissionState::Executing || state == SubmissionState::Completed,
              "state model observed a failed or cancelled submission");
      return state == SubmissionState::Completed;
    }), pending.end());
    if (pending.empty()) verify_output("seeded-state-machine");
  };
  auto wait_one = [&] {
    if (pending.empty()) return;
    runtime.wait(pending.front());
    require(runtime.status(pending.front()) == SubmissionState::Completed,
            "state model expected waited command to be Completed");
    collect_completed();
  };
  auto drain = [&] {
    if (!active_epoch) return;
    const auto epoch = *active_epoch;
    runtime.drain_epoch(epoch);
    for (std::size_t i = 0; i < pending.size(); ++i) {
      try {
        runtime.wait(pending[i]);
        require(runtime.status(pending[i]) == SubmissionState::Completed,
                "drain did not settle seeded epoch submission");
      } catch (const std::exception& error) {
        throw std::runtime_error("drain-settlement-handle-index=" + std::to_string(i) + ": " + error.what());
      }
    }
    pending.clear();
    require(runtime.epoch_status(epoch).state == EpochState::Retired,
            "model expected drained epoch to be Retired");
    retired_epochs.push_back(epoch);
    active_epoch.reset();
    verify_output("seeded-state-machine-after-drain");
  };

  for (std::size_t index = 0; index < operations; ++index) {
    // A compact forced prefix ensures each run exercises the key model transitions; all later
    // choices are produced by the documented xorshift64* generator.
    unsigned op = 0;
    if (index == 0) op = 11;
    else if (index == 1) op = 3;
    else if (index == 2) op = 6;
    else if (index == 3) op = 4;
    else if (index == 4) op = 5;
    else if (index == 5) op = 7;
    else if (index == 6) op = 8;
    else if (index == 7) op = 10;
    else op = static_cast<unsigned>(random.next() % 12);

    if (active_epoch) {
      if (op == 0 || op == 1 || op == 2 || op == 3 || op == 4 || op == 9) op = 5;
      if (op == 5 && !pending.empty()) op = 6;
    } else if (op == 5 || op == 6 || op == 7 || op == 8) {
      if (op == 5) op = 4;
      else if (pending.empty()) op = 4;
      else op = 6;
    }
    const auto description = "op=" + std::to_string(index) + ":" + op_name(op) +
        (active_epoch ? ":epoch=" + std::to_string(active_epoch->generation()) : ":inactive") +
        ((op == 3 || op == 5) ? ":submission-model-id=" + std::to_string(commands + 1) : "") +
        ":buffers=primary(a,b,out)";
    note(description);
    std::string expected_outcome = "operation follows the public runtime state model";
    try {
      switch (op) {
        case 0: {
          expected_outcome = "allocate or safely release scratch allocation";
          if (!scratch) scratch = runtime.allocate(31 * sizeof(float));
          else {
            runtime.release(*scratch);
            runtime.synchronize();
            expect_exception<std::logic_error>([&] {
              runtime.upload(*scratch, nullptr, 0);
            }, "released scratch buffer must be stale");
            scratch.reset();
          }
          break;
        }
        case 1: {
          expected_outcome = "upload both bounded input arrays while dispatcher is inactive";
          if (!pending.empty()) { wait_one(); break; }
          a = make_values(count, config.seed + index, 301);
          b = make_values(count, config.seed + index, 302);
          expected = reference_add(a, b);
          upload_inputs(runtime, buffers, a, b);
          break;
        }
        case 2: {
          expected_outcome = "download only while inactive and compare when output is current";
          if (!pending.empty()) { wait_one(); break; }
          if (output_has_work) verify_output("seeded-state-machine-download");
          else {
            const auto actual = download_output(runtime, buffers, count);
            require(actual.size() == count, "download returned wrong result length");
          }
          break;
        }
        case 3: {
          expected_outcome = "ordinary AddFloat submission accepted or previously pending work waited";
          if (!pending.empty()) { wait_one(); break; }
          pending.push_back(runtime.submit(work));
          output_has_work = true;
          ++commands;
          break;
        }
        case 4: {
          expected_outcome = "fresh epoch becomes Active after ordinary work settles";
          while (!pending.empty()) wait_one();
          const auto epoch = runtime.begin_epoch();
          if (!retired_epochs.empty())
            require(epoch.generation() > retired_epochs.back().generation(),
                    "seeded epoch generation was not monotonic");
          active_epoch = epoch;
          break;
        }
        case 5: {
          expected_outcome = "active epoch admits exactly one bound AddFloat submission";
          if (!pending.empty()) { wait_one(); break; }
          pending.push_back(runtime.submit(*active_epoch, work));
          output_has_work = true;
          ++commands;
          break;
        }
        case 6: expected_outcome = "wait returns Completed for the oldest pending submission"; wait_one(); break;
        case 7:
          expected_outcome = "status reports a known pending record or public dispatcher/epoch state";
          if (!pending.empty()) { (void)runtime.status(pending.front()); collect_completed(); }
          else if (active_epoch) (void)runtime.epoch_status(*active_epoch);
          else (void)runtime.dispatcher_stats();
          break;
        case 8: expected_outcome = "epoch drain retires all admitted work"; drain(); break;
        case 9:
          expected_outcome = "synchronize only when ordinary execution is active, else settle or drain";
          if (pending.empty() && !active_epoch) runtime.synchronize();
          else if (!pending.empty()) wait_one();
          else drain();
          break;
        case 10:
          expected_outcome = "stale epoch rejects with logic_error; invalid buffer rejects with invalid_argument";
          if (!retired_epochs.empty()) {
            expect_exception<std::logic_error>([&] {
              (void)runtime.submit(retired_epochs.front(), work);
            }, "stale epoch must not authorize work");
          } else {
            expect_exception<std::invalid_argument>([&] { runtime.release(BufferHandle{}); },
                                               "invalid buffer handle");
          }
          break;
        case 11:
          expected_outcome = "zero-count workload rejects with invalid_argument";
          expect_exception<std::invalid_argument>([&] {
            auto invalid = work;
            invalid.element_count = 0;
            (void)runtime.submit(invalid);
          }, "zero-count workload must be rejected");
          break;
      }
    } catch (const std::exception& error) {
      std::ostringstream message;
      message << "seed=" << config.seed << " operation_index=" << index
              << " operation=" << op_name(op) << " expected=" << expected_outcome
              << " actual=exception(" << error.what() << ") history=";
      for (const auto& item : history) message << '[' << item << ']';
      throw std::runtime_error(message.str());
    }
  }

  drain();
  while (!pending.empty()) wait_one();
  if (scratch) {
    runtime.release(*scratch);
    runtime.synchronize();
    scratch.reset();
  }
  verify_output("seeded-state-machine-final");
  const auto before_release = runtime.arena_stats();
  require(before_release.live_allocation_count == (scratch ? 4U : 3U),
          "seeded model allocation count differs from public live handles");
  for (auto handle : {buffers.a, buffers.b, buffers.out}) runtime.release(handle);
  if (scratch) runtime.release(*scratch);
  runtime.synchronize();
  const auto after_release = runtime.arena_stats();
  require(after_release.live_allocation_count == 0 && after_release.logical_live_bytes == 0,
          "seeded model did not retire all logical allocations");
  runtime.shutdown();
  ScenarioResult result;
  result.measurements.push_back(Measurement{
      soak ? "soak_public_operations" : "seeded_public_operations", "operations",
      "number of model operations generated and checked", {static_cast<double>(operations)},
      0, operations, 0});
  result.measurements.push_back(Measurement{
      "accepted_addfloat_commands", "commands", "ordinary and epoch submissions accepted",
      {static_cast<double>(commands)}, 0, commands, 0});
  return result;
}

double elapsed_ms(const Clock::time_point begin, const Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

template <class Function>
Measurement latency_measurement(std::string name, std::string boundary,
                                std::size_t warmup, std::size_t samples, Function&& function) {
  for (std::size_t i = 0; i < warmup; ++i) function();
  Measurement measurement{std::move(name), "ms", std::move(boundary)};
  measurement.samples.reserve(samples);
  for (std::size_t i = 0; i < samples; ++i) {
    const auto begin = Clock::now();
    function();
    measurement.samples.push_back(elapsed_ms(begin, Clock::now()));
  }
  measurement.total_duration_ms = std::accumulate(measurement.samples.begin(),
                                                   measurement.samples.end(), 0.0);
  return measurement;
}

ScenarioResult performance(const Config& config) {
  ScenarioResult result;
  auto add = [&](Measurement measurement) {
    if (measurement.total_duration_ms == 0.0 && measurement.unit == "ms")
      measurement.total_duration_ms = std::accumulate(measurement.samples.begin(),
                                                       measurement.samples.end(), 0.0);
    else if (measurement.total_duration_ms == 0.0 && measurement.unit == "us")
      measurement.total_duration_ms = std::accumulate(measurement.samples.begin(),
          measurement.samples.end(), 0.0) / 1000.0;
    result.measurements.push_back(std::move(measurement));
  };

  Measurement startup{"runtime_startup", "ms", "Runtime::start call; excludes construction"};
  Measurement shutdown{"runtime_shutdown", "ms", "Runtime::shutdown call"};
  for (std::size_t i = 0; i < config.warmup + config.samples; ++i) {
    Runtime runtime;
    auto begin = Clock::now();
    runtime.start();
    const auto started = Clock::now();
    runtime.shutdown();
    const auto stopped = Clock::now();
    if (i >= config.warmup) {
      startup.samples.push_back(elapsed_ms(begin, started));
      shutdown.samples.push_back(elapsed_ms(started, stopped));
    }
  }
  add(std::move(startup));
  add(std::move(shutdown));

  Runtime runtime(RuntimeConfig{0, ArenaConfig{64U * 1024U * 1024U, 0}, 16});
  runtime.start();
  const auto buffers = allocate_triple(runtime, kBenchmarkElements);
  const auto a = make_values(kBenchmarkElements, config.seed, 401);
  const auto b = make_values(kBenchmarkElements, config.seed, 402);
  upload_inputs(runtime, buffers, a, b);
  const auto expected = reference_add(a, b);
  auto work = add_work(buffers.a, buffers.b, buffers.out, kBenchmarkElements);

  Measurement allocation{"buffer_allocation", "ms",
      "Runtime::allocate call including pool readiness synchronization"};
  Measurement release{"buffer_release", "ms", "Runtime::release call including its stream drain"};
  for (std::size_t i = 0; i < config.warmup + config.samples; ++i) {
    const auto alloc_begin = Clock::now();
    const auto handle = runtime.allocate(4096);
    const auto alloc_end = Clock::now();
    const auto release_begin = Clock::now();
    runtime.release(handle);
    const auto release_end = Clock::now();
    runtime.synchronize();
    if (i >= config.warmup) {
      allocation.samples.push_back(elapsed_ms(alloc_begin, alloc_end));
      release.samples.push_back(elapsed_ms(release_begin, release_end));
    }
  }
  allocation.bytes = 4096;
  allocation.operations = config.samples;
  release.bytes = 4096;
  release.operations = config.samples;
  add(std::move(allocation));
  add(std::move(release));
  auto upload_metric = latency_measurement("host_to_device_upload", "synchronous Runtime::upload call",
      config.warmup, config.samples, [&] {
        runtime.upload(buffers.a, a.data(), a.size() * sizeof(float));
  std::vector<float> too_large(a.size() + 1);
  expect_exception<std::out_of_range>([&] {
    runtime.download(buffers.a, too_large.data(), too_large.size() * sizeof(float));
  }, "out-of-bounds download");
      });
  upload_metric.operations = config.samples;
  upload_metric.elements = kBenchmarkElements;
  upload_metric.bytes = a.size() * sizeof(float);
  add(std::move(upload_metric));
  std::vector<float> downloaded(kBenchmarkElements);
  auto download_metric = latency_measurement("device_to_host_download", "synchronous Runtime::download call",
      config.warmup, config.samples, [&] {
        runtime.download(buffers.out, downloaded.data(), downloaded.size() * sizeof(float));
      });
  download_metric.operations = config.samples;
  download_metric.elements = kBenchmarkElements;
  download_metric.bytes = downloaded.size() * sizeof(float);
  add(std::move(download_metric));

  Measurement ordinary_enqueue{"ordinary_submit_call", "us",
      "host duration of Runtime::submit only; no completion wait in this interval"};
  Measurement ordinary_e2e{"ordinary_submit_to_completion", "ms",
      "from immediately before submit through Runtime::wait completion"};
  for (std::size_t i = 0; i < config.warmup + config.samples; ++i) {
    const auto begin = Clock::now();
    const auto submission = runtime.submit(work);
    const auto submitted = Clock::now();
    runtime.wait(submission);
    const auto completed = Clock::now();
    if (i >= config.warmup) {
      ordinary_enqueue.samples.push_back(
          std::chrono::duration<double, std::micro>(submitted - begin).count());
      ordinary_e2e.samples.push_back(elapsed_ms(begin, completed));
    }
  }
  ordinary_e2e.elements = kBenchmarkElements;
  ordinary_e2e.operations = config.samples;
  ordinary_e2e.bytes = kBenchmarkElements * sizeof(float) * 3 * config.samples;
  ordinary_enqueue.operations = config.samples;
  add(std::move(ordinary_enqueue));
  add(std::move(ordinary_e2e));

  const auto epoch = runtime.begin_epoch();
  Measurement persistent_enqueue{"persistent_submit_call", "us",
      "host duration of epoch-scoped Runtime::submit only; no completion wait in this interval"};
  Measurement persistent_e2e{"persistent_submit_to_completion", "ms",
      "from immediately before submit through completion observed by Runtime::wait"};
  for (std::size_t i = 0; i < config.warmup + config.samples; ++i) {
    const auto begin = Clock::now();
    const auto submission = runtime.submit(epoch, work);
    const auto submitted = Clock::now();
    runtime.wait(submission);
    const auto completed = Clock::now();
    if (i >= config.warmup) {
      persistent_enqueue.samples.push_back(
          std::chrono::duration<double, std::micro>(submitted - begin).count());
      persistent_e2e.samples.push_back(elapsed_ms(begin, completed));
    }
  }
  persistent_e2e.elements = kBenchmarkElements;
  persistent_e2e.operations = config.samples;
  persistent_e2e.bytes = kBenchmarkElements * sizeof(float) * 3 * config.samples;
  persistent_enqueue.operations = config.samples;
  add(std::move(persistent_enqueue));
  add(std::move(persistent_e2e));
  runtime.drain_epoch(epoch);
  compare_add(expected, download_output(runtime, buffers, kBenchmarkElements),
              kBenchmarkElements, "performance-output-check", config.seed);

  auto throughput = [&](bool persistent) {
    constexpr std::size_t batch = 8;
    auto selected_epoch = persistent ? runtime.begin_epoch() : EpochHandle{};
    Measurement commands_per_second{
        persistent ? "persistent_command_throughput" : "ordinary_command_throughput",
        "commands/s", "batch of 8 submits through all corresponding waits"};
    Measurement bytes_per_second{
        persistent ? "persistent_effective_bandwidth" : "ordinary_effective_bandwidth",
        "bytes/s", "12 logical bytes per element times completed element count"};
    commands_per_second.elements = kBenchmarkElements;
    commands_per_second.operations = batch * config.samples;
    commands_per_second.bytes = batch * config.samples * kBenchmarkElements * sizeof(float) * 3;
    bytes_per_second.elements = kBenchmarkElements;
    bytes_per_second.operations = batch * config.samples;
    bytes_per_second.bytes = commands_per_second.bytes;
    double measured_seconds = 0.0;
    for (std::size_t i = 0; i < config.warmup + config.samples; ++i) {
      const auto begin = Clock::now();
      std::array<SubmissionHandle, batch> submissions{};
      for (auto& submission : submissions)
        submission = persistent ? runtime.submit(selected_epoch, work) : runtime.submit(work);
      for (const auto submission : submissions) runtime.wait(submission);
      const double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
      if (i >= config.warmup) {
        measured_seconds += seconds;
        commands_per_second.samples.push_back(static_cast<double>(batch) / seconds);
        bytes_per_second.samples.push_back(static_cast<double>(commands_per_second.bytes /
            config.samples) / seconds);
      }
    }
    commands_per_second.total_duration_ms = measured_seconds * 1000.0;
    bytes_per_second.total_duration_ms = measured_seconds * 1000.0;
    if (persistent) runtime.drain_epoch(selected_epoch);
    return std::array<Measurement, 2>{std::move(commands_per_second), std::move(bytes_per_second)};
  };
  auto ordinary_rates = throughput(false);
  add(std::move(ordinary_rates[0]));
  add(std::move(ordinary_rates[1]));
  auto persistent_rates = throughput(true);
  add(std::move(persistent_rates[0]));
  add(std::move(persistent_rates[1]));

  Measurement activation{"epoch_activation", "ms", "Runtime::begin_epoch call after buffers are prepared"};
  Measurement drain{"epoch_drain", "ms", "Runtime::drain_epoch call with no outstanding commands"};
  Measurement replacement{"sequential_epoch_replacement", "ms",
      "drain epoch A plus begin epoch B; same allocations retained"};
  for (std::size_t i = 0; i < config.warmup + config.samples; ++i) {
    auto begin = Clock::now();
    auto current = runtime.begin_epoch();
    auto active = Clock::now();
    runtime.drain_epoch(current);
    auto retired = Clock::now();
    auto a_epoch = runtime.begin_epoch();
    const auto replace_begin = Clock::now();
    runtime.drain_epoch(a_epoch);
    current = runtime.begin_epoch();
    const auto replace_end = Clock::now();
    runtime.drain_epoch(current);
    if (i >= config.warmup) {
      activation.samples.push_back(elapsed_ms(begin, active));
      drain.samples.push_back(elapsed_ms(active, retired));
      replacement.samples.push_back(elapsed_ms(replace_begin, replace_end));
    }
  }
  add(std::move(activation));
  add(std::move(drain));
  add(std::move(replacement));

  for (auto handle : {buffers.a, buffers.b, buffers.out}) runtime.release(handle);
  runtime.synchronize();
  runtime.shutdown();
  return result;
}

}  // namespace

std::vector<Scenario> register_scenarios() {
  return {
      {"runtime-lifecycle", "smoke", "start, execute, synchronize, shutdown, and post-shutdown contract", runtime_lifecycle},
      {"ordinary-add", "smoke", "one ordinary AddFloat with CPU-oracle checking", ordinary_smoke_add},
      {"ordinary-boundaries", "correctness", "AddFloat correctness at dispatch and irregular size boundaries", ordinary_correctness},
      {"buffer-lifecycle", "correctness", "buffer upload/download ownership, stale and foreign handles", buffer_lifecycle},
      {"runtime-reinitialization", "integration", "start new runtimes after pool release and slot reuse", runtime_reinitialization},
      {"persistent-add", "correctness", "multiple epoch-scoped commands, completion and retirement", persistent_correctness},
      {"sequential-epochs", "integration", "same runtime allocations reused across retired epochs", sequential_epochs},
      {"invalid-operations", "integration", "documented invalid input categories and bounded capacity", invalid_operations},
      {"resource-accounting", "integration", "logical live allocations and epoch command counters", resource_accounting},
      {"epoch-history-shutdown", "integration", "bounded retirement history and active-epoch shutdown", epoch_history_and_shutdown},
      {"seeded-state-machine", "stress", "reproducible public-operation state model", [](const Config& c) { return seeded_state_machine(c, false); }},
      {"seeded-soak", "soak", "bounded long seeded operation/resource soak", [](const Config& c) { return seeded_state_machine(c, true); }},
      {"performance", "performance", "runtime, memory, submission, epoch and throughput measurements", performance},
  };
}

bool scenario_in_suite(const Scenario& scenario, const std::string& suite) {
  if (scenario.name == suite) return true;
  if (suite == "all") return true;
  if (suite == "smoke") return scenario.category == "smoke";
  if (suite == "correctness") return scenario.category == "smoke" || scenario.category == "correctness";
  if (suite == "integration") return scenario.category == "smoke" ||
      scenario.category == "correctness" || scenario.category == "integration";
  if (suite == "stress") return scenario.category == "stress";
  if (suite == "soak") return scenario.category == "soak";
  if (suite == "performance") return scenario.category == "performance";
  return false;
}

}  // namespace e2e
