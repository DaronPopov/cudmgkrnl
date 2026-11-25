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
std::string op_name(unsigned op) {
  switch (op) {
  case 0:
    return "allocate-release";
  case 1:
    return "upload";
  case 2:
    return "download";
  case 3:
    return "ordinary-submit";
  case 4:
    return "begin-epoch";
  case 5:
    return "epoch-submit";
  case 6:
    return "wait";
  case 7:
    return "status";
  case 8:
    return "drain";
  case 9:
    return "synchronize";
  case 10:
    return "stale-handle";
  case 11:
    return "expected-invalid";
  default:
    return "unknown";
  }
}

ScenarioResult seeded_state_machine(const Config &config, bool soak) {
  const std::size_t operations =
      soak ? std::max<std::size_t>(config.iterations, 10000) : config.iterations;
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

  auto note = [&](const std::string &op) {
    history.push_back(op);
    if (history.size() > 12)
      history.erase(history.begin());
  };
  auto verify_output = [&](const std::string &where) {
    if (!output_has_work || active_epoch)
      return;
    compare_add(expected, download_output(runtime, buffers, count), count, where, config.seed);
    output_has_work = false;
  };
  auto collect_completed = [&] {
    pending.erase(std::remove_if(pending.begin(), pending.end(),
                                 [&](SubmissionHandle handle) {
                                   const auto state = runtime.status(handle);
                                   require(state == SubmissionState::Executing ||
                                               state == SubmissionState::Completed,
                                           "state model observed a failed or cancelled submission");
                                   return state == SubmissionState::Completed;
                                 }),
                  pending.end());
    if (pending.empty())
      verify_output("seeded-state-machine");
  };
  auto wait_one = [&] {
    if (pending.empty())
      return;
    runtime.wait(pending.front());
    require(runtime.status(pending.front()) == SubmissionState::Completed,
            "state model expected waited command to be Completed");
    collect_completed();
  };
  auto drain = [&] {
    if (!active_epoch)
      return;
    const auto epoch = *active_epoch;
    runtime.drain_epoch(epoch);
    for (std::size_t i = 0; i < pending.size(); ++i) {
      try {
        runtime.wait(pending[i]);
        require(runtime.status(pending[i]) == SubmissionState::Completed,
                "drain did not settle seeded epoch submission");
      } catch (const std::exception &error) {
        throw std::runtime_error("drain-settlement-handle-index=" + std::to_string(i) + ": " +
                                 error.what());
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
    if (index == 0)
      op = 11;
    else if (index == 1)
      op = 3;
    else if (index == 2)
      op = 6;
    else if (index == 3)
      op = 4;
    else if (index == 4)
      op = 5;
    else if (index == 5)
      op = 7;
    else if (index == 6)
      op = 8;
    else if (index == 7)
      op = 10;
    else
      op = static_cast<unsigned>(random.next() % 12);

    if (active_epoch) {
      if (op == 0 || op == 1 || op == 2 || op == 3 || op == 4 || op == 9)
        op = 5;
      if (op == 5 && !pending.empty())
        op = 6;
    } else if (op == 5 || op == 6 || op == 7 || op == 8) {
      if (op == 5)
        op = 4;
      else if (pending.empty())
        op = 4;
      else
        op = 6;
    }
    const auto description =
        "op=" + std::to_string(index) + ":" + op_name(op) +
        (active_epoch ? ":epoch=" + std::to_string(active_epoch->generation()) : ":inactive") +
        ((op == 3 || op == 5) ? ":submission-model-id=" + std::to_string(commands + 1) : "") +
        ":buffers=primary(a,b,out)";
    note(description);
    std::string expected_outcome = "operation follows the public runtime state model";
    try {
      switch (op) {
      case 0: {
        expected_outcome = "allocate or safely release scratch allocation";
        if (!scratch)
          scratch = runtime.allocate(31 * sizeof(float));
        else {
          runtime.release(*scratch);
          runtime.synchronize();
          expect_exception<std::logic_error>([&] { runtime.upload(*scratch, nullptr, 0); },
                                             "released scratch buffer must be stale");
          scratch.reset();
        }
        break;
      }
      case 1: {
        expected_outcome = "upload both bounded input arrays while dispatcher is inactive";
        if (!pending.empty()) {
          wait_one();
          break;
        }
        a = make_values(count, config.seed + index, 301);
        b = make_values(count, config.seed + index, 302);
        expected = reference_add(a, b);
        upload_inputs(runtime, buffers, a, b);
        break;
      }
      case 2: {
        expected_outcome = "download only while inactive and compare when output is current";
        if (!pending.empty()) {
          wait_one();
          break;
        }
        if (output_has_work)
          verify_output("seeded-state-machine-download");
        else {
          const auto actual = download_output(runtime, buffers, count);
          require(actual.size() == count, "download returned wrong result length");
        }
        break;
      }
      case 3: {
        expected_outcome =
            "ordinary AddFloat submission accepted or previously pending work waited";
        if (!pending.empty()) {
          wait_one();
          break;
        }
        pending.push_back(runtime.submit(work));
        output_has_work = true;
        ++commands;
        break;
      }
      case 4: {
        expected_outcome = "fresh epoch becomes Active after ordinary work settles";
        while (!pending.empty())
          wait_one();
        const auto epoch = runtime.begin_epoch();
        if (!retired_epochs.empty())
          require(epoch.generation() > retired_epochs.back().generation(),
                  "seeded epoch generation was not monotonic");
        active_epoch = epoch;
        break;
      }
      case 5: {
        expected_outcome = "active epoch admits exactly one bound AddFloat submission";
        if (!pending.empty()) {
          wait_one();
          break;
        }
        pending.push_back(runtime.submit(*active_epoch, work));
        output_has_work = true;
        ++commands;
        break;
      }
      case 6:
        expected_outcome = "wait returns Completed for the oldest pending submission";
        wait_one();
        break;
      case 7:
        expected_outcome = "status reports a known pending record or public dispatcher/epoch state";
        if (!pending.empty()) {
          (void)runtime.status(pending.front());
          collect_completed();
        } else if (active_epoch)
          (void)runtime.epoch_status(*active_epoch);
        else
          (void)runtime.dispatcher_stats();
        break;
      case 8:
        expected_outcome = "epoch drain retires all admitted work";
        drain();
        break;
      case 9:
        expected_outcome =
            "synchronize only when ordinary execution is active, else settle or drain";
        if (pending.empty() && !active_epoch)
          runtime.synchronize();
        else if (!pending.empty())
          wait_one();
        else
          drain();
        break;
      case 10:
        expected_outcome =
            "stale epoch rejects with logic_error; invalid buffer rejects with invalid_argument";
        if (!retired_epochs.empty()) {
          expect_exception<std::logic_error>(
              [&] { (void)runtime.submit(retired_epochs.front(), work); },
              "stale epoch must not authorize work");
        } else {
          expect_exception<std::invalid_argument>([&] { runtime.release(BufferHandle{}); },
                                                  "invalid buffer handle");
        }
        break;
      case 11:
        expected_outcome = "zero-count workload rejects with invalid_argument";
        expect_exception<std::invalid_argument>(
            [&] {
              auto invalid = work;
              invalid.element_count = 0;
              (void)runtime.submit(invalid);
            },
            "zero-count workload must be rejected");
        break;
      }
    } catch (const std::exception &error) {
      std::ostringstream message;
      message << "seed=" << config.seed << " operation_index=" << index
              << " operation=" << op_name(op) << " expected=" << expected_outcome
              << " actual=exception(" << error.what() << ") history=";
      for (const auto &item : history)
        message << '[' << item << ']';
      throw std::runtime_error(message.str());
    }
  }

  drain();
  while (!pending.empty())
    wait_one();
  if (scratch) {
    runtime.release(*scratch);
    runtime.synchronize();
    scratch.reset();
  }
  verify_output("seeded-state-machine-final");
  const auto before_release = runtime.arena_stats();
  require(before_release.live_allocation_count == (scratch ? 4U : 3U),
          "seeded model allocation count differs from public live handles");
  for (auto handle : {buffers.a, buffers.b, buffers.out})
    runtime.release(handle);
  if (scratch)
    runtime.release(*scratch);
  runtime.synchronize();
  const auto after_release = runtime.arena_stats();
  require(after_release.live_allocation_count == 0 && after_release.logical_live_bytes == 0,
          "seeded model did not retire all logical allocations");
  runtime.shutdown();
  ScenarioResult result;
  result.measurements.push_back(
      Measurement{soak ? "soak_public_operations" : "seeded_public_operations",
                  "operations",
                  "number of model operations generated and checked",
                  {static_cast<double>(operations)},
                  0,
                  operations,
                  0});
  result.measurements.push_back(Measurement{"accepted_addfloat_commands",
                                            "commands",
                                            "ordinary and epoch submissions accepted",
                                            {static_cast<double>(commands)},
                                            0,
                                            commands,
                                            0});
  return result;
}
} // namespace e2e::scenarios
