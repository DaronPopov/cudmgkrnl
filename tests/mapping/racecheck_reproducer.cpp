#include "cudmgkrnl/mapping/workload.hpp"
#include "runtime_test_hooks.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using cudmgkrnl::Runtime;
using cudmgkrnl::RuntimeConfig;
using cudmgkrnl::detail::testing::CommandObservation;
using cudmgkrnl::mapping::MappedWorkloadDescriptor;
using cudmgkrnl::mapping::Operation;

std::vector<float> input_values(std::size_t count) {
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i)
    values[i] = static_cast<float>(static_cast<int>(i % 251) - 125) * 0.03125F;
  return values;
}

std::vector<float> output_values(std::size_t count) {
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i)
    values[i] = static_cast<float>(i % 37) * 0.0625F;
  return values;
}

[[noreturn]] void mismatch(const char *label, std::uint32_t workers, std::size_t count,
                           std::uint64_t epoch, std::uint64_t ticket, float alpha,
                           const std::vector<float> &expected, const std::vector<float> &actual,
                           const CommandObservation &observation) {
  const auto it = std::mismatch(expected.begin(), expected.end(), actual.begin(),
                                [](float a, float b) { return std::abs(a - b) <= 1e-5F; });
  const auto index = static_cast<std::size_t>(it.first - expected.begin());
  std::fprintf(stderr,
               "FAIL %s op=SAXPY seq=%llu ticket=%llu epoch=%llu ctas=%u work_items=%zu "
               "logical_block=128 alias=false alpha=%.9g index=%zu expected=%.9g actual=%.9g "
               "abs_diff=%.9g\n",
               label, static_cast<unsigned long long>(ticket),
               static_cast<unsigned long long>(ticket), static_cast<unsigned long long>(epoch),
               workers, count, alpha, index, expected[index], actual[index],
               std::abs(expected[index] - actual[index]));
  const auto begin = index > 2 ? index - 2 : 0;
  const auto end = std::min(index + 3, expected.size());
  for (auto i = begin; i < end; ++i)
    std::fprintf(stderr, "  index=%zu expected=%.9g actual=%.9g\n", i, expected[i], actual[i]);
  const auto &host = observation.host;
  std::fprintf(stderr,
               "HOST_PUBLISHED op=%u ticket=%u elements=%llu logical_block=%u alpha_bits=0x%08x "
               "input=0x%llx output=0x%llx\n",
               host.operation, host.ticket, static_cast<unsigned long long>(host.element_count),
               host.logical_block_size, host.alpha_bits,
               static_cast<unsigned long long>(host.input_pointer),
               static_cast<unsigned long long>(host.output_pointer));
  std::fprintf(stderr, "DEVICE_WRITES mismatch_index=%zu observed_index=%u count=%u slots=%zu\n",
               index, observation.observed_index, observation.worker_write_count,
               observation.workers.size());
  for (std::size_t i = 0; i < observation.workers.size(); ++i) {
    const auto &worker = observation.workers[i];
    if (!worker.ready)
      continue;
    std::fprintf(stderr,
                 "DEVICE_WRITE slot=%zu op=%u ticket=%u elements=%llu logical_block=%u "
                 "alpha_bits=0x%08x input=0x%llx output=0x%llx cta=%u thread=%u "
                 "seq=%u phase=%u index=%u writes=%u input_bits=0x%08x "
                 "first_before=0x%08x first_after=0x%08x "
                 "last_before=0x%08x last_after=0x%08x\n",
                 i, worker.operation, worker.ticket,
                 static_cast<unsigned long long>(worker.element_count), worker.logical_block_size,
                 worker.alpha_bits, static_cast<unsigned long long>(worker.input_pointer),
                 static_cast<unsigned long long>(worker.output_pointer), worker.cta, worker.thread,
                 worker.record_sequence, worker.execution_phase, worker.logical_index,
                 worker.write_count, worker.input_bits, worker.first_output_before_bits,
                 worker.first_output_after_bits, worker.last_output_before_bits,
                 worker.last_output_after_bits);
    std::fprintf(stderr, "DEVICE_ITERATIONS slot=%zu dispatch_iteration=%u logical_iteration=%u\n",
                 i, worker.dispatch_iteration, worker.logical_iteration);
    std::fprintf(stderr,
                 "%s HOST_DEVICE_MATCH op=%u ticket=%u elements=%u alpha_bits=%u input_pointer=%u "
                 "output_pointer=%u\n",
                 label, worker.operation == host.operation, worker.ticket == host.ticket,
                 worker.element_count == host.element_count, worker.alpha_bits == host.alpha_bits,
                 worker.input_pointer == host.input_pointer,
                 worker.output_pointer == host.output_pointer);
  }
  const auto &dispatcher = observation.dispatcher;
  std::fprintf(stderr,
               "DISPATCH_STATE dispatch_count=%u ticket=%u published=%u completed=%u stop=%u "
               "kernel_state=%u "
               "dispatch_exit=%u exit_stage=%u exit_ctas=%u\n",
               dispatcher.dispatch_count, dispatcher.dispatch_ticket, dispatcher.published,
               dispatcher.completed, dispatcher.stop, dispatcher.kernel_state,
               dispatcher.dispatch_exit, dispatcher.exit_stage, dispatcher.exit_ctas);
  throw std::runtime_error("focused mapping CPU oracle mismatch");
}

void print_observation(const char *label, const CommandObservation &observation) {
  const auto &host = observation.host;
  const auto &dispatcher = observation.dispatcher;
  std::fprintf(stderr,
               "%s HOST op=%u ticket=%u elements=%llu block=%u observed_index=%u alpha_bits=0x%08x "
               "input=0x%llx output=0x%llx worker_writes=%u dispatch_count=%u "
               "dispatch_ticket=%u published=%u completed=%u stop=%u kernel_state=%u "
               "exit=%u exit_stage=%u exit_ctas=%u\n",
               label, host.operation, host.ticket,
               static_cast<unsigned long long>(host.element_count), host.logical_block_size,
               observation.observed_index, host.alpha_bits,
               static_cast<unsigned long long>(host.input_pointer),
               static_cast<unsigned long long>(host.output_pointer), observation.worker_write_count,
               dispatcher.dispatch_count, dispatcher.dispatch_ticket, dispatcher.published,
               dispatcher.completed, dispatcher.stop, dispatcher.kernel_state,
               dispatcher.dispatch_exit, dispatcher.exit_stage, dispatcher.exit_ctas);
  for (std::size_t i = 0; i < observation.workers.size(); ++i) {
    const auto &worker = observation.workers[i];
    if (!worker.ready)
      continue;
    std::fprintf(stderr,
                 "%s DEVICE slot=%zu op=%u ticket=%u elements=%llu block=%u alpha_bits=0x%08x "
                 "input=0x%llx output=0x%llx cta=%u thread=%u seq=%u phase=%u index=%u "
                 "writes=%u input_bits=0x%08x "
                 "first_before=0x%08x first_after=0x%08x "
                 "last_before=0x%08x last_after=0x%08x\n",
                 label, i, worker.operation, worker.ticket,
                 static_cast<unsigned long long>(worker.element_count), worker.logical_block_size,
                 worker.alpha_bits, static_cast<unsigned long long>(worker.input_pointer),
                 static_cast<unsigned long long>(worker.output_pointer), worker.cta, worker.thread,
                 worker.record_sequence, worker.execution_phase, worker.logical_index,
                 worker.write_count, worker.input_bits, worker.first_output_before_bits,
                 worker.first_output_after_bits, worker.last_output_before_bits,
                 worker.last_output_after_bits);
    std::fprintf(stderr,
                 "%s WORKER_ITERATIONS slot=%zu dispatch_iteration=%u logical_iteration=%u\n",
                 label, i, worker.dispatch_iteration, worker.logical_iteration);
    std::fprintf(stderr,
                 "%s HOST_DEVICE_MATCH op=%u ticket=%u elements=%u alpha_bits=%u input_pointer=%u "
                 "output_pointer=%u\n",
                 label, worker.operation == host.operation, worker.ticket == host.ticket,
                 worker.element_count == host.element_count, worker.alpha_bits == host.alpha_bits,
                 worker.input_pointer == host.input_pointer,
                 worker.output_pointer == host.output_pointer);
  }
  for (std::size_t i = 0; i < dispatcher.cta_progress.size(); ++i) {
    const auto &cta = dispatcher.cta_progress[i];
    if (cta.phase == 0)
      continue;
    std::fprintf(stderr,
                 "%s CTA_PROGRESS cta=%zu phase=%u ticket=%u consumed=%u "
                 "dispatch_iteration=%u logical_iteration=%u\n",
                 label, i, cta.phase, cta.ticket, cta.consumed, cta.dispatch_iteration,
                 cta.logical_iteration);
  }
  std::fflush(stderr);
}

void drain_with_diagnostics(Runtime &runtime, cudmgkrnl::EpochHandle epoch, std::uint32_t ticket) {
  auto lease = cudmgkrnl::detail::testing::lease_command_observation(runtime, ticket);
  std::atomic<bool> stop_monitor{false};
  CommandObservation latest{};
  std::string monitor_error;
  std::thread monitor;
  try {
    monitor = std::thread([&] {
      try {
        auto report_at = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        while (!stop_monitor.load(std::memory_order_acquire)) {
          latest = cudmgkrnl::detail::testing::read_command_observation(lease);
          const auto now = std::chrono::steady_clock::now();
          if (now >= report_at) {
            print_observation("DRAIN_PROGRESS", latest);
            report_at = now + std::chrono::seconds(1);
          }
          if (latest.dispatcher.kernel_state == 2)
            break;
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        latest = cudmgkrnl::detail::testing::read_command_observation(lease);
      } catch (const std::exception &error) {
        monitor_error = error.what();
      } catch (...) {
        monitor_error = "non-standard diagnostic monitor failure";
      }
      cudmgkrnl::detail::testing::release_command_observation(lease);
    });
  } catch (...) {
    cudmgkrnl::detail::testing::release_command_observation(lease);
    throw;
  }
  try {
    runtime.drain_epoch(epoch);
  } catch (const std::exception &error) {
    stop_monitor.store(true, std::memory_order_release);
    monitor.join();
    std::fprintf(stderr, "DRAIN_FAILURE: %s\n", error.what());
    print_observation("DRAIN_FINAL", latest);
    if (!monitor_error.empty())
      std::fprintf(stderr, "DRAIN_MONITOR_FAILURE: %s\n", monitor_error.c_str());
    // The Runtime retains an uncertain CUDA stream. End only this test process instead of
    // entering an unbounded destructor synchronization during stack unwinding.
    std::_Exit(125);
  }
  stop_monitor.store(true, std::memory_order_release);
  monitor.join();
  print_observation("AFTER_DRAIN", latest);
  if (!monitor_error.empty())
    throw std::runtime_error("Drain monitor failed: " + monitor_error);
}

void verify_one(std::uint32_t workers, std::size_t count, std::size_t observed_index) {
  if (observed_index >= count)
    throw std::invalid_argument("observed index is outside the workload");
  auto phase = [&](const char *name) {
    std::fprintf(stderr, "PHASE single ctas=%u work_items=%zu %s\n", workers, count, name);
    std::fflush(stderr);
  };
  auto x = input_values(count);
  auto expected = output_values(count);
  auto actual = std::vector<float>(count);
  Runtime runtime(RuntimeConfig{0, {}, 4, workers});
  runtime.start();
  const auto xh = runtime.allocate(count * sizeof(float));
  const auto yh = runtime.allocate(count * sizeof(float));
  runtime.upload(xh, x.data(), count * sizeof(float));
  runtime.upload(yh, expected.data(), count * sizeof(float));
  std::vector<float> uploaded(count);
  phase("before-initial-readback");
  runtime.download(yh, uploaded.data(), count * sizeof(float));
  if (uploaded != expected)
    throw std::runtime_error("initial output upload/readback mismatch");
  phase("before-epoch");
  const auto epoch = runtime.begin_epoch();

  constexpr float alpha = 0.5F;
  MappedWorkloadDescriptor work{};
  work.operation = Operation::Saxpy;
  work.input = xh;
  work.output = yh;
  work.geometry = {count, 128};
  work.alpha = alpha;
  cudmgkrnl::detail::testing::arm_command_observation(runtime,
                                                      static_cast<std::uint32_t>(observed_index));
  phase("before-submit");
  const auto submission = runtime.submit(epoch, work);
  phase("before-wait");
  runtime.wait(submission);
  phase("after-wait-before-drain");
  for (std::size_t i = 0; i < count; ++i)
    expected[i] = alpha * x[i] + expected[i];
  drain_with_diagnostics(runtime, epoch, 1);
  const auto retired_observation = cudmgkrnl::detail::testing::read_command_observation(runtime, 1);
  const auto observed_cta = (observed_index / 128) % workers;
  const auto observed_thread = observed_index % 128;
  const auto observation_slot = observed_cta * 128 + observed_thread;
  const auto &worker_observation = retired_observation.workers[observation_slot];
  bool all_ctas_retired = retired_observation.dispatcher.exit_ctas == workers;
  for (std::uint32_t cta = 0; cta < workers; ++cta) {
    const auto &progress = retired_observation.dispatcher.cta_progress[cta];
    all_ctas_retired &= progress.phase == 10 && progress.consumed == 1;
  }
  const auto owner_base = observed_cta * 128 + observed_thread;
  const auto expected_logical_iteration = (observed_index - owner_base) / (workers * 128);
  const auto &published_command = retired_observation.host;
  const bool command_identity_matches =
      published_command.operation == 2 && published_command.ticket == 1 &&
      published_command.element_count == count && published_command.logical_block_size == 128 &&
      published_command.alpha_bits == std::bit_cast<std::uint32_t>(alpha) &&
      published_command.input_pointer == worker_observation.input_pointer &&
      published_command.output_pointer == worker_observation.output_pointer &&
      worker_observation.operation == published_command.operation &&
      worker_observation.ticket == 1 && worker_observation.element_count == count &&
      worker_observation.logical_block_size == 128 &&
      worker_observation.alpha_bits == published_command.alpha_bits &&
      worker_observation.cta == observed_cta && worker_observation.thread == observed_thread;
  const bool exact_once =
      command_identity_matches && worker_observation.ready &&
      worker_observation.logical_index == observed_index && worker_observation.write_count == 1 &&
      worker_observation.record_sequence == 1 && worker_observation.dispatch_iteration != 0 &&
      worker_observation.logical_iteration == expected_logical_iteration &&
      worker_observation.execution_phase == 2;
  if (!exact_once || !all_ctas_retired) {
    print_observation("REGRESSION_FAILURE", retired_observation);
    throw std::runtime_error(
        "focused dispatch did not execute the target exactly once and retire all CTAs");
  }
  phase("after-drain-before-download");
  runtime.download(yh, actual.data(), count * sizeof(float));
  phase("after-download");
  if (runtime.status(submission) != cudmgkrnl::SubmissionState::Completed)
    throw std::runtime_error("single-command submission did not complete");
  if (std::mismatch(expected.begin(), expected.end(), actual.begin(), [](float a, float b) {
        return std::abs(a - b) <= 1e-5F;
      }).first != expected.end())
    mismatch("single", workers, count, epoch.generation(), 1, alpha, expected, actual,
             retired_observation);
  runtime.release(xh);
  runtime.release(yh);
  runtime.shutdown();
  phase("complete");
}

void verify_prefix(std::uint32_t workers, std::size_t count, std::size_t commands) {
  const auto x = input_values(count);
  auto expected = output_values(count);
  std::vector<float> actual(count);
  Runtime runtime(RuntimeConfig{0, {}, 16, workers});
  runtime.start();
  const auto xh = runtime.allocate(count * sizeof(float));
  const auto yh = runtime.allocate(count * sizeof(float));
  runtime.upload(xh, x.data(), count * sizeof(float));
  runtime.upload(yh, expected.data(), count * sizeof(float));
  const auto epoch = runtime.begin_epoch();

  constexpr float alpha = 0.5F;
  cudmgkrnl::detail::testing::arm_command_observation(runtime, 32);
  std::size_t submitted = 0;
  while (submitted < commands) {
    const auto batch = std::min<std::size_t>(3, commands - submitted);
    std::array<cudmgkrnl::SubmissionHandle, 3> handles{};
    for (std::size_t j = 0; j < batch; ++j) {
      MappedWorkloadDescriptor work{};
      work.operation = Operation::Saxpy;
      work.input = xh;
      work.output = yh;
      work.geometry = {count, 128};
      work.alpha = alpha;
      handles[j] = runtime.submit(epoch, work);
    }
    for (std::size_t j = 0; j < batch; ++j)
      runtime.wait(handles[j]);
    for (std::size_t j = 0; j < batch; ++j)
      for (std::size_t i = 0; i < count; ++i)
        expected[i] = alpha * x[i] + expected[i];
    submitted += batch;
  }

  drain_with_diagnostics(runtime, epoch, static_cast<std::uint32_t>(commands));
  const auto retired_observation = cudmgkrnl::detail::testing::read_command_observation(
      runtime, static_cast<std::uint32_t>(commands));
  print_observation("AFTER_DRAIN", retired_observation);
  runtime.download(yh, actual.data(), count * sizeof(float));
  const auto stats = runtime.dispatcher_stats();
  if (std::mismatch(expected.begin(), expected.end(), actual.begin(), [](float a, float b) {
        return std::abs(a - b) <= 1e-5F;
      }).first != expected.end())
    mismatch("prefix", workers, count, epoch.generation(), stats.commands_published, alpha,
             expected, actual, retired_observation);
  runtime.release(xh);
  runtime.release(yh);
  runtime.shutdown();
}

unsigned number(const char *text, const char *name) {
  char *end = nullptr;
  const auto value = std::strtoul(text, &end, 10);
  if (!end || *end || value == 0 || value > 1024)
    throw std::invalid_argument(std::string("invalid ") + name);
  return static_cast<unsigned>(value);
}

unsigned index_number(const char *text) {
  char *end = nullptr;
  const auto value = std::strtoul(text, &end, 10);
  if (!end || *end || value > 0xffffffffUL)
    throw std::invalid_argument("invalid observed index");
  return static_cast<unsigned>(value);
}
} // namespace

int main(int argc, char **argv) {
  try {
    int devices = 0;
    const auto discovery = cudaGetDeviceCount(&devices);
    if (discovery == cudaErrorNoDevice || discovery == cudaErrorInsufficientDriver ||
        (discovery == cudaSuccess && devices == 0))
      return 77;
    if (discovery != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(discovery));
    if (argc == 4 && std::string(argv[1]) == "--repeat") {
      const auto workers = number(argv[2], "CTA count");
      const auto commands = number(argv[3], "command count");
      constexpr std::size_t count = 257;
      for (unsigned prefix = 1; prefix <= commands; ++prefix) {
        verify_prefix(workers, count, prefix);
        std::printf("PASS prefix commands=%u ctas=%u work_items=%zu\n", prefix, workers, count);
      }
      return 0;
    }
    if ((argc == 4 || argc == 5) && std::string(argv[1]) == "--single") {
      const auto workers = number(argv[2], "CTA count");
      const auto count = number(argv[3], "element count");
      const auto observed_index = argc == 5 ? index_number(argv[4]) : 32U;
      verify_one(workers, count, observed_index);
      std::printf("PASS single command ctas=%u work_items=%u\n", workers, count);
      return 0;
    }
    if (argc != 1)
      throw std::invalid_argument("usage: cudmgkrnl_racecheck_reproducer [--repeat CTA COMMANDS | "
                                  "--single CTA ELEMENTS [OBSERVED_INDEX]]");
    constexpr std::array<std::size_t, 15> counts{1,  7,  15, 16, 31, 32,  33, 63,
                                                 64, 65, 95, 96, 97, 127, 128};
    for (const auto workers : {1U, 2U})
      for (const auto count : counts) {
        verify_one(workers, count, std::min<std::size_t>(32, count - 1));
        std::printf("PASS single command ctas=%u work_items=%zu\n", workers, count);
      }
    for (const auto count : {129U, 255U, 256U, 257U, 777U, 1024U, 4097U}) {
      verify_one(2, count, 32);
      std::printf("PASS single command ctas=2 work_items=%u\n", count);
    }
    for (unsigned prefix = 1; prefix <= 24; ++prefix) {
      verify_prefix(2, 257, prefix);
      std::printf("PASS prefix commands=%u ctas=2 work_items=257\n", prefix);
    }
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
