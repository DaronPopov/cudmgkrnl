#include "cudmgkrnl/mapping/workload.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using cudmgkrnl::Runtime;
using cudmgkrnl::RuntimeConfig;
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

[[noreturn]] void mismatch(const char* label, std::uint32_t workers, std::size_t count,
                           std::uint64_t epoch, std::uint64_t ticket, float alpha,
                           const std::vector<float>& expected,
                           const std::vector<float>& actual) {
  const auto it = std::mismatch(expected.begin(), expected.end(), actual.begin(),
                                [](float a, float b) { return std::abs(a - b) <= 1e-5F; });
  const auto index = static_cast<std::size_t>(it.first - expected.begin());
  std::fprintf(stderr,
      "FAIL %s op=SAXPY seq=%llu ticket=%llu epoch=%llu ctas=%u work_items=%zu "
      "logical_block=128 alias=false alpha=%.9g index=%zu expected=%.9g actual=%.9g "
      "abs_diff=%.9g\n",
      label, static_cast<unsigned long long>(ticket),
      static_cast<unsigned long long>(ticket), static_cast<unsigned long long>(epoch), workers,
      count, alpha, index, expected[index], actual[index],
      std::abs(expected[index] - actual[index]));
  const auto begin = index > 2 ? index - 2 : 0;
  const auto end = std::min(index + 3, expected.size());
  for (auto i = begin; i < end; ++i)
    std::fprintf(stderr, "  index=%zu expected=%.9g actual=%.9g\n", i, expected[i], actual[i]);
  throw std::runtime_error("focused mapping CPU oracle mismatch");
}

void verify_one(std::uint32_t workers, std::size_t count) {
  auto phase = [&](const char* name) {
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
  if (uploaded != expected) throw std::runtime_error("initial output upload/readback mismatch");
  phase("before-epoch");
  const auto epoch = runtime.begin_epoch();

  constexpr float alpha = 0.5F;
  MappedWorkloadDescriptor work{};
  work.operation = Operation::Saxpy;
  work.input = xh;
  work.output = yh;
  work.geometry = {count, 128};
  work.alpha = alpha;
  phase("before-submit");
  const auto submission = runtime.submit(epoch, work);
  phase("before-wait");
  runtime.wait(submission);
  phase("after-wait-before-drain");
  for (std::size_t i = 0; i < count; ++i) expected[i] = alpha * x[i] + expected[i];
  runtime.drain_epoch(epoch);
  phase("after-drain-before-download");
  runtime.download(yh, actual.data(), count * sizeof(float));
  phase("after-download");
  if (runtime.status(submission) != cudmgkrnl::SubmissionState::Completed)
    throw std::runtime_error("single-command submission did not complete");
  if (std::mismatch(expected.begin(), expected.end(), actual.begin(),
                    [](float a, float b) { return std::abs(a - b) <= 1e-5F; }).first != expected.end())
    mismatch("single", workers, count, epoch.generation(), 1, alpha, expected, actual);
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
    for (std::size_t j = 0; j < batch; ++j) runtime.wait(handles[j]);
    for (std::size_t j = 0; j < batch; ++j)
      for (std::size_t i = 0; i < count; ++i) expected[i] = alpha * x[i] + expected[i];
    submitted += batch;
  }

  runtime.drain_epoch(epoch);
  runtime.download(yh, actual.data(), count * sizeof(float));
  const auto stats = runtime.dispatcher_stats();
  if (std::mismatch(expected.begin(), expected.end(), actual.begin(),
                    [](float a, float b) { return std::abs(a - b) <= 1e-5F; }).first != expected.end())
    mismatch("prefix", workers, count, epoch.generation(), stats.commands_published,
             alpha, expected, actual);
  runtime.release(xh);
  runtime.release(yh);
  runtime.shutdown();
}

unsigned number(const char* text, const char* name) {
  char* end = nullptr;
  const auto value = std::strtoul(text, &end, 10);
  if (!end || *end || value == 0 || value > 1024)
    throw std::invalid_argument(std::string("invalid ") + name);
  return static_cast<unsigned>(value);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    int devices = 0;
    const auto discovery = cudaGetDeviceCount(&devices);
    if (discovery == cudaErrorNoDevice || discovery == cudaErrorInsufficientDriver ||
        (discovery == cudaSuccess && devices == 0)) return 77;
    if (discovery != cudaSuccess) throw std::runtime_error(cudaGetErrorString(discovery));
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
    if (argc == 4 && std::string(argv[1]) == "--single") {
      const auto workers = number(argv[2], "CTA count");
      const auto count = number(argv[3], "element count");
      verify_one(workers, count);
      std::printf("PASS single command ctas=%u work_items=%u\n", workers, count);
      return 0;
    }
    if (argc != 1) throw std::invalid_argument(
        "usage: cudmgkrnl_racecheck_reproducer [--repeat CTA COMMANDS | --single CTA ELEMENTS]");
    constexpr std::array<std::size_t, 15> counts{
        1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128};
    for (const auto workers : {1U, 2U})
      for (const auto count : counts) {
        verify_one(workers, count);
        std::printf("PASS single command ctas=%u work_items=%zu\n", workers, count);
      }
    for (const auto count : {129U, 255U, 256U, 257U, 777U, 1024U, 4097U}) {
      verify_one(2, count);
      std::printf("PASS single command ctas=2 work_items=%u\n", count);
    }
    for (unsigned prefix = 1; prefix <= 24; ++prefix) {
      verify_prefix(2, 257, prefix);
      std::printf("PASS prefix commands=%u ctas=2 work_items=257\n", prefix);
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
