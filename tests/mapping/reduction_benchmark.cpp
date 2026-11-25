#include "cudmgkrnl/mapping/reduction.hpp"
#include "cudmgkrnl/runtime.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using namespace cudmgkrnl;
struct Options {
  std::string mode = "both";
  std::string wait_policy = "fixed";
  std::string output = "docs/mapping/pass10-performance-samples.csv";
  std::size_t samples = 25;
  std::size_t warmup = 5;
  std::size_t elements = 0;
  std::uint32_t ctas = 0;
};
std::size_t parse_size(const char *text, const char *option) {
  std::size_t used = 0;
  const auto value = std::stoull(text, &used);
  if (text[used] != '\0')
    throw std::invalid_argument(std::string("invalid value for ") + option);
  return static_cast<std::size_t>(value);
}
Options parse(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--help") {
      std::cout << "cudmgkrnl_reduction_benchmark [--mode both|ordinary|resident] [--elements N] "
                   "[--ctas N] "
                   "[--samples N] [--warmup N] [--wait-policy fixed|adaptive] [--output PATH]\n";
      std::exit(0);
    }
    if (i + 1 == argc)
      throw std::invalid_argument("missing option value");
    const std::string_view flag(argv[i]);
    const char *value = argv[++i];
    if (flag == "--mode")
      options.mode = value;
    else if (flag == "--wait-policy")
      options.wait_policy = value;
    else if (flag == "--output")
      options.output = value;
    else if (flag == "--samples")
      options.samples = parse_size(value, "--samples");
    else if (flag == "--warmup")
      options.warmup = parse_size(value, "--warmup");
    else if (flag == "--elements") {
      options.elements = parse_size(value, "--elements");
      if (options.elements == 0 || options.elements > (1U << 27))
        throw std::invalid_argument("--elements must be in [1, 2^27]");
    } else if (flag == "--ctas") {
      const auto count = parse_size(value, "--ctas");
      if (count == 0 || count > 1024)
        throw std::invalid_argument("--ctas must be in [1,1024]");
      options.ctas = static_cast<std::uint32_t>(count);
    } else
      throw std::invalid_argument("unknown option: " + std::string(flag));
  }
  if (options.mode != "both" && options.mode != "ordinary" && options.mode != "resident")
    throw std::invalid_argument("--mode must be both, ordinary, or resident");
  if (options.wait_policy != "fixed" && options.wait_policy != "adaptive")
    throw std::invalid_argument("--wait-policy must be fixed or adaptive");
  if (options.samples == 0 || options.samples > 1000 || options.warmup > 1000)
    throw std::invalid_argument("samples must be [1,1000] and warmup [0,1000]");
  return options;
}
double elapsed_us(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::micro>(end - start).count();
}
void run_case(std::ofstream &csv, const Options &options, const std::string &gpu_name,
              std::string_view cuda_version, const char *mode, std::size_t elements,
              std::uint32_t ctas) {
  RuntimeConfig config{};
  config.submission_capacity = 16;
  config.persistent_worker_ctas = ctas;
  config.persistent_wait_policy = options.wait_policy == "adaptive"
                                      ? RuntimeConfig::WaitPolicy::Adaptive
                                      : RuntimeConfig::WaitPolicy::FixedSleep50us;
  Runtime runtime(config);
  runtime.start();
  const auto input = runtime.allocate(elements * sizeof(float));
  const auto output = runtime.allocate(sizeof(float));
  std::vector<float> values(elements, 1.0F);
  runtime.upload(input, values.data(), values.size() * sizeof(float));
  EpochHandle epoch{};
  if (std::string_view(mode) == "resident") {
    try {
      epoch = runtime.begin_epoch();
    } catch (const std::exception &error) {
      std::fprintf(stderr, "SKIP resident ctas=%u elements=%zu: %s\n", ctas, elements,
                   error.what());
      runtime.shutdown();
      return;
    }
  }
  const mapping::SumFloatDescriptor descriptor{input, output, elements};
  auto execute = [&] {
    return epoch.valid() ? runtime.submit(epoch, descriptor) : runtime.submit(descriptor);
  };
  for (std::size_t i = 0; i < options.warmup; ++i)
    runtime.wait(execute());
  for (std::size_t sample = 0; sample < options.samples; ++sample) {
    const auto begin = Clock::now();
    const auto submission = execute();
    const auto admitted = Clock::now();
    runtime.wait(submission);
    const auto completed = Clock::now();
    const double admission_us = elapsed_us(begin, admitted);
    const double completion_us = elapsed_us(begin, completed);
    const double input_bytes = static_cast<double>(elements * sizeof(float));
    const double bandwidth = input_bytes / (completion_us * 1000.0);
    csv << mode << ",SumFloat," << elements << ',' << (epoch.valid() ? ctas : 1) << ','
        << options.wait_policy << ',' << sample << ',' << admission_us << ',' << completion_us
        << ",," << input_bytes << ',' << bandwidth << ',' << gpu_name << ',' << cuda_version
        << '\n';
  }
  if (epoch.valid())
    runtime.drain_epoch(epoch);
  float result = 0.0F;
  runtime.download(output, &result, sizeof(result));
  if (result != static_cast<float>(elements))
    throw std::runtime_error("benchmark SumFloat output failed its all-ones oracle");
  runtime.release(input);
  runtime.release(output);
  runtime.synchronize();
  runtime.shutdown();
}
} // namespace

int main(int argc, char **argv) {
  try {
    const auto options = parse(argc, argv);
    int device_count = 0;
    const auto error = cudaGetDeviceCount(&device_count);
    if (error != cudaSuccess || device_count == 0)
      throw std::runtime_error("CUDA device unavailable");
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess)
      throw std::runtime_error("GPU properties unavailable");
    int version = 0;
    if (cudaRuntimeGetVersion(&version) != cudaSuccess)
      throw std::runtime_error("CUDA version unavailable");
    const std::string cuda_version =
        std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
    std::ofstream csv(options.output, std::ios::trunc);
    if (!csv)
      throw std::runtime_error("cannot open CSV output: " + options.output);
    csv << "mode,operation,elements,worker_ctas,wait_policy,sample,admission_us,host_completion_us,"
           "device_elapsed_us,input_bytes,effective_bandwidth_gbps,gpu_name,cuda_version\n";
    csv.precision(12);
    const std::vector<std::size_t> sizes =
        options.elements != 0 ? std::vector<std::size_t>{options.elements}
                              : std::vector<std::size_t>{256, 4096, 65536, 1048576};
    const std::vector<std::uint32_t> ctas =
        options.ctas != 0 ? std::vector<std::uint32_t>{options.ctas}
                          : std::vector<std::uint32_t>{1, 2, 4, 8, 16, 32, 46, 64};
    std::cout << "GPU=" << properties.name << " SM=" << properties.multiProcessorCount
              << " CUDA=" << cuda_version << " wait_policy=" << options.wait_policy
              << " warmup=" << options.warmup << " samples=" << options.samples << '\n';
    for (const auto elements : sizes) {
      if (options.mode != "resident")
        run_case(csv, options, properties.name, cuda_version, "ordinary", elements, 1);
      if (options.mode != "ordinary")
        for (const auto workers : ctas)
          run_case(csv, options, properties.name, cuda_version, "resident", elements, workers);
    }
    csv.close();
    if (!csv)
      throw std::runtime_error("failed writing performance samples");
    std::cout << "wrote " << options.output << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "reduction benchmark failed: %s\n", error.what());
    return 1;
  }
}
