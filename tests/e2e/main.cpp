#include "harness.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

#ifndef CUDMGKRNL_E2E_BUILD_TYPE
#define CUDMGKRNL_E2E_BUILD_TYPE "unknown"
#endif

namespace {
constexpr int kSkip = 77;

class NoGpu final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

void usage() {
  std::cout << "cudmgkrnl_e2e [--list | --suite "
               "smoke|correctness|integration|stress|soak|performance | --all]\n"
               "  [--scenario NAME]\n"
               "  [--seed N] [--iterations N] [--warmup N] [--samples N]\n"
               "  [--json PATH] [--csv PATH]\n";
}

std::uint64_t number(std::string_view text, const char *option) {
  std::size_t used = 0;
  const auto value = std::stoull(std::string(text), &used);
  if (used != text.size())
    throw std::invalid_argument(std::string("Invalid value for ") + option);
  return value;
}

e2e::Config parse(int argc, char **argv, bool &list) {
  e2e::Config config;
  list = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--help" || arg == "-h") {
      usage();
      std::exit(0);
    }
    if (arg == "--list") {
      list = true;
      continue;
    }
    if (arg == "--all") {
      config.suite = "all";
      continue;
    }
    if (i + 1 >= argc)
      throw std::invalid_argument("Missing value after " + std::string(arg));
    const std::string_view value(argv[++i]);
    if (arg == "--suite")
      config.suite = value;
    else if (arg == "--scenario")
      config.suite = value;
    else if (arg == "--seed")
      config.seed = number(value, "--seed");
    else if (arg == "--iterations")
      config.iterations = number(value, "--iterations");
    else if (arg == "--warmup")
      config.warmup = number(value, "--warmup");
    else if (arg == "--samples")
      config.samples = number(value, "--samples");
    else if (arg == "--json")
      config.json_path = value;
    else if (arg == "--csv")
      config.csv_path = value;
    else
      throw std::invalid_argument("Unknown option: " + std::string(arg));
  }
  if (config.iterations == 0 || config.iterations > 1000000)
    throw std::invalid_argument("--iterations must be in [1, 1000000]");
  if (config.warmup > 10000)
    throw std::invalid_argument("--warmup must be <= 10000");
  if (config.samples == 0 || config.samples > 10000)
    throw std::invalid_argument("--samples must be in [1, 10000]");
  const auto scenarios = e2e::register_scenarios();
  const bool valid_suite = config.suite == "all" || config.suite == "smoke" ||
                           config.suite == "correctness" || config.suite == "integration" ||
                           config.suite == "stress" || config.suite == "soak" ||
                           config.suite == "performance";
  const bool valid_scenario =
      std::any_of(scenarios.begin(), scenarios.end(),
                  [&](const auto &scenario) { return scenario.name == config.suite; });
  if (!valid_suite && !valid_scenario)
    throw std::invalid_argument("Unknown suite or scenario: " + config.suite);
  if (!list && std::none_of(scenarios.begin(), scenarios.end(), [&](const auto &scenario) {
        return e2e::scenario_in_suite(scenario, config.suite);
      }))
    throw std::invalid_argument("Suite has no registered scenarios: " + config.suite);
  return config;
}

e2e::GpuInfo gpu_info() {
  e2e::GpuInfo info;
  int count = 0;
  const auto count_error = cudaGetDeviceCount(&count);
  if (count_error == cudaErrorNoDevice || (count_error == cudaSuccess && count == 0))
    throw NoGpu("No CUDA device is available");
  if (count_error != cudaSuccess)
    throw std::runtime_error(std::string("CUDA device discovery failed: ") +
                             cudaGetErrorString(count_error));
  cudaDeviceProp properties{};
  auto error = cudaGetDeviceProperties(&properties, 0);
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
  info.name = properties.name;
  info.compute_major = properties.major;
  info.compute_minor = properties.minor;
  error = cudaRuntimeGetVersion(&info.runtime_version);
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
  error = cudaDriverGetVersion(&info.driver_version);
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
  return info;
}

} // namespace

int main(int argc, char **argv) {
  bool list = false;
  e2e::Config config;
  try {
    config = parse(argc, argv, list);
  } catch (const std::exception &error) {
    std::cerr << "CLI error: " << error.what() << '\n';
    usage();
    return 2;
  }

  const auto scenarios = e2e::register_scenarios();
  if (list) {
    for (const auto &scenario : scenarios)
      std::cout << scenario.category << '\t' << scenario.name << '\t' << scenario.description
                << '\n';
    return 0;
  }

  e2e::GpuInfo gpu;
  try {
    gpu = gpu_info();
  } catch (const NoGpu &error) {
    std::cerr << "SKIP: " << error.what() << '\n';
    return kSkip;
  } catch (const std::exception &error) {
    std::cerr << "CUDA metadata failure: " << error.what() << '\n';
    return 1;
  }
  std::cout << "EBU E2E suite=" << config.suite << " seed=" << config.seed
            << " iterations=" << config.iterations << " GPU=" << gpu.name
            << " SM=" << gpu.compute_major << '.' << gpu.compute_minor << '\n';

  std::vector<e2e::ScenarioRecord> results;
  bool failed = false;
  for (const auto &scenario : scenarios) {
    if (!e2e::scenario_in_suite(scenario, config.suite))
      continue;
    e2e::ScenarioRecord record{scenario.name, scenario.category, scenario.description};
    const auto start = std::chrono::steady_clock::now();
    try {
      auto result = scenario.run(config);
      record.passed = result.passed;
      record.error = std::move(result.error);
      record.measurements = std::move(result.measurements);
      if (!record.passed)
        failed = true;
    } catch (const std::exception &error) {
      record.passed = false;
      record.error = error.what();
      failed = true;
    } catch (...) {
      record.passed = false;
      record.error = "unknown non-standard exception";
      failed = true;
    }
    record.duration_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << (record.passed ? "PASS " : "FAIL ") << record.name << " (" << record.duration_ms
              << " ms)";
    if (!record.error.empty())
      std::cout << ": " << record.error;
    std::cout << '\n';
    for (const auto &measurement : record.measurements)
      e2e::print_measurement_summary(measurement);
    results.push_back(std::move(record));
    // A scenario exception may indicate uncertain device state. Runtime cleanup is conservative;
    // stop here so no later GPU scenario runs in a process with unresolved CUDA work.
    if (failed)
      break;
  }

  try {
    if (!config.json_path.empty())
      e2e::write_json_report(config.json_path, config, gpu, results);
    if (!config.csv_path.empty())
      e2e::write_csv_report(config.csv_path, results);
  } catch (const std::exception &error) {
    std::cerr << "Report output failed: " << error.what() << '\n';
    return 2;
  }
  std::size_t passed = 0;
  for (const auto &result : results)
    passed += result.passed ? 1 : 0;
  std::cout << "Summary: " << passed << '/' << results.size() << " scenarios passed\n";
  return failed ? 1 : 0;
}
