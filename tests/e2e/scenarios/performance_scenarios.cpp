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
double elapsed_ms(const Clock::time_point begin, const Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

template <class Function>
Measurement latency_measurement(std::string name, std::string boundary, std::size_t warmup,
                                std::size_t samples, Function &&function) {
  for (std::size_t i = 0; i < warmup; ++i)
    function();
  Measurement measurement{std::move(name), "ms", std::move(boundary)};
  measurement.samples.reserve(samples);
  for (std::size_t i = 0; i < samples; ++i) {
    const auto begin = Clock::now();
    function();
    measurement.samples.push_back(elapsed_ms(begin, Clock::now()));
  }
  measurement.total_duration_ms =
      std::accumulate(measurement.samples.begin(), measurement.samples.end(), 0.0);
  return measurement;
}

ScenarioResult performance(const Config &config) {
  ScenarioResult result;
  auto add = [&](Measurement measurement) {
    if (measurement.total_duration_ms == 0.0 && measurement.unit == "ms")
      measurement.total_duration_ms =
          std::accumulate(measurement.samples.begin(), measurement.samples.end(), 0.0);
    else if (measurement.total_duration_ms == 0.0 && measurement.unit == "us")
      measurement.total_duration_ms =
          std::accumulate(measurement.samples.begin(), measurement.samples.end(), 0.0) / 1000.0;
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
  auto upload_metric = latency_measurement(
      "host_to_device_upload", "synchronous Runtime::upload call", config.warmup, config.samples,
      [&] {
        runtime.upload(buffers.a, a.data(), a.size() * sizeof(float));
        std::vector<float> too_large(a.size() + 1);
        expect_exception<std::out_of_range>(
            [&] {
              runtime.download(buffers.a, too_large.data(), too_large.size() * sizeof(float));
            },
            "out-of-bounds download");
      });
  upload_metric.operations = config.samples;
  upload_metric.elements = kBenchmarkElements;
  upload_metric.bytes = a.size() * sizeof(float);
  add(std::move(upload_metric));
  std::vector<float> downloaded(kBenchmarkElements);
  auto download_metric = latency_measurement(
      "device_to_host_download", "synchronous Runtime::download call", config.warmup,
      config.samples,
      [&] { runtime.download(buffers.out, downloaded.data(), downloaded.size() * sizeof(float)); });
  download_metric.operations = config.samples;
  download_metric.elements = kBenchmarkElements;
  download_metric.bytes = downloaded.size() * sizeof(float);
  add(std::move(download_metric));

  Measurement ordinary_enqueue{
      "ordinary_submit_call", "us",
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
  Measurement persistent_enqueue{
      "persistent_submit_call", "us",
      "host duration of epoch-scoped Runtime::submit only; no completion wait in this interval"};
  Measurement persistent_e2e{
      "persistent_submit_to_completion", "ms",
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
  compare_add(expected, download_output(runtime, buffers, kBenchmarkElements), kBenchmarkElements,
              "performance-output-check", config.seed);

  auto throughput = [&](bool persistent) {
    constexpr std::size_t batch = 8;
    auto selected_epoch = persistent ? runtime.begin_epoch() : EpochHandle{};
    Measurement commands_per_second{
        persistent ? "persistent_command_throughput" : "ordinary_command_throughput", "commands/s",
        "batch of 8 submits through all corresponding waits"};
    Measurement bytes_per_second{
        persistent ? "persistent_effective_bandwidth" : "ordinary_effective_bandwidth", "bytes/s",
        "12 logical bytes per element times completed element count"};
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
      for (auto &submission : submissions)
        submission = persistent ? runtime.submit(selected_epoch, work) : runtime.submit(work);
      for (const auto submission : submissions)
        runtime.wait(submission);
      const double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
      if (i >= config.warmup) {
        measured_seconds += seconds;
        commands_per_second.samples.push_back(static_cast<double>(batch) / seconds);
        bytes_per_second.samples.push_back(
            static_cast<double>(commands_per_second.bytes / config.samples) / seconds);
      }
    }
    commands_per_second.total_duration_ms = measured_seconds * 1000.0;
    bytes_per_second.total_duration_ms = measured_seconds * 1000.0;
    if (persistent)
      runtime.drain_epoch(selected_epoch);
    return std::array<Measurement, 2>{std::move(commands_per_second), std::move(bytes_per_second)};
  };
  auto ordinary_rates = throughput(false);
  add(std::move(ordinary_rates[0]));
  add(std::move(ordinary_rates[1]));
  auto persistent_rates = throughput(true);
  add(std::move(persistent_rates[0]));
  add(std::move(persistent_rates[1]));

  Measurement activation{"epoch_activation", "ms",
                         "Runtime::begin_epoch call after buffers are prepared"};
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

  for (auto handle : {buffers.a, buffers.b, buffers.out})
    runtime.release(handle);
  runtime.synchronize();
  runtime.shutdown();
  return result;
}
} // namespace e2e::scenarios
