#include "cudmgkrnl/mapping/workload.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <time.h>
#include <vector>

namespace {
using namespace cudmgkrnl;
using mapping::MappedWorkloadDescriptor;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

double ms(Clock::duration d) {
  return std::chrono::duration<double, std::milli>(d).count();
}
timespec cpu_now() {
  timespec value{};
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &value);
  return value;
}
double cpu_ms(timespec start) {
  const auto finish = cpu_now();
  const auto sec = finish.tv_sec - start.tv_sec;
  const auto nsec = finish.tv_nsec - start.tv_nsec;
  return 1000.0 * (static_cast<double>(sec) + static_cast<double>(nsec) / 1.0e9);
}
double percentile(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  return v[static_cast<std::size_t>((v.size() - 1) * p)];
}

struct PollResult {
  double wall_ms;
  double cpu_ms;
  std::uint64_t polls;
  double requested_sleep_ms;
  double sleep_ms;
};

PollResult observe(Runtime &runtime, SubmissionHandle handle, const char *policy) {
  const auto begin = Clock::now();
  const auto cpu_start = cpu_now();
  std::uint64_t polls = 0;
  double requested_sleep_ms = 0.0;
  double sleep_ms = 0.0;
  auto delay = 1us;
  while (runtime.status(handle) == SubmissionState::Executing) {
    ++polls;
    if (std::string_view(policy) == "tight")
      continue;
    if (std::string_view(policy) == "adaptive") {
      if (polls <= 64)
        continue;
      delay = std::min(delay * 2, 50us);
    }
    const auto requested = Clock::now();
    auto requested_delay = 0us;
    if (std::string_view(policy) == "sleep1")
      requested_delay = 1us;
    else if (std::string_view(policy) == "sleep5")
      requested_delay = 5us;
    else if (std::string_view(policy) == "sleep10")
      requested_delay = 10us;
    else if (std::string_view(policy) == "status_sleep50us")
      requested_delay = 50us;
    else if (std::string_view(policy) == "adaptive")
      requested_delay = delay;
    std::this_thread::sleep_for(requested_delay);
    requested_sleep_ms += std::chrono::duration<double, std::milli>(requested_delay).count();
    sleep_ms += ms(Clock::now() - requested);
  }
  runtime.wait(handle);
  return {ms(Clock::now() - begin), cpu_ms(cpu_start), polls, requested_sleep_ms, sleep_ms};
}

void poll_sweep() {
  constexpr std::size_t count = 128;
  Runtime runtime(RuntimeConfig{0, {}, 128, 1, 1000});
  runtime.start();
  const auto x = runtime.allocate(count * sizeof(float));
  const auto y = runtime.allocate(count * sizeof(float));
  std::vector<float> input(count, 1.0F), output(count, 0.0F);
  runtime.upload(x, input.data(), count * sizeof(float));
  runtime.upload(y, output.data(), count * sizeof(float));
  const auto epoch = runtime.begin_epoch();
  constexpr std::array policies{"runtime_wait50us", "tight",   "sleep1", "sleep5", "sleep10",
                                "status_sleep50us", "adaptive"};
  for (const auto *policy : policies) {
    std::vector<double> wall, cpu, polls, requested, slept;
    for (int i = 0; i < 55; ++i) {
      MappedWorkloadDescriptor work{};
      work.operation = mapping::Operation::Saxpy;
      work.input = x;
      work.output = y;
      work.geometry = {count, 128};
      work.alpha = 0.0F;
      const auto stats_before = runtime.dispatcher_stats();
      const auto handle = runtime.submit(epoch, work);
      const auto begin = Clock::now();
      const auto cpu_start = cpu_now();
      if (std::string_view(policy) == "runtime_wait50us") {
        runtime.wait(handle);
        const auto stats_after = runtime.dispatcher_stats();
        if (i >= 5) {
          wall.push_back(ms(Clock::now() - begin));
          cpu.push_back(cpu_ms(cpu_start));
          polls.push_back(static_cast<double>(stats_after.host_wait_poll_iterations -
                                              stats_before.host_wait_poll_iterations));
          requested.push_back(static_cast<double>(stats_after.host_wait_requested_sleep_ns -
                                                  stats_before.host_wait_requested_sleep_ns) /
                              1.0e6);
          slept.push_back(static_cast<double>(stats_after.host_wait_observed_sleep_ns -
                                              stats_before.host_wait_observed_sleep_ns) /
                          1.0e6);
        }
      } else {
        const auto result = observe(runtime, handle, policy);
        if (i >= 5) {
          wall.push_back(result.wall_ms);
          cpu.push_back(result.cpu_ms);
          polls.push_back(static_cast<double>(result.polls));
          slept.push_back(result.sleep_ms);
          requested.push_back(result.requested_sleep_ms);
        }
      }
    }
    std::printf(
        "host_policy=%s n=%zu p50_ms=%.6f p95_ms=%.6f p99_ms=%.6f max_ms=%.6f "
        "process_cpu_p50_ms=%.6f poll_iterations_median=%.0f requested_sleep_median_ms=%.6f "
        "observed_sleep_median_ms=%.6f\n",
        policy, count, percentile(wall, .50), percentile(wall, .95), percentile(wall, .99),
        *std::max_element(wall.begin(), wall.end()), percentile(cpu, .50), percentile(polls, .50),
        percentile(requested, .50), percentile(slept, .50));
  }
  runtime.drain_epoch(epoch);
  std::vector<float> result(count);
  runtime.download(y, result.data(), count * sizeof(float));
  for (const auto v : result)
    if (v != 0.0F)
      throw std::runtime_error("poll sweep correctness failed");
  runtime.release(x);
  runtime.release(y);
  runtime.shutdown();
}

void adaptive_wait_sweep() {
  constexpr std::size_t count = 128;
  Runtime runtime(RuntimeConfig{0, {}, 128, 1, 1000, RuntimeConfig::WaitPolicy::Adaptive});
  runtime.start();
  const auto x = runtime.allocate(count * sizeof(float));
  const auto y = runtime.allocate(count * sizeof(float));
  std::vector<float> input(count, 1.0F), output(count, 0.0F), actual(count);
  runtime.upload(x, input.data(), count * sizeof(float));
  runtime.upload(y, output.data(), count * sizeof(float));
  const auto epoch = runtime.begin_epoch();
  std::vector<double> wall, cpu, polls, requested, observed;
  for (int i = 0; i < 55; ++i) {
    MappedWorkloadDescriptor work{};
    work.operation = mapping::Operation::Saxpy;
    work.input = x;
    work.output = y;
    work.geometry = {count, 128};
    work.alpha = 0.0F;
    const auto before = runtime.dispatcher_stats();
    const auto begin = Clock::now();
    const auto cpu_start = cpu_now();
    const auto handle = runtime.submit(epoch, work);
    runtime.wait(handle);
    const auto after = runtime.dispatcher_stats();
    if (i >= 5) {
      wall.push_back(ms(Clock::now() - begin));
      cpu.push_back(cpu_ms(cpu_start));
      polls.push_back(
          static_cast<double>(after.host_wait_poll_iterations - before.host_wait_poll_iterations));
      requested.push_back(static_cast<double>(after.host_wait_requested_sleep_ns -
                                              before.host_wait_requested_sleep_ns) /
                          1.0e6);
      observed.push_back(static_cast<double>(after.host_wait_observed_sleep_ns -
                                             before.host_wait_observed_sleep_ns) /
                         1.0e6);
    }
  }
  std::printf("runtime_wait_policy=adaptive n=%zu p50_ms=%.6f p95_ms=%.6f p99_ms=%.6f max_ms=%.6f "
              "process_cpu_p50_ms=%.6f poll_iterations_median=%.0f requested_sleep_median_ms=%.6f "
              "observed_sleep_median_ms=%.6f\n",
              count, percentile(wall, .5), percentile(wall, .95), percentile(wall, .99),
              *std::max_element(wall.begin(), wall.end()), percentile(cpu, .5),
              percentile(polls, .5), percentile(requested, .5), percentile(observed, .5));
  runtime.drain_epoch(epoch);
  runtime.download(y, actual.data(), count * sizeof(float));
  for (const auto value : actual)
    if (value != 0.0F)
      throw std::runtime_error("adaptive wait correctness failed");
  runtime.release(x);
  runtime.release(y);
  runtime.shutdown();
}

void worker_sweep() {
  constexpr std::size_t maximum = 16U * 1024U * 1024U;
  constexpr std::array<std::size_t, 10> sizes{1,     16,     128,     1024,    8192,
                                              65536, 262144, 1048576, 4194304, 16777216};
  constexpr std::array<std::uint32_t, 4> workers{1, 2, 4, 8};
  const auto bytes = maximum * sizeof(float);
  std::vector<float> input(maximum, 0.25F), y(maximum, 0.0F), actual(maximum);
  for (const auto ctas : workers) {
    Runtime runtime(RuntimeConfig{0, {}, 32, ctas, 1000});
    runtime.start();
    const auto xh = runtime.allocate(bytes), yh = runtime.allocate(bytes);
    runtime.upload(xh, input.data(), bytes);
    runtime.upload(yh, y.data(), bytes);
    for (const auto n : sizes) {
      MappedWorkloadDescriptor work{};
      work.operation = mapping::Operation::Saxpy;
      work.input = xh;
      work.output = yh;
      work.geometry = {n, 128};
      work.alpha = 0.5F;
      std::vector<double> latency, admission;
      for (int i = 0; i < 15; ++i) {
        const auto begin = Clock::now();
        const auto handle = runtime.submit(work);
        const auto admitted = Clock::now();
        runtime.wait(handle);
        const auto elapsed = ms(Clock::now() - begin);
        if (i >= 3) {
          latency.push_back(elapsed);
          admission.push_back(ms(admitted - begin));
        }
      }
      const auto med = percentile(latency, .5);
      const double gbps = med > 0 ? (12.0 * static_cast<double>(n) / (med * 1.0e6)) : 0.0;
      std::printf(
          "worker_sweep backend=ordinary ctas=0 threads_per_cta=128 n=%zu admission_p50_ms=%.6f "
          "p50_ms=%.6f "
          "p95_ms=%.6f p99_ms=%.6f logical_GBps=%.6f samples=%zu\n",
          n, percentile(admission, .5), med, percentile(latency, .95), percentile(latency, .99),
          gbps, latency.size());
    }
    constexpr int batch_rounds = 8, batch_width = 32;
    const auto batch_start = Clock::now();
    for (int round = 0; round < batch_rounds; ++round) {
      std::array<SubmissionHandle, batch_width> handles{};
      MappedWorkloadDescriptor work{};
      work.operation = mapping::Operation::Saxpy;
      work.input = xh;
      work.output = yh;
      work.geometry = {8192, 128};
      work.alpha = 0.0F;
      for (auto &handle : handles)
        handle = runtime.submit(work);
      for (const auto handle : handles)
        runtime.wait(handle);
    }
    std::printf(
        "worker_batch backend=ordinary ctas=0 n=8192 width=%d rounds=%d commands_per_second=%.1f\n",
        batch_width, batch_rounds,
        batch_width * batch_rounds * 1000.0 / ms(Clock::now() - batch_start));
    const auto epoch = runtime.begin_epoch();
    for (const auto n : sizes) {
      MappedWorkloadDescriptor work{};
      work.operation = mapping::Operation::Saxpy;
      work.input = xh;
      work.output = yh;
      work.geometry = {n, 128};
      work.alpha = 0.5F;
      std::vector<double> latency, admission;
      for (int i = 0; i < 15; ++i) {
        const auto begin = Clock::now();
        const auto handle = runtime.submit(epoch, work);
        const auto admitted = Clock::now();
        runtime.wait(handle);
        const auto elapsed = ms(Clock::now() - begin);
        if (i >= 3) {
          latency.push_back(elapsed);
          admission.push_back(ms(admitted - begin));
        }
      }
      const auto med = percentile(latency, .5);
      const double gbps = med > 0 ? (12.0 * static_cast<double>(n) / (med * 1.0e6)) : 0.0;
      std::printf(
          "worker_sweep backend=resident ctas=%u threads_per_cta=128 n=%zu admission_p50_ms=%.6f "
          "p50_ms=%.6f "
          "p95_ms=%.6f p99_ms=%.6f logical_GBps=%.6f samples=%zu\n",
          ctas, n, percentile(admission, .5), med, percentile(latency, .95),
          percentile(latency, .99), gbps, latency.size());
    }
    const auto resident_batch_start = Clock::now();
    for (int round = 0; round < batch_rounds; ++round) {
      std::array<SubmissionHandle, batch_width> handles{};
      MappedWorkloadDescriptor work{};
      work.operation = mapping::Operation::Saxpy;
      work.input = xh;
      work.output = yh;
      work.geometry = {8192, 128};
      work.alpha = 0.0F;
      for (auto &handle : handles)
        handle = runtime.submit(epoch, work);
      for (const auto handle : handles)
        runtime.wait(handle);
    }
    std::printf("worker_batch backend=resident ctas=%u n=8192 width=%d rounds=%d "
                "commands_per_second=%.1f\n",
                ctas, batch_width, batch_rounds,
                batch_width * batch_rounds * 1000.0 / ms(Clock::now() - resident_batch_start));
    runtime.drain_epoch(epoch);
    runtime.download(yh, actual.data(), bytes);
    for (std::size_t i = 0; i < maximum; ++i) {
      const auto visits =
          std::count_if(sizes.begin(), sizes.end(), [i](std::size_t n) { return i < n; });
      const double expected = 30.0 * static_cast<double>(visits) * 0.5 * input[i];
      if (std::abs(actual[i] - expected) > 1e-5)
        throw std::runtime_error("worker sweep numerical verification failed");
    }
    const auto stats = runtime.dispatcher_stats();
    std::printf("worker_summary ctas=%u launches=%llu published=%llu completed=%llu\n", ctas,
                static_cast<unsigned long long>(stats.kernel_launch_count),
                static_cast<unsigned long long>(stats.commands_published),
                static_cast<unsigned long long>(stats.commands_completed));
    runtime.release(xh);
    runtime.release(yh);
    runtime.shutdown();
  }
}

void idle_sleep_sweep() {
  constexpr std::size_t count = 128;
  constexpr std::array<std::uint32_t, 4> sleep_cycles{0, 100, 1000, 10000};
  std::vector<float> input(count, 1.0F), output(count, 0.0F), actual(count);
  for (const auto cycles : sleep_cycles) {
    Runtime runtime(RuntimeConfig{0, {}, 64, 1, cycles});
    runtime.start();
    const auto x = runtime.allocate(count * sizeof(float)),
               y = runtime.allocate(count * sizeof(float));
    runtime.upload(x, input.data(), count * sizeof(float));
    runtime.upload(y, output.data(), count * sizeof(float));
    const auto epoch = runtime.begin_epoch();
    std::vector<double> latency, cpu, polls;
    for (int i = 0; i < 45; ++i) {
      MappedWorkloadDescriptor work{};
      work.operation = mapping::Operation::Saxpy;
      work.input = x;
      work.output = y;
      work.geometry = {count, 128};
      work.alpha = 0.0F;
      const auto begin = Clock::now();
      const auto h = runtime.submit(epoch, work);
      const auto observed = observe(runtime, h, "tight");
      if (i >= 5) {
        latency.push_back(ms(Clock::now() - begin));
        cpu.push_back(observed.cpu_ms);
        polls.push_back(static_cast<double>(observed.polls));
      }
    }
    std::printf("device_idle_cycles=%u ctas=1 n=%zu p50_ms=%.6f p95_ms=%.6f p99_ms=%.6f "
                "max_ms=%.6f process_cpu_p50_ms=%.6f poll_iterations_median=%.0f\n",
                cycles, count, percentile(latency, .5), percentile(latency, .95),
                percentile(latency, .99), *std::max_element(latency.begin(), latency.end()),
                percentile(cpu, .5), percentile(polls, .5));
    runtime.drain_epoch(epoch);
    runtime.download(y, actual.data(), count * sizeof(float));
    for (const auto v : actual)
      if (v != 0.0F)
        throw std::runtime_error("idle sleep sweep correctness failed");
    runtime.release(x);
    runtime.release(y);
    runtime.shutdown();
  }
}
} // namespace

int main() try {
  poll_sweep();
  adaptive_wait_sweep();
  idle_sleep_sweep();
  worker_sweep();
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "PASS 03 benchmark failed: %s\n", e.what());
  return 1;
}
