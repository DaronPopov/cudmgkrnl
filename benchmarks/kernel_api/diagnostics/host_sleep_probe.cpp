#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double cpu_ns() {
#if defined(__linux__)
  timespec ts{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0)
    return -1.0;
  return static_cast<double>(ts.tv_sec) * 1.0e9 + ts.tv_nsec;
#else
  return -1.0;
#endif
}
double quantile(const std::vector<double> &sorted, double q) {
  return sorted[static_cast<std::size_t>(std::ceil(q * sorted.size())) - 1];
}
} // namespace

int main(int argc, char **argv) {
  std::size_t samples = 200, repetitions = 3;
  bool competing = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--samples" && i + 1 < argc)
      samples = std::stoull(argv[++i]);
    else if (arg == "--repetitions" && i + 1 < argc)
      repetitions = std::stoull(argv[++i]);
    else if (arg == "--competing" && i + 1 < argc)
      competing = std::string(argv[++i]) == "on";
    else if (arg == "--help") {
      std::puts("--samples N --repetitions N --competing on|off");
      return 0;
    } else {
      std::fprintf(stderr, "unknown or incomplete option: %s\n", arg.c_str());
      return 2;
    }
  }
  if (!samples || !repetitions)
    return 2;

  constexpr std::uint32_t requests[] = {1, 2, 4, 8, 10, 25, 50};
  std::atomic<bool> stop = false;
  std::atomic<std::uint64_t> sink = 0;
  std::thread worker;
  if (competing)
    worker = std::thread([&] {
      std::uint64_t value = 1;
      while (!stop.load(std::memory_order_relaxed)) {
        value = value * 2862933555777941757ULL + 3037000493ULL;
        sink.store(value, std::memory_order_relaxed);
      }
    });

  for (std::size_t rep = 0; rep < repetitions; ++rep) {
    for (std::size_t offset = 0; offset < std::size(requests); ++offset) {
      const auto requested_us = requests[(offset + rep) % std::size(requests)];
      std::vector<double> observed_us, overshoot_us;
      observed_us.reserve(samples);
      overshoot_us.reserve(samples);
      double cpu_total = 0.0;
      const auto cpu_before = cpu_ns();
      for (std::size_t i = 0; i < samples; ++i) {
        const auto begin = Clock::now();
        std::this_thread::sleep_for(std::chrono::microseconds(requested_us));
        const auto end = Clock::now();
        const auto observed = std::chrono::duration<double, std::micro>(end - begin).count();
        observed_us.push_back(observed);
        overshoot_us.push_back(std::max(0.0, observed - requested_us));
      }
      const auto cpu_after = cpu_ns();
      cpu_total = cpu_before >= 0 && cpu_after >= cpu_before ? cpu_after - cpu_before : -1.0;
      std::sort(observed_us.begin(), observed_us.end());
      std::sort(overshoot_us.begin(), overshoot_us.end());
      const auto mean = std::accumulate(observed_us.begin(), observed_us.end(), 0.0) / samples;
      std::printf("{\"rep\":%zu,\"competing_cpu\":%s,\"requested_us\":%u,\"samples\":%zu,"
                  "\"observed_median_us\":%.3f,\"observed_p95_us\":%.3f,\"observed_p99_us\":%.3f,"
                  "\"observed_mean_us\":%.3f,\"overshoot_median_us\":%.3f,"
                  "\"overshoot_p95_us\":%.3f,\"overshoot_p99_us\":%.3f,"
                  "\"thread_cpu_ns_per_sleep\":%.3f}\n",
                  rep + 1, competing ? "true" : "false", requested_us, samples,
                  quantile(observed_us, .50), quantile(observed_us, .95),
                  quantile(observed_us, .99), mean, quantile(overshoot_us, .50),
                  quantile(overshoot_us, .95), quantile(overshoot_us, .99),
                  cpu_total >= 0 ? cpu_total / samples : -1.0);
    }
  }
  stop.store(true, std::memory_order_relaxed);
  if (worker.joinable())
    worker.join();
  if (sink.load(std::memory_order_relaxed) == UINT64_MAX)
    std::fprintf(stderr, "unreachable sink\n");
  return 0;
}
