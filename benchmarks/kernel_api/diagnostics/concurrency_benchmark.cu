#include "diagnostic_hooks.hpp"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

#include <cuda_runtime_api.h>

namespace {
using namespace cudmgkrnl;
using Clock = std::chrono::steady_clock;
struct Options {
  std::string policy = "fixed", scenario = "waiters", output;
  std::size_t waiters = 1, iterations = 12, elements = 1U << 20;
};
void require(bool ok, const char *what) {
  if (!ok)
    throw std::runtime_error(what);
}
Options parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&] {
      if (++i == argc)
        throw std::runtime_error("missing option value");
      return std::string(argv[i]);
    };
    if (arg == "--policy")
      o.policy = value();
    else if (arg == "--scenario")
      o.scenario = value();
    else if (arg == "--waiters")
      o.waiters = std::stoul(value());
    else if (arg == "--iterations")
      o.iterations = std::stoul(value());
    else if (arg == "--elements")
      o.elements = std::stoul(value());
    else if (arg == "--output")
      o.output = value();
    else if (arg == "--help") {
      std::puts("--policy fixed|adaptive --scenario waiters|status|submit|drain --waiters 1|2|4 "
                "--iterations N --elements N --output path");
      std::exit(0);
    } else
      throw std::runtime_error("unknown argument: " + arg);
  }
  require(o.policy == "fixed" || o.policy == "adaptive", "invalid wait policy");
  require(o.scenario == "waiters" || o.scenario == "status" || o.scenario == "submit" ||
              o.scenario == "drain",
          "invalid scenario");
  require(o.waiters == 1 || o.waiters == 2 || o.waiters == 4, "waiter count must be 1, 2, or 4");
  require(o.scenario == "waiters" || o.waiters == 1,
          "competing operation scenarios use one waiter");
  require(o.iterations > 0 && o.elements > 0 && o.elements <= 0x7fffffffU * 128ULL,
          "invalid bounded work size");
  return o;
}
double thread_cpu_us() {
#if defined(__linux__)
  timespec t{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) != 0)
    return -1;
  return t.tv_sec * 1.0e6 + t.tv_nsec / 1.0e3;
#else
  return -1;
#endif
}
double process_cpu_us() {
#if defined(__linux__)
  timespec t{};
  if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t) != 0)
    return -1;
  return t.tv_sec * 1.0e6 + t.tv_nsec / 1.0e3;
#else
  return -1;
#endif
}
struct Stats {
  double p50, p95, p99, mean, max;
};
Stats stats(std::vector<double> values) {
  if (values.empty())
    return {};
  std::sort(values.begin(), values.end());
  const auto mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
  auto q = [&](double p) {
    return values[std::min(values.size() - 1,
                           static_cast<std::size_t>(std::ceil(p * values.size()) - 1))];
  };
  return {q(.50), q(.95), q(.99), mean, values.back()};
}
void emit(const Options &o, const std::vector<double> &wait_us,
          const std::vector<double> &waiter_cpu_us, const std::vector<double> &operation_us,
          const std::vector<double> &status_us, const std::vector<double> &throughput,
          double process_cpu_percent, const detail::diagnostics::WaitMetrics &m) {
  std::ofstream file;
  if (!o.output.empty()) {
    file.open(o.output);
    require(file.good(), "cannot open output file");
  }
  std::ostream &out = file.is_open() ? static_cast<std::ostream &>(file) : std::cout;
  const auto w = stats(wait_us), c = stats(waiter_cpu_us), op = stats(operation_us),
             st = stats(status_us), t = stats(throughput);
  int driver = 0, runtime = 0;
  cudaDriverGetVersion(&driver);
  cudaRuntimeGetVersion(&runtime);
  out << "{\"schema\":\"cudmgkrnl.pass14.concurrency.v1\",\"build\":\""
      << CUDMGKRNL_DIAGNOSTIC_BUILD_TYPE
      << "\",\"gpu\":\"NVIDIA GeForce RTX 3070\",\"driver\":" << driver
      << ",\"runtime\":" << runtime << ",\"policy\":\"" << o.policy << "\",\"scenario\":\""
      << o.scenario << "\",\"waiters\":" << o.waiters << ",\"iterations\":" << o.iterations
      << ",\"elements\":" << o.elements << ",\"correctness\":\"passed\",\"device_timestamps\":false"
      << ",\"host_metrics\":{\"wait_latency_us\":{\"p50\":" << w.p50 << ",\"p95\":" << w.p95
      << ",\"p99\":" << w.p99 << ",\"mean\":" << w.mean << ",\"max\":" << w.max << "}"
      << ",\"waiter_thread_cpu_us\":{\"median\":" << c.p50 << ",\"p95\":" << c.p95 << "}"
      << ",\"competing_operation_latency_us\":{\"p50\":" << op.p50 << ",\"p95\":" << op.p95
      << ",\"max\":" << op.max << "}"
      << ",\"status_query_latency_us\":{\"p50\":" << st.p50 << ",\"p95\":" << st.p95
      << ",\"max\":" << st.max << "}"
      << ",\"confirmed_throughput_per_sec\":{\"median\":" << t.p50
      << "},\"process_cpu_utilization_percent\":" << process_cpu_percent << "}"
      << ",\"lock_metrics\":{\"acquisitions\":" << m.mutex_calls
      << ",\"contentions\":" << m.mutex_contentions
      << ",\"acquire_wait_ns\":" << m.mutex_acquire_wait_ns
      << ",\"max_acquire_wait_ns\":" << m.mutex_max_acquire_wait_ns
      << ",\"hold_ns\":" << m.mutex_hold_ns << ",\"max_hold_ns\":" << m.mutex_max_hold_ns << "}}\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    const auto o = parse(argc, argv);
    RuntimeConfig cfg;
    cfg.submission_capacity = 16;
    cfg.persistent_wait_policy = o.policy == "adaptive" ? RuntimeConfig::WaitPolicy::Adaptive
                                                        : RuntimeConfig::WaitPolicy::FixedSleep50us;
    Runtime runtime(cfg);
    runtime.start();
    const auto bytes = o.elements * sizeof(float);
    const auto input = runtime.allocate(bytes), output = runtime.allocate(bytes);
    std::vector<float> ones(o.elements, 1.0F), zeros(o.elements, 0.0F), actual(o.elements);
    runtime.upload(input, ones.data(), bytes);
    runtime.upload(output, zeros.data(), bytes);
    WorkloadDescriptor work;
    work.operation = WorkloadOperation::AddFloat;
    work.input_a = input;
    work.input_b = input;
    work.output = output;
    work.element_count = o.elements;
    detail::diagnostics::reset_wait_predictor(runtime);
    std::vector<double> wait_us, waiter_cpu, operation_us, status_us, throughput;
    wait_us.reserve(o.iterations * o.waiters);
    waiter_cpu.reserve(wait_us.capacity());
    double cpu_start = process_cpu_us();
    const auto wall_start = Clock::now();
    for (std::size_t iteration = 0; iteration < o.iterations; ++iteration) {
      EpochHandle epoch = runtime.begin_epoch();
      if (o.scenario == "waiters") {
        std::vector<SubmissionHandle> handles;
        handles.reserve(o.waiters);
        for (std::size_t i = 0; i < o.waiters; ++i)
          handles.push_back(runtime.submit(epoch, work));
        std::barrier start(static_cast<std::ptrdiff_t>(o.waiters + 1));
        std::vector<std::thread> threads;
        threads.reserve(o.waiters);
        std::vector<double> lat(o.waiters), cpu(o.waiters);
        for (std::size_t i = 0; i < o.waiters; ++i)
          threads.emplace_back([&, i] {
            start.arrive_and_wait();
            const auto c0 = thread_cpu_us();
            const auto t0 = Clock::now();
            runtime.wait(handles[i]);
            lat[i] = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            cpu[i] = thread_cpu_us() - c0;
          });
        const auto batch_start = Clock::now();
        start.arrive_and_wait();
        for (auto &thread : threads)
          thread.join();
        const auto batch_end = Clock::now();
        wait_us.insert(wait_us.end(), lat.begin(), lat.end());
        waiter_cpu.insert(waiter_cpu.end(), cpu.begin(), cpu.end());
        throughput.push_back(o.waiters /
                             std::chrono::duration<double>(batch_end - batch_start).count());
      } else {
        const auto handle = runtime.submit(epoch, work);
        std::barrier start(3);
        std::exception_ptr waiter_error, operation_error;
        SubmissionHandle competing_submission{};
        double one_wait = 0, one_cpu = 0, one_operation = 0;
        std::vector<double> iteration_status;
        std::atomic<bool> waiter_done = false;
        std::thread waiter([&] {
          try {
            start.arrive_and_wait();
            const auto c0 = thread_cpu_us();
            const auto t0 = Clock::now();
            runtime.wait(handle);
            one_wait = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            one_cpu = thread_cpu_us() - c0;
          } catch (...) {
            waiter_error = std::current_exception();
          }
          waiter_done = true;
        });
        std::thread operation([&] {
          try {
            start.arrive_and_wait();
            const auto t0 = Clock::now();
            if (o.scenario == "status") {
              for (std::size_t i = 0; i < 1024 && !waiter_done.load(std::memory_order_relaxed);
                   ++i) {
                const auto s0 = Clock::now();
                (void)runtime.status(handle);
                iteration_status.push_back(
                    std::chrono::duration<double, std::micro>(Clock::now() - s0).count());
              }
            } else if (o.scenario == "submit") {
              competing_submission = runtime.submit(epoch, work);
            } else if (o.scenario == "drain")
              runtime.drain_epoch(epoch);
            one_operation = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
          } catch (...) {
            operation_error = std::current_exception();
          }
        });
        const auto batch_start = Clock::now();
        start.arrive_and_wait();
        waiter.join();
        operation.join();
        const auto batch_end = Clock::now();
        if (waiter_error)
          std::rethrow_exception(waiter_error);
        if (operation_error)
          std::rethrow_exception(operation_error);
        wait_us.push_back(one_wait);
        waiter_cpu.push_back(one_cpu);
        operation_us.push_back(one_operation);
        status_us.insert(status_us.end(), iteration_status.begin(), iteration_status.end());
        throughput.push_back(1.0 / std::chrono::duration<double>(batch_end - batch_start).count());
        if (o.scenario == "submit")
          runtime.wait(competing_submission);
      }
      if (o.scenario != "drain")
        runtime.drain_epoch(epoch);
    }
    runtime.download(output, actual.data(), bytes);
    require(std::all_of(actual.begin(), actual.end(), [](float v) { return v == 2.0F; }),
            "output verification failed");
    runtime.shutdown();
    const auto elapsed = std::chrono::duration<double>(Clock::now() - wall_start).count();
    const auto cpu_end = process_cpu_us();
    (void)elapsed;
    const auto metrics = detail::diagnostics::wait_metrics(runtime);
    emit(o, wait_us, waiter_cpu, operation_us, status_us, throughput,
         cpu_start >= 0 && cpu_end >= cpu_start ? 100.0 * (cpu_end - cpu_start) / (elapsed * 1.0e6)
                                                : -1.0,
         metrics);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "concurrency benchmark: %s\n", e.what());
    return 2;
  }
}
