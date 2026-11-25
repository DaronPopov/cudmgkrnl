#include "cudmgkrnl/kernel.hpp"
#include "diagnostic_hooks.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using namespace cudmgkrnl;
using cudmgkrnl::mapping::IndependentContext;

struct Minimal {
  using contract = mapping::IndependentContract;
  __device__ void operator()(IndependentContext i, const float *a, float *o) const {
    const auto n = i.global_index();
    o[n] = a[n] + 1.0F;
  }
};
struct Arithmetic {
  using contract = mapping::IndependentContract;
  __device__ void operator()(IndependentContext i, const float *a, float *o,
                             std::uint32_t rounds) const {
    const auto n = i.global_index();
    float x = a[n];
    for (std::uint32_t k = 0; k < rounds; ++k)
      x = x * 1.000001F + 0.00001F;
    o[n] = x;
  }
};
struct Memory {
  using contract = mapping::IndependentContract;
  __device__ void operator()(IndependentContext i, const float *a, float *o) const {
    const auto n = i.global_index();
    o[n] = a[n] * 2.0F;
  }
};
struct Multi8 {
  using contract = mapping::IndependentContract;
  __device__ void operator()(IndependentContext i, const float *a, const float *b, const float *c,
                             const float *d, const float *e, const float *f, const float *g,
                             float *o) const {
    const auto n = i.global_index();
    o[n] = a[n] + b[n] + c[n] + d[n] + e[n] + f[n] + g[n];
  }
};

struct Options {
  std::string body = "minimal", mode = "resident", wait = "fixed", output;
  std::size_t n = 4096, depth = 1, ctas = 1, iterations = 100, warmup = 10, repetitions = 5;
  std::size_t arithmetic_rounds = 32, idle_gap_us = 0;
  bool diagnostics = false, contention = false, trace = false;
};
void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
Options parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto value = [&]() {
      if (++i == argc)
        throw std::runtime_error("missing option value");
      return std::string(argv[i]);
    };
    if (a == "--body")
      o.body = value();
    else if (a == "--mode")
      o.mode = value();
    else if (a == "--wait")
      o.wait = value();
    else if (a == "--output")
      o.output = value();
    else if (a == "--n")
      o.n = std::stoull(value());
    else if (a == "--depth")
      o.depth = std::stoull(value());
    else if (a == "--ctas")
      o.ctas = std::stoull(value());
    else if (a == "--iterations")
      o.iterations = std::stoull(value());
    else if (a == "--warmup")
      o.warmup = std::stoull(value());
    else if (a == "--repetitions")
      o.repetitions = std::stoull(value());
    else if (a == "--arithmetic-rounds")
      o.arithmetic_rounds = std::stoull(value());
    else if (a == "--idle-gap-us")
      o.idle_gap_us = std::stoull(value());
    else if (a == "--diagnostics")
      o.diagnostics = value() == "on";
    else if (a == "--contention")
      o.contention = value() == "on";
    else if (a == "--trace")
      o.trace = value() == "on";
    else if (a == "--help") {
      std::puts("--body minimal|arithmetic|memory|multi8 --mode resident|ordinary --wait "
                "fixed|adaptive|predictive|disabled --n N --depth 1..1024 --ctas 1..4 --iterations "
                "N --warmup N --repetitions N --arithmetic-rounds N --idle-gap-us N --diagnostics "
                "on|off --contention on|off --trace on|off --output path");
      std::exit(0);
    } else
      throw std::runtime_error("unknown option: " + a);
  }
  require(o.n > 0 && o.depth > 0 && o.depth <= 1024 && o.ctas > 0 && o.iterations > 0 &&
              o.repetitions > 0,
          "invalid positive bounded configuration");
  require(o.body == "minimal" || o.body == "arithmetic" || o.body == "memory" || o.body == "multi8",
          "unknown workload body");
  require(o.mode == "ordinary" || o.mode == "resident", "mode must be ordinary or resident");
  require(o.wait == "fixed" || o.wait == "adaptive" || o.wait == "predictive" ||
              o.wait == "disabled",
          "unknown resident wait policy");
  return o;
}
struct Summary {
  double mean, median, min, max, sd, p95, p99;
};
Summary summarize(std::vector<double> x) {
  std::sort(x.begin(), x.end());
  double m = std::accumulate(x.begin(), x.end(), 0.0) / x.size(), v = 0;
  for (auto a : x)
    v += (a - m) * (a - m);
  return {m,
          x[(x.size() - 1) / 2],
          x.front(),
          x.back(),
          std::sqrt(v / x.size()),
          x[static_cast<std::size_t>(std::ceil(.95 * x.size())) - 1],
          x[static_cast<std::size_t>(std::ceil(.99 * x.size())) - 1]};
}
double thread_cpu_us() {
#if defined(__linux__)
  timespec ts{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0)
    return -1.0;
  return static_cast<double>(ts.tv_sec) * 1.0e6 + static_cast<double>(ts.tv_nsec) / 1.0e3;
#else
  return -1.0;
#endif
}
double process_cpu_us() {
#if defined(__linux__)
  timespec ts{};
  if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0)
    return -1.0;
  return static_cast<double>(ts.tv_sec) * 1.0e6 + static_cast<double>(ts.tv_nsec) / 1.0e3;
#else
  return -1.0;
#endif
}
double predictor_cpu_ns_per_pair() {
  detail::ObservationController controller;
  detail::AdaptiveSchedule adaptive;
  std::uint64_t sink = 0;
  constexpr std::uint64_t count = 200000;
  const auto begin = thread_cpu_us();
  for (std::uint64_t i = 0; i < count; ++i) {
    const auto elapsed = std::chrono::microseconds(i % 48);
    sink += static_cast<std::uint64_t>(
        controller.next_delay(detail::ObservationPolicy::Predictive, elapsed, adaptive).count());
    controller.observed(detail::ObservationPolicy::Predictive, elapsed, (i % 5) == 0);
  }
  const auto end = thread_cpu_us();
  if (sink == UINT64_MAX)
    std::fprintf(stderr, "unreachable predictor sink\n");
  return begin >= 0 && end >= begin ? (end - begin) * 1000.0 / count : -1.0;
}
template <class Body, class... Args>
void measure(Runtime &rt, EpochHandle epoch, bool resident, const Options &o,
             DispatcherStats &poll_before, detail::diagnostics::WaitMetrics &predictor_before,
             std::vector<double> &admission, std::vector<double> &latency,
             std::vector<std::vector<double>> &latency_repetitions,
             std::vector<double> &cpu_per_command, std::vector<double> &process_cpu_utilization,
             std::vector<double> &contender_latency, std::vector<double> &throughput,
             std::vector<double> &submit_to_wait_age, Args... args) {
  auto kernel = mapping::make_kernel<Body>();
  mapping::LogicalGeometry geometry{o.n, 128};
  auto submit = [&]() { return rt.submit(kernel, geometry, args...); };
  for (std::size_t i = 0; i < o.warmup; ++i) {
    auto h = submit();
    rt.wait(h);
  }
  detail::diagnostics::enable_wait_trace(rt, o.trace);
  detail::diagnostics::reset_wait_predictor(rt);
  poll_before = rt.dispatcher_stats();
  predictor_before = detail::diagnostics::wait_metrics(rt);
  for (std::size_t rep = 0; rep < o.repetitions; ++rep) {
    const auto wall = Clock::now();
    const auto process_cpu_start = process_cpu_us();
    std::vector<double> rep_latency;
    rep_latency.reserve(o.iterations);
    for (std::size_t base = 0; base < o.iterations; base += o.depth) {
      const auto take = std::min(o.depth, o.iterations - base);
      std::vector<SubmissionHandle> hs;
      std::vector<Clock::time_point> starts, submitted;
      hs.reserve(take);
      starts.reserve(take);
      submitted.reserve(take);
      for (std::size_t j = 0; j < take; ++j) {
        auto t = Clock::now();
        hs.push_back(submit());
        const auto done = Clock::now();
        admission.push_back(std::chrono::duration<double, std::micro>(done - t).count());
        starts.push_back(t);
        submitted.push_back(done);
      }
      for (std::size_t j = 0; j < take; ++j) {
        double contender_us = -1.0;
        std::thread contender;
        if (o.contention)
          contender = std::thread([&rt, h = hs[j], &contender_us] {
            const auto begin = Clock::now();
            (void)rt.status(h);
            contender_us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
          });
        const auto cpu0 = thread_cpu_us();
        const auto wait_enter = Clock::now();
        const auto age_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(wait_enter - submitted[j]).count();
        submit_to_wait_age.push_back(static_cast<double>(age_ns) / 1000.0);
        detail::diagnostics::set_next_wait_submission_age(static_cast<std::uint64_t>(age_ns));
        rt.wait(hs[j]);
        const auto cpu1 = thread_cpu_us();
        if (contender.joinable())
          contender.join();
        const auto command_latency =
            std::chrono::duration<double, std::micro>(Clock::now() - starts[j]).count();
        latency.push_back(command_latency);
        rep_latency.push_back(command_latency);
        cpu_per_command.push_back(cpu0 >= 0 && cpu1 >= cpu0 ? cpu1 - cpu0 : -1.0);
        if (o.contention)
          contender_latency.push_back(contender_us);
        if (o.idle_gap_us)
          std::this_thread::sleep_for(std::chrono::microseconds(o.idle_gap_us));
      }
    }
    const auto elapsed = std::chrono::duration<double>(Clock::now() - wall).count();
    const auto process_cpu_end = process_cpu_us();
    latency_repetitions.push_back(std::move(rep_latency));
    throughput.push_back(o.iterations / elapsed);
    process_cpu_utilization.push_back(process_cpu_start >= 0 && process_cpu_end >= process_cpu_start
                                          ? 100.0 * (process_cpu_end - process_cpu_start) /
                                                (elapsed * 1.0e6)
                                          : -1.0);
  }
  (void)epoch;
  (void)resident;
}
void check_output(Runtime &rt, const Options &o, const std::array<std::vector<float>, 7> &input,
                  BufferHandle output) {
  std::vector<float> actual(o.n);
  rt.download(output, actual.data(), o.n * sizeof(float));
  for (std::size_t i = 0; i < o.n; ++i) {
    float expected = input[0][i];
    if (o.body == "minimal")
      expected += 1.0F;
    else if (o.body == "arithmetic")
      for (std::size_t j = 0; j < o.arithmetic_rounds; ++j)
        expected = expected * 1.000001F + 0.00001F;
    else if (o.body == "memory")
      expected *= 2.0F;
    else
      for (std::size_t j = 1; j < 7; ++j)
        expected += input[j][i];
    if (std::abs(actual[i] - expected) > 2.0e-4F * std::max(1.0F, std::abs(expected)))
      throw std::runtime_error("diagnostic workload oracle mismatch");
  }
}
void write_wait_trace(Runtime &runtime, const Options &o) {
  if (!o.trace || o.output.empty())
    return;
  std::vector<detail::diagnostics::WaitTraceRecord> records(8192);
  const auto count =
      detail::diagnostics::snapshot_wait_trace(runtime, records.data(), records.size());
  std::ofstream out(o.output + ".trace.jsonl");
  if (!out)
    throw std::runtime_error("cannot open wait trace output");
  const auto metrics = detail::diagnostics::wait_metrics(runtime);
  out << "{\"type\":\"metadata\",\"records\":" << count << ",\"dropped\":" << metrics.trace_dropped
      << ",\"clock\":\"host steady_clock\"}\n";
  for (std::size_t i = 0; i < count; ++i) {
    const auto &r = records[i];
    out << "{\"type\":\"observation\",\"wait_sequence\":" << r.wait_sequence
        << ",\"ticket\":" << r.ticket << ",\"epoch_generation\":" << r.epoch_generation
        << ",\"record_generation\":" << r.record_generation
        << ",\"submission_to_wait_ns\":" << r.submission_to_wait_ns
        << ",\"elapsed_wait_ns\":" << r.elapsed_wait_ns
        << ",\"predictor_elapsed_ns\":" << r.predictor_elapsed_ns
        << ",\"inter_observation_ns\":" << r.inter_observation_ns
        << ",\"wake_to_observation_ns\":" << r.wake_to_observation_ns
        << ",\"decision_ns\":" << r.predictor_decision_ns
        << ",\"requested_sleep_ns\":" << r.requested_sleep_ns
        << ",\"actual_sleep_ns\":" << r.actual_sleep_ns
        << ",\"completion_to_return_ns\":" << r.completion_to_return_ns
        << ",\"bucket\":" << static_cast<unsigned>(r.bucket)
        << ",\"counter_before\":" << static_cast<unsigned>(r.counter_before)
        << ",\"counter_after\":" << static_cast<unsigned>(r.counter_after)
        << ",\"delay_us\":" << r.recommended_delay_us
        << ",\"visible\":" << (r.completion_visible ? "true" : "false")
        << ",\"decision_made\":" << (r.decision_made ? "true" : "false")
        << ",\"cold_start\":" << (r.cold_start ? "true" : "false")
        << ",\"fallback\":" << (r.fallback ? "true" : "false") << "}\n";
  }
}
void emit(const Options &o, const std::vector<double> &ad, const std::vector<double> &lat,
          const std::vector<std::vector<double>> &latency_repetitions,
          const std::vector<double> &thr, const DispatcherStats &poll_before,
          const DispatcherStats &poll_after,
          const detail::diagnostics::WaitMetrics &predictor_before,
          const detail::diagnostics::WaitMetrics &predictor_after,
          const std::vector<double> &cpu_per_command,
          const std::vector<double> &process_cpu_utilization,
          const std::vector<double> &contender_latency, double predictor_cpu_ns,
          const std::vector<detail::diagnostics::Record> &records, double activation_us,
          double drain_us, int sm, int major, int minor, const char *gpu) {
  std::ofstream file;
  if (!o.output.empty()) {
    file.open(o.output);
    if (!file)
      throw std::runtime_error("cannot open output path");
  }
  std::ostream &s = file.is_open() ? static_cast<std::ostream &>(file) : std::cout;
  auto write_summary = [&](const char *name, const std::vector<double> &data) {
    const auto q = summarize(data);
    s << "{\"metric\":\"" << name << "\",\"units\":\""
      << (std::string(name).find("throughput") != std::string::npos ? "submissions/s" : "us")
      << "\",\"sample_count\":" << data.size() << ",\"median\":" << q.median
      << ",\"mean\":" << q.mean << ",\"min\":" << q.min << ",\"max\":" << q.max
      << ",\"stddev\":" << q.sd
      << ",\"p95\":" << (data.size() >= 20 ? std::to_string(q.p95) : "null")
      << ",\"p99\":" << (data.size() >= 500 ? std::to_string(q.p99) : "null") << "}";
  };
  const auto polls = poll_after.host_wait_poll_iterations - poll_before.host_wait_poll_iterations;
  const auto req =
      poll_after.host_wait_requested_sleep_ns - poll_before.host_wait_requested_sleep_ns;
  const auto obs = poll_after.host_wait_observed_sleep_ns - poll_before.host_wait_observed_sleep_ns;
  int driver_version = 0, runtime_version = 0;
  cudaDriverGetVersion(&driver_version);
  cudaRuntimeGetVersion(&runtime_version);
  s << "{\"schema\":\"cudmgkrnl.kernel_api.predictive.v1\",\"environment\":{\"gpu\":\"" << gpu
    << "\",\"compute_capability\":\"" << major << '.' << minor << "\",\"sm_count\":" << sm
    << ",\"driver_version\":" << driver_version << ",\"runtime_version\":" << runtime_version
    << ",\"host_compiler\":\"" << __VERSION__ << "\",\"cmake_version\":\""
    << CUDMGKRNL_DIAGNOSTIC_CMAKE_VERSION << "\",\"build\":\"" << CUDMGKRNL_DIAGNOSTIC_BUILD_TYPE
    << "\",\"queue_capacity\":1024,\"correctness\":\"passed\",\"body\":\"" << o.body
    << "\",\"mode\":\"" << o.mode
    << "\",\"diagnostics_enabled\":" << (o.diagnostics ? "true" : "false") << ",\"wait_policy\":\""
    << o.wait << "\",\"geometry\":" << o.n << ",\"depth\":" << o.depth << ",\"ctas\":" << o.ctas
    << ",\"iterations_per_repetition\":" << o.iterations << ",\"warmup\":" << o.warmup
    << ",\"repetitions\":" << o.repetitions << ",\"idle_gap_us\":" << o.idle_gap_us
    << ",\"contention\":" << (o.contention ? "true" : "false")
    << ",\"clock_domain\":\"device %globaltimer nanoseconds\"},\"host_metrics\":[";
  write_summary("host_admission_us", ad);
  s << ',';
  write_summary("host_completion_latency_us", lat);
  s << ',';
  write_summary("confirmed_throughput_submissions_per_sec", thr);
  if (!cpu_per_command.empty()) {
    s << ',';
    write_summary("thread_cpu_time_per_command_us", cpu_per_command);
  }
  if (!process_cpu_utilization.empty()) {
    s << ',';
    write_summary("process_cpu_utilization_percent", process_cpu_utilization);
  }
  if (!contender_latency.empty()) {
    s << ',';
    write_summary("competing_status_call_latency_us", contender_latency);
  }
  const auto total_commands = o.warmup + o.iterations * o.repetitions;
  const auto dropped = total_commands > records.size() ? total_commands - records.size() : 0;
  s << "],\"repetition_latency\":[";
  for (std::size_t i = 0; i < latency_repetitions.size(); ++i) {
    const auto q = summarize(latency_repetitions[i]);
    if (i)
      s << ',';
    s << "{\"sample_count\":" << latency_repetitions[i].size() << ",\"median_us\":" << q.median
      << ",\"mean_us\":" << q.mean << ",\"stddev_us\":" << q.sd
      << ",\"p95_us\":" << (latency_repetitions[i].size() >= 20 ? std::to_string(q.p95) : "null")
      << ",\"p99_us\":" << (latency_repetitions[i].size() >= 500 ? std::to_string(q.p99) : "null")
      << '}';
  }
  s << "],\"poll_observation\":{\"poll_iterations\":" << polls << ",\"requested_sleep_ns\":" << req
    << ",\"observed_sleep_ns\":" << obs
    << ",\"polls_per_command\":" << static_cast<double>(polls) / (o.iterations * o.repetitions)
    << ",\"requested_sleep_us_per_command\":"
    << static_cast<double>(req) / (o.iterations * o.repetitions) / 1000.0
    << ",\"observed_sleep_us_per_command\":"
    << static_cast<double>(obs) / (o.iterations * o.repetitions) / 1000.0
    << "},\"predictor_metrics\":{\"observations\":"
    << (predictor_after.observations - predictor_before.observations)
    << ",\"hits\":" << (predictor_after.hits - predictor_before.hits)
    << ",\"misses\":" << (predictor_after.misses - predictor_before.misses)
    << ",\"observation_hit_rate\":"
    << (predictor_after.observations > predictor_before.observations
            ? static_cast<double>(predictor_after.hits - predictor_before.hits) /
                  static_cast<double>(predictor_after.observations - predictor_before.observations)
            : 0.0)
    << ",\"table_hits\":" << (predictor_after.table_hits - predictor_before.table_hits)
    << ",\"table_misses\":" << (predictor_after.table_misses - predictor_before.table_misses)
    << ",\"mutex_contentions\":"
    << (predictor_after.mutex_contentions - predictor_before.mutex_contentions)
    << ",\"mutex_acquire_wait_ns\":"
    << (predictor_after.mutex_acquire_wait_ns - predictor_before.mutex_acquire_wait_ns)
    << ",\"mutex_max_acquire_wait_ns\":" << predictor_after.mutex_max_acquire_wait_ns
    << ",\"mutex_hold_ns\":" << (predictor_after.mutex_hold_ns - predictor_before.mutex_hold_ns)
    << ",\"mutex_max_hold_ns\":" << predictor_after.mutex_max_hold_ns
    << ",\"mutex_calls\":" << (predictor_after.mutex_calls - predictor_before.mutex_calls)
    << ",\"mutex_hold_calls\":"
    << (predictor_after.mutex_hold_calls - predictor_before.mutex_hold_calls)
    << ",\"trace_records\":" << (predictor_after.trace_records - predictor_before.trace_records)
    << ",\"trace_dropped\":" << (predictor_after.trace_dropped - predictor_before.trace_dropped)
    << ",\"predictor_updates\":"
    << (predictor_after.predictor_updates - predictor_before.predictor_updates)
    << ",\"fallback_observations\":"
    << (predictor_after.fallback_observations - predictor_before.fallback_observations)
    << ",\"standalone_cpu_ns_per_lookup_update_pair\":" << predictor_cpu_ns
    << "},\"diagnostic_record_count\":" << records.size()
    << ",\"diagnostic_dropped_records\":" << dropped
    << ",\"diagnostic_invalid_records\":0,\"device_stage_statistics\":[";
  static const char *stage_names[] = {"dispatch_broadcast_ns",
                                      "command_decode_ns",
                                      "leader_lane_work_ns",
                                      "work_tail_and_grid_barrier_ns",
                                      "completion_store_to_timestamp_ns",
                                      "device_total_ns"};
  for (std::size_t stage = 0; stage < 6; ++stage) {
    std::vector<double> values;
    values.reserve(records.size());
    for (const auto &r : records) {
      const auto &t = r.device_globaltimer_ns;
      const std::uint64_t deltas[] = {t[1] - t[0], t[2] - t[1], t[3] - t[2],
                                      t[4] - t[3], t[5] - t[4], t[5] - t[0]};
      values.push_back(static_cast<double>(deltas[stage]));
    }
    if (stage)
      s << ',';
    s << "{\"metric\":\"" << stage_names[stage]
      << "\",\"units\":\"ns\",\"clock_domain\":\"device %globaltimer\",\"sample_count\":"
      << values.size();
    if (!values.empty()) {
      const auto q = summarize(values);
      s << ",\"median\":" << q.median << ",\"mean\":" << q.mean << ",\"min\":" << q.min
        << ",\"max\":" << q.max << ",\"stddev\":" << q.sd
        << ",\"p95\":" << (values.size() >= 20 ? std::to_string(q.p95) : "null");
    }
    s << '}';
  }
  s << "],\"lifecycle_metrics\":[";
  if (o.mode == "resident")
    s << "{\"metric\":\"epoch_activation_us\",\"units\":\"us\",\"sample_count\":1,\"value\":"
      << activation_us
      << "},{\"metric\":\"epoch_drain_us\",\"units\":\"us\",\"sample_count\":1,\"value\":"
      << drain_us << "}";
  s << "],\"records\":[";
  for (std::size_t i = 0; i < records.size(); ++i) {
    auto &r = records[i];
    if (i)
      s << ',';
    const auto &t = r.device_globaltimer_ns;
    s << "{\"ticket\":" << r.ticket << ",\"epoch\":" << r.epoch
      << ",\"geometry\":" << r.element_count << ",\"ctas\":" << r.cta_count
      << ",\"event_type\":\"dispatcher_stage_timestamps\",\"valid\":true,\"dispatch_broadcast_ns\":"
      << t[1] - t[0] << ",\"command_decode_ns\":" << t[2] - t[1]
      << ",\"leader_lane_work_ns\":" << t[3] - t[2]
      << ",\"work_tail_and_grid_barrier_ns\":" << t[4] - t[3]
      << ",\"completion_store_to_timestamp_ns\":" << t[5] - t[4]
      << ",\"device_total_ns\":" << t[5] - t[0] << "}";
  }
  s << "]}\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    const auto o = parse(argc, argv);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
      return 77;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::array<std::vector<float>, 7> input;
    for (std::size_t b = 0; b < input.size(); ++b) {
      input[b].resize(o.n);
      for (std::size_t i = 0; i < o.n; ++i)
        input[b][i] = static_cast<float>((i + 3 * b) % 29) * 0.125F + 0.25F;
    }
    RuntimeConfig config;
    config.submission_capacity = 1024;
    config.persistent_worker_ctas = static_cast<std::uint32_t>(o.ctas);
    config.persistent_wait_policy = RuntimeConfig::WaitPolicy::FixedSleep50us;
    Runtime runtime(config);
    runtime.start();
    detail::diagnostics::set_wait_policy(
        runtime, o.wait == "adaptive"     ? detail::diagnostics::WaitPolicy::Adaptive
                 : o.wait == "predictive" ? detail::diagnostics::WaitPolicy::Predictive
                 : o.wait == "disabled"   ? detail::diagnostics::WaitPolicy::DisabledControl
                                          : detail::diagnostics::WaitPolicy::Fixed);
    std::array<BufferHandle, 8> buffers{};
    for (auto &b : buffers)
      b = runtime.allocate(o.n * sizeof(float));
    for (std::size_t i = 0; i < 7; ++i)
      runtime.upload(buffers[i], input[i].data(), o.n * sizeof(float));
    const auto r0 = read<float>(buffers[0]);
    const auto out = write<float>(buffers[7]);
    runtime.register_kernel(mapping::make_kernel<Minimal>(), r0, out);
    runtime.register_kernel(mapping::make_kernel<Arithmetic>(), r0, out, scalar(std::uint32_t{32}));
    runtime.register_kernel(mapping::make_kernel<Memory>(), r0, out);
    runtime.register_kernel(mapping::make_kernel<Multi8>(), r0, read<float>(buffers[1]),
                            read<float>(buffers[2]), read<float>(buffers[3]),
                            read<float>(buffers[4]), read<float>(buffers[5]),
                            read<float>(buffers[6]), out);
    detail::diagnostics::enable(runtime, o.diagnostics);
    EpochHandle epoch{};
    double activation_us = 0, drain_us = 0;
    if (o.mode == "resident") {
      const auto start = Clock::now();
      epoch = runtime.begin_epoch();
      activation_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    std::vector<double> admission, latency, cpu_per_command, process_cpu_utilization,
        contender_latency, throughput, submit_to_wait_age;
    std::vector<std::vector<double>> latency_repetitions;
    DispatcherStats before{};
    detail::diagnostics::WaitMetrics predictor_before{};
    if (o.body == "minimal")
      measure<Minimal>(runtime, epoch, o.mode == "resident", o, before, predictor_before, admission,
                       latency, latency_repetitions, cpu_per_command, process_cpu_utilization,
                       contender_latency, throughput, submit_to_wait_age, r0, out);
    else if (o.body == "arithmetic")
      measure<Arithmetic>(runtime, epoch, o.mode == "resident", o, before, predictor_before,
                          admission, latency, latency_repetitions, cpu_per_command,
                          process_cpu_utilization, contender_latency, throughput,
                          submit_to_wait_age, r0, out,
                          scalar(static_cast<std::uint32_t>(o.arithmetic_rounds)));
    else if (o.body == "memory")
      measure<Memory>(runtime, epoch, o.mode == "resident", o, before, predictor_before, admission,
                      latency, latency_repetitions, cpu_per_command, process_cpu_utilization,
                      contender_latency, throughput, submit_to_wait_age, r0, out);
    else
      measure<Multi8>(runtime, epoch, o.mode == "resident", o, before, predictor_before, admission,
                      latency, latency_repetitions, cpu_per_command, process_cpu_utilization,
                      contender_latency, throughput, submit_to_wait_age, r0,
                      read<float>(buffers[1]), read<float>(buffers[2]), read<float>(buffers[3]),
                      read<float>(buffers[4]), read<float>(buffers[5]), read<float>(buffers[6]),
                      out);
    auto after = runtime.dispatcher_stats();
    auto predictor_after = detail::diagnostics::wait_metrics(runtime);
    std::vector<detail::diagnostics::Record> records;
    if (o.mode == "resident") {
      if (o.diagnostics) {
        records.resize(std::min<std::uint64_t>(after.commands_published, 1024));
        records.resize(detail::diagnostics::snapshot(runtime, records.data(), records.size()));
      }
      const auto start = Clock::now();
      runtime.drain_epoch(epoch);
      drain_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    runtime.synchronize();
    check_output(runtime, o, input, buffers[7]);
    emit(o, admission, latency, latency_repetitions, throughput, before, after, predictor_before,
         predictor_after, cpu_per_command, process_cpu_utilization, contender_latency,
         predictor_cpu_ns_per_pair(), records, activation_us, drain_us, prop.multiProcessorCount,
         prop.major, prop.minor, prop.name);
    write_wait_trace(runtime, o);
    runtime.shutdown();
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "diagnostic benchmark: %s\n", e.what());
    return 2;
  }
}
