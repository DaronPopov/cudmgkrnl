#include "cudmgkrnl/kernel.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <time.h>
#include <vector>
using namespace cudmgkrnl;
using Clock = std::chrono::steady_clock;
struct BenchBody {
  using contract = mapping::IndependentContract;
  __device__ void operator()(mapping::IndependentContext i, const float *in, float *out,
                             unsigned kind, unsigned rounds) const {
    float x = in[i.global_index()];
    if (kind == 1)
      for (unsigned r = 0; r < rounds; ++r)
        x = fmaf(x, 1.000001F, 0.00001F);
    else if (kind == 2)
      x *= 2;
    else
      x += 1;
    out[i.global_index()] = x;
  }
};
double cpu(clockid_t id) {
  timespec t{};
  if (clock_gettime(id, &t))
    throw std::runtime_error("clock_gettime");
  return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
double quantile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  return v[static_cast<std::size_t>(std::ceil(q * v.size())) - 1];
}
int main(int argc, char **argv) {
  try {
    bool concurrent = false;
    unsigned total = 3, kind = 0, rounds = 128;
    std::size_t n = 1, iterations = 8000, reps = 3;
    std::string output, body = "minimal";
    for (int i = 1; i < argc; ++i) {
      std::string key = argv[i];
      if (++i == argc)
        throw std::runtime_error("missing value");
      std::string value = argv[i];
      if (key == "--mode") {
        if (value != "sequential" && value != "concurrent")
          throw std::runtime_error("mode");
        concurrent = value == "concurrent";
      } else if (key == "--ctas")
        total = std::stoul(value);
      else if (key == "--body")
        body = value;
      else if (key == "--n")
        n = std::stoull(value);
      else if (key == "--iterations")
        iterations = std::stoull(value);
      else if (key == "--repetitions")
        reps = std::stoull(value);
      else if (key == "--output")
        output = value;
      else
        throw std::runtime_error("unknown option");
    }
    if (body == "arithmetic")
      kind = 1;
    else if (body == "memory")
      kind = 2;
    else if (body != "minimal")
      throw std::runtime_error("body");
    constexpr unsigned depth = 8;
    if (total < 2 || total > 1024 || !n || n > 16777216 || !iterations || iterations % depth ||
        !reps || output.empty())
      throw std::runtime_error("invalid bounds/output");
    int device = 0;
    if (cudaGetDeviceCount(&device) != cudaSuccess || !device)
      return 77;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess)
      throw std::runtime_error("device properties");
    RuntimeConfig cfg;
    cfg.submission_capacity = 16;
    cfg.persistent_require_independent_commands = true;
    cfg.persistent_concurrent_commands = concurrent;
    cfg.persistent_worker_ctas = total - (concurrent ? 1 : 0);
    cfg.persistent_wait_policy = RuntimeConfig::WaitPolicy::Adaptive;
    Runtime runtime(cfg);
    runtime.start();
    std::vector<float> input(n);
    for (std::size_t i = 0; i < n; ++i)
      input[i] = 0.5F + float(i % 31) * 0.01F;
    auto in = runtime.allocate(n * sizeof(float));
    runtime.upload(in, input.data(), n * sizeof(float));
    std::array<BufferHandle, depth> outputs;
    for (auto &o : outputs)
      o = runtime.allocate(n * sizeof(float));
    const auto kernel = mapping::make_kernel<BenchBody>();
    runtime.register_kernel(kernel, read<float>(in), write<float>(outputs[0]), scalar(kind),
                            scalar(rounds));
    runtime.activate_persistent_dispatcher();
    std::vector<double> latency, admission, throughput, thread_cpu, process_cpu;
    auto run = [&](std::size_t commands, bool measured) {
      for (std::size_t base = 0; base < commands; base += depth) {
        std::array<SubmissionHandle, depth> handles;
        std::array<Clock::time_point, depth> starts;
        for (unsigned i = 0; i < depth; ++i) {
          starts[i] = Clock::now();
          handles[i] = runtime.submit(kernel, mapping::LogicalGeometry{n, 128}, read<float>(in),
                                      write<float>(outputs[i]), scalar(kind), scalar(rounds));
          if (measured)
            admission.push_back(
                std::chrono::duration<double, std::micro>(Clock::now() - starts[i]).count());
        }
        // The last ticket's completion proves the entire ordered prefix. Earlier
        // terminal record slots may already have been reused during admission.
        runtime.wait(handles.back());
        if (measured)
          latency.push_back(
              std::chrono::duration<double, std::micro>(Clock::now() - starts[0]).count());
      }
    };
    latency.reserve(iterations * reps);
    admission.reserve(iterations * reps);
    run(16, false);
    for (std::size_t rep = 0; rep < reps; ++rep) {
      auto begin = Clock::now();
      const auto thread_begin = cpu(CLOCK_THREAD_CPUTIME_ID),
                 process_begin = cpu(CLOCK_PROCESS_CPUTIME_ID);
      run(iterations, true);
      const auto thread_end = cpu(CLOCK_THREAD_CPUTIME_ID),
                 process_end = cpu(CLOCK_PROCESS_CPUTIME_ID);
      const auto us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
      throughput.push_back(iterations * 1e6 / us);
      thread_cpu.push_back((thread_end - thread_begin) / iterations);
      process_cpu.push_back((process_end - process_begin) * 100 / us);
    }
    runtime.drain_persistent_dispatcher();
    std::vector<float> actual(n);
    for (auto o : outputs) {
      runtime.download(o, actual.data(), n * sizeof(float));
      for (std::size_t i = 0; i < n; ++i) {
        float expected = input[i];
        if (kind == 1)
          for (unsigned r = 0; r < rounds; ++r)
            expected = std::fma(expected, 1.000001F, 0.00001F);
        else if (kind == 2)
          expected *= 2;
        else
          expected += 1;
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected) > 1e-5F)
          throw std::runtime_error("output mismatch");
      }
      runtime.release(o);
    }
    runtime.release(in);
    runtime.shutdown();
    std::ofstream out(output);
    if (!out)
      throw std::runtime_error("output file");
    out << "{\"schema\":\"cudmgkrnl.concurrent.bench.v1\",\"correctness\":\"passed\",\"gpu\":\""
        << prop.name << "\",\"mode\":\"" << (concurrent ? "concurrent" : "sequential")
        << "\",\"body\":\"" << body << "\",\"elements\":" << n << ",\"total_ctas\":" << total
        << ",\"worker_ctas\":" << cfg.persistent_worker_ctas
        << ",\"depth\":8,\"iterations\":" << iterations << ",\"repetitions\":" << reps
        << ",\"batch_latency_p50_us\":" << quantile(latency, .5)
        << ",\"batch_latency_p95_us\":" << quantile(latency, .95)
        << ",\"batch_latency_p99_us\":" << quantile(latency, .99)
        << ",\"admission_p50_us\":" << quantile(admission, .5)
        << ",\"throughput_median\":" << quantile(throughput, .5)
        << ",\"thread_cpu_us_per_command\":" << quantile(thread_cpu, .5)
        << ",\"process_cpu_percent\":" << quantile(process_cpu, .5)
        << ",\"throughput_repetitions\":[";
    for (unsigned i = 0; i < throughput.size(); ++i)
      out << (i ? "," : "") << throughput[i];
    out << "]}\n";
    if (!out)
      throw std::runtime_error("output write");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
