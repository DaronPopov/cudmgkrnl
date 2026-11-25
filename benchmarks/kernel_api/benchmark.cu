#include "cudmgkrnl/kernel.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using namespace cudmgkrnl;
using mapping::IndependentContext;
struct Minimal {
  using contract = mapping::IndependentContract;
  __device__ void operator()(IndependentContext i, const float *a, float *o) const {
    o[i.global_index()] = a[i.global_index()] + 1.0F;
  }
};
struct Arithmetic {
  using contract = mapping::IndependentContract;
  __device__ void operator()(IndependentContext i, const float *a, float *o,
                             std::uint32_t rounds) const {
    const auto n = i.global_index();
    float x = a[n];
    for (std::uint32_t r = 0; r < rounds; ++r)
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
struct Multi5 {
  using contract = mapping::IndependentContract;
  __device__ void operator()(IndependentContext i, const float *a, const float *b, const float *c,
                             const float *d, float *o) const {
    auto n = i.global_index();
    o[n] = a[n] + b[n] + c[n] + d[n];
  }
};
struct Multi8 {
  using contract = mapping::IndependentContract;
  __device__ void operator()(IndependentContext i, const float *a, const float *b, const float *c,
                             const float *d, const float *e, const float *f, const float *g,
                             float *o) const {
    auto n = i.global_index();
    o[n] = a[n] + b[n] + c[n] + d[n] + e[n] + f[n] + g[n];
  }
};
struct Options {
  std::string regime = "both", body = "all", output;
  std::uint64_t seed = 20261108;
  std::size_t iterations = 200, warmup = 20, repetitions = 5, depth = 1, ctas = 1,
              arithmetic_rounds = 32;
};
void require(bool ok, const char *m) {
  if (!ok)
    throw std::runtime_error(m);
}
Options parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto v = [&]() {
      if (++i == argc)
        throw std::runtime_error("missing option value");
      return std::string(argv[i]);
    };
    if (a == "--regime")
      o.regime = v();
    else if (a == "--body")
      o.body = v();
    else if (a == "--output")
      o.output = v();
    else if (a == "--seed")
      o.seed = std::stoull(v());
    else if (a == "--iterations")
      o.iterations = std::stoull(v());
    else if (a == "--warmup")
      o.warmup = std::stoull(v());
    else if (a == "--repetitions")
      o.repetitions = std::stoull(v());
    else if (a == "--depth")
      o.depth = std::stoull(v());
    else if (a == "--ctas")
      o.ctas = std::stoull(v());
    else if (a == "--arithmetic-rounds")
      o.arithmetic_rounds = std::stoull(v());
    else if (a == "--help") {
      std::puts(
          "--regime ordinary|resident|both --body minimal|arithmetic|memory|multi5|multi8|all "
          "--iterations N --warmup N --repetitions N --depth 1..1024 --ctas N --arithmetic-rounds "
          "N --seed N --output path");
      std::exit(0);
    } else
      throw std::runtime_error("unknown option: " + a);
  }
  require(o.iterations && o.repetitions && o.depth <= 1024 && o.depth > 0 && o.ctas > 0 &&
              o.arithmetic_rounds > 0 && o.arithmetic_rounds <= UINT32_MAX,
          "invalid bounded count");
  return o;
}
std::vector<std::size_t> sizes() {
  return {1, 127, 128, 129, 4096, 65537, 1048576};
}
struct Stats {
  double mean, median, min, max, sd, p95;
};
Stats stats(std::vector<double> x) {
  std::sort(x.begin(), x.end());
  double mean = std::accumulate(x.begin(), x.end(), 0.0) / x.size(), s = 0;
  for (double v : x)
    s += (v - mean) * (v - mean);
  return {mean,
          x[(x.size() - 1) / 2],
          x.front(),
          x.back(),
          std::sqrt(s / x.size()),
          x[static_cast<std::size_t>(std::ceil(.95 * x.size())) - 1]};
}
struct Row {
  std::string regime, body, metric;
  std::size_t n, bindings, depth, ctas, samples;
  Stats s;
  double throughput;
};
Stats point(double x) {
  return {x, x, x, x, 0, x};
}
template <class Body, class... Args>
void run_case(Runtime &rt, EpochHandle epoch, bool resident, const char *regime, const char *body,
              std::size_t n, std::size_t binding_count, std::size_t depth, std::size_t ctas,
              std::size_t iterations, std::size_t warmup, std::size_t repetitions,
              std::vector<Row> &rows, Args... args) {
  const auto kernel = mapping::make_kernel<Body>();
  const mapping::LogicalGeometry geo{n, 128};
  auto submit = [&]() { return rt.submit(kernel, geo, args...); };
  for (std::size_t i = 0; i < warmup; ++i) {
    auto h = submit();
    rt.wait(h);
  }
  std::vector<double> admission, latency, throughput;
  admission.reserve(iterations);
  latency.reserve(iterations);
  for (std::size_t rep = 0; rep < repetitions; ++rep) {
    auto wall = Clock::now();
    for (std::size_t base = 0; base < iterations; base += depth) {
      const auto count = std::min(depth, iterations - base);
      std::vector<SubmissionHandle> batch;
      std::vector<Clock::time_point> starts;
      batch.reserve(count);
      starts.reserve(count);
      for (std::size_t j = 0; j < count; ++j) {
        auto t = Clock::now();
        batch.push_back(submit());
        admission.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t).count());
        starts.push_back(t);
      }
      for (std::size_t j = 0; j < count; ++j) {
        rt.wait(batch[j]);
        latency.push_back(
            std::chrono::duration<double, std::micro>(Clock::now() - starts[j]).count());
      }
    }
    auto end = Clock::now();
    double sec = std::chrono::duration<double>(end - wall).count();
    throughput.push_back(iterations / sec);
  }
  rows.push_back({regime, body, "host_admission_us", n, binding_count, depth, ctas,
                  admission.size(), stats(admission), 0});
  rows.push_back({regime, body, "completion_latency_us", n, binding_count, depth, ctas,
                  latency.size(), stats(latency), 0});
  rows.push_back({regime, body, "throughput_submissions_per_sec", n, binding_count, depth, ctas,
                  throughput.size(), stats(throughput), stats(throughput).median});
}
void emit(const std::vector<Row> &rows, const Options &o, const char *gpu, int cc, int sm,
          int driver, int runtime, const char *compiler, const char *build) {
  std::ofstream f;
  if (!o.output.empty()) {
    f.open(o.output);
    if (!f)
      throw std::runtime_error("cannot open output");
  }
  std::ostream &s = f.is_open() ? static_cast<std::ostream &>(f) : std::cout;
  s << "{\"schema\":\"cudmgkrnl.kernel_api.bench.v1\",\"environment\":{\"gpu\":\"" << gpu
    << "\",\"compute_capability\":\"" << cc / 10 << "." << cc % 10 << "\",\"sm_count\":" << sm
    << ",\"cuda_driver_api_version\":" << driver << ",\"cuda_runtime_version\":" << runtime
    << ",\"host_compiler\":\"" << compiler << "\",\"build\":\"" << build << "\",\"seed\":" << o.seed
    << ",\"arithmetic_rounds\":" << o.arithmetic_rounds << "},\"results\":[";
  for (std::size_t i = 0; i < rows.size(); ++i) {
    auto &r = rows[i];
    if (i)
      s << ',';
    s << "{\"regime\":\"" << r.regime << "\",\"benchmark\":\"" << r.body
      << "\",\"geometry\":" << r.n << ",\"bindings\":" << r.bindings << ",\"depth\":" << r.depth
      << ",\"ctas\":" << r.ctas << ",\"metric\":\"" << r.metric << "\",\"units\":\""
      << (r.metric.find("throughput") != std::string::npos ? "submissions/s" : "us")
      << "\",\"sample_count\":" << r.samples << ",\"median\":" << r.s.median
      << ",\"mean\":" << r.s.mean << ",\"min\":" << r.s.min << ",\"max\":" << r.s.max
      << ",\"stddev\":" << r.s.sd << ",\"p95\":";
    if (r.samples < 20)
      s << "null";
    else
      s << r.s.p95;
    s << ",\"throughput\":" << r.throughput << ",\"correctness\":\"checked\"}";
  }
  s << "]}\n";
}
} // namespace
int main(int argc, char **argv) {
  try {
    auto o = parse(argc, argv);
    int count = 0;
    auto e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || !count)
      return 77;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    int driver = 0, runtime = 0;
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);
    const int cc = prop.major * 10 + prop.minor;
    std::mt19937 rng(o.seed);
    std::uniform_real_distribution<float> d(.1F, 1.F);
    std::vector<Row> rows;
    for (std::size_t n : sizes()) {
      std::array<std::vector<float>, 8> host;
      for (auto &v : host) {
        v.resize(n);
        for (auto &x : v)
          x = d(rng);
      }
      std::array<BufferHandle, 17> b{};
      RuntimeConfig cfg;
      cfg.submission_capacity = 1024;
      cfg.persistent_worker_ctas = static_cast<std::uint32_t>(o.ctas);
      Runtime rt(cfg);
      rt.start();
      for (auto &h : b)
        h = rt.allocate(n * sizeof(float));
      for (int i = 0; i < 7; ++i)
        rt.upload(b[i], host[i].data(), n * sizeof(float));
      rt.register_kernel(mapping::make_kernel<Minimal>(), read<float>(b[0]), write<float>(b[7]));
      rt.register_kernel(mapping::make_kernel<Arithmetic>(), read<float>(b[0]), write<float>(b[7]),
                         scalar(std::uint32_t{32}));
      rt.register_kernel(mapping::make_kernel<Memory>(), read<float>(b[0]), write<float>(b[7]));
      rt.register_kernel(mapping::make_kernel<Multi5>(), read<float>(b[0]), read<float>(b[1]),
                         read<float>(b[2]), read<float>(b[3]), write<float>(b[7]));
      rt.register_kernel(mapping::make_kernel<Multi8>(), read<float>(b[0]), read<float>(b[1]),
                         read<float>(b[2]), read<float>(b[3]), read<float>(b[4]), read<float>(b[5]),
                         read<float>(b[6]), write<float>(b[7]));
      auto check_body = [&](const std::string &body, BufferHandle output) {
        std::vector<float> actual(n);
        rt.download(output, actual.data(), n * sizeof(float));
        for (std::size_t k = 0; k < n; ++k) {
          float expected = host[0][k];
          if (body == "minimal")
            expected += 1.0F;
          else if (body == "arithmetic")
            for (std::size_t q = 0; q < o.arithmetic_rounds; ++q)
              expected = expected * 1.000001F + 0.00001F;
          else if (body == "memory")
            expected *= 2.0F;
          else {
            expected += host[1][k] + host[2][k] + host[3][k];
            if (body == "multi8")
              for (std::size_t q = 4; q < 7; ++q)
                expected += host[q][k];
          }
          if (std::abs(actual[k] - expected) > 2.0e-4F * std::max(1.0F, std::abs(expected)))
            throw std::runtime_error("workload correctness mismatch: " + body);
        }
      };
      auto reg = [&](bool resident) {
        EpochHandle ep{};
        Clock::time_point activation, drain;
        if (resident) {
          activation = Clock::now();
          ep = rt.begin_epoch();
          const auto elapsed =
              std::chrono::duration<double, std::micro>(Clock::now() - activation).count();
          rows.push_back(
              {"resident", "epoch", "activation_us", n, 0, o.depth, o.ctas, 1, point(elapsed), 0});
        }
        auto do_body = [&](const std::string &body) {
          const std::size_t index = body == "minimal"      ? 0
                                    : body == "arithmetic" ? 1
                                    : body == "memory"     ? 2
                                    : body == "multi5"     ? 3
                                                           : 4;
          auto output_handle = b[(resident ? 12 : 7) + index];
          auto b0 = read<float>(b[0]);
          auto out = write<float>(output_handle);
          if (body == "minimal")
            run_case<Minimal>(rt, ep, resident, resident ? "resident" : "ordinary", "minimal", n, 2,
                              o.depth, o.ctas, o.iterations, o.warmup, o.repetitions, rows, b0,
                              out);
          else if (body == "arithmetic")
            run_case<Arithmetic>(rt, ep, resident, resident ? "resident" : "ordinary", "arithmetic",
                                 n, 2, o.depth, o.ctas, o.iterations, o.warmup, o.repetitions, rows,
                                 b0, out, scalar(static_cast<std::uint32_t>(o.arithmetic_rounds)));
          else if (body == "memory")
            run_case<Memory>(rt, ep, resident, resident ? "resident" : "ordinary", "memory", n, 2,
                             o.depth, o.ctas, o.iterations, o.warmup, o.repetitions, rows, b0, out);
          else if (body == "multi5")
            run_case<Multi5>(rt, ep, resident, resident ? "resident" : "ordinary", "multi5", n, 5,
                             o.depth, o.ctas, o.iterations, o.warmup, o.repetitions, rows, b0,
                             read<float>(b[1]), read<float>(b[2]), read<float>(b[3]), out);
          else if (body == "multi8")
            run_case<Multi8>(rt, ep, resident, resident ? "resident" : "ordinary", "multi8", n, 8,
                             o.depth, o.ctas, o.iterations, o.warmup, o.repetitions, rows, b0,
                             read<float>(b[1]), read<float>(b[2]), read<float>(b[3]),
                             read<float>(b[4]), read<float>(b[5]), read<float>(b[6]), out);
          if (!resident)
            check_body(body, output_handle);
        };
        for (auto body : {"minimal", "arithmetic", "memory", "multi5", "multi8"})
          if (o.body == "all" || o.body == body)
            do_body(body);
        if (resident) {
          drain = Clock::now();
          rt.drain_epoch(ep);
          const auto elapsed =
              std::chrono::duration<double, std::micro>(Clock::now() - drain).count();
          rows.push_back(
              {"resident", "epoch", "drain_us", n, 0, o.depth, o.ctas, 1, point(elapsed), 0});
          for (auto body : {"minimal", "arithmetic", "memory", "multi5", "multi8"})
            if (o.body == "all" || o.body == body)
              check_body(body, b[12 + (std::string(body) == "minimal"      ? 0
                                       : std::string(body) == "arithmetic" ? 1
                                       : std::string(body) == "memory"     ? 2
                                       : std::string(body) == "multi5"     ? 3
                                                                           : 4)]);
        }
        rt.synchronize();
      };
      bool resident = o.regime != "ordinary";
      bool ordinary = o.regime != "resident";
      if (o.regime != "ordinary" && o.regime != "resident" && o.regime != "both")
        throw std::runtime_error("invalid regime");
      std::array<int, 2> order{resident ? 1 : -1, ordinary ? 0 : -1};
      if (order[0] >= 0 && order[1] >= 0 && (rng() & 1))
        std::swap(order[0], order[1]);
      for (int r : order)
        if (r >= 0)
          reg(r == 1);
      rt.shutdown();
    }
    emit(rows, o, prop.name, cc, prop.multiProcessorCount, driver, runtime, __VERSION__,
         CUDMGKRNL_BENCHMARK_BUILD_TYPE);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "benchmark: %s\n", e.what());
    return 2;
  }
}
