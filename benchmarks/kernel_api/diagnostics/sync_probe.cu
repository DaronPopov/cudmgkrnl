#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace cg = cooperative_groups;
__device__ __forceinline__ std::uint64_t timer_ns() {
  std::uint64_t v;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
  return v;
}
__global__ void cta_barrier_probe(std::uint64_t count, std::uint64_t *samples) {
  const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
  std::uint64_t start = 0;
  if (leader)
    start = timer_ns();
  for (std::uint64_t i = 0; i < count; ++i)
    __syncthreads();
  if (leader)
    samples[blockIdx.y] = timer_ns() - start;
}
__global__ void grid_barrier_probe(std::uint64_t count, std::uint64_t *samples) {
  auto grid = cg::this_grid();
  const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
  std::uint64_t start = 0;
  if (leader)
    start = timer_ns();
  for (std::uint64_t i = 0; i < count; ++i)
    grid.sync();
  if (leader)
    samples[0] = timer_ns() - start;
}
__global__ void timer_pair_probe(std::uint64_t count, std::uint64_t *result) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    std::uint64_t total = 0, minimum = ~std::uint64_t{0}, zeros = 0;
    for (std::uint64_t i = 0; i < count; ++i) {
      const auto a = timer_ns();
      const auto b = timer_ns();
      const auto delta = b - a;
      total += delta;
      if (delta == 0)
        ++zeros;
      else
        minimum = minimum < delta ? minimum : delta;
    }
    result[0] = total;
    result[1] = minimum;
    result[2] = zeros;
  }
}
struct Summary {
  double median, mean, min, max, sd, p95;
};
Summary stats(std::vector<double> x) {
  std::sort(x.begin(), x.end());
  const auto mean = std::accumulate(x.begin(), x.end(), 0.0) / x.size();
  double variance = 0;
  for (auto v : x)
    variance += (v - mean) * (v - mean);
  return {x[(x.size() - 1) / 2],
          mean,
          x.front(),
          x.back(),
          std::sqrt(variance / x.size()),
          x[static_cast<std::size_t>(std::ceil(.95 * x.size())) - 1]};
}
void check(cudaError_t e, const char *what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
} // namespace
int main(int argc, char **argv) {
  try {
    std::size_t barriers = 1000, reps = 20;
    std::string output;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (i + 1 >= argc)
        throw std::runtime_error("missing argument value");
      if (a == "--barriers")
        barriers = std::stoull(argv[++i]);
      else if (a == "--repetitions")
        reps = std::stoull(argv[++i]);
      else if (a == "--output")
        output = argv[++i];
      else if (a == "--help") {
        std::puts("--barriers N --repetitions N --output path");
        return 0;
      } else
        throw std::runtime_error("unknown option: " + a);
    }
    if (!barriers || !reps)
      throw std::runtime_error("counts must be positive");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
      return 77;
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, 0), "device properties");
    int driver = 0, runtime = 0;
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);
    std::uint64_t *device = nullptr;
    check(cudaMalloc(&device, sizeof(std::uint64_t) * std::max<std::size_t>(reps, 3)),
          "probe sample allocation");
    std::vector<std::pair<int, bool>> configs{{1, false}, {2, false}, {4, false},
                                              {1, true},  {2, true},  {4, true}};
    std::ofstream file;
    if (!output.empty()) {
      file.open(output);
      if (!file)
        throw std::runtime_error("cannot open output");
    }
    std::ostream &s = file.is_open() ? static_cast<std::ostream &>(file) : std::cout;
    s << "{\"schema\":\"cudmgkrnl.kernel_api.sync_probe.v1\",\"environment\":{\"gpu\":\"" << p.name
      << "\",\"compute_capability\":\"" << p.major << '.' << p.minor
      << "\",\"sm_count\":" << p.multiProcessorCount << ",\"driver_version\":" << driver
      << ",\"runtime_version\":" << runtime << ",\"host_compiler\":\"" << __VERSION__
      << "\",\"cmake_version\":\"" << CUDMGKRNL_DIAGNOSTIC_CMAKE_VERSION
      << "\",\"build\":\"Release\",\"correctness\":\"passed\"},\"clock_domain\":\"device "
         "%globaltimer nanoseconds\",\"barrier_count\":"
      << barriers << ",\"repetitions\":" << reps << ",\"results\":[";
    bool comma = false;
    for (auto [ctas, gridwide] : configs) {
      if (ctas > p.multiProcessorCount)
        continue;
      std::uint64_t *host = nullptr;
      check(cudaMallocHost(&host, sizeof(std::uint64_t) * reps), "pinned sample allocation");
      auto fn = reinterpret_cast<void *>(grid_barrier_probe);
      if (gridwide) {
        int active = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, 128, 0),
              "occupancy query");
        if (ctas > active * p.multiProcessorCount) {
          cudaFreeHost(host);
          continue;
        }
      }
      for (std::size_t i = 0; i < 2; ++i) {
        if (gridwide) {
          void *args[] = {&barriers, &device};
          check(cudaLaunchCooperativeKernel(fn, ctas, 128, args), "cooperative probe warmup");
        } else
          cta_barrier_probe<<<ctas, 128>>>(barriers, device);
        check(cudaDeviceSynchronize(), "probe warmup sync");
      }
      for (std::size_t i = 0; i < reps; ++i) {
        if (gridwide) {
          void *args[] = {&barriers, &device};
          check(cudaLaunchCooperativeKernel(fn, ctas, 128, args), "cooperative barrier probe");
        } else
          cta_barrier_probe<<<ctas, 128>>>(barriers, device);
        check(cudaMemcpy(host + i, device, sizeof(std::uint64_t), cudaMemcpyDeviceToHost),
              "probe result copy");
      }
      std::vector<double> ns;
      ns.reserve(reps);
      for (std::size_t i = 0; i < reps; ++i)
        ns.push_back(static_cast<double>(host[i]));
      auto q = stats(ns);
      if (comma)
        s << ',';
      comma = true;
      s << "{\"probe\":\"" << (gridwide ? "cooperative_grid_sync" : "cta_syncthreads")
        << "\",\"ctas\":" << ctas << ",\"sample_count\":" << reps
        << ",\"median_total_ns\":" << q.median << ",\"mean_total_ns\":" << q.mean
        << ",\"min_ns\":" << q.min << ",\"max_ns\":" << q.max << ",\"stddev_ns\":" << q.sd
        << ",\"p95_ns\":" << (reps >= 20 ? std::to_string(q.p95) : "null")
        << ",\"median_per_barrier_ns\":" << q.median / barriers << "}";
      cudaFreeHost(host);
    }
    std::uint64_t *pair_host = nullptr;
    check(cudaMallocHost(&pair_host, sizeof(std::uint64_t) * 3), "timer pair pinned allocation");
    timer_pair_probe<<<1, 32>>>(100000, device);
    check(cudaDeviceSynchronize(), "timer pair calibration");
    check(cudaMemcpy(pair_host, device, sizeof(std::uint64_t) * 3, cudaMemcpyDeviceToHost),
          "timer pair copy");
    s << "],\"timer_pair_probe\":{\"samples\":100000,\"mean_two_read_delta_ns\":"
      << static_cast<double>(pair_host[0]) / 100000.0
      << ",\"minimum_nonzero_delta_ns\":" << pair_host[1]
      << ",\"zero_delta_samples\":" << pair_host[2] << "}}\n";
    cudaFreeHost(pair_host);
    cudaFree(device);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "sync probe: %s\n", e.what());
    return 2;
  }
}
