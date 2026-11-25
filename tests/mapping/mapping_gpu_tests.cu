#include "experimental_dispatch.hpp"
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

using namespace cudmgkrnl::mapping;
using namespace cudmgkrnl::mapping::experimental;
static void check(cudaError_t e, const char *what) {
  if (e != cudaSuccess)
    throw std::runtime_error(what);
}

struct ExampleBody {
  __device__ void operator()(IndependentContext ctx) const {
    (void)ctx.global_index();
  }
};
using Example = MappedKernel<ExampleBody, ExecutionScope::Independent>;
static_assert(PersistentCompatible<Example>);
static_assert(!PersistentCompatible<MappedKernel<ExampleBody, ExecutionScope::Block>>);

int main() try {
  int devices = 0;
  auto probe = cudaGetDeviceCount(&devices);
  if (probe != cudaSuccess || devices == 0)
    return 77;
  int count = 777;
  size_t bytes = count * sizeof(float);
  std::vector<float> x(count), y(count), out(count);
  for (int i = 0; i < count; ++i) {
    x[i] = i * 0.25f;
    y[i] = 1.0f + i * 0.5f;
  }
  float *dx = nullptr, *dy = nullptr;
  check(cudaMalloc(&dx, bytes), "cudaMalloc x");
  check(cudaMalloc(&dy, bytes), "cudaMalloc y");
  check(cudaMemcpy(dx, x.data(), bytes, cudaMemcpyHostToDevice), "upload x");
  check(cudaMemcpy(dy, y.data(), bytes, cudaMemcpyHostToDevice), "upload y");
  Command c{};
  c.operation = Operation::Saxpy;
  c.geometry = {static_cast<unsigned>(count), 37};
  c.args.saxpy = {dx, dy, 1.75f};
  launch_ordinary(c, nullptr);
  check(cudaDeviceSynchronize(), "ordinary sync");
  check(cudaMemcpy(out.data(), dy, bytes, cudaMemcpyDeviceToHost), "download ordinary");
  for (int i = 0; i < count; ++i)
    if (std::abs(out[i] - (1.75f * x[i] + y[i])) > 1e-5f)
      throw std::runtime_error("ordinary SAXPY mismatch");
  check(cudaMemcpy(dy, y.data(), bytes, cudaMemcpyHostToDevice), "reset y");
  launch_persistent(c, nullptr);
  check(cudaDeviceSynchronize(), "resident CTA sync");
  check(cudaMemcpy(out.data(), dy, bytes, cudaMemcpyDeviceToHost), "download resident");
  for (int i = 0; i < count; ++i)
    if (std::abs(out[i] - (1.75f * x[i] + y[i])) > 1e-5f)
      throw std::runtime_error("resident SAXPY mismatch");
  c.operation = Operation::Transform;
  c.args.transform = {dx, dy, 2.0f, -3.0f, -4.0f, 100.0f};
  launch_ordinary(c, nullptr);
  check(cudaDeviceSynchronize(), "ordinary transform sync");
  check(cudaMemcpy(out.data(), dy, bytes, cudaMemcpyDeviceToHost), "download ordinary transform");
  for (int i = 0; i < count; ++i) {
    float v = x[i] * 2.0f - 3.0f;
    v = fminf(100.0f, fmaxf(-4.0f, v));
    if (std::abs(out[i] - v) > 1e-5f)
      throw std::runtime_error("ordinary transform mismatch");
  }
  check(cudaMemcpy(dy, y.data(), bytes, cudaMemcpyHostToDevice), "reset transform output");
  launch_persistent(c, nullptr);
  check(cudaDeviceSynchronize(), "resident transform sync");
  check(cudaMemcpy(out.data(), dy, bytes, cudaMemcpyDeviceToHost), "download transform");
  for (int i = 0; i < count; ++i) {
    float v = x[i] * 2.0f - 3.0f;
    v = fminf(100.0f, fmaxf(-4.0f, v));
    if (std::abs(out[i] - v) > 1e-5f)
      throw std::runtime_error("transform mismatch");
  }
  c.operation = static_cast<Operation>(99);
  bool rejected = false;
  try {
    launch_persistent(c, nullptr);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  if (!rejected)
    throw std::runtime_error("unknown operation accepted");
  cudaFree(dx);
  cudaFree(dy);
  std::puts("PASS: experimental mapped ordinary and resident-CTA execution");
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
