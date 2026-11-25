#include "smoke.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstdio>

namespace {

constexpr int kUnsupported = 77;

int fail(const char *operation, cudaError_t error) {
  std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(error));
  return 1;
}

} // namespace

int main() {
  int device_count = 0;
  const auto discovery = cudaGetDeviceCount(&device_count);
  if (discovery == cudaErrorNoDevice || discovery == cudaErrorInsufficientDriver ||
      (discovery == cudaSuccess && device_count == 0)) {
    std::fprintf(stderr, "SKIP: no compatible CUDA device is available\n");
    return kUnsupported;
  }
  if (discovery != cudaSuccess) {
    return fail("CUDA device discovery", discovery);
  }

  constexpr std::size_t count = 257;
  const auto bytes = count * sizeof(float);
  std::array<float, count> input{};
  std::array<float, count> output{};
  for (std::size_t i = 0; i < count; ++i) {
    input[i] = static_cast<float>(i) * 0.25F;
  }

  float *device_input = nullptr;
  float *device_output = nullptr;
  auto error = cudaMalloc(reinterpret_cast<void **>(&device_input), bytes);
  if (error != cudaSuccess)
    return fail("cudaMalloc(input)", error);
  error = cudaMalloc(reinterpret_cast<void **>(&device_output), bytes);
  if (error != cudaSuccess) {
    cudaFree(device_input);
    return fail("cudaMalloc(output)", error);
  }

  int result = 0;
  error = cudaMemcpy(device_input, input.data(), bytes, cudaMemcpyHostToDevice);
  if (error != cudaSuccess)
    result = fail("cudaMemcpy(host to device)", error);

  if (result == 0) {
    add_one(device_input, device_output, count);
    error = cudaGetLastError();
    if (error != cudaSuccess)
      result = fail("CUDA kernel launch", error);
  }
  if (result == 0) {
    error = cudaDeviceSynchronize();
    if (error != cudaSuccess)
      result = fail("CUDA kernel execution", error);
  }
  if (result == 0) {
    error = cudaMemcpy(output.data(), device_output, bytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess)
      result = fail("cudaMemcpy(device to host)", error);
  }

  if (result == 0) {
    for (std::size_t i = 0; i < count; ++i) {
      if (!std::isfinite(output[i]) || std::abs(output[i] - (input[i] + 1.0F)) > 1e-6F) {
        std::fprintf(stderr, "Mismatch at index %zu: got %.8g, expected %.8g\n", i, output[i],
                     input[i] + 1.0F);
        result = 1;
        break;
      }
    }
  }

  const auto free_output = cudaFree(device_output);
  const auto free_input = cudaFree(device_input);
  if (result == 0 && free_output != cudaSuccess)
    result = fail("cudaFree(output)", free_output);
  if (result == 0 && free_input != cudaSuccess)
    result = fail("cudaFree(input)", free_input);
  if (result == 0)
    std::puts("PASS: CUDA vector add-one smoke test executed successfully");
  return result;
}
