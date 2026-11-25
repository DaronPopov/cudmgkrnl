#include "cudmgkrnl/mapping/context.hpp"
#include "probe_abi.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
namespace cudmgkrnl::kernel_api_probe {
namespace {

template <class T> __device__ T unpack(const unsigned char *source) {
  T result{};
  auto *destination = reinterpret_cast<unsigned char *>(&result);
  for (std::size_t i = 0; i < sizeof(T); ++i)
    destination[i] = source[i];
  return result;
}

__device__ void scale_body(std::uint64_t index, std::uint32_t logical_block_size,
                           const unsigned char *payload) {
  const cudmgkrnl::mapping::IndependentContext context{index, logical_block_size};
  const auto args = unpack<ScaleArguments>(payload);
  args.output[context.global_index()] = args.input[context.global_index()] * args.scale + args.bias;
}

__device__ void quantized_body(std::uint64_t index, std::uint32_t logical_block_size,
                               const unsigned char *payload) {
  const cudmgkrnl::mapping::IndependentContext context{index, logical_block_size};
  const auto args = unpack<QuantizedArguments>(payload);
  float sum = 0.0F;
  for (std::size_t input = 0; input < 7; ++input)
    sum += args.input[input][context.global_index()];
  args.output[context.global_index()] =
      static_cast<float>(sum * args.gain + args.offset + args.tag);
}

// These device variables carry device function addresses. Host code obtains their values only via
// cudaMemcpyFromSymbol; it never casts a host function pointer into a device entrypoint.
__device__ DeviceEntry scale_entry = scale_body;
__device__ DeviceEntry quantized_entry = quantized_body;

} // namespace

extern "C" cudaError_t cudmgkrnl_probe_get_device_entries(DeviceEntry *entries) {
  if (!entries)
    return cudaErrorInvalidValue;
  auto error = cudaMemcpyFromSymbol(&entries[0], scale_entry, sizeof(DeviceEntry));
  if (error != cudaSuccess)
    return error;
  return cudaMemcpyFromSymbol(&entries[1], quantized_entry, sizeof(DeviceEntry));
}

} // namespace cudmgkrnl::kernel_api_probe
