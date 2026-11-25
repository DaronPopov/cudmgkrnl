#pragma once

#include <cstdint>

namespace cudmgkrnl::detail {

// All 128 CTA threads must call this. Each thread accumulates its strided
// subsequence in double; four warp sums are reduced by warp zero.
__device__ inline double sum_float_block(const float *input, std::uint64_t count,
                                         std::uint64_t first, std::uint64_t stride) {
  __shared__ double warp_sums[4];
  double value = 0.0;
  for (auto i = first; i < count; i += stride)
    value += static_cast<double>(input[i]);
  const unsigned lane = threadIdx.x & 31U;
  const unsigned warp = threadIdx.x >> 5U;
  for (unsigned offset = 16; offset != 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffffU, value, offset);
  if (lane == 0)
    warp_sums[warp] = value;
  __syncthreads();
  double total = threadIdx.x < 4 ? warp_sums[lane] : 0.0;
  if (warp == 0) {
    for (unsigned offset = 2; offset != 0; offset >>= 1)
      total += __shfl_down_sync(0xffffffffU, total, offset);
  }
  return threadIdx.x == 0 ? total : 0.0;
}

} // namespace cudmgkrnl::detail
