#pragma once

#include "contract.hpp"
#include <cstdint>

#if defined(__CUDACC__)
#define CUDMGKRNL_MAPPING_DEVICE __device__
#else
#define CUDMGKRNL_MAPPING_DEVICE
#endif

namespace cudmgkrnl::mapping {

struct IndependentContext {
  std::uint64_t logical_index;
  std::uint32_t logical_block_size;

  [[nodiscard]] CUDMGKRNL_MAPPING_DEVICE std::uint64_t global_index() const {
    return logical_index;
  }
  [[nodiscard]] CUDMGKRNL_MAPPING_DEVICE std::uint32_t thread_index() const {
    return static_cast<std::uint32_t>(logical_index % logical_block_size);
  }
  [[nodiscard]] CUDMGKRNL_MAPPING_DEVICE std::uint64_t block_index() const {
    return logical_index / logical_block_size;
  }
  [[nodiscard]] CUDMGKRNL_MAPPING_DEVICE std::uint32_t block_size() const {
    return logical_block_size;
  }
};

struct BlockContext : IndependentContext {
  CUDMGKRNL_MAPPING_DEVICE void sync_block() const {
#if defined(__CUDA_ARCH__)
    __syncthreads();
#endif
  }
};

} // namespace cudmgkrnl::mapping

#undef CUDMGKRNL_MAPPING_DEVICE
