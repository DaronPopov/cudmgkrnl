#pragma once

#include <cstddef>
#include <cstdint>

namespace cudmgkrnl::mapping {

struct LogicalGeometry {
  std::uint64_t work_items = 0;
  std::uint32_t logical_block_size = 128;

  [[nodiscard]] constexpr bool valid() const noexcept {
    return work_items > 0 && logical_block_size > 0;
  }
  [[nodiscard]] constexpr std::uint64_t logical_blocks() const noexcept {
    return logical_block_size == 0
               ? 0
               : work_items / logical_block_size + (work_items % logical_block_size != 0);
  }
};

} // namespace cudmgkrnl::mapping
