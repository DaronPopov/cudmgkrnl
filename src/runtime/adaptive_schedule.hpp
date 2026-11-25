#pragma once

#include <chrono>
#include <cstdint>

namespace cudmgkrnl::detail {

// Per-wait cadence state shared by production and diagnostic scheduling paths.
// Calls 1..64 request an immediate next observation; later calls request
// 1, 2, 4, ... microseconds, capped at 50 us. This class never observes or
// changes command state.
class AdaptiveSchedule {
public:
  [[nodiscard]] static constexpr std::chrono::microseconds fixed_delay() noexcept {
    return std::chrono::microseconds(50);
  }

  [[nodiscard]] std::chrono::microseconds next_delay() noexcept {
    if (polls_++ < 64)
      return std::chrono::microseconds(0);
    const auto delay = sleep_us_;
    sleep_us_ = sleep_us_ >= 25 ? 50 : sleep_us_ * 2;
    return std::chrono::microseconds(delay);
  }

private:
  std::uint32_t polls_ = 0;
  std::uint32_t sleep_us_ = 1;
};

} // namespace cudmgkrnl::detail
