#pragma once

#include <array>
#include <chrono>
#include <cstdint>

namespace cudmgkrnl::detail {

enum class ObservationPolicy : std::uint8_t { Fixed, Adaptive, Predictive, DisabledControl };

class ObservationController {
 public:
  using Clock = std::chrono::steady_clock;
  struct Stats {
    std::uint64_t observations = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t predictor_updates = 0;
    std::uint64_t fallback_observations = 0;
    std::uint64_t table_hits = 0;
    std::uint64_t table_misses = 0;
  };

  void reset() noexcept {
    counters_.fill(WeaklyNotReady);
    stats_ = {};
  }

  [[nodiscard]] static constexpr std::size_t bucket(Clock::duration elapsed) noexcept {
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
    return us < 2 ? 0 : us < 8 ? 1 : us < 32 ? 2 : 3;
  }

  [[nodiscard]] std::chrono::microseconds next_delay(ObservationPolicy policy,
                                                       Clock::duration elapsed,
                                                       std::uint32_t adaptive_polls,
                                                       std::uint32_t adaptive_sleep_us) noexcept {
    switch (policy) {
      case ObservationPolicy::Fixed: return std::chrono::microseconds(50);
      case ObservationPolicy::Adaptive:
        return adaptive_polls < 64 ? std::chrono::microseconds(0)
                                   : std::chrono::microseconds(adaptive_sleep_us);
      case ObservationPolicy::DisabledControl:
        return std::chrono::microseconds(10);
      case ObservationPolicy::Predictive: {
        ++stats_.table_hits;
        const auto state = counters_[bucket(elapsed)];
        const std::uint32_t delay = state == StronglyNotReady ? 8 :
                                    state == WeaklyNotReady ? 4 :
                                    state == WeaklyReady ? 1 : 0;
        return std::chrono::microseconds(delay > 50 ? 50 : delay);
      }
    }
    return std::chrono::microseconds(50);
  }

  void observed(ObservationPolicy policy, Clock::duration elapsed, bool hit) noexcept {
#ifdef CUDMGKRNL_DIAGNOSTICS
    ++stats_.observations;
    if (hit) ++stats_.hits;
    else ++stats_.misses;
#endif
    if (policy != ObservationPolicy::Predictive) return;
    auto& state = counters_[bucket(elapsed)];
    if (hit) {
      if (state < StronglyReady) ++state;
    } else if (state > StronglyNotReady) {
      --state;
    }
    ++stats_.predictor_updates;
    // Strongly-not-ready selects the bounded 8 us fallback interval.
    if (!hit && state == StronglyNotReady)
      ++stats_.fallback_observations;
  }

  [[nodiscard]] Stats stats() const noexcept { return stats_; }
  [[nodiscard]] std::array<std::uint8_t, 4> counters() const noexcept { return counters_; }
  [[nodiscard]] std::uint8_t counter(std::size_t index) const noexcept {
    return counters_[index < counters_.size() ? index : counters_.size() - 1];
  }

 private:
  enum : std::uint8_t { StronglyNotReady = 0, WeaklyNotReady = 1,
                        WeaklyReady = 2, StronglyReady = 3 };
  std::array<std::uint8_t, 4> counters_{WeaklyNotReady, WeaklyNotReady,
                                       WeaklyNotReady, WeaklyNotReady};
  Stats stats_{};
};

}  // namespace cudmgkrnl::detail
