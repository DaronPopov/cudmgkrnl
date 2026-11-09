#pragma once

#ifdef CUDMGKRNL_DIAGNOSTICS
#include "cudmgkrnl/runtime.hpp"
#include "runtime/observation_controller.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace cudmgkrnl::detail::diagnostics {

struct Record {
  std::uint32_t ticket = 0;
  std::uint32_t cta_count = 0;
  std::uint64_t epoch = 0;
  std::uint64_t element_count = 0;
  // Six ordered samples from one leader lane on the sm_86 %globaltimer domain.
  std::array<std::uint64_t, 6> device_globaltimer_ns{};
};

enum class WaitPolicy : std::uint8_t { Fixed, Adaptive, Predictive, DisabledControl };
struct WaitMetrics {
  std::uint64_t observations = 0;
  std::uint64_t hits = 0;
  std::uint64_t misses = 0;
  std::uint64_t predictor_updates = 0;
  std::uint64_t fallback_observations = 0;
  std::uint64_t table_hits = 0;
  std::uint64_t table_misses = 0;
  std::uint64_t mutex_contentions = 0;
};

void enable(Runtime& runtime, bool enabled);
void set_wait_policy(Runtime& runtime, WaitPolicy policy);
void reset_wait_predictor(Runtime& runtime);
[[nodiscard]] WaitMetrics wait_metrics(Runtime& runtime);
std::size_t snapshot(Runtime& runtime, Record* destination, std::size_t capacity);

}  // namespace cudmgkrnl::detail::diagnostics
#endif
