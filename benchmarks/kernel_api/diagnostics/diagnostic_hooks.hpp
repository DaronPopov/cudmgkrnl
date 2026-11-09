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
  std::uint64_t mutex_acquire_wait_ns = 0;
  std::uint64_t mutex_max_acquire_wait_ns = 0;
  std::uint64_t mutex_hold_ns = 0;
  std::uint64_t mutex_max_hold_ns = 0;
  std::uint64_t mutex_calls = 0;
  std::uint64_t mutex_hold_calls = 0;
  std::uint64_t trace_records = 0;
  std::uint64_t trace_dropped = 0;
};

struct WaitTraceRecord {
  std::uint64_t wait_sequence = 0;
  std::uint64_t epoch_generation = 0;
  std::uint64_t record_generation = 0;
  std::uint64_t submission_to_wait_ns = 0;
  std::uint64_t elapsed_wait_ns = 0;
  std::uint64_t predictor_elapsed_ns = 0;
  std::uint64_t inter_observation_ns = 0;
  std::uint64_t wake_to_observation_ns = 0;
  std::uint64_t predictor_decision_ns = 0;
  std::uint64_t requested_sleep_ns = 0;
  std::uint64_t actual_sleep_ns = 0;
  std::uint64_t completion_to_return_ns = 0;
  std::uint32_t ticket = 0;
  std::uint32_t recommended_delay_us = 0;
  std::uint8_t bucket = 0;
  std::uint8_t counter_before = 0;
  std::uint8_t counter_after = 0;
  bool completion_visible = false;
  bool decision_made = false;
  bool cold_start = false;
  bool fallback = false;
};

void enable(Runtime& runtime, bool enabled);
void set_wait_policy(Runtime& runtime, WaitPolicy policy);
void reset_wait_predictor(Runtime& runtime);
[[nodiscard]] WaitMetrics wait_metrics(Runtime& runtime);
void enable_wait_trace(Runtime& runtime, bool enabled);
std::size_t snapshot_wait_trace(Runtime& runtime, WaitTraceRecord* destination,
                                std::size_t capacity);
void set_next_wait_submission_age(std::uint64_t age_ns) noexcept;
std::size_t snapshot(Runtime& runtime, Record* destination, std::size_t capacity);

}  // namespace cudmgkrnl::detail::diagnostics
#endif
