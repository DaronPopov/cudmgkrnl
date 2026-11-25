#include "observation_controller.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>

using cudmgkrnl::detail::ObservationController;
using cudmgkrnl::detail::ObservationPolicy;

namespace {
void require(bool condition, const char *message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}
} // namespace

int main() {
  using namespace std::chrono_literals;
  ObservationController predictor;
  cudmgkrnl::detail::AdaptiveSchedule adaptive;
  const auto zero = ObservationController::Clock::duration::zero();
  require(predictor.counters() == std::array<std::uint8_t, 4>{1, 1, 1, 1},
          "cold start is deterministic weakly-not-ready");
  require(predictor.next_delay(ObservationPolicy::Predictive, zero, adaptive) == 4us,
          "cold start chooses bounded conservative delay");

  predictor.observed(ObservationPolicy::Predictive, 0us, false);
  require(predictor.counters()[0] == 0 && predictor.stats().misses == 1,
          "early observation miss saturates toward not-ready");
  require(predictor.next_delay(ObservationPolicy::Predictive, 0us, adaptive) == 8us,
          "strongly-not-ready selects bounded fallback");
  for (int i = 0; i < 8; ++i)
    predictor.observed(ObservationPolicy::Predictive, 0us, false);
  require(predictor.counters()[0] == 0 && predictor.stats().fallback_observations == 9,
          "repeated misses remain saturated and count fallback");

  for (int i = 0; i < 3; ++i)
    predictor.observed(ObservationPolicy::Predictive, 0us, true);
  require(predictor.counters()[0] == 3 && predictor.stats().hits == 3,
          "successful observation saturates toward ready");
  require(predictor.next_delay(ObservationPolicy::Predictive, 0us, adaptive) == 0us,
          "strongly-ready selects immediate observation");
  require(predictor.next_delay(ObservationPolicy::Predictive, 1us, adaptive) <= 50us,
          "every predictor recommendation is bounded");

  require(predictor.next_delay(ObservationPolicy::Fixed, 0us, adaptive) == 50us,
          "fixed policy retains 50 us schedule");
  for (int i = 0; i < 64; ++i)
    require(adaptive.next_delay() == 0us, "adaptive immediate poll phase changed");
  require(adaptive.next_delay() == 1us && adaptive.next_delay() == 2us &&
              adaptive.next_delay() == 4us && adaptive.next_delay() == 8us &&
              adaptive.next_delay() == 16us && adaptive.next_delay() == 32us &&
              adaptive.next_delay() == 50us && adaptive.next_delay() == 50us,
          "adaptive bounded backoff sequence changed");
  require(predictor.next_delay(ObservationPolicy::DisabledControl, 0us, adaptive) == 10us,
          "prediction-disabled control is deterministic 10 us");

  predictor.reset();
  require(predictor.stats().observations == 0 &&
              predictor.counters() == std::array<std::uint8_t, 4>{1, 1, 1, 1},
          "reset isolates predictor history");
  std::cout
      << "PASS: bounded predictor cold start, saturation, updates, fallback, reset and controls\n";
}
