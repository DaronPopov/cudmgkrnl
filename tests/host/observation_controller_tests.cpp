#include "observation_controller.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>

using cudmgkrnl::detail::ObservationController;
using cudmgkrnl::detail::ObservationPolicy;

namespace {
void require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}
}

int main() {
  using namespace std::chrono_literals;
  ObservationController predictor;
  const auto zero = ObservationController::Clock::duration::zero();
  require(predictor.counters() == std::array<std::uint8_t, 4>{1, 1, 1, 1},
          "cold start is deterministic weakly-not-ready");
  require(predictor.next_delay(ObservationPolicy::Predictive, zero, 0, 0) == 4us,
          "cold start chooses bounded conservative delay");

  predictor.observed(ObservationPolicy::Predictive, 0us, false);
  require(predictor.counters()[0] == 0 && predictor.stats().misses == 1,
          "early observation miss saturates toward not-ready");
  require(predictor.next_delay(ObservationPolicy::Predictive, 0us, 0, 0) == 8us,
          "strongly-not-ready selects bounded fallback");
  for (int i = 0; i < 8; ++i)
    predictor.observed(ObservationPolicy::Predictive, 0us, false);
  require(predictor.counters()[0] == 0 && predictor.stats().fallback_observations == 9,
          "repeated misses remain saturated and count fallback");

  for (int i = 0; i < 3; ++i)
    predictor.observed(ObservationPolicy::Predictive, 0us, true);
  require(predictor.counters()[0] == 3 && predictor.stats().hits == 3,
          "successful observation saturates toward ready");
  require(predictor.next_delay(ObservationPolicy::Predictive, 0us, 0, 0) == 0us,
          "strongly-ready selects immediate observation");
  require(predictor.next_delay(ObservationPolicy::Predictive, 1us, 0, 0) <= 50us,
          "every predictor recommendation is bounded");

  require(predictor.next_delay(ObservationPolicy::Fixed, 0us, 0, 0) == 50us,
          "fixed policy retains 50 us schedule");
  require(predictor.next_delay(ObservationPolicy::Adaptive, 0us, 63, 1) == 0us &&
              predictor.next_delay(ObservationPolicy::Adaptive, 0us, 64, 1) == 1us,
          "adaptive policy retains immediate poll threshold");
  require(predictor.next_delay(ObservationPolicy::DisabledControl, 0us, 0, 0) == 10us,
          "prediction-disabled control is deterministic 10 us");

  predictor.reset();
  require(predictor.stats().observations == 0 &&
              predictor.counters() == std::array<std::uint8_t, 4>{1, 1, 1, 1},
          "reset isolates predictor history");
  std::cout << "PASS: bounded predictor cold start, saturation, updates, fallback, reset and controls\n";
}
