#pragma once

#include "cudmgkrnl/runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace e2e {

struct Config {
  std::string suite = "smoke";
  std::uint64_t seed = 12345;
  std::size_t iterations = 2000;
  std::size_t warmup = 20;
  std::size_t samples = 100;
  std::string json_path;
  std::string csv_path;
};

struct GpuInfo {
  std::string name = "unavailable";
  int compute_major = 0;
  int compute_minor = 0;
  int runtime_version = 0;
  int driver_version = 0;
};

struct Measurement {
  std::string name;
  std::string unit;
  std::string timing_boundary;
  std::vector<double> samples;
  std::size_t elements = 0;
  std::size_t operations = 0;
  std::size_t bytes = 0;
  double total_duration_ms = 0.0;
};

struct ScenarioResult {
  bool passed = true;
  std::string error;
  std::vector<Measurement> measurements;
};

struct Scenario {
  std::string name;
  std::string category;
  std::string description;
  std::function<ScenarioResult(const Config &)> run;
};

struct ScenarioRecord {
  std::string name;
  std::string category;
  std::string description;
  bool passed = false;
  std::string error;
  double duration_ms = 0.0;
  std::vector<Measurement> measurements;
};

std::vector<Scenario> register_scenarios();
bool scenario_in_suite(const Scenario &scenario, const std::string &suite);
void write_json_report(const std::string &path, const Config &config, const GpuInfo &gpu,
                       const std::vector<ScenarioRecord> &results);
void write_csv_report(const std::string &path, const std::vector<ScenarioRecord> &results);
std::string json_escape(const std::string &value);
void print_measurement_summary(const Measurement &measurement);

} // namespace e2e
