#include "harness.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

#ifndef CUDMGKRNL_E2E_BUILD_TYPE
#define CUDMGKRNL_E2E_BUILD_TYPE "unknown"
#endif
#ifndef CUDMGKRNL_E2E_SCHEMA_VERSION
#define CUDMGKRNL_E2E_SCHEMA_VERSION 1
#endif

namespace e2e {
namespace {

struct Summary {
  double minimum = 0;
  double median = 0;
  double p95 = 0;
  double maximum = 0;
  double total = 0;
};

Summary summarize(const std::vector<double> &values) {
  Summary result;
  if (values.empty())
    return result;
  auto sorted = values;
  std::sort(sorted.begin(), sorted.end());
  result.minimum = sorted.front();
  result.maximum = sorted.back();
  result.median = sorted[sorted.size() / 2];
  const auto p95_index = static_cast<std::size_t>(std::ceil(0.95 * sorted.size())) - 1;
  result.p95 = sorted[std::min(p95_index, sorted.size() - 1)];
  result.total = std::accumulate(values.begin(), values.end(), 0.0);
  return result;
}

std::string csv_escape(const std::string &value) {
  if (value.find_first_of(",\"\r\n") == std::string::npos)
    return value;
  std::string out = "\"";
  for (char c : value) {
    if (c == '"')
      out += '"';
    out += c;
  }
  out += '"';
  return out;
}

template <class Writer> void atomic_write(const std::string &path, Writer &&writer) {
  namespace fs = std::filesystem;
  const fs::path destination(path);
  if (destination.empty())
    throw std::invalid_argument("Report path is empty");
  if (!destination.parent_path().empty())
    fs::create_directories(destination.parent_path());
  const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path temporary = destination.string() + ".tmp." + std::to_string(nonce);
  try {
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    if (!output)
      throw std::runtime_error("Cannot open temporary report: " + temporary.string());
    writer(output);
    output.flush();
    if (!output)
      throw std::runtime_error("Failed writing report: " + temporary.string());
    output.close();
    fs::rename(temporary, destination);
  } catch (...) {
    std::error_code ignored;
    fs::remove(temporary, ignored);
    throw;
  }
}

void write_measurement_json(std::ostream &out, const Measurement &measurement) {
  const auto stats = summarize(measurement.samples);
  out << "{\"name\":\"" << json_escape(measurement.name) << "\",\"unit\":\""
      << json_escape(measurement.unit) << "\",\"timing_boundary\":\""
      << json_escape(measurement.timing_boundary)
      << "\",\"sample_count\":" << measurement.samples.size() << ",\"minimum\":" << stats.minimum
      << ",\"median\":" << stats.median << ",\"p95\":" << stats.p95
      << ",\"maximum\":" << stats.maximum << ",\"sample_value_sum\":" << stats.total
      << ",\"total_duration_ms\":" << measurement.total_duration_ms
      << ",\"elements\":" << measurement.elements << ",\"operations\":" << measurement.operations
      << ",\"bytes\":" << measurement.bytes << ",\"samples\":[";
  for (std::size_t i = 0; i < measurement.samples.size(); ++i) {
    if (i)
      out << ',';
    out << measurement.samples[i];
  }
  out << "]}";
}

} // namespace

std::string json_escape(const std::string &value) {
  std::ostringstream out;
  for (const unsigned char c : value) {
    switch (c) {
    case '"':
      out << "\\\"";
      break;
    case '\\':
      out << "\\\\";
      break;
    case '\b':
      out << "\\b";
      break;
    case '\f':
      out << "\\f";
      break;
    case '\n':
      out << "\\n";
      break;
    case '\r':
      out << "\\r";
      break;
    case '\t':
      out << "\\t";
      break;
    default:
      if (c < 0x20)
        out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<unsigned>(c)
            << std::dec;
      else
        out << static_cast<char>(c);
    }
  }
  return out.str();
}

void print_measurement_summary(const Measurement &measurement) {
  const auto stats = summarize(measurement.samples);
  std::cout << "  " << measurement.name << " median=" << stats.median << ' ' << measurement.unit
            << " p95=" << stats.p95 << " min=" << stats.minimum << " max=" << stats.maximum
            << " n=" << measurement.samples.size() << " total_ms=" << measurement.total_duration_ms
            << '\n';
}

void write_json_report(const std::string &path, const Config &config, const GpuInfo &gpu,
                       const std::vector<ScenarioRecord> &results) {
  atomic_write(path, [&](std::ostream &out) {
    out << std::setprecision(12);
    out << "{\n  \"schema_version\":" << CUDMGKRNL_E2E_SCHEMA_VERSION
        << ",\n  \"harness_version\":\"PASS08\",\n  \"build_configuration\":\""
        << json_escape(CUDMGKRNL_E2E_BUILD_TYPE)
        << "\",\n  \"runtime_version\":\"unknown (not embedded)\","
        << "\n  \"git_commit\":null,\n  \"seed\":" << config.seed
        << ",\n  \"iterations\":" << config.iterations << ",\n  \"warmup\":" << config.warmup
        << ",\n  \"samples_requested\":" << config.samples << ",\n  \"suite\":\""
        << json_escape(config.suite) << "\","
        << "\n  \"cuda\":{\"runtime_version\":" << gpu.runtime_version
        << ",\"driver_version\":" << gpu.driver_version << ",\"gpu_name\":\""
        << json_escape(gpu.name) << "\",\"compute_capability\":\"" << gpu.compute_major << '.'
        << gpu.compute_minor << "\"},"
        << "\n  \"scenarios\":[";
    for (std::size_t i = 0; i < results.size(); ++i) {
      const auto &result = results[i];
      if (i)
        out << ',';
      out << "\n    {\"name\":\"" << json_escape(result.name) << "\",\"category\":\""
          << json_escape(result.category) << "\",\"description\":\""
          << json_escape(result.description) << "\",\"status\":\""
          << (result.passed ? "passed" : "failed") << "\",\"duration_ms\":" << result.duration_ms
          << ",\"error\":\"" << json_escape(result.error) << "\",\"measurements\":[";
      for (std::size_t j = 0; j < result.measurements.size(); ++j) {
        if (j)
          out << ',';
        write_measurement_json(out, result.measurements[j]);
      }
      out << "]}";
    }
    out << "\n  ]\n}\n";
  });
}

void write_csv_report(const std::string &path, const std::vector<ScenarioRecord> &results) {
  atomic_write(path, [&](std::ostream &out) {
    out << std::setprecision(12)
        << "scenario,category,metric,unit,timing_boundary,sample_count,minimum,median,p95,maximum,"
           "sample_value_sum,total_duration_ms,elements,operations,bytes\n";
    for (const auto &scenario : results) {
      for (const auto &measurement : scenario.measurements) {
        const auto stats = summarize(measurement.samples);
        out << csv_escape(scenario.name) << ',' << csv_escape(scenario.category) << ','
            << csv_escape(measurement.name) << ',' << csv_escape(measurement.unit) << ','
            << csv_escape(measurement.timing_boundary) << ',' << measurement.samples.size() << ','
            << stats.minimum << ',' << stats.median << ',' << stats.p95 << ',' << stats.maximum
            << ',' << stats.total << ',' << measurement.total_duration_ms << ','
            << measurement.elements << ',' << measurement.operations << ',' << measurement.bytes
            << '\n';
      }
    }
  });
}

} // namespace e2e
