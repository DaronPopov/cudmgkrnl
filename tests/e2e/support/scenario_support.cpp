#include "scenario_support.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
namespace e2e::support {
using namespace cudmgkrnl;
using Clock = std::chrono::steady_clock;
using namespace cudmgkrnl;
extern const std::size_t kLargeElements = 1U << 20;
extern const std::size_t kBenchmarkElements = 1U << 18;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::vector<float> make_values(std::size_t count, std::uint64_t seed, std::uint64_t lane) {
  Rng rng(seed ^ (lane * 0x9e3779b97f4a7c15ULL));
  std::vector<float> values(count);
  constexpr std::array<float, 12> patterns{0.0F,          -0.0F,    -3.25F,  7.5F,
                                           0.125F,        -0.0625F, 1024.0F, -2048.0F,
                                           0.0009765625F, 31.0F,    -0.5F,   2.0F};
  for (std::size_t i = 0; i < count; ++i) {
    const auto choice = static_cast<std::size_t>((rng.next() + i + lane) % patterns.size());
    values[i] = patterns[choice];
  }
  return values;
}

std::vector<float> reference_add(const std::vector<float> &a, const std::vector<float> &b) {
  require(a.size() == b.size(), "CPU oracle input sizes differ");
  std::vector<float> result(a.size());
  for (std::size_t i = 0; i < a.size(); ++i)
    result[i] = a[i] + b[i];
  return result;
}

void compare_add(const std::vector<float> &expected, const std::vector<float> &actual,
                 std::size_t count, const std::string &scenario, std::uint64_t seed,
                 const std::vector<float> *input_a, const std::vector<float> *input_b) {
  require(actual.size() >= count && expected.size() >= count,
          scenario + ": result buffer is smaller than expected");
  for (std::size_t i = 0; i < count; ++i) {
    const float e = expected[i];
    const float a = actual[i];
    const bool integer_like = std::trunc(e) == e && std::abs(e) < 16777216.0F;
    const bool equal = integer_like ? (a == e) : std::abs(a - e) <= 1.0e-6F + 1.0e-6F * std::abs(e);
    if (!equal) {
      std::ostringstream message;
      message << scenario << ": AddFloat mismatch index=" << i << " expected=" << e
              << " actual=" << a << " count=" << count << " seed=" << seed;
      if (input_a && input_b)
        message << " input_a=" << (*input_a)[i] << " input_b=" << (*input_b)[i];
      throw std::runtime_error(message.str());
    }
  }
}

WorkloadDescriptor add_work(BufferHandle a, BufferHandle b, BufferHandle out, std::size_t count) {
  WorkloadDescriptor work{};
  work.operation = WorkloadOperation::AddFloat;
  work.input_a = a;
  work.input_b = b;
  work.output = out;
  work.element_count = count;
  return work;
}

Triple allocate_triple(Runtime &runtime, std::size_t count) {
  const auto bytes = count * sizeof(float);
  return {runtime.allocate(bytes), runtime.allocate(bytes), runtime.allocate(bytes), count};
}

void upload_inputs(Runtime &runtime, const Triple &buffers, const std::vector<float> &a,
                   const std::vector<float> &b) {
  require(a.size() <= buffers.capacity && b.size() <= buffers.capacity,
          "input exceeds allocated E2E buffers");
  try {
    runtime.upload(buffers.a, a.data(), a.size() * sizeof(float));
  } catch (const std::exception &error) {
    throw std::runtime_error("upload input A (elements=" + std::to_string(a.size()) +
                             "): " + error.what());
  }
  try {
    runtime.upload(buffers.b, b.data(), b.size() * sizeof(float));
  } catch (const std::exception &error) {
    throw std::runtime_error("upload input B (elements=" + std::to_string(b.size()) +
                             "): " + error.what());
  }
}

std::vector<float> download_output(Runtime &runtime, const Triple &buffers, std::size_t count) {
  std::vector<float> output(count);
  runtime.download(buffers.out, output.data(), output.size() * sizeof(float));
  return output;
}

} // namespace e2e::support
