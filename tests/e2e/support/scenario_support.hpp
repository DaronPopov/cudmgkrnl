#pragma once
#include "../harness.hpp"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cudmgkrnl/runtime.hpp>
#include <string>
#include <vector>
namespace e2e::support {
using Clock = std::chrono::steady_clock;
extern const std::size_t kLargeElements;
extern const std::size_t kBenchmarkElements;
void require(bool condition, const std::string &message);
template <class Exception, class Function>
void expect_exception(Function &&function, const std::string &message) {
  try {
    function();
  } catch (const Exception &) {
    return;
  } catch (const std::exception &error) {
    throw std::runtime_error(message + ": wrong exception category: " + error.what());
  }
  throw std::runtime_error(message + ": operation unexpectedly succeeded");
}
struct Rng {
  explicit Rng(std::uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  std::uint64_t next() {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545F4914F6CDD1DULL;
  }
  std::uint64_t state;
};
std::vector<float> make_values(std::size_t, std::uint64_t, std::uint64_t);
std::vector<float> reference_add(const std::vector<float> &, const std::vector<float> &);
void compare_add(const std::vector<float> &, const std::vector<float> &, std::size_t,
                 const std::string &, std::uint64_t, const std::vector<float> * = nullptr,
                 const std::vector<float> * = nullptr);
cudmgkrnl::WorkloadDescriptor add_work(cudmgkrnl::BufferHandle, cudmgkrnl::BufferHandle,
                                       cudmgkrnl::BufferHandle, std::size_t);
struct Triple {
  cudmgkrnl::BufferHandle a, b, out;
  std::size_t capacity = 0;
};
Triple allocate_triple(cudmgkrnl::Runtime &, std::size_t);
void upload_inputs(cudmgkrnl::Runtime &, const Triple &, const std::vector<float> &,
                   const std::vector<float> &);
std::vector<float> download_output(cudmgkrnl::Runtime &, const Triple &, std::size_t);
} // namespace e2e::support
