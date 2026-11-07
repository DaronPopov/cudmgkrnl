#include "support/gpu_test_support.hpp"
#include "test_cases.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <array>
#include <cmath>

namespace cudmgkrnl::tests {
using test_support::require;
using test_support::rejects;
void test_epoch_replacement() {
  constexpr std::size_t count = 257;
  constexpr std::size_t bytes = count * sizeof(float);
  cudmgkrnl::Runtime runtime({0, {bytes * 4, 64}, 4});
  runtime.start();
  const auto a = runtime.allocate(bytes);
  const auto b = runtime.allocate(bytes);
  const auto out_a = runtime.allocate(bytes);
  const auto out_b = runtime.allocate(bytes);
  std::array<float, count> left{}, right{}, result{};
  for (std::size_t i = 0; i < count; ++i) {
    left[i] = static_cast<float>(i) * 0.125F;
    right[i] = static_cast<float>(i) * 0.25F + 2.0F;
  }
  runtime.upload(a, left.data(), bytes);
  runtime.upload(b, right.data(), bytes);
  cudmgkrnl::WorkloadDescriptor first{};
  first.operation = cudmgkrnl::WorkloadOperation::AddFloat;
  first.input_a = a;
  first.input_b = b;
  first.output = out_a;
  first.element_count = count;
  auto chained = first;
  chained.input_a = out_a;
  chained.output = out_b;

  const auto epoch_a = runtime.begin_epoch();
  require(runtime.epoch_status(epoch_a).state == cudmgkrnl::EpochState::Active,
          "new epoch did not confirm Active");
  const auto a1 = runtime.submit(epoch_a, first);
  const auto a2 = runtime.submit(epoch_a, chained);
  require(runtime.epoch_status(epoch_a).commands_admitted == 2,
          "epoch-local admission count is wrong");
  runtime.wait(a1);
  runtime.wait(a2);
  require(runtime.status(a1) == cudmgkrnl::SubmissionState::Completed &&
              runtime.status(a2) == cudmgkrnl::SubmissionState::Completed,
          "epoch A work did not complete");
  runtime.drain_epoch(epoch_a);
  auto retired_a = runtime.epoch_status(epoch_a);
  require(retired_a.state == cudmgkrnl::EpochState::Retired &&
              retired_a.commands_admitted == 2 && retired_a.commands_completed == 2 &&
              retired_a.commands_outstanding == 0,
          "epoch A retirement accounting is inconsistent");
  runtime.drain_epoch(epoch_a);
  require(runtime.status(a1) == cudmgkrnl::SubmissionState::Completed,
          "retiring epoch A invalidated its completed submission");
  runtime.download(out_b, result.data(), bytes);
  for (std::size_t i = 0; i < count; ++i)
    require(std::abs(result[i] - (left[i] + 2.0F * right[i])) < 1e-6F,
            "epoch A FIFO result is incorrect");

  cudmgkrnl::Runtime foreign;
  foreign.start();
  rejects([&] { (void)foreign.epoch_status(epoch_a); }, "foreign runtime accepted epoch status");
  const auto epoch_b = runtime.begin_epoch();
  require(epoch_b.generation() != epoch_a.generation() &&
              runtime.epoch_status(epoch_a).state == cudmgkrnl::EpochState::Retired,
          "sequential epoch identity was reused or history lost");
  const auto before_stale = runtime.dispatcher_stats().commands_published;
  rejects([&] { (void)runtime.submit(epoch_a, first); }, "stale epoch authorized submission into B");
  rejects([&] { (void)foreign.submit(epoch_b, first); }, "foreign runtime accepted epoch submission");
  require(runtime.dispatcher_stats().commands_published == before_stale,
          "stale epoch rejection published a command");
  const auto b1 = runtime.submit(epoch_b, first);
  runtime.wait(b1);
  runtime.drain_epoch(epoch_b);
  require(runtime.epoch_status(epoch_b).state == cudmgkrnl::EpochState::Retired &&
              runtime.status(b1) == cudmgkrnl::SubmissionState::Completed,
          "epoch B did not retire with completion preserved");
  runtime.download(out_a, result.data(), bytes);
  for (std::size_t i = 0; i < count; ++i)
    require(std::abs(result[i] - (left[i] + right[i])) < 1e-6F,
            "reused allocation produced incorrect epoch B output");
  require(runtime.dispatcher_stats().kernel_launch_count == 2,
          "sequential epochs launched an unexpected number of persistent kernels");
  foreign.shutdown();
  runtime.shutdown();
}
}  // namespace cudmgkrnl::tests
