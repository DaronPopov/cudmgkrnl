#include "cudmgkrnl/kernel.hpp"
#include "runtime_test_hooks.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using cudmgkrnl::BufferHandle;
using cudmgkrnl::Runtime;
using cudmgkrnl::mapping::IndependentContext;
using cudmgkrnl::mapping::IndependentContract;

struct ResidentScale {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext index, const float *input, float *output,
                             float scale) const {
    const auto i = index.global_index();
    output[i] = input[i] * scale;
  }
};

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void test_resident_kernel_recovery() {
  using namespace cudmgkrnl::detail::testing;
  constexpr std::size_t count = 65537;
  Runtime runtime({0, {}, 8, 2});
  runtime.start();
  use_predictive_observation(runtime);
  std::vector<float> input(count), observed(count);
  for (std::size_t i = 0; i < count; ++i)
    input[i] = static_cast<float>(static_cast<int>(i % 31) - 15) * 0.125F;
  const BufferHandle input_handle = runtime.allocate(count * sizeof(float));
  const BufferHandle output_handle = runtime.allocate(count * sizeof(float));
  runtime.upload(input_handle, input.data(), count * sizeof(float));
  runtime.register_kernel(cudmgkrnl::mapping::make_kernel<ResidentScale>(),
                          cudmgkrnl::read<float>(input_handle),
                          cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(1.75F));

  auto epoch = runtime.begin_epoch();
  hold_resident_worker(runtime, 1);
  auto pending = runtime.submit(cudmgkrnl::mapping::make_kernel<ResidentScale>(),
                                cudmgkrnl::mapping::LogicalGeometry{count, 47},
                                cudmgkrnl::read<float>(input_handle),
                                cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(1.75F));
  require(wait_for_resident_worker_hold(runtime, std::chrono::seconds(5)),
          "generic worker hold was not reached");
  arm(Fault::WaitTimeout);
  bool timed_out = false;
  try {
    runtime.wait(pending);
  } catch (const std::runtime_error &) {
    timed_out = true;
  }
  require(timed_out && runtime.status(pending) == cudmgkrnl::SubmissionState::Executing,
          "generic wait timeout falsely completed the ticket");
  require(runtime.epoch_status(epoch).commands_outstanding == 1 && persistent_ring_live(runtime),
          "generic wait timeout retired live command resources");
  release_resident_worker(runtime);
  runtime.wait(pending);
  runtime.drain_epoch(epoch);
  require(runtime.status(pending) == cudmgkrnl::SubmissionState::Completed,
          "generic command did not settle after confirmed completion");
  runtime.download(output_handle, observed.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i)
    require(std::abs(observed[i] - input[i] * 1.75F) < 1e-6F,
            "generic recovery output differs from CPU oracle");

  epoch = runtime.begin_epoch();
  hold_resident_worker(runtime, 0);
  pending = runtime.submit(cudmgkrnl::mapping::make_kernel<ResidentScale>(),
                           cudmgkrnl::mapping::LogicalGeometry{count, 47},
                           cudmgkrnl::read<float>(input_handle),
                           cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(-0.5F));
  require(wait_for_resident_worker_hold(runtime, std::chrono::seconds(5)),
          "generic drain worker hold was not reached");
  arm(Fault::DrainTimeout);
  timed_out = false;
  try {
    runtime.drain_epoch(epoch);
  } catch (const std::runtime_error &) {
    timed_out = true;
  }
  require(timed_out && runtime.epoch_status(epoch).state == cudmgkrnl::EpochState::Failed &&
              runtime.status(pending) == cudmgkrnl::SubmissionState::Executing &&
              persistent_ring_live(runtime),
          "generic drain timeout released unresolved device resources");
  arm(Fault::RecoverySync);
  bool query_recovery_failed = false;
  try {
    runtime.drain_epoch(epoch);
  } catch (const std::runtime_error &) {
    query_recovery_failed = true;
  }
  require(query_recovery_failed && persistent_ring_live(runtime) &&
              runtime.status(pending) == cudmgkrnl::SubmissionState::Executing,
          "generic recovery-sync failure falsely retired unresolved work");
  release_resident_worker(runtime);
  runtime.drain_epoch(epoch);
  require(runtime.status(pending) == cudmgkrnl::SubmissionState::Completed &&
              !persistent_ring_live(runtime),
          "generic command did not retire after recovery established completion");
  runtime.download(output_handle, observed.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i)
    require(std::abs(observed[i] - input[i] * -0.5F) < 1e-6F,
            "generic drain-recovery output differs from CPU oracle");

  epoch = runtime.begin_epoch();
  hold_resident_worker(runtime, 0);
  pending = runtime.submit(cudmgkrnl::mapping::make_kernel<ResidentScale>(),
                           cudmgkrnl::mapping::LogicalGeometry{count, 47},
                           cudmgkrnl::read<float>(input_handle),
                           cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(0.25F));
  require(wait_for_resident_worker_hold(runtime, std::chrono::seconds(5)),
          "generic query worker hold was not reached");
  arm(Fault::WaitQuery);
  bool query_failed = false;
  try {
    runtime.wait(pending);
  } catch (const std::runtime_error &) {
    query_failed = true;
  }
  require(query_failed && runtime.epoch_status(epoch).state == cudmgkrnl::EpochState::Failed &&
              runtime.status(pending) == cudmgkrnl::SubmissionState::Executing,
          "generic CUDA query failure falsely completed the command");
  arm(Fault::RecoverySync);
  bool recovery_failed = false;
  try {
    runtime.drain_epoch(epoch);
  } catch (const std::runtime_error &) {
    recovery_failed = true;
  }
  require(recovery_failed && persistent_ring_live(runtime) &&
              runtime.status(pending) == cudmgkrnl::SubmissionState::Executing,
          "generic failed recovery synchronization released unresolved resources");
  release_resident_worker(runtime);
  runtime.drain_epoch(epoch);
  require(runtime.status(pending) == cudmgkrnl::SubmissionState::Completed &&
              !persistent_ring_live(runtime),
          "generic query-failed command did not settle after recovery");

  epoch = runtime.begin_epoch();
  pending = runtime.submit(cudmgkrnl::mapping::make_kernel<ResidentScale>(),
                           cudmgkrnl::mapping::LogicalGeometry{count, 47},
                           cudmgkrnl::read<float>(input_handle),
                           cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(1.25F));
  runtime.shutdown();
  require(runtime.status(pending) == cudmgkrnl::SubmissionState::Completed &&
              runtime.epoch_status(epoch).state == cudmgkrnl::EpochState::Retired,
          "shutdown did not confirm and retire pending generic work");
  runtime.shutdown();
}

void test_resident_kernel_capacity() {
  using namespace cudmgkrnl::detail::testing;
  constexpr std::size_t count = 513;
  Runtime runtime({0, {}, 1, 1});
  runtime.start();
  std::vector<float> values(count, 2.0F);
  const auto input = runtime.allocate(count * sizeof(float));
  const auto output = runtime.allocate(count * sizeof(float));
  runtime.upload(input, values.data(), count * sizeof(float));
  const auto kernel = cudmgkrnl::mapping::make_kernel<ResidentScale>();
  runtime.register_kernel(kernel, cudmgkrnl::read<float>(input), cudmgkrnl::write<float>(output),
                          cudmgkrnl::scalar(3.0F));
  const auto epoch = runtime.begin_epoch();
  hold_resident_worker(runtime, 0);
  const auto pending = runtime.submit(kernel, cudmgkrnl::mapping::LogicalGeometry{count, 17},
                                      cudmgkrnl::read<float>(input),
                                      cudmgkrnl::write<float>(output), cudmgkrnl::scalar(3.0F));
  require(wait_for_resident_worker_hold(runtime, std::chrono::seconds(5)),
          "capacity worker hold was not reached");
  bool full = false;
  try {
    (void)runtime.submit(kernel, cudmgkrnl::mapping::LogicalGeometry{count, 17},
                         cudmgkrnl::read<float>(input), cudmgkrnl::write<float>(output),
                         cudmgkrnl::scalar(4.0F));
  } catch (const std::length_error &) {
    full = true;
  }
  require(full && runtime.epoch_status(epoch).commands_admitted == 1,
          "resident generic submission exceeded bounded queue capacity");
  release_resident_worker(runtime);
  runtime.wait(pending);
  runtime.drain_epoch(epoch);
  runtime.release(input);
  runtime.release(output);
  runtime.shutdown();
}
} // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    return 77;
  try {
    test_resident_kernel_recovery();
    test_resident_kernel_capacity();
    std::puts("PASS: registered resident kernel capacity, timeout, and recovery ownership");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
