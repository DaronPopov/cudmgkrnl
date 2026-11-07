#include "support/gpu_test_support.hpp"
#include "test_cases.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <array>
#include <cmath>
#include <optional>
#include <vector>

namespace cudmgkrnl::tests {
using test_support::require;
using test_support::rejects;
void test_activation_drain_stress(unsigned cycles) {
  constexpr std::size_t count = 256;
  constexpr std::size_t bytes = count * sizeof(float);
  cudmgkrnl::Runtime runtime({0, {bytes * 3, 64}, 2});
  runtime.start();
  const auto a = runtime.allocate(bytes);
  const auto b = runtime.allocate(bytes);
  const auto out = runtime.allocate(bytes);
  std::vector<float> left(count), right(count), result(count);
  for (std::size_t i = 0; i < count; ++i) {
    left[i] = static_cast<float>(i) * 0.25F;
    right[i] = static_cast<float>(i) * 0.5F + 1.0F;
  }
  runtime.upload(a, left.data(), bytes);
  runtime.upload(b, right.data(), bytes);
  cudmgkrnl::WorkloadDescriptor work{};
  work.operation = cudmgkrnl::WorkloadOperation::AddFloat;
  work.input_a = a;
  work.input_b = b;
  work.output = out;
  work.element_count = count;
  std::optional<cudmgkrnl::EpochHandle> first_epoch;
  std::optional<cudmgkrnl::EpochHandle> last_epoch;
  for (unsigned i = 0; i < cycles; ++i) {
    const auto epoch = runtime.begin_epoch();
    if (!first_epoch) first_epoch = epoch;
    last_epoch = epoch;
    const auto submission = runtime.submit(epoch, work);
    runtime.wait(submission);
    require(runtime.status(submission) == cudmgkrnl::SubmissionState::Completed,
            "activation/drain stress submission did not complete");
    runtime.drain_epoch(epoch);
  }
  const auto stats = runtime.dispatcher_stats();
  require(stats.state == cudmgkrnl::DispatcherState::Stopped &&
              stats.kernel_launch_count == cycles && stats.commands_published == cycles &&
              stats.commands_completed == cycles,
          "activation/drain stress lost or replayed commands");
  require(first_epoch && last_epoch && first_epoch->generation() != last_epoch->generation(),
          "sequential epoch stress reused an identity");
  if (cycles <= 64)
    require(runtime.epoch_status(*first_epoch).state == cudmgkrnl::EpochState::Retired,
            "bounded epoch history lost a recent retirement");
  else
    rejects([&] { (void)runtime.epoch_status(*first_epoch); },
            "bounded epoch history retained an expired oldest record");
  runtime.download(out, result.data(), bytes);
  for (std::size_t i = 0; i < count; ++i)
    require(std::abs(result[i] - (left[i] + right[i])) < 1e-6F,
            "activation/drain stress numerical result mismatch");
  runtime.shutdown();
}
void test_persistent_dispatcher(const std::array<float, 193>& input) {
    constexpr std::size_t count = 193;
    constexpr std::size_t bytes = count * sizeof(float);
    {
      cudmgkrnl::Runtime persistent({0, {bytes * 5, 64}, 2});
      persistent.start();
      auto x = persistent.allocate(bytes);
      auto y = persistent.allocate(bytes);
      auto first_out = persistent.allocate(bytes);
      auto second_out = persistent.allocate(bytes);
      std::array<float, count> rhs{}, result{};
      for (std::size_t i = 0; i < count; ++i) rhs[i] = 3.0F + static_cast<float>(i) * 0.125F;
      persistent.upload(x, input.data(), bytes);
      persistent.upload(y, rhs.data(), bytes);
      cudmgkrnl::WorkloadDescriptor add{};
      add.operation = cudmgkrnl::WorkloadOperation::AddFloat;
      add.input_a = x;
      add.input_b = y;
      add.output = first_out;
      add.element_count = count;
      auto invalid = add;
      invalid.operation = static_cast<cudmgkrnl::WorkloadOperation>(255);
      rejects([&] { (void)persistent.submit(invalid); }, "persistent unsupported operation accepted");

      persistent.activate_persistent_dispatcher();
      require(persistent.dispatcher_stats().state == cudmgkrnl::DispatcherState::Active,
              "dispatcher failed to enter Active state");
      rejects([&] { (void)persistent.allocate(4); }, "allocation accepted while dispatcher active");
      rejects([&] { persistent.upload(x, input.data(), bytes); }, "upload accepted while dispatcher active");
      rejects([&] { persistent.download(first_out, result.data(), bytes); },
              "download accepted while dispatcher active");
      const auto one = persistent.submit(add);
      auto chained = add;
      chained.input_a = first_out;
      chained.output = second_out;
      const auto two = persistent.submit(chained);
      require(persistent.dispatcher_stats().outstanding_commands <= 2,
              "dispatcher diagnostics exceeded admitted queue capacity");
      rejects([&] { (void)persistent.submit(add); }, "persistent queue capacity was not enforced");
      rejects([&] { persistent.release(x); }, "release accepted while persistent work pinned buffer");
      cudmgkrnl::Runtime foreign;
      foreign.start();
      auto foreign_buffer = foreign.allocate(bytes);
      rejects([&] { (void)foreign.status(one); }, "foreign persistent submission handle accepted");
      invalid = add;
      invalid.input_a = foreign_buffer;
      rejects([&] { (void)persistent.submit(invalid); }, "foreign buffer accepted by persistent dispatcher");
      foreign.shutdown();

      persistent.wait(one);
      require(persistent.status(one) == cudmgkrnl::SubmissionState::Completed,
              "first persistent command did not complete");
      const auto stats_after_one = persistent.dispatcher_stats();
      require(stats_after_one.kernel_launch_count == 1 && stats_after_one.commands_completed >= 1 &&
                  stats_after_one.outstanding_commands <= 1,
              "first persistent completion did not come from the single active kernel");
      persistent.wait(two);
      require(persistent.status(two) == cudmgkrnl::SubmissionState::Completed,
              "second persistent command did not complete");
      require(persistent.dispatcher_stats().outstanding_commands <= 1,
              "dispatcher diagnostics exceeded the remaining outstanding work");
      cudmgkrnl::SubmissionHandle previous_persistent{};
      for (int i = 0; i < 128; ++i) {
        const auto repeated = persistent.submit(add);
        if (previous_persistent.valid())
          rejects([&] { (void)persistent.status(previous_persistent); },
                  "stale persistent submission generation accepted");
        persistent.wait(repeated);
        require(persistent.status(repeated) == cudmgkrnl::SubmissionState::Completed,
                "persistent ring stress command did not complete");
        previous_persistent = repeated;
      }
      const auto before_drain = persistent.dispatcher_stats();
      require(before_drain.kernel_launch_count == 1 &&
                  before_drain.commands_published == before_drain.commands_completed,
              "persistent stress relaunched kernel or lost a command completion");
      persistent.drain_persistent_dispatcher();
      require(persistent.dispatcher_stats().state == cudmgkrnl::DispatcherState::Stopped,
              "dispatcher did not cooperatively stop");
      persistent.download(second_out, result.data(), bytes);
      for (std::size_t i = 0; i < count; ++i)
        require(std::abs(result[i] - (input[i] + 2.0F * rhs[i])) < 1e-6F,
                "persistent FIFO chain produced incorrect output");
      persistent.release(x);
      auto stale_work = add;
      rejects([&] { (void)persistent.submit(stale_work); },
              "persistent submission accepted a stale buffer generation");
      persistent.release(y);
      persistent.release(first_out);
      persistent.release(second_out);

      // A second activation resets only the device ring sequence, not lifetime diagnostics.
      x = persistent.allocate(bytes);
      y = persistent.allocate(bytes);
      first_out = persistent.allocate(bytes);
      persistent.upload(x, input.data(), bytes);
      persistent.upload(y, rhs.data(), bytes);
      add.input_a = x;
      add.input_b = y;
      add.output = first_out;
      persistent.activate_persistent_dispatcher();
      const auto after_reactivation = persistent.submit(add);
      persistent.wait(after_reactivation);
      persistent.drain_persistent_dispatcher();
      require(persistent.dispatcher_stats().kernel_launch_count == 2,
              "repeated activation did not launch one new dispatcher");
      for (int cycle = 0; cycle < 8; ++cycle) {
        persistent.activate_persistent_dispatcher();
        const auto repeated_activation = persistent.submit(add);
        persistent.wait(repeated_activation);
        persistent.drain_persistent_dispatcher();
      }
      require(persistent.dispatcher_stats().kernel_launch_count == 10,
              "repeated activation/drain cycles did not settle cleanly");
      persistent.shutdown();
    }
}

void test_shutdown_and_cleanup(const std::array<float, 193>& input) {
    constexpr std::size_t count = 193;
    constexpr std::size_t bytes = count * sizeof(float);
    {
      cudmgkrnl::Runtime active_shutdown({0, {bytes * 3, 64}, 2});
      active_shutdown.start();
      auto x = active_shutdown.allocate(bytes);
      auto y = active_shutdown.allocate(bytes);
      auto z = active_shutdown.allocate(bytes);
      active_shutdown.upload(x, input.data(), bytes);
      active_shutdown.upload(y, input.data(), bytes);
      active_shutdown.activate_persistent_dispatcher();
      cudmgkrnl::WorkloadDescriptor work{};
      work.operation = cudmgkrnl::WorkloadOperation::AddFloat;
      work.input_a = x;
      work.input_b = y;
      work.output = z;
      work.element_count = count;
      const auto accepted = active_shutdown.submit(work);
      active_shutdown.shutdown();
      require(active_shutdown.status(accepted) == cudmgkrnl::SubmissionState::Completed,
              "shutdown did not drain active persistent work");
    }
    {
      cudmgkrnl::Runtime destroyed_while_active({0, {bytes * 3, 64}, 2});
      destroyed_while_active.start();
      const auto x = destroyed_while_active.allocate(bytes);
      const auto y = destroyed_while_active.allocate(bytes);
      const auto z = destroyed_while_active.allocate(bytes);
      destroyed_while_active.upload(x, input.data(), bytes);
      destroyed_while_active.upload(y, input.data(), bytes);
      destroyed_while_active.activate_persistent_dispatcher();
      cudmgkrnl::WorkloadDescriptor work{};
      work.operation = cudmgkrnl::WorkloadOperation::AddFloat;
      work.input_a = x;
      work.input_b = y;
      work.output = z;
      work.element_count = count;
      (void)destroyed_while_active.submit(work);
    }

    { cudmgkrnl::Runtime live_at_destruction; live_at_destruction.start(); (void)live_at_destruction.allocate(128); }
    for (int i = 0; i < 8; ++i) {
      cudmgkrnl::Runtime repeated;
      repeated.start();
      auto handle = repeated.allocate(16);
      repeated.release(handle);
      repeated.shutdown();
    }
    {
      cudmgkrnl::Runtime default_threshold;
      default_threshold.start();
      for (int i = 0; i < 128; ++i) {
        auto handle = default_threshold.allocate(64);
        default_threshold.upload(handle, input.data(), 64);
        default_threshold.release(handle);
      }
      default_threshold.shutdown();
    }
}

}  // namespace cudmgkrnl::tests
