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
void test_submission_lifecycle(const std::array<float, 193>& input) {
    constexpr std::size_t count = 193;
    constexpr std::size_t bytes = count * sizeof(float);
    {
      cudmgkrnl::Runtime workloads({0, {bytes * 5, 64}, 2});
      workloads.start();
      std::array<float, count> rhs{}, first_out{}, second_out{};
      for (std::size_t i = 0; i < count; ++i) rhs[i] = static_cast<float>(i) * 0.25F + 2.0F;
      const auto a_buffer = workloads.allocate(bytes);
      const auto b_buffer = workloads.allocate(bytes);
      const auto first_buffer = workloads.allocate(bytes);
      const auto second_buffer = workloads.allocate(bytes);
      const auto small_buffer = workloads.allocate(sizeof(float));
      workloads.upload(a_buffer, input.data(), bytes);
      workloads.upload(b_buffer, rhs.data(), bytes);

      cudmgkrnl::WorkloadDescriptor first{};
      first.operation = cudmgkrnl::WorkloadOperation::AddFloat;
      first.input_a = a_buffer;
      first.input_b = b_buffer;
      first.output = first_buffer;
      first.element_count = count;
      auto invalid = first;
      invalid.operation = static_cast<cudmgkrnl::WorkloadOperation>(255);
      rejects([&] { (void)workloads.submit(invalid); }, "invalid operation accepted");
      invalid = first;
      invalid.input_a_access = static_cast<cudmgkrnl::AccessMode>(255);
      rejects([&] { (void)workloads.submit(invalid); }, "invalid access mode accepted");
      invalid = first;
      invalid.output_access = cudmgkrnl::AccessMode::ReadWrite;
      rejects([&] { (void)workloads.submit(invalid); }, "incompatible access accepted");
      invalid = first;
      invalid.element_count = 0;
      rejects([&] { (void)workloads.submit(invalid); }, "zero-work descriptor accepted");
      invalid = first;
      invalid.output = a_buffer;
      rejects([&] { (void)workloads.submit(invalid); }, "aliased output accepted");
      invalid = first;
      invalid.input_a = small_buffer;
      rejects([&] { (void)workloads.submit(invalid); }, "out-of-bounds workload accepted");
      invalid = first;
      invalid.input_a = {};
      rejects([&] { (void)workloads.submit(invalid); }, "missing buffer accepted");

      cudmgkrnl::WorkloadDescriptor second{};
      second.operation = cudmgkrnl::WorkloadOperation::AddFloat;
      second.input_a = first_buffer;
      second.input_b = b_buffer;
      second.output = second_buffer;
      second.element_count = count;
      const auto first_submission = workloads.submit(first);
      require(workloads.status(first_submission) == cudmgkrnl::SubmissionState::Executing &&
                  workloads.status(first_submission) == cudmgkrnl::SubmissionState::Executing,
              "submission execution status is not stable");
      const auto second_submission = workloads.submit(second);
      rejects([&] { (void)workloads.submit(first); }, "full submission queue accepted work");
      rejects([&] { workloads.release(a_buffer); }, "release accepted while work referenced buffer");
      cudmgkrnl::Runtime foreign;
      foreign.start();
      rejects([&] { (void)foreign.status(first_submission); }, "foreign submission handle accepted");
      foreign.shutdown();
      workloads.wait(second_submission);
      require(workloads.status(first_submission) == cudmgkrnl::SubmissionState::Completed &&
                  workloads.status(second_submission) == cudmgkrnl::SubmissionState::Completed,
              "FIFO batch did not reach completion");
      workloads.wait(first_submission);
      workloads.download(second_buffer, second_out.data(), bytes);
      for (std::size_t i = 0; i < count; ++i)
        require(std::abs(second_out[i] - (input[i] + 2.0F * rhs[i])) < 1e-6F,
                "FIFO chained workload produced incorrect output");

      const auto third_submission = workloads.submit(first);
      rejects([&] { (void)workloads.status(first_submission); }, "stale submission generation accepted");
      workloads.wait(third_submission);
      rejects([&] { workloads.wait(cudmgkrnl::SubmissionHandle{}); }, "invalid wait accepted");
      for (int i = 0; i < 128; ++i) {
        const auto repeated = workloads.submit(first);
        workloads.wait(repeated);
        require(workloads.status(repeated) == cudmgkrnl::SubmissionState::Completed,
                "repeated submission did not complete");
      }
      workloads.release(a_buffer);
      rejects([&] { (void)workloads.submit(first); }, "stale buffer accepted for workload");
      workloads.release(small_buffer);
      first.input_a = workloads.allocate(bytes);
      const auto queued_for_shutdown = workloads.submit(first);
      require(workloads.status(queued_for_shutdown) == cudmgkrnl::SubmissionState::Executing,
              "shutdown test submission was not executing");
      workloads.shutdown();
      require(workloads.status(queued_for_shutdown) == cudmgkrnl::SubmissionState::Completed,
              "shutdown did not drain outstanding work");
      workloads.wait(queued_for_shutdown);
    }
}

void test_ordinary_destructor(const std::array<float, 193>& input) {
    constexpr std::size_t count = 193;
    constexpr std::size_t bytes = count * sizeof(float);
    {
      cudmgkrnl::Runtime destroyed_with_queue({0, {bytes * 4, 64}, 2});
      destroyed_with_queue.start();
      auto x = destroyed_with_queue.allocate(bytes);
      auto y = destroyed_with_queue.allocate(bytes);
      auto z = destroyed_with_queue.allocate(bytes);
      destroyed_with_queue.upload(x, input.data(), bytes);
      destroyed_with_queue.upload(y, input.data(), bytes);
      cudmgkrnl::WorkloadDescriptor queued{};
      queued.operation = cudmgkrnl::WorkloadOperation::AddFloat;
      queued.input_a = x;
      queued.input_b = y;
      queued.output = z;
      queued.element_count = count;
      (void)destroyed_with_queue.submit(queued);
    }
}

}  // namespace cudmgkrnl::tests
