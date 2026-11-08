#include "cudmgkrnl/mapping/reduction.hpp"
#include "cudmgkrnl/mapping/workload.hpp"
#include "runtime_test_hooks.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace cudmgkrnl::tests {
static void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

void test_sum_float() {
  constexpr std::array<std::size_t, 33> sizes{1,2,3,7,15,16,31,32,33,63,64,65,127,128,129,255,
      256,257,511,512,513,777,1023,1024,1025,4095,4096,4097,65535,65536,65537,262144,1048576};
  for (const auto ctas : {1U, 2U, 4U, 8U, 16U, 32U, 46U, 64U}) {
    Runtime runtime(RuntimeConfig{0, {}, 16, ctas});
    runtime.start();
    const auto max_n = sizes.back();
    const auto in = runtime.allocate(max_n * sizeof(float));
    std::array<BufferHandle, sizes.size()> outputs{};
    for (auto& output : outputs) output = runtime.allocate(sizeof(float));
    std::vector<float> values(max_n, 1.0F);
    runtime.upload(in, values.data(), values.size() * sizeof(float));
    float sentinel = -99.0F;
    for (auto output : outputs) runtime.upload(output, &sentinel, sizeof(sentinel));
    cudmgkrnl::EpochHandle epoch;
    try { epoch = runtime.begin_epoch(); }
    catch (const std::exception& e) {
      std::fprintf(stderr, "SumFloat %u CTA startup was rejected: %s\n", ctas, e.what());
      throw;
    }
    for (std::size_t index = 0; index < sizes.size(); ++index) {
      const auto n = sizes[index];
      mapping::SumFloatDescriptor reduction{in, outputs[index], n};
      auto submission = runtime.submit(epoch, reduction);
      runtime.wait(submission);
    }
    runtime.drain_epoch(epoch);
    for (std::size_t index = 0; index < sizes.size(); ++index) {
      float actual = 0.0F;
      runtime.download(outputs[index], &actual, sizeof(actual));
      require(actual == static_cast<float>(sizes[index]), "SumFloat all-ones coverage/result mismatch");
    }
    std::vector<float> varied(max_n);
    long double reference = 0.0L;
    constexpr std::size_t varied_count = 65537;
    for (std::size_t i = 0; i < varied.size(); ++i) {
      varied[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.125F;
      if (i < varied_count) reference += static_cast<long double>(varied[i]);
    }
    runtime.upload(in, varied.data(), varied.size() * sizeof(float));
    const auto next_epoch = runtime.begin_epoch();
    const auto varied_submission = runtime.submit(next_epoch,
        mapping::SumFloatDescriptor{in, outputs[0], varied_count});
    runtime.wait(varied_submission);
    runtime.drain_epoch(next_epoch);
    float varied_actual = 0.0F;
    runtime.download(outputs[0], &varied_actual, sizeof(varied_actual));
    require(std::abs(static_cast<long double>(varied_actual) - reference) <=
                1e-6L + 2e-6L * std::abs(reference),
            "resident SumFloat varied input differs from long-double CPU reference");
    runtime.shutdown();
  }

  Runtime runtime;
  runtime.start();
  const auto in = runtime.allocate(8 * sizeof(float));
  const auto out = runtime.allocate(sizeof(float));
  const std::array<float, 8> values{1.25F,-2.0F,3.5F,-0.25F,0.5F,4.0F,-1.0F,2.0F};
  runtime.upload(in, values.data(), sizeof(values));
  mapping::SumFloatDescriptor reduction{in, out, values.size()};
  auto submission = runtime.submit(reduction);
  runtime.wait(submission);
  float actual = 0.0F;
  runtime.download(out, &actual, sizeof(actual));
  long double reference = 0.0L;
  for (float value : values) reference += value;
  require(std::abs(static_cast<long double>(actual) - reference) <= 1e-6L + 2e-6L * std::abs(reference),
          "ordinary SumFloat differs from CPU reference");
  bool alias_rejected = false;
  try { (void)runtime.submit(mapping::SumFloatDescriptor{in, in, values.size()}); }
  catch (const std::invalid_argument&) { alias_rejected = true; }
  require(alias_rejected, "SumFloat aliasing was accepted");
  bool zero_rejected = false;
  try { (void)runtime.submit(mapping::SumFloatDescriptor{in, out, 0}); }
  catch (const std::invalid_argument&) { zero_rejected = true; }
  require(zero_rejected, "zero-element SumFloat was accepted");
  runtime.shutdown();

  Runtime ordered(RuntimeConfig{0, {}, 8, 2});
  ordered.start();
  const auto a = ordered.allocate(8 * sizeof(float));
  const auto b = ordered.allocate(8 * sizeof(float));
  const auto sum_input = ordered.allocate(8 * sizeof(float));
  const auto scalar = ordered.allocate(sizeof(float));
  const std::array<float, 8> left{1,2,3,4,5,6,7,8};
  const std::array<float, 8> right{8,7,6,5,4,3,2,1};
  ordered.upload(a, left.data(), sizeof(left));
  ordered.upload(b, right.data(), sizeof(right));
  const auto epoch = ordered.begin_epoch();
  WorkloadDescriptor add{};
  add.operation = WorkloadOperation::AddFloat;
  add.input_a = a; add.input_b = b; add.output = sum_input; add.element_count = left.size();
  const auto add_submission = ordered.submit(epoch, add);
  const auto sum_submission = ordered.submit(epoch, mapping::SumFloatDescriptor{sum_input, scalar, left.size()});
  ordered.wait(add_submission);
  ordered.wait(sum_submission);
  ordered.drain_epoch(epoch);
  float ordered_result = 0.0F;
  ordered.download(scalar, &ordered_result, sizeof(ordered_result));
  require(ordered_result == 72.0F, "AddFloat followed by SumFloat did not preserve command order");
  ordered.shutdown();

  Runtime delayed(RuntimeConfig{0, {}, 4, 2});
  delayed.start();
  const auto delayed_input = delayed.allocate(257 * sizeof(float));
  const auto delayed_output = delayed.allocate(sizeof(float));
  std::vector<float> delayed_values(257, 1.0F);
  delayed.upload(delayed_input, delayed_values.data(), delayed_values.size() * sizeof(float));
  const auto delayed_epoch = delayed.begin_epoch();
  detail::testing::hold_resident_worker(delayed, 1);
  const auto delayed_submission = delayed.submit(delayed_epoch,
      mapping::SumFloatDescriptor{delayed_input, delayed_output, delayed_values.size()});
  require(detail::testing::wait_for_resident_worker_hold(delayed, std::chrono::seconds(5)),
          "delayed reduction worker did not reach pre-publication hold");
  require(delayed.status(delayed_submission) == SubmissionState::Executing,
          "reduction completed while one CTA had not published its partial");
  bool pinned = false;
  try { delayed.release(delayed_input); }
  catch (const std::logic_error&) { pinned = true; }
  require(pinned, "reduction input was released while its partial was outstanding");
  pinned = false;
  try { delayed.release(delayed_output); }
  catch (const std::logic_error&) { pinned = true; }
  require(pinned, "reduction output was released before result publication");
  detail::testing::release_resident_worker(delayed);
  delayed.wait(delayed_submission);
  delayed.drain_epoch(delayed_epoch);
  float delayed_result = 0.0F;
  delayed.download(delayed_output, &delayed_result, sizeof(delayed_result));
  require(delayed_result == 257.0F, "delayed reduction result mismatch");
  delayed.shutdown();
}
}  // namespace cudmgkrnl::tests
