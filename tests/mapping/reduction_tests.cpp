#include "cudmgkrnl/mapping/reduction.hpp"
#include "cudmgkrnl/mapping/workload.hpp"
#include "runtime_test_hooks.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace cudmgkrnl::tests {
static void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}

void test_sum_float() {
  constexpr std::array<std::size_t, 33> sizes{
      1,    2,    3,    7,    15,   16,   31,    32,    33,    63,     64,
      65,   127,  128,  129,  255,  256,  257,   511,   512,   513,    777,
      1023, 1024, 1025, 4095, 4096, 4097, 65535, 65536, 65537, 262144, 1048576};
  for (const auto ctas : {1U, 2U, 4U, 8U, 16U, 32U, 46U, 64U}) {
    Runtime runtime(RuntimeConfig{0, {}, 16, ctas});
    runtime.start();
    const auto max_n = sizes.back();
    const auto in = runtime.allocate(max_n * sizeof(float));
    std::array<BufferHandle, sizes.size()> outputs{};
    for (auto &output : outputs)
      output = runtime.allocate(sizeof(float));
    std::vector<float> values(max_n, 1.0F);
    runtime.upload(in, values.data(), values.size() * sizeof(float));
    float sentinel = -99.0F;
    for (auto output : outputs)
      runtime.upload(output, &sentinel, sizeof(sentinel));
    cudmgkrnl::EpochHandle epoch;
    try {
      epoch = runtime.begin_epoch();
    } catch (const std::exception &e) {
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
      require(actual == static_cast<float>(sizes[index]),
              "SumFloat all-ones coverage/result mismatch");
    }
    std::vector<float> varied(max_n);
    long double reference = 0.0L;
    constexpr std::size_t varied_count = 65537;
    for (std::size_t i = 0; i < varied.size(); ++i) {
      varied[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.125F;
      if (i < varied_count)
        reference += static_cast<long double>(varied[i]);
    }
    runtime.upload(in, varied.data(), varied.size() * sizeof(float));
    const auto next_epoch = runtime.begin_epoch();
    const auto varied_submission =
        runtime.submit(next_epoch, mapping::SumFloatDescriptor{in, outputs[0], varied_count});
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
  const std::array<float, 8> values{1.25F, -2.0F, 3.5F, -0.25F, 0.5F, 4.0F, -1.0F, 2.0F};
  runtime.upload(in, values.data(), sizeof(values));
  mapping::SumFloatDescriptor reduction{in, out, values.size()};
  auto submission = runtime.submit(reduction);
  runtime.wait(submission);
  float actual = 0.0F;
  runtime.download(out, &actual, sizeof(actual));
  long double reference = 0.0L;
  for (float value : values)
    reference += value;
  require(std::abs(static_cast<long double>(actual) - reference) <=
              1e-6L + 2e-6L * std::abs(reference),
          "ordinary SumFloat differs from CPU reference");
  bool alias_rejected = false;
  try {
    (void)runtime.submit(mapping::SumFloatDescriptor{in, in, values.size()});
  } catch (const std::invalid_argument &) {
    alias_rejected = true;
  }
  require(alias_rejected, "SumFloat aliasing was accepted");
  bool zero_rejected = false;
  try {
    (void)runtime.submit(mapping::SumFloatDescriptor{in, out, 0});
  } catch (const std::invalid_argument &) {
    zero_rejected = true;
  }
  require(zero_rejected, "zero-element SumFloat was accepted");
  runtime.shutdown();

  Runtime ordered(RuntimeConfig{0, {}, 8, 2});
  ordered.start();
  const auto a = ordered.allocate(8 * sizeof(float));
  const auto b = ordered.allocate(8 * sizeof(float));
  const auto sum_input = ordered.allocate(8 * sizeof(float));
  const auto scalar = ordered.allocate(sizeof(float));
  const std::array<float, 8> left{1, 2, 3, 4, 5, 6, 7, 8};
  const std::array<float, 8> right{8, 7, 6, 5, 4, 3, 2, 1};
  ordered.upload(a, left.data(), sizeof(left));
  ordered.upload(b, right.data(), sizeof(right));
  const auto epoch = ordered.begin_epoch();
  WorkloadDescriptor add{};
  add.operation = WorkloadOperation::AddFloat;
  add.input_a = a;
  add.input_b = b;
  add.output = sum_input;
  add.element_count = left.size();
  const auto add_submission = ordered.submit(epoch, add);
  const auto sum_submission =
      ordered.submit(epoch, mapping::SumFloatDescriptor{sum_input, scalar, left.size()});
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
  const auto delayed_submission =
      delayed.submit(delayed_epoch, mapping::SumFloatDescriptor{delayed_input, delayed_output,
                                                                delayed_values.size()});
  require(detail::testing::wait_for_resident_worker_hold(delayed, std::chrono::seconds(5)),
          "delayed reduction worker did not reach pre-publication hold");
  require(delayed.status(delayed_submission) == SubmissionState::Executing,
          "reduction completed while one CTA had not published its partial");
  require(detail::testing::reduction_finalized_ticket(delayed) == 0,
          "reduction final output was published before every partial was available");
  bool pinned = false;
  try {
    delayed.release(delayed_input);
  } catch (const std::logic_error &) {
    pinned = true;
  }
  require(pinned, "reduction input was released while its partial was outstanding");
  pinned = false;
  try {
    delayed.release(delayed_output);
  } catch (const std::logic_error &) {
    pinned = true;
  }
  require(pinned, "reduction output was released before result publication");
  detail::testing::release_resident_worker(delayed);
  delayed.wait(delayed_submission);
  require(detail::testing::reduction_finalized_ticket(delayed) == 1,
          "reduction final-output phase was not observed before completion");
  delayed.drain_epoch(delayed_epoch);
  float delayed_result = 0.0F;
  delayed.download(delayed_output, &delayed_result, sizeof(delayed_result));
  require(delayed_result == 257.0F, "delayed reduction result mismatch");
  delayed.shutdown();
}

void test_sum_float_collective_hold() {
  using namespace detail::testing;
  for (const std::uint32_t ctas : {2U, 4U}) {
    Runtime runtime(RuntimeConfig{0, {}, 4, ctas});
    runtime.start();
    const auto input = runtime.allocate(257 * sizeof(float));
    const auto output = runtime.allocate(sizeof(float));
    std::vector<float> values(257, 1.0F);
    runtime.upload(input, values.data(), values.size() * sizeof(float));
    float sentinel = -17.0F;
    runtime.upload(output, &sentinel, sizeof(sentinel));
    const auto epoch = runtime.begin_epoch();
    const auto completed_before = runtime.epoch_status(epoch).commands_completed;
    const auto held_cta = ctas - 1;
    hold_resident_worker_after_partial(runtime, held_cta);
    struct Cleanup {
      Runtime &runtime;
      bool active = true;
      ~Cleanup() {
        if (active)
          try {
            release_resident_worker(runtime);
          } catch (...) {
          }
      }
      void release() {
        release_resident_worker(runtime);
        active = false;
      }
    } cleanup{runtime};
    const auto submission =
        runtime.submit(epoch, mapping::SumFloatDescriptor{input, output, values.size()});
    require(wait_for_resident_worker_hold(runtime, std::chrono::seconds(5)),
            "post-partial worker hold did not reach the collective boundary");
    require(runtime.status(submission) == SubmissionState::Executing &&
                runtime.epoch_status(epoch).commands_completed == completed_before,
            "CTA held after partial publication advanced command completion");
    require(reduction_finalized_ticket(runtime) == 0 && persistent_ring_live(runtime),
            "leader passed the reduction rendezvous while a CTA was held before grid.sync");
    cleanup.release();
    runtime.wait(submission);
    require(reduction_finalized_ticket(runtime) == 1 &&
                runtime.epoch_status(epoch).commands_completed == completed_before + 1,
            "finalization/completion phases did not follow collective contribution release");
    runtime.drain_epoch(epoch);
    require(runtime.epoch_status(epoch).state == EpochState::Retired &&
                !persistent_ring_live(runtime),
            "collective retirement did not reclaim reduction ring after confirmed drain");
    float actual = 0.0F;
    runtime.download(output, &actual, sizeof(actual));
    require(actual == 257.0F, "held collective reduction produced the wrong result");
    runtime.shutdown();
  }
}

void test_sum_float_scratch_reuse() {
  constexpr std::array<std::size_t, 6> counts{1048576, 1, 257, 65536, 7, 4097};
  for (const std::uint32_t ctas : {2U, 4U, 8U}) {
    Runtime runtime(RuntimeConfig{0, {}, 16, ctas});
    runtime.start();
    const auto input = runtime.allocate(counts.front() * sizeof(float));
    std::array<BufferHandle, counts.size()> outputs{};
    for (auto &output : outputs)
      output = runtime.allocate(sizeof(float));
    std::vector<float> values(counts.front(), 1.0F);
    runtime.upload(input, values.data(), values.size() * sizeof(float));
    const auto epoch = runtime.begin_epoch();
    for (std::size_t i = 0; i < counts.size(); ++i) {
      const auto handle =
          runtime.submit(epoch, mapping::SumFloatDescriptor{input, outputs[i], counts[i]});
      runtime.wait(handle);
    }
    runtime.drain_epoch(epoch);
    for (std::size_t i = 0; i < counts.size(); ++i) {
      float actual = -1.0F;
      runtime.download(outputs[i], &actual, sizeof(actual));
      require(actual == static_cast<float>(counts[i]),
              "large-to-small SumFloat sequence exposed stale CTA scratch partials");
    }
    require(runtime.epoch_status(epoch).commands_completed == counts.size(),
            "scratch reuse epoch did not complete each reduction exactly once");
    runtime.shutdown();
  }
}

void test_sum_float_fault_recovery() {
  using namespace detail::testing;
  struct HoldCleanup {
    Runtime &runtime;
    bool armed = true;
    ~HoldCleanup() {
      if (armed)
        try {
          release_resident_worker(runtime);
        } catch (...) {
        }
    }
    void release() {
      release_resident_worker(runtime);
      armed = false;
    }
  };
  auto check_result = [](Runtime &runtime, BufferHandle output) {
    float actual = 0.0F;
    runtime.download(output, &actual, sizeof(actual));
    require(actual == 257.0F, "recovered SumFloat output is incorrect");
  };

  Runtime runtime(RuntimeConfig{0, {}, 4, 2});
  runtime.start();
  const auto input = runtime.allocate(257 * sizeof(float));
  const auto output = runtime.allocate(sizeof(float));
  std::vector<float> values(257, 1.0F);
  runtime.upload(input, values.data(), values.size() * sizeof(float));

  // WaitTimeout leaves the active epoch and command unresolved, but recoverable.
  auto epoch = runtime.begin_epoch();
  hold_resident_worker(runtime, 1);
  HoldCleanup wait_hold{runtime};
  auto pending = runtime.submit(epoch, mapping::SumFloatDescriptor{input, output, values.size()});
  require(wait_for_resident_worker_hold(runtime, std::chrono::seconds(5)),
          "wait-timeout worker hold not reached");
  arm(Fault::WaitTimeout);
  bool failed = false;
  try {
    runtime.wait(pending);
  } catch (const std::runtime_error &) {
    failed = true;
  }
  require(failed && runtime.status(pending) == SubmissionState::Executing,
          "SumFloat wait timeout falsely completed its ticket");
  require(runtime.epoch_status(epoch).state == EpochState::Active && persistent_ring_live(runtime),
          "SumFloat wait timeout damaged active epoch or released scratch ring");
  bool rejected = false;
  try {
    runtime.release(input);
  } catch (const std::logic_error &) {
    rejected = true;
  }
  require(rejected, "SumFloat input became releasable during wait timeout");
  rejected = false;
  try {
    runtime.release(output);
  } catch (const std::logic_error &) {
    rejected = true;
  }
  require(rejected, "SumFloat output became releasable during wait timeout");
  wait_hold.release();
  runtime.wait(pending);
  runtime.drain_epoch(epoch);
  require(!persistent_ring_live(runtime) && runtime.status(pending) == SubmissionState::Completed,
          "confirmed wait-timeout recovery did not retire and settle SumFloat");
  check_result(runtime, output);

  // DrainTimeout followed by RecoverySync failure must retain the ring and both buffers.
  epoch = runtime.begin_epoch();
  hold_resident_worker(runtime, 1);
  HoldCleanup drain_hold{runtime};
  pending = runtime.submit(epoch, mapping::SumFloatDescriptor{input, output, values.size()});
  require(wait_for_resident_worker_hold(runtime, std::chrono::seconds(5)),
          "drain-timeout worker hold not reached");
  arm(Fault::DrainTimeout);
  failed = false;
  try {
    runtime.drain_epoch(epoch);
  } catch (const std::runtime_error &) {
    failed = true;
  }
  require(failed && runtime.epoch_status(epoch).state == EpochState::Failed &&
              runtime.status(pending) == SubmissionState::Executing &&
              persistent_ring_live(runtime),
          "SumFloat drain timeout did not fence unresolved device ownership");
  for (const auto buffer : {input, output}) {
    rejected = false;
    try {
      runtime.release(buffer);
    } catch (const std::logic_error &) {
      rejected = true;
    }
    require(rejected, "SumFloat drain timeout released a pinned buffer");
  }
  arm(Fault::RecoverySync);
  failed = false;
  try {
    runtime.drain_epoch(epoch);
  } catch (const std::runtime_error &) {
    failed = true;
  }
  require(failed && persistent_ring_live(runtime) &&
              runtime.status(pending) == SubmissionState::Executing,
          "failed SumFloat recovery synchronization released unresolved scratch or work");
  rejected = false;
  try {
    (void)runtime.submit(epoch, mapping::SumFloatDescriptor{input, output, values.size()});
  } catch (const std::logic_error &) {
    rejected = true;
  }
  require(rejected, "failed SumFloat epoch admitted more work");
  rejected = false;
  try {
    (void)runtime.begin_epoch();
  } catch (const std::logic_error &) {
    rejected = true;
  }
  require(rejected, "new epoch began while SumFloat recovery was unconfirmed");
  drain_hold.release();
  runtime.drain_epoch(epoch);
  require(runtime.epoch_status(epoch).state == EpochState::Retired &&
              runtime.status(pending) == SubmissionState::Completed &&
              !persistent_ring_live(runtime),
          "SumFloat recovery after drain timeout did not confirm retirement");
  check_result(runtime, output);

  // WaitQuery fences the epoch; a second injected sync failure must retain everything.
  epoch = runtime.begin_epoch();
  hold_resident_worker(runtime, 0);
  HoldCleanup query_hold{runtime};
  pending = runtime.submit(epoch, mapping::SumFloatDescriptor{input, output, values.size()});
  require(wait_for_resident_worker_hold(runtime, std::chrono::seconds(5)),
          "query-failure worker hold not reached");
  arm(Fault::WaitQuery);
  failed = false;
  try {
    runtime.wait(pending);
  } catch (const std::runtime_error &) {
    failed = true;
  }
  require(failed && runtime.epoch_status(epoch).state == EpochState::Failed &&
              runtime.status(pending) == SubmissionState::Executing,
          "SumFloat query failure falsely completed the submission");
  arm(Fault::RecoverySync);
  failed = false;
  try {
    runtime.drain_epoch(epoch);
  } catch (const std::runtime_error &) {
    failed = true;
  }
  require(failed && persistent_ring_live(runtime),
          "query recovery sync failure released SumFloat ring storage");
  rejected = false;
  try {
    (void)runtime.submit(epoch, mapping::SumFloatDescriptor{input, output, values.size()});
  } catch (const std::logic_error &) {
    rejected = true;
  }
  require(rejected, "query-failed SumFloat epoch admitted more work");
  query_hold.release();
  runtime.drain_epoch(epoch);
  require(runtime.status(pending) == SubmissionState::Completed && !persistent_ring_live(runtime),
          "SumFloat query recovery did not confirm the original command");
  check_result(runtime, output);
  runtime.release(input);
  runtime.release(output);
  runtime.shutdown();
}

void test_sum_float_shutdown_with_pending_work() {
  Runtime runtime(RuntimeConfig{0, {}, 4, 2});
  runtime.start();
  const auto input = runtime.allocate(257 * sizeof(float));
  const auto output = runtime.allocate(sizeof(float));
  std::vector<float> values(257, 1.0F);
  runtime.upload(input, values.data(), values.size() * sizeof(float));
  const auto epoch = runtime.begin_epoch();
  const auto submission =
      runtime.submit(epoch, mapping::SumFloatDescriptor{input, output, values.size()});
  require(runtime.status(submission) == SubmissionState::Executing,
          "pending-shutdown SumFloat did not enter the resident queue");
  runtime.shutdown();
  require(runtime.status(submission) == SubmissionState::Completed,
          "shutdown did not confirm pending SumFloat completion");
  require(runtime.epoch_status(epoch).state == EpochState::Retired,
          "shutdown did not retire pending SumFloat epoch");
}

void test_sum_float_numerical_datasets() {
  constexpr std::size_t count = 65537;
  constexpr std::uint64_t seed = 0x5a17c0ffeeULL;
  const std::array<const char *, 8> names{"zeros",         "ones",
                                          "negative-ones", "binary-fraction",
                                          "cancellation",  "small-magnitude",
                                          "large-finite",  "seeded-random-alternating"};
  for (const std::uint32_t ctas : {2U, 8U}) {
    Runtime runtime(RuntimeConfig{0, {}, 4, ctas});
    runtime.start();
    const auto input = runtime.allocate(count * sizeof(float));
    const auto output = runtime.allocate(sizeof(float));
    std::vector<float> values(count);
    for (std::size_t category = 0; category < names.size(); ++category) {
      std::uint64_t state = seed;
      long double reference = 0.0L;
      long double sum_abs = 0.0L;
      for (std::size_t i = 0; i < count; ++i) {
        switch (category) {
        case 0:
          values[i] = 0.0F;
          break;
        case 1:
          values[i] = 1.0F;
          break;
        case 2:
          values[i] = -1.0F;
          break;
        case 3:
          values[i] = static_cast<float>(static_cast<int>(i % 8) - 4) * 0.125F;
          break;
        case 4:
          values[i] =
              i == count - 1
                  ? 0.0F
                  : (i % 4 == 0 ? 1.0e8F : (i % 4 == 1 ? 1.0F : (i % 4 == 2 ? -1.0e8F : -1.0F)));
          break;
        case 5:
          values[i] = std::ldexp(1.0F, -120) * static_cast<float>(i % 7 + 1);
          break;
        case 6:
          values[i] = (i & 1U) ? -1.0e30F : 1.0e30F;
          break;
        default:
          state ^= state >> 12;
          state ^= state << 25;
          state ^= state >> 27;
          values[i] =
              static_cast<float>(static_cast<int>((state * 0x2545F4914F6CDD1DULL) % 2001) - 1000) *
              0.001F;
          if (i & 1U)
            values[i] = -values[i];
          break;
        }
        reference += static_cast<long double>(values[i]);
        sum_abs += std::abs(static_cast<long double>(values[i]));
      }
      runtime.upload(input, values.data(), values.size() * sizeof(float));
      auto verify = [&](float actual, const char *mode) {
        const long double expected = static_cast<long double>(static_cast<float>(reference));
        const long double error = std::abs(static_cast<long double>(actual) - expected);
        const long double tolerance = 2e-7L * std::abs(expected) + 4e-16L * sum_abs + 1e-38L;
        const long double relative =
            error / std::max({std::abs(expected), sum_abs * 1e-30L, 1e-38L});
        std::fprintf(stderr,
                     "NUMERIC dataset=%s mode=%s count=%zu ctas=%u seed=%llu cpu_ref=%.9g gpu=%.9g "
                     "abs_error=%.4Le relative_error=%.4Le tolerance=%.4Le\n",
                     names[category], mode, count, ctas, static_cast<unsigned long long>(seed),
                     static_cast<double>(expected), static_cast<double>(actual), error, relative,
                     tolerance);
        if (error > tolerance) {
          throw std::runtime_error(
              std::string("SumFloat numerical mismatch mode=") + mode +
              " dataset=" + names[category] + " count=" + std::to_string(count) +
              " ctas=" + std::to_string(ctas) + " seed=" + std::to_string(seed) + " reference=" +
              std::to_string(static_cast<double>(expected)) + " actual=" + std::to_string(actual) +
              " abs_error=" + std::to_string(static_cast<double>(error)) +
              " relative_error=" + std::to_string(static_cast<double>(relative)) +
              " tolerance=" + std::to_string(static_cast<double>(tolerance)));
        }
      };
      auto ordinary = runtime.submit(mapping::SumFloatDescriptor{input, output, count});
      runtime.wait(ordinary);
      float actual = 0.0F;
      runtime.download(output, &actual, sizeof(actual));
      verify(actual, "ordinary");
      const auto epoch = runtime.begin_epoch();
      const auto resident =
          runtime.submit(epoch, mapping::SumFloatDescriptor{input, output, count});
      runtime.wait(resident);
      runtime.drain_epoch(epoch);
      runtime.download(output, &actual, sizeof(actual));
      verify(actual, "resident");
    }
    runtime.shutdown();
  }
}

void test_sum_float_mixed_operations() {
  using namespace cudmgkrnl;
  Runtime runtime(RuntimeConfig{0, {}, 16, 4});
  runtime.start();
  constexpr std::size_t n = 8;
  const auto a = runtime.allocate(n * sizeof(float));
  const auto b = runtime.allocate(n * sizeof(float));
  const auto work = runtime.allocate(n * sizeof(float));
  const auto affine = runtime.allocate(n * sizeof(float));
  std::array<BufferHandle, 7> scalar{};
  for (auto &value : scalar)
    value = runtime.allocate(sizeof(float));
  const std::array<float, n> host_a{1, 2, 3, 4, 5, 6, 7, 8};
  const std::array<float, n> host_b{8, 7, 6, 5, 4, 3, 2, 1};
  std::array<float, n> initial_y = host_b;
  const float scalar_initial = 4.0F;
  runtime.upload(a, host_a.data(), sizeof(host_a));
  runtime.upload(b, host_b.data(), sizeof(host_b));
  runtime.upload(scalar[3], &scalar_initial, sizeof(scalar_initial));

  std::vector<SubmissionHandle> commands;
  WorkloadDescriptor add{};
  add.operation = WorkloadOperation::AddFloat;
  add.input_a = a;
  add.input_b = b;
  add.output = work;
  add.element_count = n;
  const auto ordinary_add = runtime.submit(add);
  runtime.wait(ordinary_add);
  const auto ordinary_sum = runtime.submit(mapping::SumFloatDescriptor{work, scalar[0], n});
  runtime.wait(ordinary_sum);
  float ordinary_mixed_result = 0.0F;
  runtime.download(scalar[0], &ordinary_mixed_result, sizeof(ordinary_mixed_result));
  long double ordinary_reference = 0.0L;
  for (std::size_t i = 0; i < n; ++i)
    ordinary_reference += host_a[i] + host_b[i];
  require(ordinary_mixed_result == static_cast<float>(ordinary_reference),
          "ordinary AddFloat→SumFloat ordering failed");
  const auto epoch = runtime.begin_epoch();
  commands.push_back(runtime.submit(epoch, add));
  commands.push_back(runtime.submit(epoch, mapping::SumFloatDescriptor{work, scalar[0], n}));
  mapping::MappedWorkloadDescriptor transform{};
  transform.operation = mapping::Operation::ClampedAffine;
  transform.input = scalar[0];
  transform.output = scalar[1];
  transform.geometry = {1, 32};
  transform.scale = 0.25F;
  transform.bias = -1.0F;
  transform.lower = -100.0F;
  transform.upper = 100.0F;
  commands.push_back(runtime.submit(epoch, transform));

  mapping::MappedWorkloadDescriptor saxpy{};
  saxpy.operation = mapping::Operation::Saxpy;
  saxpy.input = a;
  saxpy.output = b;
  saxpy.geometry = {n, 37};
  saxpy.alpha = 0.5F;
  commands.push_back(runtime.submit(epoch, saxpy));
  commands.push_back(runtime.submit(epoch, mapping::SumFloatDescriptor{b, scalar[2], n}));
  mapping::MappedWorkloadDescriptor scalar_saxpy{};
  scalar_saxpy.operation = mapping::Operation::Saxpy;
  scalar_saxpy.input = scalar[2];
  scalar_saxpy.output = scalar[3];
  scalar_saxpy.geometry = {1, 7};
  scalar_saxpy.alpha = 0.25F;
  commands.push_back(runtime.submit(epoch, scalar_saxpy));

  transform.input = a;
  transform.output = affine;
  transform.geometry = {n, 13};
  transform.scale = -1.5F;
  transform.bias = 3.0F;
  transform.lower = -4.0F;
  transform.upper = 4.0F;
  commands.push_back(runtime.submit(epoch, transform));
  commands.push_back(runtime.submit(epoch, mapping::SumFloatDescriptor{affine, scalar[4], n}));
  commands.push_back(runtime.submit(epoch, mapping::SumFloatDescriptor{scalar[0], scalar[5], 1}));
  WorkloadDescriptor scalar_add{};
  scalar_add.operation = WorkloadOperation::AddFloat;
  scalar_add.input_a = scalar[0];
  scalar_add.input_b = scalar[2];
  scalar_add.output = scalar[6];
  scalar_add.element_count = 1;
  commands.push_back(runtime.submit(epoch, scalar_add));
  for (const auto command : commands)
    runtime.wait(command);
  runtime.drain_epoch(epoch);

  auto read_scalar = [&](BufferHandle handle) {
    float result = 0.0F;
    runtime.download(handle, &result, sizeof(result));
    return result;
  };
  long double add_reference = 0.0L;
  for (std::size_t i = 0; i < n; ++i)
    add_reference += host_a[i] + host_b[i];
  require(read_scalar(scalar[0]) == static_cast<float>(add_reference),
          "AddFloat→SumFloat mixed order failed");
  require(read_scalar(scalar[1]) == static_cast<float>(add_reference) * 0.25F - 1.0F,
          "AddFloat→SumFloat→ClampedAffine order failed");
  long double saxpy_reference = 0.0L;
  for (std::size_t i = 0; i < n; ++i) {
    initial_y[i] = 0.5F * host_a[i] + initial_y[i];
    saxpy_reference += initial_y[i];
  }
  require(read_scalar(scalar[2]) == static_cast<float>(saxpy_reference),
          "SAXPY→SumFloat order failed");
  require(read_scalar(scalar[3]) == 0.25F * static_cast<float>(saxpy_reference) + scalar_initial,
          "SAXPY→SumFloat→SAXPY order failed");
  long double affine_reference = 0.0L;
  for (const float x : host_a)
    affine_reference += std::clamp(x * -1.5F + 3.0F, -4.0F, 4.0F);
  require(read_scalar(scalar[4]) == static_cast<float>(affine_reference),
          "ClampedAffine→SumFloat order failed");
  require(read_scalar(scalar[5]) == read_scalar(scalar[0]),
          "SumFloat→SumFloat scratch/order failed");
  require(read_scalar(scalar[6]) == read_scalar(scalar[0]) + read_scalar(scalar[2]),
          "SumFloat→AddFloat scalar extent/order failed");
  std::array<float, n> actual_vector{};
  runtime.download(work, actual_vector.data(), sizeof(actual_vector));
  for (std::size_t i = 0; i < n; ++i)
    require(actual_vector[i] == host_a[i] + host_b[i],
            "AddFloat mixed sequence output array mismatch");
  runtime.download(b, actual_vector.data(), sizeof(actual_vector));
  for (std::size_t i = 0; i < n; ++i)
    require(std::abs(actual_vector[i] - initial_y[i]) < 1e-6F,
            "SAXPY mixed sequence output array mismatch");
  runtime.download(affine, actual_vector.data(), sizeof(actual_vector));
  for (std::size_t i = 0; i < n; ++i)
    require(actual_vector[i] == std::clamp(host_a[i] * -1.5F + 3.0F, -4.0F, 4.0F),
            "ClampedAffine mixed sequence output array mismatch");
  runtime.shutdown();
}
} // namespace cudmgkrnl::tests
