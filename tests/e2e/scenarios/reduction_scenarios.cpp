#include "../support/scenario_support.hpp"
#include "cudmgkrnl/mapping/reduction.hpp"
#include "cudmgkrnl/mapping/workload.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace e2e::scenarios {
using namespace cudmgkrnl;
using namespace e2e::support;

namespace {
constexpr std::size_t kCount = 257;
constexpr std::uint32_t kResidentCtas = 4;

void compare_vector(Runtime &runtime, BufferHandle buffer, const std::vector<float> &expected,
                    std::size_t count, std::size_t command, std::uint64_t seed, const char *phase) {
  std::vector<float> actual(count);
  runtime.download(buffer, actual.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i) {
    const double tolerance = 1e-6 + 2e-6 * std::abs(static_cast<double>(expected[i]));
    if (std::abs(static_cast<double>(actual[i]) - expected[i]) > tolerance) {
      throw std::runtime_error(
          "seed=" + std::to_string(seed) + " ctas=" + std::to_string(kResidentCtas) + " command=" +
          std::to_string(command) + " phase=" + phase + " vector-index=" + std::to_string(i) +
          " expected=" + std::to_string(expected[i]) + " actual=" + std::to_string(actual[i]));
    }
  }
}

void compare_sum(Runtime &runtime, BufferHandle buffer, long double expected, long double l1,
                 std::size_t command, std::uint64_t seed) {
  float actual = 0.0F;
  runtime.download(buffer, &actual, sizeof(actual));
  const long double rounded = static_cast<long double>(static_cast<float>(expected));
  const long double tolerance = 1e-6L + 2e-6L * std::abs(rounded) + 2e-7L * l1;
  if (std::abs(static_cast<long double>(actual) - rounded) > tolerance) {
    throw std::runtime_error(
        "seed=" + std::to_string(seed) + " ctas=" + std::to_string(kResidentCtas) +
        " command=" + std::to_string(command) + " phase=reduce-check expected=" +
        std::to_string(static_cast<double>(rounded)) + " actual=" + std::to_string(actual) +
        " tolerance=" + std::to_string(static_cast<double>(tolerance)));
  }
}

ScenarioResult reduction_model(const Config &config, bool soak) {
  const std::size_t command_limit = soak ? 10000 : config.iterations;
  require(command_limit >= 1 && command_limit <= 10000,
          "reduction E2E command count must be in [1, 10000]");
  Runtime runtime(RuntimeConfig{0, ArenaConfig{16U * 1024U * 1024U, 0}, 16, kResidentCtas});
  runtime.start();
  const auto a = runtime.allocate(kCount * sizeof(float));
  const auto b = runtime.allocate(kCount * sizeof(float));
  const auto work = runtime.allocate(kCount * sizeof(float));
  const auto y = runtime.allocate(kCount * sizeof(float));
  const auto affine = runtime.allocate(kCount * sizeof(float));
  const auto scalar = runtime.allocate(sizeof(float));
  const auto scalar_again = runtime.allocate(sizeof(float));
  const auto scalar_add = runtime.allocate(sizeof(float));

  std::vector<float> host_a(kCount), host_b(kCount), host_work(kCount, 0.0F), host_y(kCount, 0.0F),
      host_affine(kCount, 0.0F);
  std::uint64_t state = config.seed ? config.seed : 1;
  for (std::size_t i = 0; i < kCount; ++i) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    host_a[i] = static_cast<float>(static_cast<int>((state * 0x2545F4914F6CDD1DULL) % 257) - 128) *
                0.03125F;
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    host_b[i] =
        static_cast<float>(static_cast<int>((state * 0x2545F4914F6CDD1DULL) % 129) - 64) * 0.0625F;
  }
  runtime.upload(a, host_a.data(), kCount * sizeof(float));
  runtime.upload(b, host_b.data(), kCount * sizeof(float));
  runtime.upload(work, host_work.data(), kCount * sizeof(float));
  runtime.upload(y, host_y.data(), kCount * sizeof(float));
  runtime.upload(affine, host_affine.data(), kCount * sizeof(float));
  const float zero = 0.0F;
  runtime.upload(scalar, &zero, sizeof(zero));
  runtime.upload(scalar_again, &zero, sizeof(zero));
  runtime.upload(scalar_add, &zero, sizeof(zero));

  Rng random(config.seed);
  std::size_t commands_submitted = 0;
  std::size_t reductions = 0;
  std::size_t completed = 0;
  std::size_t epochs = 0;
  std::size_t empty_epochs = 0;
  std::size_t populated_epochs = 0;
  std::size_t reduction_epochs = 0;
  long double expected_scalar = 0.0L;
  long double expected_scalar_again = 0.0L;
  long double expected_scalar_add = 0.0L;
  long double expected_scalar_l1 = 0.0L;
  long double expected_scalar_again_l1 = 0.0L;
  long double expected_scalar_add_l1 = 0.0L;
  const std::size_t commands_per_epoch = 100;
  std::size_t index = 0;
  std::string last_phase = "setup";

  while (index < command_limit) {
    if (soak) {
      const auto empty_epoch = runtime.begin_epoch();
      ++epochs;
      runtime.drain_epoch(empty_epoch);
      ++empty_epochs;
    }
    const auto epoch = runtime.begin_epoch();
    ++epochs;
    ++populated_epochs;
    const auto reductions_before_epoch = reductions;
    const auto stop = std::min(command_limit, index + commands_per_epoch);
    for (; index < stop; ++index) {
      const auto random_op = static_cast<unsigned>(random.next() % 8);
      const auto op = index % 8 == 0 ? 0U : (index % 8 == 1 ? 3U : random_op);
      const auto phase = "submit-op-" + std::to_string(op);
      last_phase = phase;
      try {
        SubmissionHandle submission;
        if (op == 0) {
          WorkloadDescriptor add{};
          add.operation = WorkloadOperation::AddFloat;
          add.input_a = a;
          add.input_b = b;
          add.output = work;
          add.element_count = kCount;
          submission = runtime.submit(epoch, add);
          for (std::size_t i = 0; i < kCount; ++i)
            host_work[i] = host_a[i] + host_b[i];
        } else if (op == 1 || op == 2) {
          mapping::MappedWorkloadDescriptor mapped{};
          mapped.input = a;
          mapped.geometry = {kCount, 37};
          if (op == 1) {
            mapped.operation = mapping::Operation::Saxpy;
            mapped.output = y;
            mapped.alpha = (random.next() & 1U) ? 0.5F : -0.25F;
            submission = runtime.submit(epoch, mapped);
            for (std::size_t i = 0; i < kCount; ++i)
              host_y[i] = mapped.alpha * host_a[i] + host_y[i];
          } else {
            mapped.operation = mapping::Operation::ClampedAffine;
            mapped.output = affine;
            mapped.scale = (random.next() & 1U) ? 0.75F : -0.5F;
            mapped.bias = (random.next() & 1U) ? 0.25F : -0.125F;
            mapped.lower = -3.0F;
            mapped.upper = 3.0F;
            submission = runtime.submit(epoch, mapped);
            for (std::size_t i = 0; i < kCount; ++i) {
              const float value = host_a[i] * mapped.scale + mapped.bias;
              host_affine[i] = std::clamp(value, mapped.lower, mapped.upper);
            }
          }
        } else if (op <= 5) {
          const auto source = op == 3 ? work : (op == 4 ? y : affine);
          const auto &host_source = op == 3 ? host_work : (op == 4 ? host_y : host_affine);
          submission = runtime.submit(epoch, mapping::SumFloatDescriptor{source, scalar, kCount});
          long double sum = 0.0L;
          long double l1 = 0.0L;
          for (const auto value : host_source) {
            sum += value;
            l1 += std::abs(static_cast<long double>(value));
          }
          expected_scalar = static_cast<long double>(static_cast<float>(sum));
          expected_scalar_l1 = l1;
          ++reductions;
        } else if (op == 6) {
          submission = runtime.submit(epoch, mapping::SumFloatDescriptor{scalar, scalar_again, 1});
          expected_scalar_again = expected_scalar;
          expected_scalar_again_l1 = std::abs(expected_scalar);
          ++reductions;
        } else {
          WorkloadDescriptor add{};
          add.operation = WorkloadOperation::AddFloat;
          add.input_a = scalar;
          add.input_b = scalar_again;
          add.output = scalar_add;
          add.element_count = 1;
          submission = runtime.submit(epoch, add);
          expected_scalar_add = expected_scalar + expected_scalar_again;
          expected_scalar_add_l1 = std::abs(expected_scalar) + std::abs(expected_scalar_again);
        }
        ++commands_submitted;
        runtime.wait(submission);
        ++completed;
        last_phase = "wait-complete";
      } catch (const std::exception &error) {
        throw std::runtime_error(
            "seed=" + std::to_string(config.seed) + " command=" + std::to_string(index) +
            " ctas=" + std::to_string(kResidentCtas) + " operation=" + std::to_string(op) +
            " last_phase=" + last_phase + " cause=" + error.what());
      }
    }
    runtime.drain_epoch(epoch);
    last_phase = "epoch-retired";
    compare_vector(runtime, work, host_work, kCount, index, config.seed, "work-readback");
    compare_vector(runtime, y, host_y, kCount, index, config.seed, "saxpy-readback");
    compare_vector(runtime, affine, host_affine, kCount, index, config.seed, "affine-readback");
    if (reductions != 0)
      compare_sum(runtime, scalar, expected_scalar, expected_scalar_l1, index, config.seed);
    if (reductions != 0)
      compare_sum(runtime, scalar_again, expected_scalar_again, expected_scalar_again_l1, index,
                  config.seed);
    if (completed != 0)
      compare_sum(runtime, scalar_add, expected_scalar_add, expected_scalar_add_l1, index,
                  config.seed);
    if (reductions != reductions_before_epoch)
      ++reduction_epochs;
  }
  for (const auto handle : {a, b, work, y, affine, scalar, scalar_again, scalar_add})
    runtime.release(handle);
  runtime.synchronize();
  runtime.shutdown();

  ScenarioResult result;
  result.measurements.push_back(Measurement{"reduction_e2e_commands",
                                            "commands",
                                            "accepted and waited Runtime commands",
                                            {static_cast<double>(commands_submitted)},
                                            0,
                                            commands_submitted,
                                            0});
  result.measurements.push_back(Measurement{"reduction_e2e_sumfloat_commands",
                                            "commands",
                                            "SumFloat commands included in the seeded sequence",
                                            {static_cast<double>(reductions)},
                                            0,
                                            reductions,
                                            0});
  result.measurements.push_back(Measurement{"reduction_e2e_epochs",
                                            "epochs",
                                            "retired resident epochs",
                                            {static_cast<double>(epochs)},
                                            0,
                                            epochs,
                                            0});
  result.measurements.push_back(Measurement{"reduction_e2e_successful_commands",
                                            "commands",
                                            "commands observed Completed",
                                            {static_cast<double>(completed)},
                                            0,
                                            completed,
                                            0});
  result.measurements.push_back(
      Measurement{"reduction_e2e_empty_epochs",
                  "epochs",
                  "empty epochs retired before populated epochs in the soak",
                  {static_cast<double>(empty_epochs)},
                  0,
                  empty_epochs,
                  0});
  result.measurements.push_back(Measurement{"reduction_e2e_populated_epochs",
                                            "epochs",
                                            "populated epochs containing SumFloat",
                                            {static_cast<double>(populated_epochs)},
                                            0,
                                            populated_epochs,
                                            0});
  result.measurements.push_back(Measurement{"reduction_e2e_reduction_epochs",
                                            "epochs",
                                            "populated epochs with at least one SumFloat",
                                            {static_cast<double>(reduction_epochs)},
                                            0,
                                            reduction_epochs,
                                            0});
  return result;
}
} // namespace

ScenarioResult reduction_stress(const Config &config) {
  return reduction_model(config, false);
}
ScenarioResult reduction_soak(const Config &config) {
  return reduction_model(config, true);
}
} // namespace e2e::scenarios
