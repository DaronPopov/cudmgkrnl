#include <cudmgkrnl/kernel.hpp>
#include <cudmgkrnl/mapping/reduction.hpp>
#include <cudmgkrnl/mapping/workload.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <unistd.h>
#include <utility>
#include <vector>

#ifndef CUDMGKRNL_STRESS_BUILD_TYPE
#define CUDMGKRNL_STRESS_BUILD_TYPE "unknown"
#endif

namespace {

using Clock = std::chrono::steady_clock;
using cudmgkrnl::BufferHandle;
using cudmgkrnl::Runtime;
using cudmgkrnl::SubmissionHandle;
using cudmgkrnl::mapping::IndependentContext;
using cudmgkrnl::mapping::LogicalGeometry;

struct AffineBody {
  using contract = cudmgkrnl::mapping::IndependentContract;
  __device__ void operator()(IndependentContext index, const float *input, float *output,
                             float scale, float bias) const {
    const auto i = index.global_index();
    output[i] = input[i] * scale + bias;
  }
};

struct WeightedSevenBody {
  using contract = cudmgkrnl::mapping::IndependentContract;
  __device__ void operator()(IndependentContext index, const float *a, const float *b,
                             const float *c, const float *d, const float *e, const float *f,
                             const float *g, float *output, float bias) const {
    const auto i = index.global_index();
    output[i] = a[i] + 0.5F * b[i] - 0.25F * c[i] + 0.125F * d[i] + 0.0625F * e[i] -
                0.03125F * f[i] + 0.015625F * g[i] + bias;
  }
};

enum class Mode { Ordinary, Resident, Both };
enum class Pattern { Alternating, Affine, Weighted, Mixed };

struct Options {
  std::string profile = "fast";
  Mode mode = Mode::Both;
  Pattern pattern = Pattern::Alternating;
  std::uint64_t submissions = 0;
  std::uint64_t epochs = 0;
  std::uint64_t epoch_length = 0;
  std::size_t work_items = 257;
  std::size_t buffers = 9;
  std::uint64_t seed = 20261108;
  std::uint64_t duration_seconds = 0;
  bool submissions_set = false;
  bool epochs_set = false;
  bool epoch_length_set = false;
  bool duration_set = false;
};

struct Statistics {
  std::uint64_t custom_ordinary = 0;
  std::uint64_t custom_resident = 0;
  std::uint64_t builtin_ordinary = 0;
  std::uint64_t builtin_resident = 0;
  std::uint64_t completed = 0;
  std::uint64_t epochs_completed = 0;
  std::uint64_t expected_rejections = 0;
  std::uint64_t failures = 0;
  std::uint64_t unexpected_timeouts = 0;
  std::uint64_t retirement_failures = 0;
  std::uint64_t allocation_churn = 0;
  std::vector<double> completion_ms;
};

[[noreturn]] void usage_error(const std::string &message) {
  throw std::invalid_argument(message + "\nUse --help for usage.");
}

std::uint64_t parse_u64(std::string_view value, std::string_view label) {
  std::uint64_t result = 0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
  if (error != std::errc{} || end != value.data() + value.size())
    usage_error("Invalid value for " + std::string(label));
  return result;
}

Options parse_options(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument(argv[i]);
    if (argument == "--help") {
      std::puts("Usage: cudmgkrnl_kernel_api_stress [--profile fast|extended|soak] "
                "[--mode ordinary|resident|both] [--submissions N] [--work-items N] "
                "[--buffers N] [--pattern alternating|affine|weighted|mixed] "
                "[--epochs N] [--epoch-length N] [--seed N] [--duration-sec N]");
      std::exit(0);
    }
    if (i + 1 >= argc)
      usage_error("Missing value after " + std::string(argument));
    const std::string_view value(argv[++i]);
    if (argument == "--profile")
      options.profile = value;
    else if (argument == "--mode") {
      if (value == "ordinary")
        options.mode = Mode::Ordinary;
      else if (value == "resident")
        options.mode = Mode::Resident;
      else if (value == "both")
        options.mode = Mode::Both;
      else
        usage_error("Unknown mode");
    } else if (argument == "--pattern") {
      if (value == "alternating")
        options.pattern = Pattern::Alternating;
      else if (value == "affine")
        options.pattern = Pattern::Affine;
      else if (value == "weighted")
        options.pattern = Pattern::Weighted;
      else if (value == "mixed")
        options.pattern = Pattern::Mixed;
      else
        usage_error("Unknown submission pattern");
    } else if (argument == "--submissions") {
      options.submissions = parse_u64(value, argument);
      options.submissions_set = true;
    } else if (argument == "--work-items") {
      options.work_items = static_cast<std::size_t>(parse_u64(value, argument));
    } else if (argument == "--buffers") {
      options.buffers = static_cast<std::size_t>(parse_u64(value, argument));
    } else if (argument == "--epochs") {
      options.epochs = parse_u64(value, argument);
      options.epochs_set = true;
    } else if (argument == "--epoch-length") {
      options.epoch_length = parse_u64(value, argument);
      options.epoch_length_set = true;
    } else if (argument == "--seed")
      options.seed = parse_u64(value, argument);
    else if (argument == "--duration-sec") {
      options.duration_seconds = parse_u64(value, argument);
      options.duration_set = true;
    } else
      usage_error("Unknown option " + std::string(argument));
  }

  if (options.profile != "fast" && options.profile != "extended" && options.profile != "soak")
    usage_error("Unknown profile");
  if (options.profile == "fast") {
    if (!options.submissions_set)
      options.submissions = 1100;
    if (!options.epochs_set)
      options.epochs = 6;
    if (!options.epoch_length_set)
      options.epoch_length = 6;
  } else if (options.profile == "extended") {
    if (!options.submissions_set)
      options.submissions = 10000;
    if (!options.epochs_set)
      options.epochs = 1000;
    if (!options.epoch_length_set)
      options.epoch_length = 8;
  } else {
    if (!options.submissions_set)
      options.submissions = 256;
    if (!options.epochs_set)
      options.epochs = 4;
    if (!options.epoch_length_set)
      options.epoch_length = 6;
    if (!options.duration_set)
      options.duration_seconds = 60;
    if (options.duration_seconds == 0)
      usage_error("Soak duration must be greater than zero");
  }
  if (options.submissions == 0 || options.submissions > 1000000)
    usage_error("Submission count must be in 1..1000000");
  if (options.work_items == 0 || options.work_items > 65536)
    usage_error("Work size must be in 1..65536");
  if (options.buffers < 9 || options.buffers > 64)
    usage_error("Buffer count must be in 9..64 (seven inputs and two output buffers)");
  if (options.epochs > 100000 || options.epoch_length > 1024)
    usage_error("Epoch count or length exceeds its bounded maximum");
  if (options.epoch_length == 0)
    usage_error("Epoch length must be greater than zero");
  if (options.duration_set && options.duration_seconds == 0)
    usage_error("Duration must be greater than zero");
  if (options.duration_seconds > 86400)
    usage_error("Duration must not exceed 86400 seconds");
  return options;
}

const char *mode_name(Mode mode) {
  switch (mode) {
  case Mode::Ordinary:
    return "ordinary";
  case Mode::Resident:
    return "resident";
  case Mode::Both:
    return "both";
  }
  return "unknown";
}

const char *pattern_name(Pattern pattern) {
  switch (pattern) {
  case Pattern::Alternating:
    return "alternating";
  case Pattern::Affine:
    return "affine";
  case Pattern::Weighted:
    return "weighted";
  case Pattern::Mixed:
    return "mixed";
  }
  return "unknown";
}

std::uint64_t next_random(std::uint64_t &state) {
  state ^= state >> 12;
  state ^= state << 25;
  state ^= state >> 27;
  return state * 0x2545F4914F6CDD1DULL;
}

std::size_t resident_bytes() {
  std::ifstream status("/proc/self/statm");
  std::uint64_t pages = 0;
  std::uint64_t resident = 0;
  if (!(status >> pages >> resident))
    return 0;
  const auto page_size = ::sysconf(_SC_PAGESIZE);
  return page_size > 0 ? static_cast<std::size_t>(resident) * static_cast<std::size_t>(page_size)
                       : 0;
}

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

class StressHarness {
public:
  explicit StressHarness(Options options)
      : options_(std::move(options)), bytes_(options_.work_items * sizeof(float)),
        input_count_(options_.buffers - 2),
        deadline_(options_.duration_seconds == 0
                      ? Clock::time_point::max()
                      : Clock::now() + std::chrono::seconds(options_.duration_seconds)) {
    cudmgkrnl::RuntimeConfig config{};
    config.submission_capacity = 1024;
    config.arena.budget_bytes = 128ULL * 1024ULL * 1024ULL;
    runtime_ = std::make_unique<Runtime>(config);
  }

  int run() {
    started_ = Clock::now();
    try {
      initialize_device();
      print_environment();
      verify_rejections();
      churn_allocations(churn_target());
      if (options_.profile == "soak") {
        run_soak();
      } else {
        if (options_.mode != Mode::Resident && !run_ordinary(options_.submissions, mixed_rounds()))
          throw std::runtime_error(
              "ordinary workload ended before its configured submission count");
        if (options_.mode != Mode::Ordinary) {
          if (!run_resident(options_.submissions, mixed_rounds()))
            throw std::runtime_error(
                "resident workload ended before its configured submission count");
          run_epoch_cycles(options_.epochs, options_.epoch_length);
        }
      }
      verify_all();
      update_peaks();
      release_resources();
      update_peaks();
      runtime_->shutdown();
      print_summary(true);
      return 0;
    } catch (const std::exception &error) {
      ++stats_.failures;
      const std::string message(error.what());
      if (message.find("timeout") != std::string::npos ||
          message.find("timed out") != std::string::npos)
        ++stats_.unexpected_timeouts;
      failure_message_ = message;
      print_summary(false);
      throw;
    } catch (...) {
      ++stats_.failures;
      failure_message_ = "non-standard exception";
      print_summary(false);
      throw;
    }
  }

private:
  Options options_;
  const std::size_t bytes_;
  const std::size_t input_count_;
  std::unique_ptr<Runtime> runtime_;
  std::vector<BufferHandle> buffers_;
  BufferHandle sum_output_{};
  std::vector<std::vector<float>> inputs_;
  std::array<std::vector<float>, 2> expected_outputs_;
  std::vector<float> observed_;
  float expected_sum_ = 0.0F;
  Statistics stats_;
  Clock::time_point started_{};
  Clock::time_point deadline_;
  Clock::time_point next_report_{};
  std::uint64_t random_state_ = 0;
  std::uint64_t command_sequence_ = 0;
  std::string active_case_ = "initialization";
  std::string active_body_ = "none";
  std::uint64_t active_index_ = 0;
  std::size_t peak_logical_bytes_ = 0;
  std::size_t peak_allocation_count_ = 0;
  std::size_t latest_logical_bytes_ = 0;
  std::uint64_t latest_device_reserved_bytes_ = 0;
  std::uint64_t peak_device_reserved_bytes_ = 0;
  std::string failure_message_;

  bool expired() const {
    return Clock::now() >= deadline_;
  }

  std::uint64_t mixed_rounds() const {
    if (options_.profile == "fast")
      return 2;
    if (options_.profile == "extended")
      return std::min<std::uint64_t>(1000, options_.submissions / 10);
    return std::max<std::uint64_t>(1, options_.submissions / 16);
  }

  std::uint64_t churn_target() const {
    if (options_.profile == "fast")
      return 16;
    if (options_.profile == "extended")
      return 1000;
    return 16;
  }

  float scalar_value(std::uint64_t salt) {
    const auto bits = next_random(random_state_) ^ (salt * 0x9e3779b97f4a7c15ULL);
    const auto fraction = static_cast<float>(bits % 2001) / 1000.0F;
    return fraction - 1.0F;
  }

  std::size_t output_ordinal(std::uint64_t sequence) const {
    return static_cast<std::size_t>(sequence & 1U);
  }

  std::size_t output_index(std::size_t ordinal) const {
    return options_.buffers - 2 + ordinal;
  }

  LogicalGeometry geometry(std::uint64_t sequence) const {
    const auto logical = static_cast<std::uint32_t>(19 + sequence % 110);
    return {options_.work_items, logical};
  }

  void update_peaks() {
    const auto stats = runtime_->arena_stats();
    peak_logical_bytes_ = std::max(peak_logical_bytes_, stats.logical_live_bytes);
    peak_allocation_count_ = std::max(peak_allocation_count_, stats.live_allocation_count);
    latest_logical_bytes_ = stats.logical_live_bytes;
    latest_device_reserved_bytes_ = stats.reserved_current_bytes;
    peak_device_reserved_bytes_ =
        std::max(peak_device_reserved_bytes_, stats.reserved_current_bytes);
  }

  void initialize_device() {
    runtime_->start();
    random_state_ = options_.seed == 0 ? 0x9e3779b97f4a7c15ULL : options_.seed;
    buffers_.reserve(options_.buffers);
    inputs_.resize(input_count_);
    const auto seed_offset = static_cast<int>(options_.seed % 97);
    for (std::size_t buffer = 0; buffer < input_count_; ++buffer) {
      auto &input = inputs_[buffer];
      input.resize(options_.work_items);
      for (std::size_t i = 0; i < options_.work_items; ++i) {
        const auto lane = static_cast<int>((i * 17 + buffer * 23 + seed_offset) % 127);
        input[i] = static_cast<float>(lane - 63) * 0.015625F;
      }
      const auto handle = runtime_->allocate(bytes_);
      runtime_->upload(handle, input.data(), bytes_);
      buffers_.push_back(handle);
    }
    for (std::size_t ordinal = 0; ordinal < 2; ++ordinal) {
      expected_outputs_[ordinal].resize(options_.work_items);
      for (std::size_t i = 0; i < options_.work_items; ++i) {
        expected_outputs_[ordinal][i] = static_cast<float>(ordinal + 1) * 0.125F;
      }
      const auto handle = runtime_->allocate(bytes_);
      runtime_->upload(handle, expected_outputs_[ordinal].data(), bytes_);
      buffers_.push_back(handle);
    }
    observed_.resize(options_.work_items);
    sum_output_ = runtime_->allocate(sizeof(float));
    runtime_->upload(sum_output_, &expected_sum_, sizeof(expected_sum_));
    update_peaks();

    const auto affine = cudmgkrnl::mapping::make_kernel<AffineBody>();
    const auto weighted = cudmgkrnl::mapping::make_kernel<WeightedSevenBody>();
    runtime_->register_kernel(affine, cudmgkrnl::read<float>(buffers_[0]),
                              cudmgkrnl::write<float>(buffers_[output_index(0)]),
                              cudmgkrnl::scalar(1.0F), cudmgkrnl::scalar(0.0F));
    runtime_->register_kernel(
        weighted, cudmgkrnl::read<float>(buffers_[0]), cudmgkrnl::read<float>(buffers_[1]),
        cudmgkrnl::read<float>(buffers_[2]), cudmgkrnl::read<float>(buffers_[3]),
        cudmgkrnl::read<float>(buffers_[4]), cudmgkrnl::read<float>(buffers_[5]),
        cudmgkrnl::read<float>(buffers_[6]), cudmgkrnl::write<float>(buffers_[output_index(0)]),
        cudmgkrnl::scalar(0.0F));
  }

  void print_environment() {
    int device = 0;
    cudaDeviceProp properties{};
    int runtime_version = 0;
    int driver_version = 0;
    auto error = cudaGetDevice(&device);
    if (error != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(error));
    error = cudaGetDeviceProperties(&properties, device);
    if (error != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(error));
    error = cudaRuntimeGetVersion(&runtime_version);
    if (error != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(error));
    error = cudaDriverGetVersion(&driver_version);
    if (error != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(error));
    std::printf("stress_test=cudmgkrnl_kernel_api_stress profile=%s mode=%s seed=%llu "
                "build=%s gpu=\"%s\" compute_capability=%d.%d runtime=%d driver=%d "
                "submissions_per_path=%llu epochs=%llu epoch_length=%llu work_items=%zu "
                "buffers=%zu pattern=%s duration_sec=%llu ring_physical_capacity=1024 "
                "ring_active_capacity=1024 submission_capacity=1024\n",
                options_.profile.c_str(), mode_name(options_.mode),
                static_cast<unsigned long long>(options_.seed), CUDMGKRNL_STRESS_BUILD_TYPE,
                properties.name, properties.major, properties.minor, runtime_version,
                driver_version, static_cast<unsigned long long>(options_.submissions),
                static_cast<unsigned long long>(options_.epochs),
                static_cast<unsigned long long>(options_.epoch_length), options_.work_items,
                options_.buffers, pattern_name(options_.pattern),
                static_cast<unsigned long long>(options_.duration_seconds));
  }

  template <class Submit>
  SubmissionHandle submit_and_wait(const char *label, bool resident, bool developer,
                                   Submit &&submit) {
    active_body_ = label;
    const auto begin = Clock::now();
    const auto handle = std::forward<Submit>(submit)();
    runtime_->wait(handle);
    const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    if (stats_.completion_ms.size() < 200000)
      stats_.completion_ms.push_back(elapsed);
    ++stats_.completed;
    if (resident) {
      if (developer)
        ++stats_.custom_resident;
      else
        ++stats_.builtin_resident;
    } else {
      if (developer)
        ++stats_.custom_ordinary;
      else
        ++stats_.builtin_ordinary;
    }
    maybe_report();
    return handle;
  }

  bool choose_weighted(std::uint64_t sequence) const {
    if (options_.pattern == Pattern::Affine)
      return false;
    if (options_.pattern == Pattern::Weighted)
      return true;
    return (sequence & 1U) != 0;
  }

  void submit_custom(bool resident, std::uint64_t sequence) {
    const auto output = buffers_[output_index(output_ordinal(sequence))];
    const auto geometry_value = geometry(sequence);
    const auto weighted_kernel = cudmgkrnl::mapping::make_kernel<WeightedSevenBody>();
    const auto affine_kernel = cudmgkrnl::mapping::make_kernel<AffineBody>();
    if (choose_weighted(sequence)) {
      const auto start = static_cast<std::size_t>(sequence % input_count_);
      std::array<std::size_t, 7> selected{};
      for (std::size_t j = 0; j < selected.size(); ++j)
        selected[j] = (start + j) % input_count_;
      const auto bias = scalar_value(sequence + 1);
      const auto output_ordinal_value = output_ordinal(sequence);
      submit_and_wait("WeightedSevenBody/8-bindings", resident, true, [&] {
        return runtime_->submit(weighted_kernel, geometry_value,
                                cudmgkrnl::read<float>(buffers_[selected[0]]),
                                cudmgkrnl::read<float>(buffers_[selected[1]]),
                                cudmgkrnl::read<float>(buffers_[selected[2]]),
                                cudmgkrnl::read<float>(buffers_[selected[3]]),
                                cudmgkrnl::read<float>(buffers_[selected[4]]),
                                cudmgkrnl::read<float>(buffers_[selected[5]]),
                                cudmgkrnl::read<float>(buffers_[selected[6]]),
                                cudmgkrnl::write<float>(output), cudmgkrnl::scalar(bias));
      });
      auto &expected = expected_outputs_[output_ordinal_value];
      for (std::size_t i = 0; i < expected.size(); ++i) {
        expected[i] = inputs_[selected[0]][i] + 0.5F * inputs_[selected[1]][i] -
                      0.25F * inputs_[selected[2]][i] + 0.125F * inputs_[selected[3]][i] +
                      0.0625F * inputs_[selected[4]][i] - 0.03125F * inputs_[selected[5]][i] +
                      0.015625F * inputs_[selected[6]][i] + bias;
      }
      return;
    }

    const auto input_index = static_cast<std::size_t>(sequence % input_count_);
    const auto input = buffers_[input_index];
    const auto scale = 0.5F + std::abs(scalar_value(sequence + 7));
    const auto bias = scalar_value(sequence + 11);
    const auto output_ordinal_value = output_ordinal(sequence);
    submit_and_wait("AffineBody/2-buffers", resident, true, [&] {
      return runtime_->submit(affine_kernel, geometry_value, cudmgkrnl::read<float>(input),
                              cudmgkrnl::write<float>(output), cudmgkrnl::scalar(scale),
                              cudmgkrnl::scalar(bias));
    });
    auto &expected = expected_outputs_[output_ordinal_value];
    for (std::size_t i = 0; i < expected.size(); ++i)
      expected[i] = inputs_[input_index][i] * scale + bias;
  }

  void submit_builtin(bool resident, std::uint64_t sequence, std::size_t kind,
                      const cudmgkrnl::EpochHandle *epoch) {
    const auto output = buffers_[output_index(output_ordinal(sequence + kind))];
    const auto output_ord = output_ordinal(sequence + kind);
    const auto geom = geometry(sequence + kind * 17);
    active_index_ = sequence;
    switch (kind % 4) {
    case 0: {
      cudmgkrnl::WorkloadDescriptor workload{};
      workload.operation = cudmgkrnl::WorkloadOperation::AddFloat;
      workload.input_a = buffers_[0];
      workload.input_b = buffers_[1];
      workload.output = output;
      workload.element_count = options_.work_items;
      submit_and_wait("AddFloat", resident, false, [&] {
        return resident ? runtime_->submit(*epoch, workload) : runtime_->submit(workload);
      });
      for (std::size_t i = 0; i < options_.work_items; ++i)
        expected_outputs_[output_ord][i] = inputs_[0][i] + inputs_[1][i];
      break;
    }
    case 1: {
      const auto alpha = 0.25F + std::abs(scalar_value(sequence + 31));
      cudmgkrnl::mapping::MappedWorkloadDescriptor workload{};
      workload.operation = cudmgkrnl::mapping::Operation::Saxpy;
      workload.input = buffers_[0];
      workload.output = output;
      workload.geometry = geom;
      workload.alpha = alpha;
      submit_and_wait("SAXPY", resident, false, [&] {
        return resident ? runtime_->submit(*epoch, workload) : runtime_->submit(workload);
      });
      for (std::size_t i = 0; i < options_.work_items; ++i)
        expected_outputs_[output_ord][i] = alpha * inputs_[0][i] + expected_outputs_[output_ord][i];
      break;
    }
    case 2: {
      const auto scale = 0.25F + std::abs(scalar_value(sequence + 41));
      const auto bias = scalar_value(sequence + 43);
      constexpr float lower = -2.5F;
      constexpr float upper = 2.5F;
      cudmgkrnl::mapping::MappedWorkloadDescriptor workload{};
      workload.operation = cudmgkrnl::mapping::Operation::ClampedAffine;
      workload.input = buffers_[1];
      workload.output = output;
      workload.geometry = geom;
      workload.scale = scale;
      workload.bias = bias;
      workload.lower = lower;
      workload.upper = upper;
      submit_and_wait("ClampedAffine", resident, false, [&] {
        return resident ? runtime_->submit(*epoch, workload) : runtime_->submit(workload);
      });
      for (std::size_t i = 0; i < options_.work_items; ++i)
        expected_outputs_[output_ord][i] = std::clamp(inputs_[1][i] * scale + bias, lower, upper);
      break;
    }
    case 3: {
      cudmgkrnl::mapping::SumFloatDescriptor workload{
          buffers_[0], sum_output_, static_cast<std::uint64_t>(options_.work_items)};
      submit_and_wait("SumFloat", resident, false, [&] {
        return resident ? runtime_->submit(*epoch, workload) : runtime_->submit(workload);
      });
      long double sum = 0.0L;
      for (const auto value : inputs_[0])
        sum += static_cast<long double>(value);
      expected_sum_ = static_cast<float>(sum);
      break;
    }
    }
  }

  void verify_outputs(const char *phase) {
    for (std::size_t ordinal = 0; ordinal < 2; ++ordinal) {
      runtime_->download(buffers_[output_index(ordinal)], observed_.data(), bytes_);
      const auto &expected = expected_outputs_[ordinal];
      for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto tolerance = 3.0e-5F + 3.0e-5F * std::abs(expected[i]);
        if (std::abs(observed_[i] - expected[i]) > tolerance) {
          active_case_ = phase;
          active_index_ = i;
          throw std::runtime_error(std::string(phase) + " CPU oracle mismatch at index " +
                                   std::to_string(i) + " output=" + std::to_string(ordinal) +
                                   " expected=" + std::to_string(expected[i]) +
                                   " actual=" + std::to_string(observed_[i]));
        }
      }
    }
    float observed_sum = 0.0F;
    runtime_->download(sum_output_, &observed_sum, sizeof(observed_sum));
    const auto tolerance = 1.0e-6F + 2.0e-6F * std::abs(expected_sum_);
    require(std::abs(observed_sum - expected_sum_) <= tolerance,
            std::string(phase) + " SumFloat CPU oracle mismatch");
  }

  void verify_rejections() {
    active_case_ = "public admission rejection checks";
    const auto baseline = stats_.completed;
    const auto stale = runtime_->allocate(bytes_);
    runtime_->release(stale);
    runtime_->synchronize();
    try {
      (void)runtime_->submit(cudmgkrnl::mapping::make_kernel<AffineBody>(), geometry(0),
                             cudmgkrnl::read<float>(stale),
                             cudmgkrnl::write<float>(buffers_[output_index(0)]),
                             cudmgkrnl::scalar(1.0F), cudmgkrnl::scalar(0.0F));
      throw std::runtime_error("stale buffer handle was admitted");
    } catch (const std::logic_error &) {
      ++stats_.expected_rejections;
    }
    const auto alias = buffers_[0];
    try {
      (void)runtime_->submit(cudmgkrnl::mapping::make_kernel<AffineBody>(), geometry(1),
                             cudmgkrnl::read<float>(alias), cudmgkrnl::write<float>(alias),
                             cudmgkrnl::scalar(1.0F), cudmgkrnl::scalar(0.0F));
      throw std::runtime_error("read/write alias was admitted");
    } catch (const std::invalid_argument &) {
      ++stats_.expected_rejections;
    }
    Runtime foreign;
    foreign.start();
    const auto foreign_handle = foreign.allocate(bytes_);
    try {
      (void)runtime_->submit(cudmgkrnl::mapping::make_kernel<AffineBody>(), geometry(2),
                             cudmgkrnl::read<float>(foreign_handle),
                             cudmgkrnl::write<float>(buffers_[output_index(0)]),
                             cudmgkrnl::scalar(1.0F), cudmgkrnl::scalar(0.0F));
      throw std::runtime_error("foreign Runtime buffer was admitted");
    } catch (const std::invalid_argument &) {
      ++stats_.expected_rejections;
    }
    foreign.release(foreign_handle);
    foreign.shutdown();
    require(stats_.completed == baseline, "invalid admission created an accepted submission");
  }

  void churn_allocations(std::uint64_t count) {
    active_case_ = "allocation churn";
    for (std::uint64_t i = 0; i < count && !expired(); ++i) {
      const auto handle = runtime_->allocate(bytes_);
      update_peaks();
      runtime_->release(handle);
      runtime_->synchronize();
      ++stats_.allocation_churn;
    }
  }

  bool run_ordinary(std::uint64_t submissions, std::uint64_t mixed_rounds_count) {
    active_case_ = "ordinary developer submissions";
    for (std::uint64_t i = 0; i < submissions; ++i) {
      if (expired())
        return false;
      active_index_ = i;
      submit_custom(false, command_sequence_++);
      if (options_.pattern == Pattern::Mixed && (i + 1) % 128 == 0)
        submit_builtin(false, i, i / 128 % 4, nullptr);
    }
    for (std::uint64_t round = 0; round < mixed_rounds_count && !expired(); ++round) {
      for (std::size_t op = 0; op < 4; ++op)
        submit_builtin(false, command_sequence_++, op, nullptr);
      submit_custom(false, command_sequence_++);
      submit_custom(false, command_sequence_++);
    }
    verify_outputs("ordinary phase");
    return !expired();
  }

  bool run_resident(std::uint64_t submissions, std::uint64_t mixed_rounds_count) {
    active_case_ = "resident developer submissions";
    const auto epoch = runtime_->begin_epoch();
    const auto initial_stats = runtime_->dispatcher_stats();
    for (std::uint64_t i = 0; i < submissions; ++i) {
      if (expired())
        break;
      active_index_ = i;
      submit_custom(true, command_sequence_++);
      if ((i + 1) % 128 == 0)
        submit_builtin(true, i, (i / 128) % 4, &epoch);
    }
    for (std::uint64_t round = 0; round < mixed_rounds_count && !expired(); ++round) {
      for (std::size_t op = 0; op < 4; ++op)
        submit_builtin(true, command_sequence_++, op, &epoch);
      submit_custom(true, command_sequence_++);
      submit_custom(true, command_sequence_++);
    }
    const auto before_drain = runtime_->epoch_status(epoch);
    require(before_drain.commands_admitted == before_drain.commands_completed &&
                before_drain.commands_outstanding == 0,
            "resident submission did not complete before epoch drain");
    runtime_->drain_epoch(epoch);
    update_peaks();
    const auto after_stats = runtime_->dispatcher_stats();
    require(after_stats.commands_published - initial_stats.commands_published ==
                    before_drain.commands_admitted &&
                after_stats.commands_completed - initial_stats.commands_completed ==
                    before_drain.commands_completed,
            "resident published/completed counter does not match command associations");
    require(before_drain.commands_admitted > 1024 || submissions < 1024,
            "resident stress failed to advance past the active ring capacity");
    ++stats_.epochs_completed;
    verify_outputs("resident long epoch");
    return !expired();
  }

  void run_epoch_cycles(std::uint64_t count, std::uint64_t epoch_length) {
    if (options_.mode == Mode::Ordinary)
      return;
    active_case_ = "sequential epoch lifecycle";
    cudmgkrnl::EpochHandle previous{};
    for (std::uint64_t index = 0; index < count && !expired(); ++index) {
      active_index_ = index;
      const auto epoch = runtime_->begin_epoch();
      if (previous.valid()) {
        try {
          cudmgkrnl::WorkloadDescriptor workload{};
          workload.operation = cudmgkrnl::WorkloadOperation::AddFloat;
          workload.input_a = buffers_[0];
          workload.input_b = buffers_[1];
          workload.output = buffers_[output_index(0)];
          workload.element_count = options_.work_items;
          (void)runtime_->submit(previous, workload);
          throw std::runtime_error("stale epoch identity admitted a command");
        } catch (const std::logic_error &) {
          ++stats_.expected_rejections;
        }
      }
      const auto shape = index % 3;
      std::uint64_t submitted = 0;
      if (shape == 1) {
        submit_custom(true, command_sequence_++);
        ++submitted;
      } else if (shape == 2) {
        const auto limit = std::max<std::uint64_t>(2, epoch_length);
        for (std::uint64_t command = 0; command < limit && !expired(); ++command) {
          if (command % 6 == 0)
            submit_custom(true, command_sequence_++);
          else
            submit_builtin(true, command_sequence_++, (command - 1) % 4, &epoch);
          ++submitted;
        }
      }
      const auto before_drain = runtime_->epoch_status(epoch);
      require(before_drain.commands_admitted == submitted &&
                  before_drain.commands_completed == submitted &&
                  before_drain.commands_outstanding == 0,
              "epoch command count or completion association mismatch");
      runtime_->drain_epoch(epoch);
      update_peaks();
      require(runtime_->epoch_status(epoch).state == cudmgkrnl::EpochState::Retired,
              "epoch did not retire after confirmed drain");
      ++stats_.epochs_completed;
      verify_outputs("epoch-cycle oracle");
      previous = epoch;
      maybe_report();
    }
  }

  void run_soak() {
    if (options_.profile != "soak")
      return;
    active_case_ = "duration-controlled soak";
    const auto batch = options_.submissions;
    std::uint64_t round = 0;
    while (!expired()) {
      if (options_.mode != Mode::Resident)
        (void)run_ordinary(batch, 1);
      if (expired())
        break;
      if (options_.mode != Mode::Ordinary) {
        (void)run_resident(batch, 1);
        run_epoch_cycles(std::min<std::uint64_t>(options_.epochs, 4), options_.epoch_length);
      }
      ++round;
      maybe_report();
    }
    std::printf("soak_rounds=%llu requested_duration_sec=%llu elapsed_sec=%.3f\n",
                static_cast<unsigned long long>(round),
                static_cast<unsigned long long>(options_.duration_seconds), elapsed_seconds());
  }

  void verify_all() {
    active_case_ = "final CPU oracle";
    verify_outputs("final");
    const auto arena = runtime_->arena_stats();
    latest_logical_bytes_ = arena.logical_live_bytes;
    latest_device_reserved_bytes_ = arena.reserved_current_bytes;
    require(arena.live_allocation_count == buffers_.size() + 1,
            "allocation churn left an unexpected live Runtime allocation");
    peak_logical_bytes_ = std::max(peak_logical_bytes_, arena.logical_live_bytes);
    peak_allocation_count_ = std::max(peak_allocation_count_, arena.live_allocation_count);
  }

  void release_resources() {
    active_case_ = "allocation retirement";
    try {
      for (const auto handle : buffers_)
        runtime_->release(handle);
      runtime_->release(sum_output_);
      runtime_->synchronize();
    } catch (...) {
      ++stats_.retirement_failures;
      throw;
    }
  }

  double elapsed_seconds() const {
    return std::chrono::duration<double>(Clock::now() - started_).count();
  }

  void maybe_report() {
    if (options_.profile != "soak")
      return;
    const auto now = Clock::now();
    if (now < next_report_)
      return;
    next_report_ = now + std::chrono::seconds(1);
    const auto rss = resident_bytes();
    std::printf("progress elapsed_sec=%.3f completed=%llu ordinary_custom=%llu "
                "resident_custom=%llu ordinary_builtin=%llu resident_builtin=%llu "
                "epochs=%llu failures=%llu unexpected_timeouts=%llu retirement_failures=%llu "
                "host_rss_bytes=%zu device_reserved_peak_bytes=%llu\n",
                elapsed_seconds(), static_cast<unsigned long long>(stats_.completed),
                static_cast<unsigned long long>(stats_.custom_ordinary),
                static_cast<unsigned long long>(stats_.custom_resident),
                static_cast<unsigned long long>(stats_.builtin_ordinary),
                static_cast<unsigned long long>(stats_.builtin_resident),
                static_cast<unsigned long long>(stats_.epochs_completed),
                static_cast<unsigned long long>(stats_.failures),
                static_cast<unsigned long long>(stats_.unexpected_timeouts),
                static_cast<unsigned long long>(stats_.retirement_failures), rss,
                static_cast<unsigned long long>(peak_device_reserved_bytes_));
  }

  void print_summary(bool passed) {
    std::sort(stats_.completion_ms.begin(), stats_.completion_ms.end());
    const auto percentile = [&](double p) {
      if (stats_.completion_ms.empty())
        return 0.0;
      const auto index =
          std::min(stats_.completion_ms.size() - 1,
                   static_cast<std::size_t>(std::ceil(p * stats_.completion_ms.size())) - 1);
      return stats_.completion_ms[index];
    };
    const auto average =
        stats_.completion_ms.empty()
            ? 0.0
            : std::accumulate(stats_.completion_ms.begin(), stats_.completion_ms.end(), 0.0) /
                  static_cast<double>(stats_.completion_ms.size());
    const auto elapsed = elapsed_seconds();
    const auto throughput = elapsed > 0.0 ? static_cast<double>(stats_.completed) / elapsed : 0.0;
    std::printf(
        "result=%s first_failure=\"%s\" case=%s body=%s index=%llu "
        "ordinary_custom=%llu resident_custom=%llu ordinary_builtin=%llu "
        "resident_builtin=%llu completed=%llu epochs=%llu expected_rejections=%llu "
        "failures=%llu unexpected_timeouts=%llu retirement_failures=%llu "
        "allocation_churn=%llu peak_live_allocations=%zu "
        "peak_logical_bytes=%zu peak_device_reserved_bytes=%llu final_logical_bytes=%zu "
        "final_device_reserved_bytes=%llu "
        "elapsed_sec=%.3f host_completed_per_sec=%.2f host_submit_wait_avg_ms=%.4f "
        "host_submit_wait_p50_ms=%.4f host_submit_wait_p95_ms=%.4f "
        "host_rss_bytes=%zu sampled_latencies=%zu\n",
        passed ? "PASS" : "FAIL", passed ? "none" : failure_message_.c_str(), active_case_.c_str(),
        active_body_.c_str(), static_cast<unsigned long long>(active_index_),
        static_cast<unsigned long long>(stats_.custom_ordinary),
        static_cast<unsigned long long>(stats_.custom_resident),
        static_cast<unsigned long long>(stats_.builtin_ordinary),
        static_cast<unsigned long long>(stats_.builtin_resident),
        static_cast<unsigned long long>(stats_.completed),
        static_cast<unsigned long long>(stats_.epochs_completed),
        static_cast<unsigned long long>(stats_.expected_rejections),
        static_cast<unsigned long long>(stats_.failures),
        static_cast<unsigned long long>(stats_.unexpected_timeouts),
        static_cast<unsigned long long>(stats_.retirement_failures),
        static_cast<unsigned long long>(stats_.allocation_churn), peak_allocation_count_,
        peak_logical_bytes_, static_cast<unsigned long long>(peak_device_reserved_bytes_),
        latest_logical_bytes_, static_cast<unsigned long long>(latest_device_reserved_bytes_),
        elapsed, throughput, average, percentile(0.50), percentile(0.95), resident_bytes(),
        stats_.completion_ms.size());
  }
};

} // namespace

int main(int argc, char **argv) {
  try {
    auto options = parse_options(argc, argv);
    StressHarness harness(std::move(options));
    return harness.run();
  } catch (const std::exception &error) {
    std::fprintf(stderr, "stress_result=FAIL first_failure=\"%s\"\n", error.what());
    return 1;
  }
}
