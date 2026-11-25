#include "cudmgkrnl/mapping/workload.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using cudmgkrnl::mapping::MappedWorkloadDescriptor;
using cudmgkrnl::mapping::Operation;
using namespace cudmgkrnl;

double milliseconds(Clock::duration d) {
  return std::chrono::duration<double, std::milli>(d).count();
}
double percentile(std::vector<double> values, double p) {
  std::sort(values.begin(), values.end());
  return values[static_cast<std::size_t>((values.size() - 1) * p)];
}
void measure(Runtime &runtime, EpochHandle epoch, bool persistent, Operation operation,
             BufferHandle input, BufferHandle output, std::size_t count, int samples) {
  MappedWorkloadDescriptor work{};
  work.operation = operation;
  work.input = input;
  work.output = output;
  work.geometry = {count, 128};
  work.alpha = 0.25F;
  work.scale = 1.25F;
  work.bias = -0.5F;
  work.lower = -2.0F;
  work.upper = 3.0F;
  std::vector<double> admission, completion;
  for (int i = 0; i < samples + 5; ++i) {
    const auto start = Clock::now();
    const auto handle = persistent ? runtime.submit(epoch, work) : runtime.submit(work);
    const auto admitted = Clock::now();
    runtime.wait(handle);
    const auto done = Clock::now();
    if (i >= 5) {
      admission.push_back(milliseconds(admitted - start));
      completion.push_back(milliseconds(done - start));
    }
  }
  std::printf("%s %s n=%zu samples=%d admission_median_ms=%.6f admission_p95_ms=%.6f "
              "submit_to_completion_median_ms=%.6f submit_to_completion_p95_ms=%.6f\n",
              persistent ? "resident" : "ordinary",
              operation == Operation::Saxpy ? "saxpy" : "transform", count, samples,
              percentile(admission, .5), percentile(admission, .95), percentile(completion, .5),
              percentile(completion, .95));
  constexpr int batches = 25, width = 8;
  const auto batch_start = Clock::now();
  for (int b = 0; b < batches; ++b) {
    SubmissionHandle handles[width];
    for (auto &h : handles)
      h = persistent ? runtime.submit(epoch, work) : runtime.submit(work);
    for (const auto h : handles)
      runtime.wait(h);
  }
  const auto elapsed = milliseconds(Clock::now() - batch_start);
  std::printf("%s %s batch_commands_per_second=%.1f batch=8 iterations=%d\n",
              persistent ? "resident" : "ordinary",
              operation == Operation::Saxpy ? "saxpy" : "transform",
              batches * width * 1000.0 / elapsed, batches);
}
} // namespace

int main() try {
  constexpr std::size_t count = 128;
  Runtime runtime(RuntimeConfig{0, {}, 16});
  runtime.start();
  const auto x = runtime.allocate(count * sizeof(float));
  const auto y = runtime.allocate(count * sizeof(float));
  const auto out = runtime.allocate(count * sizeof(float));
  std::vector<float> values(count, 0.5F), zeros(count, 0.0F);
  runtime.upload(x, values.data(), values.size() * sizeof(float));
  runtime.upload(y, zeros.data(), zeros.size() * sizeof(float));
  runtime.upload(out, zeros.data(), zeros.size() * sizeof(float));
  measure(runtime, {}, false, Operation::Saxpy, x, y, count, 50);
  measure(runtime, {}, false, Operation::ClampedAffine, x, out, count, 50);
  const auto epoch = runtime.begin_epoch();
  measure(runtime, epoch, true, Operation::Saxpy, x, y, count, 50);
  measure(runtime, epoch, true, Operation::ClampedAffine, x, out, count, 50);
  runtime.drain_epoch(epoch);
  const auto stats = runtime.dispatcher_stats();
  std::printf("resident_dispatcher_launches=%llu commands=%llu completed=%llu\n",
              static_cast<unsigned long long>(stats.kernel_launch_count),
              static_cast<unsigned long long>(stats.commands_published),
              static_cast<unsigned long long>(stats.commands_completed));
  runtime.shutdown();
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "benchmark failed: %s\n", e.what());
  return 1;
}
