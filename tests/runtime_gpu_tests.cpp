#include "megakernel/runtime.hpp"
#include "runtime_probe.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
constexpr int kSkipped = 77;
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
template <class F>
void rejects(F&& operation, const char* message) {
  try { operation(); }
  catch (const std::exception&) { return; }
  throw std::runtime_error(message);
}
}

int main() {
  int device_count = 0;
  const auto discovery = cudaGetDeviceCount(&device_count);
  if (discovery == cudaErrorNoDevice || discovery == cudaErrorInsufficientDriver ||
      (discovery == cudaSuccess && device_count == 0)) {
    std::puts("SKIP: no compatible CUDA device");
    return kSkipped;
  }
  if (discovery != cudaSuccess) {
    std::fprintf(stderr, "CUDA discovery failed: %s\n", cudaGetErrorString(discovery));
    return 1;
  }

  try {
    int pools_supported = 0;
    auto error = cudaDeviceGetAttribute(&pools_supported, cudaDevAttrMemoryPoolsSupported, 0);
    if (error != cudaSuccess) throw std::runtime_error(std::string("Pool capability query: ") + cudaGetErrorString(error));
    require(pools_supported == 1, "RTX 3070 does not report CUDA memory pool support");
    int mapping_supported = 0;
    int native_host_atomics = 0;
    error = cudaDeviceGetAttribute(&mapping_supported, cudaDevAttrCanMapHostMemory, 0);
    if (error != cudaSuccess) throw std::runtime_error(std::string("Mapped-memory capability query: ") + cudaGetErrorString(error));
    error = cudaDeviceGetAttribute(&native_host_atomics, cudaDevAttrHostNativeAtomicSupported, 0);
    if (error != cudaSuccess) throw std::runtime_error(std::string("Host-atomic capability query: ") + cudaGetErrorString(error));
    require(mapping_supported == 1, "persistent dispatcher requires mapped host memory");
    std::printf("PERSISTENT_TRANSPORT: mapped_host=%d native_host_atomics=%d\n",
                mapping_supported, native_host_atomics);

    megakernel::Runtime invalid_device({device_count});
    rejects([&] { invalid_device.start(); }, "invalid device startup accepted");
    megakernel::Runtime invalid_arena({0, {64, 128}});
    rejects([&] { invalid_arena.start(); }, "inconsistent arena configuration accepted");

    constexpr std::size_t count = 193;
    constexpr std::size_t bytes = count * sizeof(float);
    megakernel::Runtime runtime({0, {bytes * 2, 64}});
    megakernel::BufferHandle invalid_handle;
    require(!invalid_handle.valid(), "default handle valid");
    rejects([&] { (void)runtime.allocate(4); }, "pre-start allocation accepted");
    runtime.start();
    rejects([&] { runtime.release(invalid_handle); }, "invalid release accepted");
    rejects([&] { runtime.upload(invalid_handle, nullptr, 0); }, "invalid upload accepted");
    rejects([&] { runtime.download(invalid_handle, nullptr, 0); }, "invalid download accepted");
    rejects([&] { (void)runtime.allocate(0); }, "zero allocation accepted");

    std::array<float, count> input{}, output{};
    for (std::size_t i = 0; i < count; ++i) input[i] = static_cast<float>(i) * 0.5F;
    auto a = runtime.allocate(bytes);
    auto b = runtime.allocate(bytes);
    rejects([&] { (void)runtime.allocate(1); }, "logical budget exhaustion accepted");
    rejects([&] { (void)runtime.allocate(std::numeric_limits<std::size_t>::max()); },
            "allocation accounting overflow accepted");
    auto stats = runtime.arena_stats();
    require(stats.logical_live_bytes == bytes * 2 && stats.logical_budget_bytes == bytes * 2 &&
                stats.live_allocation_count == 2,
            "logical pool accounting is incorrect");
    require(stats.used_current_bytes >= bytes * 2 && stats.reserved_current_bytes >= stats.used_current_bytes,
            "CUDA pool attributes do not reflect live pool allocations");
    require(stats.used_high_bytes >= stats.used_current_bytes &&
                stats.reserved_high_bytes >= stats.reserved_current_bytes,
            "CUDA pool high watermark is below current usage");
    std::printf("POOL: reserved=%llu high=%llu used=%llu high_used=%llu logical=%zu budget=%zu live=%zu\n",
                static_cast<unsigned long long>(stats.reserved_current_bytes),
                static_cast<unsigned long long>(stats.reserved_high_bytes),
                static_cast<unsigned long long>(stats.used_current_bytes),
                static_cast<unsigned long long>(stats.used_high_bytes), stats.logical_live_bytes,
                stats.logical_budget_bytes, stats.live_allocation_count);

    runtime.upload(a, nullptr, 0);
    runtime.download(a, nullptr, 0);
    runtime.upload(a, input.data(), bytes);
    rejects([&] { runtime.upload(a, nullptr, bytes); }, "null upload accepted");
    rejects([&] { runtime.download(a, nullptr, bytes); }, "null download accepted");
    rejects([&] { runtime.upload(a, input.data(), bytes + 1); }, "oversized upload accepted");
    rejects([&] { runtime.download(a, output.data(), bytes + 1); }, "oversized download accepted");

    megakernel::Runtime foreign;
    foreign.start();
    rejects([&] { foreign.download(a, output.data(), bytes); }, "foreign handle accepted");
    foreign.shutdown();

    megakernel::detail::launch_runtime_buffer_probe(runtime, a, b, count);
    runtime.download(b, output.data(), bytes);
    for (std::size_t i = 0; i < count; ++i)
      require(std::isfinite(output[i]) && std::abs(output[i] - input[i] - 1.0F) < 1e-6F,
              "pool-backed CUDA kernel returned an incorrect value");

    runtime.release(a);
    rejects([&] { runtime.release(a); }, "double release accepted");
    rejects([&] { runtime.download(a, output.data(), bytes); }, "stale handle accepted");
    stats = runtime.arena_stats();
    require(stats.logical_live_bytes == bytes && stats.live_allocation_count == 1,
            "pool did not persist after individual buffer release");
    auto reused = runtime.allocate(bytes);
    require(reused.valid(), "reallocated handle invalid");
    rejects([&] { runtime.download(a, output.data(), bytes); }, "old generation accepted after slot reuse");
    runtime.release(reused);
    runtime.release(b);

    stats = runtime.arena_stats();
    require(stats.logical_live_bytes == 0 && stats.live_allocation_count == 0,
            "logical arena accounting did not return to zero");
    for (int i = 0; i < 128; ++i) {
      auto handle = runtime.allocate(64);
      runtime.upload(handle, input.data(), 64);
      runtime.release(handle);
      rejects([&] { runtime.release(handle); }, "stress cycle stale release accepted");
    }
    auto live = runtime.allocate(32);
    runtime.shutdown();
    require(!runtime.is_running(), "shutdown left runtime running");
    rejects([&] { runtime.upload(live, input.data(), 32); }, "post-shutdown upload accepted");
    rejects([&] { (void)runtime.allocate(4); }, "post-shutdown allocation accepted");
    rejects([&] { (void)runtime.arena_stats(); }, "post-shutdown pool statistics accepted");
    runtime.shutdown();

    {
      megakernel::Runtime workloads({0, {bytes * 5, 64}, 2});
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

      megakernel::WorkloadDescriptor first{};
      first.operation = megakernel::WorkloadOperation::AddFloat;
      first.input_a = a_buffer;
      first.input_b = b_buffer;
      first.output = first_buffer;
      first.element_count = count;
      auto invalid = first;
      invalid.operation = static_cast<megakernel::WorkloadOperation>(255);
      rejects([&] { (void)workloads.submit(invalid); }, "invalid operation accepted");
      invalid = first;
      invalid.input_a_access = static_cast<megakernel::AccessMode>(255);
      rejects([&] { (void)workloads.submit(invalid); }, "invalid access mode accepted");
      invalid = first;
      invalid.output_access = megakernel::AccessMode::ReadWrite;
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

      megakernel::WorkloadDescriptor second{};
      second.operation = megakernel::WorkloadOperation::AddFloat;
      second.input_a = first_buffer;
      second.input_b = b_buffer;
      second.output = second_buffer;
      second.element_count = count;
      const auto first_submission = workloads.submit(first);
      require(workloads.status(first_submission) == megakernel::SubmissionState::Executing &&
                  workloads.status(first_submission) == megakernel::SubmissionState::Executing,
              "submission execution status is not stable");
      const auto second_submission = workloads.submit(second);
      rejects([&] { (void)workloads.submit(first); }, "full submission queue accepted work");
      rejects([&] { workloads.release(a_buffer); }, "release accepted while work referenced buffer");
      megakernel::Runtime foreign;
      foreign.start();
      rejects([&] { (void)foreign.status(first_submission); }, "foreign submission handle accepted");
      foreign.shutdown();
      workloads.wait(second_submission);
      require(workloads.status(first_submission) == megakernel::SubmissionState::Completed &&
                  workloads.status(second_submission) == megakernel::SubmissionState::Completed,
              "FIFO batch did not reach completion");
      workloads.wait(first_submission);
      workloads.download(second_buffer, second_out.data(), bytes);
      for (std::size_t i = 0; i < count; ++i)
        require(std::abs(second_out[i] - (input[i] + 2.0F * rhs[i])) < 1e-6F,
                "FIFO chained workload produced incorrect output");

      const auto third_submission = workloads.submit(first);
      rejects([&] { (void)workloads.status(first_submission); }, "stale submission generation accepted");
      workloads.wait(third_submission);
      rejects([&] { workloads.wait(megakernel::SubmissionHandle{}); }, "invalid wait accepted");
      for (int i = 0; i < 128; ++i) {
        const auto repeated = workloads.submit(first);
        workloads.wait(repeated);
        require(workloads.status(repeated) == megakernel::SubmissionState::Completed,
                "repeated submission did not complete");
      }
      workloads.release(a_buffer);
      rejects([&] { (void)workloads.submit(first); }, "stale buffer accepted for workload");
      workloads.release(small_buffer);
      first.input_a = workloads.allocate(bytes);
      const auto queued_for_shutdown = workloads.submit(first);
      require(workloads.status(queued_for_shutdown) == megakernel::SubmissionState::Executing,
              "shutdown test submission was not executing");
      workloads.shutdown();
      require(workloads.status(queued_for_shutdown) == megakernel::SubmissionState::Completed,
              "shutdown did not drain outstanding work");
      workloads.wait(queued_for_shutdown);
    }

    {
      megakernel::Runtime destroyed_with_queue({0, {bytes * 4, 64}, 2});
      destroyed_with_queue.start();
      auto x = destroyed_with_queue.allocate(bytes);
      auto y = destroyed_with_queue.allocate(bytes);
      auto z = destroyed_with_queue.allocate(bytes);
      destroyed_with_queue.upload(x, input.data(), bytes);
      destroyed_with_queue.upload(y, input.data(), bytes);
      megakernel::WorkloadDescriptor queued{};
      queued.operation = megakernel::WorkloadOperation::AddFloat;
      queued.input_a = x;
      queued.input_b = y;
      queued.output = z;
      queued.element_count = count;
      (void)destroyed_with_queue.submit(queued);
    }

    {
      megakernel::Runtime persistent({0, {bytes * 5, 64}, 2});
      persistent.start();
      auto x = persistent.allocate(bytes);
      auto y = persistent.allocate(bytes);
      auto first_out = persistent.allocate(bytes);
      auto second_out = persistent.allocate(bytes);
      std::array<float, count> rhs{}, result{};
      for (std::size_t i = 0; i < count; ++i) rhs[i] = 3.0F + static_cast<float>(i) * 0.125F;
      persistent.upload(x, input.data(), bytes);
      persistent.upload(y, rhs.data(), bytes);
      megakernel::WorkloadDescriptor add{};
      add.operation = megakernel::WorkloadOperation::AddFloat;
      add.input_a = x;
      add.input_b = y;
      add.output = first_out;
      add.element_count = count;
      auto invalid = add;
      invalid.operation = static_cast<megakernel::WorkloadOperation>(255);
      rejects([&] { (void)persistent.submit(invalid); }, "persistent unsupported operation accepted");

      persistent.activate_persistent_dispatcher();
      require(persistent.dispatcher_stats().state == megakernel::DispatcherState::Active,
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
      megakernel::Runtime foreign;
      foreign.start();
      auto foreign_buffer = foreign.allocate(bytes);
      rejects([&] { (void)foreign.status(one); }, "foreign persistent submission handle accepted");
      invalid = add;
      invalid.input_a = foreign_buffer;
      rejects([&] { (void)persistent.submit(invalid); }, "foreign buffer accepted by persistent dispatcher");
      foreign.shutdown();

      persistent.wait(one);
      require(persistent.status(one) == megakernel::SubmissionState::Completed,
              "first persistent command did not complete");
      const auto stats_after_one = persistent.dispatcher_stats();
      require(stats_after_one.kernel_launch_count == 1 && stats_after_one.commands_completed >= 1 &&
                  stats_after_one.outstanding_commands <= 1,
              "first persistent completion did not come from the single active kernel");
      persistent.wait(two);
      require(persistent.status(two) == megakernel::SubmissionState::Completed,
              "second persistent command did not complete");
      require(persistent.dispatcher_stats().outstanding_commands <= 1,
              "dispatcher diagnostics exceeded the remaining outstanding work");
      megakernel::SubmissionHandle previous_persistent{};
      for (int i = 0; i < 128; ++i) {
        const auto repeated = persistent.submit(add);
        if (previous_persistent.valid())
          rejects([&] { (void)persistent.status(previous_persistent); },
                  "stale persistent submission generation accepted");
        persistent.wait(repeated);
        require(persistent.status(repeated) == megakernel::SubmissionState::Completed,
                "persistent ring stress command did not complete");
        previous_persistent = repeated;
      }
      const auto before_drain = persistent.dispatcher_stats();
      require(before_drain.kernel_launch_count == 1 &&
                  before_drain.commands_published == before_drain.commands_completed,
              "persistent stress relaunched kernel or lost a command completion");
      persistent.drain_persistent_dispatcher();
      require(persistent.dispatcher_stats().state == megakernel::DispatcherState::Stopped,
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

    {
      megakernel::Runtime active_shutdown({0, {bytes * 3, 64}, 2});
      active_shutdown.start();
      auto x = active_shutdown.allocate(bytes);
      auto y = active_shutdown.allocate(bytes);
      auto z = active_shutdown.allocate(bytes);
      active_shutdown.upload(x, input.data(), bytes);
      active_shutdown.upload(y, input.data(), bytes);
      active_shutdown.activate_persistent_dispatcher();
      megakernel::WorkloadDescriptor work{};
      work.operation = megakernel::WorkloadOperation::AddFloat;
      work.input_a = x;
      work.input_b = y;
      work.output = z;
      work.element_count = count;
      const auto accepted = active_shutdown.submit(work);
      active_shutdown.shutdown();
      require(active_shutdown.status(accepted) == megakernel::SubmissionState::Completed,
              "shutdown did not drain active persistent work");
    }
    {
      megakernel::Runtime destroyed_while_active({0, {bytes * 3, 64}, 2});
      destroyed_while_active.start();
      const auto x = destroyed_while_active.allocate(bytes);
      const auto y = destroyed_while_active.allocate(bytes);
      const auto z = destroyed_while_active.allocate(bytes);
      destroyed_while_active.upload(x, input.data(), bytes);
      destroyed_while_active.upload(y, input.data(), bytes);
      destroyed_while_active.activate_persistent_dispatcher();
      megakernel::WorkloadDescriptor work{};
      work.operation = megakernel::WorkloadOperation::AddFloat;
      work.input_a = x;
      work.input_b = y;
      work.output = z;
      work.element_count = count;
      (void)destroyed_while_active.submit(work);
    }

    { megakernel::Runtime live_at_destruction; live_at_destruction.start(); (void)live_at_destruction.allocate(128); }
    for (int i = 0; i < 8; ++i) {
      megakernel::Runtime repeated;
      repeated.start();
      auto handle = repeated.allocate(16);
      repeated.release(handle);
      repeated.shutdown();
    }
    {
      megakernel::Runtime default_threshold;
      default_threshold.start();
      for (int i = 0; i < 128; ++i) {
        auto handle = default_threshold.allocate(64);
        default_threshold.upload(handle, input.data(), 64);
        default_threshold.release(handle);
      }
      default_threshold.shutdown();
    }
    std::puts("PASS: CUDA pool arena, persistent dispatcher, EBU, cooperative drain, shutdown, and stress");
    return 0;
  } catch (const std::exception& failure) {
    std::fprintf(stderr, "FAIL: %s\n", failure.what());
    return 1;
  }
}
