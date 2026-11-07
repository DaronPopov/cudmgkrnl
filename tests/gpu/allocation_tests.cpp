#include "support/gpu_test_support.hpp"
#include "test_cases.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace cudmgkrnl::tests {
using test_support::require;
using test_support::rejects;
std::array<float, 193> test_allocation_lifecycle() {
    constexpr std::size_t count = 193;
    constexpr std::size_t bytes = count * sizeof(float);
    cudmgkrnl::Runtime runtime({0, {bytes * 2, 64}});
    cudmgkrnl::BufferHandle invalid_handle;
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

    cudmgkrnl::Runtime foreign;
    foreign.start();
    rejects([&] { foreign.download(a, output.data(), bytes); }, "foreign handle accepted");
    foreign.shutdown();

    cudmgkrnl::detail::launch_runtime_buffer_probe(runtime, a, b, count);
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

    return input;
}

}  // namespace cudmgkrnl::tests
