#include "cudmgkrnl/kernel.hpp"
#include "testing/runtime_test_hooks.hpp"
#include <array>
#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include <thread>

using namespace cudmgkrnl;
namespace testing = cudmgkrnl::detail::testing;
struct CopyBody {
  using contract = mapping::IndependentContract;
  __device__ void operator()(mapping::IndependentContext i, const float *in, float *out) const {
    out[i.global_index()] = in[i.global_index()] + 1;
  }
};
int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
    return 77;
  try {
    for (unsigned mode : {0U, 1U, 2U, 3U}) {
      RuntimeConfig cfg;
      cfg.submission_capacity = 16;
      cfg.persistent_require_independent_commands = true;
      cfg.persistent_concurrent_commands = true;
      cfg.persistent_worker_ctas = 2;
      Runtime runtime(cfg);
      runtime.start();
      constexpr unsigned n = 128;
      auto input = runtime.allocate(n * sizeof(float));
      auto a = runtime.allocate(n * sizeof(float));
      auto b = runtime.allocate(n * sizeof(float));
      std::array<float, n> data;
      data.fill(2);
      runtime.upload(input, data.data(), sizeof(data));
      auto body = mapping::make_kernel<CopyBody>();
      runtime.register_kernel(body, read<float>(input), write<float>(a));
      runtime.activate_persistent_dispatcher();
      testing::hold_kernel_command(runtime);
      auto first = runtime.submit(body, mapping::LogicalGeometry{n, 128}, read<float>(input),
                                  write<float>(a));
      if (!testing::wait_for_kernel_command_hold(runtime, std::chrono::seconds(5)))
        throw std::runtime_error("registered command did not reach hold");
      bool rejected = false;
      try {
        (void)runtime.submit(body, mapping::LogicalGeometry{n, 128}, read<float>(input),
                             write<float>(a));
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      auto second = runtime.submit(body, mapping::LogicalGeometry{n, 128}, read<float>(input),
                                   write<float>(b));
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (!testing::concurrent_execution_observed(runtime, 2) &&
             std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
      const bool overlapped = testing::concurrent_execution_observed(runtime, 2) &&
                              runtime.status(first) == SubmissionState::Executing &&
                              runtime.status(second) == SubmissionState::Executing;
      if (mode == 1) {
        testing::arm(testing::Fault::WaitTimeout);
        bool timed_out = false;
        try {
          runtime.wait(first);
        } catch (const std::runtime_error &) {
          timed_out = true;
        }
        testing::arm(testing::Fault::DrainTimeout);
        bool drain_failed = false;
        try {
          runtime.drain_persistent_dispatcher();
        } catch (const std::runtime_error &) {
          drain_failed = true;
        }
        testing::arm(testing::Fault::RecoverySync);
        bool recovery_failed = false;
        try {
          runtime.drain_persistent_dispatcher();
        } catch (const std::runtime_error &) {
          recovery_failed = true;
        }
        if (!timed_out || !drain_failed || !recovery_failed ||
            !testing::persistent_ring_live(runtime)) {
          testing::release_kernel_command(runtime);
          throw std::runtime_error("unconfirmed concurrent work was not retained");
        }
      }
      if (mode == 3) {
        testing::arm(testing::Fault::WaitQuery);
        bool query_failed = false;
        try {
          runtime.wait(first);
        } catch (const std::runtime_error &) {
          query_failed = true;
        }
        if (!query_failed) {
          testing::release_kernel_command(runtime);
          throw std::runtime_error("concurrent query fault not reported");
        }
      }
      testing::release_kernel_command(runtime);
      if (!overlapped)
        throw std::runtime_error("second command did not execute while first was held");
      if (mode == 2) {
        runtime.shutdown();
        if (runtime.status(first) != SubmissionState::Completed ||
            runtime.status(second) != SubmissionState::Completed)
          throw std::runtime_error("shutdown lost concurrent completions");
        continue;
      }
      if (mode == 1 || mode == 3)
        runtime.drain_persistent_dispatcher();

      runtime.wait(first);
      runtime.wait(second);
      if (mode == 0) {
        // Reuse both device window slots and the small host command ring.
        for (unsigned i = 0; i < 1100; ++i) {
          auto h = runtime.submit(body, mapping::LogicalGeometry{n, 128}, read<float>(input),
                                  write<float>(a));
          runtime.wait(h);
        }
      }
      runtime.drain_persistent_dispatcher();
      if (!rejected || runtime.dispatcher_stats().commands_published != (mode == 0 ? 1102U : 2U))
        throw std::runtime_error("registered independent admission accounting mismatch");
      for (auto out : {a, b}) {
        runtime.download(out, data.data(), sizeof(data));
        for (auto value : data)
          if (value != 3)
            throw std::runtime_error("registered output mismatch");
        runtime.release(out);
      }
      runtime.release(input);
      runtime.shutdown();
    }
    for (auto fault : {testing::Fault::LaunchBeforeExecution, testing::Fault::StartupTimeout,
                       testing::Fault::StartupQuery}) {
      RuntimeConfig cfg;
      cfg.persistent_require_independent_commands = true;
      cfg.persistent_concurrent_commands = true;
      cfg.persistent_worker_ctas = 2;
      Runtime runtime(cfg);
      runtime.start();
      testing::arm(fault);
      bool failed = false;
      try {
        runtime.activate_persistent_dispatcher();
      } catch (const std::runtime_error &) {
        failed = true;
      }
      if (!failed || !testing::persistent_ring_live(runtime))
        throw std::runtime_error("startup fault lost retained ring");
      runtime.drain_persistent_dispatcher();
      runtime.shutdown();
    }
    std::puts("registered independent admission and concurrent lifecycle passed");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
