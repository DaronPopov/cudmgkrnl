#include "cudmgkrnl/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  try {
    const std::size_t calls = argc > 1 ? std::stoull(argv[1]) : 1000000;
    if (calls == 0 || calls > 100000000)
      throw std::invalid_argument("calls must be in [1,100000000]");
    cudmgkrnl::Runtime runtime;
    std::vector<double> ns_per_call;
    ns_per_call.reserve(9);
    for (int trial = 0; trial < 10; ++trial) {
      const auto start = std::chrono::steady_clock::now();
      for (std::size_t i = 0; i < calls; ++i)
        (void)runtime.current_epoch();
      const auto end = std::chrono::steady_clock::now();
      if (trial != 0)
        ns_per_call.push_back(std::chrono::duration<double, std::nano>(end - start).count() /
                              calls);
    }
    std::sort(ns_per_call.begin(), ns_per_call.end());
    std::printf("{\"schema\":\"cudmgkrnl.pass14.lock_overhead.v1\",\"variant\":\"%s\",\"calls_per_"
                "trial\":%zu,\"trials\":9,\"median_ns_per_call\":%.3f,\"p95_ns_per_call\":%.3f}\n",
                CUDMGKRNL_LOCK_VARIANT, calls, ns_per_call[4], ns_per_call[8]);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "lock overhead probe: %s\n", e.what());
    return 2;
  }
}
