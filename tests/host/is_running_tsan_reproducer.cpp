#include "cudmgkrnl/runtime.hpp"

#include <atomic>
#include <barrier>
#include <thread>

int main() {
  for (int repetition = 0; repetition < 64; ++repetition) {
    cudmgkrnl::Runtime runtime;
    std::barrier start(2);
    std::atomic<bool> stop_reader = false;
    std::thread reader([&] {
      start.arrive_and_wait();
      while (!stop_reader.load(std::memory_order_relaxed))
        (void)runtime.is_running();
    });
    start.arrive_and_wait();
    runtime.shutdown();
    stop_reader.store(true, std::memory_order_relaxed);
    reader.join();
  }
}
