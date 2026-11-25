#include "execution/generation_slots.hpp"

#include <atomic>
#include <barrier>
#include <cstdlib>
#include <iostream>
#include <latch>
#include <thread>
#include <vector>

using cudmgkrnl::detail::GenerationSlots;

#define CHECK(condition)                                                                           \
  do {                                                                                             \
    if (!(condition)) {                                                                            \
      std::cerr << "check failed: " #condition " at line " << __LINE__ << '\n';                    \
      std::abort();                                                                                \
    }                                                                                              \
  } while (false)

int main() {
  {
    GenerationSlots slots(1);
    auto h = slots.allocate();
    std::atomic<unsigned> acquired{0};
    std::barrier start(9);
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i)
      threads.emplace_back([&] {
        start.arrive_and_wait();
        auto claim = slots.acquire(h);
        if (claim)
          acquired.fetch_add(1, std::memory_order_relaxed);
      });
    start.arrive_and_wait();
    for (auto &t : threads)
      t.join();
    CHECK(acquired == 8);
    auto held = slots.acquire(h);
    CHECK(held);
    CHECK(slots.close(h));
    CHECK(!slots.close(h));
    CHECK(!slots.acquire(h));
    bool full = false;
    try {
      (void)slots.allocate();
    } catch (const std::length_error &) {
      full = true;
    }
    CHECK(full);
    held = {};
    auto reused = slots.allocate();
    CHECK(reused.slot == h.slot && reused.generation == h.generation + 1);
    CHECK(!slots.acquire(h));
    CHECK(slots.close(reused));
  }
  {
    GenerationSlots slots(1);
    auto h = slots.allocate();
    auto held = slots.acquire(h);
    std::latch ready(1), proceed(1);
    std::atomic<bool> acquired{true};
    std::thread contender([&] {
      ready.count_down();
      proceed.wait();
      acquired.store(static_cast<bool>(slots.acquire(h)), std::memory_order_release);
    });
    ready.wait();
    CHECK(slots.close(h));
    proceed.count_down();
    contender.join();
    CHECK(!acquired.load(std::memory_order_acquire));
    held = {};
    auto next = slots.allocate();
    CHECK(next.generation == h.generation + 1);
  }
  {
    GenerationSlots slots(1);
    auto h = slots.allocate();
    std::barrier race(2);
    std::latch attempted(1), release(1);
    bool acquired = false;
    std::thread contender([&] {
      race.arrive_and_wait();
      auto claim = slots.acquire(h);
      acquired = static_cast<bool>(claim);
      attempted.count_down();
      release.wait();
    });
    race.arrive_and_wait();
    CHECK(slots.close(h));
    attempted.wait();
    CHECK(!slots.acquire(h));
    release.count_down();
    contender.join();
    // The raced acquisition linearizes on one side of close; either result is valid.
    (void)acquired;
    auto next = slots.allocate();
    CHECK(next.generation == h.generation + 1);
  }
  {
    GenerationSlots slots(1, 2);
    auto first = slots.allocate();
    CHECK(slots.close(first));
    auto second = slots.allocate();
    CHECK(slots.close(second));
    bool exhausted = false;
    try {
      (void)slots.allocate();
    } catch (const std::length_error &) {
      exhausted = true;
    }
    CHECK(exhausted);
    CHECK(!slots.acquire(first) && !slots.acquire(second));
  }
  {
    GenerationSlots slots(1, UINT32_MAX, (1U << 30) - 1, UINT32_MAX);
    auto last = slots.allocate();
    CHECK(last.generation == UINT32_MAX);
    CHECK(slots.close(last));
    CHECK(!slots.acquire(last));
    bool exhausted = false;
    try {
      (void)slots.allocate();
    } catch (const std::length_error &) {
      exhausted = true;
    }
    CHECK(exhausted);
  }
  {
    GenerationSlots slots(1, UINT32_MAX, 1);
    auto h = slots.allocate();
    auto one = slots.acquire(h);
    CHECK(one);
    CHECK(!slots.acquire(h));
    CHECK(slots.close(h));
    one = {};
    auto next = slots.allocate();
    CHECK(next.generation == h.generation + 1);
    CHECK(slots.close(next));
  }
  {
    GenerationSlots::Claim retained;
    GenerationSlots::Handle h;
    {
      GenerationSlots slots(1);
      h = slots.allocate();
      retained = slots.acquire(h);
      CHECK(retained);
    }
    // Teardown revoked admission; the move-only claim keeps slot storage alive.
    CHECK(retained);
    retained = {};
  }
  {
    GenerationSlots slots(16);
    std::atomic<unsigned> successful{0};
    std::vector<std::thread> threads;
    for (int n = 0; n < 8; ++n)
      threads.emplace_back([&] {
        for (int i = 0; i < 1000; ++i) {
          try {
            auto h = slots.allocate();
            auto claim = slots.acquire(h);
            if (claim)
              successful.fetch_add(1, std::memory_order_relaxed);
            CHECK(slots.close(h));
          } catch (const std::length_error &) {
            std::this_thread::yield();
          }
        }
      });
    for (auto &t : threads)
      t.join();
    CHECK(successful != 0);
  }
  std::cout << "generation slots host tests passed\n";
}
