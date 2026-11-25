#include "runtime_test_hooks.hpp"

#include <stdexcept>

namespace cudmgkrnl::detail::testing {
namespace {
std::mutex mutex;
std::condition_variable contention_cv;
unsigned contention_count = 0;
bool armed[12]{};
Gate *gates[7]{};
} // namespace

bool Gate::wait_until_reached(std::chrono::milliseconds timeout) {
  std::unique_lock lock(mutex_);
  return cv_.wait_for(lock, timeout, [&] { return reached_; });
}
void Gate::release() {
  std::lock_guard lock(mutex_);
  released_ = true;
  cv_.notify_all();
}
void arm(Fault fault) {
  std::lock_guard lock(mutex);
  armed[static_cast<unsigned>(fault)] = true;
}
void set_gate(Point point, Gate *gate) {
  std::lock_guard lock(mutex);
  gates[static_cast<unsigned>(point)] = gate;
}
bool consume(Fault fault) {
  std::lock_guard lock(mutex);
  auto &value = armed[static_cast<unsigned>(fault)];
  const bool result = value;
  value = false;
  return result;
}
void checkpoint(Point point) {
  Gate *gate;
  {
    std::lock_guard lock(mutex);
    gate = gates[static_cast<unsigned>(point)];
  }
  if (!gate)
    return;
  std::unique_lock lock(gate->mutex_);
  gate->reached_ = true;
  gate->cv_.notify_all();
  if (!gate->cv_.wait_for(lock, gate->timeout_, [&] { return gate->released_; })) {
    lock.unlock();
    set_gate(point, nullptr);
    throw std::runtime_error("Timed out waiting for test checkpoint release");
  }
  lock.unlock();
  set_gate(point, nullptr);
}
void clear_mutex_contention() {
  std::lock_guard lock(mutex);
  contention_count = 0;
}
void note_mutex_contention() {
  std::lock_guard lock(mutex);
  ++contention_count;
  contention_cv.notify_all();
}
bool wait_for_mutex_contention(std::chrono::milliseconds timeout) {
  std::unique_lock lock(mutex);
  return contention_cv.wait_for(lock, timeout, [] { return contention_count != 0; });
}
} // namespace cudmgkrnl::detail::testing
