#include "megakernel/runtime.hpp"

#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {

bool rejects_sync(megakernel::Runtime& runtime) {
  try {
    runtime.synchronize();
  } catch (const std::logic_error&) {
    return true;
  }
  return false;
}

template <class Exception, class F>
bool rejects(F&& operation) {
  try { operation(); }
  catch (const Exception&) { return true; }
  catch (...) { return false; }
  return false;
}

}  // namespace

int main() {
  megakernel::Runtime runtime;
  if (runtime.is_running() || runtime.device_id() != 0 || !rejects_sync(runtime)) {
    std::fprintf(stderr, "Constructed runtime did not enforce pre-admission state\n");
    return 1;
  }

  megakernel::WorkloadDescriptor workload{};
  workload.operation = static_cast<megakernel::WorkloadOperation>(255);
  if (!rejects<std::invalid_argument>([&] { (void)runtime.submit(workload); })) return 1;
  workload.operation = megakernel::WorkloadOperation::AddFloat;
  workload.element_count = 1;
  workload.input_a_access = static_cast<megakernel::AccessMode>(255);
  if (!rejects<std::invalid_argument>([&] { (void)runtime.submit(workload); })) return 1;
  workload.input_a_access = megakernel::AccessMode::Read;
  workload.element_count = 1;
  if (!rejects<std::invalid_argument>([&] { (void)runtime.submit(workload); })) return 1;
  workload.element_count = std::numeric_limits<std::size_t>::max() / sizeof(float) + 1;
  if (!rejects<std::overflow_error>([&] { (void)runtime.submit(workload); })) return 1;
  megakernel::SubmissionHandle no_submission;
  if (!rejects<std::invalid_argument>([&] { (void)runtime.status(no_submission); }) ||
      !rejects<std::invalid_argument>([&] { runtime.wait(no_submission); })) return 1;

  megakernel::Runtime zero_capacity({0, {}, 0});
  if (!rejects<std::invalid_argument>([&] { zero_capacity.start(); })) return 1;
  megakernel::Runtime excessive_capacity({0, {}, 1025});
  if (!rejects<std::invalid_argument>([&] { excessive_capacity.start(); })) return 1;
  runtime.shutdown();
  runtime.shutdown();
  if (runtime.is_running() || !rejects_sync(runtime)) return 1;
  try {
    runtime.start();
    std::fprintf(stderr, "Stopped runtime unexpectedly restarted\n");
    return 1;
  } catch (const std::logic_error&) {
  }

  for (int i = 0; i < 32; ++i) {
    megakernel::Runtime transient;
  }
  std::puts("PASS: host-only runtime lifecycle checks");
  return 0;
}
