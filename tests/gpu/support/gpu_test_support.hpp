#pragma once

#include "cudmgkrnl/runtime.hpp"
#include "runtime_test_hooks.hpp"

#include <cstddef>
#include <stdexcept>

namespace cudmgkrnl::test_support {

inline void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}

template <class F> inline void rejects(F &&operation, const char *message) {
  try {
    operation();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error(message);
}

struct DispatcherFixture {
  static constexpr std::size_t count = 16384;
  Runtime runtime{RuntimeConfig{0, {}, 4}};
  BufferHandle a, b, out;
  WorkloadDescriptor work{};

  DispatcherFixture() {
    runtime.start();
    a = runtime.allocate(count * sizeof(float));
    b = runtime.allocate(count * sizeof(float));
    out = runtime.allocate(count * sizeof(float));
    work.operation = WorkloadOperation::AddFloat;
    work.input_a = a;
    work.input_b = b;
    work.output = out;
    work.element_count = count;
  }
};

} // namespace cudmgkrnl::test_support
