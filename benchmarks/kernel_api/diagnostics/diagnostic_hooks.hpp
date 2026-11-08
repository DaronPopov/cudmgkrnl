#pragma once

#ifdef CUDMGKRNL_DIAGNOSTICS
#include "cudmgkrnl/runtime.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace cudmgkrnl::detail::diagnostics {

struct Record {
  std::uint32_t ticket = 0;
  std::uint32_t cta_count = 0;
  std::uint64_t epoch = 0;
  std::uint64_t element_count = 0;
  // Six ordered samples from one leader lane on the sm_86 %globaltimer domain.
  std::array<std::uint64_t, 6> device_globaltimer_ns{};
};

void enable(Runtime& runtime, bool enabled);
std::size_t snapshot(Runtime& runtime, Record* destination, std::size_t capacity);

}  // namespace cudmgkrnl::detail::diagnostics
#endif
