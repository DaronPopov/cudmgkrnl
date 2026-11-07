#pragma once

#include "cudmgkrnl/runtime.hpp"

#include <cstddef>

namespace cudmgkrnl::detail {

void launch_runtime_buffer_probe(Runtime& runtime, BufferHandle input, BufferHandle output,
                                 std::size_t count);

}  // namespace cudmgkrnl::detail
