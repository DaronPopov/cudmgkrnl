#pragma once

#include "megakernel/runtime.hpp"

#include <cstddef>

namespace megakernel::detail {

void launch_runtime_buffer_probe(Runtime& runtime, BufferHandle input, BufferHandle output,
                                 std::size_t count);

}  // namespace megakernel::detail
