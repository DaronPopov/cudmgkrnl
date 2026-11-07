#pragma once

#ifdef CUDMGKRNL_TESTING
#include "cudmgkrnl/runtime.hpp"

#include <cstddef>
#include <cuda_runtime_api.h>

namespace cudmgkrnl::detail {

void launch_probe_kernel(cudaStream_t stream, const float* input, float* output,
                         std::size_t count);
void launch_runtime_buffer_probe(Runtime& runtime, BufferHandle input, BufferHandle output,
                                 std::size_t count);

}  // namespace cudmgkrnl::detail
#endif
