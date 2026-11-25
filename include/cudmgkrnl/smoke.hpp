#pragma once

#include <cstddef>

// Compatibility declaration for the standalone CUDA smoke example.
void add_one(const float *input, float *output, std::size_t count);
