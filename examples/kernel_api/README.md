# External Kernel API example

This standalone CUDA application consumes the installed `cudmgkrnl::runtime` CMake target.
It defines two Independent bodies in its own `.cu` file, registers their device entrypoints,
and runs the same bodies through ordinary submission and an active resident epoch. `WeightedFour`
uses five logical buffer bindings and a scalar; `Affine` uses two buffers and two scalars. Both
are checked against CPU results for 1,031 elements.

## Build and run

From the repository root, install a clean build into a staging prefix:

```sh
cmake -S . -B build/kernel-api-client-runtime \
  -DCMAKE_CUDA_COMPILER=/path/to/nvcc -DCMAKE_BUILD_TYPE=Release \
  -DCUDMGKRNL_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/kernel-api-client-prefix"
cmake --build build/kernel-api-client-runtime --target cudmgkrnl_runtime -j 4
cmake --install build/kernel-api-client-runtime
cmake -S examples/kernel_api -B build/kernel-api-client \
  -DCMAKE_CUDA_COMPILER=/path/to/nvcc -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/kernel-api-client-prefix" \
  -DCUDMGKRNL_CUDA_ARCHITECTURES=86
cmake --build build/kernel-api-client -j 4
build/kernel-api-client/cudmgkrnl_kernel_api_external
```

Use the same `CUDMGKRNL_CUDA_ARCHITECTURES` value for the Runtime and client. The client target
must compile CUDA separable code and perform the final device link; its build must include the
Runtime static archive. CMake propagates the public include directory and `CUDA::cudart` dependency.
The example is qualified on CUDA Toolkit/NVCC 13.4.92, CMake 4.2.3, GNU C++ 15.2, and RTX 3070
compute capability 8.6. Other toolchains and architectures require separate qualification.

Kernels must be stateless trivially copyable functors declaring `IndependentContract`. They may use
logical indices, Runtime-owned typed buffers and arithmetic scalar arguments. They cannot use
block/grid barriers, collectives, generic shared memory, dynamic parallelism or nested `__global__`
launches. Register each body specialization before starting a persistent epoch. Runtime validates
and pins every referenced allocation through confirmed completion. See
[`docs/kernel-api/architecture.md`](../../docs/kernel-api/architecture.md) for the full contract.
