# Kernel API PASS 02 results

## Outcome

PASS 02 implements one developer-authored CUDA computation through the existing Runtime ordinary
execution path. A standalone `.cu` client defines two new Independent bodies, binds Runtime-owned
buffers and typed scalar values, submits them through `Runtime::submit`, waits through the existing
`SubmissionHandle` protocol, and verifies results against CPU calculations.

No built-in operation enum, built-in argument union, central built-in device switch, persistent
dispatcher operation branch, allocator, stream manager, queue, or completion mechanism was changed
to add these bodies. Generic resident execution is not implemented or claimed.

## Public API surface

Include `cudmgkrnl/kernel.hpp`. A body is a stateless, trivially copyable, default-constructible
function object that declares `using contract = mapping::IndependentContract` and has one
device-callable `void operator()` whose first argument is `mapping::IndependentContext`.

```cpp
struct Affine {
  using contract = cudmgkrnl::mapping::IndependentContract;

  __device__ void operator()(cudmgkrnl::mapping::IndependentContext i,
                             const float* input, float* output,
                             float scale, float bias) const {
    const auto index = i.global_index();
    output[index] = input[index] * scale + bias;
  }
};

auto affine = cudmgkrnl::mapping::make_kernel<Affine>();
auto submission = runtime.submit(
    affine, cudmgkrnl::mapping::LogicalGeometry{257, 37},
    cudmgkrnl::read<float>(input_handle),
    cudmgkrnl::write<float>(output_handle),
    cudmgkrnl::scalar(1.75F), cudmgkrnl::scalar(-0.375F));
runtime.wait(submission);
```

`read<T>`, `write<T>` and `read_write<T>` create typed host-side bindings around opaque
`BufferHandle`s. `scalar(value)` accepts trivially copyable arithmetic values up to 64 bits. C++
pointer and owning object arguments are rejected. Compile-time checks validate body contract and
signature, supported argument types, binding count, packed size and maximum alignment. The CUDA
compiler also checks that the body is callable from device code when it instantiates the launch
adapter.

PASS 02's limits are:

- At least one and at most three buffer bindings per submission. The current submission record has
  exactly three allocation-reference slots. Eight bindings are deferred to PASS 03.
- At most 128 bytes in aggregate typed device arguments, with maximum field alignment 16 bytes.
- Positive `work_items` and `logical_block_size`; ordinary execution uses 128 physical threads per
  CTA and a bounded one-dimensional grid.
- One call per logical index in `[0, work_items)`. `logical_block_size` controls only the logical
  context's thread and block indices.
- Ordinary execution only. Submission while a persistent epoch is active is rejected.

The initial API has no explicit subranges: each buffer must contain at least
`work_items * sizeof(T)` bytes for its bound element type. Binding the same allocation multiple
times for reads is permitted and pins it once. If any duplicate binding is write-capable, Runtime
rejects the alias. Device-side indexing and access declarations remain the developer's
responsibility.

## Execution and ownership path

1. The public template stores typed bindings and scalars in a call-local tuple and emits binding
   requirements plus a host launch thunk in the client CUDA translation unit.
2. Runtime checks geometry, payload bounds, Running state, transfer state, dispatcher mode, queue
   capacity, handle validity, Runtime identity, generation, live allocation state, access mode,
   alias policy and required byte extent under the existing Runtime lock.
3. Runtime resolves each validated handle to its owned allocation address, deduplicates repeated
   read-only handles, increments in-flight counts, and stores the unique handles in the existing
   `SubmissionRecord`.
4. The host thunk materializes typed pointer/scalar kernel arguments and launches the generated
   `__global__` adapter on the Runtime-owned stream. The kernel performs flat-index bounds checking,
   builds `IndependentContext`, and calls the developer body. Launch errors become failed records.
5. `wait()` synchronizes the same Runtime stream. On confirmed success it marks the accepted work
   complete and releases its references through the existing settlement code. On CUDA failure,
   existing failure paths retain/release ownership according to the Runtime's confirmation logic;
   an unresolved operation is never marked successful.

The stack tuple and resolved-pointer array are consumed synchronously by the host thunk. CUDA copies
the kernel parameter values at launch; no host argument pointer is retained asynchronously. Device
pointers are generated only after Runtime validation and are not exposed as public values. Buffer
release remains rejected while a submission record holds an in-flight reference.

## Tests and results

Build environment: CUDA Toolkit/NVCC 13.4.92, GNU C++ 15.2.0, CMake 4.2.3 system binary, Ninja,
Debug build, target `sm_86`, NVIDIA GeForce RTX 3070 (compute capability 8.6). The build used a
fresh directory `build/kernel-api-pass02-debug` because the pre-existing `build/debug` cache points
to a different source tree. The Python `cmake` wrapper on PATH was broken; `/usr/bin/cmake` worked.

The configure command was:

```sh
/usr/bin/cmake -S . -B build/kernel-api-pass02-debug -G Ninja \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCUDMGKRNL_CUDA_ARCHITECTURES=86 \
  -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON
```

The built targets were the kernel API GPU client,
Runtime host/GPU lifecycle tests, Runtime mapping tests, reduction tests and E2E executable. CTest
ran the six cases listed below (the five existing regressions plus the new kernel API case).

| Check | Result |
|---|---|
| Build `cudmgkrnl_kernel_api_gpu_tests` | Passed |
| `cudmgkrnl_kernel_api_gpu` | Passed; irregular sizes 257 and 129, affine and shift bodies, non-default scalars and CPU oracles |
| Compile-time API assertions in the `.cu` client | Passed; valid/invalid body signatures and scope, unsupported type, invalid access, over-aligned and oversized pack, >3 bindings |
| Foreign/stale/released/undersized buffer checks | Passed |
| Write alias rejection and repeated read binding/pin deduplication | Passed |
| In-flight release rejection, foreign submission handle, queue capacity | Passed |
| Ordinary wait and successful subsequent submissions | Passed |
| Compute Sanitizer Memcheck | Passed; 0 errors |
| Compute Sanitizer Racecheck | Passed; 0 hazards, 0 errors, 0 warnings |
| Existing CTest regressions | Passed 5/5: `cudmgkrnl_runtime_host`, `cudmgkrnl_runtime_gpu`, `cudmgkrnl_runtime_mapping_gpu`, `cudmgkrnl_reduction_gpu`, `cudmgkrnl_e2e_smoke` |
| Selected CTest run | Passed 6/6 including `cudmgkrnl_kernel_api_gpu` |

The selected CTest command was:

```sh
/usr/bin/ctest --test-dir build/kernel-api-pass02-debug --output-on-failure \
  -R '^(cudmgkrnl_kernel_api_gpu|cudmgkrnl_runtime_host|cudmgkrnl_runtime_gpu|cudmgkrnl_runtime_mapping_gpu|cudmgkrnl_reduction_gpu|cudmgkrnl_e2e_smoke)$'
```

The sanitizer commands were:

```sh
/usr/local/cuda/bin/compute-sanitizer --tool memcheck \
  build/kernel-api-pass02-debug/cudmgkrnl_kernel_api_gpu_tests
/usr/local/cuda/bin/compute-sanitizer --tool racecheck \
  build/kernel-api-pass02-debug/cudmgkrnl_kernel_api_gpu_tests
```

Synccheck, Release configuration, the full CTest suite, and broader repeated/stress profiles were not
run. No sanitizer result covers arbitrary developer-authored kernels beyond these test bodies.

## Known limitations and PASS 03 dependencies

- Only three bindings are supported, matching current `SubmissionRecord::references`. Raise this
  only by generalizing the existing reference record and release path; do not add another pin owner.
- Registered kernels are not accepted during active persistent epochs. There is no device function
  pointer, generic resident command, or persistent parity claim.
- Only Independent bodies are accepted. Block/grid barriers, shared memory, collectives, atomics
  contracts and nested kernel launches are not part of the API.
- The Runtime validates bytes and lifetime but cannot prove that device code honors declared access
  or stays within each bound extent.
- Body signature inspection supports a single non-overloaded `operator()` with the exact argument
  types. Device execution-space correctness is additionally checked by NVCC compiling the adapter.
- `SubmissionRecord` continues to store built-in descriptors and a separate fixed-size three-handle
  reference array. PASS 03 should generalize references and type-erased submission metadata only if
  it can preserve one bounded record and one Runtime lifecycle authority.
- Existing built-in tests remain green, but no performance claim is made for the templated launcher.
