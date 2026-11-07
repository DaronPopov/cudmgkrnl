# MAPPER PASS 01 results

**Status: PARTIALLY QUALIFIED.**

Starting revision was `d6ffb2ee02837eb27bdd9b465962766771ac9e0f` on `main`. Working tree already
contained user changes to CMake/tests/docs and deleted refactoring documents; those files were
preserved. The implementation adds public contract headers, an isolated experimental dispatch
module, and a CUDA correctness executable. `runtime.hpp`, Runtime implementation, production ring,
and existing AddFloat paths were not edited.

Public headers: `include/cudmgkrnl/mapping/contract.hpp`, `context.hpp`, `geometry.hpp`, `kernel.hpp`.
Private implementation: `src/mapping/experimental_dispatch.hpp` and
`src/mapping/experimental_dispatch.cu`. Test: `tests/mapping/mapping_gpu_tests.cu`.

The API declares Independent and Block scopes. Independent context has no barrier member;
BlockContext's CTA barrier is a direct `__syncthreads()` call. Compile-time rejection is based on
member availability and the `PersistentCompatible` concept, not a proof of barrier convergence or
general data-race freedom. Atomic ordering remains native CUDA behavior and outside validation.

Two separate payload schemas/opcodes execute: SAXPY and `clamp(x * scale + bias, lower, upper)`.
Both ordinary CUDA and one-CTA launch paths use their corresponding device body, and the GPU test
checks both operations through both paths against CPU expectations for
777 elements (not warp/CTA multiples). Unknown opcodes and null pointers are rejected by the
experimental wrapper. The test compiled with NVCC 13.4 for sm_86 and executed successfully on the
visible RTX 3070.

The experimental command is bounded and trivially copyable but holds raw device addresses. It has
no Runtime buffer identity, pinning, admission, ring, ticket, lifecycle, or recovery semantics. Its
one-CTA command kernel exits after one command; it is not execution through the existing resident
Runtime dispatcher. Accordingly, the Runtime integration criterion and genuine resident-worker
criterion are unmet, and no performance baseline is reported. Fresh Debug and Release builds
completed, and their CTest suites each passed 5/5 (mapping, public E2E smoke, CUDA smoke, host
contracts, and runtime GPU/fault suite). A production-only Release build (`BUILD_TESTING=OFF`)
completed. Public E2E correctness passed 5/5 scenarios and integration passed 10/10 on NVIDIA
GeForce RTX 3070, SM 8.6. These existing AddFloat/lifecycle results do not establish Runtime
integration of mapped operations. The mapper remains isolated and cannot weaken AddFloat behavior.

Recommended PASS 02: evolve the production command protocol and Runtime admission atomically, first
resolving opaque handles under Runtime authority and pinning them through confirmed command
completion; qualify all failure/recovery paths before exposing mapped submission publicly.
