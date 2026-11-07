# MAPPER PASS 05 process investigation

## Current inspection

Inspection was performed on 2026-11-07 before launching any GPU test. The checkout was `main` at
`ca967d16366ac2ce3848a2bcab9318cf4db88afe`. No process with the names
`cudmgkrnl_runtime_gpu_tests`, `cudmgkrnl_mapping_gpu_tests`,
`cudmgkrnl_runtime_mapping_tests`, `cudmgkrnl_e2e`, or
`cudmgkrnl_pass03_benchmark` existed in the process table. `nvidia-smi` listed no CUDA compute
client; the visible graphics clients were Zed (PID 6426) and Chrome's GPU process (PID 8392).
GPU utilization was 57%, with 611 MiB used. The desktop compositor also had graphics contexts.

The old PID from PASS 04 was not reused as an identity. It was not present, so executable path,
command line, parent, start time, thread count, stack, and progress could not be inspected for that
historical process. Its cause therefore remains unknown. No process was signaled, suspended, or
modified. GPU testing was deferred during this initial contested snapshot. Later utilization fell
to 12% with only desktop graphics clients listed; bounded GPU runs and repeat results are recorded
in [PASS 05 results](pass05-results.md).

At the final post-test inspection, GPU utilization was 14% and memory use was 442 MiB. The active
GPU contexts were graphics clients, not cudmgkrnl compute processes:

| PID / PPID | Executable and command-line identity | Started / elapsed | State, CPU, threads | GPU memory |
|---|---|---|---|---:|
| 4960 / 4414 | `/usr/bin/gnome-shell --mode=ubuntu` (the executable link reported deleted) | Nov 7 04:56:01 / 7:59:46 | S, 2.9%, 19 | graphics context |
| 6426 / 4414 | `/home/daron/.local/zed.app/libexec/zed-editor zed-cli:///tmp/.tmp5roqD0/socket` | Nov 7 05:01:58 / 7:53:49 | R, 5.0%, 48 | 98 MiB |
| 6541 / 4960 | `/usr/bin/Xwayland :0 -rootless -noreset ...` | Nov 7 05:01:58 / 7:53:49 | S, 0.0%, 1 | graphics context |
| 8392 / 8358 | `/opt/google/chrome/chrome --type=gpu-process --ozone-platform=wayland --render-node-override=/dev/dri/renderD128 ...` | Nov 7 05:03:00 / 7:52:47 | S, 2.0%, 19 | 105 MiB |

The omitted Chrome flags were Chromium shared-memory, field-trial, and crash-report metadata; the
full command line was inspected in `/proc/8392/cmdline`. No cudmgkrnl process remained after CTest,
E2E, repeat, or sanitizer runs. No unrelated process was modified.

## Toolchain

The installed toolchain is CUDA 13.4.92 (`/usr/local/cuda-13.4/bin/nvcc`), driver 615.71.09,
CMake 4.2.3, and GCC 15.2.0. `nvcc` is installed but absent from `PATH`. Existing Debug and
Release caches use `CMAKE_CUDA_ARCHITECTURES=75`, whereas the project preset/default targets SM 8.6;
those cache configurations are not treated as PASS 05 fresh-build evidence.

## Ownership and action

No suspicious cudmgkrnl process was active to attribute or terminate. CTest timeout supervision is
limited to the test executable CTest launched. This repository's tests do not spawn helper
processes. A process timeout is containment, not evidence that the Runtime observed stream
completion; unresolved GPU state is not reported as gracefully retired.
