#include "cuda/command_batch.cuh"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <initializer_list>
using namespace cudmgkrnl::detail;
#define CHECK(x)                                                                                   \
  do {                                                                                             \
    if (!(x)) {                                                                                    \
      std::fprintf(stderr, "failed: %s line %d\n", #x, __LINE__);                                  \
      std::abort();                                                                                \
    }                                                                                              \
  } while (false)
#define CUDA(x) CHECK((x) == cudaSuccess)
__device__ void check(bool value, int *errors) {
  if (!value)
    atomicAdd(errors, 1);
}
__global__ void protocol(CommandWindow *w, int *errors) {
  DeviceCommand command{};
  command.operation = DeviceOperation::AddFloat;
  command.element_count = 123;
  using H = CommandWindow::Handle;
  check(!w->publish(H{0, 1}, command), errors);
  check(!w->claim(H{7, 0}), errors);
  check(!w->publish(H{7, 2}, command), errors);
  auto reduction = command;
  reduction.operation = DeviceOperation::SumFloat;
  check(!w->publish(H{7, 1}, reduction), errors);
  for (unsigned t = 1; t <= w->capacity; ++t)
    check(w->publish(H{7, t}, command), errors);
  check(!w->publish(H{7, 9}, command), errors);
  check(!w->finish(H{7, 1}), errors);
  for (unsigned t = 2; t <= w->capacity; ++t) {
    auto *c = w->claim(H{7, t});
    check(c && c->element_count == 123, errors);
    check(w->finish(H{7, t}), errors);
    check(!w->finish(H{7, t}), errors);
  }
  check(w->retire() == 0, errors);
  check(!w->claim(H{8, 1}), errors);
  check(w->claim(H{7, 1}) != nullptr, errors);
  check(!w->claim(H{7, 1}), errors);
  check(w->finish(H{7, 1}), errors);
  check(w->retire() == 8, errors);
  check(w->publish(H{7, 9}, command), errors);
  check(!w->claim(H{7, 1}) && !w->finish(H{7, 1}), errors);
}
__global__ void contend(CommandWindow *w, int *wins, int *errors) {
  // Many CTAs compete for one identity; exactly one reads the descriptor.
  if (const auto *c = w->claim({7, 9})) {
    check(c->element_count == 123, errors);
    atomicAdd(wins, 1);
    check(w->finish({7, 9}), errors);
  }
}
__global__ void finalize(CommandWindow *w, int *errors) {
  check(w->retire() == 9, errors);
  check(!w->claim({7, 9}), errors);
  // Exercise exact no-wrap boundary without billions of commands.
  w->issued = UINT32_MAX;
  w->completed = UINT32_MAX;
  DeviceCommand command{};
  check(!w->publish({7, 0}, command), errors);
}
__global__ void publish_work(CommandWindow *w, float *a, float *b, float *out, int *errors) {
  for (unsigned i = 0; i < 8; ++i) {
    DeviceCommand c{};
    c.operation = DeviceOperation::AddFloat;
    c.element_count = 128;
    c.arguments.add_float = {a + i * 128, b + i * 128, out + i * 128};
    check(w->publish({7, i + 1}, c), errors);
  }
}
__global__ void execute_work(CommandWindow *w, int *errors) {
  __shared__ const DeviceCommand *command;
  const auto ticket = blockIdx.x + 1;
  if (threadIdx.x == 0)
    command = w->claim({7, ticket});
  __syncthreads();
  if (command) {
    const auto args = command->arguments.add_float;
    args.output[threadIdx.x] = args.input_a[threadIdx.x] + args.input_b[threadIdx.x];
  }
  __syncthreads();
  if (threadIdx.x == 0)
    check(command && w->finish({7, ticket}), errors);
}
__global__ void retire_work(CommandWindow *w, int *errors) {
  check(w->retire() == 8, errors);
}
__global__ void batch_kernel(const DeviceCommand *commands, unsigned count, CommandWindow *window,
                             unsigned *done) {
  execute_command_batch(commands, count, window, done);
}
int main() {
  int count = 0;
  auto result = cudaGetDeviceCount(&count);
  if (result == cudaErrorNoDevice || result == cudaErrorInsufficientDriver ||
      (result == cudaSuccess && count == 0))
    return 77;
  CUDA(result);
  CommandWindow initial;
  initial.epoch = 7;
  CommandWindow *window;
  int *errors, *wins;
  CUDA(cudaMalloc(&window, sizeof(initial)));
  CUDA(cudaMalloc(&errors, sizeof(int)));
  CUDA(cudaMalloc(&wins, sizeof(int)));
  CUDA(cudaMemcpy(window, &initial, sizeof(initial), cudaMemcpyHostToDevice));
  CUDA(cudaMemset(errors, 0, sizeof(int)));
  CUDA(cudaMemset(wins, 0, sizeof(int)));
  protocol<<<1, 1>>>(window, errors);
  CUDA(cudaGetLastError());
  contend<<<8, 128>>>(window, wins, errors);
  CUDA(cudaGetLastError());
  finalize<<<1, 1>>>(window, errors);
  CUDA(cudaGetLastError());
  CUDA(cudaDeviceSynchronize());
  int failures = 0, winners = 0;
  CUDA(cudaMemcpy(&failures, errors, sizeof(int), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(&winners, wins, sizeof(int), cudaMemcpyDeviceToHost));
  CHECK(failures == 0 && winners == 1);
  // Eight independently addressed commands, one CTA per command. This checks
  // cross-CTA assignment and output visibility, not a timing/overlap speed claim.
  CUDA(cudaMemcpy(window, &initial, sizeof(initial), cudaMemcpyHostToDevice));
  float *a, *b, *out;
  float input[1024], output[1024];
  for (auto &value : input)
    value = 1.5F;
  CUDA(cudaMalloc(&a, sizeof(input)));
  CUDA(cudaMalloc(&b, sizeof(input)));
  CUDA(cudaMalloc(&out, sizeof(input)));
  CUDA(cudaMemcpy(a, input, sizeof(input), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(b, input, sizeof(input), cudaMemcpyHostToDevice));
  CUDA(cudaMemset(out, 0, sizeof(input)));
  publish_work<<<1, 1>>>(window, a, b, out, errors);
  CUDA(cudaGetLastError());
  execute_work<<<8, 128>>>(window, errors);
  CUDA(cudaGetLastError());
  retire_work<<<1, 1>>>(window, errors);
  CUDA(cudaGetLastError());
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(output, out, sizeof(output), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(&failures, errors, sizeof(int), cudaMemcpyDeviceToHost));
  CHECK(failures == 0);
  for (auto value : output)
    CHECK(value == 3.0F);
  // More commands than active slots forces refill and slot reuse. Each command
  // owns one output element; shared read-only inputs are compatible.
  DeviceCommand batch[1024]{};
  for (unsigned i = 0; i < 1024; ++i) {
    batch[i].operation = DeviceOperation::AddFloat;
    batch[i].element_count = 1;
    batch[i].arguments.add_float = {a + i, b + i, out + i};
  }
  DeviceCommand *device_batch;
  unsigned *done;
  CUDA(cudaMalloc(&device_batch, sizeof(batch)));
  CUDA(cudaMalloc(&done, sizeof(unsigned)));
  CUDA(cudaMemcpy(device_batch, batch, sizeof(batch), cudaMemcpyHostToDevice));
  for (unsigned workers : {1U, 2U, 8U}) {
    CUDA(cudaMemcpy(window, &initial, sizeof(initial), cudaMemcpyHostToDevice));
    CUDA(cudaMemset(done, 0, sizeof(unsigned)));
    CUDA(cudaMemset(out, 0, sizeof(output)));
    unsigned count = 1024;
    void *arguments[] = {&device_batch, &count, &window, &done};
    CUDA(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(batch_kernel), dim3(workers + 1),
                                     dim3(128), arguments));
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaMemcpy(output, out, sizeof(output), cudaMemcpyDeviceToHost));
    for (auto value : output)
      CHECK(value == 3.0F);
    CommandWindow final;
    CUDA(cudaMemcpy(&final, window, sizeof(final), cudaMemcpyDeviceToHost));
    CHECK(final.completed == 1024 && final.issued == 1024);
  }
  // Reject an unsupported batch before executing any command; workers exit.
  batch[0].operation = DeviceOperation::SumFloat;
  CUDA(cudaMemcpy(device_batch, batch, sizeof(batch), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(window, &initial, sizeof(initial), cudaMemcpyHostToDevice));
  CUDA(cudaMemset(done, 0, sizeof(unsigned)));
  unsigned invalid_count = 1024;
  void *invalid_arguments[] = {&device_batch, &invalid_count, &window, &done};
  CUDA(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(batch_kernel), dim3(3), dim3(128),
                                   invalid_arguments));
  CUDA(cudaDeviceSynchronize());
  unsigned status = 0;
  CUDA(cudaMemcpy(&status, done, sizeof(status), cudaMemcpyDeviceToHost));
  CHECK(status == 2);
  CUDA(cudaFree(device_batch));
  CUDA(cudaFree(done));
  CUDA(cudaFree(a));
  CUDA(cudaFree(b));
  CUDA(cudaFree(out));
  CUDA(cudaFree(window));
  CUDA(cudaFree(errors));
  CUDA(cudaFree(wins));
  std::puts("command window GPU protocol passed");
}
