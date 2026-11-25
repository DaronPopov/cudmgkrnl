#include "cudmgkrnl/runtime.hpp"
#include "probe_abi.hpp"

#include <cuda/atomic>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {
using namespace cudmgkrnl::kernel_api_probe;
using Clock = std::chrono::steady_clock;

void check(cudaError_t error, const char *what) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

std::uint32_t load(std::uint32_t &value) {
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> ref(value);
  return ref.load(cuda::memory_order_acquire);
}
void store(std::uint32_t &value, std::uint32_t desired) {
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> ref(value);
  ref.store(desired, cuda::memory_order_release);
}

template <class Predicate> void wait_for(Predicate &&predicate, const char *timeout_message) {
  const auto deadline = Clock::now() + std::chrono::seconds(15);
  while (!predicate()) {
    if (Clock::now() >= deadline)
      throw std::runtime_error(timeout_message);
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

struct PreparedScale {
  std::vector<float> input;
  std::vector<float> output;
  float *device_input = nullptr;
  float *device_output = nullptr;
  float *host_output = nullptr;
  float scale = 0;
  float bias = 0;

  PreparedScale(std::size_t count, float scale_value, float bias_value)
      : input(count), output(count, -777.0F), scale(scale_value), bias(bias_value) {
    for (std::size_t i = 0; i < count; ++i)
      input[i] = static_cast<float>(static_cast<int>(i % 37) - 18) * 0.125F;
    check(cudaMalloc(&device_input, count * sizeof(float)), "allocate float input");
    void *host = nullptr;
    check(cudaHostAlloc(&host, count * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable),
          "allocate mapped float output");
    host_output = static_cast<float *>(host);
    void *device = nullptr;
    check(cudaHostGetDevicePointer(&device, host, 0), "map float output");
    device_output = static_cast<float *>(device);
    check(cudaMemcpy(device_input, input.data(), count * sizeof(float), cudaMemcpyHostToDevice),
          "copy float input");
    std::copy(output.begin(), output.end(), host_output);
  }
  ~PreparedScale() {
    if (device_input)
      (void)cudaFree(device_input);
    if (host_output)
      (void)cudaFreeHost(host_output);
  }
  PreparedScale(const PreparedScale &) = delete;
  PreparedScale &operator=(const PreparedScale &) = delete;
};

struct PreparedQuantized {
  std::array<std::vector<float>, 7> input;
  std::vector<float> output;
  std::array<float *, 7> device_input{};
  float *device_output = nullptr;
  float *host_output = nullptr;
  double gain = 0;
  std::int32_t offset = 0;
  std::uint32_t tag = 0;

  PreparedQuantized(std::size_t count, double gain_value, std::int32_t offset_value,
                    std::uint32_t tag_value)
      : output(count, -999.0F), gain(gain_value), offset(offset_value), tag(tag_value) {
    for (std::size_t binding = 0; binding < input.size(); ++binding) {
      input[binding].resize(count);
      for (std::size_t i = 0; i < count; ++i)
        input[binding][i] = static_cast<float>(static_cast<int>((i * (binding + 3)) % 47) - 23) *
                            (0.0625F * static_cast<float>(binding + 1));
      check(cudaMalloc(&device_input[binding], count * sizeof(float)), "allocate quantized input");
      check(cudaMemcpy(device_input[binding], input[binding].data(), count * sizeof(float),
                       cudaMemcpyHostToDevice),
            "copy quantized input");
    }
    void *host = nullptr;
    check(cudaHostAlloc(&host, count * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable),
          "allocate mapped quantized output");
    host_output = static_cast<float *>(host);
    void *device = nullptr;
    check(cudaHostGetDevicePointer(&device, host, 0), "map quantized output");
    device_output = static_cast<float *>(device);
    std::copy(output.begin(), output.end(), host_output);
  }
  ~PreparedQuantized() {
    for (auto *pointer : device_input)
      if (pointer)
        (void)cudaFree(pointer);
    if (host_output)
      (void)cudaFreeHost(host_output);
  }
  PreparedQuantized(const PreparedQuantized &) = delete;
  PreparedQuantized &operator=(const PreparedQuantized &) = delete;
};

struct Session {
  Ring *host_ring = nullptr;
  Ring *device_ring = nullptr;
  cudaStream_t stream = nullptr;
  std::array<DeviceEntry, 2> entries{};
  std::uint32_t next_ticket = 0;
  bool started = false;

  Session() {
    int devices = 0;
    check(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    if (devices == 0)
      throw std::runtime_error("No CUDA device available");
    check(cudaSetDevice(0), "cudaSetDevice");
    int cooperative = 0;
    check(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, 0),
          "cooperative launch capability");
    if (!cooperative)
      throw std::runtime_error("Cooperative launch is unsupported");
    int mapped = 0;
    check(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, 0),
          "mapped memory capability");
    if (!mapped)
      throw std::runtime_error("Mapped host memory is unsupported");
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    void *allocation = nullptr;
    check(cudaHostAlloc(&allocation, sizeof(Ring), cudaHostAllocMapped | cudaHostAllocPortable),
          "allocate mapped ring");
    host_ring = new (allocation) Ring{};
    void *device_pointer = nullptr;
    check(cudaHostGetDevicePointer(&device_pointer, host_ring, 0), "map ring for device");
    device_ring = static_cast<Ring *>(device_pointer);
    check(cudmgkrnl_probe_get_device_entries(entries.data()),
          "copy device function pointers to host");
    if (!entries[0] || !entries[1])
      throw std::runtime_error("device entrypoint address is null");
  }

  void start(std::uint32_t ctas) {
    check(cudmgkrnl_probe_launch_dispatcher(device_ring, stream, ctas),
          "cooperative dispatcher launch");
    started = true;
    wait_for([&] { return load(host_ring->kernel_state) == 1; }, "dispatcher startup timed out");
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }

  ~Session() {
    if (host_ring && started) {
      store(host_ring->hold_dispatch, 0);
      store(host_ring->stop, 1);
    }
    if (stream)
      (void)cudaStreamSynchronize(stream);
    if (stream)
      (void)cudaStreamDestroy(stream);
    if (host_ring) {
      host_ring->~Ring();
      (void)cudaFreeHost(host_ring);
    }
  }

  template <class Arguments>
  std::uint32_t publish(DeviceEntry entry, std::uint64_t count, std::uint32_t logical_block_size,
                        const Arguments &arguments) {
    static_assert(std::is_trivially_copyable_v<Arguments>);
    static_assert(sizeof(Arguments) <= kPayloadBytes && alignof(Arguments) <= kPayloadAlignment);
    wait_for([&] { return next_ticket - load(host_ring->completed) < kRingCapacity; },
             "ring capacity wait timed out");
    Command staged{};
    staged.entry = entry;
    staged.work_items = count;
    staged.logical_block_size = logical_block_size;
    std::memcpy(staged.payload.bytes, &arguments, sizeof(arguments));
    const auto ticket = ++next_ticket;
    host_ring->command = staged;
    store(host_ring->published, ticket); // Release publication follows all payload writes.
    std::memset(staged.payload.bytes, 0xa5, sizeof(staged.payload.bytes));
    return ticket;
  }

  void await(std::uint32_t ticket) {
    wait_for([&] { return load(host_ring->completed) >= ticket; }, "command completion timed out");
  }

  void verify_entry(DeviceEntry expected) const {
    if (host_ring->observed_entry_bits != reinterpret_cast<std::uintptr_t>(expected))
      throw std::runtime_error("host-published device entry pointer changed in the dispatcher");
    if ((host_ring->observed_payload_address % kPayloadAlignment) != 0)
      throw std::runtime_error("device observed a misaligned payload");
  }

  void run_scale(PreparedScale &job) {
    const ScaleArguments arguments{job.device_input, job.device_output, job.scale, job.bias};
    const auto ticket = publish(entries[0], job.input.size(), 73, arguments);
    await(ticket);
    verify_entry(entries[0]);
    std::copy(job.host_output, job.host_output + job.input.size(), job.output.begin());
    for (std::size_t i = 0; i < job.input.size(); ++i) {
      const auto expected = job.input[i] * job.scale + job.bias;
      if (std::abs(job.output[i] - expected) > 1e-6F)
        throw std::runtime_error("scale body CPU oracle mismatch");
    }
  }

  void run_quantized(PreparedQuantized &job) {
    QuantizedArguments arguments{};
    std::copy(job.device_input.begin(), job.device_input.end(), arguments.input);
    arguments.output = job.device_output;
    arguments.gain = job.gain;
    arguments.offset = job.offset;
    arguments.tag = job.tag;
    const auto ticket = publish(entries[1], job.output.size(), 19, arguments);
    await(ticket);
    verify_entry(entries[1]);
    std::copy(job.host_output, job.host_output + job.output.size(), job.output.begin());
    for (std::size_t i = 0; i < job.output.size(); ++i) {
      float sum = 0.0F;
      for (const auto &input : job.input)
        sum += input[i];
      const auto expected = static_cast<float>(sum * job.gain + job.offset + job.tag);
      if (std::abs(job.output[i] - expected) > 1e-5F)
        throw std::runtime_error("quantized body CPU oracle mismatch");
    }
  }

  void retire() {
    store(host_ring->stop, 1);
    wait_for([&] { return load(host_ring->kernel_state) == 2; }, "dispatcher retirement timed out");
    check(cudaStreamSynchronize(stream), "confirm dispatcher retirement");
    started = false;
  }
};

void run_configuration(std::uint32_t ctas) {
  PreparedScale scale_a(1003, 1.75F, -0.375F);
  PreparedQuantized quantized_a(777, 0.625, -3, 11);
  PreparedScale scale_b(259, -0.5F, 2.25F);
  PreparedQuantized quantized_b(1301, 1.125, 7, 5);
  Session session;
  session.start(ctas);
  session.run_scale(scale_a);
  session.run_quantized(quantized_a);
  session.run_scale(scale_b);
  session.run_quantized(quantized_b);
  session.retire();
}

void run_backpressure() {
  PreparedScale job(511, 2.0F, 1.0F);
  std::fill(job.input.begin(), job.input.end(), 1.25F);
  check(cudaMemcpy(job.device_input, job.input.data(), job.input.size() * sizeof(float),
                   cudaMemcpyHostToDevice),
        "copy gated input");
  Session session;
  session.start(2);

  const ScaleArguments first_args{job.device_input, job.device_output, 2.0F, 1.0F};
  const ScaleArguments second_args{job.device_input, job.device_output, -1.0F, 4.0F};
  store(session.host_ring->hold_dispatch, 1);
  const auto first_ticket = session.publish(session.entries[0], job.input.size(), 37, first_args);
  wait_for([&] { return load(session.host_ring->dispatch_waiting) != 0; },
           "dispatcher did not reach held command boundary");

  std::atomic<bool> second_published{false};
  std::exception_ptr publisher_error;
  std::thread publisher([&] {
    try {
      (void)session.publish(session.entries[0], job.input.size(), 37, second_args);
      second_published.store(true, std::memory_order_release);
    } catch (...) {
      publisher_error = std::current_exception();
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  if (load(session.host_ring->completed) >= first_ticket ||
      load(session.host_ring->published) != first_ticket ||
      second_published.load(std::memory_order_acquire) ||
      session.host_ring->command.entry != session.entries[0]) {
    store(session.host_ring->hold_dispatch, 0);
    publisher.join();
    throw std::runtime_error("ring slot was reused before its prior ticket retired");
  }
  store(session.host_ring->hold_dispatch, 0);
  session.await(first_ticket);
  publisher.join();
  if (publisher_error)
    std::rethrow_exception(publisher_error);
  const auto second_ticket = first_ticket + 1;
  session.await(second_ticket);
  std::copy(job.host_output, job.host_output + job.output.size(), job.output.begin());
  for (std::size_t i = 0; i < job.output.size(); ++i) {
    const auto expected = job.input[i] * -1.0F + 4.0F;
    if (std::abs(job.output[i] - expected) > 1e-6F)
      throw std::runtime_error("backpressured ring reuse oracle mismatch");
  }
  session.retire();
}

} // namespace

int main() {
  int devices = 0;
  const auto probe = cudaGetDeviceCount(&devices);
  if (probe != cudaSuccess || devices == 0)
    return 77;
  try {
    // Link and exercise a non-GPU query from the production static Runtime archive.
    // The experiment's dispatcher remains isolated from production submission semantics.
    cudmgkrnl::Runtime runtime_link_probe;
    if (runtime_link_probe.device_id() != 0)
      throw std::runtime_error("production Runtime static link probe failed");
    run_configuration(1);
    run_configuration(4);
    run_backpressure();
    std::puts(
        "PASS: separately compiled device entries dispatched through cooperative mapped ring");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
