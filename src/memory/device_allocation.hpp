#pragma once

#include <cstddef>

#include <cuda_runtime_api.h>

namespace cudmgkrnl {
class Runtime;
class BufferHandle;
} // namespace cudmgkrnl
namespace cudmgkrnl::detail {
void launch_runtime_buffer_probe(Runtime &, BufferHandle, BufferHandle, std::size_t);
}
namespace cudmgkrnl::memory {

// Runtime-only owner for one stream-ordered pool allocation.
class DeviceAllocation {
public:
  DeviceAllocation() noexcept = default;
  ~DeviceAllocation() noexcept;
  DeviceAllocation(const DeviceAllocation &) = delete;
  DeviceAllocation &operator=(const DeviceAllocation &) = delete;
  DeviceAllocation(DeviceAllocation &&other) noexcept;
  DeviceAllocation &operator=(DeviceAllocation &&) = delete;

  [[nodiscard]] std::size_t size() const noexcept {
    return size_;
  }
  [[nodiscard]] bool exists() const noexcept {
    return pointer_ != nullptr;
  }
  [[nodiscard]] bool free_enqueued() const noexcept {
    return free_enqueued_;
  }
  void enqueue_free();
  void complete_free() noexcept;

private:
  friend class ::cudmgkrnl::Runtime;
  friend void ::cudmgkrnl::detail::launch_runtime_buffer_probe(::cudmgkrnl::Runtime &,
                                                               ::cudmgkrnl::BufferHandle,
                                                               ::cudmgkrnl::BufferHandle,
                                                               std::size_t);
  void allocate(int device_id, cudaMemPool_t pool, cudaStream_t stream, std::size_t bytes);
  [[nodiscard]] void *data() const noexcept {
    return pointer_;
  }
  int device_id_ = -1;
  cudaMemPool_t pool_ = nullptr;
  cudaStream_t stream_ = nullptr;
  void *pointer_ = nullptr;
  std::size_t size_ = 0;
  bool free_enqueued_ = false;
};

} // namespace cudmgkrnl::memory
