#include "megakernel/memory/device_allocation.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace megakernel::memory {
namespace {
void check(const char* operation, cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}
}

void DeviceAllocation::allocate(int device_id, cudaMemPool_t pool, cudaStream_t stream,
                                std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("Device allocation size must be nonzero");
  if (pointer_) throw std::logic_error("Device allocation is already live");
  check("CUDA device selection", cudaSetDevice(device_id));
  void* pointer = nullptr;
  const auto result = cudaMallocFromPoolAsync(&pointer, bytes, pool, stream);
  if (result != cudaSuccess) {
    if (pointer) {
      const auto release = cudaFreeAsync(pointer, stream);
      if (release == cudaSuccess) {
        const auto drain = cudaStreamSynchronize(stream);
        if (drain != cudaSuccess)
          throw std::runtime_error(std::string("CUDA pool allocation failed and cleanup drain failed: ") +
                                   cudaGetErrorString(drain));
      } else {
        throw std::runtime_error(std::string("CUDA pool allocation failed and cleanup enqueue failed: ") +
                                 cudaGetErrorString(release));
      }
    }
    check("CUDA pool allocation", result);
  }
  device_id_ = device_id;
  pool_ = pool;
  stream_ = stream;
  pointer_ = pointer;
  size_ = bytes;
  free_enqueued_ = false;
}

DeviceAllocation::~DeviceAllocation() noexcept {
  if (!pointer_) return;
  auto error = cudaSetDevice(device_id_);
  if (error == cudaSuccess && !free_enqueued_) {
    error = cudaFreeAsync(pointer_, stream_);
    if (error == cudaSuccess) free_enqueued_ = true;
  }
  if (error == cudaSuccess) error = cudaStreamSynchronize(stream_);
  if (error == cudaSuccess) return;
  std::fprintf(stderr, "DeviceAllocation destructor could not reclaim pool allocation: %s\n",
               cudaGetErrorString(error));
}

DeviceAllocation::DeviceAllocation(DeviceAllocation&& other) noexcept
    : device_id_(std::exchange(other.device_id_, -1)),
      pool_(std::exchange(other.pool_, nullptr)),
      stream_(std::exchange(other.stream_, nullptr)),
      pointer_(std::exchange(other.pointer_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      free_enqueued_(std::exchange(other.free_enqueued_, false)) {}

void DeviceAllocation::enqueue_free() {
  if (!pointer_ || free_enqueued_) return;
  check("CUDA device selection", cudaSetDevice(device_id_));
  check("CUDA stream-ordered allocation release", cudaFreeAsync(pointer_, stream_));
  free_enqueued_ = true;
}

void DeviceAllocation::complete_free() noexcept {
  pointer_ = nullptr;
  pool_ = nullptr;
  stream_ = nullptr;
  size_ = 0;
  device_id_ = -1;
  free_enqueued_ = false;
}
}  // namespace megakernel::memory
