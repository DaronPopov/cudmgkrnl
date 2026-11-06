#include "megakernel/runtime.hpp"
#include "megakernel/memory/device_allocation.hpp"
#include "runtime_probe.hpp"
#include "persistent_dispatcher.hpp"
#ifdef MEGAKERNEL_TESTING
#include "runtime_test_hooks.hpp"
#endif

#include <cuda/atomic>
#include <cuda_runtime_api.h>

#include <atomic>
#include <array>
#include <algorithm>
#include <cstdio>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <chrono>
#include <vector>

namespace megakernel {
namespace detail {
void launch_add_kernel(cudaStream_t, const float*, const float*, float*, std::size_t);
}
#ifdef MEGAKERNEL_TESTING
namespace testing = detail::testing;
#endif
namespace {
std::atomic<std::uint64_t> next_runtime_id{1};
constexpr std::size_t kMaxSubmissionCapacity = 1024;
constexpr std::size_t kMaxAddElements = static_cast<std::size_t>(0x7fffffffU) * 128U;

std::runtime_error cuda_failure(const char* operation, cudaError_t error) {
  return std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}
void check_cuda(const char* operation, cudaError_t error) {
  if (error != cudaSuccess) throw cuda_failure(operation, error);
}
std::uint32_t system_load(const std::uint32_t& value) {
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> ref(const_cast<std::uint32_t&>(value));
  return ref.load(cuda::memory_order_acquire);
}
void system_store(std::uint32_t& value, std::uint32_t desired) {
  cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> ref(value);
  ref.store(desired, cuda::memory_order_release);
}
std::unique_lock<std::mutex> lock_runtime_mutex(std::mutex& mutex) {
#ifdef MEGAKERNEL_TESTING
  if (mutex.try_lock()) return std::unique_lock<std::mutex>(mutex, std::adopt_lock);
  testing::note_mutex_contention();
  mutex.lock();
  return std::unique_lock<std::mutex>(mutex, std::adopt_lock);
#else
  return std::unique_lock<std::mutex>(mutex);
#endif
}
std::uint64_t new_runtime_id() {
  auto id = next_runtime_id.load(std::memory_order_relaxed);
  for (;;) {
    if (id == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("Runtime identity space exhausted");
    if (next_runtime_id.compare_exchange_weak(id, id + 1, std::memory_order_relaxed)) return id;
  }
}
void validate_arena_config(const ArenaConfig& config) {
  if (config.budget_bytes != 0 && config.release_threshold_bytes > config.budget_bytes)
    throw std::invalid_argument("Arena release threshold cannot exceed its finite logical budget");
}
std::size_t validate_workload_shape(const WorkloadDescriptor& workload) {
  if (workload.operation != WorkloadOperation::AddFloat)
    throw std::invalid_argument("Unsupported workload operation");
  if (workload.element_count == 0) throw std::invalid_argument("Workload element count must be nonzero");
  if (workload.element_count > std::numeric_limits<std::size_t>::max() / sizeof(float))
    throw std::overflow_error("Workload byte count overflow");
  if (workload.element_count > kMaxAddElements)
    throw std::out_of_range("Workload exceeds the bounded CUDA grid size");
  if (workload.input_a_access != AccessMode::Read || workload.input_b_access != AccessMode::Read ||
      workload.output_access != AccessMode::Write)
    throw std::invalid_argument("AddFloat requires Read, Read, Write access modes");
  if (!workload.input_a.valid() || !workload.input_b.valid() || !workload.output.valid())
    throw std::invalid_argument("Workload is missing a buffer handle");
  return workload.element_count * sizeof(float);
}
}

struct Runtime::Impl {
  enum class Status { vacant, allocating, live, retiring, exhausted };
  struct Slot {
    std::uint32_t generation = 1;
    Status status = Status::vacant;
    std::size_t size = 0;
    std::size_t in_flight = 0;
    memory::DeviceAllocation allocation;
  };
  struct SubmissionRecord {
    bool initialized = false;
    bool references_held = false;
    std::uint32_t generation = 1;
    SubmissionState status = SubmissionState::Submitted;
    WorkloadDescriptor workload{};
    std::array<BufferHandle, 3> references{};
    std::string error;
    std::uint32_t persistent_ticket = 0;
    bool persistent = false;
  };
  void release_references(SubmissionRecord& record) {
    if (!record.references_held) return;
    for (const auto handle : record.references) {
      auto& slot = slots[handle.slot_];
      if (slot.generation == handle.generation_ && slot.in_flight != 0) --slot.in_flight;
    }
    record.references_held = false;
  }
  std::string settle_submissions() {
    std::string first_failure;
    for (const auto index : queue) {
      auto& record = submissions[index];
      if (record.status == SubmissionState::Executing) record.status = SubmissionState::Completed;
      if (record.status == SubmissionState::Failed && first_failure.empty()) first_failure = record.error;
      release_references(record);
    }
    queue.clear();
    return first_failure;
  }
  void fail_executing(const char* error) {
    for (const auto index : queue) {
      auto& record = submissions[index];
      if (record.status == SubmissionState::Executing) {
        record.status = SubmissionState::Failed;
        record.error = error;
      }
    }
  }
  void reap_retired() {
    for (auto& slot : slots) {
      if (slot.status != Status::retiring || !slot.allocation.free_enqueued()) continue;
      slot.allocation.complete_free();
      slot.size = 0;
      if (slot.generation == std::numeric_limits<std::uint32_t>::max()) slot.status = Status::exhausted;
      else { ++slot.generation; slot.status = Status::vacant; }
    }
  }
  explicit Impl(RuntimeConfig value) : config(value), identity(new_runtime_id()) {}
  RuntimeConfig config;
  const std::uint64_t identity;
  cudaStream_t stream = nullptr;
  cudaMemPool_t pool = nullptr;
  std::atomic<bool> admitted = false;
  bool stopped = false;
  std::size_t logical_bytes = 0;
  std::size_t allocation_count = 0;
  std::vector<SubmissionRecord> submissions;
  std::vector<std::size_t> queue;
  mutable std::mutex mutex;
  std::vector<Slot> slots;
  DispatcherState dispatcher_state = DispatcherState::Inactive;
  detail::PersistentCommandRing* host_ring = nullptr;
  detail::PersistentCommandRing* device_ring = nullptr;
  std::uint64_t commands_published = 0;
  std::uint64_t commands_completed = 0;
  std::uint64_t kernel_launch_count = 0;

  void observe_persistent() {
    if (!host_ring) return;
    const auto completed = system_load(host_ring->completed);
    for (const auto index : queue) {
      auto& record = submissions[index];
      if (record.persistent && record.status == SubmissionState::Executing &&
          record.persistent_ticket <= completed) {
        record.status = SubmissionState::Completed;
        release_references(record);
        ++commands_completed;
      }
    }
    queue.erase(std::remove_if(queue.begin(), queue.end(), [&](std::size_t index) {
      return submissions[index].persistent &&
             submissions[index].status == SubmissionState::Completed;
    }), queue.end());
  }

  void require_memory_ops_available() const {
    if (dispatcher_state == DispatcherState::Starting || dispatcher_state == DispatcherState::Active ||
        dispatcher_state == DispatcherState::Draining || dispatcher_state == DispatcherState::Failed)
      throw std::logic_error("Memory operations require the persistent dispatcher to be stopped");
  }

  void drain_dispatcher() {
    if (!host_ring) {
      if (dispatcher_state == DispatcherState::Active || dispatcher_state == DispatcherState::Starting ||
          dispatcher_state == DispatcherState::Draining)
        throw std::logic_error("Persistent dispatcher state has no command ring");
      return;
    }
    dispatcher_state = DispatcherState::Draining;
#ifdef MEGAKERNEL_TESTING
    testing::checkpoint(testing::Point::DrainLocked);
#endif
    system_store(host_ring->stop, 1);
#ifdef MEGAKERNEL_TESTING
    testing::checkpoint(testing::Point::DrainStopPublished);
    if (testing::consume(testing::Fault::DrainTimeout)) {
      dispatcher_state = DispatcherState::Failed;
      throw std::runtime_error("Injected drain timeout; GPU resources retained");
    }
    if (testing::consume(testing::Fault::DrainQuery)) {
      dispatcher_state = DispatcherState::Failed;
      throw std::runtime_error("Injected stream query failure during drain; kernel exit unconfirmed");
    }
#endif
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (system_load(host_ring->kernel_state) != 2) {
      const auto query = cudaStreamQuery(stream);
      if (query != cudaSuccess && query != cudaErrorNotReady) {
        dispatcher_state = DispatcherState::Failed;
        throw cuda_failure("Persistent dispatcher stream query (kernel exit unconfirmed)", query);
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        dispatcher_state = DispatcherState::Failed;
        throw std::runtime_error("Timed out waiting for cooperative dispatcher drain; GPU resources retained");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    const auto sync = cudaStreamSynchronize(stream);
    if (sync != cudaSuccess) {
      dispatcher_state = DispatcherState::Failed;
      throw cuda_failure("Persistent dispatcher stream synchronization (kernel exit unconfirmed)", sync);
    }
    observe_persistent();
    const auto published = system_load(host_ring->published);
    const auto completed = system_load(host_ring->completed);
    if (published != completed) {
      dispatcher_state = DispatcherState::Failed;
      throw std::runtime_error("Persistent dispatcher exited with unsettled commands (published=" +
                               std::to_string(published) + ", completed=" +
                               std::to_string(completed) + ")");
    }
    if (queue.size() != 0) {
      dispatcher_state = DispatcherState::Failed;
      throw std::runtime_error("Persistent dispatcher drain left outstanding submissions");
    }
    check_cuda("Persistent command ring release", cudaFreeHost(host_ring));
    host_ring = nullptr;
    device_ring = nullptr;
    dispatcher_state = DispatcherState::Stopped;
  }
};

Runtime::Runtime(RuntimeConfig config) : impl_(new Impl(config)) {}

Runtime::~Runtime() noexcept {
  if (!impl_) return;
  try {
    shutdown();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "Runtime destructor cleanup failed: %s\n", error.what());
  }
  {
    std::lock_guard lock(impl_->mutex);
    if (impl_->host_ring) {
      std::fprintf(stderr, "Runtime destructor retaining CUDA resources because dispatcher exit was not confirmed\n");
      impl_ = nullptr;
      return;
    }
    bool has_allocations = false;
    for (const auto& slot : impl_->slots) has_allocations = has_allocations || slot.allocation.exists();
    if (impl_->stream || impl_->pool || has_allocations) {
      auto error = cudaSetDevice(impl_->config.device_id);
      if (error != cudaSuccess) {
        std::fprintf(stderr, "Runtime destructor could not select CUDA device: %s\n", cudaGetErrorString(error));
      } else {
        bool drained = true;
        if (impl_->stream) {
          error = cudaStreamSynchronize(impl_->stream);
          drained = error == cudaSuccess;
          if (!drained) std::fprintf(stderr, "Runtime destructor could not drain stream: %s\n", cudaGetErrorString(error));
        }
        if (drained) {
          bool all_enqueued = true;
          for (auto& slot : impl_->slots) {
            if (!slot.allocation.exists()) continue;
            try {
              if (!slot.allocation.free_enqueued()) slot.allocation.enqueue_free();
            } catch (const std::exception& failure) {
              all_enqueued = false;
              std::fprintf(stderr, "Runtime destructor could not enqueue pool allocation release: %s\n", failure.what());
            }
          }
          if (impl_->stream && all_enqueued) {
            error = cudaStreamSynchronize(impl_->stream);
            drained = error == cudaSuccess;
            if (!drained) std::fprintf(stderr, "Runtime destructor could not complete pool releases: %s\n", cudaGetErrorString(error));
            if (drained) for (auto& slot : impl_->slots) slot.allocation.complete_free();
          } else if (!all_enqueued) {
            drained = false;
          }
        }
        if (impl_->pool && drained) {
          error = cudaMemPoolDestroy(impl_->pool);
          if (error != cudaSuccess) std::fprintf(stderr, "Runtime destructor could not destroy CUDA pool: %s\n", cudaGetErrorString(error));
          else impl_->pool = nullptr;
        }
        if (impl_->stream && drained) {
          error = cudaStreamDestroy(impl_->stream);
          if (error != cudaSuccess) std::fprintf(stderr, "Runtime destructor could not destroy CUDA stream: %s\n", cudaGetErrorString(error));
          else impl_->stream = nullptr;
        }
      }
    }
  }
  delete impl_;
}

void Runtime::start() {
  std::lock_guard lock(impl_->mutex);
  if (impl_->admitted) throw std::logic_error("Runtime is already running");
  if (impl_->stopped) throw std::logic_error("Runtime cannot be restarted after shutdown");
  if (impl_->stream || impl_->pool) throw std::logic_error("Runtime has CUDA resources awaiting cleanup");
  if (impl_->config.submission_capacity == 0)
    throw std::invalid_argument("Submission capacity must be nonzero");
  if (impl_->config.submission_capacity > kMaxSubmissionCapacity)
    throw std::invalid_argument("Submission capacity exceeds the fixed runtime limit");
  if (impl_->submissions.empty()) {
    impl_->submissions.resize(impl_->config.submission_capacity);
    impl_->queue.reserve(impl_->config.submission_capacity);
  }
  validate_arena_config(impl_->config.arena);
  int count = 0;
  check_cuda("CUDA device discovery", cudaGetDeviceCount(&count));
  if (impl_->config.device_id < 0 || impl_->config.device_id >= count)
    throw std::out_of_range("Configured CUDA device id is unavailable");
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  int pools_supported = 0;
  check_cuda("CUDA memory pool capability query",
             cudaDeviceGetAttribute(&pools_supported, cudaDevAttrMemoryPoolsSupported,
                                   impl_->config.device_id));
  if (!pools_supported) throw std::runtime_error("Configured CUDA device does not support memory pools");

  cudaStream_t stream = nullptr;
  check_cuda("CUDA stream creation", cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  impl_->stream = stream;
  cudaMemPoolProps props{};
  props.allocType = cudaMemAllocationTypePinned;
  props.handleTypes = cudaMemHandleTypeNone;
  props.location.type = cudaMemLocationTypeDevice;
  props.location.id = impl_->config.device_id;
  check_cuda("CUDA memory pool creation", cudaMemPoolCreate(&impl_->pool, &props));
  auto threshold = impl_->config.arena.release_threshold_bytes;
  check_cuda("CUDA memory pool release threshold configuration",
             cudaMemPoolSetAttribute(impl_->pool, cudaMemPoolAttrReleaseThreshold, &threshold));
  impl_->admitted = true;
}

void Runtime::synchronize() {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->admitted || !impl_->stream) throw std::logic_error("Runtime synchronization requires Running state");
  impl_->require_memory_ops_available();
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  const auto completion = cudaStreamSynchronize(impl_->stream);
  if (completion != cudaSuccess) {
    impl_->fail_executing(cudaGetErrorString(completion));
    throw cuda_failure("CUDA stream synchronization", completion);
  }
  impl_->reap_retired();
  const auto submission_failure = impl_->settle_submissions();
  if (!submission_failure.empty()) throw std::runtime_error(submission_failure);
}

BufferHandle Runtime::allocate(std::size_t bytes) {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->admitted || !impl_->pool) throw std::logic_error("Allocation requires Running state and an arena");
  impl_->require_memory_ops_available();
  if (bytes == 0) throw std::invalid_argument("Zero-byte allocations are not supported");
  if (bytes > std::numeric_limits<std::size_t>::max() - impl_->logical_bytes)
    throw std::overflow_error("Arena logical allocation accounting overflow");
  const auto budget = impl_->config.arena.budget_bytes;
  if (budget != 0 && (impl_->logical_bytes > budget || bytes > budget - impl_->logical_bytes))
    throw std::bad_alloc();
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  std::size_t index = 0;
  while (index < impl_->slots.size() && impl_->slots[index].status != Impl::Status::vacant) ++index;
  if (index >= std::numeric_limits<std::uint32_t>::max()) throw std::overflow_error("Buffer slot space exhausted");
  if (index == impl_->slots.size()) impl_->slots.emplace_back();
  auto& slot = impl_->slots[index];
  slot.allocation.allocate(impl_->config.device_id, impl_->pool, impl_->stream, bytes);
  slot.size = bytes;
  slot.status = Impl::Status::allocating;
  impl_->logical_bytes += bytes;
  ++impl_->allocation_count;
  // Pool allocation is stream ordered; wait before making the new handle usable.
  check_cuda("CUDA pool allocation readiness", cudaStreamSynchronize(impl_->stream));
  impl_->reap_retired();
  slot.status = Impl::Status::live;
  return BufferHandle(static_cast<std::uint32_t>(index), slot.generation, impl_->identity);
}

void Runtime::release(BufferHandle handle) {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->admitted) throw std::logic_error("Release requires Running state");
  impl_->require_memory_ops_available();
  if (!handle.valid()) throw std::invalid_argument("Invalid buffer handle");
  if (handle.owner_ != impl_->identity) throw std::invalid_argument("Buffer belongs to another runtime");
  if (handle.slot_ >= impl_->slots.size()) throw std::out_of_range("Unknown buffer slot");
  auto& slot = impl_->slots[handle.slot_];
  if (slot.status != Impl::Status::live || slot.generation != handle.generation_)
    throw std::logic_error("Stale, pending, or retired buffer handle");
  if (slot.in_flight != 0) throw std::logic_error("Buffer is referenced by an outstanding submission");
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  check_cuda("CUDA stream drain before release", cudaStreamSynchronize(impl_->stream));
  impl_->reap_retired();
  slot.allocation.enqueue_free();
  slot.status = Impl::Status::retiring;
  impl_->logical_bytes -= slot.size;
  --impl_->allocation_count;
}

void Runtime::upload(BufferHandle handle, const void* source, std::size_t bytes) {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->admitted) throw std::logic_error("Upload requires Running state");
  impl_->require_memory_ops_available();
  if (!handle.valid()) throw std::invalid_argument("Invalid buffer handle");
  if (handle.owner_ != impl_->identity) throw std::invalid_argument("Buffer belongs to another runtime");
  if (handle.slot_ >= impl_->slots.size()) throw std::out_of_range("Unknown buffer slot");
  auto& slot = impl_->slots[handle.slot_];
  if (slot.status != Impl::Status::live || slot.generation != handle.generation_)
    throw std::logic_error("Stale, pending, or retired buffer handle");
  if (bytes > slot.size) throw std::out_of_range("Upload exceeds buffer size");
  if (bytes && !source) throw std::invalid_argument("Upload source is null");
  if (!bytes) return;
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  check_cuda("CUDA stream drain before upload", cudaStreamSynchronize(impl_->stream));
  impl_->reap_retired();
  check_cuda("CUDA upload", cudaMemcpy(slot.allocation.data(), source, bytes, cudaMemcpyHostToDevice));
}

void Runtime::download(BufferHandle handle, void* destination, std::size_t bytes) {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->admitted) throw std::logic_error("Download requires Running state");
  impl_->require_memory_ops_available();
  if (!handle.valid()) throw std::invalid_argument("Invalid buffer handle");
  if (handle.owner_ != impl_->identity) throw std::invalid_argument("Buffer belongs to another runtime");
  if (handle.slot_ >= impl_->slots.size()) throw std::out_of_range("Unknown buffer slot");
  auto& slot = impl_->slots[handle.slot_];
  if (slot.status != Impl::Status::live || slot.generation != handle.generation_)
    throw std::logic_error("Stale, pending, or retired buffer handle");
  if (bytes > slot.size) throw std::out_of_range("Download exceeds buffer size");
  if (bytes && !destination) throw std::invalid_argument("Download destination is null");
  if (!bytes) return;
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  check_cuda("CUDA stream drain before download", cudaStreamSynchronize(impl_->stream));
  impl_->reap_retired();
  check_cuda("CUDA download", cudaMemcpy(destination, slot.allocation.data(), bytes, cudaMemcpyDeviceToHost));
}

SubmissionHandle Runtime::submit(const WorkloadDescriptor& workload) {
  const auto required_bytes = validate_workload_shape(workload);
  auto lock = lock_runtime_mutex(impl_->mutex);
#ifdef MEGAKERNEL_TESTING
  testing::checkpoint(testing::Point::SubmitLocked);
#endif
  if (!impl_->admitted) throw std::logic_error("Workload submission requires Running state");
  if (impl_->dispatcher_state == DispatcherState::Starting ||
      impl_->dispatcher_state == DispatcherState::Draining ||
      impl_->dispatcher_state == DispatcherState::Failed)
    throw std::logic_error("Persistent dispatcher is not accepting submissions");
  const bool persistent = impl_->dispatcher_state == DispatcherState::Active;
  if (impl_->queue.size() >= impl_->config.submission_capacity)
    throw std::length_error("Workload submission queue is full");
  if (persistent && system_load(impl_->host_ring->published) ==
                        std::numeric_limits<std::uint32_t>::max())
    throw std::overflow_error("Persistent command sequence exhausted; drain and reactivate dispatcher");

  auto lookup = [&](std::uint32_t index, std::uint32_t generation, std::uint64_t owner)
      -> Impl::Slot& {
    if (owner != impl_->identity) throw std::invalid_argument("Workload buffer belongs to another runtime");
    if (index >= impl_->slots.size()) throw std::out_of_range("Unknown workload buffer slot");
    auto& slot = impl_->slots[index];
    if (slot.status != Impl::Status::live || slot.generation != generation ||
        !slot.allocation.exists() || slot.allocation.free_enqueued())
      throw std::logic_error("Workload references a stale or unavailable buffer");
    if (slot.size < required_bytes) throw std::out_of_range("Workload exceeds buffer size");
    if (slot.in_flight == std::numeric_limits<std::size_t>::max())
      throw std::overflow_error("Buffer submission reference count overflow");
    return slot;
  };
  if (workload.output.owner_ != impl_->identity || workload.input_a.owner_ != impl_->identity ||
      workload.input_b.owner_ != impl_->identity)
    throw std::invalid_argument("Workload contains a foreign-runtime buffer");
  if ((workload.output.slot_ == workload.input_a.slot_ &&
       workload.output.generation_ == workload.input_a.generation_) ||
      (workload.output.slot_ == workload.input_b.slot_ &&
       workload.output.generation_ == workload.input_b.generation_))
    throw std::invalid_argument("AddFloat output must not alias an input");
  auto& input_a = lookup(workload.input_a.slot_, workload.input_a.generation_, workload.input_a.owner_);
  auto& input_b = lookup(workload.input_b.slot_, workload.input_b.generation_, workload.input_b.owner_);
  auto& output = lookup(workload.output.slot_, workload.output.generation_, workload.output.owner_);
  if (workload.input_a.slot_ == workload.input_b.slot_ &&
      workload.input_a.generation_ == workload.input_b.generation_ &&
      input_a.in_flight > std::numeric_limits<std::size_t>::max() - 2)
    throw std::overflow_error("Buffer submission reference count overflow");
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));

  std::size_t record_index = impl_->submissions.size();
  for (std::size_t i = 0; i < impl_->submissions.size(); ++i) {
    const auto& record = impl_->submissions[i];
    const bool reusable = !record.initialized ||
        ((record.status == SubmissionState::Completed || record.status == SubmissionState::Failed ||
          record.status == SubmissionState::Cancelled) && !record.references_held);
    if (reusable && (!record.initialized || record.generation != std::numeric_limits<std::uint32_t>::max())) {
      record_index = i;
      break;
    }
  }
  if (record_index == impl_->submissions.size()) throw std::length_error("No submission record is reusable");
  auto& record = impl_->submissions[record_index];
  if (record.initialized) ++record.generation;
  record.initialized = true;
  record.references_held = true;
  record.status = SubmissionState::Submitted;
  record.workload = workload;
  record.references = {workload.input_a, workload.input_b, workload.output};
  record.error.clear();
  record.persistent = persistent;
  record.persistent_ticket = 0;
  ++input_a.in_flight;
  ++input_b.in_flight;
  ++output.in_flight;
  record.status = SubmissionState::Admitted;
  impl_->queue.push_back(record_index);

  auto& a = impl_->slots[workload.input_a.slot_];
  auto& b = impl_->slots[workload.input_b.slot_];
  auto& out = impl_->slots[workload.output.slot_];
  record.status = SubmissionState::Executing;
  if (persistent) {
    const auto ticket = system_load(impl_->host_ring->published) + 1;
    const auto slot_index = (ticket - 1) % impl_->host_ring->capacity;
    impl_->host_ring->commands[slot_index] = {
        static_cast<const float*>(a.allocation.data()),
        static_cast<const float*>(b.allocation.data()),
        static_cast<float*>(out.allocation.data()), workload.element_count};
    record.persistent_ticket = ticket;
    system_store(impl_->host_ring->published, ticket);
    ++impl_->commands_published;
  } else {
    detail::launch_add_kernel(impl_->stream, static_cast<const float*>(a.allocation.data()),
                              static_cast<const float*>(b.allocation.data()),
                              static_cast<float*>(out.allocation.data()), workload.element_count);
    const auto launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess) {
      record.status = SubmissionState::Failed;
      record.error = cudaGetErrorString(launch_error);
    }
  }
  return SubmissionHandle(static_cast<std::uint32_t>(record_index), record.generation, impl_->identity);
}

SubmissionState Runtime::status(SubmissionHandle handle) const {
  std::lock_guard lock(impl_->mutex);
  const_cast<Impl*>(impl_)->observe_persistent();
  if (!handle.valid()) throw std::invalid_argument("Invalid submission handle");
  if (handle.owner_ != impl_->identity) throw std::invalid_argument("Submission belongs to another runtime");
  if (handle.slot_ >= impl_->submissions.size()) throw std::out_of_range("Unknown submission slot");
  const auto& record = impl_->submissions[handle.slot_];
  if (!record.initialized || record.generation != handle.generation_)
    throw std::logic_error("Stale submission handle");
  return record.status;
}

void Runtime::wait(SubmissionHandle handle) {
  auto lock = lock_runtime_mutex(impl_->mutex);
#ifdef MEGAKERNEL_TESTING
  testing::checkpoint(testing::Point::WaitLocked);
#endif
  if (!handle.valid()) throw std::invalid_argument("Invalid submission handle");
  if (handle.owner_ != impl_->identity) throw std::invalid_argument("Submission belongs to another runtime");
  if (handle.slot_ >= impl_->submissions.size()) throw std::out_of_range("Unknown submission slot");
  auto& requested = impl_->submissions[handle.slot_];
  if (!requested.initialized || requested.generation != handle.generation_)
    throw std::logic_error("Stale submission handle");
#ifdef MEGAKERNEL_TESTING
  if (requested.persistent && requested.status == SubmissionState::Executing &&
      testing::consume(testing::Fault::WaitQuery)) {
    impl_->dispatcher_state = DispatcherState::Failed;
    throw std::runtime_error("Injected stream query failure during wait; completion unconfirmed");
  }
#endif
  impl_->observe_persistent();
  if (requested.status == SubmissionState::Completed) return;
  if (requested.status == SubmissionState::Cancelled)
    throw std::logic_error("Submission was cancelled during shutdown");
  if (!requested.references_held && requested.status == SubmissionState::Failed)
    throw std::runtime_error(requested.error);
  if (!impl_->stream) throw std::logic_error("Submission has no live runtime stream");

  if (requested.persistent) {
    check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (requested.status == SubmissionState::Executing) {
      impl_->observe_persistent();
      if (requested.status != SubmissionState::Executing) break;
      const auto query = cudaStreamQuery(impl_->stream);
      if (query != cudaSuccess && query != cudaErrorNotReady) {
        impl_->dispatcher_state = DispatcherState::Failed;
        throw cuda_failure("Persistent workload stream query (completion unconfirmed)", query);
      }
      if (std::chrono::steady_clock::now() >= deadline)
        throw std::runtime_error("Timed out waiting for persistent command completion; resources remain pinned");
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    if (requested.status == SubmissionState::Failed) throw std::runtime_error(requested.error);
    return;
  }

  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  const auto completion = cudaStreamSynchronize(impl_->stream);
  if (completion != cudaSuccess) {
    impl_->fail_executing(cudaGetErrorString(completion));
    throw cuda_failure("CUDA workload completion", completion);
  }
  const auto failed = impl_->settle_submissions();
  if (requested.status == SubmissionState::Failed) throw std::runtime_error(requested.error);
  if (!failed.empty()) throw std::runtime_error(failed);
}

void Runtime::activate_persistent_dispatcher() {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->admitted || !impl_->stream)
    throw std::logic_error("Persistent dispatcher activation requires Running state");
  if (impl_->host_ring || impl_->dispatcher_state == DispatcherState::Active ||
      impl_->dispatcher_state == DispatcherState::Starting ||
      impl_->dispatcher_state == DispatcherState::Draining ||
      impl_->dispatcher_state == DispatcherState::Failed)
    throw std::logic_error("Persistent dispatcher is already active or awaiting cleanup");
  if (!impl_->queue.empty())
    throw std::logic_error("Persistent dispatcher activation requires all submissions to be settled");
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  int mapping_supported = 0;
  check_cuda("Mapped host memory capability query",
             cudaDeviceGetAttribute(&mapping_supported, cudaDevAttrCanMapHostMemory,
                                   impl_->config.device_id));
  if (!mapping_supported)
    throw std::runtime_error("Persistent dispatcher requires mapped host memory support");
  check_cuda("CUDA stream drain before dispatcher activation", cudaStreamSynchronize(impl_->stream));
  const auto failure = impl_->settle_submissions();
  if (!failure.empty()) throw std::runtime_error(failure);

  impl_->dispatcher_state = DispatcherState::Starting;
  void* host_memory = nullptr;
  bool launch_attempted = false;
  try {
#ifdef MEGAKERNEL_TESTING
    if (testing::consume(testing::Fault::HostAlloc))
      throw std::runtime_error("Injected mapped host allocation failure");
#endif
    check_cuda("Persistent command ring allocation", cudaHostAlloc(
        &host_memory, sizeof(detail::PersistentCommandRing), cudaHostAllocMapped | cudaHostAllocPortable));
    impl_->host_ring = new (host_memory) detail::PersistentCommandRing{};
    impl_->host_ring->capacity = static_cast<std::uint32_t>(impl_->config.submission_capacity);
    void* device_memory = nullptr;
#ifdef MEGAKERNEL_TESTING
    if (testing::consume(testing::Fault::DeviceMap))
      throw std::runtime_error("Injected mapped device pointer failure");
#endif
    check_cuda("Persistent command ring device mapping", cudaHostGetDevicePointer(
        &device_memory, host_memory, 0));
    impl_->device_ring = static_cast<detail::PersistentCommandRing*>(device_memory);
#ifdef MEGAKERNEL_TESTING
    if (testing::consume(testing::Fault::HoldExitOnLaunch))
      system_store(impl_->host_ring->test_hold_exit, 1);
#endif
    launch_attempted = true;
#ifdef MEGAKERNEL_TESTING
    if (testing::consume(testing::Fault::LaunchBeforeExecution))
      throw std::runtime_error("Injected launch rejection before kernel execution");
#endif
    detail::launch_persistent_dispatcher(impl_->device_ring, impl_->stream);
    check_cuda("Persistent dispatcher kernel launch", cudaGetLastError());
    ++impl_->kernel_launch_count;

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
#ifdef MEGAKERNEL_TESTING
    if (testing::consume(testing::Fault::StartupTimeout))
      throw std::runtime_error("Injected startup confirmation timeout; GPU resources retained");
    if (testing::consume(testing::Fault::StartupQuery))
      throw std::runtime_error("Injected startup stream query failure; kernel exit unconfirmed");
#endif
    while (system_load(impl_->host_ring->kernel_state) != 1) {
      const auto query = cudaStreamQuery(impl_->stream);
      if (query != cudaSuccess && query != cudaErrorNotReady)
        throw cuda_failure("Persistent dispatcher startup", query);
      if (std::chrono::steady_clock::now() >= deadline)
        throw std::runtime_error("Timed out waiting for persistent dispatcher startup");
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    impl_->dispatcher_state = DispatcherState::Active;
  } catch (...) {
    impl_->dispatcher_state = DispatcherState::Failed;
    if (launch_attempted) {
      // A timeout or launch error is not proof the device stopped using this mapping.
      if (impl_->host_ring) system_store(impl_->host_ring->stop, 1);
    } else {
      if (impl_->host_ring) {
        const auto freed = cudaFreeHost(impl_->host_ring);
        if (freed == cudaSuccess) impl_->host_ring = nullptr;
      }
      impl_->device_ring = nullptr;
      if (!impl_->host_ring) impl_->dispatcher_state = DispatcherState::Stopped;
    }
    throw;
  }
}

void Runtime::drain_persistent_dispatcher() {
  auto lock = lock_runtime_mutex(impl_->mutex);
  if (impl_->dispatcher_state == DispatcherState::Inactive ||
      impl_->dispatcher_state == DispatcherState::Stopped)
    return;
  if (!impl_->stream) throw std::logic_error("Persistent dispatcher has no runtime stream");
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
#ifdef MEGAKERNEL_TESTING
  testing::checkpoint(testing::Point::DrainLocked);
#endif
  // A previous timeout/query error is not evidence that the kernel stopped.
  // Synchronization is the recovery proof; only then may drain inspect and free the ring.
  if (impl_->dispatcher_state == DispatcherState::Failed && impl_->host_ring) {
    // Failed may originate from a waiter query error while the kernel is still
    // waiting for commands. Close it cooperatively before waiting for stream exit.
    system_store(impl_->host_ring->stop, 1);
#ifdef MEGAKERNEL_TESTING
    if (testing::consume(testing::Fault::RecoverySync))
      throw std::runtime_error("Injected recovery synchronization failure; kernel exit unconfirmed");
#endif
    const auto sync = cudaStreamSynchronize(impl_->stream);
    if (sync != cudaSuccess)
      throw cuda_failure("Persistent dispatcher recovery synchronization (kernel exit unconfirmed)", sync);
    impl_->observe_persistent();
    if (system_load(impl_->host_ring->kernel_state) != 2) {
      // A rejected launch can leave state zero; a successful stream sync proves no work remains.
      const auto published = system_load(impl_->host_ring->published);
      const auto completed = system_load(impl_->host_ring->completed);
      if (published != completed || !impl_->queue.empty()) {
        impl_->dispatcher_state = DispatcherState::Failed;
        throw std::runtime_error("Dispatcher stream retired without settling published commands");
      }
      check_cuda("Persistent command ring release", cudaFreeHost(impl_->host_ring));
      impl_->host_ring = nullptr;
      impl_->device_ring = nullptr;
      impl_->dispatcher_state = DispatcherState::Stopped;
      return;
    }
  }
  impl_->drain_dispatcher();
}

DispatcherStats Runtime::dispatcher_stats() const {
  std::lock_guard lock(impl_->mutex);
  const_cast<Impl*>(impl_)->observe_persistent();
  DispatcherStats result{};
  result.state = impl_->dispatcher_state;
  result.commands_published = impl_->commands_published;
  result.commands_completed = impl_->commands_completed;
  result.kernel_launch_count = impl_->kernel_launch_count;
  result.outstanding_commands = static_cast<std::size_t>(std::count_if(
      impl_->queue.begin(), impl_->queue.end(), [&](std::size_t index) {
        return impl_->submissions[index].persistent &&
               impl_->submissions[index].status == SubmissionState::Executing;
      }));
  return result;
}

ArenaStats Runtime::arena_stats() const {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->admitted || !impl_->pool) throw std::logic_error("Arena statistics require Running state");
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  ArenaStats result{};
  check_cuda("CUDA pool reserved current query", cudaMemPoolGetAttribute(impl_->pool, cudaMemPoolAttrReservedMemCurrent, &result.reserved_current_bytes));
  check_cuda("CUDA pool reserved high watermark query", cudaMemPoolGetAttribute(impl_->pool, cudaMemPoolAttrReservedMemHigh, &result.reserved_high_bytes));
  check_cuda("CUDA pool used current query", cudaMemPoolGetAttribute(impl_->pool, cudaMemPoolAttrUsedMemCurrent, &result.used_current_bytes));
  check_cuda("CUDA pool used high watermark query", cudaMemPoolGetAttribute(impl_->pool, cudaMemPoolAttrUsedMemHigh, &result.used_high_bytes));
  result.logical_live_bytes = impl_->logical_bytes;
  result.logical_budget_bytes = impl_->config.arena.budget_bytes;
  result.live_allocation_count = impl_->allocation_count;
  return result;
}

void Runtime::shutdown() {
  auto lock = lock_runtime_mutex(impl_->mutex);
  if (impl_->stopped) return;
  impl_->admitted = false;
  if (!impl_->stream) {
    if (impl_->pool) {
      check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
      check_cuda("CUDA memory pool destruction", cudaMemPoolDestroy(impl_->pool));
      impl_->pool = nullptr;
    }
    impl_->stopped = true;
    return;
  }
  check_cuda("CUDA device selection", cudaSetDevice(impl_->config.device_id));
  if (impl_->host_ring) {
    if (impl_->dispatcher_state == DispatcherState::Failed) {
      system_store(impl_->host_ring->stop, 1);
#ifdef MEGAKERNEL_TESTING
      if (testing::consume(testing::Fault::RecoverySync))
        throw std::runtime_error("Injected shutdown recovery synchronization failure; kernel exit unconfirmed");
#endif
      const auto recovery = cudaStreamSynchronize(impl_->stream);
      if (recovery != cudaSuccess)
        throw cuda_failure("Persistent dispatcher shutdown recovery (kernel exit unconfirmed)", recovery);
      impl_->observe_persistent();
      if (system_load(impl_->host_ring->kernel_state) != 2) {
        const auto published = system_load(impl_->host_ring->published);
        const auto completed = system_load(impl_->host_ring->completed);
        if (published != completed || !impl_->queue.empty())
          throw std::runtime_error("Dispatcher shutdown recovery found unsettled published commands");
        check_cuda("Persistent command ring release", cudaFreeHost(impl_->host_ring));
        impl_->host_ring = nullptr;
        impl_->device_ring = nullptr;
        impl_->dispatcher_state = DispatcherState::Stopped;
      }
    }
    if (impl_->host_ring) impl_->drain_dispatcher();
  }
  const auto completion = cudaStreamSynchronize(impl_->stream);
  if (completion != cudaSuccess) {
    impl_->fail_executing(cudaGetErrorString(completion));
    throw cuda_failure("CUDA stream drain", completion);
  }
  for (const auto index : impl_->queue) {
    auto& record = impl_->submissions[index];
    if (record.status == SubmissionState::Admitted) record.status = SubmissionState::Cancelled;
    if (record.status == SubmissionState::Executing) record.status = SubmissionState::Completed;
    impl_->release_references(record);
  }
  impl_->queue.clear();
  impl_->reap_retired();
  for (auto& slot : impl_->slots) {
    if (!slot.allocation.exists() || slot.allocation.free_enqueued()) continue;
    slot.allocation.enqueue_free();
    slot.status = Impl::Status::retiring;
  }
  check_cuda("CUDA pool allocation release drain", cudaStreamSynchronize(impl_->stream));
  for (auto& slot : impl_->slots) {
    if (!slot.allocation.exists()) continue;
    slot.allocation.complete_free();
    slot.size = 0;
    slot.status = Impl::Status::exhausted;
  }
  impl_->logical_bytes = 0;
  impl_->allocation_count = 0;
  if (impl_->pool) {
    check_cuda("CUDA memory pool destruction", cudaMemPoolDestroy(impl_->pool));
    impl_->pool = nullptr;
  }
  check_cuda("CUDA stream release", cudaStreamDestroy(impl_->stream));
  impl_->stream = nullptr;
  impl_->stopped = true;
}

bool Runtime::is_running() const noexcept { return impl_->admitted; }
int Runtime::device_id() const noexcept { return impl_->config.device_id; }

namespace detail {
void launch_probe_kernel(cudaStream_t, const float*, float*, std::size_t);
void launch_runtime_buffer_probe(Runtime& runtime, BufferHandle input, BufferHandle output,
                                 std::size_t count) {
  std::lock_guard lock(runtime.impl_->mutex);
  if (!runtime.impl_->admitted || !runtime.impl_->stream)
    throw std::logic_error("Runtime probe requires Running state");
  runtime.impl_->require_memory_ops_available();
  auto find = [&](std::uint32_t index, std::uint32_t generation, std::uint64_t owner)
      -> Runtime::Impl::Slot& {
    if (owner != runtime.impl_->identity) throw std::invalid_argument("Buffer belongs to another runtime");
    if (index >= runtime.impl_->slots.size()) throw std::out_of_range("Unknown buffer slot");
    auto& slot = runtime.impl_->slots[index];
    if (slot.status != Runtime::Impl::Status::live || slot.generation != generation)
      throw std::logic_error("Stale or retired buffer handle");
    return slot;
  };
  if (!input.valid() || !output.valid()) throw std::invalid_argument("Invalid buffer handle");
  auto& in = find(input.slot_, input.generation_, input.owner_);
  auto& out = find(output.slot_, output.generation_, output.owner_);
  if (count > in.size / sizeof(float) || count > out.size / sizeof(float))
    throw std::out_of_range("Probe exceeds buffer size");
  check_cuda("CUDA device selection", cudaSetDevice(runtime.impl_->config.device_id));
  launch_probe_kernel(runtime.impl_->stream, static_cast<const float*>(in.allocation.data()),
                      static_cast<float*>(out.allocation.data()), count);
  check_cuda("Runtime probe kernel launch", cudaGetLastError());
}
#ifdef MEGAKERNEL_TESTING
namespace testing {
void hold_kernel_exit(Runtime& runtime) {
  auto* ring = runtime.impl_->host_ring;
  if (!ring) throw std::logic_error("Test exit hold requires an active dispatcher");
  system_store(ring->test_release_exit, 0);
  system_store(ring->test_hold_exit, 1);
}
void release_kernel_exit(Runtime& runtime) {
  auto* ring = runtime.impl_->host_ring;
  if (!ring) throw std::logic_error("Test exit release requires a retained dispatcher ring");
  system_store(ring->test_release_exit, 1);
  system_store(ring->test_hold_exit, 0);
}
bool wait_for_kernel_exit_hold(Runtime& runtime, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  auto* ring = runtime.impl_->host_ring;
  while (ring && system_load(ring->test_exit_waiting) == 0) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  return ring != nullptr;
}
void hold_kernel_command(Runtime& runtime) {
  auto* ring = runtime.impl_->host_ring;
  if (!ring) throw std::logic_error("Test command hold requires an active dispatcher");
  system_store(ring->test_release_command, 0);
  system_store(ring->test_hold_command, 1);
}
void release_kernel_command(Runtime& runtime) {
  auto* ring = runtime.impl_->host_ring;
  if (!ring) throw std::logic_error("Test command release requires a retained dispatcher ring");
  system_store(ring->test_release_command, 1);
  system_store(ring->test_hold_command, 0);
}
bool wait_for_kernel_command_hold(Runtime& runtime, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  auto* ring = runtime.impl_->host_ring;
  while (ring && system_load(ring->test_command_waiting) == 0) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  return ring != nullptr;
}
}  // namespace testing
#endif
}  // namespace detail
}  // namespace megakernel
