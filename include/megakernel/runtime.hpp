#pragma once

#include <cstddef>
#include <cstdint>
#ifdef MEGAKERNEL_TESTING
#include <chrono>
#endif

namespace megakernel {

class Runtime;
class BufferHandle;
namespace detail {
void launch_runtime_buffer_probe(Runtime& runtime, BufferHandle input, BufferHandle output,
                                 std::size_t count);
#ifdef MEGAKERNEL_TESTING
namespace testing {
void hold_kernel_exit(Runtime& runtime);
void release_kernel_exit(Runtime& runtime);
bool wait_for_kernel_exit_hold(Runtime& runtime, std::chrono::milliseconds timeout);
void hold_kernel_command(Runtime& runtime);
void release_kernel_command(Runtime& runtime);
bool wait_for_kernel_command_hold(Runtime& runtime, std::chrono::milliseconds timeout);
void clear_mutex_contention();
void note_mutex_contention();
bool wait_for_mutex_contention(std::chrono::milliseconds timeout);
}
#endif
}

struct ArenaConfig {
  std::size_t budget_bytes = 0;
  std::uint64_t release_threshold_bytes = 0;
};

struct RuntimeConfig {
  int device_id = 0;
  ArenaConfig arena{};
  std::size_t submission_capacity = 16;
};

struct ArenaStats {
  std::uint64_t reserved_current_bytes = 0;
  std::uint64_t reserved_high_bytes = 0;
  std::uint64_t used_current_bytes = 0;
  std::uint64_t used_high_bytes = 0;
  std::size_t logical_live_bytes = 0;
  std::size_t logical_budget_bytes = 0;
  std::size_t live_allocation_count = 0;
};

class BufferHandle {
 public:
  constexpr BufferHandle() noexcept = default;
  [[nodiscard]] constexpr bool valid() const noexcept { return generation_ != 0; }

 private:
  friend class Runtime;
  friend void detail::launch_runtime_buffer_probe(Runtime&, BufferHandle, BufferHandle, std::size_t);
  constexpr BufferHandle(std::uint32_t slot, std::uint32_t generation,
                         std::uint64_t owner) noexcept
      : slot_(slot), generation_(generation), owner_(owner) {}
  std::uint32_t slot_ = 0;
  std::uint32_t generation_ = 0;
  std::uint64_t owner_ = 0;
};

enum class AccessMode : std::uint8_t { Read = 1, Write = 2, ReadWrite = 3 };
enum class WorkloadOperation : std::uint8_t { AddFloat = 1 };

struct WorkloadDescriptor {
  WorkloadOperation operation = static_cast<WorkloadOperation>(0);
  BufferHandle input_a{};
  BufferHandle input_b{};
  BufferHandle output{};
  std::size_t element_count = 0;
  AccessMode input_a_access = AccessMode::Read;
  AccessMode input_b_access = AccessMode::Read;
  AccessMode output_access = AccessMode::Write;
};

class SubmissionHandle {
 public:
  constexpr SubmissionHandle() noexcept = default;
  [[nodiscard]] constexpr bool valid() const noexcept { return generation_ != 0; }

 private:
  friend class Runtime;
  constexpr SubmissionHandle(std::uint32_t slot, std::uint32_t generation,
                             std::uint64_t owner) noexcept
      : slot_(slot), generation_(generation), owner_(owner) {}
  std::uint32_t slot_ = 0;
  std::uint32_t generation_ = 0;
  std::uint64_t owner_ = 0;
};

enum class SubmissionState : std::uint8_t {
  Submitted,
  Admitted,
  Executing,
  Completed,
  Failed,
  Cancelled
};

enum class DispatcherState : std::uint8_t { Inactive, Starting, Active, Draining, Stopped, Failed };

struct DispatcherStats {
  DispatcherState state = DispatcherState::Inactive;
  std::uint64_t commands_published = 0;
  std::uint64_t commands_completed = 0;
  std::uint64_t kernel_launch_count = 0;
  std::size_t outstanding_commands = 0;
};

class Runtime {
 public:
  explicit Runtime(RuntimeConfig config = {});
  ~Runtime() noexcept;

  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;
  Runtime(Runtime&&) = delete;
  Runtime& operator=(Runtime&&) = delete;

  void start();
  void synchronize();
  void shutdown();

  [[nodiscard]] BufferHandle allocate(std::size_t bytes);
  [[nodiscard]] ArenaStats arena_stats() const;
  void release(BufferHandle handle);
  void upload(BufferHandle handle, const void* source, std::size_t bytes);
  void download(BufferHandle handle, void* destination, std::size_t bytes);

  [[nodiscard]] SubmissionHandle submit(const WorkloadDescriptor& workload);
  [[nodiscard]] SubmissionState status(SubmissionHandle handle) const;
  void wait(SubmissionHandle handle);

  // Persistent execution is opt-in. Prepare buffers and transfers before activation.
  void activate_persistent_dispatcher();
  void drain_persistent_dispatcher();
  [[nodiscard]] DispatcherStats dispatcher_stats() const;

  [[nodiscard]] bool is_running() const noexcept;
  [[nodiscard]] int device_id() const noexcept;

 private:
  friend void detail::launch_runtime_buffer_probe(Runtime&, BufferHandle, BufferHandle, std::size_t);
#ifdef MEGAKERNEL_TESTING
  friend void detail::testing::hold_kernel_exit(Runtime&);
  friend void detail::testing::release_kernel_exit(Runtime&);
  friend bool detail::testing::wait_for_kernel_exit_hold(Runtime&, std::chrono::milliseconds);
  friend void detail::testing::hold_kernel_command(Runtime&);
  friend void detail::testing::release_kernel_command(Runtime&);
  friend bool detail::testing::wait_for_kernel_command_hold(Runtime&, std::chrono::milliseconds);
  friend void detail::testing::clear_mutex_contention();
  friend void detail::testing::note_mutex_contention();
  friend bool detail::testing::wait_for_mutex_contention(std::chrono::milliseconds);
#endif

  struct Impl;
  Impl* impl_;
};

}  // namespace megakernel
