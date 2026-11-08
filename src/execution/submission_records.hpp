#pragma once

#include "cudmgkrnl/runtime.hpp"
#include "cudmgkrnl/mapping/workload.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cudmgkrnl::detail {

// Bounded identity and storage for submissions. Runtime remains responsible for
// admission, completion observation, reference pinning, and record settlement.
struct SubmissionRecord {
  static constexpr std::size_t reference_capacity = 8;
  bool initialized = false;
  bool references_held = false;
  std::uint32_t generation = 1;
  SubmissionState status = SubmissionState::Submitted;
  WorkloadDescriptor workload{};
  // Holds distinct allocation identities pinned by this submission. Logical
  // argument bindings are counted and validated separately by Runtime.
  std::array<BufferHandle, reference_capacity> references{};
  std::uint8_t reference_count = 0;
  bool mapped = false;
  mapping::MappedWorkloadDescriptor mapped_workload{};
  std::string error;
  std::uint32_t persistent_ticket = 0;
  bool persistent = false;
  std::uint64_t epoch_generation = 0;
};

class SubmissionRecords {
 public:
  void initialize(std::size_t capacity);
  [[nodiscard]] std::size_t size() const noexcept { return records_.size(); }
  [[nodiscard]] SubmissionRecord& at(std::size_t index) { return records_.at(index); }
  [[nodiscard]] const SubmissionRecord& at(std::size_t index) const { return records_.at(index); }

  // Select a reusable bounded slot and advance its identity exactly once.
  [[nodiscard]] std::size_t acquire_reusable();
  [[nodiscard]] SubmissionRecord& validate(std::size_t index, std::uint32_t generation,
                                           std::uint64_t epoch_generation);
  [[nodiscard]] const SubmissionRecord& validate(std::size_t index, std::uint32_t generation,
                                                 std::uint64_t epoch_generation) const;

 private:
  std::vector<SubmissionRecord> records_;
};

}  // namespace cudmgkrnl::detail
