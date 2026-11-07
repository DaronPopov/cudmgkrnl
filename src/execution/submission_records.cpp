#include "submission_records.hpp"

#include <limits>
#include <stdexcept>

namespace cudmgkrnl::detail {

void SubmissionRecords::initialize(std::size_t capacity) {
  if (records_.empty()) records_.resize(capacity);
}

std::size_t SubmissionRecords::acquire_reusable() {
  std::size_t index = records_.size();
  for (std::size_t i = 0; i < records_.size(); ++i) {
    const auto& record = records_[i];
    const bool reusable = !record.initialized ||
        ((record.status == SubmissionState::Completed || record.status == SubmissionState::Failed ||
          record.status == SubmissionState::Cancelled) && !record.references_held);
    if (reusable && (!record.initialized || record.generation != std::numeric_limits<std::uint32_t>::max())) {
      index = i;
      break;
    }
  }
  if (index == records_.size()) throw std::length_error("No submission record is reusable");
  auto& record = records_[index];
  if (record.initialized) ++record.generation;
  record.initialized = true;
  return index;
}

SubmissionRecord& SubmissionRecords::validate(std::size_t index, std::uint32_t generation,
                                                std::uint64_t epoch_generation) {
  auto& record = records_.at(index);
  if (!record.initialized || record.generation != generation ||
      record.epoch_generation != epoch_generation)
    throw std::logic_error("Stale submission handle");
  return record;
}

const SubmissionRecord& SubmissionRecords::validate(std::size_t index, std::uint32_t generation,
                                                      std::uint64_t epoch_generation) const {
  const auto& record = records_.at(index);
  if (!record.initialized || record.generation != generation ||
      record.epoch_generation != epoch_generation)
    throw std::logic_error("Stale submission handle");
  return record;
}

}  // namespace cudmgkrnl::detail
