#include "submission_records.hpp"

#include <limits>
#include <stdexcept>

namespace cudmgkrnl::detail {

SubmissionObservation::SubmissionObservation(std::shared_ptr<std::atomic<std::size_t>> count)
    : count_(std::move(count)) {
  count_->fetch_add(1, std::memory_order_relaxed);
}
SubmissionObservation::~SubmissionObservation() {
  if (count_)
    count_->fetch_sub(1, std::memory_order_release);
}
SubmissionObservation &SubmissionObservation::operator=(SubmissionObservation &&other) noexcept {
  if (this != &other) {
    if (count_)
      count_->fetch_sub(1, std::memory_order_release);
    count_ = std::move(other.count_);
  }
  return *this;
}
SubmissionObservation SubmissionRecords::observe(std::size_t index, std::uint32_t generation,
                                                 std::uint64_t epoch_generation) {
  (void)validate(index, generation, epoch_generation);
  return SubmissionObservation(observers_.at(index));
}
SubmissionSnapshot SubmissionRecords::snapshot(std::size_t index, std::uint32_t generation,
                                               std::uint64_t epoch_generation) const {
  const auto &record = validate(index, generation, epoch_generation);
  return {record.status, record.error};
}

void SubmissionRecords::initialize(std::size_t capacity) {
  if (!records_.empty())
    return;
  std::vector<std::shared_ptr<std::atomic<std::size_t>>> counts;
  counts.reserve(capacity);
  for (std::size_t i = 0; i < capacity; ++i)
    counts.push_back(std::make_shared<std::atomic<std::size_t>>(0));
  records_.resize(capacity);
  observers_ = std::move(counts);
}

std::size_t SubmissionRecords::acquire_reusable() {
  std::size_t index = records_.size();
  for (std::size_t i = 0; i < records_.size(); ++i) {
    const auto &record = records_[i];
    const bool reusable = !record.initialized || ((record.status == SubmissionState::Completed ||
                                                   record.status == SubmissionState::Failed ||
                                                   record.status == SubmissionState::Cancelled) &&
                                                  !record.references_held);
    if (observers_[i]->load(std::memory_order_acquire) == 0 && reusable &&
        (!record.initialized || record.generation != std::numeric_limits<std::uint32_t>::max())) {
      index = i;
      break;
    }
  }
  if (index == records_.size())
    throw std::length_error("No submission record is reusable");
  auto &record = records_[index];
  if (record.initialized)
    ++record.generation;
  record.initialized = true;
  return index;
}

SubmissionRecord &SubmissionRecords::validate(std::size_t index, std::uint32_t generation,
                                              std::uint64_t epoch_generation) {
  auto &record = records_.at(index);
  if (!record.initialized || record.generation != generation ||
      record.epoch_generation != epoch_generation)
    throw std::logic_error("Stale submission handle");
  return record;
}

const SubmissionRecord &SubmissionRecords::validate(std::size_t index, std::uint32_t generation,
                                                    std::uint64_t epoch_generation) const {
  const auto &record = records_.at(index);
  if (!record.initialized || record.generation != generation ||
      record.epoch_generation != epoch_generation)
    throw std::logic_error("Stale submission handle");
  return record;
}

} // namespace cudmgkrnl::detail
