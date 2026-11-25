#include "epoch_history.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace cudmgkrnl::detail {

EpochRecord *EpochHistory::current() noexcept {
  return records_.empty() ? nullptr : &records_.back();
}

const EpochRecord *EpochHistory::current() const noexcept {
  return records_.empty() ? nullptr : &records_.back();
}

EpochRecord *EpochHistory::find(std::uint64_t generation) noexcept {
  const auto found = std::find_if(records_.begin(), records_.end(), [&](const auto &record) {
    return record.generation == generation;
  });
  return found == records_.end() ? nullptr : &*found;
}

const EpochRecord *EpochHistory::find(std::uint64_t generation) const noexcept {
  const auto found = std::find_if(records_.begin(), records_.end(), [&](const auto &record) {
    return record.generation == generation;
  });
  return found == records_.end() ? nullptr : &*found;
}

EpochRecord &EpochHistory::reserve_starting() {
  if (ids_exhausted_)
    throw std::overflow_error("Epoch identity space exhausted");
  const auto generation = next_generation_;
  if (generation == std::numeric_limits<std::uint64_t>::max())
    ids_exhausted_ = true;
  else
    ++next_generation_;
  if (records_.size() == capacity_)
    records_.erase(records_.begin());
  records_.push_back({generation, EpochState::Starting, 0, 0, {}});
  return records_.back();
}

void EpochHistory::set_next_generation(std::uint64_t generation) noexcept {
  next_generation_ = generation;
  ids_exhausted_ = false;
}

} // namespace cudmgkrnl::detail
