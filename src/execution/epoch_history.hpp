#pragma once

#include "cudmgkrnl/runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cudmgkrnl::detail {

struct EpochRecord {
  std::uint64_t generation = 0;
  EpochState state = EpochState::Starting;
  std::uint64_t commands_admitted = 0;
  std::uint64_t commands_completed = 0;
  std::string failure;
};

// Owns bounded epoch identity/history only; Runtime performs all transitions
// and coordinates activation, draining, dispatcher retirement, and recovery.
class EpochHistory {
public:
  explicit EpochHistory(std::size_t capacity) : capacity_(capacity) {}

  [[nodiscard]] EpochRecord *current() noexcept;
  [[nodiscard]] const EpochRecord *current() const noexcept;
  [[nodiscard]] EpochRecord *find(std::uint64_t generation) noexcept;
  [[nodiscard]] const EpochRecord *find(std::uint64_t generation) const noexcept;
  [[nodiscard]] EpochRecord &reserve_starting();
  [[nodiscard]] bool ids_exhausted() const noexcept {
    return ids_exhausted_;
  }
  void set_next_generation(std::uint64_t generation) noexcept;

private:
  const std::size_t capacity_;
  std::vector<EpochRecord> records_;
  std::uint64_t next_generation_ = 1;
  bool ids_exhausted_ = false;
};

} // namespace cudmgkrnl::detail
