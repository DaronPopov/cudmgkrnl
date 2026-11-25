#include "generation_slots.hpp"

#include <limits>
#include <utility>

namespace cudmgkrnl::detail {
namespace {
constexpr std::uint64_t kCountMask = (1ULL << 30) - 1;
constexpr std::uint64_t kClosing = 1ULL << 30;
constexpr std::uint64_t kLive = 1ULL << 31;
constexpr unsigned kGenerationShift = 32;
std::uint64_t state(std::uint32_t generation, std::uint64_t flags = 0) noexcept {
  return (static_cast<std::uint64_t>(generation) << kGenerationShift) | flags;
}
std::uint32_t generation(std::uint64_t value) noexcept {
  return static_cast<std::uint32_t>(value >> kGenerationShift);
}
} // namespace

struct GenerationSlots::Core {
  struct Slot {
    std::atomic<std::uint64_t> control{0};
  };
  Core(std::size_t count, std::uint32_t gen_limit, std::uint32_t ref_limit,
       std::uint32_t first_generation)
      : capacity(count), generation_limit(gen_limit), claim_limit(ref_limit),
        slots(new Slot[count]) {
    for (std::size_t i = 0; i < capacity; ++i)
      slots[i].control.store(state(first_generation), std::memory_order_relaxed);
  }

  static void release(Slot &slot) noexcept {
    auto current = slot.control.load(std::memory_order_acquire);
    for (;;) {
      const auto count = current & kCountMask;
      if (count == 0)
        return;
      auto next = current - 1;
      if (count == 1 && (current & kClosing) != 0) {
        const auto gen = generation(current);
        next = gen == UINT32_MAX ? state(gen, kLive | kClosing) : state(gen + 1);
      }
      if (slot.control.compare_exchange_weak(current, next, std::memory_order_acq_rel,
                                             std::memory_order_acquire))
        return;
    }
  }
  const std::size_t capacity;
  const std::uint32_t generation_limit;
  const std::uint32_t claim_limit;
  std::unique_ptr<Slot[]> slots;
};

GenerationSlots::Claim::Claim(std::shared_ptr<Core> core, std::uint32_t slot) noexcept
    : core_(std::move(core)), slot_(slot) {}
GenerationSlots::Claim::Claim(Claim &&other) noexcept
    : core_(std::move(other.core_)), slot_(other.slot_) {}
GenerationSlots::Claim &GenerationSlots::Claim::operator=(Claim &&other) noexcept {
  if (this != &other) {
    reset();
    core_ = std::move(other.core_);
    slot_ = other.slot_;
  }
  return *this;
}
GenerationSlots::Claim::~Claim() {
  reset();
}
void GenerationSlots::Claim::reset() noexcept {
  if (core_)
    Core::release(core_->slots[slot_]);
  core_.reset();
}

GenerationSlots::GenerationSlots(std::size_t capacity, std::uint32_t generation_limit,
                                 std::uint32_t claim_limit, std::uint32_t initial_generation) {
  if (capacity == 0 || capacity > UINT32_MAX || generation_limit == 0 || claim_limit == 0 ||
      claim_limit > kCountMask || initial_generation == 0 || initial_generation > generation_limit)
    throw std::invalid_argument("Invalid generation slot bounds");
  core_ = std::make_shared<Core>(capacity, generation_limit, claim_limit, initial_generation);
}

GenerationSlots::~GenerationSlots() {
  if (!core_)
    return;
  for (std::size_t i = 0; i < core_->capacity; ++i) {
    auto &slot = core_->slots[i];
    auto current = slot.control.load(std::memory_order_acquire);
    while ((current & kLive) != 0 && (current & kClosing) == 0) {
      auto next = current | kClosing;
      if ((current & kCountMask) == 0) {
        const auto gen = generation(current);
        next = gen >= core_->generation_limit ? state(gen, kLive | kClosing) : state(gen + 1);
      }
      if (slot.control.compare_exchange_weak(current, next, std::memory_order_acq_rel,
                                             std::memory_order_acquire))
        break;
    }
  }
}

GenerationSlots::Handle GenerationSlots::allocate() {
  for (std::size_t i = 0; i < core_->capacity; ++i) {
    auto current = core_->slots[i].control.load(std::memory_order_acquire);
    if ((current & (kLive | kClosing | kCountMask)) != 0)
      continue;
    if (generation(current) > core_->generation_limit)
      continue;
    if (core_->slots[i].control.compare_exchange_strong(
            current, current | kLive, std::memory_order_acq_rel, std::memory_order_acquire))
      return {static_cast<std::uint32_t>(i), generation(current)};
  }
  throw std::length_error("No generation slot is available");
}

GenerationSlots::Claim GenerationSlots::acquire(Handle handle) const noexcept {
  if (handle.slot >= core_->capacity || handle.generation == 0)
    return {};
  auto &slot = core_->slots[handle.slot];
  auto current = slot.control.load(std::memory_order_acquire);
  for (;;) {
    if (generation(current) != handle.generation || (current & kLive) == 0 ||
        (current & kClosing) != 0 || (current & kCountMask) >= core_->claim_limit)
      return {};
    if (slot.control.compare_exchange_weak(current, current + 1, std::memory_order_acquire,
                                           std::memory_order_relaxed))
      return Claim(core_, handle.slot);
  }
}

bool GenerationSlots::close(Handle handle) noexcept {
  if (handle.slot >= core_->capacity || handle.generation == 0)
    return false;
  auto &slot = core_->slots[handle.slot];
  auto current = slot.control.load(std::memory_order_acquire);
  for (;;) {
    if (generation(current) != handle.generation || (current & kLive) == 0 ||
        (current & kClosing) != 0)
      return false;
    auto next = current | kClosing;
    if ((current & kCountMask) == 0) {
      next = handle.generation >= core_->generation_limit
                 ? state(handle.generation, kLive | kClosing)
                 : state(handle.generation + 1);
    }
    if (slot.control.compare_exchange_weak(current, next, std::memory_order_acq_rel,
                                           std::memory_order_acquire))
      return true;
  }
}
} // namespace cudmgkrnl::detail
