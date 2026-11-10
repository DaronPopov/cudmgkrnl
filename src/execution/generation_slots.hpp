#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace cudmgkrnl::detail {

// Bounded host-side identity and lifetime claims. Payload ownership deliberately
// remains with the caller; this primitive only qualifies when it may be used.
class GenerationSlots {
 private:
  struct Core;

 public:
  struct Handle {
    std::uint32_t slot = 0;
    std::uint32_t generation = 0;
    friend bool operator==(Handle, Handle) = default;
  };

  class Claim {
   public:
    Claim() = default;
    Claim(const Claim&) = delete;
    Claim& operator=(const Claim&) = delete;
    Claim(Claim&& other) noexcept;
    Claim& operator=(Claim&& other) noexcept;
    ~Claim();
    [[nodiscard]] explicit operator bool() const noexcept { return core_ != nullptr; }

   private:
    friend class GenerationSlots;
    Claim(std::shared_ptr<Core> core, std::uint32_t slot) noexcept;
    void reset() noexcept;
    std::shared_ptr<Core> core_;
    std::uint32_t slot_ = 0;
  };

  explicit GenerationSlots(std::size_t capacity,
                           std::uint32_t generation_limit = UINT32_MAX,
                           std::uint32_t claim_limit = (1U << 30) - 1,
                           std::uint32_t initial_generation = 1);
  GenerationSlots(const GenerationSlots&) = delete;
  GenerationSlots& operator=(const GenerationSlots&) = delete;
  ~GenerationSlots();

  [[nodiscard]] Handle allocate();
  [[nodiscard]] Claim acquire(Handle handle) const noexcept;
  // Returns true only for the caller that revoked a live slot.
  [[nodiscard]] bool close(Handle handle) noexcept;

 private:
  std::shared_ptr<Core> core_;
};

}  // namespace cudmgkrnl::detail
