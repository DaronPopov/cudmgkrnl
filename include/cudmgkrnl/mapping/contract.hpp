#pragma once

#include <cstdint>
#include <type_traits>

namespace cudmgkrnl::mapping {

enum class ExecutionScope : std::uint8_t { Independent, Block };

template <ExecutionScope Scope> struct Contract {
  static constexpr ExecutionScope scope = Scope;
  static constexpr bool has_block_barrier = Scope == ExecutionScope::Block;
  static constexpr bool persistent_supported = Scope == ExecutionScope::Independent;
};

using IndependentContract = Contract<ExecutionScope::Independent>;
using BlockContract = Contract<ExecutionScope::Block>;

static_assert(!IndependentContract::has_block_barrier);
static_assert(BlockContract::has_block_barrier);
static_assert(!BlockContract::persistent_supported);

} // namespace cudmgkrnl::mapping
