#pragma once

#include "context.hpp"
#include "geometry.hpp"
#include <type_traits>

namespace cudmgkrnl::mapping {

template <class Body, ExecutionScope Scope> struct MappedKernel {
  using body_type = Body;
  using contract_type = Contract<Scope>;
  static constexpr ExecutionScope scope = Scope;
  static_assert(std::is_trivially_copyable_v<Body>,
                "mapped device bodies must be trivially copyable");
};

template <class Kernel>
concept PersistentCompatible = Kernel::scope == ExecutionScope::Independent;

} // namespace cudmgkrnl::mapping
