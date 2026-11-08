#pragma once

#include "cudmgkrnl/mapping/context.hpp"
#include "cudmgkrnl/mapping/geometry.hpp"
#include "cudmgkrnl/runtime.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>

namespace cudmgkrnl::mapping {

template <class Body> class KernelDescriptor {
 public:
  using body_type = Body;
  static_assert(std::is_empty_v<Body> && std::is_trivially_copyable_v<Body>,
                "kernel bodies must be stateless and trivially copyable");
  static_assert(std::is_default_constructible_v<Body>, "kernel bodies must be default constructible");
  static_assert([] {
                  if constexpr (requires { typename Body::contract; })
                    return std::is_same_v<typename Body::contract, IndependentContract>;
                  return false;
                }(),
                "registered kernels must declare IndependentContract");
};

template <class Body>
[[nodiscard]] constexpr KernelDescriptor<Body> make_kernel() noexcept {
  return {};
}

}  // namespace cudmgkrnl::mapping

namespace cudmgkrnl {

inline constexpr std::size_t kKernelArgumentLimit = 128;
inline constexpr std::size_t kKernelArgumentAlignmentLimit = 16;
inline constexpr std::size_t kKernelBufferBindingLimit = 8;

template <class T, AccessMode Mode> struct BufferBinding {
  static_assert(std::is_object_v<T> && !std::is_const_v<T> && std::is_trivially_copyable_v<T>,
                "buffer element types must be non-const trivially copyable objects");
  static constexpr AccessMode access = Mode;
  using value_type = T;
  BufferHandle handle{};
};

template <class T> struct ScalarArgument {
  T value{};
};

template <class T>
[[nodiscard]] constexpr BufferBinding<T, AccessMode::Read> read(BufferHandle handle) noexcept {
  return {handle};
}

template <class T>
[[nodiscard]] constexpr BufferBinding<T, AccessMode::Write> write(BufferHandle handle) noexcept {
  return {handle};
}

template <class T>
[[nodiscard]] constexpr BufferBinding<T, AccessMode::ReadWrite> read_write(
    BufferHandle handle) noexcept {
  return {handle};
}

template <class T>
[[nodiscard]] constexpr ScalarArgument<std::remove_cv_t<T>> scalar(T value) noexcept {
  static_assert(std::is_arithmetic_v<std::remove_cv_t<T>> &&
                    std::is_trivially_copyable_v<std::remove_cv_t<T>> &&
                    sizeof(std::remove_cv_t<T>) <= sizeof(std::uint64_t),
                "scalar arguments must be trivially copyable arithmetic types up to 64 bits");
  return {value};
}

namespace kernel_detail {

template <class Body, class... Arguments>
inline unsigned char registration_key = 0;

template <class T> struct is_buffer_binding : std::false_type {};
template <class T, AccessMode Mode>
struct is_buffer_binding<BufferBinding<T, Mode>> : std::true_type {};
template <class T> inline constexpr bool is_buffer_binding_v = is_buffer_binding<T>::value;

template <class Argument> struct is_supported_argument : is_buffer_binding<Argument> {};
template <class T, AccessMode Mode>
struct is_supported_argument<BufferBinding<T, Mode>>
    : std::bool_constant<std::is_object_v<T> && !std::is_const_v<T> &&
          std::is_trivially_copyable_v<T> &&
          (Mode == AccessMode::Read || Mode == AccessMode::Write ||
           Mode == AccessMode::ReadWrite)> {};
template <class T>
struct is_supported_argument<ScalarArgument<T>>
    : std::bool_constant<std::is_arithmetic_v<T> && std::is_trivially_copyable_v<T> &&
                         sizeof(T) <= sizeof(std::uint64_t)> {};

template <class Body> consteval bool independent_body() {
  if constexpr (requires { typename Body::contract; })
    return std::is_same_v<typename Body::contract, mapping::IndependentContract> &&
           std::is_empty_v<Body> && std::is_trivially_copyable_v<Body> &&
           std::is_default_constructible_v<Body>;
  return false;
}

template <class Argument> struct device_argument;
template <class T, AccessMode Mode> struct device_argument<BufferBinding<T, Mode>> {
  using type = std::conditional_t<Mode == AccessMode::Read, const T*, T*>;
};
template <class T> struct device_argument<ScalarArgument<T>> { using type = T; };
template <class Argument> using device_argument_t = typename device_argument<Argument>::type;

template <class> struct member_function_signature {
  static constexpr bool valid = false;
};
template <class Result, class Class, class... Parameters>
struct member_function_signature<Result (Class::*)(Parameters...) const> {
  static constexpr bool valid = true;
  using result_type = Result;
  using parameters = std::tuple<Parameters...>;
};
template <class Result, class Class, class... Parameters>
struct member_function_signature<Result (Class::*)(Parameters...)> {
  static constexpr bool valid = true;
  using result_type = Result;
  using parameters = std::tuple<Parameters...>;
};
template <class Result, class Class, class... Parameters>
struct member_function_signature<Result (Class::*)(Parameters...) const noexcept>
    : member_function_signature<Result (Class::*)(Parameters...) const> {};
template <class Result, class Class, class... Parameters>
struct member_function_signature<Result (Class::*)(Parameters...) noexcept>
    : member_function_signature<Result (Class::*)(Parameters...)> {};

template <class Body, class... DeviceArguments> consteval bool body_signature_valid() {
  if constexpr (requires { &Body::operator(); }) {
    using Signature = member_function_signature<decltype(&Body::operator())>;
    if constexpr (Signature::valid)
      return std::is_same_v<typename Signature::result_type, void> &&
             std::is_same_v<typename Signature::parameters,
                            std::tuple<mapping::IndependentContext, DeviceArguments...>>;
  }
  return false;
}

template <class Argument>
inline constexpr bool supported_argument_v =
    is_supported_argument<Argument>::value;

template <class... Arguments>
inline constexpr std::size_t buffer_binding_count_v =
    (std::size_t{0} + ... + std::size_t(is_buffer_binding_v<Arguments>));

constexpr std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
  return (value + alignment - 1) / alignment * alignment;
}

template <class... Arguments> consteval std::size_t packed_argument_size() {
  std::size_t offset = 0;
  std::size_t alignment = 1;
  ((alignment = alignment < alignof(device_argument_t<Arguments>)
                    ? alignof(device_argument_t<Arguments>) : alignment,
    offset = align_up(offset, alignof(device_argument_t<Arguments>)) +
             sizeof(device_argument_t<Arguments>)), ...);
  return align_up(offset, alignment);
}

template <class... Arguments> consteval std::size_t packed_argument_alignment() {
  std::size_t alignment = 1;
  ((alignment = alignment < alignof(device_argument_t<Arguments>)
                    ? alignof(device_argument_t<Arguments>) : alignment), ...);
  return alignment;
}

template <class Body, class... Arguments>
concept ValidKernelDefinition = sizeof...(Arguments) > 0 &&
    independent_body<Body>() && (supported_argument_v<Arguments> && ...) &&
    buffer_binding_count_v<Arguments...> > 0 &&
    buffer_binding_count_v<Arguments...> <= kKernelBufferBindingLimit &&
    packed_argument_size<Arguments...>() <= kKernelArgumentLimit &&
    packed_argument_alignment<Arguments...>() <= kKernelArgumentAlignmentLimit &&
    body_signature_valid<Body, device_argument_t<Arguments>...>();

template <std::size_t I, class Tuple, std::size_t... Prior>
consteval std::size_t preceding_buffer_count(std::index_sequence<Prior...>) {
  return (std::size_t{0} + ... +
          std::size_t(is_buffer_binding_v<std::tuple_element_t<Prior, Tuple>>));
}

template <std::size_t I, class Tuple>
constexpr std::size_t buffer_ordinal() {
  return preceding_buffer_count<I, Tuple>(std::make_index_sequence<I>{});
}

template <std::size_t I, class Tuple>
void add_binding_requirement(const Tuple& arguments,
                             std::array<BufferHandle, kKernelBufferBindingLimit>& handles,
                             std::array<std::size_t, kKernelBufferBindingLimit>& element_sizes,
                             std::array<AccessMode, kKernelBufferBindingLimit>& access_modes,
                             std::size_t& count) {
  using Argument = std::tuple_element_t<I, Tuple>;
  if constexpr (is_buffer_binding_v<Argument>) {
    handles[count] = std::get<I>(arguments).handle;
    element_sizes[count] = sizeof(typename Argument::value_type);
    access_modes[count++] = Argument::access;
  }
}

template <class Tuple, std::size_t... I>
void collect_requirements(const Tuple& arguments,
                          std::array<BufferHandle, kKernelBufferBindingLimit>& handles,
                          std::array<std::size_t, kKernelBufferBindingLimit>& element_sizes,
                          std::array<AccessMode, kKernelBufferBindingLimit>& access_modes,
                          std::size_t& count, std::index_sequence<I...>) {
  (add_binding_requirement<I>(arguments, handles, element_sizes, access_modes, count), ...);
}

template <std::size_t I, class Tuple, class... Arguments>
auto materialize_argument(const Tuple& arguments, void* const* resolved_buffers) {
  using Argument = std::tuple_element_t<I, Tuple>;
  if constexpr (is_buffer_binding_v<Argument>) {
    using T = typename Argument::value_type;
    constexpr auto ordinal = buffer_ordinal<I, Tuple>();
    if constexpr (Argument::access == AccessMode::Read) {
      return static_cast<const T*>(resolved_buffers[ordinal]);
    } else {
      return static_cast<T*>(resolved_buffers[ordinal]);
    }
  } else {
    return std::get<I>(arguments).value;
  }
}

template <class Body, class... DeviceArguments>
__global__ void independent_kernel(std::uint64_t work_items,
                                   std::uint32_t logical_block_size,
                                   DeviceArguments... arguments) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < work_items)
    Body{}(mapping::IndependentContext{index, logical_block_size}, arguments...);
}

template <class Body, class Tuple, std::size_t... I>
int launch_registered(void* stream, const void* host_arguments,
                      void* const* resolved_buffers, std::uint64_t work_items,
                      std::uint32_t logical_block_size,
                      std::index_sequence<I...>) noexcept {
  constexpr unsigned threads = 128;
  const auto blocks = static_cast<unsigned>(work_items / threads +
                                            (work_items % threads != 0));
  const auto& arguments = *static_cast<const Tuple*>(host_arguments);
  independent_kernel<Body,
      decltype(materialize_argument<I, Tuple>(arguments, resolved_buffers))...>
      <<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      work_items, logical_block_size,
      materialize_argument<I, Tuple>(arguments, resolved_buffers)...);
  return static_cast<int>(cudaGetLastError());
}

template <class Body, class... Arguments>
int launch_registered_entry(void* stream, const void* host_arguments,
                            void* const* resolved_buffers, std::uint64_t work_items,
                            std::uint32_t logical_block_size) noexcept {
  using Tuple = std::tuple<Arguments...>;
  return launch_registered<Body, Tuple>(stream, host_arguments, resolved_buffers,
      work_items, logical_block_size, std::index_sequence_for<Arguments...>{});
}

using ResidentDeviceEntry = void (*)(std::uint64_t, std::uint32_t, const unsigned char*);

template <std::size_t I, class Tuple>
consteval std::size_t packed_argument_offset() {
  if constexpr (I == 0) return 0;
  else {
    using Prior = std::tuple_element_t<I - 1, Tuple>;
    using Current = std::tuple_element_t<I, Tuple>;
    return align_up(packed_argument_offset<I - 1, Tuple>() +
                        sizeof(device_argument_t<Prior>),
                    alignof(device_argument_t<Current>));
  }
}

template <std::size_t I, class Tuple>
__device__ device_argument_t<std::tuple_element_t<I, Tuple>>
unpack_resident_argument(const unsigned char* payload) {
  using Value = device_argument_t<std::tuple_element_t<I, Tuple>>;
  Value value{};
  auto* destination = reinterpret_cast<unsigned char*>(&value);
  constexpr auto offset = packed_argument_offset<I, Tuple>();
  for (std::size_t byte = 0; byte < sizeof(Value); ++byte)
    destination[byte] = payload[offset + byte];
  return value;
}

template <class Body, class Tuple, std::size_t... I>
__device__ void invoke_resident_body(std::uint64_t logical_index,
                                     std::uint32_t logical_block_size,
                                     const unsigned char* payload,
                                     std::index_sequence<I...>) {
  Body{}(mapping::IndependentContext{logical_index, logical_block_size},
         unpack_resident_argument<I, Tuple>(payload)...);
}

template <class Body, class Tuple>
struct ResidentEntry {
  template <std::size_t... I>
  __device__ static void invoke_impl(std::uint64_t logical_index,
                                     std::uint32_t logical_block_size,
                                     const unsigned char* payload,
                                     std::index_sequence<I...> indices) {
    invoke_resident_body<Body, Tuple>(logical_index, logical_block_size, payload, indices);
  }

  __device__ static void invoke(std::uint64_t logical_index,
                                std::uint32_t logical_block_size,
                                const unsigned char* payload) {
    invoke_impl(logical_index, logical_block_size, payload,
                std::make_index_sequence<std::tuple_size_v<Tuple>>{});
  }
};

template <class Body, class Tuple>
__device__ ResidentDeviceEntry resident_entry_symbol = &ResidentEntry<Body, Tuple>::invoke;

template <class Body, class... Arguments>
int resolve_resident_entry(int expected_device, void* destination,
                           std::size_t destination_size) noexcept {
  using Tuple = std::tuple<Arguments...>;
  if (!destination || destination_size != sizeof(ResidentDeviceEntry))
    return static_cast<int>(cudaErrorInvalidValue);
  int current_device = -1;
  auto error = cudaGetDevice(&current_device);
  if (error != cudaSuccess) return static_cast<int>(error);
  if (current_device != expected_device) return static_cast<int>(cudaErrorInvalidDevice);
  ResidentDeviceEntry entry = nullptr;
  error = cudaMemcpyFromSymbol(&entry, resident_entry_symbol<Body, Tuple>, sizeof(entry));
  if (error != cudaSuccess) return static_cast<int>(error);
  if (!entry) return static_cast<int>(cudaErrorInvalidDeviceFunction);
  std::memcpy(destination, &entry, sizeof(entry));
  return static_cast<int>(cudaSuccess);
}

template <std::size_t I, class Tuple>
void pack_resident_argument(const Tuple& arguments, void* const* resolved_buffers,
                            unsigned char* destination) noexcept {
  const auto value = materialize_argument<I, Tuple>(arguments, resolved_buffers);
  constexpr auto offset = packed_argument_offset<I, Tuple>();
  std::memcpy(destination + offset, &value, sizeof(value));
}

template <class... Arguments, std::size_t... I>
void pack_resident_arguments(const void* host_arguments, void* const* resolved_buffers,
                             unsigned char* destination,
                             std::index_sequence<I...>) noexcept {
  using Tuple = std::tuple<Arguments...>;
  const auto& arguments = *static_cast<const Tuple*>(host_arguments);
  (pack_resident_argument<I, Tuple>(arguments, resolved_buffers, destination), ...);
}

template <class... Arguments>
void pack_resident_entry(const void* host_arguments, void* const* resolved_buffers,
                         unsigned char* destination) noexcept {
  pack_resident_arguments<Arguments...>(host_arguments, resolved_buffers, destination,
                                        std::index_sequence_for<Arguments...>{});
}

}  // namespace kernel_detail

template <class Body, class... Arguments>
constexpr bool valid_kernel_definition_v =
    kernel_detail::ValidKernelDefinition<Body, Arguments...>;

template <class Body, class... Arguments>
void Runtime::register_kernel(const mapping::KernelDescriptor<Body>&,
                              Arguments... arguments) {
  static_assert(kernel_detail::ValidKernelDefinition<Body, Arguments...>,
                "kernel body signature or argument pack violates the Independent API contract");
  (static_cast<void>(arguments), ...);
  register_kernel_impl(&kernel_detail::registration_key<Body, Arguments...>,
      &kernel_detail::resolve_resident_entry<Body, Arguments...>,
      sizeof(kernel_detail::ResidentDeviceEntry));
}

template <class Body, class... Arguments>
SubmissionHandle Runtime::submit(const mapping::KernelDescriptor<Body>&,
                                 const mapping::LogicalGeometry& geometry,
                                 Arguments... arguments) {
  static_assert(kernel_detail::ValidKernelDefinition<Body, Arguments...>,
                "kernel body signature or argument pack violates the Independent API contract");
  using Tuple = std::tuple<Arguments...>;
  Tuple host_arguments{arguments...};
  std::array<BufferHandle, kKernelBufferBindingLimit> handles{};
  std::array<std::size_t, kKernelBufferBindingLimit> element_sizes{};
  std::array<AccessMode, kKernelBufferBindingLimit> access_modes{};
  std::size_t binding_count = 0;
  kernel_detail::collect_requirements(host_arguments, handles, element_sizes, access_modes,
                                      binding_count,
                                      std::index_sequence_for<Arguments...>{});
  constexpr auto argument_size = kernel_detail::packed_argument_size<Arguments...>();
  constexpr auto argument_alignment = kernel_detail::packed_argument_alignment<Arguments...>();
  return submit_kernel_impl(&kernel_detail::registration_key<Body, Arguments...>,
      geometry.work_items, geometry.logical_block_size,
      handles.data(), element_sizes.data(), access_modes.data(), binding_count,
      &host_arguments, argument_size, argument_alignment,
      &kernel_detail::launch_registered_entry<Body, Arguments...>,
      &kernel_detail::resolve_resident_entry<Body, Arguments...>,
      &kernel_detail::pack_resident_entry<Arguments...>);
}

}  // namespace cudmgkrnl
