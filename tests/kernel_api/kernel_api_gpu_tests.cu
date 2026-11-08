#include "cudmgkrnl/kernel.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cudmgkrnl::AccessMode;
using cudmgkrnl::BufferHandle;
using cudmgkrnl::Runtime;
using cudmgkrnl::mapping::IndependentContext;
using cudmgkrnl::mapping::IndependentContract;
using cudmgkrnl::mapping::LogicalGeometry;

struct AffineBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext index, const float* input, float* output,
                             float scale, float bias) const {
    const auto i = index.global_index();
    output[i] = input[i] * scale + bias;
  }
};

struct ShiftBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext index, const float* input, float* output,
                             float shift) const {
    const auto i = index.global_index();
    output[i] = input[i] - shift;
  }
};

struct DoubleBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext index, const float* first,
                             const float* second, float* output, float multiplier) const {
    const auto i = index.global_index();
    output[i] = (first[i] + second[i]) * multiplier;
  }
};

struct BadSignatureBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext, const int*) const {}
};

struct WrongScopeBody {
  using contract = cudmgkrnl::mapping::BlockContract;
  __device__ void operator()(IndependentContext, const float*, float*, float) const {}
};

struct alignas(32) OverAlignedScalar { unsigned char bytes[32]; };

using ReadFloat = decltype(cudmgkrnl::read<float>(BufferHandle{}));
using WriteFloat = decltype(cudmgkrnl::write<float>(BufferHandle{}));
using Scale = cudmgkrnl::ScalarArgument<float>;
using InvalidAccess = cudmgkrnl::BufferBinding<float, static_cast<AccessMode>(255)>;
static_assert(cudmgkrnl::kernel_detail::independent_body<AffineBody>());
static_assert(cudmgkrnl::kernel_detail::supported_argument_v<ReadFloat>);
static_assert(cudmgkrnl::kernel_detail::supported_argument_v<WriteFloat>);
static_assert(cudmgkrnl::kernel_detail::supported_argument_v<Scale>);
static_assert(cudmgkrnl::kernel_detail::packed_argument_size<ReadFloat, WriteFloat, Scale>() == 24);
static_assert(cudmgkrnl::kernel_detail::body_signature_valid<
              AffineBody, const float*, float*, float, float>());
static_assert(cudmgkrnl::valid_kernel_definition_v<AffineBody, ReadFloat, WriteFloat, Scale, Scale>);
static_assert(!cudmgkrnl::valid_kernel_definition_v<BadSignatureBody, ReadFloat, WriteFloat, Scale>);
static_assert(!cudmgkrnl::valid_kernel_definition_v<WrongScopeBody, ReadFloat, WriteFloat, Scale>);
static_assert(!cudmgkrnl::kernel_detail::supported_argument_v<std::string>);
static_assert(!cudmgkrnl::kernel_detail::supported_argument_v<
              cudmgkrnl::ScalarArgument<float*>>);
static_assert(!cudmgkrnl::kernel_detail::supported_argument_v<InvalidAccess>);
using OverAlignedArgument = cudmgkrnl::ScalarArgument<OverAlignedScalar>;
static_assert(!cudmgkrnl::kernel_detail::supported_argument_v<OverAlignedArgument>);
static_assert(cudmgkrnl::kernel_detail::packed_argument_alignment<OverAlignedArgument>() >
              cudmgkrnl::kKernelArgumentAlignmentLimit);
static_assert(!cudmgkrnl::valid_kernel_definition_v<AffineBody, ReadFloat, WriteFloat,
                                                     OverAlignedArgument>);
static_assert(!cudmgkrnl::valid_kernel_definition_v<AffineBody, ReadFloat, ReadFloat,
                                                     ReadFloat, ReadFloat, WriteFloat, Scale, Scale>);
static_assert(cudmgkrnl::kernel_detail::packed_argument_size<
              ReadFloat, WriteFloat, Scale, Scale, Scale, Scale, Scale, Scale, Scale, Scale,
              Scale, Scale, Scale, Scale, Scale, Scale, Scale, Scale, Scale, Scale>() == 88);

template <std::size_t... I>
consteval bool oversized_pack_rejected(std::index_sequence<I...>) {
  return !cudmgkrnl::valid_kernel_definition_v<AffineBody, ReadFloat, WriteFloat,
      decltype((static_cast<void>(I), cudmgkrnl::ScalarArgument<std::uint64_t>{}))...>;
}
static_assert(oversized_pack_rejected(std::make_index_sequence<15>{}));
static_assert(cudmgkrnl::kernel_detail::packed_argument_alignment<ReadFloat, WriteFloat, Scale>() <=
              cudmgkrnl::kKernelArgumentAlignmentLimit);

template <class Exception, class Function>
void expect_rejection(Function&& function, const char* label) {
  try {
    function();
  } catch (const Exception&) {
    return;
  }
  throw std::runtime_error(std::string("expected rejection: ") + label);
}

void check_output(const std::vector<float>& input, const std::vector<float>& output,
                  float scale, float bias) {
  for (std::size_t i = 0; i < input.size(); ++i) {
    const float expected = input[i] * scale + bias;
    if (std::abs(output[i] - expected) > 1e-6F)
      throw std::runtime_error("AffineBody CPU oracle mismatch at index " + std::to_string(i));
  }
}

void run_api_cases() {
  constexpr std::size_t count = 257;
  std::vector<float> input(count), output(count), observed(count);
  for (std::size_t i = 0; i < count; ++i) {
    input[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.25F;
    output[i] = -91.0F;
  }

  Runtime runtime;
  Runtime foreign_runtime;
  runtime.start();
  foreign_runtime.start();
  const auto input_handle = runtime.allocate(count * sizeof(float));
  const auto output_handle = runtime.allocate(count * sizeof(float));
  const auto foreign_handle = foreign_runtime.allocate(count * sizeof(float));
  runtime.upload(input_handle, input.data(), count * sizeof(float));
  runtime.upload(output_handle, output.data(), count * sizeof(float));
  foreign_runtime.upload(foreign_handle, output.data(), count * sizeof(float));

  const auto affine = cudmgkrnl::mapping::make_kernel<AffineBody>();
  const auto shift = cudmgkrnl::mapping::make_kernel<ShiftBody>();
  constexpr float scale = 1.75F;
  constexpr float bias = -0.375F;
  const LogicalGeometry geometry{count, 37};

  expect_rejection<std::invalid_argument>([&] {
    (void)runtime.submit(affine, geometry, cudmgkrnl::read<float>(input_handle),
                         cudmgkrnl::write<float>(foreign_handle), cudmgkrnl::scalar(scale),
                         cudmgkrnl::scalar(bias));
  }, "foreign Runtime buffer");
  expect_rejection<std::invalid_argument>([&] {
    (void)runtime.submit(affine, geometry, cudmgkrnl::read<float>(input_handle),
                         cudmgkrnl::write<float>(input_handle), cudmgkrnl::scalar(scale),
                         cudmgkrnl::scalar(bias));
  }, "read/write alias");
  expect_rejection<std::invalid_argument>([&] {
    (void)runtime.submit(affine, LogicalGeometry{0, 37}, cudmgkrnl::read<float>(input_handle),
                         cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(scale),
                         cudmgkrnl::scalar(bias));
  }, "zero work extent");
  expect_rejection<std::invalid_argument>([&] {
    (void)runtime.submit(affine, LogicalGeometry{count, 0}, cudmgkrnl::read<float>(input_handle),
                         cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(scale),
                         cudmgkrnl::scalar(bias));
  }, "zero logical block size");

  const auto undersized = runtime.allocate((count - 1) * sizeof(float));
  expect_rejection<std::out_of_range>([&] {
    (void)runtime.submit(affine, geometry, cudmgkrnl::read<float>(input_handle),
                         cudmgkrnl::write<float>(undersized), cudmgkrnl::scalar(scale),
                         cudmgkrnl::scalar(bias));
  }, "undersized output");
  runtime.release(undersized);
  runtime.synchronize();

  const auto stale = runtime.allocate(count * sizeof(float));
  runtime.release(stale);
  runtime.synchronize();
  const auto replacement = runtime.allocate(count * sizeof(float));
  expect_rejection<std::logic_error>([&] {
    (void)runtime.submit(affine, geometry, cudmgkrnl::read<float>(stale),
                         cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(scale),
                         cudmgkrnl::scalar(bias));
  }, "stale generation handle");

  const auto submission = runtime.submit(
      affine, geometry, cudmgkrnl::read<float>(input_handle),
      cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(scale),
      cudmgkrnl::scalar(bias));
  expect_rejection<std::logic_error>([&] { runtime.release(output_handle); },
                                     "release while submission owns buffer");
  expect_rejection<std::invalid_argument>([&] { foreign_runtime.wait(submission); },
                                          "foreign submission handle");
  runtime.wait(submission);
  runtime.download(output_handle, observed.data(), count * sizeof(float));
  check_output(input, observed, scale, bias);
  runtime.release(replacement);

  constexpr float shift_value = 1.125F;
  const auto second = runtime.submit(shift, geometry, cudmgkrnl::read<float>(input_handle),
                                     cudmgkrnl::write<float>(output_handle),
                                     cudmgkrnl::scalar(shift_value));
  runtime.wait(second);
  runtime.download(output_handle, observed.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i) {
    const float expected = input[i] - shift_value;
    if (std::abs(observed[i] - expected) > 1e-6F)
      throw std::runtime_error("ShiftBody CPU oracle mismatch at index " + std::to_string(i));
  }

  const auto doubled = runtime.submit(cudmgkrnl::mapping::make_kernel<DoubleBody>(), geometry,
      cudmgkrnl::read<float>(input_handle), cudmgkrnl::read<float>(input_handle),
      cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(2.0F));
  expect_rejection<std::logic_error>([&] { runtime.release(input_handle); },
                                     "deduplicated read binding remains pinned");
  runtime.wait(doubled);
  runtime.download(output_handle, observed.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i)
    if (std::abs(observed[i] - 4.0F * input[i]) > 1e-6F)
      throw std::runtime_error("repeated read binding CPU oracle mismatch");

  const auto epoch = runtime.begin_epoch();
  expect_rejection<std::logic_error>([&] {
    (void)runtime.submit(shift, geometry, cudmgkrnl::read<float>(input_handle),
                         cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(shift_value));
  }, "ordinary registered submission during persistent epoch");
  runtime.drain_epoch(epoch);

  const auto released = runtime.allocate(count * sizeof(float));
  runtime.release(released);
  expect_rejection<std::logic_error>([&] {
    (void)runtime.submit(shift, geometry, cudmgkrnl::read<float>(input_handle),
                         cudmgkrnl::write<float>(released), cudmgkrnl::scalar(shift_value));
  }, "released buffer");

  runtime.release(input_handle);
  runtime.release(output_handle);
  runtime.shutdown();
  foreign_runtime.release(foreign_handle);
  foreign_runtime.shutdown();
}

void test_capacity() {
  constexpr std::size_t count = 129;
  Runtime runtime({0, {}, 1});
  runtime.start();
  const auto input = runtime.allocate(count * sizeof(float));
  const auto output = runtime.allocate(count * sizeof(float));
  std::vector<float> values(count, 3.0F);
  runtime.upload(input, values.data(), count * sizeof(float));
  const auto kernel = cudmgkrnl::mapping::make_kernel<ShiftBody>();
  const auto first = runtime.submit(kernel, LogicalGeometry{count, 19},
      cudmgkrnl::read<float>(input), cudmgkrnl::write<float>(output), cudmgkrnl::scalar(1.0F));
  expect_rejection<std::length_error>([&] {
    (void)runtime.submit(kernel, LogicalGeometry{count, 19}, cudmgkrnl::read<float>(input),
                         cudmgkrnl::write<float>(output), cudmgkrnl::scalar(2.0F));
  }, "submission capacity");
  runtime.wait(first);
  const auto second = runtime.submit(kernel, LogicalGeometry{count, 19},
      cudmgkrnl::read<float>(input), cudmgkrnl::write<float>(output), cudmgkrnl::scalar(2.0F));
  runtime.wait(second);
  runtime.release(input);
  runtime.release(output);
  runtime.shutdown();
}

}  // namespace

int main() {
  int devices = 0;
  const auto probe = cudaGetDeviceCount(&devices);
  if (probe != cudaSuccess || devices == 0) return 77;
  try {
    run_api_cases();
    test_capacity();
    std::puts("PASS: public typed kernel API ordinary execution and lifecycle");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
