#include "cudmgkrnl/kernel.hpp"
#include "cudmgkrnl/mapping/reduction.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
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
  __device__ void operator()(IndependentContext index, const float *input, float *output,
                             float scale, float bias) const {
    const auto i = index.global_index();
    output[i] = input[i] * scale + bias;
  }
};

struct ShiftBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext index, const float *input, float *output,
                             float shift) const {
    const auto i = index.global_index();
    output[i] = input[i] - shift;
  }
};

struct DoubleBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext index, const float *first, const float *second,
                             float *output, float multiplier) const {
    const auto i = index.global_index();
    output[i] = (first[i] + second[i]) * multiplier;
  }
};

struct FiveBufferBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext index, const float *a, const float *b,
                             const float *c, const float *d, float *output, float factor) const {
    const auto i = index.global_index();
    output[i] = (a[i] + b[i] - c[i] + d[i]) * factor;
  }
};

struct FourBindingBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext index, const float *a, const float *b,
                             const float *c, float *output) const {
    const auto i = index.global_index();
    output[i] = a[i] + b[i] - c[i];
  }
};

struct OneBufferBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext index, float *values, float factor) const {
    const auto i = index.global_index();
    values[i] *= factor;
  }
};

struct EightBindingBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext index, const float *a, const float *b,
                             const float *c, const float *d, const float *e, const float *f,
                             const float *g, float *output, float factor) const {
    const auto i = index.global_index();
    output[i] = (a[i] + b[i] + c[i] + d[i] + e[i] + f[i] + g[i]) * factor;
  }
};

struct HugeElement {
  unsigned char bytes[1U << 27];
};
struct HugeReadBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext, const HugeElement *) const {}
};

struct NineBufferBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext, const float *, const float *, const float *,
                             const float *, const float *, const float *, const float *,
                             const float *, float *, float) const {}
};

struct NoBufferBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext) const {}
};

struct BadSignatureBody {
  using contract = IndependentContract;
  __device__ void operator()(IndependentContext, const int *) const {}
};

struct WrongScopeBody {
  using contract = cudmgkrnl::mapping::BlockContract;
  __device__ void operator()(IndependentContext, const float *, float *, float) const {}
};

struct alignas(32) OverAlignedScalar {
  unsigned char bytes[32];
};

using ReadFloat = decltype(cudmgkrnl::read<float>(BufferHandle{}));
using WriteFloat = decltype(cudmgkrnl::write<float>(BufferHandle{}));
using Scale = cudmgkrnl::ScalarArgument<float>;
using InvalidAccess = cudmgkrnl::BufferBinding<float, static_cast<AccessMode>(255)>;
static_assert(cudmgkrnl::kernel_detail::independent_body<AffineBody>());
static_assert(cudmgkrnl::kernel_detail::supported_argument_v<ReadFloat>);
static_assert(cudmgkrnl::kernel_detail::supported_argument_v<WriteFloat>);
static_assert(cudmgkrnl::kernel_detail::supported_argument_v<Scale>);
static_assert(cudmgkrnl::kernel_detail::packed_argument_size<ReadFloat, WriteFloat, Scale>() == 24);
static_assert(cudmgkrnl::kernel_detail::body_signature_valid<AffineBody, const float *, float *,
                                                             float, float>());
static_assert(
    cudmgkrnl::valid_kernel_definition_v<AffineBody, ReadFloat, WriteFloat, Scale, Scale>);
static_assert(
    !cudmgkrnl::valid_kernel_definition_v<BadSignatureBody, ReadFloat, WriteFloat, Scale>);
static_assert(!cudmgkrnl::valid_kernel_definition_v<WrongScopeBody, ReadFloat, WriteFloat, Scale>);
static_assert(!cudmgkrnl::kernel_detail::supported_argument_v<std::string>);
static_assert(!cudmgkrnl::kernel_detail::supported_argument_v<cudmgkrnl::ScalarArgument<float *>>);
static_assert(!cudmgkrnl::kernel_detail::supported_argument_v<InvalidAccess>);
using OverAlignedArgument = cudmgkrnl::ScalarArgument<OverAlignedScalar>;
static_assert(!cudmgkrnl::kernel_detail::supported_argument_v<OverAlignedArgument>);
static_assert(cudmgkrnl::kernel_detail::packed_argument_alignment<OverAlignedArgument>() >
              cudmgkrnl::kKernelArgumentAlignmentLimit);
static_assert(
    !cudmgkrnl::valid_kernel_definition_v<AffineBody, ReadFloat, WriteFloat, OverAlignedArgument>);
constexpr bool nine_bindings_valid =
    cudmgkrnl::valid_kernel_definition_v<AffineBody, ReadFloat, ReadFloat, ReadFloat, ReadFloat,
                                         ReadFloat, ReadFloat, ReadFloat, ReadFloat, WriteFloat,
                                         Scale, Scale>;
static_assert(!nine_bindings_valid);
static_assert(!cudmgkrnl::valid_kernel_definition_v<NineBufferBody, ReadFloat, ReadFloat, ReadFloat,
                                                    ReadFloat, ReadFloat, ReadFloat, ReadFloat,
                                                    ReadFloat, WriteFloat, Scale>);
static_assert(cudmgkrnl::valid_kernel_definition_v<EightBindingBody, ReadFloat, ReadFloat,
                                                   ReadFloat, ReadFloat, ReadFloat, ReadFloat,
                                                   ReadFloat, WriteFloat, Scale>);
static_assert(cudmgkrnl::valid_kernel_definition_v<FourBindingBody, ReadFloat, ReadFloat, ReadFloat,
                                                   WriteFloat>);
static_assert(cudmgkrnl::valid_kernel_definition_v<
              OneBufferBody, cudmgkrnl::BufferBinding<float, AccessMode::ReadWrite>, Scale>);
static_assert(!cudmgkrnl::valid_kernel_definition_v<NoBufferBody>);
static_assert(cudmgkrnl::valid_kernel_definition_v<
              HugeReadBody, cudmgkrnl::BufferBinding<HugeElement, AccessMode::Read>>);
static_assert(cudmgkrnl::kernel_detail::packed_argument_size<
                  ReadFloat, WriteFloat, Scale, Scale, Scale, Scale, Scale, Scale, Scale, Scale,
                  Scale, Scale, Scale, Scale, Scale, Scale, Scale, Scale, Scale, Scale>() == 88);

template <std::size_t... I> consteval bool oversized_pack_rejected(std::index_sequence<I...>) {
  return !cudmgkrnl::valid_kernel_definition_v<
      AffineBody, ReadFloat, WriteFloat,
      decltype((static_cast<void>(I), cudmgkrnl::ScalarArgument<std::uint64_t>{}))...>;
}
static_assert(oversized_pack_rejected(std::make_index_sequence<15>{}));
static_assert(cudmgkrnl::kernel_detail::packed_argument_alignment<ReadFloat, WriteFloat, Scale>() <=
              cudmgkrnl::kKernelArgumentAlignmentLimit);

template <class Exception, class Function>
void expect_rejection(Function &&function, const char *label) {
  try {
    function();
  } catch (const Exception &) {
    return;
  }
  throw std::runtime_error(std::string("expected rejection: ") + label);
}

void check_output(const std::vector<float> &input, const std::vector<float> &output, float scale,
                  float bias) {
  for (std::size_t i = 0; i < input.size(); ++i) {
    const float expected = input[i] * scale + bias;
    if (std::abs(output[i] - expected) > 1e-6F)
      throw std::runtime_error("AffineBody CPU oracle mismatch at index " + std::to_string(i));
  }
}

void run_api_cases() {
  constexpr std::size_t count = 257;
  const LogicalGeometry geometry{count, 37};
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

  auto one_values = input;
  const auto one_handle = runtime.allocate(count * sizeof(float));
  runtime.upload(one_handle, one_values.data(), count * sizeof(float));
  const auto one_submission =
      runtime.submit(cudmgkrnl::mapping::make_kernel<OneBufferBody>(), geometry,
                     cudmgkrnl::read_write<float>(one_handle), cudmgkrnl::scalar(1.25F));
  runtime.wait(one_submission);
  runtime.download(one_handle, one_values.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i)
    if (std::abs(one_values[i] - input[i] * 1.25F) > 1e-6F)
      throw std::runtime_error("OneBufferBody CPU oracle mismatch");
  runtime.release(one_handle);

  expect_rejection<std::overflow_error>(
      [&] {
        (void)runtime.submit(cudmgkrnl::mapping::make_kernel<HugeReadBody>(),
                             LogicalGeometry{std::uint64_t{0x7fffffff} * 128, 128},
                             cudmgkrnl::read<HugeElement>(input_handle));
      },
      "overflow-safe required extent calculation");

  const auto affine = cudmgkrnl::mapping::make_kernel<AffineBody>();
  const auto shift = cudmgkrnl::mapping::make_kernel<ShiftBody>();
  constexpr float scale = 1.75F;
  constexpr float bias = -0.375F;

  expect_rejection<std::invalid_argument>(
      [&] {
        (void)runtime.submit(affine, geometry, cudmgkrnl::read<float>(input_handle),
                             cudmgkrnl::write<float>(foreign_handle), cudmgkrnl::scalar(scale),
                             cudmgkrnl::scalar(bias));
      },
      "foreign Runtime buffer");
  expect_rejection<std::invalid_argument>(
      [&] {
        (void)runtime.submit(cudmgkrnl::mapping::make_kernel<DoubleBody>(), geometry,
                             cudmgkrnl::read<float>(input_handle),
                             cudmgkrnl::read<float>(foreign_handle),
                             cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(2.0F));
      },
      "foreign Runtime buffer in middle binding");
  expect_rejection<std::invalid_argument>(
      [&] {
        (void)runtime.submit(affine, geometry, cudmgkrnl::read<float>(input_handle),
                             cudmgkrnl::write<float>(input_handle), cudmgkrnl::scalar(scale),
                             cudmgkrnl::scalar(bias));
      },
      "read/write alias");
  expect_rejection<std::invalid_argument>(
      [&] {
        (void)runtime.submit(affine, LogicalGeometry{0, 37}, cudmgkrnl::read<float>(input_handle),
                             cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(scale),
                             cudmgkrnl::scalar(bias));
      },
      "zero work extent");
  expect_rejection<std::invalid_argument>(
      [&] {
        (void)runtime.submit(affine, LogicalGeometry{count, 0},
                             cudmgkrnl::read<float>(input_handle),
                             cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(scale),
                             cudmgkrnl::scalar(bias));
      },
      "zero logical block size");

  const auto undersized = runtime.allocate((count - 1) * sizeof(float));
  expect_rejection<std::out_of_range>(
      [&] {
        (void)runtime.submit(affine, geometry, cudmgkrnl::read<float>(input_handle),
                             cudmgkrnl::write<float>(undersized), cudmgkrnl::scalar(scale),
                             cudmgkrnl::scalar(bias));
      },
      "undersized output");
  runtime.release(undersized);
  runtime.synchronize();

  const auto stale = runtime.allocate(count * sizeof(float));
  runtime.release(stale);
  runtime.synchronize();
  const auto replacement = runtime.allocate(count * sizeof(float));
  expect_rejection<std::logic_error>(
      [&] {
        (void)runtime.submit(affine, geometry, cudmgkrnl::read<float>(stale),
                             cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(scale),
                             cudmgkrnl::scalar(bias));
      },
      "stale generation handle");

  const auto submission = runtime.submit(affine, geometry, cudmgkrnl::read<float>(input_handle),
                                         cudmgkrnl::write<float>(output_handle),
                                         cudmgkrnl::scalar(scale), cudmgkrnl::scalar(bias));
  expect_rejection<std::logic_error>([&] { runtime.release(output_handle); },
                                     "release while submission owns buffer");
  expect_rejection<std::invalid_argument>([&] { foreign_runtime.wait(submission); },
                                          "foreign submission handle");
  runtime.wait(submission);
  runtime.download(output_handle, observed.data(), count * sizeof(float));
  check_output(input, observed, scale, bias);
  runtime.release(replacement);

  constexpr float shift_value = 1.125F;
  const auto second =
      runtime.submit(shift, geometry, cudmgkrnl::read<float>(input_handle),
                     cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(shift_value));
  runtime.wait(second);
  runtime.download(output_handle, observed.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i) {
    const float expected = input[i] - shift_value;
    if (std::abs(observed[i] - expected) > 1e-6F)
      throw std::runtime_error("ShiftBody CPU oracle mismatch at index " + std::to_string(i));
  }

  const auto doubled =
      runtime.submit(cudmgkrnl::mapping::make_kernel<DoubleBody>(), geometry,
                     cudmgkrnl::read<float>(input_handle), cudmgkrnl::read<float>(input_handle),
                     cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(2.0F));
  expect_rejection<std::logic_error>([&] { runtime.release(input_handle); },
                                     "deduplicated read binding remains pinned");
  runtime.wait(doubled);
  runtime.download(output_handle, observed.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i)
    if (std::abs(observed[i] - 4.0F * input[i]) > 1e-6F)
      throw std::runtime_error("repeated read binding CPU oracle mismatch");

  cudmgkrnl::WorkloadDescriptor add_alias{};
  add_alias.operation = cudmgkrnl::WorkloadOperation::AddFloat;
  add_alias.input_a = input_handle;
  add_alias.input_b = input_handle;
  add_alias.output = output_handle;
  add_alias.element_count = count;
  const auto built_in_alias = runtime.submit(add_alias);
  expect_rejection<std::logic_error>([&] { runtime.release(input_handle); },
                                     "built-in repeated read reference remains pinned");
  runtime.wait(built_in_alias);
  runtime.download(output_handle, observed.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i)
    if (std::abs(observed[i] - 2.0F * input[i]) > 1e-6F)
      throw std::runtime_error("built-in duplicate input AddFloat oracle mismatch");

  // Four distinct inputs plus one output exercise a generic body beyond the
  // original three-reference capacity.
  std::array<std::vector<float>, 4> inputs;
  std::array<BufferHandle, 4> input_handles{};
  for (std::size_t b = 0; b < inputs.size(); ++b) {
    inputs[b].resize(count);
    for (std::size_t i = 0; i < count; ++i)
      inputs[b][i] = static_cast<float>((i + 3 * b) % 23) * 0.125F;
    input_handles[b] = runtime.allocate(count * sizeof(float));
    runtime.upload(input_handles[b], inputs[b].data(), count * sizeof(float));
  }
  const auto five_output = runtime.allocate(count * sizeof(float));
  const auto five_submission = runtime.submit(
      cudmgkrnl::mapping::make_kernel<FiveBufferBody>(), geometry,
      cudmgkrnl::read<float>(input_handles[0]), cudmgkrnl::read<float>(input_handles[1]),
      cudmgkrnl::read<float>(input_handles[2]), cudmgkrnl::read<float>(input_handles[3]),
      cudmgkrnl::write<float>(five_output), cudmgkrnl::scalar(1.375F));
  expect_rejection<std::logic_error>([&] { runtime.release(input_handles[3]); },
                                     "fifth buffer binding pinned");
  runtime.wait(five_submission);
  std::vector<float> multi_output(count);
  runtime.download(five_output, multi_output.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i) {
    const float expected = (inputs[0][i] + inputs[1][i] - inputs[2][i] + inputs[3][i]) * 1.375F;
    if (std::abs(multi_output[i] - expected) > 1e-6F)
      throw std::runtime_error("FiveBufferBody CPU oracle mismatch");
  }
  const auto four_submission = runtime.submit(
      cudmgkrnl::mapping::make_kernel<FourBindingBody>(), geometry,
      cudmgkrnl::read<float>(input_handles[0]), cudmgkrnl::read<float>(input_handles[1]),
      cudmgkrnl::read<float>(input_handles[2]), cudmgkrnl::write<float>(five_output));
  runtime.wait(four_submission);
  runtime.download(five_output, multi_output.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i) {
    const float expected = inputs[0][i] + inputs[1][i] - inputs[2][i];
    if (std::abs(multi_output[i] - expected) > 1e-6F)
      throw std::runtime_error("FourBindingBody CPU oracle mismatch");
  }
  for (const auto handle : input_handles)
    runtime.release(handle);
  runtime.release(five_output);

  // Seven distinct reads plus an output exercise all eight logical bindings.
  std::array<std::vector<float>, 7> eight_inputs;
  std::array<BufferHandle, 7> eight_handles{};
  for (std::size_t b = 0; b < eight_inputs.size(); ++b) {
    eight_inputs[b].resize(count);
    for (std::size_t i = 0; i < count; ++i)
      eight_inputs[b][i] = static_cast<float>((i * (b + 2) + b) % 31) * 0.0625F;
    eight_handles[b] = runtime.allocate(count * sizeof(float));
    runtime.upload(eight_handles[b], eight_inputs[b].data(), count * sizeof(float));
  }
  const auto eight_output = runtime.allocate(count * sizeof(float));
  const auto eight_kernel = cudmgkrnl::mapping::make_kernel<EightBindingBody>();
  const auto eight_geometry = LogicalGeometry{count, 41};
  const auto submit_eight = [&] {
    return runtime.submit(
        eight_kernel, eight_geometry, cudmgkrnl::read<float>(eight_handles[0]),
        cudmgkrnl::read<float>(eight_handles[1]), cudmgkrnl::read<float>(eight_handles[2]),
        cudmgkrnl::read<float>(eight_handles[3]), cudmgkrnl::read<float>(eight_handles[4]),
        cudmgkrnl::read<float>(eight_handles[5]), cudmgkrnl::read<float>(eight_handles[6]),
        cudmgkrnl::write<float>(eight_output), cudmgkrnl::scalar(0.875F));
  };
  expect_rejection<std::invalid_argument>(
      [&] {
        (void)runtime.submit(
            eight_kernel, eight_geometry, cudmgkrnl::read<float>(eight_handles[0]),
            cudmgkrnl::read<float>(eight_handles[1]), cudmgkrnl::read<float>(eight_handles[2]),
            cudmgkrnl::read<float>(eight_handles[3]), cudmgkrnl::read<float>(eight_handles[4]),
            cudmgkrnl::read<float>(eight_handles[5]), cudmgkrnl::read<float>(eight_handles[6]),
            cudmgkrnl::write<float>(foreign_handle), cudmgkrnl::scalar(0.875F));
      },
      "invalid eighth binding rolls back before pinning");
  for (const auto handle : eight_handles)
    runtime.release(handle);
  for (std::size_t b = 0; b < eight_inputs.size(); ++b) {
    eight_handles[b] = runtime.allocate(count * sizeof(float));
    runtime.upload(eight_handles[b], eight_inputs[b].data(), count * sizeof(float));
  }
  const auto eight_submission = submit_eight();
  expect_rejection<std::logic_error>([&] { runtime.release(eight_handles[0]); },
                                     "eight-binding submission pins first allocation");
  runtime.wait(eight_submission);
  runtime.download(eight_output, multi_output.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i) {
    float sum = 0.0F;
    for (const auto &values : eight_inputs)
      sum += values[i];
    if (std::abs(multi_output[i] - sum * 0.875F) > 2e-6F)
      throw std::runtime_error("EightBindingBody CPU oracle mismatch");
  }
  const auto repeated_eight = submit_eight();
  runtime.wait(repeated_eight);
  for (const auto handle : eight_handles)
    runtime.release(handle);
  runtime.release(eight_output);

  const auto released = runtime.allocate(count * sizeof(float));
  runtime.release(released);
  expect_rejection<std::logic_error>(
      [&] {
        (void)runtime.submit(shift, geometry, cudmgkrnl::read<float>(input_handle),
                             cudmgkrnl::write<float>(released), cudmgkrnl::scalar(shift_value));
      },
      "released buffer");

  runtime.release(input_handle);
  runtime.release(output_handle);
  runtime.shutdown();
  foreign_runtime.release(foreign_handle);
  foreign_runtime.shutdown();
}

void run_resident_api_cases(std::uint32_t ctas) {
  constexpr std::size_t count = 1003;
  Runtime runtime({0, {}, 16, ctas});
  runtime.start();
  Runtime foreign_runtime;
  foreign_runtime.start();
  std::vector<float> input(count), output(count, -77.0F), observed(count);
  for (std::size_t i = 0; i < count; ++i)
    input[i] = static_cast<float>(static_cast<int>(i % 53) - 26) * 0.125F;
  const auto input_handle = runtime.allocate(count * sizeof(float));
  const auto output_handle = runtime.allocate(count * sizeof(float));
  const auto undersized_handle = runtime.allocate((count - 1) * sizeof(float));
  const auto foreign_handle = foreign_runtime.allocate(count * sizeof(float));
  const auto builtin_output = runtime.allocate(count * sizeof(float));
  const auto duplicate_output = runtime.allocate(count * sizeof(float));
  const auto sum_output = runtime.allocate(sizeof(float));
  runtime.upload(input_handle, input.data(), count * sizeof(float));
  runtime.upload(output_handle, output.data(), count * sizeof(float));
  std::array<BufferHandle, 7> eight_handles{};
  std::array<std::vector<float>, 7> eight_inputs{};
  for (std::size_t binding = 0; binding < eight_handles.size(); ++binding) {
    eight_inputs[binding].resize(count);
    for (std::size_t i = 0; i < count; ++i)
      eight_inputs[binding][i] = static_cast<float>(static_cast<int>((i + 7 * binding) % 41) - 20) *
                                 (0.125F + static_cast<float>(binding) * 0.03125F);
    eight_handles[binding] = runtime.allocate(count * sizeof(float));
    runtime.upload(eight_handles[binding], eight_inputs[binding].data(), count * sizeof(float));
  }
  const auto eight_output = runtime.allocate(count * sizeof(float));
  const auto stale_handle = runtime.allocate(count * sizeof(float));
  runtime.release(stale_handle);
  runtime.synchronize();

  const auto shift = cudmgkrnl::mapping::make_kernel<ShiftBody>();
  const auto affine = cudmgkrnl::mapping::make_kernel<AffineBody>();
  const auto eight_body = cudmgkrnl::mapping::make_kernel<EightBindingBody>();
  const auto double_body = cudmgkrnl::mapping::make_kernel<DoubleBody>();
  runtime.register_kernel(shift, cudmgkrnl::read<float>(input_handle),
                          cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(0.375F));
  runtime.register_kernel(affine, cudmgkrnl::read<float>(input_handle),
                          cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(1.0F),
                          cudmgkrnl::scalar(0.0F));
  runtime.register_kernel(double_body, cudmgkrnl::read<float>(input_handle),
                          cudmgkrnl::read<float>(input_handle),
                          cudmgkrnl::write<float>(duplicate_output), cudmgkrnl::scalar(2.0F));
  runtime.register_kernel(
      eight_body, cudmgkrnl::read<float>(eight_handles[0]),
      cudmgkrnl::read<float>(eight_handles[1]), cudmgkrnl::read<float>(eight_handles[2]),
      cudmgkrnl::read<float>(eight_handles[3]), cudmgkrnl::read<float>(eight_handles[4]),
      cudmgkrnl::read<float>(eight_handles[5]), cudmgkrnl::read<float>(eight_handles[6]),
      cudmgkrnl::write<float>(eight_output), cudmgkrnl::scalar(0.625F));
  const auto epoch = runtime.begin_epoch();
  std::this_thread::sleep_for(std::chrono::milliseconds(2)); // Idle-to-active transition.
  expect_rejection<std::logic_error>(
      [&] {
        runtime.register_kernel(shift, cudmgkrnl::read<float>(input_handle),
                                cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(0.375F));
      },
      "registration during active epoch");
  expect_rejection<std::logic_error>(
      [&] {
        (void)runtime.submit(
            cudmgkrnl::mapping::make_kernel<FourBindingBody>(), LogicalGeometry{count, 32},
            cudmgkrnl::read<float>(input_handle), cudmgkrnl::read<float>(input_handle),
            cudmgkrnl::read<float>(input_handle), cudmgkrnl::write<float>(output_handle));
      },
      "unregistered device entrypoint during active epoch");
  expect_rejection<std::invalid_argument>(
      [&] {
        (void)runtime.submit(shift, LogicalGeometry{count, 29},
                             cudmgkrnl::read<float>(input_handle),
                             cudmgkrnl::write<float>(input_handle), cudmgkrnl::scalar(0.25F));
      },
      "resident read/write alias rejection");
  expect_rejection<std::logic_error>(
      [&] {
        (void)runtime.submit(shift, LogicalGeometry{count, 29},
                             cudmgkrnl::read<float>(stale_handle),
                             cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(0.25F));
      },
      "resident stale generation rejection");
  expect_rejection<std::invalid_argument>(
      [&] {
        (void)runtime.submit(shift, LogicalGeometry{count, 29},
                             cudmgkrnl::read<float>(foreign_handle),
                             cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(0.25F));
      },
      "resident foreign Runtime handle rejection");
  expect_rejection<std::out_of_range>(
      [&] {
        (void)runtime.submit(shift, LogicalGeometry{count, 29},
                             cudmgkrnl::read<float>(input_handle),
                             cudmgkrnl::write<float>(undersized_handle), cudmgkrnl::scalar(0.25F));
      },
      "resident undersized allocation rejection");
  float final_scale = 0.0F;
  float final_bias = 0.0F;
  for (int iteration = 0; iteration < 4; ++iteration) {
    const float amount = 0.25F + static_cast<float>(iteration) * 0.125F;
    const auto shifted =
        runtime.submit(shift, LogicalGeometry{count, 37}, cudmgkrnl::read<float>(input_handle),
                       cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(amount));
    runtime.wait(shifted);
    final_scale = 1.25F + static_cast<float>(iteration) * 0.25F;
    final_bias = -0.5F + static_cast<float>(iteration) * 0.125F;
    const auto transformed =
        runtime.submit(affine, LogicalGeometry{count, 73}, cudmgkrnl::read<float>(input_handle),
                       cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(final_scale),
                       cudmgkrnl::scalar(final_bias));
    runtime.wait(transformed);
  }
  for (std::uint32_t ticket = 0; ticket < 1025; ++ticket) {
    const auto wrap =
        runtime.submit(shift, LogicalGeometry{count, 37}, cudmgkrnl::read<float>(input_handle),
                       cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(0.375F));
    runtime.wait(wrap);
  }
  const auto after_wrap =
      runtime.submit(affine, LogicalGeometry{count, 73}, cudmgkrnl::read<float>(input_handle),
                     cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(final_scale),
                     cudmgkrnl::scalar(final_bias));
  runtime.wait(after_wrap);
  const auto eight_submission = runtime.submit(
      eight_body, LogicalGeometry{count, 41}, cudmgkrnl::read<float>(eight_handles[0]),
      cudmgkrnl::read<float>(eight_handles[1]), cudmgkrnl::read<float>(eight_handles[2]),
      cudmgkrnl::read<float>(eight_handles[3]), cudmgkrnl::read<float>(eight_handles[4]),
      cudmgkrnl::read<float>(eight_handles[5]), cudmgkrnl::read<float>(eight_handles[6]),
      cudmgkrnl::write<float>(eight_output), cudmgkrnl::scalar(0.625F));
  runtime.wait(eight_submission);
  const auto duplicate_submission =
      runtime.submit(double_body, LogicalGeometry{count, 53}, cudmgkrnl::read<float>(input_handle),
                     cudmgkrnl::read<float>(input_handle),
                     cudmgkrnl::write<float>(duplicate_output), cudmgkrnl::scalar(2.0F));
  runtime.wait(duplicate_submission);

  cudmgkrnl::WorkloadDescriptor add{};
  add.operation = cudmgkrnl::WorkloadOperation::AddFloat;
  add.input_a = input_handle;
  add.input_b = input_handle;
  add.output = builtin_output;
  add.element_count = count;
  const auto builtin_add = runtime.submit(add);
  runtime.wait(builtin_add);
  const auto reduction =
      runtime.submit(cudmgkrnl::mapping::SumFloatDescriptor{builtin_output, sum_output, count});
  runtime.wait(reduction);
  runtime.drain_epoch(epoch);
  runtime.download(output_handle, observed.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i) {
    const auto expected = input[i] * final_scale + final_bias;
    if (std::abs(observed[i] - expected) > 1e-6F)
      throw std::runtime_error("resident AffineBody CPU oracle mismatch");
  }
  std::vector<float> eight_observed(count);
  runtime.download(eight_output, eight_observed.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i) {
    float sum = 0.0F;
    for (const auto &values : eight_inputs)
      sum += values[i];
    if (std::abs(eight_observed[i] - sum * 0.625F) > 2e-6F)
      throw std::runtime_error("resident eight-binding CPU oracle mismatch");
  }
  runtime.download(duplicate_output, observed.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i)
    if (std::abs(observed[i] - 4.0F * input[i]) > 1e-6F)
      throw std::runtime_error("resident duplicate-read CPU oracle mismatch");
  float sum_observed = 0.0F;
  runtime.download(sum_output, &sum_observed, sizeof(sum_observed));
  double expected_sum = 0.0;
  for (const auto value : input)
    expected_sum += 2.0 * value;
  if (std::abs(sum_observed - static_cast<float>(expected_sum)) > 1e-4F)
    throw std::runtime_error("mixed resident AddFloat/SumFloat oracle mismatch");

  const auto next_epoch = runtime.begin_epoch();
  const auto sequential =
      runtime.submit(shift, LogicalGeometry{count, 29}, cudmgkrnl::read<float>(input_handle),
                     cudmgkrnl::write<float>(output_handle), cudmgkrnl::scalar(0.75F));
  runtime.wait(sequential);
  runtime.drain_epoch(next_epoch);
  runtime.download(output_handle, observed.data(), count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i)
    if (std::abs(observed[i] - (input[i] - 0.75F)) > 1e-6F)
      throw std::runtime_error("registered kernel sequential-epoch oracle mismatch");
  runtime.release(input_handle);
  runtime.release(output_handle);
  runtime.release(undersized_handle);
  runtime.release(builtin_output);
  runtime.release(duplicate_output);
  runtime.release(sum_output);
  runtime.release(eight_output);
  for (const auto handle : eight_handles)
    runtime.release(handle);
  foreign_runtime.release(foreign_handle);
  foreign_runtime.shutdown();
  runtime.shutdown();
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
  const auto first =
      runtime.submit(kernel, LogicalGeometry{count, 19}, cudmgkrnl::read<float>(input),
                     cudmgkrnl::write<float>(output), cudmgkrnl::scalar(1.0F));
  expect_rejection<std::length_error>(
      [&] {
        (void)runtime.submit(kernel, LogicalGeometry{count, 19}, cudmgkrnl::read<float>(input),
                             cudmgkrnl::write<float>(output), cudmgkrnl::scalar(2.0F));
      },
      "submission capacity");
  runtime.wait(first);
  const auto second =
      runtime.submit(kernel, LogicalGeometry{count, 19}, cudmgkrnl::read<float>(input),
                     cudmgkrnl::write<float>(output), cudmgkrnl::scalar(2.0F));
  runtime.wait(second);
  runtime.release(input);
  runtime.release(output);
  runtime.shutdown();
}

} // namespace

int main() {
  int devices = 0;
  const auto probe = cudaGetDeviceCount(&devices);
  if (probe != cudaSuccess || devices == 0)
    return 77;
  try {
    run_api_cases();
    test_capacity();
    run_resident_api_cases(1);
    run_resident_api_cases(4);
    run_resident_api_cases(8);
    std::puts("PASS: public typed kernel API ordinary/resident execution and lifecycle");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
