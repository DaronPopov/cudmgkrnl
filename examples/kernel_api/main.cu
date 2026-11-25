#include <cudmgkrnl/kernel.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

struct WeightedFour {
  using contract = cudmgkrnl::mapping::IndependentContract;

  __device__ void operator()(cudmgkrnl::mapping::IndependentContext index, const float *a,
                             const float *b, const float *c, const float *d, float *output,
                             float bias) const {
    const auto i = index.global_index();
    output[i] = a[i] + 0.25F * b[i] - 1.5F * c[i] + 0.75F * d[i] + bias;
  }
};

struct Affine {
  using contract = cudmgkrnl::mapping::IndependentContract;

  __device__ void operator()(cudmgkrnl::mapping::IndependentContext index, const float *input,
                             float *output, float scale, float offset) const {
    const auto i = index.global_index();
    output[i] = input[i] * scale + offset;
  }
};

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

void check(const std::vector<float> &actual, const std::vector<float> &expected,
           const char *label) {
  require(actual.size() == expected.size(), "oracle size mismatch");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const auto tolerance = 1.0e-6F + 1.0e-6F * std::abs(expected[i]);
    if (std::abs(actual[i] - expected[i]) > tolerance)
      throw std::runtime_error(std::string(label) + " mismatch at " + std::to_string(i));
  }
}

} // namespace

int main() {
  try {
    constexpr std::size_t count = 1031;
    const auto bytes = count * sizeof(float);
    std::vector<float> a(count), b(count), c(count), d(count);
    std::vector<float> expected_weighted(count), expected_affine(count);
    std::vector<float> weighted(count), affine(count);
    for (std::size_t i = 0; i < count; ++i) {
      a[i] = static_cast<float>(i % 29) * 0.125F - 1.0F;
      b[i] = static_cast<float>(i % 17) * 0.25F + 0.5F;
      c[i] = static_cast<float>(i % 11) * 0.5F - 2.0F;
      d[i] = static_cast<float>(i % 7) * 0.75F;
      expected_weighted[i] = a[i] + 0.25F * b[i] - 1.5F * c[i] + 0.75F * d[i] + 0.375F;
      expected_affine[i] = a[i] * -1.25F + 2.75F;
    }

    cudmgkrnl::Runtime runtime;
    runtime.start();
    const auto a_buffer = runtime.allocate(bytes);
    const auto b_buffer = runtime.allocate(bytes);
    const auto c_buffer = runtime.allocate(bytes);
    const auto d_buffer = runtime.allocate(bytes);
    const auto weighted_buffer = runtime.allocate(bytes);
    const auto affine_buffer = runtime.allocate(bytes);
    runtime.upload(a_buffer, a.data(), bytes);
    runtime.upload(b_buffer, b.data(), bytes);
    runtime.upload(c_buffer, c.data(), bytes);
    runtime.upload(d_buffer, d.data(), bytes);

    const auto weighted_kernel = cudmgkrnl::mapping::make_kernel<WeightedFour>();
    const auto affine_kernel = cudmgkrnl::mapping::make_kernel<Affine>();
    const cudmgkrnl::mapping::LogicalGeometry geometry{count, 128};
    const auto weighted_args =
        std::tuple{cudmgkrnl::read<float>(a_buffer),         cudmgkrnl::read<float>(b_buffer),
                   cudmgkrnl::read<float>(c_buffer),         cudmgkrnl::read<float>(d_buffer),
                   cudmgkrnl::write<float>(weighted_buffer), cudmgkrnl::scalar(0.375F)};
    const auto affine_args =
        std::tuple{cudmgkrnl::read<float>(a_buffer), cudmgkrnl::write<float>(affine_buffer),
                   cudmgkrnl::scalar(-1.25F), cudmgkrnl::scalar(2.75F)};

    runtime.register_kernel(weighted_kernel, std::get<0>(weighted_args), std::get<1>(weighted_args),
                            std::get<2>(weighted_args), std::get<3>(weighted_args),
                            std::get<4>(weighted_args), std::get<5>(weighted_args));
    runtime.register_kernel(affine_kernel, std::get<0>(affine_args), std::get<1>(affine_args),
                            std::get<2>(affine_args), std::get<3>(affine_args));

    auto submitted = runtime.submit(weighted_kernel, geometry, std::get<0>(weighted_args),
                                    std::get<1>(weighted_args), std::get<2>(weighted_args),
                                    std::get<3>(weighted_args), std::get<4>(weighted_args),
                                    std::get<5>(weighted_args));
    runtime.wait(submitted);
    submitted =
        runtime.submit(affine_kernel, geometry, std::get<0>(affine_args), std::get<1>(affine_args),
                       std::get<2>(affine_args), std::get<3>(affine_args));
    runtime.wait(submitted);
    runtime.download(weighted_buffer, weighted.data(), bytes);
    runtime.download(affine_buffer, affine.data(), bytes);
    check(weighted, expected_weighted, "ordinary weighted-four");
    check(affine, expected_affine, "ordinary affine");

    const auto epoch = runtime.begin_epoch();
    const auto weighted_submission = runtime.submit(
        weighted_kernel, geometry, std::get<0>(weighted_args), std::get<1>(weighted_args),
        std::get<2>(weighted_args), std::get<3>(weighted_args), std::get<4>(weighted_args),
        std::get<5>(weighted_args));
    const auto affine_submission =
        runtime.submit(affine_kernel, geometry, std::get<0>(affine_args), std::get<1>(affine_args),
                       std::get<2>(affine_args), std::get<3>(affine_args));
    runtime.wait(weighted_submission);
    runtime.wait(affine_submission);
    runtime.drain_epoch(epoch);
    runtime.download(weighted_buffer, weighted.data(), bytes);
    runtime.download(affine_buffer, affine.data(), bytes);
    check(weighted, expected_weighted, "resident weighted-four");
    check(affine, expected_affine, "resident affine");

    runtime.release(a_buffer);
    runtime.release(b_buffer);
    runtime.release(c_buffer);
    runtime.release(d_buffer);
    runtime.release(weighted_buffer);
    runtime.release(affine_buffer);
    runtime.shutdown();
    std::cout << "external kernel API example passed ordinary and resident CPU oracles\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "external kernel API example failed: " << error.what() << '\n';
    return 1;
  }
}
