#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ForwardAsBackwardDataFilter.h"
#include "Utilities/Expression/FusedEquation.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                           \
    do {                                                                                                                 \
        int cuda_device_count_for_test = 0;                                                                              \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test);                        \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {                                     \
            GTEST_SKIP() << "CUDA device is required for Conv3D spatial execution tests.";                              \
        }                                                                                                                \
    } while (false)

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

uint64_t numel(const std::vector<uint64_t>& dims) {
    uint64_t count = 1;
    for (uint64_t dim : dims) {
        count *= dim;
    }
    return count;
}

Tensor makeGpuTensor(const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    if (numel(dims) != values.size()) {
        throw std::runtime_error("makeGpuTensor value count mismatch.");
    }
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
    auto* cpu_ptr = static_cast<float*>(cpu.getMemPtr());
    for (size_t i = 0; i < values.size(); ++i) {
        cpu_ptr[i] = values[i];
    }

    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> copyToCpu(const Tensor& gpu, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(gpu.getDataType(), gpu.getDimensions()));
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();

    std::vector<float> values(numel(cpu.getDimensions()));
    const auto* cpu_ptr = static_cast<const float*>(cpu.getMemPtr());
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = cpu_ptr[i];
    }
    return values;
}

// FP32-compute convolutions may run on TF32 tensor cores (owner's decision, 2026-11-29), which keep ten bits of an operand's
// mantissa. The operands here are multiples of a power of two, exact in them.
void expectAllClose(const std::vector<float>& actual, const std::vector<float>& expected, float tolerance = 1.0e-3F) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], tolerance) << "index " << i;
    }
}

uint64_t outputExtent(uint64_t input,
                      uint64_t filter,
                      int32_t stride,
                      int32_t dilation,
                      int32_t pre_padding,
                      int32_t post_padding) {
    const int64_t effective_filter = static_cast<int64_t>(dilation) * (static_cast<int64_t>(filter) - 1) + 1;
    const int64_t numerator = static_cast<int64_t>(input) + pre_padding + post_padding - effective_filter;
    if (numerator < 0) {
        throw std::runtime_error("CPU reference Conv3D produced negative output extent.");
    }
    return static_cast<uint64_t>(numerator / stride + 1);
}

// Conv3d is channels-last: data [N, D, H, W, C] and filters [K, T, R, S, C/groups], both indexed here by
// (outer, channel, depth, row, column).
size_t ndhwcIndex(uint64_t n,
                  uint64_t c,
                  uint64_t d,
                  uint64_t h,
                  uint64_t w,
                  uint64_t channels,
                  uint64_t depth,
                  uint64_t height,
                  uint64_t width) {
    return static_cast<size_t>(((((n * depth + d) * height + h) * width + w) * channels) + c);
}

std::vector<float> conv3dForwardReference(const std::vector<float>& input,
                                          const std::vector<float>& filter,
                                          uint64_t n_count,
                                          uint64_t c_count,
                                          uint64_t input_d,
                                          uint64_t input_h,
                                          uint64_t input_w,
                                          uint64_t k_count,
                                          uint64_t filter_d,
                                          uint64_t filter_h,
                                          uint64_t filter_w,
                                          const ConvolutionSpatial3d& spatial,
                                          uint64_t groups) {
    const uint64_t output_d = outputExtent(input_d,
                                           filter_d,
                                           spatial.stride_d,
                                           spatial.dilation_d,
                                           spatial.pre_padding_d,
                                           spatial.post_padding_d);
    const uint64_t output_h = outputExtent(input_h,
                                           filter_h,
                                           spatial.stride_h,
                                           spatial.dilation_h,
                                           spatial.pre_padding_h,
                                           spatial.post_padding_h);
    const uint64_t output_w = outputExtent(input_w,
                                           filter_w,
                                           spatial.stride_w,
                                           spatial.dilation_w,
                                           spatial.pre_padding_w,
                                           spatial.post_padding_w);
    if (groups == 0 || c_count % groups != 0 || k_count % groups != 0) {
        throw std::runtime_error("Grouped Conv3D forward reference received invalid channel geometry.");
    }
    const uint64_t c_per_group = c_count / groups;
    const uint64_t k_per_group = k_count / groups;
    std::vector<float> output(n_count * k_count * output_d * output_h * output_w, 0.0F);

    for (uint64_t n = 0; n < n_count; ++n) {
        for (uint64_t k = 0; k < k_count; ++k) {
            const uint64_t group = k / k_per_group;
            for (uint64_t od = 0; od < output_d; ++od) {
                for (uint64_t oh = 0; oh < output_h; ++oh) {
                    for (uint64_t ow = 0; ow < output_w; ++ow) {
                        float sum = 0.0F;
                        for (uint64_t local_c = 0; local_c < c_per_group; ++local_c) {
                            const uint64_t c = group * c_per_group + local_c;
                            for (uint64_t t = 0; t < filter_d; ++t) {
                                for (uint64_t r = 0; r < filter_h; ++r) {
                                    for (uint64_t s = 0; s < filter_w; ++s) {
                                        const int64_t id = static_cast<int64_t>(od * spatial.stride_d + t * spatial.dilation_d) -
                                                           spatial.pre_padding_d;
                                        const int64_t ih = static_cast<int64_t>(oh * spatial.stride_h + r * spatial.dilation_h) -
                                                           spatial.pre_padding_h;
                                        const int64_t iw = static_cast<int64_t>(ow * spatial.stride_w + s * spatial.dilation_w) -
                                                           spatial.pre_padding_w;
                                        if (id < 0 || ih < 0 || iw < 0 || id >= static_cast<int64_t>(input_d) ||
                                            ih >= static_cast<int64_t>(input_h) || iw >= static_cast<int64_t>(input_w)) {
                                            continue;
                                        }
                                        const size_t input_idx = ndhwcIndex(
                                            n, c, id, ih, iw, c_count, input_d, input_h, input_w);
                                        const size_t filter_idx = ndhwcIndex(
                                            k, local_c, t, r, s, c_per_group, filter_d, filter_h, filter_w);
                                        sum += input[input_idx] * filter[filter_idx];
                                    }
                                }
                            }
                        }
                        output[ndhwcIndex(n, k, od, oh, ow, k_count, output_d, output_h, output_w)] = sum;
                    }
                }
            }
        }
    }
    return output;
}

std::vector<float> conv3dDataGradReference(const std::vector<float>& grad_output,
                                           const std::vector<float>& filter,
                                           uint64_t n_count,
                                           uint64_t c_count,
                                           uint64_t input_d,
                                           uint64_t input_h,
                                           uint64_t input_w,
                                           uint64_t k_count,
                                           uint64_t filter_d,
                                           uint64_t filter_h,
                                           uint64_t filter_w,
                                           const ConvolutionSpatial3d& spatial,
                                           uint64_t groups) {
    const uint64_t output_d = outputExtent(input_d,
                                           filter_d,
                                           spatial.stride_d,
                                           spatial.dilation_d,
                                           spatial.pre_padding_d,
                                           spatial.post_padding_d);
    const uint64_t output_h = outputExtent(input_h,
                                           filter_h,
                                           spatial.stride_h,
                                           spatial.dilation_h,
                                           spatial.pre_padding_h,
                                           spatial.post_padding_h);
    const uint64_t output_w = outputExtent(input_w,
                                           filter_w,
                                           spatial.stride_w,
                                           spatial.dilation_w,
                                           spatial.pre_padding_w,
                                           spatial.post_padding_w);
    if (groups == 0 || c_count % groups != 0 || k_count % groups != 0) {
        throw std::runtime_error("Grouped Conv3D dgrad reference received invalid channel geometry.");
    }
    const uint64_t c_per_group = c_count / groups;
    const uint64_t k_per_group = k_count / groups;
    std::vector<float> grad_input(n_count * c_count * input_d * input_h * input_w, 0.0F);

    for (uint64_t n = 0; n < n_count; ++n) {
        for (uint64_t k = 0; k < k_count; ++k) {
            const uint64_t group = k / k_per_group;
            for (uint64_t od = 0; od < output_d; ++od) {
                for (uint64_t oh = 0; oh < output_h; ++oh) {
                    for (uint64_t ow = 0; ow < output_w; ++ow) {
                        const float dy = grad_output[ndhwcIndex(n, k, od, oh, ow, k_count, output_d, output_h, output_w)];
                        for (uint64_t local_c = 0; local_c < c_per_group; ++local_c) {
                            const uint64_t c = group * c_per_group + local_c;
                            for (uint64_t t = 0; t < filter_d; ++t) {
                                for (uint64_t r = 0; r < filter_h; ++r) {
                                    for (uint64_t s = 0; s < filter_w; ++s) {
                                        const int64_t id = static_cast<int64_t>(od * spatial.stride_d + t * spatial.dilation_d) -
                                                           spatial.pre_padding_d;
                                        const int64_t ih = static_cast<int64_t>(oh * spatial.stride_h + r * spatial.dilation_h) -
                                                           spatial.pre_padding_h;
                                        const int64_t iw = static_cast<int64_t>(ow * spatial.stride_w + s * spatial.dilation_w) -
                                                           spatial.pre_padding_w;
                                        if (id < 0 || ih < 0 || iw < 0 || id >= static_cast<int64_t>(input_d) ||
                                            ih >= static_cast<int64_t>(input_h) || iw >= static_cast<int64_t>(input_w)) {
                                            continue;
                                        }
                                        const size_t input_idx = ndhwcIndex(
                                            n, c, id, ih, iw, c_count, input_d, input_h, input_w);
                                        const size_t filter_idx = ndhwcIndex(
                                            k, local_c, t, r, s, c_per_group, filter_d, filter_h, filter_w);
                                        grad_input[input_idx] += dy * filter[filter_idx];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return grad_input;
}

std::vector<float> conv3dFilterGradReference(const std::vector<float>& input,
                                             const std::vector<float>& grad_output,
                                             uint64_t n_count,
                                             uint64_t c_count,
                                             uint64_t input_d,
                                             uint64_t input_h,
                                             uint64_t input_w,
                                             uint64_t k_count,
                                             uint64_t filter_d,
                                             uint64_t filter_h,
                                             uint64_t filter_w,
                                             const ConvolutionSpatial3d& spatial,
                                             uint64_t groups) {
    const uint64_t output_d = outputExtent(input_d,
                                           filter_d,
                                           spatial.stride_d,
                                           spatial.dilation_d,
                                           spatial.pre_padding_d,
                                           spatial.post_padding_d);
    const uint64_t output_h = outputExtent(input_h,
                                           filter_h,
                                           spatial.stride_h,
                                           spatial.dilation_h,
                                           spatial.pre_padding_h,
                                           spatial.post_padding_h);
    const uint64_t output_w = outputExtent(input_w,
                                           filter_w,
                                           spatial.stride_w,
                                           spatial.dilation_w,
                                           spatial.pre_padding_w,
                                           spatial.post_padding_w);
    if (groups == 0 || c_count % groups != 0 || k_count % groups != 0) {
        throw std::runtime_error("Grouped Conv3D wgrad reference received invalid channel geometry.");
    }
    const uint64_t c_per_group = c_count / groups;
    const uint64_t k_per_group = k_count / groups;
    std::vector<float> grad_filter(k_count * c_per_group * filter_d * filter_h * filter_w, 0.0F);

    for (uint64_t n = 0; n < n_count; ++n) {
        for (uint64_t k = 0; k < k_count; ++k) {
            const uint64_t group = k / k_per_group;
            for (uint64_t od = 0; od < output_d; ++od) {
                for (uint64_t oh = 0; oh < output_h; ++oh) {
                    for (uint64_t ow = 0; ow < output_w; ++ow) {
                        const float dy = grad_output[ndhwcIndex(n, k, od, oh, ow, k_count, output_d, output_h, output_w)];
                        for (uint64_t local_c = 0; local_c < c_per_group; ++local_c) {
                            const uint64_t c = group * c_per_group + local_c;
                            for (uint64_t t = 0; t < filter_d; ++t) {
                                for (uint64_t r = 0; r < filter_h; ++r) {
                                    for (uint64_t s = 0; s < filter_w; ++s) {
                                        const int64_t id = static_cast<int64_t>(od * spatial.stride_d + t * spatial.dilation_d) -
                                                           spatial.pre_padding_d;
                                        const int64_t ih = static_cast<int64_t>(oh * spatial.stride_h + r * spatial.dilation_h) -
                                                           spatial.pre_padding_h;
                                        const int64_t iw = static_cast<int64_t>(ow * spatial.stride_w + s * spatial.dilation_w) -
                                                           spatial.pre_padding_w;
                                        if (id < 0 || ih < 0 || iw < 0 || id >= static_cast<int64_t>(input_d) ||
                                            ih >= static_cast<int64_t>(input_h) || iw >= static_cast<int64_t>(input_w)) {
                                            continue;
                                        }
                                        const size_t input_idx = ndhwcIndex(
                                            n, c, id, ih, iw, c_count, input_d, input_h, input_w);
                                        const size_t filter_idx = ndhwcIndex(
                                            k, local_c, t, r, s, c_per_group, filter_d, filter_h, filter_w);
                                        grad_filter[filter_idx] += dy * input[input_idx];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return grad_filter;
}

Outputs conv3dOutputs(const ConvolutionSpatial3d& spatial, uint64_t groups) {
    const Expression input = Expression::input("input", DataType::FP32, DataType::FP32);
    const Expression filter = Expression::input("filter", DataType::FP32, DataType::FP32);
    return Expression::outputs(
        {{"output", Expression::conv3d(input, filter, spatial, DataType::FP32, DataType::FP32, groups)}});
}

struct Conv3dExecutionCase {
    std::string name;
    uint64_t n_count = 1;
    uint64_t c_count = 1;
    uint64_t input_d = 1;
    uint64_t input_h = 1;
    uint64_t input_w = 1;
    uint64_t k_count = 1;
    uint64_t filter_d = 1;
    uint64_t filter_h = 1;
    uint64_t filter_w = 1;
    uint64_t groups = 1;
    ConvolutionSpatial3d spatial;
};

std::pair<int32_t, int32_t> sameUpperPadding(uint64_t input, uint64_t filter, int32_t stride, int32_t dilation) {
    const uint64_t output = (input + static_cast<uint64_t>(stride) - 1) / static_cast<uint64_t>(stride);
    const int64_t effective_filter = static_cast<int64_t>(dilation) * (static_cast<int64_t>(filter) - 1) + 1;
    const int64_t total_padding = std::max<int64_t>(
        0,
        (static_cast<int64_t>(output) - 1) * stride + effective_filter - static_cast<int64_t>(input));
    const int32_t pre_padding = static_cast<int32_t>(total_padding / 2);
    return {pre_padding, static_cast<int32_t>(total_padding) - pre_padding};
}

ConvolutionSpatial3d makeSameUpperSpatial(uint64_t input_d,
                                          uint64_t input_h,
                                          uint64_t input_w,
                                          uint64_t filter_d,
                                          uint64_t filter_h,
                                          uint64_t filter_w,
                                          int32_t stride_d,
                                          int32_t stride_h,
                                          int32_t stride_w,
                                          int32_t dilation_d = 1,
                                          int32_t dilation_h = 1,
                                          int32_t dilation_w = 1) {
    ConvolutionSpatial3d spatial;
    spatial.stride_d = stride_d;
    spatial.stride_h = stride_h;
    spatial.stride_w = stride_w;
    spatial.dilation_d = dilation_d;
    spatial.dilation_h = dilation_h;
    spatial.dilation_w = dilation_w;
    std::tie(spatial.pre_padding_d, spatial.post_padding_d) =
        sameUpperPadding(input_d, filter_d, stride_d, dilation_d);
    std::tie(spatial.pre_padding_h, spatial.post_padding_h) =
        sameUpperPadding(input_h, filter_h, stride_h, dilation_h);
    std::tie(spatial.pre_padding_w, spatial.post_padding_w) =
        sameUpperPadding(input_w, filter_w, stride_w, dilation_w);
    return spatial;
}

void runConv3dExecutionCase(const Conv3dExecutionCase& test_case) {
    SCOPED_TRACE(test_case.name);
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    ASSERT_GT(test_case.groups, 0u);
    ASSERT_EQ(test_case.c_count % test_case.groups, 0u);
    ASSERT_EQ(test_case.k_count % test_case.groups, 0u);
    const uint64_t c_per_group = test_case.c_count / test_case.groups;

    const uint64_t output_d = outputExtent(test_case.input_d,
                                           test_case.filter_d,
                                           test_case.spatial.stride_d,
                                           test_case.spatial.dilation_d,
                                           test_case.spatial.pre_padding_d,
                                           test_case.spatial.post_padding_d);
    const uint64_t output_h = outputExtent(test_case.input_h,
                                           test_case.filter_h,
                                           test_case.spatial.stride_h,
                                           test_case.spatial.dilation_h,
                                           test_case.spatial.pre_padding_h,
                                           test_case.spatial.post_padding_h);
    const uint64_t output_w = outputExtent(test_case.input_w,
                                           test_case.filter_w,
                                           test_case.spatial.stride_w,
                                           test_case.spatial.dilation_w,
                                           test_case.spatial.pre_padding_w,
                                           test_case.spatial.post_padding_w);

    std::vector<float> input(test_case.n_count * test_case.c_count * test_case.input_d * test_case.input_h *
                             test_case.input_w);
    std::vector<float> filter(test_case.k_count * c_per_group * test_case.filter_d * test_case.filter_h *
                              test_case.filter_w);
    std::vector<float> grad_output(test_case.n_count * test_case.k_count * output_d * output_h * output_w);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>((i * 3) % 17) - 8) * 0.0625F;
    }
    for (size_t i = 0; i < filter.size(); ++i) {
        filter[i] = static_cast<float>(static_cast<int>((i * 5) % 13) - 6) * 0.125F;
    }
    for (size_t i = 0; i < grad_output.size(); ++i) {
        grad_output[i] = static_cast<float>(static_cast<int>((i * 7) % 19) - 9) * 0.0625F;
    }

    Tensor input_gpu = makeGpuTensor(
        {test_case.n_count, test_case.input_d, test_case.input_h, test_case.input_w, test_case.c_count}, input, stream);
    Tensor filter_gpu = makeGpuTensor(
        {test_case.k_count, test_case.filter_d, test_case.filter_h, test_case.filter_w, c_per_group}, filter, stream);
    Tensor grad_output_gpu =
        makeGpuTensor({test_case.n_count, output_d, output_h, output_w, test_case.k_count}, grad_output, stream);

    FusedEquation forward = FusedEquation::compile(conv3dOutputs(test_case.spatial, test_case.groups).physicalOutputs(), 0);
    StampedExecutionPlan forward_plan = forward.stamp({{"input", input_gpu}, {"filter", filter_gpu}}, stream);
    forward_plan.run();
    stream.synchronize();

    EXPECT_EQ(forward_plan.output("output").getDimensions(),
              (std::vector<uint64_t>{test_case.n_count, output_d, output_h, output_w, test_case.k_count}));
    expectAllClose(copyToCpu(forward_plan.output("output"), stream),
                   conv3dForwardReference(input,
                                          filter,
                                          test_case.n_count,
                                          test_case.c_count,
                                          test_case.input_d,
                                          test_case.input_h,
                                          test_case.input_w,
                                          test_case.k_count,
                                          test_case.filter_d,
                                          test_case.filter_h,
                                          test_case.filter_w,
                                          test_case.spatial,
                                          test_case.groups));

    FusedEquation backward = forward.compileBackward({"input", "filter"}, std::optional<std::string>{"doutput"});
    StampedExecutionPlan backward_plan = backward.stamp(
        {{"input", input_gpu}, {"filter", filter_gpu}, {"doutput", grad_output_gpu}}, stream);
    backward_plan.run();
    stream.synchronize();

    expectAllClose(copyToCpu(backward_plan.output("input_grad"), stream),
                   conv3dDataGradReference(grad_output,
                                           filter,
                                           test_case.n_count,
                                           test_case.c_count,
                                           test_case.input_d,
                                           test_case.input_h,
                                           test_case.input_w,
                                           test_case.k_count,
                                           test_case.filter_d,
                                           test_case.filter_h,
                                           test_case.filter_w,
                                           test_case.spatial,
                                           test_case.groups));
    expectAllClose(copyToCpu(backward_plan.output("filter_grad"), stream),
                   conv3dFilterGradReference(input,
                                             grad_output,
                                             test_case.n_count,
                                             test_case.c_count,
                                             test_case.input_d,
                                             test_case.input_h,
                                             test_case.input_w,
                                             test_case.k_count,
                                             test_case.filter_d,
                                             test_case.filter_h,
                                             test_case.filter_w,
                                             test_case.spatial,
                                             test_case.groups));
}

}  // namespace

TEST(ExpressionConv3dSpatial, ForwardDataGradAndFilterGradMatchIndependentCpuReference) {
    Conv3dExecutionCase test_case;
    test_case.name = "explicit asymmetric + stride + dilation + groups";
    test_case.c_count = 4;
    test_case.input_d = 6;
    test_case.input_h = 7;
    test_case.input_w = 6;
    test_case.k_count = 4;
    test_case.filter_d = 2;
    test_case.filter_h = 2;
    test_case.filter_w = 2;
    test_case.groups = 2;
    test_case.spatial.stride_d = 2;
    test_case.spatial.stride_h = 1;
    test_case.spatial.stride_w = 2;
    test_case.spatial.dilation_d = 2;
    test_case.spatial.dilation_h = 3;
    test_case.spatial.dilation_w = 1;
    test_case.spatial.pre_padding_d = 1;
    test_case.spatial.post_padding_d = 3;
    test_case.spatial.pre_padding_h = 2;
    test_case.spatial.post_padding_h = 0;
    test_case.spatial.pre_padding_w = 0;
    test_case.spatial.post_padding_w = 2;
    runConv3dExecutionCase(test_case);
}

TEST(ExpressionConv3dSpatial, ValidDilatedOddKernelForwardAndBackwardMatchIndependentCpuReference) {
    Conv3dExecutionCase test_case;
    test_case.name = "VALID + dilation + odd kernel";
    test_case.c_count = 2;
    test_case.input_d = 7;
    test_case.input_h = 8;
    test_case.input_w = 9;
    test_case.k_count = 3;
    test_case.filter_d = 3;
    test_case.filter_h = 3;
    test_case.filter_w = 3;
    test_case.spatial.stride_d = 1;
    test_case.spatial.stride_h = 2;
    test_case.spatial.stride_w = 1;
    test_case.spatial.dilation_d = 2;
    test_case.spatial.dilation_h = 1;
    test_case.spatial.dilation_w = 2;
    runConv3dExecutionCase(test_case);
}

TEST(ExpressionConv3dSpatial, SameUpperWithStrideForwardAndBackwardMatchIndependentCpuReference) {
    Conv3dExecutionCase test_case;
    test_case.name = "SAME_UPPER + stride";
    test_case.c_count = 2;
    test_case.input_d = 5;
    test_case.input_h = 6;
    test_case.input_w = 7;
    test_case.k_count = 3;
    test_case.filter_d = 3;
    test_case.filter_h = 2;
    test_case.filter_w = 4;
    test_case.spatial = makeSameUpperSpatial(5, 6, 7, 3, 2, 4, 2, 3, 2);
    EXPECT_EQ(test_case.spatial.pre_padding_w, 1);
    EXPECT_EQ(test_case.spatial.post_padding_w, 2);
    runConv3dExecutionCase(test_case);
}

TEST(ExpressionConv3dSpatial, SameUpperWithStrideAndDilationForwardAndBackwardMatchIndependentCpuReference) {
    Conv3dExecutionCase test_case;
    test_case.name = "SAME_UPPER + stride + dilation";
    test_case.c_count = 2;
    test_case.input_d = 6;
    test_case.input_h = 7;
    test_case.input_w = 8;
    test_case.k_count = 4;
    test_case.filter_d = 3;
    test_case.filter_h = 3;
    test_case.filter_w = 3;
    test_case.spatial = makeSameUpperSpatial(6, 7, 8, 3, 3, 3, 2, 2, 3, 2, 1, 2);
    EXPECT_EQ(test_case.spatial.pre_padding_d, 1);
    EXPECT_EQ(test_case.spatial.post_padding_d, 2);
    EXPECT_EQ(test_case.spatial.pre_padding_w, 1);
    EXPECT_EQ(test_case.spatial.post_padding_w, 2);
    runConv3dExecutionCase(test_case);
}

TEST(ExpressionConv3dSpatial, DepthwiseMultiplierTwoForwardAndBackwardMatchIndependentCpuReference) {
    Conv3dExecutionCase test_case;
    test_case.name = "depthwise groups with multiplier two";
    test_case.c_count = 3;
    test_case.input_d = 5;
    test_case.input_h = 6;
    test_case.input_w = 5;
    test_case.k_count = 6;
    test_case.filter_d = 2;
    test_case.filter_h = 3;
    test_case.filter_w = 2;
    test_case.groups = 3;
    runConv3dExecutionCase(test_case);
}

// A convolution's value computed another way (Expression::conv3d's `forward`): the plan runs that expression in the
// convolution's place, and the gradients stay the convolution's own, of its input and its filter. The other way here is
// the one Convolution3d takes for a grouped layer: the backward-data pass of the convolution the other way round, on the
// filter with its taps reversed and each group's channels exchanged (ForwardAsBackwardDataFilter.h), here an input of
// its own.
TEST(ExpressionConv3dSpatial, AValueComputedAnotherWayKeepsTheConvolutionsGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const uint64_t n = 2, c = 8, k = 12, groups = 2, d = 2, h = 3, w = 4, t = 3;
    ConvolutionSpatial3d spatial;
    spatial.pre_padding_d = spatial.post_padding_d = spatial.pre_padding_h = spatial.post_padding_h = 1;
    spatial.pre_padding_w = spatial.post_padding_w = 1;

    std::vector<float> input(n * d * h * w * c), filter(k * t * t * t * (c / groups)), grad_output(n * d * h * w * k);
    for (size_t i = 0; i < input.size(); ++i) input[i] = static_cast<float>(static_cast<int>((i * 3) % 17) - 8) * 0.0625F;
    for (size_t i = 0; i < filter.size(); ++i) filter[i] = static_cast<float>(static_cast<int>((i * 5) % 13) - 6) * 0.125F;
    for (size_t i = 0; i < grad_output.size(); ++i) grad_output[i] = static_cast<float>(static_cast<int>((i * 7) % 19) - 9) * 0.0625F;
    const std::vector<float> filter_other_way = forwardAsBackwardDataFilter(filter, k, t * t * t, c / groups, groups);

    const std::unordered_map<std::string, Tensor> tensors = {
        {"input", makeGpuTensor({n, d, h, w, c}, input, stream)},
        {"filter", makeGpuTensor({k, t, t, t, c / groups}, filter, stream)},
        {"filter_other_way", makeGpuTensor({c, t, t, t, k / groups}, filter_other_way, stream)},
        {"doutput", makeGpuTensor({n, d, h, w, k}, grad_output, stream)},
    };
    const Expression x = Expression::input("input", DataType::FP32, DataType::FP32);
    const Expression f = Expression::input("filter", DataType::FP32, DataType::FP32);
    const Expression pass = Expression::conv3dBackwardData(
        Expression::input("filter_other_way", DataType::FP32, DataType::FP32), x, spatial, DataType::FP32, DataType::FP32, groups);
    FusedEquation forward = FusedEquation::compile(
        Expression::outputs({{"output", Expression::conv3d(x, f, spatial, DataType::FP32, DataType::FP32, groups, pass)}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"input", "filter"}, std::optional<std::string>{"doutput"});
    std::pair<StampedExecutionPlan, StampedExecutionPlan> plans = backward.stampForwardBackwardPair(tensors, stream);
    plans.first.run();
    plans.second.run();
    stream.synchronize();

    // The forward is the pass: one backward-data convolution, and no forward convolution.
    const std::vector<std::string> forward_stages = plans.first.stageKindNames();
    EXPECT_EQ(std::count(forward_stages.begin(), forward_stages.end(), "ConvolutionBackward"), 1);
    EXPECT_EQ(std::count(forward_stages.begin(), forward_stages.end(), "Convolution"), 0);
    // The backward is the convolution's: its two gradient passes.
    const std::vector<std::string> backward_stages = plans.second.stageKindNames();
    EXPECT_EQ(std::count(backward_stages.begin(), backward_stages.end(), "ConvolutionBackward"), 2);

    EXPECT_EQ(plans.first.output("output").getDimensions(), (std::vector<uint64_t>{n, d, h, w, k}));
    expectAllClose(copyToCpu(plans.first.output("output"), stream), conv3dForwardReference(input, filter, n, c, d, h, w, k, t, t, t, spatial, groups));
    expectAllClose(copyToCpu(plans.second.output("input_grad"), stream),
                   conv3dDataGradReference(grad_output, filter, n, c, d, h, w, k, t, t, t, spatial, groups));
    expectAllClose(copyToCpu(plans.second.output("filter_grad"), stream),
                   conv3dFilterGradReference(input, grad_output, n, c, d, h, w, k, t, t, t, spatial, groups));
}

TEST(ExpressionConv3dSpatial, UnitKernelUnequalAxesForwardAndBackwardMatchIndependentCpuReference) {
    Conv3dExecutionCase test_case;
    test_case.name = "kernel one with unequal axes";
    test_case.c_count = 2;
    test_case.input_d = 4;
    test_case.input_h = 5;
    test_case.input_w = 6;
    test_case.k_count = 2;
    test_case.filter_d = 1;
    test_case.filter_h = 1;
    test_case.filter_w = 1;
    test_case.spatial.stride_d = 2;
    test_case.spatial.stride_h = 1;
    test_case.spatial.stride_w = 3;
    test_case.spatial.dilation_d = 3;
    test_case.spatial.dilation_h = 4;
    test_case.spatial.dilation_w = 2;
    test_case.spatial.pre_padding_d = 1;
    test_case.spatial.post_padding_d = 0;
    test_case.spatial.pre_padding_h = 2;
    test_case.spatial.post_padding_h = 1;
    test_case.spatial.pre_padding_w = 0;
    test_case.spatial.post_padding_w = 2;
    runConv3dExecutionCase(test_case);
}
