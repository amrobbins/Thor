#include "Utilities/Expression/ConvolutionKernelValidation.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                           \
    do {                                                                                                                 \
        int cuda_device_count_for_test = 0;                                                                              \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test);                        \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {                                     \
            GTEST_SKIP() << "CUDA device is required for asymmetric Conv2D execution tests.";                            \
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
        throw std::runtime_error("CPU reference Conv2D produced negative output extent.");
    }
    return static_cast<uint64_t>(numerator / stride + 1);
}

// Conv2d is channels-last: data [N, H, W, C] and filters [K, R, S, C/groups], both indexed by (outer, channel, row,
// column).
size_t nhwcIndex(uint64_t n, uint64_t c, uint64_t h, uint64_t w, uint64_t channels, uint64_t height, uint64_t width) {
    return static_cast<size_t>(((n * height + h) * width + w) * channels + c);
}

std::vector<float> conv2dForwardReference(const std::vector<float>& input,
                                          const std::vector<float>& filter,
                                          uint64_t n_count,
                                          uint64_t c_count,
                                          uint64_t input_h,
                                          uint64_t input_w,
                                          uint64_t k_count,
                                          uint64_t filter_h,
                                          uint64_t filter_w,
                                          const ConvolutionSpatial2d& spatial,
                                          uint64_t groups = 1) {
    const uint64_t output_h = outputExtent(
        input_h, filter_h, spatial.stride_h, spatial.dilation_h, spatial.pre_padding_h, spatial.post_padding_h);
    const uint64_t output_w = outputExtent(
        input_w, filter_w, spatial.stride_w, spatial.dilation_w, spatial.pre_padding_w, spatial.post_padding_w);
    if (groups == 0 || c_count % groups != 0 || k_count % groups != 0)
        throw std::runtime_error("Grouped Conv2D forward reference received invalid channel geometry.");
    const uint64_t c_per_group = c_count / groups;
    const uint64_t k_per_group = k_count / groups;
    std::vector<float> output(n_count * k_count * output_h * output_w, 0.0F);

    for (uint64_t n = 0; n < n_count; ++n) {
        for (uint64_t k = 0; k < k_count; ++k) {
            const uint64_t group = k / k_per_group;
            for (uint64_t oh = 0; oh < output_h; ++oh) {
                for (uint64_t ow = 0; ow < output_w; ++ow) {
                    float sum = 0.0F;
                    for (uint64_t local_c = 0; local_c < c_per_group; ++local_c) {
                        const uint64_t c = group * c_per_group + local_c;
                        for (uint64_t r = 0; r < filter_h; ++r) {
                            for (uint64_t s = 0; s < filter_w; ++s) {
                                const int64_t ih = static_cast<int64_t>(oh * spatial.stride_h + r * spatial.dilation_h) -
                                                   spatial.pre_padding_h;
                                const int64_t iw = static_cast<int64_t>(ow * spatial.stride_w + s * spatial.dilation_w) -
                                                   spatial.pre_padding_w;
                                if (ih < 0 || iw < 0 || ih >= static_cast<int64_t>(input_h) || iw >= static_cast<int64_t>(input_w)) {
                                    continue;
                                }
                                const size_t input_idx = nhwcIndex(n, c, ih, iw, c_count, input_h, input_w);
                                const size_t filter_idx = nhwcIndex(k, local_c, r, s, c_per_group, filter_h, filter_w);
                                sum += input[input_idx] * filter[filter_idx];
                            }
                        }
                    }
                    output[nhwcIndex(n, k, oh, ow, k_count, output_h, output_w)] = sum;
                }
            }
        }
    }
    return output;
}

std::vector<float> conv2dDataGradReference(const std::vector<float>& grad_output,
                                           const std::vector<float>& filter,
                                           uint64_t n_count,
                                           uint64_t c_count,
                                           uint64_t input_h,
                                           uint64_t input_w,
                                           uint64_t k_count,
                                           uint64_t filter_h,
                                           uint64_t filter_w,
                                           const ConvolutionSpatial2d& spatial,
                                           uint64_t groups = 1) {
    const uint64_t output_h = outputExtent(
        input_h, filter_h, spatial.stride_h, spatial.dilation_h, spatial.pre_padding_h, spatial.post_padding_h);
    const uint64_t output_w = outputExtent(
        input_w, filter_w, spatial.stride_w, spatial.dilation_w, spatial.pre_padding_w, spatial.post_padding_w);
    if (groups == 0 || c_count % groups != 0 || k_count % groups != 0)
        throw std::runtime_error("Grouped Conv2D dgrad reference received invalid channel geometry.");
    const uint64_t c_per_group = c_count / groups;
    const uint64_t k_per_group = k_count / groups;
    std::vector<float> grad_input(n_count * c_count * input_h * input_w, 0.0F);

    for (uint64_t n = 0; n < n_count; ++n) {
        for (uint64_t k = 0; k < k_count; ++k) {
            const uint64_t group = k / k_per_group;
            for (uint64_t oh = 0; oh < output_h; ++oh) {
                for (uint64_t ow = 0; ow < output_w; ++ow) {
                    const float dy = grad_output[nhwcIndex(n, k, oh, ow, k_count, output_h, output_w)];
                    for (uint64_t local_c = 0; local_c < c_per_group; ++local_c) {
                        const uint64_t c = group * c_per_group + local_c;
                        for (uint64_t r = 0; r < filter_h; ++r) {
                            for (uint64_t s = 0; s < filter_w; ++s) {
                                const int64_t ih = static_cast<int64_t>(oh * spatial.stride_h + r * spatial.dilation_h) -
                                                   spatial.pre_padding_h;
                                const int64_t iw = static_cast<int64_t>(ow * spatial.stride_w + s * spatial.dilation_w) -
                                                   spatial.pre_padding_w;
                                if (ih < 0 || iw < 0 || ih >= static_cast<int64_t>(input_h) || iw >= static_cast<int64_t>(input_w)) {
                                    continue;
                                }
                                const size_t input_idx = nhwcIndex(n, c, ih, iw, c_count, input_h, input_w);
                                const size_t filter_idx = nhwcIndex(k, local_c, r, s, c_per_group, filter_h, filter_w);
                                grad_input[input_idx] += dy * filter[filter_idx];
                            }
                        }
                    }
                }
            }
        }
    }
    return grad_input;
}

std::vector<float> conv2dFilterGradReference(const std::vector<float>& input,
                                             const std::vector<float>& grad_output,
                                             uint64_t n_count,
                                             uint64_t c_count,
                                             uint64_t input_h,
                                             uint64_t input_w,
                                             uint64_t k_count,
                                             uint64_t filter_h,
                                             uint64_t filter_w,
                                             const ConvolutionSpatial2d& spatial,
                                             uint64_t groups = 1) {
    const uint64_t output_h = outputExtent(
        input_h, filter_h, spatial.stride_h, spatial.dilation_h, spatial.pre_padding_h, spatial.post_padding_h);
    const uint64_t output_w = outputExtent(
        input_w, filter_w, spatial.stride_w, spatial.dilation_w, spatial.pre_padding_w, spatial.post_padding_w);
    if (groups == 0 || c_count % groups != 0 || k_count % groups != 0)
        throw std::runtime_error("Grouped Conv2D wgrad reference received invalid channel geometry.");
    const uint64_t c_per_group = c_count / groups;
    const uint64_t k_per_group = k_count / groups;
    std::vector<float> grad_filter(k_count * c_per_group * filter_h * filter_w, 0.0F);

    for (uint64_t n = 0; n < n_count; ++n) {
        for (uint64_t k = 0; k < k_count; ++k) {
            const uint64_t group = k / k_per_group;
            for (uint64_t oh = 0; oh < output_h; ++oh) {
                for (uint64_t ow = 0; ow < output_w; ++ow) {
                    const float dy = grad_output[nhwcIndex(n, k, oh, ow, k_count, output_h, output_w)];
                    for (uint64_t local_c = 0; local_c < c_per_group; ++local_c) {
                        const uint64_t c = group * c_per_group + local_c;
                        for (uint64_t r = 0; r < filter_h; ++r) {
                            for (uint64_t s = 0; s < filter_w; ++s) {
                                const int64_t ih = static_cast<int64_t>(oh * spatial.stride_h + r * spatial.dilation_h) -
                                                   spatial.pre_padding_h;
                                const int64_t iw = static_cast<int64_t>(ow * spatial.stride_w + s * spatial.dilation_w) -
                                                   spatial.pre_padding_w;
                                if (ih < 0 || iw < 0 || ih >= static_cast<int64_t>(input_h) || iw >= static_cast<int64_t>(input_w)) {
                                    continue;
                                }
                                const size_t input_idx = nhwcIndex(n, c, ih, iw, c_count, input_h, input_w);
                                const size_t filter_idx = nhwcIndex(k, local_c, r, s, c_per_group, filter_h, filter_w);
                                grad_filter[filter_idx] += dy * input[input_idx];
                            }
                        }
                    }
                }
            }
        }
    }
    return grad_filter;
}

Outputs asymmetricConv2dOutputs(const ConvolutionSpatial2d& spatial, uint64_t groups = 1) {
    const Expression input = Expression::input("input", DataType::FP32, DataType::FP32);
    const Expression filter = Expression::input("filter", DataType::FP32, DataType::FP32);
    return Expression::outputs(
        {{"output", Expression::conv2d(input, filter, spatial, DataType::FP32, DataType::FP32, groups)}});
}

}  // namespace

TEST(ExpressionConv2dAsymmetricPadding, ForwardMatchesIndependentCpuReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t n_count = 1;
    constexpr uint64_t c_count = 2;
    constexpr uint64_t input_h = 3;
    constexpr uint64_t input_w = 4;
    constexpr uint64_t k_count = 2;
    constexpr uint64_t filter_h = 2;
    constexpr uint64_t filter_w = 3;

    ConvolutionSpatial2d spatial;
    spatial.stride_h = 1;
    spatial.stride_w = 2;
    spatial.dilation_h = 1;
    spatial.dilation_w = 1;
    spatial.pre_padding_h = 1;
    spatial.post_padding_h = 2;
    spatial.pre_padding_w = 3;
    spatial.post_padding_w = 0;

    std::vector<float> input(n_count * c_count * input_h * input_w);
    std::vector<float> filter(k_count * c_count * filter_h * filter_w);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.25F;
    }
    for (size_t i = 0; i < filter.size(); ++i) {
        filter[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25F;
    }

    Tensor input_gpu = makeGpuTensor({n_count, input_h, input_w, c_count}, input, stream);
    Tensor filter_gpu = makeGpuTensor({k_count, filter_h, filter_w, c_count}, filter, stream);

    FusedEquation equation = FusedEquation::compile(asymmetricConv2dOutputs(spatial).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"input", input_gpu}, {"filter", filter_gpu}}, stream);
    plan.run();
    stream.synchronize();

    const uint64_t expected_h = outputExtent(input_h, filter_h, spatial.stride_h, spatial.dilation_h, 1, 2);
    const uint64_t expected_w = outputExtent(input_w, filter_w, spatial.stride_w, spatial.dilation_w, 3, 0);
    EXPECT_EQ(plan.output("output").getDimensions(), (std::vector<uint64_t>{n_count, expected_h, expected_w, k_count}));
    expectAllClose(copyToCpu(plan.output("output"), stream),
                   conv2dForwardReference(input,
                                          filter,
                                          n_count,
                                          c_count,
                                          input_h,
                                          input_w,
                                          k_count,
                                          filter_h,
                                          filter_w,
                                          spatial));
}

TEST(ExpressionConv2dAsymmetricPadding, DataAndFilterGradientsMatchIndependentCpuReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t n_count = 1;
    constexpr uint64_t c_count = 2;
    constexpr uint64_t input_h = 3;
    constexpr uint64_t input_w = 4;
    constexpr uint64_t k_count = 2;
    constexpr uint64_t filter_h = 2;
    constexpr uint64_t filter_w = 3;

    ConvolutionSpatial2d spatial;
    spatial.stride_h = 1;
    spatial.stride_w = 2;
    spatial.dilation_h = 1;
    spatial.dilation_w = 1;
    spatial.pre_padding_h = 1;
    spatial.post_padding_h = 2;
    spatial.pre_padding_w = 3;
    spatial.post_padding_w = 0;

    const uint64_t output_h = outputExtent(input_h, filter_h, spatial.stride_h, spatial.dilation_h, 1, 2);
    const uint64_t output_w = outputExtent(input_w, filter_w, spatial.stride_w, spatial.dilation_w, 3, 0);

    std::vector<float> input(n_count * c_count * input_h * input_w);
    std::vector<float> filter(k_count * c_count * filter_h * filter_w);
    std::vector<float> grad_output(n_count * k_count * output_h * output_w);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 9) - 4) * 0.25F;
    }
    for (size_t i = 0; i < filter.size(); ++i) {
        filter[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.5F;
    }
    for (size_t i = 0; i < grad_output.size(); ++i) {
        grad_output[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125F;
    }

    Tensor input_gpu = makeGpuTensor({n_count, input_h, input_w, c_count}, input, stream);
    Tensor filter_gpu = makeGpuTensor({k_count, filter_h, filter_w, c_count}, filter, stream);
    Tensor grad_output_gpu = makeGpuTensor({n_count, output_h, output_w, k_count}, grad_output, stream);

    FusedEquation forward = FusedEquation::compile(asymmetricConv2dOutputs(spatial).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"input", "filter"}, std::optional<std::string>{"doutput"});
    StampedExecutionPlan plan = backward.stamp(
        {{"input", input_gpu}, {"filter", filter_gpu}, {"doutput", grad_output_gpu}}, stream);
    plan.run();
    stream.synchronize();

    expectAllClose(copyToCpu(plan.output("input_grad"), stream),
                   conv2dDataGradReference(grad_output,
                                           filter,
                                           n_count,
                                           c_count,
                                           input_h,
                                           input_w,
                                           k_count,
                                           filter_h,
                                           filter_w,
                                           spatial));
    expectAllClose(copyToCpu(plan.output("filter_grad"), stream),
                   conv2dFilterGradReference(input,
                                             grad_output,
                                             n_count,
                                             c_count,
                                             input_h,
                                             input_w,
                                             k_count,
                                             filter_h,
                                             filter_w,
                                             spatial));
}


TEST(ExpressionConv2dGrouped, ForwardDataGradAndFilterGradMatchIndependentCpuReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t n_count = 2;
    constexpr uint64_t c_count = 4;
    constexpr uint64_t input_h = 5;
    constexpr uint64_t input_w = 6;
    constexpr uint64_t k_count = 6;
    constexpr uint64_t groups = 2;
    constexpr uint64_t filter_h = 3;
    constexpr uint64_t filter_w = 2;
    constexpr uint64_t c_per_group = c_count / groups;

    ConvolutionSpatial2d spatial;
    spatial.stride_h = 1;
    spatial.stride_w = 2;
    spatial.dilation_h = 2;
    spatial.dilation_w = 1;
    spatial.pre_padding_h = 2;
    spatial.post_padding_h = 1;
    spatial.pre_padding_w = 1;
    spatial.post_padding_w = 0;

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

    std::vector<float> input(n_count * c_count * input_h * input_w);
    std::vector<float> filter(k_count * c_per_group * filter_h * filter_w);
    std::vector<float> grad_output(n_count * k_count * output_h * output_w);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(static_cast<int>((i * 3) % 17) - 8) * 0.0625F;
    for (size_t i = 0; i < filter.size(); ++i)
        filter[i] = static_cast<float>(static_cast<int>((i * 5) % 13) - 6) * 0.125F;
    for (size_t i = 0; i < grad_output.size(); ++i)
        grad_output[i] = static_cast<float>(static_cast<int>((i * 7) % 19) - 9) * 0.0625F;

    Tensor input_gpu = makeGpuTensor({n_count, input_h, input_w, c_count}, input, stream);
    Tensor filter_gpu = makeGpuTensor({k_count, filter_h, filter_w, c_per_group}, filter, stream);
    Tensor grad_output_gpu = makeGpuTensor({n_count, output_h, output_w, k_count}, grad_output, stream);

    FusedEquation forward = FusedEquation::compile(asymmetricConv2dOutputs(spatial, groups).physicalOutputs(), 0);
    StampedExecutionPlan forward_plan = forward.stamp({{"input", input_gpu}, {"filter", filter_gpu}}, stream);
    forward_plan.run();
    stream.synchronize();
    expectAllClose(copyToCpu(forward_plan.output("output"), stream),
                   conv2dForwardReference(input,
                                          filter,
                                          n_count,
                                          c_count,
                                          input_h,
                                          input_w,
                                          k_count,
                                          filter_h,
                                          filter_w,
                                          spatial,
                                          groups));

    FusedEquation backward = forward.compileBackward({"input", "filter"}, std::optional<std::string>{"doutput"});
    StampedExecutionPlan backward_plan = backward.stamp(
        {{"input", input_gpu}, {"filter", filter_gpu}, {"doutput", grad_output_gpu}}, stream);
    backward_plan.run();
    stream.synchronize();
    expectAllClose(copyToCpu(backward_plan.output("input_grad"), stream),
                   conv2dDataGradReference(grad_output,
                                           filter,
                                           n_count,
                                           c_count,
                                           input_h,
                                           input_w,
                                           k_count,
                                           filter_h,
                                           filter_w,
                                           spatial,
                                           groups));
    expectAllClose(copyToCpu(backward_plan.output("filter_grad"), stream),
                   conv2dFilterGradReference(input,
                                             grad_output,
                                             n_count,
                                             c_count,
                                             input_h,
                                             input_w,
                                             k_count,
                                             filter_h,
                                             filter_w,
                                             spatial,
                                             groups));
}

namespace {

// The independent oracle that gates every cuDNN plan, on channels-last tensors: the CPU references (indexed
// channels-last) must pass, and an output with one element off by one must fail.
void expectChannelsLastOracleMatchesCpuReference(uint64_t n_count,
                                                 uint64_t c_count,
                                                 uint64_t input_h,
                                                 uint64_t input_w,
                                                 uint64_t k_count,
                                                 uint64_t filter_h,
                                                 uint64_t filter_w,
                                                 uint64_t groups,
                                                 const ConvolutionSpatial2d& spatial,
                                                 DataType compute_dtype = DataType::FP32,
                                                 float corruption = 1.0F) {
    Stream stream(0);
    const uint64_t c_per_group = c_count / groups;
    const uint64_t output_h =
        outputExtent(input_h, filter_h, spatial.stride_h, spatial.dilation_h, spatial.pre_padding_h, spatial.post_padding_h);
    const uint64_t output_w =
        outputExtent(input_w, filter_w, spatial.stride_w, spatial.dilation_w, spatial.pre_padding_w, spatial.post_padding_w);

    Tensor input_gpu(gpuPlacement, TensorDescriptor(DataType::FP32, {n_count, input_h, input_w, c_count}));
    Tensor filter_gpu(gpuPlacement, TensorDescriptor(DataType::FP32, {k_count, filter_h, filter_w, c_per_group}));
    Tensor grad_gpu(gpuPlacement, TensorDescriptor(DataType::FP32, {n_count, output_h, output_w, k_count}));
    fillConvolutionKernelValidationTensor(input_gpu, 17, stream);
    fillConvolutionKernelValidationTensor(filter_gpu, 29, stream);
    fillConvolutionKernelValidationTensor(grad_gpu, 43, stream);
    stream.synchronize();
    const std::vector<float> input = copyToCpu(input_gpu, stream);
    const std::vector<float> filter = copyToCpu(filter_gpu, stream);
    const std::vector<float> grad_output = copyToCpu(grad_gpu, stream);

    ConvolutionKernelValidationSpec spec;
    spec.is_3d = false;
    spec.groups = groups;
    spec.stride_h = spatial.stride_h;
    spec.stride_w = spatial.stride_w;
    spec.pre_padding_h = spatial.pre_padding_h;
    spec.pre_padding_w = spatial.pre_padding_w;
    spec.dilation_h = spatial.dilation_h;
    spec.dilation_w = spatial.dilation_w;
    spec.compute_dtype = compute_dtype;

    auto expectPassesAndCatchesCorruption = [&](ConvolutionKernelValidationKind kind,
                                                const Tensor& lhs,
                                                const Tensor& rhs,
                                                const std::vector<uint64_t>& output_dims,
                                                const std::vector<float>& expected,
                                                const char* what) {
        spec.kind = kind;
        ConvolutionKernelValidationResult result =
            validateConvolutionKernelOutput(lhs, rhs, makeGpuTensor(output_dims, expected, stream), spec, stream);
        EXPECT_TRUE(result.passed) << what << ": " << describeConvolutionKernelValidationFailure(result);
        EXPECT_EQ(result.checked_elements, expected.size()) << what;

        std::vector<float> corrupt = expected;
        corrupt.at(corrupt.size() / 2 + 1) += corruption;
        result = validateConvolutionKernelOutput(lhs, rhs, makeGpuTensor(output_dims, corrupt, stream), spec, stream);
        EXPECT_FALSE(result.passed) << what << ": one element off by " << corruption << " must fail";
        EXPECT_EQ(result.bad_elements, 1u) << what;
        EXPECT_EQ(result.first_bad_index, corrupt.size() / 2 + 1) << what;
    };

    expectPassesAndCatchesCorruption(
        ConvolutionKernelValidationKind::Forward,
        input_gpu,
        filter_gpu,
        {n_count, output_h, output_w, k_count},
        conv2dForwardReference(input, filter, n_count, c_count, input_h, input_w, k_count, filter_h, filter_w, spatial, groups),
        "forward");
    expectPassesAndCatchesCorruption(ConvolutionKernelValidationKind::BackwardData,
                                     filter_gpu,
                                     grad_gpu,
                                     {n_count, input_h, input_w, c_count},
                                     conv2dDataGradReference(
                                         grad_output, filter, n_count, c_count, input_h, input_w, k_count, filter_h, filter_w, spatial, groups),
                                     "backward data");
    expectPassesAndCatchesCorruption(ConvolutionKernelValidationKind::BackwardFilter,
                                     input_gpu,
                                     grad_gpu,
                                     {k_count, filter_h, filter_w, c_per_group},
                                     conv2dFilterGradReference(
                                         input, grad_output, n_count, c_count, input_h, input_w, k_count, filter_h, filter_w, spatial, groups),
                                     "backward filter");
}

}  // namespace

// Short reductions: every kind runs the one-thread-per-output oracle kernels.
TEST(ExpressionConv2dChannelsLast, SerialOracleMatchesTheCpuReferenceAndCatchesCorruption) {
    REQUIRE_CUDA_DEVICE();
    ConvolutionSpatial2d spatial;
    spatial.stride_h = 2;
    spatial.stride_w = 1;
    spatial.dilation_h = 1;
    spatial.dilation_w = 2;
    spatial.pre_padding_h = 1;
    spatial.post_padding_h = 0;
    spatial.pre_padding_w = 2;
    spatial.post_padding_w = 1;
    expectChannelsLastOracleMatchesCpuReference(2, 6, 7, 5, 9, 3, 2, 3, spatial);
}

// 64 channels a group x 3x3 taps = 576 forward and data-gradient terms, and 3 x 14 x 14 = 588 filter-gradient terms:
// all past the oracle's 512-term threshold, so every kind runs the block-cooperative kernels.
TEST(ExpressionConv2dChannelsLast, CooperativeOracleMatchesTheCpuReferenceAndCatchesCorruption) {
    REQUIRE_CUDA_DEVICE();
    ConvolutionSpatial2d spatial;
    spatial.pre_padding_h = 1;
    spatial.post_padding_h = 1;
    spatial.pre_padding_w = 1;
    spatial.post_padding_w = 1;
    expectChannelsLastOracleMatchesCpuReference(3, 128, 14, 14, 128, 3, 3, 2, spatial);
}

// With FP16 compute the oracle accepts rounding up to 5e-3 (a fast FP16 engine can round by more than one product), and
// still catches an output two products off (+/-1/16 operands, so a product is 1/256), at both oracle kernels' reduction
// lengths.
TEST(ExpressionConv2dChannelsLast, Fp16ComputeOracleCatchesTwoWrongProducts) {
    REQUIRE_CUDA_DEVICE();
    ConvolutionSpatial2d serial_spatial;
    serial_spatial.stride_h = 2;
    serial_spatial.dilation_w = 2;
    serial_spatial.pre_padding_h = 1;
    serial_spatial.pre_padding_w = 2;
    serial_spatial.post_padding_w = 1;
    expectChannelsLastOracleMatchesCpuReference(2, 6, 7, 5, 9, 3, 2, 3, serial_spatial, DataType::FP16, 2.0F / 256.0F);

    ConvolutionSpatial2d cooperative_spatial;
    cooperative_spatial.pre_padding_h = 1;
    cooperative_spatial.post_padding_h = 1;
    cooperative_spatial.pre_padding_w = 1;
    cooperative_spatial.post_padding_w = 1;
    expectChannelsLastOracleMatchesCpuReference(3, 128, 14, 14, 128, 3, 3, 2, cooperative_spatial, DataType::FP16, 2.0F / 256.0F);
}

// The stage's tensors keep their channels-last shapes end to end: [N, H, W, C] in, [K, R, S, C/groups] filters,
// [N, H_out, W_out, K] out, and the gradients in their operands' shapes.
TEST(ExpressionConv2dChannelsLast, ShapesAreChannelsLastThroughForwardAndBackward) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    ConvolutionSpatial2d spatial;
    spatial.stride_h = 2;
    spatial.stride_w = 2;
    spatial.pre_padding_h = 1;
    spatial.post_padding_h = 1;
    spatial.pre_padding_w = 1;
    spatial.post_padding_w = 1;
    // Every extent differs, so a dimension read from the wrong position cannot pass.
    Tensor input_gpu = makeGpuTensor({2, 9, 7, 4}, std::vector<float>(2 * 9 * 7 * 4, 0.5F), stream);
    Tensor filter_gpu = makeGpuTensor({6, 3, 5, 2}, std::vector<float>(6 * 3 * 5 * 2, 0.25F), stream);
    const std::vector<uint64_t> output_dims = {2, 5, 3, 6};
    Tensor grad_gpu = makeGpuTensor(output_dims, std::vector<float>(2 * 5 * 3 * 6, 1.0F), stream);

    FusedEquation forward = FusedEquation::compile(asymmetricConv2dOutputs(spatial, 2).physicalOutputs(), 0);
    StampedExecutionPlan forward_plan = forward.stamp({{"input", input_gpu}, {"filter", filter_gpu}}, stream);
    EXPECT_EQ(forward_plan.output("output").getDimensions(), output_dims);

    FusedEquation backward = forward.compileBackward({"input", "filter"}, std::optional<std::string>{"doutput"});
    StampedExecutionPlan backward_plan =
        backward.stamp({{"input", input_gpu}, {"filter", filter_gpu}, {"doutput", grad_gpu}}, stream);
    EXPECT_EQ(backward_plan.output("input_grad").getDimensions(), input_gpu.getDimensions());
    EXPECT_EQ(backward_plan.output("filter_grad").getDimensions(), filter_gpu.getDimensions());
}
