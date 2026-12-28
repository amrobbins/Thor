// The dense channels-last depthwise forward kernel (DirectConv1d::ChannelsLastForwardSpec): x [N, W, C], filter
// [C, R, 1], y [N, W_out, C], at any stride, dilation and padding. Every element of the active rows is compared with a
// direct CPU evaluation in the kernel's order.
//
// And its backward (DirectConv1d::ChannelsLastBackwardSpec): dX [N, W, C], dW [C, R, 1] and dBias [C] from x and dY, at
// a stride and a dilation with no common factor, against the gradients' definitions evaluated on the CPU.

#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/DirectConv1dSource.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <optional>
#include <string>
#include <vector>

using namespace ThorImplementation;
using DirectConv1d::ChannelsLastBackwardSpec;
using DirectConv1d::ChannelsLastBackwardSteps;
using DirectConv1d::ChannelsLastForwardSpec;
using DirectConv1d::ChannelsLastWalk;
using DirectConv1d::Epilogue;

namespace {

// The spacing of a storage type's values next to zero: FP16's subnormals are 2^-24 apart (BF16 has FP32's range), so a
// stored value that small is off by up to half of that whatever its size.
double spacingAtZero(DataType dtype) { return dtype == DataType::FP16 ? 5.9604644775390625e-08 : 0.0; }

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

#define REQUIRE_CUDA_DEVICE()                                                              \
    do {                                                                                    \
        int cuda_device_count_for_test = 0;                                                 \
        if (cudaGetDeviceCount(&cuda_device_count_for_test) != cudaSuccess ||               \
            cuda_device_count_for_test <= 0) {                                              \
            GTEST_SKIP() << "A CUDA device is required for direct Conv1D execution tests."; \
        }                                                                                   \
    } while (false)

// The value a float becomes when stored as dtype (round to nearest, as the kernel stores it).
float stored(DataType dtype, float value) {
    switch (dtype) {
        case DataType::FP16:
            return __half2float(__float2half(value));
        case DataType::BF16:
            return __bfloat162float(__float2bfloat16(value));
        default:
            return value;
    }
}

Tensor toGpu(DataType dtype, const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtype, dims));
    EXPECT_EQ(cpu.getTotalNumElements(), values.size());
    switch (dtype) {
        case DataType::FP16: {
            __half* out = cpu.getMemPtr<__half>();
            for (size_t i = 0; i < values.size(); ++i) out[i] = __float2half(values[i]);
            break;
        }
        case DataType::BF16: {
            __nv_bfloat16* out = cpu.getMemPtr<__nv_bfloat16>();
            for (size_t i = 0; i < values.size(); ++i) out[i] = __float2bfloat16(values[i]);
            break;
        }
        default: {
            float* out = cpu.getMemPtr<float>();
            for (size_t i = 0; i < values.size(); ++i) out[i] = values[i];
            break;
        }
    }
    Tensor gpu(gpuPlacement, TensorDescriptor(dtype, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> fromGpu(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const uint64_t count = cpu.getTotalNumElements();
    std::vector<float> values(count);
    switch (gpu.getDataType()) {
        case DataType::FP16: {
            const __half* in = cpu.getMemPtr<__half>();
            for (uint64_t i = 0; i < count; ++i) values[i] = __half2float(in[i]);
            break;
        }
        case DataType::BF16: {
            const __nv_bfloat16* in = cpu.getMemPtr<__nv_bfloat16>();
            for (uint64_t i = 0; i < count; ++i) values[i] = __bfloat162float(in[i]);
            break;
        }
        default: {
            const float* in = cpu.getMemPtr<float>();
            for (uint64_t i = 0; i < count; ++i) values[i] = in[i];
            break;
        }
    }
    return values;
}

constexpr float kUntouched = 512.0F;

struct Case {
    std::string name;
    DataType input_dtype;
    DataType filter_dtype;
    DataType output_dtype;
    uint64_t channels;
    uint64_t input_width;
    uint32_t kernel_width;
    uint32_t stride;
    uint32_t dilation;
    uint32_t pre_padding;
    uint32_t post_padding;
    int epilogue;  // 0 none, 1 bias, 2 bias + ReLU
    uint64_t batch;
    uint64_t active;               // batch items computed
    uint32_t min_values_per_lane;  // 0: the launch's own rule
    uint32_t values_per_step = 0;  // 0: the rule
    uint32_t max_packet_elements = 8;
    uint32_t threads_per_block = 0;  // 0: the class's own
    uint32_t sums_together = 0;      // 0: the rule
};

uint64_t outputWidth(const Case& c) {
    const uint64_t span = static_cast<uint64_t>(c.dilation) * (c.kernel_width - 1);
    return (c.input_width + c.pre_padding + c.post_padding - span - 1) / c.stride + 1;
}

ChannelsLastForwardSpec specOf(const Case& c) {
    ChannelsLastForwardSpec spec;
    spec.input_dtype = c.input_dtype;
    spec.filter_dtype = c.filter_dtype;
    spec.output_dtype = c.output_dtype;
    spec.channels = c.channels;
    spec.input_width = c.input_width;
    spec.output_width = outputWidth(c);
    spec.kernel_width = c.kernel_width;
    spec.stride = c.stride;
    spec.dilation = c.dilation;
    spec.pre_padding = c.pre_padding;
    spec.epilogue = c.epilogue == 0 ? Epilogue::none() : c.epilogue == 1 ? Epilogue::bias(c.input_dtype) : Epilogue::biasRelu(c.input_dtype);
    spec.values_per_step = c.values_per_step;
    spec.max_packet_elements = c.max_packet_elements;
    spec.sums_together = c.sums_together;
    return spec;
}

// Runs one case on the GPU and compares every element of the active batch items with a direct CPU evaluation.
void runCase(const Case& c, uint32_t seed) {
    SCOPED_TRACE(c.name);
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    const uint64_t C = c.channels, W = c.input_width, R = c.kernel_width;
    const uint64_t W_out = outputWidth(c);

    // x: the active batch items as stored; NaN in the others.
    std::vector<float> x(c.batch * W * C);
    for (uint64_t i = 0; i < x.size(); ++i)
        x[i] = i < c.active * W * C ? stored(c.input_dtype, uniform(rng)) : std::numeric_limits<float>::quiet_NaN();
    std::vector<float> filter(C * R);
    for (float& value : filter) value = stored(c.filter_dtype, uniform(rng));
    std::vector<float> bias(C);
    for (float& value : bias) value = stored(c.input_dtype, uniform(rng));

    ChannelsLastDirectConv1dForward conv(specOf(c), 0);
    conv.setMinValuesPerLane(c.min_values_per_lane);
    // The class's own blocks: 256 threads, or 128 where the device holds one block of 256 of this kernel on an SM.
    if (conv.threadsPerBlock() == ChannelsLastDirectConv1dForward::kSmallBlockThreads) {
        EXPECT_LE(conv.registersPerThread(), 255U);
        EXPECT_GT(conv.registersPerThread(), 64U);  // two blocks of 256 at 64 registers a thread fit any SM
    } else {
        EXPECT_EQ(conv.threadsPerBlock(), ChannelsLastDirectConv1dForward::kThreadsPerBlock);
        EXPECT_GE(conv.naturalBlocksPerSm(), 2U);
    }
    if (c.threads_per_block != 0) {
        conv.setThreadsPerBlock(c.threads_per_block);
        EXPECT_EQ(conv.threadsPerBlock(), c.threads_per_block);
        const ChannelsLastDirectConv1dForward::Launch launch = conv.launchFor(c.active);
        EXPECT_EQ(launch.grid_blocks, (launch.lanes * conv.laneSlots() + c.threads_per_block - 1) / c.threads_per_block);
    }

    Tensor gpu_x = toGpu(c.input_dtype, {c.batch, W, C}, x, stream);
    Tensor gpu_filter = toGpu(c.filter_dtype, {C, R, 1}, filter, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.input_dtype, {C}, bias, stream));
    Tensor gpu_y = toGpu(c.output_dtype, {c.batch, W_out, C}, std::vector<float>(c.batch * W_out * C, kUntouched), stream);

    conv.run(gpu_x, gpu_filter, operands, gpu_y, c.active, stream);
    stream.synchronize();
    const std::vector<float> y = fromGpu(gpu_y, stream);

    const float rtol = c.output_dtype == DataType::FP32 ? 2.0e-5F : c.output_dtype == DataType::FP16 ? 2.0e-3F : 1.6e-2F;
    uint64_t failures = 0;
    for (uint64_t n = 0; n < c.active; ++n) {
        for (uint64_t wo = 0; wo < W_out; ++wo) {
            for (uint64_t channel = 0; channel < C; ++channel) {
                float acc = 0.0F;
                float magnitude = 0.0F;
                for (uint64_t k = 0; k < R; ++k) {
                    const int64_t p = static_cast<int64_t>(wo * c.stride) - c.pre_padding + static_cast<int64_t>(k * c.dilation);
                    const float value = (p >= 0 && p < static_cast<int64_t>(W)) ? x[(n * W + static_cast<uint64_t>(p)) * C + channel] : 0.0F;
                    const float weight = filter[channel * R + k];
                    acc = k == 0 ? weight * value : std::fmaf(weight, value, acc);
                    magnitude += std::fabs(weight * value);
                }
                if (c.epilogue != 0) {
                    acc += bias[channel];
                    magnitude += std::fabs(bias[channel]);
                }
                if (c.epilogue == 2) acc = std::max(acc, 0.0F);
                const float want = stored(c.output_dtype, acc);
                const float got = y[(n * W_out + wo) * C + channel];
                // The sum's own rounding (in FP32) plus one unit of the output format.
                const float tolerance =
                    4.0e-6F * magnitude + rtol * std::fabs(want) + static_cast<float>(spacingAtZero(c.output_dtype)) + 1.0e-30F;
                if (!(std::fabs(got - want) <= tolerance)) {
                    if (failures++ < 8)
                        ADD_FAILURE() << "batch item " << n << " position " << wo << " channel " << channel << ": got " << got << ", want " << want;
                }
            }
        }
    }
    EXPECT_EQ(failures, 0U);

    uint64_t written_past_active = 0;
    for (uint64_t i = c.active * W_out * C; i < y.size(); ++i) written_past_active += y[i] != kUntouched;
    EXPECT_EQ(written_past_active, 0U) << "the kernel wrote past the active batch items";
}

// What a backward case computes, how its dW and dBias are stored, and how its kernel is laid out.
struct Gradients {
    bool input = true;
    bool filter = true;
    DataType filter_dtype = DataType::FP32;
    DataType bias_dtype = DataType::FP32;
    uint32_t values_per_pass = 0;  // 0: the rule
    std::optional<uint32_t> sum_taps_per_group;  // not set: the rule; 0: the sums in registers
    bool packet_rule = false;      // the packet preferredMaxPacketElements gives, for the case's own limit
    bool every_pass_checked = false;
    bool split = false;            // a kernel a gradient, and one for dZ before them (ChannelsLastDirectConv1dBackwardKernels)
    int finish = -1;               // 0 or 1: whether the case must take the second launch; -1: either
};

struct BackwardResult {
    std::vector<float> dx;
    std::vector<float> dw;
    std::vector<float> dbias;
};

// Runs one backward case on the GPU and compares dX of the active batch items, dW and dBias with the definitions:
// dZ = dY * derivative(Z), dX[p] = sum of w[k] * dZ[o] over o * stride - pre + k * dilation == p, dW[k] the sum of
// dZ[o] * x[o * stride - pre + k * dilation], dBias the sum of dZ. Z is taken in the kernel's order, so a ReLU's
// derivative is the kernel's.
BackwardResult runBackwardCase(const Case& c, const Gradients& g, uint32_t seed) {
    SCOPED_TRACE(c.name);
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    const uint64_t C = c.channels, W = c.input_width, R = c.kernel_width;
    const uint64_t W_out = outputWidth(c);
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // x and dY: the active batch items as stored; NaN in the others.
    std::vector<float> x(c.batch * W * C);
    for (uint64_t i = 0; i < x.size(); ++i) x[i] = i < c.active * W * C ? stored(c.input_dtype, uniform(rng)) : nan;
    std::vector<float> dy(c.batch * W_out * C);
    for (uint64_t i = 0; i < dy.size(); ++i) dy[i] = i < c.active * W_out * C ? stored(c.output_dtype, uniform(rng)) : nan;
    std::vector<float> filter(C * R);
    for (float& value : filter) value = stored(c.filter_dtype, uniform(rng));
    std::vector<float> bias(C);
    for (float& value : bias) value = stored(c.input_dtype, uniform(rng));

    ChannelsLastBackwardSpec spec;
    spec.forward = specOf(c);
    spec.input_gradient = g.input;
    spec.filter_gradient = g.filter;
    spec.filter_gradient_dtype = g.filter_dtype;
    spec.bias_gradient_dtype = g.bias_dtype;
    spec.values_per_pass = g.values_per_pass;
    spec.sum_taps_per_group = g.sum_taps_per_group;
    spec.every_pass_checked = g.every_pass_checked;
    if (g.packet_rule) spec.forward.max_packet_elements = DirectConv1d::preferredMaxPacketElements(spec);
    // One kernel, or as many as there are gradients; run as the layer runs them.
    const ChannelsLastDirectConv1dBackwardKernels kernels(spec, 0, g.split);
    const bool as_forward = g.split && g.input && c.stride == 1;  // dX by the forward kernel
    EXPECT_EQ(kernels.inputGradient() != nullptr, as_forward);
    EXPECT_EQ(kernels.gradients().size(), (g.split && g.input && g.filter ? 2U : 1U) - (as_forward ? 1U : 0U));
    EXPECT_EQ(kernels.preactivationGradient() != nullptr, g.split && c.epilogue == 2);
    bool finishes = false;
    for (const auto& gradient : kernels.gradients()) {
        gradient->setMinValuesPerLane(c.min_values_per_lane);
        EXPECT_EQ(gradient->biasGradient(), gradient->spec().filter_gradient && c.epilogue != 0);
        if (g.values_per_pass != 0) EXPECT_EQ(gradient->valuesPerPass(), g.values_per_pass);
        finishes = finishes || gradient->needsFinish(c.active);
    }
    if (g.finish >= 0) EXPECT_EQ(finishes, g.finish == 1);

    Tensor gpu_x = toGpu(c.input_dtype, {c.batch, W, C}, x, stream);
    Tensor gpu_dy = toGpu(c.output_dtype, {c.batch, W_out, C}, dy, stream);
    Tensor gpu_filter = toGpu(c.filter_dtype, {C, R, 1}, filter, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.input_dtype, {C}, bias, stream));
    Tensor gpu_dx = toGpu(c.input_dtype, {c.batch, W, C}, std::vector<float>(c.batch * W * C, kUntouched), stream);
    Tensor gpu_dw = toGpu(g.filter_dtype, {C, R, 1}, std::vector<float>(C * R, kUntouched), stream);
    Tensor gpu_dbias = toGpu(g.bias_dtype, {C}, std::vector<float>(C, kUntouched), stream);
    const uint64_t scratch_elements = kernels.scratchElements(c.active);
    EXPECT_EQ(scratch_elements != 0, finishes || kernels.preactivationGradient() != nullptr);
    Tensor gpu_scratch(gpuPlacement, TensorDescriptor(DataType::FP32, {std::max<uint64_t>(scratch_elements, 4)}));

    kernels.run(gpu_x, gpu_dy, gpu_filter, operands, gpu_dx, gpu_dw, gpu_dbias, gpu_scratch, c.active, stream);
    stream.synchronize();
    BackwardResult result{fromGpu(gpu_dx, stream), fromGpu(gpu_dw, stream), fromGpu(gpu_dbias, stream)};

    // dZ of the active batch items.
    std::vector<float> dz(c.active * W_out * C);
    const auto tapPosition = [&](uint64_t wo, uint64_t k) {
        return static_cast<int64_t>(wo * c.stride) - static_cast<int64_t>(c.pre_padding) + static_cast<int64_t>(k * c.dilation);
    };
    for (uint64_t n = 0; n < c.active; ++n) {
        for (uint64_t wo = 0; wo < W_out; ++wo) {
            for (uint64_t channel = 0; channel < C; ++channel) {
                float gradient = dy[(n * W_out + wo) * C + channel];
                if (c.epilogue == 2) {
                    float acc = 0.0F;
                    for (uint64_t k = 0; k < R; ++k) {
                        const int64_t p = tapPosition(wo, k);
                        const float value = (p >= 0 && p < static_cast<int64_t>(W)) ? x[(n * W + static_cast<uint64_t>(p)) * C + channel] : 0.0F;
                        acc = k == 0 ? filter[channel * R + k] * value : std::fmaf(filter[channel * R + k], value, acc);
                    }
                    gradient *= (acc + bias[channel]) > 0.0F ? 1.0F : 0.0F;
                }
                dz[(n * W_out + wo) * C + channel] = gradient;
            }
        }
    }

    const auto rtolOf = [](DataType dtype) { return dtype == DataType::FP32 ? 2.0e-5 : dtype == DataType::FP16 ? 2.0e-3 : 1.6e-2; };
    uint64_t failures = 0;
    if (g.input) {
        // dX by scattering every output's terms.
        std::vector<double> want(c.active * W * C, 0.0);
        std::vector<double> magnitude(c.active * W * C, 0.0);
        for (uint64_t n = 0; n < c.active; ++n) {
            for (uint64_t wo = 0; wo < W_out; ++wo) {
                for (uint64_t k = 0; k < R; ++k) {
                    const int64_t p = tapPosition(wo, k);
                    if (p < 0 || p >= static_cast<int64_t>(W)) continue;
                    for (uint64_t channel = 0; channel < C; ++channel) {
                        const double term = static_cast<double>(filter[channel * R + k]) * dz[(n * W_out + wo) * C + channel];
                        want[(n * W + static_cast<uint64_t>(p)) * C + channel] += term;
                        magnitude[(n * W + static_cast<uint64_t>(p)) * C + channel] += std::fabs(term);
                    }
                }
            }
        }
        for (uint64_t i = 0; i < want.size(); ++i) {
            const double tolerance =
                4.0e-6 * magnitude[i] + rtolOf(c.input_dtype) * std::fabs(want[i]) + spacingAtZero(c.input_dtype) + 1.0e-30;
            if (!(std::fabs(result.dx[i] - want[i]) <= tolerance)) {
                if (failures++ < 8)
                    ADD_FAILURE() << "dX batch item " << i / (W * C) << " position " << (i / C) % W << " channel " << i % C << ": got "
                                  << result.dx[i] << ", want " << want[i];
            }
        }
        uint64_t written_past_active = 0;
        for (uint64_t i = c.active * W * C; i < result.dx.size(); ++i) written_past_active += result.dx[i] != kUntouched;
        EXPECT_EQ(written_past_active, 0U) << "the kernel wrote dX past the active batch items";
    } else {
        uint64_t written = 0;
        for (const float value : result.dx) written += value != kUntouched;
        EXPECT_EQ(written, 0U) << "dX was written without input_gradient";
    }
    if (g.filter) {
        for (uint64_t channel = 0; channel < C; ++channel) {
            for (uint64_t k = 0; k <= R; ++k) {
                // k == R: the bias.
                if (k == R && c.epilogue == 0) continue;
                double want = 0.0;
                double magnitude = 0.0;
                for (uint64_t n = 0; n < c.active; ++n) {
                    for (uint64_t wo = 0; wo < W_out; ++wo) {
                        double term = dz[(n * W_out + wo) * C + channel];
                        if (k < R) {
                            const int64_t p = tapPosition(wo, k);
                            term *= (p >= 0 && p < static_cast<int64_t>(W)) ? x[(n * W + static_cast<uint64_t>(p)) * C + channel] : 0.0F;
                        }
                        want += term;
                        magnitude += std::fabs(term);
                    }
                }
                const float got = k < R ? result.dw[channel * R + k] : result.dbias[channel];
                const DataType stored_as = k < R ? g.filter_dtype : g.bias_dtype;
                const double tolerance = 3.0e-5 * magnitude + rtolOf(stored_as) * std::fabs(want) + spacingAtZero(stored_as) + 1.0e-30;
                if (!(std::fabs(got - want) <= tolerance)) {
                    if (failures++ < 8)
                        ADD_FAILURE() << (k < R ? "dW" : "dBias") << " channel " << channel << " tap " << k << ": got " << got << ", want " << want;
                }
            }
        }
    }
    if (!g.filter) {
        uint64_t written = 0;
        for (const float value : result.dw) written += value != kUntouched;
        EXPECT_EQ(written, 0U) << "dW was written without filter_gradient";
    }
    if (!g.filter || c.epilogue == 0) {
        uint64_t written = 0;
        for (const float value : result.dbias) written += value != kUntouched;
        EXPECT_EQ(written, 0U) << "dBias was written without a bias gradient";
    }
    EXPECT_EQ(failures, 0U);
    return result;
}

const DataType F32 = DataType::FP32, F16 = DataType::FP16, B16 = DataType::BF16;

}  // namespace

// Stride 1: the geometries the Convolution1d layer sends here (causal and same padding), and valid padding.
TEST(DirectConv1dChannelsLast, StrideOneMatchesTheReference) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 3000;
    for (const DataType dtype : {F32, B16, F16}) {
        const std::string d = TensorDescriptor::getElementTypeName(dtype);
        runCase({"same 3 taps " + d, dtype, dtype, dtype, 64, 200, 3, 1, 1, 1, 1, 1, 5, 5, 0}, seed++);
        runCase({"causal 4 taps " + d, dtype, dtype, dtype, 128, 97, 4, 1, 1, 3, 0, 2, 3, 3, 0}, seed++);
        runCase({"valid 5 taps " + d, dtype, dtype, dtype, 32, 61, 5, 1, 1, 0, 0, 1, 4, 4, 0}, seed++);
        runCase({"same 7 taps " + d, dtype, dtype, dtype, 48, 130, 7, 1, 1, 3, 3, 0, 2, 2, 0}, seed++);
        runCase({"1 tap " + d, dtype, dtype, dtype, 40, 33, 1, 1, 1, 0, 0, 1, 3, 3, 0}, seed++);
        runCase({"same 31 taps " + d, dtype, dtype, dtype, 24, 150, 31, 1, 1, 15, 15, 1, 2, 2, 0}, seed++);
        runCase({"same 63 taps " + d, dtype, dtype, dtype, 16, 150, 63, 1, 1, 31, 31, 2, 2, 2, 0}, seed++);
        runCase({"64 taps, more padding after " + d, dtype, dtype, dtype, 8, 90, 64, 1, 1, 20, 50, 1, 2, 2, 0}, seed++);
    }
}

// Past 64 taps, to the most a strand holds: 16 outputs a pass, fewer at a stride whose window is longer.
TEST(DirectConv1dChannelsLast, FiltersPast64TapsMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 3050;
    for (const DataType dtype : {F32, B16, F16}) {
        const std::string d = TensorDescriptor::getElementTypeName(dtype);
        runCase({"same 75 taps " + d, dtype, dtype, dtype, 24, 400, 75, 1, 1, 37, 37, 1, 3, 2, 0}, seed++);
        runCase({"87 taps at dilation 2 " + d, dtype, dtype, dtype, 16, 400, 87, 1, 2, 86, 86, 2, 2, 2, 0}, seed++);
        runCase({"96 taps causal, rows shorter than the filter " + d, dtype, dtype, dtype, 8, 60, 96, 1, 1, 95, 0, 0, 2, 2, 0}, seed++);
        runCase({"96 taps at stride 2 " + d, dtype, dtype, dtype, 8, 300, 96, 2, 1, 47, 48, 1, 2, 2, 0}, seed++);
        runCase({"75 taps, 8 outputs a pass " + d, dtype, dtype, dtype, 8, 200, 75, 1, 1, 0, 0, 2, 2, 2, 0, 8}, seed++);
    }
}

// The forward's sums side by side, any number of them, in lanes that end inside a pass and at a stride.
TEST(DirectConv1dChannelsLast, SumsSideBySideMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 3080;
    for (const DataType dtype : {F32, B16}) {
        for (const uint32_t together : {1U, 2U, 4U, 8U, 16U}) {
            const std::string d = std::to_string(together) + " " + TensorDescriptor::getElementTypeName(dtype);
            runCase({"31 taps " + d, dtype, dtype, dtype, 24, 150, 31, 1, 1, 15, 15, 1, 2, 2, 13, 0, 8, 0, together}, seed++);
            runCase({"75 taps " + d, dtype, dtype, dtype, 16, 200, 75, 1, 1, 37, 37, 2, 2, 2, 0, 0, 8, 0, together}, seed++);
            runCase({"3 taps, packets " + d, dtype, dtype, dtype, 64, 90, 3, 2, 1, 1, 1, 2, 2, 2, 5, 0, 8, 0, together}, seed++);
        }
    }
}

// A stride: a pass's outputs share the taps they have in common, and where the stride is the filter's width or more
// they share none and the positions between are not loaded.
TEST(DirectConv1dChannelsLast, StridesMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 3100;
    for (const DataType dtype : {F32, B16}) {
        const std::string d = TensorDescriptor::getElementTypeName(dtype);
        runCase({"stride 2 same 3 taps " + d, dtype, dtype, dtype, 64, 201, 3, 2, 1, 1, 1, 1, 4, 4, 0}, seed++);
        runCase({"stride 2 valid 4 taps " + d, dtype, dtype, dtype, 64, 2048, 4, 2, 1, 0, 0, 2, 2, 2, 0}, seed++);
        runCase({"stride 2 causal 5 taps " + d, dtype, dtype, dtype, 32, 77, 5, 2, 1, 4, 0, 1, 3, 3, 0}, seed++);
        runCase({"stride 3, 7 taps " + d, dtype, dtype, dtype, 16, 100, 7, 3, 1, 3, 3, 1, 3, 3, 0}, seed++);
        runCase({"stride 2, 2 taps " + d, dtype, dtype, dtype, 40, 64, 2, 2, 1, 0, 0, 0, 3, 3, 0}, seed++);
        runCase({"stride 3, 2 taps " + d, dtype, dtype, dtype, 40, 65, 2, 3, 1, 0, 0, 1, 3, 3, 0}, seed++);
        runCase({"stride 4, 1 tap " + d, dtype, dtype, dtype, 24, 50, 1, 4, 1, 0, 0, 1, 2, 2, 0}, seed++);
        runCase({"stride 5, 3 taps, 4 a pass " + d, dtype, dtype, dtype, 8, 73, 3, 5, 1, 1, 1, 1, 2, 2, 0, 4}, seed++);
        runCase({"stride 16, 31 taps " + d, dtype, dtype, dtype, 8, 400, 31, 16, 1, 15, 15, 1, 2, 2, 0}, seed++);
    }
}

// A dilation: a row's outputs are walked in dilation / gcd(stride, dilation) phases, so that a phase's consecutive
// outputs share their taps. A dilation past the row's width leaves one output a lane.
TEST(DirectConv1dChannelsLast, DilationsMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 3200;
    for (const DataType dtype : {F32, B16}) {
        const std::string d = TensorDescriptor::getElementTypeName(dtype);
        runCase({"dilation 2 same " + d, dtype, dtype, dtype, 64, 150, 3, 1, 2, 2, 2, 1, 3, 3, 0}, seed++);
        runCase({"dilation 8 same " + d, dtype, dtype, dtype, 32, 301, 3, 1, 8, 8, 8, 1, 2, 2, 0}, seed++);
        runCase({"dilation 3 causal 4 taps " + d, dtype, dtype, dtype, 16, 100, 4, 1, 3, 9, 0, 2, 3, 3, 0}, seed++);
        runCase({"stride 2 dilation 2 " + d, dtype, dtype, dtype, 16, 99, 3, 2, 2, 2, 2, 1, 3, 3, 0}, seed++);
        runCase({"stride 2 dilation 3 " + d, dtype, dtype, dtype, 16, 99, 3, 2, 3, 3, 3, 1, 3, 3, 0}, seed++);
        runCase({"stride 4 dilation 6, 4 taps " + d, dtype, dtype, dtype, 8, 160, 4, 4, 6, 9, 9, 0, 2, 2, 0}, seed++);
        runCase({"stride 6 dilation 4 " + d, dtype, dtype, dtype, 8, 160, 3, 6, 4, 4, 4, 1, 2, 2, 0}, seed++);
        runCase({"dilation 16 on 5 values " + d, dtype, dtype, dtype, 12, 5, 3, 1, 16, 16, 16, 1, 3, 3, 0}, seed++);
        runCase({"dilation 1024 " + d, dtype, dtype, dtype, 4, 2100, 3, 1, 1024, 1024, 1024, 1, 1, 1, 0}, seed++);
    }
}

// Channel counts decide the packet (the largest power of two that divides C), and with it the strands of a lane.
TEST(DirectConv1dChannelsLast, ChannelCountsAndPacketsMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 3300;
    for (const DataType dtype : {F32, B16, F16}) {
        const std::string d = TensorDescriptor::getElementTypeName(dtype);
        for (const uint64_t channels : {1ULL, 2ULL, 3ULL, 5ULL, 6ULL, 12ULL, 100ULL, 1000ULL, 1022ULL, 1024ULL}) {
            runCase({std::to_string(channels) + " channels " + d, dtype, dtype, dtype, channels, 37, 3, 1, 1, 1, 1, 1, 2, 2, 0}, seed++);
            runCase({std::to_string(channels) + " channels stride 2 " + d, dtype, dtype, dtype, channels, 37, 4, 2, 1, 1, 2, 2, 2, 2, 0}, seed++);
        }
        for (const uint32_t most : {1U, 2U, 4U, 8U}) {
            runCase({"at most " + std::to_string(most) + " channels a strand " + d, dtype, dtype, dtype, 64, 50, 2, 1, 1, 1, 0, 1, 2, 2, 0, 0, most},
                    seed++);
        }
    }
    // Storage types of their own for x, the filter and y.
    runCase({"BF16 x, FP32 filter, FP16 y", B16, F32, F16, 32, 60, 3, 1, 1, 1, 1, 1, 2, 2, 0}, seed++);
    runCase({"FP32 x, BF16 filter, BF16 y", F32, B16, B16, 32, 60, 3, 2, 1, 1, 1, 2, 2, 2, 0}, seed++);
    runCase({"FP16 x, FP16 filter, FP32 y", F16, F16, F32, 32, 60, 5, 1, 2, 4, 4, 1, 2, 2, 0}, seed++);
}

// Lanes of every length, passes of every size, a single row and a single position; only the active batch items are
// read or written.
TEST(DirectConv1dChannelsLast, LaneAndPassSizesMatchTheReference) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 3400;
    for (const uint32_t steps : {1U, 2U, 3U, 5U, 8U, 13U, 64U, 100000U}) {
        runCase({"lanes of " + std::to_string(steps), B16, B16, B16, 32, 101, 5, 1, 1, 2, 2, 1, 3, 3, steps}, seed++);
        runCase({"lanes of " + std::to_string(steps) + ", stride 2 dilation 3", F32, F32, F32, 16, 101, 3, 2, 3, 3, 3, 1, 3, 3, steps}, seed++);
    }
    for (const uint32_t values : {1U, 2U, 4U, 8U, 16U}) {
        runCase({std::to_string(values) + " outputs a pass", B16, B16, B16, 32, 103, 5, 1, 1, 4, 0, 1, 3, 3, 0, values}, seed++);
        runCase({std::to_string(values) + " outputs a pass, stride 2", F32, F32, F32, 32, 103, 5, 2, 1, 2, 2, 2, 3, 3, 7, values}, seed++);
        runCase({std::to_string(values) + " outputs a pass, stride 7", F32, F32, F32, 8, 103, 3, 7, 1, 1, 1, 1, 3, 3, 3, values}, seed++);
    }
    runCase({"16 outputs a pass, 63 taps", B16, B16, B16, 16, 203, 63, 1, 1, 31, 31, 2, 3, 3, 0, 16}, seed++);
    runCase({"16 outputs a pass, 31 taps, lanes of 21", F32, F32, F32, 16, 203, 31, 1, 1, 15, 15, 2, 3, 3, 21, 16}, seed++);
    // Blocks of other sizes than the class's own.
    for (const uint32_t threads : {32U, 64U, 128U, 512U}) {
        const std::string t = "blocks of " + std::to_string(threads);
        runCase({t + ", 3 taps", B16, B16, B16, 64, 203, 3, 1, 1, 1, 1, 2, 5, 5, 0, 0, 8, threads}, seed++);
        // (An SM's registers do not hold 512 strands of 63 taps.)
        if (threads <= 256U)
            runCase({t + ", 63 taps", B16, B16, B16, 48, 203, 63, 1, 1, 31, 31, 2, 3, 3, 0, 0, 8, threads}, seed++);
        runCase({t + ", 5 taps at stride 2, lanes of 7", F32, F32, F32, 40, 103, 5, 2, 1, 2, 2, 2, 3, 2, 7, 0, 8, threads},
                seed++);
    }
    runCase({"some batch items active", B16, B16, B16, 64, 80, 3, 1, 1, 1, 1, 1, 7, 3, 0}, seed++);
    runCase({"one batch item of many", F32, F32, F32, 64, 80, 4, 2, 1, 3, 0, 2, 9, 1, 0}, seed++);
    runCase({"one position", F32, F32, F32, 64, 1, 3, 1, 1, 1, 1, 1, 4, 4, 0}, seed++);
    runCase({"one output of a long row", B16, B16, B16, 16, 9, 9, 1, 1, 0, 0, 1, 4, 4, 0}, seed++);
    runCase({"a large batch of short rows", B16, B16, B16, 256, 8, 3, 1, 1, 1, 1, 2, 300, 300, 0}, seed++);
}

// The walk and the pass a spec gets.
TEST(DirectConv1dChannelsLast, WalkAndPassFollowTheGeometry) {
    const auto spec = [](uint64_t channels, uint64_t w_out, uint32_t r, uint32_t stride, uint32_t dilation) {
        ChannelsLastForwardSpec s;
        s.channels = channels;
        s.input_width = 4096;
        s.output_width = w_out;
        s.kernel_width = r;
        s.stride = stride;
        s.dilation = dilation;
        return s;
    };
    // Stride 1, dilation 1: every output a step, one new packet an output.
    ChannelsLastWalk walk = DirectConv1d::channelsLastWalk(spec(64, 100, 3, 1, 1));
    EXPECT_EQ(walk.phase_step, 1U);
    EXPECT_EQ(walk.slot_shift, 1U);
    EXPECT_EQ(walk.phases, 1U);
    EXPECT_EQ(walk.phase_steps, 100U);
    // Dilation 8: eight phases of every eighth output.
    walk = DirectConv1d::channelsLastWalk(spec(64, 100, 3, 1, 8));
    EXPECT_EQ(walk.phase_step, 8U);
    EXPECT_EQ(walk.slot_shift, 1U);
    EXPECT_EQ(walk.phases, 8U);
    EXPECT_EQ(walk.phase_steps, 13U);
    // Stride 4, dilation 6: three phases, a step moves two tap slots.
    walk = DirectConv1d::channelsLastWalk(spec(64, 100, 4, 4, 6));
    EXPECT_EQ(walk.phase_step, 3U);
    EXPECT_EQ(walk.slot_shift, 2U);
    EXPECT_EQ(walk.phases, 3U);
    EXPECT_EQ(walk.phase_steps, 34U);
    // More phases than outputs: one phase an output.
    walk = DirectConv1d::channelsLastWalk(spec(64, 5, 3, 1, 16));
    EXPECT_EQ(walk.phases, 5U);
    EXPECT_EQ(walk.phase_steps, 1U);

    // Channels a strand: within 16 bytes and 16 filter taps.
    ChannelsLastForwardSpec bf16 = spec(64, 100, 2, 1, 1);
    bf16.input_dtype = bf16.filter_dtype = bf16.output_dtype = DataType::BF16;
    EXPECT_EQ(DirectConv1d::packetElements(bf16), 8U);
    EXPECT_EQ(DirectConv1d::packetElements(spec(64, 100, 2, 1, 1)), 4U);  // FP32: 16 bytes
    EXPECT_EQ(DirectConv1d::packetElements(spec(64, 100, 5, 1, 1)), 2U);
    EXPECT_EQ(DirectConv1d::packetElements(spec(64, 100, 31, 1, 1)), 1U);
    EXPECT_EQ(DirectConv1d::packetElements(spec(6, 100, 2, 1, 1)), 2U);
    EXPECT_EQ(DirectConv1d::packetElements(spec(5, 100, 2, 1, 1)), 1U);

    // Outputs a pass: 4 up to 8 taps, 8 above; 1 where a step keeps no tap; fewer where the window would be large.
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec(64, 100, 3, 1, 1)), 4U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec(64, 100, 31, 1, 1)), 8U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec(64, 100, 3, 3, 1)), 1U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec(64, 100, 1, 1, 1)), 1U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec(64, 100, 63, 16, 1)), 2U);  // (V - 1) * 16 + 63 within 96: V = 2

    const DirectConv1d::ChannelsLastForwardSource source = DirectConv1d::emitChannelsLastForward(spec(64, 100, 5, 2, 1));
    EXPECT_EQ(source.kernel_name, "thor_direct_conv1d_channels_last_forward");
    EXPECT_EQ(source.packet_elements, 2U);
    EXPECT_EQ(source.lane_slots, 32U);
    EXPECT_EQ(source.values_per_step, 4U);
    EXPECT_EQ(source.window_slots, 11U);  // 3 * 2 + 5
    EXPECT_EQ(source.kept_slots, 3U);     // 5 - 2
}

TEST(DirectConv1dChannelsLast, RejectsWhatItDoesNotCover) {
    ChannelsLastForwardSpec good;
    good.channels = 8;
    good.input_width = 16;
    good.output_width = 16;
    good.kernel_width = 3;
    good.pre_padding = 1;
    EXPECT_NO_THROW(DirectConv1d::validate(good));
    const auto bad = [&](const std::function<void(ChannelsLastForwardSpec&)>& change) {
        ChannelsLastForwardSpec spec = good;
        change(spec);
        EXPECT_THROW(DirectConv1d::validate(spec), std::invalid_argument);
    };
    bad([](ChannelsLastForwardSpec& s) { s.channels = 0; });
    bad([](ChannelsLastForwardSpec& s) { s.input_width = 0; });
    bad([](ChannelsLastForwardSpec& s) { s.output_width = 0; });
    bad([](ChannelsLastForwardSpec& s) { s.kernel_width = 0; });
    bad([](ChannelsLastForwardSpec& s) { s.kernel_width = DirectConv1d::kMaxChannelsLastKernelWidth + 1; });
    bad([](ChannelsLastForwardSpec& s) { s.stride = 0; });
    bad([](ChannelsLastForwardSpec& s) { s.dilation = 0; });
    bad([](ChannelsLastForwardSpec& s) { s.pre_padding = 3; });  // more zeros before a row than the filter reaches
    bad([](ChannelsLastForwardSpec& s) { s.values_per_step = 3; });
    bad([](ChannelsLastForwardSpec& s) { s.max_packet_elements = 3; });
    bad([](ChannelsLastForwardSpec& s) { s.sums_together = 3; });
    bad([](ChannelsLastForwardSpec& s) { s.input_dtype = DataType::FP8_E4M3; });
    bad([](ChannelsLastForwardSpec& s) { s.epilogue.value_operands = {DataType::FP8_E4M3}; });
}

// A launch covers every lane: rows, times the phases, times the runs a phase is cut into.
TEST(DirectConv1dChannelsLast, TheLaunchCoversEveryLane) {
    REQUIRE_CUDA_DEVICE();
    ChannelsLastForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 512;
    spec.input_width = 2048;
    spec.output_width = 2048;
    spec.kernel_width = 3;
    spec.dilation = 8;
    spec.pre_padding = 8;
    ChannelsLastDirectConv1dForward conv(spec, 0);
    ASSERT_EQ(conv.walk().phases, 8U);
    ASSERT_EQ(conv.walk().phase_steps, 256U);
    conv.setMinValuesPerLane(100);
    ChannelsLastDirectConv1dForward::Launch launch = conv.launchFor(16);
    EXPECT_GE(launch.values_per_lane, 100U);
    EXPECT_LE(launch.values_per_lane, 256U);
    const uint64_t segments = (256 + launch.values_per_lane - 1) / launch.values_per_lane;
    EXPECT_EQ(launch.lanes, 16U * 8U * segments);
    EXPECT_EQ(launch.grid_blocks, (launch.lanes * conv.laneSlots() + 255) / 256);
    // A minimum past a phase's length: one lane a phase.
    conv.setMinValuesPerLane(100000);
    launch = conv.launchFor(16);
    EXPECT_EQ(launch.values_per_lane, 256U);
    EXPECT_EQ(launch.lanes, 16U * 8U);
    EXPECT_EQ(conv.launchFor(0).grid_blocks, 0U);
    // Without the minimum set, a lane ends with a pass and the launch is within the blocks the device holds at once.
    conv.setMinValuesPerLane(0);
    for (const uint64_t rows : {1ULL, 2ULL, 16ULL, 128ULL}) {
        SCOPED_TRACE("rows " + std::to_string(rows));
        launch = conv.launchFor(rows);
        EXPECT_GE(launch.values_per_lane, 1U);
        EXPECT_LE(launch.values_per_lane, 256U);
        if (launch.values_per_lane < 256U) EXPECT_EQ(launch.values_per_lane % conv.valuesPerStep(), 0U);
        const uint64_t lanes_a_phase = (256 + launch.values_per_lane - 1) / launch.values_per_lane;
        EXPECT_EQ(launch.lanes, rows * 8U * lanes_a_phase);
        EXPECT_EQ(launch.grid_blocks, (launch.lanes * conv.laneSlots() + 255) / 256);
        if (lanes_a_phase > 1) EXPECT_LE(launch.grid_blocks, conv.residentBlocks());
    }
    // A share of the device's blocks: lanes no shorter and no more than the whole of them gives, within the share
    // where a phase has several.
    const ChannelsLastDirectConv1dForward::Launch whole = conv.launchFor(16);
    for (const double share : {0.5, 0.125}) {
        SCOPED_TRACE("share " + std::to_string(share));
        conv.setResidentGridMultiple(share);
        launch = conv.launchFor(16);
        EXPECT_GE(launch.values_per_lane, whole.values_per_lane);
        EXPECT_LE(launch.lanes, whole.lanes);
        const uint64_t lanes_a_phase = (256 + launch.values_per_lane - 1) / launch.values_per_lane;
        EXPECT_EQ(launch.lanes, 16U * 8U * lanes_a_phase);
        EXPECT_EQ(launch.grid_blocks, (launch.lanes * conv.laneSlots() + 255) / 256);
        const uint64_t held = std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(static_cast<double>(conv.residentBlocks()) * share)));
        if (lanes_a_phase > 1) EXPECT_LE(launch.grid_blocks, held);
    }
    // Blocks of other sizes: the launch counts its blocks by them, and an SM holds no fewer threads in smaller blocks.
    conv.setResidentGridMultiple(1.0);
    EXPECT_EQ(conv.threadsPerBlock(), ChannelsLastDirectConv1dForward::kThreadsPerBlock);
    const uint64_t threads_an_sm = static_cast<uint64_t>(conv.blocksPerSm()) * conv.threadsPerBlock();
    for (const uint32_t threads : {128U, 64U, 512U}) {
        SCOPED_TRACE("blocks of " + std::to_string(threads));
        conv.setThreadsPerBlock(threads);
        EXPECT_EQ(conv.threadsPerBlock(), threads);
        EXPECT_EQ(conv.blocksPerSm(), conv.naturalBlocksPerSm());
        EXPECT_EQ(conv.residentBlocks(), static_cast<uint64_t>(conv.blocksPerSm()) * conv.smCount());
        if (threads < 256U) EXPECT_GE(static_cast<uint64_t>(conv.blocksPerSm()) * threads, threads_an_sm);
        for (const uint64_t rows : {1ULL, 16ULL}) {
            launch = conv.launchFor(rows);
            const uint64_t lanes_a_phase = (256 + launch.values_per_lane - 1) / launch.values_per_lane;
            EXPECT_EQ(launch.lanes, rows * 8U * lanes_a_phase);
            EXPECT_EQ(launch.grid_blocks, (launch.lanes * conv.laneSlots() + threads - 1) / threads);
            if (lanes_a_phase > 1) EXPECT_LE(launch.grid_blocks, conv.residentBlocks());
        }
    }
    EXPECT_THROW(conv.setThreadsPerBlock(0), std::invalid_argument);
    EXPECT_THROW(conv.setThreadsPerBlock(100), std::invalid_argument);
    EXPECT_THROW(conv.setThreadsPerBlock(2048), std::invalid_argument);
}

// The backward at stride 1 and dilation 1: causal, same and valid padding.
TEST(DirectConv1dChannelsLast, BackwardStrideOneMatchesTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 4000;
    for (const DataType dtype : {F32, B16, F16}) {
        const std::string d = TensorDescriptor::getElementTypeName(dtype);
        runBackwardCase({"same 3 taps " + d, dtype, dtype, dtype, 64, 200, 3, 1, 1, 1, 1, 1, 5, 5, 0}, {}, seed++);
        runBackwardCase({"causal 4 taps " + d, dtype, dtype, dtype, 128, 97, 4, 1, 1, 3, 0, 2, 3, 3, 0}, {}, seed++);
        runBackwardCase({"valid 5 taps " + d, dtype, dtype, dtype, 32, 61, 5, 1, 1, 0, 0, 2, 4, 4, 0}, {}, seed++);
        runBackwardCase({"same 7 taps, no bias " + d, dtype, dtype, dtype, 48, 130, 7, 1, 1, 3, 3, 0, 2, 2, 0}, {}, seed++);
        runBackwardCase({"1 tap " + d, dtype, dtype, dtype, 40, 33, 1, 1, 1, 0, 0, 2, 3, 3, 0}, {}, seed++);
        runBackwardCase({"same 31 taps " + d, dtype, dtype, dtype, 24, 150, 31, 1, 1, 15, 15, 2, 2, 2, 0}, {}, seed++);
        runBackwardCase({"64 taps, more padding after " + d, dtype, dtype, dtype, 8, 90, 64, 1, 1, 20, 50, 1, 2, 2, 0}, {}, seed++);
    }
}

// A kernel for each gradient, after the forward that makes dZ where the epilogue has a derivative: the layer's backward past
// 64 taps, and the same gradients at any tap count.
TEST(DirectConv1dChannelsLast, BackwardByAKernelAGradientMatchesTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 4050;
    Gradients split;
    split.split = true;
    for (const DataType dtype : {F32, B16, F16}) {
        const std::string d = TensorDescriptor::getElementTypeName(dtype);
        for (const int epilogue : {0, 1, 2}) {
            const std::string e = " epilogue " + std::to_string(epilogue) + " " + d;
            runBackwardCase({"same 75 taps" + e, dtype, dtype, dtype, 24, 400, 75, 1, 1, 37, 37, epilogue, 3, 2, 0}, split, seed++);
            runBackwardCase({"87 taps at dilation 2" + e, dtype, dtype, dtype, 16, 400, 87, 1, 2, 86, 86, epilogue, 2, 2, 0}, split, seed++);
        }
        runBackwardCase({"96 taps causal, short rows " + d, dtype, dtype, dtype, 8, 60, 96, 1, 1, 95, 0, 2, 2, 2, 0}, split, seed++);
        runBackwardCase({"96 taps at stride 2 " + d, dtype, dtype, dtype, 8, 300, 96, 2, 1, 47, 48, 2, 2, 2, 0}, split, seed++);
        runBackwardCase({"75 taps, more strands than a block " + d, dtype, dtype, dtype, 264, 300, 75, 1, 1, 37, 37, 2, 2, 2, 0}, split, seed++);
        // Packets of several channels, dZ's narrower than dY's in the 16-bit types.
        runBackwardCase({"3 taps " + d, dtype, dtype, dtype, 64, 100, 3, 1, 1, 1, 1, 2, 3, 2, 0}, split, seed++);
        Gradients one = split;
        one.filter = false;
        runBackwardCase({"75 taps, dX alone " + d, dtype, dtype, dtype, 24, 200, 75, 1, 1, 37, 37, 2, 2, 2, 0}, one, seed++);
        one = split;
        one.input = false;
        runBackwardCase({"75 taps, dW alone " + d, dtype, dtype, dtype, 24, 200, 75, 1, 1, 37, 37, 2, 2, 2, 0}, one, seed++);
    }
}

// dX at stride 1 as a forward on dZ with the filter reversed: padding on one side, on both and none (dX wider than dZ),
// under a dilation, and the bits of the backward's own dX (each position's terms run through the taps in the same order).
TEST(DirectConv1dChannelsLast, TheInputGradientIsAForwardWithTheFilterReversed) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 4090;
    for (const DataType dtype : {F32, B16}) {
        const std::string d = TensorDescriptor::getElementTypeName(dtype);
        for (const Case& c : {Case{"5 taps causal " + d, dtype, dtype, dtype, 24, 90, 5, 1, 1, 4, 0, 1, 3, 2, 0},
                              Case{"17 taps valid " + d, dtype, dtype, dtype, 16, 120, 17, 1, 1, 0, 0, 2, 2, 2, 0},
                              Case{"9 taps at dilation 3 " + d, dtype, dtype, dtype, 16, 130, 9, 1, 3, 12, 12, 0, 2, 2, 0},
                              Case{"51 taps " + d, dtype, dtype, dtype, 24, 200, 51, 1, 1, 25, 25, 2, 2, 2, 0}}) {
            Gradients split;
            split.split = true;
            runBackwardCase(c, split, seed++);
        }
    }
}

// The plan: one kernel to 64 taps; past them dZ in FP32 where there is a derivative, then dX, then dW with dBias.
TEST(DirectConv1dChannelsLast, TheBackwardsPlanIsAKernelAGradientPast64Taps) {
    ChannelsLastBackwardSpec spec;
    spec.forward.input_dtype = spec.forward.filter_dtype = spec.forward.output_dtype = B16;
    spec.forward.channels = 512;
    spec.forward.input_width = spec.forward.output_width = 800;
    spec.forward.pre_padding = 31;
    spec.forward.epilogue = Epilogue::biasRelu(B16);
    spec.forward.kernel_width = 64;
    DirectConv1d::ChannelsLastBackwardPlan plan = DirectConv1d::planChannelsLastBackward(spec);
    EXPECT_FALSE(plan.preactivation_gradient.has_value());
    ASSERT_EQ(plan.gradients.size(), 1U);
    EXPECT_FALSE(plan.gradients[0].forward.epilogue.derivative.empty());

    spec.forward.kernel_width = 65;
    plan = DirectConv1d::planChannelsLastBackward(spec);
    ASSERT_TRUE(plan.preactivation_gradient.has_value());
    EXPECT_EQ(plan.preactivation_gradient->output_dtype, F32);
    EXPECT_EQ(plan.preactivation_gradient->epilogue.value_operands, std::vector<DataType>{B16});
    // dX is a forward on dZ: the filter reversed, and before a row the zeros the convolution has after it.
    ASSERT_TRUE(plan.input_gradient.has_value());
    EXPECT_TRUE(plan.input_gradient->reversed_filter);
    EXPECT_EQ(plan.input_gradient->input_dtype, F32);
    EXPECT_EQ(plan.input_gradient->output_dtype, B16);
    EXPECT_EQ(plan.input_gradient->pre_padding, 64U - 31U);
    EXPECT_TRUE(plan.input_gradient->epilogue.channel_operands.empty());
    ASSERT_EQ(plan.gradients.size(), 1U);
    EXPECT_TRUE(!plan.gradients[0].input_gradient && plan.gradients[0].filter_gradient);
    for (const ChannelsLastBackwardSpec& gradient : plan.gradients) {
        EXPECT_EQ(gradient.forward.output_dtype, F32);  // it reads dZ
        EXPECT_EQ(gradient.forward.input_dtype, B16);
        EXPECT_TRUE(gradient.forward.epilogue.derivative.empty());
        EXPECT_EQ(gradient.forward.epilogue.bias_operand, 0);
    }
    // Without a derivative dZ is dY.
    spec.forward.epilogue = Epilogue::none();
    plan = DirectConv1d::planChannelsLastBackward(spec);
    EXPECT_FALSE(plan.preactivation_gradient.has_value());
    ASSERT_EQ(plan.gradients.size(), 1U);
    EXPECT_EQ(plan.gradients[0].forward.output_dtype, B16);
    EXPECT_EQ(plan.input_gradient->input_dtype, B16);
    // 16 steps a pass with the sums in registers to the widest filter.
    for (const uint32_t taps : {65U, 75U, 87U, DirectConv1d::kMaxChannelsLastKernelWidth}) {
        spec.forward.kernel_width = taps;
        EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec.forward), 16U) << taps;
        for (const ChannelsLastBackwardSpec& gradient : DirectConv1d::planChannelsLastBackward(spec).gradients) {
            EXPECT_EQ(DirectConv1d::preferredValuesPerPass(gradient), 16U) << taps;
            EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(gradient), 0U) << taps;
        }
    }
    // To 64 taps it splits in the 16-bit types without a derivative, past 48 taps.
    const auto splits = [&](DataType dtype, uint32_t taps, const Epilogue& epilogue) {
        ChannelsLastBackwardSpec s = spec;
        s.forward.input_dtype = s.forward.filter_dtype = s.forward.output_dtype = dtype;
        s.forward.kernel_width = taps;
        s.forward.epilogue = epilogue;
        const bool split = DirectConv1d::channelsLastBackwardSplits(s);
        EXPECT_EQ(DirectConv1d::planChannelsLastBackward(s).input_gradient.has_value(), split);
        return split;
    };
    EXPECT_FALSE(splits(B16, 48, Epilogue::none()));
    EXPECT_TRUE(splits(B16, 49, Epilogue::none()));
    EXPECT_TRUE(splits(B16, 63, Epilogue::bias(B16)));
    EXPECT_FALSE(splits(B16, 64, Epilogue::biasRelu(B16)));
    EXPECT_FALSE(splits(F32, 64, Epilogue::none()));
    EXPECT_TRUE(splits(F32, 65, Epilogue::none()));
    EXPECT_EQ(DirectConv1d::planChannelsLastBackward(spec, false).gradients.size(), 1U);
    // At stride 2 dX is the backward's own kernel, and the widest filter's window is 126 floats at 16 outputs: 8.
    spec.forward.stride = 2;
    spec.forward.output_width = 400;
    plan = DirectConv1d::planChannelsLastBackward(spec);
    EXPECT_FALSE(plan.input_gradient.has_value());
    ASSERT_EQ(plan.gradients.size(), 2U);
    EXPECT_TRUE(plan.gradients[0].input_gradient && !plan.gradients[0].filter_gradient);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec.forward), 8U);
}

// A stride: a step's dX is of `stride` positions, each with the terms of the outputs that read it; where the stride is
// past the filter's width the positions between get zeros.
TEST(DirectConv1dChannelsLast, BackwardStridesMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 4100;
    for (const DataType dtype : {F32, B16}) {
        const std::string d = TensorDescriptor::getElementTypeName(dtype);
        runBackwardCase({"stride 2 same 3 taps " + d, dtype, dtype, dtype, 64, 201, 3, 2, 1, 1, 1, 2, 4, 4, 0}, {}, seed++);
        runBackwardCase({"stride 2 valid 4 taps " + d, dtype, dtype, dtype, 64, 2048, 4, 2, 1, 0, 0, 2, 2, 2, 0}, {}, seed++);
        runBackwardCase({"stride 2 causal 5 taps " + d, dtype, dtype, dtype, 32, 77, 5, 2, 1, 4, 0, 1, 3, 3, 0}, {}, seed++);
        runBackwardCase({"stride 3, 7 taps " + d, dtype, dtype, dtype, 16, 100, 7, 3, 1, 3, 3, 2, 3, 3, 0}, {}, seed++);
        runBackwardCase({"stride 2, 2 taps " + d, dtype, dtype, dtype, 40, 64, 2, 2, 1, 0, 0, 0, 3, 3, 0}, {}, seed++);
        runBackwardCase({"stride 3, 2 taps " + d, dtype, dtype, dtype, 40, 65, 2, 3, 1, 0, 0, 2, 3, 3, 0}, {}, seed++);
        runBackwardCase({"stride 4, 1 tap " + d, dtype, dtype, dtype, 24, 50, 1, 4, 1, 0, 0, 1, 2, 2, 0}, {}, seed++);
        runBackwardCase({"stride 5, 3 taps " + d, dtype, dtype, dtype, 8, 73, 3, 5, 1, 1, 1, 2, 2, 2, 0}, {}, seed++);
        runBackwardCase({"stride 16, 31 taps " + d, dtype, dtype, dtype, 8, 400, 31, 16, 1, 15, 15, 1, 2, 2, 0}, {}, seed++);
        // The last positions of the row are past every output's taps.
        runBackwardCase({"stride 4, 3 taps, a tail no output reads " + d, dtype, dtype, dtype, 16, 30, 3, 4, 1, 0, 0, 1, 2, 2, 0}, {}, seed++);
    }
}

// A dilation: `dilation` phases, each with its own positions. A phase can have positions before its first output's
// taps (a stride with a dilation), or positions and no output (a dilation past the outputs).
TEST(DirectConv1dChannelsLast, BackwardDilationsMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 4200;
    for (const DataType dtype : {F32, B16}) {
        const std::string d = TensorDescriptor::getElementTypeName(dtype);
        runBackwardCase({"dilation 2 same " + d, dtype, dtype, dtype, 64, 150, 3, 1, 2, 2, 2, 2, 3, 3, 0}, {}, seed++);
        runBackwardCase({"dilation 8 same " + d, dtype, dtype, dtype, 32, 301, 3, 1, 8, 8, 8, 1, 2, 2, 0}, {}, seed++);
        runBackwardCase({"dilation 3 causal 4 taps " + d, dtype, dtype, dtype, 16, 100, 4, 1, 3, 9, 0, 2, 3, 3, 0}, {}, seed++);
        runBackwardCase({"dilation 4 valid 4 taps " + d, dtype, dtype, dtype, 16, 100, 4, 1, 4, 0, 0, 2, 3, 3, 0}, {}, seed++);
        runBackwardCase({"stride 2 dilation 3 " + d, dtype, dtype, dtype, 16, 99, 3, 2, 3, 3, 3, 2, 3, 3, 0}, {}, seed++);
        runBackwardCase({"stride 3 dilation 2 valid " + d, dtype, dtype, dtype, 16, 99, 3, 3, 2, 0, 0, 2, 3, 3, 0}, {}, seed++);
        runBackwardCase({"stride 5 dilation 4, 4 taps " + d, dtype, dtype, dtype, 8, 160, 4, 5, 4, 6, 6, 1, 2, 2, 0}, {}, seed++);
        runBackwardCase({"dilation 16 on 5 values " + d, dtype, dtype, dtype, 12, 5, 3, 1, 16, 16, 16, 2, 3, 3, 0}, {}, seed++);
        runBackwardCase({"dilation 1024 " + d, dtype, dtype, dtype, 4, 2100, 3, 1, 1024, 1024, 1024, 1, 1, 1, 0}, {}, seed++);
    }
}

// Channel counts and packets, and storage types of their own for x, the filter, dY and the gradients.
TEST(DirectConv1dChannelsLast, BackwardChannelCountsAndTypesMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 4300;
    for (const DataType dtype : {F32, B16, F16}) {
        const std::string d = TensorDescriptor::getElementTypeName(dtype);
        for (const uint64_t channels : {1ULL, 2ULL, 3ULL, 6ULL, 12ULL, 100ULL, 1000ULL, 1022ULL, 1024ULL}) {
            runBackwardCase({std::to_string(channels) + " channels " + d, dtype, dtype, dtype, channels, 37, 3, 1, 1, 1, 1, 2, 2, 2, 0}, {}, seed++);
            runBackwardCase({std::to_string(channels) + " channels stride 2 " + d, dtype, dtype, dtype, channels, 37, 4, 2, 1, 1, 2, 1, 2, 2, 0}, {},
                            seed++);
        }
        for (const uint32_t most : {1U, 2U, 4U, 8U}) {
            runBackwardCase({"at most " + std::to_string(most) + " channels a strand " + d, dtype, dtype, dtype, 64, 50, 2, 1, 1, 1, 0, 2, 2, 2, 0, 0, most},
                            {}, seed++);
        }
        runBackwardCase({"gradients stored as " + d, B16, B16, B16, 32, 60, 3, 1, 1, 1, 1, 2, 2, 2, 0}, {true, true, dtype, dtype}, seed++);
    }
    runBackwardCase({"BF16 x, FP32 filter, FP16 dY", B16, F32, F16, 32, 60, 3, 1, 1, 1, 1, 2, 2, 2, 0}, {true, true, B16, F32}, seed++);
    runBackwardCase({"FP32 x, BF16 filter, BF16 dY", F32, B16, B16, 32, 60, 3, 2, 1, 1, 1, 2, 2, 2, 0}, {true, true, F32, F16}, seed++);
    runBackwardCase({"FP16 x, FP16 filter, FP32 dY", F16, F16, F32, 32, 60, 5, 1, 2, 4, 4, 1, 2, 2, 0}, {}, seed++);
}

// Lanes of every length (a lane starts early for the dZ its dX reads, and its sums are its own steps'), a launch of one
// lane, each gradient alone, and some batch items of many. dX does not depend on the lane length.
TEST(DirectConv1dChannelsLast, BackwardLanesAndGradientChoicesMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 4400;
    std::vector<float> first_dx;
    for (const uint32_t steps : {1U, 2U, 3U, 5U, 8U, 13U, 64U, 100000U}) {
        // The same seed: the same values at every lane length.
        const BackwardResult result = runBackwardCase({"lanes of " + std::to_string(steps), B16, B16, B16, 32, 101, 5, 1, 1, 2, 2, 2, 3, 3, steps}, {}, seed);
        if (first_dx.empty()) first_dx = result.dx;
        uint64_t different = 0;
        for (size_t i = 0; i < first_dx.size(); ++i) different += !(result.dx[i] == first_dx[i]);
        EXPECT_EQ(different, 0U) << "dX differs between lanes of 1 and of " << steps;
        runBackwardCase({"lanes of " + std::to_string(steps) + ", stride 2 dilation 3", F32, F32, F32, 16, 101, 3, 2, 3, 3, 3, 2, 3, 3, steps}, {},
                        seed + steps);
        runBackwardCase({"lanes of " + std::to_string(steps) + ", stride 3, 7 taps", F32, F32, F32, 16, 101, 7, 3, 1, 3, 3, 2, 3, 3, steps}, {},
                        seed + 2 * steps);
    }
    seed = 4500;
    // One batch item, one phase, one lane: the main kernel stores dW and dBias and there is no second launch.
    Gradients one_launch;
    one_launch.finish = 0;
    Gradients two_launches;
    two_launches.finish = 1;
    runBackwardCase({"one lane", B16, B16, B16, 32, 101, 5, 1, 1, 2, 2, 2, 1, 1, 100000}, one_launch, seed++);
    runBackwardCase({"one lane, stride 2", F32, F32, F32, 32, 101, 4, 2, 1, 1, 1, 1, 4, 1, 100000}, one_launch, seed++);
    // 16 strands a lane: a block holds 16 lanes and adds their sums, so up to 16 lanes are one set and one launch.
    runBackwardCase({"one block of lanes", B16, B16, B16, 32, 101, 5, 1, 1, 2, 2, 2, 3, 3, 30}, one_launch, seed++);
    runBackwardCase({"two blocks of lanes", B16, B16, B16, 32, 101, 5, 1, 1, 2, 2, 2, 3, 3, 13}, two_launches, seed++);
    // 1000 strands a lane: every lane is a set.
    runBackwardCase({"wide lanes", F32, F32, F32, 4000, 21, 3, 1, 1, 1, 1, 2, 2, 2, 8}, two_launches, seed++);
    for (const int epilogue : {0, 1, 2}) {
        const std::string e = epilogue == 0 ? "no bias" : epilogue == 1 ? "bias" : "bias and ReLU";
        runBackwardCase({"dX alone, " + e, B16, B16, B16, 32, 80, 5, 1, 1, 2, 2, epilogue, 3, 3, 0}, {true, false}, seed++);
        runBackwardCase({"dW alone, " + e, B16, B16, B16, 32, 80, 5, 1, 1, 2, 2, epilogue, 3, 3, 0}, {false, true}, seed++);
        runBackwardCase({"dX alone, stride 2, " + e, F32, F32, F32, 32, 80, 3, 2, 1, 0, 0, epilogue, 3, 3, 0}, {true, false}, seed++);
        runBackwardCase({"dW alone, dilation 2, " + e, F32, F32, F32, 32, 80, 3, 1, 2, 2, 2, epilogue, 3, 3, 0}, {false, true}, seed++);
    }
    runBackwardCase({"some batch items active", B16, B16, B16, 64, 80, 3, 1, 1, 1, 1, 2, 7, 3, 0}, {}, seed++);
    runBackwardCase({"one batch item of many", F32, F32, F32, 64, 80, 4, 2, 1, 3, 0, 2, 9, 1, 0}, {}, seed++);
    runBackwardCase({"one position", F32, F32, F32, 64, 1, 3, 1, 1, 1, 1, 2, 4, 4, 0}, {}, seed++);
    runBackwardCase({"one output of a long row", B16, B16, B16, 16, 9, 9, 1, 1, 0, 0, 2, 4, 4, 0}, {}, seed++);
    runBackwardCase({"a large batch of short rows", B16, B16, B16, 256, 8, 3, 1, 1, 1, 1, 2, 300, 300, 0}, {}, seed++);
}

// Passes of every size, the packet the rule gives, and sums added per block or stored per lane: dX is the same bits
// for every pass.
TEST(DirectConv1dChannelsLast, BackwardPassesPacketsAndSetsMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 4600;
    struct Geometry {
        std::string name;
        Case c;
    };
    const std::vector<Geometry> geometries = {
        {"same 3 taps", {"", B16, B16, B16, 64, 203, 3, 1, 1, 1, 1, 2, 3, 3, 0}},
        {"stride 2, 5 taps", {"", F32, F32, F32, 32, 203, 5, 2, 1, 2, 2, 2, 3, 3, 0}},
        {"stride 3 dilation 2", {"", B16, B16, B16, 16, 203, 3, 3, 2, 1, 2, 2, 3, 3, 0}},
        {"dilation 3, 4 taps", {"", F32, F32, F32, 16, 203, 4, 1, 3, 9, 0, 1, 3, 3, 0}},
        {"same 17 taps", {"", B16, B16, B16, 8, 203, 17, 1, 1, 8, 8, 2, 2, 2, 0}},
        {"stride 4, 2 taps", {"", F32, F32, F32, 16, 203, 2, 4, 1, 0, 0, 2, 3, 3, 0}},
    };
    for (const Geometry& geometry : geometries) {
        std::vector<float> first_dx;
        for (const uint32_t pass : {1U, 2U, 4U, 8U, 16U}) {
            Case c = geometry.c;
            c.name = geometry.name + ", passes of " + std::to_string(pass);
            Gradients g;
            g.values_per_pass = pass;
            // The same seed: the same values at every pass size.
            const BackwardResult result = runBackwardCase(c, g, seed);
            if (first_dx.empty()) first_dx = result.dx;
            uint64_t different = 0;
            for (size_t i = 0; i < first_dx.size(); ++i) different += !(result.dx[i] == first_dx[i]);
            EXPECT_EQ(different, 0U) << geometry.name << ": dX differs between passes of 1 and of " << pass;
            // A lane shorter than a pass, and each gradient alone.
            c.min_values_per_lane = 3;
            c.name += ", lanes of 3";
            runBackwardCase(c, g, seed + 1);
            g.input = false;
            c.name += ", dW alone";
            runBackwardCase(c, g, seed + 2);
            g.input = true;
            g.filter = false;
            c.name += ", dX alone";
            runBackwardCase(c, g, seed + 3);
        }
        seed += 10;
    }
    // The rule's packet, at channel counts whose lanes are whole in a block (with and without idle slots) and not.
    Gradients rule;
    rule.packet_rule = true;
    for (const DataType dtype : {F32, B16, F16}) {
        const std::string d = TensorDescriptor::getElementTypeName(dtype);
        for (const uint64_t channels : {1ULL, 3ULL, 5ULL, 12ULL, 40ULL, 64ULL, 100ULL, 264ULL, 400ULL, 512ULL, 2048ULL}) {
            runBackwardCase({std::to_string(channels) + " channels, the rule's packet " + d, dtype, dtype, dtype, channels, 45, 3, 1, 1, 1, 1, 2, 3, 3, 0},
                            rule, seed++);
            runBackwardCase({std::to_string(channels) + " channels, the rule's packet, stride 2, 7 taps " + d, dtype, dtype, dtype, channels, 45, 7, 2, 1, 3,
                             3, 1, 3, 2, 0},
                            rule, seed++);
        }
        Gradients alone = rule;
        alone.input = false;
        runBackwardCase({"dW alone, the rule's packet " + d, dtype, dtype, dtype, 512, 45, 3, 1, 1, 1, 1, 2, 3, 3, 0}, alone, seed++);
        // 33 sums a thread through shared memory 16 at a time, and 65.
        runBackwardCase({"32 taps, a block's sums in chunks " + d, dtype, dtype, dtype, 16, 90, 32, 1, 1, 16, 15, 2, 3, 3, 0}, {}, seed++);
        runBackwardCase({"64 taps, a block's sums in chunks " + d, dtype, dtype, dtype, 4, 90, 64, 1, 1, 32, 31, 1, 2, 2, 0}, {}, seed++);
    }
    // Many lanes of few channels: a block adds 64 lanes' sums, and the second launch adds many sets.
    runBackwardCase({"3 channels, long rows", B16, B16, B16, 3, 1024, 3, 1, 1, 2, 0, 2, 64, 64, 0}, {}, seed++);
    runBackwardCase({"1 channel, lanes of 1", F32, F32, F32, 1, 600, 3, 1, 1, 1, 1, 2, 40, 40, 1}, {}, seed++);
}


// The finish adds a launch's sets in 8 runs a channel sum, a thread a run: lanes of 5 to 20 steps on two rows and on
// eight give runs of a few sets to tens of them, with 64 channels (two blocks a sum) and with 40 (a block of 8
// channels without sums), with and without a bias gradient, in FP32 and in BF16 gradients.
TEST(DirectConv1dChannelsLast, BackwardFinishAddsEverySetOfAnyCount) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 9300;
    for (const uint64_t rows : {2ULL, 8ULL}) {
        for (uint32_t lane = 5; lane <= 20; ++lane) {
            const std::string name = std::to_string(rows) + " rows in lanes of " + std::to_string(lane);
            Gradients g;
            g.finish = 1;
            runBackwardCase({name + ", 64 channels", B16, B16, B16, 64, 512, 15, 1, 1, 7, 7, 2, rows, rows, lane, 0, 1}, g, seed++);
            runBackwardCase({name + ", 40 channels", F32, F32, F32, 40, 300, 7, 1, 1, 3, 3, 1, rows, rows, lane, 0, 1}, g, seed++);
            if (lane % 5 != 0) continue;
            runBackwardCase({name + ", no bias", B16, B16, B16, 64, 512, 15, 1, 1, 7, 7, 0, rows, rows, lane, 0, 1}, g, seed++);
            g.filter_dtype = g.bias_dtype = B16;
            runBackwardCase({name + ", BF16 gradients", B16, B16, B16, 64, 512, 15, 1, 1, 7, 7, 2, rows, rows, lane, 0, 1}, g, seed++);
            g.filter_dtype = g.bias_dtype = F32;
            runBackwardCase({name + ", packets of 4", F32, F32, F32, 40, 300, 3, 1, 1, 1, 1, 2, rows, rows, lane, 0, 4}, g, seed++);
        }
    }
}

// The steps a geometry is walked for, and what the backward does not cover.
// The sums of dW in a strand's memory: every sum takes the same terms in the same order as in registers, so dW and
// dBias are the same bits (and dX, which they do not touch), by the rule and by every group, with the lanes whole
// passes and with lanes shorter than one, at a stride, under a dilation, and with packets of several channels.
// Every form runs at one pass, the one the rule gives the case: the rule's pass is by where the sums are held (8 steps
// for 16 where 16 would put them in memory and 8 not, preferredValuesPerPass), and lanes of another pass are of
// another length, whose sums take their terms in another order.
TEST(DirectConv1dChannelsLast, BackwardSumsInAStrandsMemoryAreTheSameBits) {
    REQUIRE_CUDA_DEVICE();
    const DataType B16 = DataType::BF16, F32 = DataType::FP32;
    const std::vector<Case> cases = {
        {"3 taps", B16, B16, B16, 16, 203, 3, 1, 1, 1, 1, 2, 2, 2, 0},
        {"same 17 taps", B16, B16, B16, 8, 203, 17, 1, 1, 8, 8, 2, 2, 2, 0},
        {"47 taps", F32, F32, F32, 8, 203, 47, 1, 1, 23, 23, 2, 2, 2, 0},
        {"63 taps at stride 2", B16, B16, B16, 8, 403, 63, 2, 1, 31, 31, 2, 2, 2, 0},  // the rule: 8 steps, in registers
        {"63 taps", B16, B16, B16, 8, 203, 63, 1, 1, 31, 31, 2, 2, 2, 0},              // the rule: 16 steps, in memory
        {"dilation 3, 4 taps", F32, F32, F32, 16, 203, 4, 1, 3, 9, 0, 1, 3, 3, 0},
        {"5 taps at stride 3", B16, B16, B16, 16, 203, 5, 3, 1, 0, 0, 2, 2, 2, 0},
        {"3 taps at stride 5", F32, F32, F32, 16, 203, 3, 5, 1, 0, 0, 2, 2, 2, 0},
    };
    // The taps of a group of sums; the first is the sums in registers, the last the rule.
    const std::vector<std::optional<uint32_t>> forms = {0U, 1U, 2U, 4U, 8U, 16U, std::nullopt};
    uint32_t seed = 9100;
    uint32_t rules_in_memory = 0;
    for (const Case& base : cases) {
        ChannelsLastBackwardSpec rule;
        rule.forward = specOf(base);
        const uint32_t pass = DirectConv1d::preferredValuesPerPass(rule);
        rules_in_memory += DirectConv1d::preferredSumTapsPerGroup(rule) != 0 ? 1U : 0U;
        BackwardResult first;
        for (const std::optional<uint32_t>& group : forms) {
            Case c = base;
            c.name = base.name + ", sums " + (group.has_value() ? "by " + std::to_string(group.value()) + " taps" : std::string("by the rule"));
            Gradients g;
            g.values_per_pass = pass;
            g.sum_taps_per_group = group;
            const BackwardResult result = runBackwardCase(c, g, seed);  // the same seed: the same values
            if (group.has_value() && group.value() == 0) {
                first = result;
                continue;
            }
            ASSERT_EQ(result.dw.size(), first.dw.size());
            ASSERT_EQ(result.dbias.size(), first.dbias.size());
            ASSERT_EQ(result.dx.size(), first.dx.size());
            uint64_t different = 0;
            for (size_t i = 0; i < first.dw.size(); ++i) different += !(result.dw[i] == first.dw[i]);
            for (size_t i = 0; i < first.dbias.size(); ++i) different += !(result.dbias[i] == first.dbias[i]);
            for (size_t i = 0; i < first.dx.size(); ++i) different += !(result.dx[i] == first.dx[i]);
            EXPECT_EQ(different, 0U) << c.name;
        }
        ++seed;
    }
    EXPECT_GE(rules_in_memory, 1U);  // "by the rule" is the sums in memory for one case at least
}

// A lane that is not whole passes starts with the steps its dX needs and not whole passes early, so that a launch can
// give a short one one pass (channelsLastLaneSteps). It gives the reference's values, and dX the bits whole-pass lanes
// give: with the early steps within a pass and past one, at a row's ends, and with steps a pass that are not the
// lane's.
TEST(DirectConv1dChannelsLast, BackwardLanesThatAreNotWholePassesGiveTheSameBits) {
    REQUIRE_CUDA_DEVICE();
    const DataType B16 = DataType::BF16, F32 = DataType::FP32;
    struct Short {
        Case base;
        uint32_t pass;
    };
    const std::vector<Short> cases = {
        {{"3 taps", B16, B16, B16, 16, 203, 3, 1, 1, 1, 1, 2, 2, 2, 0}, 4},
        {{"3 taps, 8 steps", B16, B16, B16, 16, 203, 3, 1, 1, 1, 1, 2, 2, 2, 0}, 8},
        {{"7 taps, 8 steps", F32, F32, F32, 16, 131, 7, 1, 1, 3, 3, 2, 3, 2, 0}, 8},
        {{"7 taps, 4 steps", F32, F32, F32, 16, 131, 7, 1, 1, 3, 3, 2, 3, 2, 0}, 4},  // 6 early steps: past a pass
        {{"17 taps, 16 steps", B16, B16, B16, 8, 203, 17, 1, 1, 8, 8, 2, 2, 2, 0}, 16},  // 16 early steps: a whole pass
        {{"63 taps on rows of 96", F32, F32, F32, 8, 96, 63, 1, 1, 31, 31, 2, 3, 2, 0}, 16},
        {{"5 taps at stride 2", B16, B16, B16, 8, 205, 5, 2, 1, 2, 2, 2, 2, 2, 0}, 4},
        {{"dilation 3, 4 taps", F32, F32, F32, 16, 203, 4, 1, 3, 9, 0, 1, 3, 3, 0}, 8},
        {{"9 taps, no epilogue", B16, B16, B16, 8, 150, 9, 1, 1, 4, 4, 0, 2, 2, 0}, 8},
    };
    uint32_t seed = 9300;
    for (const Short& item : cases) {
        Gradients g;
        g.values_per_pass = item.pass;
        Case whole = item.base;
        whole.min_values_per_lane = 3 * item.pass;
        whole.name = item.base.name + ", lanes of " + std::to_string(whole.min_values_per_lane);
        const BackwardResult first = runBackwardCase(whole, g, seed);  // the same seed: the same values
        for (const uint32_t lane : {1U, 2U, 3U, item.pass - 1, item.pass + 1, 2 * item.pass - 1, 2 * item.pass + 3}) {
            Case c = item.base;
            c.min_values_per_lane = lane;
            c.name = item.base.name + ", lanes of " + std::to_string(lane);
            const BackwardResult result = runBackwardCase(c, g, seed);
            ASSERT_EQ(result.dx.size(), first.dx.size());
            uint64_t different = 0;
            for (size_t i = 0; i < first.dx.size(); ++i) different += !(result.dx[i] == first.dx[i]);
            EXPECT_EQ(different, 0U) << c.name;
        }
        ++seed;
    }
}

// For measuring, a spec can have every pass take the checked form. The bits are the kernel's own: dX, dW and dBias, on
// rows where nearly every pass is whole. (A checked pass adds a term of 0 to a sum of dW for a step that is not the
// lane's; a whole pass has no such step, and a pass that is checked either way is the same statements.)
TEST(DirectConv1dChannelsLast, BackwardWithEveryPassCheckedIsTheSameBits) {
    REQUIRE_CUDA_DEVICE();
    const DataType B16 = DataType::BF16, F32 = DataType::FP32;
    const std::vector<Case> cases = {
        {"3 taps", B16, B16, B16, 16, 403, 3, 1, 1, 1, 1, 2, 2, 2, 0},
        {"7 taps, lanes of 40", F32, F32, F32, 16, 403, 7, 1, 1, 3, 3, 2, 3, 2, 40},
        // Lanes that are not whole passes: a pass holds steps before the lane's own, its own and steps after them.
        {"5 taps, lanes of 5", B16, B16, B16, 16, 403, 5, 1, 1, 2, 2, 2, 2, 2, 5},
        {"17 taps, lanes of 21", F32, F32, F32, 8, 403, 17, 1, 1, 8, 8, 2, 2, 2, 21},
        {"31 taps", B16, B16, B16, 8, 803, 31, 1, 1, 15, 15, 2, 2, 2, 0},
        {"51 taps", F32, F32, F32, 8, 803, 51, 1, 1, 25, 25, 2, 2, 2, 0},
        {"63 taps at stride 2", B16, B16, B16, 8, 803, 63, 2, 1, 31, 31, 2, 2, 2, 0},
        {"dilation 3, 4 taps", F32, F32, F32, 16, 403, 4, 1, 3, 9, 0, 1, 3, 3, 0},
    };
    struct Choice {
        const char* name;
        bool input;
        bool filter;
    };
    const std::vector<Choice> choices = {{"dX and dW", true, true}, {"dX", true, false}, {"dW", false, true}};
    uint32_t seed = 9500;
    for (const Case& base : cases) {
        for (const Choice& choice : choices) {
            Gradients g;
            g.input = choice.input;
            g.filter = choice.filter;
            Case c = base;
            c.name = base.name + ", " + choice.name;
            const BackwardResult own = runBackwardCase(c, g, seed);  // the same seed: the same values
            g.every_pass_checked = true;
            c.name += ", every pass checked";
            const BackwardResult checked = runBackwardCase(c, g, seed);
            ASSERT_EQ(checked.dw.size(), own.dw.size());
            ASSERT_EQ(checked.dbias.size(), own.dbias.size());
            ASSERT_EQ(checked.dx.size(), own.dx.size());
            uint64_t different = 0;
            for (size_t i = 0; i < own.dw.size(); ++i) different += !(checked.dw[i] == own.dw[i]);
            for (size_t i = 0; i < own.dbias.size(); ++i) different += !(checked.dbias[i] == own.dbias[i]);
            for (size_t i = 0; i < own.dx.size(); ++i) different += !(checked.dx[i] == own.dx[i]);
            EXPECT_EQ(different, 0U) << c.name;
        }
        ++seed;
    }
}

TEST(DirectConv1dChannelsLast, BackwardStepsFollowTheGeometry) {
    const auto spec = [](uint64_t w_in, uint64_t w_out, uint32_t r, uint32_t stride, uint32_t dilation, uint32_t pre) {
        ChannelsLastBackwardSpec s;
        s.forward.channels = 64;
        s.forward.input_width = w_in;
        s.forward.output_width = w_out;
        s.forward.kernel_width = r;
        s.forward.stride = stride;
        s.forward.dilation = dilation;
        s.forward.pre_padding = pre;
        s.forward.epilogue = Epilogue::bias(DataType::FP32);
        return s;
    };
    // Same padding, 3 taps: the positions are slots 1 ... 100 of the one phase, so a step past the 100 outputs.
    ChannelsLastBackwardSteps steps = DirectConv1d::channelsLastBackwardSteps(spec(100, 100, 3, 1, 1, 1).forward);
    EXPECT_EQ(steps.first_step, 0);
    EXPECT_EQ(steps.steps, 101U);
    // Valid padding: slots 0 ... 99, 98 outputs.
    steps = DirectConv1d::channelsLastBackwardSteps(spec(100, 98, 3, 1, 1, 0).forward);
    EXPECT_EQ(steps.first_step, 0);
    EXPECT_EQ(steps.steps, 100U);
    // Stride 2, valid, 4 taps: 49 outputs; slots 0 ... 99 are steps 0 ... 49.
    steps = DirectConv1d::channelsLastBackwardSteps(spec(100, 49, 4, 2, 1, 0).forward);
    EXPECT_EQ(steps.first_step, 0);
    EXPECT_EQ(steps.steps, 50U);
    // Stride 3, dilation 2, valid: phase 1's taps start at position 3, and position 1 is its slot -1, in step -1.
    steps = DirectConv1d::channelsLastBackwardSteps(spec(99, 32, 3, 3, 2, 0).forward);
    EXPECT_EQ(steps.first_step, -1);
    EXPECT_EQ(steps.steps, 18U);

    EXPECT_TRUE(DirectConv1d::channelsLastBackwardCovers(spec(100, 100, 3, 1, 8, 8).forward));
    EXPECT_TRUE(DirectConv1d::channelsLastBackwardCovers(spec(100, 20, 3, 5, 1, 1).forward));
    EXPECT_TRUE(DirectConv1d::channelsLastBackwardCovers(spec(100, 49, 3, 2, 3, 3).forward));
    EXPECT_FALSE(DirectConv1d::channelsLastBackwardCovers(spec(99, 50, 3, 2, 2, 2).forward));
    EXPECT_FALSE(DirectConv1d::channelsLastBackwardCovers(spec(160, 39, 4, 4, 6, 9).forward));
    EXPECT_THROW(DirectConv1d::validate(spec(99, 50, 3, 2, 2, 2)), std::invalid_argument);
    EXPECT_THROW((void)DirectConv1d::emitChannelsLastBackward(spec(99, 50, 3, 2, 2, 2)), std::invalid_argument);
    ChannelsLastBackwardSpec nothing = spec(100, 100, 3, 1, 1, 1);
    nothing.input_gradient = nothing.filter_gradient = false;
    EXPECT_THROW(DirectConv1d::validate(nothing), std::invalid_argument);
    ChannelsLastBackwardSpec fp8 = spec(100, 100, 3, 1, 1, 1);
    fp8.filter_gradient_dtype = DataType::FP8_E4M3;
    EXPECT_THROW(DirectConv1d::validate(fp8), std::invalid_argument);

    // 5 taps at stride 2: a slot has terms of up to 3 outputs, so its dX reads dZ of 2 steps before a lane's own; without dX, none.
    // 64 FP32 channels, 2 a strand: 32 strands a lane, 8 lanes a block, whose sums the block adds.
    ChannelsLastBackwardSpec strided = spec(100, 48, 5, 2, 1, 0);
    DirectConv1d::ChannelsLastBackwardSource source = DirectConv1d::emitChannelsLastBackward(strided);
    EXPECT_EQ(source.kernel_name, "thor_direct_conv1d_channels_last_backward");
    EXPECT_EQ(source.finish_kernel_name, "thor_direct_conv1d_channels_last_backward_finish");
    EXPECT_EQ(source.packet_elements, 2U);
    EXPECT_EQ(source.strands, 32U);
    EXPECT_EQ(source.lane_slots, 32U);
    EXPECT_EQ(source.lanes_per_sum, 8U);
    EXPECT_EQ(source.phases, 1U);
    EXPECT_EQ(source.warm_up_steps, 2U);
    EXPECT_EQ(source.lead_steps, 8U);  // a pass
    EXPECT_EQ(source.values_per_pass, 8U);
    EXPECT_EQ(source.scratch_values_per_sum, 64U * 6U);
    EXPECT_TRUE(source.bias_gradient);
    // A set is by sum then channel, and the finish a block of 8 runs for every 32 channels of a sum.
    EXPECT_EQ(source.finish_threads, 6U * 2U * 256U);
    EXPECT_NE(source.source.find("* (TAPS + 1) + 5LL) * CHANNELS + (c0 + 1LL)] = "), std::string::npos);
    EXPECT_EQ(source.source.find("* (TAPS + 1) + 5LL] = "), std::string::npos);
    EXPECT_NE(source.finish_source.find("constexpr unsigned long long GROUPS = 2ULL;"), std::string::npos);
    EXPECT_NE(source.finish_source.find("constexpr unsigned int RUNS = 8U;"), std::string::npos);
    {
        // Channels that are not whole warps; and without a bias gradient the bias sums have no blocks.
        ChannelsLastBackwardSpec odd = spec(100, 100, 3, 1, 1, 1);
        odd.forward.channels = 40;
        EXPECT_EQ(DirectConv1d::emitChannelsLastBackward(odd).finish_threads, 4U * 2U * 256U);
        odd.forward.channels = 2048;
        EXPECT_EQ(DirectConv1d::emitChannelsLastBackward(odd).finish_threads, 4U * 64U * 256U);
        odd.forward.epilogue = Epilogue::none();
        EXPECT_EQ(DirectConv1d::emitChannelsLastBackward(odd).finish_threads, 3U * 64U * 256U);
        EXPECT_EQ(DirectConv1d::emitChannelsLastBackward(odd).scratch_values_per_sum, 4U * 2048U);
    }
    // A lane of whole passes starts early by whole passes, any other by the steps it needs, and neither before
    // the row's first step; whole early passes take dZ only. 5 taps at stride 2 read dZ of 2 steps before and start a
    // pass of 8 early; 31 taps read 30 and start 32 early; 16 taps at a pass of 16 read 15 and start 16 early; without
    // dX a lane starts at its own first step.
    EXPECT_NE(source.source.find("constexpr long long WARM_UP = 2LL;"), std::string::npos);
    EXPECT_NE(source.source.find("constexpr long long LEAD = 8LL;"), std::string::npos);
    EXPECT_NE(source.source.find("const long long lead = lane_steps % PASS != 0 ? WARM_UP : LEAD;"), std::string::npos);
    EXPECT_NE(source.source.find("long long step = own_begin - lead > FIRST_STEP ? own_begin - lead : FIRST_STEP;"), std::string::npos);
    EXPECT_NE(source.source.find("} else if (step + PASS <= own_begin && step >= 0"), std::string::npos);
    {
        ChannelsLastBackwardSpec early = spec(400, 400, 31, 1, 1, 15);
        DirectConv1d::ChannelsLastBackwardSource made = DirectConv1d::emitChannelsLastBackward(early);
        EXPECT_EQ(made.warm_up_steps, 30U);
        EXPECT_EQ(made.lead_steps, 32U);
        EXPECT_NE(made.source.find("} else if (step + PASS <= own_begin && step >= 0"), std::string::npos);
        early.values_per_pass = 16;
        early.forward.kernel_width = 17;
        early.forward.pre_padding = 8;
        EXPECT_EQ(DirectConv1d::emitChannelsLastBackward(early).lead_steps, 16U);  // 16 before
        early.forward.kernel_width = 16;
        made = DirectConv1d::emitChannelsLastBackward(early);
        EXPECT_EQ(made.warm_up_steps, 15U);
        EXPECT_EQ(made.lead_steps, 16U);
        EXPECT_NE(made.source.find("step + PASS <= own_begin"), std::string::npos);
        early.forward.kernel_width = 31;
        early.forward.pre_padding = 15;
        early.input_gradient = false;
        made = DirectConv1d::emitChannelsLastBackward(early);
        EXPECT_EQ(made.lead_steps, 0U);
        EXPECT_EQ(made.source.find("step + PASS <= own_begin"), std::string::npos);
    }
    // A checked pass asks before a load, and makes none outside the row.
    EXPECT_NE(source.source.find("if (at >= 0 && at < W_IN) packet = "), std::string::npos);
    EXPECT_EQ(source.source.find("? at : 0LL)"), std::string::npos);
    // None of its sums is under a question. A step without an output has 0 for dZ; a step that is not the lane's adds
    // 0 for dZ to the sums of dW; dX is stored where the step is the lane's and the slot in the row, from sums that
    // waited as floats. A pass of steps before the lane's own has neither sums nor dX.
    EXPECT_EQ(source.source.find("if (real0) {"), std::string::npos);
    EXPECT_EQ(source.source.find("if (own0) {"), std::string::npos);
    EXPECT_EQ(source.source.find("if (real0 && own0)"), std::string::npos);
    EXPECT_NE(source.source.find("if (step + PASS > own_begin) {"), std::string::npos);
    EXPECT_NE(source.source.find("const float o_0 = own0 ? "), std::string::npos);
    EXPECT_NE(source.source.find("float g0_0_0 = w0_0 * "), std::string::npos);
    EXPECT_NE(source.source.find("if (own0 && at >= 0 && at < W_IN) *"), std::string::npos);
    {
        ChannelsLastBackwardSpec relu = strided;
        relu.forward.epilogue = Epilogue::biasRelu(DataType::FP32);
        const std::string made = DirectConv1d::emitChannelsLastBackward(relu).source;
        EXPECT_NE(made.find(" = real0 ? "), std::string::npos);
        EXPECT_EQ(made.find("if (real0) {"), std::string::npos);
        // The sums in the strand's memory: the same factor, and dBias the same way.
        ChannelsLastBackwardSpec in_memory = strided;
        in_memory.sum_taps_per_group = 4;
        const std::string grouped = DirectConv1d::emitChannelsLastBackward(in_memory).source;
        EXPECT_EQ(grouped.find("if (real0 && own0)"), std::string::npos);
        EXPECT_NE(grouped.find("const float o_0 = own0 ? "), std::string::npos);
        EXPECT_NE(grouped.find("db_0 += own0 ? "), std::string::npos);
    }
    // For measuring, every pass checked: the whole pass's test never holds and the early passes' form is not there.
    EXPECT_NE(source.source.find("      if (step >= own_begin && step >= 0"), std::string::npos);
    EXPECT_EQ(source.source.find("if (false && "), std::string::npos);
    {
        ChannelsLastBackwardSpec checked = strided;
        checked.every_pass_checked = true;
        const DirectConv1d::ChannelsLastBackwardSource made = DirectConv1d::emitChannelsLastBackward(checked);
        EXPECT_NE(made.source.find("      if (false && step >= own_begin && step >= 0"), std::string::npos);
        EXPECT_EQ(made.source.find("} else if (step + PASS <= own_begin && step >= 0"), std::string::npos);
        EXPECT_EQ(made.finish_source, source.finish_source);
    }
    // Two FP32 channels are an 8-byte packet: the launch means to fill one block an SM. A 2-byte packet (BF16 or
    // FP16 a channel at a time) takes two.
    EXPECT_EQ(source.input_packet_bytes, 8U);
    EXPECT_EQ(source.launch_blocks_per_sm, 1U);
    EXPECT_EQ(DirectConv1d::channelsLastBackwardBlocksPerSm(2), 2U);
    EXPECT_EQ(DirectConv1d::channelsLastBackwardBlocksPerSm(4), 1U);
    EXPECT_EQ(DirectConv1d::channelsLastBackwardBlocksPerSm(16), 1U);
    EXPECT_THROW((void)DirectConv1d::channelsLastBackwardBlocksPerSm(0), std::invalid_argument);
    ChannelsLastBackwardSpec narrow = spec(100, 48, 5, 2, 1, 0);
    narrow.forward.input_dtype = narrow.forward.filter_dtype = narrow.forward.output_dtype = DataType::BF16;
    narrow.forward.epilogue = Epilogue::bias(DataType::BF16);
    narrow.forward.max_packet_elements = 1;
    source = DirectConv1d::emitChannelsLastBackward(narrow);
    EXPECT_EQ(source.input_packet_bytes, 2U);
    EXPECT_EQ(source.launch_blocks_per_sm, 2U);
    strided.input_gradient = false;
    source = DirectConv1d::emitChannelsLastBackward(strided);
    EXPECT_EQ(source.warm_up_steps, 0U);
    EXPECT_EQ(source.values_per_pass, 8U);
    strided.input_gradient = true;
    strided.filter_gradient = false;
    source = DirectConv1d::emitChannelsLastBackward(strided);
    EXPECT_TRUE(source.finish_source.empty());
    EXPECT_EQ(source.scratch_values_per_sum, 0U);
    EXPECT_EQ(source.lanes_per_sum, 1U);
    EXPECT_FALSE(source.bias_gradient);
    ChannelsLastBackwardSpec odd_pass = spec(100, 100, 3, 1, 1, 1);
    odd_pass.values_per_pass = 3;
    EXPECT_THROW(DirectConv1d::validate(odd_pass), std::invalid_argument);
    odd_pass.values_per_pass = 32;
    EXPECT_THROW(DirectConv1d::validate(odd_pass), std::invalid_argument);
    // The sums are in a strand's memory where the spec says so, and by the rule only where the strand holds a lot.
    ChannelsLastBackwardSpec by_steps = spec(100, 100, 7, 1, 1, 3);
    EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(by_steps), 0U);
    const std::string held_source = DirectConv1d::emitChannelsLastBackward(by_steps).source;
    EXPECT_EQ(held_source.find("sum_memory"), std::string::npos);
    by_steps.sum_taps_per_group = 0;
    EXPECT_EQ(DirectConv1d::emitChannelsLastBackward(by_steps).source, held_source);
    for (uint32_t group : {1U, 2U, 4U, 8U, 16U}) {
        ChannelsLastBackwardSpec in_memory = by_steps;
        in_memory.sum_taps_per_group = group;
        const std::string sums_source = DirectConv1d::emitChannelsLastBackward(in_memory).source;
        EXPECT_NE(sums_source.find("volatile float sum_memory["), std::string::npos);
        EXPECT_EQ(sums_source.find("float dw0_0 = 0.0f"), std::string::npos);
        // Without dW there are no sums to keep anywhere.
        in_memory.filter_gradient = false;
        EXPECT_EQ(DirectConv1d::emitChannelsLastBackward(in_memory).source.find("sum_memory"), std::string::npos);
    }
    ChannelsLastBackwardSpec long_filter = spec(400, 400, 63, 1, 1, 31);
    EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(long_filter), DirectConv1d::kChannelsLastBackwardSumTapsPerGroup);
    const std::string rule_source = DirectConv1d::emitChannelsLastBackward(long_filter).source;
    EXPECT_NE(rule_source.find("volatile float sum_memory["), std::string::npos);
    long_filter.sum_taps_per_group = DirectConv1d::kChannelsLastBackwardSumTapsPerGroup;
    EXPECT_EQ(DirectConv1d::emitChannelsLastBackward(long_filter).source, rule_source);
    long_filter.sum_taps_per_group = 0;
    EXPECT_EQ(DirectConv1d::emitChannelsLastBackward(long_filter).source.find("sum_memory"), std::string::npos);
    ChannelsLastBackwardSpec odd_group = by_steps;
    odd_group.sum_taps_per_group = 3;
    EXPECT_THROW(DirectConv1d::validate(odd_group), std::invalid_argument);
    odd_group.sum_taps_per_group = 32;
    EXPECT_THROW(DirectConv1d::validate(odd_group), std::invalid_argument);
}

// How a backward's lanes, packets and passes are chosen.
TEST(DirectConv1dChannelsLast, BackwardLanesPacketsAndPassesFollowTheirRules) {
    const auto spec = [](DataType dtype, uint64_t channels, uint32_t r, uint32_t stride = 1) {
        ChannelsLastBackwardSpec s;
        s.forward.input_dtype = s.forward.filter_dtype = s.forward.output_dtype = dtype;
        s.forward.channels = channels;
        s.forward.input_width = 2048;
        s.forward.output_width = 2048 / stride;
        s.forward.kernel_width = r;
        s.forward.stride = stride;
        s.forward.epilogue = Epilogue::bias(dtype);
        return s;
    };
    const auto expectLanes = [](const ChannelsLastBackwardSpec& s, uint64_t strands, uint64_t lane_slots, uint32_t lanes_per_sum) {
        const DirectConv1d::ChannelsLastBackwardLanes lanes = DirectConv1d::channelsLastBackwardLanes(s);
        EXPECT_EQ(lanes.strands, strands);
        EXPECT_EQ(lanes.lane_slots, lane_slots);
        EXPECT_EQ(lanes.lanes_per_sum, lanes_per_sum);
    };
    // A block adds its lanes' sums where the lanes are whole in it: their slots a power of two, up to 128.
    expectLanes(spec(B16, 512, 3), 128, 128, 2);
    expectLanes(spec(B16, 64, 3), 16, 16, 16);
    // Slots without channels: few of them (100 strands in 128), or lanes short of a warp (3 strands in 4, 10 in 16).
    expectLanes(spec(B16, 400, 3), 100, 128, 2);
    expectLanes(spec(B16, 3, 3), 3, 4, 64);
    expectLanes(spec(F32, 40, 3), 10, 16, 16);
    // Otherwise every lane is a set: 66 strands (62 of 128 slots would idle), and lanes of more than 128 strands.
    expectLanes(spec(B16, 264, 3), 66, 66, 1);
    expectLanes(spec(B16, 2048, 3), 512, 512, 1);
    // No sums, no sets.
    ChannelsLastBackwardSpec no_dw = spec(B16, 64, 3);
    no_dw.filter_gradient = false;
    expectLanes(no_dw, 16, 16, 1);

    // Packets: the largest whose sums are at most 12 floats a thread of a set's lanes with dX, 6 without.
    EXPECT_EQ(DirectConv1d::preferredMaxPacketElements(spec(B16, 512, 3)), 4U);   // 16 floats over 2 lanes
    EXPECT_EQ(DirectConv1d::preferredMaxPacketElements(spec(B16, 2048, 3)), 2U);  // 16 over 1 lane: 8 instead
    EXPECT_EQ(DirectConv1d::preferredMaxPacketElements(spec(B16, 512, 7)), 1U);
    EXPECT_EQ(DirectConv1d::preferredMaxPacketElements(spec(B16, 64, 3)), 4U);
    ChannelsLastBackwardSpec no_dx = spec(B16, 512, 3);
    no_dx.input_gradient = false;
    EXPECT_EQ(DirectConv1d::preferredMaxPacketElements(no_dx), 1U);
    no_dw = spec(B16, 512, 3);
    no_dw.filter_gradient = false;
    EXPECT_EQ(DirectConv1d::preferredMaxPacketElements(no_dw), 8U);  // the spec's own limit

    // Passes: the measured ones, within what a strand holds. With dX 4 steps to 4 taps and 8 from 5.
    EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, 1)), 4U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, 3)), 4U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, 4)), 4U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, 5)), 8U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, 6)), 8U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, 7)), 8U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, 8)), 8U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, 15)), 8U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, 31)), 16U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, 31, 16)), 8U);  // 16 steps at stride 16: 271 slots of x, 351 floats
    EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, 32, 4)), 16U);  // 180 floats
    EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, 32, 3)), 16U);  // 168 floats
    // At stride 1 the budget never shortens a pass: 64 taps hold 287 floats at 16 steps.
    for (uint32_t taps : {17U, 36U, 37U, 44U, 47U, 58U, 59U, 63U, 64U}) {
        SCOPED_TRACE("taps " + std::to_string(taps));
        EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, taps)), 16U);
    }
    // 8 steps where 16 would put the sums of dW in the strand's memory (from 223 floats held: 48 taps) and 8 leaves
    // them in its registers (to 243: 57 taps). A spec that says where the sums are, or takes no dW, keeps the 16.
    for (uint32_t taps : {48U, 49U, 50U, 53U, 55U, 57U}) {
        SCOPED_TRACE("taps " + std::to_string(taps));
        ChannelsLastBackwardSpec long_filter = spec(B16, 512, taps);
        EXPECT_EQ(DirectConv1d::preferredValuesPerPass(long_filter), 8U);
        EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(long_filter), 0U);
        long_filter.values_per_pass = 16;
        EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(long_filter), DirectConv1d::kChannelsLastBackwardSumTapsPerGroup);
        long_filter.values_per_pass = 0;
        long_filter.sum_taps_per_group = 0;
        EXPECT_EQ(DirectConv1d::preferredValuesPerPass(long_filter), 16U);
        long_filter.sum_taps_per_group = DirectConv1d::kChannelsLastBackwardSumTapsPerGroup;
        EXPECT_EQ(DirectConv1d::preferredValuesPerPass(long_filter), 16U);
        long_filter = spec(B16, 512, taps);
        long_filter.filter_gradient = false;
        EXPECT_EQ(DirectConv1d::preferredValuesPerPass(long_filter), 16U);
        long_filter = spec(B16, 512, taps);
        long_filter.input_gradient = false;
        EXPECT_EQ(DirectConv1d::preferredValuesPerPass(long_filter), 16U);  // its sums stay in registers at 16
        EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(long_filter), 0U);
    }
    // Without dX the sums stay in registers at 16 steps at every tap count: 64 taps hold 224 floats.
    for (uint32_t taps : {47U, 48U, 63U, 64U}) {
        SCOPED_TRACE("taps " + std::to_string(taps));
        no_dx = spec(B16, 512, taps);
        no_dx.input_gradient = false;
        EXPECT_EQ(DirectConv1d::preferredValuesPerPass(no_dx), 16U);
        EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(no_dx), 0U);
    }
    // Without dX: 8 steps at every tap count to 16.
    for (uint32_t taps : {1U, 2U, 3U, 4U, 7U, 16U}) {
        no_dx = spec(B16, 512, taps);
        no_dx.input_gradient = false;
        SCOPED_TRACE("taps " + std::to_string(taps));
        EXPECT_EQ(DirectConv1d::preferredValuesPerPass(no_dx), 8U);
    }

    // The sums of dW: in the strand's memory, 16 taps at a time, where it holds more than 222 floats at 16 steps a
    // pass (226 without dX), or 243 at fewer, and the sums are at least a fifth of them.
    const uint32_t by = DirectConv1d::kChannelsLastBackwardSumTapsPerGroup;
    EXPECT_EQ(by, 16U);
    EXPECT_EQ(DirectConv1d::kChannelsLastBackwardSumsHeldLimit, 243U);
    EXPECT_EQ(DirectConv1d::kChannelsLastBackwardSumsHeldLimitAt16, 222U);
    EXPECT_EQ(DirectConv1d::kChannelsLastBackwardSumsHeldLimitAt16WithoutDx, 226U);
    EXPECT_EQ(DirectConv1d::kChannelsLastBackwardSumsShare, 5U);
    // 47 taps: 219 floats at 16 steps. 48 to 57: 223 to 259 at 16 steps, so the rule's 8, and 207 to 243 floats.
    for (uint32_t taps : {1U, 3U, 15U, 31U, 47U, 48U, 49U, 53U, 57U}) {
        SCOPED_TRACE("taps " + std::to_string(taps));
        EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(spec(B16, 512, taps)), 0U);
    }
    for (uint32_t taps : {58U, 59U, 63U, 64U}) {  // 58 taps: 247 floats at 8 steps, 59 of them sums; 263 at 16
        SCOPED_TRACE("taps " + std::to_string(taps));
        EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(spec(B16, 512, taps)), by);
    }
    EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(spec(B16, 512, 47, 2)), 0U);   // 211 floats
    // 63 taps at stride 2: 267 floats at 16 steps, 64 of them sums, so the rule's 8, and 243.
    EXPECT_EQ(DirectConv1d::preferredValuesPerPass(spec(B16, 512, 63, 2)), 8U);
    EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(spec(B16, 512, 63, 2)), 0U);
    EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(spec(B16, 512, 33, 8)), 0U);   // 240 floats, 34 of them sums: 153 slots of x
    EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(spec(B16, 512, 31, 16)), 0U);  // 215 floats at its 8 steps
    // At the spec's own pass: 55 taps hold 235 floats at 8 steps and 251 at 16; 59 taps 251 at 8.
    ChannelsLastBackwardSpec short_pass = spec(B16, 512, 55);
    short_pass.values_per_pass = 8;
    EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(short_pass), 0U);
    short_pass.values_per_pass = 16;
    EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(short_pass), by);
    short_pass = spec(B16, 512, 59);
    short_pass.values_per_pass = 8;
    EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(short_pass), by);
    // Without dW there are no sums.
    no_dw = spec(B16, 512, 63);
    no_dw.filter_gradient = false;
    EXPECT_EQ(DirectConv1d::preferredSumTapsPerGroup(no_dw), 0U);
}

// The lanes of a run: no more of them than are as long as the shortest lane allows, of one length but the last, and
// one pass with their early steps or whole passes.
TEST(DirectConv1dChannelsLast, LaneStepsStayWithinTheShortestLaneAndEndWithAPass) {
    using DirectConv1d::channelsLastLaneSteps;
    // 2049 steps, lanes of at least 259 (16 rows over 127 lanes): 7 lanes of 293 fit, 8 of 259 do not. At 4 steps a
    // pass, 296 steps are the 74 passes, with 2 warm-up steps (a pass before them) or none.
    EXPECT_EQ(channelsLastLaneSteps(2049, 259, 259, 1, 0), 293U);
    EXPECT_EQ(channelsLastLaneSteps(2049, 259, 259, 4, 2), 296U);
    EXPECT_EQ(channelsLastLaneSteps(2049, 259, 259, 4, 0), 296U);
    // The steps divide evenly: nothing to lengthen.
    EXPECT_EQ(channelsLastLaneSteps(2048, 256, 256, 4, 0), 256U);
    EXPECT_EQ(channelsLastLaneSteps(2048, 254, 254, 2, 2), 256U);
    // Lanes that are a pass with their warm-up are that one pass: a step and two of warm-up are a pass of 4 with a
    // second step, and 6 of warm-up leave 2 of a pass of 8. Longer ones are whole passes.
    EXPECT_EQ(channelsLastLaneSteps(2049, 1, 1, 4, 2), 2U);
    EXPECT_EQ(channelsLastLaneSteps(2049, 1, 1, 4, 0), 4U);
    EXPECT_EQ(channelsLastLaneSteps(129, 1, 1, 8, 6), 2U);
    EXPECT_EQ(channelsLastLaneSteps(129, 2, 2, 8, 6), 8U);  // 65 lanes of 2 are 64 with one of 3: past the pass
    EXPECT_EQ(channelsLastLaneSteps(128, 2, 2, 8, 6), 2U);
    EXPECT_EQ(channelsLastLaneSteps(129, 1, 1, 16, 14), 2U);
    EXPECT_EQ(channelsLastLaneSteps(129, 1, 1, 16, 62), 16U);  // the warm-up alone is past a pass
    EXPECT_EQ(channelsLastLaneSteps(2049, 4, 4, 4, 2), 8U);
    EXPECT_EQ(channelsLastLaneSteps(2049, 5, 5, 16, 30), 16U);
    // A warm-up of whole passes changes nothing; never more than the run, never less than a step.
    EXPECT_EQ(channelsLastLaneSteps(100, 10, 10, 4, 8), 12U);
    EXPECT_EQ(channelsLastLaneSteps(100, 100, 100, 16, 0), 100U);
    EXPECT_EQ(channelsLastLaneSteps(100, 1000, 1000, 16, 3), 100U);
    EXPECT_EQ(channelsLastLaneSteps(3, 1, 1, 16, 0), 3U);
    EXPECT_EQ(channelsLastLaneSteps(1, 0, 0, 1, 0), 1U);
    EXPECT_THROW((void)channelsLastLaneSteps(0, 1, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW((void)channelsLastLaneSteps(10, 1, 1, 0, 0), std::invalid_argument);
    // A preferred lane longer than the shortest: as many lanes as keep them no longer than it. 2049 steps at a
    // preferred 781 are 3 lanes of 683 (2 of 1025 would be longer), which 2 warm-up steps and passes of 4 make 686.
    EXPECT_EQ(channelsLastLaneSteps(2049, 259, 781, 1, 0), 683U);
    EXPECT_EQ(channelsLastLaneSteps(2049, 259, 781, 4, 2), 684U);
    // 129 steps at a preferred 49: 3 lanes of 43, not the 4 of 33 the shortest lane allows, nor one of 129.
    EXPECT_EQ(channelsLastLaneSteps(129, 26, 49, 1, 0), 43U);
    EXPECT_EQ(channelsLastLaneSteps(129, 26, 49, 4, 2), 44U);
    // The shortest lane still bounds the count: a preferred lane under it is the shortest, and one past the run is the
    // run.
    EXPECT_EQ(channelsLastLaneSteps(2049, 259, 100, 1, 0), channelsLastLaneSteps(2049, 259, 259, 1, 0));
    EXPECT_EQ(channelsLastLaneSteps(2049, 259, 100000, 4, 2), 2049U);
    EXPECT_EQ(channelsLastLaneSteps(2049, 4, 7, 4, 2), 8U);  // N 1 on half the device's blocks: 3 passes, one early
    for (uint64_t run : {1ULL, 7ULL, 129ULL, 257ULL, 2049ULL, 2063ULL, 16385ULL}) {
        for (uint64_t shortest : {1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 25ULL, 49ULL, 97ULL, 259ULL, 5000ULL, 100000ULL}) {
            for (const uint64_t preferred : std::vector<uint64_t>{0, shortest, shortest + 1, 2 * shortest, 3 * shortest + 1, 8 * shortest, 1ULL << 40}) {
                for (uint32_t pass : {1U, 2U, 4U, 8U, 16U}) {
                    for (uint32_t warm_up : {0U, 1U, 2U, 6U, 14U, 30U, 62U}) {
                        SCOPED_TRACE("run " + std::to_string(run) + " shortest " + std::to_string(shortest) + " preferred " +
                                     std::to_string(preferred) + " pass " + std::to_string(pass) + " warm-up " + std::to_string(warm_up));
                        const uint64_t steps = channelsLastLaneSteps(run, shortest, preferred, pass, warm_up);
                        ASSERT_GE(steps, 1U);
                        ASSERT_LE(steps, run);
                        ASSERT_GE(steps, std::min(shortest, run));  // so no more lanes than the shortest lane allows
                        const uint64_t lanes = (run + steps - 1) / steps;
                        ASSERT_LE(lanes, std::max<uint64_t>(1, run / std::max<uint64_t>(1, std::min(shortest, run))));
                        // One pass with its warm-up, or whole passes.
                        if (steps < run) ASSERT_TRUE(steps + warm_up == pass || steps % pass == 0U);
                        if (steps < run && steps + warm_up == pass && warm_up != 0) ASSERT_LT(steps, pass);
                        // No longer than the preferred lane, but for what fills the last pass, unless the shortest
                        // lane allows no more lanes; and never shorter than with no preference.
                        const uint64_t bound = std::max(std::min(shortest, run), std::min(preferred, run));
                        const uint64_t most = std::max<uint64_t>(1, run / std::max<uint64_t>(1, std::min(shortest, run)));
                        const uint64_t at_most = (run + most - 1) / most;  // the lanes the shortest lane allows, evened
                        ASSERT_LE(steps, std::max(bound, at_most) + pass - 1);
                        ASSERT_GE(steps, channelsLastLaneSteps(run, shortest, shortest, pass, warm_up));
                    }
                }
            }
        }
    }
}

// A backward launch covers every lane, and its scratch holds every set of sums.
// The preferred lane of a launch that means to fill some lanes: whole lanes to a run, no more than the meant ones give
// it unless that fills under three quarters of them.
TEST(DirectConv1dChannelsLast, PreferredLaneGivesARunWholeLanesOfTheMeantOnes) {
    using DirectConv1d::channelsLastPreferredLane;
    // An RTX 5090's 170 SMs at a block each; a block is two lanes of 128 slots: 340 lanes.
    EXPECT_EQ(channelsLastPreferredLane(2048, 16, 340), 98U);    // 21 lanes a run of 21.25 (168 blocks), not 22 (176)
    EXPECT_EQ(channelsLastPreferredLane(16384, 2, 340), 97U);    // 170 lanes a run: as meant
    EXPECT_EQ(channelsLastPreferredLane(1024, 32, 340), 103U);   // dilation 2: 10 of 10.6
    EXPECT_EQ(channelsLastPreferredLane(256, 128, 340), 128U);   // dilation 8: 2 of 2.66 fill 256 of 340, three quarters
    EXPECT_EQ(channelsLastPreferredLane(128, 128, 340), 64U);    // N 128 of W 128
    EXPECT_EQ(channelsLastPreferredLane(2048, 1, 340), 7U);      // N 1
    // Lanes of two blocks (85 of them) and of four (42).
    EXPECT_EQ(channelsLastPreferredLane(2048, 16, 85), 410U);    // 5 of 5.3
    EXPECT_EQ(channelsLastPreferredLane(2048, 16, 42), 1024U);   // 2 of 2.6 fill 32 of 42: over three quarters
    // Under three quarters: one lane more.
    EXPECT_EQ(channelsLastPreferredLane(2048, 16, 43), 683U);    // 2 would fill 32 of 43
    EXPECT_EQ(channelsLastPreferredLane(2048, 16, 30), 1024U);   // 1 would fill 16 of 30
    EXPECT_EQ(channelsLastPreferredLane(2048, 16, 21), 2048U);   // 1 fills 16 of 21
    EXPECT_EQ(channelsLastPreferredLane(2048, 16, 22), 1024U);
    // More runs than meant lanes: a lane a run. No more lanes than steps.
    EXPECT_EQ(channelsLastPreferredLane(2048, 128, 85), 2048U);
    EXPECT_EQ(channelsLastPreferredLane(100, 1000, 3), 100U);
    EXPECT_EQ(channelsLastPreferredLane(4, 1, 340), 1U);
    EXPECT_THROW((void)channelsLastPreferredLane(0, 1, 1), std::invalid_argument);
    EXPECT_THROW((void)channelsLastPreferredLane(1, 0, 1), std::invalid_argument);
    EXPECT_THROW((void)channelsLastPreferredLane(1, 1, 0), std::invalid_argument);
    for (uint64_t run : {1ULL, 2ULL, 7ULL, 128ULL, 129ULL, 2048ULL, 2049ULL, 16385ULL}) {
        for (uint64_t runs : {1ULL, 2ULL, 3ULL, 16ULL, 32ULL, 127ULL, 128ULL, 1000ULL, 1ULL << 40}) {
            for (uint64_t meant : {1ULL, 2ULL, 21ULL, 22ULL, 42ULL, 43ULL, 85ULL, 170ULL, 340ULL, 341ULL, 2720ULL, 1ULL << 50}) {
                SCOPED_TRACE("run " + std::to_string(run) + " runs " + std::to_string(runs) + " meant " + std::to_string(meant));
                const uint64_t lane = channelsLastPreferredLane(run, runs, meant);
                ASSERT_GE(lane, 1U);
                ASSERT_LE(lane, run);
                const uint64_t lanes = (run + lane - 1) / lane;
                const uint64_t down = std::max<uint64_t>(1, meant / runs);
                ASSERT_LE(lanes, down + 1);
                if (meant < runs) {
                    ASSERT_EQ(lane, run);
                    continue;
                }
                const bool fills = meant - down * runs <= meant / 4;
                if (fills) {
                    ASSERT_LE(lanes, down);  // so lanes * runs <= meant
                    ASSERT_EQ(lane, (run + std::min(down, run) - 1) / std::min(down, run));
                } else {
                    ASSERT_EQ(lane, (run + std::min(down + 1, run) - 1) / std::min(down + 1, run));
                }
            }
        }
    }
}

TEST(DirectConv1dChannelsLast, TheBackwardLaunchCoversEveryLane) {
    REQUIRE_CUDA_DEVICE();
    ChannelsLastBackwardSpec spec;
    spec.forward.input_dtype = spec.forward.filter_dtype = spec.forward.output_dtype = DataType::BF16;
    spec.forward.channels = 512;
    spec.forward.input_width = 2048;
    spec.forward.output_width = 2048;
    spec.forward.kernel_width = 3;
    spec.forward.dilation = 8;
    spec.forward.pre_padding = 8;
    spec.forward.epilogue = Epilogue::bias(DataType::BF16);
    ChannelsLastDirectConv1dBackward conv(spec, 0);
    ASSERT_EQ(conv.phases(), 8U);
    ASSERT_EQ(conv.laneSlots(), 128U);
    ASSERT_EQ(conv.lanesPerSum(), 2U);
    EXPECT_EQ(conv.valuesPerPass(), 4U);
    const uint64_t phase_steps = conv.steps().steps;
    ASSERT_GE(phase_steps, 256U);
    conv.setMinValuesPerLane(100);
    ChannelsLastDirectConv1dBackward::Launch launch = conv.launchFor(16);
    EXPECT_GE(launch.values_per_lane, 100U);
    EXPECT_LE(launch.values_per_lane, phase_steps);
    const uint64_t segments = (phase_steps + launch.values_per_lane - 1) / launch.values_per_lane;
    EXPECT_EQ(launch.lanes, 16U * 8U * segments);
    EXPECT_EQ(launch.grid_blocks, (launch.lanes * conv.laneSlots() + 255) / 256);
    EXPECT_EQ(conv.sumSets(16), (launch.lanes + 1) / 2);
    EXPECT_TRUE(conv.needsFinish(16));
    EXPECT_EQ(conv.scratchElements(16), conv.sumSets(16) * 512U * 4U);
    // A minimum past a phase's length: one lane a phase.
    conv.setMinValuesPerLane(100000);
    launch = conv.launchFor(16);
    EXPECT_EQ(launch.values_per_lane, phase_steps);
    EXPECT_EQ(launch.lanes, 16U * 8U);
    EXPECT_EQ(conv.sumSets(16), 64U);
    EXPECT_EQ(conv.launchFor(0).grid_blocks, 0U);
    EXPECT_EQ(conv.sumSets(0), 0U);
    EXPECT_EQ(conv.scratchElements(0), 0U);
    // Without the minimum set, a lane is at least a pass, ends with one, and the launch is within the blocks the device
    // holds at once.
    conv.setMinValuesPerLane(0);
    for (const uint64_t rows : {1ULL, 2ULL, 16ULL, 128ULL}) {
        SCOPED_TRACE("rows " + std::to_string(rows));
        launch = conv.launchFor(rows);
        EXPECT_GE(launch.values_per_lane, std::min<uint64_t>(conv.valuesPerPass(), phase_steps));
        EXPECT_LE(launch.values_per_lane, phase_steps);
        // A lane is one pass with its warm-up, or starts whole passes early and is whole passes long.
        EXPECT_EQ(conv.leadSteps() % conv.valuesPerPass(), 0U);
        if (launch.values_per_lane < phase_steps)
            EXPECT_TRUE(launch.values_per_lane + conv.warmUpSteps() == conv.valuesPerPass() ||
                        launch.values_per_lane % conv.valuesPerPass() == 0U);
        const uint64_t lanes_a_phase = (phase_steps + launch.values_per_lane - 1) / launch.values_per_lane;
        EXPECT_EQ(launch.lanes, rows * 8U * lanes_a_phase);
        EXPECT_EQ(launch.grid_blocks, (launch.lanes * conv.laneSlots() + 255) / 256);
        // One lane a phase is the fewest there are; more only within the device's blocks.
        if (lanes_a_phase > 1) EXPECT_LE(launch.grid_blocks, conv.residentBlocks());
        EXPECT_EQ(conv.scratchElements(rows), conv.sumSets(rows) > 1 ? conv.sumSets(rows) * 512U * 4U : 0U);
    }
    // The launch means to fill the blocks an SM of its packets' rule (8 bytes here: one), not every block the device
    // holds: lanes no shorter and no more than filling them all gives, the same where the device holds no more.
    EXPECT_EQ(conv.launchBlocksPerSm(), 1U);
    EXPECT_EQ(conv.launchBlocksPerSm(), DirectConv1d::channelsLastBackwardBlocksPerSm(4 * 2));
    for (const uint64_t rows : {1ULL, 2ULL, 16ULL, 128ULL}) {
        SCOPED_TRACE("rows " + std::to_string(rows));
        const ChannelsLastDirectConv1dBackward::Launch meant = conv.launchFor(rows);
        const uint64_t meant_scratch = conv.scratchElements(rows);
        conv.setLaunchBlocksPerSm(0);
        const ChannelsLastDirectConv1dBackward::Launch every = conv.launchFor(rows);
        EXPECT_GE(meant.values_per_lane, every.values_per_lane);
        EXPECT_LE(meant.lanes, every.lanes);
        EXPECT_LE(meant.grid_blocks, every.grid_blocks);
        EXPECT_LE(meant_scratch, conv.scratchElements(rows));
        if (conv.residentBlocks() <= conv.smCount()) EXPECT_EQ(meant.lanes, every.lanes);
        // A phase of a row has whole lanes: no more than the meant blocks' lanes give it, or one more where those
        // would fill under three quarters of them (DirectConv1d::channelsLastPreferredLane).
        if (conv.residentBlocks() > conv.smCount()) {
            const uint64_t meant_lanes = std::max<uint64_t>(1, conv.smCount() * 256ULL / conv.laneSlots());
            const uint64_t down = std::max<uint64_t>(1, meant_lanes / (rows * 8U));
            const uint64_t lanes_a_phase = meant.lanes / (rows * 8U);
            EXPECT_LE(lanes_a_phase, down + 1);
            if (meant_lanes >= rows * 8U && meant_lanes - down * rows * 8U <= meant_lanes / 4) {
                EXPECT_LE(lanes_a_phase, down);
                EXPECT_LE(meant.grid_blocks, conv.smCount());
            }
        }
        // More an SM than the device holds is the device's.
        conv.setLaunchBlocksPerSm(1024);
        EXPECT_EQ(conv.launchFor(rows).lanes, every.lanes);
        conv.setLaunchBlocksPerSm(1);
    }
    // A share of the device's blocks: lanes no shorter and no more than the whole of them gives, within the share
    // where a phase has several, and no more scratch.
    const ChannelsLastDirectConv1dBackward::Launch whole = conv.launchFor(16);
    const uint64_t whole_scratch = conv.scratchElements(16);
    for (const double share : {0.5, 0.125}) {
        SCOPED_TRACE("share " + std::to_string(share));
        conv.setResidentGridMultiple(share);
        launch = conv.launchFor(16);
        EXPECT_GE(launch.values_per_lane, whole.values_per_lane);
        EXPECT_LE(launch.lanes, whole.lanes);
        // A lane is one pass with its warm-up, or starts whole passes early and is whole passes long.
        EXPECT_EQ(conv.leadSteps() % conv.valuesPerPass(), 0U);
        if (launch.values_per_lane < phase_steps)
            EXPECT_TRUE(launch.values_per_lane + conv.warmUpSteps() == conv.valuesPerPass() ||
                        launch.values_per_lane % conv.valuesPerPass() == 0U);
        const uint64_t lanes_a_phase = (phase_steps + launch.values_per_lane - 1) / launch.values_per_lane;
        EXPECT_EQ(launch.lanes, 16U * 8U * lanes_a_phase);
        EXPECT_EQ(launch.grid_blocks, (launch.lanes * conv.laneSlots() + 255) / 256);
        const uint64_t held = std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(static_cast<double>(conv.residentBlocks()) * share)));
        if (lanes_a_phase > 1) EXPECT_LE(launch.grid_blocks, held);
        EXPECT_LE(conv.scratchElements(16), whole_scratch);
        EXPECT_EQ(conv.scratchElements(16), conv.sumSets(16) > 1 ? conv.sumSets(16) * 512U * 4U : 0U);
    }
}
