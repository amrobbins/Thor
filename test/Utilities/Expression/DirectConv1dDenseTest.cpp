#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/DirectConv1dSource.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace ThorImplementation;
using DirectConv1d::DenseBackwardSpec;
using DirectConv1d::DenseForwardSpec;
using DirectConv1d::Epilogue;
using DirectConv1d::Neighbors;

namespace {

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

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
    uint64_t channels;  // output channels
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
    uint32_t max_packet_elements = 8;
    uint64_t channels_per_group = 1;  // cg
    uint64_t outputs_per_group = 1;   // m
};

uint64_t outputWidth(const Case& c) {
    const uint64_t span = static_cast<uint64_t>(c.dilation) * (c.kernel_width - 1);
    return (c.input_width + c.pre_padding + c.post_padding - span - 1) / c.stride + 1;
}

uint32_t span(uint32_t kernel_width, uint32_t dilation) { return dilation * (kernel_width - 1); }

// Runs one case on the GPU and compares every element of the active batch items with a direct CPU evaluation.
void runCase(const Case& c, uint32_t seed) {
    SCOPED_TRACE(c.name);
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    const uint64_t C = c.channels, W = c.input_width, R = c.kernel_width;
    const uint64_t cg = c.channels_per_group, m = c.outputs_per_group;
    const uint64_t C_in = C / m * cg;
    const uint64_t W_out = outputWidth(c);

    // x: the active batch items as stored; NaN in the others.
    std::vector<float> x(c.batch * C_in * W);
    for (uint64_t i = 0; i < x.size(); ++i)
        x[i] = i < c.active * C_in * W ? stored(c.input_dtype, uniform(rng)) : std::numeric_limits<float>::quiet_NaN();
    std::vector<float> filter(C * cg * R);
    for (float& value : filter) value = stored(c.filter_dtype, uniform(rng));
    std::vector<float> bias(C);
    for (float& value : bias) value = stored(c.input_dtype, uniform(rng));

    DenseForwardSpec spec;
    spec.input_dtype = c.input_dtype;
    spec.filter_dtype = c.filter_dtype;
    spec.output_dtype = c.output_dtype;
    spec.channels = C;
    spec.channels_per_group = cg;
    spec.outputs_per_group = m;
    spec.input_width = W;
    spec.output_width = W_out;
    spec.kernel_width = c.kernel_width;
    spec.stride = c.stride;
    spec.dilation = c.dilation;
    spec.pre_padding = c.pre_padding;
    spec.epilogue = c.epilogue == 0   ? Epilogue::none()
                    : c.epilogue == 1 ? Epilogue::bias(c.input_dtype)
                                      : Epilogue::biasRelu(c.input_dtype);
    spec.max_packet_elements = c.max_packet_elements;

    DenseDirectConv1dForward conv(spec, 0);
    conv.setMinValuesPerLane(c.min_values_per_lane);

    ASSERT_EQ(conv.inputChannels(), C_in);
    Tensor gpu_x = toGpu(c.input_dtype, {c.batch, C_in, W}, x, stream);
    Tensor gpu_filter = toGpu(c.filter_dtype, {C, cg, R}, filter, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.input_dtype, {C}, bias, stream));
    Tensor gpu_y = toGpu(c.output_dtype, {c.batch, C, W_out}, std::vector<float>(c.batch * C * W_out, kUntouched), stream);

    conv.run(gpu_x, gpu_filter, operands, gpu_y, c.active, stream);
    stream.synchronize();
    const std::vector<float> y = fromGpu(gpu_y, stream);

    const float rtol = c.output_dtype == DataType::FP32 ? 2.0e-5F : c.output_dtype == DataType::FP16 ? 2.0e-3F : 1.6e-2F;
    uint64_t failures = 0;
    for (uint64_t n = 0; n < c.active; ++n) {
        for (uint64_t channel = 0; channel < C; ++channel) {
            const uint64_t first_row = (n * C_in + channel / m * cg) * W;  // the group's first input row
            for (uint64_t wo = 0; wo < W_out; ++wo) {
                float acc = 0.0F;
                float magnitude = 0.0F;
                for (uint64_t ci = 0; ci < cg; ++ci) {
                    for (uint64_t k = 0; k < R; ++k) {
                        const int64_t p = static_cast<int64_t>(wo * c.stride) - c.pre_padding + static_cast<int64_t>(k * c.dilation);
                        const float value = (p >= 0 && p < static_cast<int64_t>(W)) ? x[first_row + ci * W + static_cast<uint64_t>(p)] : 0.0F;
                        const float weight = filter[(channel * cg + ci) * R + k];
                        acc = (ci == 0 && k == 0) ? weight * value : std::fmaf(weight, value, acc);
                        magnitude += std::fabs(weight * value);
                    }
                }
                if (c.epilogue != 0) {
                    acc += bias[channel];
                    magnitude += std::fabs(bias[channel]);
                }
                if (c.epilogue == 2) acc = std::max(acc, 0.0F);
                const float want = stored(c.output_dtype, acc);
                const float got = y[(n * C + channel) * W_out + wo];
                // The sum's own rounding (in FP32) plus one unit of the output format.
                const float tolerance = 4.0e-6F * magnitude + rtol * std::fabs(want) + 1.0e-30F;
                if (!(std::fabs(got - want) <= tolerance)) {
                    if (failures++ < 8)
                        ADD_FAILURE() << "batch item " << n << " channel " << channel << " position " << wo << ": got " << got << ", want " << want;
                }
            }
        }
    }
    EXPECT_EQ(failures, 0U);

    uint64_t written_past_active = 0;
    for (uint64_t i = c.active * C * W_out; i < y.size(); ++i) written_past_active += y[i] != kUntouched;
    EXPECT_EQ(written_past_active, 0U) << "the kernel wrote past the active batch items";
}

DenseForwardSpec forwardSpecOf(const Case& c) {
    DenseForwardSpec spec;
    spec.input_dtype = c.input_dtype;
    spec.filter_dtype = c.filter_dtype;
    spec.output_dtype = c.output_dtype;
    spec.channels = c.channels;
    spec.channels_per_group = c.channels_per_group;
    spec.outputs_per_group = c.outputs_per_group;
    spec.input_width = c.input_width;
    spec.output_width = outputWidth(c);
    spec.kernel_width = c.kernel_width;
    spec.stride = c.stride;
    spec.dilation = c.dilation;
    spec.pre_padding = c.pre_padding;
    spec.epilogue = c.epilogue == 0   ? Epilogue::none()
                    : c.epilogue == 1 ? Epilogue::bias(c.input_dtype)
                                      : Epilogue::biasRelu(c.input_dtype);
    spec.max_packet_elements = c.max_packet_elements;
    return spec;
}

struct BackwardResult {
    std::vector<float> dx, dw, dbias;
};

// Runs one case's backward (depthwise or grouped) on the GPU and compares dX, dW and dBias with a direct CPU evaluation.
BackwardResult runBackwardCase(const Case& c,
                               uint32_t seed,
                               bool input_gradient,
                               bool filter_gradient,
                               DataType gradient_dtype = DataType::FP32,
                               Neighbors neighbors = Neighbors::RECOMPUTE) {
    SCOPED_TRACE(c.name + (input_gradient ? "" : " [no dX]") + (filter_gradient ? "" : " [no dW]") +
                 (neighbors == Neighbors::SHARED ? " [shared]" : ""));
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    // C output channels; cg input and m output channels a group; C_in input channels; T filter taps an output channel.
    const uint64_t C = c.channels, W = c.input_width, R = c.kernel_width;
    const uint64_t cg = c.channels_per_group, m = c.outputs_per_group, C_in = C / m * cg, T = cg * R;
    const uint64_t W_out = outputWidth(c);
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // x and dY: the active batch items as stored; NaN in the others.
    std::vector<float> x(c.batch * C_in * W), dy(c.batch * C * W_out);
    for (uint64_t i = 0; i < x.size(); ++i) x[i] = i < c.active * C_in * W ? stored(c.input_dtype, uniform(rng)) : nan;
    for (uint64_t i = 0; i < dy.size(); ++i) dy[i] = i < c.active * C * W_out ? stored(c.output_dtype, uniform(rng)) : nan;
    std::vector<float> filter(C * T), bias(C);
    for (float& value : filter) value = stored(c.filter_dtype, uniform(rng));
    for (float& value : bias) value = stored(c.input_dtype, 0.25F * uniform(rng));

    DenseBackwardSpec spec;
    spec.forward = forwardSpecOf(c);
    spec.input_gradient = input_gradient;
    spec.filter_gradient = filter_gradient;
    spec.filter_gradient_dtype = spec.bias_gradient_dtype = gradient_dtype;
    spec.neighbors = neighbors;
    DenseDirectConv1dBackward conv(spec, 0);
    conv.setMinValuesPerLane(c.min_values_per_lane);
    EXPECT_EQ(conv.biasGradient(), filter_gradient && c.epilogue != 0);

    Tensor gpu_x = toGpu(c.input_dtype, {c.batch, C_in, W}, x, stream);
    Tensor gpu_dy = toGpu(c.output_dtype, {c.batch, C, W_out}, dy, stream);
    Tensor gpu_filter = toGpu(c.filter_dtype, {C, cg, R}, filter, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.input_dtype, {C}, bias, stream));
    Tensor gpu_dx = toGpu(c.input_dtype, {c.batch, C_in, W}, std::vector<float>(c.batch * C_in * W, kUntouched), stream);
    Tensor gpu_dw = toGpu(gradient_dtype, {C, cg, R}, std::vector<float>(C * T, kUntouched), stream);
    Tensor gpu_dbias = toGpu(gradient_dtype, {C}, std::vector<float>(C, kUntouched), stream);
    const uint64_t scratch_elements = std::max<uint64_t>(conv.scratchElements(c.active), 1);
    Tensor gpu_scratch = toGpu(DataType::FP32, {scratch_elements}, std::vector<float>(scratch_elements, nan), stream);

    conv.run(gpu_x, gpu_dy, gpu_filter, operands, gpu_dx, gpu_dw, gpu_dbias, gpu_scratch, c.active, stream);
    stream.synchronize();
    BackwardResult result{fromGpu(gpu_dx, stream), fromGpu(gpu_dw, stream), fromGpu(gpu_dbias, stream)};

    // dZ = dY * derivative(Z), with Z summed as the kernels sum it so that a ReLU switches at the same inputs.
    // x of input channel `channel`; input row ci of output channel co's group is channel (co / m) * cg + ci.
    const auto inputAt = [&](uint64_t n, uint64_t channel, int64_t p) {
        return (p >= 0 && p < static_cast<int64_t>(W)) ? x[(n * C_in + channel) * W + static_cast<uint64_t>(p)] : 0.0F;
    };
    const auto tapPosition = [&](uint64_t wo, uint64_t k) {
        return static_cast<int64_t>(wo * c.stride) - c.pre_padding + static_cast<int64_t>(k * c.dilation);
    };
    std::vector<float> dz(c.active * C * W_out);
    for (uint64_t n = 0; n < c.active; ++n) {
        for (uint64_t channel = 0; channel < C; ++channel) {
            for (uint64_t wo = 0; wo < W_out; ++wo) {
                float derivative = 1.0F;
                if (c.epilogue == 2) {
                    float z = 0.0F;
                    for (uint64_t t = 0; t < T; ++t) {  // input rows ascending, each one's taps ascending
                        const float weight = filter[channel * T + t];
                        const float value = inputAt(n, channel / m * cg + t / R, tapPosition(wo, t % R));
                        z = t == 0 ? weight * value : std::fmaf(weight, value, z);
                    }
                    derivative = (z + bias[channel]) > 0.0F ? 1.0F : 0.0F;
                }
                dz[(n * C + channel) * W_out + wo] = dy[(n * C + channel) * W_out + wo] * derivative;
            }
        }
    }

    uint64_t failures = 0;
    if (input_gradient) {
        std::vector<double> want(c.active * C_in * W, 0.0), magnitude(c.active * C_in * W, 0.0);
        for (uint64_t n = 0; n < c.active; ++n) {
            for (uint64_t channel = 0; channel < C; ++channel) {
                for (uint64_t wo = 0; wo < W_out; ++wo) {
                    for (uint64_t t = 0; t < T; ++t) {
                        const int64_t p = tapPosition(wo, t % R);
                        if (p < 0 || p >= static_cast<int64_t>(W)) continue;
                        const double term = static_cast<double>(filter[channel * T + t]) * dz[(n * C + channel) * W_out + wo];
                        const uint64_t at = (n * C_in + channel / m * cg + t / R) * W + static_cast<uint64_t>(p);
                        want[at] += term;
                        magnitude[at] += std::fabs(term);
                    }
                }
            }
        }
        const float rtol = c.input_dtype == DataType::FP32 ? 2.0e-5F : c.input_dtype == DataType::FP16 ? 2.0e-3F : 1.6e-2F;
        for (uint64_t i = 0; i < want.size(); ++i) {
            const double tolerance = 4.0e-6 * magnitude[i] + rtol * std::fabs(want[i]) + 1.0e-30;
            if (!(std::fabs(result.dx[i] - want[i]) <= tolerance)) {
                if (failures++ < 8) ADD_FAILURE() << "dX element " << i << ": got " << result.dx[i] << ", want " << want[i];
            }
        }
    }
    uint64_t written_outside = 0;
    for (uint64_t i = input_gradient ? c.active * C_in * W : 0; i < result.dx.size(); ++i) written_outside += result.dx[i] != kUntouched;
    EXPECT_EQ(written_outside, 0U) << "dX was written where it should not be";

    if (filter_gradient) {
        const float rtol = gradient_dtype == DataType::FP32 ? 2.0e-5F : gradient_dtype == DataType::FP16 ? 2.0e-3F : 1.6e-2F;
        for (uint64_t channel = 0; channel < C; ++channel) {
            for (uint64_t k = 0; k <= T; ++k) {  // the channel's filter taps, then its bias
                if (k == T && c.epilogue == 0) continue;
                double want = 0.0, magnitude = 0.0;
                for (uint64_t n = 0; n < c.active; ++n) {
                    for (uint64_t wo = 0; wo < W_out; ++wo) {
                        const double term = static_cast<double>(dz[(n * C + channel) * W_out + wo]) *
                                            (k == T ? 1.0 : static_cast<double>(inputAt(n, channel / m * cg + k / R, tapPosition(wo, k % R))));
                        want += term;
                        magnitude += std::fabs(term);
                    }
                }
                const float got = k == T ? result.dbias[channel] : result.dw[channel * T + k];
                const double tolerance = 4.0e-6 * magnitude + rtol * std::fabs(want) + 1.0e-30;
                if (!(std::fabs(got - want) <= tolerance)) {
                    if (failures++ < 8) ADD_FAILURE() << "channel " << channel << (k == T ? " dBias" : " dW tap ") << k << ": got " << got << ", want " << want;
                }
            }
        }
        if (c.epilogue == 0) {
            for (float value : result.dbias) EXPECT_EQ(value, kUntouched) << "no bias, no bias gradient";
        }
    } else {
        for (float value : result.dw) EXPECT_EQ(value, kUntouched);
        for (float value : result.dbias) EXPECT_EQ(value, kUntouched);
    }
    EXPECT_EQ(failures, 0U);
    return result;
}

bool hasSharedForm(const Case& c) {
    DenseBackwardSpec spec;
    spec.forward = forwardSpecOf(c);
    return DirectConv1d::sharedNeighborsApply(spec);
}

size_t occurrences(const std::string& text, const std::string& what) {
    size_t count = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++count;
    return count;
}

}  // namespace

TEST(DirectConv1dDenseSource, PacketsFollowBothWidthsAndTheDtypes) {
    DenseForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 16;
    spec.kernel_width = 4;
    spec.pre_padding = 3;
    const auto packet = [&](uint64_t w_in, uint64_t w_out) {
        spec.input_width = w_in;
        spec.output_width = w_out;
        return DirectConv1d::packetElements(spec);
    };
    EXPECT_EQ(packet(2048, 2048), 8U);  // 16-byte packets
    EXPECT_EQ(packet(3000, 3000), 8U);
    EXPECT_EQ(packet(3000, 1500), 4U);  // the largest power of two dividing both widths
    EXPECT_EQ(packet(2046, 2046), 2U);
    EXPECT_EQ(packet(2047, 2047), 1U);
    EXPECT_EQ(packet(2048, 2045), 1U);
    spec.output_dtype = DataType::FP32;
    EXPECT_EQ(packet(2048, 2048), 4U);  // the FP32 output packet is the 16-byte one
    spec.output_dtype = DataType::BF16;
    spec.max_packet_elements = 2;
    EXPECT_EQ(packet(2048, 2048), 2U);
}

TEST(DirectConv1dDenseSource, AnOutputPacketReadsTheAlignedPacketsHoldingItsTaps) {
    DenseForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 1024;
    spec.input_width = spec.output_width = 2048;
    spec.kernel_width = 4;
    spec.pre_padding = 3;  // causal: positions wo - 3 ... wo + 7 of a packet at wo: its own packet and the one before
    DirectConv1d::DenseForwardSource source = DirectConv1d::emitDenseForward(spec);
    EXPECT_EQ(source.packet_elements, 8U);
    EXPECT_EQ(source.input_packets, 2U);
    EXPECT_EQ(source.lane_slots, 1024U * 256U);
    const std::string load = "*reinterpret_cast<const float4*>(x + (in_at + ";
    EXPECT_EQ(occurrences(source.source, load), 2U + 2U) << "once inside the row, once checked packet by packet";
    // The taps of output 0, oldest first: positions -3, -2, -1 (elements 5, 6, 7 of the packet before) and 0.
    EXPECT_NE(source.source.find("acc_0 = w0_0 * x0_5;"), std::string::npos);
    EXPECT_NE(source.source.find("acc_0 = fmaf(w0_3, x1_0, acc_0);"), std::string::npos);
    EXPECT_NE(source.source.find("thor::rounding::toBf16x2(r_0, r_1)"), std::string::npos);
    // Addresses step by one batch item: the only products are the first addresses and the two step constants.
    EXPECT_NE(source.source.find("in_at += IN_STEP, out_at += OUT_STEP"), std::string::npos);

    // Same padding: one position before, two after: three packets.
    spec.pre_padding = 1;
    EXPECT_EQ(DirectConv1d::emitDenseForward(spec).input_packets, 3U);

    // Stride 2 on 3000 -> 1500 (packets of 4): outputs 0 ... 3 read positions -1 ... 7.
    spec.input_width = 3000;
    spec.output_width = 1500;
    spec.kernel_width = 3;
    spec.stride = 2;
    spec.pre_padding = 1;
    source = DirectConv1d::emitDenseForward(spec);
    EXPECT_EQ(source.packet_elements, 4U);
    EXPECT_EQ(source.input_packets, 3U);
    EXPECT_EQ(source.lane_slots, 1024U * 375U);

    // Dilation 28, causal, 3 taps: positions -56 ... -49, -28 ... -21 and 0 ... 7 of a packet of 8.
    spec.input_width = spec.output_width = 1024;
    spec.stride = 1;
    spec.dilation = 28;
    spec.pre_padding = 56;
    EXPECT_EQ(DirectConv1d::emitDenseForward(spec).input_packets, 4U);
}

TEST(DirectConv1dDenseSource, AGroupReadsItsInputRowsOneAfterAnother) {
    DenseForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 512;          // 128 groups of 4 output channels
    spec.outputs_per_group = 4;
    spec.channels_per_group = 4;  // and 4 input channels
    spec.input_width = spec.output_width = 1024;
    spec.kernel_width = 3;
    spec.pre_padding = 2;
    const DirectConv1d::DenseForwardSource source = DirectConv1d::emitDenseForward(spec);
    EXPECT_EQ(source.input_channels, 512U);
    EXPECT_EQ(source.lane_slots, 512U * 128U);
    EXPECT_EQ(source.input_packets, 2U);
    // 2 packets per input row, 4 rows, each once inside the row and once checked.
    EXPECT_EQ(occurrences(source.source, "*reinterpret_cast<const float4*>(x + (in_at + "), 2U * 4U * 2U);
    // Input row 1 is one row's elements after row 0; its taps continue the same sums with the filter's second slice.
    EXPECT_NE(source.source.find("x + (in_at + (1024LL))"), std::string::npos);
    EXPECT_NE(source.source.find("acc_0 = fmaf(w1_0, x0_6, acc_0);"), std::string::npos);
    EXPECT_NE(source.source.find("const float w3_2 = __bfloat162float(filter[(co * GROUP_IN + 3LL) * TAPS + 2LL]);"), std::string::npos);

    // A depth multiplier: 2 outputs from each input channel.
    spec.channels_per_group = 1;
    spec.outputs_per_group = 2;
    EXPECT_EQ(DirectConv1d::emitDenseForward(spec).input_channels, 256U);
    // One group: an ordinary convolution, as long as cg * R fits.
    spec.channels = 16;
    spec.outputs_per_group = 16;
    spec.channels_per_group = 8;
    EXPECT_EQ(DirectConv1d::emitDenseForward(spec).input_channels, 8U);
}

TEST(DirectConv1dDenseSource, RejectsSpecsTheKernelDoesNotCover) {
    DenseForwardSpec spec;
    spec.channels = 8;
    spec.input_width = 32;
    spec.output_width = 32;
    spec.kernel_width = 3;
    spec.pre_padding = 2;
    EXPECT_NO_THROW(DirectConv1d::validate(spec));

    DenseForwardSpec bad = spec;
    bad.channels = 0;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.input_width = 0;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.output_width = 0;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.kernel_width = DirectConv1d::kMaxKernelWidth + 1;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.stride = 0;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.dilation = 0;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.pre_padding = 3;  // more than dilation * (R - 1)
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.input_dtype = DataType::FP8_E4M3;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.max_packet_elements = 3;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.outputs_per_group = 3;  // does not divide 8 output channels
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.outputs_per_group = 0;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.channels_per_group = 0;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.channels_per_group = DirectConv1d::kMaxTapsPerOutput / 3 + 1;  // more than 256 taps per output channel
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
}

TEST(DirectConv1dDense, ForwardMatchesReferenceAcrossDtypesAndGeometries) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, F16 = DataType::FP16;
    const std::vector<Case> cases = {
        // name, in, filter, out, C, W, R, stride, dilation, pre, post, epilogue, batch, active, min lane
        {"fp32 causal r4", F32, F32, F32, 16, 64, 4, 1, 1, span(4, 1), 0, 0, 5, 5, 0},
        {"bf16 causal r4 bias relu", B16, B16, B16, 16, 64, 4, 1, 1, span(4, 1), 0, 2, 5, 5, 0},
        {"fp16 causal r3 bias", F16, F16, F16, 12, 48, 3, 1, 1, span(3, 1), 0, 1, 5, 5, 0},
        {"fp32 same r3", F32, F32, F32, 8, 40, 3, 1, 1, 1, 1, 0, 4, 4, 0},
        {"bf16 same r4 (even kernel)", B16, B16, B16, 8, 40, 4, 1, 1, 1, 2, 2, 4, 4, 0},
        {"bf16 same r31", B16, B16, B16, 6, 64, 31, 1, 1, 15, 15, 2, 3, 3, 0},
        {"fp32 valid r5 (64 -> 60, packets of 4)", F32, F32, F32, 8, 64, 5, 1, 1, 0, 0, 1, 4, 4, 0},
        {"bf16 valid r4 (67 -> 64, one position per thread)", B16, B16, B16, 8, 67, 4, 1, 1, 0, 0, 2, 4, 4, 0},
        {"bf16 stride 2 same r3 (64 -> 32)", B16, B16, B16, 8, 64, 3, 2, 1, 0, 1, 2, 4, 4, 0},
        {"fp32 stride 2 r3 pre 1 (64 -> 32)", F32, F32, F32, 8, 64, 3, 2, 1, 1, 0, 1, 4, 4, 0},
        {"bf16 stride 3 r5 (96 -> 32)", B16, B16, B16, 8, 96, 5, 3, 1, 2, 0, 2, 4, 4, 0},
        {"fp16 stride 4 r4 valid (64 -> 16)", F16, F16, F16, 8, 64, 4, 4, 1, 0, 0, 0, 4, 4, 0},
        {"fp32 dilation 7 causal", F32, F32, F32, 6, 64, 3, 1, 7, span(3, 7), 0, 1, 4, 4, 0},
        {"bf16 dilation 28 causal", B16, B16, B16, 6, 128, 3, 1, 28, span(3, 28), 0, 2, 3, 3, 0},
        {"bf16 dilation 2 same, stride 2", B16, B16, B16, 6, 64, 5, 2, 2, 4, 3, 2, 3, 3, 0},
        {"fp32 r1", F32, F32, F32, 10, 32, 1, 1, 1, 0, 0, 2, 4, 4, 0},
        {"fp32 r1 stride 2", F32, F32, F32, 10, 32, 1, 2, 1, 0, 0, 0, 4, 4, 0},
        {"bf16 r16", B16, B16, B16, 4, 64, 16, 1, 1, span(16, 1), 0, 1, 3, 3, 0},
        {"fp16 r64", F16, F16, F16, 2, 128, 64, 1, 1, 31, 32, 0, 2, 2, 0},
        {"bf16 one channel", B16, B16, B16, 1, 64, 3, 1, 1, 2, 0, 2, 6, 6, 0},
        {"bf16 five channels, width 30 (packets of 2)", B16, B16, B16, 5, 30, 4, 1, 1, 3, 0, 2, 6, 6, 0},
        {"fp32 width 33 (one position per thread)", F32, F32, F32, 7, 33, 3, 1, 1, 1, 1, 1, 4, 4, 0},
        {"bf16 width shorter than the kernel", B16, B16, B16, 8, 4, 7, 1, 1, 3, 3, 2, 5, 5, 0},
        {"fp32 width 1", F32, F32, F32, 8, 1, 3, 1, 1, 1, 1, 1, 5, 5, 0},
        {"bf16 values, fp16 filter, fp32 output", B16, F16, F32, 16, 64, 4, 1, 1, 3, 0, 2, 4, 4, 0},
        {"fp32 values, bf16 output", F32, F32, B16, 16, 64, 3, 1, 1, 1, 1, 1, 4, 4, 0},
        {"partial batch", B16, B16, B16, 16, 64, 4, 1, 1, 3, 0, 2, 9, 4, 0},
        {"partial batch, one item", F32, F32, F32, 16, 64, 3, 2, 1, 1, 0, 0, 9, 1, 0},
        {"lanes of one batch item", B16, B16, B16, 16, 64, 4, 1, 1, 3, 0, 2, 7, 7, 1},
        {"lanes of three batch items", B16, B16, B16, 16, 64, 4, 1, 1, 3, 0, 2, 7, 7, 3},
        {"one lane", B16, B16, B16, 16, 64, 4, 1, 1, 3, 0, 2, 7, 7, 1000},
        {"packets capped at 2", B16, B16, B16, 16, 64, 4, 1, 1, 3, 0, 2, 4, 4, 0, 2},
        {"packets capped at 1", F32, F32, F32, 16, 64, 3, 1, 1, 1, 1, 1, 4, 4, 0, 1},
        // Groups: name ..., max packet, cg, m.
        {"bf16 groups of 2 in, 2 out", B16, B16, B16, 16, 64, 3, 1, 1, 2, 0, 2, 4, 4, 0, 8, 2, 2},
        {"fp32 groups of 4 in, 4 out, same", F32, F32, F32, 16, 64, 3, 1, 1, 1, 1, 1, 4, 4, 0, 8, 4, 4},
        {"bf16 groups of 8 in, 8 out, r7 same", B16, B16, B16, 16, 64, 7, 1, 1, 3, 3, 2, 3, 3, 0, 8, 8, 8},
        {"fp16 groups of 3 in, 5 out", F16, F16, F16, 10, 48, 4, 1, 1, 3, 0, 2, 4, 4, 0, 8, 3, 5},
        {"bf16 depth multiplier 2", B16, B16, B16, 16, 64, 4, 1, 1, 3, 0, 2, 4, 4, 0, 8, 1, 2},
        {"fp32 groups of 4 in, 1 out", F32, F32, F32, 6, 64, 3, 1, 1, 1, 1, 0, 4, 4, 0, 8, 4, 1},
        {"bf16 one group (8 -> 8), stride 2", B16, B16, B16, 8, 64, 3, 2, 1, 0, 1, 2, 4, 4, 0, 8, 8, 8},
        {"bf16 groups of 16, dilation 2", B16, B16, B16, 32, 64, 3, 1, 2, 4, 0, 2, 3, 3, 0, 8, 16, 16},
        {"fp32 groups of 2, width 33, partial batch", F32, F32, F32, 6, 33, 5, 1, 1, 2, 2, 1, 6, 4, 0, 8, 2, 2},
        {"bf16 groups of 4, lanes of one batch item", B16, B16, B16, 8, 64, 3, 1, 1, 2, 0, 2, 5, 5, 1, 8, 4, 4},
        {"bf16 groups of 32 in, 2 out, r8 (256 taps per output)", B16, B16, B16, 4, 64, 8, 1, 1, 7, 0, 2, 2, 2, 0, 8, 32, 2},
    };
    uint32_t seed = 1819;
    for (const Case& c : cases) runCase(c, seed++);
}

TEST(DirectConv1dDense, ForwardMatchesReferenceOnLargeLaunches) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16;
    const std::vector<Case> cases = {
        // More threads than the device holds at once: the blocks run in waves.
        {"bf16 C 512 W 512 r4", B16, B16, B16, 512, 512, 4, 1, 1, 3, 0, 2, 4, 4, 0},
        {"fp32 C 256 W 1000 r3 same", F32, F32, F32, 256, 1000, 3, 1, 1, 1, 1, 2, 3, 3, 0},
        {"bf16 C 128 W 3000 r3 stride 2", B16, B16, B16, 128, 3000, 3, 2, 1, 0, 1, 2, 2, 2, 0},
        {"bf16 C 64 W 1024 r31 same", B16, B16, B16, 64, 1024, 31, 1, 1, 15, 15, 2, 4, 4, 0},
        {"bf16 C 100 W 2047 r4 (one position per thread)", B16, B16, B16, 100, 2047, 4, 1, 1, 3, 0, 1, 2, 2, 0},
        // Few threads per lane and many batch items: lanes sized by the block budget.
        {"fp32 C 4 W 16, 3000 batch items", F32, F32, F32, 4, 16, 3, 1, 1, 1, 1, 2, 3000, 2900, 0},
        {"bf16 C 256 W 512, groups of 8", B16, B16, B16, 256, 512, 3, 1, 1, 1, 1, 2, 3, 3, 0, 8, 8, 8},
        {"fp32 C 128 W 512, groups of 16 in, 4 out, stride 2", F32, F32, F32, 128, 512, 5, 2, 1, 2, 1, 2, 2, 2, 0, 8, 16, 4},
    };
    uint32_t seed = 2819;
    for (const Case& c : cases) runCase(c, seed++);
}

TEST(DirectConv1dDense, LaunchCoversEveryBatchItem) {
    DenseForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 4;
    spec.input_width = spec.output_width = 64;
    spec.kernel_width = 4;
    spec.pre_padding = 3;
    DenseDirectConv1dForward conv(spec, 0);
    ASSERT_EQ(conv.packetElements(), 8U);
    ASSERT_EQ(conv.laneSlots(), 4U * 8U);
    ASSERT_GT(conv.residentBlocks(), 0U);

    EXPECT_EQ(conv.launchFor(0).grid_blocks, 0U);
    for (uint64_t active : {1ULL, 2ULL, 5ULL, 100ULL, 4097ULL, 1000003ULL}) {
        const DenseDirectConv1dForward::Launch launch = conv.launchFor(active);
        EXPECT_GE(launch.values_per_lane, 1U);
        EXPECT_GE(launch.lanes * launch.values_per_lane, active) << "active " << active;
        EXPECT_LT((launch.lanes - 1) * launch.values_per_lane, active) << "no lane is empty";
        EXPECT_GE(static_cast<uint64_t>(launch.grid_blocks) * DenseDirectConv1dForward::kThreadsPerBlock, launch.lanes * conv.laneSlots());
        EXPECT_LE(launch.grid_blocks, conv.residentBlocks()) << "active " << active;
    }
    // A set minimum replaces the rule.
    conv.setMinValuesPerLane(50);
    EXPECT_EQ(conv.launchFor(100).values_per_lane, 50U);
    EXPECT_EQ(conv.launchFor(100).lanes, 2U);
}

TEST(DirectConv1dDense, RunRejectsArgumentsThatDoNotMatchTheKernel) {
    Stream stream(0);
    DenseForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::FP32;
    spec.channels = 2;
    spec.input_width = 8;
    spec.output_width = 8;
    spec.kernel_width = 3;
    spec.pre_padding = 2;
    spec.epilogue = Epilogue::bias(DataType::FP32);
    DenseDirectConv1dForward conv(spec, 0);

    Tensor x = toGpu(DataType::FP32, {3, 2, 8}, std::vector<float>(48, 1.0F), stream);
    Tensor y = toGpu(DataType::FP32, {3, 2, 8}, std::vector<float>(48, kUntouched), stream);
    Tensor filter = toGpu(DataType::FP32, {2, 1, 3}, std::vector<float>(6, 1.0F), stream);
    Tensor bias = toGpu(DataType::FP32, {2}, std::vector<float>(2, 0.0F), stream);

    // No active batch items: nothing is launched and nothing is checked.
    EXPECT_NO_THROW(conv.run(x, filter, {bias}, y, 0, stream));
    stream.synchronize();
    for (float value : fromGpu(y, stream)) ASSERT_EQ(value, kUntouched);

    EXPECT_THROW(conv.run(x, filter, {}, y, 3, stream), std::invalid_argument);      // the bias is missing
    EXPECT_THROW(conv.run(x, filter, {bias}, y, 4, stream), std::invalid_argument);  // more batch items than x holds
    Tensor small_filter = toGpu(DataType::FP32, {2, 1, 2}, std::vector<float>(4, 1.0F), stream);
    EXPECT_THROW(conv.run(x, small_filter, {bias}, y, 3, stream), std::invalid_argument);
    Tensor bf16_y = toGpu(DataType::BF16, {3, 2, 8}, std::vector<float>(48, kUntouched), stream);
    EXPECT_THROW(conv.run(x, filter, {bias}, bf16_y, 3, stream), std::invalid_argument);
    Tensor short_y = toGpu(DataType::FP32, {3, 2, 4}, std::vector<float>(24, kUntouched), stream);
    EXPECT_THROW(conv.run(x, filter, {bias}, short_y, 3, stream), std::invalid_argument);

    EXPECT_NO_THROW(conv.run(x, filter, {bias}, y, 2, stream));
    stream.synchronize();
    // Causal r3 of all-ones is min(position + 1, 3); the third batch item is untouched.
    const std::vector<float> result = fromGpu(y, stream);
    const float expected_by_position[8] = {1, 2, 3, 3, 3, 3, 3, 3};
    for (uint64_t row = 0; row < 6; ++row) {
        for (uint64_t w = 0; w < 8; ++w) EXPECT_EQ(result[row * 8 + w], row < 4 ? expected_by_position[w] : kUntouched) << "row " << row;
    }
}

TEST(DirectConv1dDense, CappingResidentBlocksChangesTheLaunchAndNotTheResult) {
    Stream stream(0);
    DenseForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::FP32;
    spec.channels = 64;
    spec.input_width = spec.output_width = 256;
    spec.kernel_width = 4;
    spec.pre_padding = 3;
    spec.epilogue = Epilogue::biasRelu(DataType::FP32);
    DenseDirectConv1dForward conv(spec, 0);
    const uint32_t natural = conv.naturalBlocksPerSm();
    ASSERT_GE(natural, 1U);
    EXPECT_EQ(conv.blocksPerSm(), natural);
    EXPECT_EQ(conv.residentBlocks(), static_cast<uint64_t>(natural) * conv.smCount());

    std::mt19937 rng(1825);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    std::vector<float> values(6 * 64 * 256), taps(64 * 4), biases(64);
    for (float& value : values) value = uniform(rng);
    for (float& value : taps) value = uniform(rng);
    for (float& value : biases) value = 0.25F * uniform(rng);
    Tensor x = toGpu(DataType::FP32, {6, 64, 256}, values, stream);
    Tensor filter = toGpu(DataType::FP32, {64, 1, 4}, taps, stream);
    Tensor bias = toGpu(DataType::FP32, {64}, biases, stream);
    Tensor y = toGpu(DataType::FP32, {6, 64, 256}, std::vector<float>(values.size(), kUntouched), stream);
    conv.run(x, filter, {bias}, y, 6, stream);
    stream.synchronize();
    const std::vector<float> uncapped = fromGpu(y, stream);

    // Capped: each block is given shared memory it does not use, so fewer fit on an SM. (How far 48 KiB a block
    // brings the count down depends on the SM's shared memory.)
    conv.setMaxBlocksPerSm(1);
    EXPECT_GE(conv.blocksPerSm(), 1U);
    EXPECT_LE(conv.blocksPerSm(), natural);
    if (natural > 4) EXPECT_LT(conv.blocksPerSm(), natural);
    EXPECT_EQ(conv.residentBlocks(), static_cast<uint64_t>(conv.blocksPerSm()) * conv.smCount());
    Tensor y_capped = toGpu(DataType::FP32, {6, 64, 256}, std::vector<float>(values.size(), kUntouched), stream);
    conv.run(x, filter, {bias}, y_capped, 6, stream);
    stream.synchronize();
    EXPECT_EQ(fromGpu(y_capped, stream), uncapped);

    // A cap the kernel does not reach, and no cap.
    conv.setMaxBlocksPerSm(natural + 5);
    EXPECT_EQ(conv.blocksPerSm(), natural);
    conv.setMaxBlocksPerSm(1);
    conv.setMaxBlocksPerSm(0);
    EXPECT_EQ(conv.blocksPerSm(), natural);
    EXPECT_EQ(conv.residentBlocks(), static_cast<uint64_t>(natural) * conv.smCount());

    // The backward's main kernel, with shared memory of its own.
    DenseBackwardSpec backward_spec;
    backward_spec.forward = spec;
    backward_spec.neighbors = DirectConv1d::preferredNeighbors(backward_spec);
    DenseDirectConv1dBackward backward(backward_spec, 0);
    backward.setMinValuesPerLane(100);  // one lane either way, so the sums are added in the same order
    Tensor dy = toGpu(DataType::FP32, {6, 64, 256}, values, stream);
    const auto gradients = [&]() {
        Tensor dx = toGpu(DataType::FP32, {6, 64, 256}, std::vector<float>(values.size(), kUntouched), stream);
        Tensor dw = toGpu(DataType::FP32, {64, 1, 4}, std::vector<float>(taps.size(), kUntouched), stream);
        Tensor dbias = toGpu(DataType::FP32, {64}, std::vector<float>(biases.size(), kUntouched), stream);
        Tensor scratch = toGpu(DataType::FP32, {1}, std::vector<float>(1, 0.0F), stream);
        backward.run(x, dy, filter, {bias}, dx, dw, dbias, scratch, 6, stream);
        stream.synchronize();
        std::vector<float> all = fromGpu(dx, stream);
        const std::vector<float> dw_values = fromGpu(dw, stream), dbias_values = fromGpu(dbias, stream);
        all.insert(all.end(), dw_values.begin(), dw_values.end());
        all.insert(all.end(), dbias_values.begin(), dbias_values.end());
        return all;
    };
    ASSERT_FALSE(backward.needsFinish(6));
    const std::vector<float> backward_uncapped = gradients();
    backward.setMaxBlocksPerSm(1);
    ASSERT_FALSE(backward.needsFinish(6));
    EXPECT_EQ(gradients(), backward_uncapped);
}

TEST(DirectConv1dDenseBackwardSource, AStrandReadsWhatItsGradientsNeed) {
    DenseBackwardSpec spec;
    DenseForwardSpec& forward = spec.forward;
    forward.input_dtype = forward.filter_dtype = forward.output_dtype = DataType::BF16;
    forward.channels = 1024;
    forward.input_width = forward.output_width = 2048;
    forward.kernel_width = 4;
    forward.pre_padding = 3;
    forward.epilogue = Epilogue::biasRelu(DataType::BF16);

    // Causal, ReLU: dX of inputs 0 ... 7 needs dZ of outputs 0 ... 10, and their Z needs x at -3 ... 10.
    DirectConv1d::DenseBackwardSource source = DirectConv1d::emitDenseBackward(spec);
    EXPECT_EQ(source.packet_elements, 8U);
    EXPECT_EQ(source.gradient_packets, 2U);
    EXPECT_EQ(source.input_packets, 3U);
    EXPECT_EQ(source.packets_per_row, 256U);
    EXPECT_EQ(source.lane_slots, 1024U * 256U);
    EXPECT_TRUE(source.bias_gradient);
    EXPECT_EQ(occurrences(source.source, "float z"), 11U) << "Z is recomputed once per needed output";
    // dX[0] = w0 dZ[3] + w1 dZ[2] + w2 dZ[1] + w3 dZ[0], taps ascending.
    EXPECT_NE(source.source.find("float acc_0 = w0 * dz3;"), std::string::npos);
    EXPECT_NE(source.source.find("acc_0 = fmaf(w3, dz0, acc_0);"), std::string::npos);
    // A row of 256 strands is a block. The block adds its strands' five partial sums through shared memory (one
    // round, two barriers), and stores dW and dBias itself when the launch is one lane; otherwise one value per
    // channel tap goes to the scratch, and the finish adds the lanes'.
    EXPECT_EQ(source.threads_per_block, 256U);
    EXPECT_EQ(source.segments_per_row, 1U);
    EXPECT_TRUE(source.one_lane_finishes);
    EXPECT_EQ(source.scratch_values_per_lane, 1024U * 5U);
    EXPECT_NE(source.source.find("__shared__ float values[THREADS * 5LL];"), std::string::npos);
    EXPECT_NE(source.source.find("values[4LL * THREADS + t] = db;"), std::string::npos);
    EXPECT_EQ(occurrences(source.source, "__syncthreads();"), 2U);
    EXPECT_NE(source.source.find("const bool finishes = active_rows <= rows_per_lane;"), std::string::npos);
    EXPECT_NE(source.source.find("dbias[c] = sum;"), std::string::npos);
    EXPECT_NE(source.source.find("scratch[sums_at + k * SEGMENTS] = sum;"), std::string::npos);
    EXPECT_NE(source.source.find("for (int slot = in_group; slot < 5; slot += members) {"), std::string::npos)
        << "a group's five sums are added by five of its threads";
    EXPECT_NE(source.finish_source.find("sum += *partial;"), std::string::npos);
    EXPECT_NE(source.finish_source.find("run_sums[threadIdx.x] = sum;"), std::string::npos);
    EXPECT_NE(source.finish_source.find("dbias[c] = total;"), std::string::npos);

    // No activation: dZ is dY, nothing is recomputed, and x is read only for the strand's own outputs' dW.
    forward.epilogue = Epilogue::bias(DataType::BF16);
    source = DirectConv1d::emitDenseBackward(spec);
    EXPECT_EQ(occurrences(source.source, "float z"), 0U);
    EXPECT_EQ(source.gradient_packets, 2U);
    EXPECT_EQ(source.input_packets, 2U);

    // Without the filter gradient and without an activation, x is not read at all.
    spec.filter_gradient = false;
    source = DirectConv1d::emitDenseBackward(spec);
    EXPECT_EQ(source.input_packets, 0U);
    EXPECT_EQ(source.scratch_values_per_lane, 0U);
    EXPECT_FALSE(source.one_lane_finishes);
    EXPECT_TRUE(source.finish_source.empty());
    EXPECT_FALSE(source.bias_gradient);
    EXPECT_EQ(source.source.find("__syncthreads"), std::string::npos);
    EXPECT_EQ(source.source.find("__shared__"), std::string::npos);

    // Without the input gradient a strand needs only its own outputs.
    spec.filter_gradient = true;
    spec.input_gradient = false;
    forward.epilogue = Epilogue::biasRelu(DataType::BF16);
    source = DirectConv1d::emitDenseBackward(spec);
    EXPECT_EQ(source.gradient_packets, 1U);
    EXPECT_EQ(source.input_packets, 2U);
    EXPECT_EQ(source.source.find("dx + ("), std::string::npos);

    // Stride 2 on 3000 -> 1500 (packets of 4): a strand owns one output packet and two input packets.
    spec.input_gradient = true;
    forward.input_width = 3000;
    forward.output_width = 1500;
    forward.kernel_width = 3;
    forward.stride = 2;
    forward.pre_padding = 0;
    source = DirectConv1d::emitDenseBackward(spec);
    EXPECT_EQ(source.packet_elements, 4U);
    EXPECT_EQ(source.packets_per_row, 375U);
    EXPECT_EQ(source.threads_per_block, 375U) << "a row a block";
    EXPECT_EQ(source.lane_slots, 1024U * 375U);
    EXPECT_NE(source.source.find("const bool dx_ok1 = q_in + 1LL < PACKETS_IN;"), std::string::npos);

    // Valid padding, 2048 -> 2044 (packets of 4): 512 input packets against 511 output packets.
    forward.input_width = 2048;
    forward.output_width = 2044;
    forward.kernel_width = 5;
    forward.stride = 1;
    EXPECT_EQ(DirectConv1d::emitDenseBackward(spec).packets_per_row, 512U);

    // An odd width, one position a strand: a row of 2047 strands is 8 blocks, so no block has all of a channel's
    // terms and every launch takes the finish, which reads a lane's 8 sums of a tap four values a load.
    forward.input_width = forward.output_width = 2047;
    forward.kernel_width = 4;
    forward.pre_padding = 3;
    source = DirectConv1d::emitDenseBackward(spec);
    EXPECT_EQ(source.packet_elements, 1U);
    EXPECT_EQ(source.segments_per_row, 8U);
    EXPECT_EQ(source.threads_per_block, 256U);
    EXPECT_EQ(source.lane_slots, 1024U * 8U * 256U);
    EXPECT_FALSE(source.one_lane_finishes);
    EXPECT_EQ(source.scratch_values_per_lane, 1024U * 5U * 8U);
    EXPECT_EQ(source.source.find("finishes"), std::string::npos);
    EXPECT_NE(source.finish_source.find("sum += v.w;"), std::string::npos);
}

TEST(DirectConv1dDenseBackwardSource, SharedNeighboursComeFromTheBlock) {
    DenseBackwardSpec spec;
    DenseForwardSpec& forward = spec.forward;
    forward.input_dtype = forward.filter_dtype = forward.output_dtype = DataType::BF16;
    forward.channels = 1024;
    forward.input_width = forward.output_width = 2048;
    forward.kernel_width = 4;
    forward.pre_padding = 3;
    forward.epilogue = Epilogue::biasRelu(DataType::BF16);

    // Causal, 4 taps: a thread computes Z of its own 8 outputs (the forward's two x packets, one dY packet) and reads
    // dZ of outputs 8 ... 10 from the next thread. A row of 256 strands is one block.
    ASSERT_TRUE(DirectConv1d::sharedNeighborsApply(spec));
    EXPECT_EQ(DirectConv1d::preferredNeighbors(spec), Neighbors::SHARED) << "the form to use wherever it exists";
    spec.neighbors = Neighbors::SHARED;
    DirectConv1d::DenseBackwardSource source = DirectConv1d::emitDenseBackward(spec);
    EXPECT_EQ(source.kernel_name, "thor_direct_conv1d_dense_backward_shared");
    EXPECT_EQ(source.input_packets, 2U);
    EXPECT_EQ(source.gradient_packets, 1U);
    EXPECT_EQ(source.threads_per_block, 256U);
    EXPECT_EQ(source.lane_slots, 1024U * 256U);
    EXPECT_EQ(source.scratch_values_per_lane, 1024U * 5U);
    EXPECT_TRUE(source.one_lane_finishes);
    EXPECT_EQ(occurrences(source.source, "float z"), 8U);
    EXPECT_EQ(occurrences(source.source, "__syncthreads();"), 4U) << "two a batch item, two for the sums";
    EXPECT_NE(source.source.find("__shared__ float values[THREADS * 8LL];"), std::string::npos);
    EXPECT_NE(source.source.find("values[7LL * THREADS + t] = dz7;"), std::string::npos);
    EXPECT_NE(source.source.find("const float dz10 = s_ok0 ? values[2LL * THREADS + (t + (1LL))] : 0.0f;"), std::string::npos);

    // FP32: 512 strands a row, still one block.
    forward.input_dtype = forward.filter_dtype = forward.output_dtype = DataType::FP32;
    forward.epilogue = Epilogue::biasRelu(DataType::FP32);
    source = DirectConv1d::emitDenseBackward(spec);
    EXPECT_EQ(source.threads_per_block, 512U);
    EXPECT_EQ(source.lane_slots, 1024U * 512U);

    // 31 taps on rows of 128 strands: two rows a block, and the form the rule picks.
    forward.input_dtype = forward.filter_dtype = forward.output_dtype = DataType::BF16;
    forward.epilogue = Epilogue::biasRelu(DataType::BF16);
    forward.channels = 513;
    forward.input_width = forward.output_width = 1024;
    forward.kernel_width = 31;
    forward.pre_padding = 15;
    EXPECT_EQ(DirectConv1d::preferredNeighbors(spec), Neighbors::SHARED);
    source = DirectConv1d::emitDenseBackward(spec);
    EXPECT_EQ(source.threads_per_block, 256U);
    EXPECT_EQ(source.lane_slots, 257U * 256U) << "513 rows, two a block";
    EXPECT_EQ(source.input_packets, 5U);
    EXPECT_EQ(source.gradient_packets, 1U);
    EXPECT_EQ(occurrences(source.source, "float z"), 8U);
    EXPECT_EQ(occurrences(source.source, "__syncthreads();"), 13U) << "32 sums, 8 a round: four rounds";

    // An odd width, one position a strand: 2047 strands a row are cut into 9 segments of 228 owners, each block with
    // 3 halo threads on the right (causal: dX reads the three outputs after its own).
    forward.channels = 1024;
    forward.input_width = forward.output_width = 2047;
    forward.kernel_width = 4;
    forward.pre_padding = 3;
    source = DirectConv1d::emitDenseBackward(spec);
    EXPECT_EQ(source.packet_elements, 1U);
    EXPECT_EQ(source.threads_per_block, 231U);
    EXPECT_EQ(source.lane_slots, 1024U * 9U * 231U);
    EXPECT_EQ(source.segments_per_row, 9U);
    EXPECT_FALSE(source.one_lane_finishes);
    EXPECT_EQ(source.scratch_values_per_lane, 1024U * 5U * 9U);
    EXPECT_NE(source.source.find("constexpr long long OWN = 228LL;"), std::string::npos);
    EXPECT_NE(source.source.find("constexpr long long HALO_LEFT = 0LL;"), std::string::npos);

    // Nothing to share: no dX, or one tap.
    spec.input_gradient = false;
    EXPECT_FALSE(DirectConv1d::sharedNeighborsApply(spec));
    EXPECT_THROW((void)DirectConv1d::emitDenseBackward(spec), std::invalid_argument);
    spec.input_gradient = true;
    forward.kernel_width = 1;
    forward.pre_padding = 0;
    EXPECT_FALSE(DirectConv1d::sharedNeighborsApply(spec));
    EXPECT_EQ(DirectConv1d::preferredNeighbors(spec), Neighbors::RECOMPUTE);

    // A halo of more than 128 strands on rows of several blocks: no shared form either (31 taps, dilation 40).
    forward.input_width = forward.output_width = 8192;
    forward.kernel_width = 31;
    forward.dilation = 40;
    forward.pre_padding = 1200;
    EXPECT_FALSE(DirectConv1d::sharedNeighborsApply(spec));
    EXPECT_EQ(DirectConv1d::preferredNeighbors(spec), Neighbors::RECOMPUTE);
    forward.input_width = forward.output_width = 4096;  // 512 strands: a row is a block, and nothing is a halo
    EXPECT_TRUE(DirectConv1d::sharedNeighborsApply(spec));
}

TEST(DirectConv1dDenseBackwardSource, RejectsSpecsTheKernelDoesNotCover) {
    DenseBackwardSpec spec;
    spec.forward.channels = 8;
    spec.forward.input_width = spec.forward.output_width = 32;
    spec.forward.kernel_width = 3;
    spec.forward.pre_padding = 2;
    EXPECT_NO_THROW(DirectConv1d::validate(spec));

    DenseBackwardSpec bad = spec;
    bad.input_gradient = false;
    bad.filter_gradient = false;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    // Grouped: dX takes the group's dZ from shared memory, so there is no RECOMPUTE form with the input gradient.
    bad = spec;
    bad.forward.channels_per_group = 2;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad.neighbors = Neighbors::SHARED;
    EXPECT_NO_THROW(DirectConv1d::validate(bad));
    bad = spec;
    bad.forward.outputs_per_group = 2;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad.input_gradient = false;  // the filter gradient alone needs no neighbours
    EXPECT_NO_THROW(DirectConv1d::validate(bad));
    bad = spec;
    bad.filter_gradient_dtype = DataType::FP8_E4M3;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.forward.epilogue.bias_operand = 0;  // no such operand
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.forward.kernel_width = 0;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.neighbors = Neighbors::SHARED;  // fine with dX ...
    EXPECT_NO_THROW(DirectConv1d::validate(bad));
    bad.input_gradient = false;  // ... and nothing to share without it
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
}

TEST(DirectConv1dDenseBackward, GradientsMatchReferenceAcrossDtypesAndGeometries) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, F16 = DataType::FP16;
    const std::vector<Case> cases = {
        // name, in, filter, out, C, W, R, stride, dilation, pre, post, epilogue, batch, active, min lane
        {"fp32 causal r4 relu", F32, F32, F32, 16, 64, 4, 1, 1, span(4, 1), 0, 2, 5, 5, 0},
        {"bf16 causal r4 relu", B16, B16, B16, 16, 64, 4, 1, 1, span(4, 1), 0, 2, 5, 5, 0},
        {"fp16 causal r3 bias", F16, F16, F16, 12, 48, 3, 1, 1, span(3, 1), 0, 1, 5, 5, 0},
        {"fp32 same r3 no epilogue", F32, F32, F32, 8, 40, 3, 1, 1, 1, 1, 0, 4, 4, 0},
        {"bf16 same r4 relu", B16, B16, B16, 8, 40, 4, 1, 1, 1, 2, 2, 4, 4, 0},
        {"fp32 same r31 relu", F32, F32, F32, 4, 64, 31, 1, 1, 15, 15, 2, 3, 3, 0},
        {"fp32 valid r5 (64 -> 60) relu", F32, F32, F32, 8, 64, 5, 1, 1, 0, 0, 2, 4, 4, 0},
        {"bf16 valid r4 (67 -> 64, one position per thread)", B16, B16, B16, 8, 67, 4, 1, 1, 0, 0, 2, 4, 4, 0},
        {"fp32 stride 2 same r3 (64 -> 32) relu", F32, F32, F32, 8, 64, 3, 2, 1, 0, 1, 2, 4, 4, 0},
        {"bf16 stride 2 r3 pre 1 bias", B16, B16, B16, 8, 64, 3, 2, 1, 1, 0, 1, 4, 4, 0},
        {"fp32 stride 3 r5 (96 -> 32) relu", F32, F32, F32, 8, 96, 5, 3, 1, 2, 0, 2, 4, 4, 0},
        {"fp32 stride 4 r2 valid: inputs no output reads", F32, F32, F32, 8, 64, 2, 4, 1, 0, 0, 2, 4, 4, 0},
        {"fp32 dilation 7 causal relu", F32, F32, F32, 6, 64, 3, 1, 7, span(3, 7), 0, 2, 4, 4, 0},
        {"bf16 dilation 2 same, stride 2, relu", B16, B16, B16, 6, 64, 5, 2, 2, 4, 3, 2, 3, 3, 0},
        {"fp32 r1 relu", F32, F32, F32, 10, 32, 1, 1, 1, 0, 0, 2, 4, 4, 0},
        {"fp32 five channels, width 30 (packets of 2)", F32, F32, F32, 5, 30, 4, 1, 1, 3, 0, 2, 6, 6, 0},
        {"fp32 width shorter than the kernel", F32, F32, F32, 8, 4, 7, 1, 1, 3, 3, 2, 5, 5, 0},
        {"bf16 values, fp16 filter, fp32 output", B16, F16, F32, 16, 64, 4, 1, 1, 3, 0, 2, 4, 4, 0},
        {"partial batch", F32, F32, F32, 16, 64, 4, 1, 1, 3, 0, 2, 9, 4, 0},
        {"lanes of one batch item", F32, F32, F32, 16, 64, 4, 1, 1, 3, 0, 2, 7, 7, 1},
        {"lanes of three batch items", B16, B16, B16, 16, 64, 4, 1, 1, 3, 0, 2, 7, 7, 3},
        {"packets capped at 2", F32, F32, F32, 16, 64, 4, 1, 1, 3, 0, 2, 4, 4, 0, 2},
        // One lane: the main kernel stores dW and dBias itself.
        {"fp32 one lane", F32, F32, F32, 16, 64, 4, 1, 1, 3, 0, 2, 7, 7, 100},
        {"bf16 one lane, partial batch, same r7", B16, B16, B16, 12, 96, 7, 1, 1, 3, 3, 2, 6, 5, 100},
        // Rows of more than 512 strands: blocks are segments of a row, with halo threads in the shared form.
        {"fp32 W 2052 r5 same (513 strands a row)", F32, F32, F32, 3, 2052, 5, 1, 1, 2, 2, 2, 2, 2, 0},
        {"bf16 W 601 r4 causal (601 strands a row)", B16, B16, B16, 2, 601, 4, 1, 1, 3, 0, 2, 3, 3, 0},
        {"fp32 W 4400 stride 2 r3 (550 strands a row)", F32, F32, F32, 2, 4400, 3, 2, 1, 0, 1, 2, 2, 2, 0},
        {"bf16 W 1025 r9 dilation 3 same (1025 strands a row)", B16, B16, B16, 2, 1025, 9, 1, 3, 12, 12, 2, 2, 2, 0},
    };
    uint32_t seed = 1821;
    for (const Case& c : cases) {
        runBackwardCase(c, seed, true, true);
        runBackwardCase(c, seed, false, true);
        runBackwardCase(c, seed, true, false);
        if (hasSharedForm(c)) {
            runBackwardCase(c, seed, true, true, DataType::FP32, Neighbors::SHARED);
            if (seed % 3 == 0) runBackwardCase(c, seed, true, false, DataType::FP32, Neighbors::SHARED);
        }
        ++seed;
    }
    // Gradients stored in 16 bits: by the finish, and by the main kernel of a one-lane launch.
    runBackwardCase(cases[0], 99, true, true, DataType::BF16);
    runBackwardCase(cases[2], 98, true, true, DataType::FP16);
    Case one_lane = cases[0];
    one_lane.min_values_per_lane = 100;
    runBackwardCase(one_lane, 97, true, true, DataType::BF16, Neighbors::SHARED);
    runBackwardCase(one_lane, 96, false, true, DataType::FP16);
}

TEST(DirectConv1dDenseBackwardSource, AGroupsPartsSitSideBySideInItsBlock) {
    DenseBackwardSpec spec;
    spec.forward.input_dtype = spec.forward.filter_dtype = spec.forward.output_dtype = DataType::BF16;
    spec.forward.channels = 64;  // 16 groups of 4 in, 4 out
    spec.forward.channels_per_group = spec.forward.outputs_per_group = 4;
    spec.forward.input_width = spec.forward.output_width = 64;
    spec.forward.kernel_width = 3;
    spec.forward.pre_padding = 2;
    spec.forward.epilogue = DirectConv1d::Epilogue::biasRelu(DataType::BF16);
    EXPECT_TRUE(DirectConv1d::denseBackwardExists(spec));
    EXPECT_EQ(DirectConv1d::preferredNeighbors(spec), Neighbors::SHARED);
    spec.neighbors = Neighbors::SHARED;
    DirectConv1d::DenseBackwardSource source = DirectConv1d::emitDenseBackward(spec);
    // 8 strands a row; a group is 4 parts of 8, and 8 groups fill a block of 256.
    EXPECT_EQ(source.packet_elements, 8U);
    EXPECT_EQ(source.packets_per_row, 8U);
    EXPECT_EQ(source.threads_per_block, 256U);
    EXPECT_EQ(source.lane_slots, 512U);  // 16 groups: 2 blocks
    EXPECT_EQ(source.input_channels, 64U);
    EXPECT_EQ(source.filter_taps, 12U);
    EXPECT_EQ(source.scratch_values_per_lane, 64U * 13U);
    EXPECT_TRUE(source.one_lane_finishes);
    EXPECT_NE(source.source.find("constexpr long long PARTS = 4LL;"), std::string::npos);
    // An output channel's 12 taps (for Z and dW), and the group's 4 output channels' taps at the strand's input channel.
    EXPECT_EQ(occurrences(source.source, "  const float w"), 12U);
    EXPECT_EQ(occurrences(source.source, "  const float u"), 12U);
    EXPECT_EQ(occurrences(source.source, "  float dw"), 12U);
    // dZ of the 4 output channels comes from shared memory, the strand's own included.
    EXPECT_NE(source.source.find("(t + (3LL - part) * SPAN + (0LL))"), std::string::npos);
    EXPECT_EQ(occurrences(source.source, "__syncthreads();"), 2U + 5U);  // per batch item 2; 13 sums in 2 rounds of 2, 1 between

    // A reduction (4 in, 1 out): the group still has 4 parts, three of which only write dX.
    spec.forward.channels = 16;
    spec.forward.outputs_per_group = 1;
    source = DirectConv1d::emitDenseBackward(spec);
    EXPECT_EQ(source.input_channels, 64U);
    EXPECT_NE(source.source.find("constexpr long long PARTS = 4LL;"), std::string::npos);
    EXPECT_NE(source.source.find("if (!owner || part >= GROUP_OUT) return;"), std::string::npos);

    // Without dX: the depthwise layout over the output channels, no shared dZ.
    spec.input_gradient = false;
    spec.neighbors = Neighbors::RECOMPUTE;
    source = DirectConv1d::emitDenseBackward(spec);
    EXPECT_EQ(source.kernel_name, "thor_direct_conv1d_dense_backward");
    EXPECT_EQ(source.source.find("PARTS"), std::string::npos);

    // Long rows: 2048 / 8 = 256 strands a row against spans of 64, so segments with halos.
    spec.input_gradient = true;
    spec.neighbors = Neighbors::SHARED;
    spec.forward.channels = 64;
    spec.forward.outputs_per_group = 4;
    spec.forward.input_width = spec.forward.output_width = 2048;
    source = DirectConv1d::emitDenseBackward(spec);
    EXPECT_EQ(source.segments_per_row, 5U);  // spans of 52 owners and a halo of 1
    EXPECT_EQ(source.threads_per_block, 4U * 53U);
    EXPECT_FALSE(source.one_lane_finishes);

    // A halo wider than half a span: no form, and so no backward with dX.
    spec.forward.dilation = 200;
    spec.forward.pre_padding = 400;
    EXPECT_FALSE(DirectConv1d::sharedNeighborsApply(spec));
    EXPECT_FALSE(DirectConv1d::denseBackwardExists(spec));
    EXPECT_THROW((void)DirectConv1d::emitDenseBackward(spec), std::invalid_argument);
    spec.input_gradient = false;
    EXPECT_TRUE(DirectConv1d::denseBackwardExists(spec));
}

TEST(DirectConv1dDenseSource, TheDirectKernelsArePreferredForDepthwiseAndSmallGroups) {
    const auto preferred = [](uint64_t cg, uint64_t m, uint32_t r, uint64_t width = 2048, uint32_t dilation = 1) {
        DenseForwardSpec spec;
        spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
        spec.channels = 16 * m;
        spec.channels_per_group = cg;
        spec.outputs_per_group = m;
        spec.input_width = spec.output_width = width;
        spec.kernel_width = r;
        spec.dilation = dilation;
        spec.pre_padding = dilation * (r - 1);
        return DirectConv1d::directKernelsPreferred(spec);
    };
    EXPECT_TRUE(preferred(1, 1, 4));
    EXPECT_TRUE(preferred(1, 1, 64));           // depthwise: any kernel the generator takes
    EXPECT_TRUE(preferred(1, 1, 3, 2048, 300));
    EXPECT_TRUE(preferred(2, 2, 3));
    EXPECT_TRUE(preferred(4, 4, 3));
    EXPECT_TRUE(preferred(4, 4, 7));            // 28 taps: the larger channel count times the kernel width
    EXPECT_TRUE(preferred(2, 2, 14));
    EXPECT_TRUE(preferred(4, 1, 7));
    EXPECT_TRUE(preferred(1, 4, 7));            // a strand holds its group's 4 output channels' taps for dX
    EXPECT_TRUE(preferred(3, 2, 9));
    EXPECT_TRUE(preferred(8, 8, 3));            // 8 channels a group: 24 taps
    EXPECT_TRUE(preferred(1, 8, 3));
    EXPECT_TRUE(preferred(8, 1, 3));
    EXPECT_TRUE(preferred(5, 1, 2));
    EXPECT_FALSE(preferred(4, 4, 8));           // 32 taps
    EXPECT_FALSE(preferred(2, 2, 15));
    EXPECT_FALSE(preferred(1, 4, 8));
    EXPECT_FALSE(preferred(8, 8, 4));
    EXPECT_FALSE(preferred(9, 9, 1));           // 9 channels a group
    EXPECT_FALSE(preferred(1, 16, 1));
    EXPECT_FALSE(preferred(16, 16, 1));
    // A halo that does not fit a block: no backward with dX, so not the direct kernels.
    EXPECT_TRUE(preferred(4, 4, 3, 2048, 60));
    EXPECT_FALSE(preferred(4, 4, 3, 2048, 200));
    EXPECT_TRUE(preferred(4, 4, 3, 64, 200));   // rows that are whole in a block need no halo
    EXPECT_THROW((void)preferred(2, 2, 0), std::invalid_argument);
}

TEST(DirectConv1dDenseBackward, GroupedGradientsMatchReference) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, F16 = DataType::FP16;
    // name, in, filter, out, C_out, W, R, stride, dilation, pre, post, epilogue, batch, active, min lane, max packet, cg, m
    const std::vector<Case> cases = {
        {"fp32 2 in 2 out r3 causal relu", F32, F32, F32, 16, 64, 3, 1, 1, span(3, 1), 0, 2, 5, 5, 0, 8, 2, 2},
        {"bf16 4 in 4 out r3 causal relu", B16, B16, B16, 16, 64, 3, 1, 1, span(3, 1), 0, 2, 5, 5, 0, 8, 4, 4},
        {"bf16 4 in 4 out r7 same relu", B16, B16, B16, 8, 64, 7, 1, 1, 3, 3, 2, 4, 4, 0, 8, 4, 4},
        {"fp16 4 in 4 out r3 same bias", F16, F16, F16, 8, 48, 3, 1, 1, 1, 1, 1, 4, 4, 0, 8, 4, 4},
        {"fp32 2 in 3 out r4 no epilogue", F32, F32, F32, 9, 40, 4, 1, 1, 1, 2, 0, 4, 4, 0, 8, 2, 3},
        {"fp32 depth multiplier (1 in, 2 out) r4 relu", F32, F32, F32, 16, 64, 4, 1, 1, 3, 0, 2, 4, 4, 0, 8, 1, 2},
        {"bf16 reduction (4 in, 1 out) r3 relu", B16, B16, B16, 4, 64, 3, 1, 1, 2, 0, 2, 4, 4, 0, 8, 4, 1},
        {"fp32 one group of 4 (an ordinary convolution) r3 relu", F32, F32, F32, 4, 64, 3, 1, 1, 2, 0, 2, 4, 4, 0, 8, 4, 4},
        {"fp32 2 in 2 out stride 2 r3 (64 -> 32) relu", F32, F32, F32, 8, 64, 3, 2, 1, 0, 1, 2, 4, 4, 0, 8, 2, 2},
        {"bf16 4 in 4 out stride 3 r5 (96 -> 32) relu", B16, B16, B16, 8, 96, 5, 3, 1, 2, 0, 2, 3, 3, 0, 8, 4, 4},
        {"fp32 2 in 2 out dilation 7 causal relu", F32, F32, F32, 6, 64, 3, 1, 7, span(3, 7), 0, 2, 4, 4, 0, 8, 2, 2},
        {"fp32 4 in 2 out r1 relu", F32, F32, F32, 6, 32, 1, 1, 1, 0, 0, 2, 4, 4, 0, 8, 4, 2},
        {"fp32 3 in 3 out width 30 (packets of 2)", F32, F32, F32, 9, 30, 4, 1, 1, 3, 0, 2, 6, 6, 0, 8, 3, 3},
        {"bf16 values, fp16 filter, fp32 output, 2 in 2 out", B16, F16, F32, 8, 64, 4, 1, 1, 3, 0, 2, 4, 4, 0, 8, 2, 2},
        {"partial batch, 4 in 4 out", F32, F32, F32, 16, 64, 3, 1, 1, 2, 0, 2, 9, 4, 0, 8, 4, 4},
        {"lanes of one batch item, 2 in 2 out", F32, F32, F32, 16, 64, 3, 1, 1, 2, 0, 2, 7, 7, 1, 8, 2, 2},
        {"one lane, 4 in 4 out", B16, B16, B16, 16, 64, 3, 1, 1, 2, 0, 2, 7, 7, 100, 8, 4, 4},
        // Rows longer than a span: segments, with halo threads.
        {"fp32 W 1040 r3 causal, 2 in 2 out (130 strands a row, spans of 128)", F32, F32, F32, 4, 1040, 3, 1, 1, 2, 0, 2, 2, 2, 0, 8, 2, 2},
        {"bf16 W 601 r4 same, 4 in 4 out (601 strands a row)", B16, B16, B16, 4, 601, 4, 1, 1, 1, 2, 2, 2, 2, 0, 8, 4, 4},
        {"fp32 W 2048 r3 causal, 4 in 4 out", F32, F32, F32, 8, 2048, 3, 1, 1, 2, 0, 2, 2, 2, 0, 8, 4, 4},
        // The ends of the layer's rule: 8 channels a group, and 28 taps.
        {"bf16 8 in 8 out r3 same relu", B16, B16, B16, 16, 64, 3, 1, 1, 1, 1, 2, 4, 4, 0, 8, 8, 8},
        {"fp32 depth multiplier (1 in, 4 out) r5 relu", F32, F32, F32, 16, 64, 5, 1, 1, 4, 0, 2, 4, 4, 0, 8, 1, 4},
        {"fp32 W 2048 r7 same, 4 in 4 out", F32, F32, F32, 8, 2048, 7, 1, 1, 3, 3, 2, 2, 2, 0, 8, 4, 4},
    };
    uint32_t seed = 1841;
    for (const Case& c : cases) {
        ASSERT_TRUE(hasSharedForm(c)) << c.name;
        runBackwardCase(c, seed, true, true, DataType::FP32, Neighbors::SHARED);
        runBackwardCase(c, seed, true, false, DataType::FP32, Neighbors::SHARED);
        runBackwardCase(c, seed, false, true);
        ++seed;
    }
    runBackwardCase(cases[1], 95, true, true, DataType::BF16, Neighbors::SHARED);
    runBackwardCase(cases[16], 94, true, true, DataType::FP16, Neighbors::SHARED);  // one lane stores dW itself

    // Bitwise the same from run to run.
    const BackwardResult first = runBackwardCase(cases[19], 93, true, true, DataType::FP32, Neighbors::SHARED);
    const BackwardResult second = runBackwardCase(cases[19], 93, true, true, DataType::FP32, Neighbors::SHARED);
    EXPECT_EQ(first.dx, second.dx);
    EXPECT_EQ(first.dw, second.dw);
    EXPECT_EQ(first.dbias, second.dbias);
}

TEST(DirectConv1dDenseBackward, GradientsMatchReferenceOnLargeLaunchesAndRepeatBitwise) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16;
    const std::vector<Case> cases = {
        {"bf16 C 512 W 512 r4 relu", B16, B16, B16, 512, 512, 4, 1, 1, 3, 0, 2, 4, 4, 0},
        {"fp32 C 128 W 3000 r3 stride 2 relu", F32, F32, F32, 128, 3000, 3, 2, 1, 0, 1, 2, 2, 2, 0},
        {"fp32 C 64 W 1024 r31 same relu", F32, F32, F32, 64, 1024, 31, 1, 1, 15, 15, 2, 3, 3, 0},
        {"fp32 C 4 W 16, 3000 batch items", F32, F32, F32, 4, 16, 3, 1, 1, 1, 1, 2, 3000, 2900, 0},
    };
    uint32_t seed = 2821;
    for (const Case& c : cases) {
        ASSERT_TRUE(hasSharedForm(c));
        for (Neighbors neighbors : {Neighbors::RECOMPUTE, Neighbors::SHARED}) {
            const BackwardResult first = runBackwardCase(c, seed, true, true, DataType::FP32, neighbors);
            const BackwardResult second = runBackwardCase(c, seed, true, true, DataType::FP32, neighbors);
            EXPECT_EQ(first.dw, second.dw) << c.name << ": dW is not bitwise reproducible";
            EXPECT_EQ(first.dbias, second.dbias) << c.name << ": dBias is not bitwise reproducible";
            EXPECT_EQ(first.dx, second.dx) << c.name;
        }
        ++seed;
    }
}

// A depthwise row of up to 512 packets is one block of as many threads, unless max_block_threads is 256: then the row
// is split into blocks of 256. Below 256 the spec is refused.
TEST(DirectConv1dDenseBackwardSource, MaxBlockThreadsSplitsLongRows) {
    const DataType F32 = DataType::FP32;
    const Case c{"fp32 C 8 W 2048 r3 causal", F32, F32, F32, 8, 2048, 3, 1, 1, 2, 0, 2, 2, 2, 0};
    DenseBackwardSpec spec;
    spec.forward = forwardSpecOf(c);
    const DirectConv1d::DenseBackwardSource whole = DirectConv1d::emitDenseBackward(spec);
    EXPECT_GT(whole.threads_per_block, 256U);
    EXPECT_EQ(whole.segments_per_row, 1U);
    spec.max_block_threads = 256;
    const DirectConv1d::DenseBackwardSource split = DirectConv1d::emitDenseBackward(spec);
    EXPECT_LE(split.threads_per_block, 256U);
    EXPECT_GT(split.segments_per_row, 1U);
    spec.max_block_threads = 128;
    EXPECT_THROW((void)DirectConv1d::emitDenseBackward(spec), std::invalid_argument);
}

// 63 FP32 taps on rows 2048 wide: a whole row is 512 strands, one block of 512 threads, which leaves a thread 128
// registers, too few for these taps (the production benchmark found the layer could not be stamped). The backward then
// runs in blocks of 256, with gradients that still match the reference.
TEST(DirectConv1dDenseBackward, ManyFp32TapsOnLongRowsMatchReference) {
    const DataType F32 = DataType::FP32;
    const Case c{"fp32 C 8 W 2048 r63 same relu", F32, F32, F32, 8, 2048, 63, 1, 1, 31, 31, 2, 2, 2, 0};
    for (Neighbors neighbors : {Neighbors::RECOMPUTE, Neighbors::SHARED}) {
        DenseBackwardSpec spec;
        spec.forward = forwardSpecOf(c);
        spec.neighbors = neighbors;
        DenseDirectConv1dBackward conv(spec, 0);
        EXPECT_LE(static_cast<uint64_t>(conv.threadsPerBlock()) * conv.registersPerThread(), 65536U);
        EXPECT_GE(conv.naturalBlocksPerSm(), 1U);
        (void)runBackwardCase(c, 2861, true, true, DataType::FP32, neighbors);
    }
}

TEST(DirectConv1dDenseBackward, ALaunchOfOneLaneNeedsNoFinish) {
    DenseBackwardSpec spec;
    spec.forward.channels = 16;
    spec.forward.input_width = spec.forward.output_width = 64;
    spec.forward.kernel_width = 4;
    spec.forward.pre_padding = 3;
    spec.forward.epilogue = Epilogue::biasRelu(DataType::FP32);
    spec.neighbors = DirectConv1d::preferredNeighbors(spec);
    DenseDirectConv1dBackward conv(spec, 0);
    conv.setMinValuesPerLane(100);
    ASSERT_EQ(conv.launchFor(7).lanes, 1U);
    EXPECT_FALSE(conv.needsFinish(7));
    EXPECT_EQ(conv.scratchElements(7), 0U);
    conv.setMinValuesPerLane(1);
    ASSERT_GT(conv.launchFor(7).lanes, 1U);
    EXPECT_TRUE(conv.needsFinish(7));
    EXPECT_EQ(conv.scratchElements(7), conv.launchFor(7).lanes * 16U * 5U);

    // Without the filter gradient there is nothing to finish.
    spec.filter_gradient = false;
    DenseDirectConv1dBackward input_only(spec, 0);
    EXPECT_FALSE(input_only.needsFinish(7));
    EXPECT_EQ(input_only.scratchElements(7), 0U);

    // Rows of several blocks: a channel's terms are never in one block.
    spec.filter_gradient = true;
    spec.forward.channels = 2;
    spec.forward.input_width = spec.forward.output_width = 2052;
    spec.neighbors = DirectConv1d::preferredNeighbors(spec);
    DenseDirectConv1dBackward segmented(spec, 0);
    segmented.setMinValuesPerLane(100);
    ASSERT_EQ(segmented.launchFor(3).lanes, 1U);
    EXPECT_TRUE(segmented.needsFinish(3));
    EXPECT_EQ(segmented.scratchElements(3), 2U * 5U * 3U) << "three segments a row";
}

TEST(DirectConv1dDenseBackward, RunRejectsArgumentsThatDoNotMatchTheKernel) {
    Stream stream(0);
    DenseBackwardSpec spec;
    spec.forward.channels = 2;
    spec.forward.input_width = spec.forward.output_width = 8;
    spec.forward.kernel_width = 3;
    spec.forward.pre_padding = 2;
    spec.forward.epilogue = Epilogue::bias(DataType::FP32);
    DenseDirectConv1dBackward conv(spec, 0);
    ASSERT_TRUE(conv.biasGradient());
    // Two channels of four sums (three taps and the bias), one value each per lane.
    ASSERT_GT(conv.launchFor(3).lanes, 1U);
    ASSERT_TRUE(conv.needsFinish(3));
    ASSERT_EQ(conv.scratchElements(3), conv.launchFor(3).lanes * 2U * 4U);

    Tensor x = toGpu(DataType::FP32, {3, 2, 8}, std::vector<float>(48, 1.0F), stream);
    Tensor dy = toGpu(DataType::FP32, {3, 2, 8}, std::vector<float>(48, 1.0F), stream);
    Tensor filter = toGpu(DataType::FP32, {2, 1, 3}, std::vector<float>(6, 1.0F), stream);
    Tensor bias = toGpu(DataType::FP32, {2}, std::vector<float>(2, 0.0F), stream);
    Tensor dx = toGpu(DataType::FP32, {3, 2, 8}, std::vector<float>(48, kUntouched), stream);
    Tensor dw = toGpu(DataType::FP32, {2, 1, 3}, std::vector<float>(6, kUntouched), stream);
    Tensor dbias = toGpu(DataType::FP32, {2}, std::vector<float>(2, kUntouched), stream);
    const uint64_t scratch_elements = conv.scratchElements(3);
    Tensor scratch = toGpu(DataType::FP32, {scratch_elements}, std::vector<float>(scratch_elements, 0.0F), stream);

    EXPECT_NO_THROW(conv.run(x, dy, filter, {bias}, dx, dw, dbias, scratch, 0, stream));  // nothing to do
    EXPECT_THROW(conv.run(x, dy, filter, {}, dx, dw, dbias, scratch, 3, stream), std::invalid_argument);      // the bias is missing
    EXPECT_THROW(conv.run(x, dy, filter, {bias}, dx, dw, dbias, scratch, 4, stream), std::invalid_argument);  // more than x holds
    Tensor small_scratch = toGpu(DataType::FP32, {scratch_elements - 1}, std::vector<float>(scratch_elements - 1, 0.0F), stream);
    EXPECT_THROW(conv.run(x, dy, filter, {bias}, dx, dw, dbias, small_scratch, 3, stream), std::invalid_argument);
    Tensor bf16_dw = toGpu(DataType::BF16, {2, 1, 3}, std::vector<float>(6, kUntouched), stream);
    EXPECT_THROW(conv.run(x, dy, filter, {bias}, dx, bf16_dw, dbias, scratch, 3, stream), std::invalid_argument);
    Tensor short_dx = toGpu(DataType::FP32, {2, 2, 8}, std::vector<float>(32, kUntouched), stream);
    EXPECT_THROW(conv.run(x, dy, filter, {bias}, short_dx, dw, dbias, scratch, 3, stream), std::invalid_argument);

    EXPECT_NO_THROW(conv.run(x, dy, filter, {bias}, dx, dw, dbias, scratch, 2, stream));
    stream.synchronize();
    // Causal r3 of ones with dY of ones over 2 batch items of 8 positions: dX[p] = min(8 - p, 3), dW[k] counts the
    // outputs whose tap k is inside the row (6, 7, 8 for taps 0, 1, 2), dBias = 16. The third batch item is untouched.
    const std::vector<float> got_dx = fromGpu(dx, stream);
    const float expected_dx[8] = {3, 3, 3, 3, 3, 3, 2, 1};
    for (uint64_t row = 0; row < 6; ++row) {
        for (uint64_t w = 0; w < 8; ++w) EXPECT_EQ(got_dx[row * 8 + w], row < 4 ? expected_dx[w] : kUntouched) << "row " << row;
    }
    const std::vector<float> got_dw = fromGpu(dw, stream);
    for (uint64_t channel = 0; channel < 2; ++channel) {
        EXPECT_EQ(got_dw[channel * 3 + 0], 12.0F);
        EXPECT_EQ(got_dw[channel * 3 + 1], 14.0F);
        EXPECT_EQ(got_dw[channel * 3 + 2], 16.0F);
    }
    for (float value : fromGpu(dbias, stream)) EXPECT_EQ(value, 16.0F);
}
