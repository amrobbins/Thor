#include "Utilities/Expression/RaggedMixConv1d.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/RaggedMatmulCapacityBuckets.h"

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
using DirectConv1d::Epilogue;

namespace {

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
constexpr float kUntouched = 512.0F;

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

Tensor offsetsToGpu(const std::vector<uint64_t>& offsets, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::UINT32, {offsets.size()}));
    for (size_t i = 0; i < offsets.size(); ++i) cpu.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(offsets[i]);
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::UINT32, {offsets.size()}));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

struct Case {
    std::string name;
    DataType dtype;
    DataType output_dtype;
    uint64_t rows, max_row;  // capacity = rows * max_row
    uint64_t c_in, c_out;
    uint32_t groups, kernel_width, dilation, pre_padding;
    int epilogue;  // 0 none, 1 bias, 2 bias + ReLU
    bool tf32;
    // The chunk caps to build, in taps' planes at capacity: 0 is one chunk.
    std::vector<uint32_t> cap_taps;
    bool at_preactivation = false;  // the forward keeps z and the backward takes the derivative there
    bool input_gradient = true;
    uint32_t chunk_taps = 0;  // RaggedMixConv1dSpec::chunk_taps: chunks of this many taps at every bucket
};

uint32_t causal(uint32_t kernel_width, uint32_t dilation) { return dilation * (kernel_width - 1); }
uint32_t same(uint32_t kernel_width, uint32_t dilation) { return dilation * (kernel_width - 1) / 2; }

// One engine pair (a case at one cap) on several fills of its capacity, against sums on the host.
void runCase(const Case& c, uint32_t cap_taps, uint32_t seed) {
    SCOPED_TRACE(c.name + " [cap of " + std::to_string(cap_taps) + " taps' planes at capacity]");
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    const float nan = std::numeric_limits<float>::quiet_NaN();

    const uint64_t capacity = c.rows * c.max_row, cg = c.c_in / c.groups, m = c.c_out / c.groups;
    const uint64_t R = c.kernel_width, n = R * m, D = c.dilation;
    const uint64_t eb = c.dtype == DataType::FP32 ? 4 : 2;

    RaggedMixConv1dSpec spec;
    spec.dtype = c.dtype;
    spec.output_dtype = c.output_dtype;
    spec.capacity = capacity;
    spec.input_channels = c.c_in;
    spec.output_channels = c.c_out;
    spec.groups = c.groups;
    spec.kernel_width = c.kernel_width;
    spec.dilation = c.dilation;
    spec.pre_padding = c.pre_padding;
    spec.epilogue = c.epilogue == 0 ? Epilogue::none() : c.epilogue == 1 ? Epilogue::bias(c.dtype) : Epilogue::biasRelu(c.dtype);
    if (c.tf32) spec.gemm_compute_dtype = DataType::TF32;
    spec.plane_cap_bytes = cap_taps * capacity * c.c_out * eb;
    spec.chunk_taps = c.chunk_taps;

    RaggedMixConv1dBackward::Gradients gradients;
    gradients.input = c.input_gradient;
    gradients.derivative_from = c.at_preactivation ? DirectConv1d::DerivativeFrom::PREACTIVATION : DirectConv1d::DerivativeFrom::RESULT;
    RaggedMixConv1dForward forward(spec, c.at_preactivation, 0);
    RaggedMixConv1dBackward backward(spec, gradients, 0);
    EXPECT_EQ(backward.biasGradient(), c.epilogue != 0);
    EXPECT_EQ(backward.takesDerivative(), c.epilogue == 2);

    // The buckets' chunks are the rule's, and the two directions cut alike.
    const std::vector<RaggedMixConv1dBucket> buckets = forward.buckets();
    ASSERT_EQ(buckets.size(), makeRaggedMatmulCapacityBuckets(capacity).size());
    const std::vector<RaggedMixConv1dBucket> backward_buckets = backward.buckets();
    ASSERT_EQ(backward_buckets.size(), buckets.size());
    for (size_t i = 0; i < buckets.size(); ++i) {
        EXPECT_EQ(buckets[i].chunks, c.chunk_taps != 0 ? mixConv1dChunksOf(c.kernel_width, c.chunk_taps)
                                                        : mixConv1dChunks(buckets[i].rows, c.c_out, c.kernel_width, eb, spec.plane_cap_bytes));
        EXPECT_EQ(backward_buckets[i].rows, buckets[i].rows);
        EXPECT_EQ(backward_buckets[i].chunks, buckets[i].chunks);
    }
    if (c.chunk_taps != 0) {
        // A width asked for is every bucket's, the smallest too.
        EXPECT_EQ(buckets.front().chunks.chunk_taps, std::min(c.chunk_taps, c.kernel_width));
    } else if (cap_taps == 0) {
        EXPECT_EQ(buckets.back().chunks.chunks, 1U);
    } else if (cap_taps < R) {
        EXPECT_GT(buckets.back().chunks.chunks, 1U);
        EXPECT_LE(buckets.back().chunks.chunk_taps, cap_taps);
        // A smaller bucket takes chunks at least as large.
        EXPECT_GE(buckets.front().chunks.chunk_taps, buckets.back().chunks.chunk_taps);
    }

    std::vector<float> w(c.c_in * n), bias(c.c_out);
    for (float& value : w) value = stored(c.dtype, 0.5F * uniform(rng));
    for (float& value : bias) value = stored(c.dtype, uniform(rng));
    Tensor gpu_w = toGpu(c.dtype, {c.c_in, n}, w, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.dtype, {c.c_out}, bias, stream));
    Tensor forward_scratch(gpuPlacement, TensorDescriptor(DataType::UINT8, {forward.scratchBytes()}));
    Tensor backward_scratch(gpuPlacement, TensorDescriptor(DataType::UINT8, {backward.scratchBytes()}));

    // Fills: every row full, about half, a few values (the smallest bucket), and none.
    struct Fill {
        const char* name;
        std::vector<uint64_t> lengths;
    };
    std::vector<Fill> fills = {{"full", std::vector<uint64_t>(c.rows, c.max_row)}, {"about half", {}}, {"a few values", {}}, {"empty", {}}};
    for (uint64_t b = 0; b < c.rows; ++b) fills[1].lengths.push_back(rng() % (c.max_row + 1));
    fills[2].lengths.assign(c.rows, 0);
    fills[2].lengths[0] = std::min<uint64_t>(c.max_row, 3);
    fills[2].lengths[c.rows - 1] = std::min<uint64_t>(c.max_row, 2);
    fills[3].lengths.assign(c.rows, 0);

    const double base_rtol = c.dtype == DataType::BF16 || c.output_dtype == DataType::BF16 ? 1.2e-2
                             : c.dtype == DataType::FP16 || c.output_dtype == DataType::FP16 ? 3.0e-3
                             : c.tf32 ? 4.0e-3
                                      : 2.0e-5;
    for (const Fill& fill : fills) {
        SCOPED_TRACE(fill.name);
        std::vector<uint64_t> offsets(c.rows + 1, 0);
        for (uint64_t b = 0; b < c.rows; ++b) offsets[b + 1] = offsets[b] + fill.lengths[b];
        const uint64_t active = offsets.back();
        const RaggedMixConv1dBucket bucket = forward.bucketFor(active);
        ASSERT_GE(bucket.rows, active);
        const uint32_t chunks = bucket.chunks.chunks;

        std::vector<float> x(capacity * c.c_in), dy(capacity * c.c_out);
        for (uint64_t i = 0; i < x.size(); ++i) x[i] = i < active * c.c_in ? stored(c.dtype, uniform(rng)) : nan;
        for (uint64_t i = 0; i < dy.size(); ++i) dy[i] = i < active * c.c_out ? stored(c.output_dtype, uniform(rng)) : nan;
        Tensor gpu_x = toGpu(c.dtype, {capacity, c.c_in}, x, stream);
        Tensor gpu_dy = toGpu(c.output_dtype, {capacity, c.c_out}, dy, stream);
        Tensor gpu_offsets = offsetsToGpu(offsets, stream);
        const auto untouched = [&](DataType dtype, const std::vector<uint64_t>& dims) {
            uint64_t count = 1;
            for (uint64_t dim : dims) count *= dim;
            return toGpu(dtype, dims, std::vector<float>(count, kUntouched), stream);
        };
        Tensor gpu_y = untouched(c.output_dtype, {capacity, c.c_out}), gpu_z = untouched(c.output_dtype, {capacity, c.c_out});
        Tensor gpu_dx = untouched(c.dtype, {capacity, c.c_in}), gpu_dw = untouched(c.dtype, {c.c_in, n});
        Tensor gpu_dbias = untouched(DataType::FP32, {c.c_out});

        forward.run(gpu_x, gpu_offsets, gpu_w, operands, gpu_y, c.at_preactivation ? &gpu_z : nullptr, forward_scratch, active, c.rows, stream);
        backward.run(c.at_preactivation ? gpu_z : gpu_y, gpu_dy, gpu_x, gpu_offsets, gpu_w, operands, c.input_gradient ? &gpu_dx : nullptr, &gpu_dw,
                     c.epilogue != 0 ? &gpu_dbias : nullptr, backward_scratch, active, c.rows, stream);
        stream.synchronize();
        const std::vector<float> y = fromGpu(gpu_y, stream), z = fromGpu(gpu_z, stream), dx = fromGpu(gpu_dx, stream);
        const std::vector<float> dw = fromGpu(gpu_dw, stream), dbias = fromGpu(gpu_dbias, stream), x_after = fromGpu(gpu_x, stream);

        // The GEMMs take the bucket's rows: a run zeroes X between the active rows and those, and nothing else of it.
        // An empty batch launches nothing.
        uint64_t wrong_tail = 0;
        for (uint64_t i = active * c.c_in; i < capacity * c.c_in; ++i) {
            const bool zeroed = active > 0 && i < bucket.rows * c.c_in;
            wrong_tail += zeroed ? x_after[i] != 0.0F : !std::isnan(x_after[i]);
        }
        EXPECT_EQ(wrong_tail, 0U) << "X past the active values";

        std::vector<uint64_t> row_begin(active), row_end(active);
        for (uint64_t b = 0; b < c.rows; ++b) {
            for (uint64_t t = offsets[b]; t < offsets[b + 1]; ++t) {
                row_begin[t] = offsets[b];
                row_end[t] = offsets[b + 1];
            }
        }
        const auto inRow = [&](uint64_t t, int64_t position) {
            return position >= static_cast<int64_t>(row_begin[t]) && position < static_cast<int64_t>(row_end[t]);
        };
        uint64_t failures = 0;
        const auto check = [&](const char* what, uint64_t i, uint64_t j, double got, double want, double magnitude, double rtol) {
            if (!(std::fabs(got - want) <= rtol * magnitude + 1.0e-5)) {
                if (failures++ < 8) ADD_FAILURE() << what << " [" << i << ", " << j << "]: " << got << ", want " << want << " (terms of " << magnitude << ")";
            }
        };

        // The output (and the kept pre-activation), and dZ as the backward takes it.
        std::vector<double> dz(active * c.c_out, 0.0);
        for (uint64_t t = 0; t < active; ++t) {
            for (uint64_t co = 0; co < c.c_out; ++co) {
                const uint64_t group = co / m, column = co % m;
                double acc = 0.0, magnitude = 0.0;
                for (uint64_t k = 0; k < R; ++k) {
                    const int64_t position = static_cast<int64_t>(t) - c.pre_padding + static_cast<int64_t>(k * D);
                    if (!inRow(t, position)) continue;
                    for (uint64_t ci = 0; ci < cg; ++ci) {
                        const uint64_t channel = group * cg + ci;
                        const double term = static_cast<double>(x[static_cast<uint64_t>(position) * c.c_in + channel]) * w[channel * n + k * m + column];
                        acc += term;
                        magnitude += std::fabs(term);
                    }
                }
                double result = acc;
                if (c.epilogue != 0) result += bias[co];
                if (c.epilogue == 2) result = std::max(result, 0.0);
                const double scale = magnitude + (c.epilogue != 0 ? std::fabs(bias[co]) : 0.0);
                check("y", t, co, y[t * c.c_out + co], result, scale, base_rtol);
                if (c.at_preactivation) check("z", t, co, z[t * c.c_out + co], acc, magnitude, base_rtol);
                // The derivative, from what the kernel reads: the stored output, or the stored pre-activation plus the bias.
                bool passes = true;
                if (c.epilogue == 2) passes = c.at_preactivation ? z[t * c.c_out + co] + bias[co] > 0.0F : y[t * c.c_out + co] > 0.0F;
                dz[t * c.c_out + co] = passes ? dy[t * c.c_out + co] : 0.0;
            }
        }
        EXPECT_EQ(failures, 0U) << "the forward";
        uint64_t written_past_active = 0;
        for (uint64_t i = active * c.c_out; i < capacity * c.c_out; ++i) {
            written_past_active += y[i] != kUntouched;
            written_past_active += z[i] != kUntouched;
        }
        if (!c.at_preactivation) {
            for (uint64_t i = 0; i < active * c.c_out; ++i) written_past_active += z[i] != kUntouched;
        }
        EXPECT_EQ(written_past_active, 0U) << "y or z written where it should not be";

        // dW, dBias and dX.
        failures = 0;
        for (uint64_t channel = 0; channel < c.c_in; ++channel) {
            const uint64_t group = channel / cg;
            for (uint64_t k = 0; k < R; ++k) {
                for (uint64_t column = 0; column < m; ++column) {
                    double total = 0.0, magnitude = 0.0;
                    for (uint64_t t = 0; t < active; ++t) {
                        const int64_t position = static_cast<int64_t>(t) - c.pre_padding + static_cast<int64_t>(k * D);
                        if (!inRow(t, position)) continue;
                        const double term = dz[t * c.c_out + group * m + column] * x[static_cast<uint64_t>(position) * c.c_in + channel];
                        total += term;
                        magnitude += std::fabs(term);
                    }
                    check("dW", channel, k * m + column, dw[channel * n + k * m + column], total, magnitude, base_rtol);
                }
            }
        }
        EXPECT_EQ(failures, 0U) << "the filter's gradient";
        failures = 0;
        if (c.epilogue != 0) {
            for (uint64_t co = 0; co < c.c_out; ++co) {
                double total = 0.0, magnitude = 0.0;
                for (uint64_t t = 0; t < active; ++t) {
                    total += dz[t * c.c_out + co];
                    magnitude += std::fabs(dz[t * c.c_out + co]);
                }
                check("dBias", co, 0, dbias[co], total, magnitude, 5.0e-5);
            }
        } else {
            for (uint64_t co = 0; co < c.c_out; ++co) failures += dbias[co] != kUntouched;
        }
        EXPECT_EQ(failures, 0U) << "the bias's gradient";
        failures = 0;
        if (c.input_gradient && active > 0) {
            // dX is added to once a chunk in its own dtype.
            const double rtol = base_rtol + (c.dtype == DataType::FP32 ? 0.0 : 4.0e-3 * chunks);
            for (uint64_t t = 0; t < active; ++t) {
                for (uint64_t channel = 0; channel < c.c_in; ++channel) {
                    const uint64_t group = channel / cg;
                    double total = 0.0, magnitude = 0.0;
                    for (uint64_t k = 0; k < R; ++k) {
                        const int64_t reader = static_cast<int64_t>(t) + c.pre_padding - static_cast<int64_t>(k * D);
                        if (!inRow(t, reader)) continue;
                        for (uint64_t column = 0; column < m; ++column) {
                            const double term = dz[static_cast<uint64_t>(reader) * c.c_out + group * m + column] * w[channel * n + k * m + column];
                            total += term;
                            magnitude += std::fabs(term);
                        }
                    }
                    check("dX", t, channel, dx[t * c.c_in + channel], total, magnitude, rtol);
                }
            }
            // The bucket's rows past the active ones are written zero, and nothing past the bucket.
            for (uint64_t i = active * c.c_in; i < capacity * c.c_in; ++i) failures += dx[i] != (i < bucket.rows * c.c_in ? 0.0F : kUntouched);
        } else {
            for (uint64_t i = 0; i < capacity * c.c_in; ++i) failures += dx[i] != kUntouched;
        }
        EXPECT_EQ(failures, 0U) << "the input's gradient";
    }
}

}  // namespace

TEST(MixConv1dChunks, AreAsFewAsTheCapAllowsAndEqualButTheLast) {
    constexpr uint64_t MiB = 1048576;
    // C 768 at 2048 rows in BF16: 3 MiB a tap.
    EXPECT_EQ(mixConv1dChunks(2048, 768, 128, 2, 48 * MiB), (MixConv1dChunks{8, 16, 16}));
    EXPECT_EQ(mixConv1dChunks(2048, 768, 63, 2, 48 * MiB), (MixConv1dChunks{4, 16, 15}));
    EXPECT_EQ(mixConv1dChunks(2048, 768, 128, 2, 64 * MiB), (MixConv1dChunks{7, 19, 14}));
    EXPECT_EQ(mixConv1dChunks(2048, 768, 15, 2, 48 * MiB), (MixConv1dChunks{1, 15, 15}));
    // Fewer rows, larger chunks.
    EXPECT_EQ(mixConv1dChunks(1024, 768, 128, 2, 48 * MiB), (MixConv1dChunks{4, 32, 32}));
    // FP32: half the taps.
    EXPECT_EQ(mixConv1dChunks(2048, 768, 128, 4, 48 * MiB), (MixConv1dChunks{16, 8, 8}));
    // No cap; a cap below one tap.
    EXPECT_EQ(mixConv1dChunks(2048, 768, 128, 2, 0), (MixConv1dChunks{1, 128, 128}));
    EXPECT_EQ(mixConv1dChunks(2048, 768, 5, 2, 1), (MixConv1dChunks{5, 1, 1}));
    EXPECT_THROW((void)mixConv1dChunks(0, 768, 5, 2, 1), std::invalid_argument);
    EXPECT_THROW((void)mixConv1dChunks(2048, 768, 0, 2, 1), std::invalid_argument);

    // A width asked for.
    EXPECT_EQ(mixConv1dChunksOf(128, 24), (MixConv1dChunks{6, 24, 8}));
    EXPECT_EQ(mixConv1dChunksOf(128, 16), (MixConv1dChunks{8, 16, 16}));
    EXPECT_EQ(mixConv1dChunksOf(5, 9), (MixConv1dChunks{1, 5, 5}));
    EXPECT_THROW((void)mixConv1dChunksOf(5, 0), std::invalid_argument);

    // The rule's caps: half of L2 forward; backward the same below 128 channels a group, else one chunk.
    EXPECT_EQ(mixConv1dPlaneCapBytes(96 * MiB, false, 48), 48 * MiB);
    EXPECT_EQ(mixConv1dPlaneCapBytes(96 * MiB, false, 256), 48 * MiB);
    EXPECT_EQ(mixConv1dPlaneCapBytes(96 * MiB, true, 48), 48 * MiB);
    EXPECT_EQ(mixConv1dPlaneCapBytes(96 * MiB, true, 96), 48 * MiB);
    EXPECT_EQ(mixConv1dPlaneCapBytes(96 * MiB, true, 128), 0U);
    EXPECT_EQ(mixConv1dPlaneCapBytes(96 * MiB, true, 256), 0U);
    EXPECT_EQ(mixConv1dPlaneCapBytes(uint64_t{0}, false, 48), 0U);

    const MixConv1dChunks cut = mixConv1dChunks(2048, 768, 128, 2, 64 * MiB);
    EXPECT_EQ(cut.tapsOf(0), 19U);
    EXPECT_EQ(cut.tapsOf(6), 14U);
    EXPECT_EQ(cut.firstTapOf(6), 114U);

    // Every width at every cap: the taps are all there, no chunk is over the cap, and one chunk fewer would be.
    for (uint32_t width = 1; width <= 200; ++width) {
        for (uint64_t taps_in_cap = 1; taps_in_cap <= 70; ++taps_in_cap) {
            const MixConv1dChunks c = mixConv1dChunks(100, 10, width, 2, taps_in_cap * 2000 + 1999);
            ASSERT_GE(c.last_taps, 1U);
            ASSERT_LE(c.last_taps, c.chunk_taps);
            ASSERT_EQ((c.chunks - 1) * c.chunk_taps + c.last_taps, width);
            ASSERT_LE(c.chunk_taps, std::max<uint64_t>(taps_in_cap, 1));
            if (c.chunks > 1) ASSERT_GT(width, (c.chunks - 1) * taps_in_cap);
        }
    }
}

TEST(RaggedMixConv1d, InChunksMatchesTheReferenceForwardAndBackward) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, F16 = DataType::FP16;
    const std::vector<Case> cases = {
        // name, dtype, output dtype, rows, max_row, C_in, C_out, groups, R, d, pre, epilogue, TF32, caps (taps at capacity)
        {"fp32 ungrouped causal r10", F32, F32, 4, 24, 12, 8, 1, 10, 1, causal(10, 1), 2, false, {0, 3, 1}},
        {"bf16 in 4 groups causal r9", B16, B16, 4, 24, 16, 24, 4, 9, 1, causal(9, 1), 2, false, {0, 4, 2}},
        {"fp32 on tf32, 2 groups, same r7 dilation 2", F32, F32, 3, 32, 8, 12, 2, 7, 2, same(7, 2), 1, true, {3}},
        {"fp16 ungrouped, no pre padding r6, no bias", F16, F16, 4, 24, 8, 8, 1, 6, 1, 0, 0, false, {4}},
        {"bf16 values, fp32 output, 3 groups r8", B16, F32, 4, 24, 12, 6, 3, 8, 1, causal(8, 1), 2, false, {3}},
        {"bf16 derivative at the kept pre-activation", B16, B16, 4, 24, 8, 8, 2, 9, 1, causal(9, 1), 2, false, {2}, true},
        {"fp32 without the input's gradient", F32, F32, 4, 24, 8, 8, 1, 5, 1, same(5, 1), 2, false, {2}, false, false},
        {"bf16 wide: 72 taps in chunks of 25", B16, B16, 2, 96, 4, 4, 1, 72, 1, causal(72, 1), 2, false, {25}},
        {"bf16 one tap", B16, B16, 4, 24, 8, 8, 2, 1, 1, 0, 2, false, {0, 1}},
        {"bf16 in chunks of 4 taps at every bucket", B16, B16, 4, 24, 8, 8, 2, 11, 1, causal(11, 1), 2, false, {0}, false, true, 4},
    };
    uint32_t seed = 1900;
    for (const Case& c : cases) {
        for (const uint32_t cap_taps : c.cap_taps) runCase(c, cap_taps, seed++);
    }
}

// The GEMMs' contests are told which operands are the same memory on every launch (CublasOperandReuse), and a
// selection is for the operands its contest had: one made for reused operands is not the selection for cold operands
// of the same shape, nor the other way round.
TEST(RaggedMixConv1d, AGemmSelectionIsKeyedByItsReusedOperands) {
    CublasMatrixMultiply& cublas = CublasMatrixMultiply::instance();
    // A shape nothing else selects.
    const int rows = 208, inner = 44, cols = 120;
    const CublasMatrixMultiply::MatmulDataTypes types(DataType::BF16, DataType::BF16, DataType::BF16, DataType::BF16);
    CublasOperandReuse reused;
    reused.a = reused.d = true;
    const auto choose = [&](const CublasOperandReuse& reuse) {
        cublas.chooseOptimalGemmKernel(0, rows, inner, inner, cols, inner, cols, cols, cols, false, false, false, types, false, CublasOperandAlignment{},
                                       reuse);
    };
    const auto materialize = [&](const CublasOperandReuse& reuse) {
        return cublas.materializeSelectedGemmKernel(0, rows, inner, inner, cols, inner, cols, cols, cols, false, false, false, types, true,
                                                    CublasStridedBatchConfig::single(), CublasOperandAlignment{}, reuse);
    };
    choose(reused);
    EXPECT_NO_THROW((void)materialize(reused));
    EXPECT_THROW((void)materialize(CublasOperandReuse{}), std::runtime_error);
    choose(CublasOperandReuse{});
    EXPECT_NO_THROW((void)materialize(CublasOperandReuse{}));
    EXPECT_NO_THROW((void)materialize(reused));
}

TEST(RaggedMixConv1d, RefusesWhatItDoesNotCover) {
    RaggedMixConv1dSpec spec;
    spec.dtype = spec.output_dtype = DataType::BF16;
    spec.capacity = 64;
    spec.input_channels = 8;
    spec.output_channels = 8;
    spec.groups = 2;
    spec.kernel_width = 4;
    spec.pre_padding = 3;
    spec.epilogue = Epilogue::biasRelu(DataType::BF16);
    const auto refuses = [](RaggedMixConv1dSpec bad) {
        EXPECT_THROW(RaggedMixConv1dForward(bad, false, 0), std::invalid_argument);
        EXPECT_THROW(RaggedMixConv1dBackward(bad, RaggedMixConv1dBackward::Gradients{}, 0), std::invalid_argument);
    };
    RaggedMixConv1dSpec bad = spec;
    bad.groups = 3;
    refuses(bad);
    bad = spec;
    bad.kernel_width = 0;
    refuses(bad);
    bad = spec;
    bad.pre_padding = 4;
    refuses(bad);
    bad = spec;
    bad.capacity = 0;
    refuses(bad);
    bad = spec;
    bad.dtype = DataType::FP64;
    refuses(bad);
    RaggedMixConv1dBackward::Gradients nothing;
    nothing.input = nothing.filter = nothing.bias = false;
    EXPECT_THROW(RaggedMixConv1dBackward(spec, nothing, 0), std::invalid_argument);

    Stream stream(0);
    RaggedMixConv1dForward forward(spec, false, 0);
    RaggedMixConv1dBackward backward(spec, RaggedMixConv1dBackward::Gradients{}, 0);
    ASSERT_GT(forward.scratchBytes(), 0U);
    ASSERT_GT(backward.scratchBytes(), 0U);
    Tensor x(gpuPlacement, TensorDescriptor(DataType::BF16, {64, 8})), y(gpuPlacement, TensorDescriptor(DataType::BF16, {64, 8}));
    Tensor w(gpuPlacement, TensorDescriptor(DataType::BF16, {8, 16})), bias(gpuPlacement, TensorDescriptor(DataType::BF16, {8}));
    Tensor dbias(gpuPlacement, TensorDescriptor(DataType::FP32, {8}));
    Tensor offsets = offsetsToGpu({0, 10, 20}, stream);
    Tensor scratch(gpuPlacement, TensorDescriptor(DataType::UINT8, {std::max(forward.scratchBytes(), backward.scratchBytes())}));
    Tensor small(gpuPlacement, TensorDescriptor(DataType::UINT8, {forward.scratchBytes() - 1}));
    Tensor narrow(gpuPlacement, TensorDescriptor(DataType::BF16, {64, 4}));
    const std::vector<Tensor> operands = {bias};
    EXPECT_NO_THROW(forward.run(x, offsets, w, operands, y, nullptr, scratch, 20, 2, stream));
    EXPECT_THROW(forward.run(x, offsets, w, operands, y, nullptr, small, 20, 2, stream), std::invalid_argument);
    EXPECT_THROW(forward.run(narrow, offsets, w, operands, y, nullptr, scratch, 20, 2, stream), std::invalid_argument);
    EXPECT_THROW(forward.run(x, offsets, w, operands, y, &y, scratch, 20, 2, stream), std::invalid_argument);
    EXPECT_THROW(forward.run(x, offsets, w, operands, y, nullptr, scratch, 65, 2, stream), std::invalid_argument);
    Tensor dx = x.clone(), dw = w.clone();
    EXPECT_NO_THROW(backward.run(y, y, x, offsets, w, operands, &dx, &dw, &dbias, scratch, 20, 2, stream));
    EXPECT_THROW(backward.run(y, y, x, offsets, w, operands, nullptr, &dw, &dbias, scratch, 20, 2, stream), std::invalid_argument);
    EXPECT_THROW(backward.run(y, y, x, offsets, w, operands, &dx, &dw, nullptr, scratch, 20, 2, stream), std::invalid_argument);
    EXPECT_THROW(backward.run(y, y, x, offsets, w, operands, &dx, &narrow, &dbias, scratch, 20, 2, stream), std::invalid_argument);
    stream.synchronize();
}
