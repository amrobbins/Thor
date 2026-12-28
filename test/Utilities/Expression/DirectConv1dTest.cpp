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
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace ThorImplementation;
using DirectConv1d::Epilogue;
using DirectConv1d::RaggedForwardSpec;
using DirectConv1d::Taps;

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

// Offsets for the first valid_rows rows; the entries after them are garbage the kernel must not read.
Tensor offsetsToGpu(DataType dtype, const std::vector<uint64_t>& offsets, uint64_t valid_rows, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtype, {offsets.size()}));
    for (size_t i = 0; i < offsets.size(); ++i) {
        const uint64_t value = i <= valid_rows ? offsets[i] : 0xDEADBEEFULL;
        if (dtype == DataType::UINT32) {
            cpu.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(value);
        } else {
            cpu.getMemPtr<uint64_t>()[i] = value;
        }
    }
    Tensor gpu(gpuPlacement, TensorDescriptor(dtype, {offsets.size()}));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

enum class Lengths { FULL, UNIFORM, MOSTLY_EMPTY, SHORT };

std::vector<uint64_t> makeOffsets(Lengths lengths, uint64_t rows, uint64_t max_row, std::mt19937& rng) {
    std::vector<uint64_t> offsets(rows + 1, 0);
    for (uint64_t b = 0; b < rows; ++b) {
        uint64_t length = 0;
        switch (lengths) {
            case Lengths::FULL:
                length = max_row;
                break;
            case Lengths::UNIFORM:
                length = rng() % (max_row + 1);
                break;
            case Lengths::MOSTLY_EMPTY:
                length = (rng() % 3 != 0) ? 0 : 1 + rng() % max_row;
                break;
            case Lengths::SHORT:
                length = rng() % (std::min<uint64_t>(max_row, 3) + 1);
                break;
        }
        offsets[b + 1] = offsets[b] + length;
    }
    return offsets;
}

constexpr float kUntouched = 512.0F;

struct Case {
    std::string name;
    DataType input_dtype;
    DataType filter_dtype;
    DataType output_dtype;
    DataType offsets_dtype;
    uint64_t channels;
    uint32_t kernel_width;
    uint32_t dilation;
    uint32_t pre_padding;
    int epilogue;  // 0 none, 1 bias, 2 bias + ReLU
    Lengths lengths;
    uint64_t rows;
    uint64_t max_row;
    uint64_t valid_rows;
    uint32_t min_values_per_lane;  // 0: the launch's own rule
    double grid_multiple = 1.0;
    uint32_t max_packet_elements = 8;
    uint32_t values_per_step = 1;  // window and walk taps, and a wide filter at dilation 1
};

std::string formOf(Taps taps) { return taps == Taps::WINDOW ? " [window taps]" : taps == Taps::WALK ? " [walk taps]" : " [gather taps]"; }

uint32_t causal(uint32_t kernel_width, uint32_t dilation) { return dilation * (kernel_width - 1); }
uint32_t same(uint32_t kernel_width, uint32_t dilation) { return dilation * (kernel_width - 1) / 2; }

// Runs one case with one tap form on the GPU and compares every active element with a direct CPU evaluation.
// Returns y as the kernel left it (every element of the capacity).
std::vector<float> runCaseWith(const Case& c, uint32_t seed, Taps taps) {
    SCOPED_TRACE(c.name + formOf(taps) +
                 (c.values_per_step > 1 ? " [" + std::to_string(c.values_per_step) + " values per pass]" : ""));
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);

    const std::vector<uint64_t> offsets = makeOffsets(c.lengths, c.rows, c.max_row, rng);
    const uint64_t capacity = c.rows * c.max_row;
    const uint64_t active = offsets[c.valid_rows];
    const uint64_t C = c.channels;
    const uint32_t R = c.kernel_width;

    // x: the active values as stored; NaN everywhere past them.
    std::vector<float> x(capacity * C);
    for (uint64_t i = 0; i < x.size(); ++i)
        x[i] = i < active * C ? stored(c.input_dtype, uniform(rng)) : std::numeric_limits<float>::quiet_NaN();
    std::vector<float> filter(C * R);
    for (float& value : filter) value = stored(c.filter_dtype, uniform(rng));
    std::vector<float> bias(C);
    for (float& value : bias) value = stored(c.input_dtype, uniform(rng));

    RaggedForwardSpec spec;
    spec.input_dtype = c.input_dtype;
    spec.filter_dtype = c.filter_dtype;
    spec.output_dtype = c.output_dtype;
    spec.offsets_dtype = c.offsets_dtype;
    spec.channels = C;
    spec.kernel_width = R;
    spec.dilation = c.dilation;
    spec.pre_padding = c.pre_padding;
    spec.epilogue = c.epilogue == 0   ? Epilogue::none()
                    : c.epilogue == 1 ? Epilogue::bias(c.input_dtype)
                                      : Epilogue::biasRelu(c.input_dtype);
    spec.taps = taps;
    spec.max_packet_elements = c.max_packet_elements;
    spec.values_per_step = taps == Taps::GATHER ? 1 : c.values_per_step;
    // A wide filter takes several values a pass with gather taps, at dilation 1.
    if (DirectConv1d::isWide(spec) && c.dilation == 1) spec.values_per_step = c.values_per_step;

    RaggedDirectConv1dForward conv(spec, 0);
    conv.setMinValuesPerLane(c.min_values_per_lane);
    conv.setResidentGridMultiple(c.grid_multiple);

    Tensor gpu_x = toGpu(c.input_dtype, {capacity, C}, x, stream);
    Tensor gpu_offsets = offsetsToGpu(c.offsets_dtype, offsets, c.valid_rows, stream);
    Tensor gpu_filter = toGpu(c.filter_dtype, {C, 1, R}, filter, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.input_dtype, {C}, bias, stream));
    Tensor gpu_y = toGpu(c.output_dtype, {capacity, C}, std::vector<float>(capacity * C, kUntouched), stream);

    // A filter past 64 taps is read by tap, from scratch (NaN here: the run fills what it reads).
    EXPECT_EQ(conv.scratchBytes() > 0, DirectConv1d::isWide(spec));
    if (conv.scratchBytes() > 0) {
        const uint64_t scratch_elements = conv.scratchBytes() / sizeof(float);
        Tensor gpu_scratch = toGpu(DataType::FP32, {scratch_elements},
                                   std::vector<float>(scratch_elements, std::numeric_limits<float>::quiet_NaN()), stream);
        conv.run(gpu_x, gpu_offsets, gpu_filter, operands, gpu_y, active, c.valid_rows, stream, &gpu_scratch);
    } else {
        conv.run(gpu_x, gpu_offsets, gpu_filter, operands, gpu_y, active, c.valid_rows, stream);
    }
    stream.synchronize();
    const std::vector<float> y = fromGpu(gpu_y, stream);

    const float rtol = c.output_dtype == DataType::FP32 ? 2.0e-5F : c.output_dtype == DataType::FP16 ? 2.0e-3F : 1.6e-2F;
    uint64_t failures = 0;
    for (uint64_t row = 0; row < c.valid_rows; ++row) {
        for (uint64_t t = offsets[row]; t < offsets[row + 1]; ++t) {
            for (uint64_t channel = 0; channel < C; ++channel) {
                float acc = 0.0F;
                float magnitude = 0.0F;
                for (uint32_t k = 0; k < R; ++k) {
                    const int64_t p = static_cast<int64_t>(t) - c.pre_padding + static_cast<int64_t>(k) * c.dilation;
                    const bool inside = p >= static_cast<int64_t>(offsets[row]) && p < static_cast<int64_t>(offsets[row + 1]);
                    const float value = inside ? x[static_cast<uint64_t>(p) * C + channel] : 0.0F;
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
                const float got = y[t * C + channel];
                // The sum's own rounding (in FP32) plus one unit of the output format.
                const float tolerance = 4.0e-6F * magnitude + rtol * std::fabs(want) + 1.0e-30F;
                if (!(std::fabs(got - want) <= tolerance)) {
                    if (failures++ < 8) ADD_FAILURE() << "row " << row << " value " << t << " channel " << channel << ": got " << got << ", want " << want;
                }
            }
        }
    }
    EXPECT_EQ(failures, 0U);

    uint64_t written_past_active = 0;
    for (uint64_t i = active * C; i < capacity * C; ++i) written_past_active += y[i] != kUntouched;
    EXPECT_EQ(written_past_active, 0U) << "the kernel wrote past the active values";
    return y;
}

// Runs one case with gather taps, with walk taps and, where they apply, with window taps: each against the reference, and
// against each other bit for bit (they sum the same products in the same order).
void runCase(const Case& c, uint32_t seed) {
    const std::vector<float> gather = runCaseWith(c, seed, Taps::GATHER);
    for (const uint32_t values_per_step : {1U, 8U}) {
        Case walked = c;
        walked.values_per_step = values_per_step;
        EXPECT_TRUE(runCaseWith(walked, seed, Taps::WALK) == gather) << c.name << ": walk taps, " << values_per_step << " values per pass, differ";
    }
    if (c.dilation != 1 || c.kernel_width < 2) return;
    const std::vector<float> window = runCaseWith(c, seed, Taps::WINDOW);
    ASSERT_EQ(gather.size(), window.size());
    uint64_t different = 0;
    for (size_t i = 0; i < gather.size(); ++i) different += gather[i] != window[i];
    EXPECT_EQ(different, 0U) << c.name << ": window taps and gather taps differ";
    // Several values per pass: the same sums in the same order, so the same bits. (Large cases: one setting.)
    const bool large = c.rows * c.max_row * c.channels > (1ULL << 20);
    for (uint32_t values_per_step : large ? std::vector<uint32_t>{4U} : std::vector<uint32_t>{2U, 4U, 8U, 16U}) {
        Case stepped = c;
        stepped.values_per_step = values_per_step;
        const std::vector<float> several = runCaseWith(stepped, seed, Taps::WINDOW);
        ASSERT_EQ(several.size(), window.size());
        different = 0;
        for (size_t i = 0; i < window.size(); ++i) different += several[i] != window[i];
        EXPECT_EQ(different, 0U) << c.name << ": " << values_per_step << " values per pass differ from one";
    }
}

// A fold (RaggedForwardSpec::fold) on the GPU against a direct CPU evaluation: x is [capacity, R * C] and an output is
// the sum of its taps, tap k from plane k, then the epilogue. The case's filter dtype is not used.
void runFoldCase(const Case& c, uint32_t seed) {
    SCOPED_TRACE(c.name + " [fold]");
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);

    const std::vector<uint64_t> offsets = makeOffsets(c.lengths, c.rows, c.max_row, rng);
    const uint64_t capacity = c.rows * c.max_row;
    const uint64_t active = offsets[c.valid_rows];
    const uint64_t C = c.channels;
    const uint32_t R = c.kernel_width;
    const uint64_t planes = R * C;

    // x: the active values as stored; NaN everywhere past them.
    std::vector<float> x(capacity * planes);
    for (uint64_t i = 0; i < x.size(); ++i)
        x[i] = i < active * planes ? stored(c.input_dtype, uniform(rng)) : std::numeric_limits<float>::quiet_NaN();
    std::vector<float> bias(C);
    for (float& value : bias) value = stored(c.input_dtype, uniform(rng));

    RaggedForwardSpec spec;
    spec.input_dtype = c.input_dtype;
    spec.output_dtype = c.output_dtype;
    spec.offsets_dtype = c.offsets_dtype;
    spec.channels = C;
    spec.kernel_width = R;
    spec.dilation = c.dilation;
    spec.pre_padding = c.pre_padding;
    spec.epilogue = c.epilogue == 0   ? Epilogue::none()
                    : c.epilogue == 1 ? Epilogue::bias(c.input_dtype)
                                      : Epilogue::biasRelu(c.input_dtype);
    spec.max_packet_elements = c.max_packet_elements;
    spec.fold = true;

    RaggedDirectConv1dForward fold(spec, 0);
    fold.setMinValuesPerLane(c.min_values_per_lane);
    fold.setResidentGridMultiple(c.grid_multiple);

    Tensor gpu_x = toGpu(c.input_dtype, {capacity, planes}, x, stream);
    Tensor gpu_offsets = offsetsToGpu(c.offsets_dtype, offsets, c.valid_rows, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.input_dtype, {C}, bias, stream));
    Tensor gpu_y = toGpu(c.output_dtype, {capacity, C}, std::vector<float>(capacity * C, kUntouched), stream);

    // A fold has no filter: the argument is not read.
    fold.run(gpu_x, gpu_offsets, Tensor(), operands, gpu_y, active, c.valid_rows, stream);
    stream.synchronize();
    const std::vector<float> y = fromGpu(gpu_y, stream);

    const float rtol = c.output_dtype == DataType::FP32 ? 2.0e-5F : c.output_dtype == DataType::FP16 ? 2.0e-3F : 1.6e-2F;
    uint64_t failures = 0;
    for (uint64_t row = 0; row < c.valid_rows; ++row) {
        for (uint64_t t = offsets[row]; t < offsets[row + 1]; ++t) {
            for (uint64_t channel = 0; channel < C; ++channel) {
                float acc = 0.0F;
                float magnitude = 0.0F;
                for (uint32_t k = 0; k < R; ++k) {
                    const int64_t p = static_cast<int64_t>(t) - c.pre_padding + static_cast<int64_t>(k) * c.dilation;
                    const bool inside = p >= static_cast<int64_t>(offsets[row]) && p < static_cast<int64_t>(offsets[row + 1]);
                    const float value = inside ? x[static_cast<uint64_t>(p) * planes + k * C + channel] : 0.0F;
                    acc = k == 0 ? value : acc + value;
                    magnitude += std::fabs(value);
                }
                if (c.epilogue != 0) {
                    acc += bias[channel];
                    magnitude += std::fabs(bias[channel]);
                }
                if (c.epilogue == 2) acc = std::max(acc, 0.0F);
                const float want = stored(c.output_dtype, acc);
                const float got = y[t * C + channel];
                const float tolerance = 4.0e-6F * magnitude + rtol * std::fabs(want) + 1.0e-30F;
                if (!(std::fabs(got - want) <= tolerance)) {
                    if (failures++ < 8) ADD_FAILURE() << "row " << row << " value " << t << " channel " << channel << ": got " << got << ", want " << want;
                }
            }
        }
    }
    EXPECT_EQ(failures, 0U);

    uint64_t written_past_active = 0;
    for (uint64_t i = active * C; i < capacity * C; ++i) written_past_active += y[i] != kUntouched;
    EXPECT_EQ(written_past_active, 0U) << "the fold wrote past the active values";
}

// A fold that keeps its pre-activation and then its unfold, on the GPU, against a direct CPU evaluation from the planes.
// The case's input dtype is the planes' (P and dP), its output dtype is y's, z's and dY's; the bias gradient is FP32.
void runUnfoldCase(const Case& c, uint32_t seed, DirectConv1d::DerivativeFrom from) {
    SCOPED_TRACE(c.name + (from == DirectConv1d::DerivativeFrom::RESULT ? " [unfold, derivative from y]" : " [unfold, derivative from z]"));
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);

    const std::vector<uint64_t> offsets = makeOffsets(c.lengths, c.rows, c.max_row, rng);
    const uint64_t capacity = c.rows * c.max_row;
    const uint64_t active = offsets[c.valid_rows];
    const uint64_t C = c.channels;
    const uint32_t R = c.kernel_width;
    const uint64_t planes = R * C;
    const float nan = std::numeric_limits<float>::quiet_NaN();

    std::vector<float> p(capacity * planes);
    for (uint64_t i = 0; i < p.size(); ++i) p[i] = i < active * planes ? stored(c.input_dtype, uniform(rng)) : nan;
    std::vector<float> dy(capacity * C);
    for (uint64_t i = 0; i < dy.size(); ++i) dy[i] = i < active * C ? stored(c.output_dtype, uniform(rng)) : nan;
    std::vector<float> bias(C);
    for (float& value : bias) value = stored(c.input_dtype, uniform(rng));

    DirectConv1d::RaggedUnfoldSpec spec;
    spec.fold.input_dtype = c.input_dtype;
    spec.fold.output_dtype = c.output_dtype;
    spec.fold.offsets_dtype = c.offsets_dtype;
    spec.fold.channels = C;
    spec.fold.kernel_width = R;
    spec.fold.dilation = c.dilation;
    spec.fold.pre_padding = c.pre_padding;
    spec.fold.epilogue = c.epilogue == 0   ? Epilogue::none()
                         : c.epilogue == 1 ? Epilogue::bias(c.input_dtype)
                                           : Epilogue::biasRelu(c.input_dtype);
    spec.fold.max_packet_elements = c.max_packet_elements;
    spec.fold.fold = true;
    spec.derivative_from = from;

    RaggedForwardSpec keeping = spec.fold;
    keeping.keep_preactivation = true;
    RaggedDirectConv1dForward fold(keeping, 0);
    RaggedDirectConv1dUnfold unfold(spec, 0);
    unfold.setMinValuesPerLane(c.min_values_per_lane);
    unfold.setResidentGridMultiple(c.grid_multiple);
    EXPECT_EQ(unfold.takesDerivative(), c.epilogue == 2);
    EXPECT_EQ(unfold.biasGradient(), c.epilogue != 0);

    Tensor gpu_p = toGpu(c.input_dtype, {capacity, planes}, p, stream);
    Tensor gpu_dy = toGpu(c.output_dtype, {capacity, C}, dy, stream);
    Tensor gpu_offsets = offsetsToGpu(c.offsets_dtype, offsets, c.valid_rows, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.input_dtype, {C}, bias, stream));
    Tensor gpu_y = toGpu(c.output_dtype, {capacity, C}, std::vector<float>(capacity * C, kUntouched), stream);
    Tensor gpu_z = toGpu(c.output_dtype, {capacity, C}, std::vector<float>(capacity * C, kUntouched), stream);
    Tensor gpu_dp = toGpu(c.input_dtype, {capacity, planes}, std::vector<float>(capacity * planes, kUntouched), stream);
    Tensor gpu_dbias = toGpu(DataType::FP32, {C}, std::vector<float>(C, kUntouched), stream);
    const uint64_t scratch_elements = unfold.scratchElements(active);
    EXPECT_LE(scratch_elements, unfold.maxScratchElements());
    Tensor gpu_scratch;
    if (scratch_elements > 0) gpu_scratch = toGpu(DataType::FP32, {scratch_elements}, std::vector<float>(scratch_elements, nan), stream);

    fold.runKeeping(gpu_p, gpu_offsets, operands, gpu_y, gpu_z, active, c.valid_rows, stream);
    const Tensor& derivative_at = from == DirectConv1d::DerivativeFrom::RESULT ? gpu_y : gpu_z;
    unfold.run(derivative_at, gpu_dy, gpu_offsets, operands, gpu_dp, gpu_dbias, gpu_scratch, active, c.valid_rows, stream);
    stream.synchronize();
    const std::vector<float> y = fromGpu(gpu_y, stream);
    const std::vector<float> z = fromGpu(gpu_z, stream);
    const std::vector<float> dp = fromGpu(gpu_dp, stream);
    const std::vector<float> dbias = fromGpu(gpu_dbias, stream);

    // The fold's two outputs, from the planes.
    const float out_rtol = c.output_dtype == DataType::FP32 ? 2.0e-5F : c.output_dtype == DataType::FP16 ? 2.0e-3F : 1.6e-2F;
    const float plane_rtol = c.input_dtype == DataType::FP32 ? 2.0e-5F : c.input_dtype == DataType::FP16 ? 2.0e-3F : 1.6e-2F;
    std::vector<uint64_t> row_begin(active), row_end(active);
    uint64_t failures = 0;
    for (uint64_t row = 0; row < c.valid_rows; ++row) {
        for (uint64_t t = offsets[row]; t < offsets[row + 1]; ++t) {
            row_begin[t] = offsets[row];
            row_end[t] = offsets[row + 1];
            for (uint64_t channel = 0; channel < C; ++channel) {
                float acc = 0.0F;
                float magnitude = 0.0F;
                for (uint32_t k = 0; k < R; ++k) {
                    const int64_t u = static_cast<int64_t>(t) - c.pre_padding + static_cast<int64_t>(k) * c.dilation;
                    const bool inside = u >= static_cast<int64_t>(offsets[row]) && u < static_cast<int64_t>(offsets[row + 1]);
                    const float value = inside ? p[static_cast<uint64_t>(u) * planes + k * C + channel] : 0.0F;
                    acc = k == 0 ? value : acc + value;
                    magnitude += std::fabs(value);
                }
                const float want_z = stored(c.output_dtype, acc);
                float result = acc;
                if (c.epilogue != 0) result += bias[channel];
                if (c.epilogue == 2) result = std::max(result, 0.0F);
                const float want_y = stored(c.output_dtype, result);
                const float slack = 4.0e-6F * (magnitude + std::fabs(bias[channel])) + 1.0e-30F;
                if (!(std::fabs(z[t * C + channel] - want_z) <= slack + out_rtol * std::fabs(want_z)) ||
                    !(std::fabs(y[t * C + channel] - want_y) <= slack + out_rtol * std::fabs(want_y))) {
                    if (failures++ < 8)
                        ADD_FAILURE() << "value " << t << " channel " << channel << ": z " << z[t * C + channel] << " (want " << want_z << "), y "
                                      << y[t * C + channel] << " (want " << want_y << ")";
                }
            }
        }
    }
    EXPECT_EQ(failures, 0U) << "the fold's outputs";

    // dZ, with the derivative taken where the kernel took it: at the z or the y the fold stored.
    std::vector<float> dz(active * C);
    for (uint64_t i = 0; i < active * C; ++i) {
        float factor = 1.0F;
        if (c.epilogue == 2) {
            factor = from == DirectConv1d::DerivativeFrom::RESULT ? (y[i] > 0.0F ? 1.0F : 0.0F) : ((z[i] + bias[i % C]) > 0.0F ? 1.0F : 0.0F);
        }
        dz[i] = dy[i] * factor;
    }
    failures = 0;
    for (uint64_t u = 0; u < active; ++u) {
        for (uint32_t k = 0; k < R; ++k) {
            const int64_t t = static_cast<int64_t>(u) + c.pre_padding - static_cast<int64_t>(k) * c.dilation;
            const bool inside = t >= static_cast<int64_t>(row_begin[u]) && t < static_cast<int64_t>(row_end[u]);
            for (uint64_t channel = 0; channel < C; ++channel) {
                const float got = dp[u * planes + k * C + channel];
                const float want = inside ? stored(c.input_dtype, dz[static_cast<uint64_t>(t) * C + channel]) : 0.0F;
                // A plane no output reads is exactly zero.
                const bool ok = inside ? std::fabs(got - want) <= plane_rtol * std::fabs(want) : got == 0.0F;
                if (!ok && failures++ < 8) ADD_FAILURE() << "dP value " << u << " tap " << k << " channel " << channel << ": got " << got << ", want " << want;
            }
        }
    }
    EXPECT_EQ(failures, 0U) << "dP";
    uint64_t written_past_active = 0;
    for (uint64_t i = active * planes; i < capacity * planes; ++i) written_past_active += dp[i] != kUntouched;
    EXPECT_EQ(written_past_active, 0U) << "the unfold wrote past the active values";

    // dBias: every output's dZ, whatever order the launch added them in.
    for (uint64_t channel = 0; channel < C && active > 0; ++channel) {
        if (c.epilogue == 0) {
            EXPECT_EQ(dbias[channel], kUntouched) << "dBias without a bias, channel " << channel;
            continue;
        }
        double sum = 0.0;
        double magnitude = 0.0;
        for (uint64_t t = 0; t < active; ++t) {
            sum += dz[t * C + channel];
            magnitude += std::fabs(dz[t * C + channel]);
        }
        EXPECT_NEAR(dbias[channel], sum, 1.0e-5 * magnitude + 1.0e-30) << "dBias channel " << channel;
    }

    // The same launch again: the same bits.
    Tensor gpu_dp_again = toGpu(c.input_dtype, {capacity, planes}, std::vector<float>(capacity * planes, kUntouched), stream);
    Tensor gpu_dbias_again = toGpu(DataType::FP32, {C}, std::vector<float>(C, kUntouched), stream);
    unfold.run(derivative_at, gpu_dy, gpu_offsets, operands, gpu_dp_again, gpu_dbias_again, gpu_scratch, active, c.valid_rows, stream);
    stream.synchronize();
    EXPECT_EQ(fromGpu(gpu_dbias_again, stream), dbias);
    EXPECT_EQ(fromGpu(gpu_dp_again, stream), dp);
}

}  // namespace

namespace {

// A fold that keeps its pre-activation and its unfold, whole and in chunks of chunk_taps taps (the last chunk takes what
// is left), on the same planes: the fold's outputs and the planes' gradient must be bitwise equal.
// The chunks add their taps to one running FP32 sum in the same order as the whole fold, and every chunk's unfold
// stores the same dZ. (The bias gradient is the same terms, to rounding.)
void runChunkedCase(const Case& c, uint32_t seed, uint32_t chunk_taps) {
    SCOPED_TRACE(c.name + " [in chunks of " + std::to_string(chunk_taps) + " taps]");
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    const float nan = std::numeric_limits<float>::quiet_NaN();

    const std::vector<uint64_t> offsets = makeOffsets(c.lengths, c.rows, c.max_row, rng);
    const uint64_t capacity = c.rows * c.max_row;
    const uint64_t active = offsets[c.valid_rows];
    const uint64_t C = c.channels;
    const uint32_t R = c.kernel_width;
    const uint64_t planes = R * C;
    const uint32_t chunks = (R + chunk_taps - 1) / chunk_taps, last_taps = R - (chunks - 1) * chunk_taps;

    std::vector<float> p(capacity * planes), dy(capacity * C);
    for (uint64_t i = 0; i < p.size(); ++i) p[i] = i < active * planes ? stored(c.input_dtype, uniform(rng)) : nan;
    for (uint64_t i = 0; i < dy.size(); ++i) dy[i] = i < active * C ? stored(c.output_dtype, uniform(rng)) : nan;
    std::vector<float> bias(C);
    for (float& value : bias) value = stored(c.input_dtype, uniform(rng));

    DirectConv1d::RaggedUnfoldSpec whole;
    whole.fold.input_dtype = c.input_dtype;
    whole.fold.output_dtype = c.output_dtype;
    whole.fold.offsets_dtype = c.offsets_dtype;
    whole.fold.channels = C;
    whole.fold.kernel_width = R;
    whole.fold.dilation = c.dilation;
    whole.fold.pre_padding = c.pre_padding;
    whole.fold.epilogue = c.epilogue == 0 ? Epilogue::none() : c.epilogue == 1 ? Epilogue::bias(c.input_dtype) : Epilogue::biasRelu(c.input_dtype);
    whole.fold.max_packet_elements = c.max_packet_elements;
    whole.fold.fold = true;
    whole.derivative_from = DirectConv1d::DerivativeFrom::RESULT;

    Tensor gpu_dy = toGpu(c.output_dtype, {capacity, C}, dy, stream);
    Tensor gpu_offsets = offsetsToGpu(c.offsets_dtype, offsets, c.valid_rows, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.input_dtype, {C}, bias, stream));
    const std::vector<Tensor> no_operands;
    const auto untouched = [&](DataType dtype, uint64_t columns) {
        return toGpu(dtype, {capacity, columns}, std::vector<float>(capacity * columns, kUntouched), stream);
    };
    const auto runUnfold = [&](RaggedDirectConv1dUnfold& unfold, const Tensor& y, Tensor& dp, Tensor& dbias, uint32_t first_tap) {
        unfold.setMinValuesPerLane(c.min_values_per_lane);
        const uint64_t scratch_elements = unfold.scratchElements(active);
        Tensor scratch;
        if (scratch_elements > 0) scratch = toGpu(DataType::FP32, {scratch_elements}, std::vector<float>(scratch_elements, nan), stream);
        unfold.run(y, gpu_dy, gpu_offsets, operands, dp, dbias, scratch, active, c.valid_rows, stream, first_tap);
        stream.synchronize();
    };

    // Whole.
    RaggedForwardSpec keeping = whole.fold;
    keeping.keep_preactivation = true;
    RaggedDirectConv1dForward fold(keeping, 0);
    fold.setMinValuesPerLane(c.min_values_per_lane);
    RaggedDirectConv1dUnfold unfold(whole, 0);
    Tensor gpu_p = toGpu(c.input_dtype, {capacity, planes}, p, stream);
    Tensor gpu_y = untouched(c.output_dtype, C), gpu_z = untouched(c.output_dtype, C), gpu_dp = untouched(c.input_dtype, planes);
    Tensor gpu_dbias = toGpu(DataType::FP32, {C}, std::vector<float>(C, kUntouched), stream);
    fold.runKeeping(gpu_p, gpu_offsets, operands, gpu_y, gpu_z, active, c.valid_rows, stream);
    runUnfold(unfold, gpu_y, gpu_dp, gpu_dbias, 0);
    const std::vector<float> y = fromGpu(gpu_y, stream), z = fromGpu(gpu_z, stream), dp = fromGpu(gpu_dp, stream);
    const std::vector<float> dbias = fromGpu(gpu_dbias, stream);

    // In chunks. The folds: the first starts the running sum, the ones between continue it, the last finishes.
    RaggedForwardSpec chunk = whole.fold;
    chunk.tap_chunk = true;
    chunk.kernel_width = chunk_taps;
    chunk.output_dtype = DataType::FP32;
    chunk.epilogue = Epilogue::none();
    RaggedForwardSpec continuing = chunk;
    continuing.running_sum = true;
    RaggedForwardSpec finishing = keeping;
    finishing.tap_chunk = true;
    finishing.kernel_width = last_taps;
    finishing.running_sum = chunks > 1;
    DirectConv1d::RaggedUnfoldSpec unfold_chunk = whole;
    unfold_chunk.fold.tap_chunk = true;

    Tensor chunk_y = untouched(c.output_dtype, C), chunk_z = untouched(c.output_dtype, C), sum = untouched(DataType::FP32, C);
    Tensor chunk_dbias = toGpu(DataType::FP32, {C}, std::vector<float>(C, kUntouched), stream);
    uint64_t plane_differences = 0, planes_written_past_active = 0;
    for (uint32_t j = 0; j < chunks; ++j) {
        const uint32_t first_tap = j * chunk_taps, taps = j + 1 == chunks ? last_taps : chunk_taps;
        const uint64_t chunk_planes = static_cast<uint64_t>(taps) * C;
        // The planes of this chunk's taps alone.
        std::vector<float> pc(capacity * chunk_planes, nan);
        for (uint64_t t = 0; t < active; ++t) {
            for (uint64_t i = 0; i < chunk_planes; ++i) pc[t * chunk_planes + i] = p[t * planes + first_tap * C + i];
        }
        Tensor gpu_pc = toGpu(c.input_dtype, {capacity, chunk_planes}, pc, stream);
        if (j + 1 == chunks) {
            RaggedDirectConv1dForward last(finishing, 0);
            last.setMinValuesPerLane(c.min_values_per_lane);
            last.runChunk(gpu_pc, gpu_offsets, sum, operands, chunk_y, &chunk_z, first_tap, active, c.valid_rows, stream);
        } else {
            RaggedDirectConv1dForward part(j == 0 ? chunk : continuing, 0);
            part.setMinValuesPerLane(c.min_values_per_lane);
            part.runChunk(gpu_pc, gpu_offsets, sum, no_operands, sum, nullptr, first_tap, active, c.valid_rows, stream);
        }
        stream.synchronize();

        // This chunk's unfold; the first one reduces dBias.
        unfold_chunk.fold.kernel_width = taps;
        unfold_chunk.bias_gradient = j == 0;
        RaggedDirectConv1dUnfold part(unfold_chunk, 0);
        Tensor gpu_dpc = untouched(c.input_dtype, chunk_planes);
        runUnfold(part, gpu_y, gpu_dpc, chunk_dbias, first_tap);
        const std::vector<float> dpc = fromGpu(gpu_dpc, stream);
        for (uint64_t t = 0; t < capacity; ++t) {
            for (uint64_t i = 0; i < chunk_planes; ++i) {
                const float got = dpc[t * chunk_planes + i];
                if (t >= active) {
                    planes_written_past_active += got != kUntouched;
                } else if (std::memcmp(&got, &dp[t * planes + first_tap * C + i], sizeof(float)) != 0) {
                    if (plane_differences++ < 8) {
                        ADD_FAILURE() << "dP of chunk " << j << " value " << t << " tap " << first_tap + i / C << " channel " << i % C << ": " << got
                                      << ", whole " << dp[t * planes + first_tap * C + i];
                    }
                }
            }
        }
    }
    EXPECT_EQ(plane_differences, 0U);
    EXPECT_EQ(planes_written_past_active, 0U);
    const std::vector<float> y_chunks = fromGpu(chunk_y, stream), z_chunks = fromGpu(chunk_z, stream);
    EXPECT_EQ(std::memcmp(y_chunks.data(), y.data(), y.size() * sizeof(float)), 0) << "the fold's output";
    EXPECT_EQ(std::memcmp(z_chunks.data(), z.data(), z.size() * sizeof(float)), 0) << "the fold's pre-activation";
    // The same terms; the two kernels' launches may cut the values into different lanes, so not the same order.
    const std::vector<float> dbias_chunks = fromGpu(chunk_dbias, stream);
    for (uint64_t channel = 0; channel < C; ++channel) {
        ASSERT_NEAR(dbias_chunks[channel], dbias[channel], 1.0e-3F + 1.0e-5F * std::fabs(dbias[channel])) << "dBias of channel " << channel;
    }
    if (chunks > 1) {
        const std::vector<float> running = fromGpu(sum, stream);
        uint64_t written_past_active = 0;
        for (uint64_t i = active * C; i < capacity * C; ++i) written_past_active += running[i] != kUntouched;
        EXPECT_EQ(written_past_active, 0U) << "the running sum was written past the active values";
    }
}

}  // namespace

TEST(DirectConv1dSource, PacketsFollowTheChannelCountDtypesAndKernelWidth) {
    RaggedForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 1024;
    const auto packet = [&](uint32_t r) {
        spec.kernel_width = r;
        spec.pre_padding = r - 1;
        return DirectConv1d::packetElements(spec);
    };
    // P * R stays within kPacketTapBudget (16), and a BF16 packet within 16 bytes.
    EXPECT_EQ(packet(1), 8U);
    EXPECT_EQ(packet(2), 8U);
    EXPECT_EQ(packet(3), 4U);
    EXPECT_EQ(packet(4), 4U);
    EXPECT_EQ(packet(5), 2U);
    EXPECT_EQ(packet(8), 2U);
    EXPECT_EQ(packet(9), 1U);
    EXPECT_EQ(packet(31), 1U);

    // The largest power of two dividing C.
    spec.channels = 1022;
    EXPECT_EQ(packet(4), 2U);
    spec.channels = 1000;
    EXPECT_EQ(packet(2), 8U);
    spec.channels = 5;
    EXPECT_EQ(packet(2), 1U);

    // The widest of the input and output packets stays within 16 bytes.
    spec.channels = 1024;
    spec.output_dtype = DataType::FP32;
    EXPECT_EQ(packet(2), 4U);
    spec.input_dtype = spec.filter_dtype = DataType::FP32;
    EXPECT_EQ(packet(2), 4U);
    EXPECT_EQ(packet(8), 2U);

    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    EXPECT_EQ(packet(4), 4U);
    const DirectConv1d::RaggedForwardSource source = DirectConv1d::emitRaggedForward(spec);
    EXPECT_EQ(source.packets_per_row, 256U);
    EXPECT_EQ(source.input_packet_bytes, 8U);
    EXPECT_NE(source.source.find("constexpr long long CHANNELS = 1024LL;"), std::string::npos);
    EXPECT_NE(source.source.find("#include \"thor/Rounding.h\""), std::string::npos);
    EXPECT_EQ(source.source.find("cuda_fp16.h"), std::string::npos) << "a BF16 kernel does not parse the FP16 header";
    EXPECT_NE(source.source.find("thor::rounding::toBf16x2(r_0, r_1)"), std::string::npos) << "16-bit outputs convert in pairs";

    spec.max_packet_elements = 2;
    EXPECT_EQ(DirectConv1d::packetElements(spec), 2U);
    spec.max_packet_elements = 1;
    EXPECT_EQ(DirectConv1d::packetElements(spec), 1U);
    EXPECT_EQ(DirectConv1d::emitRaggedForward(spec).source.find("toBf16x2"), std::string::npos) << "one element is no pair";
}

size_t occurrences(const std::string& text, const std::string& what) {
    size_t count = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++count;
    return count;
}

TEST(DirectConv1dSource, WindowTapsLoadOnePacketPerValue) {
    RaggedForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 1024;
    spec.kernel_width = 4;
    spec.pre_padding = 3;
    const std::string load = "*reinterpret_cast<const unsigned long long*>(x_packet + ";  // packets of 4 BF16

    // Gather: R loads on the path inside a row, R guarded loads at a row's edges.
    const std::string gather = DirectConv1d::emitRaggedForward(spec).source;
    EXPECT_EQ(occurrences(gather, load), 8U);

    // Window: R - 1 loads where a lane or a row starts (once issued together, once checked tap by tap), then one
    // load in each of the R unrolled phases.
    spec.taps = Taps::WINDOW;
    ASSERT_TRUE(DirectConv1d::windowTapsApply(spec));
    const std::string window = DirectConv1d::emitRaggedForward(spec).source;
    EXPECT_EQ(occurrences(window, load), 3U + 3U + 4U);
    EXPECT_EQ(occurrences(window, "if (t >= run_end) break;"), 4U);
    // Addresses step with t: the only product is the lane's first address.
    EXPECT_EQ(occurrences(gather, "* CHANNELS"), 1U);
    EXPECT_EQ(occurrences(window, "* CHANNELS"), 1U);
    EXPECT_EQ(occurrences(window, "at += CHANNELS;"), 4U);
    // Phase 1's taps, oldest to newest, are slots 1, 2, 3, 0: nothing is moved between slots.
    EXPECT_NE(window.find("float acc_0 = w0_0 * s1_0;"), std::string::npos);
    EXPECT_NE(window.find("acc_0 = fmaf(w3_0, s0_0, acc_0);"), std::string::npos);
    EXPECT_EQ(window.find("s0_0 = s1_0"), std::string::npos);
}

TEST(DirectConv1dSource, SeveralValuesPerPassLoadTheirPacketsTogether) {
    RaggedForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 512;
    spec.kernel_width = 31;
    spec.pre_padding = 15;
    spec.taps = Taps::WINDOW;
    EXPECT_EQ(DirectConv1d::emitRaggedForward(spec).window_slots, 31U);
    EXPECT_EQ(DirectConv1d::emitRaggedForward(spec).values_per_step, 1U);

    // 31 taps, 4 values per pass: a window of 36 slots (30 taps kept, 4 new, rounded up to a multiple of 4), 9 passes.
    spec.values_per_step = 4;
    const DirectConv1d::RaggedForwardSource emitted = DirectConv1d::emitRaggedForward(spec);
    const std::string& source = emitted.source;
    EXPECT_EQ(emitted.packet_elements, 1U);
    EXPECT_EQ(emitted.values_per_step, 4U);
    EXPECT_EQ(emitted.window_slots, 36U);
    EXPECT_NE(source.find("float s35_0 = 0.0f;"), std::string::npos);
    EXPECT_EQ(source.find("s36_0"), std::string::npos);
    // 30 loads where a lane or a row starts (once together, once checked), then per pass 4 together and 4 checked.
    EXPECT_EQ(occurrences(source, "*(x_packet + (at + ("), 30U + 30U + 9U * 8U);
    EXPECT_EQ(occurrences(source, "if (t + 18LL < row_end) {"), 9U);  // the newest tap of the pass's last value: t + 3 + 15
    EXPECT_EQ(occurrences(source, "t += 4LL;"), 9U);
    EXPECT_EQ(occurrences(source, "at += 2048LL;"), 9U);
    EXPECT_EQ(occurrences(source, "if (t >= run_end) break;"), 9U);
    EXPECT_EQ(occurrences(source, "if (t + 3LL < run_end) {"), 9U);  // a value past the run is not stored
    // The lane's first address, and the one after a pass that stepped past a run's end.
    EXPECT_EQ(occurrences(source, "* CHANNELS"), 2U);
    // The first pass: the four sums side by side; the new packets are decoded only when tap 27 needs the first.
    const size_t last_old = source.find("a3_0 = fmaf(w26_0, s29_0, a3_0);");
    const size_t decoded = source.find("s30_0 = __bfloat162float(n0);");
    const size_t first_new = source.find("a0_0 = fmaf(w27_0, s27_0, a0_0);");
    ASSERT_NE(last_old, std::string::npos);
    ASSERT_NE(decoded, std::string::npos);
    ASSERT_NE(first_new, std::string::npos);
    EXPECT_LT(source.find("n3 = *(x_packet + (at + ("), source.find("float a0_0 = w0_0 * s0_0;"));
    EXPECT_LT(last_old, decoded);
    EXPECT_LT(decoded, first_new);
    // The second pass starts four slots on; the last one wraps.
    EXPECT_NE(source.find("float a0_0 = w0_0 * s4_0;"), std::string::npos);
    EXPECT_NE(source.find("a3_0 = fmaf(w30_0, s29_0, a3_0);"), std::string::npos);  // base 32: slot (32 + 3 + 30) % 36

    spec.values_per_step = 3;
    EXPECT_THROW(DirectConv1d::validate(spec), std::invalid_argument);
    spec.values_per_step = 32;
    EXPECT_THROW(DirectConv1d::validate(spec), std::invalid_argument);
    // 16 values per pass: 46 slots needed, 48 kept, 3 passes.
    spec.values_per_step = 16;
    EXPECT_EQ(DirectConv1d::emitRaggedForward(spec).window_slots, 48U);
    EXPECT_EQ(occurrences(DirectConv1d::emitRaggedForward(spec).source, "t += 16LL;"), 3U);
    spec.values_per_step = 2;
    spec.taps = Taps::GATHER;
    EXPECT_THROW(DirectConv1d::validate(spec), std::invalid_argument);
}

TEST(DirectConv1dSource, ValuesPerPassFollowTheMeasuredRule) {
    DirectConv1d::RaggedBackwardSpec spec;
    RaggedForwardSpec& forward = spec.forward;
    forward.input_dtype = forward.filter_dtype = forward.output_dtype = DataType::BF16;
    forward.channels = 1024;
    const auto set = [&](uint32_t kernel_width, Taps taps, bool dx, bool dw) {
        forward.kernel_width = kernel_width;
        forward.pre_padding = kernel_width - 1;
        forward.taps = taps;
        spec.input_gradient = dx;
        spec.filter_gradient = dw;
    };
    // Forward: 4 up to 8 taps, 8 above; gather taps take one value per pass.
    set(4, Taps::WINDOW, true, true);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(forward), 4U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec), 4U);
    set(8, Taps::WINDOW, true, true);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(forward), 4U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec), 4U);
    set(31, Taps::WINDOW, true, true);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(forward), 8U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec), 16U);  // the backward: 16 above 16 taps
    set(16, Taps::WINDOW, true, true);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec), 8U);
    set(17, Taps::WINDOW, true, true);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec), 16U);
    set(4, Taps::GATHER, true, true);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(forward), 1U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec), 1U);
    // Backward without dX: 2 up to 4 taps, 8 from 5. Without dW: as with both.
    set(4, Taps::WINDOW, false, true);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec), 2U);
    set(5, Taps::WINDOW, false, true);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec), 8U);
    set(31, Taps::WINDOW, false, true);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec), 16U);
    set(4, Taps::WINDOW, true, false);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec), 4U);
    // What the rule picks is a kernel the generator makes.
    set(31, Taps::WINDOW, true, true);
    forward.epilogue = Epilogue::biasRelu(DataType::BF16);
    forward.values_per_step = DirectConv1d::preferredValuesPerStep(spec);
    EXPECT_EQ(DirectConv1d::emitRaggedBackward(spec).window_slots, 48U);
}

TEST(DirectConv1dSource, PreferredTapsFollowTheMeasuredRule) {
    RaggedForwardSpec spec;
    spec.channels = 1024;
    for (uint32_t r : {1U, 2U, 3U}) {
        spec.kernel_width = r;
        EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::GATHER) << r;
    }
    for (uint32_t r : {4U, 5U, 7U, 8U, 9U, 22U}) {
        spec.kernel_width = r;
        EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::WINDOW) << r;
    }
    for (uint32_t r : {23U, 64U, 96U}) {
        spec.kernel_width = r;
        EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::WALK) << r;
    }
    spec.kernel_width = 97;
    EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::GATHER) << "past the widest filter walk taps take";
    // Window taps do not cover a dilation.
    spec.dilation = 2;
    spec.kernel_width = 6;
    EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::GATHER);
    spec.kernel_width = 7;
    EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::WALK);
    // A large one leaves walk taps few lanes: from more taps.
    spec.dilation = DirectConv1d::kWalkSmallDilation + 1;
    spec.kernel_width = 14;
    EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::GATHER);
    spec.kernel_width = 15;
    EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::WALK);
    spec.dilation = 2;
    spec.kernel_width = 7;
    // The backward holds its taps, two windows and the sums to 31 taps, and in FP32 with a derivative to 39.
    DirectConv1d::RaggedBackwardSpec backward;
    backward.forward = spec;
    EXPECT_EQ(DirectConv1d::preferredTaps(backward), Taps::WALK);
    backward.forward.kernel_width = 6;
    EXPECT_EQ(DirectConv1d::preferredTaps(backward), Taps::GATHER);
    backward.forward.dilation = 1;
    backward.forward.kernel_width = 31;
    EXPECT_EQ(DirectConv1d::preferredTaps(backward), Taps::WINDOW);
    backward.forward.kernel_width = 32;
    EXPECT_EQ(DirectConv1d::preferredTaps(backward), Taps::WALK);
    backward.forward.epilogue = Epilogue::biasRelu(DataType::FP32);
    EXPECT_EQ(DirectConv1d::preferredTaps(backward), Taps::WINDOW);
    backward.forward.kernel_width = 40;
    EXPECT_EQ(DirectConv1d::preferredTaps(backward), Taps::WALK);
    backward.forward.kernel_width = 32;
    backward.forward.output_dtype = DataType::BF16;
    EXPECT_EQ(DirectConv1d::preferredTaps(backward), Taps::WALK);
    backward.forward.kernel_width = 31;
    EXPECT_EQ(DirectConv1d::preferredTaps(backward), Taps::WINDOW);
    // Without a derivative it has no dZ to store, and in 16 bits walks from fewer taps.
    backward.forward.epilogue = {};
    EXPECT_EQ(DirectConv1d::preferredTaps(backward), Taps::WALK);
    backward.forward.kernel_width = 15;
    EXPECT_EQ(DirectConv1d::preferredTaps(backward), Taps::WALK);
    backward.forward.kernel_width = 14;
    EXPECT_EQ(DirectConv1d::preferredTaps(backward), Taps::WINDOW);

    // Few channels: whole warps per lane would leave more than a quarter of the threads idle.
    spec.dilation = 1;
    spec.kernel_width = 8;
    spec.channels = 40;  // 20 strands in a 32-thread lane
    EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::GATHER);
    spec.channels = 48;  // 24 of 32
    EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::WINDOW);
    spec.channels = 1000;  // 500 of 512
    EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::WINDOW);
}

TEST(DirectConv1dSource, WindowLanesTakeWholeWarps) {
    RaggedForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 1000;
    spec.kernel_width = 8;
    spec.pre_padding = 7;

    // Gather: a lane is exactly its strands.
    const DirectConv1d::RaggedForwardSource gather = DirectConv1d::emitRaggedForward(spec);
    EXPECT_EQ(gather.packets_per_row, 500U);
    EXPECT_EQ(gather.lane_slots, 500U);
    EXPECT_EQ(gather.source.find("if (slot >= PACKETS_PER_ROW) return;"), std::string::npos);

    // Window: 500 strands in 512 threads, so no warp holds two lanes; the 12 spare threads return at once.
    spec.taps = Taps::WINDOW;
    const DirectConv1d::RaggedForwardSource window = DirectConv1d::emitRaggedForward(spec);
    EXPECT_EQ(window.packets_per_row, 500U);
    EXPECT_EQ(window.lane_slots, 512U);
    EXPECT_EQ(DirectConv1d::laneSlots(spec), 512U);
    EXPECT_NE(window.source.find("constexpr unsigned long long LANE_SLOTS = 512ULL;"), std::string::npos);
    EXPECT_NE(window.source.find("if (slot >= PACKETS_PER_ROW) return;"), std::string::npos);

    // Already whole warps: nothing idles.
    spec.channels = 1024;
    const DirectConv1d::RaggedForwardSource aligned = DirectConv1d::emitRaggedForward(spec);
    EXPECT_EQ(aligned.lane_slots, aligned.packets_per_row);
    EXPECT_EQ(aligned.source.find("if (slot >= PACKETS_PER_ROW) return;"), std::string::npos);
}

TEST(DirectConv1dSource, RejectsSpecsTheKernelDoesNotCover) {
    RaggedForwardSpec spec;
    spec.channels = 8;
    spec.kernel_width = 3;
    spec.pre_padding = 2;
    EXPECT_NO_THROW(DirectConv1d::validate(spec));

    RaggedForwardSpec bad = spec;
    bad.channels = 0;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.kernel_width = 0;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.kernel_width = DirectConv1d::kMaxWideKernelWidth + 1;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    // Past the taps a strand holds the kernel is the wide form: gather taps, and the only one that reads its filter
    // reversed or takes value operands.
    RaggedForwardSpec wide = spec;
    wide.kernel_width = DirectConv1d::kMaxKernelWidth + 1;
    wide.pre_padding = DirectConv1d::kMaxKernelWidth;
    EXPECT_NO_THROW(DirectConv1d::validate(wide));
    EXPECT_TRUE(DirectConv1d::isWide(wide));
    EXPECT_FALSE(DirectConv1d::isWide(spec));
    EXPECT_FALSE(DirectConv1d::windowTapsApply(wide));
    // Walk taps to the widest filter they take, the wide form past it.
    EXPECT_EQ(DirectConv1d::preferredTaps(wide), Taps::WALK);
    RaggedForwardSpec walk = wide;
    walk.taps = Taps::WALK;
    walk.kernel_width = DirectConv1d::kMaxChannelsLastKernelWidth;
    walk.reversed_filter = true;
    walk.epilogue.value_operands = {DataType::BF16};
    walk.values_per_step = 16;
    walk.dilation = 3;
    EXPECT_NO_THROW(DirectConv1d::validate(walk));
    EXPECT_FALSE(DirectConv1d::isWide(walk));
    EXPECT_EQ(DirectConv1d::preferredTaps(walk), Taps::WALK);
    walk.kernel_width = DirectConv1d::kMaxChannelsLastKernelWidth + 1;
    EXPECT_EQ(DirectConv1d::preferredTaps(walk), Taps::GATHER);
    EXPECT_THROW(DirectConv1d::validate(walk), std::invalid_argument);
    walk.kernel_width = 16;
    walk.fold = true;
    EXPECT_THROW(DirectConv1d::validate(walk), std::invalid_argument);
    wide.reversed_filter = true;
    wide.epilogue.value_operands = {DataType::BF16};
    EXPECT_NO_THROW(DirectConv1d::validate(wide));
    wide.taps = Taps::WINDOW;
    EXPECT_THROW(DirectConv1d::validate(wide), std::invalid_argument);
    wide.taps = Taps::GATHER;
    wide.kernel_width = DirectConv1d::kMaxWideKernelWidth;
    EXPECT_NO_THROW(DirectConv1d::validate(wide));
    bad = spec;
    bad.reversed_filter = true;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.epilogue.value_operands = {DataType::FP32};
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
    bad.offsets_dtype = DataType::INT32;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.max_packet_elements = 3;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.max_packet_elements = 16;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);

    // A fold holds no filter taps: its filters go on to kMaxFoldKernelWidth.
    RaggedForwardSpec fold = spec;
    fold.fold = true;
    fold.kernel_width = DirectConv1d::kMaxKernelWidth + 1;
    EXPECT_NO_THROW(DirectConv1d::validate(fold));
    EXPECT_FALSE(DirectConv1d::isWide(fold));
    fold.kernel_width = DirectConv1d::kMaxFoldKernelWidth;
    EXPECT_NO_THROW(DirectConv1d::validate(fold));
    fold.kernel_width = DirectConv1d::kMaxFoldKernelWidth + 1;
    EXPECT_THROW(DirectConv1d::validate(fold), std::invalid_argument);
    // Its planes of one value are offsets in the source: at most 2^31 elements.
    fold.kernel_width = DirectConv1d::kMaxFoldKernelWidth;
    fold.channels = 1ULL << 20;
    EXPECT_THROW(DirectConv1d::validate(fold), std::invalid_argument);

    // Window taps: dilation 1 and at least two taps.
    RaggedForwardSpec window = spec;
    window.taps = Taps::WINDOW;
    EXPECT_NO_THROW(DirectConv1d::validate(window));
    bad = window;
    bad.dilation = 2;
    bad.pre_padding = 4;
    EXPECT_FALSE(DirectConv1d::windowTapsApply(bad));
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = window;
    bad.kernel_width = 1;
    bad.pre_padding = 0;
    EXPECT_FALSE(DirectConv1d::windowTapsApply(bad));
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
}

// The register trim's setting, its model of an SM's register file, the cap it gives a kernel and which second module
// it keeps (DirectConv1d.h; no device): a reach of 16 registers unless set, 0 turns it off, the second link's cap is
// the most registers within reach that the model holds more blocks of, for a kernel the device and the model agree
// on, and the second module stays where the device holds more blocks of it and it took no stack to speak of.
TEST(DirectConv1d, TheRegisterTrimCapsAKernelWithinReachOfAStepAndKeepsASecondModuleThatDidNotSpill) {
    EXPECT_EQ(parseDirectConvRegisterTrim(nullptr), kDirectConvRegisterTrimReach);
    EXPECT_EQ(parseDirectConvRegisterTrim(""), kDirectConvRegisterTrimReach);
    static_assert(kDirectConvRegisterTrimReach == 16 && kDirectConvRegisterTrimReach <= kDirectConvRegisterTrimMaxReach);
    EXPECT_EQ(parseDirectConvRegisterTrim("0"), 0U);
    EXPECT_EQ(parseDirectConvRegisterTrim("2"), 2U);
    EXPECT_EQ(parseDirectConvRegisterTrim("7"), 7U);
    EXPECT_EQ(parseDirectConvRegisterTrim("9"), 9U);
    EXPECT_EQ(parseDirectConvRegisterTrim("10"), 10U);
    EXPECT_EQ(parseDirectConvRegisterTrim("16"), 16U);
    for (const char* bad : {"17", "19", "20", "-1", "100", "two", " 2", "2 ", "07", "1 ", "1x", "016"}) {
        SCOPED_TRACE(bad);
        EXPECT_THROW((void)parseDirectConvRegisterTrim(bad), std::invalid_argument);
    }

    // The RTX 5090's register file, and what that device said of zip 2316's kernels in blocks of 32 threads: registers
    // a thread, blocks an SM. At 80 registers or fewer it held 24 of every kernel, its most, where the registers
    // allow as many or more.
    constexpr DirectConvRegisterFile file{65536, 32};
    constexpr uint32_t kWarp = 32;
    const std::vector<std::pair<uint32_t, uint32_t>> measured = {
        {82, 20},  {90, 20},  {94, 20},  {96, 20},  {98, 16},  {100, 16}, {107, 16}, {109, 16}, {110, 16}, {111, 16},
        {114, 16}, {115, 16}, {150, 12}, {153, 12}, {157, 12}, {159, 12}, {161, 12}, {163, 12}, {165, 12}, {168, 12},
        {170, 8},  {172, 8},  {174, 8},  {182, 8},  {194, 8},  {198, 8},  {201, 8},  {220, 8},  {226, 8},  {229, 8}};
    for (const auto& [registers, blocks] : measured)
        EXPECT_EQ(directConvBlocksByRegisters(file, registers, kWarp), blocks) << registers << " registers";
    for (uint32_t registers : {48U, 51U, 56U, 60U, 62U, 64U, 67U, 71U, 72U, 76U, 78U, 80U})
        EXPECT_GE(directConvBlocksByRegisters(file, registers, kWarp), 24U) << registers << " registers";
    static_assert(directConvBlocksByRegisters(file, 80, kWarp) == 24);
    static_assert(directConvBlocksByRegisters(file, 81, kWarp) == 20);
    static_assert(directConvBlocksByRegisters(file, 72, kWarp) == 28);
    // A block of two warps takes two warps' registers, and one of 33 threads is one of two warps.
    static_assert(directConvBlocksByRegisters(file, 82, 64) == 10);
    static_assert(directConvBlocksByRegisters(file, 82, 33) == 10);
    // Nothing to divide by: no blocks, and no second link from it.
    static_assert(directConvBlocksByRegisters(file, 0, kWarp) == 0);
    static_assert(directConvBlocksByRegisters(file, 82, 0) == 0);
    static_assert(directConvBlocksByRegisters(DirectConvRegisterFile{}, 82, kWarp) == 0);
    static_assert(directConvRegisterTrimTarget(DirectConvRegisterFile{}, 82, kWarp, 20, 0, 7) == 0);
    for (uint32_t registers = 1; registers < 255; ++registers)
        EXPECT_GE(directConvBlocksByRegisters(file, registers, kWarp), directConvBlocksByRegisters(file, registers + 1, kWarp));

    // GELU's BF16 forward of 8 a group, 82 registers and 20 blocks where 80 hold 24: reached from 2.
    static_assert(directConvRegisterTrimTarget(file, 82, kWarp, 20, 0, 2) == 80);
    static_assert(directConvRegisterTrimTarget(file, 82, kWarp, 20, 0, 16) == 80);
    static_assert(directConvRegisterTrimTarget(file, 82, kWarp, 20, 0, 1) == 0);
    static_assert(directConvRegisterTrimTarget(file, 82, kWarp, 20, 0, 0) == 0);
    // The FP32 kernels zip 2316's run kept: the forwards of 8 a group at 96, the 7 tap forward's part and gradient at 168.
    static_assert(directConvRegisterTrimTarget(file, 98, kWarp, 16, 0, 7) == 96);
    static_assert(directConvRegisterTrimTarget(file, 100, kWarp, 16, 0, 7) == 96);
    static_assert(directConvRegisterTrimTarget(file, 170, kWarp, 8, 0, 7) == 168);
    static_assert(directConvRegisterTrimTarget(file, 172, kWarp, 8, 0, 7) == 168);
    static_assert(directConvRegisterTrimTarget(file, 174, kWarp, 8, 0, 6) == 168);
    static_assert(directConvRegisterTrimTarget(file, 174, kWarp, 8, 0, 5) == 0);
    // Further from a step than 7: the FP32 forward of 94 registers (80 is 14 below) and the BF16 7 tap forward's
    // 4 tap part of 182 (168 is 14 below) take a longer reach, and the 3 tap part of 157 is 29 above 128.
    static_assert(directConvRegisterTrimTarget(file, 94, kWarp, 20, 0, 7) == 0);
    static_assert(directConvRegisterTrimTarget(file, 94, kWarp, 20, 0, 13) == 0);
    static_assert(directConvRegisterTrimTarget(file, 94, kWarp, 20, 0, 14) == 80);
    static_assert(directConvRegisterTrimTarget(file, 182, kWarp, 8, 0, 7) == 0);
    static_assert(directConvRegisterTrimTarget(file, 182, kWarp, 8, 0, 16) == 168);
    static_assert(directConvRegisterTrimTarget(file, 157, kWarp, 12, 0, 16) == 0);
    // A kernel the registers do not limit is linked once: Swish's forward of 4 a group, 51 registers and 24 blocks
    // where the registers allow 36.
    static_assert(directConvRegisterTrimTarget(file, 51, kWarp, 24, 0, 16) == 0);
    // The gradient's finish, 40 registers in blocks of 256 threads: 6 blocks by its registers and 6 by the SM's 1536
    // threads, which no fewer registers get past.
    static_assert(directConvBlocksByRegisters(file, 40, 256) == 6);
    static_assert(directConvRegisterTrimTarget(file, 40, 256, 6, 0, 16) == 32);
    static_assert(directConvRegisterTrimTarget(file, 40, 256, 6, 6, 16) == 0);
    // So is one the device holds more of than the model: the model is not that device's.
    static_assert(directConvRegisterTrimTarget(file, 82, kWarp, 22, 0, 16) == 0);
    // 78 registers hold 24 blocks by the model and by the device. Without the device's limit of 24 that looks like a
    // kernel 72 registers would help; with it, it is one already at the most, and the limit does not stop a kernel
    // below it.
    static_assert(directConvRegisterTrimTarget(file, 78, kWarp, 24, 0, 7) == 72);
    static_assert(directConvRegisterTrimTarget(file, 78, kWarp, 24, 24, 7) == 0);
    static_assert(directConvRegisterTrimTarget(file, 78, kWarp, 24, 48, 7) == 72);
    static_assert(directConvRegisterTrimTarget(file, 82, kWarp, 20, 24, 7) == 80);

    // Every count and reach: a cap is below the kernel's registers by no more than the reach, holds more blocks by the
    // model, and is the most registers that does; no cap means no count within reach holds more.
    for (uint32_t registers = 1; registers <= 255; ++registers) {
        const uint32_t now = directConvBlocksByRegisters(file, registers, kWarp);
        for (uint32_t reach = 0; reach <= kDirectConvRegisterTrimMaxReach; ++reach) {
            const uint32_t cap = directConvRegisterTrimTarget(file, registers, kWarp, now, 0, reach);
            const uint32_t lowest = registers > reach ? registers - reach : 1;
            if (cap == 0) {
                for (uint32_t fewer = lowest; fewer < registers; ++fewer)
                    EXPECT_EQ(directConvBlocksByRegisters(file, fewer, kWarp), now) << registers << " registers, reach " << reach;
                continue;
            }
            EXPECT_LT(cap, registers) << registers << " registers, reach " << reach;
            EXPECT_GE(cap, lowest) << registers << " registers, reach " << reach;
            EXPECT_GT(directConvBlocksByRegisters(file, cap, kWarp), now) << registers << " registers, reach " << reach;
            for (uint32_t between = cap + 1; between < registers; ++between)
                EXPECT_EQ(directConvBlocksByRegisters(file, between, kWarp), now) << registers << " registers, reach " << reach;
            // The same kernel at the device's limit, or held to other blocks than the model's, is left alone.
            EXPECT_EQ(directConvRegisterTrimTarget(file, registers, kWarp, now, now, reach), 0U);
            EXPECT_EQ(directConvRegisterTrimTarget(file, registers, kWarp, now + 1, 0, reach), 0U);
        }
    }

    // Which second module stays, on what zip 2317's run made of its 17 at a reach of 16 (blocks an SM before and
    // after, stack bytes after; none had stack before). More blocks and no stack, or 8 bytes: kept.
    static_assert(directConvRegisterTrimKeeps(8, 12, 0, 0));    // the 7 tap forwards' parts, 170 ... 182 registers to 161 ... 167
    static_assert(directConvRegisterTrimKeeps(16, 20, 0, 0));   // the FP32 forwards of 8 a group, 98 and 100 to 90
    static_assert(directConvRegisterTrimKeeps(20, 24, 0, 8));   // GELU's BF16 forward of 8 a group, 82 to 80
    static_assert(directConvRegisterTrimKeeps(16, 20, 0, 8));   // the BF16 gradient kernels of 8 a group, 107 ... 111 to 96
    // The FP32 gradient kernel of 110 registers held to 96: 20 blocks for 16 and 72 bytes of stack, and a backward
    // 11 to 14% slower. Not kept.
    static_assert(!directConvRegisterTrimKeeps(16, 20, 0, 72));
    // The line: 16 bytes more than the first module's, which may have stack of its own.
    static_assert(directConvRegisterTrimKeeps(16, 20, 0, kDirectConvRegisterTrimStackBytes));
    static_assert(!directConvRegisterTrimKeeps(16, 20, 0, kDirectConvRegisterTrimStackBytes + 1));
    static_assert(directConvRegisterTrimKeeps(16, 20, 24, 40));
    static_assert(!directConvRegisterTrimKeeps(16, 20, 24, 48));
    // No more blocks, whatever the stack: the first stays (and so where the device holds none of the second).
    static_assert(!directConvRegisterTrimKeeps(16, 16, 0, 0));
    static_assert(!directConvRegisterTrimKeeps(16, 12, 8, 0));
    static_assert(!directConvRegisterTrimKeeps(16, 0, 0, 0));

    // What a test sets is what the kernels read, and the environment's again after.
    const uint32_t environment = directConvRegisterTrim();
    {
        const ScopedDirectConvRegisterTrimForTests scoped(3);
        EXPECT_EQ(directConvRegisterTrim(), 3U);
    }
    EXPECT_EQ(directConvRegisterTrim(), environment);
    {
        const ScopedDirectConvRegisterTrimForTests off(0);
        EXPECT_EQ(directConvRegisterTrim(), 0U);
    }
    EXPECT_EQ(directConvRegisterTrim(), environment);
    EXPECT_THROW(setDirectConvRegisterTrimForTests(17U), std::invalid_argument);
    EXPECT_EQ(directConvRegisterTrim(), environment);
}

TEST(DirectConv1d, RaggedForwardMatchesReferenceAcrossDtypesAndGeometries) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, F16 = DataType::FP16;
    const DataType U32 = DataType::UINT32, U64 = DataType::UINT64;
    const std::vector<Case> cases = {
        // name, in, filter, out, offsets, C, R, d, pre, epilogue, lengths, rows, max_row, valid_rows, min lane
        {"fp32 causal r4", F32, F32, F32, U32, 64, 4, 1, causal(4, 1), 0, Lengths::UNIFORM, 9, 40, 9, 16},
        {"bf16 causal r4 bias relu", B16, B16, B16, U32, 64, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"fp16 causal r3 bias", F16, F16, F16, U64, 48, 3, 1, causal(3, 1), 1, Lengths::UNIFORM, 9, 40, 9, 16},
        {"fp32 same r3", F32, F32, F32, U32, 16, 3, 1, same(3, 1), 0, Lengths::UNIFORM, 7, 33, 7, 4},
        {"bf16 same r4 (even kernel)", B16, B16, B16, U32, 24, 4, 1, same(4, 1), 2, Lengths::UNIFORM, 7, 33, 7, 4},
        {"bf16 no pre padding r5", B16, B16, B16, U32, 8, 5, 1, 0, 0, Lengths::UNIFORM, 7, 33, 7, 4},
        {"fp32 dilation 7", F32, F32, F32, U32, 12, 3, 7, causal(3, 7), 1, Lengths::UNIFORM, 6, 50, 6, 8},
        {"bf16 dilation 2 same", B16, B16, B16, U64, 40, 5, 2, same(5, 2), 2, Lengths::UNIFORM, 6, 50, 6, 8},
        {"fp32 r1", F32, F32, F32, U32, 20, 1, 1, 0, 2, Lengths::UNIFORM, 5, 20, 5, 16},
        {"bf16 r9 (one channel per thread)", B16, B16, B16, U32, 32, 9, 1, causal(9, 1), 1, Lengths::UNIFORM, 5, 30, 5, 16},
        {"fp16 r16", F16, F16, F16, U32, 16, 16, 1, causal(16, 1), 0, Lengths::UNIFORM, 5, 30, 5, 16},
        {"bf16 one channel", B16, B16, B16, U32, 1, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"bf16 five channels", B16, B16, B16, U32, 5, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"bf16 six channels", B16, B16, B16, U32, 6, 4, 1, causal(4, 1), 1, Lengths::UNIFORM, 9, 40, 9, 16},
        {"fp32 hundred channels", F32, F32, F32, U32, 100, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"bf16 values, fp16 filter, fp32 output", B16, F16, F32, U32, 64, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"fp32 values, bf16 output", F32, F32, B16, U32, 64, 3, 1, same(3, 1), 1, Lengths::UNIFORM, 9, 40, 9, 16},
        {"mostly empty rows", B16, B16, B16, U32, 16, 4, 1, causal(4, 1), 2, Lengths::MOSTLY_EMPTY, 40, 12, 40, 1},
        {"rows shorter than the kernel", F32, F32, F32, U32, 16, 8, 1, causal(8, 1), 1, Lengths::SHORT, 60, 9, 60, 1},
        {"rows shorter than the kernel, same", B16, B16, B16, U32, 16, 7, 2, same(7, 2), 0, Lengths::SHORT, 60, 9, 60, 2},
        {"partial batch", B16, B16, B16, U32, 32, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 12, 30, 5, 16},
        {"partial batch, one row", F32, F32, F32, U64, 32, 3, 1, same(3, 1), 0, Lengths::FULL, 12, 30, 1, 16},
        {"lanes of one value", B16, B16, B16, U32, 16, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 9, 40, 9, 1},
        {"one long lane", B16, B16, B16, U32, 16, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 9, 40, 9, 100000},
        {"bf16 r2", B16, B16, B16, U32, 16, 2, 1, causal(2, 1), 1, Lengths::UNIFORM, 9, 40, 9, 4},
        {"bf16 r31 same", B16, B16, B16, U32, 8, 31, 1, same(31, 1), 2, Lengths::UNIFORM, 6, 90, 6, 4},
        {"fp32 r31 causal, rows shorter than the kernel", F32, F32, F32, U32, 4, 31, 1, causal(31, 1), 0, Lengths::UNIFORM, 12, 20, 12, 4},
        {"fp16 r64, one channel", F16, F16, F16, U32, 1, 64, 1, same(64, 1), 1, Lengths::UNIFORM, 4, 150, 4, 4},
        {"bf16 r5 pre padding 1", B16, B16, B16, U32, 16, 5, 1, 1, 2, Lengths::UNIFORM, 9, 40, 9, 3},
        {"bf16 packets capped at 2", B16, B16, B16, U32, 64, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 9, 40, 9, 4, 1.0, 2},
        {"fp32 packets capped at 1", F32, F32, F32, U32, 64, 3, 1, same(3, 1), 1, Lengths::UNIFORM, 9, 40, 9, 4, 1.0, 1},
        {"lanes of seven values over long rows", B16, B16, B16, U32, 16, 4, 1, causal(4, 1), 2, Lengths::FULL, 3, 200, 3, 7},
        {"the launch's own lane rule", B16, B16, B16, U32, 64, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 8, 128, 8, 0},
        {"bf16 r8 (packets of 2)", B16, B16, B16, U32, 32, 8, 1, causal(8, 1), 2, Lengths::UNIFORM, 9, 40, 9, 4},
        {"fp32 r5 same", F32, F32, F32, U32, 16, 5, 1, same(5, 1), 1, Lengths::UNIFORM, 9, 40, 9, 4},
        {"fp32 r6 dilation 3", F32, F32, F32, U32, 12, 6, 3, causal(6, 3), 1, Lengths::UNIFORM, 6, 60, 6, 4},
        {"bf16 r2 (packets of 8)", B16, B16, B16, U32, 64, 2, 1, causal(2, 1), 2, Lengths::UNIFORM, 9, 40, 9, 4},
        {"bf16 C 1000 r4 (channels not a power of two)", B16, B16, B16, U32, 1000, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 6, 40, 6, 0},
    };
    uint32_t seed = 1814;
    for (const Case& c : cases) runCase(c, seed++);
}

TEST(DirectConv1d, RaggedForwardMatchesReferenceOnLargeLaunches) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16;
    const DataType U32 = DataType::UINT32;
    const std::vector<Case> cases = {
        // Many blocks, lanes sized by the resident grid.
        {"bf16 C 1024 r4", B16, B16, B16, U32, 1024, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 16, 512, 16, 16},
        {"fp32 C 1024 r4 full rows", F32, F32, F32, U32, 1024, 4, 1, causal(4, 1), 2, Lengths::FULL, 8, 384, 8, 16},
        {"bf16 C 4096 r4", B16, B16, B16, U32, 4096, 4, 1, causal(4, 1), 0, Lengths::UNIFORM, 4, 256, 4, 16},
        // A grid far below the resident one: lanes much longer than the minimum, rows crossed inside lanes.
        {"bf16 C 256 r3 d28, small grid", B16, B16, B16, U32, 256, 3, 28, causal(3, 28), 2, Lengths::UNIFORM, 64, 200, 64, 16, 0.01},
        // Fewer strand slots than one row has packets: one lane, more blocks than the budget.
        {"bf16 C 1022 (packets of 2), tiny grid", B16, B16, B16, U32, 1022, 4, 1, causal(4, 1), 1, Lengths::UNIFORM, 8, 64, 8, 16, 0.001},
        // More lanes than values per lane.
        {"fp32 C 8, many short rows", F32, F32, F32, U32, 8, 4, 1, same(4, 1), 2, Lengths::SHORT, 20000, 3, 20000, 16},
        // Window lanes padded to whole warps: 500 strands in 512 threads, 5 in 32, rows crossed inside lanes.
        {"bf16 C 1000 r8", B16, B16, B16, U32, 1000, 8, 1, causal(8, 1), 2, Lengths::UNIFORM, 12, 60, 12, 0},
        {"fp32 C 1022 r4 same, lanes of 40", F32, F32, F32, U32, 1022, 4, 1, same(4, 1), 1, Lengths::UNIFORM, 12, 60, 12, 40},
        {"bf16 C 5 r31, many short rows", B16, B16, B16, U32, 5, 31, 1, same(31, 1), 2, Lengths::SHORT, 3000, 3, 3000, 16},
        // A long kernel (one channel per thread) and an 8-tap one (two).
        {"bf16 C 512 r31 same", B16, B16, B16, U32, 512, 31, 1, same(31, 1), 2, Lengths::UNIFORM, 8, 300, 8, 4},
        {"fp32 C 512 r8, the launch's own lane rule", F32, F32, F32, U32, 512, 8, 1, causal(8, 1), 2, Lengths::UNIFORM, 8, 300, 8, 0},
    };
    uint32_t seed = 2814;
    for (const Case& c : cases) runCase(c, seed++);
}

TEST(DirectConv1d, LaunchCoversEveryValueWithinTheBlockBudget) {
    RaggedForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 1024;
    spec.kernel_width = 4;
    spec.pre_padding = 3;
    RaggedDirectConv1dForward conv(spec, 0);
    ASSERT_EQ(conv.packetElements(), 4U);
    ASSERT_GT(conv.residentBlocks(), 0U);
    const uint64_t packets_per_row = spec.channels / conv.packetElements();

    EXPECT_EQ(conv.launchFor(0).grid_blocks, 0U);
    ASSERT_GT(conv.smCount(), 0U);
    // Lanes at one block per SM.
    const uint64_t sm_lanes = std::max<uint64_t>(1, static_cast<uint64_t>(conv.smCount()) * RaggedDirectConv1dForward::kThreadsPerBlock / packets_per_row);
    const auto check = [&](uint64_t active, uint64_t min_lane) {
        const RaggedDirectConv1dForward::Launch launch = conv.launchFor(active);
        EXPECT_GE(launch.values_per_lane, min_lane) << "active " << active;
        EXPECT_GE(launch.lanes * launch.values_per_lane, active) << "active " << active;
        EXPECT_LT((launch.lanes - 1) * launch.values_per_lane, active) << "no lane is empty";
        const uint64_t strands = launch.lanes * packets_per_row;
        EXPECT_GE(static_cast<uint64_t>(launch.grid_blocks) * RaggedDirectConv1dForward::kThreadsPerBlock, strands);
        EXPECT_LE(launch.grid_blocks, conv.residentBlocks()) << "active " << active;
        return launch;
    };
    const std::vector<uint64_t> actives = {1, 3, 4, 5, 15, 16, 17, 1000, 32768, 1000003, 50000000};
    // The rule: lanes of one value while the launch is within one block per SM, growing to the default floor.
    for (uint64_t active : actives) {
        const uint64_t for_one_block_per_sm = active / sm_lanes + (active % sm_lanes != 0);
        const uint64_t floor = std::min<uint64_t>(RaggedDirectConv1dForward::kDefaultMinValuesPerLane, for_one_block_per_sm);
        const RaggedDirectConv1dForward::Launch launch = check(active, floor);
        if (active <= sm_lanes) {
            EXPECT_EQ(launch.values_per_lane, 1U) << "active " << active;
            EXPECT_LE(launch.grid_blocks, conv.smCount()) << "active " << active;
        }
    }
    // A set minimum replaces the rule; 0 restores it.
    conv.setMinValuesPerLane(16);
    for (uint64_t active : actives) check(active, 16);
    conv.setMinValuesPerLane(0);
    EXPECT_EQ(conv.launchFor(1).values_per_lane, 1U);
}

TEST(DirectConv1d, RunRejectsArgumentsThatDoNotMatchTheKernel) {
    Stream stream(0);
    RaggedForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::FP32;
    spec.channels = 8;
    spec.kernel_width = 3;
    spec.pre_padding = 2;
    spec.epilogue = Epilogue::bias(DataType::FP32);
    RaggedDirectConv1dForward conv(spec, 0);

    Tensor x = toGpu(DataType::FP32, {10, 8}, std::vector<float>(80, 1.0F), stream);
    Tensor y = toGpu(DataType::FP32, {10, 8}, std::vector<float>(80, kUntouched), stream);
    Tensor offsets = offsetsToGpu(DataType::UINT32, {0, 4, 10}, 2, stream);
    Tensor filter = toGpu(DataType::FP32, {8, 1, 3}, std::vector<float>(24, 1.0F), stream);
    Tensor bias = toGpu(DataType::FP32, {8}, std::vector<float>(8, 0.0F), stream);

    // No active values: nothing is launched and nothing is checked.
    EXPECT_NO_THROW(conv.run(x, offsets, filter, {bias}, y, 0, 0, stream));
    stream.synchronize();
    for (float value : fromGpu(y, stream)) ASSERT_EQ(value, kUntouched);

    EXPECT_THROW(conv.run(x, offsets, filter, {bias}, y, 10, 0, stream), std::invalid_argument);    // values without rows
    EXPECT_THROW(conv.run(x, offsets, filter, {}, y, 10, 2, stream), std::invalid_argument);        // the bias is missing
    EXPECT_THROW(conv.run(x, offsets, filter, {bias}, y, 11, 2, stream), std::invalid_argument);    // more values than x holds
    EXPECT_THROW(conv.run(x, offsets, filter, {bias}, y, 10, 3, stream), std::invalid_argument);    // more rows than offsets holds
    Tensor small_filter = toGpu(DataType::FP32, {8, 1, 2}, std::vector<float>(16, 1.0F), stream);
    EXPECT_THROW(conv.run(x, offsets, small_filter, {bias}, y, 10, 2, stream), std::invalid_argument);
    Tensor bf16_y = toGpu(DataType::BF16, {10, 8}, std::vector<float>(80, kUntouched), stream);
    EXPECT_THROW(conv.run(x, offsets, filter, {bias}, bf16_y, 10, 2, stream), std::invalid_argument);
    Tensor wide_offsets = offsetsToGpu(DataType::UINT64, {0, 4, 10}, 2, stream);
    EXPECT_THROW(conv.run(x, wide_offsets, filter, {bias}, y, 10, 2, stream), std::invalid_argument);

    EXPECT_NO_THROW(conv.run(x, offsets, filter, {bias}, y, 10, 2, stream));
    stream.synchronize();
    // Row 0 has 4 values, row 1 has 6; causal r3 of all-ones is min(position in row + 1, 3).
    const std::vector<float> result = fromGpu(y, stream);
    const float expected_by_value[10] = {1, 2, 3, 3, 1, 2, 3, 3, 3, 3};
    for (uint64_t t = 0; t < 10; ++t) {
        for (uint64_t channel = 0; channel < 8; ++channel) EXPECT_EQ(result[t * 8 + channel], expected_by_value[t]) << "value " << t;
    }
}

TEST(DirectConv1dSource, AFoldSumsItsTapPlanesWithoutAFilter) {
    RaggedForwardSpec spec;
    spec.input_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 1024;
    spec.kernel_width = 3;
    spec.dilation = 28;
    spec.pre_padding = 56;
    spec.epilogue = Epilogue::biasRelu(DataType::BF16);
    // With a filter, 3 taps of 4 channels fill a strand's tap budget.
    EXPECT_EQ(DirectConv1d::packetElements(spec), 4U);

    spec.fold = true;
    // A fold holds no taps: 16 bytes a packet whatever the kernel width.
    EXPECT_EQ(DirectConv1d::packetElements(spec), 8U);
    const DirectConv1d::RaggedForwardSource fold = DirectConv1d::emitRaggedForward(spec);
    EXPECT_EQ(fold.kernel_name, "thor_direct_conv1d_ragged_fold");
    EXPECT_EQ(fold.packet_elements, 8U);
    EXPECT_EQ(fold.packets_per_row, 128U);
    EXPECT_EQ(fold.lane_slots, 128U);
    EXPECT_EQ(fold.input_packet_bytes, 16U);
    EXPECT_NE(fold.source.find("void thor_direct_conv1d_ragged_fold(const __nv_bfloat16* x, const unsigned int* offsets, const "
                               "__nv_bfloat16* e0, __nv_bfloat16* y,"),
              std::string::npos);
    // No filter and no multiply: an output is its taps added in ascending order.
    EXPECT_EQ(fold.source.find("filter"), std::string::npos);
    EXPECT_EQ(fold.source.find("fmaf"), std::string::npos);
    EXPECT_EQ(occurrences(fold.source, "acc_0 = acc_0 + "), 2U);
    // x has 3 planes of 1024 channels a value. Tap k is 56 - 28 k values back, in plane k: one load each inside a row
    // and one each, checked, at a row's edges.
    EXPECT_NE(fold.source.find("constexpr long long PLANES = 3072LL;"), std::string::npos);
    EXPECT_EQ(occurrences(fold.source, "x_packet + (x_at + (" + std::to_string(-56LL * 3072) + "LL))"), 2U);
    EXPECT_EQ(occurrences(fold.source, "x_packet + (x_at + (" + std::to_string(-28LL * 3072 + 1024) + "LL))"), 2U);
    EXPECT_EQ(occurrences(fold.source, "x_packet + (x_at + (2048LL))"), 2U);
    EXPECT_EQ(occurrences(fold.source, "x_packet + (x_at + ("), 6U);

    // A fold of 31 taps still takes whole packets; max_packet_elements caps them.
    spec.kernel_width = 31;
    spec.dilation = 1;
    spec.pre_padding = 30;
    EXPECT_EQ(DirectConv1d::packetElements(spec), 8U);
    spec.max_packet_elements = 2;
    EXPECT_EQ(DirectConv1d::packetElements(spec), 2U);
    spec.max_packet_elements = 8;
    spec.input_dtype = spec.output_dtype = DataType::FP32;
    EXPECT_EQ(DirectConv1d::packetElements(spec), 4U);

    // Gather taps only, and no backward kernel.
    RaggedForwardSpec window = spec;
    window.taps = Taps::WINDOW;
    EXPECT_THROW(DirectConv1d::validate(window), std::invalid_argument);
    DirectConv1d::RaggedBackwardSpec backward;
    backward.forward = spec;
    EXPECT_THROW(DirectConv1d::validate(backward), std::invalid_argument);

    // Without the fold the source is the convolution's: a filter argument and multiply-adds.
    spec.fold = false;
    const DirectConv1d::RaggedForwardSource conv = DirectConv1d::emitRaggedForward(spec);
    EXPECT_EQ(conv.kernel_name, "thor_direct_conv1d_ragged_forward");
    EXPECT_NE(conv.source.find("* filter"), std::string::npos);
    EXPECT_EQ(conv.source.find("PLANES"), std::string::npos);
}

TEST(DirectConv1d, RaggedFoldMatchesReferenceAcrossDtypesAndGeometries) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, F16 = DataType::FP16;
    const DataType U32 = DataType::UINT32, U64 = DataType::UINT64;
    const std::vector<Case> cases = {
        // name, in, (filter), out, offsets, C, R, d, pre, epilogue, lengths, rows, max_row, valid_rows, min lane
        {"bf16 causal r3 bias relu", B16, B16, B16, U32, 64, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"fp32 same r3", F32, F32, F32, U32, 16, 3, 1, same(3, 1), 0, Lengths::UNIFORM, 7, 33, 7, 4},
        {"fp16 causal r4 bias", F16, F16, F16, U64, 48, 4, 1, causal(4, 1), 1, Lengths::UNIFORM, 9, 40, 9, 16},
        {"bf16 same r4 (even kernel)", B16, B16, B16, U32, 24, 4, 1, same(4, 1), 2, Lengths::UNIFORM, 7, 33, 7, 4},
        {"bf16 no pre padding r5", B16, B16, B16, U32, 8, 5, 1, 0, 0, Lengths::UNIFORM, 7, 33, 7, 4},
        {"bf16 r3 dilation 28 causal", B16, B16, B16, U32, 32, 3, 28, causal(3, 28), 2, Lengths::UNIFORM, 6, 150, 6, 8},
        {"fp32 r5 dilation 2 same", F32, F32, F32, U64, 40, 5, 2, same(5, 2), 1, Lengths::UNIFORM, 6, 50, 6, 8},
        {"fp32 r1", F32, F32, F32, U32, 20, 1, 1, 0, 2, Lengths::UNIFORM, 5, 20, 5, 16},
        {"bf16 r31 same", B16, B16, B16, U32, 8, 31, 1, same(31, 1), 2, Lengths::UNIFORM, 6, 90, 6, 4},
        {"bf16 one channel", B16, B16, B16, U32, 1, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"bf16 five channels", B16, B16, B16, U32, 5, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"bf16 six channels", B16, B16, B16, U32, 6, 3, 1, same(3, 1), 1, Lengths::UNIFORM, 9, 40, 9, 16},
        {"fp32 hundred channels", F32, F32, F32, U32, 100, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"bf16 values, fp32 output", B16, B16, F32, U32, 64, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"fp32 values, bf16 output", F32, F32, B16, U32, 64, 3, 1, same(3, 1), 1, Lengths::UNIFORM, 9, 40, 9, 16},
        {"mostly empty rows", B16, B16, B16, U32, 16, 4, 1, causal(4, 1), 2, Lengths::MOSTLY_EMPTY, 40, 12, 40, 1},
        {"rows shorter than the kernel", F32, F32, F32, U32, 16, 8, 1, causal(8, 1), 1, Lengths::SHORT, 60, 9, 60, 1},
        {"rows shorter than the kernel, same", B16, B16, B16, U32, 16, 7, 2, same(7, 2), 0, Lengths::SHORT, 60, 9, 60, 2},
        {"partial batch", B16, B16, B16, U32, 32, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 12, 30, 5, 16},
        {"lanes of one value", B16, B16, B16, U32, 16, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 1},
        {"one long lane", B16, B16, B16, U32, 16, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 100000},
        {"packets capped at 2", B16, B16, B16, U32, 64, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 4, 1.0, 2},
        // Many blocks; the launch's own lanes; a grid far below the resident one, rows crossed inside lanes.
        {"bf16 C 1024 r3", B16, B16, B16, U32, 1024, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 16, 256, 16, 0},
        {"fp32 C 1024 r3 full rows", F32, F32, F32, U32, 1024, 3, 1, causal(3, 1), 2, Lengths::FULL, 8, 128, 8, 0},
        {"bf16 C 256 r3 d28, small grid", B16, B16, B16, U32, 256, 3, 28, causal(3, 28), 2, Lengths::UNIFORM, 64, 200, 64, 16, 0.01},
        {"bf16 C 1000 r3 (channels not a power of two)", B16, B16, B16, U32, 1000, 3, 1, same(3, 1), 2, Lengths::UNIFORM, 6, 40, 6, 0},
    };
    uint32_t seed = 1848;
    for (const Case& c : cases) runFoldCase(c, seed++);
}

// Past kMaxKernelWidth taps a fold's taps are a loop over chunks of 16 and its unfold's stores loops over the taps: the
// sources stop growing with R.
TEST(DirectConv1dSource, AWideFoldAndItsUnfoldLoopOverTheirTaps) {
    RaggedForwardSpec spec;
    spec.input_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 1024;
    spec.kernel_width = 100;
    spec.dilation = 2;
    spec.pre_padding = 198;
    spec.epilogue = Epilogue::biasRelu(DataType::BF16);
    spec.fold = true;
    EXPECT_EQ(DirectConv1d::packetElements(spec), 8U);
    const DirectConv1d::RaggedForwardSource fold = DirectConv1d::emitRaggedForward(spec);
    EXPECT_EQ(fold.kernel_name, "thor_direct_conv1d_ragged_fold");
    // A value's planes are 100 * 1024 elements; tap k is 2 values and one plane after tap k - 1: 2 * 102400 + 1024.
    // Tap 0 of value t is 198 values back.
    EXPECT_NE(fold.source.find("constexpr long long PLANES = 102400LL;"), std::string::npos);
    EXPECT_NE(fold.source.find("long long tap_at = x_at - " + std::to_string(198LL * 102400) + "LL;"), std::string::npos);
    EXPECT_NE(fold.source.find("const bool inside = p0 >= row_begin && p0 + SPAN < row_end;"), std::string::npos);
    // Six whole chunks (the first starts the sums, five in the loop) and a last one of 4 taps: 16 + 16 + 4 loads in the
    // source, each once inside a row and once checked.
    const std::string step = "tap_at += " + std::to_string(16LL * 205824) + "LL, tap_position += 32LL";
    EXPECT_NE(fold.source.find("for (unsigned int chunk = 1U; chunk < 6U; ++chunk, " + step + ") {"), std::string::npos);
    EXPECT_EQ(occurrences(fold.source, step), 2U);
    EXPECT_EQ(occurrences(fold.source, "x_packet + (tap_at + ("), 72U);
    EXPECT_EQ(occurrences(fold.source, "x_packet + (tap_at + (" + std::to_string(15LL * 205824) + "LL))"), 4U);
    EXPECT_EQ(occurrences(fold.source, "if (tap_position + 30LL >= row_begin && tap_position + 30LL < row_end) x15 = "), 2U);
    EXPECT_EQ(occurrences(fold.source, "x_packet + (x_at + ("), 0U);
    // Still the taps added in ascending order, tap 0 first, with no filter and no multiply.
    EXPECT_EQ(occurrences(fold.source, "acc_0 = acc_0 + "), 35U);
    EXPECT_EQ(fold.source.find("fmaf"), std::string::npos);
    EXPECT_EQ(fold.source.find("filter"), std::string::npos);
    EXPECT_NE(fold.source.find("fmaxf(acc_0 + e0_0, 0.0f)"), std::string::npos);

    // A whole number of chunks has no last one.
    spec.kernel_width = 96;
    spec.pre_padding = 190;
    const DirectConv1d::RaggedForwardSource whole = DirectConv1d::emitRaggedForward(spec);
    EXPECT_NE(whole.source.find("for (unsigned int chunk = 1U; chunk < 6U;"), std::string::npos);
    EXPECT_EQ(occurrences(whole.source, "x_packet + (tap_at + ("), 64U);

    // Planes laid by group (4 channels a group): the group's own planes, a plane 4 channels wide.
    spec.kernel_width = 100;
    spec.pre_padding = 198;
    spec.fold_group_channels = 4;
    EXPECT_EQ(DirectConv1d::packetElements(spec), 4U);
    const DirectConv1d::RaggedForwardSource grouped = DirectConv1d::emitRaggedForward(spec);
    EXPECT_NE(grouped.source.find("static_cast<unsigned long long>(c0 / 4U) * 396ULL;"), std::string::npos);
    EXPECT_NE(grouped.source.find("x_packet + (tap_at + (" + std::to_string(2LL * 102400 + 4) + "LL))"), std::string::npos);
    spec.fold_group_channels = 0;

    // At kMaxKernelWidth taps the fold is still a statement a tap.
    spec.kernel_width = DirectConv1d::kMaxKernelWidth;
    spec.dilation = 1;
    spec.pre_padding = DirectConv1d::kMaxKernelWidth - 1;
    const DirectConv1d::RaggedForwardSource narrow = DirectConv1d::emitRaggedForward(spec);
    EXPECT_EQ(narrow.source.find("tap_at"), std::string::npos);
    EXPECT_EQ(occurrences(narrow.source, "x_packet + (x_at + ("), 128U);

    // The unfold: the stores as loops over the taps, inside a row unchecked, at its ends checked, and the zeros.
    DirectConv1d::RaggedUnfoldSpec unfold_spec;
    unfold_spec.fold = spec;
    const DirectConv1d::RaggedUnfoldSource narrow_unfold = DirectConv1d::emitRaggedUnfold(unfold_spec);
    EXPECT_EQ(narrow_unfold.source.find("tap_at"), std::string::npos);
    EXPECT_EQ(occurrences(narrow_unfold.source, ") = q;"), 128U);
    unfold_spec.fold.kernel_width = 100;
    unfold_spec.fold.dilation = 2;
    unfold_spec.fold.pre_padding = 198;
    const DirectConv1d::RaggedUnfoldSource unfold = DirectConv1d::emitRaggedUnfold(unfold_spec);
    EXPECT_EQ(unfold.packet_elements, 8U);
    EXPECT_NE(unfold.source.find("constexpr long long EDGE = 198LL;"), std::string::npos);
    EXPECT_EQ(occurrences(unfold.source, "long long tap_at = p_at - " + std::to_string(198LL * 102400) + "LL;"), 2U);
    EXPECT_NE(unfold.source.find("for (unsigned int k = 0U; k < 100U; ++k, tap_at += 205824LL) *reinterpret_cast<float4*>(dp_packet + tap_at) = q;"),
              std::string::npos);
    EXPECT_NE(unfold.source.find("for (unsigned int k = 0U; k < 100U; ++k, tap_at += 205824LL, position += 2LL) {"), std::string::npos);
    EXPECT_NE(unfold.source.find("if (position >= row_begin && position < row_end) *reinterpret_cast<float4*>(dp_packet + tap_at) = q;"),
              std::string::npos);
    EXPECT_NE(unfold.source.find("for (unsigned int k = 0U; k < 100U; ++k, own_at += 1024LL, reader -= 2LL) {"), std::string::npos);
    EXPECT_NE(unfold.source.find("if (reader < row_begin || reader >= row_end) *reinterpret_cast<float4*>(dp_packet + own_at) = zero;"),
              std::string::npos);
    EXPECT_EQ(occurrences(unfold.source, ") = q;"), 2U);
    EXPECT_EQ(occurrences(unfold.source, ") = zero;"), 1U);
}

// Folds wider than kMaxKernelWidth taps, on the GPU against the CPU: rows longer than the filter (the unchecked loads),
// shorter (every tap checked), widths that are and are not whole chunks of 16 taps, dilation, and both paddings.
TEST(DirectConv1d, AWideRaggedFoldMatchesReference) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, F16 = DataType::FP16;
    const DataType U32 = DataType::UINT32, U64 = DataType::UINT64;
    const std::vector<Case> cases = {
        // name, in, (filter), out, offsets, C, R, d, pre, epilogue, lengths, rows, max_row, valid_rows, min lane
        {"bf16 causal r65 bias relu", B16, B16, B16, U32, 16, 65, 1, causal(65, 1), 2, Lengths::UNIFORM, 6, 200, 6, 4},
        {"fp32 same r80 (whole chunks)", F32, F32, F32, U32, 8, 80, 1, same(80, 1), 1, Lengths::UNIFORM, 5, 300, 5, 8},
        {"bf16 causal r97 dilation 2", B16, B16, B16, U32, 12, 97, 2, causal(97, 2), 2, Lengths::UNIFORM, 4, 500, 4, 16},
        {"fp16 same r128 full rows", F16, F16, F16, U64, 24, 128, 1, same(128, 1), 1, Lengths::FULL, 3, 400, 3, 0},
        {"fp32 no pre padding r66", F32, F32, F32, U32, 5, 66, 1, 0, 0, Lengths::UNIFORM, 5, 200, 5, 4},
        {"rows shorter than the kernel", F32, F32, F32, U32, 16, 70, 1, causal(70, 1), 2, Lengths::SHORT, 40, 9, 40, 1},
        {"bf16 same r200, one channel", B16, B16, B16, U32, 1, 200, 1, same(200, 1), 0, Lengths::UNIFORM, 4, 600, 4, 4},
        {"partial batch, packets capped at 2", B16, B16, B16, U32, 32, 66, 1, causal(66, 1), 2, Lengths::UNIFORM, 8, 150, 3, 16, 1.0, 2},
        {"bf16 values, fp32 output, one long lane", B16, B16, F32, U32, 8, 129, 1, causal(129, 1), 2, Lengths::UNIFORM, 4, 300, 4, 100000},
        {"bf16 C 256 r72, the launch's own lanes", B16, B16, B16, U32, 256, 72, 1, same(72, 1), 2, Lengths::UNIFORM, 6, 256, 6, 0},
    };
    uint32_t seed = 1893;
    for (const Case& c : cases) runFoldCase(c, seed++);
}

// Past kMaxKernelWidth taps a depthwise kernel holds no tap: its filter is an FP32 argument laid by tap, and its taps
// are a loop over chunks of kWideTapChunk, a packet of x and a packet of the filter a tap.
TEST(DirectConv1dSource, AWideDepthwiseFilterIsReadByTapAChunkAtATime) {
    RaggedForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 24;
    spec.kernel_width = 100;  // 12 chunks of 8 and 4 taps
    spec.dilation = 2;
    spec.pre_padding = 198;
    spec.epilogue = Epilogue::biasRelu(DataType::BF16);
    ASSERT_EQ(DirectConv1d::kWideTapChunk, 8U);
    ASSERT_EQ(DirectConv1d::kWidePacketElements, 2U);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec), 1U);  // dilation 2: no two values share a tap's load
    const DirectConv1d::RaggedForwardSource wide = DirectConv1d::emitRaggedForward(spec);
    // Two channels a packet, whatever the tap budget of the kernels that hold their taps says.
    EXPECT_EQ(wide.packet_elements, 2U);
    EXPECT_EQ(wide.lane_slots, 12U);
    EXPECT_EQ(wide.input_packet_bytes, 4U);
    const std::string& source = wide.source;
    // The filter is FP32 whatever the layer stores, and no tap is read into a register ahead of the loop.
    EXPECT_NE(source.find("const float* filter, const __nv_bfloat16* e0, __nv_bfloat16* y,"), std::string::npos);
    EXPECT_NE(source.find("const float* const w_packet = filter + c0;"), std::string::npos);
    EXPECT_EQ(source.find("const float w0_0"), std::string::npos);
    // A first chunk, a loop over ten more and a last one of four taps: 8 + 8 + 4 loads of x unchecked, as many checked,
    // and 20 loads of the filter.
    EXPECT_NE(source.find("for (unsigned int chunk = 1U; chunk < 12U; ++chunk, tap_at += 384LL, tap_position += 16LL, w_at += 192LL) {"),
              std::string::npos);
    EXPECT_EQ(occurrences(source, "*reinterpret_cast<const unsigned int*>(x_packet + (tap_at + ("), 2U * 20U);
    EXPECT_EQ(occurrences(source, "*reinterpret_cast<const unsigned long long*>(w_packet + (w_at + ("), 20U);
    EXPECT_EQ(occurrences(source, ">= row_begin && tap_position + "), 20U);
    // Tap 0 of a value: PRE values back, the filter's first tap; tap 1 two values on and one tap up.
    EXPECT_NE(source.find("long long tap_at = at - 4752LL;"), std::string::npos);
    EXPECT_NE(source.find("long long w_at = 0LL;"), std::string::npos);
    EXPECT_NE(source.find("x1 = *reinterpret_cast<const unsigned int*>(x_packet + (tap_at + (48LL)));"), std::string::npos);
    EXPECT_NE(source.find("const unsigned long long w1 = *reinterpret_cast<const unsigned long long*>(w_packet + (w_at + (24LL)));"),
              std::string::npos);
    // The sums start from tap 0's product and take every other tap as a multiply-add.
    EXPECT_EQ(occurrences(source, "acc_0 = reinterpret_cast<const float*>(&w0)[0] * "), 1U);
    EXPECT_EQ(occurrences(source, "acc_0 = fmaf("), 7U + 8U + 4U);

    // Dilation 1, eight values a pass: a chunk of 8 taps is 15 loads of x, decoded once, and 8 of the filter for
    // 8 x 8 x 2 multiply-adds; the eight results are stored a value apart, the ones the row or the lane still has.
    RaggedForwardSpec several = spec;
    several.dilation = 1;
    several.pre_padding = 99;
    ASSERT_EQ(DirectConv1d::preferredValuesPerStep(several), DirectConv1d::kWideValuesPerStep);
    ASSERT_EQ(DirectConv1d::kWideValuesPerStep, 8U);
    several.values_per_step = 8;
    const DirectConv1d::RaggedForwardSource stepped = DirectConv1d::emitRaggedForward(several);
    EXPECT_EQ(stepped.values_per_step, 8U);
    const std::string& pass = stepped.source;
    EXPECT_NE(pass.find("for (; t < run_end; t += 8LL, at += 192LL) {"), std::string::npos);
    EXPECT_NE(pass.find("const long long left = run_end - t;"), std::string::npos);
    EXPECT_EQ(occurrences(pass, "if (left > "), 7U);
    EXPECT_NE(pass.find("if (left > 7LL) {"), std::string::npos);
    EXPECT_NE(pass.find("const bool inside = p0 >= row_begin && p0 + 106LL < row_end;"), std::string::npos);  // 99 taps on, 7 values on
    // No value goes a tap a load: the pass is the only code. Chunks of 8, 8 and 4 taps load 15 + 15 + 11 packets of x,
    // unchecked and checked, and 20 of the filter.
    EXPECT_EQ(pass.find("for (; t < run_end; ++t, at += CHANNELS) {"), std::string::npos);
    EXPECT_EQ(occurrences(pass, "*reinterpret_cast<const unsigned int*>(x_packet + (tap_at + ("), 2U * 41U);
    EXPECT_EQ(occurrences(pass, "*reinterpret_cast<const unsigned long long*>(w_packet + (w_at + ("), 20U);
    EXPECT_NE(pass.find("if (t > run_end) {"), std::string::npos);
    EXPECT_EQ(occurrences(pass, "const float d14_1 = "), 2U);
    EXPECT_NE(pass.find("a7_1 = reinterpret_cast<const float*>(&w0)[1] * d7_1;"), std::string::npos);
    EXPECT_NE(pass.find("a7_1 = fmaf(reinterpret_cast<const float*>(&w7)[1], d14_1, a7_1);"), std::string::npos);
    EXPECT_NE(pass.find("*reinterpret_cast<unsigned int*>(y_packet + (at + (168LL))) = y_out;"), std::string::npos);
    // Several values a pass is the wide form's and window taps' alone.
    several.dilation = 2;
    several.pre_padding = 198;
    EXPECT_THROW(DirectConv1d::validate(several), std::invalid_argument);

    // Reversed: the first tap's weights are the filter's last, and the taps step back through it.
    RaggedForwardSpec reversed = spec;
    reversed.reversed_filter = true;
    reversed.pre_padding = 0;
    reversed.epilogue = Epilogue::none();
    const std::string backward = DirectConv1d::emitRaggedForward(reversed).source;
    EXPECT_NE(backward.find("long long w_at = 2376LL;"), std::string::npos);
    EXPECT_NE(backward.find("const unsigned long long w1 = *reinterpret_cast<const unsigned long long*>(w_packet + (w_at + (-24LL)));"),
              std::string::npos);
    EXPECT_NE(backward.find("w_at += -192LL) {"), std::string::npos);

    // A value operand is a pointer after the channel operands, loaded at the value itself for the epilogue.
    RaggedForwardSpec scaled = spec;
    scaled.output_dtype = DataType::FP32;
    scaled.epilogue.value_operands = {DataType::BF16};
    scaled.epilogue.result = "({v0} * {acc})";
    const std::string with_operand = DirectConv1d::emitRaggedForward(scaled).source;
    EXPECT_NE(with_operand.find("const __nv_bfloat16* e0, const __nv_bfloat16* v0, float* y,"), std::string::npos);
    EXPECT_NE(with_operand.find("const unsigned int v0_loaded = *reinterpret_cast<const unsigned int*>(v0_packet + at);"), std::string::npos);
    EXPECT_NE(with_operand.find("const float r_1 = (v0_1 * acc_1);"), std::string::npos);

    // 64 taps is still the kernel that holds them.
    spec.kernel_width = DirectConv1d::kMaxKernelWidth;
    spec.dilation = 1;
    spec.pre_padding = DirectConv1d::kMaxKernelWidth - 1;
    const DirectConv1d::RaggedForwardSource narrow = DirectConv1d::emitRaggedForward(spec);
    EXPECT_EQ(narrow.packet_elements, 1U);
    EXPECT_NE(narrow.source.find("const __nv_bfloat16* filter"), std::string::npos);
    EXPECT_NE(narrow.source.find("const float w63_0"), std::string::npos);
    EXPECT_EQ(narrow.source.find("w_packet"), std::string::npos);
}

// Depthwise filters wider than kMaxKernelWidth taps, on the GPU against the CPU: rows longer than the filter (the
// unchecked loads) and shorter (every tap checked), widths that are and are not whole chunks of 8 taps, dilation, both
// paddings, every packet size.
TEST(DirectConv1d, AWideRaggedDepthwiseMatchesReference) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, F16 = DataType::FP16;
    const DataType U32 = DataType::UINT32, U64 = DataType::UINT64;
    const std::vector<Case> cases = {
        // name, in, filter, out, offsets, C, R, d, pre, epilogue, lengths, rows, max_row, valid_rows, min lane
        {"bf16 causal r65 bias relu", B16, B16, B16, U32, 16, 65, 1, causal(65, 1), 2, Lengths::UNIFORM, 6, 200, 6, 4},
        {"fp32 same r80 (whole chunks)", F32, F32, F32, U32, 8, 80, 1, same(80, 1), 1, Lengths::UNIFORM, 5, 300, 5, 8},
        {"bf16 causal r97 dilation 2", B16, B16, B16, U32, 12, 97, 2, causal(97, 2), 2, Lengths::UNIFORM, 4, 500, 4, 16},
        {"fp16 same r128 full rows", F16, F16, F16, U64, 24, 128, 1, same(128, 1), 1, Lengths::FULL, 3, 400, 3, 0},
        {"fp32 no pre padding r66, odd channels", F32, F32, F32, U32, 5, 66, 1, 0, 0, Lengths::UNIFORM, 5, 200, 5, 4},
        {"rows shorter than the kernel", F32, F32, F32, U32, 16, 70, 1, causal(70, 1), 2, Lengths::SHORT, 40, 9, 40, 1},
        {"bf16 same r200, one channel", B16, B16, B16, U32, 1, 200, 1, same(200, 1), 0, Lengths::UNIFORM, 4, 600, 4, 4},
        {"partial batch, packets capped at 2", B16, B16, B16, U32, 32, 66, 1, causal(66, 1), 2, Lengths::UNIFORM, 8, 150, 3, 16, 1.0, 2},
        {"bf16 values, fp16 filter, fp32 output, one long lane", B16, F16, F32, U32, 8, 129, 1, causal(129, 1), 2, Lengths::UNIFORM, 4, 300, 4, 100000},
        {"bf16 C 256 r72, the launch's own lanes", B16, B16, B16, U32, 256, 72, 1, same(72, 1), 2, Lengths::UNIFORM, 6, 256, 6, 0},
        {"mostly empty rows", F32, F32, F32, U64, 8, 67, 1, causal(67, 1), 2, Lengths::MOSTLY_EMPTY, 30, 90, 30, 4},
    };
    uint32_t seed = 1914;
    for (const Case& c : cases) {
        const std::vector<float> first = runCaseWith(c, seed, Taps::GATHER);
        const std::vector<float> second = runCaseWith(c, seed, Taps::GATHER);
        EXPECT_EQ(first, second) << c.name << ": not bitwise reproducible";
        // Several values a pass (dilation 1): the same sums in the same order, so the same bits.
        for (uint32_t values_per_step : c.dilation == 1 ? std::vector<uint32_t>{8U, 2U, 16U} : std::vector<uint32_t>{}) {
            Case stepped = c;
            stepped.values_per_step = values_per_step;
            EXPECT_EQ(runCaseWith(stepped, seed, Taps::GATHER), first) << c.name << ": " << values_per_step << " values a pass differ from one";
        }
        // Walk taps to the widest filter they take: the same sums again.
        if (c.kernel_width <= DirectConv1d::kMaxChannelsLastKernelWidth) {
            for (const uint32_t values_per_step : {1U, 16U}) {
                Case walked = c;
                walked.values_per_step = values_per_step;
                EXPECT_TRUE(runCaseWith(walked, seed, Taps::WALK) == first) << c.name << ": walk taps, " << values_per_step << " values a pass, differ";
            }
        }
        ++seed;
    }
}

// A chunk of a wider fold: its first tap is a launch argument, so its place along the row is not a constant, and it
// starts from a running sum.
TEST(DirectConv1dSource, AChunkOfAFoldTakesItsFirstTapAtLaunchAndContinuesARunningSum) {
    RaggedForwardSpec spec;
    spec.input_dtype = DataType::BF16;
    spec.output_dtype = DataType::FP32;
    spec.channels = 1024;
    spec.kernel_width = 8;
    spec.dilation = 2;
    spec.pre_padding = 254;  // of a causal filter of 128 taps: past this chunk's own 14
    spec.fold = true;
    EXPECT_THROW(DirectConv1d::validate(spec), std::invalid_argument);
    spec.tap_chunk = true;
    EXPECT_NO_THROW(DirectConv1d::validate(spec));
    // An FP32 output: four channels a packet.
    EXPECT_EQ(DirectConv1d::packetElements(spec), 4U);

    const DirectConv1d::RaggedForwardSource first = DirectConv1d::emitRaggedForward(spec);
    EXPECT_NE(first.source.find("void thor_direct_conv1d_ragged_fold(const __nv_bfloat16* x, const unsigned int* offsets, float* y, unsigned long "
                                "long active_values, unsigned int num_rows, unsigned int values_per_lane, unsigned int first_tap) {"),
              std::string::npos);
    EXPECT_NE(first.source.find("const long long PRE = 254LL - static_cast<long long>(first_tap) * 2LL;"), std::string::npos);
    EXPECT_EQ(first.source.find("constexpr long long PRE"), std::string::npos);
    // The loads are constants off a place that starts PRE values back: tap k is 2 k values and k planes on.
    EXPECT_NE(first.source.find("long long x_at = (t_begin - PRE) * PLANES;"), std::string::npos);
    EXPECT_EQ(occurrences(first.source, "x_packet + (x_at + (0LL))"), 2U);
    EXPECT_EQ(occurrences(first.source, "x_packet + (x_at + (" + std::to_string(2LL * 8192 + 1024) + "LL))"), 2U);
    EXPECT_NE(first.source.find("const long long p0 = t - PRE;"), std::string::npos);
    // It starts the sum with its first tap.
    EXPECT_EQ(first.source.find("s_packet"), std::string::npos);
    EXPECT_EQ(occurrences(first.source, "acc_0 = acc_0 + "), 7U);

    // Continuing: the sum starts from s, one load of four floats, and every tap is added.
    spec.running_sum = true;
    const DirectConv1d::RaggedForwardSource continuing = DirectConv1d::emitRaggedForward(spec);
    EXPECT_NE(continuing.source.find("const unsigned int* offsets, const float* s, float* y,"), std::string::npos);
    EXPECT_EQ(occurrences(continuing.source, "const float4 s0 = *reinterpret_cast<const float4*>(s_packet + (at + 0LL));"), 1U);
    EXPECT_NE(continuing.source.find("float acc_0 = s0.x;"), std::string::npos);
    EXPECT_NE(continuing.source.find("float acc_3 = s0.w;"), std::string::npos);
    EXPECT_EQ(occurrences(continuing.source, "acc_0 = acc_0 + "), 8U);

    // The last chunk: its epilogue and the output's dtype, eight channels a packet and two loads of the sum.
    spec.output_dtype = DataType::BF16;
    spec.epilogue = Epilogue::biasRelu(DataType::BF16);
    spec.keep_preactivation = true;
    const DirectConv1d::RaggedForwardSource last = DirectConv1d::emitRaggedForward(spec);
    EXPECT_EQ(last.packet_elements, 8U);
    EXPECT_NE(last.source.find("const float* s, const __nv_bfloat16* e0, __nv_bfloat16* y, __nv_bfloat16* z,"), std::string::npos);
    EXPECT_EQ(occurrences(last.source, "*reinterpret_cast<const float4*>(s_packet + (at + "), 2U);
    EXPECT_NE(last.source.find("float acc_7 = s1.w;"), std::string::npos);

    // Past 64 taps a chunk is the loop form, from the same place.
    spec.kernel_width = 80;
    const DirectConv1d::RaggedForwardSource wide = DirectConv1d::emitRaggedForward(spec);
    EXPECT_NE(wide.source.find("long long tap_at = x_at - 0LL;"), std::string::npos);
    EXPECT_NE(wide.source.find("acc_0 = s0.x;"), std::string::npos);
    EXPECT_EQ(occurrences(wide.source, "acc_0 = acc_0 + "), 32U);

    // Only a fold is a chunk, and only a chunk continues a sum.
    RaggedForwardSpec bad = spec;
    bad.tap_chunk = false;
    bad.pre_padding = 0;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.fold = false;
    bad.keep_preactivation = false;
    bad.kernel_width = 8;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);

    // The unfold of a chunk: the same launch argument, and neither PRE nor EDGE a constant.
    DirectConv1d::RaggedUnfoldSpec unfold_spec;
    unfold_spec.fold = spec;
    unfold_spec.fold.kernel_width = 8;
    unfold_spec.derivative_from = DirectConv1d::DerivativeFrom::RESULT;
    const DirectConv1d::RaggedUnfoldSource unfold = DirectConv1d::emitRaggedUnfold(unfold_spec);
    EXPECT_NE(unfold.source.find("unsigned int values_per_lane, unsigned int first_tap) {"), std::string::npos);
    EXPECT_NE(unfold.source.find("const long long PRE = 254LL - static_cast<long long>(first_tap) * 2LL;"), std::string::npos);
    EXPECT_NE(unfold.source.find("const long long EDGE = PRE > 14LL - PRE ? PRE : 14LL - PRE;"), std::string::npos);
    EXPECT_NE(unfold.source.find("long long q_at = (t_begin - PRE) * PLANES;"), std::string::npos);
    EXPECT_EQ(occurrences(unfold.source, "dp_packet + (q_at + (" + std::to_string(2LL * 8192 + 1024) + "LL))) = q;"), 2U);
    EXPECT_NE(unfold.source.find("if (t - PRE + (2LL) >= row_begin && t - PRE + (2LL) < row_end) "), std::string::npos);
    EXPECT_NE(unfold.source.find("if (t + PRE - (2LL) < row_begin || t + PRE - (2LL) >= row_end) "), std::string::npos);
    EXPECT_EQ(occurrences(unfold.source, ") = q;"), 16U);
    EXPECT_EQ(occurrences(unfold.source, ") = zero;"), 8U);
}

// A fold and its unfold in chunks of taps are bitwise the whole fold and unfold.
TEST(DirectConv1d, AFoldAndItsUnfoldInChunksOfTapsAreBitwiseTheWholeOnes) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, F16 = DataType::FP16;
    const DataType U32 = DataType::UINT32, U64 = DataType::UINT64;
    struct Chunked {
        Case c;
        uint32_t chunk_taps;
    };
    const std::vector<Chunked> cases = {
        // name, planes, (filter), out, offsets, C, R, d, pre, epilogue, lengths, rows, max_row, valid_rows, min lane; chunk taps
        {{"bf16 causal r7 bias relu", B16, B16, B16, U32, 64, 7, 1, causal(7, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16}, 3},
        {{"bf16 causal r7, a tap a chunk", B16, B16, B16, U32, 16, 7, 1, causal(7, 1), 2, Lengths::UNIFORM, 9, 40, 9, 4}, 1},
        {{"fp32 same r9 dilation 2", F32, F32, F32, U64, 40, 9, 2, same(9, 2), 2, Lengths::UNIFORM, 6, 50, 6, 8}, 4},
        {{"fp16 causal r8 bias, two chunks", F16, F16, F16, U32, 48, 8, 1, causal(8, 1), 1, Lengths::UNIFORM, 9, 40, 9, 16}, 4},
        {{"bf16 no pre padding r5, no bias", B16, B16, B16, U32, 8, 5, 1, 0, 0, Lengths::UNIFORM, 7, 33, 7, 4}, 2},
        {{"bf16 planes, fp32 output", B16, B16, F32, U32, 64, 6, 1, causal(6, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16}, 4},
        {{"rows shorter than the kernel", F32, F32, F32, U32, 16, 8, 1, causal(8, 1), 2, Lengths::SHORT, 60, 9, 60, 1}, 3},
        {{"partial batch, one long lane", B16, B16, B16, U32, 32, 6, 1, same(6, 1), 2, Lengths::UNIFORM, 12, 30, 5, 100000}, 5},
        {{"the whole filter as one chunk", B16, B16, B16, U32, 16, 5, 1, causal(5, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16}, 5},
        {{"bf16 causal r128 in chunks of 15", B16, B16, B16, U32, 16, 128, 1, causal(128, 1), 2, Lengths::UNIFORM, 4, 400, 4, 8}, 15},
        {{"fp32 same r97 dilation 2 in chunks of 31", F32, F32, F32, U32, 12, 97, 2, same(97, 2), 2, Lengths::UNIFORM, 4, 500, 4, 16}, 31},
        {{"bf16 causal r200 in chunks past 64 taps", B16, B16, B16, U32, 8, 200, 1, causal(200, 1), 2, Lengths::UNIFORM, 3, 600, 3, 8}, 80},
        {{"bf16 C 256 r31 in chunks of 8, the launch's own lanes", B16, B16, B16, U32, 256, 31, 1, causal(31, 1), 2, Lengths::UNIFORM, 6, 256, 6, 0}, 8},
    };
    uint32_t seed = 1895;
    for (const Chunked& chunked : cases) runChunkedCase(chunked.c, seed++, chunked.chunk_taps);
}

TEST(DirectConv1d, AFoldOfOnesCountsTheTapsInsideARowAndChecksItsArguments) {
    Stream stream(0);
    RaggedForwardSpec spec;
    spec.input_dtype = spec.output_dtype = DataType::FP32;
    spec.channels = 8;
    spec.kernel_width = 3;
    spec.pre_padding = 2;
    spec.epilogue = Epilogue::bias(DataType::FP32);
    spec.fold = true;
    RaggedDirectConv1dForward fold(spec, 0);

    Tensor x = toGpu(DataType::FP32, {10, 24}, std::vector<float>(240, 1.0F), stream);
    Tensor y = toGpu(DataType::FP32, {10, 8}, std::vector<float>(80, kUntouched), stream);
    Tensor offsets = offsetsToGpu(DataType::UINT32, {0, 4, 10}, 2, stream);
    Tensor bias = toGpu(DataType::FP32, {8}, std::vector<float>(8, 0.0F), stream);

    EXPECT_THROW(fold.run(x, offsets, Tensor(), {}, y, 10, 2, stream), std::invalid_argument);      // the bias is missing
    // x must hold a plane for every tap: a convolution's [capacity, C] is too small.
    Tensor one_plane = toGpu(DataType::FP32, {10, 8}, std::vector<float>(80, 1.0F), stream);
    EXPECT_THROW(fold.run(one_plane, offsets, Tensor(), {bias}, y, 10, 2, stream), std::invalid_argument);
    EXPECT_THROW(fold.run(x, offsets, Tensor(), {bias}, y, 11, 2, stream), std::invalid_argument);  // more values than x holds

    EXPECT_NO_THROW(fold.run(x, offsets, Tensor(), {bias}, y, 10, 2, stream));
    stream.synchronize();
    // Row 0 has 4 values, row 1 has 6; a causal fold of 3 planes of ones is min(position in row + 1, 3).
    const std::vector<float> result = fromGpu(y, stream);
    const float expected_by_value[10] = {1, 2, 3, 3, 1, 2, 3, 3, 3, 3};
    for (uint64_t t = 0; t < 10; ++t) {
        for (uint64_t channel = 0; channel < 8; ++channel) EXPECT_EQ(result[t * 8 + channel], expected_by_value[t]) << "value " << t;
    }
}

TEST(DirectConv1dSource, AFoldKeepsItsPreactivationInASecondOutput) {
    RaggedForwardSpec spec;
    spec.input_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 1024;
    spec.kernel_width = 3;
    spec.pre_padding = 2;
    spec.epilogue = Epilogue::biasRelu(DataType::BF16);
    spec.fold = true;
    const DirectConv1d::RaggedForwardSource plain = DirectConv1d::emitRaggedForward(spec);
    EXPECT_EQ(plain.source.find("z_packet"), std::string::npos);

    spec.keep_preactivation = true;
    const DirectConv1d::RaggedForwardSource keeping = DirectConv1d::emitRaggedForward(spec);
    EXPECT_EQ(keeping.kernel_name, "thor_direct_conv1d_ragged_fold");
    EXPECT_NE(keeping.source.find("__nv_bfloat16* y, __nv_bfloat16* z, unsigned long long active_values"), std::string::npos);
    // One more packet store per value: the sums before the bias and the ReLU.
    EXPECT_EQ(occurrences(keeping.source, "(z_packet + at) = z_out;"), 1U);
    EXPECT_EQ(occurrences(keeping.source, "(y_packet + at) = y_out;"), 1U);
    EXPECT_NE(keeping.source.find("toBf16x2(acc_0, acc_1)"), std::string::npos);
    EXPECT_LT(keeping.source.find("(z_packet + at) = z_out;"), keeping.source.find("fmaxf(acc_0 + e0_0, 0.0f)"));

    // Only a fold keeps it: the convolution kernels' backward recomputes it from x.
    spec.fold = false;
    EXPECT_THROW(DirectConv1d::validate(spec), std::invalid_argument);
}

TEST(DirectConv1dSource, TheUnfoldStoresAnOutputsGradientWhereTheFoldReadIt) {
    using DirectConv1d::DerivativeFrom;
    DirectConv1d::RaggedUnfoldSpec spec;
    spec.fold.input_dtype = spec.fold.output_dtype = DataType::BF16;
    spec.fold.channels = 1024;
    spec.fold.kernel_width = 3;
    spec.fold.dilation = 28;
    spec.fold.pre_padding = 56;
    spec.fold.epilogue = Epilogue::biasRelu(DataType::BF16);
    spec.fold.fold = true;

    // The derivative at the pre-activation the fold kept.
    const DirectConv1d::RaggedUnfoldSource kept = DirectConv1d::emitRaggedUnfold(spec);
    EXPECT_EQ(kept.kernel_name, "thor_direct_conv1d_ragged_unfold");
    EXPECT_EQ(kept.packet_elements, 8U);
    EXPECT_EQ(kept.lane_slots, 128U);
    EXPECT_EQ(kept.plane_packet_bytes, 16U);
    EXPECT_EQ(kept.gradient_packet_bytes, 16U);
    EXPECT_TRUE(kept.derivative);
    EXPECT_TRUE(kept.bias_gradient);
    EXPECT_NE(kept.source.find("void thor_direct_conv1d_ragged_unfold(const __nv_bfloat16* z, const __nv_bfloat16* dy, const unsigned int* "
                               "offsets, const __nv_bfloat16* e0, __nv_bfloat16* dp, float* scratch, float* dbias,"),
              std::string::npos);
    // Per value: one packet of dY and one of z loaded, dZ stored to the three planes (once inside a row, once checked
    // at its ends), and zeros to the planes no output reads, at the ends only.
    EXPECT_EQ(occurrences(kept.source, "(dy_packet + at);"), 1U);
    EXPECT_EQ(occurrences(kept.source, "(z_packet + at);"), 1U);
    EXPECT_EQ(occurrences(kept.source, ") = q;"), 6U);
    EXPECT_EQ(occurrences(kept.source, ") = zero;"), 3U);
    EXPECT_EQ(occurrences(kept.source, "dp_packet + (p_at + (" + std::to_string(-56LL * 3072) + "LL))) = q;"), 2U);
    EXPECT_EQ(occurrences(kept.source, "dp_packet + (p_at + (" + std::to_string(-28LL * 3072 + 1024) + "LL))) = q;"), 2U);
    EXPECT_EQ(occurrences(kept.source, "dp_packet + (p_at + (2048LL))) = q;"), 2U);
    EXPECT_NE(kept.source.find("constexpr long long EDGE = 56LL;"), std::string::npos);
    EXPECT_NE(kept.source.find("* ((a_0 + e0_0) > 0.0f ? 1.0f : 0.0f);"), std::string::npos);
    EXPECT_NE(kept.source.find("db_0 += dz_0;"), std::string::npos);
    // 128 strands a lane: a block of 256 adds its two lanes' sums, a set of 1024 values for dBias.
    EXPECT_EQ(kept.lanes_per_sum, 2U);
    EXPECT_EQ(DirectConv1d::raggedUnfoldLanesPerSum(spec), 2U);
    EXPECT_EQ(kept.scratch_values_per_sum, 1024U);
    EXPECT_EQ(occurrences(kept.source, "__syncthreads();"), 1U);
    EXPECT_EQ(kept.finish_kernel_name, "thor_direct_conv1d_ragged_unfold_finish");
    EXPECT_NE(kept.finish_source.find("constexpr unsigned long long TAPS = 0ULL;"), std::string::npos);

    // The derivative at the fold's output: the same kernel reading y, with the text written from the result.
    spec.derivative_from = DerivativeFrom::RESULT;
    const DirectConv1d::RaggedUnfoldSource from_result = DirectConv1d::emitRaggedUnfold(spec);
    EXPECT_NE(from_result.source.find("(const __nv_bfloat16* y, const __nv_bfloat16* dy,"), std::string::npos);
    EXPECT_EQ(occurrences(from_result.source, "(y_packet + at);"), 1U);
    EXPECT_NE(from_result.source.find("* (a_0 > 0.0f ? 1.0f : 0.0f);"), std::string::npos);
    EXPECT_EQ(from_result.source.find("z_packet"), std::string::npos);
    // An epilogue whose result does not give the derivative has no such kernel.
    DirectConv1d::RaggedUnfoldSpec no_text = spec;
    no_text.fold.epilogue.result_derivative.clear();
    EXPECT_THROW(DirectConv1d::validate(no_text), std::invalid_argument);
    no_text.derivative_from = DerivativeFrom::PREACTIVATION;
    EXPECT_NO_THROW(DirectConv1d::validate(no_text));

    // No activation: nothing to take a derivative at, dZ is dY, and dBias is still summed.
    spec.fold.epilogue = Epilogue::bias(DataType::BF16);
    const DirectConv1d::RaggedUnfoldSource linear = DirectConv1d::emitRaggedUnfold(spec);
    EXPECT_FALSE(linear.derivative);
    EXPECT_TRUE(linear.bias_gradient);
    EXPECT_NE(linear.source.find("void thor_direct_conv1d_ragged_unfold(const __nv_bfloat16* dy, const unsigned int* offsets, const "
                                 "__nv_bfloat16* e0, __nv_bfloat16* dp,"),
              std::string::npos);
    EXPECT_EQ(linear.source.find("e0_0"), std::string::npos);

    // No bias: no sums, no barrier, no finish.
    spec.fold.epilogue = Epilogue::none();
    const DirectConv1d::RaggedUnfoldSource bare = DirectConv1d::emitRaggedUnfold(spec);
    EXPECT_FALSE(bare.bias_gradient);
    EXPECT_EQ(bare.lanes_per_sum, 1U);
    EXPECT_EQ(bare.scratch_values_per_sum, 0U);
    EXPECT_TRUE(bare.finish_source.empty());
    EXPECT_EQ(bare.source.find("__syncthreads"), std::string::npos);
    EXPECT_EQ(bare.source.find("scratch["), std::string::npos);
    spec.fold.epilogue = Epilogue::biasRelu(DataType::BF16);
    spec.bias_gradient = false;
    EXPECT_FALSE(DirectConv1d::emitRaggedUnfold(spec).bias_gradient);
    spec.bias_gradient = true;

    // Lanes that do not divide a block keep their sums a lane each.
    spec.fold.channels = 1000;
    EXPECT_EQ(DirectConv1d::emitRaggedUnfold(spec).lane_slots, 125U);
    EXPECT_EQ(DirectConv1d::raggedUnfoldLanesPerSum(spec), 1U);

    // Same padding with an even kernel: taps reach 1 value back and 2 ahead, so the row's ends are 2 values deep.
    spec.fold.channels = 64;
    spec.fold.kernel_width = 4;
    spec.fold.dilation = 1;
    spec.fold.pre_padding = 1;
    EXPECT_NE(DirectConv1d::emitRaggedUnfold(spec).source.find("constexpr long long EDGE = 2LL;"), std::string::npos);

    // The spec must be a fold's.
    spec.fold.fold = false;
    EXPECT_THROW(DirectConv1d::validate(spec), std::invalid_argument);
}

TEST(DirectConv1dUnfold, GradientsMatchReferenceAcrossDtypesAndGeometries) {
    using DirectConv1d::DerivativeFrom;
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, F16 = DataType::FP16;
    const DataType U32 = DataType::UINT32, U64 = DataType::UINT64;
    const std::vector<Case> cases = {
        // name, planes, (filter), out, offsets, C, R, d, pre, epilogue, lengths, rows, max_row, valid_rows, min lane
        {"bf16 causal r3 bias relu", B16, B16, B16, U32, 64, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"fp32 same r3 bias relu", F32, F32, F32, U32, 16, 3, 1, same(3, 1), 2, Lengths::UNIFORM, 7, 33, 7, 4},
        {"fp16 causal r4 bias", F16, F16, F16, U64, 48, 4, 1, causal(4, 1), 1, Lengths::UNIFORM, 9, 40, 9, 16},
        {"bf16 same r4 (even kernel)", B16, B16, B16, U32, 24, 4, 1, same(4, 1), 2, Lengths::UNIFORM, 7, 33, 7, 4},
        {"bf16 no pre padding r5, no bias", B16, B16, B16, U32, 8, 5, 1, 0, 0, Lengths::UNIFORM, 7, 33, 7, 4},
        {"bf16 r3 dilation 28 causal", B16, B16, B16, U32, 32, 3, 28, causal(3, 28), 2, Lengths::UNIFORM, 6, 150, 6, 8},
        {"fp32 r5 dilation 2 same", F32, F32, F32, U64, 40, 5, 2, same(5, 2), 2, Lengths::UNIFORM, 6, 50, 6, 8},
        {"fp32 r1", F32, F32, F32, U32, 20, 1, 1, 0, 2, Lengths::UNIFORM, 5, 20, 5, 16},
        {"bf16 r9 same", B16, B16, B16, U32, 8, 9, 1, same(9, 1), 2, Lengths::UNIFORM, 6, 60, 6, 4},
        {"bf16 one channel", B16, B16, B16, U32, 1, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"bf16 five channels", B16, B16, B16, U32, 5, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"fp32 hundred channels", F32, F32, F32, U32, 100, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"bf16 planes, fp32 output", B16, B16, F32, U32, 64, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"fp32 planes, bf16 output", F32, F32, B16, U32, 64, 3, 1, same(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"mostly empty rows", B16, B16, B16, U32, 16, 4, 1, causal(4, 1), 2, Lengths::MOSTLY_EMPTY, 40, 12, 40, 1},
        {"rows shorter than the kernel", F32, F32, F32, U32, 16, 8, 1, causal(8, 1), 2, Lengths::SHORT, 60, 9, 60, 1},
        {"rows shorter than the kernel, same", B16, B16, B16, U32, 16, 7, 2, same(7, 2), 2, Lengths::SHORT, 60, 9, 60, 2},
        {"partial batch", B16, B16, B16, U32, 32, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 12, 30, 5, 16},
        {"lanes of one value", B16, B16, B16, U32, 16, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 1},
        {"one long lane (no finish)", B16, B16, B16, U32, 16, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 100000},
        {"packets capped at 2", B16, B16, B16, U32, 64, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 9, 40, 9, 4, 1.0, 2},
        // Many blocks; the launch's own lanes; a grid far below the resident one; lanes that do not divide a block.
        {"bf16 C 1024 r3", B16, B16, B16, U32, 1024, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 16, 256, 16, 0},
        {"fp32 C 1024 r3 full rows", F32, F32, F32, U32, 1024, 3, 1, causal(3, 1), 2, Lengths::FULL, 8, 128, 8, 0},
        {"bf16 C 256 r3 d28, small grid", B16, B16, B16, U32, 256, 3, 28, causal(3, 28), 2, Lengths::UNIFORM, 64, 200, 64, 16, 0.01},
        {"bf16 C 1000 r3 (channels not a power of two)", B16, B16, B16, U32, 1000, 3, 1, same(3, 1), 2, Lengths::UNIFORM, 6, 40, 6, 0},
    };
    uint32_t seed = 1849;
    for (const Case& c : cases) {
        runUnfoldCase(c, seed++, DerivativeFrom::PREACTIVATION);
        if (c.epilogue == 2) runUnfoldCase(c, seed++, DerivativeFrom::RESULT);
    }
}

// Unfolds wider than kMaxKernelWidth taps, after their folds, on the GPU against the CPU.
TEST(DirectConv1dUnfold, AWideUnfoldMatchesReference) {
    using DirectConv1d::DerivativeFrom;
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, F16 = DataType::FP16;
    const DataType U32 = DataType::UINT32, U64 = DataType::UINT64;
    const std::vector<Case> cases = {
        // name, planes, (filter), out, offsets, C, R, d, pre, epilogue, lengths, rows, max_row, valid_rows, min lane
        {"bf16 causal r65 bias relu", B16, B16, B16, U32, 16, 65, 1, causal(65, 1), 2, Lengths::UNIFORM, 6, 200, 6, 4},
        {"fp32 same r80 bias relu", F32, F32, F32, U32, 8, 80, 1, same(80, 1), 2, Lengths::UNIFORM, 5, 300, 5, 8},
        {"bf16 causal r97 dilation 2", B16, B16, B16, U32, 12, 97, 2, causal(97, 2), 2, Lengths::UNIFORM, 4, 500, 4, 16},
        {"fp16 same r128 full rows, bias", F16, F16, F16, U64, 24, 128, 1, same(128, 1), 1, Lengths::FULL, 3, 400, 3, 0},
        {"fp32 no pre padding r66, no bias", F32, F32, F32, U32, 5, 66, 1, 0, 0, Lengths::UNIFORM, 5, 200, 5, 4},
        {"rows shorter than the kernel", F32, F32, F32, U32, 16, 70, 1, causal(70, 1), 2, Lengths::SHORT, 40, 9, 40, 1},
        {"partial batch, packets capped at 2", B16, B16, B16, U32, 32, 66, 1, causal(66, 1), 2, Lengths::UNIFORM, 8, 150, 3, 16, 1.0, 2},
        {"bf16 planes, fp32 output, one long lane (no finish)", B16, B16, F32, U32, 8, 129, 1, causal(129, 1), 2, Lengths::UNIFORM, 4, 300, 4, 100000},
        {"bf16 C 256 r72, the launch's own lanes", B16, B16, B16, U32, 256, 72, 1, same(72, 1), 2, Lengths::UNIFORM, 6, 256, 6, 0},
    };
    uint32_t seed = 1894;
    for (const Case& c : cases) {
        runUnfoldCase(c, seed++, DerivativeFrom::PREACTIVATION);
        if (c.epilogue == 2) runUnfoldCase(c, seed++, DerivativeFrom::RESULT);
    }
}

TEST(DirectConv1dUnfold, CountsOnOnesAndChecksItsArguments) {
    Stream stream(0);
    DirectConv1d::RaggedUnfoldSpec spec;
    spec.fold.input_dtype = spec.fold.output_dtype = DataType::FP32;
    spec.fold.channels = 8;
    spec.fold.kernel_width = 3;
    spec.fold.pre_padding = 2;
    spec.fold.epilogue = Epilogue::bias(DataType::FP32);
    spec.fold.fold = true;
    RaggedDirectConv1dUnfold unfold(spec, 0);
    EXPECT_FALSE(unfold.takesDerivative());
    EXPECT_TRUE(unfold.biasGradient());

    Tensor dy = toGpu(DataType::FP32, {10, 8}, std::vector<float>(80, 1.0F), stream);
    Tensor offsets = offsetsToGpu(DataType::UINT32, {0, 4, 10}, 2, stream);
    Tensor bias = toGpu(DataType::FP32, {8}, std::vector<float>(8, 0.0F), stream);
    Tensor dp = toGpu(DataType::FP32, {10, 24}, std::vector<float>(240, kUntouched), stream);
    Tensor dbias = toGpu(DataType::FP32, {8}, std::vector<float>(8, kUntouched), stream);
    Tensor no_tensor;

    // One lane: one set of sums, stored by the main kernel. No scratch, and nothing to take a derivative at.
    unfold.setMinValuesPerLane(100000);
    EXPECT_EQ(unfold.sumSets(10), 1U);
    EXPECT_FALSE(unfold.needsFinish(10));
    EXPECT_EQ(unfold.scratchElements(10), 0U);
    EXPECT_NO_THROW(unfold.run(no_tensor, dy, offsets, {bias}, dp, dbias, no_tensor, 10, 2, stream));
    stream.synchronize();
    // Row 0 has 4 values, row 1 has 6. Causal, 3 taps: plane k of value u holds dZ of output u + 2 - k where that is in
    // the row. dBias counts the outputs.
    const auto expectOnes = [&](const Tensor& planes, const Tensor& sums) {
        const std::vector<float> result = fromGpu(planes, stream);
        const uint64_t row_end[10] = {4, 4, 4, 4, 10, 10, 10, 10, 10, 10};
        for (uint64_t u = 0; u < 10; ++u) {
            for (uint64_t k = 0; k < 3; ++k) {
                const float want = u + 2 - k < row_end[u] ? 1.0F : 0.0F;
                for (uint64_t channel = 0; channel < 8; ++channel) EXPECT_EQ(result[u * 24 + k * 8 + channel], want) << "value " << u << " tap " << k;
            }
        }
        for (float value : fromGpu(sums, stream)) EXPECT_EQ(value, 10.0F);
    };
    expectOnes(dp, dbias);

    // Lanes of one value: ten lanes of 2 strands, which one block of 128 lanes adds. Still one set of sums.
    unfold.setMinValuesPerLane(1);
    EXPECT_EQ(unfold.lanesPerSum(), 128U);
    EXPECT_EQ(unfold.sumSets(10), 1U);

    // No active values: nothing is launched and nothing is checked.
    EXPECT_NO_THROW(unfold.run(no_tensor, no_tensor, no_tensor, {}, dp, dbias, no_tensor, 0, 0, stream));
    EXPECT_THROW(unfold.run(no_tensor, dy, offsets, {bias}, dp, dbias, no_tensor, 10, 0, stream), std::invalid_argument);  // values without rows
    EXPECT_THROW(unfold.run(no_tensor, dy, offsets, {}, dp, dbias, no_tensor, 10, 2, stream), std::invalid_argument);      // the bias is missing
    EXPECT_THROW(unfold.run(no_tensor, dy, offsets, {bias}, dp, dbias, no_tensor, 11, 2, stream), std::invalid_argument);  // more values than dy holds
    Tensor one_plane = toGpu(DataType::FP32, {10, 8}, std::vector<float>(80, kUntouched), stream);
    EXPECT_THROW(unfold.run(no_tensor, dy, offsets, {bias}, one_plane, dbias, no_tensor, 10, 2, stream), std::invalid_argument);  // dP needs R planes
    EXPECT_THROW(unfold.run(no_tensor, dy, offsets, {bias}, dp, no_tensor, no_tensor, 10, 2, stream), std::invalid_argument);     // no dBias

    // With an activation the kernel needs what its derivative is taken at; and a launch of several sets needs scratch.
    DirectConv1d::RaggedUnfoldSpec relu = spec;
    relu.fold.channels = 1000;  // 250 strands a lane: a lane's sums are its own
    relu.fold.epilogue = Epilogue::biasRelu(DataType::FP32);
    RaggedDirectConv1dUnfold activated(relu, 0);
    EXPECT_TRUE(activated.takesDerivative());
    EXPECT_EQ(activated.lanesPerSum(), 1U);
    activated.setMinValuesPerLane(1);
    Tensor wide_dy = toGpu(DataType::FP32, {10, 1000}, std::vector<float>(10000, 1.0F), stream);
    Tensor wide_z = toGpu(DataType::FP32, {10, 1000}, std::vector<float>(10000, 1.0F), stream);
    Tensor wide_bias = toGpu(DataType::FP32, {1000}, std::vector<float>(1000, 0.0F), stream);
    Tensor wide_dp = toGpu(DataType::FP32, {10, 3000}, std::vector<float>(30000, kUntouched), stream);
    Tensor wide_dbias = toGpu(DataType::FP32, {1000}, std::vector<float>(1000, kUntouched), stream);
    EXPECT_EQ(activated.sumSets(10), 10U);
    EXPECT_TRUE(activated.needsFinish(10));
    EXPECT_EQ(activated.scratchElements(10), 10000U);
    EXPECT_THROW(activated.run(wide_z, wide_dy, offsets, {wide_bias}, wide_dp, wide_dbias, no_tensor, 10, 2, stream), std::invalid_argument);
    Tensor scratch = toGpu(DataType::FP32, {10000}, std::vector<float>(10000, kUntouched), stream);
    EXPECT_THROW(activated.run(no_tensor, wide_dy, offsets, {wide_bias}, wide_dp, wide_dbias, scratch, 10, 2, stream), std::invalid_argument);
    EXPECT_NO_THROW(activated.run(wide_z, wide_dy, offsets, {wide_bias}, wide_dp, wide_dbias, scratch, 10, 2, stream));
    stream.synchronize();
    // z = 1 everywhere: the derivative is 1, and the finish adds the ten lanes' sums.
    for (float value : fromGpu(wide_dbias, stream)) ASSERT_EQ(value, 10.0F);
    const std::vector<float> wide = fromGpu(wide_dp, stream);
    EXPECT_EQ(wide[0], 1.0F);               // value 0, tap 0: output 2 of row 0
    EXPECT_EQ(wide[3 * 3000 + 0], 0.0F);    // value 3, tap 0: output 5 is in the next row
    EXPECT_EQ(wide[3 * 3000 + 2000], 1.0F); // value 3, tap 2: its own output

    // A fold that keeps its pre-activation runs through runKeeping only, and the other kernels do not have it.
    RaggedForwardSpec keeping = spec.fold;
    keeping.keep_preactivation = true;
    RaggedDirectConv1dForward fold(keeping, 0);
    Tensor planes = toGpu(DataType::FP32, {10, 24}, std::vector<float>(240, 1.0F), stream);
    Tensor y = toGpu(DataType::FP32, {10, 8}, std::vector<float>(80, kUntouched), stream);
    Tensor z = toGpu(DataType::FP32, {10, 8}, std::vector<float>(80, kUntouched), stream);
    EXPECT_THROW(fold.run(planes, offsets, no_tensor, {bias}, y, 10, 2, stream), std::invalid_argument);
    EXPECT_THROW(fold.runKeeping(planes, offsets, {bias}, y, no_tensor, 10, 2, stream), std::invalid_argument);
    EXPECT_NO_THROW(fold.runKeeping(planes, offsets, {bias}, y, z, 10, 2, stream));
    stream.synchronize();
    EXPECT_EQ(fromGpu(z, stream), fromGpu(y, stream));  // a zero bias and no activation
    RaggedDirectConv1dForward plain(spec.fold, 0);
    EXPECT_THROW(plain.runKeeping(planes, offsets, {bias}, y, z, 10, 2, stream), std::invalid_argument);
}

TEST(DirectConv1dSource, TheFilterPlanesKernelsIndexBothLayouts) {
    DirectConv1d::FilterPlanesSpec spec;
    spec.input_dtype = DataType::BF16;
    spec.output_dtype = DataType::FP32;
    spec.input_channels = 3;
    spec.output_channels = 5;
    spec.kernel_width = 2;
    const DirectConv1d::FilterPlanesSource to_planes = DirectConv1d::emitFilterPlanes(spec);
    EXPECT_EQ(to_planes.kernel_name, "thor_direct_conv1d_filter_to_planes");
    EXPECT_EQ(to_planes.elements, 30U);
    // planes[ci, k * C_out + co] = filter[co, ci, k], converted.
    EXPECT_NE(to_planes.source.find("const unsigned long long from = (co * C_IN + ci) * TAPS + k;"), std::string::npos);
    EXPECT_NE(to_planes.source.find("out[i] = __bfloat162float(in[from]);"), std::string::npos);

    spec.to_planes = false;
    spec.output_dtype = DataType::BF16;
    const DirectConv1d::FilterPlanesSource from_planes = DirectConv1d::emitFilterPlanes(spec);
    EXPECT_EQ(from_planes.kernel_name, "thor_direct_conv1d_filter_from_planes");
    EXPECT_NE(from_planes.source.find("const unsigned long long from = (ci * TAPS + k) * C_OUT + co;"), std::string::npos);
    // The same dtype both sides: a plain copy.
    EXPECT_NE(from_planes.source.find("out[i] = in[from];"), std::string::npos);

    spec.kernel_width = 0;
    EXPECT_THROW(DirectConv1d::validate(spec), std::invalid_argument);
    spec.kernel_width = 2;
    spec.output_channels = 0;
    EXPECT_THROW(DirectConv1d::validate(spec), std::invalid_argument);
}

TEST(DirectConv1dFilterPlanes, CopiesTheFilterBetweenItsLayouts) {
    Stream stream(0);
    struct Shape {
        DataType filter_dtype, planes_dtype;
        uint64_t C_out, C_in, R;
    };
    // Every element holds its own index in the filter, which both dtypes of a case store exactly: FP32 for a filter of
    // several blocks of threads, and at most 256 elements where a side is BF16 (8 significant bits).
    const std::vector<Shape> shapes = {
        {DataType::FP32, DataType::FP32, 37, 20, 3},
        {DataType::BF16, DataType::BF16, 7, 6, 4},
        {DataType::BF16, DataType::FP32, 7, 6, 4},
        {DataType::FP32, DataType::BF16, 5, 17, 3},
    };
    for (const Shape& shape : shapes) {
        const uint64_t C_out = shape.C_out, C_in = shape.C_in, R = shape.R;
        const uint64_t elements = C_out * C_in * R;
        SCOPED_TRACE("filter " + std::to_string(C_out) + " x " + std::to_string(C_in) + " x " + std::to_string(R) +
                     (shape.filter_dtype == DataType::BF16 ? ", bf16" : ", fp32") + (shape.planes_dtype == DataType::BF16 ? " to bf16" : " to fp32"));
        std::vector<float> filter(elements);
        for (uint64_t i = 0; i < elements; ++i) filter[i] = static_cast<float>(i);
        // What the test relies on: the values survive both dtypes.
        for (uint64_t i = 0; i < elements; ++i) {
            ASSERT_EQ(stored(shape.filter_dtype, filter[i]), filter[i]);
            ASSERT_EQ(stored(shape.planes_dtype, filter[i]), filter[i]);
        }

        DirectConv1d::FilterPlanesSpec spec;
        spec.input_dtype = shape.filter_dtype;
        spec.output_dtype = shape.planes_dtype;
        spec.input_channels = C_in;
        spec.output_channels = C_out;
        spec.kernel_width = static_cast<uint32_t>(R);
        DirectConv1dFilterPlanes to_planes(spec, 0);
        spec.input_dtype = shape.planes_dtype;
        spec.output_dtype = shape.filter_dtype;
        spec.to_planes = false;
        DirectConv1dFilterPlanes from_planes(spec, 0);
        EXPECT_EQ(to_planes.elements(), elements);

        Tensor gpu_filter = toGpu(shape.filter_dtype, {C_out, C_in, R}, filter, stream);
        Tensor gpu_planes = toGpu(shape.planes_dtype, {C_in, R * C_out}, std::vector<float>(elements, kUntouched), stream);
        Tensor gpu_back = toGpu(shape.filter_dtype, {C_out, C_in, R}, std::vector<float>(elements, kUntouched), stream);
        to_planes.run(gpu_filter, gpu_planes, stream);
        from_planes.run(gpu_planes, gpu_back, stream);
        stream.synchronize();
        const std::vector<float> planes = fromGpu(gpu_planes, stream);
        uint64_t wrong = 0;
        for (uint64_t ci = 0; ci < C_in; ++ci) {
            for (uint64_t k = 0; k < R; ++k) {
                for (uint64_t co = 0; co < C_out; ++co) wrong += planes[ci * (R * C_out) + k * C_out + co] != filter[(co * C_in + ci) * R + k];
            }
        }
        EXPECT_EQ(wrong, 0U) << "planes[ci, k * C_out + co] is filter[co, ci, k]";
        EXPECT_EQ(fromGpu(gpu_back, stream), filter);

        EXPECT_THROW(to_planes.run(gpu_filter, gpu_filter, stream), std::invalid_argument);  // in place
        Tensor small = toGpu(shape.filter_dtype, {elements - 1}, std::vector<float>(elements - 1, 0.0F), stream);
        EXPECT_THROW(to_planes.run(small, gpu_planes, stream), std::invalid_argument);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Backward.

namespace {

using DirectConv1d::RaggedBackwardSpec;

RaggedForwardSpec forwardSpecOf(const Case& c, Taps taps) {
    RaggedForwardSpec spec;
    spec.input_dtype = c.input_dtype;
    spec.filter_dtype = c.filter_dtype;
    spec.output_dtype = c.output_dtype;
    spec.offsets_dtype = c.offsets_dtype;
    spec.channels = c.channels;
    spec.kernel_width = c.kernel_width;
    spec.dilation = c.dilation;
    spec.pre_padding = c.pre_padding;
    spec.epilogue = c.epilogue == 0   ? Epilogue::none()
                    : c.epilogue == 1 ? Epilogue::bias(c.input_dtype)
                                      : Epilogue::biasRelu(c.input_dtype);
    spec.taps = taps;
    spec.max_packet_elements = c.max_packet_elements;
    spec.values_per_step = taps == Taps::GATHER ? 1 : c.values_per_step;
    return spec;
}

struct BackwardResult {
    std::vector<float> dx, dw, dbias;
    bool finished_in_a_second_launch = false;
};

// Runs one case's backward on the GPU and compares dX, dW and dBias with a direct CPU evaluation.
BackwardResult runBackwardCase(const Case& c,
                               uint32_t seed,
                               Taps taps,
                               bool input_gradient,
                               bool filter_gradient,
                               DataType gradient_dtype = DataType::FP32) {
    SCOPED_TRACE(c.name + formOf(taps) + (input_gradient ? "" : " [no dX]") +
                 (filter_gradient ? "" : " [no dW]") +
                 (c.values_per_step > 1 ? " [" + std::to_string(c.values_per_step) + " outputs per pass]" : ""));
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    const float nan = std::numeric_limits<float>::quiet_NaN();

    const std::vector<uint64_t> offsets = makeOffsets(c.lengths, c.rows, c.max_row, rng);
    const uint64_t capacity = c.rows * c.max_row;
    const uint64_t active = offsets[c.valid_rows];
    const uint64_t C = c.channels;
    const uint32_t R = c.kernel_width;

    // x and dY: the active values as stored; NaN everywhere past them.
    std::vector<float> x(capacity * C), dy(capacity * C);
    for (uint64_t i = 0; i < x.size(); ++i) x[i] = i < active * C ? stored(c.input_dtype, uniform(rng)) : nan;
    for (uint64_t i = 0; i < dy.size(); ++i) dy[i] = i < active * C ? stored(c.output_dtype, uniform(rng)) : nan;
    std::vector<float> filter(C * R), bias(C);
    for (float& value : filter) value = stored(c.filter_dtype, uniform(rng));
    for (float& value : bias) value = stored(c.input_dtype, 0.25F * uniform(rng));

    RaggedBackwardSpec spec;
    spec.forward = forwardSpecOf(c, taps);
    spec.input_gradient = input_gradient;
    spec.filter_gradient = filter_gradient;
    spec.filter_gradient_dtype = spec.bias_gradient_dtype = gradient_dtype;
    RaggedDirectConv1dBackward conv(spec, 0);
    conv.setMinValuesPerLane(c.min_values_per_lane);
    conv.setResidentGridMultiple(c.grid_multiple);
    EXPECT_EQ(conv.biasGradient(), filter_gradient && c.epilogue != 0);

    Tensor gpu_x = toGpu(c.input_dtype, {capacity, C}, x, stream);
    Tensor gpu_dy = toGpu(c.output_dtype, {capacity, C}, dy, stream);
    Tensor gpu_offsets = offsetsToGpu(c.offsets_dtype, offsets, c.valid_rows, stream);
    Tensor gpu_filter = toGpu(c.filter_dtype, {C, 1, R}, filter, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.input_dtype, {C}, bias, stream));
    Tensor gpu_dx = toGpu(c.input_dtype, {capacity, C}, std::vector<float>(capacity * C, kUntouched), stream);
    Tensor gpu_dw = toGpu(gradient_dtype, {C, 1, R}, std::vector<float>(C * R, kUntouched), stream);
    Tensor gpu_dbias = toGpu(gradient_dtype, {C}, std::vector<float>(C, kUntouched), stream);
    const uint64_t scratch_elements = std::max<uint64_t>(conv.scratchElements(active), 1);
    Tensor gpu_scratch = toGpu(DataType::FP32, {scratch_elements}, std::vector<float>(scratch_elements, nan), stream);

    conv.run(gpu_x, gpu_dy, gpu_offsets, gpu_filter, operands, gpu_dx, gpu_dw, gpu_dbias, gpu_scratch, active, c.valid_rows, stream);
    stream.synchronize();
    BackwardResult result{fromGpu(gpu_dx, stream), fromGpu(gpu_dw, stream), fromGpu(gpu_dbias, stream), conv.needsFinish(active)};

    // Every value's row. x and dZ are zero outside the row of the value that asks.
    std::vector<int64_t> row_begin(active), row_end(active);
    for (uint64_t b = 0; b < c.valid_rows; ++b) {
        for (uint64_t t = offsets[b]; t < offsets[b + 1]; ++t) {
            row_begin[t] = static_cast<int64_t>(offsets[b]);
            row_end[t] = static_cast<int64_t>(offsets[b + 1]);
        }
    }
    const auto tapPosition = [&](uint64_t t, uint32_t k) {
        return static_cast<int64_t>(t) - c.pre_padding + static_cast<int64_t>(k) * c.dilation;
    };
    const auto inputAt = [&](uint64_t t, uint64_t channel, uint32_t k) {
        const int64_t p = tapPosition(t, k);
        return (p >= row_begin[t] && p < row_end[t]) ? x[static_cast<uint64_t>(p) * C + channel] : 0.0F;
    };
    // dZ = dY * derivative(Z), with Z summed as the kernels sum it so that a ReLU switches at the same inputs.
    std::vector<float> dz(active * C);
    for (uint64_t t = 0; t < active; ++t) {
        for (uint64_t channel = 0; channel < C; ++channel) {
            float derivative = 1.0F;
            if (c.epilogue == 2) {
                float z = 0.0F;
                for (uint32_t k = 0; k < R; ++k) {
                    const float weight = filter[channel * R + k], value = inputAt(t, channel, k);
                    z = k == 0 ? weight * value : std::fmaf(weight, value, z);
                }
                derivative = (z + bias[channel]) > 0.0F ? 1.0F : 0.0F;
            }
            dz[t * C + channel] = dy[t * C + channel] * derivative;
        }
    }

    uint64_t failures = 0;
    if (input_gradient) {
        std::vector<double> want(active * C, 0.0), magnitude(active * C, 0.0);
        for (uint64_t t = 0; t < active; ++t) {
            for (uint32_t k = 0; k < R; ++k) {
                const int64_t p = tapPosition(t, k);
                if (p < row_begin[t] || p >= row_end[t]) continue;
                for (uint64_t channel = 0; channel < C; ++channel) {
                    const double term = static_cast<double>(filter[channel * R + k]) * dz[t * C + channel];
                    want[static_cast<uint64_t>(p) * C + channel] += term;
                    magnitude[static_cast<uint64_t>(p) * C + channel] += std::fabs(term);
                }
            }
        }
        const float rtol = c.input_dtype == DataType::FP32 ? 2.0e-5F : c.input_dtype == DataType::FP16 ? 2.0e-3F : 1.6e-2F;
        for (uint64_t i = 0; i < want.size(); ++i) {
            const double tolerance = 4.0e-6 * magnitude[i] + rtol * std::fabs(want[i]) + 1.0e-30;
            if (!(std::fabs(result.dx[i] - want[i]) <= tolerance)) {
                if (failures++ < 8) ADD_FAILURE() << "dX value " << i / C << " channel " << i % C << ": got " << result.dx[i] << ", want " << want[i];
            }
        }
    }
    uint64_t written_outside = 0;
    for (uint64_t i = input_gradient ? active * C : 0; i < result.dx.size(); ++i) written_outside += result.dx[i] != kUntouched;
    EXPECT_EQ(written_outside, 0U) << "dX was written where it should not be";

    if (filter_gradient && active > 0) {
        const float rtol = gradient_dtype == DataType::FP32 ? 2.0e-5F : gradient_dtype == DataType::FP16 ? 2.0e-3F : 1.6e-2F;
        for (uint64_t channel = 0; channel < C; ++channel) {
            for (uint32_t k = 0; k <= R; ++k) {
                if (k == R && c.epilogue == 0) continue;
                double want = 0.0, magnitude = 0.0;
                for (uint64_t t = 0; t < active; ++t) {
                    const double term = static_cast<double>(dz[t * C + channel]) * (k == R ? 1.0 : static_cast<double>(inputAt(t, channel, k)));
                    want += term;
                    magnitude += std::fabs(term);
                }
                const float got = k == R ? result.dbias[channel] : result.dw[channel * R + k];
                const double tolerance = 4.0e-6 * magnitude + rtol * std::fabs(want) + 1.0e-30;
                if (!(std::fabs(got - want) <= tolerance)) {
                    if (failures++ < 8) ADD_FAILURE() << "channel " << channel << (k == R ? " dBias" : " dW tap ") << k << ": got " << got << ", want " << want;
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

}  // namespace

TEST(DirectConv1dRaggedBackwardSource, AStrandLoadsOnePacketOfEachPerValueWithWindows) {
    RaggedBackwardSpec spec;
    RaggedForwardSpec& forward = spec.forward;
    forward.input_dtype = forward.filter_dtype = forward.output_dtype = DataType::BF16;
    forward.offsets_dtype = DataType::UINT32;
    forward.channels = 1024;
    forward.kernel_width = 4;
    forward.pre_padding = 3;
    forward.epilogue = Epilogue::biasRelu(DataType::BF16);
    forward.taps = Taps::WINDOW;

    // Causal, 4 taps, 4 channels a strand: per output one x and one dY packet; dX of the value 3 behind is stored in
    // each of the four phases; the sums go to dW and dBias in a launch of one lane, else to scratch.
    DirectConv1d::RaggedBackwardSource source = DirectConv1d::emitRaggedBackward(spec);
    EXPECT_EQ(source.packet_elements, 4U);
    EXPECT_EQ(source.input_loads, 1U);
    EXPECT_EQ(source.gradient_loads, 1U);
    EXPECT_EQ(source.lane_slots, 256U);
    EXPECT_EQ(source.scratch_values_per_sum, 1024U * 5U);
    EXPECT_EQ(source.lanes_per_sum, 1U);  // a lane is a block
    EXPECT_TRUE(source.bias_gradient);
    EXPECT_EQ(occurrences(source.source, "if (t - PRE >= u) {"), 4U);
    EXPECT_EQ(occurrences(source.source, "dx_packet + (at - PRE * CHANNELS)"), 4U);
    EXPECT_EQ(occurrences(source.source, "if (t >= t_begin && t < t_end) {"), 4U);
    EXPECT_NE(source.source.find("constexpr long long AHEAD = 0LL;"), std::string::npos);
    EXPECT_NE(source.source.find("if (active_values <= values_per_lane) {"), std::string::npos);
    EXPECT_NE(source.source.find("scratch[sums_at + 19ULL] = db_3;"), std::string::npos);
    EXPECT_NE(source.finish_source.find("run_sums[threadIdx.x] = sum;"), std::string::npos);
    EXPECT_EQ(source.source.find("__syncthreads"), std::string::npos);

    // Without dX there is no window of dZ and nothing past the lane's values.
    spec.input_gradient = false;
    source = DirectConv1d::emitRaggedBackward(spec);
    EXPECT_EQ(source.source.find("dx_packet"), std::string::npos);
    EXPECT_EQ(source.source.find("float g0_0"), std::string::npos);
    EXPECT_NE(source.source.find("const long long t_last = u_end;"), std::string::npos);

    // Without dW and without an activation, x is not read.
    spec.input_gradient = true;
    spec.filter_gradient = false;
    forward.epilogue = Epilogue::bias(DataType::BF16);
    source = DirectConv1d::emitRaggedBackward(spec);
    EXPECT_EQ(source.input_loads, 0U);
    EXPECT_EQ(source.source.find("(x_packet + "), std::string::npos);
    EXPECT_EQ(source.scratch_values_per_sum, 0U);
    EXPECT_TRUE(source.finish_source.empty());
}

TEST(DirectConv1dRaggedBackwardSource, SeveralOutputsPerPassLoadTheirPacketsTogether) {
    RaggedBackwardSpec spec;
    RaggedForwardSpec& forward = spec.forward;
    forward.input_dtype = forward.filter_dtype = forward.output_dtype = DataType::BF16;
    forward.offsets_dtype = DataType::UINT32;
    forward.channels = 1024;
    forward.kernel_width = 4;
    forward.pre_padding = 3;
    forward.epilogue = Epilogue::biasRelu(DataType::BF16);
    forward.taps = Taps::WINDOW;
    forward.values_per_step = 2;

    // 4 taps, 2 outputs per pass: windows of 6 slots, 3 passes; per pass 2 x packets and 2 dY packets.
    DirectConv1d::RaggedBackwardSource source = DirectConv1d::emitRaggedBackward(spec);
    EXPECT_EQ(source.packet_elements, 4U);
    EXPECT_EQ(source.values_per_step, 2U);
    EXPECT_EQ(source.window_slots, 6U);
    EXPECT_NE(source.source.find("float s5_3 = 0.0f;"), std::string::npos);
    EXPECT_NE(source.source.find("float g5_3 = 0.0f;"), std::string::npos);
    EXPECT_EQ(source.source.find("s6_0"), std::string::npos);
    EXPECT_EQ(occurrences(source.source, "t += 2LL;"), 3U);
    EXPECT_EQ(occurrences(source.source, "at += 2048LL;"), 3U);
    EXPECT_EQ(occurrences(source.source, "if (t >= t_last) break;"), 3U);
    EXPECT_EQ(occurrences(source.source, "vg1 = *reinterpret_cast<const unsigned long long*>(dy_packet + (at + (1024LL)));"), 6U);
    EXPECT_EQ(occurrences(source.source, "n1 = *reinterpret_cast<const unsigned long long*>(x_packet + (at + (1024LL)));"), 6U);
    // An output past the row has no dZ; one outside the lane adds nothing to dW; a value outside the run is not stored.
    EXPECT_EQ(occurrences(source.source, "const float dz1_3 = t + 1LL < row_end ? "), 3U);
    EXPECT_EQ(occurrences(source.source, "if (t + 1LL >= t_begin && t + 1LL < u_end) {"), 3U);
    EXPECT_EQ(occurrences(source.source, "if (t - PRE >= u) {"), 3U);
    EXPECT_EQ(occurrences(source.source, "if (t + 1LL - PRE >= u && t + 1LL < t_last) {"), 3U);
    EXPECT_EQ(occurrences(source.source, "dx_packet + (at + (-2048LL))"), 3U);  // value t + 1 - 3
    // The loads come before the first multiply-add of the pass.
    EXPECT_LT(source.source.find("vg1 = *reinterpret_cast"), source.source.find("float z0_0 = w0_0 * s0_0;"));

    // Without dX: no window of dZ, and only the run's own outputs.
    spec.input_gradient = false;
    source = DirectConv1d::emitRaggedBackward(spec);
    EXPECT_EQ(source.source.find("dx_packet"), std::string::npos);
    EXPECT_EQ(source.source.find("float g0_0"), std::string::npos);
    EXPECT_EQ(occurrences(source.source, "if (t + 1LL < u_end) {"), 3U);
}

TEST(DirectConv1dRaggedBackwardSource, PacketsFollowTheSumsAStrandHandsOver) {
    RaggedBackwardSpec spec;
    RaggedForwardSpec& forward = spec.forward;
    forward.input_dtype = forward.filter_dtype = forward.output_dtype = DataType::BF16;
    forward.offsets_dtype = DataType::UINT32;
    forward.epilogue = Epilogue::biasRelu(DataType::BF16);
    const auto preferred = [&](uint64_t channels, uint32_t kernel_width, bool dx, bool dw, uint32_t most = 8) {
        forward.channels = channels;
        forward.kernel_width = kernel_width;
        forward.pre_padding = kernel_width - 1;
        forward.taps = Taps::WINDOW;
        forward.max_packet_elements = most;
        spec.input_gradient = dx;
        spec.filter_gradient = dw;
        return DirectConv1d::preferredMaxPacketElements(spec);
    };
    // 1024 channels, 4 taps: a lane is a block or more, so a strand hands over 5 floats per channel.
    EXPECT_EQ(preferred(1024, 4, true, true), 2U);    // 10 floats per thread, within 12
    EXPECT_EQ(preferred(1024, 4, false, true), 1U);   // within 6
    EXPECT_EQ(preferred(1024, 4, true, false), 8U);   // no sums: the spec's own limit
    EXPECT_EQ(preferred(4096, 4, true, true), 2U);
    EXPECT_EQ(preferred(1000, 4, true, true), 2U);
    EXPECT_EQ(preferred(1024, 5, true, true), 2U);    // 12
    EXPECT_EQ(preferred(1024, 8, true, true), 1U);    // 18 at packets of 2
    EXPECT_EQ(preferred(1024, 31, true, true), 1U);
    // 256 channels, 3 taps: packets of 4 leave 4 lanes in a block, which adds their sums: 16 floats over 4 lanes.
    EXPECT_EQ(preferred(256, 3, true, true), 4U);
    EXPECT_EQ(preferred(256, 3, false, true), 4U);
    EXPECT_EQ(preferred(64, 3, true, true), 4U);
    // Never above the spec's own limit.
    EXPECT_EQ(preferred(256, 3, true, true, 2), 2U);
    EXPECT_EQ(preferred(1024, 4, true, true, 1), 1U);
}

TEST(DirectConv1dRaggedBackwardSource, GatherLoadsWhatTheGradientsNeed) {
    RaggedBackwardSpec spec;
    RaggedForwardSpec& forward = spec.forward;
    forward.input_dtype = forward.filter_dtype = forward.output_dtype = DataType::FP32;
    forward.offsets_dtype = DataType::UINT32;
    forward.channels = 256;
    forward.kernel_width = 3;
    forward.dilation = 28;
    forward.pre_padding = 56;
    forward.epilogue = Epilogue::biasRelu(DataType::FP32);
    forward.taps = Taps::GATHER;

    // Causal, 3 taps, dilation 28: dX of value t needs dZ of outputs t, t + 28 and t + 56, and their Z needs x at
    // t - 56 ... t + 56 in steps of 28.
    DirectConv1d::RaggedBackwardSource source = DirectConv1d::emitRaggedBackward(spec);
    EXPECT_EQ(source.gradient_loads, 3U);
    EXPECT_EQ(source.input_loads, 5U);

    // No activation: dZ is dY, and x is read only at the value's own taps, for dW.
    forward.epilogue = Epilogue::bias(DataType::FP32);
    source = DirectConv1d::emitRaggedBackward(spec);
    EXPECT_EQ(source.gradient_loads, 3U);
    EXPECT_EQ(source.input_loads, 3U);

    // Without dX a value needs only its own output.
    spec.input_gradient = false;
    forward.epilogue = Epilogue::biasRelu(DataType::FP32);
    source = DirectConv1d::emitRaggedBackward(spec);
    EXPECT_EQ(source.gradient_loads, 1U);
    EXPECT_EQ(source.input_loads, 3U);

    RaggedBackwardSpec bad = spec;
    bad.filter_gradient = false;  // no gradient at all
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.filter_gradient_dtype = DataType::FP8_E4M3;
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
    bad = spec;
    bad.forward.taps = Taps::WINDOW;  // dilated
    EXPECT_THROW(DirectConv1d::validate(bad), std::invalid_argument);
}

TEST(DirectConv1dRaggedBackward, GradientsMatchReferenceAcrossDtypesAndGeometries) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, F16 = DataType::FP16;
    const DataType U32 = DataType::UINT32, U64 = DataType::UINT64;
    const std::vector<Case> cases = {
        // name, in, filter, out, offsets, C, R, d, pre, epilogue, lengths, rows, max_row, valid_rows, min lane
        {"fp32 causal r4 relu", F32, F32, F32, U32, 64, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"bf16 causal r4 relu", B16, B16, B16, U32, 64, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 9, 40, 9, 16},
        {"fp16 causal r3 bias", F16, F16, F16, U64, 48, 3, 1, causal(3, 1), 1, Lengths::UNIFORM, 9, 40, 9, 16},
        {"fp32 same r3 no epilogue", F32, F32, F32, U32, 16, 3, 1, same(3, 1), 0, Lengths::UNIFORM, 7, 33, 7, 4},
        {"bf16 same r4 (even kernel) relu", B16, B16, B16, U32, 24, 4, 1, same(4, 1), 2, Lengths::UNIFORM, 7, 33, 7, 4},
        {"bf16 no pre padding r5 relu", B16, B16, B16, U32, 8, 5, 1, 0, 2, Lengths::UNIFORM, 7, 33, 7, 4},
        {"fp32 r2 relu, lanes of one value", F32, F32, F32, U32, 12, 2, 1, 1, 2, Lengths::UNIFORM, 6, 20, 6, 1},
        {"bf16 r9 (one channel per thread) bias", B16, B16, B16, U32, 32, 9, 1, causal(9, 1), 1, Lengths::UNIFORM, 5, 30, 5, 16},
        {"fp32 r5 same relu, rows shorter than the kernel", F32, F32, F32, U32, 16, 5, 1, same(5, 1), 2, Lengths::SHORT, 40, 6, 40, 4},
        {"bf16 r4 relu, mostly empty rows", B16, B16, B16, U64, 16, 4, 1, causal(4, 1), 2, Lengths::MOSTLY_EMPTY, 30, 12, 30, 4},
        {"fp32 r4 relu, partial batch", F32, F32, F32, U32, 16, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 9, 40, 5, 8},
        {"bf16 values, fp16 filter, fp32 output", B16, F16, F32, U32, 64, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 6, 30, 6, 16},
        {"fp32 odd channel count", F32, F32, F32, U32, 37, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 6, 30, 6, 8},
        {"bf16 one lane (no finish)", B16, B16, B16, U32, 32, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 6, 30, 6, 100000},
        // Gather only.
        {"fp32 dilation 7 relu", F32, F32, F32, U32, 12, 3, 7, causal(3, 7), 2, Lengths::UNIFORM, 6, 50, 6, 8},
        {"bf16 dilation 2 same relu", B16, B16, B16, U64, 40, 5, 2, same(5, 2), 2, Lengths::UNIFORM, 6, 50, 6, 8},
        {"fp32 r1 relu", F32, F32, F32, U32, 20, 1, 1, 0, 2, Lengths::UNIFORM, 5, 20, 5, 16},
    };
    uint32_t seed = 1827;
    for (const Case& c : cases) {
        std::vector<Taps> forms;
        if (c.dilation == 1 && c.kernel_width >= 2) forms.push_back(Taps::WINDOW);
        if (c.kernel_width <= 5) forms.push_back(Taps::GATHER);
        forms.push_back(Taps::WALK);
        for (Taps taps : forms) {
            const BackwardResult both = runBackwardCase(c, seed, taps, true, true);
            const BackwardResult one = runBackwardCase(c, seed, taps, seed % 2 == 1, seed % 2 == 0);
            if (taps != Taps::WINDOW) continue;
            // Several outputs per pass: every sum keeps its order, so dX has the same bits, and dW and dBias have them
            // where the lanes are the same (a lane length the case sets, not one the kernel's resident blocks set).
            for (uint32_t values_per_step : {2U, 4U, 8U, 16U}) {
                Case stepped = c;
                stepped.values_per_step = values_per_step;
                const BackwardResult several = runBackwardCase(stepped, seed, taps, true, true);
                const BackwardResult several_one = runBackwardCase(stepped, seed, taps, seed % 2 == 1, seed % 2 == 0);
                EXPECT_EQ(both.dx, several.dx) << c.name << ": dX with " << values_per_step << " outputs per pass";
                EXPECT_EQ(one.dx, several_one.dx) << c.name << ": dX with " << values_per_step << " outputs per pass";
                if (c.min_values_per_lane == 0) continue;
                EXPECT_EQ(both.dw, several.dw) << c.name << ": dW with " << values_per_step << " outputs per pass";
                EXPECT_EQ(both.dbias, several.dbias) << c.name << ": dBias with " << values_per_step << " outputs per pass";
                EXPECT_EQ(one.dw, several_one.dw) << c.name << ": dW with " << values_per_step << " outputs per pass";
                EXPECT_EQ(one.dbias, several_one.dbias) << c.name << ": dBias with " << values_per_step << " outputs per pass";
            }
        }
        ++seed;
    }
    // Gradients stored in 16 bits: by the finish, and by the main kernel of a one-lane launch.
    runBackwardCase(cases[1], 99, Taps::WINDOW, true, true, DataType::BF16);
    runBackwardCase(cases[13], 98, Taps::WINDOW, true, true, DataType::FP16);
    runBackwardCase(cases[1], 99, Taps::WALK, true, true, DataType::BF16);
    runBackwardCase(cases[13], 98, Taps::WALK, true, true, DataType::FP16);
}

TEST(DirectConv1dRaggedBackward, GradientsMatchReferenceOnLargeLaunchesAndRepeatBitwise) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, U32 = DataType::UINT32;
    const std::vector<Case> cases = {
        {"bf16 C 1024 r4 relu", B16, B16, B16, U32, 1024, 4, 1, causal(4, 1), 2, Lengths::UNIFORM, 24, 200, 24, 0},
        {"fp32 C 1000 r8 same relu", F32, F32, F32, U32, 1000, 8, 1, same(8, 1), 2, Lengths::UNIFORM, 16, 160, 16, 0},
        {"fp32 C 256 r3 relu (gather by the rule)", F32, F32, F32, U32, 256, 3, 1, causal(3, 1), 2, Lengths::UNIFORM, 32, 300, 32, 0},
        {"bf16 C 512 r31 same relu", B16, B16, B16, U32, 512, 31, 1, same(31, 1), 2, Lengths::UNIFORM, 12, 200, 12, 0},
    };
    uint32_t seed = 2827;
    for (const Case& c : cases) {
        RaggedBackwardSpec probe;
        probe.forward = forwardSpecOf(c, Taps::GATHER);
        const Taps taps = DirectConv1d::preferredTaps(probe);
        const BackwardResult first = runBackwardCase(c, seed, taps, true, true);
        const BackwardResult second = runBackwardCase(c, seed, taps, true, true);
        EXPECT_TRUE(first.finished_in_a_second_launch) << c.name << ": expected a launch of several lanes";
        EXPECT_EQ(first.dw, second.dw) << c.name << ": dW is not bitwise reproducible";
        EXPECT_EQ(first.dbias, second.dbias) << c.name << ": dBias is not bitwise reproducible";
        EXPECT_EQ(first.dx, second.dx) << c.name;
        if (taps == Taps::WINDOW) {
            // Four outputs per pass: checked against the reference, and dX against one output per pass, bit for bit.
            Case stepped = c;
            stepped.values_per_step = 4;
            const BackwardResult several = runBackwardCase(stepped, seed, taps, true, true);
            EXPECT_EQ(first.dx, several.dx) << c.name << ": dX with four outputs per pass";
        }
        ++seed;
    }
}

TEST(DirectConv1dRaggedBackward, ALaunchOfOneLaneNeedsNoFinish) {
    RaggedBackwardSpec spec;
    spec.forward.input_dtype = spec.forward.filter_dtype = spec.forward.output_dtype = DataType::FP32;
    spec.forward.offsets_dtype = DataType::UINT32;
    spec.forward.channels = 64;
    spec.forward.kernel_width = 4;
    spec.forward.pre_padding = 3;
    spec.forward.epilogue = Epilogue::biasRelu(DataType::FP32);
    spec.forward.taps = Taps::WINDOW;
    RaggedDirectConv1dBackward conv(spec, 0);
    conv.setMinValuesPerLane(1000);
    ASSERT_EQ(conv.launchFor(300).lanes, 1U);
    EXPECT_FALSE(conv.needsFinish(300));
    EXPECT_EQ(conv.scratchElements(300), 0U);
    // 16 packets of 4 channels in lanes of 32 slots: a block holds 8 lanes and stores one set of sums for them.
    ASSERT_EQ(conv.lanesPerSum(), 8U);
    conv.setMinValuesPerLane(40);
    ASSERT_EQ(conv.launchFor(300).lanes, 8U);
    EXPECT_EQ(conv.sumSets(300), 1U);
    EXPECT_FALSE(conv.needsFinish(300)) << "eight lanes, one block: its sums are the gradient";
    EXPECT_EQ(conv.scratchElements(300), 0U);
    conv.setMinValuesPerLane(16);
    ASSERT_EQ(conv.launchFor(300).lanes, 19U);
    EXPECT_EQ(conv.sumSets(300), 3U);
    EXPECT_TRUE(conv.needsFinish(300));
    EXPECT_EQ(conv.scratchElements(300), 3U * 64U * 5U);
    EXPECT_FALSE(conv.needsFinish(0));

    spec.filter_gradient = false;
    RaggedDirectConv1dBackward input_only(spec, 0);
    input_only.setMinValuesPerLane(16);
    EXPECT_FALSE(input_only.needsFinish(300));
    EXPECT_EQ(input_only.scratchElements(300), 0U);
}

TEST(DirectConv1dRaggedBackward, CountsTapsOnOnesAndRejectsArgumentsThatDoNotMatchTheKernel) {
    Stream stream(0);
    RaggedBackwardSpec spec;
    spec.forward.input_dtype = spec.forward.filter_dtype = spec.forward.output_dtype = DataType::FP32;
    spec.forward.channels = 8;
    spec.forward.kernel_width = 3;
    spec.forward.pre_padding = 2;
    spec.forward.epilogue = Epilogue::bias(DataType::FP32);

    Tensor x = toGpu(DataType::FP32, {10, 8}, std::vector<float>(80, 1.0F), stream);
    Tensor dy = toGpu(DataType::FP32, {10, 8}, std::vector<float>(80, 1.0F), stream);
    Tensor offsets = offsetsToGpu(DataType::UINT32, {0, 4, 10}, 2, stream);
    Tensor filter = toGpu(DataType::FP32, {8, 1, 3}, std::vector<float>(24, 1.0F), stream);
    Tensor bias = toGpu(DataType::FP32, {8}, std::vector<float>(8, 0.0F), stream);

    // Row 0 has 4 values, row 1 has 6. With everything one, dX counts the row's outputs that read a value (causal r3:
    // itself and the next two), dW counts the outputs whose tap is inside the row, and dBias counts the outputs.
    const float dx_by_value[10] = {3, 3, 2, 1, 3, 3, 3, 3, 2, 1};
    const float dw_by_tap[3] = {6, 8, 10};
    for (Taps taps : {Taps::WINDOW, Taps::GATHER}) {
        spec.forward.taps = taps;
        RaggedDirectConv1dBackward conv(spec, 0);
        for (uint32_t min_lane : {1U, 100U}) {  // ten lanes; one lane
            SCOPED_TRACE(std::string(taps == Taps::WINDOW ? "window" : "gather") + ", lanes of at least " + std::to_string(min_lane));
            conv.setMinValuesPerLane(min_lane);
            // Two packets a lane: 32 slots with window taps (8 lanes a block, so ten lanes are two sets of sums and take
            // the finish), 2 slots with gather taps (128 lanes a block: one set).
            ASSERT_EQ(conv.lanesPerSum(), taps == Taps::WINDOW ? 8U : 128U);
            ASSERT_EQ(conv.launchFor(10).lanes, min_lane == 1U ? 10U : 1U);
            ASSERT_EQ(conv.needsFinish(10), taps == Taps::WINDOW && min_lane == 1U);
            Tensor dx = toGpu(DataType::FP32, {10, 8}, std::vector<float>(80, kUntouched), stream);
            Tensor dw = toGpu(DataType::FP32, {8, 1, 3}, std::vector<float>(24, kUntouched), stream);
            Tensor dbias = toGpu(DataType::FP32, {8}, std::vector<float>(8, kUntouched), stream);
            const uint64_t scratch_elements = std::max<uint64_t>(conv.scratchElements(10), 1);
            Tensor scratch = toGpu(DataType::FP32, {scratch_elements}, std::vector<float>(scratch_elements, kUntouched), stream);

            // No active values: nothing is launched and nothing is checked.
            EXPECT_NO_THROW(conv.run(x, dy, offsets, filter, {bias}, dx, dw, dbias, scratch, 0, 0, stream));
            stream.synchronize();
            for (float value : fromGpu(dx, stream)) ASSERT_EQ(value, kUntouched);

            EXPECT_THROW(conv.run(x, dy, offsets, filter, {bias}, dx, dw, dbias, scratch, 10, 0, stream), std::invalid_argument);
            EXPECT_THROW(conv.run(x, dy, offsets, filter, {}, dx, dw, dbias, scratch, 10, 2, stream), std::invalid_argument);
            EXPECT_THROW(conv.run(x, dy, offsets, filter, {bias}, dx, dw, dbias, scratch, 11, 2, stream), std::invalid_argument);
            EXPECT_THROW(conv.run(x, dy, offsets, filter, {bias}, dx, dw, dbias, scratch, 10, 3, stream), std::invalid_argument);
            Tensor bf16_dy = toGpu(DataType::BF16, {10, 8}, std::vector<float>(80, 1.0F), stream);
            EXPECT_THROW(conv.run(x, bf16_dy, offsets, filter, {bias}, dx, dw, dbias, scratch, 10, 2, stream), std::invalid_argument);
            Tensor small_dw = toGpu(DataType::FP32, {8, 1, 2}, std::vector<float>(16, kUntouched), stream);
            EXPECT_THROW(conv.run(x, dy, offsets, filter, {bias}, dx, small_dw, dbias, scratch, 10, 2, stream), std::invalid_argument);
            Tensor bf16_dbias = toGpu(DataType::BF16, {8}, std::vector<float>(8, kUntouched), stream);
            EXPECT_THROW(conv.run(x, dy, offsets, filter, {bias}, dx, dw, bf16_dbias, scratch, 10, 2, stream), std::invalid_argument);
            if (conv.needsFinish(10)) {
                Tensor small_scratch = toGpu(DataType::FP32, {scratch_elements - 1}, std::vector<float>(scratch_elements - 1, 0.0F), stream);
                EXPECT_THROW(conv.run(x, dy, offsets, filter, {bias}, dx, dw, dbias, small_scratch, 10, 2, stream), std::invalid_argument);
            } else {
                EXPECT_THROW(conv.finish(scratch, dw, dbias, 10, stream), std::invalid_argument);  // this launch has none
            }

            EXPECT_NO_THROW(conv.run(x, dy, offsets, filter, {bias}, dx, dw, dbias, scratch, 10, 2, stream));
            stream.synchronize();
            const std::vector<float> got_dx = fromGpu(dx, stream), got_dw = fromGpu(dw, stream), got_dbias = fromGpu(dbias, stream);
            for (uint64_t t = 0; t < 10; ++t) {
                for (uint64_t channel = 0; channel < 8; ++channel) EXPECT_EQ(got_dx[t * 8 + channel], dx_by_value[t]) << "value " << t;
            }
            for (uint64_t channel = 0; channel < 8; ++channel) {
                for (uint32_t k = 0; k < 3; ++k) EXPECT_EQ(got_dw[channel * 3 + k], dw_by_tap[k]) << "channel " << channel << " tap " << k;
                EXPECT_EQ(got_dbias[channel], 10.0F) << "channel " << channel;
            }
        }
    }
}

TEST(DirectConv1dRaggedBackwardSource, ABlockOfSeveralLanesAddsTheirSums) {
    RaggedBackwardSpec spec;
    RaggedForwardSpec& forward = spec.forward;
    forward.input_dtype = forward.filter_dtype = forward.output_dtype = DataType::BF16;
    forward.offsets_dtype = DataType::UINT32;
    forward.channels = 256;
    forward.kernel_width = 3;
    forward.pre_padding = 2;
    forward.epilogue = Epilogue::biasRelu(DataType::BF16);
    forward.taps = Taps::WINDOW;

    // 64 strands a lane: four lanes a block. Every thread reaches the one barrier, so no strand returns early; the
    // first lane's strands add the four lanes' sums and store one set per block.
    DirectConv1d::RaggedBackwardSource source = DirectConv1d::emitRaggedBackward(spec);
    EXPECT_EQ(source.lane_slots, 64U);
    EXPECT_EQ(source.lanes_per_sum, 4U);
    EXPECT_EQ(DirectConv1d::raggedLanesPerSum(spec), 4U);
    EXPECT_EQ(source.scratch_values_per_sum, 256U * 4U);
    EXPECT_EQ(occurrences(source.source, "__syncthreads();"), 1U);
    EXPECT_EQ(source.source.find("return;"), std::string::npos);
    EXPECT_NE(source.source.find("constexpr unsigned int LANES_PER_BLOCK = 4U;"), std::string::npos);
    EXPECT_NE(source.source.find("__shared__ float sums[16U * THREADS];"), std::string::npos);
    EXPECT_NE(source.source.find("const bool live = slot < PACKETS_PER_ROW && t_begin < active;"), std::string::npos);
    EXPECT_NE(source.source.find("if (live && threadIdx.x < LANE_SLOTS) {"), std::string::npos);
    EXPECT_NE(source.source.find("sum += sums[i * THREADS + threadIdx.x + other * LANE_SLOTS];"), std::string::npos);

    // Nothing to add without the filter gradient, and nothing a block can add where a lane does not divide it or
    // fills it.
    spec.filter_gradient = false;
    EXPECT_EQ(DirectConv1d::raggedLanesPerSum(spec), 1U);
    EXPECT_EQ(DirectConv1d::emitRaggedBackward(spec).source.find("__syncthreads"), std::string::npos);
    spec.filter_gradient = true;
    forward.channels = 384;  // 96 slots
    EXPECT_EQ(DirectConv1d::raggedLanesPerSum(spec), 1U);
    forward.channels = 1024;  // 256 slots
    EXPECT_EQ(DirectConv1d::raggedLanesPerSum(spec), 1U);
    forward.channels = 64;  // 16 packets in 32 slots
    EXPECT_EQ(DirectConv1d::raggedLanesPerSum(spec), 8U);
    forward.taps = Taps::GATHER;  // 16 slots
    EXPECT_EQ(DirectConv1d::raggedLanesPerSum(spec), 16U);

    // The tap rule: a window wherever there is one.
    forward.channels = 256;
    EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::WINDOW);
    forward.kernel_width = 2;
    forward.pre_padding = 1;
    EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::WINDOW);
    forward.kernel_width = 3;
    forward.dilation = 2;
    forward.pre_padding = 4;
    EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::GATHER);
    forward.dilation = 1;
    forward.kernel_width = 1;
    forward.pre_padding = 0;
    EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::GATHER);
}

TEST(DirectConv1d, ReportsTheRegistersAThreadUses) {
    RaggedBackwardSpec spec;
    spec.forward.input_dtype = spec.forward.filter_dtype = spec.forward.output_dtype = DataType::BF16;
    spec.forward.offsets_dtype = DataType::UINT32;
    spec.forward.channels = 1024;
    spec.forward.kernel_width = 4;
    spec.forward.pre_padding = 3;
    spec.forward.epilogue = Epilogue::biasRelu(DataType::BF16);
    spec.forward.taps = Taps::WINDOW;
    const RaggedDirectConv1dForward forward(spec.forward, 0);
    const RaggedDirectConv1dBackward backward(spec, 0);
    for (uint32_t registers : {forward.registersPerThread(), backward.registersPerThread()}) {
        EXPECT_GT(registers, 0U);
        EXPECT_LE(registers, 255U);
    }
    // The blocks an SM holds fit its 65536 registers.
    EXPECT_LE(static_cast<uint64_t>(forward.blocksPerSm()) * 256 * forward.registersPerThread(), 65536U);
    EXPECT_LE(static_cast<uint64_t>(backward.blocksPerSm()) * 256 * backward.registersPerThread(), 65536U);
    // The backward keeps both windows and the sums: more registers than the forward.
    EXPECT_GT(backward.registersPerThread(), forward.registersPerThread());
}

TEST(DirectConv1d, TuningTheResidentBlocksByTimingKeepsTheResult) {
    Stream stream(0);
    RaggedForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    spec.offsets_dtype = DataType::UINT32;
    spec.channels = 1024;
    spec.kernel_width = 4;
    spec.pre_padding = 3;
    spec.epilogue = Epilogue::biasRelu(DataType::BF16);
    spec.taps = Taps::WINDOW;
    RaggedDirectConv1dForward conv(spec, 0);

    const uint64_t rows = 16, row_length = 256, active = rows * row_length, C = spec.channels;
    std::mt19937 rng(1828);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    std::vector<float> x(active * C), filter(C * 4), bias(C);
    for (float& value : x) value = uniform(rng);
    for (float& value : filter) value = uniform(rng);
    for (float& value : bias) value = uniform(rng);
    std::vector<uint64_t> row_offsets(rows + 1);
    for (uint64_t b = 0; b <= rows; ++b) row_offsets[b] = b * row_length;
    Tensor gpu_x = toGpu(DataType::BF16, {active, C}, x, stream);
    Tensor gpu_offsets = offsetsToGpu(DataType::UINT32, row_offsets, rows, stream);
    Tensor gpu_filter = toGpu(DataType::BF16, {C, 1, 4}, filter, stream);
    Tensor gpu_bias = toGpu(DataType::BF16, {C}, bias, stream);
    Tensor gpu_y = toGpu(DataType::BF16, {active, C}, std::vector<float>(active * C, kUntouched), stream);
    const auto run = [&]() { conv.run(gpu_x, gpu_offsets, gpu_filter, {gpu_bias}, gpu_y, active, rows, stream); };

    run();
    stream.synchronize();
    const std::vector<float> before = fromGpu(gpu_y, stream);

    const DirectConv1dTuning tuning = conv.tuneBlocksPerSm(run, stream);
    EXPECT_EQ(tuning.natural_blocks_per_sm, conv.naturalBlocksPerSm());
    EXPECT_GT(tuning.natural_microseconds, 0.0);
    if (tuning.blocks_per_sm == 0) {
        EXPECT_EQ(conv.blocksPerSm(), conv.naturalBlocksPerSm()) << "no cap won: none is left set";
        EXPECT_EQ(tuning.microseconds, tuning.natural_microseconds);
    } else {
        EXPECT_GE(tuning.blocks_per_sm, 2U);
        EXPECT_LT(tuning.blocks_per_sm, conv.naturalBlocksPerSm());
        EXPECT_EQ(conv.blocksPerSm(), tuning.blocks_per_sm);
        EXPECT_LE(tuning.microseconds, tuning.natural_microseconds * 0.97) << "a cap stays only if it wins by the margin";
    }
    // A gain no cap can reach leaves the kernel uncapped.
    EXPECT_EQ(conv.tuneBlocksPerSm(run, stream, 0.99).blocks_per_sm, 0U);
    EXPECT_EQ(conv.blocksPerSm(), conv.naturalBlocksPerSm());
    EXPECT_THROW(conv.tuneBlocksPerSm(run, stream, 1.0), std::invalid_argument);
    EXPECT_THROW(conv.tuneBlocksPerSm(std::function<void()>(), stream), std::invalid_argument);

    conv.setMaxBlocksPerSm(tuning.blocks_per_sm);
    run();
    stream.synchronize();
    EXPECT_EQ(fromGpu(gpu_y, stream), before) << "the launch layout does not change a forward result";
}

TEST(DirectConv1d, EqualSourcesShareOneCompiledModule) {
    RaggedForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = DataType::BF16;
    spec.channels = 744;  // a shape no other test keeps alive
    spec.kernel_width = 3;
    spec.pre_padding = 2;
    const uint64_t before = directConv1dModulesCompiled();
    {
        RaggedDirectConv1dForward first(spec, 0);
        EXPECT_EQ(directConv1dModulesCompiled(), before + 1);
        RaggedDirectConv1dForward second(spec, 0);
        EXPECT_EQ(directConv1dModulesCompiled(), before + 1) << "an equal source compiled again";
        EXPECT_LT(second.compileMilliseconds(), first.compileMilliseconds());
        EXPECT_EQ(second.residentBlocks(), first.residentBlocks());
        RaggedForwardSpec other = spec;
        other.kernel_width = 5;
        other.pre_padding = 4;
        RaggedDirectConv1dForward third(other, 0);
        EXPECT_EQ(directConv1dModulesCompiled(), before + 2);
    }
    // The module went with its last kernel: the same source compiles again.
    RaggedDirectConv1dForward again(spec, 0);
    EXPECT_EQ(directConv1dModulesCompiled(), before + 3);
}

// Past kMaxKernelWidth taps the backward is a plan of kernels, not one: dZ by the forward with dY as a value operand,
// dX by the forward on dZ with the filter reversed, and dW with dBias by a kernel whose blocks hold every lane.
TEST(DirectConv1dRaggedBackwardSource, AWideBackwardIsAPlanOfKernels) {
    RaggedBackwardSpec spec;
    spec.forward.input_dtype = spec.forward.filter_dtype = spec.forward.output_dtype = DataType::BF16;
    spec.forward.channels = 24;
    spec.forward.kernel_width = 100;
    spec.forward.dilation = 2;
    spec.forward.pre_padding = 150;
    spec.forward.epilogue = Epilogue::biasRelu(DataType::BF16);
    spec.filter_gradient_dtype = spec.bias_gradient_dtype = DataType::FP32;
    EXPECT_THROW((void)DirectConv1d::emitRaggedBackward(spec), std::invalid_argument);
    EXPECT_EQ(DirectConv1d::preferredTaps(spec), Taps::GATHER);
    EXPECT_EQ(DirectConv1d::preferredValuesPerStep(spec), 1U);
    EXPECT_EQ(DirectConv1d::preferredMaxPacketElements(spec), spec.forward.max_packet_elements);

    const DirectConv1d::RaggedWideBackwardPlan plan = DirectConv1d::planRaggedWideBackward(spec);
    ASSERT_TRUE(plan.preactivation_gradient);
    ASSERT_TRUE(plan.input_gradient);
    ASSERT_TRUE(plan.filter_gradient);
    EXPECT_EQ(plan.gradient_dtype, DataType::FP32);
    // dZ: the forward's geometry, FP32 out, dY times the derivative.
    EXPECT_EQ(plan.preactivation_gradient_spec.output_dtype, DataType::FP32);
    EXPECT_EQ(plan.preactivation_gradient_spec.pre_padding, 150U);
    EXPECT_FALSE(plan.preactivation_gradient_spec.reversed_filter);
    EXPECT_EQ(plan.preactivation_gradient_spec.epilogue.value_operands, std::vector<DataType>{DataType::BF16});
    const std::string dz = DirectConv1d::emitRaggedForward(plan.preactivation_gradient_spec).source;
    EXPECT_NE(dz.find("const __nv_bfloat16* e0, const __nv_bfloat16* v0, float* y,"), std::string::npos);
    EXPECT_NE(dz.find("const float r_0 = (v0_0 * ((acc_0 + e0_0) > 0.0f ? 1.0f : 0.0f));"), std::string::npos);
    // dX: dZ in, x's dtype out, the filter reversed, the zeros the convolution leaves after a row before it.
    EXPECT_EQ(plan.input_gradient_spec.input_dtype, DataType::FP32);
    EXPECT_EQ(plan.input_gradient_spec.output_dtype, DataType::BF16);
    EXPECT_TRUE(plan.input_gradient_spec.reversed_filter);
    EXPECT_EQ(plan.input_gradient_spec.pre_padding, 2U * 99U - 150U);
    EXPECT_TRUE(plan.input_gradient_spec.epilogue.channel_operands.empty());
    // dW and dBias.
    EXPECT_TRUE(plan.filter_gradient_spec.bias_gradient);
    EXPECT_EQ(plan.filter_gradient_spec.gradient_dtype, DataType::FP32);
    ASSERT_EQ(DirectConv1d::kWideGradientTapChunk, 16U);
    const DirectConv1d::RaggedWideFilterGradientSource dw = DirectConv1d::emitRaggedWideFilterGradient(plan.filter_gradient_spec);
    EXPECT_EQ(dw.kernel_name, "thor_direct_conv1d_ragged_wide_filter_gradient");
    EXPECT_EQ(dw.chunks, 7U);  // 6 of 16 taps and one of 4
    EXPECT_EQ(dw.slots, 24U * 7U);
    EXPECT_NE(dw.source.find("const __nv_bfloat16* x, const float* dz, const unsigned int* offsets, float* dw, float* dbias,"), std::string::npos);
    EXPECT_NE(dw.source.find("__shared__ float sums[17U * THREADS];"), std::string::npos);
    EXPECT_NE(dw.source.find("const unsigned int slots_per_block = THREADS / lanes;"), std::string::npos);
    EXPECT_NE(dw.source.find("const long long shift = static_cast<long long>(k0) * DILATION - PRE;"), std::string::npos);
    // A whole chunk's walk and the last chunk's: 16 + 4 taps, each loaded unchecked and checked.
    EXPECT_EQ(occurrences(dw.source, "] = x_c[tap_at + ("), 0U);
    EXPECT_EQ(occurrences(dw.source, " = x_c[tap_at + ("), 2U * 20U);
    EXPECT_EQ(occurrences(dw.source, " = fmaf(g, "), 20U);
    EXPECT_EQ(occurrences(dw.source, "db += g;"), 2U);
    EXPECT_EQ(occurrences(dw.source, "__syncthreads();"), 1U);
    // Every thread reaches the barrier: nothing returns before it.
    EXPECT_GT(dw.source.find("return;"), dw.source.find("__syncthreads();"));
    EXPECT_NE(dw.source.find("for (unsigned int other = 1U; other < lanes; ++other) sum += sums[i * THREADS + threadIdx.x + other * slots_per_block];"),
              std::string::npos);

    // No derivative: no dZ kernel, and dX and dW read dY in its own dtype. No bias: no bias sum.
    spec.forward.epilogue = Epilogue::none();
    spec.input_gradient = false;
    const DirectConv1d::RaggedWideBackwardPlan plain = DirectConv1d::planRaggedWideBackward(spec);
    EXPECT_FALSE(plain.preactivation_gradient);
    EXPECT_FALSE(plain.input_gradient);
    EXPECT_EQ(plain.gradient_dtype, DataType::BF16);
    const std::string plain_dw = DirectConv1d::emitRaggedWideFilterGradient(plain.filter_gradient_spec).source;
    EXPECT_NE(plain_dw.find("const __nv_bfloat16* dz,"), std::string::npos);
    EXPECT_NE(plain_dw.find("__shared__ float sums[16U * THREADS];"), std::string::npos);
    EXPECT_EQ(plain_dw.find("db += g;"), std::string::npos);

    // At dilation 1 the plan's kernels take eight values a pass: the filter gradient's chunk of 16 taps is 23 loads of x
    // and 8 of dZ for 128 multiply-adds, each tap's sum taking its outputs in order.
    spec.forward.dilation = 1;
    spec.forward.pre_padding = 99;
    spec.forward.epilogue = Epilogue::biasRelu(DataType::BF16);
    spec.input_gradient = true;
    const DirectConv1d::RaggedWideBackwardPlan stepped = DirectConv1d::planRaggedWideBackward(spec);
    EXPECT_EQ(stepped.preactivation_gradient_spec.values_per_step, 8U);
    EXPECT_EQ(stepped.input_gradient_spec.values_per_step, 8U);
    EXPECT_EQ(stepped.filter_gradient_spec.values_per_step, 8U);
    EXPECT_EQ(plan.filter_gradient_spec.values_per_step, 1U);  // dilation 2
    const DirectConv1d::RaggedWideFilterGradientSource stepped_dw = DirectConv1d::emitRaggedWideFilterGradient(stepped.filter_gradient_spec);
    EXPECT_EQ(stepped_dw.values_per_step, 8U);
    EXPECT_EQ(occurrences(stepped_dw.source, "for (; t + 8LL <= run_end; t += 8LL, at += 192LL, tap_at += 192LL) {"), 2U);
    // A row's or the lane's last outputs: one more pass that loads and adds the ones left alone.
    EXPECT_EQ(occurrences(stepped_dw.source, "for (; t < run_end; ++t, at += CHANNELS, tap_at += CHANNELS) {"), 0U);
    EXPECT_EQ(occurrences(stepped_dw.source, "if (t < run_end) {"), 2U);
    EXPECT_EQ(occurrences(stepped_dw.source, "const float g7 = left > 7LL ? dz_c[at + (168LL)] : 0.0f;"), 2U);
    EXPECT_EQ(occurrences(stepped_dw.source, "if (left > 7LL) {"), 2U);
    EXPECT_NE(stepped_dw.source.find("if (p0 >= row_begin && p0 + 22LL < row_end) {"), std::string::npos);
    EXPECT_NE(stepped_dw.source.find("s15 = fmaf(g7, d22, s15);"), std::string::npos);
    EXPECT_GT(stepped_dw.source.find("s0 = fmaf(g1, d1, s0);"), stepped_dw.source.find("s0 = fmaf(g0, d0, s0);"));
    EXPECT_EQ(occurrences(stepped_dw.source, "__syncthreads();"), 1U);
    EXPECT_GT(stepped_dw.source.find("return;"), stepped_dw.source.find("__syncthreads();"));

    // 64 taps is still the one kernel.
    spec.forward.epilogue = Epilogue::none();
    spec.input_gradient = false;
    spec.forward.kernel_width = DirectConv1d::kMaxKernelWidth;
    spec.forward.dilation = 1;
    spec.forward.pre_padding = 0;
    EXPECT_THROW((void)DirectConv1d::planRaggedWideBackward(spec), std::invalid_argument);
    EXPECT_NO_THROW((void)DirectConv1d::emitRaggedBackward(spec));
}

// The gradients of depthwise filters wider than kMaxKernelWidth taps, on the GPU against the CPU, with and without a
// derivative (the dZ kernel), each gradient alone, 16-bit gradients, one lane and the launch's own.
TEST(DirectConv1dRaggedBackward, AWideFiltersGradientsMatchReferenceAndRepeatBitwise) {
    const DataType F32 = DataType::FP32, B16 = DataType::BF16, F16 = DataType::FP16;
    const DataType U32 = DataType::UINT32, U64 = DataType::UINT64;
    const std::vector<Case> cases = {
        // name, in, filter, out, offsets, C, R, d, pre, epilogue, lengths, rows, max_row, valid_rows, min lane
        {"bf16 causal r65 relu", B16, B16, B16, U32, 16, 65, 1, causal(65, 1), 2, Lengths::UNIFORM, 6, 200, 6, 4},
        {"fp32 same r80 bias", F32, F32, F32, U32, 8, 80, 1, same(80, 1), 1, Lengths::UNIFORM, 5, 300, 5, 8},
        {"bf16 causal r97 dilation 2 relu", B16, B16, B16, U32, 12, 97, 2, causal(97, 2), 2, Lengths::UNIFORM, 4, 500, 4, 16},
        {"fp16 same r128 full rows no epilogue", F16, F16, F16, U64, 24, 128, 1, same(128, 1), 0, Lengths::FULL, 3, 400, 3, 0},
        {"fp32 no pre padding r66, odd channels, relu", F32, F32, F32, U32, 5, 66, 1, 0, 2, Lengths::UNIFORM, 5, 200, 5, 4},
        {"rows shorter than the kernel", F32, F32, F32, U32, 16, 70, 1, causal(70, 1), 2, Lengths::SHORT, 40, 9, 40, 1},
        {"partial batch, packets capped at 2", B16, B16, B16, U32, 32, 66, 1, causal(66, 1), 2, Lengths::UNIFORM, 8, 150, 3, 16, 1.0, 2},
        {"bf16 values, fp16 filter, fp32 output, one lane", B16, F16, F32, U32, 8, 129, 1, causal(129, 1), 2, Lengths::UNIFORM, 4, 300, 4, 100000},
        {"bf16 C 256 r72 relu, the launch's own lanes", B16, B16, B16, U32, 256, 72, 1, same(72, 1), 2, Lengths::UNIFORM, 6, 256, 6, 0},
        {"mostly empty rows", F32, F32, F32, U64, 8, 67, 1, causal(67, 1), 2, Lengths::MOSTLY_EMPTY, 30, 90, 30, 4},
    };
    uint32_t seed = 3914;
    for (const Case& c : cases) {
        const BackwardResult both = runBackwardCase(c, seed, Taps::GATHER, true, true);
        const BackwardResult again = runBackwardCase(c, seed, Taps::GATHER, true, true);
        EXPECT_FALSE(both.finished_in_a_second_launch) << c.name << ": a wide backward has no finish";
        EXPECT_EQ(both.dx, again.dx) << c.name << ": dX is not bitwise reproducible";
        EXPECT_EQ(both.dw, again.dw) << c.name << ": dW is not bitwise reproducible";
        EXPECT_EQ(both.dbias, again.dbias) << c.name << ": dBias is not bitwise reproducible";
        // One gradient alone is the same kernel as with the other: the same bits.
        const BackwardResult input_only = runBackwardCase(c, seed, Taps::GATHER, true, false);
        const BackwardResult filter_only = runBackwardCase(c, seed, Taps::GATHER, false, true);
        EXPECT_EQ(both.dx, input_only.dx) << c.name << ": dX alone";
        EXPECT_EQ(both.dw, filter_only.dw) << c.name << ": dW alone";
        EXPECT_EQ(both.dbias, filter_only.dbias) << c.name << ": dBias alone";
        // Walk taps to the widest filter they take: dX is the same sums, dW and dBias another order's.
        if (c.kernel_width <= DirectConv1d::kMaxChannelsLastKernelWidth) {
            Case walked = c;
            const BackwardResult walk = runBackwardCase(walked, seed, Taps::WALK, true, true);
            const BackwardResult walk_again = runBackwardCase(walked, seed, Taps::WALK, true, true);
            EXPECT_EQ(both.dx, walk.dx) << c.name << ": dX with walk taps";
            EXPECT_EQ(walk.dw, walk_again.dw) << c.name << ": dW with walk taps is not bitwise reproducible";
            EXPECT_EQ(walk.dbias, walk_again.dbias) << c.name << ": dBias with walk taps is not bitwise reproducible";
            EXPECT_EQ(walk.dw, runBackwardCase(walked, seed, Taps::WALK, false, true).dw) << c.name << ": dW alone with walk taps";
        }
        ++seed;
    }
    // Gradients stored in 16 bits.
    runBackwardCase(cases[0], 99, Taps::GATHER, true, true, DataType::BF16);
    runBackwardCase(cases[7], 98, Taps::GATHER, true, true, DataType::FP16);
}

// Walk taps' backward: no filter by tap, dZ and then a set of sums a lane in scratch, and a finish that can be run alone.
TEST(DirectConv1dRaggedBackward, AWalkingBackwardStoresASetOfSumsALane) {
    RaggedBackwardSpec spec;
    spec.forward.input_dtype = spec.forward.filter_dtype = spec.forward.output_dtype = DataType::FP32;
    spec.forward.channels = 6;
    spec.forward.kernel_width = 70;
    spec.forward.pre_padding = 69;
    spec.forward.epilogue = Epilogue::biasRelu(DataType::FP32);
    spec.forward.taps = DirectConv1d::preferredTaps(spec);
    ASSERT_EQ(spec.forward.taps, Taps::WALK);
    RaggedDirectConv1dBackward relu(spec, 0);
    EXPECT_TRUE(relu.wide());
    EXPECT_EQ(relu.wideGradientLanes(1000), 0U);
    relu.setMinValuesPerLane(4);
    EXPECT_EQ(relu.sumSets(10), 3U);
    EXPECT_TRUE(relu.needsFinish(10));
    EXPECT_FALSE(relu.needsFinish(4));
    EXPECT_EQ(relu.scratchElements(0), 0U);
    EXPECT_EQ(relu.scratchElements(4), 24U);
    EXPECT_EQ(relu.scratchElements(10), 60U + 3U * 6U * 71U);
    for (const uint64_t values : {1ULL, 40ULL, 5000ULL, 1000000ULL}) EXPECT_LE(relu.scratchElements(values), relu.maxScratchElements(values)) << values;
    EXPECT_THROW((void)relu.maxScratchElements(), std::invalid_argument);
    // Without a derivative there is no dZ, and the most scratch is the most lanes' sets.
    spec.forward.epilogue = Epilogue::bias(DataType::FP32);
    spec.input_gradient = false;
    RaggedDirectConv1dBackward filter_only(spec, 0);
    filter_only.setMinValuesPerLane(4);
    EXPECT_EQ(filter_only.launchFor(4000).lanes, filter_only.sumSets(4000));
    EXPECT_EQ(filter_only.scratchElements(10), 3U * 6U * 71U);
    EXPECT_GE(filter_only.maxScratchElements(), filter_only.scratchElements(1000000));

    // On ones, rows of 4 and 6, causal: dBias the 10 outputs, dW of tap 69 - j those with a value j before them in the row.
    Stream stream(0);
    const uint64_t C = 6;
    Tensor x = toGpu(DataType::FP32, {10, C}, std::vector<float>(10 * C, 1.0F), stream);
    Tensor dy = toGpu(DataType::FP32, {10, C}, std::vector<float>(10 * C, 1.0F), stream);
    Tensor offsets = offsetsToGpu(DataType::UINT32, {0, 4, 10}, 2, stream);
    Tensor filter = toGpu(DataType::FP32, {C, 1, 70}, std::vector<float>(C * 70, 1.0F), stream);
    Tensor bias = toGpu(DataType::FP32, {C}, std::vector<float>(C, 0.5F), stream);
    Tensor dx = toGpu(DataType::FP32, {10, C}, std::vector<float>(10 * C, kUntouched), stream);
    Tensor dw = toGpu(DataType::FP32, {C, 1, 70}, std::vector<float>(C * 70, kUntouched), stream);
    Tensor dbias = toGpu(DataType::FP32, {C}, std::vector<float>(C, kUntouched), stream);
    Tensor scratch = toGpu(DataType::FP32, {relu.scratchElements(10)}, std::vector<float>(relu.scratchElements(10), 0.0F), stream);
    relu.run(x, dy, offsets, filter, {bias}, dx, dw, dbias, scratch, 10, 2, stream);
    for (int again = 0; again < 2; ++again) {
        stream.synchronize();
        const std::vector<float> got_dw = fromGpu(dw, stream), got_dbias = fromGpu(dbias, stream);
        for (uint64_t c = 0; c < C; ++c) {
            EXPECT_EQ(got_dbias[c], 10.0F);
            for (int k = 0; k < 70; ++k) EXPECT_EQ(got_dw[c * 70 + static_cast<uint64_t>(k)], static_cast<float>(std::max(k - 65, 0) + std::max(k - 63, 0)));
        }
        if (again == 0) relu.finish(scratch, dw, dbias, 10, stream);  // the second launch alone, on the sets the run left
    }
}

// A wide backward's scratch is its filter by tap and dZ, its launch has no finish, and its arguments are checked.
TEST(DirectConv1dRaggedBackward, AWideBackwardSizesItsScratchByTheActiveValues) {
    RaggedBackwardSpec spec;
    spec.forward.input_dtype = spec.forward.filter_dtype = spec.forward.output_dtype = DataType::FP32;
    spec.forward.channels = 6;
    spec.forward.kernel_width = 70;
    spec.forward.pre_padding = 69;
    spec.forward.epilogue = Epilogue::biasRelu(DataType::FP32);
    RaggedDirectConv1dBackward relu(spec, 0);
    EXPECT_TRUE(relu.wide());
    EXPECT_TRUE(relu.biasGradient());
    EXPECT_FALSE(relu.needsFinish(1000));
    EXPECT_EQ(relu.scratchElements(0), 0U);
    // 6 x 70 taps by tap, then 6 values a value, each in whole 16-byte groups.
    EXPECT_EQ(relu.scratchElements(10), 420U + 60U);
    EXPECT_EQ(relu.scratchElements(11), 420U + 68U);
    EXPECT_EQ(relu.maxScratchElements(11), 420U + 68U);
    EXPECT_THROW((void)relu.maxScratchElements(), std::invalid_argument);
    // The filter gradient's lanes: a power of two, at most a block's threads, lanes of at least the minimum length.
    relu.setMinValuesPerLane(4);
    EXPECT_EQ(relu.wideGradientLanes(0), 0U);
    EXPECT_EQ(relu.wideGradientLanes(3), 1U);
    EXPECT_EQ(relu.wideGradientLanes(40), 8U);
    EXPECT_LE(relu.wideGradientLanes(1ULL << 30), 256U);
    relu.setMinValuesPerLane(100000);
    EXPECT_EQ(relu.wideGradientLanes(4000), 1U);

    // Without a derivative there is no dZ; with the filter gradient alone, no filter by tap either.
    spec.forward.epilogue = Epilogue::bias(DataType::FP32);
    RaggedDirectConv1dBackward plain(spec, 0);
    EXPECT_EQ(plain.scratchElements(10), 420U);
    EXPECT_EQ(plain.maxScratchElements(), 420U);
    spec.input_gradient = false;
    RaggedDirectConv1dBackward filter_only(spec, 0);
    EXPECT_EQ(filter_only.scratchElements(10), 0U);
    EXPECT_EQ(filter_only.launchFor(4000).lanes, filter_only.wideGradientLanes(4000));

    Stream stream(0);
    const uint64_t capacity = 20, C = 6;
    Tensor x = toGpu(DataType::FP32, {capacity, C}, std::vector<float>(capacity * C, 1.0F), stream);
    Tensor dy = toGpu(DataType::FP32, {capacity, C}, std::vector<float>(capacity * C, 1.0F), stream);
    Tensor offsets = offsetsToGpu(DataType::UINT32, {0, 4, 10}, 2, stream);
    Tensor filter = toGpu(DataType::FP32, {C, 1, 70}, std::vector<float>(C * 70, 1.0F), stream);
    Tensor bias = toGpu(DataType::FP32, {C}, std::vector<float>(C, 0.5F), stream);
    Tensor dx = toGpu(DataType::FP32, {capacity, C}, std::vector<float>(capacity * C, kUntouched), stream);
    Tensor dw = toGpu(DataType::FP32, {C, 1, 70}, std::vector<float>(C * 70, kUntouched), stream);
    Tensor dbias = toGpu(DataType::FP32, {C}, std::vector<float>(C, kUntouched), stream);
    Tensor scratch = toGpu(DataType::FP32, {relu.scratchElements(10)}, std::vector<float>(relu.scratchElements(10), 0.0F), stream);
    Tensor small = toGpu(DataType::FP32, {relu.scratchElements(10) - 4}, std::vector<float>(relu.scratchElements(10) - 4, 0.0F), stream);
    Tensor no_tensor;
    EXPECT_THROW(relu.run(x, dy, offsets, filter, {bias}, dx, dw, dbias, small, 10, 2, stream), std::invalid_argument);
    EXPECT_THROW(relu.run(x, dy, offsets, filter, {bias}, dx, dw, dbias, no_tensor, 10, 2, stream), std::invalid_argument);
    EXPECT_THROW(relu.run(x, dy, offsets, filter, {}, dx, dw, dbias, scratch, 10, 2, stream), std::invalid_argument);
    EXPECT_THROW(relu.run(x, dy, offsets, filter, {bias}, dx, dw, dbias, scratch, 21, 2, stream), std::invalid_argument);
    EXPECT_THROW(relu.finish(scratch, dw, dbias, 10, stream), std::invalid_argument);
    relu.run(x, dy, offsets, filter, {bias}, dx, dw, dbias, scratch, 10, 2, stream);
    stream.synchronize();
    // On ones (every pre-activation positive): causal, so tap 69 is the value itself and tap 69 - j the j-th before it.
    // Rows of 4 and 6: dBias is the 10 outputs; dW of tap 69 - j counts the outputs with a value j before them in
    // their row, (4 - j) + (6 - j) clipped at zero; dX of a value counts the outputs from it to its row's end.
    const std::vector<float> got_dw = fromGpu(dw, stream), got_dbias = fromGpu(dbias, stream), got_dx = fromGpu(dx, stream);
    for (uint64_t c = 0; c < C; ++c) {
        EXPECT_EQ(got_dbias[c], 10.0F);
        for (uint32_t k = 0; k < 70; ++k) {
            const int j = 69 - static_cast<int>(k);
            const float want = static_cast<float>(std::max(0, 4 - j) + std::max(0, 6 - j));
            EXPECT_EQ(got_dw[c * 70 + k], want) << "channel " << c << " tap " << k;
        }
    }
    const std::vector<uint64_t> row_ends = {4, 4, 4, 4, 10, 10, 10, 10, 10, 10};
    for (uint64_t u = 0; u < 10; ++u) {
        for (uint64_t c = 0; c < C; ++c) EXPECT_EQ(got_dx[u * C + c], static_cast<float>(row_ends[u] - u)) << "value " << u;
    }
    for (uint64_t i = 10 * C; i < capacity * C; ++i) EXPECT_EQ(got_dx[i], kUntouched);
}
