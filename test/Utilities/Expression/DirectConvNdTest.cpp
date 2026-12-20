// The direct depthwise forward kernels of rank 2 and 3 on dense channels-last tensors (DirectConvNd::ForwardSpec):
// x [N, H, W, C] or [N, D, H, W, C], filter [C, kernel..., 1], at any stride, dilation and padding. Every element of
// the active batch items is compared with a direct CPU evaluation in the kernel's order, and threads of other shapes
// with the rule's, bit for bit.

#include "Utilities/Expression/DirectConvNd.h"
#include "Utilities/Expression/DirectConvNdSource.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/RoundingSource.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;
using DirectConvNd::Epilogue;
using DirectConvNd::ForwardForm;
using DirectConvNd::ForwardLayout;
using DirectConvNd::ForwardSpec;

namespace {

// The spacing of a storage type's values next to zero: FP16's subnormals are 2^-24 apart.
double spacingAtZero(DataType dtype) { return dtype == DataType::FP16 ? 5.9604644775390625e-08 : 0.0; }

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

#define REQUIRE_CUDA_DEVICE()                                                              \
    do {                                                                                    \
        int cuda_device_count_for_test = 0;                                                 \
        if (cudaGetDeviceCount(&cuda_device_count_for_test) != cudaSuccess ||               \
            cuda_device_count_for_test <= 0) {                                              \
            GTEST_SKIP() << "A CUDA device is required for direct ConvNd execution tests."; \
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
    DataType input_dtype = DataType::BF16;
    DataType filter_dtype = DataType::BF16;
    DataType output_dtype = DataType::BF16;
    uint64_t channels = 16;            // the output's
    uint32_t channels_per_group = 1;   // a group's input channels (ForwardSpec::channels_per_group); with
    uint32_t outputs_per_group = 1;    // outputs_per_group both 1: depthwise
    std::vector<uint64_t> input_size;
    std::vector<uint32_t> kernel;
    std::vector<uint32_t> stride;       // empty: 1 on every axis
    std::vector<uint32_t> dilation;     // empty: 1 on every axis
    std::vector<uint32_t> pre_padding;  // empty: same padding, the smaller half before
    std::vector<uint32_t> post_padding;
    int epilogue = 2;  // 0 none, 1 bias, 2 bias + ReLU
    uint64_t batch = 2;
    uint64_t active = 2;          // batch items computed
    uint32_t steps_per_lane = 0;  // 0: the launch's own rule
    uint32_t rows_per_set = 0;    // the gradient kernel's batch items a thread; 0: the launch's own rule
    uint32_t max_packet_elements = 8;
    bool window = false;          // one window kernel (ForwardForm::Window), whatever the rule says; a thread's shape is set with it
    uint32_t window_outputs = 0;  // 0: the rule
    uint32_t sum_parts = 0;       // the gradient's kernels of the sums (GradientSpec::sum_parts); 0: the rule
    bool parts = false;           // the forward in window kernels over parts of the filter (ForwardForm::Parts); a
                                  // gradient's Z, for dZ (GradientSpec::forward)
    uint32_t part_count = 0;      // how many of them (ForwardSpec::part_count); 0: the rule
    std::optional<uint32_t> cut_axis;  // the axis a filter in parts is cut on (ForwardSpec::cut_axis); unset: the rule's
};

// The case with every geometry vector filled.
Case filled(Case c) {
    const size_t rank = c.input_size.size();
    if (c.stride.empty()) c.stride.assign(rank, 1);
    if (c.dilation.empty()) c.dilation.assign(rank, 1);
    if (c.pre_padding.empty()) {
        for (size_t axis = 0; axis < rank; ++axis) {
            const uint32_t reach = c.dilation[axis] * (c.kernel[axis] - 1);
            c.pre_padding.push_back(reach / 2);
            c.post_padding.push_back(reach - reach / 2);
        }
    }
    return c;
}

std::vector<uint64_t> outputSize(const Case& c) {
    std::vector<uint64_t> size;
    for (size_t axis = 0; axis < c.input_size.size(); ++axis) {
        const uint64_t reach = static_cast<uint64_t>(c.dilation[axis]) * (c.kernel[axis] - 1);
        size.push_back((c.input_size[axis] + c.pre_padding[axis] + c.post_padding[axis] - reach - 1) / c.stride[axis] + 1);
    }
    return size;
}

ForwardSpec specOf(const Case& c) {
    ForwardSpec spec;
    spec.input_dtype = c.input_dtype;
    spec.filter_dtype = c.filter_dtype;
    spec.output_dtype = c.output_dtype;
    spec.channels = c.channels;
    spec.channels_per_group = c.channels_per_group;
    spec.outputs_per_group = c.outputs_per_group;
    spec.input_size = c.input_size;
    spec.output_size = outputSize(c);
    spec.kernel = c.kernel;
    spec.stride = c.stride;
    spec.dilation = c.dilation;
    spec.pre_padding = c.pre_padding;
    spec.epilogue = c.epilogue == 0 ? Epilogue::none() : c.epilogue == 1 ? Epilogue::bias(c.input_dtype) : Epilogue::biasRelu(c.input_dtype);
    spec.max_packet_elements = c.max_packet_elements;
    // The rule's kernels (no form), unless a case asks for one kernel or for parts.
    if (c.window) spec.form = ForwardForm::Window;
    if (c.parts) spec.form = ForwardForm::Parts;
    spec.part_count = c.part_count;
    spec.cut_axis = c.cut_axis;
    spec.window_outputs = c.window_outputs;
    return spec;
}

uint64_t product(const std::vector<uint64_t>& sizes) {
    uint64_t result = 1;
    for (uint64_t size : sizes) result *= size;
    return result;
}

// Runs one case on the GPU, compares every element of the active batch items with a direct CPU evaluation, and
// returns y as stored (every batch item).
std::vector<float> runCase(const Case& unfilled, uint32_t seed) {
    const Case c = filled(unfilled);
    SCOPED_TRACE(c.name);
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    const size_t rank = c.input_size.size();
    const uint64_t C = c.channels;
    // A group's input and output channels, and x's channels (C where both are 1).
    const uint64_t cg = c.channels_per_group, m = c.outputs_per_group, C_in = C / m * cg;
    const std::vector<uint64_t> out_size = outputSize(c);
    const uint64_t in_positions = product(c.input_size), out_positions = product(out_size);
    uint64_t taps = 1;
    for (uint32_t k : c.kernel) taps *= k;

    // x: the active batch items as stored; NaN in the others.
    std::vector<float> x(c.batch * in_positions * C_in);
    for (uint64_t i = 0; i < x.size(); ++i)
        x[i] = i < c.active * in_positions * C_in ? stored(c.input_dtype, uniform(rng)) : std::numeric_limits<float>::quiet_NaN();
    std::vector<float> filter(C * taps * cg);
    for (float& value : filter) value = stored(c.filter_dtype, uniform(rng));
    std::vector<float> bias(C);
    for (float& value : bias) value = stored(c.input_dtype, uniform(rng));

    DirectConvNdForward conv(specOf(c), 0);
    conv.setStepsPerLane(c.steps_per_lane);
    const ForwardLayout& layout = conv.layout();
    EXPECT_LE(layout.block_threads, DirectConvNd::kMaxBlockThreads);
    EXPECT_GE(conv.blocksPerSm(), 1U);
    const DirectConvNdForward::Launch launch = conv.launchFor(c.active);
    EXPECT_EQ(launch.lanes, (out_size[0] + launch.steps_per_lane - 1) / launch.steps_per_lane);
    EXPECT_EQ(launch.grid_blocks, c.active * launch.lanes * layout.blocks_per_lane);
    if (c.steps_per_lane != 0) {
        EXPECT_EQ(launch.steps_per_lane, std::min<uint64_t>(c.steps_per_lane, out_size[0]));
    }

    std::vector<uint64_t> x_dims = {c.batch}, y_dims = {c.batch}, filter_dims = {C};
    x_dims.insert(x_dims.end(), c.input_size.begin(), c.input_size.end());
    x_dims.push_back(C_in);
    y_dims.insert(y_dims.end(), out_size.begin(), out_size.end());
    y_dims.push_back(C);
    filter_dims.insert(filter_dims.end(), c.kernel.begin(), c.kernel.end());
    filter_dims.push_back(cg);
    Tensor gpu_x = toGpu(c.input_dtype, x_dims, x, stream);
    Tensor gpu_filter = toGpu(c.filter_dtype, filter_dims, filter, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.input_dtype, {C}, bias, stream));
    Tensor gpu_y = toGpu(c.output_dtype, y_dims, std::vector<float>(c.batch * out_positions * C, kUntouched), stream);

    // A forward in parts keeps its sums between its kernels in y where y is FP32, else in a buffer: of the active
    // batch items' elements, and what it held is not read (NaN here).
    const uint64_t partial_elements = conv.partialElements(c.active);
    const bool in_parts = !conv.earlierParts().empty();
    EXPECT_EQ(in_parts, DirectConvNd::forwardParts(specOf(c)).size() > 1);
    if (c.parts) EXPECT_TRUE(in_parts);
    EXPECT_EQ(partial_elements, in_parts && c.output_dtype != DataType::FP32 ? c.active * out_positions * C : 0U);
    for (const std::unique_ptr<DirectConvNdForward>& part : conv.earlierParts()) {
        EXPECT_GE(part->blocksPerSm(), 1U);
        EXPECT_LE(part->layout().window_values, DirectConvNd::kWindowValueLimit);
    }
    Tensor gpu_partial = toGpu(DataType::FP32, {std::max<uint64_t>(partial_elements, 1)},
                               std::vector<float>(std::max<uint64_t>(partial_elements, 1), std::numeric_limits<float>::quiet_NaN()), stream);
    conv.run(gpu_x, gpu_filter, operands, gpu_y, c.active, stream, partial_elements != 0 ? &gpu_partial : nullptr);
    stream.synchronize();
    const std::vector<float> y = fromGpu(gpu_y, stream);

    const float rtol = c.output_dtype == DataType::FP32 ? 2.0e-5F : c.output_dtype == DataType::FP16 ? 2.0e-3F : 1.6e-2F;
    uint64_t failures = 0;
    std::vector<uint64_t> o(rank), t(rank);
    for (uint64_t n = 0; n < c.active; ++n) {
        for (uint64_t out = 0; out < out_positions; ++out) {
            // The output's position on each axis, the last axis fastest.
            uint64_t rest = out;
            for (size_t axis = rank; axis-- > 0;) {
                o[axis] = rest % out_size[axis];
                rest /= out_size[axis];
            }
            for (uint64_t channel = 0; channel < C; ++channel) {
                float acc = 0.0F;
                float magnitude = 0.0F;
                for (uint64_t tap = 0; tap < taps; ++tap) {
                    uint64_t tap_rest = tap;
                    for (size_t axis = rank; axis-- > 0;) {
                        t[axis] = tap_rest % c.kernel[axis];
                        tap_rest /= c.kernel[axis];
                    }
                    bool inside = true;
                    uint64_t in = 0;
                    for (size_t axis = 0; axis < rank; ++axis) {
                        const int64_t p = static_cast<int64_t>(o[axis] * c.stride[axis]) - c.pre_padding[axis] + static_cast<int64_t>(t[axis] * c.dilation[axis]);
                        inside = inside && p >= 0 && p < static_cast<int64_t>(c.input_size[axis]);
                        in = in * c.input_size[axis] + static_cast<uint64_t>(inside ? p : 0);
                    }
                    // The output channel's group's inputs at the tap: filter [C, taps..., cg].
                    for (uint64_t ci = 0; ci < cg; ++ci) {
                        const float value = inside ? x[(n * in_positions + in) * C_in + (channel / m) * cg + ci] : 0.0F;
                        const float weight = filter[(channel * taps + tap) * cg + ci];
                        acc = tap == 0 && ci == 0 ? weight * value : std::fmaf(weight, value, acc);
                        magnitude += std::fabs(weight * value);
                    }
                }
                if (c.epilogue != 0) {
                    acc += bias[channel];
                    magnitude += std::fabs(bias[channel]);
                }
                if (c.epilogue == 2) acc = std::max(acc, 0.0F);
                const float want = stored(c.output_dtype, acc);
                const float got = y[(n * out_positions + out) * C + channel];
                // The sum's own rounding (in FP32) plus one unit of the output format.
                const float tolerance =
                    4.0e-6F * magnitude + rtol * std::fabs(want) + static_cast<float>(spacingAtZero(c.output_dtype)) + 1.0e-30F;
                if (!(std::fabs(got - want) <= tolerance)) {
                    if (failures++ < 8)
                        ADD_FAILURE() << "batch item " << n << " output " << out << " channel " << channel << ": got " << got << ", want " << want;
                }
            }
        }
    }
    EXPECT_EQ(failures, 0U);

    uint64_t written_past_active = 0;
    for (uint64_t i = c.active * out_positions * C; i < y.size(); ++i) written_past_active += y[i] != kUntouched;
    EXPECT_EQ(written_past_active, 0U) << "the kernel wrote past the active batch items";
    return y;
}

uint64_t differingBits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    uint64_t different = 0;
    for (size_t i = 0; i < a.size(); ++i) different += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
    return different;
}

Case shaped(const std::string& name, uint64_t channels, std::vector<uint64_t> size, std::vector<uint32_t> kernel) {
    Case c;
    c.name = name;
    c.channels = channels;
    c.input_size = std::move(size);
    c.kernel = std::move(kernel);
    return c;
}

ForwardSpec hostSpec(uint64_t channels, std::vector<uint64_t> size, std::vector<uint32_t> kernel, DataType dtype = DataType::BF16) {
    Case c;
    c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
    c.channels = channels;
    c.input_size = std::move(size);
    c.kernel = std::move(kernel);
    return specOf(filled(c));
}

// Strides, dilations and paddings on each axis, rank 2 and 3.
std::vector<Case> geometryCases() {
    const auto with = [](Case c, std::vector<uint32_t> stride, std::vector<uint32_t> dilation) {
        c.stride = std::move(stride);
        c.dilation = std::move(dilation);
        return c;
    };
    std::vector<Case> cases = {
        with(shaped("stride 2", 96, {56, 56}, {3, 3}), {2, 2}, {1, 1}),
        with(shaped("stride 2 x 1", 32, {13, 11}, {3, 3}), {2, 1}, {1, 1}),
        with(shaped("stride 1 x 2", 32, {11, 13}, {3, 3}), {1, 2}, {1, 1}),
        with(shaped("stride 3 x 2, 3 x 5", 16, {14, 15}, {3, 5}), {3, 2}, {1, 1}),
        with(shaped("dilation 2", 64, {28, 28}, {3, 3}), {1, 1}, {2, 2}),
        with(shaped("dilation 3 x 1", 16, {14, 13}, {3, 3}), {1, 1}, {3, 1}),
        with(shaped("stride 2, dilation 2", 16, {16, 16}, {3, 3}), {2, 2}, {2, 2}),
        with(shaped("stride 2 x 3, dilation 3 x 2", 16, {15, 15}, {3, 3}), {2, 3}, {3, 2}),
        with(shaped("a stride past the filter", 16, {12, 12}, {1, 1}), {2, 2}, {1, 1}),
        with(shaped("rank 3, stride 2", 16, {6, 8, 8}, {3, 3, 3}), {2, 2, 2}, {1, 1, 1}),
        with(shaped("rank 3, stride 1 x 2 x 1", 16, {6, 8, 9}, {3, 3, 3}), {1, 2, 1}, {1, 1, 1}),
        with(shaped("rank 3, dilation 2 x 1 x 2", 16, {7, 8, 8}, {3, 3, 3}), {1, 1, 1}, {2, 1, 2}),
    };
    {
        Case c = shaped("valid", 32, {9, 9}, {3, 3});
        c.pre_padding = c.post_padding = {0, 0};
        cases.push_back(c);
        c.name = "all the padding before";
        c.pre_padding = {2, 2};
        cases.push_back(c);
        c.name = "all the padding after";
        c.pre_padding = {0, 0};
        c.post_padding = {2, 2};
        cases.push_back(c);
        Case d = shaped("uneven padding, 3 x 4", 16, {9, 10}, {3, 4});
        d.pre_padding = {1, 0};
        d.post_padding = {0, 3};
        cases.push_back(d);
        Case e = shaped("rank 3, uneven padding, 2 x 3 x 4", 16, {5, 6, 7}, {2, 3, 4});
        e.pre_padding = {0, 1, 2};
        e.post_padding = {1, 1, 1};
        cases.push_back(e);
    }
    return cases;
}

// The case as one window kernel: `outputs` of the last axis a thread (0: the rule's) and at most `most` channels.
Case onWindow(Case c, uint32_t outputs = 0, uint32_t most = 8) {
    c.window = true;
    c.window_outputs = outputs;
    c.max_packet_elements = most;
    c.name += ", one kernel";
    if (outputs != 0) c.name += ", " + std::to_string(outputs) + " outputs and at most " + std::to_string(most) + " channels a thread";
    return c;
}

size_t count(const std::string& text, const std::string& what) {
    size_t found = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++found;
    return found;
}

}  // namespace

TEST(DirectConvNd, RejectsWhatItDoesNotCover) {
    const ForwardSpec good = hostSpec(16, {8, 8}, {3, 3});
    EXPECT_NO_THROW(DirectConvNd::validate(good));
    {
        ForwardSpec spec = good;
        spec.input_size = {8};
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);  // rank 1 is DirectConv1d's
    }
    {
        ForwardSpec spec = good;
        spec.kernel = {3, 3, 3};
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
    }
    {
        ForwardSpec spec = good;
        spec.pre_padding = {3, 1};
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
    }
    {
        ForwardSpec spec = good;
        spec.stride = {0, 1};
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
    }
    {
        ForwardSpec spec = good;
        spec.input_dtype = DataType::UINT32;
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
    }
    {
        ForwardSpec spec = good;
        spec.max_packet_elements = 3;
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
    }
    {
        // A filter's reach no thread holds, whole or in parts: no kernel, and the rule says so.
        Case c;
        c.channels = 8;
        c.input_size = {4096, 4096};
        c.kernel = {7, 7};
        c.dilation = {300, 300};
        const ForwardSpec spec = specOf(filled(c));
        EXPECT_THROW((void)DirectConvNd::forwardLayout(spec), std::invalid_argument);
        EXPECT_THROW((void)DirectConvNd::forwardParts(spec), std::invalid_argument);
        EXPECT_THROW((void)DirectConvNd::emitForward(spec), std::invalid_argument);
        // One kernel of it, where a spec asks for that, is more than a thread holds.
        ForwardSpec one = spec;
        one.form = ForwardForm::Window;
        EXPECT_THROW((void)DirectConvNd::forwardLayout(one), std::invalid_argument);
    }
}

TEST(DirectConvNd, Rank2MatchesTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 100;
    for (DataType dtype : {DataType::BF16, DataType::FP32, DataType::FP16}) {
        for (Case c : {shaped("3 x 3", 144, {14, 15}, {3, 3}), shaped("1 x 1", 32, {9, 10}, {1, 1}), shaped("5 x 5", 96, {12, 13}, {5, 5}),
                       shaped("7 x 7", 96, {16, 15}, {7, 7}), shaped("3 x 1", 64, {11, 9}, {3, 1}), shaped("1 x 7", 64, {6, 17}, {1, 7}),
                       shaped("5 channels", 5, {9, 9}, {3, 3}), shaped("12 channels", 12, {9, 9}, {3, 3}),
                       shaped("wide rows", 32, {5, 300}, {3, 3}), shaped("rows of 1100", 8, {4, 1100}, {3, 3})}) {
            c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
            c.name += dtype == DataType::BF16 ? ", BF16" : dtype == DataType::FP32 ? ", FP32" : ", FP16";
            (void)runCase(c, seed++);
        }
    }
}

TEST(DirectConvNd, Rank3MatchesTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 200;
    for (DataType dtype : {DataType::BF16, DataType::FP32, DataType::FP16}) {
        for (Case c : {shaped("3 x 3 x 3", 64, {6, 14, 14}, {3, 3, 3}), shaped("1 x 3 x 3", 32, {5, 9, 10}, {1, 3, 3}),
                       shaped("3 x 1 x 1", 32, {7, 6, 6}, {3, 1, 1}), shaped("5 x 5 x 5", 16, {7, 9, 9}, {5, 5, 5}),
                       shaped("a plane of 28 x 30", 16, {4, 28, 30}, {3, 3, 3}), shaped("3 channels", 3, {5, 6, 7}, {3, 3, 3})}) {
            c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
            c.name += dtype == DataType::BF16 ? ", BF16" : dtype == DataType::FP32 ? ", FP32" : ", FP16";
            (void)runCase(c, seed++);
        }
    }
}

TEST(DirectConvNd, StridesDilationsAndPaddingsMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 300;
    for (Case c : geometryCases()) {
        (void)runCase(c, seed++);
        c.input_dtype = c.filter_dtype = c.output_dtype = DataType::FP32;
        c.name += ", FP32";
        (void)runCase(c, seed++);
    }
}

TEST(DirectConvNd, DtypesEpiloguesAndInactiveItemsMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 400;
    for (int epilogue : {0, 1, 2}) {
        Case c = shaped("epilogue " + std::to_string(epilogue), 32, {9, 10}, {3, 3});
        c.epilogue = epilogue;
        (void)runCase(c, seed++);
    }
    {
        Case c = shaped("BF16 in, FP32 out", 32, {9, 10}, {3, 3});
        c.output_dtype = DataType::FP32;
        (void)runCase(c, seed++);
        c.name = "FP32 in, BF16 filter and out";
        c.input_dtype = DataType::FP32;
        c.output_dtype = DataType::BF16;
        (void)runCase(c, seed++);
        c.name = "FP16 in and out, FP32 filter";
        c.input_dtype = c.output_dtype = DataType::FP16;
        c.filter_dtype = DataType::FP32;
        (void)runCase(c, seed++);
    }
    {
        Case c = shaped("one of three batch items", 32, {10, 10}, {3, 3});
        c.batch = 3;
        c.active = 1;
        (void)runCase(c, seed++);
        c.name = "two of three batch items, lanes of 4";
        c.active = 2;
        c.steps_per_lane = 4;
        (void)runCase(c, seed++);
        Case d = shaped("rank 3, two of three batch items", 16, {6, 7, 8}, {3, 3, 3});
        d.batch = 3;
        d.active = 2;
        (void)runCase(d, seed++);
    }
    // Packets of one, two and four channels a thread (a thread's shape is set with one kernel's form).
    for (uint32_t most : {1U, 2U, 4U}) (void)runCase(onWindow(shaped("3 x 3 on 24 channels", 24, {9, 10}, {3, 3}), 4, most), seed++);
}

// The window kernel's rule (host only): what the header says of it, on the shapes the benchmark runs.
TEST(DirectConvNd, TheWindowRuleFitsAThreadsValues) {
    const auto windowed = [](ForwardSpec spec, uint32_t outputs = 0, uint32_t most = 8) {
        spec.form = ForwardForm::Window;
        spec.window_outputs = outputs;
        spec.max_packet_elements = most;
        return spec;
    };
    // 3 x 3 at 28 x 28: one channel, and seven outputs a thread waste none of the 28. Its values: three rows of
    // nine columns, the row on its way in, the filter and the sums.
    {
        const ForwardLayout layout = DirectConvNd::forwardLayout(windowed(hostSpec(384, {28, 28}, {3, 3})));
        EXPECT_EQ(layout.packet_elements, 1U);
        EXPECT_EQ(layout.window_outputs, 7U);
        EXPECT_EQ(layout.window_columns, 9U);
        EXPECT_EQ(layout.window_values, 4U * 9U + 9U + 7U);
        EXPECT_EQ(layout.groups, 4U);
        EXPECT_EQ(layout.lane_threads, 4U * 384U);
        EXPECT_EQ(layout.block_threads, DirectConvNd::kWindowBlockThreads);
        EXPECT_EQ(layout.blocks_per_lane, 48U);
        EXPECT_EQ(layout.warm_rows, 3U);
        // The rule's kernel of it is that one.
        EXPECT_EQ(DirectConvNd::emitForward(hostSpec(384, {28, 28}, {3, 3})).source, DirectConvNd::emitForward(windowed(hostSpec(384, {28, 28}, {3, 3}))).source);
    }
    // At 56 x 56 eight outputs waste none either, and are the larger.
    EXPECT_EQ(DirectConvNd::forwardLayout(windowed(hostSpec(144, {56, 56}, {3, 3}))).window_outputs, 8U);
    // 7 x 7: four outputs are 8 * 10 + 49 + 4 values, five are within what the rule prefers and six are not. At 56
    // four waste none; at 14 five waste one where four waste two.
    {
        const ForwardLayout layout = DirectConvNd::forwardLayout(windowed(hostSpec(96, {56, 56}, {7, 7})));
        EXPECT_EQ(layout.packet_elements, 1U);
        EXPECT_EQ(layout.window_outputs, 4U);
        EXPECT_EQ(layout.window_values, 133U);
        EXPECT_EQ(layout.taps, 49U);
        const ForwardLayout small = DirectConvNd::forwardLayout(windowed(hostSpec(384, {14, 14}, {7, 7})));
        EXPECT_EQ(small.window_outputs, 5U);
        EXPECT_EQ(small.window_values, 142U);
        EXPECT_GT(DirectConvNd::windowValues(hostSpec(96, {56, 56}, {7, 7}), 1, 6), DirectConvNd::kWindowPreferredValues);
    }
    // 5 x 5 at 28 x 28: seven outputs.
    {
        const ForwardLayout layout = DirectConvNd::forwardLayout(windowed(hostSpec(384, {28, 28}, {5, 5})));
        EXPECT_EQ(layout.packet_elements, 1U);
        EXPECT_EQ(layout.window_outputs, 7U);
        EXPECT_EQ(layout.window_values, 6U * 11U + 25U + 7U);
        EXPECT_EQ(layout.groups, 4U);
    }
    // A video 3 x 3 x 3: the window is three planes of three rows; a thread is one output row of the middle axis.
    // Seven outputs are 142 values; eight, which the 56 would take as well, are past what the rule prefers.
    {
        const ForwardLayout layout = DirectConvNd::forwardLayout(windowed(hostSpec(64, {16, 56, 56}, {3, 3, 3})));
        EXPECT_EQ(layout.packet_elements, 1U);
        EXPECT_EQ(layout.window_outputs, 7U);
        EXPECT_EQ(layout.window_values, 4U * 3U * 9U + 27U + 7U);
        EXPECT_EQ(layout.lane_threads, 56U * 8U * 64U);
    }
    // 9 x 9: one output is past what the rule prefers; three are the most within a thread's limit.
    {
        const ForwardLayout layout = DirectConvNd::forwardLayout(windowed(hostSpec(96, {28, 28}, {9, 9})));
        EXPECT_EQ(layout.window_outputs, 3U);
        EXPECT_EQ(layout.window_values, 10U * 11U + 81U + 3U);
    }
    // A block's threads as set.
    {
        ForwardSpec spec = windowed(hostSpec(384, {28, 28}, {3, 3}));
        spec.window_block_threads = 128;
        EXPECT_EQ(DirectConvNd::forwardLayout(spec).block_threads, 128U);
        EXPECT_EQ(DirectConvNd::forwardLayout(spec).blocks_per_lane, 12U);
        spec.window_block_threads = 48;
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
    }
    // 5 x 5 x 5 has no window kernel; a set shape past the limit is refused, one within it taken as set.
    EXPECT_THROW((void)DirectConvNd::forwardLayout(windowed(hostSpec(64, {8, 28, 28}, {5, 5, 5}))), std::invalid_argument);
    EXPECT_THROW((void)DirectConvNd::forwardLayout(windowed(hostSpec(96, {56, 56}, {7, 7}), 4, 2)), std::invalid_argument);
    {
        const ForwardLayout layout = DirectConvNd::forwardLayout(windowed(hostSpec(96, {56, 56}, {7, 7}), 8, 1));
        EXPECT_EQ(layout.window_outputs, 8U);
        EXPECT_EQ(layout.window_values, 8U * 14U + 49U + 8U);
    }
    {
        ForwardSpec spec = windowed(hostSpec(16, {8, 8}, {3, 3}));
        spec.window_outputs = 9;  // past the axis
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
        spec = hostSpec(16, {8, 8}, {3, 3});
        spec.window_outputs = 4;  // without a form
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
    }
    // Every rule shape, on a sweep.
    for (DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (uint64_t channels : {3ULL, 8ULL, 32ULL, 96ULL, 144ULL, 384ULL, 1024ULL}) {
            for (uint64_t size : {2ULL, 7ULL, 14ULL, 28ULL, 56ULL, 112ULL, 300ULL}) {
                for (uint32_t k : {1U, 3U, 5U, 7U}) {
                    for (bool three : {false, true}) {
                        if (size < k || (three && k > 3)) continue;
                        SCOPED_TRACE("channels " + std::to_string(channels) + " size " + std::to_string(size) + " k " + std::to_string(k) +
                                     (three ? " rank 3" : " rank 2"));
                        const ForwardSpec spec =
                            windowed(three ? hostSpec(channels, {8, size, size}, {k, k, k}, dtype) : hostSpec(channels, {size, size}, {k, k}, dtype));
                        const ForwardLayout layout = DirectConvNd::forwardLayout(spec);
                        EXPECT_EQ(layout.window_values, DirectConvNd::windowValues(spec, layout.packet_elements, layout.window_outputs));
                        EXPECT_EQ(layout.packet_elements, 1U);
                        EXPECT_LE(layout.window_values, DirectConvNd::kWindowPreferredValues);
                        EXPECT_GE(layout.window_outputs, 1U);
                        EXPECT_LE(layout.window_outputs, std::min<uint64_t>(DirectConvNd::kWindowPreferredOutputsHigh, size));
                        EXPECT_EQ(spec.channels % layout.packet_elements, 0U);
                        EXPECT_EQ(layout.window_columns, (layout.window_outputs - 1) + (k - 1) + 1);
                        EXPECT_EQ(layout.groups, (size + layout.window_outputs - 1) / layout.window_outputs);
                        EXPECT_EQ(layout.lane_threads, layout.groups * layout.channel_packets * (three ? size : 1));
                        EXPECT_EQ(layout.blocks_per_lane, (layout.lane_threads + layout.block_threads - 1) / layout.block_threads);
                    }
                }
            }
        }
    }
}

// The kernels a spec runs on where it does not say (host only): one window kernel wherever a thread holds the filter;
// past that, window kernels of the filter's parts wherever threads hold those, and none where they do not.
TEST(DirectConvNd, TheRuleTakesOneKernelWhereAThreadHoldsTheFilter) {
    const auto oneKernel = [](ForwardSpec spec) {
        spec.form = ForwardForm::Window;
        return spec;
    };
    for (const ForwardSpec& spec : {hostSpec(96, {28, 28}, {3, 3}), hostSpec(96, {28, 28}, {5, 5}), hostSpec(96, {28, 28}, {7, 7}),
                                    hostSpec(96, {28, 28}, {9, 9}), hostSpec(64, {8, 28, 28}, {3, 3, 3}), hostSpec(96, {28, 28}, {1, 7})}) {
        EXPECT_EQ(DirectConvNd::preferredForm(spec), ForwardForm::Window);
        EXPECT_EQ(DirectConvNd::forwardParts(spec).size(), 1U);
        EXPECT_EQ(DirectConvNd::emitForward(spec).kernel_name, "thor_direct_convnd_window_forward");
    }
    const auto dilatedSpec = [](std::vector<uint32_t> kernel, uint32_t dilation) {
        Case dilated = shaped("dilated", 96, {28, 28}, std::move(kernel));
        dilated.dilation = {dilation, dilation};
        return specOf(filled(dilated));
    };
    // No thread holds these, and threads hold their parts: two kernels of 11 x 11 (66 and 55 taps), three of
    // 5 x 5 x 5 (50, 50 and 25 taps; rank 3 is cut on its middle axis), three of 13 x 13. And the filters a dilation
    // keeps from one thread, however few taps
    // a part of them has (a part's window is its own taps' rows): three kernels of 9 x 9 at dilation 2 (27 taps
    // each), two of 7 x 7 at dilation 2, four of 7 x 7 at dilation 3, three of 5 x 5 at dilation 4, and three of
    // 3 x 3 at dilation 12, a row of taps each.
    struct InParts {
        ForwardSpec spec;
        size_t kernels;
        uint32_t axis = 0;  // the axis the rule cuts it on
    };
    for (const InParts& in_parts :
         {InParts{hostSpec(96, {28, 28}, {11, 11}), 2}, InParts{hostSpec(64, {8, 28, 28}, {5, 5, 5}), 3, 1}, InParts{hostSpec(96, {28, 28}, {13, 13}), 3},
          InParts{dilatedSpec({9, 9}, 2), 3}, InParts{dilatedSpec({7, 7}, 2), 2}, InParts{dilatedSpec({7, 7}, 3), 4}, InParts{dilatedSpec({5, 5}, 4), 3},
          InParts{dilatedSpec({3, 3}, 12), 3}}) {
        const ForwardSpec& spec = in_parts.spec;
        SCOPED_TRACE(std::to_string(spec.kernel[0]) + " taps of the first axis at dilation " + std::to_string(spec.dilation[0]));
        EXPECT_EQ(DirectConvNd::preferredForm(spec), ForwardForm::Parts);
        EXPECT_EQ(DirectConvNd::preferredForm(oneKernel(spec)), ForwardForm::Parts);  // whatever form the spec sets
        EXPECT_GT(DirectConvNd::windowValues(spec, 1, 1), DirectConvNd::kWindowValueLimit);
        const std::vector<ForwardSpec> parts = DirectConvNd::forwardParts(spec);
        ASSERT_EQ(parts.size(), in_parts.kernels);
        uint32_t taps = 0;
        for (const ForwardSpec& part : parts) {
            const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(part);
            EXPECT_EQ(source.kernel_name, "thor_direct_convnd_window_part");
            EXPECT_EQ(part.part_axis, in_parts.axis);
            if (in_parts.axis == 0) EXPECT_EQ(source.first_tap, taps);  // on the first axis a part's taps are adjacent
            taps += source.layout.taps;
        }
        EXPECT_EQ(taps, DirectConvNd::emitForward(parts[0]).filter_taps);
        // One kernel's layout and source are a part's.
        EXPECT_THROW((void)DirectConvNd::forwardLayout(spec), std::invalid_argument);
        EXPECT_THROW((void)DirectConvNd::emitForward(spec), std::invalid_argument);
        // And one kernel of the whole filter, where a spec asks for it, is more than a thread holds.
        EXPECT_EQ(DirectConvNd::forwardParts(oneKernel(spec)).size(), 1U);
        EXPECT_THROW((void)DirectConvNd::emitForward(oneKernel(spec)), std::invalid_argument);
    }
    // Larger filters: seven kernels of 21 x 21, sixteen of 31 x 31 (two rows of taps each) and of 32 x 32, the most
    // taps a filter has.
    for (const InParts& in_parts : {InParts{hostSpec(96, {28, 28}, {21, 21}), 7}, InParts{hostSpec(32, {56, 56}, {31, 31}), 16},
                                    InParts{hostSpec(32, {56, 56}, {32, 32}), 16}}) {
        const ForwardSpec& spec = in_parts.spec;
        SCOPED_TRACE(std::to_string(spec.kernel[0]) + " x " + std::to_string(spec.kernel[1]));
        EXPECT_EQ(DirectConvNd::preferredForm(spec), ForwardForm::Parts);
        const std::vector<ForwardSpec> parts = DirectConvNd::forwardParts(spec);
        ASSERT_EQ(parts.size(), in_parts.kernels);
        uint32_t taps = 0;
        for (const ForwardSpec& part : parts) {
            const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(part);
            EXPECT_EQ(source.kernel_name, "thor_direct_convnd_window_part");
            EXPECT_EQ(source.first_tap, taps);
            EXPECT_LE(source.layout.window_values, DirectConvNd::kWindowValueLimit);
            taps += source.layout.taps;
        }
        EXPECT_EQ(taps, spec.kernel[0] * spec.kernel[1]);
        EXPECT_LE(taps, DirectConvNd::kMaxTaps);
    }
    // More taps than a filter has; and a filter that no cut holds (10 x 10 x 10: a thread does not hold one tap of an
    // axis with every tap of the others) has no kernel.
    EXPECT_THROW(DirectConvNd::validate(hostSpec(32, {56, 56}, {33, 33})), std::invalid_argument);
    {
        const ForwardSpec cube = hostSpec(8, {12, 12, 12}, {10, 10, 10});
        EXPECT_EQ(DirectConvNd::preferredForm(cube), ForwardForm::Parts);
        EXPECT_THROW((void)DirectConvNd::forwardLayout(cube), std::invalid_argument);
        EXPECT_THROW((void)DirectConvNd::forwardParts(cube), std::invalid_argument);
        ForwardSpec asked = cube;
        asked.form = ForwardForm::Parts;  // no parts of it, also where a spec asks for them
        EXPECT_THROW((void)DirectConvNd::forwardParts(asked), std::invalid_argument);
    }
    // Filters with a row or plane of taps no thread holds, which the first axis' runs do not hold: cut on another
    // axis. Rank 2 on the last (2 x 70 in two kernels of 35 of its taps, and 5 x 80 in six);
    // rank 3 on the middle (3 x 9 x 9 in five, of two, two, two, two and one of its taps).
    struct OnAnotherAxis {
        ForwardSpec spec;
        size_t kernels;
    };
    for (const OnAnotherAxis& other : {OnAnotherAxis{hostSpec(8, {6, 90}, {2, 70}), 2}, OnAnotherAxis{hostSpec(8, {8, 90}, {5, 80}), 6},
                                       OnAnotherAxis{hostSpec(8, {6, 12, 12}, {3, 9, 9}), 5}}) {
        const ForwardSpec& spec = other.spec;
        SCOPED_TRACE(std::to_string(spec.kernel[0]) + " x " + std::to_string(spec.kernel[1]) + " at dilation " + std::to_string(spec.dilation[0]));
        EXPECT_EQ(DirectConvNd::preferredForm(spec), ForwardForm::Parts);
        EXPECT_GT(DirectConvNd::windowValues(spec, 1, 1), DirectConvNd::kWindowValueLimit);
        const std::vector<ForwardSpec> parts = DirectConvNd::forwardParts(spec);
        ASSERT_EQ(parts.size(), other.kernels);
        uint32_t taps = 0;
        for (const ForwardSpec& part : parts) {
            EXPECT_EQ(part.part_axis, 1U);
            const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(part);
            EXPECT_EQ(source.kernel_name, "thor_direct_convnd_window_part");
            EXPECT_LE(source.layout.window_values, DirectConvNd::kWindowValueLimit);
            EXPECT_EQ(source.layout.warm_rows, spec.kernel[0]);  // every row of the walk
            taps += source.layout.taps;
        }
        EXPECT_EQ(taps, DirectConvNd::emitForward(parts[0]).filter_taps);
        // The first axis holds no runs of them, where a spec asks for that axis.
        ForwardSpec first_axis = spec;
        first_axis.form = ForwardForm::Parts;
        first_axis.cut_axis = 0;
        EXPECT_THROW((void)DirectConvNd::forwardParts(first_axis), std::invalid_argument);
    }
    // A thread's shape is set with a form.
    ForwardSpec spec = hostSpec(96, {28, 28}, {3, 3});
    spec.window_outputs = 4;
    EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
    spec.window_outputs = 0;
    spec.window_block_threads = 64;
    EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
}

// The spec of the gradient of x (host only): dZ in, dX out, the padding that is left of the filter's reach, the filter
// flipped in the source.
TEST(DirectConvNd, TheGradientOfXIsAForwardOnTheFlippedFilter) {
    Case c = shaped("5 x 3", 32, {12, 9}, {5, 3});
    c.input_dtype = DataType::FP32;
    c.output_dtype = DataType::BF16;
    c.dilation = {2, 1};
    c.pre_padding = {3, 0};
    c.post_padding = {1, 2};
    const ForwardSpec forward = specOf(filled(c));
    const ForwardSpec gradient = DirectConvNd::inputGradientSpec(forward);
    EXPECT_EQ(gradient.input_dtype, DataType::BF16);
    EXPECT_EQ(gradient.output_dtype, DataType::FP32);
    EXPECT_EQ(gradient.input_size, forward.output_size);
    EXPECT_EQ(gradient.output_size, forward.input_size);
    EXPECT_EQ(gradient.pre_padding, (std::vector<uint32_t>{5, 2}));
    EXPECT_EQ(gradient.dilation, forward.dilation);
    EXPECT_TRUE(gradient.filter_flipped);
    EXPECT_FALSE(gradient.form.has_value());
    EXPECT_TRUE(gradient.epilogue.channel_operands.empty());
    const DirectConvNd::ForwardSource window = DirectConvNd::emitForward(gradient);
    EXPECT_EQ(window.kernel_name, "thor_direct_convnd_window_forward");
    // Its first tap is the filter's last.
    const auto readOf = [](const std::string& source, const char* tap) { return source.find(std::string("filter[(c0 + 0LL) * TAPS + ") + tap + "]"); };
    ASSERT_NE(readOf(window.source, "14LL"), std::string::npos);
    ASSERT_NE(readOf(window.source, "0LL"), std::string::npos);
    EXPECT_LT(readOf(window.source, "14LL"), readOf(window.source, "0LL"));
    ForwardSpec forward_window = forward;
    forward_window.form = ForwardForm::Window;
    const std::string unflipped = DirectConvNd::emitForward(forward_window).source;
    EXPECT_LT(readOf(unflipped, "0LL"), readOf(unflipped, "14LL"));
    // Where every stride is 1 it is all of the gradient of x.
    const std::vector<ForwardSpec> all = DirectConvNd::inputGradientSpecs(forward);
    ASSERT_EQ(all.size(), 1U);
    EXPECT_FALSE(all[0].lattice.has_value());
    EXPECT_TRUE(all[0].filter_flipped);
    EXPECT_EQ(DirectConvNd::emitForward(all[0]).source, window.source);
    // With a stride it is not one forward on the flipped filter: inputGradientSpecs' kernels.
    c.stride = {1, 2};
    c.post_padding = {1, 2};
    EXPECT_THROW((void)DirectConvNd::inputGradientSpec(specOf(filled(c))), std::invalid_argument);
    EXPECT_TRUE(DirectConvNd::inputGradientSpecs(specOf(filled(c))).at(0).lattice.has_value());
}

// The gradient of x at a stride (host only): one window kernel over dZ whose parts are the classes of dX's elements,
// each with the taps its class sums, writing its own elements of dX; a kernel a class where no thread holds the
// filter whole.
TEST(DirectConvNd, TheGradientOfXAtAStrideIsOneKernelOfItsClasses) {
    Case c = shaped("3 x 3 at stride 2", 32, {12, 13}, {3, 3});
    c.input_dtype = DataType::FP32;
    c.output_dtype = DataType::BF16;
    c.stride = {2, 2};
    const ForwardSpec forward = specOf(filled(c));
    ASSERT_EQ(forward.output_size, (std::vector<uint64_t>{6, 7}));
    const std::vector<ForwardSpec> specs = DirectConvNd::inputGradientSpecs(forward);
    ASSERT_EQ(specs.size(), 1U);
    const ForwardSpec& spec = specs[0];
    EXPECT_EQ(spec.input_dtype, DataType::BF16);
    EXPECT_EQ(spec.output_dtype, DataType::FP32);
    EXPECT_EQ(spec.input_size, forward.output_size);
    // The window the classes share: dZ at an element's own index and the one after, on both axes.
    EXPECT_EQ(spec.kernel, (std::vector<uint32_t>{2, 2}));
    EXPECT_EQ(spec.stride, (std::vector<uint32_t>{1, 1}));
    EXPECT_EQ(spec.dilation, (std::vector<uint32_t>{1, 1}));
    EXPECT_EQ(spec.pre_padding, (std::vector<uint32_t>{0, 0}));
    // The most outputs a class has: 13 columns are seven even and six odd.
    EXPECT_EQ(spec.output_size, (std::vector<uint64_t>{6, 7}));
    EXPECT_FALSE(spec.filter_flipped);
    EXPECT_TRUE(spec.epilogue.channel_operands.empty());
    ASSERT_TRUE(spec.lattice.has_value());
    const ForwardSpec::Lattice& lattice = spec.lattice.value();
    EXPECT_EQ(lattice.grid, forward.input_size);
    EXPECT_EQ(lattice.step, (std::vector<uint32_t>{2, 2}));
    EXPECT_EQ(lattice.filter_taps, 9U);
    ASSERT_EQ(lattice.parts.size(), 4U);
    const std::vector<std::vector<uint32_t>> offsets = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    const std::vector<std::vector<uint32_t>> window_taps = {{0}, {0, 1}, {0, 2}, {0, 1, 2, 3}}, filter_taps = {{4}, {5, 3}, {7, 1}, {8, 6, 2, 0}};
    std::vector<uint32_t> times_summed(9, 0);
    for (size_t i = 0; i < 4; ++i) {
        SCOPED_TRACE("part " + std::to_string(i));
        EXPECT_EQ(lattice.parts[i].offset, offsets[i]);
        EXPECT_EQ(lattice.parts[i].window_tap, window_taps[i]);
        EXPECT_EQ(lattice.parts[i].filter_tap, filter_taps[i]);
        for (uint32_t tap : lattice.parts[i].filter_tap) ++times_summed[tap];
    }
    // Every tap of the forward is summed by one class, and only by it.
    EXPECT_EQ(times_summed, std::vector<uint32_t>(9, 1));

    const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(spec);
    EXPECT_EQ(source.kernel_name, "thor_direct_convnd_window_forward");
    EXPECT_EQ(source.layout.taps, 9U);
    EXPECT_EQ(source.layout.window_outputs, 7U);
    // Three rows (two and the one on its way in) of eight columns, nine taps, a part's seven sums: 40 values a
    // channel, and two channels a thread within kLatticeTwoChannelValues.
    EXPECT_EQ(source.layout.packet_elements, 2U);
    EXPECT_EQ(source.layout.window_values, 2U * (3U * 8U + 9U + 7U));
    EXPECT_NE(source.source.find("const float w4_1 = __bfloat162float(filter[(c0 + 1LL) * FILTER_TAPS + 4LL]);"), std::string::npos);
    {
        // One channel a thread where the channels are odd, where the spec allows no more, and where two are past
        // the values: 5 x 5 at stride 2 is 68 values a channel.
        Case odd = c;
        odd.channels = 33;
        EXPECT_EQ(DirectConvNd::forwardLayout(DirectConvNd::inputGradientSpecs(specOf(filled(odd)))[0]).packet_elements, 1U);
        ForwardSpec one_channel = spec;
        one_channel.max_packet_elements = 1;
        EXPECT_EQ(DirectConvNd::forwardLayout(one_channel).packet_elements, 1U);
        Case five = shaped("5 x 5 at stride 2", 32, {12, 14}, {5, 5});
        five.stride = {2, 2};
        const ForwardLayout five_layout = DirectConvNd::forwardLayout(DirectConvNd::inputGradientSpecs(specOf(filled(five)))[0]);
        EXPECT_EQ(five_layout.packet_elements, 1U);
        EXPECT_EQ(five_layout.window_values, 68U);
        EXPECT_LE(2U * (3U * 8U + 9U + 7U), DirectConvNd::kLatticeTwoChannelValues);
        EXPECT_GT(2U * five_layout.window_values, DirectConvNd::kLatticeTwoChannelValues);
    }
    for (uint32_t tap = 0; tap < 9; ++tap) {
        EXPECT_EQ(count(source.source, "const float w" + std::to_string(tap) + "_0 = __bfloat162float(filter[(c0 + 0LL) * FILTER_TAPS + " + std::to_string(tap) + "LL]);"), 1U);
    }
    EXPECT_EQ(source.source.find("* TAPS + "), std::string::npos);
    EXPECT_NE(source.source.find("GRID_0 = 12LL, Y_STEP_0 = 2LL;"), std::string::npos);
    EXPECT_NE(source.source.find("GRID_1 = 13LL, Y_STEP_1 = 2LL;"), std::string::npos);
    EXPECT_NE(source.source.find("Y_ROW_ELEMENTS = GRID_1 * CHANNELS;"), std::string::npos);
    EXPECT_NE(source.source.find("y_base = item * GRID_0 * Y_PLANE_ELEMENTS + first_out * Y_STEP_1 * CHANNELS + c0;"), std::string::npos);
    // dZ is loaded once for all four classes: the window of the first step, and a row of eight a step (the walk has
    // a text for each of the window's two rows a row can land in).
    EXPECT_EQ(count(source.source, " = *reinterpret_cast<const "), 2U * 8U + 2U * 8U);
    // A step stores 28 elements of dX: each class' seven, at its own rows and columns.
    EXPECT_EQ(count(source.source, "y + (y_base + (step * Y_STEP_0 + "), 2U * 28U);
    EXPECT_EQ(count(source.source, "y + (y_base + (step * Y_STEP_0 + 0LL) * Y_PLANE_ELEMENTS + 6LL * CHANNELS)"), 2U);
    EXPECT_EQ(count(source.source, "y + (y_base + (step * Y_STEP_0 + 0LL) * Y_PLANE_ELEMENTS + 7LL * CHANNELS)"), 2U);
    EXPECT_EQ(count(source.source, "y + (y_base + (step * Y_STEP_0 + 1LL) * Y_PLANE_ELEMENTS + 6LL * CHANNELS)"), 2U);
    EXPECT_EQ(count(source.source, "y + (y_base + (step * Y_STEP_0 + 1LL) * Y_PLANE_ELEMENTS + 13LL * CHANNELS)"), 2U);
    // The odd columns are one fewer: their own end, on every output. The rows are as many in both classes.
    EXPECT_NE(source.source.find("const bool sl1_0 = (first_out + 0LL) * Y_STEP_1 + 1LL < GRID_1;"), std::string::npos);
    EXPECT_NE(source.source.find("if (sl1_6) {"), std::string::npos);
    EXPECT_EQ(source.source.find("const bool sr"), std::string::npos);
    // With an odd number of rows the odd rows end a step early.
    c.input_size = {11, 13};
    EXPECT_NE(DirectConvNd::emitForward(DirectConvNd::inputGradientSpecs(specOf(filled(c)))[0]).source.find("const bool sr1 = step * Y_STEP_0 + 1LL < GRID_0;"),
              std::string::npos);

    // A stride on one axis: the other axis is the whole filter, last tap first.
    Case one = shaped("5 x 3 at stride 1 x 2", 16, {10, 9}, {5, 3});
    one.stride = {1, 2};
    const std::vector<ForwardSpec> halves = DirectConvNd::inputGradientSpecs(specOf(filled(one)));
    ASSERT_EQ(halves.size(), 1U);
    EXPECT_EQ(halves[0].kernel, (std::vector<uint32_t>{5, 2}));
    EXPECT_EQ(halves[0].pre_padding, (std::vector<uint32_t>{2, 0}));
    EXPECT_EQ(halves[0].output_size, (std::vector<uint64_t>{10, 5}));
    ASSERT_EQ(halves[0].lattice->parts.size(), 2U);
    EXPECT_EQ(halves[0].lattice->step, (std::vector<uint32_t>{1, 2}));
    EXPECT_EQ(halves[0].lattice->parts[0].filter_tap, (std::vector<uint32_t>{13, 10, 7, 4, 1}));
    EXPECT_EQ(halves[0].lattice->parts[1].filter_tap, (std::vector<uint32_t>{14, 12, 11, 9, 8, 6, 5, 3, 2, 0}));
    EXPECT_EQ(halves[0].lattice->parts[1].window_tap, (std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}));

    // Three axes: eight classes of a 3 x 3 x 3 filter in one kernel, the middle axis' offset in a part's rows.
    Case cube = shaped("3 x 3 x 3 at stride 2", 16, {6, 8, 10}, {3, 3, 3});
    cube.stride = {2, 2, 2};
    const std::vector<ForwardSpec> eight = DirectConvNd::inputGradientSpecs(specOf(filled(cube)));
    ASSERT_EQ(eight.size(), 1U);
    EXPECT_EQ(eight[0].kernel, (std::vector<uint32_t>{2, 2, 2}));
    ASSERT_EQ(eight[0].lattice->parts.size(), 8U);
    EXPECT_EQ(eight[0].lattice->parts.front().filter_tap, (std::vector<uint32_t>{13}));
    EXPECT_EQ(eight[0].lattice->parts.back().filter_tap.size(), 8U);
    const std::string cube_source = DirectConvNd::emitForward(eight[0]).source;
    EXPECT_NE(cube_source.find("y_base = item * GRID_0 * Y_PLANE_ELEMENTS + middle * Y_STEP_1 * Y_ROW_ELEMENTS + first_out * Y_STEP_2 * CHANNELS + c0;"), std::string::npos);
    EXPECT_NE(cube_source.find("y + (y_base + (step * Y_STEP_0 + 1LL) * Y_PLANE_ELEMENTS + 1LL * Y_ROW_ELEMENTS + 3LL * CHANNELS)"), std::string::npos);

    // A class without a tap is written as zeros: 1 x 1 at stride 2 is one tap and three classes of zeros; with a
    // dilation that shares the stride, a 3 x 3 filter is all in one class.
    Case point = shaped("1 x 1 at stride 2", 16, {12, 12}, {1, 1});
    point.stride = {2, 2};
    const std::vector<ForwardSpec> points = DirectConvNd::inputGradientSpecs(specOf(filled(point)));
    ASSERT_EQ(points.size(), 1U);
    ASSERT_EQ(points[0].lattice->parts.size(), 4U);
    EXPECT_EQ(points[0].lattice->parts[0].filter_tap, (std::vector<uint32_t>{0}));
    for (size_t i = 1; i < 4; ++i) EXPECT_TRUE(points[0].lattice->parts[i].filter_tap.empty());
    EXPECT_EQ(count(DirectConvNd::emitForward(points[0]).source, "float acc_0 = 0.0f;"), 3U * DirectConvNd::forwardLayout(points[0]).window_outputs);
    Case holes = shaped("3 x 3 at dilation 2 and stride 2", 16, {12, 12}, {3, 3});
    holes.dilation = {2, 2};
    holes.stride = {2, 2};
    const std::vector<ForwardSpec> holed = DirectConvNd::inputGradientSpecs(specOf(filled(holes)));
    ASSERT_EQ(holed.size(), 1U);
    EXPECT_EQ(holed[0].lattice->parts[0].filter_tap.size(), 9U);
    EXPECT_EQ(holed[0].kernel, (std::vector<uint32_t>{3, 3}));
    EXPECT_EQ(holed[0].pre_padding, (std::vector<uint32_t>{1, 1}));
    // A stride that reaches past the filter's middle: a class whose one tap is dZ of the element after.
    Case past = shaped("3 x 3 at stride 3", 16, {12, 12}, {3, 3});
    past.stride = {3, 3};
    const std::vector<ForwardSpec> thirds = DirectConvNd::inputGradientSpecs(specOf(filled(past)));
    ASSERT_EQ(thirds.size(), 1U);
    ASSERT_EQ(thirds[0].lattice->parts.size(), 9U);
    EXPECT_EQ(thirds[0].kernel, (std::vector<uint32_t>{2, 2}));
    EXPECT_EQ(thirds[0].lattice->parts.back().offset, (std::vector<uint32_t>{2, 2}));
    EXPECT_EQ(thirds[0].lattice->parts.back().window_tap, (std::vector<uint32_t>{3}));
    EXPECT_EQ(thirds[0].lattice->parts.back().filter_tap, (std::vector<uint32_t>{0}));

    // A filter no thread holds whole at stride 1 is held with its window of dZ at a stride (121 taps and a 6 x 6
    // window); one past that is a kernel a class, each within what a thread holds.
    Case wide = shaped("11 x 11 at stride 2", 16, {20, 22}, {11, 11});
    wide.stride = {2, 2};
    EXPECT_EQ(DirectConvNd::preferredForm(specOf(filled(wide))), ForwardForm::Parts);  // the forward: two kernels
    const std::vector<ForwardSpec> wide_specs = DirectConvNd::inputGradientSpecs(specOf(filled(wide)));
    ASSERT_EQ(wide_specs.size(), 1U);
    EXPECT_EQ(DirectConvNd::forwardParts(wide_specs[0]).size(), 1U);  // one kernel
    EXPECT_EQ(DirectConvNd::forwardLayout(wide_specs[0]).taps, 121U);
    Case wider = shaped("13 x 13 at stride 2", 16, {30, 28}, {13, 13});
    wider.stride = {2, 2};
    const std::vector<ForwardSpec> classes = DirectConvNd::inputGradientSpecs(specOf(filled(wider)));
    ASSERT_EQ(classes.size(), 4U);
    std::vector<uint32_t> wider_summed(169, 0);
    for (const ForwardSpec& one_class : classes) {
        ASSERT_EQ(one_class.lattice->parts.size(), 1U);
        EXPECT_GE(DirectConvNd::forwardLayout(one_class).window_outputs, 1U);  // one kernel
        for (uint32_t tap : one_class.lattice->parts[0].filter_tap) ++wider_summed[tap];
    }
    EXPECT_EQ(wider_summed, std::vector<uint32_t>(169, 1));
    EXPECT_EQ(classes[0].lattice->parts[0].filter_tap.size(), 49U);
    EXPECT_EQ(classes[3].lattice->parts[0].filter_tap.size(), 36U);

    // A lattice is checked as a spec, and the gradient kernel is of a whole forward.
    ForwardSpec bad = spec;
    bad.form = ForwardForm::Parts;  // a lattice is one kernel
    EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
    bad = spec;
    bad.filter_flipped = true;
    EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
    bad = spec;
    bad.output_size[1] = 6;  // not the most outputs a part has
    EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
    bad = spec;
    bad.stride[0] = 2;
    EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
    bad = spec;
    bad.lattice->parts[3].window_tap[0] = 4;  // past the window
    EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
    bad = spec;
    bad.lattice->parts[0].filter_tap[0] = 8;  // another part's
    EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
    bad = spec;
    bad.lattice->parts[1].window_tap.pop_back();
    EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
    bad = spec;
    bad.lattice->parts[2].offset[0] = 12;  // outside the grid
    EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
    DirectConvNd::GradientSpec of_a_lattice;
    of_a_lattice.forward = spec;
    EXPECT_THROW((void)DirectConvNd::emitGradient(of_a_lattice), std::invalid_argument);
}

// dX from dZ on the GPU, every element of the active batch items compared with the definition written from the
// forward's side: every output hands filter[t] * dZ to the input its tap t read. By the rule it is
// DirectConvNdInputGradient (any stride; strided_kernels: its kernels at a stride, where not the rule's); with a form,
// inputGradientSpec's kernel of that form (strides of 1).
std::vector<float> runInputGradient(const Case& unfilled, uint32_t seed, std::optional<ForwardForm> form = std::nullopt,
                                    DirectConvNd::StridedGradientKernels strided_kernels = DirectConvNd::StridedGradientKernels::Rule) {
    const Case c = filled(unfilled);
    SCOPED_TRACE(c.name + (!form.has_value() ? ", the rule's kernels" : form.value() == ForwardForm::Window ? ", one kernel" : ", window kernels of the filter's parts") +
                 (strided_kernels == DirectConvNd::StridedGradientKernels::AClass ? ", a kernel a class" : ""));
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    const size_t rank = c.input_size.size();
    const uint64_t C = c.channels;
    // A group's input and output channels, and dX's channels (C where both are 1).
    const uint64_t cg = c.channels_per_group, m = c.outputs_per_group, C_in = C / m * cg;
    const std::vector<uint64_t> out_size = outputSize(c);
    const uint64_t in_positions = product(c.input_size), out_positions = product(out_size);
    uint64_t taps = 1;
    for (uint32_t k : c.kernel) taps *= k;

    std::vector<float> dz(c.batch * out_positions * C);
    for (uint64_t i = 0; i < dz.size(); ++i)
        dz[i] = i < c.active * out_positions * C ? stored(c.output_dtype, uniform(rng)) : std::numeric_limits<float>::quiet_NaN();
    std::vector<float> filter(C * taps * cg);
    for (float& value : filter) value = stored(c.filter_dtype, uniform(rng));

    std::vector<uint64_t> x_dims = {c.batch}, y_dims = {c.batch}, filter_dims = {C};
    x_dims.insert(x_dims.end(), c.input_size.begin(), c.input_size.end());
    x_dims.push_back(C_in);
    y_dims.insert(y_dims.end(), out_size.begin(), out_size.end());
    y_dims.push_back(C);
    filter_dims.insert(filter_dims.end(), c.kernel.begin(), c.kernel.end());
    filter_dims.push_back(cg);
    Tensor gpu_dz = toGpu(c.output_dtype, y_dims, dz, stream);
    Tensor gpu_filter = toGpu(c.filter_dtype, filter_dims, filter, stream);
    Tensor gpu_dx = toGpu(c.input_dtype, x_dims, std::vector<float>(c.batch * in_positions * C_in, kUntouched), stream);
    if (form.has_value()) {
        ForwardSpec spec = DirectConvNd::inputGradientSpec(specOf(c));
        spec.form = form;
        if (form == ForwardForm::Parts) {
            spec.cut_axis = c.cut_axis;
            spec.part_count = c.part_count;
        }
        const std::vector<Tensor> no_operands;
        const DirectConvNdForward conv(spec, 0);
        const uint64_t partial_elements = conv.partialElements(c.active);
        Tensor gpu_partial = toGpu(DataType::FP32, {std::max<uint64_t>(partial_elements, 1)}, std::vector<float>(std::max<uint64_t>(partial_elements, 1), 0.0F), stream);
        conv.run(gpu_dz, gpu_filter, no_operands, gpu_dx, c.active, stream, partial_elements != 0 ? &gpu_partial : nullptr);
    } else {
        // The rule's kernels: of a filter no thread holds at strides of 1, window kernels of its parts, whose sums are
        // in dX where it is FP32 and else in a buffer.
        const DirectConvNdInputGradient conv(specOf(c), 0, strided_kernels);
        const uint64_t partial_elements = conv.partialElements(c.active);
        uint64_t most = 0;
        for (const std::unique_ptr<DirectConvNdForward>& kernel : conv.kernels()) most = std::max(most, kernel->partialElements(c.active));
        EXPECT_EQ(partial_elements, most);
        if (c.input_dtype == DataType::FP32) EXPECT_EQ(partial_elements, 0U);
        Tensor gpu_partial = toGpu(DataType::FP32, {std::max<uint64_t>(partial_elements, 1)},
                                   std::vector<float>(std::max<uint64_t>(partial_elements, 1), std::numeric_limits<float>::quiet_NaN()), stream);
        conv.run(gpu_dz, gpu_filter, gpu_dx, c.active, stream, partial_elements != 0 ? &gpu_partial : nullptr);
    }
    stream.synchronize();
    const std::vector<float> dx = fromGpu(gpu_dx, stream);

    std::vector<double> want(c.active * in_positions * C_in, 0.0), magnitude(c.active * in_positions * C_in, 0.0);
    std::vector<uint64_t> o(rank), t(rank);
    for (uint64_t n = 0; n < c.active; ++n) {
        for (uint64_t out = 0; out < out_positions; ++out) {
            uint64_t rest = out;
            for (size_t axis = rank; axis-- > 0;) {
                o[axis] = rest % out_size[axis];
                rest /= out_size[axis];
            }
            for (uint64_t tap = 0; tap < taps; ++tap) {
                uint64_t tap_rest = tap;
                for (size_t axis = rank; axis-- > 0;) {
                    t[axis] = tap_rest % c.kernel[axis];
                    tap_rest /= c.kernel[axis];
                }
                bool inside = true;
                uint64_t in = 0;
                for (size_t axis = 0; axis < rank; ++axis) {
                    const int64_t p = static_cast<int64_t>(o[axis] * c.stride[axis]) - c.pre_padding[axis] + static_cast<int64_t>(t[axis] * c.dilation[axis]);
                    inside = inside && p >= 0 && p < static_cast<int64_t>(c.input_size[axis]);
                    in = in * c.input_size[axis] + static_cast<uint64_t>(inside ? p : 0);
                }
                if (!inside) continue;
                // An output channel hands its term to each input of its group: filter [C, taps..., cg].
                for (uint64_t channel = 0; channel < C; ++channel) {
                    for (uint64_t ci = 0; ci < cg; ++ci) {
                        const double term = static_cast<double>(filter[(channel * taps + tap) * cg + ci]) * dz[(n * out_positions + out) * C + channel];
                        const uint64_t at = (n * in_positions + in) * C_in + (channel / m) * cg + ci;
                        want[at] += term;
                        magnitude[at] += std::fabs(term);
                    }
                }
            }
        }
    }
    const float rtol = c.input_dtype == DataType::FP32 ? 2.0e-5F : c.input_dtype == DataType::FP16 ? 2.0e-3F : 1.6e-2F;
    uint64_t failures = 0;
    for (uint64_t i = 0; i < want.size(); ++i) {
        const double tolerance = 4.0e-6 * magnitude[i] + rtol * std::fabs(want[i]) + spacingAtZero(c.input_dtype) + 1.0e-30;
        if (!(std::fabs(dx[i] - want[i]) <= tolerance)) {
            if (failures++ < 8) ADD_FAILURE() << "element " << i << ": got " << dx[i] << ", want " << want[i];
        }
    }
    EXPECT_EQ(failures, 0U);
    uint64_t written_past_active = 0;
    for (uint64_t i = want.size(); i < dx.size(); ++i) written_past_active += dx[i] != kUntouched;
    EXPECT_EQ(written_past_active, 0U) << "the kernel wrote past the active batch items";
    return dx;
}

// The gradient of x where a stride is not 1 (DirectConvNdInputGradient: one kernel of every class of dX's elements,
// or a kernel a class into one dX): the definition, every element of dX written once.
TEST(DirectConvNd, TheGradientOfXAtAStrideMatchesTheDefinition) {
    uint32_t seed = 1300;
    const auto strided = [](const std::string& name, uint64_t channels, std::vector<uint64_t> size, std::vector<uint32_t> kernel, std::vector<uint32_t> stride) {
        Case c = shaped(name, channels, std::move(size), std::move(kernel));
        c.stride = std::move(stride);
        return c;
    };
    std::vector<Case> cases = {strided("3 x 3 at stride 2", 144, {14, 16}, {3, 3}, {2, 2}),
                               strided("3 x 3 at stride 2, odd sizes", 40, {13, 15}, {3, 3}, {2, 2}),
                               strided("5 x 5 at stride 2", 96, {12, 13}, {5, 5}, {2, 2}),
                               strided("7 x 7 at stride 2", 40, {16, 17}, {7, 7}, {2, 2}),
                               strided("3 x 3 at stride 2 x 1", 24, {12, 11}, {3, 3}, {2, 1}),
                               strided("3 x 5 at stride 1 x 2", 24, {9, 14}, {3, 5}, {1, 2}),
                               strided("5 x 3 at stride 3 x 2", 16, {14, 15}, {5, 3}, {3, 2}),
                               strided("11 x 11 at stride 2", 16, {20, 22}, {11, 11}, {2, 2}),
                               strided("7 x 7 at stride 4", 16, {20, 23}, {7, 7}, {4, 4}),
                               strided("3 x 3 x 3 at stride 2", 32, {6, 9, 10}, {3, 3, 3}, {2, 2, 2}),
                               strided("3 x 3 x 3 at stride 1 x 2 x 2", 16, {5, 8, 9}, {3, 3, 3}, {1, 2, 2}),
                               strided("5 x 5 x 5 at stride 2", 8, {8, 9, 10}, {5, 5, 5}, {2, 2, 2})};
    Case unpadded = strided("3 x 3 at stride 2 without padding", 32, {13, 15}, {3, 3}, {2, 2});
    unpadded.pre_padding = {0, 0};
    unpadded.post_padding = {0, 0};
    cases.push_back(unpadded);
    Case after = strided("3 x 3 at stride 2, padded after", 32, {12, 14}, {3, 3}, {2, 2});
    after.pre_padding = {0, 0};
    after.post_padding = {1, 1};
    cases.push_back(after);
    Case patches = strided("4 x 4 at stride 4 without padding", 48, {16, 20}, {4, 4}, {4, 4});
    patches.pre_padding = {0, 0};
    patches.post_padding = {0, 0};
    cases.push_back(patches);
    // Rows and columns of x past the last output's reach: no tap read them, and their dX is written as zeros.
    Case unread = strided("3 x 3 at stride 2 without padding, a row and a column no output read", 16, {14, 16}, {3, 3}, {2, 2});
    unread.pre_padding = {0, 0};
    unread.post_padding = {0, 0};
    cases.push_back(unread);
    Case dilated = strided("3 x 3 at dilation 3 and stride 2", 16, {15, 17}, {3, 3}, {2, 2});
    dilated.dilation = {3, 3};
    cases.push_back(dilated);
    // Classes without a tap (zeros), a stride past the filter's middle, and a filter that is a kernel a class.
    cases.push_back(strided("1 x 1 at stride 2", 32, {12, 14}, {1, 1}, {2, 2}));
    cases.push_back(strided("2 x 2 at stride 3", 16, {11, 13}, {2, 2}, {3, 3}));
    cases.push_back(strided("3 x 3 at stride 3", 16, {13, 14}, {3, 3}, {3, 3}));
    cases.push_back(strided("5 x 5 at stride 4", 16, {16, 15}, {5, 5}, {4, 4}));
    cases.push_back(strided("13 x 13 at stride 2", 8, {30, 28}, {13, 13}, {2, 2}));
    cases.push_back(strided("1 x 3 x 3 at stride 2", 16, {7, 9, 11}, {1, 3, 3}, {2, 2, 2}));
    Case shared = strided("3 x 3 at dilation 2 and stride 2", 16, {13, 15}, {3, 3}, {2, 2});
    shared.dilation = {2, 2};
    cases.push_back(shared);
    Case inactive = strided("3 x 3 at stride 2, three of five batch items", 64, {8, 10}, {3, 3}, {2, 2});
    inactive.batch = 5;
    inactive.active = 3;
    cases.push_back(inactive);
    for (DataType dtype : {DataType::BF16, DataType::FP32, DataType::FP16}) {
        for (Case c : cases) {
            c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
            c.name += std::string(" ") + (dtype == DataType::BF16 ? "bf16" : dtype == DataType::FP32 ? "fp32" : "fp16");
            (void)runInputGradient(c, seed++);
        }
    }
    Case mixed = strided("5 x 5 at stride 2, dZ bf16 and dX fp32", 32, {10, 12}, {5, 5}, {2, 2});
    mixed.input_dtype = DataType::FP32;
    (void)runInputGradient(mixed, seed++);
}

// The gradient of x where every stride is 1, on the kernels the rule takes: the definition. And the same bits from
// other kernels that sum a filter's taps in the same order. One kernel, and parts cut on the first axis, sum them in
// the filter's order: held to the bits of one kernel a tap of the first axis. The rule's kernels of a filter cut on
// another axis (5 x 5 x 5: its middle) sum them in their parts' order (ForwardSpec::part_axis): held to the bits of
// that cut set by a case.
TEST(DirectConvNd, TheGradientOfXMatchesTheDefinition) {
    uint32_t seed = 900;
    std::vector<Case> cases = {shaped("3 x 3", 144, {14, 15}, {3, 3}),     shaped("5 x 5", 96, {12, 13}, {5, 5}),
                               shaped("7 x 7", 40, {16, 17}, {7, 7}),      shaped("2 x 4", 24, {9, 11}, {2, 4}),
                               shaped("9 x 9", 16, {12, 20}, {9, 9}),      shaped("11 x 11", 16, {13, 14}, {11, 11}),
                               shaped("3 x 3 x 3", 32, {6, 9, 10}, {3, 3, 3}), shaped("2 x 3 x 4", 8, {5, 6, 9}, {2, 3, 4}),
                               shaped("5 x 5 x 5", 8, {6, 7, 8}, {5, 5, 5})};
    Case dilated = shaped("3 x 5 at dilation 2 x 3", 48, {13, 17}, {3, 5});
    dilated.dilation = {2, 3};
    cases.push_back(dilated);
    Case uneven = shaped("5 x 3 with padding 3 + 1 and 0 + 2", 32, {12, 9}, {5, 3});
    uneven.pre_padding = {3, 0};
    uneven.post_padding = {1, 2};
    cases.push_back(uneven);
    Case unpadded = shaped("3 x 3 x 3 without padding", 16, {7, 8, 9}, {3, 3, 3});
    unpadded.pre_padding = {0, 0, 0};
    unpadded.post_padding = {0, 0, 0};
    cases.push_back(unpadded);
    Case inactive = shaped("3 x 3, three of five batch items", 64, {8, 8}, {3, 3});
    inactive.batch = 5;
    inactive.active = 3;
    cases.push_back(inactive);
    for (DataType dtype : {DataType::BF16, DataType::FP32, DataType::FP16}) {
        for (Case c : cases) {
            c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
            c.name += std::string(" ") + (dtype == DataType::BF16 ? "bf16" : dtype == DataType::FP32 ? "fp32" : "fp16");
            const std::vector<float> by_rule = runInputGradient(c, seed);
            const std::vector<ForwardSpec> kernels = DirectConvNd::forwardParts(DirectConvNd::inputGradientSpec(specOf(filled(c))));
            Case cut = c;
            cut.parts = true;
            if (kernels.size() > 1 && kernels.front().part_axis != 0) {
                cut.cut_axis = kernels.front().part_axis;
                cut.name += ", cut on the rule's axis";
            } else {
                cut.cut_axis = 0;
                cut.part_count = c.kernel[0];
                cut.name += ", a kernel a tap of the first axis";
            }
            EXPECT_EQ(differingBits(by_rule, runInputGradient(cut, seed, ForwardForm::Parts)), 0U) << cut.name;
            ++seed;
        }
    }
    // dZ and dX of different dtypes.
    Case mixed = shaped("3 x 3, dZ bf16 and dX fp32", 32, {10, 11}, {3, 3});
    mixed.input_dtype = DataType::FP32;
    mixed.output_dtype = DataType::BF16;
    (void)runInputGradient(mixed, seed++);
}

// Groups of several channels (host only): a thread is one output channel with its group's inputs, so its values are
// a depthwise thread's times the group's inputs; the rule's shapes; the gradient of x's spec; and what is not built.
TEST(DirectConvNd, GroupsOfSeveralChannelsAreAThreadAnOutputChannel) {
    const auto grouped = [](uint64_t channels, uint32_t cg, uint32_t m, std::vector<uint64_t> size, std::vector<uint32_t> kernel,
                            DataType dtype = DataType::BF16) {
        Case c;
        c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
        c.channels = channels;
        c.channels_per_group = cg;
        c.outputs_per_group = m;
        c.input_size = std::move(size);
        c.kernel = std::move(kernel);
        return specOf(filled(c));
    };
    // What a spec's tensors hold.
    const ForwardSpec wide = grouped(256, 8, 8, {28, 28}, {3, 3});
    EXPECT_EQ(DirectConvNd::inputChannels(wide), 256U);
    EXPECT_EQ(DirectConvNd::filterElements(wide), 256U * 9U * 8U);
    const ForwardSpec stem = grouped(64, 3, 64, {32, 32}, {3, 3});
    EXPECT_EQ(DirectConvNd::inputChannels(stem), 3U);
    EXPECT_EQ(DirectConvNd::filterElements(stem), 64U * 9U * 3U);
    EXPECT_EQ(DirectConvNd::inputChannels(hostSpec(96, {28, 28}, {3, 3})), 96U);
    EXPECT_EQ(DirectConvNd::filterElements(hostSpec(96, {28, 28}, {3, 3})), 96U * 9U);

    // The rule on 3 x 3 at 28 wide: the values are (the window, the row on its way in, the taps and the sums) times
    // the group's inputs, and a kernel's outputs are the most within kGradientPreferredValues that waste none of
    // the axis (4 a group: 4 at 148 values, where 3 are 128 and 6 are 188).
    struct Shape {
        uint32_t cg;
        uint32_t outputs;
        uint32_t values;
    };
    for (const Shape& shape : {Shape{2, 7, 104}, Shape{4, 4, 148}}) {
        const ForwardSpec spec = grouped(256, shape.cg, shape.cg, {28, 28}, {3, 3});
        SCOPED_TRACE(std::to_string(shape.cg) + " channels a group");
        EXPECT_EQ(DirectConvNd::preferredForm(spec), ForwardForm::Window);
        EXPECT_EQ(DirectConvNd::packetElements(spec), 1U);
        const ForwardLayout layout = DirectConvNd::forwardLayout(spec);
        EXPECT_EQ(layout.packet_elements, 1U);
        EXPECT_EQ(layout.input_elements, shape.cg);
        EXPECT_EQ(layout.channel_packets, 256U);
        EXPECT_EQ(layout.window_outputs, shape.outputs);
        EXPECT_EQ(layout.window_values, shape.values);
        EXPECT_EQ(layout.window_values, DirectConvNd::windowValues(spec, 1, shape.outputs));
        EXPECT_EQ(layout.window_values, (4U * (shape.outputs + 2U) + 9U + shape.outputs) * shape.cg);
        EXPECT_EQ(layout.lane_threads, (28U + shape.outputs - 1U) / shape.outputs * 256U);
    }
    // 8 a group: one kernel's threads would take one output (176 values), fewer than kGroupPartOutputs, so it is two
    // kernels, of two rows of taps and of one, at 3 and 4 outputs a thread. One kernel is still a spec's to ask for.
    const ForwardSpec eight = grouped(256, 8, 8, {28, 28}, {3, 3});
    EXPECT_EQ(DirectConvNd::preferredForm(eight), ForwardForm::Parts);
    const std::vector<ForwardSpec> halves = DirectConvNd::forwardParts(eight);
    ASSERT_EQ(halves.size(), 2U);
    EXPECT_EQ(halves[0].part_axis, 0U);
    EXPECT_EQ(halves[0].part_taps, 2U);
    EXPECT_EQ(halves[1].part_taps, 1U);
    EXPECT_EQ(DirectConvNd::forwardLayout(halves[0]).window_outputs, 3U);
    EXPECT_EQ(DirectConvNd::forwardLayout(halves[0]).window_values, 192U);
    EXPECT_EQ(DirectConvNd::forwardLayout(halves[1]).window_outputs, 4U);
    EXPECT_EQ(DirectConvNd::forwardLayout(halves[1]).window_values, 156U);
    ForwardSpec one_kernel = eight;
    one_kernel.form = ForwardForm::Window;
    EXPECT_EQ(DirectConvNd::forwardLayout(one_kernel).window_outputs, 1U);
    EXPECT_EQ(DirectConvNd::forwardLayout(one_kernel).window_values, 176U);
    // The form's rule over shapes: one kernel where its threads take kGroupPartOutputs outputs (or all of the
    // axis'), or where no cut's threads take more than its own; else parts whose threads all take more.
    for (uint32_t cg : {2U, 3U, 4U, 6U, 8U, 12U, 16U}) {
        for (const std::vector<uint32_t>& kernel : std::vector<std::vector<uint32_t>>{{1, 1}, {3, 3}, {5, 5}, {1, 7}, {3, 3, 3}}) {
            for (uint64_t width : {2U, 5U, 28U}) {
                const std::vector<uint64_t> size = kernel.size() == 3 ? std::vector<uint64_t>{6, 9, width} : std::vector<uint64_t>{9, width};
                const ForwardSpec spec = grouped(static_cast<uint64_t>(cg) * 4, cg, cg, size, kernel);
                SCOPED_TRACE(std::to_string(cg) + " a group, " + std::to_string(kernel.size()) + " axes of " + std::to_string(kernel.back()) + " taps, " +
                             std::to_string(width) + " wide");
                uint32_t one = 0, fewest = 0;
                try {
                    ForwardSpec window = spec;
                    window.form = ForwardForm::Window;
                    one = DirectConvNd::forwardLayout(window).window_outputs;
                } catch (const std::invalid_argument&) {
                }
                try {
                    ForwardSpec parts = spec;
                    parts.form = ForwardForm::Parts;
                    fewest = UINT32_MAX;
                    for (const ForwardSpec& part : DirectConvNd::forwardParts(parts)) fewest = std::min(fewest, DirectConvNd::forwardLayout(part).window_outputs);
                } catch (const std::invalid_argument&) {
                    fewest = 0;
                }
                const uint32_t wanted = static_cast<uint32_t>(std::min<uint64_t>(DirectConvNd::kGroupPartOutputs, width));
                if (DirectConvNd::preferredForm(spec) == ForwardForm::Window) {
                    EXPECT_GE(one, 1U);
                    EXPECT_TRUE(one >= wanted || fewest <= one) << one << " outputs in one kernel, " << fewest << " in parts";
                } else {
                    EXPECT_LT(one, wanted);
                    if (fewest != 0) {
                        EXPECT_GT(fewest, one);
                    } else {
                        EXPECT_EQ(one, 0U);  // no kernel at all: forwardParts throws
                        EXPECT_THROW((void)DirectConvNd::forwardParts(spec), std::invalid_argument);
                    }
                }
            }
        }
    }
    // 16 a group: no thread holds the filter, and it is three kernels, a row of its taps each.
    const ForwardSpec sixteen = grouped(256, 16, 16, {28, 28}, {3, 3});
    EXPECT_EQ(DirectConvNd::preferredForm(sixteen), ForwardForm::Parts);
    const std::vector<ForwardSpec> rows = DirectConvNd::forwardParts(sixteen);
    ASSERT_EQ(rows.size(), 3U);
    for (const ForwardSpec& row : rows) {
        EXPECT_EQ(row.part_axis, 0U);
        EXPECT_EQ(row.part_taps, 1U);
        EXPECT_LE(DirectConvNd::forwardLayout(row).window_values, DirectConvNd::kWindowValueLimit);
    }
    // A part's partial sum is one value an output, whatever the group's inputs.
    EXPECT_EQ(DirectConvNd::windowValues(rows[1], 1, 1) - DirectConvNd::windowValues(rows[0], 1, 1), 1U);
    // 3 x 3 x 3 at 16 a group: a tap of an axis with every tap of the others is more than a thread holds.
    EXPECT_THROW((void)DirectConvNd::forwardParts(grouped(128, 16, 16, {8, 28, 28}, {3, 3, 3})), std::invalid_argument);

    // The loads of a position's inputs: the widest that divide the group, within 16 bytes. (8 a group at 3 x 3 as
    // one kernel, which is a spec's to ask for.)
    const auto asOneKernel = [](ForwardSpec spec) {
        spec.form = ForwardForm::Window;
        return spec;
    };
    EXPECT_EQ(DirectConvNd::emitForward(asOneKernel(grouped(64, 8, 8, {12, 12}, {3, 3}))).input_packet_bytes, 16U);
    EXPECT_EQ(DirectConvNd::emitForward(asOneKernel(grouped(64, 8, 8, {12, 12}, {3, 3}, DataType::FP32))).input_packet_bytes, 16U);
    EXPECT_EQ(DirectConvNd::emitForward(grouped(60, 12, 12, {12, 12}, {1, 1})).input_packet_bytes, 8U);
    EXPECT_EQ(DirectConvNd::emitForward(grouped(60, 3, 3, {12, 12}, {3, 3})).input_packet_bytes, 2U);
    EXPECT_EQ(DirectConvNd::emitForward(grouped(60, 3, 3, {12, 12}, {3, 3})).output_packet_bytes, 2U);

    // The source: the group's inputs at a position, a chain an input begun by fmaf from 0, and the chains added.
    const DirectConvNd::ForwardSource four = DirectConvNd::emitForward(grouped(64, 4, 2, {12, 13}, {3, 3}));
    EXPECT_EQ(four.kernel_name, "thor_direct_convnd_window_forward");
    EXPECT_NE(four.source.find("GROUP_INPUTS = 4LL, GROUP_OUTPUTS = 2LL"), std::string::npos);
    EXPECT_NE(four.source.find("constexpr long long IN_CHANNELS = 128LL"), std::string::npos);
    EXPECT_NE(four.source.find("(c0 / GROUP_OUTPUTS) * GROUP_INPUTS"), std::string::npos);
    EXPECT_NE(four.source.find("filter[(c0 * TAPS + 8LL) * GROUP_INPUTS + 3LL]"), std::string::npos);
    EXPECT_NE(four.source.find("float a0_3 = fmaf(w0_3, "), std::string::npos);
    EXPECT_NE(four.source.find("float acc_0 = a0_0 + a0_1 + a0_2 + a0_3;"), std::string::npos);
    EXPECT_EQ(four.source.find(" = w0_0 * "), std::string::npos);
    EXPECT_EQ(four.source.find("__shared__"), std::string::npos);
    // FP32 at 8 a group is two loads a position.
    const DirectConvNd::ForwardSource two_loads = DirectConvNd::emitForward(asOneKernel(grouped(64, 8, 8, {12, 12}, {3, 3}, DataType::FP32)));
    EXPECT_NE(two_loads.source.find("* IN_CHANNELS + 4LL)"), std::string::npos);
    // A depthwise kernel has none of it.
    const DirectConvNd::ForwardSource depthwise = DirectConvNd::emitForward(hostSpec(64, {12, 13}, {3, 3}));
    EXPECT_EQ(depthwise.source.find("GROUP_INPUTS"), std::string::npos);
    EXPECT_EQ(depthwise.source.find("IN_CHANNELS"), std::string::npos);
    EXPECT_EQ(depthwise.layout.input_elements, depthwise.layout.packet_elements);

    // The gradient of x: a group of the forward's outputs in and of its inputs out, on the forward's filter by input
    // channel, flipped.
    const ForwardSpec forward = grouped(96, 4, 6, {12, 13}, {3, 3});
    const ForwardSpec dx = DirectConvNd::inputGradientSpec(forward);
    EXPECT_EQ(dx.channels, 64U);
    EXPECT_EQ(dx.channels_per_group, 6U);
    EXPECT_EQ(dx.outputs_per_group, 4U);
    EXPECT_TRUE(dx.filter_transposed);
    EXPECT_TRUE(dx.filter_flipped);
    EXPECT_EQ(DirectConvNd::inputChannels(dx), 96U);
    EXPECT_EQ(DirectConvNd::filterElements(dx), DirectConvNd::filterElements(forward));
    const DirectConvNd::ForwardSource dx_source = DirectConvNd::emitForward(dx);
    EXPECT_NE(dx_source.source.find("filter[(((c0 / GROUP_OUTPUTS) * GROUP_INPUTS + 5LL) * TAPS + 0LL) * GROUP_OUTPUTS + c0 % GROUP_OUTPUTS]"), std::string::npos);
    EXPECT_FALSE(DirectConvNd::inputGradientSpec(hostSpec(96, {12, 13}, {3, 3})).filter_transposed);
    // A stem's outputs a group are any count; its gradient of x would be a group of that many inputs.
    EXPECT_NO_THROW((void)DirectConvNd::emitForward(stem));
    EXPECT_THROW((void)DirectConvNd::inputGradientSpec(stem), std::invalid_argument);

    // What a spec may not be, and what is not built for groups of several channels.
    ForwardSpec bad = wide;
    bad.channels_per_group = DirectConvNd::kMaxGroupChannels + 1;
    bad.channels = 34;
    bad.outputs_per_group = 1;
    EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
    bad = wide;
    bad.channels_per_group = 0;
    EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
    bad = wide;
    bad.outputs_per_group = 0;
    EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
    bad = wide;
    bad.outputs_per_group = 7;  // does not divide 256
    EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
    bad = hostSpec(96, {12, 13}, {3, 3});
    bad.filter_transposed = true;
    EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
    Case strided;
    strided.channels = 64;
    strided.channels_per_group = strided.outputs_per_group = 4;
    strided.input_size = {12, 12};
    strided.kernel = {3, 3};
    strided.stride = {2, 2};
    EXPECT_NO_THROW((void)DirectConvNd::emitForward(specOf(filled(strided))));

    // The gradient of x at a stride: a lattice's kernel of a group of the forward's outputs in, on its filter by input
    // channel (its taps named, so not flipped); a part's sum a chain an input of the group, begun by fmaf and added.
    using DirectConvNd::StridedGradientKernels;
    const ForwardSpec strided_forward = specOf(filled(strided));
    const std::vector<ForwardSpec> strided_dx = DirectConvNd::inputGradientSpecs(strided_forward);
    ASSERT_EQ(strided_dx.size(), 1U);
    ASSERT_TRUE(strided_dx[0].lattice.has_value());
    EXPECT_EQ(strided_dx[0].lattice->parts.size(), 4U);
    EXPECT_EQ(strided_dx[0].channels, 64U);
    EXPECT_EQ(strided_dx[0].channels_per_group, 4U);
    EXPECT_EQ(strided_dx[0].outputs_per_group, 4U);
    EXPECT_TRUE(strided_dx[0].filter_transposed);
    EXPECT_FALSE(strided_dx[0].filter_flipped);
    EXPECT_EQ(DirectConvNd::filterElements(strided_dx[0]), DirectConvNd::filterElements(strided_forward));
    const DirectConvNd::ForwardSource strided_source = DirectConvNd::emitForward(strided_dx[0]);
    EXPECT_EQ(strided_source.layout.input_elements, 4U);
    EXPECT_EQ(strided_source.layout.packet_elements, 1U);
    EXPECT_GE(strided_source.layout.window_outputs, DirectConvNd::kGroupPartOutputs);
    // (2 + 1 rows of 1 + outputs columns, 9 taps and the outputs' sums) of 4 inputs.
    EXPECT_EQ(strided_source.layout.window_values, (3U * (strided_source.layout.window_outputs + 1U) + 9U + strided_source.layout.window_outputs) * 4U);
    EXPECT_NE(strided_source.source.find("filter[(((c0 / GROUP_OUTPUTS) * GROUP_INPUTS + 3LL) * FILTER_TAPS + 4LL) * GROUP_OUTPUTS + c0 % GROUP_OUTPUTS]"), std::string::npos);
    EXPECT_NE(strided_source.source.find("float a0_3 = fmaf(w4_3, "), std::string::npos);
    EXPECT_NE(strided_source.source.find("float acc_0 = a0_0 + a0_1 + a0_2 + a0_3;"), std::string::npos);
    EXPECT_NE(strided_source.source.find("(c0 / GROUP_OUTPUTS) * GROUP_INPUTS;"), std::string::npos);
    // Either way where it is set: a kernel a class, each with its own taps of the nine.
    const std::vector<ForwardSpec> a_class = DirectConvNd::inputGradientSpecs(strided_forward, StridedGradientKernels::AClass);
    ASSERT_EQ(a_class.size(), 4U);
    uint32_t class_taps = 0;
    for (const ForwardSpec& one : a_class) {
        ASSERT_TRUE(one.lattice.has_value());
        EXPECT_EQ(one.lattice->parts.size(), 1U);
        class_taps += DirectConvNd::emitForward(one).layout.taps;
    }
    EXPECT_EQ(class_taps, 9U);
    EXPECT_EQ(DirectConvNd::inputGradientSpecs(strided_forward, StridedGradientKernels::Together).size(), 1U);
    // The rule is a depthwise filter's, one kernel where a thread holds it: 8 a group is one kernel still (three
    // outputs a thread); at 16 no thread holds the classes together, and each is a kernel.
    strided.channels_per_group = strided.outputs_per_group = 8;
    const std::vector<ForwardSpec> eight_a_group = DirectConvNd::inputGradientSpecs(specOf(filled(strided)));
    ASSERT_EQ(eight_a_group.size(), 1U);
    EXPECT_EQ(DirectConvNd::emitForward(eight_a_group[0]).layout.window_outputs, 3U);
    strided.channels_per_group = strided.outputs_per_group = 16;
    const ForwardSpec strided_sixteen = specOf(filled(strided));
    EXPECT_EQ(DirectConvNd::inputGradientSpecs(strided_sixteen).size(), 4U);
    for (const ForwardSpec& one : DirectConvNd::inputGradientSpecs(strided_sixteen)) EXPECT_NO_THROW((void)DirectConvNd::emitForward(one));
    const std::vector<ForwardSpec> sixteen_together = DirectConvNd::inputGradientSpecs(strided_sixteen, StridedGradientKernels::Together);
    ASSERT_EQ(sixteen_together.size(), 1U);
    EXPECT_THROW((void)DirectConvNd::emitForward(sixteen_together[0]), std::invalid_argument);
    // At rank 3 too: the eight classes of 3 x 3 x 3 in one kernel (zip 2211: 0.59 and 0.81 of eight kernels' time).
    Case strided_3d = strided;
    strided_3d.channels_per_group = strided_3d.outputs_per_group = 4;
    strided_3d.input_size = {6, 9, 10};
    strided_3d.kernel = {3, 3, 3};
    strided_3d.stride = {2, 2, 2};
    strided_3d.dilation = {1, 1, 1};
    strided_3d.pre_padding = {1, 1, 1};
    strided_3d.post_padding = {1, 1, 1};
    const std::vector<ForwardSpec> rank3_dx = DirectConvNd::inputGradientSpecs(specOf(filled(strided_3d)));
    ASSERT_EQ(rank3_dx.size(), 1U);
    EXPECT_EQ(rank3_dx[0].lattice->parts.size(), 8U);
    EXPECT_EQ(DirectConvNd::inputGradientSpecs(specOf(filled(strided_3d)), StridedGradientKernels::AClass).size(), 8U);
    // A depthwise filter's is as it was; and a stem's at a stride has no kernel.
    Case depthwise_strided = strided;
    depthwise_strided.channels_per_group = depthwise_strided.outputs_per_group = 1;
    EXPECT_EQ(DirectConvNd::inputGradientSpecs(specOf(filled(depthwise_strided))).size(), 1U);
    ForwardSpec strided_stem = stem;
    strided_stem.stride = {2, 2};
    strided_stem.output_size = {(strided_stem.input_size[0] + 1) / 2, (strided_stem.input_size[1] + 1) / 2};
    EXPECT_THROW((void)DirectConvNd::inputGradientSpecs(strided_stem), std::invalid_argument);
}

// The derivative taken at the forward's result (host only): no Z, so no filter, no forward kernels and no kernel
// for dZ alone; the kernels are the sums', the first with the derivative.
TEST(DirectConvNd, TheGradientFromTheResultSumsNoZ) {
    const auto gradientOf = [](uint32_t cg, std::vector<uint32_t> kernel = {3, 3}, bool from_result = true) {
        Case c;
        c.channels = 256;
        c.channels_per_group = c.outputs_per_group = cg;
        c.input_size = {28, 28};
        c.kernel = std::move(kernel);
        DirectConvNd::GradientSpec spec;
        spec.forward = specOf(filled(c));
        spec.derivative_from_result = from_result;
        return spec;
    };
    // One kernel: the window and the sums of the group's inputs, dY, its dZ and the result an output, the bias' sum.
    struct Shape {
        uint32_t cg;
        uint32_t outputs;
        uint32_t values;
    };
    for (const Shape& shape : {Shape{1, 7, 67}, Shape{2, 7, 112}, Shape{4, 4, 145}}) {
        SCOPED_TRACE(std::to_string(shape.cg) + " channels a group");
        const DirectConvNd::GradientSpec spec = gradientOf(shape.cg);
        EXPECT_TRUE(DirectConvNd::gradientZParts(spec).empty());
        const std::vector<DirectConvNd::GradientSpec> kernels = DirectConvNd::gradientParts(spec);
        ASSERT_EQ(kernels.size(), 1U);
        const DirectConvNd::GradientSource source = DirectConvNd::emitGradient(kernels[0]);
        EXPECT_TRUE(source.reads_result);
        EXPECT_FALSE(source.sums_z);
        EXPECT_TRUE(source.stores_dz);
        EXPECT_TRUE(source.bias_gradient);
        EXPECT_EQ(source.layout.window_outputs, shape.outputs);
        EXPECT_EQ(source.layout.window_values, shape.values);
        EXPECT_EQ(source.layout.window_values, (4U * (shape.outputs + 2U) + 9U) * shape.cg + 3U * shape.outputs + 1U);
        EXPECT_EQ(source.sums, 9U * shape.cg);
        // The result beside dY; its derivative; no filter and no sum of Z.
        EXPECT_NE(source.source.find("* dy, const "), std::string::npos);
        EXPECT_NE(source.source.find("* result, "), std::string::npos);
        EXPECT_NE(source.source.find("const float d0 = dy_0 * (yr_0 > 0.0f ? 1.0f : 0.0f);"), std::string::npos);
        EXPECT_EQ(source.source.find("filter["), std::string::npos);
        EXPECT_EQ(source.source.find("float a0_0"), std::string::npos);
        // A step's loads of the result are with dY's, before its sums: held as loaded, decoded after the stores.
        EXPECT_NE(source.source.find("yn_0 = result[y_base + (step + 1) * Y_PLANE_ELEMENTS"), std::string::npos);
        EXPECT_LT(source.source.find("yn_0 = result[y_base + (step + 1)"), source.source.find("g0 = fmaf(d0"));
        // The same spec at Z has more values a thread, or more kernels.
        const DirectConvNd::GradientSpec at_z = gradientOf(shape.cg, {3, 3}, false);
        EXPECT_GT(DirectConvNd::gradientValues(at_z, shape.outputs), DirectConvNd::gradientValues(spec, shape.outputs));
    }
    // 8 a group: two kernels of the sums where Z's way is a forward kernel, dZ's kernel and two of the sums. The first
    // has the derivative and stores dZ; the second sums from that, and has the bias' sum.
    const DirectConvNd::GradientSpec eight = gradientOf(8);
    EXPECT_TRUE(DirectConvNd::gradientZParts(eight).empty());
    const std::vector<DirectConvNd::GradientSpec> kernels = DirectConvNd::gradientParts(eight);
    ASSERT_EQ(kernels.size(), 2U);
    EXPECT_EQ(DirectConvNd::gradientParts(gradientOf(8, {3, 3}, false)).size() + DirectConvNd::gradientZParts(gradientOf(8, {3, 3}, false)).size(), 4U);
    const DirectConvNd::GradientSource first = DirectConvNd::emitGradient(kernels[0]);
    const DirectConvNd::GradientSource last = DirectConvNd::emitGradient(kernels[1]);
    EXPECT_TRUE(first.reads_result);
    EXPECT_TRUE(first.stores_dz);
    EXPECT_FALSE(first.bias_gradient);
    EXPECT_FALSE(first.finish_source.empty());
    EXPECT_EQ(first.layout.window_outputs, 3U);
    EXPECT_EQ(first.layout.window_values, 178U);
    EXPECT_EQ(first.sums, 48U);
    EXPECT_FALSE(last.reads_result);
    EXPECT_FALSE(last.sums_z);
    EXPECT_FALSE(last.stores_dz);
    EXPECT_TRUE(last.bias_gradient);
    EXPECT_EQ(last.layout.window_outputs, 7U);
    EXPECT_EQ(last.layout.window_values, 183U);
    EXPECT_EQ(last.first_tap, 48U);
    EXPECT_EQ(last.source.find("result"), std::string::npos);
    // dZ not stored: each kernel takes it from dY and the result.
    DirectConvNd::GradientSpec unstored = eight;
    unstored.store_dz = false;
    const std::vector<DirectConvNd::GradientSpec> each = DirectConvNd::gradientParts(unstored);
    ASSERT_EQ(each.size(), 2U);
    for (const DirectConvNd::GradientSpec& kernel : each) {
        const DirectConvNd::GradientSource source = DirectConvNd::emitGradient(kernel);
        EXPECT_TRUE(source.reads_result);
        EXPECT_FALSE(source.stores_dz);
    }
    // A depthwise 9 x 9, which at Z is a walk for dZ and one for the sums, is one kernel.
    EXPECT_EQ(DirectConvNd::gradientParts(gradientOf(1, {9, 9}, false)).size(), 2U);
    EXPECT_EQ(DirectConvNd::gradientParts(gradientOf(1, {9, 9})).size(), 1U);
    // The rule, for a caller that can give the result: there where Z's way is more than one kernel, whatever the spec's
    // own setting; at Z where one kernel takes dZ and the sums.
    for (const bool set : {false, true}) {
        EXPECT_FALSE(DirectConvNd::derivativeFromResultByRule(gradientOf(1, {3, 3}, set)));
        EXPECT_FALSE(DirectConvNd::derivativeFromResultByRule(gradientOf(1, {7, 7}, set)));
        EXPECT_FALSE(DirectConvNd::derivativeFromResultByRule(gradientOf(2, {3, 3}, set)));
        EXPECT_FALSE(DirectConvNd::derivativeFromResultByRule(gradientOf(4, {3, 3}, set)));
        EXPECT_TRUE(DirectConvNd::derivativeFromResultByRule(gradientOf(8, {3, 3}, set)));
        EXPECT_TRUE(DirectConvNd::derivativeFromResultByRule(gradientOf(16, {3, 3}, set)));
        EXPECT_TRUE(DirectConvNd::derivativeFromResultByRule(gradientOf(1, {9, 9}, set)));
        EXPECT_TRUE(DirectConvNd::derivativeFromResultByRule(gradientOf(1, {11, 11}, set)));
    }
    for (uint32_t cg : {1U, 2U, 3U, 4U, 6U, 8U, 12U, 16U}) {
        for (const std::vector<uint32_t>& kernel : {std::vector<uint32_t>{3, 3}, {5, 5}, {7, 7}, {9, 9}, {3, 3, 3}}) {
            Case c;
            c.channels = 48 * cg;
            c.channels_per_group = c.outputs_per_group = cg;
            c.input_size = kernel.size() == 3 ? std::vector<uint64_t>{6, 28, 28} : std::vector<uint64_t>{28, 28};
            c.kernel = kernel;
            DirectConvNd::GradientSpec at_z;
            at_z.forward = specOf(filled(c));
            size_t kernels_at_z = 0;
            try {
                kernels_at_z = DirectConvNd::gradientZParts(at_z).size() + DirectConvNd::gradientParts(at_z).size();
            } catch (const std::invalid_argument&) {
                continue;  // no kernels hold it
            }
            EXPECT_EQ(DirectConvNd::derivativeFromResultByRule(at_z), kernels_at_z > 1) << cg << " a group, " << kernel.size() << " axes of " << kernel[0];
        }
    }
    // Not where the result does not give the derivative, the sums are not taken, or the spec sets Z's parts; and with
    // sums in a set count of kernels dZ is a kernel apart at Z, so there.
    DirectConvNd::GradientSpec rule_needs_z = gradientOf(8);
    rule_needs_z.forward.epilogue.result_derivative.clear();
    rule_needs_z.derivative_from_result = false;
    EXPECT_FALSE(DirectConvNd::derivativeFromResultByRule(rule_needs_z));
    DirectConvNd::GradientSpec rule_no_sums = gradientOf(8, {3, 3}, false);
    rule_no_sums.filter_gradient = false;
    EXPECT_FALSE(DirectConvNd::derivativeFromResultByRule(rule_no_sums));
    DirectConvNd::GradientSpec rule_z_parts = gradientOf(8, {3, 3}, false);
    rule_z_parts.forward.form = ForwardForm::Parts;
    EXPECT_FALSE(DirectConvNd::derivativeFromResultByRule(rule_z_parts));
    DirectConvNd::GradientSpec rule_sum_parts = gradientOf(1, {3, 3}, false);
    rule_sum_parts.sum_parts = 3;
    EXPECT_TRUE(DirectConvNd::derivativeFromResultByRule(rule_sum_parts));
    // What it is not: of an epilogue whose result does not give its derivative, without the sums, or with Z in parts.
    DirectConvNd::GradientSpec needs_z = gradientOf(4);
    needs_z.forward.epilogue.result_derivative.clear();
    EXPECT_THROW(DirectConvNd::validate(needs_z), std::invalid_argument);
    DirectConvNd::GradientSpec no_sums = gradientOf(4);
    no_sums.filter_gradient = false;
    EXPECT_THROW(DirectConvNd::validate(no_sums), std::invalid_argument);
    DirectConvNd::GradientSpec z_parts = gradientOf(4);
    z_parts.forward.form = ForwardForm::Parts;
    EXPECT_THROW(DirectConvNd::validate(z_parts), std::invalid_argument);
    DirectConvNd::GradientSpec linear = gradientOf(4);
    linear.forward.epilogue = DirectConvNd::Epilogue::bias(linear.forward.input_dtype);
    linear.store_dz = false;
    EXPECT_THROW(DirectConvNd::validate(linear), std::invalid_argument);
}

// The gradient kernel of groups of several channels (host only): its values, its sums, its finish's places, and the
// kernels the rule takes a gradient in at 2, 4 and 8 channels a group.
TEST(DirectConvNd, TheGradientKernelOfGroupsHoldsItsGroupsInputs) {
    const auto gradientOf = [](uint32_t cg, uint64_t channels = 256) {
        Case c;
        c.channels = channels;
        c.channels_per_group = c.outputs_per_group = cg;
        c.input_size = {28, 28};
        c.kernel = {3, 3};
        DirectConvNd::GradientSpec spec;
        spec.forward = specOf(filled(c));
        return spec;
    };
    // 2 and 4 a group: one kernel of dZ and the sums. Its values: the window and the row on its way in and the taps
    // twice (Z's and the sums') times the group's inputs, Z's chains, dY twice and the bias' sum.
    struct Shape {
        uint32_t cg;
        uint32_t outputs;
        uint32_t values;
    };
    for (const Shape& shape : {Shape{2, 7, 137}, Shape{4, 4, 193}}) {
        SCOPED_TRACE(std::to_string(shape.cg) + " channels a group");
        const DirectConvNd::GradientSpec spec = gradientOf(shape.cg);
        EXPECT_TRUE(DirectConvNd::gradientZParts(spec).empty());
        const std::vector<DirectConvNd::GradientSpec> kernels = DirectConvNd::gradientParts(spec);
        ASSERT_EQ(kernels.size(), 1U);
        const DirectConvNd::GradientSource source = DirectConvNd::emitGradient(kernels[0]);
        EXPECT_EQ(source.layout.window_outputs, shape.outputs);
        EXPECT_EQ(source.layout.window_values, shape.values);
        EXPECT_EQ(source.layout.window_values, DirectConvNd::gradientValues(spec, shape.outputs));
        EXPECT_EQ(source.layout.window_values, (4U * (shape.outputs + 2U) + 9U + shape.outputs + 9U) * shape.cg + 2U * shape.outputs + 1U);
        EXPECT_EQ(source.layout.input_elements, shape.cg);
        EXPECT_EQ(source.layout.packet_elements, 1U);
        EXPECT_EQ(source.sums, 9U * shape.cg);
        EXPECT_EQ(source.filter_taps, 9U * shape.cg);
        EXPECT_EQ(source.first_tap, 0U);
        EXPECT_TRUE(source.sums_z);
        EXPECT_TRUE(source.stores_dz);
        EXPECT_TRUE(source.bias_gradient);
        EXPECT_EQ(source.sets_per_lane, (28U + shape.outputs - 1U) / shape.outputs);
        // Z is the chains added, as the forward adds them; a tap's sums are one an input; a set is the sums and the bias'.
        EXPECT_NE(source.source.find("const float z0 = a0_0 + a0_1"), std::string::npos);
        EXPECT_NE(source.source.find("float g" + std::to_string(9U * shape.cg) + " = 0.0f;"), std::string::npos);
        EXPECT_EQ(source.source.find("float g" + std::to_string(9U * shape.cg + 1U) + " = 0.0f;"), std::string::npos);
        EXPECT_NE(source.source.find("sums[(set * (TAPS * GROUP_INPUTS + 1) + " + std::to_string(9U * shape.cg) + "LL) * CHANNELS + c0]"), std::string::npos);
        EXPECT_FALSE(source.finish_source.empty());
    }
    // 8 a group: no thread holds it all, and one kernel of dZ or of the sums would take one output. Z is the forward's
    // two runs (a forward kernel of two rows of taps, then dZ's kernel of the last), and the sums are two kernels.
    const DirectConvNd::GradientSpec eight = gradientOf(8);
    const std::vector<ForwardSpec> forward_parts = DirectConvNd::forwardParts(eight.forward);
    const std::vector<ForwardSpec> z = DirectConvNd::gradientZParts(eight);
    ASSERT_EQ(forward_parts.size(), 2U);
    ASSERT_EQ(z.size(), 1U);
    EXPECT_EQ(z[0].part_axis, forward_parts[0].part_axis);
    EXPECT_EQ(z[0].first_part_tap, forward_parts[0].first_part_tap);
    EXPECT_EQ(z[0].part_taps, forward_parts[0].part_taps);
    const std::vector<DirectConvNd::GradientSpec> kernels = DirectConvNd::gradientParts(eight);
    ASSERT_EQ(kernels.size(), 3U);
    EXPECT_EQ(kernels[0].forward.first_part_tap, forward_parts[1].first_part_tap);
    EXPECT_EQ(kernels[0].forward.part_taps, forward_parts[1].part_taps);
    const DirectConvNd::GradientSource dz = DirectConvNd::emitGradient(kernels[0]);
    EXPECT_EQ(dz.kernel_name, "thor_direct_convnd_window_dz_part");
    EXPECT_TRUE(dz.reads_partial);
    EXPECT_TRUE(dz.stores_dz);
    EXPECT_TRUE(dz.finish_source.empty());
    EXPECT_EQ(dz.layout.window_outputs, 4U);
    EXPECT_EQ(dz.layout.window_values, 164U);
    const DirectConvNd::GradientSource first_sums = DirectConvNd::emitGradient(kernels[1]);
    const DirectConvNd::GradientSource last_sums = DirectConvNd::emitGradient(kernels[2]);
    EXPECT_FALSE(first_sums.sums_z);
    EXPECT_EQ(first_sums.layout.window_outputs, 3U);
    EXPECT_EQ(first_sums.layout.window_values, 175U);
    EXPECT_EQ(first_sums.sums, 48U);  // two rows of three taps, eight inputs
    EXPECT_EQ(first_sums.first_tap, 0U);
    EXPECT_EQ(first_sums.filter_taps, 72U);
    EXPECT_FALSE(first_sums.bias_gradient);
    EXPECT_EQ(last_sums.layout.window_outputs, 7U);
    EXPECT_EQ(last_sums.layout.window_values, 183U);
    EXPECT_EQ(last_sums.sums, 24U);
    EXPECT_EQ(last_sums.first_tap, 48U);  // in the filter's elements of an output channel
    EXPECT_TRUE(last_sums.bias_gradient);
    for (const DirectConvNd::GradientSpec& kernel : kernels) EXPECT_LE(DirectConvNd::emitGradient(kernel).layout.window_values, DirectConvNd::kWindowValueLimit);
    // The sums of a dZ that is not stored cannot be a kernel apart from it: one kernel, at the outputs it holds.
    // (6 a group: one kernel of both holds one output a thread, where stored they are a kernel each.)
    EXPECT_EQ(DirectConvNd::gradientParts(gradientOf(6, 252)).size(), 2U);
    DirectConvNd::GradientSpec unstored = gradientOf(6, 252);
    unstored.store_dz = false;
    const std::vector<DirectConvNd::GradientSpec> together = DirectConvNd::gradientParts(unstored);
    ASSERT_EQ(together.size(), 1U);
    EXPECT_LT(DirectConvNd::emitGradient(together[0]).layout.window_outputs, DirectConvNd::kGroupPartOutputs);
    // A depthwise gradient's sums and places are its taps.
    Case depthwise_case;
    depthwise_case.channels = 64;
    depthwise_case.input_size = {12, 13};
    depthwise_case.kernel = {3, 3};
    DirectConvNd::GradientSpec depthwise;
    depthwise.forward = specOf(filled(depthwise_case));
    const DirectConvNd::GradientSource depthwise_source = DirectConvNd::emitGradient(depthwise);
    EXPECT_EQ(depthwise_source.sums, 9U);
    EXPECT_EQ(depthwise_source.filter_taps, 9U);
    EXPECT_EQ(depthwise_source.source.find("GROUP_INPUTS"), std::string::npos);
}

// Groups of several channels on the device: the forward and, at strides of 1, the gradient of x, against the
// definition; and one kernel's bits are the same whatever a thread's outputs and a lane's steps.
TEST(DirectConvNd, GroupsOfSeveralChannelsMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 2600;
    const auto grouped = [](const std::string& name, uint64_t channels, uint32_t cg, uint32_t m, std::vector<uint64_t> size, std::vector<uint32_t> kernel) {
        Case c = shaped(name, channels, std::move(size), std::move(kernel));
        c.channels_per_group = cg;
        c.outputs_per_group = m;
        return c;
    };
    std::vector<Case> cases = {grouped("3 x 3, 2 in 2 out", 64, 2, 2, {14, 15}, {3, 3}),         grouped("3 x 3, 4 in 4 out", 64, 4, 4, {14, 15}, {3, 3}),
                               grouped("3 x 3, 8 in 8 out", 64, 8, 8, {12, 13}, {3, 3}),         grouped("3 x 3, 16 in 16 out", 32, 16, 16, {10, 11}, {3, 3}),
                               grouped("3 x 3, 3 in 5 out", 40, 3, 5, {12, 13}, {3, 3}),         grouped("3 x 3, 12 in 12 out", 24, 12, 12, {10, 11}, {3, 3}),
                               grouped("3 x 3, 1 in 3 out", 48, 1, 3, {12, 13}, {3, 3}),         grouped("3 x 3, 6 in 1 out", 16, 6, 1, {12, 13}, {3, 3}),
                               grouped("1 x 1, 4 in 4 out", 64, 4, 4, {9, 11}, {1, 1}),          grouped("5 x 5, 4 in 4 out", 32, 4, 4, {12, 13}, {5, 5}),
                               grouped("2 x 4, 4 in 2 out", 32, 4, 2, {9, 11}, {2, 4}),          grouped("3 x 3 x 3, 2 in 2 out", 32, 2, 2, {6, 9, 10}, {3, 3, 3}),
                               grouped("3 x 3 x 3, 4 in 4 out", 32, 4, 4, {6, 9, 10}, {3, 3, 3}), grouped("3 x 3 x 3, 8 in 8 out", 16, 8, 8, {5, 6, 9}, {3, 3, 3}),
                               grouped("1 x 3 x 3, 4 in 2 out", 16, 4, 2, {5, 6, 9}, {1, 3, 3})};
    Case dilated = grouped("3 x 3 at dilation 2 x 3, 4 in 4 out", 32, 4, 4, {13, 17}, {3, 3});
    dilated.dilation = {2, 3};
    cases.push_back(dilated);
    Case uneven = grouped("4 x 2 with padding 1 + 2 and 0 + 1, 4 in 2 out", 32, 4, 2, {12, 9}, {4, 2});
    uneven.pre_padding = {1, 0};
    uneven.post_padding = {2, 1};
    cases.push_back(uneven);
    Case inactive = grouped("3 x 3, 4 in 4 out, three of five batch items", 32, 4, 4, {8, 8}, {3, 3});
    inactive.batch = 5;
    inactive.active = 3;
    cases.push_back(inactive);
    for (DataType dtype : {DataType::BF16, DataType::FP32, DataType::FP16}) {
        for (Case c : cases) {
            c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
            c.name += std::string(" ") + (dtype == DataType::BF16 ? "bf16" : dtype == DataType::FP32 ? "fp32" : "fp16");
            (void)runCase(c, seed);
            Case without = c;
            without.epilogue = 0;
            without.name += ", no epilogue";
            (void)runCase(without, seed + 1000);
            (void)runInputGradient(c, seed);
            ++seed;
        }
    }
    // At a stride: the forward, and the gradient of x by its lattice's kernels (a stem's outputs a group are past a
    // thread's, so it has the forward alone).
    for (DataType dtype : {DataType::BF16, DataType::FP32}) {
        Case strided = grouped("3 x 3 at stride 2, 4 in 4 out", 32, 4, 4, {13, 14}, {3, 3});
        strided.stride = {2, 2};
        strided.input_dtype = strided.filter_dtype = strided.output_dtype = dtype;
        (void)runCase(strided, seed++);
        (void)runInputGradient(strided, seed++);
        Case stem = grouped("7 x 7 at stride 2, 3 in 32 out", 32, 3, 32, {20, 22}, {7, 7});
        stem.stride = {2, 2};
        stem.input_dtype = stem.filter_dtype = stem.output_dtype = dtype;
        (void)runCase(stem, seed++);
        Case uneven_strides = grouped("3 x 3 x 3 at strides 1 x 2 x 1, 2 in 4 out", 32, 2, 4, {6, 9, 10}, {3, 3, 3});
        uneven_strides.stride = {1, 2, 1};
        uneven_strides.input_dtype = uneven_strides.filter_dtype = uneven_strides.output_dtype = dtype;
        (void)runCase(uneven_strides, seed++);
        (void)runInputGradient(uneven_strides, seed++);
    }
    // The gradient of x at a stride, more of it: one kernel of every class, a kernel a class where no thread holds them
    // together (16 a group, 5 x 5 at 8), groups that are not square, strides past the filter and of one axis, no
    // padding, a dilation, and batch items that are not active.
    {
        const auto strided = [&](std::string name, uint64_t channels, uint32_t cg, uint32_t m, std::vector<uint64_t> size, std::vector<uint32_t> kernel,
                                 std::vector<uint32_t> stride) {
            Case c = grouped(std::move(name), channels, cg, m, std::move(size), std::move(kernel));
            c.stride = std::move(stride);
            return c;
        };
        std::vector<Case> at_a_stride = {strided("3 x 3 at stride 2, 2 in 2 out", 32, 2, 2, {13, 14}, {3, 3}, {2, 2}),
                                         strided("3 x 3 at stride 2, 8 in 8 out", 32, 8, 8, {13, 14}, {3, 3}, {2, 2}),
                                         strided("3 x 3 at stride 2, 16 in 16 out", 32, 16, 16, {13, 14}, {3, 3}, {2, 2}),
                                         strided("3 x 3 at stride 2, 3 in 5 out", 40, 3, 5, {12, 14}, {3, 3}, {2, 2}),
                                         strided("3 x 3 at stride 2, 6 in 1 out", 16, 6, 1, {12, 14}, {3, 3}, {2, 2}),
                                         strided("3 x 3 at stride 2, 1 in 3 out", 48, 1, 3, {12, 14}, {3, 3}, {2, 2}),
                                         strided("5 x 5 at stride 2, 4 in 4 out", 32, 4, 4, {13, 15}, {5, 5}, {2, 2}),
                                         strided("5 x 5 at stride 2, 8 in 8 out", 32, 8, 8, {13, 15}, {5, 5}, {2, 2}),
                                         strided("7 x 7 at stride 2, 2 in 2 out", 16, 2, 2, {15, 16}, {7, 7}, {2, 2}),
                                         strided("3 x 3 at stride 3, 4 in 4 out", 32, 4, 4, {13, 13}, {3, 3}, {3, 3}),
                                         strided("2 x 2 at stride 3, 4 in 4 out", 32, 4, 4, {9, 9}, {2, 2}, {3, 3}),
                                         strided("3 x 5 at strides 1 x 2, 4 in 2 out", 32, 4, 2, {12, 14}, {3, 5}, {1, 2}),
                                         strided("1 x 1 at stride 2, 4 in 4 out", 32, 4, 4, {12, 14}, {1, 1}, {2, 2}),
                                         strided("3 x 3 x 3 at stride 2, 4 in 4 out", 32, 4, 4, {6, 9, 10}, {3, 3, 3}, {2, 2, 2}),
                                         strided("3 x 3 x 3 at stride 2, 2 in 2 out", 32, 2, 2, {6, 9, 10}, {3, 3, 3}, {2, 2, 2})};
        Case unpadded = strided("3 x 3 at stride 2 without padding, 4 in 4 out", 32, 4, 4, {13, 15}, {3, 3}, {2, 2});
        unpadded.pre_padding = {0, 0};
        unpadded.post_padding = {0, 0};
        at_a_stride.push_back(unpadded);
        Case dilated_strided = strided("3 x 3 at stride 2 and dilation 3, 4 in 4 out", 32, 4, 4, {15, 17}, {3, 3}, {2, 2});
        dilated_strided.dilation = {3, 3};
        at_a_stride.push_back(dilated_strided);
        Case inactive_strided = strided("3 x 3 at stride 2, 4 in 4 out, three of five batch items", 32, 4, 4, {12, 14}, {3, 3}, {2, 2});
        inactive_strided.batch = 5;
        inactive_strided.active = 3;
        at_a_stride.push_back(inactive_strided);
        for (DataType dtype : {DataType::BF16, DataType::FP32, DataType::FP16}) {
            for (Case c : at_a_stride) {
                c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
                c.name += std::string(" ") + (dtype == DataType::BF16 ? "bf16" : dtype == DataType::FP32 ? "fp32" : "fp16");
                const std::vector<float> by_rule = runInputGradient(c, seed);
                // A class' sum is the same chains in a kernel of its own and in the kernel of every class: the same bits.
                const std::vector<float> a_class = runInputGradient(c, seed, std::nullopt, DirectConvNd::StridedGradientKernels::AClass);
                EXPECT_EQ(differingBits(by_rule, a_class), 0U) << c.name;
                ++seed;
            }
        }
    }
    // x, the filter and y of different dtypes.
    Case mixed = grouped("3 x 3, 4 in 4 out, x bf16, filter fp32, y fp32", 32, 4, 4, {10, 11}, {3, 3});
    mixed.filter_dtype = DataType::FP32;
    mixed.output_dtype = DataType::FP32;
    (void)runCase(mixed, seed++);
    (void)runInputGradient(mixed, seed++);
    // One kernel sums an output the same way whatever a thread's outputs and a lane's steps: the same bits.
    for (DataType dtype : {DataType::BF16, DataType::FP32}) {
        Case c = grouped("3 x 3, 4 in 4 out", 64, 4, 4, {14, 15}, {3, 3});
        c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
        const std::vector<float> by_rule = runCase(c, seed);
        Case one_output = c;
        one_output.window = true;
        one_output.window_outputs = 1;
        one_output.name += ", one output a thread";
        EXPECT_EQ(differingBits(by_rule, runCase(one_output, seed)), 0U) << one_output.name;
        Case five = c;
        five.window = true;
        five.window_outputs = 5;
        five.steps_per_lane = 3;
        five.name += ", five outputs a thread and lanes of three steps";
        EXPECT_EQ(differingBits(by_rule, runCase(five, seed)), 0U) << five.name;
        ++seed;
    }
    // A set count of parts, and a cut on the last axis.
    Case two_parts = grouped("3 x 3, 8 in 8 out, in two kernels", 32, 8, 8, {12, 13}, {3, 3});
    two_parts.parts = true;
    two_parts.part_count = 2;
    (void)runCase(two_parts, seed++);
    Case by_column = grouped("3 x 3, 4 in 4 out, a kernel a column of taps", 32, 4, 4, {12, 13}, {3, 3});
    by_column.input_dtype = by_column.filter_dtype = by_column.output_dtype = DataType::FP32;
    by_column.parts = true;
    by_column.part_count = 3;
    by_column.cut_axis = 1;
    (void)runCase(by_column, seed++);
}

// The window kernel's source (host only): no shared memory, no barrier, the taps in registers, and the step written
// out once for every place the oldest row can be.
TEST(DirectConvNd, TheWindowSourceHasNoSharedMemoryAndNoBarrier) {
    {
        ForwardSpec spec = hostSpec(96, {56, 56}, {7, 7});
        spec.form = ForwardForm::Window;
        spec.window_outputs = 8;
        spec.max_packet_elements = 1;
        const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(spec);
        EXPECT_EQ(source.kernel_name, "thor_direct_convnd_window_forward");
        EXPECT_EQ(source.input_packet_bytes, 2U);
        EXPECT_EQ(source.output_packet_bytes, 2U);
        EXPECT_EQ(source.source.find("__shared__"), std::string::npos);
        EXPECT_EQ(source.source.find("__syncthreads"), std::string::npos);
        EXPECT_EQ(count(source.source, "const float w"), 49U);
        // Seven rows, so seven places: 49 taps of 8 outputs each time, less the first products.
        EXPECT_EQ(count(source.source, "fmaf("), 7U * (49U * 8U - 8U));
        // 14 columns a row: the seven rows of a lane's first step, decoded where they are loaded, and one row a
        // step, held as loaded until the window takes it in.
        EXPECT_EQ(count(source.source, "packet = *reinterpret_cast"), 7U * 14U);
        EXPECT_EQ(count(source.source, " = *reinterpret_cast<const "), 7U * 14U + 7U * 14U);
        EXPECT_EQ(count(source.source, "__nv_bfloat16 n0_0_"), 7U * 14U);
        EXPECT_EQ(count(source.source, " = __bfloat162float(n0_0_"), 7U * 14U);
        // One store an output.
        EXPECT_EQ(count(source.source, "y_out;\n      }"), 7U * 8U);
    }
    {
        // A stride of 2 on the walk over 3 rows: two rows a step, three places. FP32 at 2 channels a thread.
        Case c;
        c.input_dtype = c.filter_dtype = c.output_dtype = DataType::FP32;
        c.channels = 6;
        c.input_size = {12, 12};
        c.kernel = {3, 3};
        c.stride = {2, 1};
        const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(specOf(filled(onWindow(c, 3, 2))));
        EXPECT_EQ(source.layout.packet_elements, 2U);
        EXPECT_EQ(source.input_packet_bytes, 8U);
        EXPECT_EQ(count(source.source, "fmaf("), 3U * (9U * 3U * 2U - 3U * 2U));
        EXPECT_EQ(count(source.source, " = *reinterpret_cast<const "), 3U * 5U + 3U * 2U * 5U);
    }
    {
        // A stride past the filter: every row is new every step, so the step is written once; and the rows and
        // columns between the taps are not loaded.
        Case c;
        c.channels = 8;
        c.input_size = {12, 12};
        c.kernel = {1, 1};
        c.stride = {2, 2};
        const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(specOf(filled(onWindow(c, 4, 1))));
        EXPECT_EQ(source.layout.window_columns, 7U);
        EXPECT_EQ(count(source.source, " = *reinterpret_cast<const "), 4U + 4U);
        EXPECT_EQ(count(source.source, "++step;"), 1U);
    }
}

// One window kernel with a set shape of thread on the geometries (three outputs and two channels a thread, in FP32,
// where a thread holds that): the definition. The rule's kernels on them are the tests' above.
TEST(DirectConvNd, ASetShapeOfThreadMatchesTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 700;
    uint32_t ran = 0;
    for (const Case& c : geometryCases()) {
        Case narrow = onWindow(c, 3, 2);
        narrow.input_dtype = narrow.filter_dtype = narrow.output_dtype = DataType::FP32;
        const ForwardSpec spec = specOf(filled(narrow));
        if (spec.output_size.back() < 3 || DirectConvNd::windowValues(spec, DirectConvNd::packetElements(spec), 3) > DirectConvNd::kWindowValueLimit)
            continue;
        (void)runCase(narrow, seed++);
        ++ran;
    }
    EXPECT_GE(ran, 8U);
}

// The window kernel sums the taps in the filter's order: the same bits, whatever a thread takes and however long a
// lane is.
TEST(DirectConvNd, TheWindowKernelIsTheSameBitsWhateverAThreadTakes) {
    REQUIRE_CUDA_DEVICE();
    for (DataType dtype : {DataType::BF16, DataType::FP32}) {
        std::vector<Case> bases = {shaped("rank 2", 48, {12, 20}, {3, 5}), shaped("rank 2, 7 x 7", 24, {13, 14}, {7, 7}),
                                   shaped("rank 3", 16, {6, 9, 10}, {3, 3, 3})};
        {
            Case strided = shaped("rank 2, stride 2 x 3, dilation 2 x 1", 16, {17, 19}, {3, 3});
            strided.stride = {2, 3};
            strided.dilation = {2, 1};
            bases.push_back(strided);
        }
        for (Case base : bases) {
            base.input_dtype = base.filter_dtype = base.output_dtype = dtype;
            base.name += dtype == DataType::BF16 ? ", BF16" : ", FP32";
            const std::vector<float> want = runCase(base, 800);
            uint32_t compared = 0;
            for (uint32_t outputs : {0U, 1U, 2U, 3U, 5U, 8U}) {
                for (uint32_t most : {1U, 2U, 8U}) {
                    Case c = onWindow(base, outputs, most);
                    if (outputs != 0) {
                        const ForwardSpec spec = specOf(filled(c));
                        if (outputs > spec.output_size.back()) continue;
                        if (DirectConvNd::windowValues(spec, DirectConvNd::packetElements(spec), outputs) > DirectConvNd::kWindowValueLimit) continue;
                    }
                    EXPECT_EQ(differingBits(runCase(c, 800), want), 0U) << c.name;
                    c.steps_per_lane = 1 + outputs;
                    c.name += ", lanes of " + std::to_string(c.steps_per_lane);
                    EXPECT_EQ(differingBits(runCase(c, 800), want), 0U) << c.name;
                    ++compared;
                }
            }
            EXPECT_GE(compared, 6U) << base.name;
        }
    }
}

// A forward in window kernels over parts of the filter (ForwardForm::Parts): the kernels and their sources (host only).
TEST(DirectConvNd, AForwardInPartsIsWindowKernelsOfRunsOfTheFilter) {
    const auto inParts = [](ForwardSpec spec, uint32_t count = 0) {
        spec.form = ForwardForm::Parts;
        spec.part_count = count;
        return spec;
    };
    // 11 x 11, which no window thread holds: in parts, the rule's form for it, two window kernels, of six and five
    // rows of taps.
    {
        const ForwardSpec whole = hostSpec(96, {28, 28}, {11, 11});
        EXPECT_EQ(DirectConvNd::preferredForm(whole), ForwardForm::Parts);

        const std::vector<ForwardSpec> parts = DirectConvNd::forwardParts(inParts(whole));
        ASSERT_EQ(parts.size(), 2U);
        // The rule's parts are those a spec asks for with the rule's count: the same kernels.
        const std::vector<ForwardSpec> by_rule = DirectConvNd::forwardParts(whole);
        ASSERT_EQ(by_rule.size(), 2U);
        for (size_t i = 0; i < 2; ++i) EXPECT_EQ(DirectConvNd::emitForward(by_rule[i]).source, DirectConvNd::emitForward(parts[i]).source) << i;
        for (const ForwardSpec& part : parts) {
            EXPECT_EQ(part.form, std::optional<ForwardForm>(ForwardForm::Window));
            EXPECT_EQ(part.part_count, 0U);
            EXPECT_EQ(DirectConvNd::preferredForm(part), ForwardForm::Window);  // a part is one kernel
            ASSERT_EQ(DirectConvNd::forwardParts(part).size(), 1U);                     // and is itself
        }
        EXPECT_EQ(parts[0].first_part_tap, 0U);
        EXPECT_EQ(parts[0].part_taps, 6U);
        EXPECT_EQ(parts[1].first_part_tap, 6U);
        EXPECT_EQ(parts[1].part_taps, 5U);
        // A thread: the rows of its taps and the row on its way in, by ten columns and its outputs; its taps; its
        // sums; and, where it goes on from the part before, the next step's partial sums.
        EXPECT_EQ(DirectConvNd::windowValues(parts[0], 1, 7), (6U + 1U) * 17U + 66U + 7U);
        EXPECT_EQ(DirectConvNd::windowValues(parts[1], 1, 7), (5U + 1U) * 17U + 55U + 7U + 7U);
        EXPECT_GT(DirectConvNd::windowValues(parts[0], 1, 8), DirectConvNd::kGradientPreferredValues);

        const DirectConvNd::ForwardSource first = DirectConvNd::emitForward(parts[0]);
        const DirectConvNd::ForwardSource last = DirectConvNd::emitForward(parts[1]);
        for (const DirectConvNd::ForwardSource* source : {&first, &last}) {
            EXPECT_EQ(source->kernel_name, "thor_direct_convnd_window_part");
            EXPECT_EQ(source->layout.window_outputs, 7U);
            EXPECT_EQ(source->layout.packet_elements, 1U);
            EXPECT_EQ(source->filter_taps, 121U);
            EXPECT_EQ(count(source->source, "__syncthreads"), 0U);
            EXPECT_EQ(count(source->source, "__shared__"), 0U);
            EXPECT_EQ(count(source->source, "* y, float* partial, unsigned int active_rows, unsigned int steps_per_lane)"), 1U);
            EXPECT_EQ(count(source->source, "constexpr long long FILTER_TAPS = 121LL;"), 1U);
        }
        EXPECT_EQ(first.layout.taps, 66U);
        EXPECT_EQ(first.layout.warm_rows, 6U);
        EXPECT_EQ(first.layout.window_values, 192U);
        EXPECT_EQ(first.first_tap, 0U);
        EXPECT_FALSE(first.reads_partial);
        EXPECT_TRUE(first.writes_partial);
        EXPECT_EQ(last.layout.taps, 55U);
        EXPECT_EQ(last.layout.warm_rows, 5U);
        EXPECT_EQ(last.layout.window_values, 171U);
        EXPECT_EQ(last.first_tap, 66U);
        EXPECT_TRUE(last.reads_partial);
        EXPECT_FALSE(last.writes_partial);
        // The first part: its own taps of the filter, a product to begin each sum, the sums stored as they are, no
        // epilogue and no y.
        EXPECT_EQ(count(first.source, "const float w65_0 = "), 1U);
        EXPECT_EQ(count(first.source, "const float w66_0 = "), 0U);
        EXPECT_EQ(count(first.source, "FILTER_TAPS + 65LL]"), 1U);
        EXPECT_EQ(count(first.source, "float a0_0 = w0_0 * "), 6U);  // once for every place the oldest row can be
        EXPECT_EQ(count(first.source, " = fmaf(w"), 6U * (66U * 7U - 7U));
        EXPECT_EQ(count(first.source, "] = a0_0;"), 6U);
        EXPECT_EQ(count(first.source, "partial[y_base + step * Y_PLANE_ELEMENTS + 6LL * CHANNELS] = a6_0;"), 6U);
        EXPECT_EQ(count(first.source, "pn0_0"), 0U);
        EXPECT_EQ(count(first.source, "y + (y_base"), 0U);
        EXPECT_EQ(count(first.source, "e0["), 0U);
        // The last: the filter's later taps, every sum begun from the partial sum (loaded a step ahead, with the
        // rows), the epilogue and y.
        EXPECT_EQ(count(last.source, "const float w0_0 = " + std::string("__bfloat162float(filter[(c0 + 0LL) * FILTER_TAPS + 66LL]);")), 1U);
        EXPECT_EQ(count(last.source, "FILTER_TAPS + 120LL]"), 1U);
        EXPECT_EQ(count(last.source, "float a0_0 = fmaf(w0_0, "), 5U);
        EXPECT_EQ(count(last.source, ", p6_0);"), 5U);
        EXPECT_EQ(count(last.source, " = fmaf(w"), 5U * 55U * 7U);
        EXPECT_EQ(count(last.source, "float p0_0 = 0.0f;"), 1U);
        EXPECT_EQ(count(last.source, "p0_0 = partial[y_base + step_begin * Y_PLANE_ELEMENTS + 0LL * CHANNELS];"), 1U);
        EXPECT_EQ(count(last.source, "if (more) pn0_0 = partial[y_base + (step + 1) * Y_PLANE_ELEMENTS + 0LL * CHANNELS];"), 5U);
        EXPECT_EQ(count(last.source, "p0_0 = pn0_0;"), 5U);
        EXPECT_EQ(count(last.source, "] = a0_0;"), 0U);
        EXPECT_EQ(count(last.source, "e0[c0 + 0LL]"), 1U);
        EXPECT_EQ(count(last.source, "y + (y_base + step * Y_PLANE_ELEMENTS + 0LL * CHANNELS)"), 5U);
        // Its window's first row is six rows of taps after the filter's.
        EXPECT_EQ(count(last.source, "const long long row = step_begin * STRIDE_0 - PRE_0 + 0LL + 6LL;"), 1U);
        EXPECT_EQ(count(first.source, "const long long row = step_begin * STRIDE_0 - PRE_0 + 0LL;"), 1U);
        // A partial sum's load comes before the step's store, and the next row's with it.
        const size_t loop = last.source.find("for (;;)");
        EXPECT_LT(last.source.find("pn6_0 = partial", loop), last.source.find("float a0_0 = fmaf", loop));

        // The gradient of x's form: the filter read from its last tap.
        ForwardSpec flipped = whole;
        flipped.filter_flipped = true;
        flipped.epilogue = Epilogue::none();
        const std::vector<ForwardSpec> flipped_parts = DirectConvNd::forwardParts(inParts(flipped));
        ASSERT_EQ(flipped_parts.size(), 2U);
        EXPECT_EQ(count(DirectConvNd::emitForward(flipped_parts[0]).source, "const float w0_0 = __bfloat162float(filter[(c0 + 0LL) * FILTER_TAPS + 120LL]);"), 1U);
        EXPECT_EQ(count(DirectConvNd::emitForward(flipped_parts[1]).source, "const float w54_0 = __bfloat162float(filter[(c0 + 0LL) * FILTER_TAPS + 0LL]);"), 1U);

        // A filter's parts that take as many taps and begin and end their sums alike are one source, so one compiled
        // kernel: of 31 x 31's sixteen, the fourteen between its first and its last (forwardParts sets
        // part_tap_at_launch on them). The gradient of x's parts too. 11 x 11's two above share nothing, and are as
        // they were measured.
        for (const bool flip : {false, true}) {
            ForwardSpec many = hostSpec(32, {56, 56}, {31, 31});
            if (flip) {
                many.filter_flipped = true;
                many.epilogue = Epilogue::none();
            }
            const std::vector<ForwardSpec> many_parts = DirectConvNd::forwardParts(many);
            ASSERT_EQ(many_parts.size(), 16U);
            const std::string between = DirectConvNd::emitForward(many_parts[1]).source;
            std::vector<std::string> sources;
            for (size_t i = 0; i < many_parts.size(); ++i) {
                const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(many_parts[i]);
                const bool alike = i >= 1 && i + 1 < many_parts.size();
                EXPECT_EQ(many_parts[i].part_tap_at_launch, alike) << i;
                EXPECT_EQ(source.tap_at_launch, alike) << i;
                EXPECT_EQ(source.first_part_tap, 2U * i);
                EXPECT_EQ(source.first_tap, 62U * i);
                EXPECT_EQ(source.source == between, alike) << i;
                // Those take the first of their taps at the launch; the first and the last, alone in their shapes,
                // have theirs as constants.
                EXPECT_EQ(count(source.source, "unsigned int steps_per_lane, unsigned int first_part_tap)"), alike ? 1U : 0U) << i;
                EXPECT_EQ(count(source.source, "const long long FIRST_ROW = static_cast<long long>(first_part_tap) * DILATION_0;"), alike ? 1U : 0U) << i;
                EXPECT_EQ(count(source.source, "const long long FIRST_TAP = static_cast<long long>(first_part_tap) * 31LL;"), alike ? 1U : 0U) << i;
                EXPECT_EQ(count(source.source, flip ? "LL - FIRST_TAP]" : "FILTER_TAPS + FIRST_TAP + "), alike ? 62U : 0U) << i;
                EXPECT_EQ(count(source.source, "+ FIRST_ROW;") != 0U, alike) << i;  // the rows of its window
                if (std::find(sources.begin(), sources.end(), source.source) == sources.end()) sources.push_back(source.source);
            }
            EXPECT_EQ(sources.size(), 3U);
        }

        // Other counts of kernels: as even as they come, the longer first.
        const std::vector<ForwardSpec> three = DirectConvNd::forwardParts(inParts(whole, 3));
        ASSERT_EQ(three.size(), 3U);
        EXPECT_EQ(three[0].part_taps, 4U);
        EXPECT_EQ(three[1].first_part_tap, 4U);
        EXPECT_EQ(three[1].part_taps, 4U);
        EXPECT_EQ(three[2].first_part_tap, 8U);
        EXPECT_EQ(three[2].part_taps, 3U);
        const DirectConvNd::ForwardSource middle = DirectConvNd::emitForward(three[1]);
        EXPECT_TRUE(middle.reads_partial);
        EXPECT_TRUE(middle.writes_partial);
        EXPECT_EQ(middle.first_tap, 44U);
        EXPECT_EQ(DirectConvNd::forwardParts(inParts(whole, 11)).size(), 11U);
        // Set outputs a thread are every part's.
        ForwardSpec two_outputs = inParts(whole);
        two_outputs.window_outputs = 2;
        two_outputs.max_packet_elements = 1;
        for (const ForwardSpec& part : DirectConvNd::forwardParts(two_outputs)) EXPECT_EQ(DirectConvNd::forwardLayout(part).window_outputs, 2U);
    }
    // 5 x 5 x 5: three kernels, of two, two and one of the taps of the axis it is cut on. The rule's is the middle
    // axis: every row of the walk, seven outputs a thread, and a part's taps in runs of the filter's. Where a spec
    // asks for the first axis: planes of taps, adjacent in the filter, at four outputs a thread for two planes.
    for (const bool first_axis : {false, true}) {
        ForwardSpec cube = inParts(hostSpec(64, {8, 28, 28}, {5, 5, 5}));
        if (first_axis) cube.cut_axis = 0;
        const std::vector<ForwardSpec> parts = DirectConvNd::forwardParts(cube);
        ASSERT_EQ(parts.size(), 3U);
        const uint32_t run[3] = {2, 2, 1};
        const uint32_t first_tap[3] = {0, first_axis ? 50U : 10U, first_axis ? 100U : 20U};
        const uint32_t outputs[3] = {first_axis ? 4U : 7U, first_axis ? 4U : 7U, 7};
        for (size_t i = 0; i < 3; ++i) {
            const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(parts[i]);
            EXPECT_EQ(parts[i].part_axis, first_axis ? 0U : 1U) << i;
            EXPECT_FALSE(parts[i].cut_axis.has_value()) << i;
            EXPECT_EQ(parts[i].part_taps, run[i]) << i;
            EXPECT_EQ(source.first_tap, first_tap[i]) << i;
            EXPECT_EQ(source.tap_run, first_axis ? 0U : run[i] * 5U) << i;
            EXPECT_EQ(source.tap_period, first_axis ? 0U : 25U) << i;
            EXPECT_EQ(source.layout.taps, run[i] * 25U) << i;
            EXPECT_EQ(source.layout.warm_rows, first_axis ? run[i] : 5U) << i;
            EXPECT_EQ(source.layout.window_outputs, outputs[i]) << i;
            EXPECT_LE(source.layout.window_values, DirectConvNd::kGradientPreferredValues) << i;
            EXPECT_EQ(source.filter_taps, 125U) << i;
            EXPECT_EQ(source.reads_partial, i != 0) << i;
            EXPECT_EQ(source.writes_partial, i != 2) << i;
        }
    }
    // A filter one window kernel holds can be asked for in parts too (9 x 9: two).
    EXPECT_EQ(DirectConvNd::forwardParts(inParts(hostSpec(96, {28, 28}, {9, 9}))).size(), 2U);
    // What it is not.
    {
        const ForwardSpec whole = hostSpec(96, {28, 28}, {11, 11});
        EXPECT_THROW((void)DirectConvNd::forwardLayout(inParts(whole)), std::invalid_argument);  // several kernels
        EXPECT_THROW((void)DirectConvNd::emitForward(inParts(whole)), std::invalid_argument);
        EXPECT_THROW(DirectConvNd::validate(inParts(whole, 1)), std::invalid_argument);
        EXPECT_THROW(DirectConvNd::validate(inParts(whole, 12)), std::invalid_argument);
        ForwardSpec count_without_form = whole;
        count_without_form.part_count = 2;
        EXPECT_THROW(DirectConvNd::validate(count_without_form), std::invalid_argument);
        ForwardSpec part_in_parts = inParts(whole);  // a part is one kernel
        part_in_parts.part_taps = 5;
        EXPECT_THROW(DirectConvNd::validate(part_in_parts), std::invalid_argument);
        ForwardSpec part = whole;
        part.part_taps = 11;  // all of them is not a part
        EXPECT_THROW(DirectConvNd::validate(part), std::invalid_argument);
        part.part_taps = 5;
        part.first_part_tap = 7;
        EXPECT_THROW(DirectConvNd::validate(part), std::invalid_argument);
        part.first_part_tap = 6;
        EXPECT_NO_THROW(DirectConvNd::validate(part));
        // One row of 100 taps is more than a thread holds: two kernels of half of it, cut on the last axis. The first
        // axis, with one tap, has no runs.
        ForwardSpec row = inParts(hostSpec(8, {4, 120}, {1, 100}));
        EXPECT_EQ(DirectConvNd::forwardParts(row).size(), 2U);
        EXPECT_EQ(DirectConvNd::forwardParts(row)[1].part_axis, 1U);
        row.cut_axis = 0;
        EXPECT_THROW((void)DirectConvNd::forwardParts(row), std::invalid_argument);
        // On a gradient the form of parts is of Z (gradientParts): with a derivative, and several kernels.
        DirectConvNd::GradientSpec gradient;
        gradient.forward = inParts(whole);
        EXPECT_NO_THROW(DirectConvNd::validate(gradient));
        EXPECT_THROW((void)DirectConvNd::emitGradient(gradient), std::invalid_argument);
        gradient.forward.epilogue = Epilogue::bias(DataType::BF16);
        gradient.store_dz = false;
        EXPECT_THROW(DirectConvNd::validate(gradient), std::invalid_argument);
    }
}

// A forward in parts cut on the first axis on the GPU: the definition, and the same bits however many kernels take
// it and from one kernel where a thread holds the filter (every sum has its taps in the filter's order, whichever
// kernel takes them), over dtypes, epilogues, counts of kernels, lanes, strides, dilations, paddings, batch items
// past the active ones, and the gradient of x's form. The first axis is the rule's cut at rank 2; at rank 3, where
// the rule cuts the middle axis, it is a spec's (cut_axis), and the rule's kernels are the middle axis' parts and
// their bits (PartsCutOnAnotherAxisMatchTheDefinition).
TEST(DirectConvNd, AForwardInPartsOfTheFirstAxisIsTheSameBitsWhateverItsKernels) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 2154;
    const auto inParts = [](Case c, uint32_t count = 0) {
        c.parts = true;
        c.cut_axis = 0;
        c.part_count = count;
        c.name += count == 0 ? ", in parts" : ", in " + std::to_string(count) + " parts";
        return c;
    };
    const auto typed = [](Case c, DataType dtype, int epilogue) {
        c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
        c.epilogue = epilogue;
        c.name += dtype == DataType::BF16 ? " bf16" : dtype == DataType::FP32 ? " fp32" : " fp16";
        c.name += epilogue == 2 ? ", bias and ReLU" : epilogue == 1 ? ", bias" : ", no epilogue";
        return c;
    };
    const Case eleven = shaped("11 x 11", 16, {13, 14}, {11, 11});
    const Case cube = shaped("5 x 5 x 5", 8, {6, 7, 8}, {5, 5, 5});
    // The two filters: a 16-bit y (the sums between the kernels in a buffer) and an FP32 one (in y itself).
    std::vector<Case> bases = {typed(eleven, DataType::BF16, 2), typed(eleven, DataType::FP32, 1), typed(eleven, DataType::FP16, 0),
                               typed(cube, DataType::BF16, 2), typed(cube, DataType::FP32, 2)};
    for (const Case& base : bases) {
        // The parts' kernels stay loaded for the runs below (a kernel's module is kept while an object has it).
        const DirectConvNdForward held(specOf(filled(inParts(base))), 0);
        const std::vector<float> want = runCase(inParts(base), seed);
        {
            // The rule's kernels for these filters are those parts at rank 2, and the middle axis' at rank 3.
            Case by_rule = base;
            by_rule.name += ", by the rule";
            Case rules_cut = inParts(base);
            rules_cut.cut_axis = base.kernel.size() == 3 ? 1U : 0U;
            rules_cut.name += ", cut on the rule's axis";
            EXPECT_EQ(differingBits(runCase(by_rule, seed), runCase(rules_cut, seed)), 0U) << by_rule.name;
            if (base.kernel.size() == 2) EXPECT_EQ(differingBits(runCase(by_rule, seed), want), 0U) << by_rule.name;
        }
        // Other counts of kernels, to one a row of taps; lanes shorter than the walk.
        for (uint32_t count : {base.kernel.size() == 2 ? 3U : 2U, base.kernel[0]}) {
            if (base.input_dtype == DataType::FP16) continue;
            Case c = inParts(base, count);
            EXPECT_EQ(differingBits(runCase(c, seed), want), 0U) << c.name;
        }
        for (uint32_t steps : {1U, 2U, 5U}) {
            Case c = inParts(base);
            c.steps_per_lane = steps;
            c.name += ", lanes of " + std::to_string(steps);
            EXPECT_EQ(differingBits(runCase(c, seed), want), 0U) << c.name;
        }
        ++seed;
    }
    // Batch items past the active ones are not read and not written.
    for (const Case& base : {typed(eleven, DataType::BF16, 2), typed(cube, DataType::FP32, 1)}) {
        Case c = base;
        c.batch = 5;
        c.active = 3;
        c.name += ", three of five batch items";
        EXPECT_EQ(differingBits(runCase(inParts(c), seed), runCase(inParts(c, c.kernel[0]), seed)), 0U) << c.name;
        ++seed;
    }
    // Strides, a dilation of the first axis, paddings that are not the same on both sides, channels that are not a
    // packet's multiple, other filters, x and y of different dtypes.
    std::vector<Case> cases;
    const auto add = [&](Case c, std::vector<uint32_t> stride, std::vector<uint32_t> dilation, uint32_t count = 0) {
        c.stride = std::move(stride);
        c.dilation = std::move(dilation);
        c.part_count = count;
        cases.push_back(std::move(c));
    };
    add(shaped("11 x 11 at stride 2", 8, {20, 22}, {11, 11}), {2, 2}, {1, 1});
    add(shaped("11 x 11 at stride 3 x 2", 8, {16, 15}, {11, 11}), {3, 2}, {1, 1});
    add(shaped("11 x 11 at dilation 2 x 1 and stride 2 x 1", 8, {30, 16}, {11, 11}), {2, 1}, {2, 1});
    add(shaped("3 x 3 at dilation 8", 8, {20, 21}, {3, 3}), {1, 1}, {8, 8}, 3);
    add(shaped("5 x 5 x 5 at stride 2 x 1 x 2", 4, {8, 9, 10}, {5, 5, 5}), {2, 1, 2}, {1, 1, 1});
    add(shaped("5 x 3 x 7", 8, {7, 7, 9}, {5, 3, 7}), {1, 1, 1}, {1, 1, 1});
    add(shaped("7 x 5 x 3", 8, {6, 8, 8}, {7, 5, 3}), {1, 1, 1}, {1, 1, 1});
    add(shaped("11 x 11 on 12 channels", 12, {13, 14}, {11, 11}), {1, 1}, {1, 1});
    add(shaped("9 x 9, which one kernel holds", 16, {12, 14}, {9, 9}), {1, 1}, {1, 1});
    add(shaped("3 x 3 x 3, which one kernel holds", 8, {6, 7, 8}, {3, 3, 3}), {1, 1, 1}, {1, 1, 1}, 3);
    {
        Case c = shaped("11 x 11 without padding", 8, {14, 15}, {11, 11});
        c.pre_padding = c.post_padding = {0, 0};
        cases.push_back(c);
        c = shaped("11 x 11 padded 0 x 3 before, 10 x 2 after", 8, {13, 14}, {11, 11});
        c.pre_padding = {0, 3};
        c.post_padding = {10, 2};
        cases.push_back(c);
        c = shaped("11 x 11, x bf16 and y fp32", 8, {13, 14}, {11, 11});
        c.output_dtype = DataType::FP32;
        cases.push_back(c);
        c = shaped("11 x 11, x fp32 and y bf16", 8, {13, 14}, {11, 11});
        c.input_dtype = DataType::FP32;
        cases.push_back(c);
    }
    // Another way to the same sums in the filter's order: one kernel where a thread holds the filter, else a kernel a
    // tap of the first axis (two kernels where that is the count the case has).
    const auto another = [&](const Case& c, uint32_t count) {
        if (DirectConvNd::forwardParts(specOf(filled(c))).size() == 1) return c;
        return inParts(c, count == c.kernel[0] ? 2U : c.kernel[0]);
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        Case c = cases[i];
        if (i % 2 == 1 && c.input_dtype == c.output_dtype) c.input_dtype = c.filter_dtype = c.output_dtype = DataType::FP32;
        const uint32_t count = c.part_count;
        c.part_count = 0;
        EXPECT_EQ(differingBits(runCase(inParts(c, count), seed), runCase(another(c, count), seed)), 0U) << c.name;
        ++seed;
    }
    // Set outputs a thread, and two channels a thread (a partial sum a channel).
    {
        Case c = inParts(typed(eleven, DataType::BF16, 2));
        c.window_outputs = 2;
        c.max_packet_elements = 1;
        c.name += ", 2 outputs a thread";
        EXPECT_EQ(differingBits(runCase(c, seed), runCase(inParts(typed(eleven, DataType::BF16, 2)), seed)), 0U) << c.name;
        ++seed;
        const Case five = typed(shaped("5 x 5", 8, {10, 11}, {5, 5}), DataType::BF16, 2);
        c = inParts(five, 5);
        c.window_outputs = 4;
        c.max_packet_elements = 2;
        c.name += ", 4 outputs and 2 channels a thread";
        EXPECT_EQ(specOf(filled(c)).form, std::optional<ForwardForm>(ForwardForm::Parts));
        EXPECT_EQ(differingBits(runCase(c, seed), runCase(five, seed)), 0U) << c.name;
        ++seed;
    }
    // The gradient of x's form (the filter flipped, no epilogue) in parts cut on the first axis: the definition, and
    // the same bits from a kernel a tap of that axis. And as DirectConvNdInputGradient takes it by the rule: the parts
    // of the rule's cut (those at rank 2, the middle axis' at rank 3), the sums of a 16-bit dX in its buffer.
    for (const Case& base : {typed(eleven, DataType::BF16, 0), typed(cube, DataType::FP32, 0), typed(cube, DataType::BF16, 0)}) {
        Case first_axis = base;
        first_axis.parts = true;
        first_axis.cut_axis = 0;
        Case a_tap_each = first_axis;
        a_tap_each.part_count = base.kernel[0];
        const std::vector<float> first = runInputGradient(first_axis, seed, ForwardForm::Parts);
        EXPECT_EQ(differingBits(runInputGradient(a_tap_each, seed, ForwardForm::Parts), first), 0U) << base.name;
        const std::vector<float> by_rule = runInputGradient(base, seed);
        EXPECT_EQ(differingBits(by_rule, runInputGradient(base, seed, ForwardForm::Parts)), 0U) << base.name << ", by the rule";
        if (base.kernel.size() == 2) EXPECT_EQ(differingBits(by_rule, first), 0U) << base.name << ", by the rule";
        ++seed;
    }
    // Larger filters, by the rule: 21 x 21 (441 taps, seven kernels) and 27 x 27 on a map smaller than it (729 taps,
    // fourteen kernels); and the gradient of x of the first.
    for (DataType dtype : {DataType::BF16, DataType::FP32}) {
        Case large = typed(shaped("21 x 21", 8, {24, 25}, {21, 21}), dtype, 2);
        large.name += ", by the rule";
        (void)runCase(large, seed++);
    }
    {
        Case large = typed(shaped("27 x 27", 4, {14, 15}, {27, 27}), DataType::FP32, 1);
        large.name += ", by the rule";
        (void)runCase(large, seed++);
        (void)runInputGradient(typed(shaped("21 x 21", 8, {24, 25}, {21, 21}), DataType::BF16, 0), seed++);
    }
    {
        // The seven kernels of 21 x 21 are three compiled ones: its first, the five between (one source, each launch
        // with its first tap) and its last.
        Case alike = typed(shaped("21 x 21 on 22 x 23", 8, {22, 23}, {21, 21}), DataType::FP32, 1);
        const uint64_t before = directConv1dModulesCompiled();
        const DirectConvNdForward conv(specOf(filled(alike)), 0);
        EXPECT_EQ(conv.earlierParts().size(), 6U);
        EXPECT_EQ(directConv1dModulesCompiled() - before, 3U);
    }
    // The sums' buffer: asked for with a 16-bit y, and of the active batch items' elements.
    {
        const Case c = filled(inParts(typed(eleven, DataType::BF16, 2)));
        const DirectConvNdForward conv(specOf(c), 0);
        ASSERT_EQ(conv.earlierParts().size(), 1U);
        EXPECT_EQ(conv.earlierParts()[0]->layout().taps, 66U);
        EXPECT_EQ(conv.layout().taps, 55U);
        EXPECT_EQ(conv.partialElements(2), 2U * 13U * 14U * 16U);
        EXPECT_EQ(conv.partialElements(0), 0U);
        Stream stream(0);
        Tensor x = toGpu(DataType::BF16, {2, 13, 14, 16}, std::vector<float>(2 * 13 * 14 * 16, 0.5F), stream);
        Tensor filter = toGpu(DataType::BF16, {16, 11, 11, 1}, std::vector<float>(16 * 121, 0.25F), stream);
        const std::vector<Tensor> operands = {toGpu(DataType::BF16, {16}, std::vector<float>(16, 0.0F), stream)};
        Tensor y = toGpu(DataType::BF16, {2, 13, 14, 16}, std::vector<float>(2 * 13 * 14 * 16, 0.0F), stream);
        EXPECT_THROW(conv.run(x, filter, operands, y, 2, stream), std::invalid_argument);
        Tensor small = toGpu(DataType::FP32, {2 * 13 * 14 * 16 - 1}, std::vector<float>(2 * 13 * 14 * 16 - 1, 0.0F), stream);
        EXPECT_THROW(conv.run(x, filter, operands, y, 2, stream, &small), std::invalid_argument);
        stream.synchronize();
    }
}

// The gradient kernel's shape and source (host only).
TEST(DirectConvNd, TheGradientKernelHoldsItsSumsInAThreadsRegisters) {
    const auto gradientOf = [](ForwardSpec forward, int epilogue, bool store_dz = true, bool filter_gradient = true) {
        DirectConvNd::GradientSpec spec;
        forward.form.reset();
        forward.epilogue = epilogue == 0 ? Epilogue::none() : epilogue == 1 ? Epilogue::bias(forward.input_dtype) : Epilogue::biasRelu(forward.input_dtype);
        spec.forward = forward;
        spec.store_dz = store_dz && epilogue == 2;
        spec.filter_gradient = filter_gradient;
        return spec;
    };
    // 3 x 3 with an activation at 28 wide: seven outputs; the window and the row on its way in, dZ, the filter, the
    // sums of Z and ten sums.
    {
        const DirectConvNd::GradientSpec spec = gradientOf(hostSpec(384, {28, 28}, {3, 3}), 2);
        const DirectConvNd::GradientSource source = DirectConvNd::emitGradient(spec);
        EXPECT_EQ(source.kernel_name, "thor_direct_convnd_window_gradient");
        // The walk is inside a loop over a thread's batch items, with one set of sums after the last.
        const std::string& text = source.source;
        EXPECT_EQ(count(text, "unsigned int rows_per_set)"), 1U);
        EXPECT_EQ(count(text, "  for (long long item = item_begin; item < item_end; ++item) {\n    const long long x_base = "), 1U);
        EXPECT_LT(text.find("for (long long item = item_begin"), text.find("for (;;)"));
        EXPECT_LT(text.rfind("++step;"), text.find("sums[(set * (TAPS + 1) + 0LL) * CHANNELS + c0] = g0;"));
        // A step holds the next step's x and dY as they were loaded and decodes them where the window takes them in,
        // after its sums and stores: no load of a step is decoded on the line it is loaded on (decoded there, the
        // compiled kernel had the loads after the sums, beside their decodes, and a thread waited for a row every
        // step). The forward kernel's step is written the same way.
        const auto stepOf = [](const std::string& kernel) {
            const std::string body = kernel.substr(kernel.find("for (;;)"));
            return body.substr(0, body.find("++step;"));
        };
        const std::string forward_text = DirectConvNd::emitForward(spec.forward).source;
        for (const std::string& step : {stepOf(text), stepOf(forward_text)}) {
            EXPECT_EQ(count(step, "= __bfloat162float(packet)"), 0U);
            EXPECT_EQ(count(step, "__nv_bfloat16 n0_0_"), 9U);  // a row of seven outputs' nine columns
            EXPECT_EQ(count(step, ") n0_0_"), 9U);
            const size_t last_sum = step.rfind(" = fmaf("), leaves = step.find("if (!more) break;");
            ASSERT_NE(last_sum, std::string::npos);
            ASSERT_NE(leaves, std::string::npos);
            EXPECT_LT(step.rfind("*reinterpret_cast<const __nv_bfloat16*>(x + "), step.find(" = fmaf("));
            EXPECT_LT(last_sum, leaves);
            EXPECT_EQ(count(step.substr(0, leaves), "__bfloat162float(n0_0_"), 0U);
            EXPECT_EQ(count(step.substr(leaves), "__bfloat162float(n0_0_"), 9U);
        }
        {
            const std::string step = stepOf(text);
            const size_t leaves = step.find("if (!more) break;");
            EXPECT_EQ(count(step, "= __bfloat162float(dy["), 0U);
            EXPECT_EQ(count(step, "__nv_bfloat16 dn_"), 7U);
            EXPECT_EQ(count(step.substr(leaves), "__bfloat162float(dn_"), 7U);
            EXPECT_LT(step.rfind("dz[y_base + step * Y_PLANE_ELEMENTS"), leaves);
        }
        EXPECT_EQ(count(forward_text, "rows_per_set"), 0U);
        EXPECT_EQ(count(forward_text, "item_begin"), 0U);
        // Without sums there is nothing to store a set of; the walk and its loop are the same.
        {
            const std::string no_sums = DirectConvNd::emitGradient(gradientOf(hostSpec(384, {28, 28}, {3, 3}), 2, true, false)).source;
            EXPECT_EQ(count(no_sums, "sums["), 0U);
            EXPECT_EQ(count(no_sums, "unsigned int rows_per_set)"), 1U);
            EXPECT_EQ(count(no_sums, "dz[y_base + step * Y_PLANE_ELEMENTS"), count(text, "dz[y_base + step * Y_PLANE_ELEMENTS"));
        }
        EXPECT_EQ(source.layout.packet_elements, 1U);
        EXPECT_EQ(source.layout.window_outputs, 7U);
        EXPECT_EQ(source.layout.window_values, 4U * 9U + 2U * 7U + 9U + 7U + 10U);
        EXPECT_EQ(DirectConvNd::gradientValues(spec, 7), source.layout.window_values);
        EXPECT_TRUE(source.sums_z);
        EXPECT_TRUE(source.stores_dz);
        EXPECT_TRUE(source.bias_gradient);
        EXPECT_EQ(source.sets_per_lane, 4U);
        EXPECT_EQ(source.finish_kernel_name, "thor_direct_convnd_gradient_finish");
        EXPECT_EQ(source.finish_threads, 10U * 12U * 32U * 8U);
        EXPECT_EQ(source.source.find("__shared__"), std::string::npos);
        EXPECT_EQ(source.source.find("__syncthreads"), std::string::npos);
        EXPECT_EQ(source.source.find("atomic"), std::string::npos);
        // Three places of the window's first row: every one with nine terms and the bias' of seven outputs, seven
        // loads of dY and seven stores of dZ; ten sums stored once.
        EXPECT_EQ(count(source.source, " = fmaf(d"), 3U * 7U * 9U);
        EXPECT_EQ(count(source.source, "g9 += d"), 3U * 7U);
        EXPECT_EQ(count(source.source, "const float d"), 3U * 7U);
        EXPECT_EQ(count(source.source, "dz[y_base"), 3U * 7U);
        // dY: a lane's first step, then a step ahead; no load of it after a store of the same step.
        EXPECT_EQ(count(source.source, "dy[y_base + step_begin"), 7U);
        EXPECT_EQ(count(source.source, "dy[y_base + (step + 1)"), 3U * 7U);
        EXPECT_EQ(count(source.source, "dy[y_base + step *"), 0U);
        EXPECT_EQ(count(source.source, "if (so_1) {"), 0U);
        EXPECT_EQ(count(source.source, "sums[(set * (TAPS + 1) + "), 10U);
        // dW alone: no dZ stored. dZ alone: no sums, no finish.
        const DirectConvNd::GradientSource sums_only = DirectConvNd::emitGradient(gradientOf(hostSpec(384, {28, 28}, {3, 3}), 2, false));
        EXPECT_FALSE(sums_only.stores_dz);
        EXPECT_EQ(count(sums_only.source, "dz[y_base"), 0U);
        const DirectConvNd::GradientSource dz_only = DirectConvNd::emitGradient(gradientOf(hostSpec(384, {28, 28}, {3, 3}), 2, true, false));
        EXPECT_EQ(count(dz_only.source, "fmaf(d"), 0U);
        EXPECT_EQ(count(dz_only.source, "sums["), 0U);
        EXPECT_TRUE(dz_only.finish_source.empty());
        EXPECT_EQ(dz_only.finish_threads, 0U);
    }
    // Without an activation dZ is dY: no filter read, no sums of Z, nothing stored but the sums; without a bias no
    // dBias.
    {
        const DirectConvNd::GradientSource bias = DirectConvNd::emitGradient(gradientOf(hostSpec(96, {28, 28}, {7, 7}), 1));
        EXPECT_FALSE(bias.sums_z);
        EXPECT_FALSE(bias.stores_dz);
        EXPECT_TRUE(bias.bias_gradient);
        EXPECT_EQ(bias.layout.window_outputs, 7U);
        EXPECT_EQ(bias.layout.window_values, 8U * 13U + 2U * 7U + 50U);
        EXPECT_EQ(count(bias.source, "filter["), 0U);
        EXPECT_EQ(count(bias.source, "dz[y_base"), 0U);
        EXPECT_EQ(count(bias.source, " = fmaf(d"), 7U * 7U * 49U);
        EXPECT_FALSE(DirectConvNd::emitGradient(gradientOf(hostSpec(96, {28, 28}, {7, 7}), 0)).bias_gradient);
    }
    // 7 x 7 with an activation: four outputs are the most within what the gradient kernel's rule prefers.
    {
        const DirectConvNd::GradientSource source = DirectConvNd::emitGradient(gradientOf(hostSpec(96, {28, 28}, {7, 7}), 2));
        EXPECT_EQ(source.layout.window_outputs, 4U);
        EXPECT_EQ(source.layout.window_values, 8U * 10U + 2U * 4U + 49U + 4U + 50U);
    }
    // 3 x 3 x 3 with an activation: seven outputs (184 values); eight, which 56 would take as well, are 199, past
    // what the rule prefers. 9 x 9: a thread holds it without an activation (three outputs, 198 values) and not with
    // one.
    EXPECT_EQ(DirectConvNd::emitGradient(gradientOf(hostSpec(64, {8, 28, 28}, {3, 3, 3}), 2)).layout.window_outputs, 7U);
    EXPECT_EQ(DirectConvNd::emitGradient(gradientOf(hostSpec(64, {16, 56, 56}, {3, 3, 3}), 2)).layout.window_outputs, 7U);
    EXPECT_EQ(DirectConvNd::emitGradient(gradientOf(hostSpec(64, {16, 56, 56}, {3, 3, 3}), 2)).layout.window_values, 184U);
    EXPECT_EQ(DirectConvNd::emitGradient(gradientOf(hostSpec(96, {28, 28}, {9, 9}), 1)).layout.window_outputs, 3U);
    EXPECT_EQ(DirectConvNd::emitGradient(gradientOf(hostSpec(96, {28, 28}, {9, 9}), 1)).layout.window_values, 198U);
    EXPECT_THROW((void)DirectConvNd::emitGradient(gradientOf(hostSpec(96, {28, 28}, {9, 9}), 2)), std::invalid_argument);
    // That gradient is two walks (gradientParts): dZ by the kernel without sums, then the sums by the kernel without a
    // derivative, the epilogue's operands and bias kept. One walk wherever one kernel holds it all.
    {
        const DirectConvNd::GradientSpec nine = gradientOf(hostSpec(96, {28, 28}, {9, 9}), 2);
        const std::vector<DirectConvNd::GradientSpec> parts = DirectConvNd::gradientParts(nine);
        ASSERT_EQ(parts.size(), 2U);
        EXPECT_TRUE(parts[0].store_dz);
        EXPECT_FALSE(parts[0].filter_gradient);
        EXPECT_FALSE(parts[0].forward.epilogue.derivative.empty());
        EXPECT_FALSE(parts[1].store_dz);
        EXPECT_TRUE(parts[1].filter_gradient);
        EXPECT_TRUE(parts[1].forward.epilogue.derivative.empty());
        EXPECT_EQ(parts[1].forward.epilogue.bias_operand, nine.forward.epilogue.bias_operand);
        EXPECT_EQ(parts[1].forward.epilogue.channel_operands.size(), nine.forward.epilogue.channel_operands.size());
        const DirectConvNd::GradientSource dz = DirectConvNd::emitGradient(parts[0]);
        const DirectConvNd::GradientSource sums = DirectConvNd::emitGradient(parts[1]);
        EXPECT_TRUE(dz.stores_dz);
        EXPECT_TRUE(dz.finish_source.empty());
        EXPECT_EQ(dz.layout.window_outputs, 2U);
        EXPECT_EQ(dz.layout.window_values, 10U * 10U + 2U * 2U + 81U + 2U);
        EXPECT_FALSE(sums.stores_dz);
        EXPECT_TRUE(sums.bias_gradient);
        EXPECT_EQ(sums.layout.window_outputs, 3U);
        EXPECT_EQ(sums.layout.window_values, 198U);
        EXPECT_EQ(count(sums.source, "const float w"), 0U);  // no filter: what it is given as dY is what it sums
        EXPECT_EQ(DirectConvNd::gradientParts(gradientOf(hostSpec(96, {28, 28}, {9, 9}), 1)).size(), 1U);
        EXPECT_EQ(DirectConvNd::gradientParts(gradientOf(hostSpec(96, {28, 28}, {7, 7}), 2)).size(), 1U);
        EXPECT_EQ(DirectConvNd::gradientParts(gradientOf(hostSpec(64, {8, 28, 28}, {3, 3, 3}), 2)).size(), 1U);
        // 3 x 5 x 5 with an activation: 75 taps, two walks too.
        EXPECT_EQ(DirectConvNd::gradientParts(gradientOf(hostSpec(64, {8, 28, 28}, {3, 5, 5}), 2)).size(), 2U);
        // Not without a place for dZ.
        EXPECT_THROW((void)DirectConvNd::gradientParts(gradientOf(hostSpec(96, {28, 28}, {9, 9}), 2, false)), std::invalid_argument);
        EXPECT_THROW((void)DirectConvNd::gradientParts(gradientOf(hostSpec(96, {28, 28}, {11, 11}), 2, false)), std::invalid_argument);
    }
    // The filters no window thread holds, 11 x 11 and 5 x 5 x 5: Z in parts for dZ (forward kernels of the filter's
    // earlier taps, then dZ's kernel over its last), and the sums by kernels of some of the first axis' taps each, the
    // fewest whose threads take four outputs.
    {
        const DirectConvNd::GradientSpec eleven = gradientOf(hostSpec(96, {28, 28}, {11, 11}), 2);
        EXPECT_THROW((void)DirectConvNd::emitGradient(eleven), std::invalid_argument);  // no one kernel
        const std::vector<DirectConvNd::GradientSpec> parts = DirectConvNd::gradientParts(eleven);
        ASSERT_EQ(parts.size(), 3U);
        {
            // Z's first six rows of taps: the forward's own first part, which stores its sums.
            const std::vector<ForwardSpec> z = DirectConvNd::gradientZParts(eleven);
            ASSERT_EQ(z.size(), 1U);
            EXPECT_EQ(z[0].first_part_tap, 0U);
            EXPECT_EQ(z[0].part_taps, 6U);
            const DirectConvNd::ForwardSource z_source = DirectConvNd::emitForward(z[0]);
            EXPECT_EQ(z_source.kernel_name, "thor_direct_convnd_window_part");
            EXPECT_FALSE(z_source.reads_partial);
            EXPECT_TRUE(z_source.writes_partial);
            EXPECT_EQ(z_source.layout.window_outputs, 7U);
            ForwardSpec forward_in_parts = eleven.forward;
            forward_in_parts.form = ForwardForm::Parts;
            EXPECT_EQ(z_source.source, DirectConvNd::emitForward(DirectConvNd::forwardParts(forward_in_parts)[0]).source);
            // dZ's kernel: the gradient kernel over the last five rows of taps. Its sums of Z begin from the partial
            // sums, loaded a step ahead with dY and the window's rows; then dZ = dY * derivative(Z), stored. No sums
            // of gradients: the partial sums are where another gradient kernel has those.
            EXPECT_EQ(parts[0].forward.first_part_tap, 6U);
            EXPECT_EQ(parts[0].forward.part_taps, 5U);
            EXPECT_TRUE(parts[0].store_dz);
            EXPECT_FALSE(parts[0].filter_gradient);
            EXPECT_FALSE(parts[0].forward.epilogue.derivative.empty());
            EXPECT_EQ(DirectConvNd::gradientParts(parts[0]).size(), 1U);  // a part is itself
            EXPECT_TRUE(DirectConvNd::gradientZParts(parts[0]).empty());
            const DirectConvNd::GradientSource dz = DirectConvNd::emitGradient(parts[0]);
            EXPECT_EQ(dz.kernel_name, "thor_direct_convnd_window_dz_part");
            EXPECT_TRUE(dz.sums_z);
            EXPECT_TRUE(dz.stores_dz);
            EXPECT_TRUE(dz.reads_partial);
            EXPECT_FALSE(dz.bias_gradient);
            EXPECT_TRUE(dz.finish_source.empty());
            EXPECT_EQ(dz.filter_taps, 121U);
            EXPECT_EQ(dz.first_tap, 66U);
            EXPECT_EQ(dz.layout.taps, 55U);
            EXPECT_EQ(dz.layout.warm_rows, 5U);
            EXPECT_EQ(dz.layout.window_outputs, 7U);
            // The window's five rows and the row on its way in, by 17 columns; dY and dZ; its taps; Z's sums; and the
            // next step's partial sums.
            EXPECT_EQ(dz.layout.window_values, 6U * 17U + 2U * 7U + 55U + 7U + 7U);
            EXPECT_EQ(DirectConvNd::gradientValues(parts[0], 7), dz.layout.window_values);
            EXPECT_EQ(count(dz.source, "* dz, const float* partial, unsigned int active_rows, unsigned int steps_per_lane, unsigned int rows_per_set) {"), 1U);
            EXPECT_EQ(count(dz.source, "float* sums"), 0U);
            EXPECT_EQ(count(dz.source, "sums["), 0U);
            EXPECT_EQ(count(dz.source, "constexpr long long FILTER_TAPS = 121LL;"), 1U);
            EXPECT_EQ(count(dz.source, "constexpr long long TAPS = 55LL;"), 1U);
            EXPECT_EQ(count(dz.source, "const float w0_0 = __bfloat162float(filter[(c0 + 0LL) * FILTER_TAPS + 66LL]);"), 1U);
            EXPECT_EQ(count(dz.source, "const float w54_0 = __bfloat162float(filter[(c0 + 0LL) * FILTER_TAPS + 120LL]);"), 1U);
            EXPECT_EQ(count(dz.source, "p0_0 = partial[y_base + step_begin * Y_PLANE_ELEMENTS + 0LL * CHANNELS];"), 1U);
            EXPECT_EQ(count(dz.source, "if (more) pn0_0 = partial[y_base + (step + 1) * Y_PLANE_ELEMENTS + 0LL * CHANNELS];"), 5U);
            EXPECT_EQ(count(dz.source, "if (more && so_6) pn6_0 = partial[y_base + (step + 1) * Y_PLANE_ELEMENTS + 6LL * CHANNELS];"), 5U);
            EXPECT_EQ(count(dz.source, "float a0_0 = fmaf(w0_0, "), 5U);  // every sum begun from the partial sum
            EXPECT_EQ(count(dz.source, " = fmaf(w"), 5U * 7U * 55U);
            EXPECT_EQ(count(dz.source, "p0_0 = pn0_0;"), 5U);
            EXPECT_EQ(count(dz.source, "] = a"), 0U);  // it stores no partial sum
            EXPECT_EQ(count(dz.source, "dz[y_base + step * Y_PLANE_ELEMENTS + "), 5U * 7U);
            EXPECT_EQ(count(dz.source, "STRIDE_0 - PRE_0 + 0LL + 6LL;"), 1U);  // six rows of taps on
            const size_t loop = dz.source.find("for (;;)");
            EXPECT_LT(dz.source.find("pn6_0 = partial", loop), dz.source.find("float a0_0 = fmaf", loop));
            EXPECT_LT(dz.source.find("float a0_0 = fmaf", loop), dz.source.find("dz[y_base + step", loop));
            EXPECT_EQ(dz.source.find("atomic"), std::string::npos);
            // FP32: the partial sums may be in dZ itself; the kernel is the same text but for its types.
            const DirectConvNd::GradientSource dz_fp32 =
                DirectConvNd::emitGradient(DirectConvNd::gradientParts(gradientOf(hostSpec(96, {28, 28}, {11, 11}, DataType::FP32), 2))[0]);
            EXPECT_EQ(count(dz_fp32.source, "const float* dy, float* dz, const float* partial, "), 1U);
        }
        // The sums: the first six rows of taps, then the last five with the bias'. Each kernel's window is its rows.
        for (size_t i = 1; i < 3; ++i) {
            EXPECT_FALSE(parts[i].store_dz);
            EXPECT_TRUE(parts[i].filter_gradient);
            EXPECT_TRUE(parts[i].forward.epilogue.derivative.empty());
            EXPECT_EQ(parts[i].sum_parts, 0U);
            EXPECT_EQ(DirectConvNd::gradientParts(parts[i]).size(), 1U);  // a part is itself
        }
        EXPECT_EQ(parts[1].forward.first_part_tap, 0U);
        EXPECT_EQ(parts[1].forward.part_taps, 6U);
        EXPECT_EQ(parts[2].forward.first_part_tap, 6U);
        EXPECT_EQ(parts[2].forward.part_taps, 5U);
        const DirectConvNd::GradientSource first = DirectConvNd::emitGradient(parts[1]);
        const DirectConvNd::GradientSource last = DirectConvNd::emitGradient(parts[2]);
        EXPECT_EQ(first.layout.taps, 66U);
        EXPECT_EQ(first.layout.warm_rows, 6U);
        EXPECT_EQ(first.first_tap, 0U);
        EXPECT_EQ(first.filter_taps, 121U);
        EXPECT_EQ(first.layout.window_outputs, 4U);
        EXPECT_EQ(first.layout.window_values, 7U * 14U + 2U * 4U + 67U);
        EXPECT_EQ(DirectConvNd::gradientValues(parts[1], 4), first.layout.window_values);
        EXPECT_FALSE(first.bias_gradient);
        EXPECT_FALSE(first.sums_z);
        EXPECT_EQ(count(first.source, "const float w"), 0U);
        EXPECT_EQ(count(first.source, "constexpr long long TAPS = 66LL;"), 1U);
        EXPECT_EQ(count(first.source, "constexpr long long WINDOW_ROWS = 6LL;"), 1U);
        EXPECT_EQ(count(first.source, "sums[(set * (TAPS + 1) + "), 67U);
        EXPECT_EQ(count(first.source, " = fmaf(d"), 6U * 4U * 66U);  // six places of the window's first row
        EXPECT_EQ(count(first.source, "STRIDE_0 - PRE_0 + 0LL;"), 1U);  // its first row is the filter's first
        EXPECT_NE(first.finish_source.find("FILTER_TAPS = 121ULL, FIRST_TAP = 0ULL"), std::string::npos);
        EXPECT_NE(first.finish_source.find("dw[c * FILTER_TAPS + FIRST_TAP + k]"), std::string::npos);
        EXPECT_EQ(first.finish_source.find("dbias[c]"), std::string::npos);
        EXPECT_EQ(first.finish_threads, 66U * 3U * 32U * 8U);
        EXPECT_EQ(last.layout.taps, 55U);
        EXPECT_EQ(last.layout.warm_rows, 5U);
        EXPECT_EQ(last.first_tap, 66U);
        EXPECT_EQ(last.layout.window_outputs, 7U);
        EXPECT_EQ(last.layout.window_values, 6U * 17U + 2U * 7U + 56U);
        EXPECT_TRUE(last.bias_gradient);
        EXPECT_EQ(count(last.source, "STRIDE_0 - PRE_0 + 0LL + 6LL;"), 1U);  // six rows of taps on
        EXPECT_EQ(count(last.source, "(step + 1) * STRIDE_0 - PRE_0 + 4LL + 6LL;"), 5U);
        EXPECT_NE(last.finish_source.find("FILTER_TAPS = 121ULL, FIRST_TAP = 66ULL"), std::string::npos);
        EXPECT_NE(last.finish_source.find("dbias[c]"), std::string::npos);
        // A whole filter's kernel and finish are as they were: no first row, dW by its own taps.
        const DirectConvNd::GradientSource whole = DirectConvNd::emitGradient(gradientOf(hostSpec(96, {28, 28}, {7, 7}), 1));
        EXPECT_EQ(count(whole.source, "STRIDE_0 - PRE_0 + 0LL;"), 1U);
        EXPECT_EQ(whole.finish_source.find("FILTER_TAPS"), std::string::npos);
        EXPECT_NE(whole.finish_source.find("dw[c * TAPS + k]"), std::string::npos);
        EXPECT_EQ(whole.filter_taps, 49U);
        EXPECT_EQ(whole.first_tap, 0U);

        // The kernels of the sums of as many taps are one source, and their finishes one: 31 x 31's sixteen (fifteen
        // of two rows of taps, and the last, of one, which has the bias') are two and two. And Z's forward kernels
        // are the forward's own first fifteen.
        {
            const DirectConvNd::GradientSpec many = gradientOf(hostSpec(32, {56, 56}, {31, 31}), 2);
            const std::vector<DirectConvNd::GradientSpec> many_parts = DirectConvNd::gradientParts(many);
            ASSERT_EQ(many_parts.size(), 17U);  // dZ's kernel, then the sums'
            std::vector<std::string> kernels, finishes;
            for (size_t i = 1; i < many_parts.size(); ++i) {
                const DirectConvNd::GradientSource source = DirectConvNd::emitGradient(many_parts[i]);
                const bool alike = i + 1 < many_parts.size();  // the last, of one row of taps, has the bias' sum
                EXPECT_EQ(source.tap_at_launch, alike) << i;
                EXPECT_EQ(count(source.source, "unsigned int rows_per_set, unsigned int first_part_tap) {"), alike ? 1U : 0U) << i;
                EXPECT_EQ(source.finish_source.find("unsigned int sets, unsigned int first_tap) {") != std::string::npos, alike) << i;
                EXPECT_EQ(source.finish_source.find("dw[c * FILTER_TAPS + first_tap + k]") != std::string::npos, alike) << i;
                EXPECT_EQ(source.first_part_tap, 2U * (i - 1));
                EXPECT_EQ(source.first_tap, 62U * (i - 1));
                EXPECT_EQ(source.bias_gradient, i + 1 == many_parts.size());
                if (std::find(kernels.begin(), kernels.end(), source.source) == kernels.end()) kernels.push_back(source.source);
                if (std::find(finishes.begin(), finishes.end(), source.finish_source) == finishes.end()) finishes.push_back(source.finish_source);
            }
            EXPECT_EQ(kernels.size(), 2U);
            EXPECT_EQ(finishes.size(), 2U);
            const std::vector<ForwardSpec> z_parts = DirectConvNd::gradientZParts(many);
            const std::vector<ForwardSpec> forward_parts = DirectConvNd::forwardParts(many.forward);
            ASSERT_EQ(z_parts.size(), 15U);
            ASSERT_EQ(forward_parts.size(), 16U);
            for (size_t i = 0; i < z_parts.size(); ++i) {
                EXPECT_EQ(DirectConvNd::emitForward(z_parts[i]).source, DirectConvNd::emitForward(forward_parts[i]).source) << i;
            }
            EXPECT_FALSE(DirectConvNd::emitGradient(many_parts[0]).tap_at_launch);  // dZ's kernel is like no other
        }

        // Without an activation dZ is dY: the two kernels of the sums, and no Z. dZ alone: Z's forward kernel and
        // dZ's.
        const std::vector<DirectConvNd::GradientSpec> no_activation = DirectConvNd::gradientParts(gradientOf(hostSpec(96, {28, 28}, {11, 11}), 1));
        ASSERT_EQ(no_activation.size(), 2U);
        EXPECT_EQ(no_activation[0].forward.part_taps, 6U);
        EXPECT_EQ(no_activation[1].forward.part_taps, 5U);
        EXPECT_TRUE(DirectConvNd::gradientZParts(gradientOf(hostSpec(96, {28, 28}, {11, 11}), 1)).empty());
        const std::vector<DirectConvNd::GradientSpec> dz_alone = DirectConvNd::gradientParts(gradientOf(hostSpec(96, {28, 28}, {11, 11}), 2, true, false));
        ASSERT_EQ(dz_alone.size(), 1U);
        EXPECT_EQ(dz_alone[0].forward.first_part_tap, 6U);
        EXPECT_EQ(dz_alone[0].forward.part_taps, 5U);
        EXPECT_EQ(DirectConvNd::gradientZParts(gradientOf(hostSpec(96, {28, 28}, {11, 11}), 2, true, false)).size(), 1U);

        // 5 x 5 x 5, cut on its middle axis as its forward is: three kernels of the sums, of two, two and one of that
        // axis' taps, and Z in three, the forward's own runs: two forward kernels of two of its taps each, and dZ's
        // over the last. Seven outputs a thread, every row of the walk.
        const std::vector<DirectConvNd::GradientSpec> cube = DirectConvNd::gradientParts(gradientOf(hostSpec(64, {8, 28, 28}, {5, 5, 5}), 2));
        ASSERT_EQ(cube.size(), 4U);
        EXPECT_EQ(cube[0].forward.part_axis, 1U);
        EXPECT_EQ(cube[0].forward.first_part_tap, 4U);
        EXPECT_EQ(cube[0].forward.part_taps, 1U);
        {
            const std::vector<ForwardSpec> z = DirectConvNd::gradientZParts(gradientOf(hostSpec(64, {8, 28, 28}, {5, 5, 5}), 2));
            ASSERT_EQ(z.size(), 2U);
            EXPECT_EQ(z[0].part_axis, 1U);
            EXPECT_EQ(z[0].part_taps, 2U);
            EXPECT_EQ(z[1].first_part_tap, 2U);
            EXPECT_EQ(z[1].part_taps, 2U);
            EXPECT_TRUE(DirectConvNd::emitForward(z[1]).reads_partial);
            EXPECT_TRUE(DirectConvNd::emitForward(z[1]).writes_partial);
            const DirectConvNd::GradientSource last_run = DirectConvNd::emitGradient(cube[0]);
            EXPECT_EQ(last_run.first_tap, 20U);
            EXPECT_EQ(last_run.tap_run, 5U);
            EXPECT_EQ(last_run.tap_period, 25U);
            EXPECT_EQ(last_run.layout.taps, 25U);
            EXPECT_EQ(last_run.layout.warm_rows, 5U);
            EXPECT_EQ(last_run.layout.window_outputs, 7U);
            EXPECT_EQ(last_run.layout.window_values, 119U);
        }
        // Z in parts where a spec asks for it, of a filter one kernel holds too (9 x 9: two kernels, or as many as it
        // says); and not without a derivative, which has no Z.
        {
            DirectConvNd::GradientSpec nine = gradientOf(hostSpec(96, {28, 28}, {9, 9}), 2);
            EXPECT_TRUE(DirectConvNd::gradientZParts(nine).empty());
            nine.forward.form = ForwardForm::Parts;
            EXPECT_EQ(DirectConvNd::gradientZParts(nine).size(), 1U);
            std::vector<DirectConvNd::GradientSpec> nine_parts = DirectConvNd::gradientParts(nine);
            ASSERT_EQ(nine_parts.size(), 2U);
            EXPECT_EQ(nine_parts[0].forward.first_part_tap, 5U);
            EXPECT_EQ(nine_parts[0].forward.part_taps, 4U);
            EXPECT_EQ(nine_parts[1].forward.part_taps, 0U);  // the sums in one kernel, as they are without the setting
            EXPECT_EQ(nine_parts[1].forward.form, std::optional<ForwardForm>(ForwardForm::Window));
            nine.forward.part_count = 3;
            EXPECT_EQ(DirectConvNd::gradientZParts(nine).size(), 2U);
            EXPECT_EQ(DirectConvNd::gradientParts(nine)[0].forward.part_taps, 3U);
            nine = gradientOf(hostSpec(96, {28, 28}, {9, 9}), 1);
            nine.forward.form = ForwardForm::Parts;
            EXPECT_THROW(DirectConvNd::validate(nine), std::invalid_argument);
        }
        // Few taps a kernel (3 x 3 at dilation 12 is three kernels of three): Z in parts all the same, as the forward
        // is.
        {
            Case dilated = shaped("3 x 3 at dilation 12", 96, {28, 28}, {3, 3});
            dilated.dilation = {12, 12};
            const DirectConvNd::GradientSpec few = gradientOf(specOf(filled(dilated)), 2);
            EXPECT_EQ(DirectConvNd::gradientZParts(few).size(), 2U);
            const std::vector<DirectConvNd::GradientSpec> few_parts = DirectConvNd::gradientParts(few);
            ASSERT_EQ(few_parts.size(), 4U);  // dZ's kernel of the last row of taps, and the sums a row of taps each
            EXPECT_EQ(few_parts[0].forward.first_part_tap, 2U);
            EXPECT_EQ(few_parts[0].forward.part_taps, 1U);
            EXPECT_EQ(DirectConvNd::emitGradient(few_parts[0]).kernel_name, "thor_direct_convnd_window_dz_part");

            // A filter with a row of taps no thread holds (2 x 70) is cut on its last axis: Z in a forward kernel of
            // 35 of that axis' taps and dZ's over the other 35, and the sums in two kernels of 35 each.
            const ForwardSpec long_row = hostSpec(8, {6, 90}, {2, 70});
            const std::vector<DirectConvNd::GradientSpec> long_parts = DirectConvNd::gradientParts(gradientOf(long_row, 2));
            ASSERT_EQ(long_parts.size(), 3U);
            for (const DirectConvNd::GradientSpec& part : long_parts) {
                EXPECT_EQ(part.forward.part_axis, 1U);
                EXPECT_EQ(part.forward.part_taps, 35U);
                EXPECT_LE(DirectConvNd::emitGradient(part).layout.window_values, DirectConvNd::kWindowValueLimit);
            }
            EXPECT_EQ(DirectConvNd::emitGradient(long_parts[0]).kernel_name, "thor_direct_convnd_window_dz_part");
            EXPECT_EQ(long_parts[0].forward.first_part_tap, 35U);
            const std::vector<ForwardSpec> long_z = DirectConvNd::gradientZParts(gradientOf(long_row, 2, true, false));
            ASSERT_EQ(long_z.size(), 1U);
            EXPECT_EQ(long_z[0].part_axis, 1U);
            EXPECT_EQ(long_z[0].part_taps, 35U);
        }
        EXPECT_EQ(cube[1].forward.part_taps, 2U);
        EXPECT_EQ(cube[2].forward.first_part_tap, 2U);
        EXPECT_EQ(cube[2].forward.part_taps, 2U);
        EXPECT_EQ(cube[3].forward.first_part_tap, 4U);
        EXPECT_EQ(cube[3].forward.part_taps, 1U);
        const DirectConvNd::GradientSource two_taps = DirectConvNd::emitGradient(cube[1]);
        EXPECT_EQ(two_taps.layout.window_outputs, 7U);
        EXPECT_EQ(two_taps.layout.window_values, 197U);
        EXPECT_EQ(DirectConvNd::emitGradient(cube[2]).first_tap, 10U);
        const DirectConvNd::GradientSource one_tap = DirectConvNd::emitGradient(cube[3]);
        EXPECT_EQ(one_tap.layout.taps, 25U);
        EXPECT_EQ(one_tap.first_tap, 20U);
        EXPECT_EQ(one_tap.tap_run, 5U);
        EXPECT_EQ(one_tap.tap_period, 25U);
        EXPECT_EQ(one_tap.layout.window_outputs, 7U);
        EXPECT_TRUE(one_tap.bias_gradient);

        // sum_parts sets the kernels of the sums, also where one would hold them; the runs as even as they come.
        DirectConvNd::GradientSpec set = gradientOf(hostSpec(96, {28, 28}, {9, 9}), 1);
        set.sum_parts = 2;
        std::vector<DirectConvNd::GradientSpec> two = DirectConvNd::gradientParts(set);
        ASSERT_EQ(two.size(), 2U);
        EXPECT_EQ(two[0].forward.part_taps, 5U);
        EXPECT_EQ(two[1].forward.first_part_tap, 5U);
        EXPECT_EQ(two[1].forward.part_taps, 4U);
        set = gradientOf(hostSpec(96, {28, 28}, {11, 11}), 2);
        set.sum_parts = 4;
        two = DirectConvNd::gradientParts(set);
        ASSERT_EQ(two.size(), 5U);
        EXPECT_EQ(two[1].forward.part_taps, 3U);
        EXPECT_EQ(two[4].forward.first_part_tap, 9U);
        EXPECT_EQ(two[4].forward.part_taps, 2U);
        set.sum_parts = 1;
        EXPECT_THROW(DirectConvNd::validate(set), std::invalid_argument);
        set.sum_parts = 12;
        EXPECT_THROW(DirectConvNd::validate(set), std::invalid_argument);
        // What a kernel of some taps is not: with a derivative, without sums, or of taps the filter has not.
        DirectConvNd::GradientSpec taps = gradientOf(hostSpec(96, {28, 28}, {11, 11}), 1);
        taps.forward.first_part_tap = 6;
        taps.forward.part_taps = 5;
        EXPECT_NO_THROW(DirectConvNd::validate(taps));
        taps.forward.part_taps = 6;
        EXPECT_THROW(DirectConvNd::validate(taps), std::invalid_argument);
        taps.forward.part_taps = 0;
        EXPECT_THROW(DirectConvNd::validate(taps), std::invalid_argument);  // a first tap of no taps
        taps = gradientOf(hostSpec(96, {28, 28}, {11, 11}), 2);
        taps.forward.part_taps = 5;
        EXPECT_THROW(DirectConvNd::validate(taps), std::invalid_argument);
        // With a derivative such a kernel is dZ's of Z's last part: the filter's last taps, dZ stored, no sums.
        DirectConvNd::GradientSpec z_last = gradientOf(hostSpec(96, {28, 28}, {11, 11}), 2, true, false);
        z_last.forward.first_part_tap = 6;
        z_last.forward.part_taps = 5;
        EXPECT_NO_THROW(DirectConvNd::validate(z_last));
        z_last.filter_gradient = true;
        EXPECT_THROW(DirectConvNd::validate(z_last), std::invalid_argument);
        z_last.filter_gradient = false;
        z_last.forward.first_part_tap = 5;  // not the last
        EXPECT_THROW(DirectConvNd::validate(z_last), std::invalid_argument);
        z_last.forward.first_part_tap = 0;  // the first: no partial sum to go on from
        EXPECT_THROW(DirectConvNd::validate(z_last), std::invalid_argument);
        // One kernel of a filter no thread holds, where a spec asks for one: gradientParts' rule all the same.
        DirectConvNd::GradientSpec one_kernel = gradientOf(hostSpec(96, {28, 28}, {11, 11}), 2);
        one_kernel.forward.form = ForwardForm::Window;
        EXPECT_NO_THROW(DirectConvNd::validate(one_kernel));
        EXPECT_THROW((void)DirectConvNd::emitGradient(one_kernel), std::invalid_argument);
        EXPECT_EQ(DirectConvNd::gradientParts(one_kernel).size(), 3U);
        // A filter no cut holds has no gradient kernels.
        EXPECT_THROW((void)DirectConvNd::gradientParts(gradientOf(hostSpec(8, {12, 12, 12}, {10, 10, 10}), 2)), std::invalid_argument);
        EXPECT_THROW((void)DirectConvNd::gradientParts(gradientOf(hostSpec(8, {12, 12, 12}, {10, 10, 10}), 1)), std::invalid_argument);
    }
    // What it does not have.
    {
        DirectConvNd::GradientSpec spec = gradientOf(hostSpec(96, {28, 28}, {3, 3}), 2);
        spec.store_dz = false;
        spec.filter_gradient = false;
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);  // nothing to do
        spec = gradientOf(hostSpec(96, {28, 28}, {3, 3}), 1);
        spec.filter_gradient = false;
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);  // nothing to do
        spec = gradientOf(hostSpec(96, {28, 28}, {3, 3}), 1);
        spec.store_dz = true;
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);  // dZ is dY
        spec = gradientOf(hostSpec(96, {28, 28}, {3, 3}), 2);
        spec.forward.epilogue.bias_operand = 1;
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
        spec = gradientOf(hostSpec(96, {28, 28}, {3, 3}), 2);
        spec.forward.form = ForwardForm::Window;
        spec.forward.window_outputs = 3;
        EXPECT_EQ(DirectConvNd::emitGradient(spec).layout.window_outputs, 3U);
    }
}

struct GradientResult {
    std::vector<float> dz, dw, dbias;
};

// dZ, dW and dBias of a case on the GPU (DirectConvNdGradient), compared with the definition: Z summed as the forward
// sums it, dZ = dY * derivative exactly, dW and dBias in double. from_result: the derivative taken at a result the
// kernel is given (GradientSpec::derivative_from_result), which here is any values, a third of them zero.
GradientResult runGradient(const Case& unfilled, uint32_t seed, bool store_dz = true, bool filter_gradient = true,
                           DataType gradient_dtype = DataType::FP32, bool from_result = false) {
    const Case c = filled(unfilled);
    SCOPED_TRACE(c.name + ", gradient kernel" + (store_dz ? "" : ", dZ not stored") + (filter_gradient ? "" : ", no filter gradient") +
                 (from_result ? ", the derivative at the result" : ""));
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    const size_t rank = c.input_size.size();
    const uint64_t C = c.channels;
    // A group's input and output channels, and x's channels (C where both are 1): filter and dW are [C, taps..., cg].
    const uint64_t cg = c.channels_per_group, m = c.outputs_per_group, C_in = C / m * cg;
    const bool grouped = cg != 1 || m != 1;
    const std::vector<uint64_t> out_size = outputSize(c);
    const uint64_t in_positions = product(c.input_size), out_positions = product(out_size);
    uint64_t taps = 1;
    for (uint32_t k : c.kernel) taps *= k;

    std::vector<float> x(c.batch * in_positions * C_in), dy(c.batch * out_positions * C);
    for (uint64_t i = 0; i < x.size(); ++i)
        x[i] = i < c.active * in_positions * C_in ? stored(c.input_dtype, uniform(rng)) : std::numeric_limits<float>::quiet_NaN();
    for (uint64_t i = 0; i < dy.size(); ++i)
        dy[i] = i < c.active * out_positions * C ? stored(c.output_dtype, uniform(rng)) : std::numeric_limits<float>::quiet_NaN();
    std::vector<float> filter(C * taps * cg);
    for (float& value : filter) value = stored(c.filter_dtype, uniform(rng));
    std::vector<float> bias(C);
    for (float& value : bias) value = stored(c.input_dtype, uniform(rng));
    const bool at_result = from_result && c.epilogue == 2;
    std::vector<float> forward_result(at_result ? dy.size() : 0);
    for (uint64_t i = 0; i < forward_result.size(); ++i) {
        const float value = uniform(rng) > 0.3F ? 0.0F : stored(c.output_dtype, uniform(rng));
        forward_result[i] = i < c.active * out_positions * C ? value : std::numeric_limits<float>::quiet_NaN();
    }

    DirectConvNd::GradientSpec spec;
    spec.forward = specOf(c);
    spec.derivative_from_result = at_result;
    // Z in parts where a case asks for it, and one kernel's form with a thread's outputs; else the rule's.
    spec.forward.form = c.parts                 ? std::optional<ForwardForm>(ForwardForm::Parts)
                        : c.window_outputs != 0 ? std::optional<ForwardForm>(ForwardForm::Window)
                                                : std::nullopt;
    spec.store_dz = store_dz && c.epilogue == 2;
    spec.filter_gradient = filter_gradient;
    spec.filter_gradient_dtype = spec.bias_gradient_dtype = gradient_dtype;
    spec.sum_parts = c.sum_parts;
    DirectConvNdGradient conv(spec, 0);
    conv.setStepsPerLane(c.steps_per_lane);
    conv.setRowsPerSet(c.rows_per_set);
    EXPECT_EQ(conv.storesDz(), spec.store_dz);
    EXPECT_EQ(conv.readsResult(), at_result);
    if (at_result) {
        // No Z: no forward kernels and no kernel for dZ alone.
        EXPECT_TRUE(conv.zKernels().empty());
        EXPECT_EQ(conv.dzKernel(), nullptr);
    }
    EXPECT_EQ(conv.biasGradient(), filter_gradient && c.epilogue != 0);
    EXPECT_LE(conv.layout().window_values, DirectConvNd::kWindowValueLimit);
    const uint64_t scratch_elements = conv.scratchElements(c.active);
    // Z in parts (a filter no thread holds, with an activation; or a case that asks): forward kernels of the filter's
    // earlier taps and dZ's kernel over its last, and a 16-bit dZ's partial sums in the scratch.
    const bool z_in_parts = !conv.zKernels().empty();
    const DirectConvNdGradient& dz_kernel = conv.dzKernel() != nullptr ? *conv.dzKernel() : conv;
    const uint64_t z_partial = z_in_parts && c.output_dtype != DataType::FP32 ? c.active * out_positions * C : 0U;
    EXPECT_EQ(scratch_elements == 0, !filter_gradient && z_partial == 0);
    EXPECT_GE(scratch_elements, z_partial);
    if (z_in_parts) {
        EXPECT_EQ(c.epilogue, 2);
        uint64_t z_taps = dz_kernel.layout().taps;
        for (const std::unique_ptr<DirectConvNdForward>& z : conv.zKernels()) {
            z_taps += z->layout().taps;
            EXPECT_GE(z->blocksPerSm(), 1U);
            EXPECT_LE(z->layout().window_values, DirectConvNd::kWindowValueLimit);
            EXPECT_EQ(z->partialElements(c.active), z_partial);
        }
        EXPECT_EQ(z_taps, taps);
        if (c.part_count != 0) EXPECT_EQ(conv.zKernels().size() + 1, c.part_count);
    }
    if (c.parts) EXPECT_TRUE(z_in_parts);
    // The sums in several kernels: this one's taps are the filter's last, and the scratch is the most any needs.
    const uint64_t kernel_taps = conv.layout().taps;
    uint64_t taps_of_kernels = filter_gradient ? kernel_taps : taps;
    for (const std::unique_ptr<DirectConvNdGradient>& earlier : conv.sumsKernels()) {
        taps_of_kernels += earlier->layout().taps;
        EXPECT_FALSE(earlier->biasGradient());
        // (With the derivative at the result the first kernel of the sums stores dZ for those after it.)
        EXPECT_EQ(earlier->storesDz(), at_result && spec.store_dz && earlier == conv.sumsKernels().front());
        EXPECT_LE(earlier->scratchElements(c.active), scratch_elements);
        EXPECT_LE(earlier->layout().window_values, DirectConvNd::kWindowValueLimit);
    }
    EXPECT_EQ(taps_of_kernels, taps);
    if (c.sum_parts != 0 && filter_gradient) EXPECT_EQ(conv.sumsKernels().size() + 1, c.sum_parts);
    // The launch: a block for every lane of every group of rows_per_set batch items, a set for each of its threads'
    // channels' positions.
    const DirectConvNdGradient::Launch launch = conv.launchFor(c.active);
    EXPECT_GE(launch.rows_per_set, 1U);
    if (c.rows_per_set != 0) EXPECT_EQ(launch.rows_per_set, filter_gradient ? std::min<uint64_t>(c.rows_per_set, c.active) : 1U);
    const uint64_t groups = (c.active + launch.rows_per_set - 1) / launch.rows_per_set;
    EXPECT_EQ(launch.grid_blocks, groups * launch.lanes * conv.layout().blocks_per_lane);
    EXPECT_EQ(launch.sets, filter_gradient ? groups * launch.lanes * (conv.layout().lane_threads / C) : 0U);
    if (conv.sumsKernels().empty() && z_partial == 0) {
        EXPECT_EQ(scratch_elements, launch.sets * (taps * cg + 1) * C);
    } else {
        EXPECT_GE(scratch_elements, launch.sets * (kernel_taps * cg + 1) * C);
    }

    std::vector<uint64_t> x_dims = {c.batch}, y_dims = {c.batch}, filter_dims = {C};
    x_dims.insert(x_dims.end(), c.input_size.begin(), c.input_size.end());
    x_dims.push_back(C_in);
    y_dims.insert(y_dims.end(), out_size.begin(), out_size.end());
    y_dims.push_back(C);
    filter_dims.insert(filter_dims.end(), c.kernel.begin(), c.kernel.end());
    filter_dims.push_back(cg);
    Tensor gpu_x = toGpu(c.input_dtype, x_dims, x, stream);
    Tensor gpu_dy = toGpu(c.output_dtype, y_dims, dy, stream);
    Tensor gpu_filter = toGpu(c.filter_dtype, filter_dims, filter, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.input_dtype, {C}, bias, stream));
    Tensor gpu_dz = toGpu(c.output_dtype, y_dims, std::vector<float>(dy.size(), kUntouched), stream);
    Tensor gpu_dw = toGpu(gradient_dtype, filter_dims, std::vector<float>(C * taps * cg, kUntouched), stream);
    Tensor gpu_dbias = toGpu(gradient_dtype, {C}, std::vector<float>(C, kUntouched), stream);
    // What the scratch held is not read (NaN here): Z's partial sums and the sets are written before they are read.
    Tensor gpu_scratch = toGpu(DataType::FP32, {std::max<uint64_t>(scratch_elements, 1)},
                               std::vector<float>(std::max<uint64_t>(scratch_elements, 1), std::numeric_limits<float>::quiet_NaN()), stream);
    if (at_result) {
        Tensor gpu_result = toGpu(c.output_dtype, y_dims, forward_result, stream);
        conv.run(gpu_x, gpu_filter, operands, gpu_dy, gpu_dz, gpu_dw, gpu_dbias, gpu_scratch, c.active, stream, &gpu_result);
        stream.synchronize();
    } else {
        conv.run(gpu_x, gpu_filter, operands, gpu_dy, gpu_dz, gpu_dw, gpu_dbias, gpu_scratch, c.active, stream);
        stream.synchronize();
    }
    GradientResult result{fromGpu(gpu_dz, stream), fromGpu(gpu_dw, stream), fromGpu(gpu_dbias, stream)};

    // The order Z's taps are summed in: the filter's; but where Z is taken in parts on another axis than the first
    // (ForwardSpec::part_axis), that axis' runs in turn, each run's taps in the filter's order.
    // With groups of several channels a run's sum is its chains added (one an input channel), so where a run ends
    // is part of the order: run_end has each run's end in z_order.
    std::vector<uint64_t> z_order;
    std::vector<size_t> run_end;
    {
        uint32_t axis = 0;
        std::vector<std::pair<uint32_t, uint32_t>> runs;  // a run's first tap of the axis, and its taps
        const std::vector<ForwardSpec> z_parts = DirectConvNd::gradientZParts(spec);
        if (!z_parts.empty()) {
            const ForwardSpec last = DirectConvNd::gradientParts(spec).front().forward;  // dZ's kernel has Z's last run
            axis = last.part_axis;
            for (const ForwardSpec& part : z_parts) {
                EXPECT_EQ(part.part_axis, axis);
                runs.emplace_back(part.first_part_tap, part.part_taps);
            }
            runs.emplace_back(last.first_part_tap, last.part_taps);
        } else {
            runs.emplace_back(0U, c.kernel[0]);
        }
        uint64_t tap_stride = 1;
        for (size_t after = axis + 1; after < rank; ++after) tap_stride *= c.kernel[after];
        for (const auto& [first, count] : runs) {
            for (uint64_t tap = 0; tap < taps; ++tap) {
                const uint64_t on_axis = (tap / tap_stride) % c.kernel[axis];
                if (on_axis >= first && on_axis < first + count) z_order.push_back(tap);
            }
            run_end.push_back(z_order.size());
        }
        EXPECT_EQ(z_order.size(), taps);
    }
    std::vector<double> dw_want(C * taps * cg, 0.0), dw_magnitude(C * taps * cg, 0.0), dbias_want(C, 0.0), dbias_magnitude(C, 0.0);
    uint64_t dz_failures = 0;
    std::vector<uint64_t> o(rank), t(rank);
    std::vector<float> values(taps * cg), chain(cg);  // a tap's values: the channel's group's inputs
    for (uint64_t n = 0; n < c.active; ++n) {
        for (uint64_t out = 0; out < out_positions; ++out) {
            uint64_t rest = out;
            for (size_t axis = rank; axis-- > 0;) {
                o[axis] = rest % out_size[axis];
                rest /= out_size[axis];
            }
            for (uint64_t channel = 0; channel < C; ++channel) {
                float acc = 0.0F;
                for (uint64_t tap = 0; tap < taps; ++tap) {
                    uint64_t tap_rest = tap;
                    for (size_t axis = rank; axis-- > 0;) {
                        t[axis] = tap_rest % c.kernel[axis];
                        tap_rest /= c.kernel[axis];
                    }
                    bool inside = true;
                    uint64_t in = 0;
                    for (size_t axis = 0; axis < rank; ++axis) {
                        const int64_t p = static_cast<int64_t>(o[axis] * c.stride[axis]) - c.pre_padding[axis] + static_cast<int64_t>(t[axis] * c.dilation[axis]);
                        inside = inside && p >= 0 && p < static_cast<int64_t>(c.input_size[axis]);
                        in = in * c.input_size[axis] + static_cast<uint64_t>(inside ? p : 0);
                    }
                    for (uint64_t ci = 0; ci < cg; ++ci) values[tap * cg + ci] = inside ? x[(n * in_positions + in) * C_in + (channel / m) * cg + ci] : 0.0F;
                }
                if (grouped) {
                    // A run at a time: a chain an input channel over the run's taps, each begun by fmaf from 0 (the
                    // first channel's from the sum of the runs before), then the chains added.
                    size_t i = 0;
                    for (size_t run = 0; run < run_end.size(); ++run) {
                        for (bool first = true; i < run_end[run]; ++i, first = false) {
                            for (uint64_t ci = 0; ci < cg; ++ci) {
                                const float weight = filter[(channel * taps + z_order[i]) * cg + ci];
                                const float begin = first ? (ci == 0 && run != 0 ? acc : 0.0F) : chain[ci];
                                chain[ci] = std::fmaf(weight, values[z_order[i] * cg + ci], begin);
                            }
                        }
                        acc = chain[0];
                        for (uint64_t ci = 1; ci < cg; ++ci) acc = acc + chain[ci];
                    }
                } else {
                    for (size_t i = 0; i < z_order.size(); ++i) {
                        const float weight = filter[channel * taps + z_order[i]];
                        acc = i == 0 ? weight * values[z_order[i]] : std::fmaf(weight, values[z_order[i]], acc);
                    }
                }
                const uint64_t at = (n * out_positions + out) * C + channel;
                const float d = at_result          ? dy[at] * (forward_result[at] > 0.0F ? 1.0F : 0.0F)
                                : c.epilogue == 2 ? dy[at] * ((acc + bias[channel]) > 0.0F ? 1.0F : 0.0F)
                                                  : dy[at];
                if (spec.store_dz && !(result.dz[at] == stored(c.output_dtype, d))) {
                    if (dz_failures++ < 8) ADD_FAILURE() << "dZ of batch item " << n << " output " << out << " channel " << channel << ": got " << result.dz[at] << ", want " << d;
                }
                for (uint64_t element = 0; element < taps * cg; ++element) {
                    dw_want[channel * taps * cg + element] += static_cast<double>(d) * values[element];
                    dw_magnitude[channel * taps * cg + element] += std::fabs(static_cast<double>(d) * values[element]);
                }
                dbias_want[channel] += d;
                dbias_magnitude[channel] += std::fabs(d);
            }
        }
    }
    EXPECT_EQ(dz_failures, 0U);
    uint64_t untouched_wrong = 0;
    for (uint64_t i = spec.store_dz ? c.active * out_positions * C : 0; i < result.dz.size(); ++i) untouched_wrong += result.dz[i] != kUntouched;
    EXPECT_EQ(untouched_wrong, 0U) << "dZ was written where it should not be";
    const double rtol = gradient_dtype == DataType::FP32 ? 2.0e-5 : gradient_dtype == DataType::FP16 ? 2.0e-3 : 1.6e-2;
    uint64_t failures = 0;
    for (uint64_t i = 0; i < dw_want.size(); ++i) {
        if (!filter_gradient) {
            failures += result.dw[i] != kUntouched;
        } else if (!(std::fabs(result.dw[i] - dw_want[i]) <= 1.0e-4 * dw_magnitude[i] + rtol * std::fabs(dw_want[i]) + spacingAtZero(gradient_dtype) + 1.0e-30)) {
            if (failures++ < 8) ADD_FAILURE() << "dW element " << i << ": got " << result.dw[i] << ", want " << dw_want[i];
        }
    }
    for (uint64_t i = 0; i < C; ++i) {
        if (!filter_gradient || c.epilogue == 0) {
            failures += result.dbias[i] != kUntouched;
        } else if (!(std::fabs(result.dbias[i] - dbias_want[i]) <= 1.0e-4 * dbias_magnitude[i] + rtol * std::fabs(dbias_want[i]) + spacingAtZero(gradient_dtype) + 1.0e-30)) {
            if (failures++ < 8) ADD_FAILURE() << "dBias of channel " << i << ": got " << result.dbias[i] << ", want " << dbias_want[i];
        }
    }
    EXPECT_EQ(failures, 0U);
    return result;
}

// The derivative taken at the forward's result (GradientSpec::derivative_from_result) on the device: dZ = dY * (the
// result > 0) exactly, dW and dBias in double; depthwise filters of one kernel and of several, and groups.
TEST(DirectConvNd, TheGradientFromTheResultMatchesTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 3300;
    const auto grouped = [](const std::string& name, uint64_t channels, uint32_t cg, std::vector<uint64_t> size, std::vector<uint32_t> kernel) {
        Case c = shaped(name, channels, std::move(size), std::move(kernel));
        c.channels_per_group = c.outputs_per_group = cg;
        return c;
    };
    std::vector<Case> cases = {shaped("3 x 3", 144, {14, 15}, {3, 3}),
                               shaped("5 x 5", 96, {12, 13}, {5, 5}),
                               shaped("9 x 9", 24, {12, 13}, {9, 9}),
                               shaped("11 x 11", 8, {14, 15}, {11, 11}),
                               shaped("3 x 3 x 3", 32, {6, 9, 10}, {3, 3, 3}),
                               shaped("5 x 5 x 5", 8, {7, 8, 9}, {5, 5, 5}),
                               grouped("3 x 3, 2 a group", 64, 2, {14, 15}, {3, 3}),
                               grouped("3 x 3, 4 a group", 64, 4, {14, 15}, {3, 3}),
                               grouped("3 x 3, 8 a group", 64, 8, {12, 13}, {3, 3}),
                               grouped("3 x 3, 16 a group", 32, 16, {10, 11}, {3, 3}),
                               grouped("3 x 3 x 3, 4 a group", 32, 4, {6, 9, 10}, {3, 3, 3}),
                               grouped("3 x 3 x 3, 8 a group", 16, 8, {5, 6, 9}, {3, 3, 3})};
    Case strided = grouped("3 x 3 at stride 2, 4 a group", 32, 4, {13, 14}, {3, 3});
    strided.stride = {2, 2};
    cases.push_back(strided);
    Case dilated = shaped("3 x 3 at dilation 2 x 3", 48, {13, 17}, {3, 3});
    dilated.dilation = {2, 3};
    cases.push_back(dilated);
    Case inactive = grouped("3 x 3, 8 a group, three of five batch items", 32, 8, {8, 8}, {3, 3});
    inactive.batch = 5;
    inactive.active = 3;
    cases.push_back(inactive);
    for (DataType dtype : {DataType::BF16, DataType::FP32, DataType::FP16}) {
        for (Case c : cases) {
            c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
            c.name += std::string(" ") + (dtype == DataType::BF16 ? "bf16" : dtype == DataType::FP32 ? "fp32" : "fp16");
            (void)runGradient(c, seed, /*store_dz=*/true, /*filter_gradient=*/true, DataType::FP32, /*from_result=*/true);
            ++seed;
        }
    }
    // dZ not stored (each kernel of the sums takes it from dY and the result), a BF16 dW, several batch items a set
    // with short lanes, the sums in three kernels, and a set count of outputs.
    for (const Case& base : {grouped("3 x 3, 8 a group", 64, 8, {12, 13}, {3, 3}), shaped("3 x 3", 64, {12, 13}, {3, 3})}) {
        (void)runGradient(base, seed++, /*store_dz=*/false, /*filter_gradient=*/true, DataType::FP32, /*from_result=*/true);
        (void)runGradient(base, seed++, /*store_dz=*/true, /*filter_gradient=*/true, DataType::BF16, /*from_result=*/true);
        Case sets = base;
        sets.batch = sets.active = 5;
        sets.rows_per_set = 2;
        sets.steps_per_lane = 5;
        sets.name += ", two batch items a set, lanes of five steps";
        (void)runGradient(sets, seed++, /*store_dz=*/true, /*filter_gradient=*/true, DataType::FP32, /*from_result=*/true);
        Case three = base;
        three.sum_parts = 3;
        three.name += ", the sums in three kernels";
        (void)runGradient(three, seed++, /*store_dz=*/true, /*filter_gradient=*/true, DataType::FP32, /*from_result=*/true);
        (void)runGradient(three, seed++, /*store_dz=*/false, /*filter_gradient=*/true, DataType::FP32, /*from_result=*/true);
        Case outputs = base;
        outputs.window_outputs = 2;
        outputs.name += ", two outputs a thread";
        (void)runGradient(outputs, seed++, /*store_dz=*/true, /*filter_gradient=*/true, DataType::FP32, /*from_result=*/true);
    }
}

// The gradient kernel of groups of several channels on the device: dZ exactly (Z by the forward's chains and
// parts), dW and dBias in double, by the definition.
TEST(DirectConvNd, TheGradientKernelOfGroupsMatchesTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 2900;
    const auto grouped = [](const std::string& name, uint64_t channels, uint32_t cg, uint32_t m, std::vector<uint64_t> size, std::vector<uint32_t> kernel) {
        Case c = shaped(name, channels, std::move(size), std::move(kernel));
        c.channels_per_group = cg;
        c.outputs_per_group = m;
        return c;
    };
    std::vector<Case> cases = {grouped("3 x 3, 2 in 2 out", 64, 2, 2, {14, 15}, {3, 3}),          grouped("3 x 3, 4 in 4 out", 64, 4, 4, {14, 15}, {3, 3}),
                               grouped("3 x 3, 8 in 8 out", 64, 8, 8, {12, 13}, {3, 3}),          grouped("3 x 3, 16 in 16 out", 32, 16, 16, {10, 11}, {3, 3}),
                               grouped("3 x 3, 3 in 5 out", 40, 3, 5, {12, 13}, {3, 3}),          grouped("3 x 3, 12 in 12 out", 24, 12, 12, {10, 11}, {3, 3}),
                               grouped("3 x 3, 1 in 3 out", 48, 1, 3, {12, 13}, {3, 3}),          grouped("3 x 3, 6 in 1 out", 16, 6, 1, {12, 13}, {3, 3}),
                               grouped("1 x 1, 4 in 4 out", 64, 4, 4, {9, 11}, {1, 1}),           grouped("5 x 5, 4 in 4 out", 32, 4, 4, {12, 13}, {5, 5}),
                               grouped("3 x 3 x 3, 2 in 2 out", 32, 2, 2, {6, 9, 10}, {3, 3, 3}), grouped("3 x 3 x 3, 4 in 4 out", 32, 4, 4, {6, 9, 10}, {3, 3, 3}),
                               grouped("3 x 3 x 3, 8 in 8 out", 16, 8, 8, {5, 6, 9}, {3, 3, 3})};
    Case dilated = grouped("3 x 3 at dilation 2 x 3, 4 in 4 out", 32, 4, 4, {13, 17}, {3, 3});
    dilated.dilation = {2, 3};
    cases.push_back(dilated);
    Case strided = grouped("3 x 3 at stride 2, 4 in 2 out", 32, 4, 2, {13, 14}, {3, 3});
    strided.stride = {2, 2};
    cases.push_back(strided);
    Case inactive = grouped("3 x 3, 4 in 4 out, three of five batch items", 32, 4, 4, {8, 8}, {3, 3});
    inactive.batch = 5;
    inactive.active = 3;
    cases.push_back(inactive);
    for (DataType dtype : {DataType::BF16, DataType::FP32, DataType::FP16}) {
        for (Case c : cases) {
            c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
            c.name += std::string(" ") + (dtype == DataType::BF16 ? "bf16" : dtype == DataType::FP32 ? "fp32" : "fp16");
            (void)runGradient(c, seed);
            ++seed;
        }
    }
    // Without an activation (dZ is dY: the sums alone), without the sums (dZ alone), a 16-bit dW, several batch items
    // a set with short lanes, and set counts of kernels.
    for (uint32_t cg : {4U, 8U}) {
        Case c = grouped("3 x 3, " + std::to_string(cg) + " in " + std::to_string(cg) + " out", 64, cg, cg, {12, 13}, {3, 3});
        Case linear = c;
        linear.epilogue = 1;
        linear.name += ", bias alone";
        (void)runGradient(linear, seed++);
        (void)runGradient(c, seed++, /*store_dz=*/true, /*filter_gradient=*/false);
        (void)runGradient(c, seed++, /*store_dz=*/true, /*filter_gradient=*/true, DataType::BF16);
        Case sets = c;
        sets.batch = sets.active = 5;
        sets.rows_per_set = 2;
        sets.steps_per_lane = 5;
        sets.name += ", two batch items a set, lanes of five steps";
        (void)runGradient(sets, seed++);
        Case three = c;
        three.sum_parts = 3;
        three.name += ", the sums in three kernels";
        (void)runGradient(three, seed++);
        Case z_parts = c;
        z_parts.parts = true;
        z_parts.part_count = 3;
        z_parts.name += ", Z in three kernels";
        (void)runGradient(z_parts, seed++);
    }
}

// The gradient kernel and its finish: dZ, dW and dBias by the definition, over geometries, epilogues, dtypes, lanes and
// thread shapes; the same bits on a second run.
TEST(DirectConvNd, TheGradientKernelMatchesTheDefinition) {
    uint32_t seed = 1200;
    std::vector<Case> cases = geometryCases();
    for (Case c : {shaped("3 x 3", 144, {14, 15}, {3, 3}), shaped("5 x 5", 96, {12, 13}, {5, 5}), shaped("7 x 7", 40, {16, 17}, {7, 7}),
                   shaped("2 x 4", 24, {9, 11}, {2, 4}), shaped("3 x 3 x 3", 32, {6, 9, 10}, {3, 3, 3}), shaped("2 x 3 x 4", 8, {5, 6, 9}, {2, 3, 4})})
        cases.push_back(c);
    Case inactive = shaped("3 x 3, three of five batch items", 64, {8, 8}, {3, 3});
    inactive.batch = 5;
    inactive.active = 3;
    cases.push_back(inactive);
    for (const Case& base : cases) {
        for (int epilogue : {2, 1, 0}) {
            Case c = base;
            c.epilogue = epilogue;
            c.name += epilogue == 2 ? ", bias and ReLU" : epilogue == 1 ? ", bias" : ", no epilogue";
            (void)runGradient(c, seed++);
        }
    }
    for (DataType dtype : {DataType::FP32, DataType::FP16}) {
        Case c = shaped(dtype == DataType::FP32 ? "3 x 3 fp32" : "3 x 3 fp16", 48, {10, 11}, {3, 3});
        c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
        (void)runGradient(c, seed++);
        (void)runGradient(c, seed++, true, true, DataType::BF16);
    }
    // dW alone, dZ alone; lanes of one, two and five steps; one to eight outputs a thread; other blocks.
    Case base = shaped("5 x 3 on 12 x 20", 40, {12, 20}, {5, 3});
    (void)runGradient(base, seed++, false, true);
    (void)runGradient(base, seed++, true, false);
    for (uint32_t steps : {1U, 2U, 5U}) {
        Case c = base;
        c.steps_per_lane = steps;
        c.name += ", lanes of " + std::to_string(steps);
        (void)runGradient(c, seed++);
    }
    for (uint32_t outputs : {1U, 2U, 3U, 8U}) {
        Case c = base;
        c.window_outputs = outputs;
        c.name += ", " + std::to_string(outputs) + " outputs a thread";
        (void)runGradient(c, seed++);
    }
    // Several batch items a thread, into one set of sums: two, three (the last group one item short), more than there
    // are; with lanes shorter than the walk; with batch items past the active ones; at rank 3; without an activation.
    // dZ is the same bits however the sums are kept.
    Case several = base;
    several.batch = several.active = 5;
    const GradientResult one_item = [&] {
        Case c = several;
        c.rows_per_set = 1;
        return runGradient(c, 91);
    }();
    for (uint32_t rows : {2U, 3U, 8U}) {
        Case c = several;
        c.rows_per_set = rows;
        c.name += ", " + std::to_string(rows) + " batch items a set";
        const GradientResult result = runGradient(c, 91);
        EXPECT_EQ(differingBits(result.dz, one_item.dz), 0U) << c.name;
        c.steps_per_lane = 5;
        c.name += ", lanes of 5";
        (void)runGradient(c, seed++);
    }
    {
        Case c = several;
        c.batch = 7;
        c.rows_per_set = 2;
        c.name += ", five of seven batch items, 2 a set";
        (void)runGradient(c, seed++);
        c.epilogue = 1;
        c.name += ", bias";
        (void)runGradient(c, seed++);
        Case cube = shaped("3 x 3 x 3, 3 batch items a set", 32, {6, 9, 10}, {3, 3, 3});
        cube.batch = cube.active = 4;
        cube.rows_per_set = 3;
        (void)runGradient(cube, seed++);
        (void)runGradient(cube, seed++, true, false);
    }
    // A filter no one kernel holds with an activation (9 x 9, and 3 x 5 x 5): dZ by a first kernel, the sums by a
    // second from that dZ. The same definition; the same bits on a second run; in FP32 too; with batch items past the
    // active ones; and the launch the class reports is the second kernel's.
    {
        Case nine = shaped("9 x 9 with an activation, two walks", 16, {12, 14}, {9, 9});
        nine.batch = nine.active = 3;
        const GradientResult once = runGradient(nine, 95);
        const GradientResult again = runGradient(nine, 95);
        EXPECT_EQ(differingBits(once.dz, again.dz), 0U);
        EXPECT_EQ(differingBits(once.dw, again.dw), 0U);
        EXPECT_EQ(differingBits(once.dbias, again.dbias), 0U);
        nine.batch = 5;
        nine.rows_per_set = 2;
        nine.name += ", three of five batch items, 2 a set";
        (void)runGradient(nine, seed++);
        nine.input_dtype = nine.filter_dtype = nine.output_dtype = DataType::FP32;
        nine.rows_per_set = 0;
        nine.name += ", FP32";
        (void)runGradient(nine, seed++);
        Case cube = shaped("3 x 5 x 5 with an activation, two walks", 16, {6, 9, 10}, {3, 5, 5});
        (void)runGradient(cube, seed++);
        DirectConvNd::GradientSpec spec;
        spec.forward = specOf(filled(nine));
        spec.forward.form.reset();
        spec.store_dz = true;
        spec.filter_gradient = true;
        const DirectConvNdGradient conv(spec, 0);
        ASSERT_NE(conv.dzKernel(), nullptr);
        EXPECT_TRUE(conv.storesDz());
        EXPECT_TRUE(conv.dzKernel()->storesDz());
        EXPECT_EQ(conv.dzKernel()->dzKernel(), nullptr);
        EXPECT_EQ(conv.dzKernel()->scratchElements(3), 0U);
        EXPECT_GT(conv.scratchElements(3), 0U);
        EXPECT_EQ(conv.dzKernel()->launchFor(3).rows_per_set, 1U);
        // One walk where one kernel holds it.
        DirectConvNd::GradientSpec small = spec;
        small.forward = specOf(filled(base));
        small.forward.form.reset();
        EXPECT_EQ(DirectConvNdGradient(small, 0).dzKernel(), nullptr);
    }
    // In every dtype, at rank 2 and 3, with and without an activation: one item a set and two, the same bits of dZ.
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        for (const bool cube : {false, true}) {
            for (const int epilogue : {2, 1}) {
                Case c = cube ? shaped("3 x 3 x 3", 32, {6, 9, 10}, {3, 3, 3}) : several;
                c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
                c.epilogue = epilogue;
                c.batch = c.active = 3;
                c.rows_per_set = 1;
                const GradientResult at_one = runGradient(c, 93);
                c.rows_per_set = 2;
                c.name += ", two batch items a set";
                const GradientResult at_two = runGradient(c, 93);
                EXPECT_EQ(differingBits(at_two.dz, at_one.dz), 0U) << c.name;
            }
        }
    }
    // The same launch gives the same bits.
    const GradientResult first = runGradient(base, 77);
    const GradientResult second = runGradient(base, 77);
    EXPECT_EQ(differingBits(first.dw, second.dw), 0U);
    EXPECT_EQ(differingBits(first.dbias, second.dbias), 0U);
    EXPECT_EQ(differingBits(first.dz, second.dz), 0U);
    several.rows_per_set = 3;
    const GradientResult third = runGradient(several, 78);
    const GradientResult fourth = runGradient(several, 78);
    EXPECT_EQ(differingBits(third.dw, fourth.dw), 0U);
    EXPECT_EQ(differingBits(third.dbias, fourth.dbias), 0U);
}

// The filters no window thread holds (11 x 11, 5 x 5 x 5), whose gradient is taken in parts (DirectConvNd::gradientParts):
// Z by forward kernels of the filter's earlier taps and dZ's kernel over its last, the forward's own sums and so the
// reference's bits (cut on the first axis, the same bits whatever the count of Z's kernels); the sums by window
// kernels of some of the taps of the axis the filter is cut on, every one with its finish into its taps of dW. By
// the definition, over epilogues, dtypes, strides, dilations, paddings, lanes, batch items a set, batch items past
// the active ones, and other counts of parts.
TEST(DirectConvNd, TheGradientOfAFilterNoThreadHoldsIsTakenInParts) {
    uint32_t seed = 2147;
    const Case eleven = shaped("11 x 11", 16, {13, 14}, {11, 11});
    const Case cube = shaped("5 x 5 x 5", 8, {6, 7, 8}, {5, 5, 5});
    for (const Case& base : {eleven, cube}) {
        // The base's kernels stay loaded for its runs below (a kernel's module is kept while an object has it), so
        // those runs compile them once.
        DirectConvNd::GradientSpec held_spec;
        held_spec.forward = specOf(filled(base));
        held_spec.forward.form.reset();
        const DirectConvNdGradient held(held_spec, 0);
        if (base.kernel.size() == 2) {
            // The kernels of 11 x 11 with an activation: a forward kernel of Z's first six rows of taps and dZ's over
            // the last five, which goes on from its sums (in the scratch: dZ is BF16); then one kernel of the sums
            // before the object's own, which has the bias'.
            ASSERT_EQ(held.zKernels().size(), 1U);
            EXPECT_EQ(held.zKernels()[0]->layout().taps, 66U);
            EXPECT_EQ(held.zKernels()[0]->partialElements(2), 2U * 13U * 14U * 16U);
            ASSERT_NE(held.dzKernel(), nullptr);
            EXPECT_EQ(held.dzKernel()->layout().taps, 55U);
            EXPECT_TRUE(held.dzKernel()->storesDz());
            EXPECT_TRUE(held.dzKernel()->sumsKernels().empty());
            EXPECT_TRUE(held.dzKernel()->zKernels().empty());
            EXPECT_EQ(held.dzKernel()->scratchElements(2), 2U * 13U * 14U * 16U);
            EXPECT_EQ(held.dzKernel()->launchFor(2).rows_per_set, 1U);
            EXPECT_EQ(held.dzKernel()->launchFor(2).sets, 0U);
            ASSERT_EQ(held.sumsKernels().size(), 1U);
            EXPECT_EQ(held.sumsKernels()[0]->layout().taps, 66U);
            EXPECT_EQ(held.layout().taps, 55U);
            EXPECT_TRUE(held.biasGradient());
            // One scratch: the most of Z's partial sums and the sums' kernels' sets, which use it one after another.
            EXPECT_EQ(held.scratchElements(2),
                      std::max<uint64_t>({held.sumsKernels()[0]->scratchElements(2), held.launchFor(2).sets * 56U * 16U, 2U * 13U * 14U * 16U}));
        } else {
            EXPECT_EQ(held.zKernels().size(), 2U);
            ASSERT_NE(held.dzKernel(), nullptr);
            EXPECT_EQ(held.dzKernel()->layout().taps, 25U);
            EXPECT_EQ(held.sumsKernels().size(), 2U);
        }
        for (int epilogue : {2, 1, 0}) {
            Case c = base;
            c.epilogue = epilogue;
            c.name += epilogue == 2 ? ", bias and ReLU" : epilogue == 1 ? ", bias" : ", no epilogue";
            (void)runGradient(c, seed++);
        }
        // Other dtypes, with dW and dBias in a 16-bit dtype (a finish that writes some of a filter's taps).
        for (DataType dtype : {DataType::FP32, DataType::FP16}) {
            if (dtype == DataType::FP16 && base.kernel.size() == 3) continue;
            Case c = base;
            c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
            c.name += dtype == DataType::FP32 ? " fp32" : " fp16";
            (void)runGradient(c, seed++, true, true, DataType::BF16);
        }
        // dZ alone: Z's forward kernels and dZ's, and nothing else. The sums of an activation's dZ need it stored.
        (void)runGradient(base, seed++, true, false);
        {
            DirectConvNd::GradientSpec spec = held_spec;
            spec.store_dz = false;
            EXPECT_THROW((void)DirectConvNdGradient(spec, 0), std::invalid_argument);
        }
        // The same bits on a second run: dZ, and dW and dBias (the sets are added in a fixed order).
        const GradientResult once = runGradient(base, 96);
        const GradientResult again = runGradient(base, 96);
        EXPECT_EQ(differingBits(once.dz, again.dz), 0U);
        EXPECT_EQ(differingBits(once.dw, again.dw), 0U);
        EXPECT_EQ(differingBits(once.dbias, again.dbias), 0U);
        // Other counts of Z's kernels than the rule's, to one a tap of the axis: by the definition. Cut on the first
        // axis (rank 2) every one of them sums Z's taps in the filter's order: the same bits, and of dW then too (the
        // same kernels of the same dZ). Cut on the middle axis (rank 3) Z's order is its runs', which another count
        // of them does not have.
        const bool filters_order = base.kernel.size() == 2;
        for (uint32_t parts : base.kernel.size() == 2 ? std::vector<uint32_t>{3} : std::vector<uint32_t>{2, 5}) {
            Case c = base;
            c.parts = true;
            c.part_count = parts;
            c.name += ", Z in " + std::to_string(parts) + " kernels";
            const GradientResult counted = runGradient(c, 96);
            if (filters_order) {
                EXPECT_EQ(differingBits(counted.dz, once.dz), 0U) << c.name;
                EXPECT_EQ(differingBits(counted.dw, once.dw), 0U) << c.name;
            }
        }
        if (!filters_order) {
            // Cut on the first axis by a spec: the filter's order again, whatever the count.
            Case first_axis = base;
            first_axis.parts = true;
            first_axis.cut_axis = 0;
            first_axis.name += ", Z cut on the first axis";
            Case a_tap_each = first_axis;
            a_tap_each.part_count = base.kernel[0];
            a_tap_each.name += ", a kernel a tap";
            EXPECT_EQ(differingBits(runGradient(first_axis, 96).dz, runGradient(a_tap_each, 96).dz), 0U) << first_axis.name;
        }
        // Lanes shorter than the walk: the sums' kernels' (the tuning is theirs), and dZ's kernel's where it is the
        // gradient's only one of its own. dZ is the same bits however the lanes are cut and the sums kept.
        for (uint32_t steps : {1U, 2U, 5U}) {
            Case c = base;
            c.steps_per_lane = steps;
            c.name += ", lanes of " + std::to_string(steps);
            EXPECT_EQ(differingBits(runGradient(c, 96).dz, once.dz), 0U) << c.name;
            EXPECT_EQ(differingBits(runGradient(c, 96, true, false).dz, once.dz), 0U) << c.name << ", dZ alone";
        }
        // Batch items past the active ones; several batch items a set.
        {
            Case c = base;
            c.batch = 5;
            c.active = 3;
            c.name += ", three of five batch items";
            (void)runGradient(c, seed++);
            c.rows_per_set = 2;
            c.name += ", 2 a set";
            (void)runGradient(c, seed++);
            c.steps_per_lane = 3;
            c.name += ", lanes of 3";
            (void)runGradient(c, seed++);
        }
        // Other counts of kernels for the sums than the rule's, to one row of taps each: the same dZ, and the sums
        // by the definition.
        for (uint32_t parts : {base.kernel.size() == 2 ? 3U : 2U, base.kernel[0]}) {
            Case c = base;
            c.sum_parts = parts;
            c.name += ", the sums in " + std::to_string(parts) + " kernels";
            EXPECT_EQ(differingBits(runGradient(c, 96).dz, once.dz), 0U) << c.name;
        }
    }
    // Strides, a dilation of the first axis (a kernel's window is the rows its own taps span), paddings that are not
    // the same on both sides, channels that are not a packet's multiple, other filters.
    std::vector<Case> cases;
    const auto add = [&](Case c, std::vector<uint32_t> stride, std::vector<uint32_t> dilation) {
        c.stride = std::move(stride);
        c.dilation = std::move(dilation);
        cases.push_back(std::move(c));
    };
    add(shaped("11 x 11 at stride 2", 8, {20, 22}, {11, 11}), {2, 2}, {1, 1});
    add(shaped("11 x 11 at stride 3 x 2", 8, {16, 15}, {11, 11}), {3, 2}, {1, 1});
    add(shaped("11 x 11 at dilation 2 x 1 and stride 2 x 1", 8, {30, 16}, {11, 11}), {2, 1}, {2, 1});
    add(shaped("3 x 3 at dilation 8", 8, {20, 21}, {3, 3}), {1, 1}, {8, 8});
    add(shaped("5 x 5 x 5 at stride 2 x 1 x 2", 4, {8, 9, 10}, {5, 5, 5}), {2, 1, 2}, {1, 1, 1});
    add(shaped("5 x 3 x 7", 8, {7, 7, 9}, {5, 3, 7}), {1, 1, 1}, {1, 1, 1});
    add(shaped("7 x 5 x 3", 8, {6, 8, 8}, {7, 5, 3}), {1, 1, 1}, {1, 1, 1});
    add(shaped("11 x 11 on 12 channels", 12, {13, 14}, {11, 11}), {1, 1}, {1, 1});
    {
        Case c = shaped("11 x 11 without padding", 8, {14, 15}, {11, 11});
        c.pre_padding = c.post_padding = {0, 0};
        cases.push_back(c);
        c = shaped("11 x 11 padded 0 x 3 before, 10 x 2 after", 8, {13, 14}, {11, 11});
        c.pre_padding = {0, 3};
        c.post_padding = {10, 2};
        cases.push_back(c);
    }
    for (const Case& c : cases) (void)runGradient(c, seed++);
    // The sums of a filter one kernel holds, taken in several: the same sums (and what a run can measure them by).
    for (Case c : {shaped("9 x 9, the sums in 2 kernels", 16, {12, 14}, {9, 9}), shaped("7 x 7, the sums in 2 kernels", 16, {10, 11}, {7, 7}),
                   shaped("3 x 3 x 3, the sums in 3 kernels", 8, {6, 7, 8}, {3, 3, 3})}) {
        c.sum_parts = c.kernel.size() == 3 ? 3 : 2;
        (void)runGradient(c, seed++);
    }
    {
        Case c = shaped("7 x 7, the sums in 7 kernels, no activation", 16, {10, 11}, {7, 7});
        c.sum_parts = 7;
        c.epilogue = 1;
        (void)runGradient(c, seed++);
    }
    // Larger filters: 21 x 21, Z in six forward kernels before dZ's and the sums in eight; and 19 x 19 in FP32 with a
    // batch item past the active ones.
    (void)runGradient(shaped("21 x 21", 8, {24, 25}, {21, 21}), seed++);
    {
        Case c = shaped("19 x 19 fp32, two of three batch items", 8, {20, 21}, {19, 19});
        c.input_dtype = c.filter_dtype = c.output_dtype = DataType::FP32;
        c.batch = 3;
        c.active = 2;
        (void)runGradient(c, seed++);
    }
}

// A filter in parts cut on another axis than the first (a part's ForwardSpec::part_axis): every part has every row of
// the walk and a run of that axis' taps, so its window stays from step to step. The rule's cut of rank 3 is its middle
// axis, and of rank 2 its last where the first has no runs; ForwardSpec::cut_axis sets another.
TEST(DirectConvNd, PartsCutOnAnotherAxisHaveEveryRowOfTheWalk) {
    const auto distinct = [](std::vector<std::string>& seen, const std::string& text) {
        if (std::find(seen.begin(), seen.end(), text) == seen.end()) seen.push_back(text);
    };
    // 7 x 7 x 7 on 64 channels at 8 x 28 x 28. Cut on the first axis, where a spec asks for it: seven kernels of a
    // plane of taps, whose window is that plane (one row of the walk), at four outputs a thread.
    ForwardSpec cube = hostSpec(64, {8, 28, 28}, {7, 7, 7});
    cube.form = ForwardForm::Parts;
    {
        ForwardSpec first_axis = cube;
        first_axis.cut_axis = 0;
        const std::vector<ForwardSpec> planes = DirectConvNd::forwardParts(first_axis);
        ASSERT_EQ(planes.size(), 7U);
        const DirectConvNd::ForwardSource plane = DirectConvNd::emitForward(planes[1]);
        EXPECT_EQ(plane.layout.warm_rows, 1U);
        EXPECT_EQ(plane.layout.window_outputs, 4U);
        EXPECT_EQ(plane.layout.window_values, 197U);
        EXPECT_EQ(plane.tap_run, 0U);
    }
    // The rule's cut, on the middle axis: seven kernels of one of its taps with every tap of the others, seven rows of
    // the walk and seven outputs a thread. The five between the first and the last are one source. The same where a
    // spec asks for that axis; and on the last axis, the slowest of the three, a thread's window is wider by a
    // column an output for the same taps.
    {
        ForwardSpec middle_axis = cube;
        middle_axis.cut_axis = 1;
        ForwardSpec last_axis = cube;
        last_axis.cut_axis = 2;
        const std::vector<ForwardSpec> parts = DirectConvNd::forwardParts(cube);
        ASSERT_EQ(parts.size(), 7U);
        ASSERT_EQ(DirectConvNd::forwardParts(middle_axis).size(), 7U);
        ASSERT_EQ(DirectConvNd::forwardParts(last_axis).size(), 7U);
        for (size_t i = 0; i < parts.size(); ++i) {
            EXPECT_EQ(DirectConvNd::emitForward(DirectConvNd::forwardParts(middle_axis)[i]).source, DirectConvNd::emitForward(parts[i]).source) << i;
            EXPECT_EQ(DirectConvNd::forwardParts(last_axis)[i].part_axis, 2U) << i;
        }
        std::vector<std::string> sources;
        for (size_t i = 0; i < parts.size(); ++i) {
            const bool alike = i >= 1 && i + 1 < parts.size();
            EXPECT_EQ(parts[i].part_axis, 1U);
            EXPECT_EQ(parts[i].part_taps, 1U);
            EXPECT_EQ(parts[i].first_part_tap, i);
            EXPECT_EQ(parts[i].part_tap_at_launch, alike) << i;
            const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(parts[i]);
            EXPECT_EQ(source.kernel_name, "thor_direct_convnd_window_part");
            EXPECT_EQ(source.layout.warm_rows, 7U);
            EXPECT_EQ(source.layout.window_outputs, 7U);
            EXPECT_EQ(source.layout.window_columns, 13U);
            EXPECT_EQ(source.layout.taps, 49U);
            EXPECT_EQ(source.layout.window_values, i == 0 ? 160U : 167U);
            EXPECT_EQ(source.filter_taps, 343U);
            // Its taps among the filter's: runs of the last axis' seven, a plane of 49 apart, from the middle tap's.
            EXPECT_EQ(source.first_tap, 7U * i);
            EXPECT_EQ(source.tap_run, 7U);
            EXPECT_EQ(source.tap_period, 49U);
            EXPECT_EQ(source.first_part_tap, i);
            EXPECT_EQ(source.tap_at_launch, alike);
            EXPECT_EQ(source.reads_partial, i != 0);
            EXPECT_EQ(source.writes_partial, i + 1 != parts.size());
            // The window's first middle row is the tap's; no row of the walk is moved.
            const std::string first_middle = "const long long first_middle = middle * STRIDE_1 - PRE_1";
            EXPECT_EQ(count(source.source, first_middle + (i == 0 ? ";" : alike ? " + FIRST_POSITION;" : " + 6LL;")), 1U) << i;
            EXPECT_EQ(count(source.source, "const long long FIRST_POSITION = static_cast<long long>(first_part_tap) * DILATION_1;"), alike ? 1U : 0U) << i;
            EXPECT_EQ(count(source.source, "const long long FIRST_TAP = static_cast<long long>(first_part_tap) * 7LL;"), alike ? 1U : 0U) << i;
            EXPECT_EQ(count(source.source, "unsigned int steps_per_lane, unsigned int first_part_tap)"), alike ? 1U : 0U) << i;
            EXPECT_EQ(count(source.source, "FIRST_ROW"), 0U);
            EXPECT_EQ(count(source.source, "const long long row = step_begin * STRIDE_0 - PRE_0 + 6LL;"), 1U);
            // Its last tap is the filter's (6, i, 6).
            EXPECT_EQ(count(source.source, alike ? std::string("FILTER_TAPS + FIRST_TAP + 300LL]") : "FILTER_TAPS + " + std::to_string(300 + 7 * i) + "LL]"), 1U) << i;
            EXPECT_EQ(count(source.source, "__syncthreads"), 0U);
            distinct(sources, source.source);
        }
        EXPECT_EQ(sources.size(), 3U);
    }
    // 3 x 9 x 9 on the same tensors, whose plane of 81 taps no thread holds: on the middle axis five kernels, of two,
    // two, two, two and one of its taps, at seven outputs a thread.
    ForwardSpec slab = hostSpec(64, {8, 28, 28}, {3, 9, 9});
    EXPECT_EQ(DirectConvNd::preferredForm(slab), ForwardForm::Parts);
    slab.form = ForwardForm::Parts;
    slab.cut_axis = 0;  // a plane of its taps is no part
    EXPECT_THROW((void)DirectConvNd::forwardParts(slab), std::invalid_argument);
    slab.cut_axis.reset();
    {
        const std::vector<ForwardSpec> parts = DirectConvNd::forwardParts(slab);
        ASSERT_EQ(parts.size(), 5U);
        std::vector<std::string> sources;
        const uint32_t values[5] = {181, 188, 188, 188, 101};
        for (size_t i = 0; i < parts.size(); ++i) {
            EXPECT_EQ(parts[i].part_taps, i == 4 ? 1U : 2U);
            EXPECT_EQ(parts[i].first_part_tap, 2U * i);
            const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(parts[i]);
            EXPECT_EQ(source.layout.warm_rows, 3U);
            EXPECT_EQ(source.layout.window_outputs, 7U);
            EXPECT_EQ(source.layout.window_values, values[i]);
            EXPECT_EQ(source.first_tap, 18U * i);
            EXPECT_EQ(source.tap_run, i == 4 ? 9U : 18U);
            EXPECT_EQ(source.tap_period, 81U);
            EXPECT_EQ(source.tap_at_launch, i >= 1 && i <= 3);
            distinct(sources, source.source);
        }
        EXPECT_EQ(sources.size(), 3U);
    }
    // Rank 2, a row of 71 taps on 128 channels at 16 x 128: the first axis has one tap and nothing to cut, so the
    // rule cuts the last: two kernels, of 36 and 35 of its taps, at eight outputs a thread. The form is the rule's
    // whatever axis a spec sets.
    ForwardSpec row = hostSpec(128, {16, 128}, {1, 71});
    EXPECT_EQ(DirectConvNd::preferredForm(row), ForwardForm::Parts);
    row.form = ForwardForm::Parts;
    row.cut_axis = 0;
    EXPECT_EQ(DirectConvNd::preferredForm(row), ForwardForm::Parts);
    EXPECT_THROW((void)DirectConvNd::forwardParts(row), std::invalid_argument);
    row.cut_axis.reset();
    {
        const std::vector<ForwardSpec> parts = DirectConvNd::forwardParts(row);
        ASSERT_EQ(parts.size(), 2U);
        EXPECT_EQ(parts[0].part_taps, 36U);
        EXPECT_EQ(parts[1].part_taps, 35U);
        EXPECT_EQ(parts[1].first_part_tap, 36U);
        EXPECT_FALSE(parts[0].part_tap_at_launch);
        EXPECT_FALSE(parts[1].part_tap_at_launch);
        const DirectConvNd::ForwardSource first = DirectConvNd::emitForward(parts[0]);
        const DirectConvNd::ForwardSource second = DirectConvNd::emitForward(parts[1]);
        EXPECT_EQ(first.layout.window_outputs, 8U);
        EXPECT_EQ(first.layout.window_columns, 43U);
        EXPECT_EQ(first.layout.window_values, 130U);
        EXPECT_EQ(second.layout.window_columns, 42U);
        EXPECT_EQ(second.layout.window_values, 135U);
        EXPECT_EQ(second.first_tap, 36U);
        EXPECT_EQ(second.tap_run, 35U);
        EXPECT_EQ(second.tap_period, 71U);
        // The second's window begins 36 columns after the whole filter's.
        EXPECT_EQ(count(first.source, "const long long first_column = first_out * STRIDE_1 - PRE_1;"), 1U);
        EXPECT_EQ(count(second.source, "const long long first_column = first_out * STRIDE_1 - PRE_1 + 36LL;"), 1U);
        EXPECT_EQ(count(second.source, "FILTER_TAPS + 36LL]"), 1U);
        EXPECT_EQ(count(second.source, "FILTER_TAPS + 70LL]"), 1U);
        EXPECT_EQ(count(second.source, "fmaf(w0_0, v0_0_0_0, p0_0)"), 1U);
    }
    // The gradient of x is a forward on the flipped filter: its parts read the filter from its other end.
    {
        ForwardSpec dx = DirectConvNd::inputGradientSpec(hostSpec(128, {16, 128}, {1, 71}));
        dx.form.reset();
        const std::vector<ForwardSpec> parts = DirectConvNd::forwardParts(dx);
        ASSERT_EQ(parts.size(), 2U);
        EXPECT_EQ(count(DirectConvNd::emitForward(parts[0]).source, "FILTER_TAPS + 70LL]"), 1U);
        EXPECT_EQ(count(DirectConvNd::emitForward(parts[1]).source, "FILTER_TAPS + 0LL]"), 1U);
    }
    // The gradient, cut on its forward's axis: Z in forward kernels of the axis' earlier runs and dZ's kernel over the
    // last, then the sums in kernels of its runs, whose finishes write their runs of the filter's taps. The bias' sum
    // is the last's. Z's runs are the forward's own, so that Z is the forward's sum bit for bit.
    {
        DirectConvNd::GradientSpec spec;
        spec.forward = slab;
        spec.forward.form.reset();
        spec.forward.epilogue = Epilogue::biasRelu(spec.forward.input_dtype);
        const std::vector<ForwardSpec> z = DirectConvNd::gradientZParts(spec);
        const std::vector<ForwardSpec> forward = DirectConvNd::forwardParts(spec.forward);
        ASSERT_EQ(z.size(), 4U);
        ASSERT_EQ(forward.size(), 5U);
        for (size_t i = 0; i < z.size(); ++i) {
            EXPECT_EQ(z[i].part_axis, 1U);
            EXPECT_EQ(z[i].first_part_tap, 2U * i);
            EXPECT_EQ(z[i].part_taps, 2U);
            EXPECT_EQ(z[i].first_part_tap, forward[i].first_part_tap);
            EXPECT_EQ(z[i].part_taps, forward[i].part_taps);
        }
        const std::vector<DirectConvNd::GradientSpec> kernels = DirectConvNd::gradientParts(spec);
        ASSERT_EQ(kernels.size(), 6U);
        const DirectConvNd::GradientSource dz = DirectConvNd::emitGradient(kernels[0]);
        EXPECT_EQ(dz.kernel_name, "thor_direct_convnd_window_dz_part");
        EXPECT_TRUE(dz.reads_partial);
        EXPECT_EQ(dz.first_tap, 72U);
        EXPECT_EQ(dz.layout.taps, 27U);
        EXPECT_TRUE(dz.finish_source.empty());
        std::vector<std::string> sums, finishes;
        for (size_t i = 1; i < kernels.size(); ++i) {
            const bool last = i + 1 == kernels.size();
            const DirectConvNd::GradientSource source = DirectConvNd::emitGradient(kernels[i]);
            EXPECT_EQ(source.kernel_name, "thor_direct_convnd_window_gradient");
            EXPECT_EQ(source.layout.taps, last ? 27U : 54U);
            EXPECT_EQ(source.first_tap, 18U * (i - 1));
            EXPECT_EQ(source.tap_run, last ? 9U : 18U);
            EXPECT_EQ(source.tap_period, 81U);
            EXPECT_EQ(source.tap_at_launch, !last);
            EXPECT_EQ(source.bias_gradient, last);
            EXPECT_LE(source.layout.window_values, DirectConvNd::kWindowValueLimit);
            EXPECT_EQ(count(source.finish_source, last ? "RUN = 9ULL, PERIOD = 81ULL;" : "RUN = 18ULL, PERIOD = 81ULL;"), 1U);
            EXPECT_EQ(count(source.finish_source, last ? "dw[c * FILTER_TAPS + FIRST_TAP + (k / RUN) * PERIOD + k % RUN]"
                                                       : "dw[c * FILTER_TAPS + first_tap + (k / RUN) * PERIOD + k % RUN]"),
                      1U);
            EXPECT_EQ(count(source.finish_source, "FILTER_TAPS = 243ULL"), 1U);
            EXPECT_EQ(count(source.finish_source, "FIRST_TAP = 72ULL"), last ? 1U : 0U);
            distinct(sums, source.source);
            distinct(finishes, source.finish_source);
        }
        EXPECT_EQ(sums.size(), 2U);
        EXPECT_EQ(finishes.size(), 2U);
        // Cut on the first axis, where a spec asks for it, this filter has no gradient kernels.
        spec.forward.cut_axis = 0;
        EXPECT_THROW((void)DirectConvNd::gradientParts(spec), std::invalid_argument);
    }
    // Z's runs are the forward's on another axis than the first, for every filter the rule cuts there: its kernels
    // before dZ's are the forward's own parts at one channel a thread, and dZ's has the forward's last run.
    struct Filter {
        ForwardSpec spec;
        uint32_t axis;
    };
    for (const Filter& filter : {Filter{hostSpec(64, {8, 28, 28}, {7, 7, 7}), 1}, Filter{hostSpec(64, {8, 28, 28}, {5, 5, 5}), 1},
                                 Filter{hostSpec(64, {8, 28, 28}, {3, 9, 9}), 1}, Filter{hostSpec(128, {16, 128}, {1, 71}), 1}}) {
        SCOPED_TRACE(std::to_string(filter.spec.kernel[0]) + " x " + std::to_string(filter.spec.kernel[1]));
        DirectConvNd::GradientSpec spec;
        spec.forward = filter.spec;
        spec.forward.form.reset();
        spec.forward.epilogue = Epilogue::biasRelu(spec.forward.input_dtype);
        const std::vector<ForwardSpec> forward = DirectConvNd::forwardParts(spec.forward);
        const std::vector<ForwardSpec> z = DirectConvNd::gradientZParts(spec);
        const std::vector<DirectConvNd::GradientSpec> kernels = DirectConvNd::gradientParts(spec);
        ASSERT_GE(forward.size(), 2U);
        ASSERT_EQ(z.size() + 1, forward.size());
        for (size_t i = 0; i < forward.size(); ++i) {
            const ForwardSpec& of_z = i < z.size() ? z[i] : kernels[0].forward;
            EXPECT_EQ(forward[i].part_axis, filter.axis) << i;
            EXPECT_EQ(of_z.part_axis, filter.axis) << i;
            EXPECT_EQ(of_z.first_part_tap, forward[i].first_part_tap) << i;
            EXPECT_EQ(of_z.part_taps, forward[i].part_taps) << i;
        }
        // The sums are cut on that axis too.
        for (size_t i = 1; i < kernels.size(); ++i) EXPECT_EQ(kernels[i].forward.part_axis, filter.axis) << i;
    }
    // Rank 2 with first-axis runs stays on the first axis, as measured: 13 x 13, 21 x 21 and 31 x 31.
    for (const ForwardSpec& square : {hostSpec(96, {28, 28}, {13, 13}), hostSpec(96, {28, 28}, {21, 21}), hostSpec(32, {56, 56}, {31, 31})}) {
        DirectConvNd::GradientSpec spec;
        spec.forward = square;
        spec.forward.form.reset();
        spec.forward.epilogue = Epilogue::biasRelu(spec.forward.input_dtype);
        for (const ForwardSpec& part : DirectConvNd::forwardParts(spec.forward)) EXPECT_EQ(part.part_axis, 0U);
        for (const ForwardSpec& part : DirectConvNd::gradientZParts(spec)) EXPECT_EQ(part.part_axis, 0U);
        for (const DirectConvNd::GradientSpec& part : DirectConvNd::gradientParts(spec)) EXPECT_EQ(part.forward.part_axis, 0U);
    }
    // What the fields take.
    {
        ForwardSpec bad = cube;
        bad.cut_axis = 3;
        EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
        bad = cube;
        bad.part_axis = 3;
        EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
        bad = hostSpec(64, {28, 28}, {3, 5});
        bad.form = ForwardForm::Parts;
        bad.cut_axis = 2;
        EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
        bad.cut_axis = 1;
        bad.part_count = 5;
        EXPECT_NO_THROW(DirectConvNd::validate(bad));
        bad.part_count = 6;  // the axis has five taps
        EXPECT_THROW(DirectConvNd::validate(bad), std::invalid_argument);
        ForwardSpec part = DirectConvNd::forwardParts(cube)[6];
        EXPECT_NO_THROW(DirectConvNd::validate(part));
        part.cut_axis = 1;  // the axis a filter is cut on is not a part's
        EXPECT_THROW(DirectConvNd::validate(part), std::invalid_argument);
        part.cut_axis.reset();
        part.first_part_tap = 7;
        EXPECT_THROW(DirectConvNd::validate(part), std::invalid_argument);
        part.first_part_tap = 0;
        part.part_taps = 7;  // all of the axis' taps is not a part
        EXPECT_THROW(DirectConvNd::validate(part), std::invalid_argument);
    }
}

// The same on the device: the forward, the gradient of x and the gradients of the filter and the bias of filters cut on
// another axis than the first, against the definition. A sum's taps are then in the parts' order, so its bits are
// those kernels' own: the same on a second run and at any lanes, and Z of the gradient by its parts' order exactly.
TEST(DirectConvNd, PartsCutOnAnotherAxisMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 2170;
    const auto cutOn = [](Case c, uint32_t axis, uint32_t count = 0) {
        c.parts = true;
        c.cut_axis = axis;
        c.part_count = count;
        c.name += ", cut on axis " + std::to_string(axis) + (count == 0 ? std::string() : " in " + std::to_string(count));
        return c;
    };
    const auto typed = [](Case c, DataType dtype, int epilogue) {
        c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
        c.epilogue = epilogue;
        c.name += dtype == DataType::BF16 ? " bf16" : dtype == DataType::FP32 ? " fp32" : " fp16";
        c.name += epilogue == 2 ? ", bias and ReLU" : epilogue == 1 ? ", bias" : ", no epilogue";
        return c;
    };
    const auto at = [](Case c, std::vector<uint32_t> stride, std::vector<uint32_t> dilation) {
        c.stride = std::move(stride);
        c.dilation = std::move(dilation);
        return c;
    };
    std::vector<Case> cases = {
        // Rank 2, on the last axis: set counts on small filters, then the rule's count on long rows and a square.
        cutOn(shaped("2 x 5", 8, {8, 12}, {2, 5}), 1, 2),
        cutOn(shaped("2 x 5", 12, {8, 12}, {2, 5}), 1, 5),
        cutOn(at(shaped("3 x 6 at dilation 1 x 2", 8, {9, 14}, {3, 6}), {1, 1}, {1, 2}), 1, 3),
        cutOn(at(shaped("3 x 6 at stride 1 x 2", 8, {9, 15}, {3, 6}), {1, 2}, {1, 1}), 1, 3),
        cutOn(at(shaped("3 x 7 at stride 2 x 1", 8, {10, 13}, {3, 7}), {2, 1}, {1, 1}), 1, 4),
        cutOn(shaped("1 x 71", 4, {5, 80}, {1, 71}), 1),
        cutOn(shaped("2 x 40", 4, {6, 50}, {2, 40}), 1),
        cutOn(shaped("13 x 13", 8, {14, 15}, {13, 13}), 1),
        // Rank 3, on the middle axis.
        cutOn(shaped("2 x 5 x 3", 8, {6, 9, 10}, {2, 5, 3}), 1, 5),
        cutOn(at(shaped("3 x 4 x 3 at dilation 1 x 2 x 1", 8, {6, 9, 10}, {3, 4, 3}), {1, 1, 1}, {1, 2, 1}), 1, 2),
        cutOn(at(shaped("3 x 4 x 3 at stride 1 x 2 x 1", 8, {6, 9, 10}, {3, 4, 3}), {1, 2, 1}, {1, 1, 1}), 1, 4),
        cutOn(shaped("7 x 7 x 7", 4, {8, 9, 10}, {7, 7, 7}), 1),
        cutOn(shaped("5 x 5 x 5", 8, {6, 8, 9}, {5, 5, 5}), 1),
        cutOn(shaped("3 x 9 x 9", 4, {5, 12, 12}, {3, 9, 9}), 1),
        // Rank 3, on the last axis.
        cutOn(shaped("2 x 3 x 5", 8, {6, 8, 10}, {2, 3, 5}), 2, 2),
        cutOn(at(shaped("3 x 3 x 6 at dilation 1 x 1 x 2", 8, {6, 8, 12}, {3, 3, 6}), {1, 1, 1}, {1, 1, 2}), 2, 3),
        cutOn(shaped("5 x 5 x 5", 8, {6, 8, 9}, {5, 5, 5}), 2),
    };
    {
        Case c = cutOn(shaped("3 x 5 without padding", 8, {9, 13}, {3, 5}), 1, 2);
        c.pre_padding = c.post_padding = {0, 0};
        cases.push_back(c);
        c = cutOn(shaped("3 x 5 padded 2 x 4 before", 8, {9, 13}, {3, 5}), 1, 2);
        c.pre_padding = {2, 4};
        c.post_padding = {0, 0};
        cases.push_back(c);
        c = cutOn(shaped("3 x 5, three of five batch items", 8, {10, 13}, {3, 5}), 1, 2);
        c.batch = 5;
        c.active = 3;
        cases.push_back(c);
        c = cutOn(shaped("3 x 5 on 6 channels", 6, {9, 13}, {3, 5}), 1, 3);
        c.max_packet_elements = 2;
        cases.push_back(c);
    }
    size_t index = 0;
    for (const Case& base : cases) {
        const bool strided = std::any_of(base.stride.begin(), base.stride.end(), [](uint32_t s) { return s != 1; });
        const DataType dtype = index % 3 == 0 ? DataType::BF16 : index % 3 == 1 ? DataType::FP32 : DataType::FP16;
        ++index;
        // The forward: the definition; the same bits on a second run and with lanes shorter than the walk.
        for (int epilogue : {2, 1}) {
            const Case c = typed(base, epilogue == 2 ? dtype : DataType::FP32, epilogue);
            const DirectConvNdForward held(specOf(filled(c)), 0);
            const std::vector<float> y = runCase(c, seed);
            EXPECT_EQ(differingBits(runCase(c, seed), y), 0U) << c.name;
            for (uint32_t steps : {1U, 3U}) {
                Case lanes = c;
                lanes.steps_per_lane = steps;
                lanes.name += ", lanes of " + std::to_string(steps);
                EXPECT_EQ(differingBits(runCase(lanes, seed), y), 0U) << lanes.name;
            }
            ++seed;
        }
        // The gradient of x, where it is one forward (strides of 1).
        if (!strided) {
            const Case c = typed(base, dtype, 0);
            const std::vector<float> dx = runInputGradient(c, seed, ForwardForm::Parts);
            EXPECT_EQ(differingBits(runInputGradient(c, seed, ForwardForm::Parts), dx), 0U) << c.name;
            ++seed;
        }
        // The gradients of the filter and the bias. With an activation: Z in parts on the axis, dZ's kernel the last,
        // and the sums by the rule, or in as many kernels where a count is set. Without: the sums alone.
        {
            Case c = typed(base, dtype == DataType::FP16 ? DataType::BF16 : dtype, 2);
            c.sum_parts = base.part_count;
            const GradientResult first = runGradient(c, seed);
            const GradientResult again = runGradient(c, seed);
            EXPECT_EQ(differingBits(again.dz, first.dz), 0U) << c.name;
            EXPECT_EQ(differingBits(again.dw, first.dw), 0U) << c.name;
            EXPECT_EQ(differingBits(again.dbias, first.dbias), 0U) << c.name;
            Case sets = c;
            sets.rows_per_set = 2;
            sets.steps_per_lane = 2;
            sets.name += ", two batch items a set and lanes of 2";
            EXPECT_EQ(differingBits(runGradient(sets, seed).dz, first.dz), 0U) << sets.name;
            ++seed;
            Case sums = typed(base, DataType::FP32, 1);
            sums.parts = false;
            sums.part_count = 0;
            sums.sum_parts = base.part_count;
            sums.name += ", the sums alone";
            (void)runGradient(sums, seed++);
        }
    }
    // By the rule: the kernels of the rule's cut, so the bits of that cut where a case sets it. Rank 3 on the middle
    // axis, a row of taps no thread holds on the last, and (2 x 40, whose rows threads hold) rank 2 on the first.
    struct ByRule {
        Case base;
        uint32_t axis;
    };
    for (const ByRule& by_rule : {ByRule{shaped("1 x 71", 4, {5, 80}, {1, 71}), 1}, ByRule{shaped("2 x 70", 4, {6, 80}, {2, 70}), 1},
                                  ByRule{shaped("2 x 40", 4, {6, 50}, {2, 40}), 0}, ByRule{shaped("7 x 7 x 7", 4, {8, 9, 10}, {7, 7, 7}), 1},
                                  ByRule{shaped("5 x 5 x 5", 8, {6, 8, 9}, {5, 5, 5}), 1}, ByRule{shaped("3 x 9 x 9", 4, {5, 12, 12}, {3, 9, 9}), 1}}) {
        for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
            Case forward = typed(by_rule.base, dtype, 2);
            forward.name += ", by the rule";
            const std::vector<ForwardSpec> parts = DirectConvNd::forwardParts(specOf(filled(forward)));
            ASSERT_GE(parts.size(), 2U) << forward.name;
            for (const ForwardSpec& part : parts) EXPECT_EQ(part.part_axis, by_rule.axis) << forward.name;
            EXPECT_EQ(differingBits(runCase(forward, seed), runCase(cutOn(typed(by_rule.base, dtype, 2), by_rule.axis), seed)), 0U) << forward.name;
            const Case dx = typed(by_rule.base, dtype, 0);
            EXPECT_EQ(differingBits(runInputGradient(dx, seed), runInputGradient(cutOn(dx, by_rule.axis), seed, ForwardForm::Parts)), 0U) << dx.name << ", by the rule";
            // The gradients: Z is the forward's sum (runGradient's reference has its parts' order), twice the same.
            const Case gradient = typed(by_rule.base, dtype, 2);
            const GradientResult once = runGradient(gradient, seed);
            const GradientResult again = runGradient(gradient, seed);
            EXPECT_EQ(differingBits(again.dz, once.dz), 0U) << gradient.name;
            EXPECT_EQ(differingBits(again.dw, once.dw), 0U) << gradient.name;
            EXPECT_EQ(differingBits(again.dbias, once.dbias), 0U) << gradient.name;
            ++seed;
        }
    }
}

// The gradient kernel's launch: the forward's rule for its lanes; then, with sums, several batch items a set where the
// launch has the rounds for it (DirectConvNdGradient::launchFor).
TEST(DirectConvNd, TheGradientLaunchTakesSeveralItemsASetWhereItHasRoundsToSpare) {
    REQUIRE_CUDA_DEVICE();
    for (const ForwardSpec& forward : {hostSpec(1024, {28, 28}, {7, 7}), hostSpec(1024, {28, 28}, {3, 3}), hostSpec(96, {56, 56}, {7, 7}),
                                       hostSpec(384, {28, 28}, {7, 7}), hostSpec(128, {8, 28, 28}, {3, 3, 3}), hostSpec(64, {8, 28, 28}, {3, 3, 3}),
                                       hostSpec(32, {28, 28}, {5, 5})}) {
        for (bool filter_gradient : {true, false}) {
            DirectConvNd::GradientSpec spec;
            spec.forward = forward;
            spec.forward.form.reset();
            spec.forward.epilogue = Epilogue::biasRelu(forward.input_dtype);
            spec.filter_gradient = filter_gradient;
            DirectConvNdGradient conv(spec, 0);
            const ForwardLayout& layout = conv.layout();
            const auto ceilOf = [](uint64_t a, uint64_t b) { return (a + b - 1) / b; };
            const uint64_t resident = conv.residentBlocks();
            for (uint64_t active : {1ULL, 4ULL, 8ULL, 32ULL, 100ULL, 1000ULL}) {
                // The lanes rule's launch at one item a set.
                conv.setRowsPerSet(1);
                const DirectConvNdGradient::Launch one = conv.launchFor(active);
                conv.setRowsPerSet(0);
                const DirectConvNdGradient::Launch launch = conv.launchFor(active);
                SCOPED_TRACE("C " + std::to_string(forward.channels) + ", " + std::to_string(forward.kernel[0]) + " taps, active " + std::to_string(active) +
                             ", " + std::to_string(one.lanes) + " lanes by the lanes rule, " + std::to_string(launch.rows_per_set) + " items a set");
                EXPECT_EQ(one.rows_per_set, 1U);
                EXPECT_EQ(one.grid_blocks, active * one.lanes * layout.blocks_per_lane);
                EXPECT_EQ(launch.lanes, (forward.output_size[0] + launch.steps_per_lane - 1) / launch.steps_per_lane);
                EXPECT_GE(launch.rows_per_set, 1U);
                EXPECT_LE(launch.rows_per_set, std::min<uint64_t>(active, DirectConvNd::kGradientMaxRowsPerSet));
                EXPECT_EQ(launch.grid_blocks, ceilOf(active, launch.rows_per_set) * launch.lanes * layout.blocks_per_lane);
                EXPECT_EQ(launch.sets == 0, !filter_gradient);
                // The most items a set, at some lanes a batch item, that keep the rounds times the items.
                const auto mostAt = [&](uint64_t lanes) {
                    const auto at = [&](uint64_t rows) { return ceilOf(ceilOf(active, rows) * lanes * layout.blocks_per_lane, resident) * rows; };
                    uint64_t most = 1;
                    for (uint64_t rows = 2; rows <= std::min<uint64_t>(active, DirectConvNd::kGradientMaxRowsPerSet); ++rows) {
                        if (at(rows) == at(1)) most = rows;
                    }
                    return most;
                };
                const uint64_t rounds = ceilOf(one.grid_blocks, resident);
                uint64_t rows = 1, lanes = one.lanes;
                if (filter_gradient) {
                    // One lane with two rounds, or several with five, which then take one lane: at one lane.
                    if ((one.lanes == 1 ? rounds >= 2 : rounds >= 5) && mostAt(1) >= 2) {
                        rows = mostAt(1);
                        lanes = 1;
                    }
                    // Several lanes with three rounds, where that gave nothing: at those lanes.
                    if (rows == 1 && one.lanes > 1 && rounds >= 3) rows = mostAt(one.lanes);
                }
                EXPECT_EQ(launch.rows_per_set, rows);
                EXPECT_EQ(launch.lanes, lanes);
                // Several items a set never take more rounds times items than one does.
                EXPECT_LE(ceilOf(launch.grid_blocks, resident) * launch.rows_per_set, std::max<uint64_t>(rounds, launch.rows_per_set));
            }
            // Set by hand: with the lanes rule's lanes, whatever they are; without sums there are no sets to set.
            conv.setRowsPerSet(3);
            EXPECT_EQ(conv.launchFor(8).rows_per_set, filter_gradient ? 3U : 1U);
            EXPECT_EQ(conv.launchFor(8).grid_blocks, (filter_gradient ? 3U : 8U) * conv.launchFor(8).lanes * layout.blocks_per_lane);
            EXPECT_EQ(conv.launchFor(2).rows_per_set, filter_gradient ? 2U : 1U);
            conv.setRowsPerSet(1U << 20);
            EXPECT_EQ(conv.launchFor(8).rows_per_set, filter_gradient ? 8U : 1U);
            EXPECT_EQ(conv.launchFor(8).grid_blocks, (filter_gradient ? 1U : 8U) * conv.launchFor(8).lanes * layout.blocks_per_lane);
            EXPECT_EQ(conv.launchFor(0).grid_blocks, 0U);
        }
    }
}

// The launch the class makes of the benchmark's shapes (the kernels compile; nothing is run).
TEST(DirectConvNd, TheLaunchCoversEveryBlock) {
    REQUIRE_CUDA_DEVICE();
    ForwardSpec windowed = hostSpec(96, {56, 56}, {7, 7});  // a set shape of thread: four outputs of one channel
    windowed.form = ForwardForm::Window;
    windowed.window_outputs = 4;
    windowed.max_packet_elements = 1;
    for (const ForwardSpec& spec : {hostSpec(144, {56, 56}, {3, 3}), hostSpec(384, {14, 14}, {7, 7}), hostSpec(64, {16, 56, 56}, {3, 3, 3}),
                                    hostSpec(32, {28, 28}, {5, 5}), windowed}) {
        DirectConvNdForward conv(spec, 0);
        const ForwardLayout& layout = conv.layout();
        for (uint64_t active : {1ULL, 4ULL, 32ULL}) {
            const DirectConvNdForward::Launch launch = conv.launchFor(active);
            EXPECT_GE(launch.steps_per_lane, 1U);
            EXPECT_EQ(launch.lanes, (spec.output_size[0] + launch.steps_per_lane - 1) / launch.steps_per_lane);
            EXPECT_EQ(launch.grid_blocks, active * launch.lanes * layout.blocks_per_lane);
            // The rule: no lanes of at least kMinLaneSteps steps have fewer rounds of the device times a lane's length.
            if (launch.lanes > 1) EXPECT_GE(launch.steps_per_lane, DirectConvNdForward::kMinLaneSteps);
            const auto cost = [&](uint64_t lanes) {
                const uint64_t steps = (spec.output_size[0] + lanes - 1) / lanes;
                const uint64_t blocks = active * layout.blocks_per_lane * ((spec.output_size[0] + steps - 1) / steps);
                return (blocks + conv.residentBlocks() - 1) / conv.residentBlocks() * (steps + layout.warm_rows);
            };
            for (uint64_t lanes = 1; lanes <= spec.output_size[0] / DirectConvNdForward::kMinLaneSteps; ++lanes) {
                EXPECT_LE(cost(launch.lanes), cost(lanes)) << "active " << active << ", " << lanes << " lanes";
            }
        }
        conv.setStepsPerLane(3);
        EXPECT_EQ(conv.launchFor(2).steps_per_lane, 3U);
        conv.setStepsPerLane(1U << 20);
        EXPECT_EQ(conv.launchFor(2).lanes, 1U);
        EXPECT_EQ(conv.launchFor(0).grid_blocks, 0U);
    }
}

// Rank 1 (Convolution1d's dense groups of several channels: DirectConvNdStage.h) is these kernels' rank 2 with a last
// axis of one position and one tap, the sequence the axis a thread walks: a thread takes in one position of its group
// a step and sums one output. The forward, the gradient of x (at a stride, one kernel of its classes) and the gradient
// kernel on such specs, against the definition.
TEST(DirectConvNd, ASequenceIsRankTwoWithALastAxisOfOnePosition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 3400;
    const auto sequence = [](const std::string& name, uint64_t channels, uint32_t cg, uint32_t m, uint64_t width, uint32_t taps) {
        Case c = shaped(name, channels, {width, 1}, {taps, 1});
        c.channels_per_group = cg;
        c.outputs_per_group = m;
        return c;
    };
    std::vector<Case> cases = {sequence("3 taps, 2 in 2 out", 64, 2, 2, 40, 3),   sequence("3 taps, 4 in 4 out", 64, 4, 4, 41, 3),
                               sequence("3 taps, 8 in 8 out", 64, 8, 8, 37, 3),   sequence("3 taps, 16 in 16 out", 32, 16, 16, 33, 3),
                               sequence("3 taps, 3 in 5 out", 40, 3, 5, 40, 3),   sequence("3 taps, 1 in 3 out", 48, 1, 3, 40, 3),
                               sequence("3 taps, 6 in 1 out", 16, 6, 1, 40, 3),   sequence("1 tap, 4 in 4 out", 64, 4, 4, 40, 1),
                               sequence("7 taps, 4 in 4 out", 32, 4, 4, 50, 7),   sequence("15 taps, 4 in 4 out", 32, 4, 4, 64, 15),
                               sequence("9 taps, 16 in 16 out", 16, 16, 16, 90, 9), sequence("31 taps, depthwise", 32, 1, 1, 64, 31)};
    Case strided = sequence("3 taps at stride 2, 4 in 2 out", 32, 4, 2, 41, 3);
    strided.stride = {2, 1};
    cases.push_back(strided);
    Case strided_wide = sequence("5 taps at stride 2, 8 in 8 out", 32, 8, 8, 40, 5);
    strided_wide.stride = {2, 1};
    cases.push_back(strided_wide);
    Case dilated = sequence("3 taps at dilation 3, 2 in 4 out", 32, 2, 4, 40, 3);
    dilated.dilation = {3, 1};
    cases.push_back(dilated);
    Case both = sequence("4 taps at stride 3 and dilation 2, 6 in 2 out", 24, 6, 2, 45, 4);
    both.stride = {3, 1};
    both.dilation = {2, 1};
    cases.push_back(both);
    Case causal = sequence("3 taps, causal, 4 in 4 out", 32, 4, 4, 40, 3);
    causal.pre_padding = {2, 0};
    causal.post_padding = {0, 0};
    cases.push_back(causal);
    Case valid = sequence("3 taps, no padding, 4 in 4 out", 32, 4, 4, 40, 3);
    valid.pre_padding = {0, 0};
    valid.post_padding = {0, 0};
    cases.push_back(valid);
    Case inactive = sequence("3 taps, 4 in 4 out, three of five batch items", 32, 4, 4, 40, 3);
    inactive.batch = 5;
    inactive.active = 3;
    cases.push_back(inactive);
    for (DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (Case c : cases) {
            c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
            c.name += std::string(" ") + (dtype == DataType::BF16 ? "bf16" : "fp32");
            (void)runCase(c, seed);
            (void)runInputGradient(c, seed);
            (void)runGradient(c, seed);
            ++seed;
        }
    }
    // The derivative at the result, as a layer's ReLU has it.
    Case at_result = sequence("3 taps, 4 in 4 out, the derivative at the result", 32, 4, 4, 40, 3);
    (void)runGradient(at_result, seed++, /*store_dz=*/true, /*filter_gradient=*/true, DataType::FP32, /*from_result=*/true);
}

// Packed ragged rows (ForwardSpec::ragged): a sequence's groups on [A, C] values with the device row offsets.
namespace {

struct RaggedCase {
    std::string name;
    std::vector<uint64_t> rows;  // each row's values
    uint64_t channels = 0;       // C_out
    uint32_t cg = 1, m = 1;      // a group's input and output channels
    uint32_t taps = 3, dilation = 1;
    std::optional<uint32_t> pre_padding;  // unset: the same padding's
    DataType offsets_dtype = DataType::UINT32;
};

// The ragged mixing layer's forward: the filter in the GEMM's layout [C_in, R * m], bias and ReLU.
ForwardSpec raggedSpec(const RaggedCase& c, DataType dtype) {
    ForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = dtype;
    spec.channels = c.channels;
    spec.channels_per_group = c.cg;
    spec.outputs_per_group = c.m;
    spec.input_size = spec.output_size = {1, 1};
    spec.kernel = {c.taps, 1};
    spec.stride = {1, 1};
    spec.dilation = {c.dilation, 1};
    spec.pre_padding = {c.pre_padding.value_or(c.dilation * (c.taps - 1) / 2), 0};
    spec.epilogue = Epilogue::biasRelu(dtype);
    spec.filter_transposed = true;
    spec.ragged = ForwardSpec::Ragged{c.offsets_dtype};
    return spec;
}

Tensor offsetsToGpu(const std::vector<uint64_t>& offsets, DataType dtype, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtype, {offsets.size()}));
    for (size_t i = 0; i < offsets.size(); ++i) {
        if (dtype == DataType::UINT64) {
            cpu.getMemPtr<uint64_t>()[i] = offsets[i];
        } else {
            cpu.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(offsets[i]);
        }
    }
    Tensor gpu(gpuPlacement, TensorDescriptor(dtype, {offsets.size()}));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

// The forward, the gradient of x and the gradient kernel of a ragged case on the device, against the definition; a
// lane length of the test's own gives the forward the bits the rule's does (a sum does not depend on where a lane
// cuts its row).
void runRaggedCase(const RaggedCase& c, DataType dtype, uint32_t seed) {
    SCOPED_TRACE(c.name + (dtype == DataType::BF16 ? " bf16" : " fp32"));
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    const ForwardSpec spec = raggedSpec(c, dtype);
    const uint64_t C = c.channels, cg = c.cg, m = c.m, C_in = C / m * cg, R = c.taps;
    const int64_t pre = spec.pre_padding[0], dilation = c.dilation;
    std::vector<uint64_t> offsets = {0};
    for (uint64_t values : c.rows) offsets.push_back(offsets.back() + values);
    const uint64_t A = offsets.back(), num_rows = c.rows.size();
    // Three values of capacity past the active ones: NaN in x, and what y and dX held before.
    constexpr uint64_t kSpare = 3;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> x((A + kSpare) * C_in), dz((A + kSpare) * C), filter(C_in * R * m), bias(C);
    for (uint64_t i = 0; i < x.size(); ++i) x[i] = i < A * C_in ? stored(dtype, uniform(rng)) : nan;
    for (uint64_t i = 0; i < dz.size(); ++i) dz[i] = i < A * C ? stored(dtype, uniform(rng)) : nan;
    for (float& value : filter) value = stored(dtype, uniform(rng));
    for (float& value : bias) value = stored(dtype, uniform(rng));
    const Tensor gpu_x = toGpu(dtype, {A + kSpare, C_in}, x, stream), gpu_dz = toGpu(dtype, {A + kSpare, C}, dz, stream);
    const Tensor gpu_filter = toGpu(dtype, {C_in, R * m}, filter, stream), gpu_bias = toGpu(dtype, {C}, bias, stream);
    const Tensor gpu_offsets = offsetsToGpu(offsets, c.offsets_dtype, stream);
    const float rtol = dtype == DataType::FP32 ? 2.0e-5F : 1.6e-2F;

    // The filter's element for output channel co, tap k and input ci of co's group: [C_in, R * m].
    const auto weight = [&](uint64_t co, uint64_t k, uint64_t ci) { return filter[((co / m) * cg + ci) * (R * m) + k * m + co % m]; };

    DirectConvNdForward forward(spec, 0);
    std::vector<float> first;
    for (uint32_t steps : {0U, 5U}) {
        forward.setStepsPerLane(steps);
        Tensor gpu_y = toGpu(dtype, {A + kSpare, C}, std::vector<float>((A + kSpare) * C, kUntouched), stream);
        Tensor partial;
        if (forward.partialElements(A) != 0) partial = Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, {forward.partialElements(A)}));
        const DirectConvNdForward::Launch launch = forward.launchFor(A);
        EXPECT_EQ(launch.grid_blocks, launch.lanes * forward.layout().blocks_per_lane);
        EXPECT_GE(static_cast<uint64_t>(launch.steps_per_lane) * launch.lanes, A);
        forward.runRagged(gpu_x, gpu_offsets, gpu_filter, {gpu_bias}, gpu_y, A, num_rows, stream, partial.isInitialized() ? &partial : nullptr);
        const std::vector<float> y = fromGpu(gpu_y, stream);
        if (steps != 0) {
            EXPECT_EQ(differingBits(y, first), 0U) << "lanes of " << steps << " values are not the rule's bits";
            continue;
        }
        first = y;
        uint64_t failures = 0;
        for (uint64_t row = 0; row < num_rows; ++row) {
            const int64_t begin = static_cast<int64_t>(offsets[row]), end = static_cast<int64_t>(offsets[row + 1]);
            for (int64_t t = begin; t < end; ++t) {
                for (uint64_t co = 0; co < C; ++co) {
                    double acc = bias[co], magnitude = std::fabs(bias[co]);
                    for (uint64_t k = 0; k < R; ++k) {
                        const int64_t u = t - pre + static_cast<int64_t>(k) * dilation;
                        if (u < begin || u >= end) continue;  // a tap outside t's row reads zero
                        for (uint64_t ci = 0; ci < cg; ++ci) {
                            const double term = static_cast<double>(weight(co, k, ci)) * x[static_cast<uint64_t>(u) * C_in + (co / m) * cg + ci];
                            acc += term;
                            magnitude += std::fabs(term);
                        }
                    }
                    const float want = stored(dtype, static_cast<float>(std::max(acc, 0.0)));
                    const float got = y[static_cast<uint64_t>(t) * C + co];
                    const float tolerance = 4.0e-6F * static_cast<float>(magnitude) + rtol * std::fabs(want) + 1.0e-30F;
                    if (!(std::fabs(got - want) <= tolerance) && failures++ < 8)
                        ADD_FAILURE() << "row " << row << " value " << t << " channel " << co << ": got " << got << ", want " << want;
                }
            }
        }
        EXPECT_EQ(failures, 0U);
        uint64_t written_past_active = 0;
        for (uint64_t i = A * C; i < y.size(); ++i) written_past_active += y[i] != kUntouched;
        EXPECT_EQ(written_past_active, 0U) << "the kernel wrote past the active values";
    }

    // The gradient of x: the forward's kernel on dZ, reading the same filter. Against the forward's definition
    // scattered: every term of every output adds its weight times dZ to the input it read.
    DirectConvNdInputGradient gradient(spec, 0);
    Tensor gpu_dx = toGpu(dtype, {A + kSpare, C_in}, std::vector<float>((A + kSpare) * C_in, kUntouched), stream);
    Tensor partial;
    if (gradient.partialElements(A) != 0) partial = Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, {gradient.partialElements(A)}));
    gradient.runRagged(gpu_dz, gpu_offsets, gpu_filter, gpu_dx, A, num_rows, stream, partial.isInitialized() ? &partial : nullptr);
    const std::vector<float> dx = fromGpu(gpu_dx, stream);
    std::vector<double> want_dx(A * C_in, 0.0), magnitude(A * C_in, 0.0);
    for (uint64_t row = 0; row < num_rows; ++row) {
        const int64_t begin = static_cast<int64_t>(offsets[row]), end = static_cast<int64_t>(offsets[row + 1]);
        for (int64_t t = begin; t < end; ++t) {
            for (uint64_t co = 0; co < C; ++co) {
                for (uint64_t k = 0; k < R; ++k) {
                    const int64_t u = t - pre + static_cast<int64_t>(k) * dilation;
                    if (u < begin || u >= end) continue;
                    for (uint64_t ci = 0; ci < cg; ++ci) {
                        const double term = static_cast<double>(weight(co, k, ci)) * dz[static_cast<uint64_t>(t) * C + co];
                        want_dx[static_cast<uint64_t>(u) * C_in + (co / m) * cg + ci] += term;
                        magnitude[static_cast<uint64_t>(u) * C_in + (co / m) * cg + ci] += std::fabs(term);
                    }
                }
            }
        }
    }
    uint64_t failures = 0;
    for (uint64_t i = 0; i < want_dx.size(); ++i) {
        const float want = stored(dtype, static_cast<float>(want_dx[i]));
        const float tolerance = 4.0e-6F * static_cast<float>(magnitude[i]) + rtol * std::fabs(want) + 1.0e-30F;
        if (!(std::fabs(dx[i] - want) <= tolerance) && failures++ < 8) ADD_FAILURE() << "dX element " << i << ": got " << dx[i] << ", want " << want;
    }
    EXPECT_EQ(failures, 0U);
    uint64_t written_past_active = 0;
    for (uint64_t i = A * C_in; i < dx.size(); ++i) written_past_active += dx[i] != kUntouched;
    EXPECT_EQ(written_past_active, 0U) << "the gradient of x wrote past the active values";

    // The gradient kernel: dZ = dY where Z > 0 (taken at Z, then at the forward's stored result), dW in the filter's
    // layout and dBias. Z in double: a Z too near zero to call is not judged. The sums are of the dZ the kernel stored.
    std::vector<double> z(A * C, 0.0), z_magnitude(A * C, 0.0);
    for (uint64_t row = 0; row < num_rows; ++row) {
        const int64_t begin = static_cast<int64_t>(offsets[row]), end = static_cast<int64_t>(offsets[row + 1]);
        for (int64_t t = begin; t < end; ++t) {
            for (uint64_t co = 0; co < C; ++co) {
                double acc = bias[co], magnitude_of = std::fabs(bias[co]);
                for (uint64_t k = 0; k < R; ++k) {
                    const int64_t u = t - pre + static_cast<int64_t>(k) * dilation;
                    if (u < begin || u >= end) continue;
                    for (uint64_t ci = 0; ci < cg; ++ci) {
                        const double term = static_cast<double>(weight(co, k, ci)) * x[static_cast<uint64_t>(u) * C_in + (co / m) * cg + ci];
                        acc += term;
                        magnitude_of += std::fabs(term);
                    }
                }
                z[static_cast<uint64_t>(t) * C + co] = acc;
                z_magnitude[static_cast<uint64_t>(t) * C + co] = magnitude_of;
            }
        }
    }
    const Tensor gpu_result = toGpu(dtype, {A + kSpare, C}, first, stream);  // the forward's y, as it was stored
    for (const bool from_result : {false, true}) {
        SCOPED_TRACE(from_result ? "the derivative at the result" : "the derivative at Z");
        DirectConvNd::GradientSpec gradient_spec;
        gradient_spec.forward = spec;
        gradient_spec.derivative_from_result = from_result;
        DirectConvNdGradient kernel(gradient_spec, 0);
        EXPECT_TRUE(kernel.storesDz());
        EXPECT_TRUE(kernel.biasGradient());
        EXPECT_EQ(kernel.readsResult(), from_result);
        const DirectConvNdGradient::Launch launch = kernel.launchFor(A);
        EXPECT_EQ(launch.rows_per_set, 1U);
        EXPECT_EQ(launch.sets, launch.lanes);
        EXPECT_EQ(launch.grid_blocks, launch.lanes * kernel.layout().blocks_per_lane);
        Tensor gpu_dz_out = toGpu(dtype, {A + kSpare, C}, std::vector<float>((A + kSpare) * C, kUntouched), stream);
        Tensor gpu_dw = toGpu(DataType::FP32, {C_in, R * m}, std::vector<float>(C_in * R * m, kUntouched), stream);
        Tensor gpu_dbias = toGpu(DataType::FP32, {C}, std::vector<float>(C, kUntouched), stream);
        Tensor scratch(gpuPlacement, TensorDescriptor(DataType::FP32, {std::max<uint64_t>(kernel.scratchElements(A), 1)}));
        // dY is the test's dz values: any gradient of y.
        kernel.runRagged(gpu_x, gpu_offsets, gpu_filter, {gpu_bias}, gpu_dz, gpu_dz_out, gpu_dw, gpu_dbias, scratch, A, num_rows, stream,
                         from_result ? &gpu_result : nullptr);
        const std::vector<float> got_dz = fromGpu(gpu_dz_out, stream), got_dw = fromGpu(gpu_dw, stream), got_dbias = fromGpu(gpu_dbias, stream);
        uint64_t dz_failures = 0, past = 0;
        for (uint64_t i = 0; i < A * C; ++i) {
            // At the result the derivative is the stored y's; at Z it is Z's, where Z is far enough from zero to call.
            const bool sure = from_result || std::fabs(z[i]) > 8.0e-6 * z_magnitude[i] + 1.0e-30;
            const bool on = from_result ? first[i] > 0.0F : z[i] > 0.0;
            const float want = on ? dz[i] : 0.0F;
            if (sure && got_dz[i] != want && dz_failures++ < 8) ADD_FAILURE() << "dZ element " << i << ": got " << got_dz[i] << ", want " << want;
        }
        for (uint64_t i = A * C; i < got_dz.size(); ++i) past += got_dz[i] != kUntouched;
        EXPECT_EQ(dz_failures, 0U);
        EXPECT_EQ(past, 0U) << "the gradient kernel wrote dZ past the active values";
        std::vector<double> want_dw(C_in * R * m, 0.0), dw_magnitude(C_in * R * m, 0.0), want_dbias(C, 0.0), dbias_magnitude(C, 0.0);
        for (uint64_t row = 0; row < num_rows; ++row) {
            const int64_t begin = static_cast<int64_t>(offsets[row]), end = static_cast<int64_t>(offsets[row + 1]);
            for (int64_t t = begin; t < end; ++t) {
                for (uint64_t co = 0; co < C; ++co) {
                    const double d = got_dz[static_cast<uint64_t>(t) * C + co];
                    want_dbias[co] += d;
                    dbias_magnitude[co] += std::fabs(d);
                    for (uint64_t k = 0; k < R; ++k) {
                        const int64_t u = t - pre + static_cast<int64_t>(k) * dilation;
                        if (u < begin || u >= end) continue;
                        for (uint64_t ci = 0; ci < cg; ++ci) {
                            // The filter's element, [C_in, R * m]: dW's is the same place.
                            const uint64_t at = ((co / m) * cg + ci) * (R * m) + k * m + co % m;
                            const double term = d * x[static_cast<uint64_t>(u) * C_in + (co / m) * cg + ci];
                            want_dw[at] += term;
                            dw_magnitude[at] += std::fabs(term);
                        }
                    }
                }
            }
        }
        uint64_t sum_failures = 0;
        for (uint64_t i = 0; i < want_dw.size(); ++i) {
            if (!(std::fabs(got_dw[i] - want_dw[i]) <= 2.0e-5 * dw_magnitude[i] + 1.0e-30) && sum_failures++ < 8)
                ADD_FAILURE() << "dW element " << i << ": got " << got_dw[i] << ", want " << want_dw[i];
        }
        for (uint64_t co = 0; co < C; ++co) {
            if (!(std::fabs(got_dbias[co] - want_dbias[co]) <= 2.0e-5 * dbias_magnitude[co] + 1.0e-30) && sum_failures++ < 8)
                ADD_FAILURE() << "dBias of channel " << co << ": got " << got_dbias[co] << ", want " << want_dbias[co];
        }
        EXPECT_EQ(sum_failures, 0U);
    }
}

}  // namespace

// What the generator makes of a ragged spec, and what it refuses (no device).
TEST(DirectConvNd, RaggedRowsAreTheWindowKernelOfASequenceOnItsOffsets) {
    const RaggedCase four{"3 taps, 4 in 4 out", {5, 0, 9}, 64, 4, 4};
    const ForwardSpec spec = raggedSpec(four, DataType::BF16);
    ASSERT_NO_THROW(DirectConvNd::validate(spec));
    const std::vector<ForwardSpec> kernels = DirectConvNd::forwardParts(spec);
    ASSERT_EQ(kernels.size(), 1U);
    const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(kernels.front());
    EXPECT_EQ(source.kernel_name, "thor_direct_convnd_ragged_forward");
    // A thread is an output channel with its group's four inputs at the filter's three rows, one output a step.
    EXPECT_EQ(source.layout.packet_elements, 1U);
    EXPECT_EQ(source.layout.input_elements, 4U);
    EXPECT_EQ(source.layout.window_outputs, 1U);
    EXPECT_EQ(source.layout.warm_rows, 3U);
    EXPECT_EQ(source.layout.lane_threads, 64U);
    // The offsets after x; the active values and the rows where a dense kernel has its batch items.
    EXPECT_NE(source.source.find("(const __nv_bfloat16* x, const unsigned int* offsets, const __nv_bfloat16* filter"), std::string::npos);
    EXPECT_NE(source.source.find("unsigned long long active_values, unsigned int num_rows, unsigned int steps_per_lane)"), std::string::npos);
    // Every load is under its row's ends, one compare with the row's length from the lane's first value, and the
    // walk's length is nowhere in the source.
    // (the window's three rows, the row the lane's second step takes in, and the row a step loads, written once for
    // each of the three places the oldest row can be)
    EXPECT_EQ(count(source.source, "if (static_cast<unsigned int>(row) - static_cast<unsigned int>(row_begin) < row_values)"), 7U);
    // A step's row of x is loaded two steps before its sums on ragged rows (the rule; one step by setting, as on
    // dense rows), and held as it was loaded for the step between.
    EXPECT_EQ(DirectConvNd::loadAhead(kernels.front()), 2U);
    EXPECT_EQ(DirectConvNd::loadAhead(ForwardSpec{}), 1U);
    EXPECT_EQ(count(source.source, "if (step_begin + 1 < step_end) {"), 1U);
    EXPECT_EQ(count(source.source, "if (step + 2 < step_end) {"), 3U);
    EXPECT_EQ(count(source.source, "const long long row = (step + 2) * STRIDE_0 - PRE_0 + 2LL;"), 3U);
    EXPECT_EQ(count(source.source, "q0_0_0 = n0_0_0;"), 3U);
    {
        ForwardSpec one = kernels.front();
        one.load_ahead = 1;
        const DirectConvNd::ForwardSource one_source = DirectConvNd::emitForward(one);
        EXPECT_EQ(count(one_source.source, "q0_0_0"), 0U);
        EXPECT_EQ(count(one_source.source, "const long long row = (step + 1) * STRIDE_0 - PRE_0 + 2LL;"), 3U);
        EXPECT_EQ(count(one_source.source, "if (static_cast<unsigned int>(row) - static_cast<unsigned int>(row_begin) < row_values)"), 6U);
        ForwardSpec three = kernels.front();
        three.load_ahead = 3;
        EXPECT_THROW(DirectConvNd::validate(three), std::invalid_argument);
    }
    EXPECT_EQ(count(source.source, "row >= 0"), 0U);
    EXPECT_EQ(count(source.source, "&& row <"), 0U);
    // A step is counted from the lane's first value, which is in the bases.
    EXPECT_NE(source.source.find("const long long x_base = lane_begin * PLANE_ELEMENTS + "), std::string::npos);
    EXPECT_NE(source.source.find("const long long y_base = lane_begin * Y_PLANE_ELEMENTS + "), std::string::npos);
    EXPECT_NE(source.source.find("for (long long step_begin = 0; step_begin < lane_values;) {"), std::string::npos);
    EXPECT_EQ(count(source.source, "IN_0"), 0U);
    EXPECT_EQ(count(source.source, "OUT_0"), 0U);
    EXPECT_EQ(count(source.source, "active_rows"), 0U);
    EXPECT_EQ(count(source.source, "__shared__"), 0U);
    // The GEMM's layout: input channel, tap, then the output of the group.
    EXPECT_NE(source.source.find("filter[(((c0 / GROUP_OUTPUTS) * GROUP_INPUTS + 3LL) * TAPS + 2LL) * GROUP_OUTPUTS + c0 % GROUP_OUTPUTS]"), std::string::npos);
    EXPECT_EQ(DirectConvNd::filterElements(spec), 64U * 3U * 4U);

    // The gradient of x: the same kernel on dZ, the rows kept, the filter read in its own order from its last tap.
    const ForwardSpec dx = DirectConvNd::inputGradientSpec(spec);
    EXPECT_TRUE(dx.ragged.has_value());
    EXPECT_FALSE(dx.filter_transposed);
    EXPECT_TRUE(dx.filter_flipped);
    EXPECT_EQ(DirectConvNd::filterElements(dx), DirectConvNd::filterElements(spec));
    const DirectConvNd::ForwardSource dx_source = DirectConvNd::emitForward(DirectConvNd::forwardParts(dx).front());
    EXPECT_NE(dx_source.source.find("filter[(c0 * TAPS + 2LL) * GROUP_INPUTS + 0LL]"), std::string::npos);
    // A dense forward's gradient of x reads the filter by input channel, as before.
    ForwardSpec dense = spec;
    dense.ragged.reset();
    dense.filter_transposed = false;
    dense.input_size = dense.output_size = {40, 1};
    EXPECT_TRUE(DirectConvNd::inputGradientSpec(dense).filter_transposed);

    // A filter no one thread holds is parts on the walk, each on the offsets.
    const std::vector<ForwardSpec> parts = DirectConvNd::forwardParts(raggedSpec({"9 taps, 16 in 16 out", {40}, 32, 16, 16, 9}, DataType::FP32));
    ASSERT_GE(parts.size(), 2U);
    for (const ForwardSpec& part : parts) {
        EXPECT_EQ(part.part_axis, 0U);
        const DirectConvNd::ForwardSource part_source = DirectConvNd::emitForward(part);
        EXPECT_EQ(part_source.kernel_name, "thor_direct_convnd_ragged_part");
        EXPECT_NE(part_source.source.find("const unsigned int* offsets"), std::string::npos);
    }

    // What ragged rows are not.
    const auto refused = [&](const std::function<void(ForwardSpec&)>& change) {
        ForwardSpec changed = spec;
        change(changed);
        EXPECT_THROW(DirectConvNd::validate(changed), std::invalid_argument);
    };
    refused([](ForwardSpec& s) { s.channels_per_group = s.outputs_per_group = 1; s.filter_transposed = false; });  // depthwise: DirectConv1d's
    refused([](ForwardSpec& s) { s.stride = {2, 1}; });
    refused([](ForwardSpec& s) { s.input_size = s.output_size = {40, 1}; });
    refused([](ForwardSpec& s) { s.kernel = {3, 3}; });
    refused([](ForwardSpec& s) { s.ragged->offsets_dtype = DataType::INT32; });
    refused([](ForwardSpec& s) { s.dilation = {1U << 27, 1}; s.pre_padding = {1U << 27, 0}; });  // a reach a thread does not count in 32 bits
    refused([](ForwardSpec& s) { s.input_size = s.output_size = {1, 1, 1}; s.kernel = {3, 1, 1}; s.stride = s.dilation = {1, 1, 1}; s.pre_padding = {1, 0, 0}; });

    // The gradient kernel: the same walk with dY, a thread's sums of its lane (every row of it) one set, and a finish
    // that writes dW as the forward reads its filter, by input channel.
    DirectConvNd::GradientSpec gradient;
    gradient.forward = spec;
    ASSERT_NO_THROW(DirectConvNd::validate(gradient));
    const std::vector<DirectConvNd::GradientSpec> gradient_kernels = DirectConvNd::gradientParts(gradient);
    ASSERT_EQ(gradient_kernels.size(), 1U);
    const DirectConvNd::GradientSource gradient_source = DirectConvNd::emitGradient(gradient_kernels.front());
    EXPECT_EQ(gradient_source.kernel_name, "thor_direct_convnd_ragged_gradient");
    EXPECT_EQ(gradient_source.sets_per_lane, 1U);
    EXPECT_EQ(gradient_source.sums, 12U);  // three taps of the group's four inputs
    EXPECT_TRUE(gradient_source.bias_gradient);
    EXPECT_TRUE(gradient_source.stores_dz);
    EXPECT_NE(gradient_source.source.find("(const __nv_bfloat16* x, const unsigned int* offsets, const __nv_bfloat16* filter"), std::string::npos);
    EXPECT_NE(gradient_source.source.find("float* sums, unsigned long long active_values, unsigned int num_rows, unsigned int steps_per_lane)"),
              std::string::npos);
    EXPECT_EQ(count(gradient_source.source, "rows_per_set"), 0U);  // a dense kernel's: batch items a set
    EXPECT_EQ(count(gradient_source.source, "active_rows"), 0U);
    EXPECT_EQ(count(gradient_source.source, "if (static_cast<unsigned int>(row) - static_cast<unsigned int>(row_begin) < row_values)"), 7U);
    EXPECT_EQ(count(gradient_source.source, "q0_0_0 = n0_0_0;"), 3U);  // x's rows two steps ahead, as the forward's
    EXPECT_EQ(count(gradient_source.source, "sums[(set * (TAPS * GROUP_INPUTS + 1) + "), 13U);  // stored once, after the lane's rows
    EXPECT_NE(gradient_source.finish_source.find("dw[((c / GROUP_OUTPUTS) * GROUP_INPUTS + place % GROUP_INPUTS) * (TAPS / GROUP_INPUTS * GROUP_OUTPUTS) + "
                                                 "(place / GROUP_INPUTS) * GROUP_OUTPUTS + c % GROUP_OUTPUTS]"),
              std::string::npos);
    // A dense gradient's finish writes the filter by output channel, as before.
    DirectConvNd::GradientSpec dense_gradient;
    dense_gradient.forward = dense;
    const DirectConvNd::GradientSource dense_source = DirectConvNd::emitGradient(DirectConvNd::gradientParts(dense_gradient).front());
    EXPECT_NE(dense_source.finish_source.find("dw[c * TAPS + k]"), std::string::npos);
    EXPECT_EQ(count(dense_source.finish_source, "GROUP_INPUTS"), 0U);
    EXPECT_NE(dense_source.source.find("unsigned int rows_per_set"), std::string::npos);

    // A filter no thread holds with its sums: Z in parts and the sums in parts, each kernel on the offsets, each finish
    // writing its taps of the filter by input channel.
    DirectConvNd::GradientSpec wide;
    wide.forward = raggedSpec({"9 taps, 16 in 16 out", {40}, 32, 16, 16, 9}, DataType::FP32);
    EXPECT_GE(DirectConvNd::gradientZParts(wide).size(), 1U);
    const std::vector<DirectConvNd::GradientSpec> wide_kernels = DirectConvNd::gradientParts(wide);
    ASSERT_GE(wide_kernels.size(), 3U);
    uint32_t finishes = 0;
    for (const DirectConvNd::GradientSpec& kernel : wide_kernels) {
        const DirectConvNd::GradientSource kernel_source = DirectConvNd::emitGradient(kernel);
        EXPECT_NE(kernel_source.source.find("const unsigned int* offsets"), std::string::npos);
        EXPECT_EQ(count(kernel_source.source, "rows_per_set"), 0U);
        if (!kernel.filter_gradient) continue;
        ++finishes;
        EXPECT_NE(kernel_source.finish_source.find("* (FILTER_TAPS / GROUP_INPUTS * GROUP_OUTPUTS) + (place / GROUP_INPUTS) * GROUP_OUTPUTS + c % GROUP_OUTPUTS]"),
                  std::string::npos);
    }
    EXPECT_GE(finishes, 2U);
}

// The rule for a step's loads on dense rows (DirectConvNdSource.h, "A step's loads"; no device): two steps ahead for
// a sequence of groups of several channels at stride 1, as on ragged rows, and one step for every other spec, whose
// text is as it was. The gradient of x of such a sequence is one too, and the gradient kernel walks as its forward.
TEST(DirectConvNd, ASequenceOfGroupsLoadsItsRowsTwoStepsAhead) {
    const auto grouped = [](uint32_t cg, uint32_t m, std::vector<uint64_t> size, std::vector<uint32_t> kernel, std::vector<uint32_t> stride = {}) {
        Case c;
        c.input_dtype = c.filter_dtype = c.output_dtype = DataType::BF16;
        c.channels = 64;
        c.channels_per_group = cg;
        c.outputs_per_group = m;
        c.input_size = std::move(size);
        c.kernel = std::move(kernel);
        if (!stride.empty()) c.stride = std::move(stride);
        return specOf(filled(c));
    };
    const ForwardSpec sequence = grouped(4, 4, {40, 1}, {3, 1});
    EXPECT_EQ(DirectConvNd::loadAhead(sequence), 2U);
    EXPECT_EQ(DirectConvNd::loadAhead(grouped(16, 16, {40, 1}, {7, 1})), 2U);
    EXPECT_EQ(DirectConvNd::loadAhead(grouped(2, 8, {40, 1}, {3, 1})), 2U);
    EXPECT_EQ(DirectConvNd::loadAhead(DirectConvNd::inputGradientSpec(sequence)), 2U);
    // Not a sequence of groups at stride 1: depthwise, a stride on the walk, a second axis, rank 3.
    EXPECT_EQ(DirectConvNd::loadAhead(grouped(1, 1, {40, 1}, {3, 1})), 1U);
    EXPECT_EQ(DirectConvNd::loadAhead(grouped(4, 4, {41, 1}, {3, 1}, {2, 1})), 1U);
    EXPECT_EQ(DirectConvNd::loadAhead(grouped(4, 4, {14, 14}, {3, 3})), 1U);
    EXPECT_EQ(DirectConvNd::loadAhead(grouped(4, 4, {1, 40}, {1, 3})), 1U);
    EXPECT_EQ(DirectConvNd::loadAhead(grouped(4, 4, {6, 9, 9}, {3, 3, 3})), 1U);
    // A setting is the setting's.
    ForwardSpec one = sequence;
    one.load_ahead = 1;
    EXPECT_EQ(DirectConvNd::loadAhead(one), 1U);

    // The text: a row as it was loaded is held for the step between (q), and the row loaded is the step after next's.
    const DirectConvNd::ForwardSource two_steps = DirectConvNd::emitForward(sequence);
    const DirectConvNd::ForwardSource one_step = DirectConvNd::emitForward(one);
    EXPECT_EQ(count(two_steps.source, "if (step_begin + 1 < step_end) {"), 1U);
    EXPECT_EQ(count(two_steps.source, "if (step + 2 < step_end) {"), 3U);
    EXPECT_EQ(count(two_steps.source, "q0_0_0 = n0_0_0;"), 3U);
    EXPECT_EQ(count(one_step.source, "q0_0_0"), 0U);
    EXPECT_EQ(count(one_step.source, "if (step + 2 < step_end) {"), 0U);
    // The same layout either way: the loads are the text's, not the window's.
    EXPECT_EQ(DirectConvNd::forwardLayout(sequence).window_outputs, DirectConvNd::forwardLayout(one).window_outputs);
    EXPECT_EQ(DirectConvNd::forwardLayout(sequence).lane_threads, DirectConvNd::forwardLayout(one).lane_threads);
    // A depthwise sequence and a rank-2 filter of groups: no row held.
    EXPECT_EQ(count(DirectConvNd::emitForward(grouped(1, 1, {40, 1}, {3, 1})).source, "q0_0_0"), 0U);
    EXPECT_EQ(count(DirectConvNd::emitForward(grouped(4, 4, {14, 14}, {3, 3})).source, "q0_0_0"), 0U);
}

TEST(DirectConvNd, RaggedRowsOfGroupsMatchTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    const std::vector<uint64_t> mixed = {5, 0, 1, 9, 0, 0, 3, 140, 2, 1, 1, 6, 77};  // rows of no values, of one, of many
    const std::vector<uint64_t> edges = {0, 0, 23, 1, 0};                            // the first and the last rows hold no values
    std::vector<uint64_t> uniform_rows(16, 50);
    std::vector<RaggedCase> cases = {
        {"3 taps, 4 in 4 out", mixed, 64, 4, 4},
        {"3 taps, 2 in 2 out", mixed, 64, 2, 2},
        {"3 taps, 8 in 8 out", mixed, 64, 8, 8},
        {"3 taps, 16 in 16 out", mixed, 32, 16, 16},
        {"3 taps, 3 in 5 out", mixed, 40, 3, 5},
        {"3 taps, 1 in 3 out", mixed, 48, 1, 3},
        {"3 taps, 6 in 1 out", mixed, 16, 6, 1},
        {"1 tap, 4 in 4 out", mixed, 64, 4, 4, 1},
        {"7 taps, 4 in 4 out", mixed, 32, 4, 4, 7},
        {"15 taps, 4 in 4 out", mixed, 32, 4, 4, 15},
        {"9 taps, 16 in 16 out, in parts", mixed, 32, 16, 16, 9},
        {"3 taps at dilation 3, 2 in 4 out", mixed, 32, 2, 4, 3, 3},
        {"3 taps at dilation 8, 16 in 16 out, a kernel a tap", mixed, 32, 16, 16, 3, 8},
        {"3 taps, causal, 4 in 4 out", mixed, 32, 4, 4, 3, 1, 2U},
        {"3 taps, nothing before a row, 4 in 4 out", mixed, 32, 4, 4, 3, 1, 0U},
        {"3 taps, 4 in 4 out, rows of no values at the ends", edges, 32, 4, 4},
        {"3 taps, 4 in 4 out, one row", {300}, 32, 4, 4},
        {"3 taps, 4 in 4 out, every row one value", std::vector<uint64_t>(40, 1), 32, 4, 4},
        {"3 taps, 4 in 4 out, sixteen rows alike", uniform_rows, 512, 4, 4},
        {"3 taps, 4 in 4 out, 64-bit offsets", mixed, 32, 4, 4, 3, 1, std::nullopt, DataType::UINT64},
    };
    uint32_t seed = 4300;
    for (DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (const RaggedCase& c : cases) runRaggedCase(c, dtype, seed++);
    }
}

// The register trim (DirectConv1d.h; the kernels on ragged rows): a kernel linked a second time with fewer registers is
// the kernel's only where the device holds more blocks of it and it took no stack to speak of, and it is the same
// arithmetic, so the same bits. Which kernels it takes is the device's and the compiler's to say: what holds whichever
// they are is checked, at the longest reach, which tries the most. A kernel on dense rows is not trimmed: it is the
// same module whatever the setting.
TEST(DirectConvNd, ARegisterTrimKeepsAKernelsBitsAndOnlyGainsBlocks) {
    REQUIRE_CUDA_DEVICE();
    const std::vector<uint64_t> rows = {5, 0, 1, 9, 0, 0, 3, 140, 2, 1, 1, 6, 77};
    const std::vector<RaggedCase> cases = {
        {"3 taps, 4 in 4 out", rows, 64, 4, 4},
        {"3 taps, 8 in 8 out", rows, 64, 8, 8},
        {"3 taps, 16 in 16 out", rows, 32, 16, 16},
        {"7 taps, 4 in 4 out", rows, 32, 4, 4, 7},
        {"9 taps, 16 in 16 out, in parts", rows, 32, 16, 16, 9},
    };
    constexpr uint32_t kReach = kDirectConvRegisterTrimMaxReach;
    uint32_t seed = 4400, trimmed = 0;
    for (DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (const RaggedCase& c : cases) {
            SCOPED_TRACE(c.name + (dtype == DataType::BF16 ? " bf16" : " fp32"));
            Stream stream(0);
            std::mt19937 rng(seed++);
            std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
            const ForwardSpec spec = raggedSpec(c, dtype);
            const uint64_t C = c.channels, C_in = C / c.m * c.cg, R = c.taps;
            std::vector<uint64_t> offsets = {0};
            for (uint64_t values : c.rows) offsets.push_back(offsets.back() + values);
            const uint64_t A = offsets.back(), num_rows = c.rows.size();
            std::vector<float> x(A * C_in), filter(C_in * R * c.m), bias(C);
            for (float& value : x) value = stored(dtype, uniform(rng));
            for (float& value : filter) value = stored(dtype, uniform(rng));
            for (float& value : bias) value = stored(dtype, uniform(rng));
            const Tensor gpu_x = toGpu(dtype, {A, C_in}, x, stream), gpu_filter = toGpu(dtype, {C_in, R * c.m}, filter, stream);
            const Tensor gpu_bias = toGpu(dtype, {C}, bias, stream), gpu_offsets = offsetsToGpu(offsets, c.offsets_dtype, stream);

            const auto run = [&](const DirectConvNdForward& forward) {
                Tensor gpu_y = toGpu(dtype, {A, C}, std::vector<float>(A * C, kUntouched), stream);
                Tensor partial;
                if (forward.partialElements(A) != 0) partial = Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, {forward.partialElements(A)}));
                forward.runRagged(gpu_x, gpu_offsets, gpu_filter, {gpu_bias}, gpu_y, A, num_rows, stream, partial.isInitialized() ? &partial : nullptr);
                return fromGpu(gpu_y, stream);
            };
            // The setting is part of what a module is: neither object has the other's.
            std::unique_ptr<DirectConvNdForward> plain, trimming;
            {
                const ScopedDirectConvRegisterTrimForTests off(0);
                plain = std::make_unique<DirectConvNdForward>(spec, 0);
            }
            {
                const ScopedDirectConvRegisterTrimForTests on(kReach);
                trimming = std::make_unique<DirectConvNdForward>(spec, 0);
            }
            const uint32_t registers = plain->registersPerThread(), after = trimming->registersPerThread();
            EXPECT_EQ(plain->untrimmedRegistersPerThread(), 0U);
            if (trimming->untrimmedRegistersPerThread() != 0) {
                // Kept: it holds fewer registers than the first link's, and the device holds more blocks of it.
                ++trimmed;
                EXPECT_EQ(trimming->untrimmedRegistersPerThread(), registers);
                EXPECT_LT(after, registers);
                EXPECT_GT(trimming->blocksPerSm(), plain->blocksPerSm());
                EXPECT_LE(trimming->localBytesPerThread(), plain->localBytesPerThread() + kDirectConvRegisterTrimStackBytes);
            } else {
                EXPECT_EQ(after, registers);
                EXPECT_EQ(trimming->blocksPerSm(), plain->blocksPerSm());
            }
            EXPECT_EQ(differingBits(run(*plain), run(*trimming)), 0U);
        }
    }
    std::printf("register trim: of 10 forwards, the kernel that stores y was trimmed in %u\n", trimmed);

    const ForwardSpec dense = hostSpec(16, {8, 8}, {3, 3});
    std::unique_ptr<DirectConvNdForward> dense_off, dense_on;
    {
        const ScopedDirectConvRegisterTrimForTests off(0);
        dense_off = std::make_unique<DirectConvNdForward>(dense, 0);
    }
    {
        const ScopedDirectConvRegisterTrimForTests on(kReach);
        dense_on = std::make_unique<DirectConvNdForward>(dense, 0);
    }
    EXPECT_EQ(dense_on->kernelFunction(), dense_off->kernelFunction());
    EXPECT_EQ(dense_on->untrimmedRegistersPerThread(), 0U);
}

namespace {

// Dense shapes whose forwards keep their sums in the tests below, every tensor of dtype, with a bias and ReLU: a
// sequence as the kernels take one ([W, 1]) at 7 taps and 16 a group (the dense layer of
// plans/Thor_Convolution_Performance_Log114: its forward is two kernels), 3 x 3 depthwise (one kernel) and 5 x 5 x 5
// depthwise (parts on an inner axis).
struct KeptSumsShape {
    const char* name;
    Case shape;
    bool in_parts;
};
std::vector<KeptSumsShape> keptSumsShapes(DataType dtype) {
    const auto of = [&](Case c) {
        c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
        c.batch = 3;
        c.active = 2;
        return filled(c);
    };
    Case sequence = shaped("a sequence, 7 taps at 16 a group", 32, {50, 1}, {7, 1});
    sequence.channels_per_group = 16;
    sequence.outputs_per_group = 16;
    return {
        {"a sequence, 7 taps at 16 a group", of(sequence), true},
        {"3 x 3 depthwise", of(shaped("3 x 3 depthwise", 16, {8, 9}, {3, 3})), false},
        {"5 x 5 x 5 depthwise", of(shaped("5 x 5 x 5 depthwise", 8, {6, 8, 9}, {5, 5, 5})), true},
    };
}

}  // namespace

// The sums a forward keeps for its backward (ForwardSpec::kept_sums) on dense rows, without a device: the kernel that
// stores y has their tensor after y (and after a part's partial sums) and stores them where it stores y, with the
// thread's shape and values the forward's own; the kernels before it of a filter in parts are the forward's, the same
// source. A lattice and a gradient's forward keep none, and the gradient of x's kernels have none. Whether a backward
// reads them is the dtypes' rule.
TEST(DirectConvNd, ADenseForwardKeepsItsSumsInTheKernelThatStoresY) {
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (const KeptSumsShape& shape : keptSumsShapes(dtype)) {
            SCOPED_TRACE(std::string(shape.name) + " " + TensorDescriptor::getElementTypeName(dtype));
            const ForwardSpec plain = specOf(shape.shape);
            ForwardSpec kept = plain;
            kept.kept_sums = dtype;
            EXPECT_NO_THROW(DirectConvNd::validate(kept));
            const std::vector<ForwardSpec> plain_parts = DirectConvNd::forwardParts(plain), kept_parts = DirectConvNd::forwardParts(kept);
            ASSERT_EQ(kept_parts.size(), plain_parts.size());
            EXPECT_EQ(kept_parts.size() > 1, shape.in_parts);
            for (size_t i = 0; i < kept_parts.size(); ++i) {
                const bool last = i + 1 == kept_parts.size();
                const DirectConvNd::ForwardSource with = DirectConvNd::emitForward(kept_parts[i]), without = DirectConvNd::emitForward(plain_parts[i]);
                EXPECT_EQ(with.keeps_sums, last);
                EXPECT_FALSE(without.keeps_sums);
                EXPECT_EQ(with.kept_sums_packet_bytes, last ? with.layout.packet_elements * (dtype == DataType::FP32 ? 4U : 2U) : 0U);
                EXPECT_EQ(with.source.find("* kept_sums,") != std::string::npos, last);
                EXPECT_EQ(without.source.find("kept_sums"), std::string::npos);
                // Every launch of it stores them: no test of the pointer in the kernel.
                EXPECT_EQ(with.source.find("kept_sums != nullptr"), std::string::npos);
                if (!last) EXPECT_EQ(with.source, without.source);
                // One more store an output and no other work.
                EXPECT_EQ(with.kernel_name, without.kernel_name);
                EXPECT_EQ(with.layout.window_outputs, without.layout.window_outputs);
                EXPECT_EQ(with.layout.window_values, without.layout.window_values);
                EXPECT_EQ(with.layout.block_threads, without.layout.block_threads);
                EXPECT_EQ(with.reads_partial, without.reads_partial);
                EXPECT_EQ(with.writes_partial, without.writes_partial);
            }
            EXPECT_EQ(DirectConvNdForward::partialElementsOf(kept, 3), DirectConvNdForward::partialElementsOf(plain, 3));

            DirectConvNd::GradientSpec gradient;
            gradient.forward = kept;
            gradient.filter_gradient = true;
            gradient.filter_gradient_dtype = dtype;
            EXPECT_THROW(DirectConvNd::validate(gradient), std::invalid_argument);
            for (const ForwardSpec& dx : DirectConvNd::inputGradientSpecs(kept)) EXPECT_FALSE(dx.kept_sums.has_value());
            ForwardSpec bad_dtype = kept;
            bad_dtype.kept_sums = DataType::UINT32;
            EXPECT_THROW(DirectConvNd::validate(bad_dtype), std::invalid_argument);
        }
    }
    // A lattice's kernels (the gradient of x at a stride) store several windows' outputs: no forward's sums.
    Case strided = shaped("3 x 3 at stride 2", 16, {9, 9}, {3, 3});
    strided.stride = {2, 2};
    size_t lattices = 0;
    for (ForwardSpec dx : DirectConvNd::inputGradientSpecs(specOf(filled(strided)))) {
        if (!dx.lattice.has_value()) continue;
        ++lattices;
        EXPECT_NO_THROW(DirectConvNd::validate(dx));
        dx.kept_sums = dx.output_dtype;
        EXPECT_THROW(DirectConvNd::validate(dx), std::invalid_argument);
    }
    EXPECT_GT(lattices, 0U);

    // Read where the kept dtype keeps the precision of both tensors the sums are of (the owner's rule of 19 Dec).
    using DirectConvNd::keptSumsAreRead;
    EXPECT_TRUE(keptSumsAreRead(DataType::BF16, DataType::BF16, DataType::BF16));
    EXPECT_TRUE(keptSumsAreRead(DataType::FP16, DataType::FP16, DataType::FP16));
    EXPECT_TRUE(keptSumsAreRead(DataType::FP32, DataType::FP32, DataType::FP32));
    EXPECT_TRUE(keptSumsAreRead(DataType::FP32, DataType::BF16, DataType::FP16));
    EXPECT_TRUE(keptSumsAreRead(DataType::FP16, DataType::BF16, DataType::BF16));
    EXPECT_FALSE(keptSumsAreRead(DataType::BF16, DataType::FP32, DataType::FP32));
    EXPECT_FALSE(keptSumsAreRead(DataType::BF16, DataType::BF16, DataType::FP32));
    EXPECT_FALSE(keptSumsAreRead(DataType::BF16, DataType::FP16, DataType::BF16));
    EXPECT_FALSE(keptSumsAreRead(DataType::FP16, DataType::FP32, DataType::FP16));
    EXPECT_FALSE(keptSumsAreRead(DataType::UINT32, DataType::BF16, DataType::BF16));
}

// The same on a device: beside a y that is the bits of the forward's without them, the sums are the forward's with no
// epilogue, in the kept dtype (bit for bit where that forward cuts its filter as this one does: the chains of a group
// are added where a part ends); of an inactive batch item neither is written; and the sums' tensor is given exactly
// where the spec keeps them.
TEST(DirectConvNd, ADenseForwardsKeptSumsAreItsSumsBesideTheSameY) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(23202);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (const KeptSumsShape& shape : keptSumsShapes(dtype)) {
            SCOPED_TRACE(std::string(shape.name) + " " + TensorDescriptor::getElementTypeName(dtype));
            const Case& c = shape.shape;
            const ForwardSpec plain = specOf(c);
            ForwardSpec kept = plain, sums = plain;
            kept.kept_sums = dtype;
            sums.epilogue = Epilogue::none();
            const uint64_t C = c.channels, C_in = DirectConvNd::inputChannels(plain);
            const uint64_t in_positions = product(c.input_size), out_positions = product(outputSize(c));
            uint64_t taps = 1;
            for (uint32_t k : c.kernel) taps *= k;
            std::vector<float> x(c.batch * in_positions * C_in), filter(C * taps * c.channels_per_group), bias(C);
            for (float& value : x) value = stored(dtype, uniform(rng));
            for (float& value : filter) value = stored(dtype, uniform(rng));
            for (float& value : bias) value = stored(dtype, uniform(rng));
            const Tensor gpu_x = toGpu(dtype, {c.batch, in_positions, C_in}, x, stream);
            const Tensor gpu_filter = toGpu(dtype, {C, taps, c.channels_per_group}, filter, stream);
            const Tensor gpu_bias = toGpu(dtype, {C}, bias, stream);
            const std::vector<float> untouched(c.batch * out_positions * C, kUntouched);

            const auto run = [&](const DirectConvNdForward& forward, const std::vector<Tensor>& operands, Tensor* kept_sums) {
                Tensor gpu_y = toGpu(dtype, {c.batch, out_positions, C}, untouched, stream);
                Tensor partial;
                if (forward.partialElements(c.active) != 0)
                    partial = Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, {forward.partialElements(c.active)}));
                forward.run(gpu_x, gpu_filter, operands, gpu_y, c.active, stream, partial.isInitialized() ? &partial : nullptr, kept_sums);
                stream.synchronize();
                return fromGpu(gpu_y, stream);
            };
            const DirectConvNdForward without(plain, 0), with(kept, 0), alone(sums, 0);
            EXPECT_NE(with.kernelFunction(), without.kernelFunction());
            EXPECT_EQ(with.earlierParts().size(), without.earlierParts().size());
            EXPECT_EQ(with.partialElements(c.active), without.partialElements(c.active));
            std::printf("kept sums, %s %s: registers %u for %u, blocks an SM %u for %u\n", shape.name, TensorDescriptor::getElementTypeName(dtype).c_str(),
                        with.registersPerThread(), without.registersPerThread(), with.blocksPerSm(), without.blocksPerSm());

            Tensor gpu_kept = toGpu(dtype, {c.batch, out_positions, C}, untouched, stream);
            const std::vector<float> y_without = run(without, {gpu_bias}, nullptr);
            const std::vector<float> y_with = run(with, {gpu_bias}, &gpu_kept);
            const std::vector<float> y_alone = run(alone, {}, nullptr);
            const std::vector<float> kept_values = fromGpu(gpu_kept, stream);
            EXPECT_EQ(differingBits(y_with, y_without), 0U);

            // The forward without an epilogue cuts its filter as this one does where they have as many kernels of as
            // many taps: then the sums are its y's bits.
            const std::vector<ForwardSpec> kept_parts = DirectConvNd::forwardParts(kept), sums_parts = DirectConvNd::forwardParts(sums);
            bool same_cut = kept_parts.size() == sums_parts.size();
            for (size_t i = 0; same_cut && i < kept_parts.size(); ++i) {
                same_cut = kept_parts[i].part_taps == sums_parts[i].part_taps && kept_parts[i].first_part_tap == sums_parts[i].first_part_tap &&
                           kept_parts[i].part_axis == sums_parts[i].part_axis;
            }
            ASSERT_EQ(kept_values.size(), y_alone.size());
            const uint64_t active_elements = c.active * out_positions * C;
            uint64_t different = 0, far = 0, written_past_active = 0;
            for (uint64_t i = 0; i < kept_values.size(); ++i) {
                if (i >= active_elements) {
                    written_past_active += kept_values[i] != kUntouched;
                    continue;
                }
                different += std::memcmp(&kept_values[i], &y_alone[i], sizeof(float)) != 0;
                far += !(std::fabs(kept_values[i] - y_alone[i]) <= (dtype == DataType::FP32 ? 2.0e-5F : 1.6e-2F) * std::max(1.0F, std::fabs(y_alone[i])));
            }
            EXPECT_EQ(far, 0U);
            if (same_cut) EXPECT_EQ(different, 0U);
            EXPECT_EQ(written_past_active, 0U) << "the kernel wrote kept sums past the active batch items";

            // The tensor is the spec's: given where it keeps the sums, and only there.
            Tensor gpu_y = toGpu(dtype, {c.batch, out_positions, C}, untouched, stream);
            Tensor partial;
            if (with.partialElements(c.active) != 0) partial = Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, {with.partialElements(c.active)}));
            Tensor* const partial_or_null = partial.isInitialized() ? &partial : nullptr;
            EXPECT_THROW(with.run(gpu_x, gpu_filter, {gpu_bias}, gpu_y, c.active, stream, partial_or_null, nullptr), std::invalid_argument);
            EXPECT_THROW(without.run(gpu_x, gpu_filter, {gpu_bias}, gpu_y, c.active, stream, partial_or_null, &gpu_kept), std::invalid_argument);
            Tensor wrong_dtype = Tensor(gpuPlacement, TensorDescriptor(dtype == DataType::FP32 ? DataType::BF16 : DataType::FP32, {c.batch, out_positions, C}));
            EXPECT_THROW(with.run(gpu_x, gpu_filter, {gpu_bias}, gpu_y, c.active, stream, partial_or_null, &wrong_dtype), std::invalid_argument);
            stream.synchronize();
        }
    }
}

// An FP8 output without a device: the kernel that stores y takes y's scale and amax after y (and after a part's partial
// sums and the kept sums), takes each value into the thread's amax before it scales and stores it, and publishes the
// amax once, after its last store: thor::rounding::Fp8StoreText's text, the one piece every emitter that stores FP8
// writes. The kernels before it of a filter in parts have none of it. The forward's filter is cut as an FP32
// output's is. No gradient reads FP8, no input is FP8, and a lattice stores none.
TEST(DirectConvNd, AnFp8OutputIsStoredUnderItsScaleWithItsAmax) {
    const thor::rounding::Fp8StoreText text{"y"};
    EXPECT_EQ(text.arguments(), "const float* y_scale, float* y_amax");
    EXPECT_EQ(text.begin(), "const float y_scale_value = *y_scale; float y_amax_running = 0.0f;");
    EXPECT_EQ(text.observe("u_0"), "y_amax_running = thor::rounding::amaxWith(y_amax_running, u_0);");
    EXPECT_EQ(text.scaled("u_0"), "(u_0 * y_scale_value)");
    EXPECT_EQ(text.publish(), "thor::rounding::publishAmax(y_amax, y_amax_running);");
    const auto count = [](const std::string& text_in, const std::string& what) {
        size_t n = 0;
        for (size_t at = text_in.find(what); at != std::string::npos; at = text_in.find(what, at + what.size())) ++n;
        return n;
    };
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (const DataType fp8 : {DataType::FP8_E4M3, DataType::FP8_E5M2}) {
            for (const KeptSumsShape& shape : keptSumsShapes(dtype)) {
                SCOPED_TRACE(std::string(shape.name) + " " + TensorDescriptor::getElementTypeName(dtype) + " to " + TensorDescriptor::getElementTypeName(fp8));
                ForwardSpec spec = specOf(shape.shape);
                spec.output_dtype = fp8;
                EXPECT_NO_THROW(DirectConvNd::validate(spec));
                ForwardSpec fp32_out = spec;
                fp32_out.output_dtype = DataType::FP32;
                const std::vector<ForwardSpec> parts = DirectConvNd::forwardParts(spec), fp32_parts = DirectConvNd::forwardParts(fp32_out);
                ASSERT_EQ(parts.size(), fp32_parts.size());
                EXPECT_EQ(parts.size() > 1, shape.in_parts);
                const std::string convert = fp8 == DataType::FP8_E4M3 ? "thor::rounding::toE4m3(" : "thor::rounding::toE5m2(";
                for (size_t i = 0; i < parts.size(); ++i) {
                    const bool last = i + 1 == parts.size();
                    EXPECT_EQ(parts[i].part_taps, fp32_parts[i].part_taps);
                    EXPECT_EQ(parts[i].first_part_tap, fp32_parts[i].first_part_tap);
                    EXPECT_EQ(parts[i].part_axis, fp32_parts[i].part_axis);
                    const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(parts[i]);
                    EXPECT_EQ(source.stores_fp8, last);
                    EXPECT_EQ(count(source.source, text.arguments() + ","), last ? 1U : 0U);
                    EXPECT_EQ(count(source.source, text.begin()), last ? 1U : 0U);
                    EXPECT_EQ(count(source.source, text.publish()), last ? 1U : 0U);
                    // Every value it converts went into the amax first, and was scaled.
                    EXPECT_EQ(count(source.source, convert) > 0, last);
                    EXPECT_EQ(count(source.source, "y_amax_running = thor::rounding::amaxWith(y_amax_running, "), count(source.source, convert));
                    EXPECT_EQ(count(source.source, " * y_scale_value)"), count(source.source, convert));
                    if (last) {
                        EXPECT_NE(source.source.find("#define THOR_ROUNDING_WITH_FP8\n"), std::string::npos);
                        // The publish is the thread's last statement, after every store.
                        EXPECT_GT(source.source.rfind(text.publish()), source.source.rfind(convert));
                        EXPECT_EQ(source.output_packet_bytes, source.layout.packet_elements);
                    } else {
                        EXPECT_EQ(source.source.find("y_amax"), std::string::npos);
                    }
                }
                // With the kept sums as well: their tensor first, then the scale and the amax.
                ForwardSpec both = spec;
                both.kept_sums = dtype;
                const DirectConvNd::ForwardSource with_sums = DirectConvNd::emitForward(DirectConvNd::forwardParts(both).back());
                EXPECT_TRUE(with_sums.keeps_sums);
                EXPECT_TRUE(with_sums.stores_fp8);
                EXPECT_NE(with_sums.source.find("* kept_sums, const float* y_scale, float* y_amax,"), std::string::npos);

                DirectConvNd::GradientSpec gradient;
                gradient.forward = spec;
                gradient.filter_gradient = true;
                gradient.filter_gradient_dtype = dtype;
                EXPECT_THROW(DirectConvNd::validate(gradient), std::invalid_argument);
                EXPECT_THROW((void)DirectConvNd::inputGradientSpecs(spec), std::invalid_argument);
                ForwardSpec fp8_in = specOf(shape.shape);
                fp8_in.input_dtype = fp8;
                EXPECT_THROW(DirectConvNd::validate(fp8_in), std::invalid_argument);
                ForwardSpec fp8_filter = specOf(shape.shape);
                fp8_filter.filter_dtype = fp8;
                EXPECT_THROW(DirectConvNd::validate(fp8_filter), std::invalid_argument);
            }
        }
    }
    // The other outputs' kernels have none of it.
    const DirectConvNd::ForwardSource plain = DirectConvNd::emitForward(DirectConvNd::forwardParts(specOf(keptSumsShapes(DataType::BF16)[1].shape)).back());
    EXPECT_FALSE(plain.stores_fp8);
    EXPECT_EQ(plain.source.find("amax"), std::string::npos);
    EXPECT_EQ(plain.source.find("THOR_ROUNDING_WITH_FP8"), std::string::npos);

    // The amax pieces as host code runs them: the largest magnitude, a NaN not counted, and a publish that only raises.
    float running = 0.0F;
    for (const float value : {0.5F, -3.0F, 2.0F, std::numeric_limits<float>::quiet_NaN(), -0.0F}) running = thor::rounding::amaxWith(running, value);
    EXPECT_EQ(running, 3.0F);
    float amax = 0.0F;
    thor::rounding::publishAmax(&amax, 3.0F);
    thor::rounding::publishAmax(&amax, 1.0F);
    EXPECT_EQ(amax, 3.0F);
    thor::rounding::publishAmax(&amax, 448.5F);
    EXPECT_EQ(amax, 448.5F);
}

namespace {

// An FP8 tensor's bytes.
std::vector<uint8_t> bytesFromGpu(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    // (A typed pointer is checked against the dtype: the bytes are read as they are.)
    const uint8_t* const in = static_cast<const uint8_t*>(cpu.getMemPtr<void>());
    return std::vector<uint8_t>(in, in + cpu.getTotalNumElements());
}

}  // namespace

// The same on a device: y's bytes are Thor's FP8 conversion of the FP32 forward's values times the scale, bit for bit,
// and the amax is the largest magnitude of those values, bit for bit, whatever the scale and whatever the tensor held;
// of an inactive batch item nothing is written and nothing counted; a launch of no items leaves an amax of zero; and
// the scale and the amax are given exactly where the output is FP8.
TEST(DirectConvNd, AnFp8OutputsBytesAreItsScaledValuesAndItsAmaxTheirLargest) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937 rng(23210);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    constexpr uint8_t kUntouchedByte = 0x7F;
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (const DataType fp8 : {DataType::FP8_E4M3, DataType::FP8_E5M2}) {
            for (const KeptSumsShape& shape : keptSumsShapes(dtype)) {
                SCOPED_TRACE(std::string(shape.name) + " " + TensorDescriptor::getElementTypeName(dtype) + " to " + TensorDescriptor::getElementTypeName(fp8));
                const Case& c = shape.shape;
                ForwardSpec spec = specOf(c), fp32_out = specOf(c);
                spec.output_dtype = fp8;
                fp32_out.output_dtype = DataType::FP32;
                const uint64_t C = c.channels, C_in = DirectConvNd::inputChannels(spec);
                const uint64_t in_positions = product(c.input_size), out_positions = product(outputSize(c));
                uint64_t taps = 1;
                for (uint32_t k : c.kernel) taps *= k;
                std::vector<float> x(c.batch * in_positions * C_in), filter(C * taps * c.channels_per_group), bias(C);
                for (float& value : x) value = stored(dtype, uniform(rng));
                for (float& value : filter) value = stored(dtype, uniform(rng));
                for (float& value : bias) value = stored(dtype, uniform(rng));
                const Tensor gpu_x = toGpu(dtype, {c.batch, in_positions, C_in}, x, stream);
                const Tensor gpu_filter = toGpu(dtype, {C, taps, c.channels_per_group}, filter, stream);
                const Tensor gpu_bias = toGpu(dtype, {C}, bias, stream);
                const uint64_t elements = c.batch * out_positions * C, active_elements = c.active * out_positions * C;

                const DirectConvNdForward to_fp32(fp32_out, 0), to_fp8(spec, 0);
                std::printf("fp8 store, %s %s to %s: registers %u for %u to FP32, blocks an SM %u for %u\n", shape.name,
                            TensorDescriptor::getElementTypeName(dtype).c_str(), TensorDescriptor::getElementTypeName(fp8).c_str(),
                            to_fp8.registersPerThread(), to_fp32.registersPerThread(), to_fp8.blocksPerSm(), to_fp32.blocksPerSm());
                const auto partialOf = [&](const DirectConvNdForward& forward) {
                    Tensor partial;
                    if (forward.partialElements(c.active) != 0)
                        partial = Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, {forward.partialElements(c.active)}));
                    return partial;
                };
                // The values: the FP32 forward's.
                Tensor gpu_values = toGpu(DataType::FP32, {c.batch, out_positions, C}, std::vector<float>(elements, kUntouched), stream);
                Tensor values_partial = partialOf(to_fp32);
                to_fp32.run(gpu_x, gpu_filter, {gpu_bias}, gpu_values, c.active, stream, values_partial.isInitialized() ? &values_partial : nullptr);
                stream.synchronize();
                const std::vector<float> values = fromGpu(gpu_values, stream);
                float largest = 0.0F;
                for (uint64_t i = 0; i < active_elements; ++i) largest = std::max(largest, std::fabs(values[i]));
                ASSERT_GT(largest, 0.0F);

                DirectConvFp8Store store{Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, {1})), Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, {1}))};
                Tensor fp8_partial = partialOf(to_fp8);
                Tensor* const partial = fp8_partial.isInitialized() ? &fp8_partial : nullptr;
                const float format_largest = fp8 == DataType::FP8_E4M3 ? 448.0F : 57344.0F;
                for (const float scale : {1.0F, 0.25F, format_largest / largest, 3.0F * format_largest / largest}) {
                    SCOPED_TRACE("scale " + std::to_string(scale));
                    Tensor gpu_y(gpuPlacement, TensorDescriptor(fp8, {c.batch, out_positions, C}));
                    gpu_y.memsetAsync(stream, static_cast<int8_t>(kUntouchedByte));
                    store.scale.fill(scale, stream);
                    // What the amax held is not counted: the launch's amax is of what the launch stored.
                    store.amax.fill(1.0e30, stream);
                    to_fp8.run(gpu_x, gpu_filter, {gpu_bias}, gpu_y, c.active, stream, partial, nullptr, &store);
                    stream.synchronize();
                    const std::vector<uint8_t> y = bytesFromGpu(gpu_y, stream);
                    ASSERT_EQ(y.size(), elements);
                    uint64_t different = 0, written_past_active = 0;
                    for (uint64_t i = 0; i < elements; ++i) {
                        if (i >= active_elements) {
                            written_past_active += y[i] != kUntouchedByte;
                            continue;
                        }
                        const float scaled = values[i] * scale;
                        const uint8_t want = fp8 == DataType::FP8_E4M3 ? thor::rounding::toE4m3(scaled).__x : thor::rounding::toE5m2(scaled).__x;
                        if (y[i] != want && different++ < 4) {
                            ADD_FAILURE() << "element " << i << ": " << static_cast<unsigned>(y[i]) << ", want " << static_cast<unsigned>(want) << " of " << scaled;
                        }
                    }
                    EXPECT_EQ(different, 0U);
                    EXPECT_EQ(written_past_active, 0U) << "the kernel wrote past the active batch items";
                    const std::vector<float> amax = fromGpu(store.amax, stream);
                    ASSERT_EQ(amax.size(), 1U);
                    EXPECT_EQ(std::memcmp(&amax[0], &largest, sizeof(float)), 0) << amax[0] << ", the values' largest " << largest;
                }

                // No items: nothing stored, and the amax of nothing.
                Tensor gpu_y(gpuPlacement, TensorDescriptor(fp8, {c.batch, out_positions, C}));
                gpu_y.memsetAsync(stream, static_cast<int8_t>(kUntouchedByte));
                store.amax.fill(5.0, stream);
                to_fp8.run(gpu_x, gpu_filter, {gpu_bias}, gpu_y, 0, stream, partial, nullptr, &store);
                stream.synchronize();
                EXPECT_EQ(fromGpu(store.amax, stream), std::vector<float>{0.0F});
                const std::vector<uint8_t> none = bytesFromGpu(gpu_y, stream);
                EXPECT_EQ(std::count(none.begin(), none.end(), kUntouchedByte), static_cast<std::ptrdiff_t>(elements));

                // Given exactly where the output is FP8, each one FP32 element.
                EXPECT_THROW(to_fp8.run(gpu_x, gpu_filter, {gpu_bias}, gpu_y, c.active, stream, partial, nullptr, nullptr), std::invalid_argument);
                EXPECT_THROW(to_fp32.run(gpu_x, gpu_filter, {gpu_bias}, gpu_values, c.active, stream, values_partial.isInitialized() ? &values_partial : nullptr,
                                         nullptr, &store),
                             std::invalid_argument);
                DirectConvFp8Store wrong{store.scale, Tensor(gpuPlacement, TensorDescriptor(DataType::BF16, {1}))};
                EXPECT_THROW(to_fp8.run(gpu_x, gpu_filter, {gpu_bias}, gpu_y, c.active, stream, partial, nullptr, &wrong), std::invalid_argument);
                stream.synchronize();
            }
        }
    }
}
