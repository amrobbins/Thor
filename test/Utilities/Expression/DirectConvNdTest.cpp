// The direct depthwise forward kernels of rank 2 and 3 on dense channels-last tensors (DirectConvNd::ForwardSpec):
// x [N, H, W, C] or [N, D, H, W, C], filter [C, kernel..., 1], at any stride, dilation and padding. Every element of
// the active batch items is compared with a direct CPU evaluation in the kernel's order, and blocks of other shapes
// with the rule's, bit for bit.

#include "Utilities/Expression/DirectConvNd.h"
#include "Utilities/Expression/DirectConvNdSource.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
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
    uint64_t channels = 16;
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
    bool loop_kernel = false;     // every gradient launch on the kernel with the loop over batch items
    std::vector<uint32_t> tile;   // empty: the rule's block
    uint32_t packets_per_block = 0;
    std::optional<bool> filter_in_registers;
    uint32_t max_packet_elements = 8;
    uint32_t rows_ahead = 0;  // 0: the rule
    bool window = false;      // the window kernel, else the ring kernel
    bool rule_form = false;   // the kernel the rule takes (preferredForm), whatever `window` says
    uint32_t window_outputs = 0;  // 0: the rule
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
    spec.input_size = c.input_size;
    spec.output_size = outputSize(c);
    spec.kernel = c.kernel;
    spec.stride = c.stride;
    spec.dilation = c.dilation;
    spec.pre_padding = c.pre_padding;
    spec.epilogue = c.epilogue == 0 ? Epilogue::none() : c.epilogue == 1 ? Epilogue::bias(c.input_dtype) : Epilogue::biasRelu(c.input_dtype);
    spec.max_packet_elements = c.max_packet_elements;
    spec.tile = c.tile;
    spec.packets_per_block = c.packets_per_block;
    spec.filter_in_registers = c.filter_in_registers;
    spec.rows_ahead = c.rows_ahead;
    if (!c.rule_form) spec.form = c.window ? ForwardForm::Window : ForwardForm::Ring;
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
    const std::vector<uint64_t> out_size = outputSize(c);
    const uint64_t in_positions = product(c.input_size), out_positions = product(out_size);
    uint64_t taps = 1;
    for (uint32_t k : c.kernel) taps *= k;

    // x: the active batch items as stored; NaN in the others.
    std::vector<float> x(c.batch * in_positions * C);
    for (uint64_t i = 0; i < x.size(); ++i)
        x[i] = i < c.active * in_positions * C ? stored(c.input_dtype, uniform(rng)) : std::numeric_limits<float>::quiet_NaN();
    std::vector<float> filter(C * taps);
    for (float& value : filter) value = stored(c.filter_dtype, uniform(rng));
    std::vector<float> bias(C);
    for (float& value : bias) value = stored(c.input_dtype, uniform(rng));

    DirectConvNdForward conv(specOf(c), 0);
    conv.setStepsPerLane(c.steps_per_lane);
    const ForwardLayout& layout = conv.layout();
    EXPECT_LE(layout.block_threads, DirectConvNd::kMaxBlockThreads);
    EXPECT_LE(layout.shared_bytes, DirectConvNd::kSharedBytes);
    EXPECT_GE(conv.blocksPerSm(), 1U);
    const DirectConvNdForward::Launch launch = conv.launchFor(c.active);
    EXPECT_EQ(launch.lanes, (out_size[0] + launch.steps_per_lane - 1) / launch.steps_per_lane);
    EXPECT_EQ(launch.grid_blocks, c.active * launch.lanes * layout.blocks_per_lane);
    if (c.steps_per_lane != 0) {
        EXPECT_EQ(launch.steps_per_lane, std::min<uint64_t>(c.steps_per_lane, out_size[0]));
    }

    std::vector<uint64_t> x_dims = {c.batch}, y_dims = {c.batch}, filter_dims = {C};
    x_dims.insert(x_dims.end(), c.input_size.begin(), c.input_size.end());
    x_dims.push_back(C);
    y_dims.insert(y_dims.end(), out_size.begin(), out_size.end());
    y_dims.push_back(C);
    filter_dims.insert(filter_dims.end(), c.kernel.begin(), c.kernel.end());
    filter_dims.push_back(1);
    Tensor gpu_x = toGpu(c.input_dtype, x_dims, x, stream);
    Tensor gpu_filter = toGpu(c.filter_dtype, filter_dims, filter, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.input_dtype, {C}, bias, stream));
    Tensor gpu_y = toGpu(c.output_dtype, y_dims, std::vector<float>(c.batch * out_positions * C, kUntouched), stream);

    conv.run(gpu_x, gpu_filter, operands, gpu_y, c.active, stream);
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
                    const float value = inside ? x[(n * in_positions + in) * C + channel] : 0.0F;
                    const float weight = filter[channel * taps + tap];
                    acc = tap == 0 ? weight * value : std::fmaf(weight, value, acc);
                    magnitude += std::fabs(weight * value);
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

// The case on the window kernel: `outputs` of the last axis a thread (0: the rule's) and at most `most` channels.
Case onWindow(Case c, uint32_t outputs = 0, uint32_t most = 8) {
    c.window = true;
    c.window_outputs = outputs;
    c.max_packet_elements = most;
    c.name += ", window kernel";
    if (outputs != 0) c.name += ", " + std::to_string(outputs) + " outputs and at most " + std::to_string(most) + " channels a thread";
    return c;
}

size_t count(const std::string& text, const std::string& what) {
    size_t found = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++found;
    return found;
}

}  // namespace

// The rule's blocks (host only): what the header says of them, on the shapes the benchmark runs.
TEST(DirectConvNd, TheRulesBlocksFollowTheirLimits) {
    // MobileNet's 3 x 3 at 56 x 56: whole rows, two of the 18 packets a block (nine slices).
    {
        const ForwardLayout layout = DirectConvNd::forwardLayout(hostSpec(144, {56, 56}, {3, 3}));
        EXPECT_EQ(layout.packet_elements, 8U);
        EXPECT_EQ(layout.channel_packets, 18U);
        EXPECT_EQ(layout.tile, std::vector<uint32_t>({56}));
        EXPECT_EQ(layout.slab, std::vector<uint32_t>({58}));
        EXPECT_EQ(layout.packets_per_block, 2U);
        EXPECT_EQ(layout.slices, 9U);
        EXPECT_EQ(layout.ring_rows, 4U);
        EXPECT_EQ(layout.warm_rows, 3U);
        EXPECT_EQ(layout.rows_ahead, DirectConvNd::kPreferredRowsAhead);
        EXPECT_EQ(layout.block_threads, 128U);
        EXPECT_EQ(layout.shared_bytes, 4U * 58U * 16U * 4U);
        EXPECT_TRUE(layout.filter_in_registers);
        EXPECT_EQ(layout.blocks_per_lane, 9U);
    }
    // 576 channels at 14 x 14: nine of the 72 packets a block, the most within 128 threads.
    {
        const ForwardLayout layout = DirectConvNd::forwardLayout(hostSpec(576, {14, 14}, {3, 3}));
        EXPECT_EQ(layout.packets_per_block, 9U);
        EXPECT_EQ(layout.slices, 8U);
        EXPECT_EQ(layout.block_threads, 128U);
    }
    // ConvNeXt's 7 x 7: the filter is in the block's memory beside the ring's 8 rows, and a whole row of 56 is past
    // the shared memory rank 2 prefers: two tiles of 28.
    {
        const ForwardLayout layout = DirectConvNd::forwardLayout(hostSpec(96, {56, 56}, {7, 7}));
        EXPECT_EQ(layout.tile, std::vector<uint32_t>({28}));
        EXPECT_EQ(layout.ring_rows, 8U);
        EXPECT_FALSE(layout.filter_in_registers);
        EXPECT_EQ(layout.packets_per_block, 1U);
        EXPECT_EQ(layout.slices, 12U);
        EXPECT_EQ(layout.shared_bytes, (8U * 34U + 49U) * 8U * 4U);
        EXPECT_LE(layout.shared_bytes, DirectConvNd::kPreferredSharedBytesRank2);
    }
    // 3 x 3 at 28 x 28: four packets a block, whatever the channels.
    for (uint64_t channels : {32ULL, 96ULL, 384ULL, 1024ULL}) {
        const ForwardLayout layout = DirectConvNd::forwardLayout(hostSpec(channels, {28, 28}, {3, 3}));
        EXPECT_EQ(layout.tile, std::vector<uint32_t>({28}));
        EXPECT_EQ(layout.packets_per_block, 4U);
        EXPECT_EQ(layout.block_threads, 128U);
    }
    // A video 3 x 3 x 3: the plane is cut, and a thread loads more than its own position.
    {
        const ForwardLayout layout = DirectConvNd::forwardLayout(hostSpec(64, {16, 56, 56}, {3, 3, 3}));
        EXPECT_EQ(layout.rank, 3U);
        ASSERT_EQ(layout.tile.size(), 2U);
        EXPECT_LT(layout.tile[0] * layout.tile[1], 56U * 56U);
        EXPECT_GE(layout.loads_per_row, 2U);
        EXPECT_EQ(layout.taps, 27U);
        EXPECT_FALSE(layout.filter_in_registers);
    }
    // Every rule block, on a sweep of shapes.
    for (DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (uint64_t channels : {3ULL, 8ULL, 32ULL, 96ULL, 144ULL, 384ULL, 1024ULL}) {
            for (uint64_t size : {7ULL, 14ULL, 28ULL, 56ULL, 112ULL, 300ULL, 2000ULL}) {
                for (uint32_t k : {1U, 3U, 5U, 7U}) {
                    for (bool three : {false, true}) {
                        if (three && (k > 5 || size > 112)) continue;
                        SCOPED_TRACE("channels " + std::to_string(channels) + " size " + std::to_string(size) + " k " + std::to_string(k) +
                                     (three ? " rank 3" : " rank 2"));
                        const ForwardSpec spec = three ? hostSpec(channels, {8, size, size}, {k, k, k}, dtype) : hostSpec(channels, {size, size}, {k, k}, dtype);
                        const ForwardLayout layout = DirectConvNd::forwardLayout(spec);
                        EXPECT_LE(layout.block_threads, three ? DirectConvNd::kPreferredBlockThreadsRank3 : DirectConvNd::kPreferredBlockThreadsRank2);
                        EXPECT_EQ(layout.block_threads % 32U, 0U);
                        EXPECT_LE(layout.shared_bytes, DirectConvNd::kSharedBytes);
                        EXPECT_GE(layout.slices * layout.packets_per_block, layout.channel_packets);
                        EXPECT_LT((layout.slices - 1) * layout.packets_per_block, layout.channel_packets);
                        uint64_t tiles = 1;
                        for (size_t inner = 0; inner < layout.tile.size(); ++inner) {
                            EXPECT_GE(layout.tiles[inner] * layout.tile[inner], spec.output_size[inner + 1]);
                            EXPECT_LT((layout.tiles[inner] - 1) * layout.tile[inner], spec.output_size[inner + 1]);
                            EXPECT_EQ(layout.slab[inner], (layout.tile[inner] - 1) * spec.stride[inner + 1] + (k - 1) * spec.dilation[inner + 1] + 1);
                            tiles *= layout.tiles[inner];
                        }
                        EXPECT_EQ(layout.blocks_per_lane, tiles * layout.slices);
                        EXPECT_EQ(layout.loads_per_row, (layout.slab_positions + layout.tile_positions - 1) / layout.tile_positions);
                        EXPECT_GE(layout.block_threads, layout.tile_positions * layout.packets_per_block);
                    }
                }
            }
        }
    }
}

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
        spec.rows_ahead = DirectConvNd::kMaxRowsAhead + 1;
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
    }
    {
        ForwardSpec spec = good;
        spec.tile = {4};  // without packets_per_block
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
    }
    {
        ForwardSpec spec = good;
        spec.tile = {9};  // past the axis
        spec.packets_per_block = 1;
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
    }
    {
        ForwardSpec spec = good;
        spec.tile = {8};
        spec.packets_per_block = 3;  // 16 channels are 2 packets
        EXPECT_THROW((void)DirectConvNd::forwardLayout(spec), std::invalid_argument);
    }
    {
        // A set block past what a block's shared memory holds.
        ForwardSpec spec = hostSpec(64, {64, 512}, {7, 7});
        spec.tile = {512};
        spec.packets_per_block = 8;
        EXPECT_THROW((void)DirectConvNd::forwardLayout(spec), std::invalid_argument);
    }
    {
        // A filter's reach no block holds: the rule says so.
        Case c;
        c.channels = 8;
        c.input_size = {4096, 4096};
        c.kernel = {7, 7};
        c.dilation = {300, 300};
        EXPECT_THROW((void)DirectConvNd::forwardLayout(specOf(filled(c))), std::invalid_argument);
    }
}

// The source (host only): the ring, one barrier before the walk and one a step, and the filter where the layout says.
TEST(DirectConvNd, TheSourceHasItsRingAndABarrierAStep) {
    {
        const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(hostSpec(144, {56, 56}, {3, 3}));
        EXPECT_EQ(source.kernel_name, "thor_direct_convnd_forward");
        EXPECT_EQ(source.input_packet_bytes, 16U);
        EXPECT_EQ(source.output_packet_bytes, 16U);
        EXPECT_NE(source.source.find("__shared__ float4 ring[RING_ROWS * SLAB_VECS];"), std::string::npos);
        EXPECT_EQ(source.source.find("__shared__ float4 taps["), std::string::npos);
        EXPECT_EQ(count(source.source, "__syncthreads();"), 2U);
        // 9 taps of 8 channels in registers, and as many multiply-adds less the first products.
        EXPECT_EQ(count(source.source, "const float w"), 72U);
        EXPECT_EQ(count(source.source, "fmaf("), 64U);
        // A step loads each of a thread's slab positions once, into the ring in the same step (the rule's one row ahead).
        EXPECT_EQ(source.layout.rows_ahead, 1U);
        EXPECT_EQ(count(source.source, "float4 next_"), source.layout.loads_per_row);
        EXPECT_EQ(count(source.source, "float4 ahead_"), 0U);
    }
    {
        // With rows_ahead 2 one row of them waits from the step before; with 4, three rows wait.
        ForwardSpec spec = hostSpec(144, {56, 56}, {3, 3});
        spec.rows_ahead = 2;
        {
            const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(spec);
            EXPECT_EQ(count(source.source, "float4 ahead_0_"), source.layout.loads_per_row);
            EXPECT_EQ(count(source.source, "float4 ahead_1_"), 0U);
        }
        spec.rows_ahead = 4;
        const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(spec);
        EXPECT_EQ(count(source.source, "float4 ahead_"), 3U * source.layout.loads_per_row);
        EXPECT_EQ(count(source.source, "__syncthreads();"), 2U);
    }
    {
        ForwardSpec spec = hostSpec(144, {56, 56}, {3, 3});
        spec.filter_in_registers = false;
        const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(spec);
        EXPECT_NE(source.source.find("__shared__ float4 taps[TAPS * BLOCK_VECS];"), std::string::npos);
        EXPECT_EQ(count(source.source, "const float w"), 0U);
        EXPECT_EQ(source.layout.shared_bytes, DirectConvNd::forwardLayout(hostSpec(144, {56, 56}, {3, 3})).shared_bytes + 9U * 16U * 4U);
    }
    {
        // FP32 at 2 channels a packet: the ring's elements are pairs. A stride of 2 on the walk axis: two rows a step.
        Case c;
        c.input_dtype = c.filter_dtype = c.output_dtype = DataType::FP32;
        c.channels = 6;
        c.input_size = {12, 12};
        c.kernel = {3, 3};
        c.stride = {2, 1};
        c.rows_ahead = 2;
        const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(specOf(filled(c)));
        EXPECT_EQ(source.layout.packet_elements, 2U);
        EXPECT_NE(source.source.find("__shared__ float2 ring["), std::string::npos);
        EXPECT_EQ(source.layout.ring_rows, 5U);
        EXPECT_EQ(count(source.source, "unsigned long long next_0_"), source.layout.loads_per_row);
        EXPECT_EQ(count(source.source, "unsigned long long next_1_"), source.layout.loads_per_row);
        EXPECT_EQ(count(source.source, "unsigned long long ahead_0_1_"), source.layout.loads_per_row);
    }
}

TEST(DirectConvNd, Rank2MatchesTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 100;
    for (DataType dtype : {DataType::BF16, DataType::FP32, DataType::FP16}) {
        for (Case c : {shaped("3 x 3", 144, {14, 15}, {3, 3}), shaped("1 x 1", 32, {9, 10}, {1, 1}), shaped("5 x 5", 96, {12, 13}, {5, 5}),
                       shaped("7 x 7", 96, {16, 15}, {7, 7}), shaped("3 x 1", 64, {11, 9}, {3, 1}), shaped("1 x 7", 64, {6, 17}, {1, 7}),
                       shaped("5 channels", 5, {9, 9}, {3, 3}), shaped("12 channels", 12, {9, 9}, {3, 3}),
                       shaped("wide rows", 32, {5, 300}, {3, 3}), shaped("rows past a block", 8, {4, 1100}, {3, 3})}) {
            c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
            c.name += dtype == DataType::BF16 ? ", BF16" : dtype == DataType::FP32 ? ", FP32" : ", FP16";
            (void)runCase(c, seed++);
        }
    }
}

TEST(DirectConvNd, Rank3MatchesTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 200;
    for (DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (Case c : {shaped("3 x 3 x 3", 64, {6, 14, 14}, {3, 3, 3}), shaped("1 x 3 x 3", 32, {5, 9, 10}, {1, 3, 3}),
                       shaped("3 x 1 x 1", 32, {7, 6, 6}, {3, 1, 1}), shaped("5 x 5 x 5", 16, {7, 9, 9}, {5, 5, 5}),
                       shaped("a plane past a block", 16, {4, 28, 30}, {3, 3, 3}), shaped("3 channels", 3, {5, 6, 7}, {3, 3, 3})}) {
            c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
            c.name += dtype == DataType::BF16 ? ", BF16" : ", FP32";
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
    for (uint32_t most : {1U, 2U, 4U}) {
        Case c = shaped("at most " + std::to_string(most) + " channels a thread", 24, {9, 10}, {3, 3});
        c.max_packet_elements = most;
        (void)runCase(c, seed++);
    }
}

// A block of another shape, lanes of another length, the filter in the block's memory and loads issued more or fewer
// steps ahead compute the same sums in the same order: the same bits as the rule's block.
TEST(DirectConvNd, OtherBlocksAndLanesAreTheSameBits) {
    REQUIRE_CUDA_DEVICE();
    for (DataType dtype : {DataType::BF16, DataType::FP32}) {
        {
            Case base = shaped("rank 2", 48, {12, 20}, {3, 5});
            base.input_dtype = base.filter_dtype = base.output_dtype = dtype;
            base.batch = base.active = 2;
            const std::vector<float> want = runCase(base, 500);
            const auto same = [&](const std::string& name, const Case& c) {
                Case named = c;
                named.name = name;
                EXPECT_EQ(differingBits(runCase(named, 500), want), 0U) << name;
            };
            for (uint32_t steps : {1U, 2U, 5U, 12U}) {
                Case c = base;
                c.steps_per_lane = steps;
                same("lanes of " + std::to_string(steps), c);
            }
            struct Shape {
                uint32_t tile, packets;
            };
            for (const Shape& shape : {Shape{20, 1}, Shape{20, 6}, Shape{7, 2}, Shape{1, 1}, Shape{3, 4}, Shape{11, 5}}) {
                if (shape.packets > 48 / (dtype == DataType::BF16 ? 8U : 4U)) continue;
                Case c = base;
                c.tile = {shape.tile};
                c.packets_per_block = shape.packets;
                same("tiles of " + std::to_string(shape.tile) + ", " + std::to_string(shape.packets) + " packets", c);
                c.steps_per_lane = 5;
                same("tiles of " + std::to_string(shape.tile) + ", " + std::to_string(shape.packets) + " packets, lanes of 5", c);
            }
            for (bool in_registers : {false, true}) {
                Case c = base;
                c.filter_in_registers = in_registers;
                same(in_registers ? "filter in registers" : "filter in the block's memory", c);
            }
            for (uint32_t ahead : {1U, 2U, 3U, 4U}) {
                Case c = base;
                c.rows_ahead = ahead;
                same("rows ahead " + std::to_string(ahead), c);
                c.steps_per_lane = 3;
                c.stride = {2, 1};
                Case rule = c;
                rule.rows_ahead = 0;
                rule.name = "stride 2 x 1, lanes of 3";
                const std::vector<float> strided = runCase(rule, 500);
                c.name = "stride 2 x 1, lanes of 3, rows ahead " + std::to_string(ahead);
                EXPECT_EQ(differingBits(runCase(c, 500), strided), 0U) << c.name;
            }
        }
        {
            Case base = shaped("rank 3", 16, {6, 9, 10}, {3, 3, 3});
            base.input_dtype = base.filter_dtype = base.output_dtype = dtype;
            const std::vector<float> want = runCase(base, 600);
            const auto same = [&](const std::string& name, const Case& c) {
                Case named = c;
                named.name = name;
                EXPECT_EQ(differingBits(runCase(named, 600), want), 0U) << name;
            };
            struct Shape {
                uint32_t tile_h, tile_w, packets;
            };
            for (const Shape& shape : {Shape{9, 10, 1}, Shape{3, 4, 1}, Shape{1, 1, 2}, Shape{2, 10, 2}, Shape{9, 3, 1}}) {
                Case c = base;
                c.tile = {shape.tile_h, shape.tile_w};
                c.packets_per_block = shape.packets;
                same("tiles of " + std::to_string(shape.tile_h) + " x " + std::to_string(shape.tile_w), c);
                c.steps_per_lane = 2;
                c.filter_in_registers = false;
                c.rows_ahead = 3;
                same("tiles of " + std::to_string(shape.tile_h) + " x " + std::to_string(shape.tile_w) + ", lanes of 2, rows ahead 3", c);
            }
        }
    }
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
        EXPECT_EQ(layout.form, ForwardForm::Window);
        EXPECT_EQ(layout.packet_elements, 1U);
        EXPECT_EQ(layout.window_outputs, 7U);
        EXPECT_EQ(layout.window_columns, 9U);
        EXPECT_EQ(layout.window_values, 4U * 9U + 9U + 7U);
        EXPECT_EQ(layout.groups, 4U);
        EXPECT_EQ(layout.lane_threads, 4U * 384U);
        EXPECT_EQ(layout.block_threads, DirectConvNd::kWindowBlockThreads);
        EXPECT_EQ(layout.blocks_per_lane, 48U);
        EXPECT_EQ(layout.warm_rows, 3U);
        EXPECT_EQ(layout.shared_bytes, 0U);
        EXPECT_TRUE(layout.tile.empty());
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
        spec.window_outputs = 0;
        spec.rows_ahead = 2;  // the ring kernel's
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
        spec = hostSpec(16, {8, 8}, {3, 3});
        spec.window_outputs = 4;  // on the ring kernel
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

// The kernel a spec runs on where it does not say (host only): the window kernel wherever a thread holds the filter.
TEST(DirectConvNd, TheRuleTakesTheWindowKernelWhereAThreadHoldsTheFilter) {
    const auto unset = [](ForwardSpec spec) {
        spec.form.reset();
        return spec;
    };
    for (const ForwardSpec& spec : {hostSpec(96, {28, 28}, {3, 3}), hostSpec(96, {28, 28}, {5, 5}), hostSpec(96, {28, 28}, {7, 7}),
                                    hostSpec(96, {28, 28}, {9, 9}), hostSpec(64, {8, 28, 28}, {3, 3, 3}), hostSpec(96, {28, 28}, {1, 7})}) {
        EXPECT_EQ(DirectConvNd::preferredForm(spec), ForwardForm::Window);
        EXPECT_EQ(DirectConvNd::forwardLayout(unset(spec)).form, ForwardForm::Window);
        EXPECT_EQ(DirectConvNd::emitForward(unset(spec)).kernel_name, "thor_direct_convnd_window_forward");
    }
    Case dilated = shaped("7 x 7 at dilation 2", 96, {28, 28}, {7, 7});
    dilated.dilation = {2, 2};
    for (const ForwardSpec& spec : {hostSpec(96, {28, 28}, {11, 11}), hostSpec(64, {8, 28, 28}, {5, 5, 5}), specOf(filled(dilated))}) {
        EXPECT_EQ(DirectConvNd::preferredForm(spec), ForwardForm::Ring);
        EXPECT_GT(DirectConvNd::windowValues(spec, 1, 1), DirectConvNd::kWindowValueLimit);
        EXPECT_EQ(DirectConvNd::forwardLayout(unset(spec)).form, ForwardForm::Ring);
        EXPECT_EQ(DirectConvNd::emitForward(unset(spec)).kernel_name, "thor_direct_convnd_forward");
    }
    // A kernel's tuning is set with its form.
    ForwardSpec spec = unset(hostSpec(96, {28, 28}, {3, 3}));
    spec.window_outputs = 4;
    EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
    spec.window_outputs = 0;
    spec.rows_ahead = 1;
    EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
    spec.rows_ahead = 0;
    spec.window_block_threads = 64;
    EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
}

// The spec of the gradient of x (host only): dZ in, dX out, the padding that is left of the filter's reach, the filter
// flipped in the source of either kernel.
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
    ForwardSpec ring = gradient;
    ring.form = ForwardForm::Ring;
    EXPECT_NE(DirectConvNd::emitForward(ring).source.find("* TAPS + 14LL]"), std::string::npos);
    ring.filter_in_registers = false;
    EXPECT_NE(DirectConvNd::emitForward(ring).source.find("TAPS + (TAPS - 1 - t)]"), std::string::npos);
    // A stride is not covered yet.
    c.stride = {1, 2};
    c.post_padding = {1, 2};
    EXPECT_THROW((void)DirectConvNd::inputGradientSpec(specOf(filled(c))), std::invalid_argument);
}

// dX from dZ on the GPU through inputGradientSpec, every element of the active batch items compared with the
// definition written from the forward's side: every output hands filter[t] * dZ to the input its tap t read.
std::vector<float> runInputGradient(const Case& unfilled, uint32_t seed, std::optional<ForwardForm> form = std::nullopt) {
    const Case c = filled(unfilled);
    SCOPED_TRACE(c.name + (form.has_value() ? (form.value() == ForwardForm::Ring ? ", ring kernel" : ", window kernel") : ", the rule's kernel"));
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    const size_t rank = c.input_size.size();
    const uint64_t C = c.channels;
    const std::vector<uint64_t> out_size = outputSize(c);
    const uint64_t in_positions = product(c.input_size), out_positions = product(out_size);
    uint64_t taps = 1;
    for (uint32_t k : c.kernel) taps *= k;

    std::vector<float> dz(c.batch * out_positions * C);
    for (uint64_t i = 0; i < dz.size(); ++i)
        dz[i] = i < c.active * out_positions * C ? stored(c.output_dtype, uniform(rng)) : std::numeric_limits<float>::quiet_NaN();
    std::vector<float> filter(C * taps);
    for (float& value : filter) value = stored(c.filter_dtype, uniform(rng));

    ForwardSpec spec = DirectConvNd::inputGradientSpec(specOf(c));
    spec.form = form;
    DirectConvNdForward conv(spec, 0);
    std::vector<uint64_t> x_dims = {c.batch}, y_dims = {c.batch}, filter_dims = {C};
    x_dims.insert(x_dims.end(), c.input_size.begin(), c.input_size.end());
    x_dims.push_back(C);
    y_dims.insert(y_dims.end(), out_size.begin(), out_size.end());
    y_dims.push_back(C);
    filter_dims.insert(filter_dims.end(), c.kernel.begin(), c.kernel.end());
    filter_dims.push_back(1);
    Tensor gpu_dz = toGpu(c.output_dtype, y_dims, dz, stream);
    Tensor gpu_filter = toGpu(c.filter_dtype, filter_dims, filter, stream);
    Tensor gpu_dx = toGpu(c.input_dtype, x_dims, std::vector<float>(c.batch * in_positions * C, kUntouched), stream);
    const std::vector<Tensor> no_operands;
    conv.run(gpu_dz, gpu_filter, no_operands, gpu_dx, c.active, stream);
    stream.synchronize();
    const std::vector<float> dx = fromGpu(gpu_dx, stream);

    std::vector<double> want(c.active * in_positions * C, 0.0), magnitude(c.active * in_positions * C, 0.0);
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
                for (uint64_t channel = 0; channel < C; ++channel) {
                    const double term = static_cast<double>(filter[channel * taps + tap]) * dz[(n * out_positions + out) * C + channel];
                    want[(n * in_positions + in) * C + channel] += term;
                    magnitude[(n * in_positions + in) * C + channel] += std::fabs(term);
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

// The gradient of x where every stride is 1, on the kernel the rule takes and on each kernel that has the filter:
// the definition, and the same bits from both.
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
            const std::vector<float> by_ring = runInputGradient(c, seed, ForwardForm::Ring);
            EXPECT_EQ(differingBits(by_rule, by_ring), 0U) << c.name;
            ++seed;
        }
    }
    // dZ and dX of different dtypes.
    Case mixed = shaped("3 x 3, dZ bf16 and dX fp32", 32, {10, 11}, {3, 3});
    mixed.input_dtype = DataType::FP32;
    mixed.output_dtype = DataType::BF16;
    (void)runInputGradient(mixed, seed++);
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
        // 14 columns a row: the seven rows of a lane's first step, and one row a step.
        EXPECT_EQ(count(source.source, "packet = *reinterpret_cast"), 7U * 14U + 7U * 14U);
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
        EXPECT_EQ(count(source.source, "packet = *reinterpret_cast"), 3U * 5U + 3U * 2U * 5U);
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
        EXPECT_EQ(count(source.source, "packet = *reinterpret_cast"), 4U + 4U);
        EXPECT_EQ(count(source.source, "++step;"), 1U);
    }
}

TEST(DirectConvNd, TheWindowKernelMatchesTheDefinition) {
    REQUIRE_CUDA_DEVICE();
    uint32_t seed = 700;
    for (DataType dtype : {DataType::BF16, DataType::FP32, DataType::FP16}) {
        for (Case c : {shaped("3 x 3", 144, {14, 15}, {3, 3}), shaped("1 x 1", 32, {9, 10}, {1, 1}), shaped("5 x 5", 96, {12, 13}, {5, 5}),
                       shaped("7 x 7", 96, {16, 15}, {7, 7}), shaped("3 x 1", 64, {11, 9}, {3, 1}), shaped("1 x 7", 64, {6, 17}, {1, 7}),
                       shaped("5 channels", 5, {9, 9}, {3, 3}), shaped("12 channels", 12, {9, 9}, {3, 3}),
                       shaped("wide rows", 32, {5, 300}, {3, 3}), shaped("3 x 3 x 3", 64, {6, 14, 14}, {3, 3, 3}),
                       shaped("1 x 3 x 3", 32, {5, 9, 10}, {1, 3, 3}), shaped("3 x 1 x 1", 32, {7, 6, 6}, {3, 1, 1}),
                       shaped("3 x 3 x 3, 3 channels", 3, {5, 6, 7}, {3, 3, 3})}) {
            c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
            c.name += dtype == DataType::BF16 ? ", BF16" : dtype == DataType::FP32 ? ", FP32" : ", FP16";
            (void)runCase(onWindow(c), seed++);
        }
    }
    for (const Case& c : geometryCases()) {
        (void)runCase(onWindow(c), seed++);
        // Three outputs and two channels a thread, in FP32, where a thread holds that.
        Case narrow = onWindow(c, 3, 2);
        narrow.input_dtype = narrow.filter_dtype = narrow.output_dtype = DataType::FP32;
        const ForwardSpec spec = specOf(filled(narrow));
        if (spec.output_size.back() < 3 || DirectConvNd::windowValues(spec, DirectConvNd::packetElements(spec), 3) > DirectConvNd::kWindowValueLimit)
            continue;
        (void)runCase(narrow, seed++);
    }
    for (int epilogue : {0, 1, 2}) {
        Case c = shaped("epilogue " + std::to_string(epilogue), 32, {9, 10}, {3, 3});
        c.epilogue = epilogue;
        (void)runCase(onWindow(c), seed++);
    }
    {
        Case c = shaped("BF16 in, FP32 out", 32, {9, 10}, {3, 3});
        c.output_dtype = DataType::FP32;
        (void)runCase(onWindow(c), seed++);
        c.name = "FP32 in, BF16 filter and out";
        c.input_dtype = DataType::FP32;
        c.output_dtype = DataType::BF16;
        (void)runCase(onWindow(c), seed++);
        Case d = shaped("two of three batch items, lanes of 4", 32, {10, 10}, {3, 3});
        d.batch = 3;
        d.active = 2;
        d.steps_per_lane = 4;
        (void)runCase(onWindow(d), seed++);
        Case e = shaped("rank 3, one of three batch items", 16, {6, 7, 8}, {3, 3, 3});
        e.batch = 3;
        e.active = 1;
        (void)runCase(onWindow(e), seed++);
    }
}

// The window kernel sums the taps in the ring kernel's order: the same bits, whatever a thread takes and however long
// a lane is.
TEST(DirectConvNd, TheWindowKernelIsTheRingKernelsBits) {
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
        // This kernel walks one batch item a thread. The second kernel is the same walk inside a loop over a thread's
        // batch items, and one set of sums after the last: the same text but for the loop, its indent and where an
        // item's place in x and dY is taken.
        EXPECT_EQ(count(source.source, "rows_per_set"), 0U);
        EXPECT_EQ(count(source.source, "long long item = "), 1U);
        EXPECT_EQ(count(source.source, "  const long long item = static_cast<long long>(block / lanes);\n"), 1U);
        EXPECT_EQ(source.rows_kernel_name, "thor_direct_convnd_window_gradient_rows");
        const std::string& rows = source.rows_source;
        EXPECT_EQ(count(rows, "unsigned int rows_per_set)"), 1U);
        EXPECT_EQ(count(rows, "  for (long long item = item_begin; item < item_end; ++item) {\n    const long long x_base = "), 1U);
        EXPECT_LT(rows.find("for (long long item = item_begin"), rows.find("for (;;)"));
        EXPECT_LT(rows.rfind("++step;"), rows.find("sums[(set * (TAPS + 1) + 0LL) * CHANNELS + c0] = g0;"));
        EXPECT_EQ(count(rows, " = fmaf("), count(source.source, " = fmaf("));
        // It holds the next step's x and dY as they were loaded and decodes them where the window takes them in, after
        // the step's sums: no load of a step is decoded on the line it is loaded on. (The first kernel decodes them
        // there in its text, and the compiler moves the decodes to the end of the step; in this kernel it left ten
        // of 3x3x3's where they were, each behind its own branch, and a thread waited for each load in turn.)
        {
            const std::string body = rows.substr(rows.find("for (;;)"));
            const std::string step = body.substr(0, body.find("++step;"));
            EXPECT_EQ(count(step, "= __bfloat162float(packet)"), 0U);
            EXPECT_EQ(count(step, "= __bfloat162float(dy["), 0U);
            EXPECT_EQ(count(step, "__nv_bfloat16 n0_0_"), 9U);  // a row of seven outputs' nine columns
            EXPECT_EQ(count(step, "__nv_bfloat16 dn_"), 7U);
            EXPECT_EQ(count(step, ") n0_0_"), 9U);
            const size_t last_sum = step.rfind(" = fmaf("), leaves = step.find("if (!more) break;");
            ASSERT_NE(last_sum, std::string::npos);
            ASSERT_NE(leaves, std::string::npos);
            EXPECT_LT(step.rfind("*reinterpret_cast<const __nv_bfloat16*>(x + "), step.find(" = fmaf("));
            EXPECT_LT(last_sum, leaves);
            EXPECT_EQ(count(step.substr(0, leaves), "__bfloat162float(n0_0_"), 0U);
            EXPECT_EQ(count(step.substr(leaves), "__bfloat162float(n0_0_"), 9U);
            EXPECT_EQ(count(step.substr(leaves), "__bfloat162float(dn_"), 7U);
            const std::string first_body = source.source.substr(source.source.find("for (;;)"));
            EXPECT_EQ(count(first_body.substr(0, first_body.find("++step;")), "= __bfloat162float(packet)"), 9U);
        }
        EXPECT_EQ(count(rows, "dz[y_base + step * Y_PLANE_ELEMENTS"), count(source.source, "dz[y_base + step * Y_PLANE_ELEMENTS"));
        EXPECT_EQ(count(DirectConvNd::emitForward(spec.forward).source, "rows_per_set"), 0U);
        // Without sums there is nothing to store a set of, and no second kernel.
        EXPECT_TRUE(DirectConvNd::emitGradient(gradientOf(hostSpec(384, {28, 28}, {3, 3}), 2, true, false)).rows_source.empty());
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
        spec.forward.form = ForwardForm::Ring;
        EXPECT_THROW(DirectConvNd::validate(spec), std::invalid_argument);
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
// sums it, dZ = dY * derivative exactly, dW and dBias in double.
GradientResult runGradient(const Case& unfilled, uint32_t seed, bool store_dz = true, bool filter_gradient = true,
                           DataType gradient_dtype = DataType::FP32) {
    const Case c = filled(unfilled);
    SCOPED_TRACE(c.name + ", gradient kernel" + (store_dz ? "" : ", dZ not stored") + (filter_gradient ? "" : ", no filter gradient"));
    Stream stream(0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    const size_t rank = c.input_size.size();
    const uint64_t C = c.channels;
    const std::vector<uint64_t> out_size = outputSize(c);
    const uint64_t in_positions = product(c.input_size), out_positions = product(out_size);
    uint64_t taps = 1;
    for (uint32_t k : c.kernel) taps *= k;

    std::vector<float> x(c.batch * in_positions * C), dy(c.batch * out_positions * C);
    for (uint64_t i = 0; i < x.size(); ++i)
        x[i] = i < c.active * in_positions * C ? stored(c.input_dtype, uniform(rng)) : std::numeric_limits<float>::quiet_NaN();
    for (uint64_t i = 0; i < dy.size(); ++i)
        dy[i] = i < c.active * out_positions * C ? stored(c.output_dtype, uniform(rng)) : std::numeric_limits<float>::quiet_NaN();
    std::vector<float> filter(C * taps);
    for (float& value : filter) value = stored(c.filter_dtype, uniform(rng));
    std::vector<float> bias(C);
    for (float& value : bias) value = stored(c.input_dtype, uniform(rng));

    DirectConvNd::GradientSpec spec;
    spec.forward = specOf(c);
    spec.forward.form = c.window_outputs != 0 ? std::optional<ForwardForm>(ForwardForm::Window) : std::nullopt;
    spec.store_dz = store_dz && c.epilogue == 2;
    spec.filter_gradient = filter_gradient;
    spec.filter_gradient_dtype = spec.bias_gradient_dtype = gradient_dtype;
    DirectConvNdGradient conv(spec, 0);
    conv.setStepsPerLane(c.steps_per_lane);
    conv.setRowsPerSet(c.rows_per_set);
    conv.setLoopKernel(c.loop_kernel);
    EXPECT_EQ(conv.storesDz(), spec.store_dz);
    EXPECT_EQ(conv.biasGradient(), filter_gradient && c.epilogue != 0);
    EXPECT_LE(conv.layout().window_values, DirectConvNd::kWindowValueLimit);
    const uint64_t scratch_elements = conv.scratchElements(c.active);
    EXPECT_EQ(scratch_elements == 0, !filter_gradient);
    // The launch: a block for every lane of every group of rows_per_set batch items, a set for each of its threads'
    // channels' positions.
    const DirectConvNdGradient::Launch launch = conv.launchFor(c.active);
    EXPECT_GE(launch.rows_per_set, 1U);
    if (c.rows_per_set != 0) EXPECT_EQ(launch.rows_per_set, filter_gradient ? std::min<uint64_t>(c.rows_per_set, c.active) : 1U);
    EXPECT_EQ(launch.loop_kernel, filter_gradient && (c.loop_kernel || launch.rows_per_set > 1)) << c.name;
    const uint64_t groups = (c.active + launch.rows_per_set - 1) / launch.rows_per_set;
    EXPECT_EQ(launch.grid_blocks, groups * launch.lanes * conv.layout().blocks_per_lane);
    EXPECT_EQ(launch.sets, filter_gradient ? groups * launch.lanes * (conv.layout().lane_threads / C) : 0U);
    EXPECT_EQ(scratch_elements, launch.sets * (taps + 1) * C);

    std::vector<uint64_t> x_dims = {c.batch}, y_dims = {c.batch}, filter_dims = {C};
    x_dims.insert(x_dims.end(), c.input_size.begin(), c.input_size.end());
    x_dims.push_back(C);
    y_dims.insert(y_dims.end(), out_size.begin(), out_size.end());
    y_dims.push_back(C);
    filter_dims.insert(filter_dims.end(), c.kernel.begin(), c.kernel.end());
    filter_dims.push_back(1);
    Tensor gpu_x = toGpu(c.input_dtype, x_dims, x, stream);
    Tensor gpu_dy = toGpu(c.output_dtype, y_dims, dy, stream);
    Tensor gpu_filter = toGpu(c.filter_dtype, filter_dims, filter, stream);
    std::vector<Tensor> operands;
    if (c.epilogue != 0) operands.push_back(toGpu(c.input_dtype, {C}, bias, stream));
    Tensor gpu_dz = toGpu(c.output_dtype, y_dims, std::vector<float>(dy.size(), kUntouched), stream);
    Tensor gpu_dw = toGpu(gradient_dtype, filter_dims, std::vector<float>(C * taps, kUntouched), stream);
    Tensor gpu_dbias = toGpu(gradient_dtype, {C}, std::vector<float>(C, kUntouched), stream);
    Tensor gpu_scratch = toGpu(DataType::FP32, {std::max<uint64_t>(scratch_elements, 1)}, std::vector<float>(std::max<uint64_t>(scratch_elements, 1), 0.0F), stream);
    conv.run(gpu_x, gpu_filter, operands, gpu_dy, gpu_dz, gpu_dw, gpu_dbias, gpu_scratch, c.active, stream);
    stream.synchronize();
    GradientResult result{fromGpu(gpu_dz, stream), fromGpu(gpu_dw, stream), fromGpu(gpu_dbias, stream)};

    std::vector<double> dw_want(C * taps, 0.0), dw_magnitude(C * taps, 0.0), dbias_want(C, 0.0), dbias_magnitude(C, 0.0);
    uint64_t dz_failures = 0;
    std::vector<uint64_t> o(rank), t(rank);
    std::vector<float> values(taps);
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
                    values[tap] = inside ? x[(n * in_positions + in) * C + channel] : 0.0F;
                    const float weight = filter[channel * taps + tap];
                    acc = tap == 0 ? weight * values[tap] : std::fmaf(weight, values[tap], acc);
                }
                const uint64_t at = (n * out_positions + out) * C + channel;
                const float d = c.epilogue == 2 ? dy[at] * ((acc + bias[channel]) > 0.0F ? 1.0F : 0.0F) : dy[at];
                if (spec.store_dz && !(result.dz[at] == stored(c.output_dtype, d))) {
                    if (dz_failures++ < 8) ADD_FAILURE() << "dZ of batch item " << n << " output " << out << " channel " << channel << ": got " << result.dz[at] << ", want " << d;
                }
                for (uint64_t tap = 0; tap < taps; ++tap) {
                    dw_want[channel * taps + tap] += static_cast<double>(d) * values[tap];
                    dw_magnitude[channel * taps + tap] += std::fabs(static_cast<double>(d) * values[tap]);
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
    // Every launch on the second kernel: at one item a set its sums are the first kernel's adds in the first kernel's
    // order, so dW, dBias and dZ are the same bits; in every dtype, at rank 3, without an activation.
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        for (const bool cube : {false, true}) {
            for (const int epilogue : {2, 1}) {
                Case c = cube ? shaped("3 x 3 x 3", 32, {6, 9, 10}, {3, 3, 3}) : several;
                c.input_dtype = c.filter_dtype = c.output_dtype = dtype;
                c.epilogue = epilogue;
                c.batch = c.active = 3;
                c.rows_per_set = 1;
                const GradientResult first_kernel = runGradient(c, 93);
                c.loop_kernel = true;
                c.name += ", the second kernel at one item a set";
                const GradientResult second_kernel = runGradient(c, 93);
                EXPECT_EQ(differingBits(second_kernel.dw, first_kernel.dw), 0U) << c.name;
                EXPECT_EQ(differingBits(second_kernel.dbias, first_kernel.dbias), 0U) << c.name;
                EXPECT_EQ(differingBits(second_kernel.dz, first_kernel.dz), 0U) << c.name;
                c.rows_per_set = 0;
                c.name += ", then at the rule's";
                (void)runGradient(c, seed++);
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

// The gradient kernel's launch: the forward's rule for its lanes; then, at rank 2 and with sums, several batch items a
// set where the launch has the rounds for it (DirectConvNdGradient::launchFor), which is the second kernel's launch.
TEST(DirectConvNd, TheGradientLaunchTakesSeveralItemsASetWhereItHasRoundsToSpare) {
    REQUIRE_CUDA_DEVICE();
    for (const ForwardSpec& forward : {hostSpec(1024, {28, 28}, {7, 7}), hostSpec(1024, {28, 28}, {3, 3}), hostSpec(96, {56, 56}, {7, 7}),
                                       hostSpec(128, {8, 28, 28}, {3, 3, 3}), hostSpec(32, {28, 28}, {5, 5})}) {
        for (bool filter_gradient : {true, false}) {
            DirectConvNd::GradientSpec spec;
            spec.forward = forward;
            spec.forward.form.reset();
            spec.forward.epilogue = Epilogue::biasRelu(forward.input_dtype);
            spec.filter_gradient = filter_gradient;
            DirectConvNdGradient conv(spec, 0);
            const ForwardLayout& layout = conv.layout();
            const auto ceilOf = [](uint64_t a, uint64_t b) { return (a + b - 1) / b; };
            for (uint64_t active : {1ULL, 4ULL, 32ULL, 100ULL, 1000ULL}) {
                // The lanes rule's launch at one item a set, which is the one-item kernel's.
                conv.setRowsPerSet(1);
                const DirectConvNdGradient::Launch one = conv.launchFor(active);
                conv.setRowsPerSet(0);
                const DirectConvNdGradient::Launch launch = conv.launchFor(active);
                conv.prepare(active);
                SCOPED_TRACE("C " + std::to_string(forward.channels) + ", " + std::to_string(forward.kernel[0]) + " taps, active " + std::to_string(active) +
                             ", " + std::to_string(one.lanes) + " lanes by the lanes rule, " + std::to_string(launch.rows_per_set) + " items a set");
                EXPECT_EQ(one.rows_per_set, 1U);
                EXPECT_EQ(one.grid_blocks, active * one.lanes * layout.blocks_per_lane);
                EXPECT_EQ(conv.residentBlocks(one), conv.residentBlocks());
                EXPECT_EQ(launch.lanes, (forward.output_size[0] + launch.steps_per_lane - 1) / launch.steps_per_lane);
                EXPECT_GE(launch.rows_per_set, 1U);
                EXPECT_LE(launch.rows_per_set, std::min<uint64_t>(active, DirectConvNd::kGradientMaxRowsPerSet));
                EXPECT_EQ(launch.grid_blocks, ceilOf(active, launch.rows_per_set) * launch.lanes * layout.blocks_per_lane);
                EXPECT_EQ(launch.sets == 0, !filter_gradient);
                const uint64_t rounds = ceilOf(one.grid_blocks, conv.residentBlocks());
                const bool asked = filter_gradient && forward.input_size.size() == 2 &&
                                   (one.lanes == 1 ? rounds >= DirectConvNd::kGradientRowsMinRounds : rounds >= DirectConvNd::kGradientOneLaneMinRounds);
                if (!asked) {
                    EXPECT_EQ(launch.rows_per_set, 1U);
                    EXPECT_EQ(launch.lanes, one.lanes);
                    continue;
                }
                // The most items a set, at one lane, that keep the second kernel's rounds times items; two or more,
                // or the lanes rule's launch.
                DirectConvNdGradient::Launch several = one;
                several.rows_per_set = 2;
                const uint64_t resident = conv.residentBlocks(several);
                const auto at = [&](uint64_t rows) { return ceilOf(ceilOf(active, rows) * layout.blocks_per_lane, resident) * rows; };
                uint64_t most = 1;
                for (uint64_t rows = 2; rows <= std::min<uint64_t>(active, DirectConvNd::kGradientMaxRowsPerSet); ++rows) {
                    if (at(rows) == at(1)) most = rows;
                }
                EXPECT_EQ(launch.rows_per_set, most);
                EXPECT_EQ(launch.lanes, most >= 2 ? 1U : one.lanes);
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
    ForwardSpec windowed = hostSpec(96, {56, 56}, {7, 7});
    windowed.form = ForwardForm::Window;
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
