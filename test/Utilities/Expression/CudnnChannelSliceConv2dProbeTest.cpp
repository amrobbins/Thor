#include "Utilities/Expression/CudnnChannelSliceConv2dProbe.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                           \
    do {                                                                                                                 \
        int cuda_device_count_for_test = 0;                                                                              \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test);                        \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {                                     \
            GTEST_SKIP() << "CUDA device is required for the cuDNN channel slice probe tests.";                           \
        }                                                                                                                \
    } while (false)

// A 3x3 at stride 1 with a ring of zeros, channels-last: x and y [N, H, W, C] in `groups` groups, w [C, 3, 3, C / groups].
constexpr uint64_t N = 2, H = 4, W = 5, C = 6, GROUPS = 3, CG = C / GROUPS;

Tensor makeGpuTensor(const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor cpu(TensorPlacement(TensorPlacement::MemDevices::CPU), TensorDescriptor(DataType::FP32, dims));
    if (cpu.getTotalNumElements() != values.size())
        throw std::runtime_error("makeGpuTensor value count mismatch.");
    auto* ptr = static_cast<float*>(cpu.getMemPtr());
    for (size_t i = 0; i < values.size(); ++i) ptr[i] = values[i];
    Tensor gpu(TensorPlacement(TensorPlacement::MemDevices::GPU, 0), cpu.getDescriptor());
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> copyToCpu(const Tensor& gpu, Stream& stream) {
    Tensor cpu(TensorPlacement(TensorPlacement::MemDevices::CPU), gpu.getDescriptor());
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const auto* ptr = static_cast<const float*>(cpu.getMemPtr());
    return std::vector<float>(ptr, ptr + cpu.getTotalNumElements());
}

std::vector<float> pattern(size_t count, int step, int modulus, float scale) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i)
        values[i] = static_cast<float>(static_cast<int>((i * static_cast<size_t>(step)) % static_cast<size_t>(modulus)) - modulus / 2) * scale;
    return values;
}

struct Reference {
    std::vector<float> y, dx, dw;
};

// Every tap of every position once: y, dX and dW of the grouped convolution together.
Reference reference(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& dy) {
    Reference r{std::vector<float>(N * H * W * C, 0.0F), std::vector<float>(N * H * W * C, 0.0F), std::vector<float>(C * 9 * CG, 0.0F)};
    for (uint64_t n = 0; n < N; ++n)
        for (uint64_t h = 0; h < H; ++h)
            for (uint64_t col = 0; col < W; ++col)
                for (uint64_t k = 0; k < C; ++k)
                    for (uint64_t tapH = 0; tapH < 3; ++tapH)
                        for (uint64_t tapW = 0; tapW < 3; ++tapW) {
                            const int64_t inH = static_cast<int64_t>(h + tapH) - 1, inW = static_cast<int64_t>(col + tapW) - 1;
                            if (inH < 0 || inW < 0 || inH >= static_cast<int64_t>(H) || inW >= static_cast<int64_t>(W))
                                continue;
                            for (uint64_t c = 0; c < CG; ++c) {
                                const size_t out = ((n * H + h) * W + col) * C + k;
                                const size_t in = ((n * H + static_cast<uint64_t>(inH)) * W + static_cast<uint64_t>(inW)) * C + (k / CG) * CG + c;
                                const size_t tap = ((k * 3 + tapH) * 3 + tapW) * CG + c;
                                r.y[out] += x[in] * w[tap];
                                r.dx[in] += dy[out] * w[tap];
                                r.dw[tap] += x[in] * dy[out];
                            }
                        }
    return r;
}

CudnnChannelSliceConv2dProbeSpec specOf(CudnnConv2dProbePass pass, uint64_t channels) {
    CudnnChannelSliceConv2dProbeSpec spec;
    spec.pass = pass;
    spec.channels_in = spec.channels_out = channels;
    spec.filter_channels = CG;
    spec.kernel_height = spec.kernel_width = 3;
    spec.spatial.pre_padding_h = spec.spatial.post_padding_h = spec.spatial.pre_padding_w = spec.spatial.post_padding_w = 1;
    spec.dtype = DataType::FP32;
    return spec;
}

void expectClose(const std::vector<float>& actual, const std::vector<float>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) ASSERT_NEAR(actual[i], expected[i], 1.0e-3F) << "at " << i;
}

struct Operands {
    std::vector<float> x = pattern(N * H * W * C, 3, 17, 0.075F);
    std::vector<float> w = pattern(C * 9 * CG, 5, 11, 0.11F);
    std::vector<float> dy = pattern(N * H * W * C, 7, 13, 0.05F);
    Reference expected = reference(x, w, dy);
};

}  // namespace

// The probe's graph with every channel is the stage's grouped convolution: each pass against the reference.
TEST(CudnnChannelSliceConv2dProbe, TheGroupedConvolutionOnPackedTensorsMatchesAReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const Operands o;
    const std::vector<uint64_t> data{N, H, W, C}, filter{C, 3, 3, CG};
    Tensor x = makeGpuTensor(data, o.x, stream), w = makeGpuTensor(filter, o.w, stream), dy = makeGpuTensor(data, o.dy, stream);

    Tensor y = makeGpuTensor(data, std::vector<float>(o.x.size(), 9.0F), stream);
    const CudnnFusedConv1dProbeResult forward = probeCudnnChannelSliceConv2d(specOf(CudnnConv2dProbePass::FORWARD, C), x, w, y, stream);
    ASSERT_TRUE(forward.supported) << forward.message;
    EXPECT_GT(forward.us, 0.0);
    expectClose(copyToCpu(y, stream), o.expected.y);

    Tensor dx = makeGpuTensor(data, std::vector<float>(o.x.size(), 9.0F), stream);
    const CudnnFusedConv1dProbeResult data_gradient =
        probeCudnnChannelSliceConv2d(specOf(CudnnConv2dProbePass::BACKWARD_DATA, C), dx, w, dy, stream);
    ASSERT_TRUE(data_gradient.supported) << data_gradient.message;
    expectClose(copyToCpu(dx, stream), o.expected.dx);

    Tensor dw = makeGpuTensor(filter, std::vector<float>(o.w.size(), 9.0F), stream);
    const CudnnFusedConv1dProbeResult filter_gradient =
        probeCudnnChannelSliceConv2d(specOf(CudnnConv2dProbePass::BACKWARD_FILTER, C), x, dw, dy, stream);
    ASSERT_TRUE(filter_gradient.supported) << filter_gradient.message;
    expectClose(copyToCpu(dw, stream), o.expected.dw);
}

// The first group's convolution read and written in place in the wide tensors. Whether cuDNN has an engine for tensors
// whose channel stride leaves channels out is the probe's question, so a refusal is a finding and not a failure; a pass it
// does run must give the group's results and leave the tensor's other channels as they were.
TEST(CudnnChannelSliceConv2dProbe, AGroupsConvolutionInPlaceGivesTheGroupsResultsAndLeavesTheOtherChannels) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const Operands o;
    const std::vector<uint64_t> data{N, H, W, C}, filter{CG, 3, 3, CG};
    const std::vector<float> firstFilters(o.w.begin(), o.w.begin() + static_cast<std::ptrdiff_t>(CG * 9 * CG));
    Tensor x = makeGpuTensor(data, o.x, stream), w = makeGpuTensor(filter, firstFilters, stream), dy = makeGpuTensor(data, o.dy, stream);
    const auto expectTheGroupAndTheRestKept = [&](const std::vector<float>& actual, const std::vector<float>& expected) {
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < actual.size(); ++i) {
            if (i % C < CG)
                ASSERT_NEAR(actual[i], expected[i], 1.0e-3F) << "at " << i;
            else
                ASSERT_EQ(actual[i], 9.0F) << "a channel outside the group changed, at " << i;
        }
    };

    Tensor y = makeGpuTensor(data, std::vector<float>(o.x.size(), 9.0F), stream);
    const CudnnFusedConv1dProbeResult forward = probeCudnnChannelSliceConv2d(specOf(CudnnConv2dProbePass::FORWARD, CG), x, w, y, stream);
    if (forward.supported)
        expectTheGroupAndTheRestKept(copyToCpu(y, stream), o.expected.y);
    else
        std::printf("[probe] in-place forward not supported: %s\n", forward.message.c_str());

    Tensor dx = makeGpuTensor(data, std::vector<float>(o.x.size(), 9.0F), stream);
    const CudnnFusedConv1dProbeResult data_gradient =
        probeCudnnChannelSliceConv2d(specOf(CudnnConv2dProbePass::BACKWARD_DATA, CG), dx, w, dy, stream);
    if (data_gradient.supported)
        expectTheGroupAndTheRestKept(copyToCpu(dx, stream), o.expected.dx);
    else
        std::printf("[probe] in-place backward-data not supported: %s\n", data_gradient.message.c_str());

    Tensor dw = makeGpuTensor(filter, std::vector<float>(firstFilters.size(), 9.0F), stream);
    const CudnnFusedConv1dProbeResult filter_gradient =
        probeCudnnChannelSliceConv2d(specOf(CudnnConv2dProbePass::BACKWARD_FILTER, CG), x, dw, dy, stream);
    if (filter_gradient.supported)
        expectClose(copyToCpu(dw, stream), std::vector<float>(o.expected.dw.begin(), o.expected.dw.begin() + static_cast<std::ptrdiff_t>(CG * 9 * CG)));
    else
        std::printf("[probe] in-place backward-filter not supported: %s\n", filter_gradient.message.c_str());
}

// Operands that do not match the spec are refused before cuDNN sees them.
TEST(CudnnChannelSliceConv2dProbe, RefusesOperandsThatDoNotMatchTheSpec) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const Operands o;
    const std::vector<uint64_t> data{N, H, W, C};
    Tensor x = makeGpuTensor(data, o.x, stream), y = makeGpuTensor(data, o.x, stream);
    Tensor w = makeGpuTensor({C, 3, 3, CG}, o.w, stream);
    // More channels than the tensors hold.
    EXPECT_THROW((void)probeCudnnChannelSliceConv2d(specOf(CudnnConv2dProbePass::FORWARD, 2 * C), x, w, y, stream), std::invalid_argument);
    // A filter of another convolution's shape.
    EXPECT_THROW((void)probeCudnnChannelSliceConv2d(specOf(CudnnConv2dProbePass::FORWARD, CG), x, w, y, stream), std::invalid_argument);
}
