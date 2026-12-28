#include "Utilities/Expression/CudnnConvNdPassProbe.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                           \
    do {                                                                                                                 \
        int cuda_device_count_for_test = 0;                                                                              \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test);                        \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {                                     \
            GTEST_SKIP() << "CUDA device is required for the cuDNN convNd pass probe tests.";                             \
        }                                                                                                                \
    } while (false)

// A grouped convolution at stride 1 with as many zeros behind an axis as before it, channels-last: x [N, D, H, W, C],
// w [K, TD, TH, TW, C / groups], y [N, D, H, W, K]. Rank 2 is depth 1 with one depth tap.
struct Geometry {
    uint64_t n, d, h, w, c, k, groups, td, th, tw;
    int64_t dilation;
    uint64_t positions() const { return n * d * h * w; }
    uint64_t taps() const { return td * th * tw; }
    uint64_t groupInputs() const { return c / groups; }
    uint64_t groupOutputs() const { return k / groups; }
    int64_t padding(uint64_t axis_taps) const { return dilation * static_cast<int64_t>(axis_taps - 1) / 2; }
};

const Geometry kRank3{2, 2, 3, 4, 6, 9, 3, 3, 3, 3, 1};  // 2 inputs and 3 outputs a group
const Geometry kRank2{2, 1, 5, 4, 4, 4, 2, 1, 3, 3, 2};  // dilation 2

std::vector<float> pattern(size_t count, int step, int modulus, float scale) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i)
        values[i] = static_cast<float>(static_cast<int>((i * static_cast<size_t>(step)) % static_cast<size_t>(modulus)) - modulus / 2) * scale;
    return values;
}

// Calls visit(output element, input element, filter element) for every tap of every output that reads inside x.
template <typename Visit>
void forEachTap(const Geometry& g, Visit visit) {
    const int64_t pd = g.padding(g.td), ph = g.padding(g.th), pw = g.padding(g.tw);
    for (uint64_t n = 0; n < g.n; ++n)
        for (uint64_t od = 0; od < g.d; ++od)
            for (uint64_t oh = 0; oh < g.h; ++oh)
                for (uint64_t ow = 0; ow < g.w; ++ow)
                    for (uint64_t k = 0; k < g.k; ++k)
                        for (uint64_t a = 0; a < g.td; ++a)
                            for (uint64_t b = 0; b < g.th; ++b)
                                for (uint64_t e = 0; e < g.tw; ++e) {
                                    const int64_t id = static_cast<int64_t>(od) + g.dilation * static_cast<int64_t>(a) - pd;
                                    const int64_t ih = static_cast<int64_t>(oh) + g.dilation * static_cast<int64_t>(b) - ph;
                                    const int64_t iw = static_cast<int64_t>(ow) + g.dilation * static_cast<int64_t>(e) - pw;
                                    if (id < 0 || ih < 0 || iw < 0 || id >= static_cast<int64_t>(g.d) || ih >= static_cast<int64_t>(g.h) ||
                                        iw >= static_cast<int64_t>(g.w))
                                        continue;
                                    const uint64_t group = k / g.groupOutputs();
                                    for (uint64_t c = 0; c < g.groupInputs(); ++c) {
                                        const size_t out = (((n * g.d + od) * g.h + oh) * g.w + ow) * g.k + k;
                                        const size_t in = (((n * g.d + static_cast<uint64_t>(id)) * g.h + static_cast<uint64_t>(ih)) * g.w +
                                                           static_cast<uint64_t>(iw)) * g.c + group * g.groupInputs() + c;
                                        const size_t tap = ((k * g.td + a) * g.th + b) * g.tw + e;
                                        visit(out, in, tap * g.groupInputs() + c);
                                    }
                                }
}

std::vector<float> forwardReference(const Geometry& g, const std::vector<float>& x, const std::vector<float>& w) {
    std::vector<float> y(g.positions() * g.k, 0.0F);
    forEachTap(g, [&](size_t out, size_t in, size_t tap) { y[out] += x[in] * w[tap]; });
    return y;
}

std::vector<float> backwardDataReference(const Geometry& g, const std::vector<float>& dy, const std::vector<float>& w) {
    std::vector<float> dx(g.positions() * g.c, 0.0F);
    forEachTap(g, [&](size_t out, size_t in, size_t tap) { dx[in] += dy[out] * w[tap]; });
    return dx;
}

// The convolution the other way round: g's outputs its inputs.
Geometry transposed(const Geometry& g) {
    Geometry t = g;
    t.c = g.k;
    t.k = g.c;
    return t;
}

// Small multiples of 1/16 and 1/8, so that every product and sum is exact on any of cuDNN's plans: an FP32 convolution may run on TF32
// tensor cores (barFrontendConvolutionPlans), which cut an operand to 10 bits of mantissa. A wrong sum is off by 1/128 at least.
struct Operands {
    explicit Operands(const Geometry& g)
        : x(pattern(g.positions() * g.c, 3, 17, 0.0625F)),
          w(pattern(g.k * g.taps() * g.groupInputs(), 5, 11, 0.125F)),
          y(forwardReference(g, x, w)),
          w_transposed(forwardAsBackwardDataFilter(w, g.k, g.taps(), g.groupInputs(), g.groups)) {}
    std::vector<float> x, w, y, w_transposed;
};

void expectClose(const std::vector<float>& actual, const std::vector<float>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) ASSERT_NEAR(actual[i], expected[i], 1.0e-3F) << "at " << i;
}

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

// The tensors' dims: rank 3 as they are, rank 2 (depth 1, one depth tap) without the depth.
std::vector<uint64_t> dataDims(const Geometry& g, uint64_t channels) {
    return g.td == 1 && g.d == 1 ? std::vector<uint64_t>{g.n, g.h, g.w, channels} : std::vector<uint64_t>{g.n, g.d, g.h, g.w, channels};
}
std::vector<uint64_t> filterDims(const Geometry& g, uint64_t outputs, uint64_t group_inputs) {
    return g.td == 1 && g.d == 1 ? std::vector<uint64_t>{outputs, g.th, g.tw, group_inputs}
                                 : std::vector<uint64_t>{outputs, g.td, g.th, g.tw, group_inputs};
}

CudnnConvNdPassProbeSpec specOf(const Geometry& g, CudnnConv2dProbePass pass) {
    CudnnConvNdPassProbeSpec spec;
    spec.pass = pass;
    const bool rank2 = g.td == 1 && g.d == 1;
    for (const uint64_t axis_taps : rank2 ? std::vector<uint64_t>{g.th, g.tw} : std::vector<uint64_t>{g.td, g.th, g.tw}) {
        spec.stride.push_back(1);
        spec.dilation.push_back(g.dilation);
        spec.pre_padding.push_back(g.padding(axis_taps));
        spec.post_padding.push_back(g.padding(axis_taps));
    }
    spec.dtype = DataType::FP32;
    return spec;
}

void expectTheForwardBothWays(const Geometry& g) {
    Stream stream(0);
    const Operands o(g);
    Tensor x = makeGpuTensor(dataDims(g, g.c), o.x, stream);
    Tensor w = makeGpuTensor(filterDims(g, g.k, g.groupInputs()), o.w, stream);

    // The forward as cuDNN's forward.
    Tensor y = makeGpuTensor(dataDims(g, g.k), std::vector<float>(o.y.size(), 9.0F), stream);
    const CudnnFusedConv1dProbeResult forward = probeCudnnConvNdPass(specOf(g, CudnnConv2dProbePass::FORWARD), x, w, y, stream);
    ASSERT_TRUE(forward.supported) << forward.message;
    EXPECT_GT(forward.us, 0.0);
    expectClose(copyToCpu(y, stream), o.y);

    // With a step that does nothing behind it, and of any size, where cuDNN takes that graph: the same values.
    for (const CudnnBehindPass step : {CudnnBehindPass::NOTHING, CudnnBehindPass::IDENTITY, CudnnBehindPass::ZERO_BIAS}) {
        for (const bool any_size : {false, true}) {
            SCOPED_TRACE("step " + std::to_string(static_cast<int>(step)) + (any_size ? ", of any size" : ""));
            CudnnConvNdPassProbeSpec with_step = specOf(g, CudnnConv2dProbePass::FORWARD);
            with_step.behind = step;
            with_step.any_size = any_size;
            y = makeGpuTensor(dataDims(g, g.k), std::vector<float>(o.y.size(), 9.0F), stream);
            const CudnnFusedConv1dProbeResult behind = probeCudnnConvNdPass(with_step, x, w, y, stream);
            if (behind.supported) expectClose(copyToCpu(y, stream), o.y);
            else EXPECT_FALSE(behind.message.empty());
        }
    }

    // The same values as the backward-data pass of the convolution the other way round: x where its dY is, the result
    // where its dX is, the filter transposed.
    Tensor w_transposed = makeGpuTensor(filterDims(g, g.c, g.groupOutputs()), o.w_transposed, stream);
    Tensor y_again = makeGpuTensor(dataDims(g, g.k), std::vector<float>(o.y.size(), 9.0F), stream);
    const CudnnFusedConv1dProbeResult as_backward_data =
        probeCudnnConvNdPass(specOf(g, CudnnConv2dProbePass::BACKWARD_DATA), y_again, w_transposed, x, stream);
    ASSERT_TRUE(as_backward_data.supported) << as_backward_data.message;
    expectClose(copyToCpu(y_again, stream), o.y);

    // Nothing is asked of cuDNN behind a grouped backward-data pass, nor behind a filter gradient.
    CudnnConvNdPassProbeSpec refused = specOf(g, CudnnConv2dProbePass::BACKWARD_DATA);
    refused.behind = CudnnBehindPass::ZERO_BIAS;
    EXPECT_FALSE(probeCudnnConvNdPass(refused, y_again, w_transposed, x, stream).supported);
    refused = specOf(g, CudnnConv2dProbePass::BACKWARD_FILTER);
    refused.behind = CudnnBehindPass::ZERO_BIAS;
    EXPECT_FALSE(probeCudnnConvNdPass(refused, x, w, y, stream).supported);
}

}  // namespace

// No GPU: the identity itself, on the host's references.
TEST(CudnnConvNdPassProbe, TheTransposedFilterMakesTheForwardABackwardDataPass) {
    for (const Geometry& g : {kRank3, kRank2}) {
        const Operands o(g);
        expectClose(backwardDataReference(transposed(g), o.x, o.w_transposed), o.y);
    }
    EXPECT_THROW((void)forwardAsBackwardDataFilter(std::vector<float>(10), 9, 27, 2, 3), std::invalid_argument);
}

TEST(CudnnConvNdPassProbe, ARank3GroupedForwardRunsAsItselfAndAsABackwardDataPass) {
    REQUIRE_CUDA_DEVICE();
    expectTheForwardBothWays(kRank3);
}

TEST(CudnnConvNdPassProbe, ARank2DilatedGroupedForwardRunsAsItselfAndAsABackwardDataPass) {
    REQUIRE_CUDA_DEVICE();
    expectTheForwardBothWays(kRank2);
}

TEST(CudnnConvNdPassProbe, RefusesOperandsThatDoNotMatchTheSpec) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const Geometry& g = kRank3;
    const Operands o(g);
    Tensor x = makeGpuTensor(dataDims(g, g.c), o.x, stream), y = makeGpuTensor(dataDims(g, g.k), o.y, stream);
    Tensor w = makeGpuTensor(filterDims(g, g.k, g.groupInputs()), o.w, stream);
    // A filter of another convolution's outputs.
    Tensor w_transposed = makeGpuTensor(filterDims(g, g.c, g.groupOutputs()), o.w_transposed, stream);
    EXPECT_THROW((void)probeCudnnConvNdPass(specOf(g, CudnnConv2dProbePass::FORWARD), x, w_transposed, y, stream), std::invalid_argument);
    // Attributes of another rank.
    CudnnConvNdPassProbeSpec spec = specOf(g, CudnnConv2dProbePass::FORWARD);
    spec.stride.pop_back();
    EXPECT_THROW((void)probeCudnnConvNdPass(spec, x, w, y, stream), std::invalid_argument);
}
