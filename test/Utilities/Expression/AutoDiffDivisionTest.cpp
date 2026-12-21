// The gradient of a quotient (AutoDiffVjp, ExprOp::DIV): d(a / b) / da = g / b and d(a / b) / db = -(g / b) (a / b).
// The divisor's term reuses g / b and the quotient, so it holds where b^2 would overflow or underflow FP32.

#include "test/Utilities/Expression/AutoDiffTestSupport.h"
#include "Utilities/Expression/AutoDiff.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"

#include "cuda_runtime.h"

#include "gtest/gtest.h"

#include <cmath>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

bool haveGpu() {
    int deviceCount = 0;
    return cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount > 0;
}

Tensor gpuTensor(const std::vector<float>& values, Stream& stream) {
    Tensor host(cpuPlacement, TensorDescriptor(DataType::FP32, {values.size()}));
    for (size_t i = 0; i < values.size(); ++i) host.getMemPtr<float>()[i] = values[i];
    Tensor device(gpuPlacement, host.getDescriptor());
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

std::vector<float> hostValues(const Tensor& device, Stream& stream) {
    Tensor host = device.clone(cpuPlacement);
    host.copyFromAsync(device, stream);
    stream.synchronize();
    return std::vector<float>(host.getMemPtr<float>(), host.getMemPtr<float>() + host.getTotalNumElements());
}

}  // namespace

TEST(AutoDiffDivision, BothGradientsMatchTheQuotientRuleIncludingWhereTheDivisorSquaredLeavesFp32) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    // Ordinary values, then divisors whose square overflows (1e25, -2e30) or underflows (1e-25) FP32.
    const std::vector<float> a = {3.0f, -1.5f, 0.75f, 3.0e25f, 4.0e30f, -4.0e-25f};
    const std::vector<float> b = {2.0f, 0.5f, -4.0f, 1.0e25f, -2.0e30f, 1.0e-25f};
    const std::vector<float> g = {1.0f, -2.0f, 0.5f, 1.0f, 3.0f, 1.0e-30f};
    const Tensor at = gpuTensor(a, stream);
    const Tensor bt = gpuTensor(b, stream);
    const Tensor gt = gpuTensor(g, stream);

    const Expression ae = Expression::input("a", DataType::FP32, DataType::FP32);
    const Expression be = Expression::input("b", DataType::FP32, DataType::FP32);
    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", ae / be}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"a", "b"}, std::string("dy"));
    auto [forwardPlan, backwardPlan] = backward.stampForwardBackwardPair({{"a", at}, {"b", bt}, {"dy", gt}}, stream);
    forwardPlan.run();
    backwardPlan.run();
    const std::vector<float> da = hostValues(backwardPlan.output("a_grad"), stream);
    const std::vector<float> db = hostValues(backwardPlan.output("b_grad"), stream);
    for (size_t i = 0; i < a.size(); ++i) {
        const double expected_da = static_cast<double>(g[i]) / b[i];
        const double expected_db = -static_cast<double>(g[i]) * a[i] / (static_cast<double>(b[i]) * b[i]);
        EXPECT_NEAR(da[i], expected_da, 1e-6 * std::fabs(expected_da)) << "element " << i;
        ASSERT_TRUE(std::isfinite(db[i])) << "element " << i;
        EXPECT_NE(db[i], 0.0f) << "element " << i;
        EXPECT_NEAR(db[i], expected_db, 1e-6 * std::fabs(expected_db)) << "element " << i;
    }
}
