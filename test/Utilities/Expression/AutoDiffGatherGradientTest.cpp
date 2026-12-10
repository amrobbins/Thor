// The gradients of the gather-like ops that read a source through an index or a view (log 63). STRIDED_VIEW_BACKWARD
// scatters its input into a zero source through a view, so its gradient reads the incoming gradient back through the
// same view.

#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"

#include "cuda_runtime.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <cstring>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                     \
    do {                                                                                          \
        int cuda_device_count_for_test = 0;                                                       \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test); \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {             \
            GTEST_SKIP() << "CUDA device is required for gather gradient tests.";                 \
        }                                                                                         \
    } while (false)

Tensor makeFp32Tensor(const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor gpu(TensorPlacement(TensorPlacement::MemDevices::GPU, 0), TensorDescriptor(DataType::FP32, dims));
    Tensor cpu(TensorPlacement(TensorPlacement::MemDevices::CPU), gpu.getDescriptor());
    std::memcpy(cpu.getMemPtr(), values.data(), values.size() * sizeof(float));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> readFloats(const Tensor& gpu, Stream& stream) {
    Tensor cpu(TensorPlacement(TensorPlacement::MemDevices::CPU), gpu.getDescriptor());
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    std::vector<float> values(gpu.getTotalNumElements());
    std::memcpy(values.data(), cpu.getMemPtr(), values.size() * sizeof(float));
    return values;
}

}  // namespace

// x [2, 2] is scattered into a [2, 3] source at offset 1 with strides {3, 1}: source elements 1, 2, 4 and 5. So x's
// gradient is dy at those elements. AutoDiff refused STRIDED_VIEW_BACKWARD before (log 62).
TEST(AutoDiffGatherGradient, StridedViewBackwardReadsTheGradientBackThroughItsView) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const Expression y = Expression::input("x").stridedViewBackward({2, 3}, {2, 2}, {3, 1}, 1);
    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x"}, "dy");

    Tensor x = makeFp32Tensor({2, 2}, {10.0f, 20.0f, 30.0f, 40.0f}, stream);
    Tensor dy = makeFp32Tensor({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, stream);
    StampedExecutionPlan plan = backward.stamp({{"x", x}, {"dy", dy}}, stream);
    plan.run();
    stream.synchronize();

    const Tensor dx = plan.output("x_grad");
    ASSERT_EQ(dx.getDimensions(), (std::vector<uint64_t>{2, 2}));
    EXPECT_EQ(readFloats(dx, stream), (std::vector<float>{2.0f, 3.0f, 5.0f, 6.0f}));
}
