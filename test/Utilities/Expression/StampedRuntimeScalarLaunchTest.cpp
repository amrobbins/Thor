// Runtime scalars through a stamped plan's launch path: values reach the kernel, a launch's values are its own even
// when several launches are queued before any completes, and a missing or extra name is reported as before. Covers the
// single fused-kernel stage given exactly its scalars (the path an optimizer update takes every batch, which hands the
// values to the runner without copying the stamp's inputs) and the general path.

#include "Utilities/Expression/FusedEquation.h"

#include "cuda_runtime.h"

#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                     \
    do {                                                                                          \
        int cuda_device_count_for_test = 0;                                                       \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test); \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {             \
            GTEST_SKIP() << "CUDA device is required for runtime scalar launch tests.";           \
        }                                                                                         \
    } while (false)

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

Tensor makeGpuTensor(const std::vector<float>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, {values.size()}));
    float* ptr = cpu.getMemPtr<float>();
    for (size_t i = 0; i < values.size(); ++i) ptr[i] = values[i];
    Tensor gpu(gpuPlacement, cpu.getDescriptor());
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> valuesOf(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const float* ptr = cpu.getMemPtr<float>();
    return std::vector<float>(ptr, ptr + cpu.getTotalNumElements());
}

void expectValues(const std::vector<float>& actual, const std::vector<float>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) EXPECT_NEAR(actual[i], expected[i], 1.0e-5f) << "at " << i;
}

std::string messageOf(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

}  // namespace

TEST(StampedRuntimeScalarLaunch, SingleFusedStageGetsEachQueuedLaunchsOwnValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression scale = Expression::runtimeScalar("scale", DataType::FP32, DataType::FP32);
    const Expression offset = Expression::runtimeScalar("offset", DataType::FP32, DataType::FP32);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", x * scale + offset}}).physicalOutputs(), 0);
    Tensor xTensor = makeGpuTensor({1.0f, 2.0f, 3.0f}, stream);
    StampedExecutionPlan plan = equation.stamp({{"x", xTensor}}, stream);
    EXPECT_EQ(plan.runtimeScalarNames(), (std::unordered_set<std::string>{"scale", "offset"}));

    Tensor first(gpuPlacement, TensorDescriptor(DataType::FP32, {3}));
    Tensor second(gpuPlacement, TensorDescriptor(DataType::FP32, {3}));
    Tensor third(gpuPlacement, TensorDescriptor(DataType::FP32, {3}));
    // Queued back to back: a launch's values are copied when it is launched, so per-launch scratch reused by the next
    // launch must not reach an earlier one.
    plan.run({{"scale", 2.0f}, {"offset", 1.0f}});
    first.copyFromAsync(plan.output("y"), stream);
    plan.run({{"scale", -1.0f}, {"offset", 10.0f}});
    second.copyFromAsync(plan.output("y"), stream);
    plan.run({{"offset", 0.5f}, {"scale", 0.0f}});
    third.copyFromAsync(plan.output("y"), stream);

    expectValues(valuesOf(first, stream), {3.0f, 5.0f, 7.0f});
    expectValues(valuesOf(second, stream), {9.0f, 8.0f, 7.0f});
    expectValues(valuesOf(third, stream), {0.5f, 0.5f, 0.5f});
}

TEST(StampedRuntimeScalarLaunch, ANameUsedTwiceIsGivenOnce) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression scale = Expression::runtimeScalar("scale", DataType::FP32, DataType::FP32);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", x * scale + scale}}).physicalOutputs(), 0);
    Tensor xTensor = makeGpuTensor({1.0f, 2.0f}, stream);
    StampedExecutionPlan plan = equation.stamp({{"x", xTensor}}, stream);

    plan.run({{"scale", 3.0f}});
    expectValues(valuesOf(plan.output("y"), stream), {6.0f, 9.0f});
}

TEST(StampedRuntimeScalarLaunch, MissingAndExtraNamesAreReported) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression scale = Expression::runtimeScalar("scale", DataType::FP32, DataType::FP32);
    const Expression offset = Expression::runtimeScalar("offset", DataType::FP32, DataType::FP32);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", x * scale + offset}}).physicalOutputs(), 0);
    Tensor xTensor = makeGpuTensor({1.0f, 2.0f}, stream);
    StampedExecutionPlan plan = equation.stamp({{"x", xTensor}}, stream);

    const std::string missing = messageOf([&]() { plan.run({{"scale", 2.0f}}); });
    EXPECT_NE(missing.find("Missing value for runtime scalar: offset"), std::string::npos) << missing;

    const std::string extra = messageOf([&]() { plan.run({{"scale", 2.0f}, {"offset", 1.0f}, {"bogus", 5.0f}}); });
    EXPECT_NE(extra.find("Unexpected runtime scalar override for stamped execution plan: bogus"), std::string::npos) << extra;

    // A wrong name in place of a right one: missing is reported first, as before.
    const std::string swapped = messageOf([&]() { plan.run({{"scale", 2.0f}, {"bogus", 1.0f}}); });
    EXPECT_NE(swapped.find("Missing value for runtime scalar: offset"), std::string::npos) << swapped;

    // The plan still runs after the failures.
    plan.run({{"scale", 2.0f}, {"offset", 1.0f}});
    expectValues(valuesOf(plan.output("y"), stream), {3.0f, 5.0f});
}

TEST(StampedRuntimeScalarLaunch, NoScalarEquationRejectsAnyName) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", x * x}}).physicalOutputs(), 0);
    Tensor xTensor = makeGpuTensor({2.0f, 3.0f}, stream);
    StampedExecutionPlan plan = equation.stamp({{"x", xTensor}}, stream);

    const std::string extra = messageOf([&]() { plan.run({{"scale", 2.0f}}); });
    EXPECT_NE(extra.find("Unexpected runtime scalar override for stamped execution plan: scale"), std::string::npos) << extra;
    plan.run();
    expectValues(valuesOf(plan.output("y"), stream), {4.0f, 9.0f});
}

TEST(StampedRuntimeScalarLaunch, MultiStagePlanTakesTheGeneralPath) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    // A reduction output beside a pointwise one: more than one stage, so the general path runs.
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression scale = Expression::runtimeScalar("scale", DataType::FP32, DataType::FP32);
    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"y", x * scale}, {"z", x.reduce_sum() * scale}}).physicalOutputs(), 0);
    Tensor xTensor = makeGpuTensor({1.0f, 2.0f, 3.0f}, stream);
    StampedExecutionPlan plan = equation.stamp({{"x", xTensor}}, stream);

    plan.run({{"scale", 2.0f}});
    expectValues(valuesOf(plan.output("y"), stream), {2.0f, 4.0f, 6.0f});
    expectValues(valuesOf(plan.output("z"), stream), {12.0f});

    const std::string extra = messageOf([&]() { plan.run({{"scale", 2.0f}, {"bogus", 1.0f}}); });
    EXPECT_NE(extra.find("Unexpected runtime scalar override for stamped execution plan: bogus"), std::string::npos) << extra;
}
