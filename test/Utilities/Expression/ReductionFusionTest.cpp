// A reduction and what makes its input as one kernel (StampedExecutionPlan::fuseReductions and fusionWithSumOf,
// FusableKRSum.h): what the kernel's text holds, which stages of a plan it is made of, and, on a device, that it gives what the
// two kernels give.

#include "DeepLearning/Implementation/Layers/Loss/LossGradientExpression.h"
#include "DeepLearning/Implementation/Layers/Metrics/ReductionMetrics.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledEquation.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusableKernels.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/KernelStitcher.h"
#include "Utilities/Expression/PlanFusion.h"
#include "Utilities/Expression/StageFusion.h"
#include "Utilities/TensorOperations/Reduction/KR/FusableKRSum.h"
#include "Utilities/TensorOperations/Reduction/Reducer.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;
using KernelStitcher::KernelSource;
using KernelStitcher::PortAccess;
using KernelStitcher::StitchedKernel;
namespace KR = ThorImplementation::ReductionInternal::KR;
namespace Metrics = ThorImplementation::ReductionMetricDetail;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                        \
    do {                                                                                                             \
        int cuda_device_count_for_test = 0;                                                                          \
        if (cudaGetDeviceCount(&cuda_device_count_for_test) != cudaSuccess || cuda_device_count_for_test <= 0) {     \
            GTEST_SKIP() << "A CUDA device is required for a fused reduction's launch.";                             \
        }                                                                                                            \
    } while (false)

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

Expression input(const std::string& name) { return Expression::input(name, DataType::FP32, DataType::FP32); }

// (a - b)^2 v on [rows, columns], v a value a row, into `raw`.
KernelSource squaredDifference(DataType operands, DataType raw, uint64_t rows, uint64_t columns) {
    const Expression difference = input("a") - input("b");
    const uint64_t elements = rows * columns;
    return fusablePointwise("loss", Expression::outputs({{"raw", difference * difference * input("v")}}).physicalOutputs(),
                            {{"a", {"a", operands, elements}}, {"b", {"b", operands, elements}}, {"v", {"v", DataType::FP32, rows, /*by_row=*/true}}}, {{"raw", {"raw", raw, elements}}})
        .source;
}

// One row of all elements, in chunks (a Split) of `chunk` elements.
KR::KRSegmentShape splitOf(uint64_t elements, uint64_t chunk, uint64_t element_bytes) {
    KR::KRSegmentShape shape;
    shape.rows = 1;
    shape.row_bytes = elements * element_bytes;
    shape.chunk_bytes = chunk * element_bytes;
    shape.group_lanes = KR::KR_THREADS;
    return shape;
}

bool takes(const StitchedKernel& kernel, const std::string& tensor) {
    for (const StitchedKernel::Argument& argument : kernel.arguments)
        if (!argument.is_scalar && argument.name == tensor) return true;
    return false;
}

float valueOf(uint64_t i) { return static_cast<float>(static_cast<int>((i * 2654435761ULL >> 7) % 2001) - 900) / 997.0f; }

Tensor filled(DataType dtype, const std::vector<uint64_t>& dims, uint64_t seed, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtype, dims));
    for (uint64_t i = 0; i < cpu.getTotalNumElements(); ++i) {
        const float value = valueOf(seed * 7919 + i);
        if (dtype == DataType::FP32) cpu.getMemPtr<float>()[i] = value;
        if (dtype == DataType::BF16) cpu.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(value);
        if (dtype == DataType::FP16) cpu.getMemPtr<__half>()[i] = __float2half(value);
    }
    Tensor gpu(gpuPlacement, TensorDescriptor(dtype, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

// 1 for the valid examples, which are not all of them.
Tensor validity(std::vector<uint64_t> dims, Stream& stream) {
    for (size_t axis = 1; axis < dims.size(); ++axis) dims[axis] = 1;
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
    for (uint64_t i = 0; i < dims.front(); ++i) cpu.getMemPtr<float>()[i] = i < (3 * dims.front() + 3) / 4 ? 1.0f : 0.0f;
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> valuesOf(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    return {cpu.getMemPtr<float>(), cpu.getMemPtr<float>() + cpu.getTotalNumElements()};
}

std::vector<uint8_t> bytesOf(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    // By void: a typed pointer has to be of the tensor's dtype.
    const uint8_t* const bytes = static_cast<const uint8_t*>(cpu.getMemPtr<void>());
    return {bytes, bytes + cpu.getArraySizeInBytes()};
}

// The expression's plan as it is and with its reductions fused: as many as `fused`, and the same values but for the order
// of a sum and the rounding of what is added up.
void expectFusedGivesTheSame(const Outputs& outputs, const std::unordered_map<std::string, Tensor>& inputs, size_t fused, double tolerance, Stream& stream) {
    const FusedEquation equation = FusedEquation::compile(outputs.physicalOutputs(), 0);
    const StampedExecutionPlan plain = equation.stamp(inputs, stream);
    const ScopedKernelFusion keeps_offers(true);
    StampedExecutionPlan plan = equation.stamp(inputs, stream);
    ASSERT_EQ(plan.fuseReductions(), fused);
    for (int run = 0; run < 2; ++run) {
        plain.runOn(stream);
        plan.runOn(stream);
        for (const std::string& name : plan.outputNames()) {
            const std::vector<float> want = valuesOf(plain.output(name), stream), got = valuesOf(plan.output(name), stream);
            ASSERT_EQ(want.size(), got.size());
            for (size_t i = 0; i < want.size(); ++i) ASSERT_NEAR(got[i], want[i], tolerance * std::max(1.0, std::abs(static_cast<double>(want[i])))) << name << "[" << i << "]";
        }
    }
}

}  // namespace

TEST(ReductionFusion, AnInputOfOneValueARowIsReadByItsRow) {
    const PhysicalOutputs outputs = Expression::outputs({{"y", input("a") * input("v")}}).physicalOutputs();
    const auto payload = std::make_shared<CompiledEquation>();
    std::vector<uint32_t> ids;
    for (const NamedInput& of : outputs.expr->inputs) ids.push_back(of.slot);
    const CompiledExecutionStage stage(*outputs.expr, payload, ids, {{.name = "y", .local_node_idx = outputs.outputs.front().node_idx, .value_id = 2}});
    const auto fusionOf = [&](const std::vector<uint64_t>& dims, const std::vector<uint64_t>& of_v) {
        std::vector<StageFusionTensor> inputs;
        for (const NamedInput& of : outputs.expr->inputs) inputs.push_back({of.name, DataType::FP32, of.name == "v" ? of_v : dims});
        return payload->stageFusion(stage, inputs, {{"y", DataType::FP32, dims}});
    };
    const auto accessOfV = [](const StageFusion& fusion) {
        for (const KernelStitcher::KernelPort& port : fusion.kernels.at(0).source.inputs)
            if (port.tensor == "v") return port.access;
        return PortAccess::Other;
    };
    for (const auto& [dims, of_v] : std::vector<std::pair<std::vector<uint64_t>, std::vector<uint64_t>>>{{{32, 8}, {32, 1}}, {{8, 8}, {8, 1}}, {{4, 6, 8}, {4, 1, 1}}, {{4, 6, 8}, {4, 6, 1}}, {{1, 8}, {1, 1}}}) {
        const StageFusion fusion = fusionOf(dims, of_v);
        ASSERT_TRUE(fusion.fusable()) << fusion.why_not;
        EXPECT_EQ(accessOfV(fusion), PortAccess::Row);
        const StitchedKernel kernel = KernelStitcher::stitch({fusion.kernels[0].source}, {"y"});
        EXPECT_NE(kernel.source.find("static_cast<unsigned int>(at) / "), std::string::npos) << kernel.source;
    }
    EXPECT_EQ(accessOfV(fusionOf({32, 8}, {1, 8})), PortAccess::Channel);
    EXPECT_EQ(accessOfV(fusionOf({32, 1}, {32, 1})), PortAccess::Elementwise);
    EXPECT_FALSE(fusionOf({4, 6, 8}, {1, 6, 1}).fusable());
    // Rows of an odd number of elements: a slot of one, for it may not cross them.
    EXPECT_EQ(KernelStitcher::stitch({fusionOf({32, 7}, {32, 1}).kernels.at(0).source}, {"y"}).elements_per_slot, 1u);
}

TEST(ReductionFusion, ASumTakesWhatMakesItsInput) {
    const uint64_t rows = 64, columns = 768, elements = rows * columns;
    for (const auto& [operands, raw, slot] : std::vector<std::tuple<DataType, DataType, uint32_t>>{
             {DataType::FP32, DataType::FP32, 1}, {DataType::BF16, DataType::BF16, 2}, {DataType::BF16, DataType::FP32, 2}, {DataType::FP32, DataType::BF16, 1}}) {
        const KernelSource values = squaredDifference(operands, raw, rows, columns);
        const uint64_t bytes = raw == DataType::FP32 ? 4 : 2;
        const FusableKernel sum = KR::fusableKRSum(splitOf(elements, 4096, bytes), raw, "raw", "partials", 1.0f);
        ASSERT_EQ(KernelStitcher::whyNotFused({values}, sum.source), "");
        const StitchedKernel kernel = KernelStitcher::stitch({values, sum.source}, {});
        EXPECT_EQ(kernel.owner, 1);
        EXPECT_EQ(kernel.elements_per_slot, slot);
        EXPECT_NE(kernel.source.find("#define THOR_STITCH_SLOT " + std::to_string(slot) + "\n"), std::string::npos);
        // The values are no tensor and are rounded to no dtype; the validity is read by its row.
        EXPECT_FALSE(takes(kernel, "raw"));
        for (const char* const tensor : {"a", "b", "v", "partials"}) EXPECT_TRUE(takes(kernel, tensor)) << tensor;
        EXPECT_EQ(kernel.source.find("toBf16"), std::string::npos);
        EXPECT_NE(kernel.source.find("/ 768u"), std::string::npos);
        EXPECT_EQ(kernel.source.find("@stitch"), std::string::npos);
        // Where they are read elsewhere too, they are.
        EXPECT_TRUE(takes(KernelStitcher::stitch({values, sum.source}, {"raw"}), "raw"));
    }
}

TEST(ReductionFusion, ASlotCrossesNoRow) {
    const uint64_t rows = 64, columns = 129;
    const FusableKernel sum = KR::fusableKRSum(splitOf(rows * columns, 4096, 2), DataType::BF16, "raw", "partials", 1.0f);
    EXPECT_EQ(KernelStitcher::stitch({squaredDifference(DataType::BF16, DataType::BF16, rows, columns), sum.source}, {}).elements_per_slot, 1u);
}

TEST(ReductionFusion, ABf16SumIsNotRunByItself) {
    const FusableKernel bf16 = KR::fusableKRSum(splitOf(8192, 4096, 2), DataType::BF16, "raw", "partials", 1.0f);
    EXPECT_THROW((void)KernelStitcher::stitch({bf16.source}, {}), std::invalid_argument);
    const FusableKernel fp32 = KR::fusableKRSum(splitOf(8192, 4096, 4), DataType::FP32, "raw", "partials", 1.0f);
    EXPECT_NE(KernelStitcher::stitch({fp32.source}, {}).source.find("__ldg(words + w)"), std::string::npos);
    EXPECT_NE(KR::whyNoFusableKRSum(splitOf(8192, 4096, 1), DataType::FP8_E4M3), "");
}

TEST(ReductionFusion, MetricsAreWhatTheirStagesGive) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    for (const std::vector<uint64_t>& dims : std::vector<std::vector<uint64_t>>{{4096, 1024}, {33, 129}, {64, 3, 16}, {256, 1}, {1, 4096}}) {
        const std::vector<uint64_t> axes = Metrics::allAxes(dims.size()), squeezed = Metrics::squeezeAllButOneAxis(dims.size());
        const Tensor valid = validity(dims, stream);
        const Expression v = input("v");
        for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP16}) {
            SCOPED_TRACE(std::to_string(dims[0]) + " x " + std::to_string(dims[1]) + " " + TensorDescriptor::getElementTypeName(dtype));
            const Tensor a = filled(dtype, dims, 1, stream), b = filled(dtype, dims, 2, stream);
            const Expression values = Expression::input("a", DataType::FP32, dtype);
            for (const ExprOp op : {ExprOp::REDUCE_AVG, ExprOp::REDUCE_SUM})
                expectFusedGivesTheSame(Expression::outputs({{"metric", Metrics::reduceValidValues(values, v, op, dtype, dims, axes, squeezed)}}), {{"a", a}, {"v", valid}}, 1, 1e-4, stream);
            const Expression difference = input("a") - input("b");
            const Expression loss = (difference * difference * v).reduce_sum(axes, squeezed, DataType::FP32) / v.reduce_sum(axes, squeezed, DataType::FP32);
            expectFusedGivesTheSame(Expression::outputs({{"loss", loss}}), {{"a", a}, {"b", b}, {"v", valid}}, 1, 1e-4, stream);
        }
    }
}

TEST(ReductionFusion, RowsSumsAreWhatTheirStagesGive) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const Expression difference = input("a") - input("b");
    // Rows from a few lanes' to many chunks'.
    for (const std::vector<uint64_t>& dims : std::vector<std::vector<uint64_t>>{{4096, 64}, {2048, 1000}, {300, 4096}, {512, 16384}, {3, 1048576}})
        for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
            SCOPED_TRACE(std::to_string(dims[0]) + " x " + std::to_string(dims[1]) + " " + TensorDescriptor::getElementTypeName(dtype));
            expectFusedGivesTheSame(Expression::outputs({{"loss", (difference * difference).reduce_sum({1}, {}, DataType::FP32)}}),
                                    {{"a", filled(dtype, dims, 1, stream)}, {"b", filled(dtype, dims, 2, stream)}}, 1, 1e-4, stream);
        }
}

TEST(ReductionFusion, WhatIsReadElsewhereOrHasOptedOutIsNotFused) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<uint64_t> dims = {256, 512};
    const std::unordered_map<std::string, Tensor> inputs = {{"a", filled(DataType::FP32, dims, 1, stream)}, {"b", filled(DataType::FP32, dims, 2, stream)}};
    const Expression difference = input("a") - input("b"), values = difference * difference, sum = values.reduce_sum({0, 1}, {0}, DataType::FP32);
    expectFusedGivesTheSame(Expression::outputs({{"sum", sum}, {"values", values}}), inputs, 0, 0.0, stream);
    expectFusedGivesTheSame(Expression::outputs({{"sum", sum}}).withoutKernelFusion(), inputs, 0, 0.0, stream);
    // No kernel of a mean's division, and none of a maximum, takes its input so.
    expectFusedGivesTheSame(Expression::outputs({{"mean", values.reduce_mean({0, 1}, {0}, DataType::FP32)}}), inputs, 0, 0.0, stream);
    expectFusedGivesTheSame(Expression::outputs({{"max", values.reduce_max({0, 1}, {0}, DataType::FP32)}}), inputs, 0, 0.0, stream);
    // Without the scope the stamp keeps no offers.
    const FusedEquation equation = FusedEquation::compile(Expression::outputs({{"sum", sum}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp(inputs, stream);
    EXPECT_EQ(plan.fuseReductions(), 0u);
}

// Autodiff seeds a loss's gradient with a tensor of ones, which is one constant at each element.
TEST(ReductionFusion, ATensorOfOneConstantIsReadAsTheConstant) {
    const std::vector<uint64_t> dims = {32, 8};
    const Expression difference = input("a") - input("b");
    const PhysicalOutputs outputs = Expression::outputs({{"y", difference * Expression::fill(3.0, dims)}}).physicalOutputs();
    const auto payload = std::make_shared<CompiledEquation>();
    std::vector<uint32_t> ids;
    std::vector<StageFusionTensor> inputs;
    for (const NamedInput& of : outputs.expr->inputs) {
        ids.push_back(of.slot);
        inputs.push_back({of.name, DataType::FP32, dims});
    }
    const CompiledExecutionStage stage(*outputs.expr, payload, ids, {{.name = "y", .local_node_idx = outputs.outputs.front().node_idx, .value_id = 2}});
    const StageFusion fusion = payload->stageFusion(stage, inputs, {{"y", DataType::FP32, dims}});
    ASSERT_TRUE(fusion.fusable()) << fusion.why_not;
    EXPECT_NE(KernelStitcher::stitch({fusion.kernels.at(0).source}, {"y"}).source.find("3.0f"), std::string::npos);
}

// A loss's plan, with its gradient as in training and without, and the reduction its shaper runs: apart, and with the sum
// made in the loss's kernel, which then leaves the raw loss as it was.
TEST(ReductionFusion, ALossesSumIsMadeAsTheLossIs) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const Expression difference = input("a") - input("b");
    const DynamicExpression loss = DynamicExpression::fromExpressionDefinition(ExpressionDefinition::fromOutputs(
        Expression::outputs({{"loss", (difference * difference).withOutputDType(DataType::FP32)}})));
    const auto stamped = [&](const DynamicExpression& expression, const DynamicExpression::TensorMap& inputs, const DynamicExpression::TensorMap& outputs) {
        return expression.prepare(inputs, outputs, stream).stamp(outputs);
    };
    for (const std::vector<uint64_t>& dims : std::vector<std::vector<uint64_t>>{{4096, 1024}, {8, 131072}, {300, 129}, {256, 1}, {1, 4096}})
        for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP16})
            for (const bool gradient : {false, true})
                for (const bool per_example : {false, true}) {
                    if (per_example && dims[1] == 1) continue;  // the raw loss is what is reported
                    SCOPED_TRACE(std::to_string(dims[0]) + " x " + std::to_string(dims[1]) + " " + TensorDescriptor::getElementTypeName(dtype) + (gradient ? ", gradient" : "") +
                                 (per_example ? ", per example" : ""));
                    const DynamicExpression::TensorMap inputs = {{"a", filled(dtype, dims, 1, stream)}, {"b", filled(dtype, dims, 2, stream)}};
                    const DynamicExpression expression =
                        gradient ? autodiffLossAndGradientExpression(loss, {"a"}, {{lossGradientName("a"), dtype}}, "ReductionFusionTest") : loss;
                    const auto outputs = [&]() {
                        DynamicExpression::TensorMap map = {{"loss", Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, dims))}};
                        if (gradient) map.emplace(lossGradientName("a"), Tensor(gpuPlacement, TensorDescriptor(dtype, dims)));
                        return map;
                    };
                    const DynamicExpression::TensorMap apart = outputs(), fused = outputs();
                    const Tensor want(gpuPlacement, TensorDescriptor(DataType::FP32, {per_example ? dims[0] : 1, 1})), got(gpuPlacement, want.getDescriptor());
                    const Reducer reducer(ReductionOp::Sum, per_example ? std::vector<uint32_t>{1} : std::vector<uint32_t>{0, 1}, DataType::FP32, 1.0f);
                    const std::shared_ptr<StampedReducer> sum_apart = reducer.stamp(apart.at("loss"), want, stream), sum = reducer.stamp(fused.at("loss"), got, stream);
                    const float scale = per_example ? 1.0f : 1.0f / static_cast<float>(dims[0]);
                    ASSERT_TRUE(sum->fusableSum().has_value());
                    const bool split = sum->fusableSum()->shape.staged();
                    const Tensor sums = split ? sum->fusedSumPartials() : got;

                    const StampedExecutionPlan plain = stamped(expression, inputs, apart);
                    EXPECT_EQ(plain.fusionWithSumOf(apart.at("loss"), *sum_apart, want, scale), nullptr);  // keeps no offers
                    const ScopedKernelFusion keeps_offers(true);
                    StampedExecutionPlan plan = stamped(expression, inputs, fused);
                    const std::shared_ptr<const PlanFusion> as_one = plan.fusionWithSumOf(fused.at("loss"), *sum, sums, scale);
                    ASSERT_NE(as_one, nullptr);
                    // What the loss is made of is not where its sum may go.
                    EXPECT_EQ(plan.fusionWithSumOf(fused.at("loss"), *sum, inputs.at("a"), scale), nullptr);

                    Tensor raw = fused.at("loss");
                    raw.memsetAsync(stream, 0x41);
                    const std::vector<float> untouched = valuesOf(raw, stream);
                    plain.runOn(stream);
                    sum_apart->runOn(stream, scale);
                    plan.runFused(*as_one);
                    sum->finishFusedSumOn(sums, stream, scale);
                    const std::vector<float> wanted = valuesOf(want, stream), made = valuesOf(got, stream);
                    ASSERT_EQ(wanted.size(), made.size());
                    for (size_t i = 0; i < wanted.size(); ++i) ASSERT_NEAR(made[i], wanted[i], 1e-5 * std::max(1.0, std::abs(static_cast<double>(wanted[i])))) << i;
                    EXPECT_TRUE(valuesOf(raw, stream) == untouched);
                    if (gradient) {
                        EXPECT_TRUE(bytesOf(fused.at(lossGradientName("a")), stream) == bytesOf(apart.at(lossGradientName("a")), stream));
                    }
                }
}
