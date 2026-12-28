// Expression::quantizeFp16TensorScaled read by Expression::matmul (Fp16TensorScale.h): the planner lowers each quantized
// tensor to one FP16 copy and that copy's scale (Fp8BlockLowering.h; the routes are the FP8 block store's, of element type
// FP16), the FP16 tensor store writes them, and each matmul runs on FP16 tensor cores with its operands' scales folded into
// alpha. A layer's three GEMMs (forward X W, input gradient dY W^T, weight gradient X^T dY) on FP32 tensors plain FP16
// cannot hold, against their product in double.

#include "test/Utilities/Expression/PlanningTestSupport.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionTestHooks.h"
#include "Utilities/Expression/Fp16TensorRoutes.h"
#include "Utilities/Expression/Fp16TensorScale.h"
#include "Utilities/Expression/Fp8BlockCopies.h"
#include "Utilities/Expression/FusedEquation.h"

#include "cuda_fp16.h"
#include "cuda_runtime.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

Expression fp32Input(const std::string& name) { return Expression::input(name, DataType::FP32, DataType::FP32); }

// A layer's three GEMMs in one expression, each operand quantized once: y = X W, dx = dY W^T, dw = X^T dY, into FP32.
Outputs layerGemms() {
    const Expression x = fp32Input("x").quantizeFp16TensorScaled();
    const Expression w = fp32Input("w").quantizeFp16TensorScaled();
    const Expression dy = fp32Input("dy").quantizeFp16TensorScaled();
    return Expression::outputs({{"y", Expression::matmul(x, w, false, false, std::nullopt, DataType::FP32)},
                                {"dx", Expression::matmul(dy, w, false, true, std::nullopt, DataType::FP32)},
                                {"dw", Expression::matmul(x, dy, true, false, std::nullopt, DataType::FP32)}});
}

std::vector<float> gaussian(uint64_t count, double scale, uint32_t seed) {
    std::mt19937 generator(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<float> values(count);
    for (float& value : values) value = static_cast<float>(normal(generator) * scale);
    return values;
}

Tensor gpuFp32(const std::vector<float>& values, uint64_t rows, uint64_t columns, Stream& stream) {
    Tensor host(cpuPlacement, TensorDescriptor(DataType::FP32, {rows, columns}));
    std::copy(values.begin(), values.end(), host.getMemPtr<float>());
    Tensor device(gpuPlacement, host.getDescriptor());
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

// New values into a device tensor a plan was stamped on.
void refill(Tensor& device, const std::vector<float>& values, Stream& stream) {
    Tensor host(cpuPlacement, device.getDescriptor());
    std::copy(values.begin(), values.end(), host.getMemPtr<float>());
    device.copyFromAsync(host, stream);
    stream.synchronize();
}

Tensor gpuFp16(const std::vector<float>& values, uint64_t rows, uint64_t columns, Stream& stream) {
    Tensor host(cpuPlacement, TensorDescriptor(DataType::FP16, {rows, columns}));
    for (uint64_t i = 0; i < values.size(); ++i) host.getMemPtr<__half>()[i] = __float2half_rn(values[i]);
    Tensor device(gpuPlacement, host.getDescriptor());
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

std::vector<float> hostFloats(const Tensor& device, Stream& stream) {
    Tensor host = device.clone(cpuPlacement);
    host.copyFromAsync(device, stream);
    stream.synchronize();
    return std::vector<float>(host.getMemPtr<float>(), host.getMemPtr<float>() + host.getTotalNumElements());
}

// op(A) op(B) for row-major A [rowsA, colsA] and B [rowsB, colsB], in double.
std::vector<double> product(const std::vector<float>& a, const std::vector<float>& b, uint64_t rowsA, uint64_t colsA, uint64_t colsB,
                            bool transposeA, bool transposeB) {
    const uint64_t m = transposeA ? colsA : rowsA, k = transposeA ? rowsA : colsA;
    const uint64_t n = transposeB ? b.size() / colsB : colsB;
    std::vector<double> d(m * n, 0.0);
    for (uint64_t i = 0; i < m; ++i) {
        for (uint64_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (uint64_t l = 0; l < k; ++l) {
                sum += static_cast<double>(a[transposeA ? l * colsA + i : i * colsA + l]) *
                       static_cast<double>(b[transposeB ? j * colsB + l : l * colsB + j]);
            }
            d[i * n + j] = sum;
        }
    }
    return d;
}

// ||got - want|| / ||want||; huge where a value is not finite or the sizes differ.
double rmsError(const std::vector<float>& got, const std::vector<double>& want) {
    if (got.size() != want.size()) return 1e30;
    double error = 0.0, norm = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e30;
        error += (got[i] - want[i]) * (got[i] - want[i]);
        norm += want[i] * want[i];
    }
    return std::sqrt(error / std::max(norm, 1e-300));
}

// Two FP16 operands' rounding is about 3e-4 of the product (thor_fp16_tensor_scale_benchmark: 2.9e-4, TF32's).
constexpr double kFp16Precision = 1e-3;

size_t countOf(const std::vector<std::string>& kinds, const char* kind) { return std::count(kinds.begin(), kinds.end(), std::string(kind)); }

}  // namespace

// Each quantized tensor is one store of one copy and its scale, however many GEMMs read it and whichever way their K runs:
// X by the forward and (transposed) the weight gradient, W by the forward and (transposed) the input gradient, dY by both
// gradients. Each GEMM reads its two FP16 copies and their UINT32 scales, and computes in FP32.
TEST(ExpressionFp16ScaledMatmul, EachQuantizedTensorIsOneStoreOfOneCopyAndItsScale) {
    const detail::EquationCompilerPlanForTests plan = planForTest(layerGemms().physicalOutputs());
    size_t stores = 0, matmuls = 0;
    std::set<uint32_t> stored_inputs;
    for (const PhysicalExecutionStage& stage : plan.stages) {
        if (stage.kind == PhysicalExecutionStage::Kind::Fp8BlockStore) {
            ++stores;
            ASSERT_EQ(stage.outputs.size(), 2u);
            size_t copies = 0, scales = 0;
            for (const CompiledStageOutput& output : stage.outputs) {
                const ExprNode& route = stage.expr.nodes.at(output.local_node_idx);
                copies += isFp16TensorCopyRoute(route) && route.op == ExprOp::FP8_BLOCKS_ALONG_ROWS;
                scales += isFp16TensorScaleRoute(route) && route.op == ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS;
                EXPECT_FALSE(route.fp8_block_fuse_producer);
            }
            EXPECT_EQ(copies, 1u);
            EXPECT_EQ(scales, 1u);
            ASSERT_EQ(stage.input_value_ids.size(), 1u);
            stored_inputs.insert(stage.input_value_ids[0]);
        } else if (stage.kind == PhysicalExecutionStage::Kind::Matmul) {
            ++matmuls;
            const ExprNode& matmul = stage.expr.nodes.at(stage.expr.output_node);
            EXPECT_EQ(matmul.op, ExprOp::MATMUL);
            EXPECT_EQ(stage.input_value_ids.size(), 4u);  // two FP16 copies, then their scales
            ASSERT_NE(matmul.matmul_block_scales_lhs_node, UINT32_MAX);
            ASSERT_NE(matmul.matmul_block_scales_rhs_node, UINT32_MAX);
            EXPECT_EQ(stage.expr.nodes.at(matmul.matmul_block_scales_lhs_node).input_tensor_dtype, DataType::UINT32);
            EXPECT_EQ(stage.expr.nodes.at(matmul.matmul_block_scales_rhs_node).input_tensor_dtype, DataType::UINT32);
            EXPECT_EQ(stage.expr.nodes.at(matmul.lhs).input_tensor_dtype, DataType::FP16);
            EXPECT_EQ(stage.expr.nodes.at(matmul.rhs).input_tensor_dtype, DataType::FP16);
            EXPECT_EQ(matmul.compute_dtype, DataType::FP32);
            EXPECT_EQ(matmul.output_dtype, DataType::FP32);
        } else {
            ADD_FAILURE() << "unexpected stage " << executionStageKindName(stage.kind);
        }
    }
    EXPECT_EQ(stores, 3u);
    EXPECT_EQ(matmuls, 3u);
    EXPECT_EQ(stored_inputs.size(), 3u);  // x, w and dy, each read by one store
}

// A matmul with one quantized operand quantizes the other alike where it is FP32 or BF16 (two stores), and reads a tensor
// stored as FP16 as it is: no store and no scale for it, whether or not it is quantized itself.
TEST(ExpressionFp16ScaledMatmul, TheOtherOperandIsQuantizedAlikeOrReadAsStoredFp16) {
    const Expression x = fp32Input("x");
    const auto shapeOf = [](const Outputs& outputs) {
        const detail::EquationCompilerPlanForTests plan = planForTest(outputs.physicalOutputs());
        struct Shape {
            size_t stores = 0;
            bool lhs_scale = false, rhs_scale = false;
        } shape;
        for (const PhysicalExecutionStage& stage : plan.stages) {
            if (stage.kind == PhysicalExecutionStage::Kind::Fp8BlockStore) ++shape.stores;
            if (stage.kind != PhysicalExecutionStage::Kind::Matmul) continue;
            const ExprNode& matmul = stage.expr.nodes.at(stage.expr.output_node);
            shape.lhs_scale = matmul.matmul_block_scales_lhs_node != UINT32_MAX;
            shape.rhs_scale = matmul.matmul_block_scales_rhs_node != UINT32_MAX;
            EXPECT_EQ(stage.expr.nodes.at(matmul.lhs).input_tensor_dtype, DataType::FP16);
            EXPECT_EQ(stage.expr.nodes.at(matmul.rhs).input_tensor_dtype, DataType::FP16);
        }
        return shape;
    };
    {
        SCOPED_TRACE("an FP32 w beside a quantized x");
        const auto shape = shapeOf(
            Expression::outputs({{"y", Expression::matmul(x.quantizeFp16TensorScaled(), fp32Input("w"), false, false, std::nullopt, DataType::FP32)}}));
        EXPECT_EQ(shape.stores, 2u);
        EXPECT_TRUE(shape.lhs_scale && shape.rhs_scale);
    }
    {
        SCOPED_TRACE("a BF16 w beside a quantized x");
        const auto shape = shapeOf(Expression::outputs({{"y", Expression::matmul(x.quantizeFp16TensorScaled(),
                                                                                 Expression::input("w", DataType::BF16, DataType::BF16), false, false,
                                                                                 std::nullopt, DataType::FP32)}}));
        EXPECT_EQ(shape.stores, 2u);
        EXPECT_TRUE(shape.lhs_scale && shape.rhs_scale);
    }
    const Expression w16 = Expression::input("w", DataType::FP16, DataType::FP16);
    for (const bool quantized : {false, true}) {
        SCOPED_TRACE(quantized ? "a quantized FP16 w" : "an FP16 w as it is");
        const auto shape = shapeOf(Expression::outputs({{"y", Expression::matmul(x.quantizeFp16TensorScaled(),
                                                                                 quantized ? w16.quantizeFp16TensorScaled() : w16, false, false,
                                                                                 std::nullopt, DataType::FP32)}}));
        EXPECT_EQ(shape.stores, 1u);
        EXPECT_TRUE(shape.lhs_scale);
        EXPECT_FALSE(shape.rhs_scale);
    }
}

TEST(ExpressionFp16ScaledMatmul, WhatIsRefused) {
    const Expression x = fp32Input("x");
    const Expression w = fp32Input("w");
    const auto refused = [](const Outputs& outputs, const std::string& expected) {
        try {
            (void)planForTest(outputs.physicalOutputs());
            ADD_FAILURE() << "not refused: " << expected;
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find(expected), std::string::npos) << e.what();
        }
    };
    refused(Expression::outputs({{"q", x.quantizeFp16TensorScaled()}}), "cannot be an output");
    refused(Expression::outputs({{"y", x.quantizeFp16TensorScaled().cast(DataType::FP32)}}), "read only as a matmul's operand");
    // Not beside FP8: an FP8 block quantization, or a tensor stored as FP8.
    refused(Expression::outputs({{"y", Expression::matmul(x.quantizeFp16TensorScaled(), w.quantizeFp8Blocks(), false, false, std::nullopt, DataType::FP32)}}),
            "tensor-scaled FP16 matmul's other operand");
    refused(Expression::outputs({{"y", Expression::matmul(x.quantizeFp16TensorScaled(), Expression::input("w", DataType::FP8_E4M3, DataType::FP8_E4M3),
                                                          false, false, std::nullopt, DataType::FP32)}}),
            "tensor-scaled FP16 matmul's other operand");
    // The recipe's matmul takes operands of its own kind, and a quantized one only where its forward is quantized.
    const Expression::Fp16MatmulRecipe all{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    const Expression::Fp16MatmulRecipe gradients{.forward = false, .lhs_gradient = true, .rhs_gradient = true};
    EXPECT_THROW((void)Expression::fp16ScaledMatmul(x.quantizeFp8Blocks(), w, false, false, all), std::invalid_argument);
    EXPECT_THROW((void)Expression::fp16ScaledMatmul(x.quantizeFp16TensorScaled(), w, false, false, gradients), std::invalid_argument);
}

// The three GEMMs of a layer of rows x in -> out, run from one expression on FP32 tensors plain FP16 cannot hold: X about
// 1e-5 (FP16's subnormals), W about 3e5 (past 65504), dY about 1e-9 (under FP16's least). Each is their product to FP16's
// precision. Run again, the copies are stored under the exponents the run before found (the same result); with X 256 times
// larger the next run still stores it under the old exponent, inside FP16 (nothing saturates: the amax has ten binades to
// grow), and the run after under the new one.
TEST(ExpressionFp16ScaledMatmul, ALayersThreeGemmsRunFromOneExpression) {
    Stream stream(0);
    const uint64_t rows = 200, in = 96, out = 72;
    std::vector<float> x = gaussian(rows * in, 1e-5, 1);
    const std::vector<float> w = gaussian(in * out, 3e5, 2);
    const std::vector<float> dy = gaussian(rows * out, 1e-9, 3);
    FusedEquation equation = FusedEquation::compile(layerGemms().physicalOutputs(), 0);
    Tensor x_device = gpuFp32(x, rows, in, stream);
    StampedExecutionPlan plan =
        equation.stamp({{"x", x_device}, {"w", gpuFp32(w, in, out, stream)}, {"dy", gpuFp32(dy, rows, out, stream)}}, stream);
    const std::vector<std::string> kinds = plan.stageKindNames();
    EXPECT_EQ(countOf(kinds, "Fp16TensorStore"), 3u);
    EXPECT_EQ(countOf(kinds, "Fp8BlockStore"), 0u);

    const auto check = [&](const char* when) {
        SCOPED_TRACE(when);
        plan.run();
        stream.synchronize();
        const double y = rmsError(hostFloats(plan.output("y"), stream), product(x, w, rows, in, out, false, false));
        const double dx = rmsError(hostFloats(plan.output("dx"), stream), product(dy, w, rows, out, out, false, true));
        const double dw = rmsError(hostFloats(plan.output("dw"), stream), product(x, dy, rows, in, out, true, false));
        std::printf("  fp16 tensor-scaled expression matmul, %s: y %.3g, dx %.3g, dw %.3g\n", when, y, dx, dw);
        EXPECT_LE(y, kFp16Precision);
        EXPECT_LE(dx, kFp16Precision);
        EXPECT_LE(dw, kFp16Precision);
    };
    check("the first run");
    check("the second run");
    for (float& value : x) value *= 256.0F;
    refill(x_device, x, stream);
    check("x 256 times larger, under the old exponent");
    check("x 256 times larger, under its own");
}

// A tensor stored as FP16 is read as it is beside a scaled copy: y = X16 W, with W about 3e5 from FP32.
TEST(ExpressionFp16ScaledMatmul, AnFp16TensorIsReadAsItIsBesideAScaledCopy) {
    Stream stream(0);
    const uint64_t rows = 128, in = 64, out = 48;
    std::vector<float> x = gaussian(rows * in, 1.0, 4);
    for (float& value : x) value = __half2float(__float2half_rn(value));
    const std::vector<float> w = gaussian(in * out, 3e5, 5);
    FusedEquation equation = FusedEquation::compile(
        Expression::outputs({{"y", Expression::matmul(Expression::input("x", DataType::FP16, DataType::FP16), fp32Input("w").quantizeFp16TensorScaled(),
                                                      false, false, std::nullopt, DataType::FP32)}})
            .physicalOutputs(),
        0);
    StampedExecutionPlan plan = equation.stamp({{"x", gpuFp16(x, rows, in, stream)}, {"w", gpuFp32(w, in, out, stream)}}, stream);
    EXPECT_EQ(countOf(plan.stageKindNames(), "Fp16TensorStore"), 1u);
    for (int run = 0; run < 2; ++run) {
        plan.run();
        stream.synchronize();
        EXPECT_LE(rmsError(hostFloats(plan.output("y"), stream), product(x, w, rows, in, out, false, false)), kFp16Precision);
    }
}

// The recipe's matmul and its backward: the forward stores X and W, the backward the upstream gradient once for both of
// its GEMMs, and W and X again for the GEMMs the recipe names (a raw expression keeps no copy from its forward). A weight
// gradient left out of the recipe runs on the FP32 tensors (TF32). Each result is the product of the FP32 values to FP16's
// precision; the gradients are FP32.
TEST(ExpressionFp16ScaledMatmul, ARecipeQuantizesTheGradientGemmsItNames) {
    Stream stream(0);
    const uint64_t rows = 200, in = 64, out = 48;
    const std::vector<float> x = gaussian(rows * in, 1e-5, 11);
    const std::vector<float> w = gaussian(in * out, 3e5, 12);
    const std::vector<float> dy = gaussian(rows * out, 1e-9, 13);
    for (const bool scaled_weight_gradient : {true, false}) {
        SCOPED_TRACE(scaled_weight_gradient ? "all three on scaled FP16" : "dW on the FP32 tensors");
        const Expression::Fp16MatmulRecipe recipe{.forward = true, .lhs_gradient = true, .rhs_gradient = scaled_weight_gradient};
        FusedEquation forward = FusedEquation::compile(
            Expression::outputs({{"y", Expression::fp16ScaledMatmul(fp32Input("x"), fp32Input("w"), false, false, recipe)}}).physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"x", "w"}, std::string("dy"));
        auto [forwardPlan, backwardPlan] = backward.stampForwardBackwardPair(
            {{"x", gpuFp32(x, rows, in, stream)}, {"w", gpuFp32(w, in, out, stream)}, {"dy", gpuFp32(dy, rows, out, stream)}}, stream);
        EXPECT_EQ(countOf(forwardPlan.stageKindNames(), "Fp16TensorStore"), 2u);
        EXPECT_EQ(countOf(backwardPlan.stageKindNames(), "Fp16TensorStore"), scaled_weight_gradient ? 3u : 2u);
        EXPECT_EQ(forwardPlan.output("y").getDataType(), DataType::FP32);
        for (int step = 0; step < 2; ++step) {
            forwardPlan.run();
            backwardPlan.run();
            stream.synchronize();
            EXPECT_EQ(backwardPlan.output("x_grad").getDataType(), DataType::FP32);
            EXPECT_EQ(backwardPlan.output("w_grad").getDataType(), DataType::FP32);
            const double y_error = rmsError(hostFloats(forwardPlan.output("y"), stream), product(x, w, rows, in, out, false, false));
            const double dx_error = rmsError(hostFloats(backwardPlan.output("x_grad"), stream), product(dy, w, rows, out, out, false, true));
            const double dw_error = rmsError(hostFloats(backwardPlan.output("w_grad"), stream), product(x, dy, rows, in, out, true, false));
            std::printf("  fp16 recipe (dW %s), step %d: y %.3g, dx %.3g, dw %.3g\n", scaled_weight_gradient ? "scaled FP16" : "FP32", step, y_error,
                        dx_error, dw_error);
            EXPECT_LE(y_error, kFp16Precision);
            EXPECT_LE(dx_error, kFp16Precision);
            EXPECT_LE(dw_error, kFp16Precision);
        }
    }
}

// A recipe of gradients alone: the forward runs on the FP32 tensors and stores nothing; the backward quantizes its own
// operands.
TEST(ExpressionFp16ScaledMatmul, ARecipeOfGradientsAloneLeavesTheForwardAsItIs) {
    const Expression::Fp16MatmulRecipe recipe{.forward = false, .lhs_gradient = true, .rhs_gradient = true};
    FusedEquation forward = FusedEquation::compile(
        Expression::outputs({{"y", Expression::fp16ScaledMatmul(fp32Input("x"), fp32Input("w"), false, false, recipe)}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x", "w"}, std::string("dy"));
    Stream stream(0);
    const uint64_t rows = 64, in = 32, out = 48;
    const std::vector<float> x = gaussian(rows * in, 1e-5, 21), w = gaussian(in * out, 3e5, 22), dy = gaussian(rows * out, 1e-9, 23);
    auto [forwardPlan, backwardPlan] = backward.stampForwardBackwardPair(
        {{"x", gpuFp32(x, rows, in, stream)}, {"w", gpuFp32(w, in, out, stream)}, {"dy", gpuFp32(dy, rows, out, stream)}}, stream);
    EXPECT_EQ(countOf(forwardPlan.stageKindNames(), "Fp16TensorStore"), 0u);
    EXPECT_EQ(countOf(backwardPlan.stageKindNames(), "Fp16TensorStore"), 3u);  // dY, W and X
    forwardPlan.run();
    backwardPlan.run();
    stream.synchronize();
    EXPECT_LE(rmsError(hostFloats(backwardPlan.output("x_grad"), stream), product(dy, w, rows, out, out, false, true)), kFp16Precision);
    EXPECT_LE(rmsError(hostFloats(backwardPlan.output("w_grad"), stream), product(x, dy, rows, in, out, true, false)), kFp16Precision);
}

// Between layers a tensor-scaled FP16 copy travels as the FP8 copies do (Fp8BlockCopies.h), under one key: it has no
// direction, so a reader asks for the one copy whether it trains or not, and a matrix stored as FP16 has none to ask for.
// The layer computing a matrix outputs the copy and its scale beside it, from one store that reads the matrix as it was
// written (the FP16 store computes nothing in front of it); the reader given them stores only its other operand.
TEST(ExpressionFp16ScaledMatmul, ACopyTravelsBetweenLayersUnderOneKey) {
    const Fp8BlockCopyKey copy{true, DataType::FP16};
    EXPECT_TRUE(isFp16TensorCopy(copy));
    EXPECT_FALSE(isFp16TensorCopy(Fp8BlockCopyKey{true, DataType::FP8_E4M3}));
    EXPECT_EQ(fp8BlockCopyName("x", copy), "__thor_fp8_x_rows_fp16");
    EXPECT_EQ(fp8BlockCopySourceName(fp8BlockCopyName("x", copy)), std::optional<std::string>("x"));
    EXPECT_FALSE(fp8BlockCopySourceName(fp8BlockCopyScalesName("x", copy)).has_value());
    EXPECT_EQ(fp8BlockCopiesText({copy}), "1 tensor-scaled FP16 copy");
    EXPECT_EQ(fp8BlockCopiesText({Fp8BlockCopyKey{true, DataType::FP8_E4M3}, Fp8BlockCopyKey{false, DataType::FP8_E4M3}}), "2 FP8 copies");

    const Expression::Fp16MatmulRecipe all{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    const PhysicalOutputs reader =
        Expression::outputs({{"y", Expression::fp16ScaledMatmul(fp32Input("x"), fp32Input("w"), false, false, all)}}).physicalOutputs();
    for (const bool training : {false, true}) {
        SCOPED_TRACE(training ? "training" : "inference");
        EXPECT_EQ(fp8BlockCopiesReadOfInput(reader, "x", training), (std::set<Fp8BlockCopyKey>{copy}));
        EXPECT_EQ(fp8BlockCopiesReadOfInput(reader, "w", training), (std::set<Fp8BlockCopyKey>{copy}));
        // Its store reads the values: a tensor read through its FP16 copy is written all the same.
        EXPECT_FALSE(fp8BlockInputReadOnlyThroughCopies(reader, "x", {copy}, training));
    }
    const PhysicalOutputs fp16_reader =
        Expression::outputs({{"y", Expression::fp16ScaledMatmul(Expression::input("x", DataType::FP16, DataType::FP16), fp32Input("w"), false, false, all)}})
            .physicalOutputs();
    EXPECT_TRUE(fp8BlockCopiesReadOfInput(fp16_reader, "x", true).empty()) << "a matrix stored as FP16 is read as it is";
    EXPECT_EQ(fp8BlockCopiesReadOfInput(fp16_reader, "w", true), (std::set<Fp8BlockCopyKey>{copy}));
    // A gradients-only recipe's forward reads nothing quantized, so it asks for nothing (its backward stores its own).
    const Expression::Fp16MatmulRecipe gradients{.forward = false, .lhs_gradient = true, .rhs_gradient = true};
    EXPECT_TRUE(fp8BlockCopiesReadOfInput(
                    Expression::outputs({{"y", Expression::fp16ScaledMatmul(fp32Input("x"), fp32Input("w"), false, false, gradients)}}).physicalOutputs(),
                    "x", true)
                    .empty());

    // The producing layer: h, its copy and the copy's scale; relu(z + b) a kernel of its own, then one store.
    const PhysicalOutputs plain = Expression::outputs({{"h", (fp32Input("z") + fp32Input("b")).relu()}}).physicalOutputs();
    const PhysicalOutputs producer = withFp8BlockCopyOutputs(plain, "h", {copy});
    std::set<std::string> names;
    for (const NamedOutput& output : producer.outputs) names.insert(output.name);
    EXPECT_EQ(names, (std::set<std::string>{"h", fp8BlockCopyName("h", copy), fp8BlockCopyScalesName("h", copy)}));
    EXPECT_THROW((void)withFp8BlockCopyOutputs(plain, "h", {Fp8BlockCopyKey{false, DataType::FP16}}), std::invalid_argument);
    size_t stores = 0, others = 0;
    for (const PhysicalExecutionStage& stage : planForTest(producer).stages) {
        if (stage.kind != PhysicalExecutionStage::Kind::Fp8BlockStore) {
            ++others;
            continue;
        }
        ++stores;
        ASSERT_EQ(stage.outputs.size(), 2u);
        for (const CompiledStageOutput& output : stage.outputs) {
            const ExprNode& route = stage.expr.nodes.at(output.local_node_idx);
            EXPECT_TRUE(isFp16TensorRoute(route));
            EXPECT_FALSE(route.fp8_block_fuse_producer);
        }
    }
    EXPECT_EQ(stores, 1u);
    EXPECT_GE(others, 1u) << "relu(z + b), a kernel of its own";

    // The reader given x's copy stores w alone, and its GEMM still reads two FP16 copies and their scales.
    size_t reader_stores = 0, given_stores = 0, given_matmuls = 0;
    for (const PhysicalExecutionStage& stage : planForTest(reader).stages) reader_stores += stage.kind == PhysicalExecutionStage::Kind::Fp8BlockStore;
    for (const PhysicalExecutionStage& stage : planForTest(withStoredFp8BlockInputs(reader, "x", {copy})).stages) {
        given_stores += stage.kind == PhysicalExecutionStage::Kind::Fp8BlockStore;
        if (stage.kind != PhysicalExecutionStage::Kind::Matmul) continue;
        ++given_matmuls;
        const ExprNode& matmul = stage.expr.nodes.at(stage.expr.output_node);
        EXPECT_EQ(stage.input_value_ids.size(), 4u);
        ASSERT_NE(matmul.matmul_block_scales_lhs_node, UINT32_MAX);
        ASSERT_NE(matmul.matmul_block_scales_rhs_node, UINT32_MAX);
        EXPECT_EQ(stage.expr.nodes.at(matmul.lhs).input_tensor_dtype, DataType::FP16);
        EXPECT_EQ(stage.expr.nodes.at(matmul.matmul_block_scales_lhs_node).input_tensor_dtype, DataType::UINT32);
    }
    EXPECT_EQ(reader_stores, 2u);
    EXPECT_EQ(given_stores, 1u);
    EXPECT_EQ(given_matmuls, 1u);
    // An FP8 copy is not an FP16 quantization's: given one, the reader stores as before.
    size_t fp8_given_stores = 0;
    for (const PhysicalExecutionStage& stage : planForTest(withStoredFp8BlockInputs(reader, "x", {Fp8BlockCopyKey{true, DataType::FP8_E4M3}})).stages) {
        fp8_given_stores += stage.kind == PhysicalExecutionStage::Kind::Fp8BlockStore;
    }
    EXPECT_EQ(fp8_given_stores, 2u);
}

// What a layer stores for the layer reading its output, on the device. The producing expression computes h = relu(z + b),
// about 1e-5, and outputs h with its FP16 copy and the copy's scale. The reading layer's GEMMs (y = h W, dh = dY W^T,
// dW = h^T dY) given the copy store only W in the forward and only dY and W in the backward, where the same layer on its
// own stores h twice more; and its results are those of the layer quantizing h itself (the copies are the same bytes).
// The copy carries the exponent it was stored with: with z 256 times larger the producer's next write is still under the
// old exponent, and the reader's products are right all the same.
TEST(ExpressionFp16ScaledMatmul, AReaderGivenItsInputsCopyMatchesQuantizingItself) {
    Stream stream(0);
    const uint64_t rows = 256, hidden = 96, out = 64;
    const Fp8BlockCopyKey copy{true, DataType::FP16};
    std::vector<float> z = gaussian(rows * hidden, 1e-5, 31);
    const std::vector<float> b = gaussian(hidden, 1e-5, 32);
    const std::vector<float> w = gaussian(hidden * out, 3e5, 33);
    const std::vector<float> dy = gaussian(rows * out, 1e-9, 34);
    const auto hOf = [&]() {
        std::vector<float> h(rows * hidden);
        for (uint64_t i = 0; i < h.size(); ++i) h[i] = std::max(z[i] + b[i % hidden], 0.0F);
        return h;
    };

    const Expression he = (fp32Input("z") + fp32Input("b")).relu();
    FusedEquation producer = FusedEquation::compile(Expression::outputs({{"h", he},
                                                                         {"h_copy", he.fp8BlockCopy(true, DataType::FP16)},
                                                                         {"h_scale", he.fp8BlockScales(true, DataType::FP16)}})
                                                        .physicalOutputs(),
                                                    0);
    Tensor z_device = gpuFp32(z, rows, hidden, stream);
    Tensor bias = gpuFp32(b, 1, hidden, stream);
    bias.reshape({hidden});
    StampedExecutionPlan produced = producer.stamp({{"z", z_device}, {"b", bias}}, stream);
    const std::vector<std::string> producer_kinds = produced.stageKindNames();
    EXPECT_EQ(countOf(producer_kinds, "Fp16TensorStore"), 1u);
    EXPECT_EQ(countOf(producer_kinds, "Fp8BlockStore"), 0u);
    produced.run();
    stream.synchronize();
    EXPECT_EQ(produced.output("h_copy").getDataType(), DataType::FP16);
    EXPECT_EQ(produced.output("h_copy").getDimensions(), (std::vector<uint64_t>{rows, hidden}));
    EXPECT_EQ(produced.output("h_scale").getDataType(), DataType::UINT32);
    EXPECT_EQ(produced.output("h_scale").getTotalNumElements(), Fp16TensorScale::kScaleElements);

    const Expression::Fp16MatmulRecipe recipe{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    const PhysicalOutputs reader =
        Expression::outputs({{"y", Expression::fp16ScaledMatmul(fp32Input("h"), fp32Input("w"), false, false, recipe)}}).physicalOutputs();
    struct Run {
        std::vector<float> y, dh, dw;
        size_t forward_stores = 0, backward_stores = 0;
    };
    Tensor w_device = gpuFp32(w, hidden, out, stream);
    Tensor dy_device = gpuFp32(dy, rows, out, stream);
    std::vector<std::shared_ptr<FusedEquation>> equations;  // kept for as long as their plans run
    const auto stamped = [&](bool given_copy) {
        const PhysicalOutputs outputs = given_copy ? withStoredFp8BlockInputs(reader, "h", {copy}) : reader;
        equations.push_back(std::make_shared<FusedEquation>(FusedEquation::compile(outputs, 0)));
        equations.push_back(std::make_shared<FusedEquation>(equations.back()->compileBackward({"h", "w"}, std::string("dy"))));
        std::unordered_map<std::string, Tensor> inputs{{"h", produced.output("h")}, {"w", w_device}, {"dy", dy_device}};
        if (given_copy) {
            inputs.emplace(fp8BlockCopyName("h", copy), produced.output("h_copy"));
            inputs.emplace(fp8BlockCopyScalesName("h", copy), produced.output("h_scale"));
        }
        return equations.back()->stampForwardBackwardPair(inputs, stream);
    };
    auto [itselfForward, itselfBackward] = stamped(false);
    auto [givenForward, givenBackward] = stamped(true);
    const auto run = [&](StampedExecutionPlan& forward, StampedExecutionPlan& backward) {
        forward.run();
        backward.run();
        stream.synchronize();
        Run result;
        result.forward_stores = countOf(forward.stageKindNames(), "Fp16TensorStore");
        result.backward_stores = countOf(backward.stageKindNames(), "Fp16TensorStore");
        result.y = hostFloats(forward.output("y"), stream);
        result.dh = hostFloats(backward.output("h_grad"), stream);
        result.dw = hostFloats(backward.output("w_grad"), stream);
        return result;
    };
    const auto against = [](const std::vector<float>& got, const std::vector<float>& want) {
        return rmsError(got, std::vector<double>(want.begin(), want.end()));
    };
    for (const char* when : {"the first write", "z 256 times larger, under the old exponent", "z 256 times larger, under its own"}) {
        SCOPED_TRACE(when);
        if (std::string(when) == "z 256 times larger, under the old exponent") {
            for (float& value : z) value *= 256.0F;
            refill(z_device, z, stream);
        }
        if (std::string(when) != "the first write") {
            produced.run();
            stream.synchronize();
        }
        const Run itself = run(itselfForward, itselfBackward);
        const Run given = run(givenForward, givenBackward);
        EXPECT_EQ(itself.forward_stores, 2u);   // h and W
        EXPECT_EQ(given.forward_stores, 1u);    // W
        EXPECT_EQ(itself.backward_stores, 3u);  // dY, W and h
        EXPECT_EQ(given.backward_stores, 2u);   // dY and W
        const std::vector<float> h = hOf();
        const double y = rmsError(given.y, product(h, w, rows, hidden, out, false, false));
        const double dh = rmsError(given.dh, product(dy, w, rows, out, out, false, true));
        const double dw = rmsError(given.dw, product(h, dy, rows, hidden, out, true, false));
        const double y_same = against(given.y, itself.y), dh_same = against(given.dh, itself.dh), dw_same = against(given.dw, itself.dw);
        std::printf("  fp16 copy given, %s: y %.3g, dh %.3g, dw %.3g of the products; %.3g, %.3g, %.3g of quantizing in place\n", when, y, dh, dw,
                    y_same, dh_same, dw_same);
        EXPECT_LE(y, kFp16Precision);
        EXPECT_LE(dh, kFp16Precision);
        EXPECT_LE(dw, kFp16Precision);
        // The same bytes under the same exponent, so the same products to the GEMMs' own rounding: on the first write
        // (each store's first is under its values' own exponent) and wherever the stores have seen the same writes.
        EXPECT_LE(y_same, 1e-4);
        EXPECT_LE(dh_same, 1e-4);
        EXPECT_LE(dw_same, 1e-4);
    }
}
