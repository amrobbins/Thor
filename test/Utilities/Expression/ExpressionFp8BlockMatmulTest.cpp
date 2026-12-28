// Expression::quantizeFp8Blocks read by Expression::matmul: the planner lowers each quantized tensor to the copies its
// matmuls read (Fp8BlockLowering.h), one Fp8BlockStore stage writes them, and each matmul runs block-scaled FP8 with
// its operands' scales. A layer's three GEMMs (forward X W, input gradient dY W^T, weight gradient X^T dY) in one
// expression, against the product of the quantized values on the host.

#include "test/Utilities/Expression/PlanningTestSupport.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/Fp8BlockCopies.h"
#include "Utilities/Expression/Fp8BlockLowering.h"
#include "Utilities/Expression/Fp8BlockStoreStage.h"
#include "Utilities/Expression/NormStage.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExpressionTestHooks.h"
#include "Utilities/Expression/FusedEquation.h"

#include "cuda_bf16.h"
#include "cuda_fp8.h"
#include "cuda_runtime.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

// Blackwell's 32-element UE8M0 block scales: compute capability 10 and up.
bool gpuRunsFp8BlockScales() {
    int count = 0;
    cudaDeviceProp prop;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0 && cudaGetDeviceProperties(&prop, 0) == cudaSuccess &&
           prop.major >= 10;
}

// A layer's three GEMMs in one expression, each operand quantized once: y = X W, dx = dY W^T, dw = X^T dY.
Outputs layerGemms(DataType output_dtype, DataType x_fp8 = DataType::FP8_E4M3) {
    const Expression x = Expression::input("x", DataType::BF16, DataType::BF16).quantizeFp8Blocks(x_fp8);
    const Expression w = Expression::input("w", DataType::BF16, DataType::BF16).quantizeFp8Blocks();
    const Expression dy = Expression::input("dy", DataType::BF16, DataType::BF16).quantizeFp8Blocks();
    return Expression::outputs({{"y", Expression::matmul(x, w, false, false, std::nullopt, output_dtype)},
                                {"dx", Expression::matmul(dy, w, false, true, std::nullopt, output_dtype)},
                                {"dw", Expression::matmul(x, dy, true, false, std::nullopt, output_dtype)}});
}

PhysicalOutputs withInputDims(const Outputs& outputs) { return resolvedForPlanningTest(outputs.physicalOutputs()); }

// The node an FP8 block store stage's routes read, by its routes: one stage a quantized tensor, holding the copies its
// matmuls read and each copy's scales.
std::multiset<ExprOp> routesOf(const PhysicalExecutionStage& stage) {
    std::multiset<ExprOp> routes;
    for (const CompiledStageOutput& output : stage.outputs) routes.insert(stage.expr.nodes.at(output.local_node_idx).op);
    return routes;
}

}  // namespace

// Each quantized tensor is one stage writing the copies its GEMMs read: X along rows (the forward) and down its columns
// (the weight gradient), W down its columns (the forward) and along its rows (the input gradient), dY along its rows
// (the input gradient) and down its columns (the weight gradient). Each GEMM reads its two copies and their scales.
TEST(ExpressionFp8BlockMatmul, EachQuantizedTensorIsOneStoreOfTheCopiesItsGemmsRead) {
    const detail::EquationCompilerPlanForTests plan = planForTest(layerGemms(DataType::BF16).physicalOutputs());
    const std::multiset<ExprOp> both = {ExprOp::FP8_BLOCKS_ALONG_ROWS,
                                        ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS,
                                        ExprOp::FP8_BLOCKS_ALONG_COLUMNS,
                                        ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS};
    size_t stores = 0;
    size_t matmuls = 0;
    std::set<uint32_t> stored_inputs;
    for (const PhysicalExecutionStage& stage : plan.stages) {
        if (stage.kind == PhysicalExecutionStage::Kind::Fp8BlockStore) {
            ++stores;
            EXPECT_EQ(routesOf(stage), both);
            ASSERT_EQ(stage.input_value_ids.size(), 1u);
            stored_inputs.insert(stage.input_value_ids[0]);
        } else if (stage.kind == PhysicalExecutionStage::Kind::Matmul) {
            ++matmuls;
            const ExprNode& matmul = stage.expr.nodes.at(stage.expr.output_node);
            EXPECT_EQ(matmul.op, ExprOp::MATMUL);
            EXPECT_EQ(stage.input_value_ids.size(), 4u);  // two FP8 copies, then their scales
            ASSERT_NE(matmul.matmul_block_scales_lhs_node, UINT32_MAX);
            ASSERT_NE(matmul.matmul_block_scales_rhs_node, UINT32_MAX);
            EXPECT_EQ(stage.expr.nodes.at(matmul.matmul_block_scales_lhs_node).input_tensor_dtype, DataType::UINT8);
            EXPECT_EQ(stage.expr.nodes.at(matmul.lhs).input_tensor_dtype, DataType::FP8_E4M3);
        } else {
            ADD_FAILURE() << "unexpected stage " << executionStageKindName(stage.kind);
        }
    }
    EXPECT_EQ(stores, 3u);
    EXPECT_EQ(matmuls, 3u);
    EXPECT_EQ(stored_inputs.size(), 3u);  // x, w and dy, each read by one store
}

// The copy an operand reads follows its transpose: lhs not transposed and rhs transposed read along the rows; lhs
// transposed and rhs not, down the columns. A tensor read one way only is stored one way only.
TEST(ExpressionFp8BlockMatmul, AnOperandReadsTheCopyWhoseBlocksRunAlongItsK) {
    const Expression a = Expression::input("a", DataType::BF16, DataType::BF16).quantizeFp8Blocks();
    const Expression b = Expression::input("b", DataType::BF16, DataType::BF16).quantizeFp8Blocks();
    for (const auto& [transpose_lhs, transpose_rhs] : std::vector<std::pair<bool, bool>>{{false, true}, {true, false}, {false, false}}) {
        SCOPED_TRACE(std::to_string(transpose_lhs) + std::to_string(transpose_rhs));
        PhysicalOutputs outputs =
            Expression::outputs({{"y", Expression::matmul(a, b, transpose_lhs, transpose_rhs, std::nullopt, DataType::BF16)}}).physicalOutputs();
        outputs = resolvedForPlanningTest(outputs);
        lowerFp8BlockQuantization(*outputs.expr, outputs.outputs);
        const ExprNode& matmul = outputs.expr->nodes.at(outputs.outputs.at(0).node_idx);
        const auto copy = [&](uint32_t node) { return outputs.expr->nodes.at(node).op; };
        EXPECT_EQ(copy(matmul.lhs), transpose_lhs ? ExprOp::FP8_BLOCKS_ALONG_COLUMNS : ExprOp::FP8_BLOCKS_ALONG_ROWS);
        EXPECT_EQ(copy(matmul.rhs), transpose_rhs ? ExprOp::FP8_BLOCKS_ALONG_ROWS : ExprOp::FP8_BLOCKS_ALONG_COLUMNS);
        EXPECT_EQ(copy(matmul.matmul_block_scales_lhs_node),
                  transpose_lhs ? ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS : ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS);
        EXPECT_EQ(copy(matmul.matmul_block_scales_rhs_node),
                  transpose_rhs ? ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS : ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS);
        for (const ExprNode& node : outputs.expr->nodes) {
            EXPECT_NE(node.op, ExprOp::FP8_QUANTIZE_BLOCKS);
            forEachNodeReference(const_cast<ExprNode&>(node), [&](uint32_t& ref) {
                EXPECT_TRUE(ref == UINT32_MAX || ref < outputs.expr->nodes.size());
            });
        }
    }
}

// What the planner refuses, by name: a quantized tensor as an output, read by anything but a matmul, two E5M2 operands
// (quantized, or one stored as E5M2 and taken as it is); and the builder refuses an element type that is not FP8.
TEST(ExpressionFp8BlockMatmul, WhatTheLoweringRefuses) {
    const Expression x = Expression::input("x", DataType::BF16, DataType::BF16);
    const Expression w = Expression::input("w", DataType::BF16, DataType::BF16);
    const auto refused = [](const Outputs& outputs, const std::string& expected) {
        try {
            (void)planForTest(outputs.physicalOutputs());
            ADD_FAILURE() << "not refused: " << expected;
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find(expected), std::string::npos) << e.what();
        }
    };
    refused(Expression::outputs({{"q", x.quantizeFp8Blocks()}}), "cannot be an output");
    refused(Expression::outputs({{"y", x.quantizeFp8Blocks().cast(DataType::BF16)}}), "read only as a matmul's operand");
    refused(Expression::outputs({{"y", Expression::matmul(x.quantizeFp8Blocks(DataType::FP8_E5M2), w.cast(DataType::FP8_E5M2), false, false,
                                                          std::nullopt, DataType::BF16)}}),
            "FP8_E5M2");
    refused(Expression::outputs({{"y", Expression::matmul(x.quantizeFp8Blocks(DataType::FP8_E5M2), w.quantizeFp8Blocks(DataType::FP8_E5M2),
                                                          false, false, std::nullopt, DataType::BF16)}}),
            "FP8_E5M2");
    EXPECT_THROW((void)x.quantizeFp8Blocks(DataType::BF16), std::invalid_argument);
}

// The owner's rule (27 Dec 2026): in a matmul reading FP8, a tensor stored as FP8 is taken for what it is (read as
// stored, no store, no scales of its own: UINT32_MAX, every block 2^0) and a wider one is block-scaled and quantized
// (E4M3, along its K), whether or not quantizeFp8Blocks names it; quantizeFp8Blocks of a tensor stored as FP8 is the
// tensor. Two tensors stored as FP8 stay the unscaled GEMM. A block-scaled GEMM computes in FP32, and no matmul writes
// FP8.
TEST(ExpressionFp8BlockMatmul, AnFp8TensorIsReadAsItIsAndAWiderOneIsQuantized) {
    const Expression x8 = Expression::input("x8", DataType::FP8_E4M3, DataType::FP8_E4M3);
    const Expression w8 = Expression::input("w8", DataType::FP8_E4M3, DataType::FP8_E4M3);
    const Expression w = Expression::input("w", DataType::BF16, DataType::BF16);
    const Expression dy = Expression::input("dy", DataType::FP32, DataType::FP32);
    const auto lowered = [](const Expression& y) {
        PhysicalOutputs outputs = resolvedForPlanningTest(Expression::outputs({{"y", y}}).physicalOutputs());
        lowerFp8BlockQuantization(*outputs.expr, outputs.outputs);
        return outputs;
    };
    const auto name_of = [](const PhysicalOutputs& outputs, uint32_t node) {
        const ExprNode& input = outputs.expr->nodes.at(node);
        return input.op == ExprOp::INPUT ? outputs.expr->inputs.at(input.input_slot).name : std::string(opName(input.op));
    };
    const auto matmul_of = [](const PhysicalOutputs& outputs) -> const ExprNode& {
        for (const ExprNode& node : outputs.expr->nodes)
            if (node.op == ExprOp::MATMUL) return node;
        throw std::runtime_error("no matmul");
    };

    for (const bool named : {false, true}) {
        SCOPED_TRACE(named ? "both named by quantizeFp8Blocks" : "neither named");
        // y = x8 w: x8 as stored, w down its columns.
        const PhysicalOutputs forward =
            lowered(named ? Expression::matmul(x8.quantizeFp8Blocks(), w.quantizeFp8Blocks(), false, false, std::nullopt, DataType::BF16)
                          : Expression::matmul(x8, w, false, false, std::nullopt, DataType::BF16));
        const ExprNode& y = matmul_of(forward);
        EXPECT_EQ(name_of(forward, y.lhs), "x8");
        EXPECT_EQ(y.matmul_block_scales_lhs_node, UINT32_MAX);
        EXPECT_EQ(forward.expr->nodes.at(y.rhs).op, ExprOp::FP8_BLOCKS_ALONG_COLUMNS);
        EXPECT_EQ(forward.expr->nodes.at(y.rhs).output_dtype, DataType::FP8_E4M3);
        ASSERT_NE(y.matmul_block_scales_rhs_node, UINT32_MAX);
        EXPECT_EQ(forward.expr->nodes.at(y.matmul_block_scales_rhs_node).op, ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS);
        EXPECT_EQ(y.compute_dtype, DataType::FP32);
        EXPECT_EQ(y.output_dtype, DataType::BF16);
        for (const ExprNode& node : forward.expr->nodes) EXPECT_NE(node.op, ExprOp::FP8_QUANTIZE_BLOCKS);
    }

    // dx = dy w8^T: dy (FP32) along its rows, w8 as stored, read transposed.
    const PhysicalOutputs input_gradient = lowered(Expression::matmul(dy, w8, false, true, std::nullopt, DataType::FP32));
    const ExprNode& dx = matmul_of(input_gradient);
    EXPECT_EQ(input_gradient.expr->nodes.at(dx.lhs).op, ExprOp::FP8_BLOCKS_ALONG_ROWS);
    EXPECT_NE(dx.matmul_block_scales_lhs_node, UINT32_MAX);
    EXPECT_EQ(name_of(input_gradient, dx.rhs), "w8");
    EXPECT_EQ(dx.matmul_block_scales_rhs_node, UINT32_MAX);
    EXPECT_TRUE(dx.transpose_rhs);

    // y = x8 w8: the unscaled FP8 GEMM, no scales; quantizeFp8Blocks of either is the tensor itself.
    const PhysicalOutputs unscaled = lowered(Expression::matmul(x8.quantizeFp8Blocks(), w8, false, false, std::nullopt, DataType::BF16));
    const ExprNode& both = matmul_of(unscaled);
    EXPECT_EQ(name_of(unscaled, both.lhs), "x8");
    EXPECT_EQ(name_of(unscaled, both.rhs), "w8");
    EXPECT_EQ(both.matmul_block_scales_lhs_node, UINT32_MAX);
    EXPECT_EQ(both.matmul_block_scales_rhs_node, UINT32_MAX);

    // A matmul's output is FP16, BF16 or FP32: an FP8 one is refused when the stage is compiled.
    for (const Expression& y : {Expression::matmul(x8, w, false, false, std::nullopt, DataType::FP8_E4M3),
                                Expression::matmul(x8, w8, false, false, std::nullopt, DataType::FP8_E5M2)}) {
        try {
            (void)planForTest(Expression::outputs({{"y", y}}).physicalOutputs());
            ADD_FAILURE() << "an FP8 matmul output was not refused";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("write no FP8"), std::string::npos) << e.what();
        }
    }

    // A matmul of FP8 operands with no output dtype of its own writes BF16 (an FP8 GEMM's default output).
    const PhysicalOutputs defaulted = resolvedForPlanningTest(Expression::outputs({{"y", Expression::matmul(x8, w8)}}).physicalOutputs());
    EXPECT_EQ(defaulted.expr->nodes.at(defaulted.outputs.at(0).node_idx).output_dtype, DataType::BF16);

    // Planned: a store for w only, and one matmul stage reading x8, w's copy and that copy's scales.
    const detail::EquationCompilerPlanForTests plan =
        planForTest(Expression::outputs({{"y", Expression::matmul(x8, w, false, false, std::nullopt, DataType::BF16)}}).physicalOutputs());
    size_t stores = 0;
    for (const PhysicalExecutionStage& stage : plan.stages) {
        if (stage.kind == PhysicalExecutionStage::Kind::Fp8BlockStore) {
            ++stores;
        } else if (stage.kind == PhysicalExecutionStage::Kind::Matmul) {
            const ExprNode& matmul = stage.expr.nodes.at(stage.expr.output_node);
            EXPECT_EQ(stage.input_value_ids.size(), 3u);  // x8, w's copy, its scales
            EXPECT_EQ(stage.expr.nodes.at(matmul.lhs).input_tensor_dtype, DataType::FP8_E4M3);
            EXPECT_EQ(matmul.matmul_block_scales_lhs_node, UINT32_MAX);
            ASSERT_NE(matmul.matmul_block_scales_rhs_node, UINT32_MAX);
            EXPECT_EQ(stage.expr.nodes.at(matmul.matmul_block_scales_rhs_node).input_tensor_dtype, DataType::UINT8);
        } else {
            ADD_FAILURE() << "unexpected stage " << executionStageKindName(stage.kind);
        }
    }
    EXPECT_EQ(stores, 1u);
}

namespace {

// A [rows, columns] BF16 matrix whose magnitudes change along both axes, so blocks either way take scales of their own.
std::vector<float> bf16Values(uint64_t rows, uint64_t columns, uint32_t salt) {
    std::vector<float> values(rows * columns);
    uint32_t state = salt * 2654435761U + 12345U;
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < columns; ++c) {
            state = state * 1664525U + 1013904223U;
            const float unit = static_cast<float>(static_cast<int32_t>((state >> 8) % 2001U) - 1000) / 1000.0f;
            values[r * columns + c] =
                __bfloat162float(__float2bfloat16(unit * std::ldexp(1.0f, static_cast<int>((r / 7 + c / 5) % 9) - 4)));
        }
    }
    return values;
}

Tensor gpuBf16(const std::vector<float>& values, uint64_t rows, uint64_t columns, Stream& stream) {
    Tensor host(cpuPlacement, TensorDescriptor(DataType::BF16, {rows, columns}));
    for (uint64_t i = 0; i < values.size(); ++i) host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(values[i]);
    Tensor device(gpuPlacement, host.getDescriptor());
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

// E4M3 values (exact in BF16 too) from bf16Values, and a device tensor holding them as stored.
std::vector<float> e4m3Values(uint64_t rows, uint64_t columns, uint32_t salt) {
    std::vector<float> values = bf16Values(rows, columns, salt);
    for (float& v : values) v = static_cast<float>(thor::rounding::toE4m3(v));
    return values;
}

Tensor gpuE4m3(const std::vector<float>& values, uint64_t rows, uint64_t columns, Stream& stream) {
    Tensor host(cpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {rows, columns}));
    for (uint64_t i = 0; i < values.size(); ++i) host.getMemPtr<__nv_fp8_e4m3>()[i] = thor::rounding::toE4m3(values[i]);
    Tensor device(gpuPlacement, host.getDescriptor());
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

std::vector<float> hostFloats(const Tensor& device, Stream& stream) {
    Tensor host = device.clone(cpuPlacement);
    host.copyFromAsync(device, stream);
    stream.synchronize();
    std::vector<float> values(host.getTotalNumElements());
    for (uint64_t i = 0; i < values.size(); ++i) {
        switch (host.getDataType()) {
            case DataType::BF16:
                values[i] = __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
                break;
            case DataType::FP8_E4M3:
                values[i] = static_cast<float>(host.getMemPtr<__nv_fp8_e4m3>()[i]);
                break;
            case DataType::FP8_E5M2:
                values[i] = static_cast<float>(host.getMemPtr<__nv_fp8_e5m2>()[i]);
                break;
            default:
                values[i] = host.getMemPtr<float>()[i];
        }
    }
    return values;
}

// What a copy holds, by Thor's block rule (Fp8BlockStoreTest checks the kernel's bytes against it): each block of 32
// along K takes the scale its amax gives, and each element is stored under it; returned dequantized, [rows, columns].
std::vector<float> quantized(const std::vector<float>& u, uint64_t rows, uint64_t columns, bool along_rows) {
    const uint64_t outers = along_rows ? rows : columns;
    const uint64_t k = along_rows ? columns : rows;
    std::vector<float> held(u.size());
    for (uint64_t outer = 0; outer < outers; ++outer) {
        for (uint64_t first = 0; first < k; first += 32) {
            const uint64_t end = std::min(k, first + 32);
            const auto at = [&](uint64_t l) { return along_rows ? outer * columns + l : l * columns + outer; };
            float amax = 0.0f;
            for (uint64_t l = first; l < end; ++l) amax = thor::rounding::amaxWith(amax, u[at(l)]);
            const unsigned char scale = thor::rounding::ue8m0ScaleOf(amax, thor::rounding::kE4m3Largest);
            for (uint64_t l = first; l < end; ++l) {
                const float element = static_cast<float>(thor::rounding::toE4m3(u[at(l)] * thor::rounding::ue8m0Reciprocal(scale)));
                held[at(l)] = element * thor::rounding::ue8m0Value(scale);
            }
        }
    }
    return held;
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

double normalizedError(const std::vector<float>& got, const std::vector<double>& want) {
    if (got.size() != want.size()) return 1e30;
    double largest = 1e-30, worst = 0.0;
    for (double w : want) largest = std::max(largest, std::fabs(w));
    for (size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e30;
        worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
    }
    return worst / largest;
}

}  // namespace

// The three GEMMs of a layer of rows x in -> out, run from one expression, each to D's precision of the product of the
// quantized values, and within quantization's reach of the BF16 product. Row counts that are not multiples of 32 (200,
// 77) and outer counts past one tile of 128 (256, 160).
TEST(ExpressionFp8BlockMatmul, ALayersThreeGemmsRunFromOneExpression) {
    if (!gpuRunsFp8BlockScales()) GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    Stream stream(0);
    struct Layer {
        uint64_t rows, in, out;
        DataType output;
    };
    for (const Layer& layer : {Layer{256, 128, 80, DataType::BF16}, Layer{200, 64, 48, DataType::FP32}, Layer{77, 96, 160, DataType::BF16}}) {
        const std::string name = std::to_string(layer.rows) + " rows, " + std::to_string(layer.in) + " in, " + std::to_string(layer.out) +
                                 " out into " + (layer.output == DataType::BF16 ? "BF16" : "FP32");
        SCOPED_TRACE(name);
        const std::vector<float> x = bf16Values(layer.rows, layer.in, 1);
        const std::vector<float> w = bf16Values(layer.in, layer.out, 2);
        const std::vector<float> dy = bf16Values(layer.rows, layer.out, 3);
        FusedEquation equation = FusedEquation::compile(layerGemms(layer.output).physicalOutputs(), 0);
        StampedExecutionPlan plan = equation.stamp({{"x", gpuBf16(x, layer.rows, layer.in, stream)},
                                                    {"w", gpuBf16(w, layer.in, layer.out, stream)},
                                                    {"dy", gpuBf16(dy, layer.rows, layer.out, stream)}},
                                                   stream);
        plan.run();
        stream.synchronize();

        const double precision = layer.output == DataType::BF16 ? 8e-3 : 1e-4;
        struct Gemm {
            const char* output;
            const std::vector<float>* a;
            const std::vector<float>* b;
            uint64_t rowsA, colsA, colsB;
            bool transposeA, transposeB;
        };
        for (const Gemm& g : {Gemm{"y", &x, &w, layer.rows, layer.in, layer.out, false, false},
                              Gemm{"dx", &dy, &w, layer.rows, layer.out, layer.out, false, true},
                              Gemm{"dw", &x, &dy, layer.rows, layer.in, layer.out, true, false}}) {
            SCOPED_TRACE(g.output);
            const uint64_t rowsB = g.b == &w ? layer.in : layer.rows;
            const std::vector<float> got = hostFloats(plan.output(g.output), stream);
            const std::vector<float> a_held = quantized(*g.a, g.rowsA, g.colsA, !g.transposeA);
            const std::vector<float> b_held = quantized(*g.b, rowsB, g.colsB, g.transposeB);
            const double stored = normalizedError(got, product(a_held, b_held, g.rowsA, g.colsA, g.colsB, g.transposeA, g.transposeB));
            const double unquantized = normalizedError(got, product(*g.a, *g.b, g.rowsA, g.colsA, g.colsB, g.transposeA, g.transposeB));
            std::printf("  fp8 block-scaled expression matmul, %s, %s: against the quantized values %.3g, against the BF16 values %.3g\n",
                        name.c_str(), g.output, stored, unquantized);
            EXPECT_LE(stored, precision);
            EXPECT_LE(unquantized, 0.12);
        }
    }
}

// A layer's three GEMMs with one operand stored as FP8 and the other wider, from one expression with no
// quantizeFp8Blocks in it: y = X8 W (X8 as stored, W quantized), dx = dY W8^T (dY FP32 quantized, W8 as stored), dw =
// X8^T dY. Each against the product of X8's values as they are and the wider operand's quantized values, to D's
// precision; and y8 = X8 W8, the unscaled GEMM, into BF16. 200 rows (not a multiple of 32) and 160 outputs (past one
// tile of 128).
TEST(ExpressionFp8BlockMatmul, AnFp8TensorAndAWiderOneRunOneBlockScaledGemm) {
    if (!gpuRunsFp8BlockScales()) GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    Stream stream(0);
    const uint64_t rows = 200, in = 96, out = 160;
    const std::vector<float> x8 = e4m3Values(rows, in, 11);
    const std::vector<float> w = bf16Values(in, out, 12);
    const std::vector<float> w8 = e4m3Values(in, out, 13);
    const std::vector<float> dy = bf16Values(rows, out, 14);  // exact in FP32 too
    const Expression x8_in = Expression::input("x8", DataType::FP8_E4M3, DataType::FP8_E4M3);
    const Expression w_in = Expression::input("w", DataType::BF16, DataType::BF16);
    const Expression w8_in = Expression::input("w8", DataType::FP8_E4M3, DataType::FP8_E4M3);
    const Expression dy_in = Expression::input("dy", DataType::FP32, DataType::FP32);
    const Outputs outputs = Expression::outputs({{"y", Expression::matmul(x8_in, w_in, false, false, std::nullopt, DataType::BF16)},
                                                 {"dx", Expression::matmul(dy_in, w8_in, false, true, std::nullopt, DataType::FP32)},
                                                 {"dw", Expression::matmul(x8_in, dy_in, true, false, std::nullopt, DataType::FP32)},
                                                 {"y8", Expression::matmul(x8_in, w8_in, false, false, std::nullopt, DataType::BF16)}});
    Tensor dy_device(gpuPlacement, TensorDescriptor(DataType::FP32, {rows, out}));
    {
        Tensor host(cpuPlacement, dy_device.getDescriptor());
        std::copy(dy.begin(), dy.end(), host.getMemPtr<float>());
        dy_device.copyFromAsync(host, stream);
        stream.synchronize();
    }
    FusedEquation equation = FusedEquation::compile(outputs.physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x8", gpuE4m3(x8, rows, in, stream)},
                                                {"w", gpuBf16(w, in, out, stream)},
                                                {"w8", gpuE4m3(w8, in, out, stream)},
                                                {"dy", dy_device}},
                                               stream);
    plan.run();
    stream.synchronize();

    struct Gemm {
        const char* output;
        std::vector<double> want;
        double precision;
    };
    const std::vector<Gemm> gemms = {
        {"y", product(x8, quantized(w, in, out, false), rows, in, out, false, false), 8e-3},
        {"dx", product(quantized(dy, rows, out, true), w8, rows, out, out, false, true), 1e-4},
        {"dw", product(x8, quantized(dy, rows, out, false), rows, in, out, true, false), 1e-4},
    };
    for (const Gemm& g : gemms) {
        const double error = normalizedError(hostFloats(plan.output(g.output), stream), g.want);
        std::printf("  fp8 x wider block-scaled matmul, %s: against the values as held %.3g\n", g.output, error);
        EXPECT_LE(error, g.precision) << g.output;
    }
    // y8: the unscaled GEMM of the two tensors as they are, into BF16.
    const Tensor y8 = plan.output("y8");
    EXPECT_EQ(y8.getDataType(), DataType::BF16);
    const double y8_error = normalizedError(hostFloats(y8, stream), product(x8, w8, rows, in, out, false, false));
    std::printf("  fp8 x fp8 unscaled matmul, y8: %.3g\n", y8_error);
    EXPECT_LE(y8_error, 8e-3);
}

namespace {

// Two layers: z = quantized X W, h = relu(z + b), y = quantized h W2. h's producer is pointwise over the first GEMM's
// output [rows, hidden] and the bias [hidden]; with `also_sum`, s = sum of h over its columns reads h too. z is an output
// as well, so a test can compute h from the device's own z.
Outputs twoLayers(bool also_sum) {
    const Expression x = Expression::input("x", DataType::BF16, DataType::BF16).quantizeFp8Blocks();
    const Expression w = Expression::input("w", DataType::BF16, DataType::BF16).quantizeFp8Blocks();
    const Expression b = Expression::input("b", DataType::BF16, DataType::BF16);
    const Expression w2 = Expression::input("w2", DataType::BF16, DataType::BF16).quantizeFp8Blocks();
    const Expression z = Expression::matmul(x, w, false, false, std::nullopt, DataType::BF16);
    const Expression h = (z + b).relu();
    const Expression y = Expression::matmul(h.quantizeFp8Blocks(), w2, false, false, std::nullopt, DataType::BF16);
    if (also_sum) return Expression::outputs({{"y", y}, {"z", z}, {"s", h.reduce_sum({1})}});
    return Expression::outputs({{"y", y}, {"z", z}});
}

size_t countStages(const std::vector<PhysicalExecutionStage>& stages, PhysicalExecutionStage::Kind kind) {
    return static_cast<size_t>(std::count_if(stages.begin(), stages.end(), [&](const PhysicalExecutionStage& stage) { return stage.kind == kind; }));
}

}  // namespace

// A quantization marked fusable (markFusableFp8BlockProducersInPlace sets the mark from the dims) takes its pointwise
// producer into its store: no fused stage is left, the store reads the GEMM's output and the bias, and its routes read
// the producer's result. Unmarked, the producer stays a stage of its own.
TEST(ExpressionFp8BlockMatmul, AMarkedQuantizationComputesItsPointwiseProducer) {
    for (const bool marked : {false, true}) {
        SCOPED_TRACE(marked ? "marked" : "not marked");
        PhysicalOutputs outputs = twoLayers(false).physicalOutputs();
        for (ExprNode& node : outputs.expr->nodes) {
            if (node.op == ExprOp::FP8_QUANTIZE_BLOCKS && node.lhs < outputs.expr->nodes.size() &&
                outputs.expr->nodes[node.lhs].op != ExprOp::INPUT) {
                node.fp8_block_fuse_producer = marked;
            }
        }
        const std::vector<PhysicalExecutionStage> stages = planForTest(outputs).stages;
        EXPECT_EQ(countStages(stages, PhysicalExecutionStage::Kind::FusedKernel), marked ? 0u : 1u);
        EXPECT_EQ(countStages(stages, PhysicalExecutionStage::Kind::Fp8BlockStore), 4u);
        EXPECT_EQ(countStages(stages, PhysicalExecutionStage::Kind::Matmul), 2u);
        for (const PhysicalExecutionStage& stage : stages) {
            if (stage.kind != PhysicalExecutionStage::Kind::Fp8BlockStore || stage.input_value_ids.size() == 1) continue;
            EXPECT_TRUE(marked);
            EXPECT_EQ(stage.input_value_ids.size(), 2u);  // the first GEMM's output and the bias
            EXPECT_EQ(stage.outputs.size(), 2u);          // h along its rows, and the scales: the second GEMM's lhs
        }
    }
}

namespace {

}  // namespace

// The two layers on the device: the store computes relu(z + b) from the first GEMM's BF16 output and quantizes it, with
// no pointwise stage in the plan. Against the host, from the device's own z: h = relu(z + b) as the expression has it,
// in BF16 (the sum rounded to BF16, as the unfused stage stores it; zip 2342 showed that a reference in FP32 misses by
// 3.5%: BF16's rounding moves about one element in twenty by an FP8 step), quantized by Thor's rule, times the
// quantized W2, to y's own rounding. With s = sum of h also asked for, the store writes h as well, and the reduction
// reads it.
TEST(ExpressionFp8BlockMatmul, TheStoreComputesBiasAndActivationThenQuantizes) {
    if (!gpuRunsFp8BlockScales()) GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    Stream stream(0);
    const uint64_t rows = 200, in = 64, hidden = 96, out = 48;
    const std::vector<float> x = bf16Values(rows, in, 4);
    const std::vector<float> w = bf16Values(in, hidden, 5);
    const std::vector<float> b = bf16Values(1, hidden, 6);
    const std::vector<float> w2 = bf16Values(hidden, out, 7);

    for (const bool also_sum : {false, true}) {
        SCOPED_TRACE(also_sum ? "h also summed" : "h quantized only");
        FusedEquation equation = FusedEquation::compile(twoLayers(also_sum).physicalOutputs(), 0);
        Tensor bias = gpuBf16(b, 1, hidden, stream);
        bias.reshape({hidden});
        StampedExecutionPlan plan = equation.stamp({{"x", gpuBf16(x, rows, in, stream)},
                                                    {"w", gpuBf16(w, in, hidden, stream)},
                                                    {"b", bias},
                                                    {"w2", gpuBf16(w2, hidden, out, stream)}},
                                                   stream);
        const std::vector<std::string> kinds = plan.stageKindNames();
        EXPECT_EQ(std::count(kinds.begin(), kinds.end(), std::string("FusedKernel")), 0) << "the pointwise producer is a stage of its own";
        EXPECT_EQ(std::count(kinds.begin(), kinds.end(), std::string("Fp8BlockStore")), 4);
        plan.run();
        stream.synchronize();
        const std::vector<float> z = hostFloats(plan.output("z"), stream);
        const double z_error = normalizedError(
            z, product(quantized(x, rows, in, true), quantized(w, in, hidden, false), rows, in, hidden, false, false));
        std::vector<float> h(rows * hidden);
        for (uint64_t r = 0; r < rows; ++r)
            for (uint64_t c = 0; c < hidden; ++c)
                h[r * hidden + c] = std::max(0.0f, __bfloat162float(__float2bfloat16(z[r * hidden + c] + b[c])));
        const std::vector<float> y = hostFloats(plan.output("y"), stream);
        const double stored = normalizedError(
            y, product(quantized(h, rows, hidden, true), quantized(w2, hidden, out, false), rows, hidden, out, false, false));
        const double unquantized = normalizedError(y, product(h, w2, rows, hidden, out, false, false));
        std::printf("  fp8 two layers%s: z against the host %.3g; y against the host's quantized h %.3g, against unquantized h and W2 %.3g\n",
                    also_sum ? " (h also summed)" : "", z_error, stored, unquantized);
        EXPECT_LE(z_error, 8e-3);
        EXPECT_LE(stored, 8e-3);
        EXPECT_LE(unquantized, 0.12);
        if (also_sum) {
            std::vector<double> s_want(rows, 0.0);
            for (uint64_t r = 0; r < rows; ++r)
                for (uint64_t c = 0; c < hidden; ++c) s_want[r] += __bfloat162float(__float2bfloat16(h[r * hidden + c]));
            const double sum_error = normalizedError(hostFloats(plan.output("s"), stream), s_want);
            std::printf("  fp8 two layers: s against the host %.3g\n", sum_error);
            EXPECT_LE(sum_error, 2e-2);
        }
    }
}

// FP8 forward, BF16 backward: y = quantized X quantized W runs block-scaled, and its gradients go straight through the
// quantizations to BF16 GEMMs of the matrices quantized: dX = dY W^T and dW = X^T dY, to BF16's rounding of the BF16
// products.
TEST(ExpressionFp8BlockMatmul, TheGradientGoesStraightThroughToBf16Gemms) {
    if (!gpuRunsFp8BlockScales()) GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    Stream stream(0);
    const uint64_t rows = 200, in = 64, out = 48;
    const std::vector<float> x = bf16Values(rows, in, 8);
    const std::vector<float> w = bf16Values(in, out, 9);
    const std::vector<float> dy = bf16Values(rows, out, 10);
    const Expression xe = Expression::input("x", DataType::BF16, DataType::BF16);
    const Expression we = Expression::input("w", DataType::BF16, DataType::BF16);
    FusedEquation forward = FusedEquation::compile(
        Expression::outputs({{"y", Expression::matmul(xe.quantizeFp8Blocks(), we.quantizeFp8Blocks(), false, false, std::nullopt, DataType::BF16)}})
            .physicalOutputs(),
        0);
    FusedEquation backward = forward.compileBackward({"x", "w"}, std::string("dy"));
    auto [forwardPlan, backwardPlan] = backward.stampForwardBackwardPair(
        {{"x", gpuBf16(x, rows, in, stream)}, {"w", gpuBf16(w, in, out, stream)}, {"dy", gpuBf16(dy, rows, out, stream)}}, stream);
    forwardPlan.run();
    backwardPlan.run();
    stream.synchronize();

    const std::vector<std::string> kinds = backwardPlan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), std::string("Fp8BlockStore")), 0) << "the backward quantizes nothing";
    const double y_error = normalizedError(
        hostFloats(forwardPlan.output("y"), stream), product(quantized(x, rows, in, true), quantized(w, in, out, false), rows, in, out, false, false));
    const double dx_error = normalizedError(hostFloats(backwardPlan.output("x_grad"), stream), product(dy, w, rows, out, out, false, true));
    const double dw_error = normalizedError(hostFloats(backwardPlan.output("w_grad"), stream), product(x, dy, rows, in, out, true, false));
    std::printf("  fp8 forward, bf16 backward: y %.3g, dx %.3g, dw %.3g\n", y_error, dx_error, dw_error);
    EXPECT_LE(y_error, 8e-3);
    EXPECT_LE(dx_error, 8e-3);
    EXPECT_LE(dw_error, 8e-3);
}

// A recipe names which of a layer's GEMMs run FP8 (Expression::fp8BlockMatmul). All three: the backward quantizes dY
// both ways (once, one store), W along its rows for dX = dY W^T, and X down its columns for dW = X^T dY. The forward
// FP8 and dX FP8 with dW in BF16: dW is the BF16 product. Each GEMM to its output's rounding of the host's product of
// what it reads.
TEST(ExpressionFp8BlockMatmul, ARecipeQuantizesTheGradientGemmsItNames) {
    if (!gpuRunsFp8BlockScales()) GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    Stream stream(0);
    const uint64_t rows = 200, in = 64, out = 48;
    const std::vector<float> x = bf16Values(rows, in, 11);
    const std::vector<float> w = bf16Values(in, out, 12);
    const std::vector<float> dy = bf16Values(rows, out, 13);
    const Expression xe = Expression::input("x", DataType::BF16, DataType::BF16);
    const Expression we = Expression::input("w", DataType::BF16, DataType::BF16);
    for (const bool fp8_weight_gradient : {true, false}) {
        SCOPED_TRACE(fp8_weight_gradient ? "all three FP8" : "dW in BF16");
        const Expression::Fp8MatmulRecipe recipe{.forward = true, .lhs_gradient = true, .rhs_gradient = fp8_weight_gradient};
        FusedEquation forward = FusedEquation::compile(
            Expression::outputs({{"y", Expression::fp8BlockMatmul(xe, we, false, false, recipe, DataType::BF16)}}).physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"x", "w"}, std::string("dy"));
        auto [forwardPlan, backwardPlan] = backward.stampForwardBackwardPair(
            {{"x", gpuBf16(x, rows, in, stream)}, {"w", gpuBf16(w, in, out, stream)}, {"dy", gpuBf16(dy, rows, out, stream)}}, stream);
        forwardPlan.run();
        backwardPlan.run();
        stream.synchronize();

        const std::vector<std::string> kinds = backwardPlan.stageKindNames();
        // dY (both ways) and W; and X where dW is FP8.
        EXPECT_EQ(std::count(kinds.begin(), kinds.end(), std::string("Fp8BlockStore")), fp8_weight_gradient ? 3 : 2);
        const double y_error = normalizedError(hostFloats(forwardPlan.output("y"), stream),
                                               product(quantized(x, rows, in, true), quantized(w, in, out, false), rows, in, out, false, false));
        const double dx_error = normalizedError(hostFloats(backwardPlan.output("x_grad"), stream),
                                                product(quantized(dy, rows, out, true), quantized(w, in, out, true), rows, out, out, false, true));
        const std::vector<double> dw_want = fp8_weight_gradient
                                                ? product(quantized(x, rows, in, false), quantized(dy, rows, out, false), rows, in, out, true, false)
                                                : product(x, dy, rows, in, out, true, false);
        const double dw_error = normalizedError(hostFloats(backwardPlan.output("w_grad"), stream), dw_want);
        const double dx_unquantized = normalizedError(hostFloats(backwardPlan.output("x_grad"), stream), product(dy, w, rows, out, out, false, true));
        std::printf("  fp8 recipe (dW %s): y %.3g, dx %.3g (against BF16 %.3g), dw %.3g\n", fp8_weight_gradient ? "FP8" : "BF16", y_error,
                    dx_error, dx_unquantized, dw_error);
        EXPECT_LE(y_error, 8e-3);
        EXPECT_LE(dx_error, 8e-3);
        EXPECT_LE(dw_error, 8e-3);
        EXPECT_LE(dx_unquantized, 0.12);
    }
}

// Copies stored before the expression that reads them (a layer stores its output's FP8 copies for the layer reading
// it): a quantization given them (StoredFp8Blocks) has its matmuls read them as they are. Stored along the rows only,
// the forward X W reads the stored copy and its scales, and the weight gradient X^T dY still has X stored down its
// columns here: one store for X, of that copy alone.
TEST(ExpressionFp8BlockMatmul, AStoredCopyIsReadAsItIsAndNotStoredAgain) {
    const Expression x_values = Expression::input("x", DataType::BF16, DataType::BF16);
    StoredFp8Blocks stored;
    stored.along_rows = Expression::input("x_rows", std::nullopt, DataType::FP8_E4M3);
    stored.along_rows_scales = Expression::input("x_rows_scales", std::nullopt, DataType::UINT8);
    const Expression x = x_values.quantizeFp8Blocks(DataType::FP8_E4M3, stored);
    const Expression w = Expression::input("w", DataType::BF16, DataType::BF16).quantizeFp8Blocks();
    const Expression dy = Expression::input("dy", DataType::BF16, DataType::BF16).quantizeFp8Blocks();
    const Outputs outputs = Expression::outputs({{"y", Expression::matmul(x, w, false, false, std::nullopt, DataType::BF16)},
                                                 {"dw", Expression::matmul(x, dy, true, false, std::nullopt, DataType::BF16)}});

    PhysicalOutputs lowered = resolvedForPlanningTest(outputs.physicalOutputs());
    lowerFp8BlockQuantization(*lowered.expr, lowered.outputs);
    const ExprNode& y = lowered.expr->nodes.at(lowered.outputs.at(0).node_idx);
    const auto input_name = [&](uint32_t node) {
        const ExprNode& input = lowered.expr->nodes.at(node);
        return input.op == ExprOp::INPUT ? lowered.expr->inputs.at(input.input_slot).name : std::string(opName(input.op));
    };
    EXPECT_EQ(input_name(y.lhs), "x_rows");
    EXPECT_EQ(input_name(y.matmul_block_scales_lhs_node), "x_rows_scales");
    const ExprNode& dw = lowered.expr->nodes.at(lowered.outputs.at(1).node_idx);
    EXPECT_EQ(lowered.expr->nodes.at(dw.lhs).op, ExprOp::FP8_BLOCKS_ALONG_COLUMNS);

    const detail::EquationCompilerPlanForTests plan = planForTest(outputs.physicalOutputs());
    std::multiset<ExprOp> routes;
    size_t stores = 0;
    for (const PhysicalExecutionStage& stage : plan.stages) {
        if (stage.kind != PhysicalExecutionStage::Kind::Fp8BlockStore) continue;
        ++stores;
        const std::multiset<ExprOp> these = routesOf(stage);
        routes.insert(these.begin(), these.end());
    }
    EXPECT_EQ(stores, 3u);  // x (down its columns), w and dy
    EXPECT_EQ(routes.count(ExprOp::FP8_BLOCKS_ALONG_ROWS), 0u) << "x along its rows is stored already; w and dy are read down their columns";
    EXPECT_EQ(routes.count(ExprOp::FP8_BLOCKS_ALONG_COLUMNS), 3u);

    // A stored copy comes with its scales, and is of the quantization's element dtype.
    StoredFp8Blocks half;
    half.along_rows = stored.along_rows;
    EXPECT_THROW((void)x_values.quantizeFp8Blocks(DataType::FP8_E4M3, half), std::invalid_argument);
    try {
        (void)planForTest(Expression::outputs({{"y", Expression::matmul(x_values.quantizeFp8Blocks(DataType::FP8_E5M2, stored), w, false, false,
                                                                         std::nullopt, DataType::BF16)}})
                              .physicalOutputs());
        ADD_FAILURE() << "an E4M3 copy read as E5M2 was not refused";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("element dtype"), std::string::npos) << e.what();
    }
}

// A layer outputting its matrix and the matrix's copies (fp8BlockCopy / fp8BlockScales): the copies' dtypes resolve
// (the scales are UINT8 bytes; zip 2347 refused them in toSupportedComputeDType), and with the copies marked fusable
// one store computes h = relu(z + b) and writes the four copies and h itself, the plan output (zip 2347 left a plan
// output's producer a stage of its own).
TEST(ExpressionFp8BlockMatmul, ALayerOutputsItsMatrixAndItsCopiesFromOneStore) {
    const Expression z = Expression::input("z", DataType::BF16, DataType::BF16);
    const Expression b = Expression::input("b", DataType::BF16, DataType::BF16);
    const Expression h = (z + b).relu();
    PhysicalOutputs outputs = Expression::outputs({{"h", h},
                                                   {"h_rows", h.fp8BlockCopy(true)},
                                                   {"h_rows_scales", h.fp8BlockScales(true)},
                                                   {"h_columns", h.fp8BlockCopy(false)},
                                                   {"h_columns_scales", h.fp8BlockScales(false)}})
                                  .physicalOutputs();
    for (ExprNode& node : outputs.expr->nodes) {
        if (isFp8BlockRouteOp(node.op)) node.fp8_block_fuse_producer = true;
    }
    const std::vector<PhysicalExecutionStage> stages = planForTest(outputs).stages;
    EXPECT_EQ(countStages(stages, PhysicalExecutionStage::Kind::FusedKernel), 0u);
    ASSERT_EQ(countStages(stages, PhysicalExecutionStage::Kind::Fp8BlockStore), 1u);
    for (const PhysicalExecutionStage& stage : stages) {
        if (stage.kind != PhysicalExecutionStage::Kind::Fp8BlockStore) continue;
        EXPECT_EQ(stage.input_value_ids.size(), 2u);  // z and b
        EXPECT_EQ(stage.outputs.size(), 5u);          // four copies and h
    }
}

// What a layer asks of the layer computing its input (Fp8BlockCopies.h): the copy its forward GEMM reads (X along its
// rows), and in training the copy the weight gradient reads (X down its columns) where its recipe runs that GEMM FP8.
TEST(ExpressionFp8BlockMatmul, ALayerAsksForTheCopiesItsRecipeReads) {
    const Expression x = Expression::input("x", DataType::BF16, DataType::BF16);
    const Expression w = Expression::input("w", DataType::BF16, DataType::BF16);
    const auto asks = [&](Expression::Fp8MatmulRecipe recipe, bool training) {
        const PhysicalOutputs outputs =
            Expression::outputs({{"y", Expression::fp8BlockMatmul(x, w, false, false, recipe, DataType::BF16)}}).physicalOutputs();
        return fp8BlockCopiesReadOfInput(outputs, "x", training);
    };
    const Fp8BlockCopyKey rows{true, DataType::FP8_E4M3};
    const Fp8BlockCopyKey columns{false, DataType::FP8_E4M3};
    EXPECT_EQ(asks({.forward = true, .lhs_gradient = true, .rhs_gradient = true}, true), (std::set<Fp8BlockCopyKey>{rows, columns}));
    EXPECT_EQ(asks({.forward = true, .lhs_gradient = true, .rhs_gradient = true}, false), (std::set<Fp8BlockCopyKey>{rows}));
    EXPECT_EQ(asks({.forward = true, .lhs_gradient = true, .rhs_gradient = false}, true), (std::set<Fp8BlockCopyKey>{rows}));
    EXPECT_TRUE(asks({.forward = false, .lhs_gradient = true, .rhs_gradient = true}, true).empty()) << "the forward quantizes nothing";
    EXPECT_EQ(fp8BlockCopyName("feature_input", rows), "__thor_fp8_feature_input_rows_e4m3");
    EXPECT_EQ(fp8BlockCopyScalesName("feature_input", columns), "__thor_fp8_feature_input_columns_e4m3_scales");
}

// When a layer reads its input only through stored copies, so that the layer computing the input need not write it: its
// forward reads a stored copy, and in training its weight gradient runs FP8 on the other stored copy. A copy missing, a
// BF16 weight gradient in training, or the input read any other way, and it reads the values.
TEST(ExpressionFp8BlockMatmul, ALayerReadsItsInputOnlyThroughCopiesWhenEveryGemmReadingItIsFp8OnAStoredCopy) {
    const Expression x = Expression::input("x", DataType::BF16, DataType::BF16);
    const Expression w = Expression::input("w", DataType::BF16, DataType::BF16);
    const Fp8BlockCopyKey rows{true, DataType::FP8_E4M3};
    const Fp8BlockCopyKey columns{false, DataType::FP8_E4M3};
    const auto reader = [&](Expression::Fp8MatmulRecipe recipe, bool also_summed) {
        const Expression y = Expression::fp8BlockMatmul(x, w, false, false, recipe, DataType::BF16);
        return also_summed ? Expression::outputs({{"y", y}, {"s", x.reduce_sum({1})}}).physicalOutputs()
                           : Expression::outputs({{"y", y}}).physicalOutputs();
    };
    const Expression::Fp8MatmulRecipe all{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    const Expression::Fp8MatmulRecipe bf16_weight_gradient{.forward = true, .lhs_gradient = true, .rhs_gradient = false};
    EXPECT_TRUE(fp8BlockInputReadOnlyThroughCopies(reader(all, false), "x", {rows, columns}, true));
    EXPECT_TRUE(fp8BlockInputReadOnlyThroughCopies(reader(all, false), "x", {rows}, false));
    EXPECT_FALSE(fp8BlockInputReadOnlyThroughCopies(reader(all, false), "x", {rows}, true)) << "dW reads x down its columns";
    EXPECT_FALSE(fp8BlockInputReadOnlyThroughCopies(reader(all, false), "x", {columns}, false)) << "the forward reads x along its rows";
    EXPECT_FALSE(fp8BlockInputReadOnlyThroughCopies(reader(bf16_weight_gradient, false), "x", {rows, columns}, true)) << "dW in BF16 reads x";
    EXPECT_TRUE(fp8BlockInputReadOnlyThroughCopies(reader(bf16_weight_gradient, false), "x", {rows}, false));
    EXPECT_FALSE(fp8BlockInputReadOnlyThroughCopies(reader(all, true), "x", {rows, columns}, true)) << "the sum reads x";
    EXPECT_FALSE(fp8BlockInputReadOnlyThroughCopies(reader(all, false), "z", {rows, columns}, true)) << "an input it does not have";
}

// A [batch, tokens, features] input, flattened to [batch * tokens, features] for the GEMM (as FullyConnected and
// Attention do): its copies are the tensor's (fp8BlockMatrixDimensions), so the layer asks for them, reads them, and
// reads the tensor only through them. A reshape to another matrix is not the tensor's, and without the input's dims only
// a quantization of the input itself counts.
TEST(ExpressionFp8BlockMatmul, ALayerFlatteningItsTokensInputAsksForAndReadsItsCopies) {
    const uint64_t batch = 2, tokens = 96, features = 64, out = 32;
    const Expression x = Expression::input("x", DataType::BF16, DataType::BF16);
    const Expression w = Expression::input("w", DataType::BF16, DataType::BF16);
    const Expression::Fp8MatmulRecipe all{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    const Fp8BlockCopyKey rows{true, DataType::FP8_E4M3};
    const Fp8BlockCopyKey columns{false, DataType::FP8_E4M3};
    const std::vector<uint64_t> dims{batch, tokens, features};
    const PhysicalOutputs reader =
        Expression::outputs({{"y", Expression::fp8BlockMatmul(x.reshape({batch * tokens, features}), w, false, false, all, DataType::BF16)}})
            .physicalOutputs();
    EXPECT_EQ(fp8BlockCopiesReadOfInput(reader, "x", true, dims), (std::set<Fp8BlockCopyKey>{rows, columns}));
    EXPECT_EQ(fp8BlockCopiesReadOfInput(reader, "x", false, dims), (std::set<Fp8BlockCopyKey>{rows}));
    EXPECT_TRUE(fp8BlockCopiesReadOfInput(reader, "x", true).empty()) << "without the input's dims";
    EXPECT_TRUE(fp8BlockCopiesReadOfInput(reader, "x", true, {batch, tokens * features / 2, 2}).empty()) << "another matrix";
    EXPECT_TRUE(fp8BlockInputReadOnlyThroughCopies(reader, "x", {rows, columns}, true, dims));
    EXPECT_FALSE(fp8BlockInputReadOnlyThroughCopies(reader, "x", {rows, columns}, true));
    const PhysicalOutputs also_summed =
        Expression::outputs({{"y", Expression::fp8BlockMatmul(x.reshape({batch * tokens, features}), w, false, false, all, DataType::BF16)},
                             {"s", x.reduce_sum({2})}})
            .physicalOutputs();
    EXPECT_FALSE(fp8BlockInputReadOnlyThroughCopies(also_summed, "x", {rows, columns}, true, dims)) << "the sum reads x";

    // Given the copies, the reader's matmul reads them, [batch * tokens, features], and it stores only W.
    PhysicalOutputs given = withStoredFp8BlockInputs(reader, "x", {rows, columns}, dims);
    given = resolvedForPlanningTest(given);
    lowerFp8BlockQuantization(*given.expr, given.outputs);
    const ExprNode& y = given.expr->nodes.at(given.outputs.at(0).node_idx);
    const ExprNode& lhs = given.expr->nodes.at(y.lhs);
    ASSERT_EQ(lhs.op, ExprOp::INPUT);
    EXPECT_EQ(given.expr->inputs.at(lhs.input_slot).name, fp8BlockCopyName("x", rows));
    const std::vector<PhysicalExecutionStage> stages = planForTest(withStoredFp8BlockInputs(reader, "x", {rows, columns}, dims)).stages;
    EXPECT_EQ(countStages(stages, PhysicalExecutionStage::Kind::Fp8BlockStore), 1u) << "W's";
    (void)out;
}

// A gated linear unit's output, stored as copies and not written: one store kernel computes value * swish(gate) from
// the two halves of its [rows, 2F] input, read where they are, and writes only the copies of its [batch * tokens, F]
// matrix.
TEST(ExpressionFp8BlockMatmul, AGatedUnitsCopiesAreStoredByOneKernelFromItsInputsHalves) {
    const uint64_t batch = 2, tokens = 96, half = 64;
    const Expression input = Expression::input("x", DataType::BF16, DataType::BF16);
    const std::vector<uint64_t> strides{tokens * 2 * half, 2 * half, 1};
    const Expression value = input.stridedView({batch, tokens, half}, strides, 0);
    const Expression gate = input.stridedView({batch, tokens, half}, strides, half);
    const Fp8BlockCopyKey rows{true, DataType::FP8_E4M3};
    const Fp8BlockCopyKey columns{false, DataType::FP8_E4M3};
    for (const bool unwritten : {true, false}) {
        SCOPED_TRACE(unwritten ? "h not written" : "h written");
        PhysicalOutputs outputs = withFp8BlockCopyOutputs(
            Expression::outputs({{"h", (value * gate.swish()).withOutputDType(DataType::BF16)}}).physicalOutputs(), "h", {rows, columns});
        if (unwritten) outputs.forward_unwritten_outputs.insert("h");
        const Tensor x(TensorPlacement(TensorPlacement::MemDevices::CPU), TensorDescriptor(DataType::BF16, {batch, tokens, 2 * half}));
        PhysicalOutputs optimized = detail::optimizeGemmPatternsForTests(outputs, {{"x", x}});
        for (const ExprNode& node : optimized.expr->nodes) {
            if (isFp8BlockRouteOp(node.op)) {
                EXPECT_TRUE(node.fp8_block_fuse_producer) << "the store computes the unit";
            }
        }
        const std::vector<std::vector<uint64_t>> dims = detail::gemmOptimizationNodeDimsForTests(optimized, {{"x", x}});
        for (size_t i = 0; i < optimized.expr->nodes.size(); ++i) {
            if (optimized.expr->nodes[i].op == ExprOp::FP8_BLOCKS_ALONG_ROWS) {
                EXPECT_EQ(dims[i], (std::vector<uint64_t>{batch * tokens, half}));
            }
        }
        if (unwritten) std::erase_if(optimized.outputs, [](const NamedOutput& output) { return output.name == "h"; });
        const std::vector<PhysicalExecutionStage> stages = planForTest(optimized).stages;
        ASSERT_EQ(stages.size(), 1u);
        EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::Fp8BlockStore);
        EXPECT_EQ(stages[0].input_value_ids.size(), 2u);                // the two halves
        EXPECT_EQ(stages[0].outputs.size(), unwritten ? 4u : 5u);       // the copies, and h where it is written
    }
}

// A gated linear unit's gradient, the sum of its two halves' scatters into [rows, 2F], stored as copies and not
// written: one store kernel computes each half's gradient in its column window (fp8BlockStoreWindowsOf), from dH and
// the two halves of the unit's input, read where they are. For every unit the GLU layer makes.
TEST(ExpressionFp8BlockMatmul, AGatedUnitsGradientIsStoredByOneKernelInItsColumnWindows) {
    const uint64_t batch = 2, tokens = 96, half = 64;
    const Fp8BlockCopyKey rows{true, DataType::FP8_E4M3};
    const Fp8BlockCopyKey columns{false, DataType::FP8_E4M3};
    const std::vector<uint64_t> strides{tokens * 2 * half, 2 * half, 1};
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    const Tensor x(cpu, TensorDescriptor(DataType::BF16, {batch, tokens, 2 * half}));
    const Tensor dh(cpu, TensorDescriptor(DataType::BF16, {batch, tokens, half}));
    for (int unit = 0; unit < 5; ++unit) {
        SCOPED_TRACE("unit " + std::to_string(unit));
        const Expression input = Expression::input("x", DataType::BF16, DataType::BF16);
        const Expression value = input.stridedView({batch, tokens, half}, strides, 0);
        const Expression g = input.stridedView({batch, tokens, half}, strides, half);
        const Expression gate = unit == 0 ? g.swish() : unit == 1 ? g.gelu() : unit == 2 ? g.sigmoid() : unit == 3 ? g.relu() : g;
        PhysicalOutputs forward = Expression::outputs({{"h", (value * gate).withOutputDType(DataType::BF16)}}).physicalOutputs();
        forward = resolvedForPlanningTest(forward);
        const PhysicalOutputs backward =
            buildBackwardOutputsWithForwardValueRequirements(forward, {"x"}, {{"h", "__grad_h"}}, std::unordered_map<std::string, DataType>{{"h", DataType::BF16}},
                                                             std::unordered_map<std::string, std::vector<uint64_t>>{{"x", {batch, tokens, 2 * half}}})
                .outputs;
        for (const bool unwritten : {true, false}) {
            SCOPED_TRACE(unwritten ? "dX not written" : "dX written");
            PhysicalOutputs optimized =
                detail::optimizeGemmPatternsForTests(withFp8BlockCopyOutputs(backward, "x_grad", {rows, columns}), {{"x", x}, {"__grad_h", dh}});
            if (unwritten) std::erase_if(optimized.outputs, [](const NamedOutput& output) { return output.name == "x_grad"; });
            const std::vector<PhysicalExecutionStage> stages = planForTest(optimized).stages;
            ASSERT_EQ(stages.size(), 1u);
            ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::Fp8BlockStore);
            EXPECT_EQ(stages[0].input_value_ids.size(), 3u);           // dH and the two halves
            EXPECT_EQ(stages[0].outputs.size(), unwritten ? 4u : 5u);  // the copies, and dX where it is written
            const std::shared_ptr<CompiledFp8BlockStore> store = EquationCompiler::compileFp8BlockStore(stages[0].expr, stages[0].outputs);
            ASSERT_EQ(store->windows.size(), 2u);
            EXPECT_EQ(store->windows[0].begin, 0u);
            EXPECT_EQ(store->windows[1].begin, half);
            EXPECT_EQ(store->windows[1].width, half);
            EXPECT_EQ(store->matrixDims(std::vector<std::vector<uint64_t>>(3, {batch, tokens, half})),
                      (std::vector<uint64_t>{batch * tokens, 2 * half}));
        }
    }
}

// A layer's backward whose FP8 GEMMs read its incoming gradient dY ([batch, tokens, features], flattened for them): it
// asks for the copies they read (the dX GEMM's along rows, the dW GEMM's down the columns) and, given them, stores one
// kernel fewer. Through a bias's gradient (a sum of dY) it still reads dY; through an activation's derivative it reads
// no copy of dY.
TEST(ExpressionFp8BlockMatmul, ALayersBackwardAsksForTheCopiesOfItsIncomingGradient) {
    const uint64_t batch = 2, tokens = 32, in = 64, out = 192;
    const Expression::Fp8MatmulRecipe all{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    const Fp8BlockCopyKey rows{true, DataType::FP8_E4M3};
    const Fp8BlockCopyKey columns{false, DataType::FP8_E4M3};
    const std::vector<uint64_t> dy{batch, tokens, out};
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    for (int variant = 0; variant < 4; ++variant) {  // plain; with a bias; with GELU; dX not asked for
        SCOPED_TRACE("variant " + std::to_string(variant));
        const Expression fin = Expression::input("x", DataType::BF16, DataType::BF16).reshape({batch * tokens, in});
        Expression y = Expression::fp8BlockMatmul(fin, Expression::input("w", DataType::BF16, DataType::BF16), false, false, all, DataType::BF16);
        if (variant == 1) y = y + Expression::input("b", DataType::BF16, DataType::BF16);
        if (variant == 2) y = y.gelu().withOutputDType(DataType::BF16);
        PhysicalOutputs forward = resolvedForPlanningTest(Expression::outputs({{"y", y.reshape(dy)}}).physicalOutputs());
        std::vector<std::string> wrt = {"w"};
        if (variant != 3) wrt.insert(wrt.begin(), "x");
        if (variant == 1) wrt.push_back("b");
        const PhysicalOutputs backward = buildBackwardOutputsWithForwardValueRequirements(
                                             forward, wrt, {{"y", "__grad_y"}}, std::unordered_map<std::string, DataType>{{"y", DataType::BF16}},
                                             std::unordered_map<std::string, std::vector<uint64_t>>{{"x", {batch, tokens, in}}, {"w", {in, out}}, {"b", {out}}})
                                             .outputs;
        const std::set<Fp8BlockCopyKey> asked = fp8BlockCopiesReadOfInput(backward, "__grad_y", false, dy);
        const std::set<Fp8BlockCopyKey> expected = variant == 2 ? std::set<Fp8BlockCopyKey>{}
                                                   : variant == 3 ? std::set<Fp8BlockCopyKey>{columns}
                                                                  : std::set<Fp8BlockCopyKey>{rows, columns};
        EXPECT_EQ(asked, expected);
        if (asked.empty()) continue;
        EXPECT_EQ(fp8BlockInputReadOnlyThroughCopies(backward, "__grad_y", asked, false, dy), variant != 1);
        std::unordered_map<std::string, Tensor> named = {{"x", Tensor(cpu, TensorDescriptor(DataType::BF16, {batch, tokens, in}))},
                                                         {"w", Tensor(cpu, TensorDescriptor(DataType::BF16, {in, out}))},
                                                         {"b", Tensor(cpu, TensorDescriptor(DataType::BF16, {out}))},
                                                         {"__grad_y", Tensor(cpu, TensorDescriptor(DataType::BF16, dy))}};
        for (const Fp8BlockCopyKey& key : asked) {
            named.emplace(fp8BlockCopyName("__grad_y", key), Tensor(cpu, TensorDescriptor(DataType::FP8_E4M3, {batch * tokens, out})));
            const uint64_t scales = key.along_rows ? thor::rounding::ue8m0ScaleBytes(batch * tokens, out) : thor::rounding::ue8m0ScaleBytes(out, batch * tokens);
            named.emplace(fp8BlockCopyScalesName("__grad_y", key), Tensor(cpu, TensorDescriptor(DataType::UINT8, std::vector<uint64_t>{scales})));
        }
        size_t stores[2];
        for (const bool given : {false, true}) {
            const PhysicalOutputs outputs = given ? withStoredFp8BlockInputs(backward, "__grad_y", asked, dy) : backward;
            stores[given] = countStages(planForTest(detail::optimizeGemmPatternsForTests(outputs, named)).stages,
                                        PhysicalExecutionStage::Kind::Fp8BlockStore);
        }
        EXPECT_EQ(stores[true] + 1, stores[false]) << "dY's store";
    }
}

// A norm's rows stored as the FP8 copy along rows alone (what an inference FP8 GEMM reads), and not written: the norm's
// stage writes the copy and its scales itself (NormFp8Rows), and there is no store. Both copies (a training GEMM's) stay a
// norm and a store, as does the copy along rows with THOR_NORM_FP8_ROWS=0.
TEST(ExpressionFp8BlockMatmul, ANormWritesItsRowsCopyAlongRowsItself) {
    const uint64_t batch = 2, tokens = 96, hidden = 256;
    const Fp8BlockCopyKey rows{true, DataType::FP8_E4M3};
    const Fp8BlockCopyKey columns{false, DataType::FP8_E4M3};
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    for (const bool layer : {false, true}) {
        for (const int variant : {0, 1, 2}) {  // the copy along rows; both copies; the copy along rows with the setting off
            SCOPED_TRACE(std::string(layer ? "LayerNorm" : "RMSNorm") + " variant " + std::to_string(variant));
            const Expression in = Expression::input("feature_input", DataType::BF16, DataType::BF16).reshape({batch * tokens, hidden});
            const Expression w = Expression::input("weights", DataType::FP32, DataType::FP32);
            const Expression norm = layer ? Expression::layerNorm(in, w, Expression::input("bias", DataType::FP32, DataType::FP32), hidden, 1e-5, DataType::FP32, DataType::BF16)
                                          : Expression::rmsNorm(in, w, hidden, 1e-5, DataType::FP32, DataType::BF16);
            PhysicalOutputs outputs = withFp8BlockCopyOutputs(Expression::outputs({{"feature_output", norm.reshape({batch, tokens, hidden})}}).physicalOutputs(),
                                                              "feature_output", variant == 1 ? std::set<Fp8BlockCopyKey>{rows, columns} : std::set<Fp8BlockCopyKey>{rows});
            outputs.forward_unwritten_outputs.insert("feature_output");
            const Tensor x(cpu, TensorDescriptor(DataType::BF16, {batch, tokens, hidden})), p(cpu, TensorDescriptor(DataType::FP32, {hidden}));
            PhysicalOutputs optimized = detail::optimizeGemmPatternsForTests(outputs, {{"feature_input", x}, {"weights", p}, {"bias", p}});
            optimized = resolvedForPlanningTest(optimized);
            std::erase_if(optimized.outputs, [](const NamedOutput& output) { return output.name == "feature_output"; });
            if (variant == 2) setenv("THOR_NORM_FP8_ROWS", "0", 1);
            const std::vector<PhysicalExecutionStage> stages = planForTest(optimized).stages;
            unsetenv("THOR_NORM_FP8_ROWS");
            const PhysicalExecutionStage::Kind kind = layer ? PhysicalExecutionStage::Kind::LayerNorm : PhysicalExecutionStage::Kind::RmsNorm;
            ASSERT_FALSE(stages.empty());
            EXPECT_EQ(stages[0].kind, kind);
            if (variant != 0) {
                ASSERT_EQ(stages.size(), 2u);
                EXPECT_EQ(stages[1].kind, PhysicalExecutionStage::Kind::Fp8BlockStore);
                continue;
            }
            ASSERT_EQ(stages.size(), 1u);
            ASSERT_EQ(stages[0].outputs.size(), 2u) << "the copy and its scales, and not the rows";
            std::optional<NormFp8Rows> fp8;
            if (layer) {
                const std::shared_ptr<CompiledLayerNorm> compiled = EquationCompiler::compileLayerNorm(stages[0].expr, stages[0].outputs);
                fp8 = compiled->fp8_rows;
                const CompiledExecutionStage stage(compiled, stages[0].input_value_ids, stages[0].outputs, stages[0].parameter_fan_overrides);
                compiled->checkStageArity(stage);
                const std::vector<std::vector<uint64_t>> dims = {{batch * tokens, hidden}, {hidden}, {hidden}};
                EXPECT_EQ(compiled->stageOutputDType(stage, fp8.value().copy_output), DataType::FP8_E4M3);
                EXPECT_EQ(compiled->stageOutputDims(stage, fp8.value().copy_output, dims), (std::vector<uint64_t>{batch * tokens, hidden}));
                EXPECT_EQ(compiled->stageOutputDType(stage, fp8.value().scales_output), DataType::UINT8);
                EXPECT_EQ(compiled->stageOutputDims(stage, fp8.value().scales_output, dims),
                          (std::vector<uint64_t>{thor::rounding::ue8m0ScaleBytes(batch * tokens, hidden)}));
                EXPECT_FALSE(compiled->stageFusion(stage, {}, {}).fusable());
            } else {
                const std::shared_ptr<CompiledRmsNorm> compiled = EquationCompiler::compileRmsNorm(stages[0].expr, stages[0].outputs);
                fp8 = compiled->fp8_rows;
                const CompiledExecutionStage stage(compiled, stages[0].input_value_ids, stages[0].outputs, stages[0].parameter_fan_overrides);
                compiled->checkStageArity(stage);
                const std::vector<std::vector<uint64_t>> dims = {{batch * tokens, hidden}, {hidden}};
                EXPECT_EQ(compiled->stageOutputDType(stage, fp8.value().copy_output), DataType::FP8_E4M3);
                EXPECT_EQ(compiled->stageOutputDims(stage, fp8.value().scales_output, dims),
                          (std::vector<uint64_t>{thor::rounding::ue8m0ScaleBytes(batch * tokens, hidden)}));
                EXPECT_FALSE(compiled->stageFusion(stage, {}, {}).fusable());
            }
            ASSERT_TRUE(fp8.has_value());
            EXPECT_FALSE(fp8->values_output.has_value());
        }
    }
}

// A weights input that declares its gradient's dtype (Expression::input's gradient_dtype): the block-scaled FP8
// weight-gradient GEMM writes dW in that dtype itself, FP32 for BF16 weights, with no cast after it, and `w_grad` is
// stored in it; dX keeps the input's dtype. Undeclared, dW is in the weights' dtype.
TEST(ExpressionFp8BlockMatmul, TheWeightGradientGemmWritesTheGradientDTypeItsInputDeclares) {
    const Expression::Fp8MatmulRecipe recipe{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    for (const bool declared : {true, false}) {
        SCOPED_TRACE(declared ? "FP32 gradient declared" : "undeclared");
        const Expression x = Expression::input("x", DataType::BF16, DataType::BF16);
        const Expression w = Expression::input("w", DataType::BF16, DataType::BF16, declared ? std::optional<DataType>(DataType::FP32) : std::nullopt);
        const PhysicalOutputs forward = resolvedForPlanningTest(
            Expression::outputs({{"y", Expression::fp8BlockMatmul(x, w, false, false, recipe, DataType::BF16)}}).physicalOutputs());
        const BackwardBuildResult backward = buildBackwardOutputsWithForwardValueRequirements(
            forward, {"x", "w"}, std::string("dy"),
            std::unordered_map<std::string, std::vector<uint64_t>>{{"x", {200, 64}}, {"w", {64, 48}}});
        const DataType want = declared ? DataType::FP32 : DataType::BF16;
        for (const NamedOutput& output : backward.outputs.outputs) {
            // The gradient GEMM under the output: the output itself, or what a reshape or cast of it reads.
            uint32_t gemm = output.node_idx;
            while (backward.outputs.expr->nodes.at(gemm).op != ExprOp::MATMUL && backward.outputs.expr->nodes.at(gemm).lhs != UINT32_MAX) {
                gemm = backward.outputs.expr->nodes.at(gemm).lhs;
            }
            ASSERT_EQ(backward.outputs.expr->nodes.at(gemm).op, ExprOp::MATMUL) << output.name;
            const DataType expected = output.name == "w_grad" ? want : DataType::BF16;
            EXPECT_EQ(backward.outputs.expr->nodes.at(gemm).output_dtype.value_or(DataType::UINT8), expected) << output.name << ": the GEMM's own output";
            EXPECT_EQ(backward.outputs.expr->nodes.at(output.node_idx).output_dtype.value_or(expected), expected) << output.name;
            EXPECT_EQ(output.materialization.storage_dtype.value_or(expected), expected) << output.name << ": its storage";
        }
    }
    EXPECT_THROW((void)Expression::input("w", DataType::BF16, DataType::BF16, DataType::FP8_E4M3), std::invalid_argument);
}

// What the layers' expressions become: the layer computing h outputs its copies beside h, and the layer reading h reads
// the copy along the rows as stored (an input of its own) and still stores h down its columns where it was not given it.
TEST(ExpressionFp8BlockMatmul, AGrantAddsOutputsToOneLayerAndStoredInputsToTheOther) {
    const Fp8BlockCopyKey rows{true, DataType::FP8_E4M3};
    const Fp8BlockCopyKey columns{false, DataType::FP8_E4M3};
    const Expression z = Expression::input("z", DataType::BF16, DataType::BF16);
    const Expression b = Expression::input("b", DataType::BF16, DataType::BF16);
    const PhysicalOutputs producer = withFp8BlockCopyOutputs(Expression::outputs({{"h", (z + b).relu()}}).physicalOutputs(), "h", {rows, columns});
    std::set<std::string> names;
    for (const NamedOutput& output : producer.outputs) names.insert(output.name);
    EXPECT_EQ(names, (std::set<std::string>{"h", fp8BlockCopyName("h", rows), fp8BlockCopyScalesName("h", rows), fp8BlockCopyName("h", columns),
                                            fp8BlockCopyScalesName("h", columns)}));
    const std::vector<PhysicalExecutionStage> producer_stages = planForTest(producer).stages;
    EXPECT_EQ(countStages(producer_stages, PhysicalExecutionStage::Kind::Fp8BlockStore), 1u);

    const Expression h = Expression::input("h", DataType::BF16, DataType::BF16);
    const Expression w = Expression::input("w", DataType::BF16, DataType::BF16);
    const Expression::Fp8MatmulRecipe recipe{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    PhysicalOutputs reader = withStoredFp8BlockInputs(
        Expression::outputs({{"y", Expression::fp8BlockMatmul(h, w, false, false, recipe, DataType::BF16)},
                             {"dw", Expression::matmul(h.quantizeFp8Blocks(), w.quantizeFp8Blocks(), true, false, std::nullopt, DataType::BF16)}})
            .physicalOutputs(),
        "h",
        {rows});
    reader = resolvedForPlanningTest(reader);
    lowerFp8BlockQuantization(*reader.expr, reader.outputs);
    const auto input_name = [&](uint32_t node) {
        const ExprNode& input = reader.expr->nodes.at(node);
        return input.op == ExprOp::INPUT ? reader.expr->inputs.at(input.input_slot).name : std::string(opName(input.op));
    };
    const ExprNode& y = reader.expr->nodes.at(reader.outputs.at(0).node_idx);
    EXPECT_EQ(input_name(y.lhs), fp8BlockCopyName("h", rows));
    EXPECT_EQ(input_name(y.matmul_block_scales_lhs_node), fp8BlockCopyScalesName("h", rows));
    const ExprNode& dw = reader.expr->nodes.at(reader.outputs.at(1).node_idx);
    EXPECT_EQ(reader.expr->nodes.at(dw.lhs).op, ExprOp::FP8_BLOCKS_ALONG_COLUMNS);
}

// What a layer stores for the layer reading its output, on the device: the producing expression computes h = relu(z + b)
// and outputs h with its FP8 copies along the rows and down the columns (fp8BlockCopy / fp8BlockScales), all from one
// store kernel and no pointwise stage. The reading layer's all-FP8 GEMMs (y = h W, dh = dY W^T, dW = h^T dY) are given
// the copies: its forward stores only W, its backward only dY and W; and y, dh and dW match the same layer quantizing h
// itself, to the GEMMs' own rounding (the copies are the same bytes; the two plans may pick different GEMM algorithms).
TEST(ExpressionFp8BlockMatmul, AReaderGivenItsInputsCopiesMatchesQuantizingItself) {
    if (!gpuRunsFp8BlockScales()) GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    Stream stream(0);
    const uint64_t rows = 256, hidden = 96, out = 64;
    const std::vector<float> z = bf16Values(rows, hidden, 14);
    const std::vector<float> b = bf16Values(1, hidden, 15);
    const std::vector<float> w = bf16Values(hidden, out, 16);
    const std::vector<float> dy = bf16Values(rows, out, 17);

    const Expression ze = Expression::input("z", DataType::BF16, DataType::BF16);
    const Expression be = Expression::input("b", DataType::BF16, DataType::BF16);
    const Expression he = (ze + be).relu();
    FusedEquation producer = FusedEquation::compile(Expression::outputs({{"h", he},
                                                                         {"h_rows", he.fp8BlockCopy(true)},
                                                                         {"h_rows_scales", he.fp8BlockScales(true)},
                                                                         {"h_columns", he.fp8BlockCopy(false)},
                                                                         {"h_columns_scales", he.fp8BlockScales(false)}})
                                                        .physicalOutputs(),
                                                    0);
    Tensor bias = gpuBf16(b, 1, hidden, stream);
    bias.reshape({hidden});
    StampedExecutionPlan produced = producer.stamp({{"z", gpuBf16(z, rows, hidden, stream)}, {"b", bias}}, stream);
    const std::vector<std::string> producer_kinds = produced.stageKindNames();
    EXPECT_EQ(std::count(producer_kinds.begin(), producer_kinds.end(), std::string("Fp8BlockStore")), 1);
    EXPECT_EQ(std::count(producer_kinds.begin(), producer_kinds.end(), std::string("FusedKernel")), 0) << "relu(z + b) is a stage of its own";
    produced.run();
    stream.synchronize();

    const Expression::Fp8MatmulRecipe recipe{.forward = true, .lhs_gradient = true, .rhs_gradient = true};
    const Expression h = Expression::input("h", DataType::BF16, DataType::BF16);
    const Expression we = Expression::input("w", DataType::BF16, DataType::BF16);
    StoredFp8Blocks stored;
    stored.along_rows = Expression::input("h_rows", std::nullopt, DataType::FP8_E4M3);
    stored.along_rows_scales = Expression::input("h_rows_scales", std::nullopt, DataType::UINT8);
    stored.along_columns = Expression::input("h_columns", std::nullopt, DataType::FP8_E4M3);
    stored.along_columns_scales = Expression::input("h_columns_scales", std::nullopt, DataType::UINT8);

    struct Run {
        std::vector<float> y, dh, dw;
        long forward_stores = 0, backward_stores = 0;
    };
    const auto run = [&](bool given_copies) {
        const Expression lhs = given_copies ? h.quantizeFp8Blocks(DataType::FP8_E4M3, stored) : h;
        FusedEquation forward = FusedEquation::compile(
            Expression::outputs({{"y", Expression::fp8BlockMatmul(lhs, we, false, false, recipe, DataType::BF16)}}).physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"h", "w"}, std::string("dy"));
        std::unordered_map<std::string, Tensor> inputs{{"h", produced.output("h")},
                                                       {"w", gpuBf16(w, hidden, out, stream)},
                                                       {"dy", gpuBf16(dy, rows, out, stream)}};
        if (given_copies) {
            for (const char* name : {"h_rows", "h_rows_scales", "h_columns", "h_columns_scales"}) inputs.emplace(name, produced.output(name));
        }
        auto [forwardPlan, backwardPlan] = backward.stampForwardBackwardPair(inputs, stream);
        forwardPlan.run();
        backwardPlan.run();
        stream.synchronize();
        Run result;
        const std::vector<std::string> forward_kinds = forwardPlan.stageKindNames();
        const std::vector<std::string> backward_kinds = backwardPlan.stageKindNames();
        result.forward_stores = std::count(forward_kinds.begin(), forward_kinds.end(), std::string("Fp8BlockStore"));
        result.backward_stores = std::count(backward_kinds.begin(), backward_kinds.end(), std::string("Fp8BlockStore"));
        result.y = hostFloats(forwardPlan.output("y"), stream);
        result.dh = hostFloats(backwardPlan.output("h_grad"), stream);
        result.dw = hostFloats(backwardPlan.output("w_grad"), stream);
        return result;
    };
    const Run itself = run(false);
    const Run given = run(true);
    EXPECT_EQ(itself.forward_stores, 2);   // h along its rows, W down its columns
    EXPECT_EQ(given.forward_stores, 1);    // W
    EXPECT_EQ(itself.backward_stores, 3);  // dY both ways, W along its rows, h down its columns
    EXPECT_EQ(given.backward_stores, 2);   // dY, W
    const auto against = [](const std::vector<float>& got, const std::vector<float>& want) {
        return normalizedError(got, std::vector<double>(want.begin(), want.end()));
    };
    const double y_error = against(given.y, itself.y), dh_error = against(given.dh, itself.dh), dw_error = against(given.dw, itself.dw);
    std::printf("  fp8 copies given against quantized in place: y %.3g, dh %.3g, dw %.3g\n", y_error, dh_error, dw_error);
    EXPECT_LE(y_error, 1e-3);
    EXPECT_LE(dh_error, 1e-3);
    EXPECT_LE(dw_error, 1e-3);
}

// Two of an expression's inputs bound to one tensor (self-attention's query, key and value are) are quantized once: the
// second store takes the first one's copy and runs no kernel. Bound to two tensors holding the same values, each is
// quantized, and the products are the same.
TEST(ExpressionFp8BlockMatmul, TwoInputsBoundToOneTensorAreQuantizedOnce) {
    if (!gpuRunsFp8BlockScales()) GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    Stream stream(0);
    const uint64_t rows = 200, in = 64, out = 48;
    const std::vector<float> x = bf16Values(rows, in, 21);
    const std::vector<float> w1 = bf16Values(in, out, 22);
    const std::vector<float> w2 = bf16Values(in, out, 23);
    const Expression::Fp8MatmulRecipe forwardOnly{.forward = true, .lhs_gradient = false, .rhs_gradient = false};
    const Expression x1 = Expression::input("x1", DataType::BF16, DataType::BF16);
    const Expression x2 = Expression::input("x2", DataType::BF16, DataType::BF16);
    const Expression w1e = Expression::input("w1", DataType::BF16, DataType::BF16);
    const Expression w2e = Expression::input("w2", DataType::BF16, DataType::BF16);
    FusedEquation equation = FusedEquation::compile(
        Expression::outputs({{"y1", Expression::fp8BlockMatmul(x1, w1e, false, false, forwardOnly, DataType::FP32)},
                             {"y2", Expression::fp8BlockMatmul(x2, w2e, false, false, forwardOnly, DataType::FP32)}})
            .physicalOutputs(),
        0);
    const Tensor one = gpuBf16(x, rows, in, stream);
    const Tensor other = gpuBf16(x, rows, in, stream);
    const Tensor w1Tensor = gpuBf16(w1, in, out, stream);
    const Tensor w2Tensor = gpuBf16(w2, in, out, stream);
    const auto run = [&](const Tensor& second, long expected_stores) {
        StampedExecutionPlan plan = equation.stamp({{"x1", one}, {"x2", second}, {"w1", w1Tensor}, {"w2", w2Tensor}}, stream);
        const std::vector<std::string> kinds = plan.stageKindNames();
        EXPECT_EQ(std::count(kinds.begin(), kinds.end(), std::string("Fp8BlockStore")), expected_stores);
        EXPECT_EQ(std::count(kinds.begin(), kinds.end(), std::string("Matmul")), 2);
        plan.run();
        stream.synchronize();
        return std::make_pair(hostFloats(plan.output("y1"), stream), hostFloats(plan.output("y2"), stream));
    };
    const std::vector<float> x_held = quantized(x, rows, in, true);
    const std::vector<double> y1 = product(x_held, quantized(w1, in, out, false), rows, in, out, false, false);
    const std::vector<double> y2 = product(x_held, quantized(w2, in, out, false), rows, in, out, false, false);
    const auto shared = run(one, 3);      // x once, w1, w2
    const auto separate = run(other, 4);  // x twice
    EXPECT_LE(normalizedError(shared.first, y1), 1e-3);
    EXPECT_LE(normalizedError(shared.second, y2), 1e-3);
    EXPECT_LE(normalizedError(separate.first, y1), 1e-3);
    EXPECT_LE(normalizedError(separate.second, y2), 1e-3);
}
