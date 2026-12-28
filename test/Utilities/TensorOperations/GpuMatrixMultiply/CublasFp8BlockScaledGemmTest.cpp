// Thor's GEMM under FP8 block scales (CublasFp8Scaling::Blocks32Ue8m0: a UE8M0 scale a block of 32 along K): which
// operations and shapes it takes, and, on a device, a layer's three GEMMs (forward, input gradient, weight gradient)
// reading the tensors Fp8BlockStore wrote, each in the layout its tensor is stored in, against the CPU.

#include "Utilities/Expression/Fp8BlockStore.h"
#include "Utilities/Expression/Fp8UnfoldStore.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

using MatmulDataTypes = CublasMatrixMultiply::MatmulDataTypes;
using Fp8MatmulScales = CublasMatrixMultiply::Fp8MatmulScales;

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

// Blackwell's 32-element UE8M0 block scales: compute capability 10 and up (cuBLAS documents them for 10.0+; the RTX
// 5090, 12.0, runs them).
bool gpuRunsFp8BlockScales(int gpuNum) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, gpuNum) != cudaSuccess)
        return false;
    return prop.major >= 10;
}

OperationType blockScaled(cudaDataType_t a, cudaDataType_t b, cudaDataType_t d) {
    return OperationType(CUBLAS_COMPUTE_32F, CUDA_R_32F, a, b, d, d, CublasFp8Scaling::Blocks32Ue8m0);
}

}  // namespace

// Block scales go with FP8 A and B (not both E5M2) into C and D of one 16- or 32-bit type, FP32 compute; and they are
// part of what an operation is, so a kernel selected for one scaling is not the other's.
TEST(CublasFp8BlockScaledGemm, BlockScalesGoWithFp8IntoAWiderOutput) {
    const CublasFp8Scaling blocks = CublasFp8Scaling::Blocks32Ue8m0;
    const auto supported = [&](cudaDataType_t a, cudaDataType_t b, cudaDataType_t c, cudaDataType_t d, cublasComputeType_t compute) {
        return isSupportedCublasLtOperationType(compute, CUDA_R_32F, a, b, c, d, blocks);
    };
    EXPECT_TRUE(supported(CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F));
    EXPECT_TRUE(supported(CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F));
    EXPECT_TRUE(supported(CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F));
    EXPECT_TRUE(supported(CUDA_R_8F_E4M3, CUDA_R_8F_E5M2, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F));
    EXPECT_TRUE(supported(CUDA_R_8F_E5M2, CUDA_R_8F_E4M3, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F));
    EXPECT_FALSE(supported(CUDA_R_8F_E5M2, CUDA_R_8F_E5M2, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F));
    EXPECT_FALSE(supported(CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF, CUDA_R_8F_E4M3, CUBLAS_COMPUTE_32F));  // no FP8 D
    EXPECT_FALSE(supported(CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_32F, CUDA_R_16BF, CUBLAS_COMPUTE_32F));     // C is D's type
    EXPECT_FALSE(supported(CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F));
    EXPECT_FALSE(supported(CUDA_R_8F_E4M3, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F));
    EXPECT_FALSE(supported(CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F_FAST_TF32));
    EXPECT_THROW(blockScaled(CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3), std::exception);

    const OperationType scaled = blockScaled(CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF);
    const OperationType unscaled(CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF, CUDA_R_16BF);
    EXPECT_TRUE(scaled.isFp8BlockScaled());
    EXPECT_FALSE(unscaled.isFp8BlockScaled());
    EXPECT_FALSE(scaled == unscaled);
    EXPECT_TRUE(scaled == blockScaled(CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF));
    EXPECT_NE(std::hash<OperationType>()(scaled), std::hash<OperationType>()(unscaled));

    const MatmulDataTypes dataTypes = MatmulDataTypes::fp8BlockScaled(DataType::FP8_E4M3, DataType::FP8_E4M3, DataType::BF16);
    EXPECT_EQ(dataTypes.C, DataType::BF16);
    EXPECT_EQ(dataTypes.D, DataType::BF16);
    EXPECT_EQ(dataTypes.compute, DataType::FP32);
    EXPECT_EQ(dataTypes.fp8Scaling, CublasFp8Scaling::Blocks32Ue8m0);
    EXPECT_EQ(MatmulDataTypes(DataType::FP8_E4M3, DataType::FP8_E4M3, DataType::BF16, DataType::BF16).fp8Scaling, CublasFp8Scaling::Unscaled);
}

// The block scales' pointers: A's and B's, swapped where cuBLASLt's operands are Thor's swapped. They are the only
// scales a GEMM takes (no tensor-wide scale).
TEST(CublasFp8BlockScaledGemm, BlockScalesAreAAndBsAndSwapWithThem) {
    const uint8_t a[1] = {0}, b[1] = {0};
    const Fp8MatmulScales scales = Fp8MatmulScales::blocks(a, b);
    EXPECT_TRUE(scales.hasABlockScales());
    EXPECT_TRUE(scales.hasBBlockScales());
    EXPECT_TRUE(scales.hasAnyBlockScales());
    const Fp8MatmulScales swapped = scales.swappedAB();
    EXPECT_EQ(swapped.ABlockScaleDevicePointer, b);
    EXPECT_EQ(swapped.BBlockScaleDevicePointer, a);
    EXPECT_FALSE(Fp8MatmulScales::none().hasAnyBlockScales());
}

// The shapes cuBLASLt runs block-scaled (thor_library_support_probe, 128 cases on an RTX 5090): A's, B's and D's
// columns, times their element sizes, multiples of 16 bytes; every row count. Unscaled FP8 keeps its even N and K.
TEST(CublasFp8BlockScaledGemm, TheShapeRuleIsOnEachStoredMatrixsColumns) {
    const OperationType bf16Out = blockScaled(CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF);
    const OperationType fp32Out = blockScaled(CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_32F);
    const auto ok = [](const OperationType &op, int rowsA, int colsA, int rowsB, int colsB, bool tA, bool tB) {
        return !cublasLtFp8GemmShapeProblem(op, rowsA, colsA, rowsB, colsB, tA, tB).has_value();
    };
    // A layer of 200 rows, 128 in, 80 out: forward X W, input gradient dY W^T, weight gradient X^T dY.
    EXPECT_TRUE(ok(bf16Out, 200, 128, 128, 80, false, false));
    EXPECT_TRUE(ok(bf16Out, 200, 80, 128, 80, false, true));
    EXPECT_TRUE(ok(bf16Out, 200, 128, 200, 80, true, false));
    // Any row count, a partial batch's included.
    EXPECT_TRUE(ok(bf16Out, 1, 64, 64, 48, false, false));
    EXPECT_TRUE(ok(bf16Out, 77, 64, 77, 48, true, false));
    // A's columns, B's columns, D's columns.
    EXPECT_FALSE(ok(bf16Out, 64, 40, 40, 48, false, false));
    EXPECT_FALSE(ok(bf16Out, 64, 64, 64, 52, false, false));
    EXPECT_FALSE(ok(bf16Out, 64, 64, 52, 64, false, true));  // D's 52 BF16 columns are 104 bytes
    EXPECT_TRUE(ok(bf16Out, 64, 64, 56, 64, false, true));   // 112
    EXPECT_TRUE(ok(fp32Out, 64, 64, 52, 64, false, true));   // 208 bytes of FP32
    const std::optional<std::string> problem = cublasLtFp8GemmShapeProblem(bf16Out, 64, 40, 40, 48, false, false);
    ASSERT_TRUE(problem.has_value());
    EXPECT_NE(problem->find("A's columns (40)"), std::string::npos) << *problem;

    const OperationType unscaled(CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF, CUDA_R_16BF);
    EXPECT_TRUE(ok(unscaled, 64, 40, 40, 52, false, false));
    EXPECT_FALSE(ok(unscaled, 64, 41, 41, 52, false, false));
    EXPECT_FALSE(ok(unscaled, 64, 40, 40, 51, false, false));
}

namespace {

// A matrix of BF16 values on the GPU, and what it holds as FP32.
struct Bf16Matrix {
    Tensor gpu;
    std::vector<float> values;
};

Bf16Matrix randomBf16(uint64_t rows, uint64_t columns, uint32_t seed, Stream &stream) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::BF16, {rows, columns}));
    __nv_bfloat16 *const out = cpu.getMemPtr<__nv_bfloat16>();
    Bf16Matrix matrix;
    matrix.values.resize(rows * columns);
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < columns; ++c) {
            // A magnitude that changes along both axes, so that blocks along either take scales of their own.
            const float value = unit(gen) * std::ldexp(1.0f, static_cast<int>((r / 7 + c / 5) % 9) - 4);
            out[r * columns + c] = __float2bfloat16(value);
            matrix.values[r * columns + c] = __bfloat162float(out[r * columns + c]);
        }
    }
    matrix.gpu = Tensor(gpuPlacement, TensorDescriptor(DataType::BF16, {rows, columns}));
    matrix.gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return matrix;
}

std::vector<uint8_t> bytesFromGpu(const Tensor &gpu, Stream &stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const uint8_t *const in = static_cast<const uint8_t *>(cpu.getMemPtr<void>());
    return std::vector<uint8_t>(in, in + cpu.getArraySizeInBytes());
}

std::vector<float> floatsFromGpu(const Tensor &gpu, Stream &stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const uint64_t count = cpu.getTotalNumElements();
    std::vector<float> values(count);
    if (gpu.getDataType() == DataType::BF16) {
        const __nv_bfloat16 *const in = cpu.getMemPtr<__nv_bfloat16>();
        for (uint64_t i = 0; i < count; ++i) values[i] = __bfloat162float(in[i]);
    } else {
        const float *const in = cpu.getMemPtr<float>();
        for (uint64_t i = 0; i < count; ++i) values[i] = in[i];
    }
    return values;
}

// A matrix stored by the block store, both ways: each FP8 tensor with its scales, and what each holds as FP32 (an
// element times its block's scale), downloaded and decoded here.
struct Quantized {
    Tensor along_rows, along_rows_scales, along_columns, along_columns_scales;
    std::vector<float> rows_values, columns_values;
};

Quantized quantize(const Bf16Matrix &matrix, uint64_t rows, uint64_t columns, Stream &stream) {
    Fp8BlockStore::Spec spec;
    spec.input_dtype = DataType::BF16;
    spec.columns = columns;
    spec.along_rows = DataType::FP8_E4M3;
    spec.along_columns = DataType::FP8_E4M3;
    const Fp8BlockStoreKernel kernel(spec, 0);
    Quantized q;
    q.along_rows = Tensor(gpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {rows, columns}));
    q.along_columns = Tensor(gpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {rows, columns}));
    q.along_rows_scales = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongRowsScaleBytes(spec, rows)}));
    q.along_columns_scales = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongColumnsScaleBytes(spec, rows)}));
    Fp8BlockStoreKernel::Outputs outputs;
    outputs.along_rows = &q.along_rows;
    outputs.along_rows_scales = &q.along_rows_scales;
    outputs.along_columns = &q.along_columns;
    outputs.along_columns_scales = &q.along_columns_scales;
    kernel.run(matrix.gpu, {}, {}, outputs, rows, stream);
    stream.synchronize();

    const auto decode = [&](const Tensor &values, const Tensor &scales, bool along_rows) {
        const std::vector<uint8_t> bytes = bytesFromGpu(values, stream);
        const std::vector<uint8_t> scale_bytes = bytesFromGpu(scales, stream);
        const uint64_t padded = thor::rounding::ue8m0PaddedBlocks(along_rows ? columns : rows);
        std::vector<float> decoded(rows * columns);
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint64_t c = 0; c < columns; ++c) {
                __nv_fp8_e4m3 element;
                std::memcpy(&element, &bytes[r * columns + c], 1);
                const unsigned char scale =
                    scale_bytes[along_rows ? thor::rounding::ue8m0ScaleOffset(r, c / 32, padded) : thor::rounding::ue8m0ScaleOffset(c, r / 32, padded)];
                decoded[r * columns + c] = static_cast<float>(element) * thor::rounding::ue8m0Value(scale);
            }
        }
        return decoded;
    };
    q.rows_values = decode(q.along_rows, q.along_rows_scales, true);
    q.columns_values = decode(q.along_columns, q.along_columns_scales, false);
    return q;
}

// D = op(A) op(B) for row-major A and B, in double.
std::vector<double> product(const std::vector<float> &a,
                            const std::vector<float> &b,
                            uint64_t rowsA,
                            uint64_t colsA,
                            uint64_t rowsB,
                            uint64_t colsB,
                            bool transposeA,
                            bool transposeB) {
    const uint64_t m = transposeA ? colsA : rowsA, k = transposeA ? rowsA : colsA, n = transposeB ? rowsB : colsB;
    std::vector<double> d(m * n, 0.0);
    for (uint64_t i = 0; i < m; ++i) {
        for (uint64_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (uint64_t l = 0; l < k; ++l) {
                const double x = a[transposeA ? l * colsA + i : i * colsA + l];
                const double y = b[transposeB ? j * colsB + l : l * colsB + j];
                sum += x * y;
            }
            d[i * n + j] = sum;
        }
    }
    return d;
}

double normalizedError(const std::vector<float> &got, const std::vector<double> &want) {
    double largest = 1e-30, worst = 0.0;
    for (double w : want) largest = std::max(largest, std::fabs(w));
    for (size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(got[i]))
            return 1e30;
        worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
    }
    return worst / largest;
}

// One GEMM through Thor's selection and kernel: chosen (the timing contest gives the operands scales of its own),
// materialized, launched with the operands' block scales; D returned as FP32.
std::vector<float> runBlockScaledGemm(const Tensor &A,
                                      const Tensor &B,
                                      int rowsA,
                                      int colsA,
                                      int rowsB,
                                      int colsB,
                                      bool transposeA,
                                      bool transposeB,
                                      DataType outputType,
                                      const Fp8MatmulScales &scales,
                                      Stream &stream) {
    const int gpuNum = 0;
    const int rowsD = transposeA ? colsA : rowsA;
    const int colsD = transposeB ? rowsB : colsB;
    const MatmulDataTypes dataTypes = MatmulDataTypes::fp8BlockScaled(DataType::FP8_E4M3, DataType::FP8_E4M3, outputType);
    CublasMatrixMultiply::instance().chooseOptimalGemmKernel(
        gpuNum, rowsA, colsA, rowsB, colsB, colsA, colsB, colsD, colsD, transposeA, transposeB, false, dataTypes, false);
    bool kernelWillRunOnGpu = false;
    const uint64_t workspaceBytes = CublasMatrixMultiply::instance().getGemmWorkspaceSizeInBytes(
        gpuNum, rowsA, colsA, rowsB, colsB, colsA, colsB, colsD, colsD, transposeA, transposeB, false, dataTypes, kernelWillRunOnGpu);
    EXPECT_TRUE(kernelWillRunOnGpu);
    std::optional<Tensor> workspace;
    if (workspaceBytes > 0)
        workspace = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {workspaceBytes}));
    CublasKernel kernel = CublasMatrixMultiply::instance().materializeSelectedGemmKernel(
        gpuNum, rowsA, colsA, rowsB, colsB, colsA, colsB, colsD, colsD, transposeA, transposeB, false, dataTypes, workspace.has_value());
    Tensor D(gpuPlacement, TensorDescriptor(outputType, {static_cast<uint64_t>(rowsD), static_cast<uint64_t>(colsD)}));
    D.memsetAsync(stream, 0x7F);  // NaN in BF16 and FP32: whatever the kernel leaves unwritten shows
    const float alpha = 1.0f, beta = 0.0f;
    kernel.executeKernel(A, B, D, D, colsA, colsB, colsD, colsD, workspace, &alpha, &beta, stream, CublasScalarPointerMode::Host, scales);
    stream.synchronize();
    return floatsFromGpu(D, stream);
}

}  // namespace

// A layer Y [rows, out] = X [rows, in] W [in, out]: its forward (cuBLASLt's NN), input gradient dY W^T (TN) and weight
// gradient X^T dY (NT), each reading the tensors the block store wrote in the layout the tensor is stored in: an operand
// whose K runs along its columns reads the tensor stored along rows, one whose K runs down its rows the tensor stored
// along columns. Each result is the product of what the tensors hold (the FP8 elements times their scales, decoded
// here) to D's precision, and within quantization's reach of the product of the BF16 values.
TEST(CublasFp8BlockScaledGemm, ALayersThreeGemmsReadTheBlockStoresTensors) {
    if (!gpuRunsFp8BlockScales(0)) {
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    }
    Stream stream(0);
    struct Layer {
        uint64_t rows, in, out;
        DataType output;
    };
    for (const Layer &layer : {Layer{256, 128, 80, DataType::BF16}, Layer{200, 64, 48, DataType::FP32}, Layer{77, 96, 160, DataType::BF16},
                               Layer{1000, 256, 384, DataType::FP32}}) {
        const std::string name = std::to_string(layer.rows) + " rows, " + std::to_string(layer.in) + " in, " + std::to_string(layer.out) +
                                 " out into " + (layer.output == DataType::BF16 ? "BF16" : "FP32");
        SCOPED_TRACE(name);
        const Bf16Matrix x = randomBf16(layer.rows, layer.in, 11, stream);
        const Bf16Matrix w = randomBf16(layer.in, layer.out, 12, stream);
        const Bf16Matrix dy = randomBf16(layer.rows, layer.out, 13, stream);
        const Quantized qx = quantize(x, layer.rows, layer.in, stream);
        const Quantized qw = quantize(w, layer.in, layer.out, stream);
        const Quantized qdy = quantize(dy, layer.rows, layer.out, stream);
        const double precision = layer.output == DataType::BF16 ? 8e-3 : 1e-4;
        const int R = static_cast<int>(layer.rows), I = static_cast<int>(layer.in), O = static_cast<int>(layer.out);

        struct Gemm {
            const char *name;
            const Quantized *a;
            bool a_along_rows;
            const Quantized *b;
            bool b_along_rows;
            const Bf16Matrix *a_values;
            const Bf16Matrix *b_values;
            int rowsA, colsA, rowsB, colsB;
            bool transposeA, transposeB;
        };
        for (const Gemm &g : {Gemm{"forward X W", &qx, true, &qw, false, &x, &w, R, I, I, O, false, false},
                              Gemm{"input gradient dY W^T", &qdy, true, &qw, true, &dy, &w, R, O, I, O, false, true},
                              Gemm{"weight gradient X^T dY", &qx, false, &qdy, false, &x, &dy, R, I, R, O, true, false}}) {
            SCOPED_TRACE(g.name);
            const Tensor &A = g.a_along_rows ? g.a->along_rows : g.a->along_columns;
            const Tensor &B = g.b_along_rows ? g.b->along_rows : g.b->along_columns;
            const Tensor &scalesA = g.a_along_rows ? g.a->along_rows_scales : g.a->along_columns_scales;
            const Tensor &scalesB = g.b_along_rows ? g.b->along_rows_scales : g.b->along_columns_scales;
            const std::vector<float> got = runBlockScaledGemm(A,
                                                              B,
                                                              g.rowsA,
                                                              g.colsA,
                                                              g.rowsB,
                                                              g.colsB,
                                                              g.transposeA,
                                                              g.transposeB,
                                                              layer.output,
                                                              Fp8MatmulScales::blocks(scalesA.getMemPtr<uint8_t>(), scalesB.getMemPtr<uint8_t>()),
                                                              stream);
            const std::vector<float> &a = g.a_along_rows ? g.a->rows_values : g.a->columns_values;
            const std::vector<float> &b = g.b_along_rows ? g.b->rows_values : g.b->columns_values;
            const double stored = normalizedError(got, product(a, b, g.rowsA, g.colsA, g.rowsB, g.colsB, g.transposeA, g.transposeB));
            const double unquantized = normalizedError(
                got, product(g.a_values->values, g.b_values->values, g.rowsA, g.colsA, g.rowsB, g.colsB, g.transposeA, g.transposeB));
            std::printf("  fp8 block-scaled gemm, %s, %s: against what is stored %.3g, against the BF16 values %.3g\n", name.c_str(), g.name, stored,
                        unquantized);
            EXPECT_LE(stored, precision);
            EXPECT_LE(unquantized, 0.12);
        }
    }
}

// A 3x3 convolution [images, H, W, in] -> [images, H, W, out] (stride 1, "same" padding, its filter [out, 3, 3, in]) as
// three FP8 GEMMs on the tensors Fp8UnfoldStore wrote:
//   y  = planes(x) [images * H * W, 9 in] times the filter as it is stored, transposed
//   dX = planes(dY) [images * H * W, 9 out] times the filter mirrored and its sides exchanged, [9 out, in]
//   dW = dY^T [out, rows] times planes(x) [rows, 9 in], both with rows by position and then image
// each against the convolution's own sums over the BF16 values.
TEST(CublasFp8BlockScaledGemm, AConvolutionIsThreeGemmsOnTheUnfoldsTensors) {
    if (!gpuRunsFp8BlockScales(0)) {
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    }
    Stream stream(0);
    const uint64_t images = 40, H = 5, W = 6, in = 32, out = 64, positions = H * W, rows = images * positions;
    const Bf16Matrix x = randomBf16(rows, in, 21, stream);
    const Bf16Matrix w = randomBf16(out, 9 * in, 22, stream);
    const Bf16Matrix dy = randomBf16(rows, out, 23, stream);

    // The sums. Position s of an image is moved by tap t's offset, or is outside.
    const auto neighbour = [&](uint64_t s, uint64_t t) -> std::optional<uint64_t> {
        const int64_t h = static_cast<int64_t>(s / W + t / 3) - 1, v = static_cast<int64_t>(s % W + t % 3) - 1;
        if (h < 0 || h >= static_cast<int64_t>(H) || v < 0 || v >= static_cast<int64_t>(W)) return std::nullopt;
        return static_cast<uint64_t>(h) * W + static_cast<uint64_t>(v);
    };
    std::vector<double> y_want(rows * out, 0.0), dx_want(rows * in, 0.0), dw_want(out * 9 * in, 0.0);
    for (uint64_t n = 0; n < images; ++n) {
        for (uint64_t s = 0; s < positions; ++s) {
            for (uint64_t t = 0; t < 9; ++t) {
                const std::optional<uint64_t> from = neighbour(s, t);
                if (!from.has_value()) continue;
                const uint64_t to_row = n * positions + s, from_row = n * positions + from.value();
                for (uint64_t o = 0; o < out; ++o) {
                    for (uint64_t i = 0; i < in; ++i) {
                        const double xv = x.values[from_row * in + i], wv = w.values[o * 9 * in + t * in + i], dv = dy.values[to_row * out + o];
                        y_want[to_row * out + o] += xv * wv;
                        dx_want[from_row * in + i] += dv * wv;
                        dw_want[o * 9 * in + t * in + i] += dv * xv;
                    }
                }
            }
        }
    }

    // The filter mirrored: [(tap, o), i] is the filter's [o, 8 - tap, i].
    Tensor mirrored_cpu(cpuPlacement, TensorDescriptor(DataType::BF16, {9 * out, in}));
    for (uint64_t t = 0; t < 9; ++t)
        for (uint64_t o = 0; o < out; ++o)
            for (uint64_t i = 0; i < in; ++i)
                mirrored_cpu.getMemPtr<__nv_bfloat16>()[(t * out + o) * in + i] = __float2bfloat16(w.values[o * 9 * in + (8 - t) * in + i]);
    Bf16Matrix mirrored;
    mirrored.gpu = Tensor(gpuPlacement, TensorDescriptor(DataType::BF16, {9 * out, in}));
    mirrored.gpu.copyFromAsync(mirrored_cpu, stream);
    const Quantized qw = quantize(w, out, 9 * in, stream);
    const Quantized qm = quantize(mirrored, 9 * out, in, stream);

    struct Unfolded {
        Tensor along_rows, along_rows_scales, along_columns, along_columns_scales;
    };
    const auto unfold = [&](const Tensor &values, uint64_t channels, bool columns_unfolded) {
        Fp8UnfoldStore::Spec spec;
        spec.height = static_cast<uint32_t>(H);
        spec.width = static_cast<uint32_t>(W);
        spec.channels = static_cast<uint32_t>(channels);
        spec.along_rows = DataType::FP8_E4M3;
        spec.along_columns = DataType::FP8_E4M3;
        spec.columns_unfolded = columns_unfolded;
        Unfolded u;
        u.along_rows = Tensor(gpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {rows, spec.rowsColumns()}));
        u.along_rows_scales = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {Fp8UnfoldStore::alongRowsScaleBytes(spec, images)}));
        u.along_columns = Tensor(gpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {Fp8UnfoldStore::alongColumnsRows(spec, images), spec.columnsColumns()}));
        u.along_columns_scales = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {Fp8UnfoldStore::alongColumnsScaleBytes(spec, images)}));
        Tensor scratch(gpuPlacement, TensorDescriptor(DataType::UINT8, {Fp8UnfoldStore::scratchBytes(spec, images)}));
        Fp8UnfoldStoreKernel(spec, 0).run(
            values, {&u.along_rows, &u.along_rows_scales, &u.along_columns, &u.along_columns_scales}, scratch, images, stream);
        stream.synchronize();
        return u;
    };
    const Unfolded ux = unfold(x.gpu, in, /*columns_unfolded=*/true);
    const Unfolded udy = unfold(dy.gpu, out, /*columns_unfolded=*/false);

    const int R = static_cast<int>(rows), I = static_cast<int>(in), O = static_cast<int>(out), K = static_cast<int>((images + 31) / 32 * 32 * positions);
    const auto gemm = [&](const Tensor &A, const Tensor &scalesA, const Tensor &B, const Tensor &scalesB, int rowsA, int colsA, int rowsB, int colsB,
                          bool transposeA, bool transposeB) {
        return runBlockScaledGemm(A, B, rowsA, colsA, rowsB, colsB, transposeA, transposeB, DataType::BF16,
                                  Fp8MatmulScales::blocks(scalesA.getMemPtr<uint8_t>(), scalesB.getMemPtr<uint8_t>()), stream);
    };
    const double y_error = normalizedError(
        gemm(ux.along_rows, ux.along_rows_scales, qw.along_rows, qw.along_rows_scales, R, 9 * I, O, 9 * I, false, true), y_want);
    const double dx_error = normalizedError(
        gemm(udy.along_rows, udy.along_rows_scales, qm.along_columns, qm.along_columns_scales, R, 9 * O, 9 * O, I, false, false), dx_want);
    const double dw_error = normalizedError(
        gemm(udy.along_columns, udy.along_columns_scales, ux.along_columns, ux.along_columns_scales, K, O, K, 9 * I, true, false), dw_want);
    std::printf("  fp8 convolution on the unfold's tensors: y %.3g, dX %.3g, dW %.3g of the largest value\n", y_error, dx_error, dw_error);
    EXPECT_LE(y_error, 0.12);
    EXPECT_LE(dx_error, 0.12);
    EXPECT_LE(dw_error, 0.12);
}

// What a block-scaled GEMM refuses: an FP8 D, a shape cuBLASLt has no algorithm for, a launch without both block
// scales, and a cuBLASLt epilogue.
TEST(CublasFp8BlockScaledGemm, WhatABlockScaledGemmRefuses) {
    if (!gpuRunsFp8BlockScales(0)) {
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    }
    const int gpuNum = 0;
    Stream stream(gpuNum);
    MatmulDataTypes fp8Out = MatmulDataTypes::fp8BlockScaled(DataType::FP8_E4M3, DataType::FP8_E4M3, DataType::BF16);
    fp8Out.C = DataType::BF16;
    fp8Out.D = DataType::FP8_E4M3;
    EXPECT_THROW(CublasMatrixMultiply::instance().chooseOptimalGemmKernel(gpuNum, 64, 64, 64, 64, 64, 64, 64, 64, false, false, false, fp8Out, false),
                 std::invalid_argument);

    const MatmulDataTypes dataTypes = MatmulDataTypes::fp8BlockScaled(DataType::FP8_E4M3, DataType::FP8_E4M3, DataType::BF16);
    EXPECT_THROW(CublasMatrixMultiply::instance().chooseOptimalGemmKernel(gpuNum, 64, 40, 40, 64, 40, 64, 64, 64, false, false, false, dataTypes, false),
                 std::runtime_error);

    CublasMatrixMultiply::instance().chooseOptimalGemmKernel(gpuNum, 64, 64, 64, 64, 64, 64, 64, 64, false, false, false, dataTypes, false);
    CublasKernel kernel = CublasMatrixMultiply::instance().materializeSelectedGemmKernel(
        gpuNum, 64, 64, 64, 64, 64, 64, 64, 64, false, false, false, dataTypes, false);
    Tensor A(gpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {64, 64}));
    Tensor B(gpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {64, 64}));
    Tensor D(gpuPlacement, TensorDescriptor(DataType::BF16, {64, 64}));
    Tensor scales(gpuPlacement, TensorDescriptor(DataType::UINT8, {thor::rounding::ue8m0ScaleBytes(64, 64)}));
    const uint8_t *const s = scales.getMemPtr<uint8_t>();
    const float alpha = 1.0f, beta = 0.0f;
    const auto launch = [&](const Fp8MatmulScales &fp8Scales) {
        kernel.executeKernel(A, B, D, D, 64, 64, 64, 64, std::nullopt, &alpha, &beta, stream, CublasScalarPointerMode::Host, fp8Scales);
    };
    EXPECT_THROW(launch(Fp8MatmulScales::none()), std::invalid_argument);
    EXPECT_THROW(launch(Fp8MatmulScales::blocks(s, nullptr)), std::invalid_argument);
    stream.synchronize();
}

// FP8 GEMMs run on Blackwell only (compute capability 10 or later): below it the GEMM picker refuses one, naming who asked
// and the GPU, before it asks cuBLASLt for an algorithm. On Blackwell nothing is refused.
TEST(CublasFp8BlockScaledGemm, AnFp8GemmIsRefusedBelowBlackwellNamingTheGpu) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        GTEST_SKIP() << "no GPU";
    }
    const int gpuNum = 0;
    const std::optional<std::string> problem = CublasMatrixMultiply::fp8GemmDeviceProblem(gpuNum, "a test's GEMM");
    if (CublasMatrixMultiply::deviceRunsFp8Gemms(gpuNum)) {
        EXPECT_FALSE(problem.has_value());
        EXPECT_NO_THROW(CublasMatrixMultiply::requireDeviceRunsFp8Gemms(gpuNum, "a test's GEMM"));
        return;
    }
    ASSERT_TRUE(problem.has_value());
    EXPECT_NE(problem->find("a test's GEMM"), std::string::npos) << *problem;
    EXPECT_NE(problem->find("Blackwell"), std::string::npos) << *problem;
    EXPECT_NE(problem->find("compute capability"), std::string::npos) << *problem;
    const MatmulDataTypes dataTypes = MatmulDataTypes::fp8BlockScaled(DataType::FP8_E4M3, DataType::FP8_E4M3, DataType::BF16);
    EXPECT_THROW(CublasMatrixMultiply::instance().chooseOptimalGemmKernel(gpuNum, 64, 64, 64, 64, 64, 64, 64, 64, false, false, false, dataTypes, false),
                 std::invalid_argument);
}
