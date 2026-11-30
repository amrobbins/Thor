// A plain matmul of a row by a column (M = N = 1) is stamped as Thor's batched dot product (BatchedDot.h): one FP32
// dot of length K per batch entry, rounded to nearest once into the output dtype. These tests run it through einsum
// and through Expression matmuls whose operands are strided, broadcast, transposed and misaligned, against a double
// reference over the values as stored.

#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/Einsum/Einsum.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                          \
    do {                                                                                                               \
        int cuda_device_count_for_test = 0;                                                                            \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test);                      \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {                                  \
            GTEST_SKIP() << "CUDA device is required for batched dot tests.";                                          \
        }                                                                                                              \
    } while (false)

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

uint64_t numel(const std::vector<uint64_t>& dims) {
    uint64_t count = 1;
    for (uint64_t d : dims) count *= d;
    return count;
}

const char* dtypeName(DataType dtype) {
    return dtype == DataType::FP32 ? "fp32" : dtype == DataType::BF16 ? "bf16" : "fp16";
}

// The values of a GPU tensor of any of the three dtypes, as FP32 on the host.
std::vector<float> readFloats(const Tensor& gpu, Stream& stream) {
    Tensor wide(gpuPlacement, TensorDescriptor(DataType::FP32, gpu.getDimensions()));
    wide.copyFromAsync(gpu, stream);
    Tensor host(cpuPlacement, wide.getDescriptor());
    host.copyFromAsync(wide, stream);
    stream.synchronize();
    const float* p = static_cast<const float*>(host.getMemPtr());
    return std::vector<float>(p, p + host.getTotalNumElements());
}

struct Operand {
    Tensor gpu;
    std::vector<float> values;  // as stored, in the tensor's dense order
};

// Values in [-1, 1) from a fixed sequence, stored in `dtype`; `values` are the stored (rounded) values.
Operand makeOperand(const std::vector<uint64_t>& dims, DataType dtype, uint32_t seed, Stream& stream) {
    Tensor host(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
    float* p = static_cast<float*>(host.getMemPtr());
    uint32_t state = seed * 2654435761u + 12345u;
    for (uint64_t i = 0; i < numel(dims); ++i) {
        state = state * 1664525u + 1013904223u;
        p[i] = static_cast<float>(static_cast<int32_t>((state >> 8) % 8192) - 4096) / 4096.0f;
    }
    Tensor wide(gpuPlacement, host.getDescriptor());
    wide.copyFromAsync(host, stream);
    Operand out{Tensor(gpuPlacement, TensorDescriptor(dtype, dims)), {}};
    out.gpu.copyFromAsync(wide, stream);
    out.values = readFloats(out.gpu, stream);
    return out;
}

double outputUlp(DataType dtype) {
    return dtype == DataType::FP32 ? 0.0 : dtype == DataType::BF16 ? std::ldexp(1.0, -7) : std::ldexp(1.0, -10);
}

// expected[r] = sum over k of lhs(r, k) * rhs(r, k); lhsAt / rhsAt give the storage index of element (r, k).
void expectDots(const std::vector<float>& actual,
                const std::vector<float>& lhs,
                const std::vector<float>& rhs,
                uint64_t rows,
                uint64_t k,
                const std::function<uint64_t(uint64_t, uint64_t)>& lhsAt,
                const std::function<uint64_t(uint64_t, uint64_t)>& rhsAt,
                DataType output_dtype,
                const std::string& what) {
    ASSERT_EQ(actual.size(), rows) << what;
    for (uint64_t r = 0; r < rows; ++r) {
        double sum = 0.0;
        double magnitude = 0.0;
        for (uint64_t i = 0; i < k; ++i) {
            const double term = static_cast<double>(lhs[lhsAt(r, i)]) * rhs[rhsAt(r, i)];
            sum += term;
            magnitude += std::abs(term);
        }
        const double tolerance = outputUlp(output_dtype) * std::abs(sum) + 2.0e-5 * magnitude + 1.0e-30;
        ASSERT_LE(std::abs(static_cast<double>(actual[r]) - sum), tolerance) << what << " row " << r;
    }
}

TEST(BatchedDot, EinsumRowDotsTakeBatchedDot) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const uint64_t rows = 1024;
    for (DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP16}) {
        for (uint64_t k : {1, 3, 8, 64, 100, 256, 1000, 5000}) {
            const std::string what = std::string(dtypeName(dtype)) + " K=" + std::to_string(k);
            Operand a = makeOperand({rows, k}, dtype, 1 + static_cast<uint32_t>(k), stream);
            Operand b = makeOperand({rows, k}, dtype, 7 + static_cast<uint32_t>(k), stream);
            auto einsum = Einsum("bd,bd->b").stamp({a.gpu, b.gpu}, stream);
            EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"BatchedDot"})) << what;
            einsum->run();
            expectDots(readFloats(einsum->getOutputTensor(), stream),
                       a.values,
                       b.values,
                       rows,
                       k,
                       [k](uint64_t r, uint64_t i) { return r * k + i; },
                       [k](uint64_t r, uint64_t i) { return r * k + i; },
                       dtype,
                       what);
        }
    }
}

TEST(BatchedDot, HeadRowDotsMergeTheirBatchAxes) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const uint64_t b = 64, h = 16, d = 128;
    for (DataType dtype : {DataType::FP32, DataType::BF16}) {
        Operand x = makeOperand({b, h, d}, dtype, 3, stream);
        Operand y = makeOperand({b, h, d}, dtype, 4, stream);
        auto einsum = Einsum("bhd,bhd->bh").stamp({x.gpu, y.gpu}, stream);
        EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"BatchedDot"}));
        einsum->run();
        expectDots(readFloats(einsum->getOutputTensor(), stream),
                   x.values,
                   y.values,
                   b * h,
                   d,
                   [d](uint64_t r, uint64_t i) { return r * d + i; },
                   [d](uint64_t r, uint64_t i) { return r * d + i; },
                   dtype,
                   dtypeName(dtype));
    }
}

// A repeated-label diagonal: the lhs's K stride is n + 1, so the dot loads single elements.
TEST(BatchedDot, StridedDiagonalLoadsSingleElements) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const uint64_t rows = 600, n = 40;
    for (DataType dtype : {DataType::FP32, DataType::FP16}) {
        Operand x = makeOperand({rows, n, n}, dtype, 5, stream);
        Operand y = makeOperand({rows, n}, dtype, 6, stream);
        auto einsum = Einsum("bii,bi->b").stamp({x.gpu, y.gpu}, stream);
        const std::vector<std::string> kinds = einsum->getExpressionStageKindNames();
        EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "BatchedDot"), 1) << dtypeName(dtype);
        einsum->run();
        expectDots(readFloats(einsum->getOutputTensor(), stream),
                   x.values,
                   y.values,
                   rows,
                   n,
                   [n](uint64_t r, uint64_t i) { return r * n * n + i * (n + 1); },
                   [n](uint64_t r, uint64_t i) { return r * n + i; },
                   dtype,
                   dtypeName(dtype));
    }
}

// An Expression matmul [R1, R2, 1, K] x [1, R2, K, 1]: an interleaved lhs batch layout (two batch axes that do not
// merge), an rhs broadcast over R1, and an FP32 output from BF16 inputs.
TEST(BatchedDot, InterleavedBatchStridesAndBroadcastOperand) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const uint64_t r1 = 24, r2 = 40, k = 72;
    // lhs storage [r2, r1, k], viewed as [r1, r2, 1, k]; rhs [1, r2, k, 1] broadcast over r1.
    Operand a = makeOperand({r2, r1, k}, DataType::BF16, 8, stream);
    Operand b = makeOperand({1, r2, k, 1}, DataType::BF16, 9, stream);
    const Expression lhs = Expression::input("a").stridedView({r1, r2, 1, k}, {k, r1 * k, k, 1}, 0);
    const Expression rhs = Expression::input("b");
    const Expression y = Expression::matmul(lhs, rhs, false, false, DataType::FP32, DataType::FP32);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"a", a.gpu}, {"b", b.gpu}}, stream);
    EXPECT_EQ(plan.stageKindNames(), (std::vector<std::string>{"BatchedDot"}));
    plan.run();
    expectDots(readFloats(plan.output("y"), stream),
               a.values,
               b.values,
               r1 * r2,
               k,
               [=](uint64_t r, uint64_t i) { return (r % r2) * r1 * k + (r / r2) * k + i; },
               [=](uint64_t r, uint64_t i) { return (r % r2) * k + i; },
               DataType::FP32,
               "interleaved");
}

// Transposed operands: lhs stored [R, K, 1] read as [1, K], rhs stored [R, 1, K] read as [K, 1].
TEST(BatchedDot, TransposedOperands) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const uint64_t rows = 700, k = 48;
    for (DataType dtype : {DataType::FP32, DataType::FP16}) {
        Operand a = makeOperand({rows, k, 1}, dtype, 10, stream);
        Operand b = makeOperand({rows, 1, k}, dtype, 11, stream);
        const Expression y = Expression::matmul(Expression::input("a"), Expression::input("b"), true, true, DataType::FP32, dtype);
        FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
        StampedExecutionPlan plan = equation.stamp({{"a", a.gpu}, {"b", b.gpu}}, stream);
        EXPECT_EQ(plan.stageKindNames(), (std::vector<std::string>{"BatchedDot"})) << dtypeName(dtype);
        plan.run();
        expectDots(readFloats(plan.output("y"), stream),
                   a.values,
                   b.values,
                   rows,
                   k,
                   [k](uint64_t r, uint64_t i) { return r * k + i; },
                   [k](uint64_t r, uint64_t i) { return r * k + i; },
                   dtype,
                   dtypeName(dtype));
    }
}

// A view one element into its storage is 2-byte aligned: the dot loads single elements instead of vectors.
TEST(BatchedDot, MisalignedOperandLoadsSingleElements) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const uint64_t rows = 800, k = 64;
    Operand a = makeOperand({rows * k + 1}, DataType::FP16, 12, stream);
    Operand b = makeOperand({rows, k, 1}, DataType::FP16, 13, stream);
    const Expression lhs = Expression::input("a").stridedView({rows, 1, k}, {k, k, 1}, 1);
    const Expression y = Expression::matmul(lhs, Expression::input("b"), false, false, DataType::FP32, DataType::FP16);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"a", a.gpu}, {"b", b.gpu}}, stream);
    EXPECT_EQ(plan.stageKindNames(), (std::vector<std::string>{"BatchedDot"}));
    plan.run();
    expectDots(readFloats(plan.output("y"), stream),
               a.values,
               b.values,
               rows,
               k,
               [k](uint64_t r, uint64_t i) { return 1 + r * k + i; },
               [k](uint64_t r, uint64_t i) { return r * k + i; },
               DataType::FP16,
               "misaligned");
}

TEST(BatchedDot, FewDotsStayOnCublas) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Operand a = makeOperand({100, 256}, DataType::BF16, 14, stream);
    Operand b = makeOperand({100, 256}, DataType::BF16, 15, stream);
    auto einsum = Einsum("bd,bd->b").stamp({a.gpu, b.gpu}, stream);
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul"}));
}

TEST(BatchedDot, RepeatsBitForBit) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    for (uint64_t k : {256, 4096}) {
        Operand a = makeOperand({2048, k}, DataType::FP32, 16, stream);
        Operand b = makeOperand({2048, k}, DataType::FP32, 17, stream);
        auto einsum = Einsum("bd,bd->b").stamp({a.gpu, b.gpu}, stream);
        einsum->run();
        const std::vector<float> first = readFloats(einsum->getOutputTensor(), stream);
        for (int repeat = 0; repeat < 3; ++repeat) {
            einsum->run();
            const std::vector<float> again = readFloats(einsum->getOutputTensor(), stream);
            ASSERT_EQ(std::memcmp(first.data(), again.data(), first.size() * sizeof(float)), 0) << "K=" << k;
        }
    }
}

}  // namespace
