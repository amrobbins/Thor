// Einsum's copies around a GEMM: a same-dtype permutation copy is Thor's dense copy (a DenseCopy stage, not a fused
// kernel), an operand is written in the GEMM's untransposed [batch..., rows..., columns...] order, and an output
// permutation follows the GEMM orientation that ends in the requested innermost axis. An operand whose labels are only
// in another order is not copied: cuBLASLt reads it in place (1764). These tests check the results against the
// whole-equation generic reference, in FP32 and BF16, the stages, and that the output case runs the GEMM swapped.

#include "Utilities/TensorOperations/Einsum/Einsum.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                          \
    do {                                                                                                               \
        int cuda_device_count_for_test = 0;                                                                            \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test);                      \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {                                  \
            GTEST_SKIP() << "CUDA device is required for einsum layout copy tests.";                                   \
        }                                                                                                              \
    } while (false)

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

std::vector<float> readFloats(const Tensor& gpu, Stream& stream) {
    Tensor wide(gpuPlacement, TensorDescriptor(DataType::FP32, gpu.getDimensions()));
    wide.copyFromAsync(gpu, stream);
    Tensor host(cpuPlacement, wide.getDescriptor());
    host.copyFromAsync(wide, stream);
    stream.synchronize();
    const float* p = static_cast<const float*>(host.getMemPtr());
    return std::vector<float>(p, p + host.getTotalNumElements());
}

// The optimized einsum against the generic reference: the largest difference over the reference's RMS.
void expectMatchesGeneric(const std::string& equation,
                          const std::vector<std::vector<uint64_t>>& dims,
                          DataType dtype,
                          const std::vector<std::string>& expected_stages) {
    Stream stream(0);
    std::vector<Tensor> inputs;
    for (const auto& d : dims) {
        inputs.emplace_back(gpuPlacement, TensorDescriptor(dtype, d));
        inputs.back().fillRandom(-1.0, 1.0, stream);
    }
    const Einsum einsum(equation);
    auto optimized = einsum.stamp(inputs, stream);
    auto reference = einsum.stampGenericReference(inputs, stream);
    EXPECT_EQ(optimized->getExpressionStageKindNames(), expected_stages) << equation;
    optimized->run();
    reference->run();
    const std::vector<float> actual = readFloats(optimized->getOutputTensor(), stream);
    const std::vector<float> expected = readFloats(reference->getOutputTensor(), stream);
    ASSERT_EQ(actual.size(), expected.size()) << equation;
    double sum_sq = 0.0;
    for (float value : expected) sum_sq += static_cast<double>(value) * value;
    const double rms = std::sqrt(sum_sq / static_cast<double>(expected.size()));
    // An error over the RMS, plus one unit in the last place of the element itself: a pre-reduced operand is rounded to
    // the dtype before the GEMM, where the reference rounds once, so a BF16 element in [8, 16) can be off by 0.0625.
    const double scale = dtype == DataType::FP32 ? 1e-4 : 2e-2;
    const double ulp = dtype == DataType::FP32 ? 0x1p-23 : 0x1p-7;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double limit = scale * rms + ulp * std::abs(static_cast<double>(expected[i]));
        ASSERT_LE(std::abs(static_cast<double>(actual[i]) - expected[i]), limit) << equation << " element " << i;
    }
}

TEST(EinsumLayoutCopy, OutputRotationResultsMatchGeneric) {
    REQUIRE_CUDA_DEVICE();
    for (DataType dtype : {DataType::FP32, DataType::BF16}) {
        expectMatchesGeneric("bmk,bkn->nbm", {{3, 24, 16}, {3, 16, 40}}, dtype, {"Matmul", "DenseCopy"});
        expectMatchesGeneric("acb,cd->bda", {{5, 7, 6}, {7, 9}}, dtype, {"DenseCopy", "Matmul", "DenseCopy"});
    }
}

// bmk,bkn->nbm: the natural GEMM writes [b, m, n] (ends in n), the swapped one [b, n, m] (ends in m, the requested
// innermost axis), so the GEMM runs swapped: M = 40, N = 24.
TEST(EinsumLayoutCopy, OutputRotationRunsTheGemmSwapped) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs(gpuPlacement, TensorDescriptor(DataType::FP32, {3, 24, 16}));
    Tensor rhs(gpuPlacement, TensorDescriptor(DataType::FP32, {3, 16, 40}));
    lhs.fillRandom(-1.0, 1.0, stream);
    rhs.fillRandom(-1.0, 1.0, stream);
    auto einsum = Einsum("bmk,bkn->nbm").stamp({lhs, rhs}, stream);
    const std::vector<StampedMatmulStageDiagnostic> matmuls = einsum->getExpressionMatmulStageDiagnostics();
    ASSERT_EQ(matmuls.size(), 1u);
    EXPECT_EQ(matmuls[0].kernel.m, 40);
    EXPECT_EQ(matmuls[0].kernel.n, 24);
    EXPECT_EQ(matmuls[0].kernel.k, 16);
}

TEST(EinsumLayoutCopy, CopiedOperandsMatchGeneric) {
    REQUIRE_CUDA_DEVICE();
    for (DataType dtype : {DataType::FP32, DataType::BF16}) {
        // lhs [a, k, b, m] written [b, a, m, k]: the free group (a, m) does not flatten, and the copy moves the
        // innermost axis (a transpose).
        expectMatchesGeneric("akbm,bkn->bamn", {{2, 16, 3, 24}, {3, 16, 40}}, dtype, {"DenseCopy", "Matmul"});
        // Several labels in a group.
        expectMatchesGeneric("ckbam,bkn->bacmn", {{4, 8, 3, 2, 6}, {3, 8, 5}}, dtype, {"DenseCopy", "Matmul"});
        // A diagonal operand that cuBLASLt cannot address, copied dense before the GEMM.
        expectMatchesGeneric("ikk,kj->ij", {{24, 16, 16}, {16, 40}}, dtype, {"DenseCopy", "Matmul"});
        // Interleaved heads in 16 small groups: both operands copied (einsumReorderedViewGroupingPays).
        expectMatchesGeneric("bqhd,bkhd->bhqk", {{16, 8, 16, 8}, {16, 8, 16, 8}}, dtype,
                             {"DenseCopy", "DenseCopy", "Matmul"});
        // V alone would be read in place in 2 small groups: one copy saved for one more launch, so V is copied.
        expectMatchesGeneric("bhqk,bkhd->bqhd", {{2, 4, 32, 32}, {2, 32, 4, 16}}, dtype,
                             {"DenseCopy", "Matmul", "DenseCopy"});
        // rhs [n, b, k] with K = 128: FP32 reads it transposed only after a copy (EINSUM_FP32_TRANSPOSED_B_VIEW_MIN_K).
        expectMatchesGeneric("bmk,nbk->bmn", {{3, 24, 128}, {40, 3, 128}}, dtype,
                             dtype == DataType::FP32 ? std::vector<std::string>{"DenseCopy", "Matmul"}
                                                     : std::vector<std::string>{"Matmul"});
    }
}

// An operand whose labels are in another physical order is read in place when its matrix groups flatten (1764):
// cuBLASLt reads it row-major or transposed at its own strides, with a batch stride that may be under a matrix's span.
TEST(EinsumLayoutCopy, ReorderedOperandsAreReadInPlace) {
    REQUIRE_CUDA_DEVICE();
    for (DataType dtype : {DataType::FP32, DataType::BF16}) {
        // lhs [k, b, m]: [b, m, k] transposed, batch stride m.
        expectMatchesGeneric("kbm,bkn->bmn", {{16, 3, 24}, {3, 16, 40}}, dtype, {"Matmul"});
        // rhs [n, b, k]: [b, k, n] transposed.
        expectMatchesGeneric("bmk,nbk->bmn", {{3, 24, 16}, {40, 3, 16}}, dtype, {"Matmul"});
        // lhs [m, b, k]: [b, m, k] row-major, leading dimension b k.
        expectMatchesGeneric("mbk,bkn->bmn", {{24, 3, 16}, {3, 16, 40}}, dtype, {"Matmul"});
        // A pre-reduced operand, read in place after its reduction.
        expectMatchesGeneric("kbmr,bkn->bmn", {{16, 3, 24, 5}, {3, 16, 40}}, dtype, {"Reduction", "Matmul"});
        // Interleaved heads: the h batch varies at stride d within each of the 2 b groups, saving 2 copies.
        expectMatchesGeneric("bqhd,bkhd->bhqk", {{2, 32, 4, 16}, {2, 32, 4, 16}}, dtype,
                             {"Matmul", "Matmul", "DependencyBarrier"});
    }
}

}  // namespace
