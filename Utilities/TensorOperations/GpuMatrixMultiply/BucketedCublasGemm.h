#pragma once

#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/RaggedMatmulCapacityBuckets.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace ThorImplementation {

inline constexpr RaggedPartitionRequirement kBucketedCublasGemmPartitionRequirement =
    RaggedPartitionRequirement::HOST_EXTENT;

/**
 * Identifies which raw row dimensions of a row-major GEMM are controlled by the
 * packed-row capacity bucket.
 *
 * RowsA is the common forward/input-gradient shape where only A/output rows vary.
 * RowsAAndRowsB is the common weight-gradient shape X^T*dY where the packed token
 * count appears as rowsA and rowsB before transposeA is applied.
 */
enum class BucketedCublasGemmRowBinding : uint8_t {
    RowsA = 1,
    RowsB = 2,
    RowsAAndRowsB = 3,
};

struct BucketedCublasGemmShape {
    int rowsA;
    int colsA;
    int rowsB;
    int colsB;
    int ldA;
    int ldB;
    int ldC;
    int ldD;
    bool transposeA;
    bool transposeB;
    bool transposeC;
};

/**
 * A prebuilt family of ordinary cuBLASLt GEMMs keyed by packed-row capacity.
 *
 * Build time chooses/caches one ordinary CublasKernel for every capacity returned
 * by makeRaggedMatmulCapacityBuckets(fullCapacityRows). Runtime selection only
 * performs a lower_bound over those already-built capacities; it never performs a
 * global kernel-cache lookup or heuristic search.
 *
 * The runtime tensors may be physically allocated for fullCapacityRows. Selected
 * kernels carry smaller cuBLASLt matrix descriptors and therefore operate only on
 * the prefix represented by the selected capacity bucket. An active row count of
 * zero selects the smallest cached bucket so empty ragged batches do not fall back
 * to full-capacity work.
 */
class BucketedCublasGemm {
   public:
    BucketedCublasGemm() = default;

    // With a strided batch every bucket is that batch of GEMMs (the shape is one matrix of it; the strides and leading
    // dimensions do not depend on the bucket). columnGroupBatch gives the batch of a GEMM by column group.
    static BucketedCublasGemm build(int gpuNum,
                                    uint64_t fullCapacityRows,
                                    BucketedCublasGemmShape fullCapacityShape,
                                    BucketedCublasGemmRowBinding rowBinding,
                                    CublasMatrixMultiply::MatmulDataTypes dataTypes,
                                    bool printResults = false,
                                    CublasOperandAlignment alignment = {},
                                    CublasStridedBatchConfig batchConfig = CublasStridedBatchConfig::single());

    /**
     * The shape and the batch of a GEMM by column group over packed rows: `groups` GEMMs in one cuBLASLt call, each
     * on its own column block of the packed-row operands, which stay ordinary [rows, groups * columns] tensors.
     *
     *   RowsA          D[:, j * n ...] = A[:, j * k ...] x op(B_j)     A [rows, groups * k], D [rows, groups * n]
     *                  B is the groups' matrices one after another: [groups * k, n], or [groups * n, k] transposed
     *   RowsAAndRowsB  D_j = A[:, j * k ...]^T x B[:, j * n ...]       A [rows, groups * k], B [rows, groups * n]
     *                  D is the groups' matrices one after another: [groups * k, n]
     *
     * (a grouped convolution's tap planes from its input, its input gradient from the planes' gradient, and its
     * filter gradient). groupColsA is A's columns a group; groupColsOther is D's columns a group for RowsA and B's for
     * RowsAAndRowsB. With transposeB (RowsA only) B_j is stored [groupColsOther, groupColsA].
     */
    struct ColumnGroupGemm {
        BucketedCublasGemmShape shape;
        CublasStridedBatchConfig batchConfig;
    };
    [[nodiscard]] static ColumnGroupGemm columnGroupGemm(uint64_t fullCapacityRows,
                                                         BucketedCublasGemmRowBinding rowBinding,
                                                         uint32_t groups,
                                                         uint32_t groupColsA,
                                                         uint32_t groupColsOther,
                                                         bool transposeB = false);

    [[nodiscard]] uint64_t getFullCapacityRows() const { return fullCapacityRows; }
    [[nodiscard]] const std::vector<uint64_t> &getCapacityBuckets() const { return capacityBuckets; }
    [[nodiscard]] uint64_t getSelectedCapacityRows(uint64_t activeRows) const;
    [[nodiscard]] BucketedCublasGemmShape getSelectedShape(uint64_t activeRows) const;
    [[nodiscard]] CublasKernelRequirement getSelectedKernelRequirement(uint64_t activeRows) const;
    [[nodiscard]] CublasKernelSelection getSelectedKernelSelectionForTests(uint64_t activeRows) const;
    [[nodiscard]] uintptr_t getSelectedExecutionStateIdForTests(uint64_t activeRows) const;
    [[nodiscard]] uint64_t getWorkspaceSizeInBytes() const { return workspaceSizeInBytes; }

    // Throws unless the operands are as aligned as every bucket's algorithm needs.
    void requireOperandAlignment(const Tensor &A, const Tensor &B, const Tensor &C, const Tensor &D) const;

    // A stamp's scales on every bucket's kernel, once (CublasKernel::bindFp8Scales): a block-scaled FP8 GEMM's A and B
    // block scales, none for any other.
    void bindFp8Scales(CublasFp8MatmulScales fp8Scales);

    cublasStatus_t launchUncheckedPrevalidated(uint64_t activeRows,
                                               Tensor A,
                                               Tensor B,
                                               Tensor C,
                                               Tensor D,
                                               std::optional<Tensor> workspace,
                                               const float *alpha,
                                               const float *beta,
                                               Stream stream,
                                               CublasScalarPointerMode pointerMode = CublasScalarPointerMode::Host,
                                               CublasFp8MatmulScales fp8Scales = CublasFp8MatmulScales::none());

   private:
    struct Bucket {
        uint64_t capacityRows;
        BucketedCublasGemmShape shape;
        CublasKernel kernel;
    };

    [[nodiscard]] Bucket &selectBucket(uint64_t activeRows);
    [[nodiscard]] const Bucket &selectBucket(uint64_t activeRows) const;

    uint64_t fullCapacityRows = 0;
    std::vector<uint64_t> capacityBuckets;
    std::vector<Bucket> buckets;
    uint64_t workspaceSizeInBytes = 0;
};

}  // namespace ThorImplementation
