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

    // The fewest rows cuBLASLt is given in a strided batch. With fewer, its BF16 kernels on sm120 (AlgoId 67 in every
    // case seen) read far past the end of an input addressed with a leading dimension wider than its matrix (column
    // blocks of the rows of one matrix): the fewer the rows the further (over 2 KB at 64 rows, over 16 KB at 32, over
    // 64 KB at 16), against the 128 bytes a Thor tensor has readable behind it, so they fault where nothing is mapped
    // there. Measured with operands that end at unmapped memory (BucketedCublasGemm.ColumnGroupFamiliesRead-
    // NothingPastTheirOperands, and the benchmark's ragged_group_guard; RTX 5090, eight shapes from 4 to 512 channels a
    // group): no fault at 128 rows or more; dense operands and FP32 at no row count (Convolution1d redo logs 59 to 67).
    // This is a measured bound, not one cuBLASLt documents; that test checks it on the GPU it runs on.
    //
    // So a strided batch's smallest bucket is this many rows (makeRaggedMatmulCapacityBuckets(capacity, this)): a
    // batch with fewer active rows runs it on the operands themselves, the rows after the active ones sanitized like
    // any bucket's. Only a capacity under it (a test, a toy model) has a smaller bucket, its whole capacity, and that
    // bucket multiplies this many rows of zero-padded copies of its operands (isPaddedToBatchMinimum).
    static constexpr uint64_t kMinStridedBatchRows = 128;

    // With a strided batch every bucket is that batch of GEMMs (the shape is one matrix of it; the strides and leading
    // dimensions do not depend on the bucket), from kMinStridedBatchRows rows (see there). For a capacity under that,
    // C must be D, and the rows are A's (RowsA, A not transposed) or A's and B's (RowsAAndRowsB, A transposed): the
    // forms columnGroupGemm gives.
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
    // Whether activeRows' bucket multiplies kMinStridedBatchRows rows of padded copies (a strided batch whose whole
    // capacity is under that many rows).
    [[nodiscard]] bool isPaddedToBatchMinimum(uint64_t activeRows) const { return selectBucket(activeRows).padded; }

    // Throws unless the operands are as aligned as every bucket's algorithm needs.
    void requireOperandAlignment(const Tensor &A, const Tensor &B, const Tensor &C, const Tensor &D) const;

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
        // A strided batch's bucket under kMinStridedBatchRows rows (its whole capacity): `kernel` multiplies that many. The
        // bucket's rows of each row-bound operand are copied into a tensor of the bucket's own whose later rows stay
        // zero (copyX elements; 0: the operand is used in place), and a packed-row output is copied back.
        bool padded = false;
        Tensor paddedA, paddedB, paddedD;
        uint64_t copyA = 0, copyB = 0, copyD = 0;
    };

    [[nodiscard]] Bucket &selectBucket(uint64_t activeRows);
    [[nodiscard]] const Bucket &selectBucket(uint64_t activeRows) const;

    uint64_t fullCapacityRows = 0;
    std::vector<uint64_t> capacityBuckets;
    std::vector<Bucket> buckets;
    uint64_t workspaceSizeInBytes = 0;
};

}  // namespace ThorImplementation
