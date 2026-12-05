#include "Utilities/TensorOperations/GpuMatrixMultiply/BucketedCublasGemm.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace ThorImplementation {
namespace {

bool bindsRowsA(BucketedCublasGemmRowBinding binding) {
    return binding == BucketedCublasGemmRowBinding::RowsA || binding == BucketedCublasGemmRowBinding::RowsAAndRowsB;
}

bool bindsRowsB(BucketedCublasGemmRowBinding binding) {
    return binding == BucketedCublasGemmRowBinding::RowsB || binding == BucketedCublasGemmRowBinding::RowsAAndRowsB;
}

const char* rowBindingName(BucketedCublasGemmRowBinding binding) {
    switch (binding) {
        case BucketedCublasGemmRowBinding::RowsA:
            return "rows_a";
        case BucketedCublasGemmRowBinding::RowsB:
            return "rows_b";
        case BucketedCublasGemmRowBinding::RowsAAndRowsB:
            return "rows_a_and_b";
    }
    return "unknown";
}

double elapsedMilliseconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

BucketedCublasGemmShape shapeForCapacity(BucketedCublasGemmShape fullShape,
                                         BucketedCublasGemmRowBinding binding,
                                         uint64_t capacityRows) {
    if (capacityRows > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("BucketedCublasGemm capacity exceeds cuBLASLt int dimension range.");
    }

    const int rows = static_cast<int>(capacityRows);
    if (bindsRowsA(binding)) {
        fullShape.rowsA = rows;
    }
    if (bindsRowsB(binding)) {
        fullShape.rowsB = rows;
    }
    return fullShape;
}

// A zeroed device tensor of `elements` elements.
Tensor zeroedTensor(int gpuNum, DataType dataType, uint64_t elements) {
    Tensor tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpuNum), TensorDescriptor(dataType, {elements}));
    ScopedGpu scopedGpu(gpuNum);
    if (cudaMemset(tensor.getMemPtr(), 0, tensor.getArraySizeInBytes()) != cudaSuccess) {
        throw std::runtime_error("BucketedCublasGemm could not zero a padded operand.");
    }
    return tensor;
}

// Copies the first `elements` elements of `source` to `destination` on `stream`.
void copyElements(const Tensor &destination, const Tensor &source, uint64_t elements, Stream &stream) {
    const uint64_t bytes = elements * (source.getArraySizeInBytes() / source.getTotalNumElements());
    if (cudaMemcpyAsync(const_cast<void *>(destination.getMemPtr<void>()), source.getMemPtr<void>(), bytes, cudaMemcpyDeviceToDevice,
                        stream.getStream()) != cudaSuccess) {
        throw std::runtime_error("BucketedCublasGemm could not copy a padded operand.");
    }
}

void validateBuildArguments(uint64_t fullCapacityRows,
                            const BucketedCublasGemmShape &fullShape,
                            BucketedCublasGemmRowBinding rowBinding) {
    if (rowBinding != BucketedCublasGemmRowBinding::RowsA && rowBinding != BucketedCublasGemmRowBinding::RowsB &&
        rowBinding != BucketedCublasGemmRowBinding::RowsAAndRowsB) {
        throw std::invalid_argument("BucketedCublasGemm requires a valid row binding.");
    }
    if (fullCapacityRows == 0 || fullCapacityRows > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("BucketedCublasGemm requires fullCapacityRows in the cuBLASLt int dimension range.");
    }

    const int fullRows = static_cast<int>(fullCapacityRows);
    if (bindsRowsA(rowBinding) && fullShape.rowsA != fullRows) {
        throw std::invalid_argument("BucketedCublasGemm full shape rowsA must equal fullCapacityRows when rowsA is bucketed.");
    }
    if (bindsRowsB(rowBinding) && fullShape.rowsB != fullRows) {
        throw std::invalid_argument("BucketedCublasGemm full shape rowsB must equal fullCapacityRows when rowsB is bucketed.");
    }
}

}  // namespace

BucketedCublasGemm BucketedCublasGemm::build(int gpuNum,
                                              uint64_t fullCapacityRows,
                                              BucketedCublasGemmShape fullCapacityShape,
                                              BucketedCublasGemmRowBinding rowBinding,
                                              CublasMatrixMultiply::MatmulDataTypes dataTypes,
                                              bool printResults,
                                              CublasOperandAlignment alignment,
                                              CublasStridedBatchConfig batchConfig) {
    validateBuildArguments(fullCapacityRows, fullCapacityShape, rowBinding);
    batchConfig.validate();

    BucketedCublasGemm built;
    built.fullCapacityRows = fullCapacityRows;
    // A strided batch is never given fewer than kMinStridedBatchRows rows (see there).
    built.capacityBuckets = batchConfig.isBatched() ? makeRaggedMatmulCapacityBuckets(fullCapacityRows, kMinStridedBatchRows)
                                                    : makeRaggedMatmulCapacityBuckets(fullCapacityRows);
    built.buckets.reserve(built.capacityBuckets.size());

    //const auto optimizationStart = std::chrono::steady_clock::now();
    //std::fprintf(stderr,
    //             "INFO Thor bucketed GEMM optimization starting: gpu=%d full_capacity_rows=%llu buckets=%zu "
    //             "row_binding=%s full_shape=[A:%dx%d B:%dx%d]\n",
    //             gpuNum,
    //             static_cast<unsigned long long>(fullCapacityRows),
    //             built.capacityBuckets.size(),
    //             rowBindingName(rowBinding),
    //             fullCapacityShape.rowsA,
    //             fullCapacityShape.colsA,
    //             fullCapacityShape.rowsB,
    //             fullCapacityShape.colsB);
    //std::fflush(stderr);

    CublasMatrixMultiply &cublas = CublasMatrixMultiply::instance();
    for (size_t bucketIndex = 0; bucketIndex < built.capacityBuckets.size(); ++bucketIndex) {
        const uint64_t capacityRows = built.capacityBuckets[bucketIndex];
        BucketedCublasGemmShape shape = shapeForCapacity(fullCapacityShape, rowBinding, capacityRows);
        //const auto bucketStart = std::chrono::steady_clock::now();

        //std::fprintf(stderr,
        //             "INFO Thor bucketed GEMM optimizing bucket: gpu=%d bucket=%zu/%zu capacity_rows=%llu "
        //             "shape=[A:%dx%d B:%dx%d]\n",
        //             gpuNum,
        //             bucketIndex + 1,
        //             built.capacityBuckets.size(),
        //             static_cast<unsigned long long>(capacityRows),
        //             shape.rowsA,
        //             shape.colsA,
        //             shape.rowsB,
        //             shape.colsB);
        //std::fflush(stderr);

        // A strided batch's capacity under kMinStridedBatchRows rows multiplies that many rows of padded copies.
        const bool padded = batchConfig.isBatched() && capacityRows < kMinStridedBatchRows;
        const bool outputHasTheRows = rowBinding == BucketedCublasGemmRowBinding::RowsA && !fullCapacityShape.transposeA;
        if (padded && !outputHasTheRows &&
            !(rowBinding == BucketedCublasGemmRowBinding::RowsAAndRowsB && fullCapacityShape.transposeA && !fullCapacityShape.transposeB)) {
            throw std::invalid_argument(
                "BucketedCublasGemm buckets a strided batch by A's rows (A not transposed) or by A's and B's (A transposed) only.");
        }
        const BucketedCublasGemmShape bucketShape = shape;
        if (padded) {
            shape = shapeForCapacity(fullCapacityShape, rowBinding, kMinStridedBatchRows);
        }
        const CublasStridedBatchConfig &bucketBatch = batchConfig;
        const CublasOperandAlignment &bucketAlignment = alignment;
        if (bucketBatch.isBatched()) {
            cublas.chooseOptimalStridedBatchedGemmKernel(gpuNum,
                                                         shape.rowsA,
                                                         shape.colsA,
                                                         shape.rowsB,
                                                         shape.colsB,
                                                         shape.ldA,
                                                         shape.ldB,
                                                         shape.ldC,
                                                         shape.ldD,
                                                         shape.transposeA,
                                                         shape.transposeB,
                                                         shape.transposeC,
                                                         dataTypes,
                                                         bucketBatch,
                                                         printResults,
                                                         bucketAlignment);
        } else {
            cublas.chooseOptimalGemmKernel(gpuNum,
                                           shape.rowsA,
                                           shape.colsA,
                                           shape.rowsB,
                                           shape.colsB,
                                           shape.ldA,
                                           shape.ldB,
                                           shape.ldC,
                                           shape.ldD,
                                           shape.transposeA,
                                           shape.transposeB,
                                           shape.transposeC,
                                           dataTypes,
                                           printResults,
                                           bucketAlignment);
        }

        CublasKernel kernel = cublas.materializeSelectedGemmKernel(gpuNum,
                                                         shape.rowsA,
                                                         shape.colsA,
                                                         shape.rowsB,
                                                         shape.colsB,
                                                         shape.ldA,
                                                         shape.ldB,
                                                         shape.ldC,
                                                         shape.ldD,
                                                         shape.transposeA,
                                                         shape.transposeB,
                                                         shape.transposeC,
                                                         dataTypes,
                                                         true,
                                                         bucketBatch,
                                                         bucketAlignment);

        const uint64_t bucketWorkspaceBytes = kernel.getWorkspaceSizeInBytes(gpuNum);
        built.workspaceSizeInBytes = std::max<uint64_t>(built.workspaceSizeInBytes, bucketWorkspaceBytes);
        Bucket bucket{capacityRows, bucketShape, std::move(kernel)};
        if (padded) {
            // Whole rows of the operands: the bucket's to copy, kMinStridedBatchRows of them in the padded tensors.
            const auto rowsOf = [](uint64_t rows, int ld) { return rows * static_cast<uint64_t>(ld); };
            bucket.padded = true;
            bucket.copyA = rowsOf(capacityRows, shape.ldA);
            bucket.paddedA = zeroedTensor(gpuNum, dataTypes.A, rowsOf(kMinStridedBatchRows, shape.ldA));
            if (outputHasTheRows) {
                bucket.copyD = rowsOf(capacityRows, shape.ldD);
                bucket.paddedD = zeroedTensor(gpuNum, dataTypes.D, rowsOf(kMinStridedBatchRows, shape.ldD));
            } else {
                bucket.copyB = rowsOf(capacityRows, shape.ldB);
                bucket.paddedB = zeroedTensor(gpuNum, dataTypes.B, rowsOf(kMinStridedBatchRows, shape.ldB));
            }
        }
        built.buckets.push_back(std::move(bucket));

        //std::fprintf(stderr,
        //             "INFO Thor bucketed GEMM optimized bucket: gpu=%d bucket=%zu/%zu capacity_rows=%llu "
        //             "workspace_bytes=%llu elapsed_ms=%.1f\n",
        //             gpuNum,
        //             bucketIndex + 1,
        //             built.capacityBuckets.size(),
        //             static_cast<unsigned long long>(capacityRows),
        //             static_cast<unsigned long long>(bucketWorkspaceBytes),
        //             elapsedMilliseconds(bucketStart));
        //std::fflush(stderr);
    }

    //std::fprintf(stderr,
    //             "INFO Thor bucketed GEMM optimization completed: gpu=%d full_capacity_rows=%llu buckets=%zu "
    //             "workspace_bytes=%llu elapsed_ms=%.1f\n",
    //             gpuNum,
    //             static_cast<unsigned long long>(fullCapacityRows),
    //             built.capacityBuckets.size(),
    //             static_cast<unsigned long long>(built.workspaceSizeInBytes),
    //             elapsedMilliseconds(optimizationStart));
    //std::fflush(stderr);

    return built;
}

BucketedCublasGemm::ColumnGroupGemm BucketedCublasGemm::columnGroupGemm(uint64_t fullCapacityRows,
                                                                        BucketedCublasGemmRowBinding rowBinding,
                                                                        uint32_t groups,
                                                                        uint32_t groupColsA,
                                                                        uint32_t groupColsOther,
                                                                        bool transposeB) {
    if (groups < 2 || groupColsA == 0 || groupColsOther == 0) {
        throw std::invalid_argument("BucketedCublasGemm::columnGroupGemm requires at least two groups and non-empty groups.");
    }
    const uint64_t limit = static_cast<uint64_t>(std::numeric_limits<int>::max());
    const uint64_t widthA = static_cast<uint64_t>(groups) * groupColsA, widthOther = static_cast<uint64_t>(groups) * groupColsOther;
    if (fullCapacityRows == 0 || fullCapacityRows > limit || widthA > limit || widthOther > limit) {
        throw std::invalid_argument("BucketedCublasGemm::columnGroupGemm dimensions exceed the cuBLASLt int range.");
    }
    const int rows = static_cast<int>(fullCapacityRows), g = static_cast<int>(groups);
    const int colsA = static_cast<int>(groupColsA), other = static_cast<int>(groupColsOther);
    ColumnGroupGemm gemm{};
    if (rowBinding == BucketedCublasGemmRowBinding::RowsA) {
        // B_j is [colsA, other], or [other, colsA] read transposed; D's block is `other` columns of g * other.
        const int rowsB = transposeB ? other : colsA, colsB = transposeB ? colsA : other;
        gemm.shape = BucketedCublasGemmShape{rows, colsA, rowsB, colsB, g * colsA, colsB, g * other, g * other, false, transposeB, false};
        gemm.batchConfig = CublasStridedBatchConfig::strided(g, colsA, static_cast<int64_t>(rowsB) * colsB, other, other);
    } else if (rowBinding == BucketedCublasGemmRowBinding::RowsAAndRowsB) {
        if (transposeB) {
            throw std::invalid_argument("BucketedCublasGemm::columnGroupGemm: the rows-of-both form takes no transposed B.");
        }
        // D_j [colsA, other] = A_j^T [colsA, rows] x B_j [rows, other].
        gemm.shape = BucketedCublasGemmShape{rows, colsA, rows, other, g * colsA, g * other, other, other, true, false, false};
        gemm.batchConfig =
            CublasStridedBatchConfig::strided(g, colsA, other, static_cast<int64_t>(colsA) * other, static_cast<int64_t>(colsA) * other);
    } else {
        throw std::invalid_argument("BucketedCublasGemm::columnGroupGemm takes the rows of A, or of A and B.");
    }
    return gemm;
}

BucketedCublasGemm::Bucket &BucketedCublasGemm::selectBucket(uint64_t activeRows) {
    return const_cast<Bucket &>(static_cast<const BucketedCublasGemm &>(*this).selectBucket(activeRows));
}

const BucketedCublasGemm::Bucket &BucketedCublasGemm::selectBucket(uint64_t activeRows) const {
    if (buckets.empty()) {
        throw std::logic_error("BucketedCublasGemm has not been built.");
    }

    // An all-empty ragged batch still needs a physical GEMM for dense outputs such
    // as parameter gradients, but it should use the smallest prebuilt capacity
    // rather than falling back to full packed capacity. The caller sanitizes that
    // smallest bucket to zero before launch, so the resulting dense reduction is
    // mathematically zero while inactive packed outputs remain undefined.
    const uint64_t selectedCapacity =
        activeRows == 0 ? capacityBuckets.front() : chooseRaggedMatmulCapacityBucket(activeRows, capacityBuckets);
    auto it = std::lower_bound(buckets.begin(), buckets.end(), selectedCapacity, [](const Bucket &bucket, uint64_t capacity) {
        return bucket.capacityRows < capacity;
    });
    if (it == buckets.end() || it->capacityRows != selectedCapacity) {
        throw std::logic_error("BucketedCublasGemm internal bucket/kernel mismatch.");
    }
    return *it;
}

uint64_t BucketedCublasGemm::getSelectedCapacityRows(uint64_t activeRows) const {
    return selectBucket(activeRows).capacityRows;
}

BucketedCublasGemmShape BucketedCublasGemm::getSelectedShape(uint64_t activeRows) const {
    return selectBucket(activeRows).shape;
}

CublasKernelRequirement BucketedCublasGemm::getSelectedKernelRequirement(uint64_t activeRows) const {
    return selectBucket(activeRows).kernel.getCublasKernelRequirement();
}

CublasKernelSelection BucketedCublasGemm::getSelectedKernelSelectionForTests(uint64_t activeRows) const {
    return selectBucket(activeRows).kernel.getSelectionRecipe();
}

uintptr_t BucketedCublasGemm::getSelectedExecutionStateIdForTests(uint64_t activeRows) const {
    return selectBucket(activeRows).kernel.executionStateId();
}

void BucketedCublasGemm::requireOperandAlignment(const Tensor &A, const Tensor &B, const Tensor &C, const Tensor &D) const {
    for (const Bucket &bucket : buckets) {
        if (bucket.padded) {
            const Tensor &d = bucket.copyD != 0 ? bucket.paddedD : D;
            bucket.kernel.requireOperandAlignment(bucket.paddedA, bucket.copyB != 0 ? bucket.paddedB : B, d, d);
        } else {
            bucket.kernel.requireOperandAlignment(A, B, C, D);
        }
    }
}

cublasStatus_t BucketedCublasGemm::launchUncheckedPrevalidated(uint64_t activeRows,
                                                                Tensor A,
                                                                Tensor B,
                                                                Tensor C,
                                                                Tensor D,
                                                                std::optional<Tensor> workspace,
                                                                const float *alpha,
                                                                const float *beta,
                                                                Stream stream,
                                                                CublasScalarPointerMode pointerMode,
                                                                CublasFp8MatmulScales fp8Scales) {
    Bucket &bucket = selectBucket(activeRows);
    if (bucket.padded) {
        // kMinStridedBatchRows rows: the bucket's rows of the row-bound inputs, then rows that stay zero (C is D).
        ScopedGpu scopedGpu(stream.getGpuNum());
        copyElements(bucket.paddedA, A, bucket.copyA, stream);
        if (bucket.copyB != 0) {
            copyElements(bucket.paddedB, B, bucket.copyB, stream);
        }
        const Tensor &d = bucket.copyD != 0 ? bucket.paddedD : D;
        const cublasStatus_t status = bucket.kernel.launchUncheckedPrevalidated(
            bucket.paddedA, bucket.copyB != 0 ? bucket.paddedB : B, d, d, workspace, alpha, beta, stream, pointerMode, fp8Scales);
        if (status == CUBLAS_STATUS_SUCCESS && bucket.copyD != 0) {
            copyElements(D, bucket.paddedD, bucket.copyD, stream);
        }
        return status;
    }
    return bucket.kernel.launchUncheckedPrevalidated(A, B, C, D, workspace, alpha, beta, stream, pointerMode, fp8Scales);
}

}  // namespace ThorImplementation
