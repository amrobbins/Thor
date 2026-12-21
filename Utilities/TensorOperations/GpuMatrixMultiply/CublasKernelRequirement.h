#pragma once

#include "DeepLearning/Implementation/ThorError.h"
#include <cublasLt.h>
#include <cuda.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

struct CublasStridedBatchConfig {
    int32_t batchCount = 1;
    int64_t strideA = 0;
    int64_t strideB = 0;
    int64_t strideC = 0;
    int64_t strideD = 0;

    static CublasStridedBatchConfig single() { return {}; }

    static CublasStridedBatchConfig strided(int32_t batchCount,
                                             int64_t strideA,
                                             int64_t strideB,
                                             int64_t strideC,
                                             int64_t strideD) {
        CublasStridedBatchConfig config{batchCount, strideA, strideB, strideC, strideD};
        config.validate();
        return config;
    }

    bool isBatched() const { return batchCount > 1; }

    void validate() const {
        THOR_THROW_IF_FALSE(batchCount > 0);
        THOR_THROW_IF_FALSE(strideA >= 0);
        THOR_THROW_IF_FALSE(strideB >= 0);
        THOR_THROW_IF_FALSE(strideC >= 0);
        THOR_THROW_IF_FALSE(strideD >= 0);
        if (batchCount == 1) {
            THOR_THROW_IF_FALSE(strideA == 0 && strideB == 0 && strideC == 0 && strideD == 0);
        } else {
            // A/B/C may intentionally use stride zero to broadcast one matrix across the batch.
            // D is the output and each batch item must have distinct storage.
            THOR_THROW_IF_FALSE(strideD > 0);
        }
    }

    bool operator==(const CublasStridedBatchConfig &other) const = default;
};

// Byte alignment of each cuBLASLt operand's base pointer: the largest power of two dividing the
// address, capped at 256. cuBLASLt's heuristics assume 256 for every operand unless told otherwise,
// so an algorithm selected without this may assume more alignment than an operand that starts inside
// a tensor (one group of a grouped matmul, a slice) provides. Leading dimensions and batch strides are in the matrix layouts,
// which cuBLASLt already checks; only the pointers are invisible to it at selection time (PyTorch
// passes the same pointer-only alignment). The default (256 everywhere) is what dense Thor
// allocations always satisfy.
struct CublasOperandAlignment {
    static constexpr uint32_t MAX_BYTES = 256;

    uint32_t a = MAX_BYTES;
    uint32_t b = MAX_BYTES;
    uint32_t c = MAX_BYTES;
    uint32_t d = MAX_BYTES;

    // addressOrAlignment: the pointer's address, or a power of two it is known to be aligned to.
    static uint32_t of(uint64_t addressOrAlignment) {
        const uint64_t bits = addressOrAlignment | MAX_BYTES;
        return static_cast<uint32_t>(bits & (~bits + 1));  // lowest set bit
    }

    bool satisfiedBy(const CublasOperandAlignment &actual) const {
        return actual.a >= a && actual.b >= b && actual.c >= c && actual.d >= d;
    }

    // The FP8 column-major Lt path computes D^T = B^T A^T, so cuBLASLt's A is Thor's B and vice versa.
    CublasOperandAlignment swappedAB() const { return CublasOperandAlignment{b, a, c, d}; }

    bool operator==(const CublasOperandAlignment &other) const = default;
};

// Which operands of a GEMM are the same memory on every launch: a scratch buffer that is written and read again, an
// input that a run of launches reads. In Thor's operand order. The selection contest times its candidates accordingly:
// a reused operand stays on one instance, where the others rotate over more memory than L2 holds. It is part of a
// selection's key, because the ranking depends on it: kernels that tie on cold operands were up to 24 % apart where
// the output stays in L2 (the chunked ragged Conv1D). The default, nothing
// reused, is the contest on cold operands.
struct CublasOperandReuse {
    bool a = false;
    bool b = false;
    bool c = false;
    bool d = false;

    bool any() const { return a || b || c || d; }

    bool operator==(const CublasOperandReuse &other) const = default;
};

// Sets the four MIN_ALIGNMENT search preferences, so heuristics only return algorithms whose
// alignment requirement the operands meet. `alignment` is in cuBLASLt operand order (see swappedAB).
inline cublasStatus_t setCublasLtOperandAlignmentPreferences(cublasLtMatmulPreference_t preference,
                                                             const CublasOperandAlignment &alignment) {
    const std::pair<cublasLtMatmulPreferenceAttributes_t, uint32_t> attributes[] = {
        {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, alignment.a},
        {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, alignment.b},
        {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, alignment.c},
        {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, alignment.d},
    };
    for (const auto &[attribute, value] : attributes) {
        const cublasStatus_t status = cublasLtMatmulPreferenceSetAttribute(preference, attribute, &value, sizeof(value));
        if (status != CUBLAS_STATUS_SUCCESS) {
            return status;
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

// The operand pointer alignment an algorithm needs (CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_*), in
// cuBLASLt operand order. Any capability that can't be read keeps its value from `fallback`, which
// should be the alignment the algorithm was selected for: cuBLASLt guarantees that is enough.
inline CublasOperandAlignment queryCublasLtAlgorithmAlignment(const cublasLtMatmulAlgo_t &algorithm, CublasOperandAlignment fallback) {
    auto query = [&](cublasLtMatmulAlgoCapAttributes_t attribute, uint32_t &field) {
        uint32_t value = 0;
        size_t sizeWritten = 0;
        if (cublasLtMatmulAlgoCapGetAttribute(&algorithm, attribute, &value, sizeof(value), &sizeWritten) == CUBLAS_STATUS_SUCCESS &&
            sizeWritten == sizeof(value))
            field = value;
    };
    query(CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES, fallback.a);
    query(CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES, fallback.b);
    query(CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES, fallback.c);
    query(CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES, fallback.d);
    return fallback;
}

// Throws unless `actual` meets `needed` (both in Thor operand order).
inline void requireCublasOperandAlignment(const CublasOperandAlignment &needed,
                                          const CublasOperandAlignment &actual,
                                          const std::string &what) {
    if (needed.satisfiedBy(actual)) {
        return;
    }
    throw std::runtime_error(what + " needs operand alignment A/B/C/D = " + std::to_string(needed.a) + "/" + std::to_string(needed.b) + "/" +
                             std::to_string(needed.c) + "/" + std::to_string(needed.d) + " bytes, but the operands are aligned to " +
                             std::to_string(actual.a) + "/" + std::to_string(actual.b) + "/" + std::to_string(actual.c) + "/" +
                             std::to_string(actual.d) + ". Select it with the operands' real alignment.");
}

struct KernelRequirement {
    KernelRequirement(const std::string gpuType,
                      const int rowsA,
                      const int colsA,
                      const int rowsB,
                      const int colsB,
                      const bool transposeA,
                      const bool transposeB,
                      const bool transposeC,
                      const int ldA,
                      const int ldB,
                      const int ldC,
                      const int ldD,
                      const bool allowWorkspace,
                      const CublasStridedBatchConfig batchConfig = CublasStridedBatchConfig::single(),
                      const CublasOperandAlignment alignment = CublasOperandAlignment{},
                      const CublasOperandReuse reuse = CublasOperandReuse{})
        : gpuType(gpuType),
          rowsA(rowsA),
          colsA(colsA),
          rowsB(rowsB),
          colsB(colsB),
          transposeA(transposeA),
          transposeB(transposeB),
          transposeC(transposeC),
          ldA(ldA),
          ldB(ldB),
          ldC(ldC),
          ldD(ldD),
          allowWorkspace(allowWorkspace),
          batchConfig(batchConfig),
          alignment(alignment),
          reuse(reuse) {
        THOR_THROW_IF_FALSE(rowsA > 0);
        THOR_THROW_IF_FALSE(colsA > 0);
        THOR_THROW_IF_FALSE(rowsB > 0);
        THOR_THROW_IF_FALSE(colsB > 0);
        THOR_THROW_IF_FALSE(ldA >= colsA);
        THOR_THROW_IF_FALSE(ldB >= colsB);
        batchConfig.validate();

        int finalRowsA = transposeA == false ? rowsA : colsA;
        int finalColsA = transposeA == false ? colsA : rowsA;
        int finalRowsB = transposeB == false ? rowsB : colsB;
        int finalColsB = transposeB == false ? colsB : rowsB;

        /*
        printf("rowsA %d colsA %d rowsB %d colsB %d transposeA %d transposeB %d ldA %d ldB %d ldC %d\n",
               rowsA,
               colsA,
               rowsB,
               colsB,
               transposeA,
               transposeB,
               ldA,
               ldB,
               ldC);
        */

        THOR_THROW_IF_FALSE(finalColsA == finalRowsB);
        if (transposeC)
            THOR_THROW_IF_FALSE(ldC >= finalRowsA);
        else
            THOR_THROW_IF_FALSE(ldC >= finalColsB);
        THOR_THROW_IF_FALSE(ldD >= finalColsB);
    }

    const std::string gpuType;
    const int rowsA;
    const int colsA;
    const int rowsB;
    const int colsB;
    const bool transposeA;
    const bool transposeB;
    const bool transposeC;
    const int ldA;
    const int ldB;
    const int ldC;
    const int ldD;
    const bool allowWorkspace;
    const CublasStridedBatchConfig batchConfig;
    const CublasOperandAlignment alignment;
    const CublasOperandReuse reuse;

    // A copy of this requirement for operands with the given alignment.
    KernelRequirement withAlignment(const CublasOperandAlignment &operandAlignment) const {
        return KernelRequirement(gpuType, rowsA, colsA, rowsB, colsB, transposeA, transposeB, transposeC, ldA, ldB, ldC, ldD,
                                 allowWorkspace, batchConfig, operandAlignment, reuse);
    }

    bool operator==(const KernelRequirement &other) const {
        return gpuType == other.gpuType && rowsA == other.rowsA && colsA == other.colsA && rowsB == other.rowsB && colsB == other.colsB &&
               transposeA == other.transposeA && transposeB == other.transposeB && transposeC == other.transposeC && ldA == other.ldA &&
               ldB == other.ldB && ldC == other.ldC && ldD == other.ldD && allowWorkspace == other.allowWorkspace &&
               batchConfig == other.batchConfig && alignment == other.alignment && reuse == other.reuse;
    }

    bool operator<(const KernelRequirement &other) const {
        long total = rowsA + colsA + rowsB + colsB + ldA + ldB + ldC + ldD + (int)transposeA + (int)transposeB + (int)transposeC +
                     (int)allowWorkspace;
        long otherTotal = other.rowsA + other.colsA + other.rowsB + other.colsB + other.ldA + other.ldB + other.ldC + ldD +
                          (int)other.transposeA + (int)other.transposeB + (int)other.transposeC + (int)other.allowWorkspace;
        return total < otherTotal;
    }
};

namespace std {
template <>
struct hash<KernelRequirement> {
    std::size_t operator()(const KernelRequirement &k) const {
        size_t hashValue;
        hashValue = (hash<int>()(k.allowWorkspace)) << 1;
        hashValue = (hashValue ^ (hash<int>()(k.rowsA))) << 1;
        hashValue = (hashValue ^ (hash<int>()(k.colsA))) << 1;
        hashValue = (hashValue ^ (hash<int>()(k.rowsB))) << 1;
        hashValue = (hashValue ^ (hash<int>()(k.colsB))) << 1;
        hashValue = (hashValue ^ (hash<int>()(k.ldA))) << 1;
        hashValue = (hashValue ^ (hash<int>()(k.ldB))) << 1;
        hashValue = (hashValue ^ (hash<int>()(k.ldC))) << 1;
        hashValue = (hashValue ^ (hash<int>()(k.ldD))) << 1;
        hashValue = (hashValue ^ (hash<int>()(k.batchConfig.batchCount))) << 1;
        hashValue = (hashValue ^ (hash<int64_t>()(k.batchConfig.strideA))) << 1;
        hashValue = (hashValue ^ (hash<int64_t>()(k.batchConfig.strideB))) << 1;
        hashValue = (hashValue ^ (hash<int64_t>()(k.batchConfig.strideC))) << 1;
        hashValue = (hashValue ^ (hash<int64_t>()(k.batchConfig.strideD))) << 1;
        hashValue = (hashValue ^ (hash<uint64_t>()((uint64_t(k.alignment.a) << 48) ^ (uint64_t(k.alignment.b) << 32) ^
                                                    (uint64_t(k.alignment.c) << 16) ^ uint64_t(k.alignment.d)))) << 1;
        hashValue = (hashValue ^ (hash<int>()((int(k.reuse.a) << 3) | (int(k.reuse.b) << 2) | (int(k.reuse.c) << 1) | int(k.reuse.d)))) << 1;
        hashValue = hashValue ^ hash<std::string>()(k.gpuType);

        return hashValue;
    }
};
}  // namespace std

inline bool isCublasLtFp8CudaType(cudaDataType_t dataType) { return dataType == CUDA_R_8F_E4M3 || dataType == CUDA_R_8F_E5M2; }

inline bool isCublasLtFloatingCudaType(cudaDataType_t dataType) {
    return dataType == CUDA_R_32F || dataType == CUDA_R_16BF || dataType == CUDA_R_16F || isCublasLtFp8CudaType(dataType);
}

// How an FP8 GEMM's A and B are scaled, a property of the GEMM (OperationType) and so of its kernel:
//   Tensorwide     one FP32 scale a tensor (CublasFp8MatmulScales::tensorwide), D may be FP8 with its scale and amax.
//   Blocks32Ue8m0  a UE8M0 scale (2^(byte - 127)) a block of 32 elements along K, for A and for B, in cuBLASLt's tiles
//                  (CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, the shape Blackwell runs; thor/Rounding.h, "Block scales";
//                  Fp8BlockStore stores a tensor and its scales so). D is FP32, FP16 or BF16, C the same: a block-scaled
//                  GEMM writes no FP8. Each stored matrix's row count in cuBLASLt's column-major terms (Thor's columns of
//                  A, of B and of D) times its element size is a multiple of 16 bytes (cublasLtFp8GemmShapeProblem).
enum class CublasFp8Scaling { Tensorwide, Blocks32Ue8m0 };

struct CublasFp8MatmulScales {
    const float *AScaleDevicePointer = nullptr;
    const float *BScaleDevicePointer = nullptr;
    const float *CScaleDevicePointer = nullptr;
    const float *DScaleDevicePointer = nullptr;
    float *DAmaxDevicePointer = nullptr;
    // A block-scaled GEMM's: A's scales by (row of op(A), block of K), B's by (column of op(B), block of K), each in
    // cuBLASLt's tiles. A tensor stored by Fp8BlockStore gives them: an operand whose K runs along its stored columns
    // (A not transposed, B transposed) is its tensor stored along rows; one whose K runs down its stored rows (A
    // transposed, B not) is its tensor stored along columns.
    const uint8_t *ABlockScaleDevicePointer = nullptr;
    const uint8_t *BBlockScaleDevicePointer = nullptr;

    bool hasAScale() const { return AScaleDevicePointer != nullptr; }
    bool hasBScale() const { return BScaleDevicePointer != nullptr; }
    bool hasCScale() const { return CScaleDevicePointer != nullptr; }
    bool hasDScale() const { return DScaleDevicePointer != nullptr; }
    bool hasDAmax() const { return DAmaxDevicePointer != nullptr; }
    bool hasABlockScales() const { return ABlockScaleDevicePointer != nullptr; }
    bool hasBBlockScales() const { return BBlockScaleDevicePointer != nullptr; }

    bool hasAnyTensorwidePointer() const { return hasAScale() || hasBScale() || hasCScale() || hasDScale() || hasDAmax(); }
    bool hasAnyBlockScales() const { return hasABlockScales() || hasBBlockScales(); }
    bool hasAnyScalePointer() const { return hasAnyTensorwidePointer() || hasAnyBlockScales(); }

    static CublasFp8MatmulScales none() { return CublasFp8MatmulScales{}; }

    static CublasFp8MatmulScales blocks(const uint8_t *ABlockScaleDevicePointer, const uint8_t *BBlockScaleDevicePointer) {
        CublasFp8MatmulScales scales;
        scales.ABlockScaleDevicePointer = ABlockScaleDevicePointer;
        scales.BBlockScaleDevicePointer = BBlockScaleDevicePointer;
        return scales;
    }

    // A's and B's swapped: what cuBLASLt's operands take where Thor runs D^T = op(B)^T op(A)^T (the FP8 path).
    CublasFp8MatmulScales swappedAB() const {
        CublasFp8MatmulScales swapped = *this;
        std::swap(swapped.AScaleDevicePointer, swapped.BScaleDevicePointer);
        std::swap(swapped.ABlockScaleDevicePointer, swapped.BBlockScaleDevicePointer);
        return swapped;
    }

    static CublasFp8MatmulScales tensorwide(const float *AScaleDevicePointer,
                                            const float *BScaleDevicePointer,
                                            const float *CScaleDevicePointer = nullptr,
                                            const float *DScaleDevicePointer = nullptr,
                                            float *DAmaxDevicePointer = nullptr) {
        return CublasFp8MatmulScales{
            AScaleDevicePointer, BScaleDevicePointer, CScaleDevicePointer, DScaleDevicePointer, DAmaxDevicePointer};
    }
};

inline bool isCublasLtFp8DTypeAllowed(cudaDataType_t ADataType,
                                      cudaDataType_t BDataType,
                                      cudaDataType_t CDataType,
                                      cudaDataType_t DDataType) {
    if (!isCublasLtFp8CudaType(ADataType) || !isCublasLtFp8CudaType(BDataType)) {
        return false;
    }

    // The cublasLt FP8 table lists E4M3/E4M3, E4M3/E5M2, and E5M2/E4M3 inputs.
    // E5M2/E5M2 is intentionally not accepted here.
    if (ADataType == CUDA_R_8F_E5M2 && BDataType == CUDA_R_8F_E5M2) {
        return false;
    }

    if (CDataType == CUDA_R_32F) {
        return DDataType == CUDA_R_32F;
    }

    if (CDataType == CUDA_R_16BF || CDataType == CUDA_R_16F) {
        if (DDataType == CDataType) {
            return true;
        }
        if (DDataType == CUDA_R_8F_E4M3) {
            return true;
        }
        if (DDataType == CUDA_R_8F_E5M2) {
            return ADataType != CUDA_R_8F_E4M3 || BDataType != CUDA_R_8F_E4M3;
        }
    }

    return false;
}

inline bool isSupportedCublasLtOperationType(cublasComputeType_t computeDataType,
                                             cudaDataType_t scaleDataType,
                                             cudaDataType_t ADataType,
                                             cudaDataType_t BDataType,
                                             cudaDataType_t CDataType,
                                             cudaDataType_t DDataType,
                                             CublasFp8Scaling fp8Scaling = CublasFp8Scaling::Tensorwide) {
    // Keep this wrapper float-scale compatible. The public CublasMatrixMultiply API passes alpha/beta as float pointers,
    // so do not admit 16F scale or 32I scale operation types here.
    if (scaleDataType != CUDA_R_32F) {
        return false;
    }

    // Block scales (thor_library_support_probe, VEC32_UE8M0 on an RTX 5090, cuBLASLt 13.1.0): FP8 A and B but not both
    // E5M2, FP32 compute, C and D one 16- or 32-bit type.
    if (fp8Scaling == CublasFp8Scaling::Blocks32Ue8m0) {
        return computeDataType == CUBLAS_COMPUTE_32F && isCublasLtFp8CudaType(ADataType) && isCublasLtFp8CudaType(BDataType) &&
               !(ADataType == CUDA_R_8F_E5M2 && BDataType == CUDA_R_8F_E5M2) && CDataType == DDataType &&
               (DDataType == CUDA_R_32F || DDataType == CUDA_R_16BF || DDataType == CUDA_R_16F);
    }

    if (computeDataType == CUBLAS_COMPUTE_32F || computeDataType == CUBLAS_COMPUTE_32F_PEDANTIC ||
        computeDataType == CUBLAS_COMPUTE_32F_FAST_16F || computeDataType == CUBLAS_COMPUTE_32F_FAST_16BF ||
        computeDataType == CUBLAS_COMPUTE_32F_FAST_TF32) {
        if (ADataType == CUDA_R_32F && BDataType == CUDA_R_32F && CDataType == CUDA_R_32F && DDataType == CUDA_R_32F) {
            return true;
        }

        if ((ADataType == CUDA_R_16F || ADataType == CUDA_R_16BF) && ADataType == BDataType &&
            (CDataType == ADataType || CDataType == CUDA_R_32F) && CDataType == DDataType) {
            return true;
        }

        if (ADataType == CUDA_R_8I && BDataType == CUDA_R_8I && CDataType == CUDA_R_32F && DDataType == CUDA_R_32F) {
            return true;
        }

        if (isCublasLtFp8CudaType(ADataType) || isCublasLtFp8CudaType(BDataType) || isCublasLtFp8CudaType(DDataType)) {
            return computeDataType == CUBLAS_COMPUTE_32F && isCublasLtFp8DTypeAllowed(ADataType, BDataType, CDataType, DDataType);
        }
    }

    if (computeDataType == CUBLAS_COMPUTE_32I || computeDataType == CUBLAS_COMPUTE_32I_PEDANTIC) {
        // Regular-layout IMMA, float alpha/beta variant: int8 input and int8 C/D.
        return ADataType == CUDA_R_8I && BDataType == CUDA_R_8I && CDataType == CUDA_R_8I && DDataType == CUDA_R_8I;
    }

    return false;
}

struct OperationType {
    OperationType(cublasComputeType_t computeDataType,
                  cudaDataType_t scaleDataType,
                  cudaDataType_t ADataType,
                  cudaDataType_t BDataType,
                  cudaDataType_t CDataType,
                  cudaDataType_t DDataType,
                  CublasFp8Scaling fp8Scaling = CublasFp8Scaling::Tensorwide)
        : computeDataType(computeDataType),
          scaleDataType(scaleDataType),
          ADataType(ADataType),
          BDataType(BDataType),
          CDataType(CDataType),
          DDataType(DDataType),
          fp8Scaling(fp8Scaling) {
        THOR_THROW_IF_FALSE(
            isSupportedCublasLtOperationType(computeDataType, scaleDataType, ADataType, BDataType, CDataType, DDataType, fp8Scaling));
    }

    const cublasComputeType_t computeDataType;
    const cudaDataType_t scaleDataType;
    const cudaDataType_t ADataType;
    const cudaDataType_t BDataType;
    const cudaDataType_t CDataType;
    const cudaDataType_t DDataType;
    // The kernels of one dtype set differ by it (cuBLASLt's heuristic returns other algorithms under block scales).
    const CublasFp8Scaling fp8Scaling;

    bool isFp8BlockScaled() const { return fp8Scaling == CublasFp8Scaling::Blocks32Ue8m0; }

    inline bool operator==(const OperationType &other) const {
        return computeDataType == other.computeDataType && scaleDataType == other.scaleDataType && ADataType == other.ADataType &&
               BDataType == other.BDataType && CDataType == other.CDataType && DDataType == other.DDataType &&
               fp8Scaling == other.fp8Scaling;
    }
};

inline bool isCublasLtFp8OperationType(const OperationType &operationType) {
    return isCublasLtFp8CudaType(operationType.ADataType) || isCublasLtFp8CudaType(operationType.BDataType) ||
           isCublasLtFp8CudaType(operationType.CDataType) || isCublasLtFp8CudaType(operationType.DDataType);
}

inline uint64_t cublasLtDataTypeSizeInBytes(cudaDataType_t dataType) {
    if (dataType == CUDA_R_32F)
        return 4;
    if (dataType == CUDA_R_16BF || dataType == CUDA_R_16F)
        return 2;
    return 1;
}

// Why cuBLASLt has no algorithm for an FP8 GEMM of this shape, in Thor's row-major terms; nothing where it has one.
//   Tensorwide: cuBLASLt 13.10 runs FP8 in every layout and with padded leading dimensions (thor_library_support_probe).
//     It has no FP8 algorithm for an odd K, nor for an odd N (cuBLASLt's M), even with its rows padded back to 16 bytes.
//   Block scales: each stored matrix's row count in cuBLASLt's column-major terms (the column count of Thor's A, of B
//     and of D) times its element size is a multiple of 16 bytes; a padded leading dimension does not help, and the
//     other dimension is free (thor_library_support_probe, VEC32_UE8M0: 128 cases on an RTX 5090). For a layer's three
//     GEMMs with every tensor stored as it is, that is its feature counts in sixteens, and any row count.
inline std::optional<std::string> cublasLtFp8GemmShapeProblem(
    const OperationType &operationType, int32_t rowsA, int32_t colsA, int32_t rowsB, int32_t colsB, bool transposeA, bool transposeB) {
    if (!isCublasLtFp8OperationType(operationType)) {
        return std::nullopt;
    }
    const int32_t k = transposeA ? rowsA : colsA;
    const int32_t n = transposeB ? rowsB : colsB;
    if (operationType.isFp8BlockScaled()) {
        const auto sixteens = [](int64_t count, cudaDataType_t dataType) {
            return (count * static_cast<int64_t>(cublasLtDataTypeSizeInBytes(dataType))) % 16 == 0;
        };
        if (!sixteens(colsA, operationType.ADataType))
            return "block-scaled FP8 cuBLASLt GEMM requires A's columns (" + std::to_string(colsA) + ") to be a multiple of 16 bytes.";
        if (!sixteens(colsB, operationType.BDataType))
            return "block-scaled FP8 cuBLASLt GEMM requires B's columns (" + std::to_string(colsB) + ") to be a multiple of 16 bytes.";
        if (!sixteens(n, operationType.DDataType))
            return "block-scaled FP8 cuBLASLt GEMM requires D's columns (" + std::to_string(n) + ") to be a multiple of 16 bytes.";
        return std::nullopt;
    }
    if ((n % 2) != 0) {
        return "FP8 cuBLASLt GEMM requires even N.";
    }
    if ((k % 2) != 0) {
        return "FP8 cuBLASLt GEMM requires even K.";
    }
    return std::nullopt;
}

// An FP8 GEMM's scales on its operation descriptor, in cuBLASLt's operand order (ltScales: Thor's swapped where the
// FP8 path runs D^T = op(B)^T op(A)^T; ltADataType / ltBDataType: cuBLASLt's operands' types). The scale modes are set
// whether or not pointers are given: the heuristic and an algorithm's check need them; the pointers are a launch's.
inline void configureCublasLtFp8Scales(cublasLtMatmulDesc_t desc,
                                       const OperationType &operationType,
                                       cudaDataType_t ltADataType,
                                       cudaDataType_t ltBDataType,
                                       const CublasFp8MatmulScales &ltScales) {
    const auto setMode = [&](cublasLtMatmulDescAttributes_t attribute, cublasLtMatmulMatrixScale_t mode) {
        THOR_THROW_IF_FALSE(cublasLtMatmulDescSetAttribute(desc, attribute, &mode, sizeof(mode)) == CUBLAS_STATUS_SUCCESS);
    };
    const auto setPointer = [&](cublasLtMatmulDescAttributes_t attribute, const void *pointer) {
        if (pointer != nullptr)
            THOR_THROW_IF_FALSE(cublasLtMatmulDescSetAttribute(desc, attribute, &pointer, sizeof(pointer)) == CUBLAS_STATUS_SUCCESS);
    };

    if (operationType.isFp8BlockScaled()) {
        setMode(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        setMode(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        setPointer(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, ltScales.ABlockScaleDevicePointer);
        setPointer(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, ltScales.BBlockScaleDevicePointer);
        return;
    }

    if (!ltScales.hasAnyScalePointer() && !isCublasLtFp8CudaType(ltADataType) && !isCublasLtFp8CudaType(ltBDataType) &&
        !isCublasLtFp8CudaType(operationType.CDataType) && !isCublasLtFp8CudaType(operationType.DDataType)) {
        return;
    }

    const cublasLtMatmulMatrixScale_t tensorwide = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    if (isCublasLtFp8CudaType(ltADataType)) {
        setMode(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, tensorwide);
    }
    if (isCublasLtFp8CudaType(ltBDataType)) {
        setMode(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, tensorwide);
    }
    if (isCublasLtFp8CudaType(operationType.CDataType) || ltScales.hasCScale()) {
        setMode(CUBLASLT_MATMUL_DESC_C_SCALE_MODE, tensorwide);
    }
    if (isCublasLtFp8CudaType(operationType.DDataType)) {
        setMode(CUBLASLT_MATMUL_DESC_D_SCALE_MODE, tensorwide);
    }

    setPointer(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, ltScales.AScaleDevicePointer);
    setPointer(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, ltScales.BScaleDevicePointer);
    setPointer(CUBLASLT_MATMUL_DESC_C_SCALE_POINTER, ltScales.CScaleDevicePointer);

    if (isCublasLtFp8CudaType(operationType.DDataType)) {
        setPointer(CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, ltScales.DScaleDevicePointer);
        setPointer(CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, ltScales.DAmaxDevicePointer);
    }
}

struct CublasKernelRequirement {
   public:
    CublasKernelRequirement() = delete;

    CublasKernelRequirement(KernelRequirement kernelRequirement, OperationType operationType)
        : kernelRequirement(kernelRequirement), operationType(operationType) {}

    KernelRequirement kernelRequirement;
    OperationType operationType;

    inline bool operator==(const CublasKernelRequirement &other) const {
        return kernelRequirement == other.kernelRequirement && operationType == other.operationType;
    }
};

namespace std {

template <>
struct hash<OperationType> {
    std::size_t operator()(const OperationType &o) const {
        std::size_t seed = 0;
        auto hashCombine = [&seed](auto value) {
            std::size_t h = std::hash<int>()(static_cast<int>(value));
            seed ^= h + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
        };
        hashCombine(o.computeDataType);
        hashCombine(o.scaleDataType);
        hashCombine(o.ADataType);
        hashCombine(o.BDataType);
        hashCombine(o.CDataType);
        hashCombine(o.DDataType);
        hashCombine(o.fp8Scaling);
        return seed;
    }
};

template <>
struct hash<CublasKernelRequirement> {
    std::size_t operator()(const CublasKernelRequirement &k) const {
        hash<KernelRequirement> hashK;
        hash<OperationType> hashO;
        return hashK(k.kernelRequirement) ^ hashO(k.operationType);
    }
};

}  // namespace std
