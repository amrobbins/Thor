#pragma once

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasKernel.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasKernelRequirement.h"

#include <functional>
#include <optional>
#include <stdexcept>
#include "Utilities/Cache/LruCache.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>

#include <mma.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace ThorImplementation {

/**
 * CublasMatrixMultiply is a singleton object that can find the optimal matrix multiply kernel for a matrix multiply operation
 * of a given set of dimensions on a specific type of GPU.
 *
 * Once the optimal algorithm/configuration is measured, only that immutable selection recipe is cached process-wide.
 * Descriptor-bearing CublasKernel execution state is materialized privately by the operation that retains it.
 *
 * The singleton object is accessed as CublasMatrixMultiply::instance().
 *
 * Selection and planning run at build/stamp time: chooseOptimal*Kernel(...) then materializeSelectedGemmKernel(...)
 * for a plain or strided-batched GEMM, or buildGemmWith[Backward]EpiloguePlan(...) for a fused epilogue. The
 * operation retains the CublasKernel or LtMatmulPlan and launches it; nothing here runs a GEMM at call time.
 *
 * Note: By having the member functions be non-static, they cannot be called unless the constructor has already been called.
 *       Member variables should be non-static so that they are only initialized upon creation of the singleton instance.
 */
class CublasMatrixMultiply {
   public:
    static CublasMatrixMultiply &instance() {
        static CublasMatrixMultiply singletonInstance;  // Guaranteed to be destroyed. Instantiated on first use.
        return singletonInstance;
    }

    virtual ~CublasMatrixMultiply() {}

    // FP8 GEMMs run on Blackwell (compute capability 10 and later) only (the owner, 27 Dec 2026): Thor's FP8 recipe is
    // cuBLASLt's 32-element block scales, which older GPUs do not take, and no other GPU is tested.
    static bool deviceRunsFp8Gemms(int gpuNum);
    // The refusal of an FP8 GEMM on a GPU below Blackwell, naming the GPU; nothing on Blackwell. what: who asks.
    static std::optional<std::string> fp8GemmDeviceProblem(int gpuNum, const std::string &what);
    static void requireDeviceRunsFp8Gemms(int gpuNum, const std::string &what);

    struct MatmulDataTypes {
        DataType A;
        DataType B;
        DataType C;
        DataType D;
        DataType compute;
        // How FP8 A and B are scaled (CublasFp8Scaling): part of what selects a kernel, as the dtypes are.
        CublasFp8Scaling fp8Scaling = CublasFp8Scaling::Unscaled;

        MatmulDataTypes(DataType A, DataType B, DataType C, DataType D)
            : A(A), B(B), C(C), D(D), compute(defaultComputeDataType(A, B, C, D)) {}

        MatmulDataTypes(DataType A, DataType B, DataType C, DataType D, DataType compute) : A(A), B(B), C(C), D(D), compute(compute) {}

        static DataType defaultComputeDataType(DataType A, DataType B, DataType C, DataType D) {
            if (A == DataType::INT8 && B == DataType::INT8 && C == DataType::INT8 && D == DataType::INT8) {
                return DataType::INT32;
            }
            return DataType::FP32;
        }

        static MatmulDataTypes same(DataType dataType) {
            return MatmulDataTypes{dataType, dataType, dataType, dataType, defaultComputeDataType(dataType, dataType, dataType, dataType)};
        }

        // FP8 A and B under 32-element UE8M0 block scales into C and D of one 16- or 32-bit type: the launch passes
        // Fp8MatmulScales::blocks with A's and B's scales.
        static MatmulDataTypes fp8BlockScaled(DataType A, DataType B, DataType CD) {
            MatmulDataTypes dataTypes{A, B, CD, CD, DataType::FP32};
            dataTypes.fp8Scaling = CublasFp8Scaling::Blocks32Ue8m0;
            return dataTypes;
        }

        // bool operator==(const MatmulDataTypes &other) const = default;
    };

    // GEMMs on FP32 (A, B, C and D FP32) with FP32 compute run on TF32 tensor cores (CUBLAS_COMPUTE_32F_FAST_TF32),
    // unless strict FP32 is set: one global switch, off by default (an A/B test against TF32 is what it is for). It is
    // read when a GEMM is selected, planned or materialized, that is when a network is stamped: a stamped GEMM keeps the
    // mode it was stamped with. A TF32 compute dtype is TF32 either way. GEMMs on other dtypes, and Thor's own kernels
    // (its convolutions compute in FP32), are not affected.
    static void setStrictFp32(bool strict);
    [[nodiscard]] static bool strictFp32();
    // The compute a GEMM of these dtypes runs with: TF32 for an all-FP32 GEMM with FP32 compute unless strictFp32(),
    // the dtypes' own compute otherwise.
    [[nodiscard]] static DataType resolvedComputeDataType(const MatmulDataTypes &dataTypes);

    using Fp8MatmulScales = CublasFp8MatmulScales;

    enum class EpilogueFusion {
        Default,
        Relu,
        Gelu,
    };

    enum class BackwardEpilogueFusion {
        DRelu,
        DGelu,
    };

    struct LtMatmulAlgorithmSelection : AcceleratorBackendSelectionRecipeTag {
        cublasLtMatmulAlgo_t algorithm{};
        uint64_t workspace_size_in_bytes = 0;
    };
    struct LtMatmulPlan : AcceleratorBackendLocalExecutionStateTag {
        cublasLtMatmulDesc_t operation_desc_host = nullptr;
        cublasLtMatmulDesc_t operation_desc_device = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        cublasLtMatrixLayout_t d_desc = nullptr;
        LtMatmulAlgorithmSelection algorithm;
        // The operand pointer alignment the algorithm needs, in Thor operand order (A = lhs).
        CublasOperandAlignment algorithm_alignment;
        bool forward_epilogue_aux = false;

        LtMatmulPlan() = default;
        ~LtMatmulPlan();

        LtMatmulPlan(const LtMatmulPlan &) = delete;
        LtMatmulPlan &operator=(const LtMatmulPlan &) = delete;
        LtMatmulPlan(LtMatmulPlan &&other) noexcept;
        LtMatmulPlan &operator=(LtMatmulPlan &&other) noexcept;

        [[nodiscard]] uintptr_t executionStateId() const {
            return reinterpret_cast<uintptr_t>(operation_desc_host);
        }

        // Throws unless the operands are as aligned as the algorithm needs; cuBLASLt does not check
        // pointer alignment at launch. C is the addend matrix, or D when there is none.
        void requireOperandAlignment(const Tensor &A, const Tensor &B, const Tensor &C, const Tensor &D) const;

        cublasLtMatmulDesc_t operationDesc(CublasScalarPointerMode pointerMode) const {
            return (pointerMode == CublasScalarPointerMode::Device) ? operation_desc_device : operation_desc_host;
        }

        void runGemmWithEpilogue(Tensor A,
                                 Tensor B,
                                 std::optional<Tensor> addend,
                                 Tensor D,
                                 const float *alpha,
                                 const float *beta,
                                 Stream stream,
                                 CublasScalarPointerMode pointerMode,
                                 std::optional<Tensor> workspace,
                                 bool addendIsBiasVector,
                                 std::optional<Tensor> forwardEpilogueAux = std::nullopt) const;

        void runGemmWithBackwardEpilogue(Tensor A,
                                         Tensor B,
                                         std::optional<Tensor> addend,
                                         Tensor D,
                                         const float *alpha,
                                         const float *beta,
                                         Stream stream,
                                         CublasScalarPointerMode pointerMode,
                                         std::optional<Tensor> workspace) const;
    };

    std::optional<LtMatmulAlgorithmSelection> selectGemmWithEpilogueAlgorithm(
        int gpuNum,
        const int32_t A_rows,
        const int32_t A_cols,
        const int32_t B_rows,
        const int32_t B_cols,
        const int32_t ld_A,
        const int32_t ld_B,
        const int32_t ld_C,
        const int32_t ld_D,
        bool transposeA,
        bool transposeB,
        const MatmulDataTypes dataTypes,
        EpilogueFusion epilogue,
        bool hasAddend,
        bool addendIsBiasVector,
        std::optional<uint64_t> maxWorkspaceSizeInBytes = std::nullopt,
        bool produceEpilogueAux = false,
        int64_t epilogueAuxLd = 0,
        CublasOperandAlignment alignment = {});

    std::unique_ptr<LtMatmulPlan> buildGemmWithEpiloguePlan(int gpuNum,
                                                            const int32_t A_rows,
                                                            const int32_t A_cols,
                                                            const int32_t B_rows,
                                                            const int32_t B_cols,
                                                            const int32_t ld_A,
                                                            const int32_t ld_B,
                                                            const int32_t ld_C,
                                                            const int32_t ld_D,
                                                            bool transposeA,
                                                            bool transposeB,
                                                            const MatmulDataTypes dataTypes,
                                                            EpilogueFusion epilogue,
                                                            std::optional<Tensor> addend,
                                                            bool addendIsBiasVector,
                                                            std::optional<LtMatmulAlgorithmSelection> selectedAlgorithm = std::nullopt,
                                                            std::optional<uint64_t> maxWorkspaceSizeInBytes = std::nullopt,
                                                            std::optional<Tensor> forwardEpilogueAux = std::nullopt,
                                                            CublasOperandAlignment alignment = {});

    std::optional<LtMatmulAlgorithmSelection> selectGemmWithBackwardEpilogueAlgorithm(
        int gpuNum,
        const int32_t A_rows,
        const int32_t A_cols,
        const int32_t B_rows,
        const int32_t B_cols,
        const int32_t ld_A,
        const int32_t ld_B,
        const int32_t ld_C,
        const int32_t ld_D,
        bool transposeA,
        bool transposeB,
        const MatmulDataTypes dataTypes,
        BackwardEpilogueFusion epilogue,
        bool hasAddend,
        bool hasBiasGradient,
        int64_t epilogueAuxLd,
        std::optional<uint64_t> maxWorkspaceSizeInBytes = std::nullopt,
        CublasOperandAlignment alignment = {});

    std::unique_ptr<LtMatmulPlan> buildGemmWithBackwardEpiloguePlan(
        int gpuNum,
        const int32_t A_rows,
        const int32_t A_cols,
        const int32_t B_rows,
        const int32_t B_cols,
        const int32_t ld_A,
        const int32_t ld_B,
        const int32_t ld_C,
        const int32_t ld_D,
        bool transposeA,
        bool transposeB,
        const MatmulDataTypes dataTypes,
        BackwardEpilogueFusion epilogue,
        bool hasAddend,
        Tensor epilogueAux,
        std::optional<Tensor> biasGradient,
        std::optional<LtMatmulAlgorithmSelection> selectedAlgorithm = std::nullopt,
        std::optional<uint64_t> maxWorkspaceSizeInBytes = std::nullopt,
        CublasOperandAlignment alignment = {});

    uint64_t getGemmWithBackwardEpilogueWorkspaceSizeInBytes(int gpuNum,
                                                             const int32_t A_rows,
                                                             const int32_t A_cols,
                                                             const int32_t B_rows,
                                                             const int32_t B_cols,
                                                             const int32_t ld_A,
                                                             const int32_t ld_B,
                                                             const int32_t ld_C,
                                                             const int32_t ld_D,
                                                             bool transposeA,
                                                             bool transposeB,
                                                             const MatmulDataTypes dataTypes,
                                                             BackwardEpilogueFusion epilogue,
                                                             bool hasAddend,
                                                             bool hasBiasGradient,
                                                             int64_t epilogueAuxLd,
                                                             bool &kernelWillRunOnGpu,
                                                             CublasOperandAlignment alignment = {});

    // Find any gpu of the specififed type and measure the optimal kernel for the matrix multiply operation
    inline void chooseOptimalMatrixMultiplyKernel(std::string gpuType,
                                                  int rowsA,
                                                  int colsA,
                                                  int rowsB,
                                                  int colsB,
                                                  bool transposeA,
                                                  bool transposeB,
                                                  DataType ABCDataType,
                                                  bool printResults = false) {
        int ldC = transposeB == false ? colsB : rowsB;
        chooseOptimalMatrixMultiplyKernel(
            gpuType, rowsA, colsA, rowsB, colsB, colsA, colsB, ldC, transposeA, transposeB, ABCDataType, printResults);
    }

    inline void chooseOptimalMatrixMultiplyKernel(std::string gpuType,
                                                  int rowsA,
                                                  int colsA,
                                                  int rowsB,
                                                  int colsB,
                                                  int ldA,
                                                  int ldB,
                                                  int ldC,
                                                  bool transposeA,
                                                  bool transposeB,
                                                  DataType ABCDataType,
                                                  bool printResults = false) {
        int ldD = ldC;
        chooseOptimalGemmKernel(
            gpuType, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, ldD, transposeA, transposeB, false, ABCDataType, printResults);
    }

    inline void chooseOptimalGemmKernel(std::string gpuType,
                                        int rowsA,
                                        int colsA,
                                        int rowsB,
                                        int colsB,
                                        int ldA,
                                        int ldB,
                                        int ldC,
                                        int ldD,
                                        bool transposeA,
                                        bool transposeB,
                                        bool transposeC,
                                        DataType ABCDataType,
                                        bool printResults = false) {
        // Find a gpu of the proper type or fail
        int gpuNum = -1;
        for (int i = 0; i < (int)MachineEvaluator::instance().getNumGpus(); ++i) {
            if (MachineEvaluator::instance().getGpuType(i) == gpuType) {
                gpuNum = i;
                break;
            }
        }
        THOR_THROW_IF_FALSE(gpuNum >= 0);

        chooseOptimalGemmKernel(
            gpuNum, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, ldD, transposeA, transposeB, transposeC, ABCDataType, printResults);
    }

    // Find the optimal kernel for the matrix multiply operation for type of the gpuNum GPU, by measuring it specifically on that gpu.
    //
    // This is can be used to optimize kernels across multiple GPU's, but you must start and end this process by calling
    // startingMultiThreadedOptimization and finishedMultiThreadedOptimization, which adds locking around reading and writing
    // of the map that holds the optimal kernels. This is only needed during optimization because then there is a writer,
    // multiple readers are fine lock free so locks are only used during multi-threaded optimization.
    //
    // Note: never run more than one optimization at a time on any gpu.
    inline void chooseOptimalMatrixMultiplyKernel(int gpuNum,
                                                  int rowsA,
                                                  int colsA,
                                                  int rowsB,
                                                  int colsB,
                                                  bool transposeA,
                                                  bool transposeB,
                                                  DataType ABCDataType,
                                                  bool printResults = false) {
        int ldC = transposeB == false ? colsB : rowsB;
        chooseOptimalMatrixMultiplyKernel(
            gpuNum, rowsA, colsA, rowsB, colsB, colsA, colsB, ldC, transposeA, transposeB, ABCDataType, printResults);
    }

    inline void chooseOptimalMatrixMultiplyKernel(int gpuNum,
                                                  int rowsA,
                                                  int colsA,
                                                  int rowsB,
                                                  int colsB,
                                                  int ldA,
                                                  int ldB,
                                                  int ldC,
                                                  bool transposeA,
                                                  bool transposeB,
                                                  DataType ABCDataType,
                                                  bool printResults = false) {
        int ldD = ldC;
        chooseOptimalGemmKernel(
            gpuNum, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, ldD, transposeA, transposeB, false, ABCDataType, printResults);
    }

    inline void chooseOptimalMatrixMultiplyKernel(int gpuNum,
                                                  int rowsA,
                                                  int colsA,
                                                  int rowsB,
                                                  int colsB,
                                                  int ldA,
                                                  int ldB,
                                                  int ldC,
                                                  bool transposeA,
                                                  bool transposeB,
                                                  MatmulDataTypes dataTypes,
                                                  bool printResults = false,
                                                  CublasOperandAlignment alignment = {}) {
        int ldD = ldC;
        chooseOptimalGemmKernel(
            gpuNum, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, ldD, transposeA, transposeB, false, dataTypes, printResults, alignment);
    }

    // Select and cache optimal cuBLASLt kernels for one fixed strided-batched GEMM shape.
    // Both workspace-allowed and no-workspace cache entries are populated as needed, matching
    // the existing non-batched chooseOptimalGemmKernel behavior.
    void chooseOptimalStridedBatchedGemmKernel(const int gpuNum,
                                               const int rowsA,
                                               const int colsA,
                                               const int rowsB,
                                               const int colsB,
                                               const int ldA,
                                               const int ldB,
                                               const int ldC,
                                               const int ldD,
                                               const bool transposeA,
                                               const bool transposeB,
                                               const bool transposeC,
                                               const MatmulDataTypes dataTypes,
                                               const CublasStridedBatchConfig batchConfig,
                                               const bool printResults = false,
                                               const CublasOperandAlignment alignment = {},
                                               const CublasOperandReuse reuse = {});

    unsigned int getStridedBatchedGemmWorkspaceSizeInBytes(int gpuNum,
                                                            int rowsA,
                                                            int colsA,
                                                            int rowsB,
                                                            int colsB,
                                                            int ldA,
                                                            int ldB,
                                                            int ldC,
                                                            int ldD,
                                                            bool transposeA,
                                                            bool transposeB,
                                                            bool transposeC,
                                                            MatmulDataTypes dataTypes,
                                                            CublasStridedBatchConfig batchConfig,
                                                            bool &kernelWillRunOnGpu,
                                                            bool workspaceAllowed = true);

    inline unsigned int getMatrixMultiplyWorkspaceSizeInBytes(int gpuNum,
                                                              int rowsA,
                                                              int colsA,
                                                              int rowsB,
                                                              int colsB,
                                                              int ldA,
                                                              int ldB,
                                                              int ldC,
                                                              bool transposeA,
                                                              bool transposeB,
                                                              MatmulDataTypes dataTypes,
                                                              bool &kernelWillRunOnGpu) {
        int ldD = ldC;
        return getGemmWorkspaceSizeInBytes(
            gpuNum, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, ldD, transposeA, transposeB, false, dataTypes, kernelWillRunOnGpu);
    }

    void chooseOptimalGemmKernel(const int gpuNum,
                                 const int rowsA,
                                 const int colsA,
                                 const int rowsB,
                                 const int colsB,
                                 const int ldA,
                                 const int ldB,
                                 const int ldC,
                                 const int ldD,
                                 const bool transposeA,
                                 const bool transposeB,
                                 const bool transposeC,
                                 const DataType ABCDataType,
                                 const bool printResults = false);
    void chooseOptimalGemmKernel(const int gpuNum,
                                 const int rowsA,
                                 const int colsA,
                                 const int rowsB,
                                 const int colsB,
                                 const int ldA,
                                 const int ldB,
                                 const int ldC,
                                 const int ldD,
                                 const bool transposeA,
                                 const bool transposeB,
                                 const bool transposeC,
                                 const MatmulDataTypes dataTypes,
                                 const bool printResults = false,
                                 const CublasOperandAlignment alignment = {},
                                 const CublasOperandReuse reuse = {});
    void chooseOptimalGemmKernel(const int gpuNum,
                                 const int rowsA,
                                 const int colsA,
                                 const int rowsB,
                                 const int colsB,
                                 const int ldA,
                                 const int ldB,
                                 const int ldC,
                                 const int ldD,
                                 const bool transposeA,
                                 const bool transposeB,
                                 const bool transposeC,
                                 const MatmulDataTypes dataTypes,
                                 const Fp8MatmulScales fp8Scales,
                                 const bool printResults = false,
                                 const CublasOperandAlignment alignment = {},
                                 const CublasOperandReuse reuse = {});

    inline unsigned int getMatrixMultiplyWorkspaceSizeInBytes(int gpuNum,
                                                              int rowsA,
                                                              int colsA,
                                                              int rowsB,
                                                              int colsB,
                                                              bool transposeA,
                                                              bool transposeB,
                                                              DataType ABCDataType,
                                                              bool &kernelWillRunOnGpu) {
        int ldC = transposeB == false ? colsB : rowsB;
        return getMatrixMultiplyWorkspaceSizeInBytes(
            gpuNum, rowsA, colsA, rowsB, colsB, colsA, colsB, ldC, transposeA, transposeB, ABCDataType, kernelWillRunOnGpu);
    }

    inline unsigned int getMatrixMultiplyWorkspaceSizeInBytes(int gpuNum,
                                                              int rowsA,
                                                              int colsA,
                                                              int rowsB,
                                                              int colsB,
                                                              int ldA,
                                                              int ldB,
                                                              int ldC,
                                                              bool transposeA,
                                                              bool transposeB,
                                                              DataType ABCDataType,
                                                              bool &kernelWillRunOnGpu) {
        int ldD = ldC;  // They are the same memory
        return getGemmWorkspaceSizeInBytes(
            gpuNum, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, ldD, transposeA, transposeB, false, ABCDataType, kernelWillRunOnGpu);
    }

    // Materialize fresh descriptor-bearing execution state from an already-selected
    // immutable GEMM recipe. This never returns a globally cached CublasKernel.
    // FP8 scale pointers are passed when the kernel is launched; FP8 into FP32 needs the A and B scales there.
    CublasKernel materializeSelectedGemmKernel(int gpuNum,
                                     int rowsA,
                                     int colsA,
                                     int rowsB,
                                     int colsB,
                                     int ldA,
                                     int ldB,
                                     int ldC,
                                     int ldD,
                                     bool transposeA,
                                     bool transposeB,
                                     bool transposeC,
                                     MatmulDataTypes dataTypes,
                                     bool workspaceAllowed,
                                     CublasStridedBatchConfig batchConfig = CublasStridedBatchConfig::single(),
                                     CublasOperandAlignment alignment = {},
                                     CublasOperandReuse reuse = {});

    unsigned int getGemmWorkspaceSizeInBytes(int gpuNum,
                                             int rowsA,
                                             int colsA,
                                             int rowsB,
                                             int colsB,
                                             int ldA,
                                             int ldB,
                                             int ldC,
                                             int ldD,
                                             bool transposeA,
                                             bool transposeB,
                                             bool transposeC,
                                             DataType ABCDataType,
                                             bool &kernelWillRunOnGpu);

    unsigned int getGemmWorkspaceSizeInBytes(int gpuNum,
                                             int rowsA,
                                             int colsA,
                                             int rowsB,
                                             int colsB,
                                             int ldA,
                                             int ldB,
                                             int ldC,
                                             int ldD,
                                             bool transposeA,
                                             bool transposeB,
                                             bool transposeC,
                                             MatmulDataTypes dataTypes,
                                             bool &kernelWillRunOnGpu);

    unsigned int getGemmWorkspaceSizeInBytes(int gpuNum,
                                             int rowsA,
                                             int colsA,
                                             int rowsB,
                                             int colsB,
                                             int ldA,
                                             int ldB,
                                             int ldC,
                                             int ldD,
                                             bool transposeA,
                                             bool transposeB,
                                             bool transposeC,
                                             MatmulDataTypes dataTypes,
                                             Fp8MatmulScales fp8Scales,
                                             bool &kernelWillRunOnGpu);

    // getOptimalKernelTime(...) will give you the average time the kernel took when chooseOptimalMatrixMultiplyKernel was called for the
    // matrix multiply operation with those dimensions on that GPU. It is an error to call this for an operation where the
    // optimal kernel was not measured.
    //
    // This can be useful if you need to balance the execution time between multiple GPUs.
    double getOptimalKernelTime(std::string gpuType,
                                int rowsA,
                                int colsA,
                                int rowsB,
                                int colsB,
                                int ldA,
                                int ldB,
                                int ldC,
                                int ldD,
                                bool transposeA,
                                bool transposeB,
                                bool transposeC,
                                DataType ABCDataType,
                                bool workspaceAllowed);
    double getOptimalKernelTime(std::string gpuType,
                                int rowsA,
                                int colsA,
                                int rowsB,
                                int colsB,
                                int ldA,
                                int ldB,
                                int ldC,
                                int ldD,
                                bool transposeA,
                                bool transposeB,
                                bool transposeC,
                                MatmulDataTypes dataTypes,
                                bool workspaceAllowed);

    double getOptimalKernelTime(int gpuNum,
                                int rowsA,
                                int colsA,
                                int rowsB,
                                int colsB,
                                int ldA,
                                int ldB,
                                int ldC,
                                int ldD,
                                bool transposeA,
                                bool transposeB,
                                bool transposeC,
                                DataType ABCDataType,
                                bool workspaceAllowed);
    double getOptimalKernelTime(int gpuNum,
                                int rowsA,
                                int colsA,
                                int rowsB,
                                int colsB,
                                int ldA,
                                int ldB,
                                int ldC,
                                int ldD,
                                bool transposeA,
                                bool transposeB,
                                bool transposeC,
                                MatmulDataTypes dataTypes,
                                bool workspaceAllowed);

    // Test/diagnostic surface for the selection-only epilogue cache. Clearing
    // this repository must not invalidate any already materialized LtMatmulPlan.
    void clearLtMatmulAlgorithmSelectionCacheForTests();
    [[nodiscard]] size_t cachedLtMatmulAlgorithmSelectionCountForTests() const;
    [[nodiscard]] uint64_t ltMatmulAlgorithmSelectionHitCountForTests() const;
    [[nodiscard]] uint64_t ltMatmulAlgorithmSelectionMissCountForTests() const;
    [[nodiscard]] uint64_t ltMatmulAlgorithmSelectionTuneCountForTests() const;
    [[nodiscard]] uint64_t ltMatmulPlanBuildCountForTests() const;

    // Diagnostic surface for the ordinary measured GEMM selection cache.
    // Clearing it must not invalidate already stamped/local CublasKernel state.
    void clearOptimalKernelSelectionCacheForTests();

    // For a test that checks how far cuBLASLt's candidates read past their operands: eachCandidate, when set, is given
    // every candidate algorithm of a selection contest before the contest runs any (the test launches each on operands
    // of its own that end at unmapped memory); with stopAfterCandidates the contest then throws ContestStopped instead
    // of running (nothing is selected). Off by default.
    struct ContestDiagnostics {
        std::function<void(CublasKernel &)> eachCandidate;
        bool stopAfterCandidates = false;
    };
    struct ContestStopped : std::runtime_error {
        ContestStopped() : std::runtime_error("the selection contest was stopped after its candidates (diagnostics)") {}
    };
    static ContestDiagnostics &contestDiagnosticsForTests();
    [[nodiscard]] size_t cachedOptimalKernelSelectionCountForTests() const;

   private:
    LruCacheThreadSafe<CublasKernelRequirement, CublasKernelSelection> optimalKernelSelections;
    std::mutex mtx;

    static constexpr std::size_t MAX_KERNEL_CACHE_OCCUPANCY = 25000;
    CublasMatrixMultiply() : optimalKernelSelections(MAX_KERNEL_CACHE_OCCUPANCY) {}

    cudaDataType_t mapToCublasDataType(DataType dataType);
    std::optional<cublasComputeType_t> mapToCublasComputeType(DataType dataType);
    OperationType makeOperationType(MatmulDataTypes dataTypes);
    OperationType makeOperationType(DataType ABCDDataType);
    bool isSupportedMatmulDataTypes(MatmulDataTypes dataTypes);
    bool isSupportedSameDataTypeMatmul(DataType ABCDDataType);
    bool isFp8DataType(DataType dataType);
    bool isFp8Matmul(MatmulDataTypes dataTypes);
    bool hasRequiredExplicitFp8Scales(MatmulDataTypes dataTypes, Fp8MatmulScales fp8Scales);
    std::string unsupportedFp8ScaleConfigurationMessage(MatmulDataTypes dataTypes, Fp8MatmulScales fp8Scales, const std::string &context);
    void validateFp8MatmulScaleConfigurationOrThrow(MatmulDataTypes dataTypes, Fp8MatmulScales fp8Scales, const std::string &context);
    std::string unsupportedMatmulDataTypesMessage(MatmulDataTypes dataTypes, const std::string &context);
    void validateMatmulDataTypesOrThrow(MatmulDataTypes dataTypes, const std::string &context);
    std::string dataTypeToString(DataType dataType);
    std::string dataTypesToString(MatmulDataTypes dataTypes);

    bool chooseOptimalGemmKernel(int gpuNum,
                                 int rowsA,
                                 int colsA,
                                 int rowsB,
                                 int colsB,
                                 int ldA,
                                 int ldB,
                                 int ldC,
                                 int ldD,
                                 bool transposeA,
                                 bool transposeB,
                                 bool transposeC,
                                 MatmulDataTypes dataTypes,
                                 Fp8MatmulScales fp8Scales,
                                 bool allowWorkspaces,
                                 bool printResults,
                                 CublasStridedBatchConfig batchConfig = CublasStridedBatchConfig::single(),
                                 CublasOperandAlignment alignment = {},
                                 CublasOperandReuse reuse = {});

    uint32_t getReductionSupportMask(cublasLtMatmulAlgo_t algo);
    int getSwizzleMaxValue(cublasLtMatmulAlgo_t algo);
    int getCustomKernelOptionMaxValue(cublasLtMatmulAlgo_t algo);

   public:
    std::vector<CublasKernel> getHeuristicGemmKernels(const int32_t numChoices,
                                                      const int gpuNum,
                                                      const int32_t A_rows,
                                                      const int32_t A_cols,
                                                      const int32_t B_rows,
                                                      const int32_t B_cols,
                                                      const bool transposeA,
                                                      const bool transposeB,
                                                      const bool transposeC,
                                                      const int32_t ld_A,
                                                      const int32_t ld_B,
                                                      const int32_t ld_C,
                                                      const int32_t ld_D,
                                                      // When set to 0, no workspace allowed:
                                                      const uint64_t maxWorkspaceSize,
                                                      // When set to 0.0f, any number of waves allowed:
                                                      const float maxWaves,
                                                      const MatmulDataTypes dataTypes,
                                                      const Fp8MatmulScales fp8Scales,
                                                      const CublasStridedBatchConfig batchConfig = CublasStridedBatchConfig::single(),
                                                      const CublasOperandAlignment alignment = {});

   private:
    inline std::vector<CublasKernel> getHeuristicMatrixMultiplyKernels(int numChoices,
                                                                       int gpuNum,
                                                                       int rowsA,
                                                                       int colsA,
                                                                       int rowsB,
                                                                       int colsB,
                                                                       bool transposeA,
                                                                       bool transposeB,
                                                                       // When set to 0, no workspace allowed:
                                                                       const uint64_t maxWorkspaceSize,
                                                                       // When set to 0.0f, any number of waves allowed:
                                                                       const float maxWaves,
                                                                       DataType ABCDataType) {
        int32_t colsC = (transposeB == false ? colsB : rowsB);
        return getHeuristicGemmKernels(numChoices,
                                       gpuNum,
                                       rowsA,
                                       colsA,
                                       rowsB,
                                       colsB,
                                       transposeA,
                                       transposeB,
                                       false,
                                       colsA,
                                       colsB,
                                       colsC,
                                       colsC,
                                       maxWorkspaceSize,
                                       maxWaves,
                                       MatmulDataTypes::same(ABCDataType),
                                       Fp8MatmulScales::none());
    }
};

}  // namespace ThorImplementation
