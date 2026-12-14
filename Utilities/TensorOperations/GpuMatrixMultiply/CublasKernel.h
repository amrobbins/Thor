#pragma once

#include <optional>
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "DeepLearning/Implementation/Tensor/TensorSpan.h"
#include "Utilities/Common/AcceleratorBackendCachePolicy.h"
#include "Utilities/Common/SharedOwnership.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasKernelOptions.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasKernelRequirement.h"

#include <cublasLt.h>
#include <cuda.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace ThorImplementation {

enum class CublasScalarPointerMode { Host, Device };

class CublasKernel final : public AcceleratorBackendLocalExecutionStateTag {
   private:
    struct State {
        State(CublasKernelRequirement requirement, CublasKernelOptions options, std::string gpuType)
            : cublasKernelRequirement(std::move(requirement)), cublasKernelOptions(options), gpuType(std::move(gpuType)) {}

        ~State() noexcept {
            auto destroyMatmulDesc = [](const char *operation, cublasLtMatmulDesc_t desc) noexcept {
                if (desc == nullptr)
                    return;
                SharedOwnership::cleanupNoThrow("CublasKernel", operation, [&]() {
                    THOR_THROW_IF_FALSE(cublasLtMatmulDescDestroy(desc) == CUBLAS_STATUS_SUCCESS);
                });
            };
            auto destroyMatrixLayout = [](const char *operation, cublasLtMatrixLayout_t desc) noexcept {
                if (desc == nullptr)
                    return;
                SharedOwnership::cleanupNoThrow("CublasKernel", operation, [&]() {
                    THOR_THROW_IF_FALSE(cublasLtMatrixLayoutDestroy(desc) == CUBLAS_STATUS_SUCCESS);
                });
            };

            destroyMatmulDesc("destroy host-pointer matmul descriptor", operationDescHost);
            destroyMatmulDesc("destroy device-pointer matmul descriptor", operationDescDevice);
            destroyMatrixLayout("destroy A matrix layout", ADesc);
            destroyMatrixLayout("destroy B matrix layout", BDesc);
            destroyMatrixLayout("destroy C matrix layout", CDesc);
            destroyMatrixLayout("destroy D matrix layout", DDesc);
        }

        CublasKernelRequirement cublasKernelRequirement;
        CublasKernelOptions cublasKernelOptions;
        // The operand pointer alignment the chosen algorithm needs (CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_*).
        CublasOperandAlignment algorithmAlignment;

        cublasLtMatmulDesc_t operationDescHost = nullptr;
        cublasLtMatmulDesc_t operationDescDevice = nullptr;
        cublasLtMatrixLayout_t ADesc = nullptr;
        cublasLtMatrixLayout_t BDesc = nullptr;
        cublasLtMatrixLayout_t CDesc = nullptr;
        cublasLtMatrixLayout_t DDesc = nullptr;

        std::string gpuType;
    };

   public:
    CublasKernel() = default;

    CublasKernel(CublasKernelRequirement cublasKernelRequirement, CublasKernelOptions cublasKernelOptions, std::string gpuType) {
        construct(cublasKernelRequirement, cublasKernelOptions, gpuType);
    }

    CublasKernel(CublasKernelRequirement cublasKernelRequirement, const CublasKernelSelection &selection, std::string gpuType) {
        construct(std::move(cublasKernelRequirement), selection.makeKernelOptions(), std::move(gpuType));
        state->cublasKernelOptions.runStats.runCount = selection.measuredRunCount;
        state->cublasKernelOptions.runStats.totalExecutionTimeMilliseconds = selection.measuredTotalExecutionTimeMilliseconds;
    }

    CublasKernel(const CublasKernel &other) = delete;
    CublasKernel(CublasKernel &&other) noexcept = default;

    CublasKernel &operator=(const CublasKernel &other) = delete;
    CublasKernel &operator=(CublasKernel &&other) noexcept = default;

    virtual ~CublasKernel() = default;

    // Placement-time diagnostic used by the accelerator backend ownership gate.
    // Runtime launch paths never increment this counter.
    [[nodiscard]] static uint64_t materializationCountForTests() noexcept {
        return materializationCount.load(std::memory_order_relaxed);
    }


    void setErrorFlag() {
        THOR_THROW_IF_FALSE(!uninitialized());
        state->cublasKernelOptions.runStats.errorFlag = true;
    }

    bool getErrorFlag() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        return state->cublasKernelOptions.runStats.errorFlag;
    }

    void recordRun(double executionTimeOfRun) { state->cublasKernelOptions.runStats.recordRun(executionTimeOfRun); }

    double getAverageRunTimeMilliseconds() const { return state->cublasKernelOptions.runStats.getAverageRunTimeMilliseconds(); }

    int getMeasuredRunCount() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        return state->cublasKernelOptions.runStats.runCount;
    }

    int getAlgorithmId() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        return state->cublasKernelOptions.algorithmId;
    }

    void stashRunStats() { state->cublasKernelOptions.runStats.stashRunStats(); }

    void unstashRunStats() { state->cublasKernelOptions.runStats.unstashRunStats(); }

    cublasLtMatmulDesc_t getOperationDesc(CublasScalarPointerMode pointerMode = CublasScalarPointerMode::Host) {
        THOR_THROW_IF_FALSE(!uninitialized());
        return (pointerMode == CublasScalarPointerMode::Device) ? state->operationDescDevice : state->operationDescHost;
    }

    cublasLtMatrixLayout_t getADesc() {
        THOR_THROW_IF_FALSE(!uninitialized());
        return state->ADesc;
    }

    cublasLtMatrixLayout_t getBDesc() {
        THOR_THROW_IF_FALSE(!uninitialized());
        return state->BDesc;
    }

    cublasLtMatrixLayout_t getCDesc() {
        THOR_THROW_IF_FALSE(!uninitialized());
        return state->CDesc;
    }

    cublasLtMatrixLayout_t getDDesc() {
        THOR_THROW_IF_FALSE(!uninitialized());
        return state->DDesc;
    }

    float getWavesCount(int gpuNum) const {
        THOR_THROW_IF_FALSE(!uninitialized());

        return state->cublasKernelOptions.wavesCount;
    }

    static inline bool executionTimeComparison(CublasKernel &lhs, CublasKernel &rhs) {
        THOR_THROW_IF_FALSE(!lhs.uninitialized());
        THOR_THROW_IF_FALSE(!rhs.uninitialized());
        return lhs.state->cublasKernelOptions.runStats < rhs.state->cublasKernelOptions.runStats;
    }

    void executeKernel(Tensor A,
                       Tensor B,
                       Tensor C,
                       Tensor D,
                       std::optional<Tensor> workspace,
                       const float *alpha,
                       const float *beta,
                       Stream stream,
                       CublasScalarPointerMode pointerMode = CublasScalarPointerMode::Host,
                       CublasFp8MatmulScales fp8Scales = CublasFp8MatmulScales::none()) {
        executeKernel(A,
                      B,
                      C,
                      D,
                      A.getDescriptor().getDimensions()[1],
                      B.getDescriptor().getDimensions()[1],
                      C.getDescriptor().getDimensions()[1],
                      D.getDescriptor().getDimensions()[1],
                      workspace,
                      alpha,
                      beta,
                      stream,
                      pointerMode,
                      fp8Scales);
    }

    // The alignment the operands' base pointers actually have (see CublasOperandAlignment). An operand is a whole
    // tensor or, for one group of a grouped matmul, the span of the tensor that group addresses.
    static CublasOperandAlignment operandAlignmentOf(const TensorSpan &A, const TensorSpan &B, const TensorSpan &C, const TensorSpan &D) {
        auto alignmentOf = [](const TensorSpan &operand) { return CublasOperandAlignment::of(reinterpret_cast<uintptr_t>(operand.address())); };
        return CublasOperandAlignment{alignmentOf(A), alignmentOf(B), alignmentOf(C), alignmentOf(D)};
    }

    // The operand pointer alignment the chosen algorithm needs. Never more than the alignment it was
    // selected for (kernelRequirement.alignment), since cuBLASLt only returns algorithms that fit it.
    const CublasOperandAlignment &getAlgorithmAlignment() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        return state->algorithmAlignment;
    }

    // Throws unless the operands are as aligned as the chosen algorithm needs. Nothing checks this
    // at launch: cuBLASLt trusts the pointers, and a misaligned one reads or writes the wrong bytes.
    void requireOperandAlignment(const TensorSpan &A, const TensorSpan &B, const TensorSpan &C, const TensorSpan &D) const {
        THOR_THROW_IF_FALSE(!uninitialized());
        requireCublasOperandAlignment(state->algorithmAlignment,
                                      operandAlignmentOf(A, B, C, D),
                                      "cuBLASLt algorithm " + std::to_string(state->cublasKernelOptions.algorithmId));
    }

    void executeKernel(Tensor A,
                       Tensor B,
                       Tensor C,
                       Tensor D,
                       size_t ldA,
                       size_t ldB,
                       size_t ldC,
                       size_t ldD,
                       std::optional<Tensor> workspace,
                       const float *alpha,
                       const float *beta,
                       Stream stream,
                       CublasScalarPointerMode pointerMode = CublasScalarPointerMode::Host,
                       CublasFp8MatmulScales fp8Scales = CublasFp8MatmulScales::none()) {
        THOR_THROW_IF_FALSE(!uninitialized());

        uint64_t rowsC = state->cublasKernelRequirement.kernelRequirement.transposeA == false ? state->cublasKernelRequirement.kernelRequirement.rowsA
                                                                                        : state->cublasKernelRequirement.kernelRequirement.colsA;

        // Check that everything matches up
        std::vector<unsigned long> ADimensions = A.getDescriptor().getDimensions();
        THOR_THROW_IF_FALSE(ADimensions.size() == 2);
        THOR_THROW_IF_FALSE(ADimensions[0] == (uint64_t)state->cublasKernelRequirement.kernelRequirement.rowsA);
        THOR_THROW_IF_FALSE(ADimensions[1] == ldA);
        THOR_THROW_IF_FALSE(mapTensorDataTypeToCublasDataType(A.getDescriptor().getDataType()) ==
                            state->cublasKernelRequirement.operationType.ADataType);

        std::vector<unsigned long> BDimensions = B.getDescriptor().getDimensions();
        THOR_THROW_IF_FALSE(BDimensions.size() == 2);
        THOR_THROW_IF_FALSE(BDimensions[0] == (uint64_t)state->cublasKernelRequirement.kernelRequirement.rowsB);
        THOR_THROW_IF_FALSE(BDimensions[1] == ldB);
        THOR_THROW_IF_FALSE(mapTensorDataTypeToCublasDataType(B.getDescriptor().getDataType()) ==
                            state->cublasKernelRequirement.operationType.BDataType);

        std::vector<unsigned long> CDimensions = C.getDescriptor().getDimensions();
        THOR_THROW_IF_FALSE(CDimensions.size() == 2);
        THOR_THROW_IF_FALSE(CDimensions[0] == rowsC);
        THOR_THROW_IF_FALSE(CDimensions[1] == ldC);
        THOR_THROW_IF_FALSE(mapTensorDataTypeToCublasDataType(C.getDescriptor().getDataType()) ==
                            state->cublasKernelRequirement.operationType.CDataType);

        std::vector<unsigned long> DDimensions = D.getDescriptor().getDimensions();
        THOR_THROW_IF_FALSE(DDimensions.size() == 2);
        THOR_THROW_IF_FALSE(DDimensions[0] == rowsC);
        THOR_THROW_IF_FALSE(DDimensions[1] == ldD);
        THOR_THROW_IF_FALSE(mapTensorDataTypeToCublasDataType(D.getDescriptor().getDataType()) ==
                            state->cublasKernelRequirement.operationType.DDataType);

        // cuBLASLt computes D in place over C (C == D), but D must not overlap A or B: they are read while it is written.
        THOR_THROW_IF_FALSE(!bytesOverlap(A, D));
        THOR_THROW_IF_FALSE(!bytesOverlap(B, D));
        requireOperandAlignment(A, B, C, D);

        THOR_THROW_IF_FALSE(runWithoutChecks(A, B, C, D, workspace, alpha, beta, stream, pointerMode, fp8Scales) == CUBLAS_STATUS_SUCCESS);
    }

    static bool bytesOverlap(const Tensor &x, const Tensor &y) {
        const char *xBegin = static_cast<const char *>(x.getMemPtr());
        const char *yBegin = static_cast<const char *>(y.getMemPtr());
        return xBegin < yBegin + y.getArraySizeInBytes() && yBegin < xBegin + x.getArraySizeInBytes();
    }

    inline cublasStatus_t launchUncheckedPrevalidated(const TensorSpan &A,
                                                       const TensorSpan &B,
                                                       const TensorSpan &C,
                                                       const TensorSpan &D,
                                                       std::optional<Tensor> workspace,
                                                       const float *alpha,
                                                       const float *beta,
                                                       Stream stream,
                                                       CublasScalarPointerMode pointerMode = CublasScalarPointerMode::Host,
                                                       CublasFp8MatmulScales fp8Scales = CublasFp8MatmulScales::none()) {
        THOR_THROW_IF_FALSE(!uninitialized());
        ScopedGpu scopedGpu(stream.getGpuNum());

        // The stamped expression path has already validated tensor shape/dtype and workspace capacity in the
        // build/stamp phase.  Keep the common FP16/FP32/BF16 launch path as close to submit-only as possible:
        // no descriptor/dimension validation, no workspace-size recomputation, and no descriptor mutation.
        // FP8 still needs the older path for per-launch scale pointers.
        if (usesFp8ColumnMajorLtPath() || fp8Scales.hasAnyScalePointer()) {
            return runWithoutChecks(A, B, C, D, workspace, alpha, beta, stream, pointerMode, fp8Scales);
        }

        void *ltWorkspace = state->cublasKernelOptions.workspaceSizeInBytes > 0 ? workspace.value().getMemPtr() : nullptr;

        return cublasLtMatmul(stream.getCublasLtHandleUnchecked(),
                              getOperationDesc(pointerMode),
                              alpha,
                              A.address(),
                              state->ADesc,
                              B.address(),
                              state->BDesc,
                              beta,
                              C.address(),
                              state->CDesc,
                              D.address(),
                              state->DDesc,
                              &state->cublasKernelOptions.algorithm,
                              ltWorkspace,
                              state->cublasKernelOptions.workspaceSizeInBytes,
                              stream);
    }

    inline cublasStatus_t runWithoutChecks(const TensorSpan &A,
                                           const TensorSpan &B,
                                           const TensorSpan &C,
                                           const TensorSpan &D,
                                           std::optional<Tensor> workspace,
                                           const float *alpha,
                                           const float *beta,
                                           Stream stream,
                                           CublasScalarPointerMode pointerMode = CublasScalarPointerMode::Host,
                                           CublasFp8MatmulScales fp8Scales = CublasFp8MatmulScales::none()) {
        THOR_THROW_IF_FALSE(!uninitialized());
        ScopedGpu scopedGpu(stream.getGpuNum());

        const size_t requiredWorkspaceSize = getWorkspaceSizeInBytes(stream.getGpuNum(), fp8Scales);

        if (requiredWorkspaceSize > 0 && !workspace.has_value()) {
            throw std::runtime_error("CublasKernel::runWithoutChecks requires a workspace tensor for this cuBLASLt kernel.");
        }
        if (workspace.has_value()) {
            THOR_THROW_IF_FALSE(workspace.value().getDescriptor().getArraySizeInBytes() >= requiredWorkspaceSize);
        }

        cublasLtMatmulDesc_t operationDesc = getOperationDesc(pointerMode);
        configureTensorwideFp8Scales(operationDesc, fp8Scales);

        const void *ltA = A.address();
        const void *ltB = B.address();
        const size_t ltWorkspaceSizeInBytes = state->cublasKernelOptions.workspaceSizeInBytes;
        void *ltWorkspace = ltWorkspaceSizeInBytes > 0 ? workspace.value().getMemPtr() : nullptr;

        if (usesFp8ColumnMajorLtPath()) {
            validateFp8GemmShapeOrThrow("CublasKernel::runWithoutChecks");
            requireFp8InputScalesForFp32Output(fp8Scales);
            // FP8 runs column-major, D^T = op(B)^T * op(A)^T: cuBLASLt's first operand is external B and its second is
            // external A, each read as stored, so the row-major contract D = alpha * op(A) * op(B) + beta * C holds.
            ltA = B.address();
            ltB = A.address();
        }

        cublasStatus_t cublasStatus;
        cublasStatus = cublasLtMatmul(stream.getCublasLtHandleUnchecked(),
                                      operationDesc,
                                      alpha,
                                      ltA,
                                      state->ADesc,
                                      ltB,
                                      state->BDesc,
                                      beta,
                                      C.address(),
                                      state->CDesc,
                                      D.address(),
                                      state->DDesc,
                                      &state->cublasKernelOptions.algorithm,
                                      ltWorkspace,
                                      ltWorkspaceSizeInBytes,
                                      stream);
        return cublasStatus;
    }

    std::string toString(int gpuNum) {
        THOR_THROW_IF_FALSE(!uninitialized());

        std::string description;
        description += "AlgoId " + std::to_string(state->cublasKernelOptions.algorithmId);

        // CUDA/cuBLASLt may add new tile enum values before Thor's debug-name map
        // is updated.  This string is used for diagnostics and kernel-contest
        // printing, so it must never turn an otherwise valid kernel into a
        // runtime failure.  Preserve the friendly name when known and fall back
        // to the numeric enum value when it is not.
        const auto tileName = tileEnumToString.find(state->cublasKernelOptions.tileSize);
        if (tileName != tileEnumToString.end()) {
            description += " " + tileName->second;
        } else {
            description += " CUBLASLT_MATMUL_TILE_UNKNOWN(" + std::to_string(static_cast<int>(state->cublasKernelOptions.tileSize)) + ")";
        }

        description += " error: " + std::to_string(state->cublasKernelOptions.runStats.errorFlag);
        description += " waves: " + std::to_string(getWavesCount(gpuNum));
        description += " splitK: " + std::to_string(state->cublasKernelOptions.splitK);
        description += " reductionFlag: " + std::to_string(state->cublasKernelOptions.reductionFlag);
        description += " swizzleType: " + std::to_string(state->cublasKernelOptions.swizzleType);
        description += " customOption: " + std::to_string(state->cublasKernelOptions.customOptionValue);
        description += " stagesId: " + std::to_string(state->cublasKernelOptions.stagesId);
        description += " innerShapeId: " + std::to_string(state->cublasKernelOptions.innerShapeId);
        description += " clusterShapeId: " + std::to_string(state->cublasKernelOptions.clusterShapeId);
        int workspaceSize = getWorkspaceSizeInBytes(gpuNum);
        description += " workspace: " + std::to_string(workspaceSize);

        if (state->cublasKernelOptions.runStats.runCount > 0) {
            double timePerKernelMs = state->cublasKernelOptions.runStats.getAverageRunTimeMilliseconds();
            std::string timePerKernelMsString = std::to_string(timePerKernelMs);

            int finalRowsA = state->cublasKernelRequirement.kernelRequirement.transposeA == false
                                 ? state->cublasKernelRequirement.kernelRequirement.rowsA
                                 : state->cublasKernelRequirement.kernelRequirement.colsA;
            int finalColsA = state->cublasKernelRequirement.kernelRequirement.transposeA == false
                                 ? state->cublasKernelRequirement.kernelRequirement.colsA
                                 : state->cublasKernelRequirement.kernelRequirement.rowsA;
            int finalColsB = state->cublasKernelRequirement.kernelRequirement.transposeB == false
                                 ? state->cublasKernelRequirement.kernelRequirement.colsB
                                 : state->cublasKernelRequirement.kernelRequirement.rowsB;
            double TFLOPS =
                (2.0 * finalRowsA * finalColsA * finalColsB * state->cublasKernelRequirement.kernelRequirement.batchConfig.batchCount) /
                (timePerKernelMs * 1.0e9);
            std::string TFLOPSString = std::to_string(TFLOPS);

            description += " kernelTime: " + timePerKernelMsString + "ms";
            description += " TFLOPS: " + TFLOPSString + "\n";
        }

        return description;
    }

    unsigned long getWorkspaceSizeInBytes(int gpuNum,
                                          bool &kernelWillRunOnGpu,
                                          CublasFp8MatmulScales fp8Scales = CublasFp8MatmulScales::none()) const {
        (void)gpuNum;
        (void)fp8Scales;
        THOR_THROW_IF_FALSE(!uninitialized());
        kernelWillRunOnGpu = true;
        return totalWorkspaceSizeInBytes();
    }

    unsigned long getWorkspaceSizeInBytes(int gpuNum,
                                          CublasFp8MatmulScales fp8Scales = CublasFp8MatmulScales::none()) const {
        bool kernelWillRunOnGpu = false;
        unsigned long workspaceSize = getWorkspaceSizeInBytes(gpuNum, kernelWillRunOnGpu, fp8Scales);
        THOR_THROW_IF_FALSE(kernelWillRunOnGpu);
        return workspaceSize;
    }

    bool validateAlgorithmForBuild(cublasLtHandle_t ltHandle,
                                   CublasFp8MatmulScales fp8Scales = CublasFp8MatmulScales::none()) {
        THOR_THROW_IF_FALSE(!uninitialized());

        cublasLtMatmulHeuristicResult_t result;
        cublasLtMatmulDesc_t operationDesc = getOperationDesc(CublasScalarPointerMode::Host);
        configureTensorwideFp8Scales(operationDesc, fp8Scales);

        cublasStatus_t cublasStatus = cublasLtMatmulAlgoCheck(ltHandle,
                                                              operationDesc,
                                                              state->ADesc,
                                                              state->BDesc,
                                                              state->CDesc,
                                                              state->DDesc,
                                                              &state->cublasKernelOptions.algorithm,
                                                              &result);
        return cublasStatus == CUBLAS_STATUS_SUCCESS;
    }

    CublasKernelRequirement getCublasKernelRequirement() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        return state->cublasKernelRequirement;
    }

    CublasKernelOptions getCublasKernelOptions() {
        THOR_THROW_IF_FALSE(!uninitialized());
        return state->cublasKernelOptions;
    }

    [[nodiscard]] CublasKernelSelection getSelectionRecipe() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        THOR_THROW_IF_FALSE(!state->cublasKernelOptions.runStats.errorFlag);
        CublasKernelSelection selection;
        selection.algorithm = state->cublasKernelOptions.algorithm;
        selection.algorithmId = state->cublasKernelOptions.algorithmId;
        selection.tileSize = state->cublasKernelOptions.tileSize;
        selection.splitK = state->cublasKernelOptions.splitK;
        selection.reductionFlag = state->cublasKernelOptions.reductionFlag;
        selection.swizzleType = state->cublasKernelOptions.swizzleType;
        selection.customOptionValue = state->cublasKernelOptions.customOptionValue;
        selection.stagesId = state->cublasKernelOptions.stagesId;
        selection.innerShapeId = state->cublasKernelOptions.innerShapeId;
        selection.clusterShapeId = state->cublasKernelOptions.clusterShapeId;
        selection.workspaceSizeInBytes = state->cublasKernelOptions.workspaceSizeInBytes;
        selection.wavesCount = state->cublasKernelOptions.wavesCount;
        selection.measuredRunCount = state->cublasKernelOptions.runStats.runCount;
        selection.measuredTotalExecutionTimeMilliseconds = state->cublasKernelOptions.runStats.totalExecutionTimeMilliseconds;
        return selection;
    }

    [[nodiscard]] uintptr_t executionStateId() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        return reinterpret_cast<uintptr_t>(state.get());
    }

    cublasLtMatmulAlgo_t getAlgorithm(int gpuNum) {
        (void)gpuNum;
        THOR_THROW_IF_FALSE(!uninitialized());
        return state->cublasKernelOptions.algorithm;
    }

   private:
    inline static std::atomic<uint64_t> materializationCount{0};

    std::unique_ptr<State> state;

    static cudaDataType_t mapTensorDataTypeToCublasDataType(DataType dataType) {
        switch (dataType) {
            case DataType::FP32:
                return CUDA_R_32F;
            case DataType::BF16:
                return CUDA_R_16BF;
            case DataType::FP16:
                return CUDA_R_16F;
            case DataType::FP8_E4M3:
                return CUDA_R_8F_E4M3;
            case DataType::FP8_E5M2:
                return CUDA_R_8F_E5M2;
            case DataType::INT8:
                return CUDA_R_8I;
            default:
                THOR_UNREACHABLE();
                return CUDA_R_32F;
        }
    }

    static std::map<cublasLtMatmulTile_t, std::string> tileEnumToString;

    static void setTensorwideFp8ScaleMode(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attribute) {
        const cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
        cublasStatus_t cublasStatus = cublasLtMatmulDescSetAttribute(desc, attribute, &scaleMode, sizeof(scaleMode));
        THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
    }

    static void setFp8ScalePointerIfPresent(cublasLtMatmulDesc_t desc,
                                            cublasLtMatmulDescAttributes_t attribute,
                                            const float *scaleDevicePointer) {
        if (scaleDevicePointer != nullptr) {
            cublasStatus_t cublasStatus = cublasLtMatmulDescSetAttribute(desc, attribute, &scaleDevicePointer, sizeof(scaleDevicePointer));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
        }
    }

    static void setFp8AmaxPointerIfPresent(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attribute, float *amaxDevicePointer) {
        if (amaxDevicePointer != nullptr) {
            cublasStatus_t cublasStatus = cublasLtMatmulDescSetAttribute(desc, attribute, &amaxDevicePointer, sizeof(amaxDevicePointer));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
        }
    }

    bool usesFp8ColumnMajorLtPath() const { return isCublasLtFp8OperationType(state->cublasKernelRequirement.operationType); }

    cudaDataType_t getLtADescDataType() const {
        return usesFp8ColumnMajorLtPath() ? state->cublasKernelRequirement.operationType.BDataType
                                          : state->cublasKernelRequirement.operationType.ADataType;
    }

    cudaDataType_t getLtBDescDataType() const {
        return usesFp8ColumnMajorLtPath() ? state->cublasKernelRequirement.operationType.ADataType
                                          : state->cublasKernelRequirement.operationType.BDataType;
    }

    CublasFp8MatmulScales getLtFp8Scales(CublasFp8MatmulScales fp8Scales) const {
        if (!usesFp8ColumnMajorLtPath()) {
            return fp8Scales;
        }
        return CublasFp8MatmulScales::tensorwide(fp8Scales.BScaleDevicePointer,
                                                 fp8Scales.AScaleDevicePointer,
                                                 fp8Scales.CScaleDevicePointer,
                                                 fp8Scales.DScaleDevicePointer,
                                                 fp8Scales.DAmaxDevicePointer);
    }

    // cuBLASLt 13.10 runs FP8 in every layout and with padded leading dimensions (thor_library_support_probe). It has
    // no FP8 algorithm for an odd K, nor for an odd N (cuBLASLt's M), even with its rows padded back to 16 bytes.
    void validateFp8GemmShapeOrThrow(const std::string &context) const {
        if (!usesFp8ColumnMajorLtPath()) {
            return;
        }
        const KernelRequirement &kr = state->cublasKernelRequirement.kernelRequirement;
        const int k = kr.transposeA ? kr.rowsA : kr.colsA;
        const int n = kr.transposeB ? kr.rowsB : kr.colsB;
        if ((n % 2) != 0) {
            throw std::runtime_error(context + " FP8 cuBLASLt GEMM requires even N.");
        }
        if ((k % 2) != 0) {
            throw std::runtime_error(context + " FP8 cuBLASLt GEMM requires even K.");
        }
    }

    // FP8 inputs into an FP32 C and D run only with explicit tensorwide A and B scales, as chooseOptimalGemmKernel selects them.
    void requireFp8InputScalesForFp32Output(CublasFp8MatmulScales fp8Scales) const {
        const OperationType &operationType = state->cublasKernelRequirement.operationType;
        if (operationType.CDataType != CUDA_R_32F || operationType.DDataType != CUDA_R_32F) {
            return;
        }
        if (fp8Scales.hasAScale() && fp8Scales.hasBScale()) {
            return;
        }
        throw std::invalid_argument(
            "CublasKernel: an FP8-input GEMM into FP32 C and D needs explicit tensorwide A_SCALE_POINTER and B_SCALE_POINTER.");
    }

    size_t totalWorkspaceSizeInBytes() const { return static_cast<size_t>(state->cublasKernelOptions.workspaceSizeInBytes); }

    void configureTensorwideFp8Scales(cublasLtMatmulDesc_t desc, CublasFp8MatmulScales fp8Scales) {
        const OperationType &operationType = state->cublasKernelRequirement.operationType;
        const cudaDataType_t ltADataType = getLtADescDataType();
        const cudaDataType_t ltBDataType = getLtBDescDataType();
        const CublasFp8MatmulScales ltFp8Scales = getLtFp8Scales(fp8Scales);

        if (!ltFp8Scales.hasAnyScalePointer() && !isCublasLtFp8CudaType(ltADataType) && !isCublasLtFp8CudaType(ltBDataType) &&
            !isCublasLtFp8CudaType(operationType.CDataType) && !isCublasLtFp8CudaType(operationType.DDataType)) {
            return;
        }

        if (isCublasLtFp8CudaType(ltADataType)) {
            setTensorwideFp8ScaleMode(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE);
        }
        if (isCublasLtFp8CudaType(ltBDataType)) {
            setTensorwideFp8ScaleMode(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE);
        }
        if (isCublasLtFp8CudaType(operationType.CDataType) || ltFp8Scales.hasCScale()) {
            setTensorwideFp8ScaleMode(desc, CUBLASLT_MATMUL_DESC_C_SCALE_MODE);
        }
        if (isCublasLtFp8CudaType(operationType.DDataType)) {
            setTensorwideFp8ScaleMode(desc, CUBLASLT_MATMUL_DESC_D_SCALE_MODE);
        }

        setFp8ScalePointerIfPresent(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, ltFp8Scales.AScaleDevicePointer);
        setFp8ScalePointerIfPresent(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, ltFp8Scales.BScaleDevicePointer);
        setFp8ScalePointerIfPresent(desc, CUBLASLT_MATMUL_DESC_C_SCALE_POINTER, ltFp8Scales.CScaleDevicePointer);

        if (isCublasLtFp8CudaType(operationType.DDataType)) {
            setFp8ScalePointerIfPresent(desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, ltFp8Scales.DScaleDevicePointer);
            setFp8AmaxPointerIfPresent(desc, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, ltFp8Scales.DAmaxDevicePointer);
        }
    }

    void allocateCublasResources() {
        THOR_THROW_IF_FALSE(!uninitialized());

        cublasStatus_t cublasStatus;

        auto createOperationDesc = [&](cublasLtPointerMode_t pointerMode, cublasLtMatmulDesc_t *desc) {
            cublasStatus = cublasLtMatmulDescCreate(
                desc, state->cublasKernelRequirement.operationType.computeDataType, state->cublasKernelRequirement.operationType.scaleDataType);
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            const cublasLtMatmulDescAttributes_t pointerModeAttribute = CUBLASLT_MATMUL_DESC_POINTER_MODE;
            cublasStatus = cublasLtMatmulDescSetAttribute(*desc, pointerModeAttribute, &pointerMode, sizeof(pointerMode));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);

            if (usesFp8ColumnMajorLtPath()) {
                // FP8 runs column-major: CublasKernel keeps Thor's external row-major API by making cuBLASLt compute
                // D^T = op(B)^T * op(A)^T, its first operand B's storage and its second A's, each read as stored.
                const KernelRequirement &kr = state->cublasKernelRequirement.kernelRequirement;
                const cublasOperation_t first = kr.transposeB ? CUBLAS_OP_T : CUBLAS_OP_N;
                const cublasOperation_t second = kr.transposeA ? CUBLAS_OP_T : CUBLAS_OP_N;
                cublasStatus = cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_TRANSA, &first, sizeof(first));
                THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
                cublasStatus = cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_TRANSB, &second, sizeof(second));
                THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
                return;
            }

            if (state->cublasKernelRequirement.kernelRequirement.transposeA) {
                cublasOperation_t transpose = CUBLAS_OP_T;
                cublasStatus = cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose));
                THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            }
            if (state->cublasKernelRequirement.kernelRequirement.transposeB) {
                cublasOperation_t transpose = CUBLAS_OP_T;
                cublasStatus = cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_TRANSB, &transpose, sizeof(transpose));
                THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            }
            if (state->cublasKernelRequirement.kernelRequirement.transposeC) {
                cublasOperation_t transpose = CUBLAS_OP_T;
                cublasStatus = cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_TRANSC, &transpose, sizeof(transpose));
                THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            }
        };

        createOperationDesc(CUBLASLT_POINTER_MODE_HOST, &state->operationDescHost);
        createOperationDesc(CUBLASLT_POINTER_MODE_DEVICE, &state->operationDescDevice);

        int64_t ld;

        const CublasStridedBatchConfig &batchConfig = state->cublasKernelRequirement.kernelRequirement.batchConfig;
        auto configureStridedBatch = [&](cublasLtMatrixLayout_t desc, int64_t strideElements) {
            if (!batchConfig.isBatched()) {
                return;
            }
            const int32_t batchCount = batchConfig.batchCount;
            const cublasLtBatchMode_t batchMode = CUBLASLT_BATCH_MODE_STRIDED;
            cublasStatus = cublasLtMatrixLayoutSetAttribute(
                desc, CUBLASLT_MATRIX_LAYOUT_BATCH_MODE, &batchMode, sizeof(batchMode));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            cublasStatus = cublasLtMatrixLayoutSetAttribute(
                desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount, sizeof(batchCount));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            cublasStatus = cublasLtMatrixLayoutSetAttribute(
                desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideElements, sizeof(strideElements));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
        };

        if (usesFp8ColumnMajorLtPath()) {
            const KernelRequirement &kr = state->cublasKernelRequirement.kernelRequirement;
            const cublasLtOrder_t columnMajorOrder = CUBLASLT_ORDER_COL;

            // cuBLASLt's first operand is B's row-major [rowsB, colsB] storage, read column-major as [colsB, rowsB].
            const int internalALd = kr.ldB;

            cublasStatus = cublasLtMatrixLayoutCreate(&state->ADesc, getLtADescDataType(), kr.colsB, kr.rowsB, internalALd);
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            cublasStatus =
                cublasLtMatrixLayoutSetAttribute(state->ADesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &columnMajorOrder, sizeof(columnMajorOrder));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            ld = internalALd;
            cublasStatus = cublasLtMatrixLayoutSetAttribute(state->ADesc, CUBLASLT_MATRIX_LAYOUT_LD, &ld, sizeof(ld));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);

            // Its second operand is A's row-major [rowsA, colsA] storage, read column-major as [colsA, rowsA].
            const int internalBLd = kr.ldA;

            cublasStatus = cublasLtMatrixLayoutCreate(&state->BDesc, getLtBDescDataType(), kr.colsA, kr.rowsA, internalBLd);
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            cublasStatus =
                cublasLtMatrixLayoutSetAttribute(state->BDesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &columnMajorOrder, sizeof(columnMajorOrder));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            ld = internalBLd;
            cublasStatus = cublasLtMatrixLayoutSetAttribute(state->BDesc, CUBLASLT_MATRIX_LAYOUT_LD, &ld, sizeof(ld));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);

            const int rowsD = kr.transposeA ? kr.colsA : kr.rowsA;
            const int colsD = kr.transposeB ? kr.rowsB : kr.colsB;

            cublasStatus = cublasLtMatrixLayoutCreate(&state->CDesc, state->cublasKernelRequirement.operationType.CDataType, colsD, rowsD, kr.ldC);
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            cublasStatus =
                cublasLtMatrixLayoutSetAttribute(state->CDesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &columnMajorOrder, sizeof(columnMajorOrder));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            ld = kr.ldC;
            cublasStatus = cublasLtMatrixLayoutSetAttribute(state->CDesc, CUBLASLT_MATRIX_LAYOUT_LD, &ld, sizeof(ld));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);

            cublasStatus = cublasLtMatrixLayoutCreate(&state->DDesc, state->cublasKernelRequirement.operationType.DDataType, colsD, rowsD, kr.ldD);
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            cublasStatus =
                cublasLtMatrixLayoutSetAttribute(state->DDesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &columnMajorOrder, sizeof(columnMajorOrder));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
            ld = kr.ldD;
            cublasStatus = cublasLtMatrixLayoutSetAttribute(state->DDesc, CUBLASLT_MATRIX_LAYOUT_LD, &ld, sizeof(ld));
            THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);

            // cuBLASLt's operands are external B then A, so their batch strides swap too.
            configureStridedBatch(state->ADesc, batchConfig.strideB);
            configureStridedBatch(state->BDesc, batchConfig.strideA);
            configureStridedBatch(state->CDesc, batchConfig.strideC);
            configureStridedBatch(state->DDesc, batchConfig.strideD);

            return;
        }

        cublasLtOrder_t rowMajorOrder = CUBLASLT_ORDER_ROW;

        cublasStatus = cublasLtMatrixLayoutCreate(&state->ADesc,
                                                  state->cublasKernelRequirement.operationType.ADataType,
                                                  state->cublasKernelRequirement.kernelRequirement.rowsA,
                                                  state->cublasKernelRequirement.kernelRequirement.colsA,
                                                  state->cublasKernelRequirement.kernelRequirement.ldA);
        THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
        cublasStatus = cublasLtMatrixLayoutSetAttribute(state->ADesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowMajorOrder, sizeof(rowMajorOrder));
        THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
        ld = state->cublasKernelRequirement.kernelRequirement.ldA;
        cublasStatus = cublasLtMatrixLayoutSetAttribute(state->ADesc, CUBLASLT_MATRIX_LAYOUT_LD, &ld, sizeof(ld));
        THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);

        cublasStatus = cublasLtMatrixLayoutCreate(&state->BDesc,
                                                  state->cublasKernelRequirement.operationType.BDataType,
                                                  state->cublasKernelRequirement.kernelRequirement.rowsB,
                                                  state->cublasKernelRequirement.kernelRequirement.colsB,
                                                  state->cublasKernelRequirement.kernelRequirement.ldB);
        THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
        cublasStatus = cublasLtMatrixLayoutSetAttribute(state->BDesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowMajorOrder, sizeof(rowMajorOrder));
        THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
        ld = state->cublasKernelRequirement.kernelRequirement.ldB;
        cublasStatus = cublasLtMatrixLayoutSetAttribute(state->BDesc, CUBLASLT_MATRIX_LAYOUT_LD, &ld, sizeof(ld));
        THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);

        int rowsC = state->cublasKernelRequirement.kernelRequirement.transposeA == false ? state->cublasKernelRequirement.kernelRequirement.rowsA
                                                                                   : state->cublasKernelRequirement.kernelRequirement.colsA;
        int colsC = state->cublasKernelRequirement.kernelRequirement.transposeB == false ? state->cublasKernelRequirement.kernelRequirement.colsB
                                                                                   : state->cublasKernelRequirement.kernelRequirement.rowsB;

        cublasStatus = cublasLtMatrixLayoutCreate(
            &state->CDesc, state->cublasKernelRequirement.operationType.CDataType, rowsC, colsC, state->cublasKernelRequirement.kernelRequirement.ldC);
        THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
        cublasStatus = cublasLtMatrixLayoutSetAttribute(state->CDesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowMajorOrder, sizeof(rowMajorOrder));
        THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
        ld = state->cublasKernelRequirement.kernelRequirement.ldC;
        cublasStatus = cublasLtMatrixLayoutSetAttribute(state->CDesc, CUBLASLT_MATRIX_LAYOUT_LD, &ld, sizeof(ld));
        THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);

        cublasStatus = cublasLtMatrixLayoutCreate(
            &state->DDesc, state->cublasKernelRequirement.operationType.DDataType, rowsC, colsC, state->cublasKernelRequirement.kernelRequirement.ldD);
        THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
        cublasStatus = cublasLtMatrixLayoutSetAttribute(state->DDesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowMajorOrder, sizeof(rowMajorOrder));
        THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
        ld = state->cublasKernelRequirement.kernelRequirement.ldD;
        cublasStatus = cublasLtMatrixLayoutSetAttribute(state->DDesc, CUBLASLT_MATRIX_LAYOUT_LD, &ld, sizeof(ld));
        THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);

        configureStridedBatch(state->ADesc, batchConfig.strideA);
        configureStridedBatch(state->BDesc, batchConfig.strideB);
        configureStridedBatch(state->CDesc, batchConfig.strideC);
        configureStridedBatch(state->DDesc, batchConfig.strideD);
    }

    void construct(CublasKernelRequirement cublasKernelRequirement, CublasKernelOptions cublasKernelOptions, std::string gpuType) {
        state = std::make_unique<State>(std::move(cublasKernelRequirement), cublasKernelOptions, std::move(gpuType));

        validateFp8GemmShapeOrThrow("CublasKernel::construct");
        if (state->cublasKernelRequirement.kernelRequirement.batchConfig.isBatched() && usesFp8ColumnMajorLtPath()) {
            throw std::runtime_error("CublasKernel strided-batched GEMM is not enabled for FP8 yet.");
        }
        allocateCublasResources();
        state->algorithmAlignment = queryAlgorithmAlignment();
        materializationCount.fetch_add(1, std::memory_order_relaxed);
    }

    CublasOperandAlignment queryAlgorithmAlignment() const {
        // The selected-for alignment is in Thor operand order; the capabilities are in cuBLASLt's.
        const bool swapsAB = usesFp8ColumnMajorLtPath();
        const CublasOperandAlignment &selectedFor = state->cublasKernelRequirement.kernelRequirement.alignment;
        const CublasOperandAlignment lt =
            queryCublasLtAlgorithmAlignment(state->cublasKernelOptions.algorithm, swapsAB ? selectedFor.swappedAB() : selectedFor);
        return swapsAB ? lt.swappedAB() : lt;
    }

    bool uninitialized() const { return state == nullptr; }

};

}  // namespace ThorImplementation
