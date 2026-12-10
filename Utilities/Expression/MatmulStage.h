#pragma once

// The matmul stage family: GEMM and its fused epilogues, forward and backward, run through cuBLASLt
// (Utilities/TensorOperations/GpuMatrixMultiply: CublasKernel, CublasMatrixMultiply's epilogue plans, and the bucketed
// GEMM for packed ragged rows). It holds the compiled payload, the built (stamp-local) kernel state and its key, and
// the stamped stage. Compiling (EquationCompiler::compileMatmul), building (StampedEquation::buildMatmul), the stamped
// stage's definitions, its runtime scales and logical-work accounting, the stamp functions and the payload's answers
// are MatmulStage.cpp. A row-by-column plain MATMUL is stamped as StampedBatchedDot (BatchedDot.h), defined inline
// here.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/AcceleratorBackendCachePolicy.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/BatchedMatmulPlan.h"
#include "Utilities/Expression/CompiledEquation.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/BatchedDot.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/BucketedCublasGemm.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"

namespace ThorImplementation {

namespace detail {
struct ConditionalGraphCaptureAccess;
}  // namespace detail

struct CompiledMatmul : public CompiledStagePayload {
    const ExprOp op;
    const bool transpose_lhs;
    const bool transpose_rhs;
    const bool transpose_aux;
    const double alpha;
    const double beta;
    const uint32_t alpha_input_slot;
    const uint32_t beta_input_slot;
    // Retained as the promoted/common input dtype for older code paths and diagnostics.
    const DataType input_dtype;
    const DataType lhs_dtype;
    const DataType rhs_dtype;
    const DataType aux_dtype;
    const DataType output_dtype;
    const DataType compute_dtype;
    const MatmulEpilogue epilogue;
    const MatmulBackwardEpilogue backward_epilogue;
    const uint32_t epilogue_aux_input_slot;
    const bool forward_epilogue_aux;
    const MatmulPackedRowBinding packed_row_binding;
    const uint64_t packed_row_capacity;
    const uint32_t ragged_offsets_input_slot;
    const uint64_t ragged_batch_size;
    const std::optional<DataType> epilogue_aux_dtype;
    const std::optional<DataType> bgrad_output_dtype;
    // ExprNode::matmul_column_groups: 1, or the groups of a packed-row MATMUL by column group.
    const uint32_t column_groups;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return ragged_offsets_input_slot != UINT32_MAX ? RaggedPartitionRequirement::HOST_EXTENT
                                                       : RaggedPartitionRequirement::NONE;
    }

    bool operator==(const CompiledMatmul& other) const = default;

    CompiledMatmul(ExprOp op,
                   bool transpose_lhs,
                   bool transpose_rhs,
                   bool transpose_aux,
                   double alpha,
                   double beta,
                   uint32_t alpha_input_slot,
                   uint32_t beta_input_slot,
                   DataType input_dtype,
                   DataType lhs_dtype,
                   DataType rhs_dtype,
                   DataType aux_dtype,
                   DataType output_dtype,
                   std::optional<DataType> compute_dtype,
                   MatmulEpilogue epilogue = MatmulEpilogue::Default,
                   MatmulBackwardEpilogue backward_epilogue = MatmulBackwardEpilogue::Default,
                   uint32_t epilogue_aux_input_slot = UINT32_MAX,
                   MatmulPackedRowBinding packed_row_binding = MatmulPackedRowBinding::None,
                   uint64_t packed_row_capacity = 0,
                   uint32_t ragged_offsets_input_slot = UINT32_MAX,
                   uint64_t ragged_batch_size = 0,
                   std::optional<DataType> epilogue_aux_dtype = std::nullopt,
                   std::optional<DataType> bgrad_output_dtype = std::nullopt,
                   // Keep newly-added optional arguments at the end: tests and downstream code use this constructor positionally.
                   bool forward_epilogue_aux = false,
                   uint32_t column_groups = 1)
        : op(op),
          transpose_lhs(transpose_lhs),
          transpose_rhs(transpose_rhs),
          transpose_aux(transpose_aux),
          alpha(alpha),
          beta(beta),
          alpha_input_slot(alpha_input_slot),
          beta_input_slot(beta_input_slot),
          input_dtype(input_dtype),
          lhs_dtype(lhs_dtype),
          rhs_dtype(rhs_dtype),
          aux_dtype(aux_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : output_dtype),
          epilogue(epilogue),
          backward_epilogue(backward_epilogue),
          epilogue_aux_input_slot(epilogue_aux_input_slot),
          forward_epilogue_aux(forward_epilogue_aux),
          packed_row_binding(packed_row_binding),
          packed_row_capacity(packed_row_capacity),
          ragged_offsets_input_slot(ragged_offsets_input_slot),
          ragged_batch_size(ragged_batch_size),
          epilogue_aux_dtype(epilogue_aux_dtype),
          bgrad_output_dtype(bgrad_output_dtype),
          column_groups(column_groups) {}

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void addStageParameterFans(StageParameterFanContext& context) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] bool stageInputTakesStridedSpan(const CompiledExecutionStage& stage,
                                                  size_t input_idx,
                                                  const StridedSpan& span) const override;
    void stampStage(StageStampRequest& request) const override;
};

struct MatmulCacheKey {
    const ExprOp op;
    const int32_t a_rows;
    const int32_t a_cols;
    const int32_t b_rows;
    const int32_t b_cols;
    const int32_t ld_a;
    const int32_t ld_b;
    const int32_t ld_c;
    const int32_t ld_d;
    const bool transpose_a;
    const bool transpose_b;
    const bool transpose_c;
    const CublasStridedBatchConfig batch_config;
    const bool bias_epilogue;
    const MatmulEpilogue epilogue;
    const MatmulBackwardEpilogue backward_epilogue;
    const bool forward_epilogue_aux;
    const bool bgrad_epilogue;
    const DataType a_dtype;
    const DataType b_dtype;
    const DataType c_dtype;
    const DataType d_dtype;
    const DataType compute_dtype;
    const int device_num;

    bool operator==(const MatmulCacheKey& other) const = default;

    MatmulCacheKey(ExprOp op,
                   int32_t a_rows,
                   int32_t a_cols,
                   int32_t b_rows,
                   int32_t b_cols,
                   int32_t ld_a,
                   int32_t ld_b,
                   int32_t ld_c,
                   int32_t ld_d,
                   bool transpose_a,
                   bool transpose_b,
                   bool transpose_c,
                   CublasStridedBatchConfig batch_config,
                   bool bias_epilogue,
                   MatmulEpilogue epilogue,
                   MatmulBackwardEpilogue backward_epilogue,
                   bool forward_epilogue_aux,
                   bool bgrad_epilogue,
                   DataType a_dtype,
                   DataType b_dtype,
                   DataType c_dtype,
                   DataType d_dtype,
                   DataType compute_dtype,
                   int device_num)
        : op(op),
          a_rows(a_rows),
          a_cols(a_cols),
          b_rows(b_rows),
          b_cols(b_cols),
          ld_a(ld_a),
          ld_b(ld_b),
          ld_c(ld_c),
          ld_d(ld_d),
          transpose_a(transpose_a),
          transpose_b(transpose_b),
          transpose_c(transpose_c),
          batch_config(batch_config),
          bias_epilogue(bias_epilogue),
          epilogue(epilogue),
          backward_epilogue(backward_epilogue),
          forward_epilogue_aux(forward_epilogue_aux),
          bgrad_epilogue(bgrad_epilogue),
          a_dtype(a_dtype),
          b_dtype(b_dtype),
          c_dtype(c_dtype),
          d_dtype(d_dtype),
          compute_dtype(compute_dtype),
          device_num(device_num) {}
};

struct BuiltMatmul : AcceleratorBackendLocalExecutionStateTag {
    MatmulCacheKey key;
    size_t workspace_bytes = 0;
    std::optional<CublasKernel> cublas_kernel;
    std::optional<BucketedCublasGemm> bucketed_cublas_gemm;
    std::unique_ptr<CublasMatrixMultiply::LtMatmulPlan> epilogue_plan;
    std::optional<CublasMatrixMultiply::LtMatmulAlgorithmSelection> epilogue_algorithm;

    explicit BuiltMatmul(MatmulCacheKey key) : key(std::move(key)) {}

    BuiltMatmul(const BuiltMatmul&) = delete;
    BuiltMatmul& operator=(const BuiltMatmul&) = delete;
};

class StampedMatmul final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Matmul;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimeLogicalFlopCount(); }
    [[nodiscard]] std::optional<detail::ExpressionPhysicalExecutionKind> testExecutionCounterKind() const override {
        return detail::ExpressionPhysicalExecutionKind::Matmul;
    }

    void run();
    void runOn(Stream& run_stream) const override;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const override { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { workspace.privatize("matmul_graph_capture"); }
    void runOnWithRuntimeScalars(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    std::optional<Tensor> getEpilogueAuxTensor() const { return epilogue_aux; }
    std::optional<Tensor> getBiasGradientTensor() const { return bgrad_output; }

    // lhs / rhs: whole tensors (which convert) or, for a plain cuBLASLt MATMUL, strided spans of them.
    StampedMatmul(std::shared_ptr<CompiledMatmul> compiled,
                  std::unique_ptr<BuiltMatmul> built,
                  const StridedSpan& lhs,
                  const StridedSpan& rhs,
                  const std::optional<Tensor>& addend,
                  const Tensor& output,
                  const Stream& stream,
                  StageScratch workspace,
                  std::optional<RuntimeInputValue> alpha_input,
                  std::optional<RuntimeInputValue> beta_input,
                  std::optional<std::string> alpha_runtime_name,
                  std::optional<std::string> beta_runtime_name,
                  std::optional<Tensor> alpha_device_scratch,
                  std::optional<Tensor> beta_device_scratch,
                  std::optional<Tensor> alpha_host_scratch,
                  std::optional<Tensor> beta_host_scratch,
                  std::optional<Tensor> epilogue_aux = std::nullopt,
                  std::optional<Tensor> bgrad_output = std::nullopt,
                  std::optional<Tensor> row_partition_offsets = std::nullopt,
                  bool packed_tails_prepared_externally = false,
                  const std::optional<MatmulOperands>& group = std::nullopt);

    [[nodiscard]] std::optional<std::string> alphaRuntimeName() const { return alpha_runtime_name; }
    [[nodiscard]] std::optional<std::string> betaRuntimeName() const { return beta_runtime_name; }
    // Runtime logical FLOP accounting for packed-row ragged MATMUL. The
    // physical cuBLASLt consumer may execute a larger selected capacity bucket,
    // but reporting counts only matrix work over the batch's active logical rows.
    // Dense MATMUL/GEMM keeps using the existing static FLOP estimate.
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const noexcept override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;
    // The names of the runtime scalars that supply alpha and beta, where they do.
    [[nodiscard]] std::unordered_set<std::string> runtimeScalarNames() const override {
        std::unordered_set<std::string> names;
        if (alphaRuntimeName().has_value()) {
            names.insert(*alphaRuntimeName());
        }
        if (betaRuntimeName().has_value()) {
            names.insert(*betaRuntimeName());
        }
        return names;
    }

    [[nodiscard]] StampedMatmulKernelDiagnostic kernelDiagnostic() const;
    [[nodiscard]] std::optional<PackedRowConsumerDiagnostic> packedRowConsumerDiagnostic() const;

   private:
    friend struct detail::ConditionalGraphCaptureAccess;

    void runOnConditionalGraphCapture(Stream& run_stream) const;
    const std::shared_ptr<CompiledMatmul> compiled_matmul;
    const std::unique_ptr<BuiltMatmul> built_matmul;
    const Tensor lhs;
    const Tensor rhs;
    const std::optional<Tensor> addend;
    Tensor output;
    // What cuBLASLt is launched on: the whole lhs, rhs, C (the matrix addend, else the output) and output tensors, or,
    // for one group of a grouped MATMUL, the spans of them the group addresses (lhs/rhs/output above stay the whole
    // tensors). Built once here so a launch converts nothing.
    const TensorSpan lhs_operand;
    const TensorSpan rhs_operand;
    const TensorSpan output_operand;
    const TensorSpan c_operand;
    const std::optional<Tensor> epilogue_aux;
    const std::optional<Tensor> bgrad_output;
    const std::optional<Tensor> row_partition_offsets;
    const bool packed_tails_prepared_externally;
    Stream stream;
    const StageScratch workspace;
    const std::optional<RuntimeInputValue> alpha_input;
    const std::optional<RuntimeInputValue> beta_input;
    const std::optional<std::string> alpha_runtime_name;
    const std::optional<std::string> beta_runtime_name;
    const std::optional<Tensor> alpha_device_scratch;
    const std::optional<Tensor> beta_device_scratch;
    const std::optional<Tensor> alpha_host_scratch;
    const std::optional<Tensor> beta_host_scratch;
};

// A plain MATMUL whose matrices are a row by a column (M = N = 1), stamped as Thor's batched dot product
// (BatchedDot.h) instead of cuBLASLt. The operands are the matmul's own spans; the output is its dense tensor.
class StampedBatchedDot final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::BatchedDot;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    StampedBatchedDot(const BatchedDotPlan& plan,
                      const StridedSpan& lhs,
                      const StridedSpan& rhs,
                      const Tensor& output,
                      const Stream& stream)
        : plan(plan), lhs(lhs), rhs(rhs), output(output), stream(stream) {}

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override { launchBatchedDot(plan, lhs, rhs, output, run_stream); }

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }
    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] const BatchedDotPlan& getPlan() const { return plan; }

   private:
    const BatchedDotPlan plan;
    const StridedSpan lhs;
    const StridedSpan rhs;
    Tensor output;
    Stream stream;
};

}  // namespace ThorImplementation

namespace std {
template <>
struct hash<ThorImplementation::MatmulCacheKey> {
    size_t operator()(const ThorImplementation::MatmulCacheKey& k) const noexcept {
        size_t h = hash<ThorImplementation::ExprOp>{}(k.op);
        hashCombine(h, hash<int32_t>{}(k.a_rows));
        hashCombine(h, hash<int32_t>{}(k.a_cols));
        hashCombine(h, hash<int32_t>{}(k.b_rows));
        hashCombine(h, hash<int32_t>{}(k.b_cols));
        hashCombine(h, hash<int32_t>{}(k.ld_a));
        hashCombine(h, hash<int32_t>{}(k.ld_b));
        hashCombine(h, hash<int32_t>{}(k.ld_c));
        hashCombine(h, hash<int32_t>{}(k.ld_d));
        hashCombine(h, hash<bool>{}(k.transpose_a));
        hashCombine(h, hash<bool>{}(k.transpose_b));
        hashCombine(h, hash<bool>{}(k.transpose_c));
        hashCombine(h, hash<int32_t>{}(k.batch_config.batchCount));
        hashCombine(h, hash<int64_t>{}(k.batch_config.strideA));
        hashCombine(h, hash<int64_t>{}(k.batch_config.strideB));
        hashCombine(h, hash<int64_t>{}(k.batch_config.strideC));
        hashCombine(h, hash<int64_t>{}(k.batch_config.strideD));
        hashCombine(h, hash<bool>{}(k.bias_epilogue));
        hashCombine(h, hash<int>{}(static_cast<int>(k.epilogue)));
        hashCombine(h, hash<int>{}(static_cast<int>(k.backward_epilogue)));
        hashCombine(h, hash<bool>{}(k.forward_epilogue_aux));
        hashCombine(h, hash<bool>{}(k.bgrad_epilogue));
        hashCombine(h, hash<ThorImplementation::DataType>{}(k.a_dtype));
        hashCombine(h, hash<ThorImplementation::DataType>{}(k.b_dtype));
        hashCombine(h, hash<ThorImplementation::DataType>{}(k.c_dtype));
        hashCombine(h, hash<ThorImplementation::DataType>{}(k.d_dtype));
        hashCombine(h, hash<ThorImplementation::DataType>{}(k.compute_dtype));
        hashCombine(h, hash<int>{}(k.device_num));
        return h;
    }
};
}  // namespace std
