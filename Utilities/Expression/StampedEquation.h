#pragma once

#include "DeepLearning/Implementation/ThorError.h"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <memory>
#include <variant>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/AcceleratorBackendCachePolicy.h"
#include "Utilities/Common/CudnnFrontendPlan.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/CudaDriver/CudaGraph.h"

#include "Utilities/Cache/LruCache.h"
#include "Utilities/Expression/BatchedMatmulPlan.h"
#include "Utilities/Expression/CompiledEquation.h"
#include "Utilities/Expression/ConvolutionOperand.h"
#include "Utilities/Expression/DirectConv1dStage.h"
#include "Utilities/Expression/InPlaceRopeKernel.h"
#include "Utilities/Expression/PackedLayerNormBackwardKernel.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/TensorOperations/GpuAttention/CudnnAttention.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnRmsNorm.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnLayerNorm.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnRaggedSoftmax.h"
#include "Utilities/TensorOperations/Embedding/EmbeddingKernels.h"
#include "Utilities/TensorOperations/Scan/ScanMinMaxBackward.h"
#include "Utilities/TensorOperations/Scan/SegmentedScan.h"
#include "Utilities/Expression/ReduceMinMaxBackwardKernel.h"
#include "Utilities/TensorOperations/Copy/StridedCopy.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/BatchedDot.h"
#include "Utilities/TensorOperations/Reduction/ArgReducer.h"
#include "Utilities/TensorOperations/Reduction/SegmentedReducer.h"
#include "Utilities/TensorOperations/Reduction/Reducer.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/BucketedCublasGemm.h"
#include "Utilities/TensorOperations/Ragged/PaddedRaggedSequenceKernel.h"

namespace ThorImplementation {

class StampedExecutionPlan;

namespace detail {
struct ConditionalGraphCaptureAccess;

struct ConditionalRuntimeScalarKernelArgument {
    uint32_t kernel_argument_index = 0;
    std::string name;
    float multiplier = 1.0f;
};

struct ConditionalRuntimeScalarKernelBinding {
    cudaGraphNode_t source_node = nullptr;
    bool use_driver_api = false;
    cudaKernelNodeParams runtime_template_params{};
    CUDA_KERNEL_NODE_PARAMS driver_template_params{};
    std::vector<void*> template_kernel_params;
    std::vector<void*> launch_kernel_params;
    std::vector<float> runtime_values;
    std::vector<ConditionalRuntimeScalarKernelArgument> runtime_arguments;
};
}

enum class ReductionResultKind : uint8_t {
    Value = 0,
    Indices = 1,
};

struct ReductionCacheKey {
    const ExprOp op;
    const std::vector<uint64_t> input_dims;
    // Reducer's physical permutation/tiled candidate and retained-output order are derived from
    // (input_dims, input_strides, reduction_axes). Keep the physical strides in the cache identity so
    // plans for incompatible zero-copy views can never be reused. Tensor storage offsets are intentionally
    // excluded because getMemPtr() already points at the visible view origin and the stamped plan is offset-invariant.
    const std::vector<uint64_t> input_strides;
    std::vector<uint64_t> reduction_axes;
    std::vector<uint64_t> squeeze_axes;
    const DataType input_dtype;
    const DataType compute_dtype;
    const DataType output_dtype;
    const ReductionResultKind result_kind;
    const int device_num;

    bool operator==(const ReductionCacheKey& other) const = default;

    ReductionCacheKey(ExprOp op,
                      std::vector<uint64_t> input_dims,
                      std::vector<uint64_t> input_strides,
                      std::vector<uint64_t> reduction_axes,
                      std::vector<uint64_t> squeeze_axes,
                      DataType input_dtype,
                      DataType output_dtype,
                      DataType compute_dtype,
                      ReductionResultKind result_kind,
                      int device_num)
        : op(op),
          input_dims(std::move(input_dims)),
          input_strides(std::move(input_strides)),
          reduction_axes(std::move(reduction_axes)),
          squeeze_axes(std::move(squeeze_axes)),
          input_dtype(input_dtype),
          compute_dtype(compute_dtype),
          output_dtype(output_dtype),
          result_kind(result_kind),
          device_num(device_num) {
        if (this->reduction_axes.empty()) {
            this->reduction_axes.resize(this->input_dims.size());
            std::iota(this->reduction_axes.begin(), this->reduction_axes.end(), 0);
        } else {
            std::sort(this->reduction_axes.begin(), this->reduction_axes.end());
            this->reduction_axes.erase(std::unique(this->reduction_axes.begin(), this->reduction_axes.end()), this->reduction_axes.end());
        }
        std::sort(this->squeeze_axes.begin(), this->squeeze_axes.end());
        this->squeeze_axes.erase(std::unique(this->squeeze_axes.begin(), this->squeeze_axes.end()), this->squeeze_axes.end());
    }
};

struct BuiltReduction {
    ReductionCacheKey key;
    std::optional<ReductionOp> value_op = std::nullopt;
    std::optional<ArgReductionOp> arg_op = std::nullopt;
    std::optional<ReductionGeometry> geometry = std::nullopt;

    explicit BuiltReduction(ReductionCacheKey key) : key(std::move(key)) {}

    ~BuiltReduction() = default;

    BuiltReduction(const BuiltReduction&) = delete;
    BuiltReduction& operator=(const BuiltReduction&) = delete;
};

/**
 * Stamp-local classic-cuDNN softmax execution state.
 *
 * Tensor descriptors are mutable backend objects and therefore may not be
 * process-global or shared across independently executable stamps. Immutable
 * algorithm/mode/dtype metadata remains on CompiledSoftmax.
 */
struct BuiltSoftmax final : AcceleratorBackendLocalExecutionStateTag {
    cudnnTensorDescriptor_t x_desc = nullptr;
    cudnnTensorDescriptor_t y_desc = nullptr;

    BuiltSoftmax() = default;

    ~BuiltSoftmax() {
        if (x_desc)
            cudnnDestroyTensorDescriptor(x_desc);
        if (y_desc)
            cudnnDestroyTensorDescriptor(y_desc);
    }

    BuiltSoftmax(const BuiltSoftmax&) = delete;
    BuiltSoftmax& operator=(const BuiltSoftmax&) = delete;
    BuiltSoftmax(BuiltSoftmax&&) = delete;
    BuiltSoftmax& operator=(BuiltSoftmax&&) = delete;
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


struct CompiledRmsNorm {
    uint64_t normalized_feature_count = 0;
    // Non-zero for packed ragged values. The flattened outer dimension may
    // contain multiple RMSNorm samples per packed row; runtime execution selects
    // a cached row-capacity bucket from this packed-row domain.
    uint64_t packed_row_capacity = 0;
    uint32_t ragged_offsets_input_slot = UINT32_MAX;
    uint64_t ragged_batch_size = 0;
    double epsilon = 1.0e-5;
    DataType input_dtype = DataType::FP16;
    DataType scale_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP16;
    DataType compute_dtype = DataType::FP32;
    CudnnRmsNormFusedActivation fused_activation = CudnnRmsNormFusedActivation::NONE;
    std::string debug_name = "thor_expr_rms_norm";

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return ragged_offsets_input_slot != UINT32_MAX ? RaggedPartitionRequirement::HOST_EXTENT
                                                       : RaggedPartitionRequirement::NONE;
    }

    // leading_outer: build the descriptor for only the first leading_outer rows (a capacity bucket run
    // on the full-capacity tensors); all rows when unset.
    [[nodiscard]] CudnnRmsNormDescriptor descriptorFor(const Tensor& input,
                                                       const Tensor& scale,
                                                       const Tensor& output,
                                                       std::optional<uint64_t> leading_outer = std::nullopt) const;
};

struct CompiledLayerNorm {
    uint64_t normalized_feature_count = 0;
    // Non-zero for packed ragged values. Runtime execution selects the same
    // finite row-capacity bucket family used by packed RMSNorm.
    uint64_t packed_row_capacity = 0;
    uint32_t ragged_offsets_input_slot = UINT32_MAX;
    uint64_t ragged_batch_size = 0;
    double epsilon = 1.0e-5;
    DataType input_dtype = DataType::FP16;
    DataType scale_dtype = DataType::FP32;
    DataType bias_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP16;
    DataType compute_dtype = DataType::FP32;
    std::string debug_name = "thor_expr_layer_norm";

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return ragged_offsets_input_slot != UINT32_MAX ? RaggedPartitionRequirement::HOST_EXTENT
                                                       : RaggedPartitionRequirement::NONE;
    }

    // leading_outer: build the descriptor for only the first leading_outer rows (a capacity bucket run
    // on the full-capacity tensors); all rows when unset.
    [[nodiscard]] CudnnLayerNormDescriptor descriptorFor(const Tensor& input,
                                                         const Tensor& scale,
                                                         const Tensor& bias,
                                                         const Tensor& output,
                                                         std::optional<uint64_t> leading_outer = std::nullopt) const;
};

// Immutable expression/descriptor contract for one LayerNorm backward pass.
// Three output routes share the same cuDNN operation; absent logical results
// do not imply absent physical scratch outputs required by cuDNN.
struct CompiledLayerNormBackward {
    uint64_t normalized_feature_count = 0;
    uint64_t packed_row_capacity = 0;
    uint32_t ragged_offsets_input_slot = UINT32_MAX;
    uint64_t ragged_batch_size = 0;
    double epsilon = 1.0e-5;
    DataType input_dtype = DataType::FP16;
    DataType scale_dtype = DataType::FP32;
    DataType dy_dtype = DataType::FP16;
    DataType dx_dtype = DataType::FP16;
    DataType dscale_dtype = DataType::FP32;
    DataType dbias_dtype = DataType::FP32;
    DataType compute_dtype = DataType::FP32;
    bool produces_dx = false;
    bool produces_dscale = false;
    bool produces_dbias = false;
    std::string debug_name = "thor_expr_layer_norm_backward";

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return ragged_offsets_input_slot != UINT32_MAX ? RaggedPartitionRequirement::HOST_EXTENT
                                                       : RaggedPartitionRequirement::NONE;
    }

    [[nodiscard]] DataType outputDTypeFor(ExprOp op) const;
    [[nodiscard]] CudnnLayerNormDescriptor descriptorFor(const Tensor& input,
                                                        const Tensor& scale,
                                                        const Tensor& dy,
                                                        const Tensor& dx,
                                                        const Tensor& dscale,
                                                        const Tensor& dbias) const;
};

struct CompiledRmsNormBackward {
    uint64_t normalized_feature_count = 0;
    uint64_t packed_row_capacity = 0;
    uint32_t ragged_offsets_input_slot = UINT32_MAX;
    uint64_t ragged_batch_size = 0;
    double epsilon = 1.0e-5;
    DataType input_dtype = DataType::FP16;
    DataType scale_dtype = DataType::FP32;
    DataType dy_dtype = DataType::FP16;
    DataType dx_dtype = DataType::FP16;
    DataType dscale_dtype = DataType::FP32;
    DataType compute_dtype = DataType::FP32;
    // Logical output routes authored for this backward operation. cuDNN may
    // physically materialize both gradients, but logical-work accounting must
    // charge only the requested model results.
    bool produces_dx = false;
    bool produces_dscale = false;
    std::string debug_name = "thor_expr_rms_norm_backward";

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return ragged_offsets_input_slot != UINT32_MAX ? RaggedPartitionRequirement::HOST_EXTENT
                                                       : RaggedPartitionRequirement::NONE;
    }

    // leading_outer: build the descriptor for only the first leading_outer rows (a capacity bucket run
    // on the full-capacity tensors); all rows when unset.
    [[nodiscard]] CudnnRmsNormDescriptor descriptorFor(const Tensor& input,
                                                       const Tensor& scale,
                                                       const Tensor& dy,
                                                       const Tensor& dx,
                                                       const Tensor& dscale,
                                                       std::optional<uint64_t> leading_outer = std::nullopt) const;
    [[nodiscard]] DataType outputDTypeFor(ExprOp op) const;
};

struct CompiledAttention {
    AttentionTensorLayout q_layout = AttentionTensorLayout::BHSD;
    AttentionTensorLayout k_layout = AttentionTensorLayout::BHSD;
    AttentionTensorLayout v_layout = AttentionTensorLayout::BHSD;
    AttentionTensorLayout o_layout = AttentionTensorLayout::BHSD;
    AttentionMaskKind mask_kind = AttentionMaskKind::None;
    int64_t diagonal_left_bound = 0;
    int64_t diagonal_right_bound = 0;
    std::optional<float> attention_scale = std::nullopt;
    bool use_alibi_mask = false;
    bool use_bias = false;
    bool use_padding_mask = false;
    bool use_ragged_offsets = false;
    uint64_t ragged_query_max_sequence_length = 0;
    uint64_t ragged_kv_max_sequence_length = 0;
    bool use_paged_kv_cache = false;
    int64_t paged_kv_max_sequence_length = 0;
    float dropout_probability = 0.0f;
    bool use_fp8_forward_scaling = false;
    DataType compute_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP16;
    std::string debug_name = "thor_expr_attention";

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return use_ragged_offsets ? RaggedPartitionRequirement::DEVICE_OFFSETS : RaggedPartitionRequirement::NONE;
    }

    CudnnAttentionDescriptor descriptorFor(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& o, uint64_t raggedBatchSize = 0) const;
};


struct CompiledEmbeddingLookup {
    bool has_padding_index = false;
    uint64_t padding_index = 0;
    DataType index_dtype = DataType::UINT32;
    DataType weights_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    std::string debug_name = "thor_expr_embedding_lookup";
    EmbeddingForwardEpilogue epilogue;
};

struct CompiledCudaKernel {
    std::string cache_key;
    std::string kernel_name;
    CUmodule module = nullptr;
    CUfunction kernel = nullptr;
    int device_num = 0;

    CompiledCudaKernel() = default;
    CompiledCudaKernel(const CompiledCudaKernel&) = delete;
    CompiledCudaKernel& operator=(const CompiledCudaKernel&) = delete;
    CompiledCudaKernel(CompiledCudaKernel&&) = default;
    CompiledCudaKernel& operator=(CompiledCudaKernel&&) = default;

    ~CompiledCudaKernel() {
        if (module != nullptr) {
            try {
                CU_CHECK(cuModuleUnload(module));
            } catch (...) {
            }
        }
    }
};

struct CudaKernelLaunchConfig {
    dim3 grid{1, 1, 1};
    dim3 block{1, 1, 1};
    uint32_t dynamic_shared_bytes = 0;
};

using CudaKernelScalarValue = std::variant<int32_t, uint32_t, int64_t, uint64_t, float, double>;

struct StampedCudaKernelParam {
    enum class Kind : uint8_t { TensorInput, TensorRuntimeScalar, HostRuntimeScalar, TensorOutput, Scalar };

    Kind kind = Kind::TensorInput;
    std::string name;
    size_t tensor_index = 0;
    CudaKernelScalarValue scalar_value = int32_t{0};
};

struct CompiledAttentionBackward {
    AttentionTensorLayout q_layout = AttentionTensorLayout::BHSD;
    AttentionTensorLayout k_layout = AttentionTensorLayout::BHSD;
    AttentionTensorLayout v_layout = AttentionTensorLayout::BHSD;
    AttentionTensorLayout o_layout = AttentionTensorLayout::BHSD;
    AttentionMaskKind mask_kind = AttentionMaskKind::None;
    int64_t diagonal_left_bound = 0;
    int64_t diagonal_right_bound = 0;
    std::optional<float> attention_scale = std::nullopt;
    bool use_alibi_mask = false;
    bool deterministic_backward = false;
    bool use_bias = false;
    bool use_padding_mask = false;
    bool use_ragged_offsets = false;
    uint64_t ragged_query_max_sequence_length = 0;
    uint64_t ragged_kv_max_sequence_length = 0;
    bool use_paged_kv_cache = false;
    int64_t paged_kv_max_sequence_length = 0;
    float dropout_probability = 0.0f;
    DataType compute_dtype = DataType::FP32;
    DataType dQ_dtype = DataType::FP16;
    DataType dK_dtype = DataType::FP16;
    DataType dV_dtype = DataType::FP16;
    // Logical gradient routes authored by the reverse-mode graph. cuDNN's
    // physical backward ABI always exposes dQ/dK/dV, but logical model work
    // must charge only results the authored graph requests.
    bool logical_produces_dq = false;
    bool logical_produces_dk = false;
    bool logical_produces_dv = false;
    bool logical_produces_dbias = false;
    std::string debug_name = "thor_expr_attention_backward";

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return use_ragged_offsets ? RaggedPartitionRequirement::DEVICE_OFFSETS : RaggedPartitionRequirement::NONE;
    }

    CudnnAttentionDescriptor descriptorFor(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& o, uint64_t raggedBatchSize = 0) const;
    [[nodiscard]] DataType outputDTypeFor(ExprOp op) const;
};

struct BuiltConvolution final : AcceleratorBackendLocalExecutionStateTag {
    // A process-global cache may supply only the immutable engine/knob/serialized replay recipe.
    // Every stamped convolution recreates its own move-only Frontend executable from that recipe;
    // no graph, execution plan, descriptor, handle, or workspace is shared through the cache.
    std::optional<CudnnFrontendExecutablePlan> frontend_plan;
    // True only when frontend_plan was replayed from a recipe that either just passed Thor's
    // independent convolution oracle or was retrieved from the cache populated exclusively by
    // such validated recipes.
    bool correctness_validated = false;
    size_t workspace_bytes = 0;

    BuiltConvolution() = default;
    BuiltConvolution(const BuiltConvolution&) = delete;
    BuiltConvolution& operator=(const BuiltConvolution&) = delete;
    ~BuiltConvolution() = default;
};

// Read-only convolution ownership diagnostics. The selection is copied value
// metadata; executable/workspace ids are observation-only addresses used to
// prove independently stamped operations do not alias local backend state.
struct CudnnFrontendConvolutionOwnershipDiagnostic {
    CudnnFrontendPlanSelection selection;
    uintptr_t executable_id = 0;
    // The workspace address the next launch would use.
    uintptr_t workspace_id = 0;
    uint64_t workspace_bytes = 0;
    // The stream whose shared scratch the workspace is leased from, or 0 for a private buffer.
    uint64_t workspace_scratch_stream_id = 0;
};

// Diagnostics for the process-global immutable convolution-selection cache.
// These functions never expose or mutate stamped executable state.
void clearCudnnFrontendConvolutionSelectionCacheForTests();
[[nodiscard]] size_t cachedCudnnFrontendConvolutionSelectionCountForTests();
[[nodiscard]] uint64_t cudnnFrontendConvolutionSelectionCacheHitCountForTests();
[[nodiscard]] uint64_t cudnnFrontendConvolutionSelectionCacheMissCountForTests();

class StampedEquation {
   public:
    // numElements: the element count the kernel covers, by default every output element (see EquationRunner::run).
    StampedEquation(std::shared_ptr<CompiledEquation> compiledEquation,
                    std::vector<std::string> inputNames,
                    const std::vector<RuntimeInputValue>& inputs,
                    const std::vector<Tensor>& outputs,
                    const Stream& stream,
                    std::optional<uint64_t> numElements = std::nullopt)
        : compiledEquation(std::move(compiledEquation)),
          inputNames(std::move(inputNames)),
          inputs(inputs),
          outputs(outputs),
          stream(stream),
          numElements(numElements) {
        if (this->compiledEquation == nullptr) {
            throw std::invalid_argument("StampedEquation requires a compiled equation.");
        }
        if (this->inputNames.size() != this->compiledEquation->numInputs()) {
            throw std::invalid_argument("StampedEquation input-name count does not match compiled equation input count.");
        }
    }

    void run();
    void run(const std::unordered_map<std::string, float>& runtime_scalars);

    [[nodiscard]] bool requiresRuntimeScalars() const;
    [[nodiscard]] std::unordered_set<std::string> runtimeScalarNames() const;
    // Whether runtime_scalars names exactly the runtime scalars this equation takes: none missing, none extra.
    [[nodiscard]] bool takesExactlyRuntimeScalars(const std::unordered_map<std::string, float>& runtime_scalars) const;
    void runOn(Stream& run_stream) const;
    void runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const;

    uint32_t gpuNum() const {
        if (!outputs.empty()) {
            return outputs[0].getPlacement().getDeviceNum();
        }
        for (const RuntimeInputValue& input : inputs) {
            if (std::holds_alternative<Tensor>(input)) {
                return std::get<Tensor>(input).getPlacement().getDeviceNum();
            }
            if (const StridedSpan* span = std::get_if<StridedSpan>(&input)) {
                return span->getPlacement().getDeviceNum();
            }
        }
        throw std::runtime_error("StampedEquation::gpuNum() requires at least one input or output tensor.");
    }

    Tensor getOutputTensor() const {
        if (outputs.size() != 1)
            throw std::runtime_error("getOutputTensor called but there are " + std::to_string(outputs.size()) +
                                     "outputs. This function is only valid for single output equations.");
        return outputs[0];
    }

    const std::vector<Tensor>& getOutputTensors() const { return outputs; }

    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return compiledEquation->raggedPartitionRequirement();
    }

    // Diagnostic/introspection only: benchmarks and tests that need to report
    // the kernel selected after runtime-shape specialization must inspect the
    // compiled equation bound into the stamp, not the stage's flat fallback.
    [[nodiscard]] const std::shared_ptr<CompiledEquation>& compiledEquationForDiagnostics() const noexcept {
        return compiledEquation;
    }

    static std::vector<uint64_t> computeReductionOutputDims(const std::vector<uint64_t>& input_dims,
                                                            const std::vector<uint64_t>& reduction_axes,
                                                            const std::vector<uint64_t>& squeeze_axes);

    static std::shared_ptr<BuiltReduction> buildReduction(const std::shared_ptr<CompiledReduction>& compiled_reduction,
                                                          const StridedSpan& input,
                                                          int device_num);

    static std::shared_ptr<BuiltReduction> buildReduction(ExprOp op,
                                                          const std::vector<uint64_t>& reduction_axes,
                                                          const std::vector<uint64_t>& squeeze_axes,
                                                          DataType input_dtype,
                                                          DataType output_dtype,
                                                          DataType compute_dtype,
                                                          ReductionResultKind result_kind,
                                                          const StridedSpan& input,
                                                          int device_num);

    static std::unique_ptr<BuiltSoftmax> buildSoftmax(const std::shared_ptr<CompiledSoftmax>& compiled_softmax,
                                                      const Tensor& input,
                                                      const Tensor& output);

    // lhs / rhs: whole tensors (which convert) or, for a plain MATMUL, strided spans of them.
    static std::unique_ptr<BuiltMatmul> buildMatmul(const std::shared_ptr<CompiledMatmul>& compiled_matmul,
                                                    const StridedSpan& lhs,
                                                    const StridedSpan& rhs,
                                                    const std::optional<Tensor>& addend,
                                                    const Tensor& output,
                                                    int device_num,
                                                    const std::optional<Tensor>& epilogue_aux = std::nullopt,
                                                    const std::optional<Tensor>& bgrad_output = std::nullopt,
                                                    const std::optional<MatmulOperands>& group = std::nullopt);

    // The cuDNN graph and its autotune buffers use each operand's dims; the autotuner's real-memory run uses its
    // storage. A whole Tensor converts to an operand.
    static std::shared_ptr<BuiltConvolution> buildConvolution(const std::shared_ptr<CompiledConvolution>& compiled_convolution,
                                                              const ConvolutionOperand& input,
                                                              const ConvolutionOperand& filter,
                                                              const ConvolutionOperand& output,
                                                              const Stream& stream,
                                                              int device_num);
    static std::shared_ptr<BuiltConvolution> buildConvolutionBackward(
        const std::shared_ptr<CompiledConvolutionBackward>& compiled_convolution_backward,
        const ConvolutionOperand& input,
        const ConvolutionOperand& grad_output,
        const ConvolutionOperand& output,
        const Stream& stream,
        int device_num);

   private:
    friend struct detail::ConditionalGraphCaptureAccess;

    std::shared_ptr<CompiledEquation> compiledEquation;
    // CompiledEquation objects are globally cached by structural expression shape.
    // Semantic binding names belong to this stamp, not to the cached kernel.
    std::vector<std::string> inputNames;
    std::vector<RuntimeInputValue> inputs;
    std::vector<Tensor> outputs;
    Stream stream;
    std::optional<uint64_t> numElements;
};

class StampedCudaKernel {
   public:
    StampedCudaKernel(std::shared_ptr<CompiledCudaKernel> compiled,
                      std::vector<Tensor> inputs,
                      std::vector<TensorScalarBinding> tensor_runtime_scalars,
                      std::vector<Tensor> outputs,
                      std::vector<StampedCudaKernelParam> params,
                      CudaKernelLaunchConfig launch_config,
                      const Stream& stream);

    void run();
    void runOn(Stream& run_stream) const;
    void run(const std::unordered_map<std::string, float>& runtime_scalars);
    void runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const;

    [[nodiscard]] bool requiresRuntimeScalars() const;
    [[nodiscard]] std::unordered_set<std::string> runtimeScalarNames() const;
    [[nodiscard]] uint32_t gpuNum() const;
    [[nodiscard]] const std::vector<Tensor>& getOutputTensors() const { return outputs; }
    [[nodiscard]] Tensor getOutputTensor() const;

   private:
    friend struct detail::ConditionalGraphCaptureAccess;

    std::shared_ptr<CompiledCudaKernel> compiled;
    std::vector<Tensor> inputs;
    std::vector<TensorScalarBinding> tensor_runtime_scalars;
    std::vector<Tensor> outputs;
    std::vector<StampedCudaKernelParam> params;
    CudaKernelLaunchConfig launch_config;
    Stream stream;
};

class StampedReduction {
   public:
    void run();
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] ReductionLayout getPath() const {
        if (arg_reduction) {
            return arg_reduction->getPath();
        }
        if (!cub_reduction) {
            throw std::runtime_error("StampedReduction has no reduction backend.");
        }
        return cub_reduction->getPath();
    }

    // A training min / max keeps its winners for its backward: the forward then runs as one ARG reduction that writes
    // the value and each output's UINT32 local winner index, and the backward reads those indices instead of reducing
    // the input again. The value is the winner's (equal to the value reduction's; where -0 ties +0 it has the sign of
    // the lowest index). True when this reduction is the min / max of exactly `backward_input` over `reduction_axes`
    // and the ARG reduction can write its output.
    [[nodiscard]] bool canProvideWinnerIndicesFor(ArgReductionOp backward_op,
                                                  const StridedSpan& backward_input,
                                                  const std::vector<uint64_t>& reduction_axes) const;
    // A placement-time transition (it stamps the ARG reduction and allocates the indices); idempotent.
    [[nodiscard]] Tensor retainWinnerIndicesForBackward();
    [[nodiscard]] bool retainsWinnerIndices() const noexcept { return arg_reduction != nullptr; }

    [[nodiscard]] StampedReductionStageDiagnostic diagnostic(uint32_t stage_index) const {
        if (!built_reduction || (!cub_reduction && !arg_reduction)) {
            throw std::runtime_error("StampedReduction diagnostic requires a complete stamped reduction.");
        }
        StampedReductionStageDiagnostic result;
        result.stage_index = stage_index;
        result.path = getPath();
        result.input_dimensions = built_reduction->key.input_dims;
        result.input_strides_elements = built_reduction->key.input_strides;
        result.reduction_axes = built_reduction->key.reduction_axes;
        return result;
    }

    StampedReduction(std::shared_ptr<BuiltReduction> built,
                     const StridedSpan& input,
                     const Tensor& output,
                     const Stream& stream);

   private:
    const std::shared_ptr<BuiltReduction> built_reduction;
    const StridedSpan input;
    Tensor output;
    // Exactly one runs: the value reduction, or (once a backward keeps the winners) the ARG reduction.
    std::shared_ptr<StampedReducer> cub_reduction;
    std::shared_ptr<StampedArgReducer> arg_reduction;
    std::optional<Tensor> winner_indices;
    Stream stream;
};

class StampedArgMinMax {
   public:
    void run();
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }

    StampedArgMinMax(std::shared_ptr<BuiltReduction> built,
                     const StridedSpan& input,
                     const Tensor& output,
                     const Stream& stream);

   private:
    const std::shared_ptr<BuiltReduction> built_reduction;
    Tensor output;
    std::shared_ptr<StampedArgReducer> cub_arg_reduction;
    Stream stream;
};

class StampedSegmentedReduction {
   public:
    void run();
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

    StampedSegmentedReduction(std::shared_ptr<CompiledSegmentedReduction> compiled,
                              const Tensor& input,
                              const Tensor& output,
                              const Tensor& segment_offsets,
                              const Stream& stream);

    // A training segment min / max keeps its winners for its backward, with no change to the reducers: the forward
    // then runs SegmentedArgReducer (packed winner indices row x D + component) and launchSegmentedMinMaxWinnerValues
    // writes each output from its winner, and the backward reads those indices instead of reducing the input again.
    // The values are the VALUE reduction's (where -0 ties +0 the lowest index's sign). True when this reduction is the
    // min / max of exactly `backward_input` under `backward_offsets`, with winner indices of `index_dtype`.
    [[nodiscard]] bool canProvideWinnerIndicesFor(ArgReductionOp backward_op,
                                                  const Tensor& backward_input,
                                                  const Tensor& backward_offsets,
                                                  DataType index_dtype) const;
    // A placement-time transition (it stamps the ARG reduction and allocates the indices); idempotent.
    [[nodiscard]] Tensor retainWinnerIndicesForBackward(DataType index_dtype);
    [[nodiscard]] bool retainsWinnerIndices() const noexcept { return segmented_arg_reduction != nullptr; }

   private:
    const std::shared_ptr<CompiledSegmentedReduction> compiled_segmented_reduction;
    const Tensor input;
    const Tensor segment_offsets;
    mutable Tensor output;
    // Exactly one runs: the value reduction, or (once a backward keeps the winners) the ARG reduction and the values
    // from its winners.
    std::shared_ptr<StampedSegmentedReducer> cub_segmented_reduction;
    std::shared_ptr<StampedSegmentedArgReducer> segmented_arg_reduction;
    std::optional<Tensor> winner_indices;
    Stream stream;
};

class StampedSegmentedBroadcast {
   public:
    void run();
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

    StampedSegmentedBroadcast(std::shared_ptr<CompiledSegmentedBroadcast> compiled,
                              const Tensor& per_segment_values,
                              const Tensor& segment_offsets,
                              const Tensor& output,
                              const Stream& stream);

   private:
    const std::shared_ptr<CompiledSegmentedBroadcast> compiled_segmented_broadcast;
    const Tensor per_segment_values;
    const Tensor segment_offsets;
    mutable Tensor output;
    Stream stream;
};

struct RaggedConv1dStageDiagnostic {
    uint32_t stage_index = 0;
    uint64_t active_values = 0;
    uint64_t selected_width_capacity = 0;
    uint64_t input_padded_value_bytes = 0;
    uint64_t output_padded_value_bytes = 0;
    uint64_t allocated_padded_value_bytes = 0;
    uint64_t cudnn_workspace_bytes = 0;
    // Read-only identity of the operation-local cuDNN workspace allocation.
    // Zero means this stage requires no workspace. Tests use this to check that
    // runtime width transitions never replace the stamp-time allocation.
    uintptr_t cudnn_workspace_state_id = 0;
    uint64_t width_capacity_count = 0;
    uint64_t prebuilt_cudnn_plan_count = 0;
    // Thor never constructs im2col/unfold storage for the padded path. cuDNN's
    // opaque execution-plan workspace is reported separately above.
    uint64_t explicit_unfold_workspace_bytes = 0;
};

class PaddedRaggedSequence;
struct RaggedConv1dPaddedForwardState;
struct RaggedConv1dPaddedBackwardDataState;
struct RaggedConv1dPaddedBackwardFilterState;

// Padded-region boundary adapters. Packing establishes the selected
// [B,C,1,W] view and writes only logical active values; its inactive tail remains
// undefined. Unpacking exports only logical active values and never reads or
// writes the undefined padded tail.
class StampedPaddedRaggedPack {
   public:
    StampedPaddedRaggedPack(CompiledPaddedRaggedSequenceLayout layout,
                            std::vector<uint64_t> width_capacities,
                            const Tensor& packed_values,
                            std::shared_ptr<PaddedRaggedSequence> padded_values,
                            const Stream& stream);

    void run();
    void runOn(Stream& run_stream) const;
    uint32_t gpuNum() const { return packed_values.getPlacement().getDeviceNum(); }
    [[nodiscard]] size_t preStampedWidthCount() const { return launch_plan_by_width.size(); }
    [[nodiscard]] static constexpr RaggedPartitionRequirement raggedPartitionRequirement() noexcept {
        return RaggedPartitionRequirement::HOST_EXTENT | RaggedPartitionRequirement::DEVICE_OFFSETS;
    }

   private:
    CompiledPaddedRaggedSequenceLayout layout;
    std::vector<uint64_t> width_capacities;
    Tensor packed_values;
    std::shared_ptr<PaddedRaggedSequence> padded_values;
    std::unordered_map<uint64_t, PaddedRaggedPackLaunchPlan> launch_plan_by_width;
    Stream stream;
};

// Physical preparation stage for padded ragged consumers that require the
// inactive selected-width tail to be canonical zero. The complete launch
// geometry for every allowed width is prepared while stamping; runtime only
// selects the already-built plan for the padded value's current width and
// consumes the canonical device offsets.
class StampedSanitizePaddedRaggedTail {
   public:
    StampedSanitizePaddedRaggedTail(std::shared_ptr<PaddedRaggedSequence> padded_values,
                                    std::vector<uint64_t> width_capacities,
                                    const Stream& stream);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const;
    [[nodiscard]] size_t preStampedWidthCount() const { return launch_plan_by_width.size(); }
    [[nodiscard]] static constexpr RaggedPartitionRequirement raggedPartitionRequirement() noexcept {
        return RaggedPartitionRequirement::DEVICE_OFFSETS;
    }

   private:
    std::shared_ptr<PaddedRaggedSequence> padded_values;
    std::vector<uint64_t> width_capacities;
    std::unordered_map<uint64_t, PaddedRaggedTailZeroLaunchPlan> launch_plan_by_width;
    Stream stream;
};

class StampedPaddedRaggedUnpack {
   public:
    StampedPaddedRaggedUnpack(CompiledPaddedRaggedSequenceLayout layout,
                              std::vector<uint64_t> width_capacities,
                              std::shared_ptr<PaddedRaggedSequence> padded_values,
                              Tensor packed_values,
                              const Stream& stream);

    void run();
    void runOn(Stream& run_stream) const;
    uint32_t gpuNum() const { return packed_values.getPlacement().getDeviceNum(); }
    [[nodiscard]] size_t preStampedWidthCount() const { return launch_plan_by_width.size(); }
    [[nodiscard]] static constexpr RaggedPartitionRequirement raggedPartitionRequirement() noexcept {
        return RaggedPartitionRequirement::DEVICE_OFFSETS;
    }

   private:
    CompiledPaddedRaggedSequenceLayout layout;
    std::vector<uint64_t> width_capacities;
    std::shared_ptr<PaddedRaggedSequence> padded_values;
    mutable Tensor packed_values;
    std::unordered_map<uint64_t, PaddedRaggedUnpackLaunchPlan> launch_plan_by_width;
    Stream stream;
};

// Retained padded-ragged valuewise execution. The compiled CUDA kernel is
// width-generic and pre-stamped once for every placement-defined W; runtime only
// selects the already-built invocation for the current retained region width.
// Padded inputs preserve undefined tails; no producer-side tail canonicalization
// is performed here.
class StampedPaddedRaggedPointwise {
   public:
    StampedPaddedRaggedPointwise(std::shared_ptr<CompiledEquation> compiled,
                                 std::vector<std::string> input_names,
                                 std::vector<PaddedRaggedPointwiseInputAccess> input_access,
                                 std::vector<RuntimeInputValue> static_inputs,
                                 std::vector<std::shared_ptr<PaddedRaggedSequence>> padded_inputs,
                                 std::vector<std::shared_ptr<PaddedRaggedSequence>> padded_outputs,
                                 std::vector<uint64_t> width_capacities,
                                 const Stream& stream);

    void run();
    void runOn(Stream& run_stream) const;
    void runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const;
    [[nodiscard]] uint32_t gpuNum() const;
    [[nodiscard]] bool requiresRuntimeScalars() const;
    [[nodiscard]] std::unordered_set<std::string> runtimeScalarNames() const;
    [[nodiscard]] size_t preStampedWidthCount() const { return invocation_by_width.size(); }
    // Used only while capturing a conditional CUDA graph after the retained
    // region has selected its current placement-defined W.
    [[nodiscard]] const StampedEquation& currentInvocationForCapture() const;
    [[nodiscard]] static constexpr RaggedPartitionRequirement raggedPartitionRequirement() noexcept {
        return RaggedPartitionRequirement::NONE;
    }

   private:
    std::shared_ptr<CompiledEquation> compiled;
    std::vector<std::string> input_names;
    std::vector<RuntimeInputValue> static_inputs;
    std::vector<std::shared_ptr<PaddedRaggedSequence>> padded_inputs;
    std::vector<std::shared_ptr<PaddedRaggedSequence>> padded_outputs;
    std::unordered_map<uint64_t, std::shared_ptr<StampedEquation>> invocation_by_width;
    Stream stream;
};

class StampedRaggedConv1dCausal {
   public:
    void run();
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const;

    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

    [[nodiscard]] RaggedConv1dStageDiagnostic diagnostic() const;
    // A captured graph node keeps its workspace address, so it cannot share the stream's scratch.
    void privatizeScratchForGraphCapture() const;

    StampedRaggedConv1dCausal(std::shared_ptr<CompiledRaggedConv1dCausal> compiled,
                              std::shared_ptr<PaddedRaggedSequence> padded_input,
                              const Tensor& filter,
                              const Tensor& row_offsets,
                              std::shared_ptr<PaddedRaggedSequence> padded_output,
                              const Stream& stream);

   private:
    const std::shared_ptr<CompiledRaggedConv1dCausal> compiled_ragged_conv1d_causal;
    const Tensor filter;
    const Tensor row_offsets;
    Stream stream;
    mutable std::shared_ptr<RaggedConv1dPaddedForwardState> padded_forward_state;
};

class StampedRaggedConv1dCausalBackwardData {
   public:
    void run();
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const;

    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

    [[nodiscard]] RaggedConv1dStageDiagnostic diagnostic() const;
    // A captured graph node keeps its workspace address, so it cannot share the stream's scratch.
    void privatizeScratchForGraphCapture() const;

    StampedRaggedConv1dCausalBackwardData(std::shared_ptr<CompiledRaggedConv1dCausalBackwardData> compiled,
                                          const Tensor& filter,
                                          std::shared_ptr<PaddedRaggedSequence> padded_grad_output,
                                          const Tensor& row_offsets,
                                          std::shared_ptr<PaddedRaggedSequence> padded_output,
                                          const Stream& stream);

   private:
    const std::shared_ptr<CompiledRaggedConv1dCausalBackwardData> compiled_ragged_conv1d_causal_backward_data;
    const Tensor filter;
    const Tensor row_offsets;
    Stream stream;
    mutable std::shared_ptr<RaggedConv1dPaddedBackwardDataState> padded_backward_data_state;
};

class StampedRaggedConv1dCausalBackwardFilter {
   public:
    void run();
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const;

    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

    [[nodiscard]] RaggedConv1dStageDiagnostic diagnostic() const;
    // A captured graph node keeps its workspace address, so it cannot share the stream's scratch.
    void privatizeScratchForGraphCapture() const;

    StampedRaggedConv1dCausalBackwardFilter(std::shared_ptr<CompiledRaggedConv1dCausalBackwardFilter> compiled,
                                            std::shared_ptr<PaddedRaggedSequence> padded_input,
                                            std::shared_ptr<PaddedRaggedSequence> padded_grad_output,
                                            const Tensor& row_offsets,
                                            const Tensor& output,
                                            const Stream& stream);

   private:
    const std::shared_ptr<CompiledRaggedConv1dCausalBackwardFilter> compiled_ragged_conv1d_causal_backward_filter;
    const Tensor row_offsets;
    mutable Tensor output;
    Stream stream;
    mutable std::shared_ptr<RaggedConv1dPaddedBackwardFilterState> padded_backward_filter_state;
};

// The scan kernel's op for an Expression scan op.
[[nodiscard]] SegmentedScanOp segmentedScanOpFor(ScanOp op);

class StampedScan {
   public:
    void run();
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    Tensor getValueOutputTensor() const { return value_output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalElementCount(uint64_t valid_example_count = 0) const noexcept;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

    StampedScan(std::shared_ptr<CompiledScan> compiled,
                const Tensor& input,
                const Tensor& output,
                const Stream& stream,
                std::optional<Tensor> segment_offsets = std::nullopt,
                std::optional<Tensor> value_output = std::nullopt);

   private:
    const std::shared_ptr<CompiledScan> compiled_scan;
    const Tensor input;
    mutable Tensor output;
    mutable Tensor value_output;
    const std::optional<Tensor> segment_offsets;
    bool has_value_output = false;
    Stream stream;
    std::shared_ptr<const SegmentedScan> segmented_scan;  // Thor's scan kernel, which runs every scan
};

class StampedSoftmax {
   public:
    void run();
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

    StampedSoftmax(std::shared_ptr<CompiledSoftmax> compiled,
                   std::unique_ptr<BuiltSoftmax> built,
                   const Tensor& input,
                   const Tensor& output,
                   const Stream& stream);
    StampedSoftmax(std::shared_ptr<CompiledSoftmax> compiled,
                   CudnnRaggedSoftmaxExecutionState ragged_state,
                   const Tensor& input,
                   const Tensor& output,
                   const Tensor& row_partition_offsets,
                   const Stream& stream);
    StampedSoftmax(std::shared_ptr<CompiledSoftmax> compiled,
                   CudnnRaggedSoftmaxExecutionState ragged_state,
                   const Tensor& y,
                   const Tensor& dy,
                   const Tensor& dx,
                   const Tensor& row_partition_offsets,
                   const Stream& stream);

   private:
    const std::shared_ptr<CompiledSoftmax> compiled_softmax;
    const std::unique_ptr<BuiltSoftmax> built_softmax;
    mutable std::optional<CudnnRaggedSoftmaxExecutionState> ragged_state;
    mutable Tensor input;
    std::optional<Tensor> grad_output;
    std::optional<Tensor> row_partition_offsets;
    Tensor output;
    Stream stream;

    const float alpha_1 = 1.0f;
    const float beta_0 = 0.0f;
    const void* alpha = &alpha_1;
    const void* beta = &beta_0;
};


struct RmsNormForwardState {
    Tensor inv_variance;
    bool retain_for_backward = false;
    bool has_valid_state = false;
    uint64_t packed_active_rows = 0;
    uint64_t packed_selected_rows = 0;
};

// Runtime-only statistics produced by the matching stamped training forward.
// This is never encoded in the saved model/expression. A backward stamp may
// share this state only after verifying the matching forward connection.
struct LayerNormForwardState {
    Tensor mean;
    Tensor inv_variance;
    bool retain_for_backward = false;
    bool has_valid_state = false;
    uint64_t packed_active_rows = 0;
    uint64_t packed_selected_rows = 0;
};

class StampedLayerNorm {
   public:
    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const { workspace.privatize("layernorm_forward_graph_capture"); }
    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }
    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;
    [[nodiscard]] uintptr_t executablePlanId() const;
    [[nodiscard]] CudnnFrontendPlanSelection planSelection() const;
    [[nodiscard]] size_t executablePlanCount() const noexcept { return forward_executable_plans.size(); }
    [[nodiscard]] std::vector<uintptr_t> executablePlanIds() const;
    [[nodiscard]] std::vector<CudnnFrontendPlanSelection> planSelections() const;
    // Called during placement/linking, never from runOn(). Replaces the local
    // inference executable family with training plans that produce statistics.
    void retainForwardStateForBackward();
    [[nodiscard]] std::shared_ptr<LayerNormForwardState> trainingForwardState() const noexcept {
        return forward_state;
    }
    [[nodiscard]] bool canProvideForwardStateFor(const CompiledLayerNormBackward& backward,
                                                const Tensor& backward_input,
                                                const Tensor& backward_scale,
                                                const Tensor& backward_dy,
                                                const std::optional<Tensor>& backward_row_partition_offsets) const;

    StampedLayerNorm(std::shared_ptr<CompiledLayerNorm> compiled,
                     Tensor input,
                     Tensor scale,
                     Tensor bias,
                     Tensor output,
                     const Stream& stream,
                     std::optional<Tensor> row_partition_offsets = std::nullopt,
                     std::shared_ptr<LayerNormForwardState> forward_state = nullptr);

   private:
    void prepareForwardExecutableFamily(bool training);
    [[nodiscard]] const CudnnLayerNormExecutablePlan& forwardExecutableForOuter(uint64_t outer) const;

    const std::shared_ptr<CompiledLayerNorm> compiled_layer_norm;
    const Tensor input;
    const Tensor scale;
    const Tensor bias;
    const std::optional<Tensor> row_partition_offsets;
    Tensor output;
    Stream stream;
    uint64_t packed_outer_per_row = 0;
    std::vector<uint64_t> packed_capacity_buckets;
    std::unordered_map<uint64_t, CudnnLayerNormExecutablePlan> forward_executable_plans;
    bool prepared_training_forward = false;
    std::shared_ptr<LayerNormForwardState> forward_state;
    mutable StageScratch workspace;
};

// Stamp-local executable backward for the three LayerNorm gradient routes.
// A backward must link to the *actual* forward stamp before it can execute;
// cuDNN statistics are never recomputed from a shadow forward.
class StampedLayerNormBackward {
   public:
    StampedLayerNormBackward(std::shared_ptr<CompiledLayerNormBackward> compiled,
                             const Tensor& input,
                             const Tensor& scale,
                             const Tensor& dY,
                             const Tensor& dX,
                             const Tensor& dScale,
                             const Tensor& dBias,
                             const Stream& stream,
                             std::optional<Tensor> row_partition_offsets = std::nullopt);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const { workspace.privatize("layernorm_backward_graph_capture"); }
    uint32_t gpuNum() const { return input.getPlacement().getDeviceNum(); }
    const std::vector<Tensor>& getOutputTensors() const noexcept { return outputs; }
    [[nodiscard]] size_t backwardExecutablePlanCount() const noexcept { return backward_executable_plans.size(); }
    [[nodiscard]] std::vector<uintptr_t> backwardExecutablePlanIds() const;
    [[nodiscard]] bool tryLinkForwardStateFrom(const std::shared_ptr<StampedLayerNorm>& forward);

   private:
    const std::shared_ptr<CompiledLayerNormBackward> compiled;
    const Tensor input;
    const Tensor scale;
    const Tensor dY;
    Tensor dX;
    Tensor dScale;
    Tensor dBias;
    const std::optional<Tensor> row_partition_offsets;
    Stream stream;
    const std::vector<Tensor> outputs;
    std::shared_ptr<LayerNormForwardState> saved_forward_state;
    std::unordered_map<uint64_t, CudnnLayerNormExecutablePlan> backward_executable_plans;
    std::optional<PackedLayerNormBackwardPlan> packed_backward_plan;
    mutable StageScratch workspace;
};

// Physical preparation stage for packed-row consumers that execute a larger
// capacity bucket than the current logical active-row count. This stage mutates
// only the inactive bucket slack of an existing packed tensor; it does not
// produce a new logical value. Expression inserts and shares one such stage per
// physical packed value so read-only consumers never hide in-place writes in
// their own run methods.
class StampedSanitizePackedTail {
   public:
    // min_bucket_rows: the smallest bucket its consumers select (makeRaggedMatmulCapacityBuckets(capacity, min)).
    StampedSanitizePackedTail(const Tensor& tensor,
                              const Tensor& row_partition_offsets,
                              uint64_t ragged_batch_size,
                              uint64_t packed_row_capacity,
                              const Stream& stream,
                              uint64_t min_bucket_rows = 1);

    // A consumer added while stamping selects buckets of at least min_bucket_rows rows: from then on the stage zeroes up
    // to those buckets. Zeroing more rows past the active ones than another consumer reads is harmless.
    void requireMinBucketRows(uint64_t min_bucket_rows);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const { return tensor.getPlacement().getDeviceNum(); }
    [[nodiscard]] static constexpr RaggedPartitionRequirement raggedPartitionRequirement() noexcept {
        return RaggedPartitionRequirement::HOST_EXTENT;
    }

   private:
    const Tensor tensor;
    const Tensor row_partition_offsets;
    const uint64_t ragged_batch_size;
    const uint64_t packed_row_capacity;
    const uint64_t elements_per_packed_row;
    uint64_t min_bucket_rows;
    std::vector<uint64_t> capacity_buckets;
    Stream stream;
};

// Copies a strided span into a dense tensor of its own, for a consumer that reads dense storage (every stage but fused
// kernels, plain MATMUL operands and reductions). Expression inserts one per span value that such a consumer reads, and
// shares it among them.
class StampedDenseCopy {
   public:
    StampedDenseCopy(const StridedSpan& source, const Tensor& destination, const Stream& stream);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const { return destination.getPlacement().getDeviceNum(); }
    Tensor getOutputTensor() const { return destination; }

   private:
    const StridedSpan source;
    Tensor destination;
    Stream stream;
    DenseCopyPlan plan;  // 1388: stamped once (StridedCopy.h)
};

// A plain MATMUL whose matrices are a row by a column (M = N = 1), stamped as Thor's batched dot product
// (BatchedDot.h) instead of cuBLASLt. The operands are the matmul's own spans; the output is its dense tensor.
class StampedBatchedDot {
   public:
    StampedBatchedDot(const BatchedDotPlan& plan,
                      const StridedSpan& lhs,
                      const StridedSpan& rhs,
                      const Tensor& output,
                      const Stream& stream)
        : plan(plan), lhs(lhs), rhs(rhs), output(output), stream(stream) {}

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const { launchBatchedDot(plan, lhs, rhs, output, run_stream); }

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }
    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] const BatchedDotPlan& getPlan() const { return plan; }

   private:
    const BatchedDotPlan plan;
    const StridedSpan lhs;
    const StridedSpan rhs;
    Tensor output;
    Stream stream;
};

class StampedRmsNorm {
   public:
    void run();
    void runOn(Stream& run_stream) const;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const { workspace.privatize("rmsnorm_forward_graph_capture"); }

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;
    std::shared_ptr<RmsNormForwardState> getForwardState() const { return forward_state; }
    [[nodiscard]] uint64_t workspaceSizeInBytes() const {
        return workspace.bytes();
    }
    [[nodiscard]] const void* workspaceAddress() const {
        return reinterpret_cast<const void*>(workspace.identity());
    }
    [[nodiscard]] size_t executablePlanCount() const noexcept { return forward_executable_plans.size(); }
    [[nodiscard]] std::vector<uintptr_t> executablePlanIds() const;
    [[nodiscard]] std::vector<CudnnFrontendPlanSelection> planSelections() const;
    [[nodiscard]] std::optional<PackedRowConsumerDiagnostic> packedRowConsumerDiagnostic() const;
    bool canProvideForwardStateFor(const CompiledRmsNormBackward& backward,
                                   const Tensor& input_tensor,
                                   const Tensor& scale_tensor,
                                   const Tensor& dy_tensor,
                                   const std::optional<Tensor>& backward_row_partition_offsets) const;
    void retainForwardStateForBackward();

    StampedRmsNorm(std::shared_ptr<CompiledRmsNorm> compiled,
                   const Tensor& input,
                   const Tensor& scale,
                   const Tensor& output,
                   const Stream& stream,
                   std::optional<Tensor> row_partition_offsets = std::nullopt,
                   std::shared_ptr<RmsNormForwardState> forward_state = nullptr,
                   bool packed_tail_prepared_externally = false);

   private:
    const std::shared_ptr<CompiledRmsNorm> compiled_rms_norm;
    const Tensor input;
    const Tensor scale;
    const std::optional<Tensor> row_partition_offsets;
    Tensor output;
    Stream stream;
    std::shared_ptr<RmsNormForwardState> forward_state;
    const bool packed_tail_prepared_externally;
    // Dense RMSNorm has one entry. Packed RMSNorm owns the entire finite
    // outer-size family selected by runtime row capacity. Global state contains
    // only immutable selections; every executable here belongs to this stamp.
    std::unordered_map<uint64_t, CudnnRmsNormExecutablePlan> forward_executable_plans;
    bool prepared_training_forward = false;
    // One workspace is sized to the maximum requirement across the
    // operation-local finite executable family.
    mutable StageScratch workspace;

    void prepareForwardExecutableFamily(bool training);
    [[nodiscard]] const CudnnRmsNormExecutablePlan& forwardExecutableForOuter(uint64_t outer) const;
};

class StampedRmsNormBackward {
   public:
    void run();
    void runOn(Stream& run_stream) const;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const { backward_workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const { backward_workspace.privatize("rmsnorm_backward_graph_capture"); }

    uint32_t gpuNum() const { return dX.getPlacement().getDeviceNum(); }
    const std::vector<Tensor>& getOutputTensors() const { return outputs; }

    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;
    [[nodiscard]] uint64_t backwardWorkspaceSizeInBytes() const {
        return backward_workspace.bytes();
    }
    [[nodiscard]] size_t backwardExecutablePlanCount() const noexcept { return backward_executable_plans.size(); }
    [[nodiscard]] std::vector<uintptr_t> backwardExecutablePlanIds() const;
    [[nodiscard]] std::vector<CudnnFrontendPlanSelection> backwardPlanSelections() const;
    bool tryLinkForwardStateFrom(const std::shared_ptr<StampedRmsNorm>& forward);

    StampedRmsNormBackward(std::shared_ptr<CompiledRmsNormBackward> compiled,
                           const Tensor& input,
                           const Tensor& scale,
                           const Tensor& dY,
                           const Tensor& dX,
                           const Tensor& dScale,
                           const Stream& stream,
                           std::optional<Tensor> row_partition_offsets = std::nullopt,
                           std::shared_ptr<RmsNormForwardState> saved_forward_state = nullptr,
                           bool packed_tails_prepared_externally = false);

   private:
    const std::shared_ptr<CompiledRmsNormBackward> compiled_rms_norm_backward;
    const Tensor input;
    const Tensor scale;
    const Tensor dY;
    Tensor dX;
    Tensor dScale;
    const std::optional<Tensor> row_partition_offsets;
    Stream stream;
    std::vector<Tensor> outputs;
    std::shared_ptr<RmsNormForwardState> saved_forward_state;
    const bool packed_tails_prepared_externally;
    // Dense backward has one plan. Packed backward owns one local executable
    // per finite selected outer size. Backward never owns a private forward
    // executable: the cuDNN invVariance statistic must come from the matching
    // real training forward via linkRmsNormBackwardStatesFrom().
    std::unordered_map<uint64_t, CudnnRmsNormExecutablePlan> backward_executable_plans;
    mutable StageScratch backward_workspace;

    void prepareBackwardExecutableFamilies();
    [[nodiscard]] const CudnnRmsNormExecutablePlan& backwardExecutableForOuter(uint64_t outer) const;
};


class StampedEmbeddingLookup {
   public:
    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }

    StampedEmbeddingLookup(std::shared_ptr<CompiledEmbeddingLookup> compiled,
                           const Tensor& indices,
                           const Tensor& weights,
                           const Tensor& output,
                           const Stream& stream,
                           std::vector<Tensor> epilogue_inputs = {});

   private:
    const std::shared_ptr<CompiledEmbeddingLookup> compiled_embedding_lookup;
    const Tensor indices;
    const Tensor weights;
    mutable Tensor output;
    Stream stream;
    std::vector<Tensor> epilogue_inputs;
    std::shared_ptr<PreparedEmbeddingForward> prepared_forward;
};

class StampedMatmul {
   public:
    void run();
    void runOn(Stream& run_stream) const;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const { workspace.privatize("matmul_graph_capture"); }
    void runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const;

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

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
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const noexcept;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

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

struct AttentionForwardState {
    Tensor output;
    Tensor stats;
    bool retain_for_backward = false;
    bool has_valid_stats = false;
};

// Direct handles to the physical values produced/consumed by one real Attention
// forward stage. These are retention aliases, not materialized copies: Q/K/V are
// the exact post-projection/post-RoPE tensors consumed by SDPA, O is the exact
// pre-output-projection tensor produced by SDPA, and forward_state owns the cuDNN
// statistics generated by that same forward execution.
struct RetainedAttentionForwardValues {
    Tensor q;
    Tensor k;
    Tensor v;
    Tensor o;
    std::shared_ptr<AttentionForwardState> forward_state;

    [[nodiscard]] bool complete() const {
        return q.isInitialized() && k.isInitialized() && v.isInitialized() && o.isInitialized() &&
               forward_state != nullptr && forward_state->stats.isInitialized();
    }
};

class StampedAttention {
   public:
    void run();
    void runOn(Stream& run_stream) const;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const { workspace.privatize("attention_forward_graph_capture"); }

    // Runtime logical FLOP accounting for ragged Attention.  The compiled
    // stage's static FLOP count is capacity based because row lengths are not
    // known while stamping.  Once a batch has published its row-partition host
    // mirrors, report only score pairs belonging to logical rows.  Dense
    // Attention deliberately keeps using the existing static accounting.
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

    Tensor getQueryTensor() const { return q; }
    Tensor getKeyTensor() const { return k; }
    Tensor getValueTensor() const { return v; }
    Tensor getOutputTensor() const { return output; }
    std::shared_ptr<AttentionForwardState> getForwardState() const { return forward_state; }
    [[nodiscard]] uint64_t workspaceSizeInBytes() const {
        return workspace.bytes();
    }
    [[nodiscard]] const void* workspaceAddress() const {
        return reinterpret_cast<const void*>(workspace.identity());
    }
    [[nodiscard]] uintptr_t executableId() const {
        return forward_plan.has_value() ? forward_plan->executableId() : 0;
    }
    [[nodiscard]] const CudnnFrontendPlanSelection& planSelection() const {
        if (!forward_plan.has_value())
            throw std::runtime_error("StampedAttention has no prepared forward executable plan.");
        return forward_plan->selection();
    }

    bool canProvideForwardStateFor(const CompiledAttentionBackward& backward,
                                   const Tensor& q_tensor,
                                   const Tensor& k_tensor,
                                   const Tensor& v_tensor,
                                   const std::optional<Tensor>& bias_tensor,
                                   const std::optional<Tensor>& seq_len_q_tensor,
                                   const std::optional<Tensor>& seq_len_kv_tensor,
                                   const std::optional<Tensor>& q_ragged_offsets_tensor,
                                   const std::optional<Tensor>& kv_ragged_offsets_tensor,
                                   const std::optional<Tensor>& dropout_seed_tensor,
                                   const std::optional<Tensor>& dropout_offset_tensor,
                                   const Tensor& dO_tensor) const;
    void retainForwardStateForBackward();

    StampedAttention(std::shared_ptr<CompiledAttention> compiled,
                     const Tensor& q,
                     const Tensor& k,
                     const Tensor& v,
                     const std::optional<Tensor>& bias,
                     const std::optional<Tensor>& seq_len_q,
                     const std::optional<Tensor>& seq_len_kv,
                     const std::optional<Tensor>& q_ragged_offsets,
                     const std::optional<Tensor>& kv_ragged_offsets,
                     const std::optional<CudnnRaggedAttentionScratch>& ragged_scratch,
                     const std::optional<Tensor>& page_table_k,
                     const std::optional<Tensor>& page_table_v,
                     const std::optional<Tensor>& dropout_seed,
                     const std::optional<Tensor>& dropout_offset,
                     const std::optional<Tensor>& descale_q,
                     const std::optional<Tensor>& descale_k,
                     const std::optional<Tensor>& descale_v,
                     const std::optional<Tensor>& descale_s,
                     const std::optional<Tensor>& scale_s,
                     const std::optional<Tensor>& scale_o,
                     const std::optional<Tensor>& amax_s,
                     const std::optional<Tensor>& amax_o,
                     const Tensor& output,
                     const Stream& stream,
                     std::shared_ptr<AttentionForwardState> forward_state = nullptr);

   private:
    const std::shared_ptr<CompiledAttention> compiled_attention;
    const Tensor q;
    const Tensor k;
    const Tensor v;
    const std::optional<Tensor> bias;
    const std::optional<Tensor> seq_len_q;
    const std::optional<Tensor> seq_len_kv;
    const std::optional<Tensor> q_ragged_offsets;
    const std::optional<Tensor> kv_ragged_offsets;
    const std::optional<CudnnRaggedAttentionScratch> ragged_scratch;
    const std::optional<Tensor> page_table_k;
    const std::optional<Tensor> page_table_v;
    const std::optional<Tensor> dropout_seed;
    const std::optional<Tensor> dropout_offset;
    const std::optional<Tensor> descale_q;
    const std::optional<Tensor> descale_k;
    const std::optional<Tensor> descale_v;
    const std::optional<Tensor> descale_s;
    const std::optional<Tensor> scale_s;
    const std::optional<Tensor> scale_o;
    const std::optional<Tensor> amax_s;
    const std::optional<Tensor> amax_o;
    Tensor output;
    Stream stream;
    std::shared_ptr<AttentionForwardState> forward_state;
    // The finalized Frontend executable and mutable scratch are both owned by
    // this independently executable stamped forward stage.
    std::optional<CudnnAttentionExecutablePlan> forward_plan;
    mutable StageScratch workspace;
};

class StampedAttentionBackward {
   public:
    void run();
    void runOn(Stream& run_stream) const;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const { backward_workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const { backward_workspace.privatize("attention_backward_graph_capture"); }

    // Physical/runtime estimate preserves the cuDNN full-backward convention;
    // logical work below follows only gradient routes authored by the graph.
    [[nodiscard]] std::optional<uint64_t> runtimePhysicalFlopCount() const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

    uint32_t gpuNum() const { return dQ.getPlacement().getDeviceNum(); }

    const std::vector<Tensor>& getOutputTensors() const { return outputs; }

    [[nodiscard]] uint64_t backwardWorkspaceSizeInBytes() const {
        return backward_workspace.bytes();
    }
    // Attention backward has no forward-replay executable or workspace.  Keep
    // these zero-valued diagnostics so structural tests can guard that contract.
    [[nodiscard]] uint64_t fallbackForwardWorkspaceSizeInBytes() const { return 0; }
    [[nodiscard]] uintptr_t backwardExecutableId() const {
        return backward_plan.has_value() ? backward_plan->executableId() : 0;
    }
    [[nodiscard]] uintptr_t fallbackForwardExecutableId() const { return 0; }
    [[nodiscard]] bool hasLinkedForwardState() const noexcept { return saved_forward_state != nullptr; }
    [[nodiscard]] uintptr_t linkedForwardStateId() const noexcept {
        return reinterpret_cast<uintptr_t>(saved_forward_state.get());
    }
    [[nodiscard]] bool hasFallbackForwardScratchState() const noexcept {
        return oScratch.isInitialized() || stats.isInitialized();
    }
    bool tryLinkForwardStateFrom(const std::shared_ptr<StampedAttention>& forward);

    StampedAttentionBackward(std::shared_ptr<CompiledAttentionBackward> compiled,
                             const Tensor& q,
                             const Tensor& k,
                             const Tensor& v,
                             const std::optional<Tensor>& bias,
                             const std::optional<Tensor>& seq_len_q,
                             const std::optional<Tensor>& seq_len_kv,
                             const std::optional<Tensor>& q_ragged_offsets,
                             const std::optional<Tensor>& kv_ragged_offsets,
                             const std::optional<CudnnRaggedAttentionScratch>& ragged_scratch,
                             const std::optional<Tensor>& dropout_seed,
                             const std::optional<Tensor>& dropout_offset,
                             const Tensor& dO,
                             const Tensor& dQ,
                             const Tensor& dK,
                             const Tensor& dV,
                             const Tensor& oScratch,
                             const Tensor& stats,
                             const std::optional<Tensor>& dBiasScratch,
                             const Stream& stream,
                             std::shared_ptr<AttentionForwardState> saved_forward_state = nullptr);

   private:
    const std::shared_ptr<CompiledAttentionBackward> compiled_attention_backward;
    const Tensor q;
    const Tensor k;
    const Tensor v;
    const std::optional<Tensor> bias;
    const std::optional<Tensor> seq_len_q;
    const std::optional<Tensor> seq_len_kv;
    const std::optional<Tensor> q_ragged_offsets;
    const std::optional<Tensor> kv_ragged_offsets;
    const std::optional<CudnnRaggedAttentionScratch> ragged_scratch;
    const std::optional<Tensor> dropout_seed;
    const std::optional<Tensor> dropout_offset;
    const Tensor dO;
    Tensor dQ;
    Tensor dK;
    Tensor dV;
    Tensor oScratch;
    Tensor stats;
    std::optional<Tensor> dBiasScratch;
    Stream stream;
    std::shared_ptr<AttentionForwardState> saved_forward_state;
    std::vector<Tensor> outputs;
    // Only the true backward executable is prepared. oScratch/stats may exist
    // transiently while a cross-plan backward is stamped, solely to provide
    // descriptors to cuDNN prepareBackward(); runOn() never consumes them.
    // linkAttentionBackwardStatesFrom() releases them after binding the matching
    // retained real-forward state.
    std::optional<CudnnAttentionExecutablePlan> backward_plan;
    mutable StageScratch backward_workspace;
};

class StampedConvolution {
   public:
    void run();
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output.storage.tensor; }
    [[nodiscard]] CudnnFrontendConvolutionOwnershipDiagnostic ownershipDiagnostic() const;

    StampedConvolution(std::shared_ptr<CompiledConvolution> compiled,
                       std::shared_ptr<BuiltConvolution> built,
                       const ConvolutionOperand& input,
                       const ConvolutionOperand& filter,
                       const ConvolutionOperand& output,
                       const Stream& stream,
                       StageScratch workspace);

    // A captured graph node keeps its workspace address, so it cannot share the stream's scratch.
    void privatizeScratchForGraphCapture() const { workspace.privatize("convolution_forward_graph_capture"); }

   private:
    const std::shared_ptr<CompiledConvolution> compiled_convolution;
    const std::shared_ptr<BuiltConvolution> built_convolution;
    const ConvolutionOperand input;
    const ConvolutionOperand filter;
    const ConvolutionOperand output;
    Stream stream;
    const StageScratch workspace;
};

class StampedConvolutionBackward {
   public:
    void run();
    void runOn(Stream& run_stream) const;

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output.storage.tensor; }
    [[nodiscard]] CudnnFrontendConvolutionOwnershipDiagnostic ownershipDiagnostic() const;

    StampedConvolutionBackward(std::shared_ptr<CompiledConvolutionBackward> compiled,
                               std::shared_ptr<BuiltConvolution> built,
                               const ConvolutionOperand& input,
                               const ConvolutionOperand& grad_output,
                               const ConvolutionOperand& output,
                               const Stream& stream,
                               StageScratch workspace);

    void privatizeScratchForGraphCapture() const { workspace.privatize("convolution_backward_graph_capture"); }

   private:
    const std::shared_ptr<CompiledConvolutionBackward> compiled_convolution_backward;
    const std::shared_ptr<BuiltConvolution> built_convolution;
    const ConvolutionOperand input;
    const ConvolutionOperand grad_output;
    const ConvolutionOperand output;
    Stream stream;
    const StageScratch workspace;
};


class StampedScanMinMaxBackward {
   public:
    void run();
    void runOn(Stream& run_stream);

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

    StampedScanMinMaxBackward(std::shared_ptr<CompiledScanMinMaxBackward> compiled,
                              const Tensor& input,
                              const Tensor& grad_output,
                              const Tensor& output,
                              const Stream& stream,
                              std::optional<Tensor> segment_offsets = std::nullopt);

   private:
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalElementCount(uint64_t valid_example_count) const noexcept;

    const std::shared_ptr<CompiledScanMinMaxBackward> compiled_scan_minmax_backward;
    const Tensor input;
    const Tensor grad_output;
    Tensor output;
    const std::optional<Tensor> segment_offsets;
    Stream stream;
    std::shared_ptr<const ScanMinMaxBackward> backward;  // Thor's fused kernel: x and dy in, dx out
};

class StampedReduceMinMaxBackward {
   public:
    void run();
    void runOn(Stream& run_stream);

    uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

    // Dense only: reads the winners the matching forward min / max keeps, and drops this stage's own ARG reduction of
    // the input. False (nothing changed) when `forward` is not this stage's reduction. An unlinked stage reduces the
    // input itself.
    [[nodiscard]] bool tryLinkForwardWinnersFrom(const std::shared_ptr<StampedReduction>& forward);
    // Segmented only: as above, from the matching forward segment min / max.
    [[nodiscard]] bool tryLinkForwardWinnersFrom(const std::shared_ptr<StampedSegmentedReduction>& forward);
    [[nodiscard]] bool readsForwardWinners() const noexcept { return linked_forward_winners; }
    // True when one pass writes the whole gradient (launchReduceMinMaxBackwardFused; segmented:
    // launchSegmentedReduceMinMaxBackwardFused).
    [[nodiscard]] bool writesGradientInOnePass() const noexcept { return fused_gradient; }

    StampedReduceMinMaxBackward(std::shared_ptr<BuiltReduction> built,
                                const StridedSpan& input,
                                const Tensor& grad_output,
                                const Tensor& output,
                                const Tensor& indices,
                                const Stream& stream);

    StampedReduceMinMaxBackward(ArgReductionOp segmented_op,
                                const Tensor& input,
                                const Tensor& grad_output,
                                const Tensor& output,
                                const Tensor& indices,
                                const Tensor& segment_offsets,
                                const Stream& stream);

   private:
    const std::shared_ptr<BuiltReduction> built_reduction;
    // The dense variant re-reduces its forward input in place (a span reads like a tensor); the segmented one reads a
    // dense tensor.
    const StridedSpan input;
    const Tensor grad_output;
    Tensor output;
    // This stage's own, or the forward's once linked.
    Tensor indices;
    const std::optional<Tensor> segment_offsets;
    // Null once the forward's winners are linked.
    std::shared_ptr<StampedArgReducer> cub_arg_reduction;
    std::shared_ptr<StampedSegmentedArgReducer> cub_segmented_arg_reduction;
    uint64_t segmented_elements_per_value = 1;
    std::optional<ArgReductionOp> segmented_arg_op;
    ReduceMinMaxBackwardScatterPlan scatter_plan;
    bool linked_forward_winners = false;
    bool fused_gradient = false;
    Stream stream;
};


class StampedInPlaceRope {
   public:
    StampedInPlaceRope(std::shared_ptr<CompiledInPlaceRope> compiled, std::vector<Tensor> tensors, const Stream& stream)
        : compiled(std::move(compiled)), tensors(std::move(tensors)), stream(stream) {
        if (!this->compiled) {
            throw std::runtime_error("StampedInPlaceRope requires a compiled plan.");
        }
        if (this->compiled->tensors.size() != this->tensors.size()) {
            throw std::runtime_error("StampedInPlaceRope tensor count mismatch.");
        }
    }

    [[nodiscard]] uint32_t gpuNum() const {
        if (tensors.empty()) {
            throw std::runtime_error("StampedInPlaceRope has no tensors.");
        }
        return static_cast<uint32_t>(tensors.front().getPlacement().getDeviceNum());
    }

    [[nodiscard]] const Tensor& outputTensor(size_t idx) const {
        if (idx >= tensors.size()) {
            throw std::runtime_error("StampedInPlaceRope output index out of range.");
        }
        return tensors[idx];
    }

    void runOn(Stream& run_stream) const {
        std::vector<RotaryPositionEmbeddingOptions> options;
        options.reserve(compiled->tensors.size());
        for (const CompiledInPlaceRopeTensor& tensor : compiled->tensors) {
            options.push_back(tensor.options);
        }
        std::vector<Tensor> mutable_tensors = tensors;
        runGroupedInPlaceRotaryPositionEmbedding(mutable_tensors, options, run_stream);
    }

   private:
    std::shared_ptr<CompiledInPlaceRope> compiled;
    std::vector<Tensor> tensors;
    Stream stream;
};

class StampedConditional {
   public:
    StampedConditional(std::shared_ptr<StampedExecutionPlan> predicate_plan,
                       std::shared_ptr<StampedExecutionPlan> then_plan,
                       std::shared_ptr<StampedExecutionPlan> else_plan,
                       std::vector<std::string> output_names,
                       const Stream& stream,
                       bool defer_graph_build = false);

    void run();
    void run(const std::unordered_map<std::string, float>& runtime_scalars);
    void runOn(Stream& run_stream) const;
    void runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const;
    [[nodiscard]] bool requiresRuntimeScalars() const;
    [[nodiscard]] std::unordered_set<std::string> runtimeScalarNames() const;
    uint32_t gpuNum() const;

    // Graph-level conditional retained-forward state is owned by the exact
    // stamped child plan that produces it. These accessors let the enclosing
    // execution plan resolve a branch-qualified retained value recursively.
    [[nodiscard]] StampedExecutionPlan& predicatePlan() { return *predicate_plan; }
    [[nodiscard]] const StampedExecutionPlan& predicatePlan() const { return *predicate_plan; }
    [[nodiscard]] StampedExecutionPlan& thenPlan() { return *then_plan; }
    [[nodiscard]] const StampedExecutionPlan& thenPlan() const { return *then_plan; }
    [[nodiscard]] StampedExecutionPlan& elsePlan() { return *else_plan; }
    [[nodiscard]] const StampedExecutionPlan& elsePlan() const { return *else_plan; }

    // Re-capture the conditional CUDA graph after stamp-time mutation of child
    // execution state (for example, linking RMSNorm/Attention backward to its
    // matching real-forward provider). This is a stamping operation; runOn()
    // never prepares or rebuilds graphs.
    void rebuildGraph();

   private:
    friend struct detail::ConditionalGraphCaptureAccess;

    std::shared_ptr<StampedExecutionPlan> predicate_plan;
    std::shared_ptr<StampedExecutionPlan> then_plan;
    std::shared_ptr<StampedExecutionPlan> else_plan;
    std::vector<std::string> output_names;
    Stream stream;
    mutable CudaGraphExecutable conditional_graph;
    mutable std::vector<detail::ConditionalRuntimeScalarKernelBinding> runtime_scalar_kernel_bindings;
};

struct RuntimeRaggedFusedFlopAccounting {
    Tensor row_partition_offsets;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t flops_per_active_value = 0;
    uint64_t fixed_flops_when_nonempty = 0;

    // valid_example_count==0 means the complete logical row partition.  A
    // non-zero prefix uses authoritative hostOffsets[valid_example_count]; no
    // device payload is inspected for telemetry.
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const noexcept;
};

struct RuntimeRaggedFusedByteAccounting {
    Tensor row_partition_offsets;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t bytes_per_active_value = 0;
    uint64_t fixed_bytes_when_nonempty = 0;

    // Mirrors RuntimeRaggedFusedFlopAccounting over logical tensor bytes.  The
    // runtime extent is resolved exclusively from authoritative host row-
    // partition metadata, so this accounting never introduces D2H traffic or a
    // synchronization point.
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;
};

struct StampedExecutionStage {
    enum class Kind {
        FusedKernel,
        CudaKernel,
        Reduction,
        ArgMinMax,
        SegmentedReduction,
        SegmentedBroadcast,
        PaddedRaggedPack,
        PaddedRaggedPointwise,
        RaggedConv1dCausal,
        RaggedConv1dCausalBackwardData,
        PaddedRaggedUnpack,
        Scan,
        Softmax,
        SanitizePackedTail,
        SanitizePaddedRaggedTail,
        RmsNorm,
        LayerNorm,
        LayerNormBackward,
        RmsNormBackward,
        EmbeddingLookup,
        Matmul,
        DependencyBarrier,
        InPlaceRope,
        Attention,
        AttentionBackward,
        Convolution,
        ConvolutionBackward,
        ReduceMinMaxBackward,
        ScanMinMaxBackward,
        Conditional,
        RaggedConv1dCausalBackwardFilter,
        DenseCopy,
        BatchedDot,
        DirectConv1d,
        DirectConv1dBackward
    };
    static std::string kindToString(const Kind kind) {
        switch (kind) {
            case Kind::FusedKernel:
                return "FusedKernel";
            case Kind::CudaKernel:
                return "CudaKernel";
            case Kind::Reduction:
                return "Reduction";
            case Kind::ArgMinMax:
                return "ArgMinMax";
            case Kind::SegmentedReduction:
                return "SegmentedReduction";
            case Kind::SegmentedBroadcast:
                return "SegmentedBroadcast";
            case Kind::PaddedRaggedPack:
                return "PaddedRaggedPack";
            case Kind::PaddedRaggedPointwise:
                return "PaddedRaggedPointwise";
            case Kind::RaggedConv1dCausal:
                return "RaggedConv1dCausal";
            case Kind::RaggedConv1dCausalBackwardData:
                return "RaggedConv1dCausalBackwardData";
            case Kind::RaggedConv1dCausalBackwardFilter:
                return "RaggedConv1dCausalBackwardFilter";
            case Kind::PaddedRaggedUnpack:
                return "PaddedRaggedUnpack";
            case Kind::Scan:
                return "Scan";
            case Kind::Softmax:
                return "Softmax";
            case Kind::SanitizePackedTail:
                return "SanitizePackedTail";
            case Kind::SanitizePaddedRaggedTail:
                return "SanitizePaddedRaggedTail";
            case Kind::RmsNorm:
                return "RmsNorm";
            case Kind::LayerNorm:
                return "LayerNorm";
            case Kind::LayerNormBackward:
                return "LayerNormBackward";
            case Kind::RmsNormBackward:
                return "RmsNormBackward";
            case Kind::EmbeddingLookup:
                return "EmbeddingLookup";
            case Kind::Matmul:
                return "Matmul";
            case Kind::DependencyBarrier:
                return "DependencyBarrier";
            case Kind::InPlaceRope:
                return "InPlaceRope";
            case Kind::Attention:
                return "Attention";
            case Kind::AttentionBackward:
                return "AttentionBackward";
            case Kind::Convolution:
                return "Convolution";
            case Kind::ConvolutionBackward:
                return "ConvolutionBackward";
            case Kind::ReduceMinMaxBackward:
                return "ReduceMinMaxBackward";
            case Kind::ScanMinMaxBackward:
                return "ScanMinMaxBackward";
            case Kind::Conditional:
                return "Conditional";
            case Kind::DenseCopy:
                return "DenseCopy";
            case Kind::BatchedDot:
                return "BatchedDot";
            case Kind::DirectConv1d:
                return "DirectConv1d";
            case Kind::DirectConv1dBackward:
                return "DirectConv1dBackward";
        }
        return "<unknown>";
    }

    const Kind kind;

    std::vector<uint32_t> dependency_stage_indices;
    const uint32_t gpu_num;
    const uint64_t flop_count = 0;
    const std::optional<RuntimeRaggedFusedFlopAccounting> runtime_ragged_fused_flop_accounting = std::nullopt;

    // LWA-2A sidecar: pre-CSE logical FLOPs for the authored model
    // computation represented by this physical stage. Existing flopCount()
    // remains the post-CSE physical-plan estimate until the later telemetry
    // migration explicitly switches consumers.
    const std::optional<uint64_t> logical_flop_count = std::nullopt;
    const std::optional<RuntimeRaggedFusedFlopAccounting> logical_runtime_ragged_fused_flop_accounting = std::nullopt;

    // LWA-4A sidecar: runtime-active authored logical bytes for fused/valuewise
    // ragged work.  The fixed logical_byte_count remains the fallback for dense
    // work or when no authoritative host partition has been published.
    const std::optional<RuntimeRaggedFusedByteAccounting> logical_runtime_ragged_fused_byte_accounting = std::nullopt;

    // LWA-3A/3B sidecar: authored fixed-shape logical tensor bytes for fused
    // and dedicated expression work. Runtime-active ragged stages override this
    // fallback using authoritative host semantic extent. This is model-work
    // accounting, not physical memory traffic; workspace/scratch/cache effects
    // do not belong here.
    const uint64_t logical_byte_count = 0;
#ifdef THOR_DEBUG
    // BR0: provenance is stamped from the source PhysicalExpression after the
    // stage object is constructed. It is diagnostic-only and intentionally
    // does not participate in compilation/cache keys or runtime semantics.
    ExpressionExecutionProvenance execution_provenance = ExpressionExecutionProvenance::Forward;
#endif

    const std::shared_ptr<StampedEquation> kernel = nullptr;
    const std::shared_ptr<StampedCudaKernel> cuda_kernel = nullptr;
    const std::shared_ptr<StampedReduction> reduction = nullptr;
    const std::shared_ptr<StampedArgMinMax> arg_minmax = nullptr;
    const std::shared_ptr<StampedSegmentedReduction> segmented_reduction = nullptr;
    const std::shared_ptr<StampedSegmentedBroadcast> segmented_broadcast = nullptr;
    const std::shared_ptr<StampedPaddedRaggedPack> padded_ragged_pack = nullptr;
    const std::shared_ptr<StampedPaddedRaggedPointwise> padded_ragged_pointwise = nullptr;
    const std::shared_ptr<StampedRaggedConv1dCausal> ragged_conv1d_causal = nullptr;
    const std::shared_ptr<StampedRaggedConv1dCausalBackwardData> ragged_conv1d_causal_backward_data = nullptr;
    const std::shared_ptr<StampedRaggedConv1dCausalBackwardFilter> ragged_conv1d_causal_backward_filter = nullptr;
    const std::shared_ptr<StampedPaddedRaggedUnpack> padded_ragged_unpack = nullptr;
    const std::shared_ptr<StampedScan> scan = nullptr;
    const std::shared_ptr<StampedSoftmax> softmax = nullptr;
    const std::shared_ptr<StampedSanitizePackedTail> sanitize_packed_tail = nullptr;
    const std::shared_ptr<StampedSanitizePaddedRaggedTail> sanitize_padded_ragged_tail = nullptr;
    const std::shared_ptr<StampedRmsNorm> rms_norm = nullptr;
    const std::shared_ptr<StampedLayerNorm> layer_norm = nullptr;
    const std::shared_ptr<StampedLayerNormBackward> layer_norm_backward = nullptr;
    const std::shared_ptr<StampedRmsNormBackward> rms_norm_backward = nullptr;
    const std::shared_ptr<StampedEmbeddingLookup> embedding_lookup = nullptr;
    const std::shared_ptr<StampedMatmul> matmul = nullptr;
    const std::shared_ptr<StampedInPlaceRope> in_place_rope = nullptr;
    const std::shared_ptr<StampedAttention> attention = nullptr;
    const std::shared_ptr<StampedAttentionBackward> attention_backward = nullptr;
    const std::shared_ptr<StampedConvolution> convolution = nullptr;
    const std::shared_ptr<StampedConvolutionBackward> convolution_backward = nullptr;
    const std::shared_ptr<StampedReduceMinMaxBackward> reduce_minmax_backward = nullptr;
    const std::shared_ptr<StampedScanMinMaxBackward> scan_minmax_backward = nullptr;
    const std::shared_ptr<StampedConditional> conditional = nullptr;
    const std::shared_ptr<StampedDenseCopy> dense_copy = nullptr;
    const std::shared_ptr<StampedBatchedDot> batched_dot = nullptr;
    const std::shared_ptr<StampedDirectConv1d> direct_conv1d = nullptr;
    const std::shared_ptr<StampedDirectConv1dBackward> direct_conv1d_backward = nullptr;

    explicit StampedExecutionStage(
        const std::shared_ptr<StampedEquation>& fused,
        std::vector<uint32_t> dependency_stage_indices = {},
        uint64_t flop_count = 0,
        std::optional<RuntimeRaggedFusedFlopAccounting> runtime_ragged_fused_flop_accounting = std::nullopt,
        std::optional<uint64_t> logical_flop_count = std::nullopt,
        std::optional<RuntimeRaggedFusedFlopAccounting> logical_runtime_ragged_fused_flop_accounting = std::nullopt,
        uint64_t logical_byte_count = 0,
        std::optional<RuntimeRaggedFusedByteAccounting> logical_runtime_ragged_fused_byte_accounting = std::nullopt)
        : kind(Kind::FusedKernel),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(fused->gpuNum()),
          flop_count(flop_count),
          runtime_ragged_fused_flop_accounting(std::move(runtime_ragged_fused_flop_accounting)),
          logical_flop_count(logical_flop_count),
          logical_runtime_ragged_fused_flop_accounting(std::move(logical_runtime_ragged_fused_flop_accounting)),
          logical_runtime_ragged_fused_byte_accounting(std::move(logical_runtime_ragged_fused_byte_accounting)),
          logical_byte_count(logical_byte_count),
          kernel(fused) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedCudaKernel>& cuda_kernel,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::CudaKernel),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(cuda_kernel->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          cuda_kernel(cuda_kernel) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedReduction>& reduction,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::Reduction),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(reduction->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          reduction(reduction) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedArgMinMax>& arg_minmax,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::ArgMinMax),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(arg_minmax->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          arg_minmax(arg_minmax) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedSegmentedReduction>& segmented_reduction,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0)
        : kind(Kind::SegmentedReduction),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(segmented_reduction->gpuNum()),
          flop_count(flop_count),
          segmented_reduction(segmented_reduction) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedSegmentedBroadcast>& segmented_broadcast,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0)
        : kind(Kind::SegmentedBroadcast),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(segmented_broadcast->gpuNum()),
          flop_count(flop_count),
          segmented_broadcast(segmented_broadcast) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedPaddedRaggedPack>& padded_ragged_pack,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0)
        : kind(Kind::PaddedRaggedPack),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(padded_ragged_pack->gpuNum()),
          flop_count(flop_count),
          padded_ragged_pack(padded_ragged_pack) {}

    explicit StampedExecutionStage(
        const std::shared_ptr<StampedPaddedRaggedPointwise>& padded_ragged_pointwise,
        std::vector<uint32_t> dependency_stage_indices = {},
        uint64_t flop_count = 0,
        std::optional<RuntimeRaggedFusedFlopAccounting> runtime_ragged_fused_flop_accounting = std::nullopt,
        std::optional<uint64_t> logical_flop_count = std::nullopt,
        std::optional<RuntimeRaggedFusedFlopAccounting> logical_runtime_ragged_fused_flop_accounting = std::nullopt,
        std::optional<RuntimeRaggedFusedByteAccounting> logical_runtime_ragged_fused_byte_accounting = std::nullopt)
        : kind(Kind::PaddedRaggedPointwise),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(padded_ragged_pointwise->gpuNum()),
          flop_count(flop_count),
          runtime_ragged_fused_flop_accounting(std::move(runtime_ragged_fused_flop_accounting)),
          logical_flop_count(logical_flop_count),
          logical_runtime_ragged_fused_flop_accounting(std::move(logical_runtime_ragged_fused_flop_accounting)),
          logical_runtime_ragged_fused_byte_accounting(std::move(logical_runtime_ragged_fused_byte_accounting)),
          padded_ragged_pointwise(padded_ragged_pointwise) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedRaggedConv1dCausal>& ragged_conv1d_causal,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0)
        : kind(Kind::RaggedConv1dCausal),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(ragged_conv1d_causal->gpuNum()),
          flop_count(flop_count),
          ragged_conv1d_causal(ragged_conv1d_causal) {}

    explicit StampedExecutionStage(
        const std::shared_ptr<StampedRaggedConv1dCausalBackwardData>& ragged_conv1d_causal_backward_data,
        std::vector<uint32_t> dependency_stage_indices = {},
        uint64_t flop_count = 0)
        : kind(Kind::RaggedConv1dCausalBackwardData),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(ragged_conv1d_causal_backward_data->gpuNum()),
          flop_count(flop_count),
          ragged_conv1d_causal_backward_data(ragged_conv1d_causal_backward_data) {}

    explicit StampedExecutionStage(
        const std::shared_ptr<StampedRaggedConv1dCausalBackwardFilter>& ragged_conv1d_causal_backward_filter,
        std::vector<uint32_t> dependency_stage_indices = {},
        uint64_t flop_count = 0)
        : kind(Kind::RaggedConv1dCausalBackwardFilter),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(ragged_conv1d_causal_backward_filter->gpuNum()),
          flop_count(flop_count),
          ragged_conv1d_causal_backward_filter(ragged_conv1d_causal_backward_filter) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedPaddedRaggedUnpack>& padded_ragged_unpack,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0)
        : kind(Kind::PaddedRaggedUnpack),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(padded_ragged_unpack->gpuNum()),
          flop_count(flop_count),
          padded_ragged_unpack(padded_ragged_unpack) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedScan>& scan,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::Scan),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(scan->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          scan(scan) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedSoftmax>& softmax,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::Softmax),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(softmax->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          softmax(softmax) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedSanitizePackedTail>& sanitize_packed_tail,
                                   std::vector<uint32_t> dependency_stage_indices = {})
        : kind(Kind::SanitizePackedTail),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(sanitize_packed_tail->gpuNum()),
          sanitize_packed_tail(sanitize_packed_tail) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedSanitizePaddedRaggedTail>& sanitize_padded_ragged_tail,
                                   std::vector<uint32_t> dependency_stage_indices = {})
        : kind(Kind::SanitizePaddedRaggedTail),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(sanitize_padded_ragged_tail->gpuNum()),
          sanitize_padded_ragged_tail(sanitize_padded_ragged_tail) {}

    // The accounting is a copy stage's own when it stands in for a fused copy kernel (FusedEquation.cpp's
    // denseCopySourceForFusedStage); a copy Expression inserts for a dense-storage consumer counts none.
    explicit StampedExecutionStage(const std::shared_ptr<StampedDenseCopy>& dense_copy,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   std::optional<uint64_t> logical_flop_count = std::nullopt,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::DenseCopy),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(dense_copy->gpuNum()),
          flop_count(flop_count),
          logical_flop_count(logical_flop_count),
          logical_byte_count(logical_byte_count),
          dense_copy(dense_copy) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedBatchedDot>& batched_dot,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::BatchedDot),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(batched_dot->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          batched_dot(batched_dot) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedDirectConv1d>& direct_conv1d,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::DirectConv1d),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(direct_conv1d->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          direct_conv1d(direct_conv1d) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedDirectConv1dBackward>& direct_conv1d_backward,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::DirectConv1dBackward),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(direct_conv1d_backward->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          direct_conv1d_backward(direct_conv1d_backward) {}


    explicit StampedExecutionStage(const std::shared_ptr<StampedRmsNorm>& rms_norm,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::RmsNorm),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(rms_norm->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          rms_norm(rms_norm) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedLayerNorm>& layer_norm,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::LayerNorm),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(layer_norm->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          layer_norm(layer_norm) {}


    explicit StampedExecutionStage(const std::shared_ptr<StampedLayerNormBackward>& backward,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::LayerNormBackward),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(backward->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          layer_norm_backward(backward) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedRmsNormBackward>& rms_norm_backward,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::RmsNormBackward),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(rms_norm_backward->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          rms_norm_backward(rms_norm_backward) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedEmbeddingLookup>& embedding_lookup,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::EmbeddingLookup),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(embedding_lookup->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          embedding_lookup(embedding_lookup) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedMatmul>& matmul,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::Matmul),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(matmul->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          matmul(matmul) {}

    static StampedExecutionStage dependencyBarrier(uint32_t gpu_num,
                                                   std::vector<uint32_t> dependency_stage_indices,
                                                   uint64_t logical_byte_count = 0) {
        return StampedExecutionStage(gpu_num, std::move(dependency_stage_indices), logical_byte_count);
    }

    explicit StampedExecutionStage(const std::shared_ptr<StampedInPlaceRope>& in_place_rope,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::InPlaceRope),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(in_place_rope->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          in_place_rope(in_place_rope) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedAttention>& attention,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::Attention),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(attention->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          attention(attention) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedAttentionBackward>& attention_backward,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::AttentionBackward),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(attention_backward->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          attention_backward(attention_backward) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedConvolution>& convolution,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::Convolution),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(convolution->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          convolution(convolution) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedConvolutionBackward>& convolution_backward,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::ConvolutionBackward),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(convolution_backward->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          convolution_backward(convolution_backward) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedReduceMinMaxBackward>& reduce_minmax_backward,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::ReduceMinMaxBackward),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(reduce_minmax_backward->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          reduce_minmax_backward(reduce_minmax_backward) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedScanMinMaxBackward>& scan_minmax_backward,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(Kind::ScanMinMaxBackward),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(scan_minmax_backward->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          scan_minmax_backward(scan_minmax_backward) {}

    explicit StampedExecutionStage(const std::shared_ptr<StampedConditional>& conditional,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0)
        : kind(Kind::Conditional),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(conditional->gpuNum()),
          flop_count(flop_count),
          conditional(conditional) {}

   private:
    explicit StampedExecutionStage(uint32_t barrier_gpu_num,
                                   std::vector<uint32_t> barrier_dependencies,
                                   uint64_t logical_byte_count)
        : kind(Kind::DependencyBarrier),
          dependency_stage_indices(std::move(barrier_dependencies)),
          gpu_num(barrier_gpu_num),
          flop_count(0),
          logical_byte_count(logical_byte_count) {}

   public:
    [[nodiscard]] uint64_t flopCount() const {
        if (runtime_ragged_fused_flop_accounting.has_value()) {
            if (const std::optional<uint64_t> runtime_flops = runtime_ragged_fused_flop_accounting->runtimeLogicalFlopCount();
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::LayerNorm && layer_norm != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = layer_norm->runtimeLogicalFlopCount(); runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::RmsNorm && rms_norm != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = rms_norm->runtimeLogicalFlopCount(); runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::RmsNormBackward && rms_norm_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = rms_norm_backward->runtimeLogicalFlopCount(); runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::SegmentedReduction && segmented_reduction != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = segmented_reduction->runtimeLogicalFlopCount(); runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::SegmentedBroadcast && segmented_broadcast != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = segmented_broadcast->runtimeLogicalFlopCount(); runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::Scan && scan != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = scan->runtimeLogicalFlopCount(); runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::ReduceMinMaxBackward && reduce_minmax_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = reduce_minmax_backward->runtimeLogicalFlopCount(); runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::ScanMinMaxBackward && scan_minmax_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = scan_minmax_backward->runtimeLogicalFlopCount(); runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::Attention && attention != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = attention->runtimeLogicalFlopCount(); runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::AttentionBackward && attention_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = attention_backward->runtimePhysicalFlopCount();
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::RaggedConv1dCausal && ragged_conv1d_causal != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = ragged_conv1d_causal->runtimeLogicalFlopCount();
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::RaggedConv1dCausalBackwardData && ragged_conv1d_causal_backward_data != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = ragged_conv1d_causal_backward_data->runtimeLogicalFlopCount();
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::RaggedConv1dCausalBackwardFilter && ragged_conv1d_causal_backward_filter != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = ragged_conv1d_causal_backward_filter->runtimeLogicalFlopCount();
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::Matmul && matmul != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = matmul->runtimeLogicalFlopCount(); runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::DirectConv1d && direct_conv1d != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = direct_conv1d->runtimeLogicalFlopCount(); runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::DirectConv1dBackward && direct_conv1d_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = direct_conv1d_backward->runtimeLogicalFlopCount(); runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        return flop_count;
    }

    [[nodiscard]] uint64_t logicalFlopCount(uint64_t valid_example_count = 0) const {
        if (kind == Kind::DirectConv1d && direct_conv1d != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = direct_conv1d->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::DirectConv1dBackward && direct_conv1d_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = direct_conv1d_backward->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (logical_runtime_ragged_fused_flop_accounting.has_value()) {
            if (const std::optional<uint64_t> runtime_flops =
                    logical_runtime_ragged_fused_flop_accounting->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::LayerNorm && layer_norm != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = layer_norm->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::RmsNorm && rms_norm != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = rms_norm->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::RmsNormBackward && rms_norm_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = rms_norm_backward->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::SegmentedReduction && segmented_reduction != nullptr) {
            if (const std::optional<uint64_t> runtime_flops =
                    segmented_reduction->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::SegmentedBroadcast && segmented_broadcast != nullptr) {
            if (const std::optional<uint64_t> runtime_flops =
                    segmented_broadcast->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::Scan && scan != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = scan->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::Softmax && softmax != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = softmax->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::ReduceMinMaxBackward && reduce_minmax_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_flops =
                    reduce_minmax_backward->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::ScanMinMaxBackward && scan_minmax_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_flops =
                    scan_minmax_backward->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::Matmul && matmul != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = matmul->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::Attention && attention != nullptr) {
            if (const std::optional<uint64_t> runtime_flops = attention->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::AttentionBackward && attention_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_flops =
                    attention_backward->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::RaggedConv1dCausal && ragged_conv1d_causal != nullptr) {
            if (const std::optional<uint64_t> runtime_flops =
                    ragged_conv1d_causal->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::RaggedConv1dCausalBackwardData && ragged_conv1d_causal_backward_data != nullptr) {
            if (const std::optional<uint64_t> runtime_flops =
                    ragged_conv1d_causal_backward_data->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (kind == Kind::RaggedConv1dCausalBackwardFilter && ragged_conv1d_causal_backward_filter != nullptr) {
            if (const std::optional<uint64_t> runtime_flops =
                    ragged_conv1d_causal_backward_filter->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (logical_flop_count.has_value()) {
            return logical_flop_count.value();
        }
        return flopCount();
    }

    [[nodiscard]] uint64_t logicalByteCount(uint64_t valid_example_count = 0) const noexcept {
        if (kind == Kind::DirectConv1d && direct_conv1d != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes = direct_conv1d->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::DirectConv1dBackward && direct_conv1d_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes = direct_conv1d_backward->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (logical_runtime_ragged_fused_byte_accounting.has_value()) {
            if (const std::optional<uint64_t> runtime_bytes =
                    logical_runtime_ragged_fused_byte_accounting->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::LayerNorm && layer_norm != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes = layer_norm->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::RmsNorm && rms_norm != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes = rms_norm->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::RmsNormBackward && rms_norm_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes = rms_norm_backward->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::SegmentedReduction && segmented_reduction != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes =
                    segmented_reduction->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::SegmentedBroadcast && segmented_broadcast != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes =
                    segmented_broadcast->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::Scan && scan != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes = scan->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::Softmax && softmax != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes = softmax->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::ReduceMinMaxBackward && reduce_minmax_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes =
                    reduce_minmax_backward->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::ScanMinMaxBackward && scan_minmax_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes =
                    scan_minmax_backward->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::Matmul && matmul != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes = matmul->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::Attention && attention != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes = attention->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::AttentionBackward && attention_backward != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes =
                    attention_backward->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::RaggedConv1dCausal && ragged_conv1d_causal != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes =
                    ragged_conv1d_causal->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::RaggedConv1dCausalBackwardData && ragged_conv1d_causal_backward_data != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes =
                    ragged_conv1d_causal_backward_data->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        if (kind == Kind::RaggedConv1dCausalBackwardFilter && ragged_conv1d_causal_backward_filter != nullptr) {
            if (const std::optional<uint64_t> runtime_bytes =
                    ragged_conv1d_causal_backward_filter->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        return logical_byte_count;
    }

    // Thor gives operation-local cuDNN Frontend convolution plans stamping-stream
    // affinity so plan/workspace/autotuning state remains within one execution domain.
    // This is Thor's ownership/scheduling policy, not a claim that cuDNN plans are
    // intrinsically bound to the handle used while constructing them.
    [[nodiscard]] bool requiresStampedStream() const {
        return kind == Kind::Convolution || kind == Kind::ConvolutionBackward || kind == Kind::RaggedConv1dCausal ||
               kind == Kind::RaggedConv1dCausalBackwardData || kind == Kind::RaggedConv1dCausalBackwardFilter;
    }

    // Stages that use a stream's shared scratch read its address at each launch. A CUDA graph would freeze that
    // address, and the graph may run apart from the stream's other lessees, so such a stage gets a private buffer
    // before capture. Must be called outside capture: it may allocate.
    void privatizeScratchForGraphCapture() const {
        if (convolution != nullptr) convolution->privatizeScratchForGraphCapture();
        if (convolution_backward != nullptr) convolution_backward->privatizeScratchForGraphCapture();
        if (ragged_conv1d_causal != nullptr) ragged_conv1d_causal->privatizeScratchForGraphCapture();
        if (ragged_conv1d_causal_backward_data != nullptr) ragged_conv1d_causal_backward_data->privatizeScratchForGraphCapture();
        if (ragged_conv1d_causal_backward_filter != nullptr) ragged_conv1d_causal_backward_filter->privatizeScratchForGraphCapture();
        if (matmul != nullptr) matmul->privatizeScratchForGraphCapture();
        if (attention != nullptr) attention->privatizeScratchForGraphCapture();
        if (attention_backward != nullptr) attention_backward->privatizeScratchForGraphCapture();
        if (layer_norm != nullptr) layer_norm->privatizeScratchForGraphCapture();
        if (layer_norm_backward != nullptr) layer_norm_backward->privatizeScratchForGraphCapture();
        if (rms_norm != nullptr) rms_norm->privatizeScratchForGraphCapture();
        if (rms_norm_backward != nullptr) rms_norm_backward->privatizeScratchForGraphCapture();
        if (direct_conv1d_backward != nullptr) direct_conv1d_backward->privatizeScratchForGraphCapture();
    }

    // Swap a stage's private workspace for a lease on scratch_stream's shared scratch. Only for a stage that the plan
    // runs on scratch_stream (lane 0). Convolution stages lease when stamped and need no binding.
    void bindScratchToStream(const Stream& scratch_stream) const {
        if (matmul != nullptr) matmul->bindScratchToStream(scratch_stream);
        if (attention != nullptr) attention->bindScratchToStream(scratch_stream);
        if (attention_backward != nullptr) attention_backward->bindScratchToStream(scratch_stream);
        if (layer_norm != nullptr) layer_norm->bindScratchToStream(scratch_stream);
        if (layer_norm_backward != nullptr) layer_norm_backward->bindScratchToStream(scratch_stream);
        if (rms_norm != nullptr) rms_norm->bindScratchToStream(scratch_stream);
        if (rms_norm_backward != nullptr) rms_norm_backward->bindScratchToStream(scratch_stream);
        if (direct_conv1d_backward != nullptr) direct_conv1d_backward->bindScratchToStream(scratch_stream);
    }

    void runOn(Stream& run_stream) const { runOn(run_stream, {}); }

    void runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
        if (kind == Kind::FusedKernel) {
            THOR_THROW_IF_FALSE(kernel != nullptr);
#ifdef THOR_DEBUG
            detail::recordExpressionPhysicalExecutionForTests(
                detail::ExpressionPhysicalExecutionKind::FusedKernel, execution_provenance);
#endif
            if (runtime_scalars.empty())
                kernel->runOn(run_stream);
            else
                kernel->runOn(run_stream, runtime_scalars);
        } else if (kind == Kind::CudaKernel) {
            THOR_THROW_IF_FALSE(cuda_kernel != nullptr);
            if (runtime_scalars.empty())
                cuda_kernel->runOn(run_stream);
            else
                cuda_kernel->runOn(run_stream, runtime_scalars);
        } else if (kind == Kind::Reduction) {
            THOR_THROW_IF_FALSE(reduction != nullptr);
#ifdef THOR_DEBUG
            detail::recordExpressionPhysicalExecutionForTests(
                detail::ExpressionPhysicalExecutionKind::Reduction, execution_provenance);
#endif
            reduction->runOn(run_stream);
        } else if (kind == Kind::ArgMinMax) {
            THOR_THROW_IF_FALSE(arg_minmax != nullptr);
#ifdef THOR_DEBUG
            detail::recordExpressionPhysicalExecutionForTests(
                detail::ExpressionPhysicalExecutionKind::Reduction, execution_provenance);
#endif
            arg_minmax->runOn(run_stream);
        } else if (kind == Kind::SegmentedReduction) {
            THOR_THROW_IF_FALSE(segmented_reduction != nullptr);
#ifdef THOR_DEBUG
            detail::recordExpressionPhysicalExecutionForTests(
                detail::ExpressionPhysicalExecutionKind::Reduction, execution_provenance);
#endif
            segmented_reduction->runOn(run_stream);
        } else if (kind == Kind::SegmentedBroadcast) {
            THOR_THROW_IF_FALSE(segmented_broadcast != nullptr);
            segmented_broadcast->runOn(run_stream);
        } else if (kind == Kind::PaddedRaggedPack) {
            THOR_THROW_IF_FALSE(padded_ragged_pack != nullptr);
            padded_ragged_pack->runOn(run_stream);
        } else if (kind == Kind::PaddedRaggedPointwise) {
            THOR_THROW_IF_FALSE(padded_ragged_pointwise != nullptr);
#ifdef THOR_DEBUG
            detail::recordExpressionPhysicalExecutionForTests(
                detail::ExpressionPhysicalExecutionKind::FusedKernel, execution_provenance);
#endif
            if (runtime_scalars.empty())
                padded_ragged_pointwise->runOn(run_stream);
            else
                padded_ragged_pointwise->runOn(run_stream, runtime_scalars);
        } else if (kind == Kind::RaggedConv1dCausal) {
            THOR_THROW_IF_FALSE(ragged_conv1d_causal != nullptr);
            ragged_conv1d_causal->runOn(run_stream);
        } else if (kind == Kind::RaggedConv1dCausalBackwardData) {
            THOR_THROW_IF_FALSE(ragged_conv1d_causal_backward_data != nullptr);
            ragged_conv1d_causal_backward_data->runOn(run_stream);
        } else if (kind == Kind::RaggedConv1dCausalBackwardFilter) {
            THOR_THROW_IF_FALSE(ragged_conv1d_causal_backward_filter != nullptr);
            ragged_conv1d_causal_backward_filter->runOn(run_stream);
        } else if (kind == Kind::PaddedRaggedUnpack) {
            THOR_THROW_IF_FALSE(padded_ragged_unpack != nullptr);
            padded_ragged_unpack->runOn(run_stream);
        } else if (kind == Kind::Scan) {
            THOR_THROW_IF_FALSE(scan != nullptr);
            scan->runOn(run_stream);
        } else if (kind == Kind::Softmax) {
            THOR_THROW_IF_FALSE(softmax != nullptr);
#ifdef THOR_DEBUG
            detail::recordExpressionPhysicalExecutionForTests(
                detail::ExpressionPhysicalExecutionKind::Softmax, execution_provenance);
#endif
            softmax->runOn(run_stream);
        } else if (kind == Kind::SanitizePackedTail) {
            THOR_THROW_IF_FALSE(sanitize_packed_tail != nullptr);
            sanitize_packed_tail->runOn(run_stream);
        } else if (kind == Kind::SanitizePaddedRaggedTail) {
            THOR_THROW_IF_FALSE(sanitize_padded_ragged_tail != nullptr);
            sanitize_padded_ragged_tail->runOn(run_stream);
        } else if (kind == Kind::RmsNorm) {
            THOR_THROW_IF_FALSE(rms_norm != nullptr);
#ifdef THOR_DEBUG
            detail::recordExpressionPhysicalExecutionForTests(
                detail::ExpressionPhysicalExecutionKind::RmsNorm, execution_provenance);
#endif
            rms_norm->runOn(run_stream);
        } else if (kind == Kind::LayerNorm) {
            THOR_THROW_IF_FALSE(layer_norm != nullptr);
            layer_norm->runOn(run_stream);
        } else if (kind == Kind::LayerNormBackward) {
            THOR_THROW_IF_FALSE(layer_norm_backward != nullptr);
            layer_norm_backward->runOn(run_stream);
        } else if (kind == Kind::RmsNormBackward) {
            THOR_THROW_IF_FALSE(rms_norm_backward != nullptr);
#ifdef THOR_DEBUG
            detail::recordExpressionPhysicalExecutionForTests(
                detail::ExpressionPhysicalExecutionKind::RmsNorm, execution_provenance);
#endif
            rms_norm_backward->runOn(run_stream);
        } else if (kind == Kind::EmbeddingLookup) {
            THOR_THROW_IF_FALSE(embedding_lookup != nullptr);
            embedding_lookup->runOn(run_stream);
        } else if (kind == Kind::Matmul) {
            THOR_THROW_IF_FALSE(matmul != nullptr);
#ifdef THOR_DEBUG
            detail::recordExpressionPhysicalExecutionForTests(
                detail::ExpressionPhysicalExecutionKind::Matmul, execution_provenance);
#endif
            if (runtime_scalars.empty())
                matmul->runOn(run_stream);
            else
                matmul->runOn(run_stream, runtime_scalars);
        } else if (kind == Kind::DependencyBarrier) {
            // Dependency-only stage. The execution scheduler waits on all declared prerequisites before reaching
            // this point and records a completion event only when a later stage consumes the barrier. No CUDA work is
            // required here.
        } else if (kind == Kind::InPlaceRope) {
            THOR_THROW_IF_FALSE(in_place_rope != nullptr);
            in_place_rope->runOn(run_stream);
        } else if (kind == Kind::Attention) {
            THOR_THROW_IF_FALSE(attention != nullptr);
            attention->runOn(run_stream);
        } else if (kind == Kind::AttentionBackward) {
            THOR_THROW_IF_FALSE(attention_backward != nullptr);
            attention_backward->runOn(run_stream);
        } else if (kind == Kind::Convolution) {
            THOR_THROW_IF_FALSE(convolution != nullptr);
#ifdef THOR_DEBUG
            detail::recordExpressionPhysicalExecutionForTests(
                detail::ExpressionPhysicalExecutionKind::Convolution, execution_provenance);
#endif
            convolution->runOn(run_stream);
        } else if (kind == Kind::ConvolutionBackward) {
            THOR_THROW_IF_FALSE(convolution_backward != nullptr);
#ifdef THOR_DEBUG
            detail::recordExpressionPhysicalExecutionForTests(
                detail::ExpressionPhysicalExecutionKind::Convolution, execution_provenance);
#endif
            convolution_backward->runOn(run_stream);
        } else if (kind == Kind::ReduceMinMaxBackward) {
            THOR_THROW_IF_FALSE(reduce_minmax_backward != nullptr);
            reduce_minmax_backward->runOn(run_stream);
        } else if (kind == Kind::ScanMinMaxBackward) {
            THOR_THROW_IF_FALSE(scan_minmax_backward != nullptr);
            scan_minmax_backward->runOn(run_stream);
        } else if (kind == Kind::DenseCopy) {
            THOR_THROW_IF_FALSE(dense_copy != nullptr);
            dense_copy->runOn(run_stream);
        } else if (kind == Kind::BatchedDot) {
            THOR_THROW_IF_FALSE(batched_dot != nullptr);
            batched_dot->runOn(run_stream);
        } else if (kind == Kind::DirectConv1d) {
            THOR_THROW_IF_FALSE(direct_conv1d != nullptr);
            direct_conv1d->runOn(run_stream);
        } else if (kind == Kind::DirectConv1dBackward) {
            THOR_THROW_IF_FALSE(direct_conv1d_backward != nullptr);
            direct_conv1d_backward->runOn(run_stream);
        } else if (kind == Kind::Conditional) {
            THOR_THROW_IF_FALSE(conditional != nullptr);
            if (runtime_scalars.empty())
                conditional->runOn(run_stream);
            else
                conditional->runOn(run_stream, runtime_scalars);
        } else {
            throw std::runtime_error("Unknown StampedExecutionStage kind: " + std::to_string((int)kind));
        }
    }
};

namespace detail {

// Logical stream assignment for a stamped execution DAG. Lane 0 is the caller stream. Additional lanes represent
// genuine parallel branches and are mapped to Expression helper streams by StampedExecutionPlan::runOn(). Keeping
// this topology pass separate from CUDA submission makes the intended scheduling policy explicit and unit-testable.
struct StampedExecutionSchedule {
    std::vector<uint32_t> stage_lane_indices;
    std::vector<uint32_t> lane_gpu_nums;
    std::vector<bool> stage_has_downstream_dependency;
    std::vector<bool> stage_needs_completion_event;
    bool needs_caller_ready_event = false;
};

[[nodiscard]] StampedExecutionSchedule buildStampedExecutionSchedule(const std::vector<StampedExecutionStage>& steps,
                                                                      uint32_t caller_gpu_num);

}  // namespace detail

// A final output destination is part of the public execution contract. The
// destination may be caller-provided or allocated while stamping to satisfy an
// explicit output-ownership requirement. When a producer cannot write that
// destination directly, materialize the logical value after all stages complete.
struct StampedOutputMaterialization {
    StridedSpan source;
    Tensor destination;
    DenseCopyPlan plan = {};  // 1388: stamped by StampedExecutionPlan (StridedCopy.h)
};

class StampedExecutionPlan {
   public:
    StampedExecutionPlan(std::vector<StampedExecutionStage> steps,
                         std::unordered_map<std::string, Tensor> final_outputs,
                         const Stream& stream,
                         std::vector<StampedOutputMaterialization> output_materializations = {},
                         std::unordered_map<uint32_t, Tensor> retained_forward_values = {},
                         std::unordered_map<uint32_t, Tensor> retained_forward_epilogue_aux_values = {},
                         bool uses_stream_plan_temporaries = false)
        : steps(std::move(steps)),
          final_outputs(std::move(final_outputs)),
          stream(stream),
          output_materializations(std::move(output_materializations)),
          retained_forward_values(std::move(retained_forward_values)),
          retained_forward_epilogue_aux_values(std::move(retained_forward_epilogue_aux_values)),
          uses_stream_plan_temporaries(uses_stream_plan_temporaries),
          execution_schedule(
              detail::buildStampedExecutionSchedule(this->steps, static_cast<uint32_t>(stream.getGpuNum()))) {
        for (StampedOutputMaterialization& materialization : this->output_materializations)
            materialization.plan = planCopyToDense(materialization.source, materialization.destination);
        // Stages the schedule runs on the plan's own stream (lane 0) share that stream's scratch; helper-lane stages
        // keep their private workspaces, since their stream changes from run to run.
        for (size_t stage_index = 0; stage_index < this->steps.size(); ++stage_index) {
            if (execution_schedule.stage_lane_indices.at(stage_index) == 0 &&
                this->steps[stage_index].gpu_num == static_cast<uint32_t>(stream.getGpuNum())) {
                this->steps[stage_index].bindScratchToStream(stream);
            }
        }
    }

    void run();
    void run(const std::unordered_map<std::string, float>& runtime_scalars);
    void runOn(Stream& run_stream) const;
    void runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const;

    // The plan's temporaries live in its stamping stream's PlanTemporaryArena, which the stream's other plans reuse,
    // so it runs only on that stream.
    [[nodiscard]] bool usesStreamPlanTemporaries() const { return uses_stream_plan_temporaries; }

    [[nodiscard]] bool requiresRuntimeScalars() const;
    [[nodiscard]] std::unordered_set<std::string> runtimeScalarNames() const;

    // Link RMSNorm backward stages to the invVariance retained by the matching real training forward.
// Unlinked RMSNorm backward execution is invalid; backward never regenerates this state.
    void linkRmsNormBackwardStatesFrom(const StampedExecutionPlan& forward_plan);
    void linkLayerNormBackwardStatesFrom(const StampedExecutionPlan& forward_plan);
    // Link each min / max backward stage (dense or segmented) to the winner indices of its forward reduction, which
    // then keeps them (StampedReduction / StampedSegmentedReduction::retainWinnerIndicesForBackward). A stage with no
    // matching forward reduction stays as stamped and reduces its input itself. Call after the links above.
    void linkReduceMinMaxBackwardWinnersFrom(const StampedExecutionPlan& forward_plan);
    // The min / max backward stages (dense and segmented), in order: {reads the forward's winners, writes the gradient
    // in one pass}.
    [[nodiscard]] std::vector<std::pair<bool, bool>> reduceMinMaxBackwardRoutes() const;

    // Link Attention backward stages to the exact Q/K/V/O/stats provider from the
    // real forward plan. A linked backward discards its legacy fallback-forward
    // executable/workspace and must consume the retained state at runtime.
    void linkAttentionBackwardStatesFrom(const StampedExecutionPlan& forward_plan);

    // Rebuild every graph-level conditional CUDA graph recursively after child
    // plans have been mutated by cross-plan forward-state linking. Nested child
    // graphs are rebuilt before their parent graph is captured. Flat plans are
    // unchanged.
    void rebuildConditionalGraphsAfterCrossPlanLinking();

    struct AttentionBackwardStateDiagnostic {
        bool linked_forward_state = false;
        uintptr_t linked_forward_state_id = 0;
        uintptr_t backward_executable_id = 0;
        uintptr_t fallback_forward_executable_id = 0;
        uint64_t backward_workspace_bytes = 0;
        uint64_t fallback_forward_workspace_bytes = 0;
        bool fallback_forward_scratch_present = false;
    };

    [[nodiscard]] std::vector<AttentionBackwardStateDiagnostic> attentionBackwardStateDiagnostics() const {
        std::vector<AttentionBackwardStateDiagnostic> out;
        for (const StampedExecutionStage& step : steps) {
            if (step.kind != StampedExecutionStage::Kind::AttentionBackward) {
                continue;
            }
            if (!step.attention_backward) {
                throw std::runtime_error("Attention backward stage is missing its stamped operation.");
            }
            out.push_back(AttentionBackwardStateDiagnostic{
                .linked_forward_state = step.attention_backward->hasLinkedForwardState(),
                .linked_forward_state_id = step.attention_backward->linkedForwardStateId(),
                .backward_executable_id = step.attention_backward->backwardExecutableId(),
                .fallback_forward_executable_id = step.attention_backward->fallbackForwardExecutableId(),
                .backward_workspace_bytes = step.attention_backward->backwardWorkspaceSizeInBytes(),
                .fallback_forward_workspace_bytes = step.attention_backward->fallbackForwardWorkspaceSizeInBytes(),
                .fallback_forward_scratch_present = step.attention_backward->hasFallbackForwardScratchState(),
            });
        }
        return out;
    }

    // Retain the values/state produced by every physical Attention forward stage
    // in this already-stamped plan. No graph is restamped and no activation is
    // copied; the returned Tensor handles extend the lifetime of the exact stage
    // values while retainForwardStateForBackward() allocates cuDNN stats/storage
    // during stamping.
    [[nodiscard]] std::vector<RetainedAttentionForwardValues> retainAttentionForwardValuesForBackward();

    [[nodiscard]] uint64_t flopCount() const {
        uint64_t total = 0;
        for (const StampedExecutionStage& step : steps) {
            const uint64_t f = step.flopCount();
            if (std::numeric_limits<uint64_t>::max() - total < f) {
                throw std::runtime_error("StampedExecutionPlan::flopCount overflow.");
            }
            total += f;
        }
        return total;
    }

    [[nodiscard]] uint64_t logicalFlopCount(uint64_t valid_example_count = 0) const {
        uint64_t total = 0;
        for (const StampedExecutionStage& step : steps) {
            const uint64_t f = step.logicalFlopCount(valid_example_count);
            if (std::numeric_limits<uint64_t>::max() - total < f) {
                throw std::runtime_error("StampedExecutionPlan::logicalFlopCount overflow.");
            }
            total += f;
        }
        return total;
    }

    [[nodiscard]] uint64_t logicalByteCount(uint64_t valid_example_count = 0) const {
        uint64_t total = 0;
        for (const StampedExecutionStage& step : steps) {
            const uint64_t bytes = step.logicalByteCount(valid_example_count);
            if (std::numeric_limits<uint64_t>::max() - total < bytes) {
                throw std::runtime_error("StampedExecutionPlan::logicalByteCount overflow.");
            }
            total += bytes;
        }
        return total;
    }

    [[nodiscard]] std::vector<uint64_t> stageFlopCounts() const {
        std::vector<uint64_t> out;
        out.reserve(steps.size());
        for (const StampedExecutionStage& step : steps) {
            out.push_back(step.flopCount());
        }
        return out;
    }

    [[nodiscard]] std::vector<std::string> stageKindNames() const {
        std::vector<std::string> out;
        out.reserve(steps.size());
        for (const StampedExecutionStage& step : steps) {
            out.push_back(StampedExecutionStage::kindToString(step.kind));
        }
        return out;
    }

    [[nodiscard]] std::vector<std::shared_ptr<CompiledEquation>> fusedKernelCompiledEquationsForDiagnostics() const {
        std::vector<std::shared_ptr<CompiledEquation>> out;
        for (const StampedExecutionStage& step : steps) {
            if (step.kind != StampedExecutionStage::Kind::FusedKernel) {
                continue;
            }
            if (!step.kernel) {
                throw std::runtime_error("Fused execution stage is missing its stamped equation.");
            }
            out.push_back(step.kernel->compiledEquationForDiagnostics());
        }
        return out;
    }

    [[nodiscard]] std::vector<std::vector<uint32_t>> stageDependencyIndices() const {
        std::vector<std::vector<uint32_t>> out;
        out.reserve(steps.size());
        for (const StampedExecutionStage& step : steps) {
            out.push_back(step.dependency_stage_indices);
        }
        return out;
    }

    [[nodiscard]] std::vector<uint32_t> stageLaneIndices() const { return execution_schedule.stage_lane_indices; }

    [[nodiscard]] std::vector<CudnnFrontendConvolutionOwnershipDiagnostic> convolutionOwnershipDiagnostics() const {
        std::vector<CudnnFrontendConvolutionOwnershipDiagnostic> out;
        for (const StampedExecutionStage& step : steps) {
            if (step.kind == StampedExecutionStage::Kind::Convolution) {
                if (!step.convolution) {
                    throw std::runtime_error("Convolution execution stage is missing its stamped convolution.");
                }
                out.push_back(step.convolution->ownershipDiagnostic());
            } else if (step.kind == StampedExecutionStage::Kind::ConvolutionBackward) {
                if (!step.convolution_backward) {
                    throw std::runtime_error("Convolution backward execution stage is missing its stamped convolution.");
                }
                out.push_back(step.convolution_backward->ownershipDiagnostic());
            }
        }
        return out;
    }

    [[nodiscard]] std::vector<StampedMatmulStageDiagnostic> matmulStageDiagnostics() const {
        std::vector<StampedMatmulStageDiagnostic> out;
        for (size_t stage_index = 0; stage_index < steps.size(); ++stage_index) {
            const StampedExecutionStage& step = steps[stage_index];
            if (step.kind != StampedExecutionStage::Kind::Matmul) {
                continue;
            }
            if (!step.matmul) {
                throw std::runtime_error("Matmul execution stage is missing its stamped matmul.");
            }
            StampedMatmulStageDiagnostic diagnostic;
            diagnostic.stage_index = static_cast<uint32_t>(stage_index);
            diagnostic.lane_index = execution_schedule.stage_lane_indices.at(stage_index);
            diagnostic.dependency_count = static_cast<uint32_t>(step.dependency_stage_indices.size());
            diagnostic.kernel = step.matmul->kernelDiagnostic();
            out.push_back(diagnostic);
        }
        return out;
    }

    [[nodiscard]] std::vector<PackedRowConsumerDiagnostic> packedRowConsumerDiagnostics() const {
        std::vector<PackedRowConsumerDiagnostic> out;
        for (size_t stage_index = 0; stage_index < steps.size(); ++stage_index) {
            const StampedExecutionStage& step = steps[stage_index];
            std::optional<PackedRowConsumerDiagnostic> diagnostic;
            if (step.kind == StampedExecutionStage::Kind::Matmul) {
                if (!step.matmul) {
                    throw std::runtime_error("Matmul execution stage is missing its stamped matmul.");
                }
                diagnostic = step.matmul->packedRowConsumerDiagnostic();
            } else if (step.kind == StampedExecutionStage::Kind::RmsNorm) {
                if (!step.rms_norm) {
                    throw std::runtime_error("RMSNorm execution stage is missing its stamped RMSNorm.");
                }
                diagnostic = step.rms_norm->packedRowConsumerDiagnostic();
            }
            if (diagnostic.has_value()) {
                diagnostic->stage_index = static_cast<uint32_t>(stage_index);
                out.push_back(diagnostic.value());
            }
        }
        return out;
    }

    [[nodiscard]] std::vector<size_t> paddedRaggedPointwisePreStampedWidthCounts() const {
        std::vector<size_t> out;
        for (const StampedExecutionStage& step : steps) {
            if (step.kind != StampedExecutionStage::Kind::PaddedRaggedPointwise) {
                continue;
            }
            if (!step.padded_ragged_pointwise) {
                throw std::runtime_error("Padded ragged pointwise execution stage is missing its stamped operation.");
            }
            out.push_back(step.padded_ragged_pointwise->preStampedWidthCount());
        }
        return out;
    }

    [[nodiscard]] std::vector<RaggedConv1dStageDiagnostic> raggedConv1dStageDiagnostics() const {
        std::vector<RaggedConv1dStageDiagnostic> out;
        for (size_t stage_index = 0; stage_index < steps.size(); ++stage_index) {
            const StampedExecutionStage& step = steps[stage_index];
            if (step.kind != StampedExecutionStage::Kind::RaggedConv1dCausal &&
                step.kind != StampedExecutionStage::Kind::RaggedConv1dCausalBackwardData &&
                step.kind != StampedExecutionStage::Kind::RaggedConv1dCausalBackwardFilter) {
                continue;
            }
            RaggedConv1dStageDiagnostic diagnostic;
            if (step.kind == StampedExecutionStage::Kind::RaggedConv1dCausal) {
                if (!step.ragged_conv1d_causal) {
                    throw std::runtime_error("Ragged Conv1D execution stage is missing its stamped operation.");
                }
                diagnostic = step.ragged_conv1d_causal->diagnostic();
            } else if (step.kind == StampedExecutionStage::Kind::RaggedConv1dCausalBackwardData) {
                if (!step.ragged_conv1d_causal_backward_data) {
                    throw std::runtime_error("Ragged Conv1D backward-data stage is missing its stamped operation.");
                }
                diagnostic = step.ragged_conv1d_causal_backward_data->diagnostic();
            } else {
                if (!step.ragged_conv1d_causal_backward_filter) {
                    throw std::runtime_error("Ragged Conv1D backward-filter stage is missing its stamped operation.");
                }
                diagnostic = step.ragged_conv1d_causal_backward_filter->diagnostic();
            }
            diagnostic.stage_index = static_cast<uint32_t>(stage_index);
            out.push_back(std::move(diagnostic));
        }
        return out;
    }

    [[nodiscard]] std::vector<ReductionLayout> reductionPaths() const {
        std::vector<ReductionLayout> out;
        for (const StampedExecutionStage& step : steps) {
            if (step.kind == StampedExecutionStage::Kind::Reduction) {
                if (!step.reduction) {
                    throw std::runtime_error("Reduction execution stage is missing its stamped reduction.");
                }
                out.push_back(step.reduction->getPath());
            }
        }
        return out;
    }

    [[nodiscard]] std::vector<StampedReductionStageDiagnostic> reductionStageDiagnostics() const {
        std::vector<StampedReductionStageDiagnostic> out;
        for (size_t stage_index = 0; stage_index < steps.size(); ++stage_index) {
            const StampedExecutionStage& step = steps[stage_index];
            if (step.kind != StampedExecutionStage::Kind::Reduction) {
                continue;
            }
            if (!step.reduction) {
                throw std::runtime_error("Reduction execution stage is missing its stamped reduction.");
            }
            if (stage_index > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                throw std::overflow_error("Reduction stage index exceeds uint32 diagnostic representation.");
            }
            out.push_back(step.reduction->diagnostic(static_cast<uint32_t>(stage_index)));
        }
        return out;
    }

    Tensor output(const std::string& name) const {
        auto it = final_outputs.find(name);
        if (it == final_outputs.end()) {
            throw std::runtime_error("No such output in stamped execution plan: " + name);
        }
        return it->second;
    }

    Tensor output() const {
        if (final_outputs.size() != 1)
            throw std::runtime_error("StampedEquation.output() called to return the single output tensor, but there are " +
                                     std::to_string(final_outputs.size()) + "output tensors.");
        return final_outputs.begin()->second;
    }

    std::vector<std::string> outputNames() const {
        std::vector<std::string> output_names;
        output_names.reserve(final_outputs.size());

        for (const auto& [key, value] : final_outputs) {
            output_names.push_back(key);
        }
        return output_names;
    }

    std::unordered_map<std::string, Tensor> getFinalOutputs() const { return final_outputs; }

    [[nodiscard]] bool hasRetainedForwardValue(uint32_t logical_node_index) const {
        return retained_forward_values.contains(logical_node_index);
    }

    [[nodiscard]] Tensor retainedForwardValue(uint32_t logical_node_index) const {
        auto it = retained_forward_values.find(logical_node_index);
        if (it == retained_forward_values.end()) {
            throw std::runtime_error("StampedExecutionPlan has no retained forward value for logical node " +
                                     std::to_string(logical_node_index) + ".");
        }
        return it->second;
    }

    [[nodiscard]] const std::unordered_map<uint32_t, Tensor>& retainedForwardValues() const {
        return retained_forward_values;
    }

    // Resolve retained state inside a graph-level conditional. Each path element
    // selects 0=then or 1=else at one nesting level. An empty path addresses
    // this plan's ordinary flat retained-value map.
    [[nodiscard]] Tensor retainedForwardValue(const std::vector<uint8_t>& conditional_branch_path,
                                              uint32_t logical_node_index) const;

    [[nodiscard]] bool hasRetainedForwardEpilogueAux(uint32_t logical_node_index) const {
        return retained_forward_epilogue_aux_values.contains(logical_node_index);
    }

    [[nodiscard]] Tensor retainedForwardEpilogueAux(uint32_t logical_node_index) const {
        auto it = retained_forward_epilogue_aux_values.find(logical_node_index);
        if (it == retained_forward_epilogue_aux_values.end()) {
            throw std::runtime_error(
                "StampedExecutionPlan has no retained forward matmul epilogue auxiliary value for logical node " +
                std::to_string(logical_node_index) + ".");
        }
        return it->second;
    }

    [[nodiscard]] const std::unordered_map<uint32_t, Tensor>& retainedForwardEpilogueAuxValues() const {
        return retained_forward_epilogue_aux_values;
    }

    [[nodiscard]] Tensor retainedForwardEpilogueAux(const std::vector<uint8_t>& conditional_branch_path,
                                                    uint32_t logical_node_index) const;

    // Return the exact boolean predicate tensor produced by the real forward
    // conditional at conditional_branch_path. An empty path addresses this
    // plan's root conditional; {0,1}, for example, addresses the conditional in
    // then->else. This is used by backward to replay the branch decision without
    // replaying the predicate computation.
    [[nodiscard]] Tensor retainedConditionalPredicate(const std::vector<uint8_t>& conditional_branch_path) const;

   private:
    friend struct detail::ConditionalGraphCaptureAccess;

    void materializeOutputsOn(Stream& run_stream) const;

    const std::vector<StampedExecutionStage> steps;
    std::unordered_map<std::string, Tensor> final_outputs;
    Stream stream;
    std::vector<StampedOutputMaterialization> output_materializations;
    std::unordered_map<uint32_t, Tensor> retained_forward_values;
    std::unordered_map<uint32_t, Tensor> retained_forward_epilogue_aux_values;
    bool uses_stream_plan_temporaries = false;
    const detail::StampedExecutionSchedule execution_schedule;
};

}  // namespace ThorImplementation

namespace std {
template <>
struct hash<ThorImplementation::ReductionCacheKey> {
    size_t operator()(const ThorImplementation::ReductionCacheKey& k) const noexcept {
        size_t h = hash<ThorImplementation::ExprOp>{}(k.op);

        hashCombine(h, hash<size_t>{}(k.input_dims.size()));
        for (uint64_t d : k.input_dims)
            hashCombine(h, hash<uint64_t>{}(d));
        hashCombine(h, hash<size_t>{}(k.input_strides.size()));
        for (uint64_t stride : k.input_strides)
            hashCombine(h, hash<uint64_t>{}(stride));
        hashCombine(h, hash<size_t>{}(k.reduction_axes.size()));
        for (uint64_t axis : k.reduction_axes)
            hashCombine(h, hash<uint64_t>{}(axis));
        hashCombine(h, hash<size_t>{}(k.squeeze_axes.size()));
        for (uint64_t axis : k.squeeze_axes)
            hashCombine(h, hash<uint64_t>{}(axis));
        hashCombine(h, hash<ThorImplementation::DataType>{}(k.input_dtype));
        hashCombine(h, hash<ThorImplementation::DataType>{}(k.compute_dtype));
        hashCombine(h, hash<ThorImplementation::DataType>{}(k.output_dtype));
        hashCombine(h, hash<uint8_t>{}(static_cast<uint8_t>(k.result_kind)));
        hashCombine(h, hash<int>{}(k.device_num));
        return h;
    }
};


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
