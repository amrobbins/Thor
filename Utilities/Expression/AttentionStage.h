#pragma once

// The attention stage family: scaled dot-product attention, forward and backward, run through cuDNN Frontend
// (Utilities/TensorOperations/GpuAttention/CudnnAttention.{h,cpp}). It holds the compiled payloads, the runtime
// forward state a training forward keeps for its backward, the retained forward values, and the stamped stages.
// Compiling (EquationCompiler::compileAttention, compileAttentionBackward), the stamped stages' definitions, their
// runtime logical-work accounting, the shape and FLOP rules, the stamp functions (FusedEquation::stampAttention /
// stampAttentionBackward among them) and the payloads' answers are AttentionStage.cpp.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/CudnnFrontendPlan.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/GpuAttention/CudnnAttention.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

namespace ThorImplementation {

// What an attention forward and its backward share: the attention computed, its layouts and its runtime inputs. A
// forward stage and the backward stage that reads its retained state must agree on all of it (operator==); a backward
// stage's forward view (FLOP and shape answers) is this part copied, with the forward's own fields set.
struct CompiledAttentionConfig {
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
    // In ragged attention a side with a row partition takes it as a stage input; a dense side ([B,S,H,D]) does not,
    // and the stage builds its uniform partition when stamped.
    bool query_row_partition_is_input = false;
    bool key_value_row_partition_is_input = false;
    uint64_t ragged_query_max_sequence_length = 0;
    uint64_t ragged_kv_max_sequence_length = 0;
    bool use_paged_kv_cache = false;
    int64_t paged_kv_max_sequence_length = 0;
    float dropout_probability = 0.0f;
    DataType compute_dtype = DataType::FP32;

    bool operator==(const CompiledAttentionConfig&) const = default;

    [[nodiscard]] size_t raggedOffsetsInputCount() const {
        return (query_row_partition_is_input ? 1u : 0u) + (key_value_row_partition_is_input ? 1u : 0u);
    }
};

struct CompiledAttention : public CompiledStagePayload, public CompiledAttentionConfig {
    bool use_fp8_forward_scaling = false;
    DataType output_dtype = DataType::FP16;
    std::string debug_name = "thor_expr_attention";

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return use_ragged_offsets ? RaggedPartitionRequirement::DEVICE_OFFSETS : RaggedPartitionRequirement::NONE;
    }

    CudnnAttentionDescriptor descriptorFor(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& o, uint64_t raggedBatchSize = 0) const;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
    [[nodiscard]] uint64_t stageLogicalBytes(StageLogicalByteTally& tally) const override;
};

struct CompiledAttentionBackward : public CompiledStagePayload, public CompiledAttentionConfig {
    bool deterministic_backward = false;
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

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return use_ragged_offsets ? RaggedPartitionRequirement::DEVICE_OFFSETS : RaggedPartitionRequirement::NONE;
    }

    CudnnAttentionDescriptor descriptorFor(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& o, uint64_t raggedBatchSize = 0) const;
    [[nodiscard]] DataType outputDTypeFor(ExprOp op) const;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
    [[nodiscard]] uint64_t stageLogicalBytes(StageLogicalByteTally& tally) const override;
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

class StampedAttention final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Attention;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimeLogicalFlopCount(); }

    void run();
    void runOn(Stream& run_stream) const override;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const override { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { workspace.privatize("attention_forward_graph_capture"); }

    // Runtime logical FLOP accounting for ragged Attention.  The compiled
    // stage's static FLOP count is capacity based because row lengths are not
    // known while stamping.  Once a batch has published its row-partition host
    // mirrors, report only score pairs belonging to logical rows.  Dense
    // Attention deliberately keeps using the existing static accounting.
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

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

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = "attention";
        auto& r = diagnostic.reads;
        detail::addStageTensor(r, "q", q);
        detail::addStageTensor(r, "k", k);
        detail::addStageTensor(r, "v", v);
        detail::addStageTensor(r, "bias", bias);
        detail::addStageTensor(r, "seq_len_q", seq_len_q);
        detail::addStageTensor(r, "seq_len_kv", seq_len_kv);
        detail::addStageTensor(r, "q_offsets", q_ragged_offsets);
        detail::addStageTensor(r, "kv_offsets", kv_ragged_offsets);
        detail::addStageTensor(r, "page_table_k", page_table_k);
        detail::addStageTensor(r, "page_table_v", page_table_v);
        detail::addStageTensor(r, "dropout_seed", dropout_seed);
        detail::addStageTensor(r, "dropout_offset", dropout_offset);
        detail::addStageTensor(r, "descale_q", descale_q);
        detail::addStageTensor(r, "descale_k", descale_k);
        detail::addStageTensor(r, "descale_v", descale_v);
        detail::addStageTensor(r, "descale_s", descale_s);
        detail::addStageTensor(r, "scale_s", scale_s);
        detail::addStageTensor(r, "scale_o", scale_o);
        detail::addStageTensor(diagnostic.writes, "output", output);
        if (forward_state != nullptr && forward_state->retain_for_backward)
            detail::addStageTensor(diagnostic.writes, "stats", forward_state->stats);
        detail::addStageTensor(diagnostic.writes, "amax_s", amax_s);
        detail::addStageTensor(diagnostic.writes, "amax_o", amax_o);
        return diagnostic;
    }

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

class StampedAttentionBackward final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::AttentionBackward;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimePhysicalFlopCount(); }

    void run();
    void runOn(Stream& run_stream) const override;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const override { backward_workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { backward_workspace.privatize("attention_backward_graph_capture"); }

    // Physical/runtime estimate preserves the cuDNN full-backward convention;
    // logical work below follows only gradient routes authored by the graph.
    [[nodiscard]] std::optional<uint64_t> runtimePhysicalFlopCount() const;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;

    uint32_t gpuNum() const override { return dQ.getPlacement().getDeviceNum(); }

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

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = "attention backward";
        auto& r = diagnostic.reads;
        detail::addStageTensor(r, "q", q);
        detail::addStageTensor(r, "k", k);
        detail::addStageTensor(r, "v", v);
        detail::addStageTensor(r, "bias", bias);
        detail::addStageTensor(r, "seq_len_q", seq_len_q);
        detail::addStageTensor(r, "seq_len_kv", seq_len_kv);
        detail::addStageTensor(r, "q_offsets", q_ragged_offsets);
        detail::addStageTensor(r, "kv_offsets", kv_ragged_offsets);
        detail::addStageTensor(r, "dropout_seed", dropout_seed);
        detail::addStageTensor(r, "dropout_offset", dropout_offset);
        detail::addStageTensor(r, "dO", dO);
        if (saved_forward_state != nullptr) {
            detail::addStageTensor(r, "o", saved_forward_state->output);
            detail::addStageTensor(r, "stats", saved_forward_state->stats);
        }
        auto& w = diagnostic.writes;
        detail::addStageTensor(w, "dQ", dQ);
        detail::addStageTensor(w, "dK", dK);
        detail::addStageTensor(w, "dV", dV);
        detail::addStageTensor(w, "dBias", dBiasScratch);
        for (const Tensor& output : outputs) {
            const bool listed = std::any_of(w.begin(), w.end(), [&](const StageTensorDiagnostic& written) {
                return output.isInitialized() && written.address == reinterpret_cast<uintptr_t>(output.getMemPtr<void>());
            });
            if (!listed)
                detail::addStageTensor(w, "output", output);
        }
        return diagnostic;
    }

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

}  // namespace ThorImplementation
