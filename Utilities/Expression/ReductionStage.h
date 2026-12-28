#pragma once

// The reduction stage family: dense reductions (sum, mean, min, max, ...), arg-min / arg-max, and the min / max
// backward (dense and segmented), run through Thor's reducers (Utilities/TensorOperations/Reduction) and the
// ReduceMinMaxBackward kernels. It holds the compiled payloads, the built reduction and its key, and the stamped
// stages. Compiling (EquationCompiler::compileReduction, compileArgMinMax, compileReduceMinMaxBackward), building
// (StampedEquation::buildReduction and its process-global built-reduction cache), the output-dims rule, the stamped
// stages' definitions, the stamp functions and the payloads' answers are ReductionStage.cpp.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledEquation.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ReduceMinMaxBackwardKernel.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/Reduction/ArgReducer.h"
#include "Utilities/TensorOperations/Reduction/Reducer.h"
#include "Utilities/TensorOperations/Reduction/SegmentedReducer.h"

namespace ThorImplementation {

class StampedSegmentedReduction;  // SegmentedStage.h

struct CompiledReduction : public CompiledStagePayload {
    const ExprOp op;
    std::vector<uint64_t> reduction_axes;
    std::vector<uint64_t> squeeze_axes;
    const DataType input_dtype;
    const DataType compute_dtype;
    const DataType output_dtype;

    bool operator==(const CompiledReduction& other) const = default;

    CompiledReduction(ExprOp op,
                      std::vector<uint64_t> reduction_axes,
                      std::vector<uint64_t> squeeze_axes,
                      DataType input_dtype,
                      DataType output_dtype,
                      std::optional<DataType> compute_dtype)
        : op(op),
          reduction_axes(std::move(reduction_axes)),
          squeeze_axes(std::move(squeeze_axes)),
          input_dtype(input_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : output_dtype),
          output_dtype(output_dtype) {
        // Canonical representation: sorted and uniquified
        std::sort(this->reduction_axes.begin(), this->reduction_axes.end());
        // Remove adjacent duplicates:
        this->reduction_axes.erase(std::unique(this->reduction_axes.begin(), this->reduction_axes.end()), this->reduction_axes.end());

        std::sort(this->squeeze_axes.begin(), this->squeeze_axes.end());
        this->squeeze_axes.erase(std::unique(this->squeeze_axes.begin(), this->squeeze_axes.end()), this->squeeze_axes.end());
    }

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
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
    // (Whether a stage is fused at all is StampedReduction::stageFusion's.)
    [[nodiscard]] bool restFinishesFused() const noexcept override { return true; }
};

struct CompiledArgMinMax : public CompiledStagePayload {
    const ExprOp op;
    std::vector<uint64_t> reduction_axes;
    std::vector<uint64_t> squeeze_axes;
    const DataType input_dtype;
    const DataType output_dtype;
    const DataType compute_dtype;

    bool operator==(const CompiledArgMinMax& other) const = default;

    CompiledArgMinMax(ExprOp op,
                      std::vector<uint64_t> reduction_axes,
                      std::vector<uint64_t> squeeze_axes,
                      DataType input_dtype,
                      DataType output_dtype,
                      std::optional<DataType> compute_dtype)
        : op(op),
          reduction_axes(std::move(reduction_axes)),
          squeeze_axes(std::move(squeeze_axes)),
          input_dtype(input_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32) {
        std::sort(this->reduction_axes.begin(), this->reduction_axes.end());
        this->reduction_axes.erase(std::unique(this->reduction_axes.begin(), this->reduction_axes.end()), this->reduction_axes.end());

        std::sort(this->squeeze_axes.begin(), this->squeeze_axes.end());
        this->squeeze_axes.erase(std::unique(this->squeeze_axes.begin(), this->squeeze_axes.end()), this->squeeze_axes.end());
    }

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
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

struct CompiledReduceMinMaxBackward : public CompiledStagePayload {
    const ExprOp op;
    std::vector<uint64_t> reduction_axes;
    std::vector<uint64_t> squeeze_axes;
    const DataType input_dtype;
    const DataType grad_output_dtype;
    const DataType output_dtype;
    const DataType compute_dtype;
    const bool segmented_by_offsets;
    const std::optional<DataType> offset_dtype;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return segmented_by_offsets ? RaggedPartitionRequirement::DEVICE_OFFSETS : RaggedPartitionRequirement::NONE;
    }

    bool operator==(const CompiledReduceMinMaxBackward& other) const = default;

    CompiledReduceMinMaxBackward(ExprOp op,
                                 std::vector<uint64_t> reduction_axes,
                                 std::vector<uint64_t> squeeze_axes,
                                 DataType input_dtype,
                                 DataType grad_output_dtype,
                                 DataType output_dtype,
                                 std::optional<DataType> compute_dtype,
                                 std::optional<DataType> offset_dtype = std::nullopt)
        : op(op),
          reduction_axes(std::move(reduction_axes)),
          squeeze_axes(std::move(squeeze_axes)),
          input_dtype(input_dtype),
          grad_output_dtype(grad_output_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32),
          segmented_by_offsets(offset_dtype.has_value()),
          offset_dtype(offset_dtype) {
        std::sort(this->reduction_axes.begin(), this->reduction_axes.end());
        this->reduction_axes.erase(std::unique(this->reduction_axes.begin(), this->reduction_axes.end()), this->reduction_axes.end());

        std::sort(this->squeeze_axes.begin(), this->squeeze_axes.end());
        this->squeeze_axes.erase(std::unique(this->squeeze_axes.begin(), this->squeeze_axes.end()), this->squeeze_axes.end());
    }

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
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

class StampedReduction final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Reduction;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<detail::ExpressionPhysicalExecutionKind> testExecutionCounterKind() const override {
        return detail::ExpressionPhysicalExecutionKind::Reduction;
    }

    void run();
    void runOn(Stream& run_stream) const override;

    // A sum to FP32 by one R / KR kernel takes part in fusing: what makes its input is made as it is added up
    // (KR/FusableKRSum.h), by the kernel and shape the reducer selected. A Split's finishing kernel is the rest. So does a
    // reduction by one joined pass (Joined/JoinedReduction.h), of any operation, with what reads its output too.
    [[nodiscard]] StageFusion stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const override;
    // And a sum over one middle run of its input, a bias's gradient: a joined pass makes partials of it, which a reducer of
    // its own then adds up (StampedReducer::fusableRows). By itself it runs the reducer's precompiled kernels.
    [[nodiscard]] std::vector<Tensor> alsoWrites() const override;  // a Split's partials or a sum of rows', as a fused kernel writes them
    [[nodiscard]] bool restWritesOutputs() const override { return isFusableInRows(); }
    void runRestOn(Stream& run_stream) const override;
    void releaseFusionMemory() const override {
        fused_partials = Tensor();
        partials_sum.reset();
    }
    // Whether it is a joined pass: fused with other plans' stages and its own plan's, as an elementwise kernel is.
    [[nodiscard]] bool isJoined() const { return arg_reduction == nullptr && cub_reduction != nullptr && cub_reduction->fusableJoined().has_value(); }
    // Whether it is fused as a sum of rows, with other plans' stages.
    [[nodiscard]] bool isFusableInRows() const { return arg_reduction == nullptr && cub_reduction != nullptr && cub_reduction->fusableRows().has_value(); }
    // Whether it may be fused with other plans' stages. The other kernels are fused within their plan
    // (StampedExecutionPlan::fuseReductions), and a loss's sum with the loss.
    [[nodiscard]] bool isFusableAcrossPlans() const { return isJoined() || isFusableInRows(); }
    // The reducer whose sum is fused (StampedReducer::fusedSumShapes); null where it is no such sum.
    [[nodiscard]] const StampedReducer* fusableReducer() const { return cub_reduction != nullptr && cub_reduction->fusableSum().has_value() ? cub_reduction.get() : nullptr; }

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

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

    // The reduced axes and layout, the input as the reduction reads it, and the output.
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = std::string(arg_reduction ? "arg reduction " : "reduction ") + opName(built_reduction->key.op) + ", layout " +
                            std::to_string(static_cast<unsigned>(getPath())) + ", axes";
        for (uint64_t axis : built_reduction->key.reduction_axes)
            diagnostic.detail += " " + std::to_string(axis);
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", input));
        diagnostic.writes.push_back(detail::stageTensorDiagnostic("output", output));
        return diagnostic;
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
    mutable Tensor fused_partials;
    mutable std::shared_ptr<StampedReducer> partials_sum;  // of a sum of rows' partials, over the shards, to the output
    Stream stream;
};

class StampedArgMinMax final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::ArgMinMax;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<detail::ExpressionPhysicalExecutionKind> testExecutionCounterKind() const override {
        return detail::ExpressionPhysicalExecutionKind::Reduction;
    }

    void run();
    void runOn(Stream& run_stream) const override;
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }

    StampedArgMinMax(std::shared_ptr<BuiltReduction> built,
                     const StridedSpan& input,
                     const Tensor& output,
                     const Stream& stream);

   private:
    const std::shared_ptr<BuiltReduction> built_reduction;
    const StridedSpan input;
    Tensor output;
    std::shared_ptr<StampedArgReducer> cub_arg_reduction;
    Stream stream;
};

class StampedReduceMinMaxBackward final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::ReduceMinMaxBackward;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimeLogicalFlopCount(); }

    void run();
    void runOn(Stream& run_stream) const override;
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;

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
    mutable Tensor output;  // runOn zeroes it with memsetAsync, which is not const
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
}  // namespace std
