#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/ReusableEventPool.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/BatchedMatmulPlan.h"
#include "Utilities/Expression/EquationRunner.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedEquationInternal.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"
#include "Utilities/TensorOperations/Copy/StridedCopy.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"

#include <cudnn_frontend.h>

#include <algorithm>
#ifdef THOR_DEBUG
#include <atomic>
#endif
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "DeepLearning/Implementation/ThorError.h"

using namespace std;

namespace ThorImplementation {

namespace fe = cudnn_frontend;

namespace {
#ifdef THOR_DEBUG
struct AtomicExpressionPhysicalExecutionProvenanceCounters {
    std::atomic<uint64_t> forward{0};
    std::atomic<uint64_t> backward_gradient{0};
};

struct AtomicExpressionTestExecutionCounters {
    AtomicExpressionPhysicalExecutionProvenanceCounters fused_kernel;
    AtomicExpressionPhysicalExecutionProvenanceCounters reduction;
    AtomicExpressionPhysicalExecutionProvenanceCounters matmul;
    AtomicExpressionPhysicalExecutionProvenanceCounters convolution;
    AtomicExpressionPhysicalExecutionProvenanceCounters rms_norm;
    AtomicExpressionPhysicalExecutionProvenanceCounters softmax;
};

AtomicExpressionTestExecutionCounters& expressionExecutionCountersStorage() {
    static AtomicExpressionTestExecutionCounters counters;
    return counters;
}

AtomicExpressionPhysicalExecutionProvenanceCounters& countersForKind(
    AtomicExpressionTestExecutionCounters& counters,
    detail::ExpressionPhysicalExecutionKind kind) {
    switch (kind) {
        case detail::ExpressionPhysicalExecutionKind::FusedKernel:
            return counters.fused_kernel;
        case detail::ExpressionPhysicalExecutionKind::Reduction:
            return counters.reduction;
        case detail::ExpressionPhysicalExecutionKind::Matmul:
            return counters.matmul;
        case detail::ExpressionPhysicalExecutionKind::Convolution:
            return counters.convolution;
        case detail::ExpressionPhysicalExecutionKind::RmsNorm:
            return counters.rms_norm;
        case detail::ExpressionPhysicalExecutionKind::Softmax:
            return counters.softmax;
    }
    throw std::runtime_error("Unknown Expression physical execution counter kind.");
}

void resetAtomicProvenanceCounters(AtomicExpressionPhysicalExecutionProvenanceCounters& counters) {
    counters.forward.store(0, std::memory_order_relaxed);
    counters.backward_gradient.store(0, std::memory_order_relaxed);
}

ExpressionPhysicalExecutionProvenanceCounters snapshotAtomicProvenanceCounters(
    const AtomicExpressionPhysicalExecutionProvenanceCounters& counters) {
    return ExpressionPhysicalExecutionProvenanceCounters{
        .forward = counters.forward.load(std::memory_order_relaxed),
        .backward_gradient = counters.backward_gradient.load(std::memory_order_relaxed),
    };
}
#endif

}  // namespace

#ifdef THOR_DEBUG
void resetExpressionTestExecutionCounters() {
    AtomicExpressionTestExecutionCounters& counters = expressionExecutionCountersStorage();
    resetAtomicProvenanceCounters(counters.fused_kernel);
    resetAtomicProvenanceCounters(counters.reduction);
    resetAtomicProvenanceCounters(counters.matmul);
    resetAtomicProvenanceCounters(counters.convolution);
    resetAtomicProvenanceCounters(counters.rms_norm);
    resetAtomicProvenanceCounters(counters.softmax);
}

ExpressionTestExecutionCounters expressionTestExecutionCounters() {
    const AtomicExpressionTestExecutionCounters& counters = expressionExecutionCountersStorage();
    return ExpressionTestExecutionCounters{
        .fused_kernel = snapshotAtomicProvenanceCounters(counters.fused_kernel),
        .reduction = snapshotAtomicProvenanceCounters(counters.reduction),
        .matmul = snapshotAtomicProvenanceCounters(counters.matmul),
        .convolution = snapshotAtomicProvenanceCounters(counters.convolution),
        .rms_norm = snapshotAtomicProvenanceCounters(counters.rms_norm),
        .softmax = snapshotAtomicProvenanceCounters(counters.softmax),
    };
}

void detail::recordExpressionPhysicalExecutionForTests(ExpressionPhysicalExecutionKind kind,
                                                       ExpressionExecutionProvenance provenance) {
    AtomicExpressionPhysicalExecutionProvenanceCounters& counters =
        countersForKind(expressionExecutionCountersStorage(), kind);
    switch (provenance) {
        case ExpressionExecutionProvenance::Forward:
            counters.forward.fetch_add(1, std::memory_order_relaxed);
            return;
        case ExpressionExecutionProvenance::BackwardGradient:
            counters.backward_gradient.fetch_add(1, std::memory_order_relaxed);
            return;
    }
    throw std::runtime_error("Unknown Expression execution provenance.");
}
#endif

bool tensorMatches(const Tensor& lhs, const Tensor& rhs) {
    return lhs.isInitialized() && rhs.isInitialized() && lhs == rhs && lhs.getDimensions() == rhs.getDimensions() &&
           lhs.getDataType() == rhs.getDataType() && lhs.getPlacement() == rhs.getPlacement();
}

uint64_t raggedFlopCheckedMul(uint64_t lhs, uint64_t rhs, const char* where) {
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        throw std::runtime_error(std::string("FLOP count overflow in ") + where + ".");
    }
    return lhs * rhs;
}

uint64_t raggedFlopCheckedAdd(uint64_t lhs, uint64_t rhs, const char* where) {
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
        throw std::runtime_error(std::string("FLOP count overflow in ") + where + ".");
    }
    return lhs + rhs;
}

std::optional<uint64_t> runtimeRaggedActiveValueCount(const Tensor& carrier,
                                                       uint64_t batch_size,
                                                       uint64_t max_active_values,
                                                       uint64_t valid_example_count) noexcept {
    try {
        if (batch_size == 0 || max_active_values == 0 || !RowPartitionRuntime::hasPublishedHostState(carrier)) {
            return std::nullopt;
        }
        const uint64_t valid_rows = valid_example_count == 0 ? batch_size : valid_example_count;
        if (valid_rows > batch_size) {
            return std::nullopt;
        }

        // The host publication is already authoritative and validated when it
        // is installed.  Read the cached scalar for a complete batch or the one
        // requested prefix boundary directly from the carrier.  Do not rebuild
        // RowPartitionRuntime here: that would copy/validate the whole offsets
        // vector on every telemetry query and turn accounting into O(batch).
        const std::optional<uint64_t> active_values =
            valid_rows == batch_size
                ? RowPartitionRuntime::getPublishedHostActiveValueCountIfAvailable(carrier)
                : RowPartitionRuntime::getPublishedHostOffsetIfAvailable(carrier, valid_rows);
        if (!active_values.has_value() || active_values.value() > max_active_values) {
            return std::nullopt;
        }
        return active_values;
    } catch (...) {
        // Logical-work accounting is best-effort telemetry and must never make
        // an otherwise valid submitted batch fail.
        return std::nullopt;
    }
}

std::optional<uint64_t> runtimePackedLogicalNumel(const Tensor& offsets,
                                                   uint64_t batch_size,
                                                   uint64_t packed_row_capacity,
                                                   const Tensor& values,
                                                   const char* where,
                                                   uint64_t valid_example_count) {
    if (batch_size == 0 || packed_row_capacity == 0 || values.getTotalNumElements() % packed_row_capacity != 0) {
        return std::nullopt;
    }
    const std::optional<uint64_t> active_rows =
        runtimeRaggedActiveValueCount(offsets, batch_size, packed_row_capacity, valid_example_count);
    if (!active_rows.has_value()) {
        return std::nullopt;
    }
    const uint64_t elements_per_packed_row = values.getTotalNumElements() / packed_row_capacity;
    return raggedFlopCheckedMul(active_rows.value(), elements_per_packed_row, where);
}

uint64_t logicalTensorBytesForElements(uint64_t elements, DataType dtype, const char* where) {
    const float element_size = TensorDescriptor::getElementSizeInBytes(dtype);
    const uint64_t whole_element_size = static_cast<uint64_t>(element_size);
    if (whole_element_size == 0 || static_cast<float>(whole_element_size) != element_size) {
        throw std::runtime_error(std::string(where) + " requires a whole-byte logical tensor dtype.");
    }
    return raggedFlopCheckedMul(elements, whole_element_size, where);
}

uint64_t logicalTensorBytesForActiveElements(uint64_t active_elements, const Tensor& tensor, const char* where) {
    return logicalTensorBytesForElements(active_elements, tensor.getDataType(), where);
}

void StampedEquation::run() { runOn(stream); }

void StampedEquation::runOn(Stream& run_stream) const {
    if (!compiledEquation) {
        throw std::runtime_error("StampedEquation::runOn called with null compiled equation.");
    }

    if (outputs.empty()) {
        throw std::runtime_error("StampedEquation::runOn called with no output tensors.");
    }

    for (size_t i = 0; i < compiledEquation->input_kinds.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            throw std::runtime_error("StampedEquation::runOn requires runtime scalar values. Call run(runtime_scalars).");
        }
    }

    EquationRunner::run(compiledEquation, inputs, outputs, run_stream);
}

void StampedEquation::run(const std::unordered_map<std::string, float>& runtime_scalars) { runOnWithRuntimeScalars(stream, runtime_scalars); }

void StampedEquation::runOnWithRuntimeScalars(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    if (!compiledEquation) {
        throw std::runtime_error("StampedEquation::runOn called with null compiled equation.");
    }

    if (outputs.empty()) {
        throw std::runtime_error("StampedEquation::runOn called with no output tensors.");
    }

    if (runtime_scalars.empty()) {
        runOn(run_stream);
        return;
    }

    // The runtime-scalar slots' values, in slot order, handed to the runner beside the stamp's inputs (which are not
    // copied). Per-thread scratch: no allocation once warm; the runner copies the values before it returns.
    thread_local std::vector<float> runtime_scalar_values;
    runtime_scalar_values.clear();
    size_t distinct_names = 0;
    for (size_t i = 0; i < inputNames.size(); ++i) {
        if (compiledEquation->input_kinds[i] != NamedInput::Kind::RuntimeScalarFp32) {
            continue;
        }

        const std::string& name = inputNames[i];
        auto it = runtime_scalars.find(name);
        if (it == runtime_scalars.end()) {
            throw std::runtime_error("Missing value for runtime scalar: " + name +
                                     "  - if it was meant to be constant, use a constant scalar instead.");
        }
        runtime_scalar_values.push_back(it->second);

        // A name may feed more than one slot: count it once.
        bool earlier = false;
        for (size_t j = 0; j < i && !earlier; ++j) {
            earlier = compiledEquation->input_kinds[j] == NamedInput::Kind::RuntimeScalarFp32 && inputNames[j] == name;
        }
        distinct_names += earlier ? 0 : 1;
    }

    // Every name given was found among the slots, so the counts differ only if some name given feeds no slot.
    if (distinct_names != runtime_scalars.size()) {
        for (const auto& [name, _] : runtime_scalars) {
            bool consumed = false;
            for (size_t i = 0; i < inputNames.size() && !consumed; ++i) {
                consumed = compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32 && inputNames[i] == name;
            }
            if (!consumed) {
                throw std::runtime_error("Unexpected runtime scalar override for stamped equation: " + name);
            }
        }
    }

    EquationRunner::run(compiledEquation, inputs, outputs, run_stream, runtime_scalar_values);
}

bool StampedEquation::takesExactlyRuntimeScalars(const std::unordered_map<std::string, float>& runtime_scalars) const {
    size_t distinct_names = 0;
    for (size_t i = 0; i < inputNames.size(); ++i) {
        if (compiledEquation->input_kinds[i] != NamedInput::Kind::RuntimeScalarFp32) {
            continue;
        }
        const std::string& name = inputNames[i];
        if (!runtime_scalars.contains(name)) {
            return false;
        }
        bool earlier = false;
        for (size_t j = 0; j < i && !earlier; ++j) {
            earlier = compiledEquation->input_kinds[j] == NamedInput::Kind::RuntimeScalarFp32 && inputNames[j] == name;
        }
        distinct_names += earlier ? 0 : 1;
    }
    return distinct_names == runtime_scalars.size();
}

std::optional<uint64_t> RuntimeRaggedFusedFlopAccounting::runtimeLogicalFlopCount(
    uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active_values =
            runtimeRaggedActiveValueCount(row_partition_offsets, batch_size, max_active_values, valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }
        if (active_values.value() == 0) {
            return 0;
        }
        return raggedFlopCheckedAdd(
            raggedFlopCheckedMul(active_values.value(), flops_per_active_value, "RuntimeRaggedFusedFlopAccounting"),
            fixed_flops_when_nonempty,
            "RuntimeRaggedFusedFlopAccounting");
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> RuntimeRaggedFusedByteAccounting::runtimeLogicalByteCount(
    uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active_values =
            runtimeRaggedActiveValueCount(row_partition_offsets, batch_size, max_active_values, valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }
        if (active_values.value() == 0) {
            return 0;
        }
        return raggedFlopCheckedAdd(
            raggedFlopCheckedMul(active_values.value(), bytes_per_active_value, "RuntimeRaggedFusedByteAccounting"),
            fixed_bytes_when_nonempty,
            "RuntimeRaggedFusedByteAccounting");
    } catch (...) {
        return std::nullopt;
    }
}

namespace {
const StampedConditional& retainedStateConditional(const StampedExecutionPlan& plan,
                                                   const std::vector<StampedExecutionStage>& steps) {
    (void)plan;
    const StampedConditional* const conditional = steps.size() == 1 ? steps.front().stageAs<StampedConditional>() : nullptr;
    if (conditional == nullptr) {
        throw std::runtime_error(
            "Branch-qualified retained-forward lookup requires a graph-level conditional execution plan.");
    }
    return *conditional;
}
}  // namespace

Tensor StampedExecutionPlan::retainedForwardValue(const std::vector<uint8_t>& conditional_branch_path,
                                                  uint32_t logical_node_index) const {
    if (conditional_branch_path.empty()) {
        return retainedForwardValue(logical_node_index);
    }
    const StampedConditional& conditional = retainedStateConditional(*this, steps);
    std::vector<uint8_t> remaining(conditional_branch_path.begin() + 1, conditional_branch_path.end());
    if (conditional_branch_path.front() == 0) {
        return conditional.thenPlan().retainedForwardValue(remaining, logical_node_index);
    }
    if (conditional_branch_path.front() == 1) {
        return conditional.elsePlan().retainedForwardValue(remaining, logical_node_index);
    }
    throw std::runtime_error("Conditional retained-forward path contains an invalid child selector.");
}

Tensor StampedExecutionPlan::retainedForwardEpilogueAux(const std::vector<uint8_t>& conditional_branch_path,
                                                        uint32_t logical_node_index) const {
    if (conditional_branch_path.empty()) {
        return retainedForwardEpilogueAux(logical_node_index);
    }
    const StampedConditional& conditional = retainedStateConditional(*this, steps);
    std::vector<uint8_t> remaining(conditional_branch_path.begin() + 1, conditional_branch_path.end());
    if (conditional_branch_path.front() == 0) {
        return conditional.thenPlan().retainedForwardEpilogueAux(remaining, logical_node_index);
    }
    if (conditional_branch_path.front() == 1) {
        return conditional.elsePlan().retainedForwardEpilogueAux(remaining, logical_node_index);
    }
    throw std::runtime_error("Conditional retained-forward path contains an invalid child selector.");
}

Tensor StampedExecutionPlan::retainedConditionalPredicate(
    const std::vector<uint8_t>& conditional_branch_path) const {
    const StampedConditional& conditional = retainedStateConditional(*this, steps);
    if (conditional_branch_path.empty()) {
        return conditional.predicatePlan().output();
    }

    std::vector<uint8_t> remaining(conditional_branch_path.begin() + 1, conditional_branch_path.end());
    if (conditional_branch_path.front() == 0) {
        return conditional.thenPlan().retainedConditionalPredicate(remaining);
    }
    if (conditional_branch_path.front() == 1) {
        return conditional.elsePlan().retainedConditionalPredicate(remaining);
    }
    throw std::runtime_error("Conditional retained-forward path contains an invalid child selector.");
}

std::vector<RetainedAttentionForwardValues> StampedExecutionPlan::retainAttentionForwardValuesForBackward() {
    std::vector<RetainedAttentionForwardValues> retained;
    for (const StampedExecutionStage& stage : steps) {
        StampedAttention* const attention = stage.stageAs<StampedAttention>();
        if (attention == nullptr) {
            continue;
        }

        attention->retainForwardStateForBackward();
        RetainedAttentionForwardValues values{
            .q = attention->getQueryTensor(),
            .k = attention->getKeyTensor(),
            .v = attention->getValueTensor(),
            .o = attention->getOutputTensor(),
            .forward_state = attention->getForwardState(),
        };
        if (!values.complete()) {
            throw std::runtime_error("Attention forward retention did not produce complete Q/K/V/O/stats state.");
        }
        if (!(values.forward_state->output == values.o)) {
            throw std::runtime_error("Attention forward retention did not preserve the physical SDPA output tensor identity.");
        }
        retained.push_back(std::move(values));
    }
    return retained;
}

void StampedExecutionPlan::linkAttentionBackwardStatesFrom(const StampedExecutionPlan& forward_plan) {
    for (const StampedExecutionStage& backward_stage : steps) {
        if (StampedConditional* const backward_conditional = backward_stage.stageAs<StampedConditional>();
            backward_conditional != nullptr) {
            const StampedConditional& forward_conditional = retainedStateConditional(forward_plan, forward_plan.steps);
            backward_conditional->thenPlan().linkAttentionBackwardStatesFrom(forward_conditional.thenPlan());
            backward_conditional->elsePlan().linkAttentionBackwardStatesFrom(forward_conditional.elsePlan());
            continue;
        }
        StampedAttentionBackward* const backward = backward_stage.stageAs<StampedAttentionBackward>();
        if (backward == nullptr) {
            continue;
        }
        bool linked = false;
        for (const StampedExecutionStage& forward_stage : forward_plan.steps) {
            const std::shared_ptr<StampedAttention> forward = forward_stage.sharedStageAs<StampedAttention>();
            if (forward == nullptr) {
                continue;
            }
            if (backward->tryLinkForwardStateFrom(forward)) {
                linked = true;
                break;
            }
        }
        if (!linked) {
            throw std::runtime_error(
                "Attention backward stage could not find the matching retained real-forward state provider.");
        }
    }
}

void StampedExecutionPlan::linkLayerNormBackwardStatesFrom(const StampedExecutionPlan& forward_plan) {
    for (const StampedExecutionStage& backward_stage : steps) {
        if (StampedConditional* const backward_conditional = backward_stage.stageAs<StampedConditional>();
            backward_conditional != nullptr) {
            const StampedConditional& forward_conditional = retainedStateConditional(forward_plan, forward_plan.steps);
            backward_conditional->thenPlan().linkLayerNormBackwardStatesFrom(forward_conditional.thenPlan());
            backward_conditional->elsePlan().linkLayerNormBackwardStatesFrom(forward_conditional.elsePlan());
            continue;
        }
        StampedLayerNormBackward* const backward = backward_stage.stageAs<StampedLayerNormBackward>();
        if (backward == nullptr) continue;
        bool linked = false;
        for (const StampedExecutionStage& forward_stage : forward_plan.steps) {
            const std::shared_ptr<StampedLayerNorm> forward = forward_stage.sharedStageAs<StampedLayerNorm>();
            if (forward == nullptr) continue;
            if (backward->tryLinkForwardStateFrom(forward)) {
                linked = true;
                break;
            }
        }
        if (!linked) {
            throw std::runtime_error(
                "LayerNorm backward could not find its matching real training-forward state provider.");
        }
    }
}

void StampedExecutionPlan::linkReduceMinMaxBackwardWinnersFrom(const StampedExecutionPlan& forward_plan) {
    for (const StampedExecutionStage& backward_stage : steps) {
        if (StampedConditional* const backward_conditional = backward_stage.stageAs<StampedConditional>();
            backward_conditional != nullptr) {
            const StampedConditional& forward_conditional = retainedStateConditional(forward_plan, forward_plan.steps);
            backward_conditional->thenPlan().linkReduceMinMaxBackwardWinnersFrom(forward_conditional.thenPlan());
            backward_conditional->elsePlan().linkReduceMinMaxBackwardWinnersFrom(forward_conditional.elsePlan());
            continue;
        }
        StampedReduceMinMaxBackward* const backward = backward_stage.stageAs<StampedReduceMinMaxBackward>();
        if (backward == nullptr) {
            continue;
        }
        for (const StampedExecutionStage& forward_stage : forward_plan.steps) {
            if (const std::shared_ptr<StampedReduction> forward = forward_stage.sharedStageAs<StampedReduction>(); forward != nullptr) {
                if (backward->tryLinkForwardWinnersFrom(forward)) {
                    break;
                }
            } else if (const std::shared_ptr<StampedSegmentedReduction> segmented_forward =
                           forward_stage.sharedStageAs<StampedSegmentedReduction>();
                       segmented_forward != nullptr) {
                if (backward->tryLinkForwardWinnersFrom(segmented_forward)) {
                    break;
                }
            }
        }
    }
}

std::vector<std::pair<bool, bool>> StampedExecutionPlan::reduceMinMaxBackwardRoutes() const {
    std::vector<std::pair<bool, bool>> routes;
    for (const StampedExecutionStage& stage : steps) {
        if (StampedReduceMinMaxBackward* const backward = stage.stageAs<StampedReduceMinMaxBackward>();
            backward != nullptr) {
            routes.emplace_back(backward->readsForwardWinners(), backward->writesGradientInOnePass());
        }
    }
    return routes;
}

void StampedExecutionPlan::linkRmsNormBackwardStatesFrom(const StampedExecutionPlan& forward_plan) {
    for (const StampedExecutionStage& backward_stage : steps) {
        if (StampedConditional* const backward_conditional = backward_stage.stageAs<StampedConditional>();
            backward_conditional != nullptr) {
            const StampedConditional& forward_conditional = retainedStateConditional(forward_plan, forward_plan.steps);
            backward_conditional->thenPlan().linkRmsNormBackwardStatesFrom(forward_conditional.thenPlan());
            backward_conditional->elsePlan().linkRmsNormBackwardStatesFrom(forward_conditional.elsePlan());
            continue;
        }
        StampedRmsNormBackward* const backward = backward_stage.stageAs<StampedRmsNormBackward>();
        if (backward == nullptr) {
            continue;
        }
        bool linked = false;
        for (const StampedExecutionStage& forward_stage : forward_plan.steps) {
            const std::shared_ptr<StampedRmsNorm> forward = forward_stage.sharedStageAs<StampedRmsNorm>();
            if (forward == nullptr) {
                continue;
            }
            if (backward->tryLinkForwardStateFrom(forward)) {
                linked = true;
                break;
            }
        }
        if (!linked) {
            throw std::runtime_error(
                "RMSNorm backward stage could not find a matching forward RMSNorm state provider in the linked forward plan.");
        }
    }
}

void StampedExecutionPlan::rebuildConditionalGraphsAfterCrossPlanLinking() {
    for (const StampedExecutionStage& stage : steps) {
        StampedConditional* const conditional = stage.stageAs<StampedConditional>();
        if (conditional == nullptr) {
            continue;
        }
        conditional->thenPlan().rebuildConditionalGraphsAfterCrossPlanLinking();
        conditional->elsePlan().rebuildConditionalGraphsAfterCrossPlanLinking();
        conditional->rebuildGraph();
    }
}

bool StampedExecutionPlan::requiresRuntimeScalars() const { return !runtimeScalarNames().empty(); }

std::unordered_set<std::string> StampedExecutionPlan::runtimeScalarNames() const {
    std::unordered_set<std::string> names;
    for (const StampedExecutionStage& stage : steps) {
        std::unordered_set<std::string> stage_names = stage.runtimeScalarNames();
        names.insert(stage_names.begin(), stage_names.end());
    }
    return names;
}

void StampedExecutionPlan::materializeOutputsOn(Stream& run_stream) const {
    for (const StampedOutputMaterialization& materialization : output_materializations)
        launchCopyToDense(materialization.plan, materialization.source, materialization.destination, run_stream);
}

detail::StampedExecutionSchedule detail::buildStampedExecutionSchedule(const std::vector<StampedExecutionStage>& steps,
                                                                        uint32_t caller_gpu_num) {
    StampedExecutionSchedule schedule;
    schedule.stage_lane_indices.resize(steps.size());
    schedule.stage_has_downstream_dependency.assign(steps.size(), false);
    schedule.stage_needs_completion_event.assign(steps.size(), false);
    schedule.lane_gpu_nums.push_back(caller_gpu_num);

    if (steps.empty()) {
        return schedule;
    }

    std::vector<std::vector<uint32_t>> children(steps.size());
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        for (uint32_t dep_stage_idx : steps[stage_idx].dependency_stage_indices) {
            if (dep_stage_idx >= stage_idx) {
                throw std::runtime_error(
                    "StampedExecutionPlan::runOn requires dependency_stage_indices to be topologically ordered.");
            }
            children[dep_stage_idx].push_back(stage_idx);
        }
    }

    // At a fork, exactly one child continues on the producer's lane. Other children receive new lanes and therefore
    // may execute concurrently. Prefer the first same-GPU child so a normal linear chain never leaves its stream.
    std::vector<std::optional<uint32_t>> continuation_child(steps.size());
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        for (uint32_t child_idx : children[stage_idx]) {
            if (steps[child_idx].gpu_num == steps[stage_idx].gpu_num) {
                continuation_child[stage_idx] = child_idx;
                break;
            }
        }
    }

    bool caller_root_claimed = false;
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        const StampedExecutionStage& stage = steps[stage_idx];

        // Thor deliberately keeps each operation-local cuDNN Frontend convolution
        // plan on its stamping execution domain. Do not migrate these stages to helper
        // lanes after placement; this is an ownership/scheduling policy rather than an
        // assertion that cuDNN plans are intrinsically bound to their creation handle.
        // Cross-stream dependencies still use events.
        if (stage.requiresStampedStream()) {
            if (stage.gpu_num != caller_gpu_num) {
                throw std::runtime_error(
                    "Stamped cuDNN convolution stage cannot be scheduled on a different GPU from its stamping Stream.");
            }
            schedule.stage_lane_indices[stage_idx] = 0;
            if (stage.dependency_stage_indices.empty()) {
                caller_root_claimed = true;
            }
            continue;
        }

        std::optional<uint32_t> inherited_lane;
        for (uint32_t dep_stage_idx : stage.dependency_stage_indices) {
            if (!continuation_child[dep_stage_idx].has_value() ||
                continuation_child[dep_stage_idx].value() != stage_idx ||
                steps[dep_stage_idx].gpu_num != stage.gpu_num) {
                continue;
            }

            const uint32_t candidate_lane = schedule.stage_lane_indices[dep_stage_idx];
            if (!inherited_lane.has_value() || candidate_lane == 0) {
                inherited_lane = candidate_lane;
            }
            if (candidate_lane == 0) {
                break;
            }
        }

        if (inherited_lane.has_value()) {
            schedule.stage_lane_indices[stage_idx] = inherited_lane.value();
            continue;
        }

        if (stage.dependency_stage_indices.empty() && !caller_root_claimed && stage.gpu_num == caller_gpu_num) {
            schedule.stage_lane_indices[stage_idx] = 0;
            caller_root_claimed = true;
            continue;
        }

        schedule.stage_lane_indices[stage_idx] = static_cast<uint32_t>(schedule.lane_gpu_nums.size());
        schedule.lane_gpu_nums.push_back(stage.gpu_num);
    }

    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        if (steps[stage_idx].dependency_stage_indices.empty() && schedule.stage_lane_indices[stage_idx] != 0) {
            schedule.needs_caller_ready_event = true;
        }
        for (uint32_t dep_stage_idx : steps[stage_idx].dependency_stage_indices) {
            schedule.stage_has_downstream_dependency[dep_stage_idx] = true;
            if (schedule.stage_lane_indices[dep_stage_idx] != schedule.stage_lane_indices[stage_idx]) {
                schedule.stage_needs_completion_event[dep_stage_idx] = true;
            }
        }
    }
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        if (!schedule.stage_has_downstream_dependency[stage_idx] && schedule.stage_lane_indices[stage_idx] != 0) {
            schedule.stage_needs_completion_event[stage_idx] = true;
        }
    }

    return schedule;
}

void StampedExecutionPlan::run() { runOn(stream); }

void StampedExecutionPlan::run(const std::unordered_map<std::string, float>& runtime_scalars) { runOn(stream, runtime_scalars); }

void StampedExecutionPlan::runOn(Stream& run_stream) const { runOn(run_stream, {}); }

void StampedExecutionPlan::runStageForDiagnostics(size_t stage_index,
                                                  Stream& run_stream,
                                                  const std::unordered_map<std::string, float>& runtime_scalars) const {
    if (stage_index >= steps.size()) {
        throw std::runtime_error("StampedExecutionPlan::runStageForDiagnostics: stage " + std::to_string(stage_index) +
                                 " of a plan of " + std::to_string(steps.size()) + " stages.");
    }
    const StampedExecutionStage& stage = steps[stage_index];
    if ((stage.requiresStampedStream() || uses_stream_plan_temporaries) && run_stream != stream) {
        throw std::runtime_error(
            "StampedExecutionPlan::runStageForDiagnostics: this stage runs only on the plan's stamping stream.");
    }
    std::unordered_map<std::string, float> stage_runtime_scalars;
    for (const std::string& name : stage.runtimeScalarNames()) {
        auto it = runtime_scalars.find(name);
        if (it == runtime_scalars.end()) {
            throw std::runtime_error("Missing value for runtime scalar: " + name);
        }
        stage_runtime_scalars.emplace(name, it->second);
    }
    if (stage_runtime_scalars.empty()) {
        stage.runOn(run_stream);
    } else {
        stage.runOn(run_stream, stage_runtime_scalars);
    }
}

void StampedExecutionPlan::runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    if (uses_stream_plan_temporaries && run_stream != stream) {
        throw std::runtime_error(
            "StampedExecutionPlan whose temporaries live in its stamping stream's plan-temporary arena must run on that "
            "stream: plans on other streams could overwrite them while it runs.");
    }
    if (steps.empty()) {
        materializeOutputsOn(run_stream);
        return;
    }

    if (run_stream != stream) {
        for (const StampedExecutionStage& stage : steps) {
            if (stage.requiresStampedStream()) {
                throw std::runtime_error(
                    "StampedExecutionPlan containing cuDNN Frontend convolution must run on the same Stream used for "
                    "stamping because Thor keeps operation-local convolution execution state in that stamping domain.");
            }
        }
    }

    // The overwhelmingly common single-stage plan needs no DAG scheduler at runtime. Runtime-scalar plans retain the
    // general path so their override validation semantics remain unchanged.
    if (steps.size() == 1 && steps.front().dependency_stage_indices.empty() && runtime_scalars.empty()) {
        steps.front().runOn(run_stream);
        materializeOutputsOn(run_stream);
        return;
    }

    // A single fused-kernel stage on the caller's GPU, given exactly the runtime scalars it takes (an optimizer
    // update, every batch), runs on the caller's values directly: the general path below copies every name into three
    // containers a launch, and here it would hand the stage the same values on the same stream. A missing or extra
    // name takes the general path, which reports it as it always has.
    if (steps.size() == 1 && steps.front().dependency_stage_indices.empty()) {
        const StampedExecutionStage& only_stage = steps.front();
        const StampedEquation* const kernel = only_stage.stageAs<StampedEquation>();
        if (kernel != nullptr && only_stage.gpu_num == static_cast<uint32_t>(run_stream.getGpuNum()) &&
            kernel->takesExactlyRuntimeScalars(runtime_scalars)) {
            only_stage.runOn(run_stream, runtime_scalars);
            materializeOutputsOn(run_stream);
            return;
        }
    }

    std::optional<detail::StampedExecutionSchedule> alternate_schedule;
    const detail::StampedExecutionSchedule* schedule_ptr = &execution_schedule;
    if (run_stream.getGpuNum() != stream.getGpuNum()) {
        alternate_schedule = detail::buildStampedExecutionSchedule(steps, static_cast<uint32_t>(run_stream.getGpuNum()));
        schedule_ptr = &alternate_schedule.value();
    }
    const detail::StampedExecutionSchedule& schedule = *schedule_ptr;

    // No branch means no scheduler: CUDA stream ordering is the entire dependency mechanism. This is the normal path
    // for a linear multi-stage expression and intentionally performs no helper-stream lookup or event bookkeeping.
    if (schedule.lane_gpu_nums.size() == 1) {
        std::unordered_set<std::string> consumed_runtime_scalar_names;
        for (const StampedExecutionStage& stage : steps) {
            std::unordered_map<std::string, float> stage_runtime_scalars;
            if (!runtime_scalars.empty()) {
                std::unordered_set<std::string> needed_names = stage.runtimeScalarNames();
                if (!needed_names.empty()) {
                    stage_runtime_scalars.reserve(needed_names.size());
                    for (const std::string& name : needed_names) {
                        auto it = runtime_scalars.find(name);
                        if (it == runtime_scalars.end()) {
                            throw std::runtime_error(
                                "Missing value for runtime scalar: " + name +
                                "  - if it was meant to be constant, use a constant scalar instead.");
                        }
                        stage_runtime_scalars.emplace(name, it->second);
                        consumed_runtime_scalar_names.insert(name);
                    }
                }
            }

            if (stage_runtime_scalars.empty())
                stage.runOn(run_stream);
            else
                stage.runOn(run_stream, stage_runtime_scalars);
        }

        for (const auto& [name, _] : runtime_scalars) {
            if (!consumed_runtime_scalar_names.contains(name)) {
                throw std::runtime_error("Unexpected runtime scalar override for stamped execution plan: " + name);
            }
        }
        materializeOutputsOn(run_stream);
        return;
    }

    std::vector<Stream> lane_streams;
    lane_streams.reserve(schedule.lane_gpu_nums.size());
    lane_streams.push_back(run_stream);
    for (uint32_t lane_idx = 1; lane_idx < schedule.lane_gpu_nums.size(); ++lane_idx) {
        lane_streams.push_back(Expression::getNextHelperStream(schedule.lane_gpu_nums[lane_idx]));
    }

    size_t expected_event_count = schedule.needs_caller_ready_event ? 1 : 0;
    for (bool needs_event : schedule.stage_needs_completion_event) {
        expected_event_count += needs_event ? 1 : 0;
    }

    ReusableEventLeases event_leases(expected_event_count);
    std::optional<Event> caller_stream_ready;
    if (schedule.needs_caller_ready_event) {
        caller_stream_ready = event_leases.acquire(static_cast<uint32_t>(run_stream.getGpuNum()));
        run_stream.putEvent(caller_stream_ready.value());
    }

    std::vector<std::optional<Event>> completion_events(steps.size());
    std::unordered_set<std::string> consumed_runtime_scalar_names;

    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        const StampedExecutionStage& stage = steps[stage_idx];
        Stream& launch_stream_ref = lane_streams[schedule.stage_lane_indices[stage_idx]];

        if (stage.dependency_stage_indices.empty() && schedule.stage_lane_indices[stage_idx] != 0) {
            THOR_THROW_IF_FALSE(caller_stream_ready.has_value());
            launch_stream_ref.waitEvent(caller_stream_ready.value());
        }

        for (uint32_t dep_stage_idx : stage.dependency_stage_indices) {
            Stream& dependency_stream = lane_streams[schedule.stage_lane_indices[dep_stage_idx]];
            if (launch_stream_ref == dependency_stream) {
                continue;
            }
            if (!completion_events[dep_stage_idx].has_value()) {
                throw std::runtime_error("StampedExecutionPlan::runOn missing completion event for cross-stream dependency stage.");
            }
            launch_stream_ref.waitEvent(completion_events[dep_stage_idx].value());
        }

        std::unordered_map<std::string, float> stage_runtime_scalars;
        if (!runtime_scalars.empty()) {
            std::unordered_set<std::string> needed_names = stage.runtimeScalarNames();
            if (!needed_names.empty()) {
                stage_runtime_scalars.reserve(needed_names.size());
                for (const std::string& name : needed_names) {
                    auto it = runtime_scalars.find(name);
                    if (it == runtime_scalars.end()) {
                        throw std::runtime_error("Missing value for runtime scalar: " + name +
                                                 "  - if it was meant to be constant, use a constant scalar instead.");
                    }
                    stage_runtime_scalars.emplace(name, it->second);
                    consumed_runtime_scalar_names.insert(name);
                }
            }
        }

        if (stage_runtime_scalars.empty())
            stage.runOn(launch_stream_ref);
        else
            stage.runOn(launch_stream_ref, stage_runtime_scalars);

        if (schedule.stage_needs_completion_event[stage_idx]) {
            completion_events[stage_idx] = event_leases.acquire(stage.gpu_num);
            launch_stream_ref.putEvent(completion_events[stage_idx].value());
        }
    }

    for (const auto& [name, _] : runtime_scalars) {
        if (!consumed_runtime_scalar_names.contains(name)) {
            throw std::runtime_error("Unexpected runtime scalar override for stamped execution plan: " + name);
        }
    }

    // Only terminal helper work needs an explicit final join. Helper branches that rejoin a caller-stream stage have
    // already been transitively joined by that stage's cross-stream dependency wait.
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        Stream& launch_stream_ref = lane_streams[schedule.stage_lane_indices[stage_idx]];
        if (schedule.stage_has_downstream_dependency[stage_idx] || launch_stream_ref == run_stream) {
            continue;
        }
        THOR_THROW_IF_FALSE(completion_events[stage_idx].has_value());
        run_stream.waitEvent(completion_events[stage_idx].value());
    }

    materializeOutputsOn(run_stream);
}

bool StampedEquation::requiresRuntimeScalars() const {
    if (!compiledEquation) {
        return false;
    }

    for (size_t i = 0; i < compiledEquation->input_kinds.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            return true;
        }
    }
    return false;
}

std::unordered_set<std::string> StampedEquation::runtimeScalarNames() const {
    std::unordered_set<std::string> names;
    if (!compiledEquation) {
        return names;
    }

    for (size_t i = 0; i < inputNames.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            names.insert(inputNames[i]);
        }
    }
    return names;
}

}  // namespace ThorImplementation
