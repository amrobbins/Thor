#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "Utilities/Expression/Expression.h"
#include "Utilities/TensorOperations/Reduction/Layout/ReductionGeometry.h"

namespace ThorImplementation {

namespace detail {
// The debug build's execution counters, by kind of physical work (StampedStage::testExecutionCounterKind).
enum class ExpressionPhysicalExecutionKind : uint8_t {
    FusedKernel = 0,
    Reduction = 1,
    Matmul = 2,
    Convolution = 3,
    RmsNorm = 4,
    Softmax = 5,
};
}  // namespace detail

#ifdef THOR_DEBUG
// Physical execution instrumentation. These counters are incremented at
// stamped-stage submission time, immediately before the backend operation is
// launched, and distinguish real forward work from derivative work.
struct ExpressionPhysicalExecutionProvenanceCounters {
    uint64_t forward = 0;
    uint64_t backward_gradient = 0;

    [[nodiscard]] uint64_t total() const noexcept { return forward + backward_gradient; }
};

struct ExpressionTestExecutionCounters {
    ExpressionPhysicalExecutionProvenanceCounters fused_kernel;
    ExpressionPhysicalExecutionProvenanceCounters reduction;
    ExpressionPhysicalExecutionProvenanceCounters matmul;
    ExpressionPhysicalExecutionProvenanceCounters convolution;
    ExpressionPhysicalExecutionProvenanceCounters rms_norm;
    ExpressionPhysicalExecutionProvenanceCounters softmax;

};

void resetExpressionTestExecutionCounters();
[[nodiscard]] ExpressionTestExecutionCounters expressionTestExecutionCounters();

namespace detail {
void recordExpressionPhysicalExecutionForTests(ExpressionPhysicalExecutionKind kind,
                                               ExpressionExecutionProvenance provenance);
}  // namespace detail
#endif

// Read-only stamp-time diagnostics for a cuBLASLt-backed Expression Matmul stage.
// These values describe the selected kernel artifact; collecting them does not
// benchmark or synchronize the runtime execution path.
struct StampedMatmulKernelDiagnostic {
    int32_t m = 0;
    int32_t n = 0;
    int32_t k = 0;
    int32_t batch_count = 1;
    uint64_t flop_count = 0;
    bool has_measured_kernel = false;
    float waves_count = 0.0f;
    double picker_runtime_ms = 0.0;
    uint64_t workspace_bytes = 0;
    int algorithm_id = -1;
    uintptr_t execution_state_id = 0;
    uintptr_t workspace_state_id = 0;
};

struct StampedMatmulStageDiagnostic {
    uint32_t stage_index = 0;
    uint32_t lane_index = 0;
    uint32_t dependency_count = 0;
    StampedMatmulKernelDiagnostic kernel;
};

// Diagnostics (benchmarks): one tensor a stamped stage reads or writes. The address is its first element, so a plan's
// data flow can be traced from stage to stage: which buffer each stage writes and which later stage reads it.
struct StageTensorDiagnostic {
    std::string role;  // the operand: a fused kernel's input name, "lhs", "rhs", "c", "output", "source", ...
    std::vector<uint64_t> dims;
    std::vector<uint64_t> strides_elements;  // empty when dense
    DataType dtype = DataType::FP32;
    uintptr_t address = 0;
    uint64_t bytes = 0;  // the logical elements' bytes
};

// Diagnostics (benchmarks): what one stamped stage runs and the tensors it reads and writes (StampedStage::ioDiagnostic).
struct StageIoDiagnostic {
    std::string detail;
    // What runs, where the detail does not say it all: a fused kernel's compiled function, and that of a mixing
    // convolution's forward on the N-d ragged kernels, which is 0 until its kernel is compiled (0 for other kinds).
    uintptr_t executable = 0;
    std::vector<StageTensorDiagnostic> reads;
    std::vector<StageTensorDiagnostic> writes;
};

// Read-only stamp-time diagnostics for an Expression reduction stage.  The
// input geometry is copied from the immutable reduction cache key, so callers
// can identify exactly which logical view selected a backend path without
// exposing or mutating the stamped CUB operation itself.
struct StampedReductionStageDiagnostic {
    uint32_t stage_index = 0;
    ReductionLayout path = ReductionLayout::SingleOutput;
    std::vector<uint64_t> input_dimensions;
    std::vector<uint64_t> input_strides_elements;
    std::vector<uint64_t> reduction_axes;
};

// Read-only runtime-extent diagnostics for physical consumers that deliberately
// execute beyond a ragged tensor's logical active prefix. These diagnostics do
// not synchronize or launch work; they describe the tail-preparation requirement
// implied by the current host-published row-partition extent and stamped bucket
// policy. Multiple consumers may share one explicit SANITIZE_PACKED_TAIL stage.
// The norms read their active rows only and need no prepared tail, so a matmul is the one consumer.
enum class PackedRowConsumerKind : uint8_t {
    Matmul = 0,
};

struct PackedRowConsumerDiagnostic {
    uint32_t stage_index = 0;
    PackedRowConsumerKind kind = PackedRowConsumerKind::Matmul;
    uint64_t active_rows = 0;
    uint64_t selected_rows = 0;
    uint64_t full_capacity_rows = 0;
    uint64_t sanitized_rows = 0;
    uint32_t sanitized_operand_count = 0;
    // Bytes of tail preparation this consumer requires before its next read.
    // Expression may satisfy identical requirements for multiple consumers with
    // one shared SANITIZE_PACKED_TAIL stage, so summing this field across consumers
    // is not a measurement of bytes actually written by the execution plan.
    uint64_t sanitized_bytes = 0;
    // Comparison baseline: bytes that would be written if the same row-bound
    // operands were canonicalized through full packed capacity instead.
    uint64_t full_tail_bytes = 0;
};

}  // namespace ThorImplementation
