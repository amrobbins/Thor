#include "Utilities/Expression/MatmulStage.h"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/DiagnosticsLevel.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/MatmulScalarKernel.h"
#include "Utilities/Expression/StampedEquationInternal.h"

// The compile functions came from EquationCompiler.cpp, which uses namespace std.
using namespace std;

namespace ThorImplementation {

namespace {

// THOR_MATMUL_DIAGNOSTICS: 1 prints each distinct matmul build once; 2 / verbose / full adds the kernel choice's detail.
// Read once.
static DiagnosticsLevel thorMatmulDiagnosticsLevel() {
    static const DiagnosticsLevel level = diagnosticsLevelFromEnvironment("THOR_MATMUL_DIAGNOSTICS");
    return level;
}

static bool thorMatmulDiagnosticsEnabled() { return thorMatmulDiagnosticsLevel() >= DiagnosticsLevel::ON; }

static bool thorMatmulDiagnosticsVerbose() { return thorMatmulDiagnosticsLevel() >= DiagnosticsLevel::VERBOSE; }

static const char* matmulExprOpName(ExprOp op) {
    switch (op) {
        case ExprOp::MATMUL:
            return "MATMUL";
        case ExprOp::GEMM:
            return "GEMM";
        default:
            return "OTHER";
    }
}

static const char* matmulEpilogueName(MatmulEpilogue epilogue) {
    switch (epilogue) {
        case MatmulEpilogue::Default:
            return "Default";
        case MatmulEpilogue::Relu:
            return "Relu";
        case MatmulEpilogue::Gelu:
            return "Gelu";
    }
    return "Unknown";
}

static const char* matmulBackwardEpilogueName(MatmulBackwardEpilogue epilogue) {
    switch (epilogue) {
        case MatmulBackwardEpilogue::Default:
            return "Default";
        case MatmulBackwardEpilogue::DRelu:
            return "DRelu";
        case MatmulBackwardEpilogue::DGelu:
            return "DGelu";
    }
    return "Unknown";
}

static bool shouldPrintStampedMatmulDiagnosticOnce(const std::string& key) {
    static std::mutex mutex;
    static std::unordered_set<std::string> printed;
    std::lock_guard<std::mutex> lock(mutex);
    return printed.insert(key).second;
}

}  // namespace

StampedMatmul::StampedMatmul(std::shared_ptr<CompiledMatmul> compiled,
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
                             std::optional<Tensor> epilogue_aux,
                             std::optional<Tensor> bgrad_output,
                             std::optional<Tensor> row_partition_offsets,
                             bool packed_tails_prepared_externally,
                             const std::optional<MatmulOperands>& group)
    : compiled_matmul(std::move(compiled)),
      built_matmul(std::move(built)),
      lhs(lhs.getSourceTensor()),
      rhs(rhs.getSourceTensor()),
      addend(addend),
      output(output),
      lhs_operand(group.has_value() ? group->lhs.getStorage() : lhs.getStorage()),
      rhs_operand(group.has_value() ? group->rhs.getStorage() : rhs.getStorage()),
      output_operand(group.has_value() ? group->output.getStorage() : TensorSpan(output)),
      c_operand(addend.has_value() && addend.value().getDimensions().size() != 1 ? TensorSpan(addend.value()) : output_operand),
      epilogue_aux(epilogue_aux),
      bgrad_output(bgrad_output),
      row_partition_offsets(std::move(row_partition_offsets)),
      packed_tails_prepared_externally(packed_tails_prepared_externally),
      stream(stream),
      workspace(std::move(workspace)),
      alpha_input(alpha_input),
      beta_input(beta_input),
      alpha_runtime_name(std::move(alpha_runtime_name)),
      beta_runtime_name(std::move(beta_runtime_name)),
      alpha_device_scratch(alpha_device_scratch),
      beta_device_scratch(beta_device_scratch),
      alpha_host_scratch(alpha_host_scratch),
      beta_host_scratch(beta_host_scratch) {
    if (!compiled_matmul) {
        throw std::runtime_error("StampedMatmul requires non-null compiled payload.");
    }
    if (!built_matmul) {
        throw std::runtime_error("StampedMatmul requires non-null built matmul payload.");
    }
    if (compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default && !epilogue_aux.has_value()) {
        throw std::runtime_error("StampedMatmul backward cuBLASLt epilogue requires epilogue_aux.");
    }
    if (compiled_matmul->forward_epilogue_aux && !epilogue_aux.has_value()) {
        throw std::runtime_error("StampedMatmul forward cuBLASLt GELU epilogue requires an auxiliary output tensor.");
    }
    if (compiled_matmul->forward_epilogue_aux && compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default) {
        throw std::runtime_error("StampedMatmul cannot use forward and backward epilogue auxiliary contracts in one stage.");
    }
    if (compiled_matmul->bgrad_output_dtype.has_value() && !bgrad_output.has_value()) {
        throw std::runtime_error("StampedMatmul backward cuBLASLt bgrad epilogue requires bgrad_output.");
    }
    if (bgrad_output.has_value() && !compiled_matmul->bgrad_output_dtype.has_value()) {
        throw std::runtime_error("StampedMatmul received bgrad_output but the compiled matmul does not declare a bgrad output.");
    }
    if (compiled_matmul->packed_row_binding != MatmulPackedRowBinding::None) {
        if (!this->row_partition_offsets.has_value() || compiled_matmul->ragged_batch_size == 0) {
            throw std::runtime_error("Packed-row MATMUL requires an explicit row-partition runtime binding.");
        }
    } else if (this->row_partition_offsets.has_value()) {
        throw std::runtime_error("Dense MATMUL unexpectedly received a row-partition runtime binding.");
    }
    if (built_matmul->workspace_bytes != 0) {
        if (this->workspace.empty()) {
            throw std::runtime_error("StampedMatmul requires workspace for the chosen optimal kernel.");
        }
        THOR_THROW_IF_FALSE(this->workspace.bytes() >= built_matmul->workspace_bytes);
    }

    // The operands' own rank, not their source tensors': a strided operand may view a source of any rank (a [3]
    // vector read as a [1, 3] matrix).
    if (compiled_matmul->op == ExprOp::MATMUL &&
        (lhs.getDimensions().size() < 2 || rhs.getDimensions().size() < 2 || output.getDimensions().size() < 2)) {
        throw std::runtime_error("Stamped MATMUL requires rank >= 2 tensors.");
    }

    // A strided operand (or a group) is addressed only through lhs_operand / rhs_operand, which only the plain
    // cuBLASLt launch uses; this->lhs / this->rhs are then its source tensors.
    auto isWholeTensor = [](const StridedSpan& operand) {
        return operand.isWholeTensor();
    };
    if ((group.has_value() || !isWholeTensor(lhs) || !isWholeTensor(rhs)) &&
        (!built_matmul->cublas_kernel.has_value() || built_matmul->bucketed_cublas_gemm.has_value() ||
         built_matmul->epilogue_plan || addend.has_value())) {
        throw std::runtime_error(
            "A grouped MATMUL group or a strided matmul operand needs a plain cuBLASLt MATMUL (no addend, epilogue or "
            "packed rows).");
    }

    // Launches skip every check, so verify once here that the operands are as aligned as the chosen
    // algorithm needs. C is the matrix addend, or the output when there is none (or it is a bias).
    if (built_matmul->cublas_kernel.has_value()) {
        built_matmul->cublas_kernel->requireOperandAlignment(lhs_operand, rhs_operand, c_operand, output_operand);
    }
    if (built_matmul->bucketed_cublas_gemm.has_value()) {
        built_matmul->bucketed_cublas_gemm->requireOperandAlignment(this->lhs, this->rhs, output, output);
    }
    if (built_matmul->epilogue_plan) {
        built_matmul->epilogue_plan->requireOperandAlignment(this->lhs, this->rhs, c_operand.tensor, output);
    }
}

namespace {

struct RuntimeLogicalMatmulGeometry {
    uint64_t m = 0;
    uint64_t k = 0;
    uint64_t n = 0;
};

std::optional<RuntimeLogicalMatmulGeometry> runtimeLogicalMatmulGeometry(
    const CompiledMatmul& compiled_matmul,
    const Tensor& lhs,
    const Tensor& rhs,
    const Tensor& row_partition_offsets,
    uint64_t valid_example_count) noexcept {
    try {
        if (compiled_matmul.packed_row_binding == MatmulPackedRowBinding::None ||
            compiled_matmul.packed_row_capacity == 0 || compiled_matmul.ragged_batch_size == 0) {
            return std::nullopt;
        }

        const std::optional<uint64_t> active_rows = runtimeRaggedActiveValueCount(
            row_partition_offsets,
            compiled_matmul.ragged_batch_size,
            compiled_matmul.packed_row_capacity,
            valid_example_count);
        if (!active_rows.has_value()) {
            return std::nullopt;
        }

        const std::vector<uint64_t> lhs_dims = lhs.getDimensions();
        const std::vector<uint64_t> rhs_dims = rhs.getDimensions();
        if (lhs_dims.size() != 2 || rhs_dims.size() != 2) {
            return std::nullopt;
        }

        uint64_t lhs_rows = lhs_dims[0];
        const uint64_t lhs_cols = lhs_dims[1];
        uint64_t rhs_rows = rhs_dims[0];
        const uint64_t rhs_cols = rhs_dims[1];

        const bool binds_lhs = compiled_matmul.packed_row_binding == MatmulPackedRowBinding::RowsA ||
                               compiled_matmul.packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB;
        const bool binds_rhs = compiled_matmul.packed_row_binding == MatmulPackedRowBinding::RowsB ||
                               compiled_matmul.packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB;
        if (binds_lhs) {
            if (lhs_rows != compiled_matmul.packed_row_capacity) {
                return std::nullopt;
            }
            lhs_rows = active_rows.value();
        }
        if (binds_rhs) {
            if (rhs_rows != compiled_matmul.packed_row_capacity) {
                return std::nullopt;
            }
            rhs_rows = active_rows.value();
        }

        RuntimeLogicalMatmulGeometry geometry;
        geometry.m = compiled_matmul.transpose_lhs ? lhs_cols : lhs_rows;
        const uint64_t lhs_k = compiled_matmul.transpose_lhs ? lhs_rows : lhs_cols;
        const uint64_t rhs_k = compiled_matmul.transpose_rhs ? rhs_cols : rhs_rows;
        geometry.n = compiled_matmul.transpose_rhs ? rhs_rows : rhs_cols;
        if (lhs_k != rhs_k) {
            return std::nullopt;
        }
        geometry.k = lhs_k;
        return geometry;
    } catch (...) {
        // Logical-work accounting is best-effort telemetry. Geometry failure
        // must never turn an already-submitted batch into a training failure.
        return std::nullopt;
    }
}

}  // namespace

std::optional<uint64_t> StampedMatmul::runtimeLogicalFlopCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_matmul || compiled_matmul->packed_row_binding == MatmulPackedRowBinding::None ||
            !row_partition_offsets.has_value()) {
            return std::nullopt;
        }
        const std::optional<RuntimeLogicalMatmulGeometry> geometry = runtimeLogicalMatmulGeometry(
            *compiled_matmul, lhs, rhs, row_partition_offsets.value(), valid_example_count);
        if (!geometry.has_value()) {
            return std::nullopt;
        }

        const uint64_t out_numel = raggedFlopCheckedMul(
            geometry->m, geometry->n, "StampedMatmul::runtimeLogicalFlopCount output");
        const bool alpha_dynamic = compiled_matmul->alpha_input_slot != UINT32_MAX;
        const bool beta_dynamic = compiled_matmul->beta_input_slot != UINT32_MAX;
        const bool has_matmul_term = alpha_dynamic || compiled_matmul->alpha != 0.0;
        const bool has_beta_term =
            compiled_matmul->op == ExprOp::GEMM && (beta_dynamic || compiled_matmul->beta != 0.0);

        uint64_t total = 0;
        if (has_matmul_term) {
            const uint64_t mac_flops = raggedFlopCheckedMul(
                raggedFlopCheckedMul(
                    out_numel, geometry->k, "StampedMatmul::runtimeLogicalFlopCount matmul"),
                2,
                "StampedMatmul::runtimeLogicalFlopCount matmul");
            total = raggedFlopCheckedAdd(total, mac_flops, "StampedMatmul::runtimeLogicalFlopCount total");
            if (alpha_dynamic || compiled_matmul->alpha != 1.0) {
                total = raggedFlopCheckedAdd(total, out_numel, "StampedMatmul::runtimeLogicalFlopCount alpha");
            }
        }
        if (has_beta_term) {
            if (beta_dynamic || compiled_matmul->beta != 1.0) {
                total = raggedFlopCheckedAdd(total, out_numel, "StampedMatmul::runtimeLogicalFlopCount beta");
            }
            if (has_matmul_term) {
                total = raggedFlopCheckedAdd(total, out_numel, "StampedMatmul::runtimeLogicalFlopCount accumulation");
            }
        }
        return total;
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> StampedMatmul::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_matmul || compiled_matmul->packed_row_binding == MatmulPackedRowBinding::None ||
            !row_partition_offsets.has_value()) {
            return std::nullopt;
        }
        const std::optional<RuntimeLogicalMatmulGeometry> geometry = runtimeLogicalMatmulGeometry(
            *compiled_matmul, lhs, rhs, row_partition_offsets.value(), valid_example_count);
        if (!geometry.has_value()) {
            return std::nullopt;
        }

        // A zero-sized output consumes no matrix operands.  This mirrors the
        // active-prefix convention used by the other ragged operators: fixed
        // parameters are not charged when there is no logical operation.
        if (geometry->m == 0 || geometry->n == 0) {
            return 0;
        }

        // Derive every byte term from the exact same logical M/K/N geometry as
        // FLOPs.  Transposition changes which stored axis carries the ragged
        // extent, but not the number of logical elements in A, B, or D.
        const uint64_t lhs_elements = raggedFlopCheckedMul(
            geometry->m, geometry->k, "StampedMatmul::runtimeLogicalByteCount lhs elements");
        const uint64_t rhs_elements = raggedFlopCheckedMul(
            geometry->k, geometry->n, "StampedMatmul::runtimeLogicalByteCount rhs elements");
        const uint64_t output_elements = raggedFlopCheckedMul(
            geometry->m, geometry->n, "StampedMatmul::runtimeLogicalByteCount output elements");

        uint64_t bytes = logicalTensorBytesForActiveElements(
            lhs_elements, lhs, "StampedMatmul::runtimeLogicalByteCount lhs");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                rhs_elements, rhs, "StampedMatmul::runtimeLogicalByteCount rhs"),
            "StampedMatmul::runtimeLogicalByteCount rhs");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                output_elements, output, "StampedMatmul::runtimeLogicalByteCount output"),
            "StampedMatmul::runtimeLogicalByteCount output");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

StampedMatmulKernelDiagnostic StampedMatmul::kernelDiagnostic() const {
    const MatmulCacheKey& key = built_matmul->key;
    StampedMatmulKernelDiagnostic diagnostic;
    diagnostic.m = key.transpose_a ? key.a_cols : key.a_rows;
    diagnostic.k = key.transpose_a ? key.a_rows : key.a_cols;
    const int32_t rhs_k = key.transpose_b ? key.b_cols : key.b_rows;
    diagnostic.n = key.transpose_b ? key.b_rows : key.b_cols;
    if (diagnostic.k != rhs_k) {
        throw std::runtime_error("StampedMatmul kernel diagnostic found incompatible effective GEMM dimensions.");
    }
    diagnostic.batch_count = key.batch_config.batchCount;
    const uint64_t m = static_cast<uint64_t>(diagnostic.m);
    const uint64_t n = static_cast<uint64_t>(diagnostic.n);
    const uint64_t k = static_cast<uint64_t>(diagnostic.k);
    const uint64_t batch = static_cast<uint64_t>(diagnostic.batch_count);
    if (m != 0 && n > std::numeric_limits<uint64_t>::max() / m) {
        throw std::runtime_error("StampedMatmul kernel diagnostic FLOP count overflow.");
    }
    const uint64_t mn = m * n;
    if (mn != 0 && k > std::numeric_limits<uint64_t>::max() / mn) {
        throw std::runtime_error("StampedMatmul kernel diagnostic FLOP count overflow.");
    }
    const uint64_t mnk = mn * k;
    if (mnk != 0 && batch > std::numeric_limits<uint64_t>::max() / mnk) {
        throw std::runtime_error("StampedMatmul kernel diagnostic FLOP count overflow.");
    }
    const uint64_t fma_count = mnk * batch;
    if (fma_count > std::numeric_limits<uint64_t>::max() / 2) {
        throw std::runtime_error("StampedMatmul kernel diagnostic FLOP count overflow.");
    }
    diagnostic.flop_count = fma_count * 2;
    diagnostic.workspace_bytes = built_matmul->workspace_bytes;
    diagnostic.workspace_state_id = workspace.identity();

    if (built_matmul->cublas_kernel.has_value()) {
        const CublasKernel& kernel = built_matmul->cublas_kernel.value();
        diagnostic.has_measured_kernel = kernel.getMeasuredRunCount() > 0;
        diagnostic.waves_count = kernel.getWavesCount(static_cast<int>(gpuNum()));
        if (diagnostic.has_measured_kernel) {
            diagnostic.picker_runtime_ms = kernel.getAverageRunTimeMilliseconds();
        }
        diagnostic.algorithm_id = kernel.getAlgorithmId();
        diagnostic.execution_state_id = kernel.executionStateId();
    } else if (built_matmul->epilogue_plan) {
        diagnostic.execution_state_id = built_matmul->epilogue_plan->executionStateId();
    }
    return diagnostic;
}

std::optional<PackedRowConsumerDiagnostic> StampedMatmul::packedRowConsumerDiagnostic() const {
    if (!built_matmul->bucketed_cublas_gemm.has_value()) {
        return std::nullopt;
    }
    if (!row_partition_offsets.has_value()) {
        throw std::runtime_error("Packed-row MATMUL diagnostic is missing its row-partition runtime binding.");
    }
    RowPartitionRuntime row_partition = RowPartitionRuntime::fromHostStateCarrier(
        row_partition_offsets.value(), compiled_matmul->ragged_batch_size, compiled_matmul->packed_row_capacity);
    const uint64_t active_rows = row_partition.requireHostActiveValueCount();
    const uint64_t selected_rows = built_matmul->bucketed_cublas_gemm->getSelectedCapacityRows(active_rows);
    if (selected_rows < active_rows || selected_rows > compiled_matmul->packed_row_capacity) {
        throw std::runtime_error("Packed-row MATMUL diagnostic selected an invalid physical row extent.");
    }

    PackedRowConsumerDiagnostic diagnostic;
    diagnostic.kind = PackedRowConsumerKind::Matmul;
    diagnostic.active_rows = active_rows;
    diagnostic.selected_rows = selected_rows;
    diagnostic.full_capacity_rows = compiled_matmul->packed_row_capacity;
    diagnostic.sanitized_rows = selected_rows - active_rows;

    auto account_row_bound_operand = [&](const Tensor& tensor) {
        const std::vector<uint64_t> dims = tensor.getDimensions();
        if (dims.size() != 2 || dims[0] != compiled_matmul->packed_row_capacity || dims[1] == 0) {
            throw std::runtime_error("Packed-row MATMUL diagnostic requires contiguous rank-2 row-bound operands.");
        }
        const uint64_t bytes_per_row = tensor.getDescriptor().getArraySizeInBytes(dims[1]);
        diagnostic.full_tail_bytes += (compiled_matmul->packed_row_capacity - active_rows) * bytes_per_row;
        if (diagnostic.sanitized_rows != 0) {
            ++diagnostic.sanitized_operand_count;
            diagnostic.sanitized_bytes += diagnostic.sanitized_rows * bytes_per_row;
        }
    };

    const bool binds_lhs = compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsA ||
                           compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB;
    const bool binds_rhs = compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsB ||
                           compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB;
    if (binds_lhs) {
        account_row_bound_operand(lhs);
    }
    if (binds_rhs) {
        account_row_bound_operand(rhs);
    }
    return diagnostic;
}

struct ResolvedMatmulScale {
    float host_value = 1.0f;
    const float* ptr = nullptr;
    bool is_device_pointer = false;
    std::optional<Tensor> device_scratch = std::nullopt;
    std::optional<Tensor> host_scratch = std::nullopt;

    explicit ResolvedMatmulScale(std::optional<Tensor> device_scratch = std::nullopt, std::optional<Tensor> host_scratch = std::nullopt)
        : ptr(&host_value), device_scratch(device_scratch), host_scratch(host_scratch) {}

    void refreshHostPointer() {
        if (!is_device_pointer) {
            ptr = &host_value;
        }
    }

    void setDevicePointer(const float* device_ptr) {
        ptr = device_ptr;
        is_device_pointer = true;
    }

    void copyHostValueToDevice(Stream& run_stream) {
        if (!device_scratch.has_value()) {
            throw std::runtime_error("Missing preallocated GEMM device scalar scratch tensor.");
        }
        if (host_scratch.has_value()) {
            std::memcpy(host_scratch.value().getMemPtr(), &host_value, sizeof(float));
            device_scratch.value().copyFromAsync(host_scratch.value(), run_stream);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(device_scratch.value().getMemPtr(), &host_value, sizeof(float), cudaMemcpyHostToDevice, run_stream));
        }
        ptr = reinterpret_cast<const float*>(device_scratch.value().getMemPtr());
        is_device_pointer = true;
    }

    void scaleTensorDeviceValueIntoScratch(const TensorScalarBinding& binding, Stream& run_stream) {
        if (!device_scratch.has_value()) {
            throw std::runtime_error("Missing preallocated GEMM device scalar scratch tensor.");
        }
        if (binding.sourceDType != DataType::FP32) {
            throw std::runtime_error("Dynamic GEMM tensor-backed alpha/beta currently require FP32 source dtype.");
        }
        const char* device_ptr = static_cast<const char*>(binding.buffer.getMemPtr());
        const float* source_ptr = reinterpret_cast<const float*>(device_ptr + binding.byteOffset);
        launchScaleFp32DeviceScalar(source_ptr, static_cast<float*>(device_scratch.value().getMemPtr()), host_value, run_stream);
        ptr = reinterpret_cast<const float*>(device_scratch.value().getMemPtr());
        is_device_pointer = true;
    }

    void copyTensorValueToScratch(const Tensor& tensor, Stream& run_stream) {
        if (!device_scratch.has_value()) {
            throw std::runtime_error("Missing preallocated GEMM device scalar scratch tensor.");
        }
        device_scratch.value().copyFromAsync(tensor, run_stream);
        ptr = reinterpret_cast<const float*>(device_scratch.value().getMemPtr());
        is_device_pointer = true;
    }

    void scaleTensorValueIntoScratch(const Tensor& tensor, Stream& run_stream) {
        if (!device_scratch.has_value()) {
            throw std::runtime_error("Missing preallocated GEMM device scalar scratch tensor.");
        }
        if (tensor.getDataType() == DataType::FP32) {
            launchScaleFp32DeviceScalar(static_cast<const float*>(tensor.getMemPtr()),
                                        static_cast<float*>(device_scratch.value().getMemPtr()),
                                        host_value,
                                        run_stream);
        } else {
            device_scratch.value().copyFromAsync(tensor, run_stream);
            launchScaleFp32DeviceScalar(static_cast<const float*>(device_scratch.value().getMemPtr()),
                                        static_cast<float*>(device_scratch.value().getMemPtr()),
                                        host_value,
                                        run_stream);
        }
        ptr = reinterpret_cast<const float*>(device_scratch.value().getMemPtr());
        is_device_pointer = true;
    }
};

struct ResolvedMatmulScales {
    ResolvedMatmulScale alpha;
    ResolvedMatmulScale beta;
    CublasScalarPointerMode pointer_mode = CublasScalarPointerMode::Host;
};

static const float* getTensorRuntimeScalarDevicePtr(const TensorScalarBinding& binding) {
    if (binding.sourceDType != DataType::FP32) {
        throw std::runtime_error("Dynamic GEMM tensor-backed alpha/beta currently require FP32 source dtype.");
    }
    const char* device_ptr = static_cast<const char*>(binding.buffer.getMemPtr());
    return reinterpret_cast<const float*>(device_ptr + binding.byteOffset);
}

static bool tensorResolvesToSingleElement(const Tensor& tensor) {
    uint64_t numel = 1;
    for (uint64_t d : tensor.getDimensions()) {
        numel *= d;
    }
    return numel == 1;
}

static ResolvedMatmulScale resolveMatmulRuntimeScale(const std::optional<RuntimeInputValue>& bound_input,
                                                     const std::optional<std::string>& runtime_name,
                                                     double base_scale,
                                                     const std::unordered_map<std::string, float>& runtime_scalars,
                                                     const std::optional<Tensor>& device_scratch,
                                                     const std::optional<Tensor>& host_scratch,
                                                     Stream& run_stream) {
    ResolvedMatmulScale resolved(device_scratch, host_scratch);
    resolved.host_value = static_cast<float>(base_scale);
    resolved.ptr = &resolved.host_value;

    bool used_runtime_override = false;
    if (runtime_name.has_value()) {
        auto it = runtime_scalars.find(*runtime_name);
        if (it != runtime_scalars.end()) {
            resolved.host_value *= it->second;
            used_runtime_override = true;
        }
    }
    if (!bound_input.has_value()) {
        return resolved;
    }

    const RuntimeInputValue& value = bound_input.value();
    if (std::holds_alternative<float>(value)) {
        if (!used_runtime_override) {
            resolved.host_value *= std::get<float>(value);
        }
        return resolved;
    }
    if (std::holds_alternative<Tensor>(value)) {
        const Tensor& tensor = std::get<Tensor>(value);
        if (!tensorResolvesToSingleElement(tensor)) {
            throw std::runtime_error("Dynamic GEMM alpha/beta expression must resolve to a single element.");
        }
        if (tensor.getDataType() == DataType::FP32 && resolved.host_value == 1.0f) {
            resolved.setDevicePointer(static_cast<const float*>(tensor.getMemPtr()));
            return resolved;
        }
        if (resolved.host_value == 1.0f) {
            resolved.copyTensorValueToScratch(tensor, run_stream);
            return resolved;
        }
        resolved.scaleTensorValueIntoScratch(tensor, run_stream);
        return resolved;
    }
    if (std::holds_alternative<TensorScalarBinding>(value)) {
        const TensorScalarBinding& binding = std::get<TensorScalarBinding>(value);
        if (resolved.host_value == 1.0f) {
            resolved.setDevicePointer(getTensorRuntimeScalarDevicePtr(binding));
            return resolved;
        }
        resolved.scaleTensorDeviceValueIntoScratch(binding, run_stream);
        return resolved;
    }
    throw std::runtime_error(
        "Dynamic GEMM scale currently requires fp32 runtime scalar, tensor-backed runtime scalar, or single-element tensor bindings.");
}

static ResolvedMatmulScales resolveMatmulRuntimeScales(const std::optional<RuntimeInputValue>& alpha_input,
                                                       const std::optional<RuntimeInputValue>& beta_input,
                                                       const std::optional<std::string>& alpha_runtime_name,
                                                       const std::optional<std::string>& beta_runtime_name,
                                                       double alpha_base_scale,
                                                       double beta_base_scale,
                                                       const std::unordered_map<std::string, float>& runtime_scalars,
                                                       const std::optional<Tensor>& alpha_device_scratch,
                                                       const std::optional<Tensor>& beta_device_scratch,
                                                       const std::optional<Tensor>& alpha_host_scratch,
                                                       const std::optional<Tensor>& beta_host_scratch,
                                                       Stream& run_stream) {
    ResolvedMatmulScales resolved;
    resolved.alpha = resolveMatmulRuntimeScale(
        alpha_input, alpha_runtime_name, alpha_base_scale, runtime_scalars, alpha_device_scratch, alpha_host_scratch, run_stream);
    resolved.beta = resolveMatmulRuntimeScale(
        beta_input, beta_runtime_name, beta_base_scale, runtime_scalars, beta_device_scratch, beta_host_scratch, run_stream);
    resolved.alpha.refreshHostPointer();
    resolved.beta.refreshHostPointer();

    if (resolved.alpha.is_device_pointer || resolved.beta.is_device_pointer) {
        resolved.pointer_mode = CublasScalarPointerMode::Device;
        if (!resolved.alpha.is_device_pointer) {
            resolved.alpha.copyHostValueToDevice(run_stream);
        }
        if (!resolved.beta.is_device_pointer) {
            resolved.beta.copyHostValueToDevice(run_stream);
        }
    }

    return resolved;
}

static CublasMatrixMultiply::EpilogueFusion toCublasEpilogueFusion(MatmulEpilogue epilogue);

static CublasMatrixMultiply::BackwardEpilogueFusion toCublasBackwardEpilogueFusion(MatmulBackwardEpilogue epilogue);

static bool packedMatmulBindsRowsLhs(MatmulPackedRowBinding binding) {
    return binding == MatmulPackedRowBinding::RowsA || binding == MatmulPackedRowBinding::RowsAAndRowsB;
}

static bool packedMatmulBindsRowsRhs(MatmulPackedRowBinding binding) {
    return binding == MatmulPackedRowBinding::RowsB || binding == MatmulPackedRowBinding::RowsAAndRowsB;
}

// Standalone stamped-operation fallback sanitation for bucketed cuBLASLt MATMUL.
// Expression execution inserts explicit StampedSanitizePackedTail dependencies;
// direct StampedMatmul users retain this local path for API compatibility.
static void sanitizePackedMatmulOverreadRows(Tensor tensor,
                                             uint64_t active_rows,
                                             uint64_t selected_rows,
                                             uint64_t full_capacity_rows,
                                             Stream& stream) {
    if (selected_rows > full_capacity_rows || active_rows > selected_rows) {
        throw std::runtime_error("Packed-row MATMUL selected extent is incompatible with its logical active extent.");
    }
    if (active_rows == selected_rows) {
        return;
    }

    const std::vector<uint64_t> dims = tensor.getDimensions();
    if (dims.size() != 2 || dims[0] != full_capacity_rows || dims[1] == 0) {
        throw std::runtime_error("Packed-row MATMUL row-bound operand must be a contiguous rank-2 full-capacity tensor.");
    }

    const uint64_t row_width = dims[1];
    tensor.memsetElementsAsync(stream, 0, active_rows * row_width, (selected_rows - active_rows) * row_width);
}

void StampedMatmul::run() { runOn(stream); }

void StampedMatmul::runOn(Stream& run_stream) const { runOnWithRuntimeScalars(run_stream, {}); }

void StampedMatmul::runOnWithRuntimeScalars(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    // Read at each launch: the stream's shared scratch, or this stage's private buffer on another stream.
    std::optional<Tensor> workspace = this->workspace.tensorFor(run_stream, "MATMUL");
    if (compiled_matmul->op == ExprOp::MATMUL) {
        if (compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default) {
            if (compiled_matmul->epilogue != MatmulEpilogue::Default) {
                throw std::runtime_error("Stamped MATMUL cannot combine forward and backward cuBLASLt epilogues in one stage.");
            }
            if (!epilogue_aux.has_value()) {
                throw std::runtime_error("Stamped MATMUL backward epilogue requires epilogue_aux.");
            }
            if (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs) {
                throw std::runtime_error(
                    "cuBLASLt MATMUL backward epilogue fusion currently supports only non-transposed row-major stages.");
            }
            const float alphaOne = 1.0f;
            const float betaZero = 0.0f;
            if (!built_matmul->epilogue_plan) {
                throw std::runtime_error("Stamped MATMUL backward epilogue runtime missing compile-time cuBLASLt plan.");
            }
            built_matmul->epilogue_plan->runGemmWithBackwardEpilogue(
                lhs, rhs, std::nullopt, output, &alphaOne, &betaZero, run_stream, CublasScalarPointerMode::Host, workspace);
            return;
        }

        if (compiled_matmul->epilogue == MatmulEpilogue::Default) {
            if (built_matmul->bucketed_cublas_gemm.has_value()) {
                if (!row_partition_offsets.has_value()) {
                    throw std::runtime_error("Packed-row expression MATMUL is missing its row-partition runtime binding.");
                }
                RowPartitionRuntime row_partition = RowPartitionRuntime::fromHostStateCarrier(
                    row_partition_offsets.value(),
                    compiled_matmul->ragged_batch_size,
                    compiled_matmul->packed_row_capacity);
                const uint64_t active_rows = row_partition.requireHostActiveValueCount();
                // cuBLASLt executes a pre-tuned row bucket rather than an arbitrary logical
                // row count. Expression plans prepare the bucket slack through an explicit
                // SANITIZE_PACKED_TAIL dependency; direct StampedMatmul users fall back to
                // local sanitation below. An all-empty batch selects the smallest cached
                // bucket rather than full capacity.
                const uint64_t selected_rows = built_matmul->bucketed_cublas_gemm->getSelectedCapacityRows(active_rows);
                if (!packed_tails_prepared_externally) {
                    if (packedMatmulBindsRowsLhs(compiled_matmul->packed_row_binding)) {
                        sanitizePackedMatmulOverreadRows(
                            lhs, active_rows, selected_rows, compiled_matmul->packed_row_capacity, run_stream);
                    }
                    if (packedMatmulBindsRowsRhs(compiled_matmul->packed_row_binding)) {
                        sanitizePackedMatmulOverreadRows(
                            rhs, active_rows, selected_rows, compiled_matmul->packed_row_capacity, run_stream);
                    }
                }
                const float alphaOne = 1.0f;
                const float betaZero = 0.0f;
                CHECK_CUBLAS(built_matmul->bucketed_cublas_gemm->launchUncheckedPrevalidated(active_rows,
                                                                                              lhs,
                                                                                              rhs,
                                                                                              output,
                                                                                              output,
                                                                                              workspace,
                                                                                              &alphaOne,
                                                                                              &betaZero,
                                                                                              run_stream,
                                                                                              CublasScalarPointerMode::Host));
                // The selected bucket's output slack and all rows beyond it are outside
                // the logical ragged tensor. Do not canonicalize either region after the
                // consumer finishes; a later over-reading consumer must depend on tail
                // preparation for its own selected over-read before use.
                return;
            }
            if (!built_matmul->cublas_kernel.has_value()) {
                throw std::runtime_error("Stamped MATMUL runtime missing compile-time cuBLAS kernel artifact.");
            }
            const float alphaOne = 1.0f;
            const float betaZero = 0.0f;
            CHECK_CUBLAS(built_matmul->cublas_kernel->launchUncheckedPrevalidated(lhs_operand,
                                                                        rhs_operand,
                                                                        output_operand,
                                                                        output_operand,
                                                                        workspace,
                                                                        &alphaOne,
                                                                        &betaZero,
                                                                        run_stream,
                                                                        CublasScalarPointerMode::Host));
            return;
        }

        if (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs) {
            throw std::runtime_error("cuBLASLt MATMUL activation epilogue fusion currently supports only non-transposed row-major stages.");
        }
        const float alphaOne = 1.0f;
        const float betaZero = 0.0f;
        if (!built_matmul->epilogue_plan) {
            throw std::runtime_error("Stamped MATMUL epilogue runtime missing compile-time cuBLASLt plan.");
        }
        built_matmul->epilogue_plan->runGemmWithEpilogue(lhs,
                                                         rhs,
                                                         std::nullopt,
                                                         output,
                                                         &alphaOne,
                                                         &betaZero,
                                                         run_stream,
                                                         CublasScalarPointerMode::Host,
                                                         workspace,
                                                         false,
                                                         compiled_matmul->forward_epilogue_aux ? epilogue_aux : std::nullopt);
        return;
    }

    if (lhs.getDimensions().size() != 2 || rhs.getDimensions().size() != 2 || output.getDimensions().size() != 2) {
        throw std::runtime_error("Stamped GEMM currently requires rank-2 matrix tensors.");
    }
    if (!addend.has_value()) {
        throw std::runtime_error("Stamped GEMM requires an addend tensor.");
    }
    const bool use_bias_epilogue = addend.value().getDimensions().size() == 1;
    if (!use_bias_epilogue && addend.value().getDimensions().size() != 2) {
        throw std::runtime_error("Stamped GEMM currently supports rank-2 addend tensors or rank-1 bias epilogue vectors.");
    }

    ResolvedMatmulScales resolved_scales = resolveMatmulRuntimeScales(alpha_input,
                                                                      beta_input,
                                                                      alpha_runtime_name,
                                                                      beta_runtime_name,
                                                                      compiled_matmul->alpha,
                                                                      compiled_matmul->beta,
                                                                      runtime_scalars,
                                                                      alpha_device_scratch,
                                                                      beta_device_scratch,
                                                                      alpha_host_scratch,
                                                                      beta_host_scratch,
                                                                      run_stream);

    const bool use_backward_epilogue = compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default;
    if (use_backward_epilogue) {
        if (compiled_matmul->epilogue != MatmulEpilogue::Default) {
            throw std::runtime_error("Stamped GEMM cannot combine forward and backward cuBLASLt epilogues in one stage.");
        }
        if (use_bias_epilogue) {
            throw std::runtime_error(
                "Stamped GEMM backward epilogue requires a rank-2 addend or no addend; rank-1 bias addends are forward epilogues.");
        }
        if (compiled_matmul->transpose_aux) {
            throw std::runtime_error("GEMM cuBLASLt backward epilogue fusion does not support transpose_aux.");
        }
        if (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs) {
            throw std::runtime_error("GEMM cuBLASLt backward epilogue fusion currently supports only non-transposed row-major stages.");
        }
        if (!built_matmul->epilogue_plan) {
            throw std::runtime_error("Stamped GEMM backward epilogue runtime missing compile-time cuBLASLt plan.");
        }
        built_matmul->epilogue_plan->runGemmWithBackwardEpilogue(lhs,
                                                                 rhs,
                                                                 addend,
                                                                 output,
                                                                 resolved_scales.alpha.ptr,
                                                                 resolved_scales.beta.ptr,
                                                                 run_stream,
                                                                 resolved_scales.pointer_mode,
                                                                 workspace);
        return;
    }

    const bool use_cublaslt_epilogue_wrapper =
        use_bias_epilogue || compiled_matmul->epilogue != MatmulEpilogue::Default || use_backward_epilogue;
    if (use_cublaslt_epilogue_wrapper) {
        if (compiled_matmul->transpose_aux) {
            throw std::runtime_error("GEMM cuBLASLt epilogue fusion does not support transpose_aux.");
        }
        if (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs) {
            throw std::runtime_error("GEMM cuBLASLt epilogue fusion currently supports only non-transposed row-major stages.");
        }
        if (use_bias_epilogue) {
            if (addend.value().getDescriptor().getDataType() != output.getDescriptor().getDataType()) {
                throw std::runtime_error("GEMM bias epilogue requires the bias dtype to match the output dtype.");
            }
            if (resolved_scales.beta.is_device_pointer || resolved_scales.beta.host_value != 1.0f) {
                throw std::runtime_error("GEMM bias epilogue currently requires an unscaled +bias addend.");
            }
        }
        if (!built_matmul->epilogue_plan) {
            throw std::runtime_error("Stamped GEMM epilogue runtime missing compile-time cuBLASLt plan.");
        }
        built_matmul->epilogue_plan->runGemmWithEpilogue(lhs,
                                                         rhs,
                                                         addend.value(),
                                                         output,
                                                         resolved_scales.alpha.ptr,
                                                         resolved_scales.beta.ptr,
                                                         run_stream,
                                                         resolved_scales.pointer_mode,
                                                         workspace,
                                                         use_bias_epilogue,
                                                         compiled_matmul->forward_epilogue_aux ? epilogue_aux : std::nullopt);
        return;
    }

    if (!built_matmul->cublas_kernel.has_value()) {
        throw std::runtime_error("Stamped GEMM runtime missing compile-time cuBLAS kernel artifact.");
    }
    CHECK_CUBLAS(built_matmul->cublas_kernel->launchUncheckedPrevalidated(lhs_operand,
                                                                rhs_operand,
                                                                c_operand,
                                                                output_operand,
                                                                workspace,
                                                                resolved_scales.alpha.ptr,
                                                                resolved_scales.beta.ptr,
                                                                run_stream,
                                                                resolved_scales.pointer_mode));
}

void StampedMatmul::runOnConditionalGraphCapture(Stream& run_stream) const {
    if (!alpha_runtime_name.has_value() && !beta_runtime_name.has_value()) {
        runOn(run_stream);
        return;
    }
    std::optional<Tensor> workspace = this->workspace.tensorFor(run_stream, "MATMUL");
    if (compiled_matmul->op != ExprOp::GEMM) {
        throw std::runtime_error("Conditional graph host runtime scalar capture is only expected for GEMM scale inputs.");
    }
    if (lhs.getDimensions().size() != 2 || rhs.getDimensions().size() != 2 || output.getDimensions().size() != 2) {
        throw std::runtime_error("Stamped GEMM currently requires rank-2 matrix tensors.");
    }
    if (!addend.has_value()) {
        throw std::runtime_error("Stamped GEMM requires an addend tensor.");
    }

    auto resolve_scale = [&](const std::optional<RuntimeInputValue>& bound_input,
                             const std::optional<std::string>& runtime_name,
                             double base_scale,
                             const std::optional<Tensor>& device_scratch,
                             const std::optional<Tensor>& host_scratch) {
        if (runtime_name.has_value()) {
            if (!device_scratch.has_value()) {
                throw std::runtime_error("Conditional graph dynamic GEMM scale is missing device scalar scratch.");
            }
            ResolvedMatmulScale resolved(device_scratch, host_scratch);
            resolved.host_value = static_cast<float>(base_scale);
            resolved.setDevicePointer(static_cast<const float*>(device_scratch->getMemPtr()));
            return resolved;
        }
        return resolveMatmulRuntimeScale(
            bound_input, runtime_name, base_scale, {}, device_scratch, host_scratch, run_stream);
    };

    ResolvedMatmulScales resolved_scales;
    resolved_scales.alpha = resolve_scale(alpha_input,
                                          alpha_runtime_name,
                                          compiled_matmul->alpha,
                                          alpha_device_scratch,
                                          alpha_host_scratch);
    resolved_scales.beta = resolve_scale(beta_input,
                                         beta_runtime_name,
                                         compiled_matmul->beta,
                                         beta_device_scratch,
                                         beta_host_scratch);
    resolved_scales.alpha.refreshHostPointer();
    resolved_scales.beta.refreshHostPointer();
    if (resolved_scales.alpha.is_device_pointer || resolved_scales.beta.is_device_pointer) {
        resolved_scales.pointer_mode = CublasScalarPointerMode::Device;
        if (!resolved_scales.alpha.is_device_pointer) {
            resolved_scales.alpha.copyHostValueToDevice(run_stream);
        }
        if (!resolved_scales.beta.is_device_pointer) {
            resolved_scales.beta.copyHostValueToDevice(run_stream);
        }
    }

    const bool use_bias_epilogue = addend.value().getDimensions().size() == 1;
    if (!use_bias_epilogue && addend.value().getDimensions().size() != 2) {
        throw std::runtime_error("Stamped GEMM currently supports rank-2 addend tensors or rank-1 bias epilogue vectors.");
    }
    const bool use_backward_epilogue = compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default;
    if (use_backward_epilogue) {
        if (compiled_matmul->epilogue != MatmulEpilogue::Default) {
            throw std::runtime_error("Stamped GEMM cannot combine forward and backward cuBLASLt epilogues in one stage.");
        }
        if (use_bias_epilogue) {
            throw std::runtime_error(
                "Stamped GEMM backward epilogue requires a rank-2 addend or no addend; rank-1 bias addends are forward epilogues.");
        }
        if (compiled_matmul->transpose_aux) {
            throw std::runtime_error("GEMM cuBLASLt backward epilogue fusion does not support transpose_aux.");
        }
        if (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs) {
            throw std::runtime_error("GEMM cuBLASLt backward epilogue fusion currently supports only non-transposed row-major stages.");
        }
        if (!built_matmul->epilogue_plan) {
            throw std::runtime_error("Stamped GEMM backward epilogue runtime missing compile-time cuBLASLt plan.");
        }
        built_matmul->epilogue_plan->runGemmWithBackwardEpilogue(lhs,
                                                                 rhs,
                                                                 addend,
                                                                 output,
                                                                 resolved_scales.alpha.ptr,
                                                                 resolved_scales.beta.ptr,
                                                                 run_stream,
                                                                 resolved_scales.pointer_mode,
                                                                 workspace);
        return;
    }

    const bool use_cublaslt_epilogue_wrapper =
        use_bias_epilogue || compiled_matmul->epilogue != MatmulEpilogue::Default || use_backward_epilogue;
    if (use_cublaslt_epilogue_wrapper) {
        if (compiled_matmul->transpose_aux) {
            throw std::runtime_error("GEMM cuBLASLt epilogue fusion does not support transpose_aux.");
        }
        if (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs) {
            throw std::runtime_error("GEMM cuBLASLt epilogue fusion currently supports only non-transposed row-major stages.");
        }
        if (use_bias_epilogue) {
            if (addend.value().getDescriptor().getDataType() != output.getDescriptor().getDataType()) {
                throw std::runtime_error("GEMM bias epilogue requires the bias dtype to match the output dtype.");
            }
            if (beta_runtime_name.has_value() || resolved_scales.beta.host_value != 1.0f) {
                throw std::runtime_error("GEMM bias epilogue currently requires an unscaled +bias addend.");
            }
        }
        if (!built_matmul->epilogue_plan) {
            throw std::runtime_error("Stamped GEMM epilogue runtime missing compile-time cuBLASLt plan.");
        }
        built_matmul->epilogue_plan->runGemmWithEpilogue(lhs,
                                                         rhs,
                                                         addend.value(),
                                                         output,
                                                         resolved_scales.alpha.ptr,
                                                         resolved_scales.beta.ptr,
                                                         run_stream,
                                                         resolved_scales.pointer_mode,
                                                         workspace,
                                                         use_bias_epilogue,
                                                         compiled_matmul->forward_epilogue_aux ? epilogue_aux : std::nullopt);
        return;
    }

    if (!built_matmul->cublas_kernel.has_value()) {
        throw std::runtime_error("Stamped GEMM runtime missing compile-time cuBLAS kernel artifact.");
    }
    CHECK_CUBLAS(built_matmul->cublas_kernel->launchUncheckedPrevalidated(lhs_operand,
                                                                          rhs_operand,
                                                                          c_operand,
                                                                          output_operand,
                                                                          workspace,
                                                                          resolved_scales.alpha.ptr,
                                                                          resolved_scales.beta.ptr,
                                                                          run_stream,
                                                                          resolved_scales.pointer_mode));
}

static CublasMatrixMultiply::EpilogueFusion toCublasEpilogueFusion(MatmulEpilogue epilogue) {
    switch (epilogue) {
        case MatmulEpilogue::Default:
            return CublasMatrixMultiply::EpilogueFusion::Default;
        case MatmulEpilogue::Relu:
            return CublasMatrixMultiply::EpilogueFusion::Relu;
        case MatmulEpilogue::Gelu:
            return CublasMatrixMultiply::EpilogueFusion::Gelu;
    }
    throw std::runtime_error("Unknown MatmulEpilogue value.");
}

static CublasMatrixMultiply::BackwardEpilogueFusion toCublasBackwardEpilogueFusion(MatmulBackwardEpilogue epilogue) {
    switch (epilogue) {
        case MatmulBackwardEpilogue::DRelu:
            return CublasMatrixMultiply::BackwardEpilogueFusion::DRelu;
        case MatmulBackwardEpilogue::DGelu:
            return CublasMatrixMultiply::BackwardEpilogueFusion::DGelu;
        case MatmulBackwardEpilogue::Default:
            break;
    }
    throw std::runtime_error("Default or unknown MatmulBackwardEpilogue cannot be lowered to a cuBLASLt backward epilogue.");
}

static int32_t leadingDimensionForStoredMatrix(const Tensor& matrix) {
    const std::vector<uint64_t> dims = matrix.getDimensions();
    if (dims.size() != 2) {
        throw std::runtime_error("GEMM/epilogue workspace planning currently only supports rank-2 tensors.");
    }
    return static_cast<int32_t>(dims[1]);
}

static int32_t checkedMatmulInt32(uint64_t value, const char* role) {
    if (value > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error(std::string("Expression matmul ") + role + " exceeds the cuBLASLt int32 limit.");
    }
    return static_cast<int32_t>(value);
}

static int64_t checkedMatmulInt64(uint64_t value, const char* role) {
    if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error(std::string("Expression matmul ") + role + " exceeds the cuBLASLt int64 stride limit.");
    }
    return static_cast<int64_t>(value);
}

static BucketedCublasGemmRowBinding toBucketedRowBinding(MatmulPackedRowBinding binding) {
    switch (binding) {
        case MatmulPackedRowBinding::RowsA: return BucketedCublasGemmRowBinding::RowsA;
        case MatmulPackedRowBinding::RowsB: return BucketedCublasGemmRowBinding::RowsB;
        case MatmulPackedRowBinding::RowsAAndRowsB: return BucketedCublasGemmRowBinding::RowsAAndRowsB;
        case MatmulPackedRowBinding::None: break;
    }
    throw std::invalid_argument("Expression packed-row matmul requires a non-empty row binding.");
}

std::unique_ptr<BuiltMatmul> StampedEquation::buildMatmul(const std::shared_ptr<CompiledMatmul>& compiled_matmul,
                                                          const StridedSpan& lhs,
                                                          const StridedSpan& rhs,
                                                          const std::optional<Tensor>& addend,
                                                          const Tensor& output,
                                                          int device_num,
                                                          const std::optional<Tensor>& epilogue_aux,
                                                          const std::optional<Tensor>& bgrad_output,
                                                          const std::optional<MatmulOperands>& group) {
    if (!compiled_matmul) {
        throw std::runtime_error("buildMatmul requires non-null compiled payload.");
    }

    const bool plain_matmul = compiled_matmul->op == ExprOp::MATMUL && compiled_matmul->epilogue == MatmulEpilogue::Default &&
                              compiled_matmul->backward_epilogue == MatmulBackwardEpilogue::Default &&
                              !compiled_matmul->bgrad_output_dtype.has_value();
    const bool bucketed_packed_rows = compiled_matmul->packed_row_binding != MatmulPackedRowBinding::None;
    if (bucketed_packed_rows && (!plain_matmul || compiled_matmul->packed_row_capacity == 0)) {
        throw std::runtime_error("Packed-row bucketed expression matmul currently requires a plain MATMUL with non-zero capacity.");
    }
    if (group.has_value() && (!plain_matmul || bucketed_packed_rows || addend.has_value())) {
        throw std::runtime_error("buildMatmul received a grouped MATMUL group for a stage that is not a plain, unpacked MATMUL.");
    }
    if (plain_matmul) {
        if (lhs.getDimensions().size() < 2 || rhs.getDimensions().size() < 2 || output.getDimensions().size() < 2) {
            throw std::runtime_error("buildMatmul requires rank >= 2 tensors for MATMUL.");
        }
    } else if (lhs.getDimensions().size() != 2 || rhs.getDimensions().size() != 2 || output.getDimensions().size() != 2) {
        throw std::runtime_error("GEMM and fused MATMUL epilogues currently require rank-2 tensors.");
    }

    if (compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default && !epilogue_aux.has_value()) {
        throw std::runtime_error("buildMatmul backward cuBLASLt epilogue requires epilogue_aux.");
    }
    if (compiled_matmul->bgrad_output_dtype.has_value() && !bgrad_output.has_value()) {
        throw std::runtime_error("buildMatmul backward cuBLASLt bgrad epilogue requires bgrad_output.");
    }
    if (bgrad_output.has_value() && !compiled_matmul->bgrad_output_dtype.has_value()) {
        throw std::runtime_error("buildMatmul received bgrad_output but the compiled matmul does not declare one.");
    }
    if (compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default && compiled_matmul->epilogue != MatmulEpilogue::Default) {
        throw std::runtime_error("buildMatmul cannot combine forward and backward cuBLASLt epilogues in one stage.");
    }

    bool use_bias_epilogue = false;
    if (compiled_matmul->op == ExprOp::GEMM) {
        if (!addend.has_value()) {
            throw std::runtime_error("buildMatmul requires an addend tensor for GEMM.");
        }
        const size_t addend_rank = addend.value().getDimensions().size();
        use_bias_epilogue = addend_rank == 1;
        if (addend_rank != 1 && addend_rank != 2) {
            throw std::runtime_error("buildMatmul currently supports rank-2 GEMM addends or rank-1 bias epilogue vectors.");
        }
        if (compiled_matmul->transpose_aux) {
            throw std::runtime_error("GEMM transpose_aux/transposeC is not supported by CublasMatrixMultiply in this staged path.");
        }
    }

    int32_t a_rows = 0;
    int32_t a_cols = 0;
    int32_t b_rows = 0;
    int32_t b_cols = 0;
    int32_t ld_a = 0;
    int32_t ld_b = 0;
    int32_t ld_c = 0;
    int32_t ld_d = 0;
    bool backend_transpose_a = compiled_matmul->transpose_lhs;
    bool backend_transpose_b = compiled_matmul->transpose_rhs;
    bool backend_transpose_c = compiled_matmul->transpose_aux;
    CublasStridedBatchConfig batch_config = CublasStridedBatchConfig::single();

    const bool column_groups = compiled_matmul->column_groups != 1;
    if (column_groups) {
        // A packed-row MATMUL by column group: one strided batch of the groups a row bucket, the packed-row operands
        // read and written as column blocks of their rows (BucketedCublasGemm::columnGroupGemm).
        if (!bucketed_packed_rows || group.has_value() || !lhs.isDenseContiguous() || !rhs.isDenseContiguous()) {
            throw std::runtime_error("A MATMUL by column group is a packed-row MATMUL over dense rank-2 operands.");
        }
        const bool rows_of_both = compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB;
        const std::vector<uint64_t>& lhs_dims = lhs.getDimensions();
        const std::vector<uint64_t>& rhs_dims = rhs.getDimensions();
        if (output.getDimensions() != columnGroupMatmulOutputDims(compiled_matmul->column_groups,
                                                                  rows_of_both,
                                                                  lhs_dims,
                                                                  rhs_dims,
                                                                  compiled_matmul->transpose_lhs,
                                                                  compiled_matmul->transpose_rhs)) {
            throw std::runtime_error("A MATMUL by column group received an output of the wrong dimensions.");
        }
        const uint64_t groups = compiled_matmul->column_groups;
        // A's columns a group, and D's (rows of lhs) or B's (rows of both).
        const uint64_t group_cols_a = lhs_dims[1] / groups;
        const uint64_t group_cols_other =
            rows_of_both ? rhs_dims[1] / groups : (compiled_matmul->transpose_rhs ? rhs_dims[0] / groups : rhs_dims[1]);
        const BucketedCublasGemm::ColumnGroupGemm form =
            BucketedCublasGemm::columnGroupGemm(compiled_matmul->packed_row_capacity,
                                                toBucketedRowBinding(compiled_matmul->packed_row_binding),
                                                compiled_matmul->column_groups,
                                                static_cast<uint32_t>(checkedMatmulInt32(group_cols_a, "group columns")),
                                                static_cast<uint32_t>(checkedMatmulInt32(group_cols_other, "group columns")),
                                                compiled_matmul->transpose_rhs);
        a_rows = checkedMatmulInt32(lhs_dims[0], "lhs rows");
        a_cols = form.shape.colsA;
        b_rows = rows_of_both ? checkedMatmulInt32(rhs_dims[0], "rhs rows") : form.shape.rowsB;
        b_cols = form.shape.colsB;
        ld_a = form.shape.ldA;
        ld_b = form.shape.ldB;
        ld_c = form.shape.ldC;
        ld_d = form.shape.ldD;
        backend_transpose_a = form.shape.transposeA;
        backend_transpose_b = form.shape.transposeB;
        backend_transpose_c = false;
        batch_config = form.batchConfig;
    } else if (plain_matmul) {
        // One group of a grouped MATMUL is planned over its own [batch, rows, cols] layouts.
        const BatchedMatmulLayoutPlan layout_plan =
            group.has_value()
                ? planBatchedMatmulLayout(group->lhs,
                                          group->rhs,
                                          group->output,
                                          compiled_matmul->transpose_lhs,
                                          compiled_matmul->transpose_rhs)
                : planBatchedMatmulLayout(lhs, rhs, output, compiled_matmul->transpose_lhs, compiled_matmul->transpose_rhs);
        if (!layout_plan.canLowerWithoutMaterialization()) {
            throw std::runtime_error(
                "Expression MATMUL layout cannot be consumed directly by cuBLASLt without materialization/postprocessing. "
                "Plain MATMUL lowering does not materialize operands; use a directly addressable view/layout.");
        }
        if (!layout_plan.grouping.isSingleStridedBatch()) {
            throw std::runtime_error(
                "Expression MATMUL buildMatmul received a layout that requires multiple regular strided-batched groups. "
                "The Expression lowering layer must decompose it into single-group operands before building cuBLASLt kernels.");
        }

        a_rows = checkedMatmulInt32(layout_plan.lhs_matrix.stored_rows, "lhs rows");
        a_cols = checkedMatmulInt32(layout_plan.lhs_matrix.stored_cols, "lhs columns");
        b_rows = checkedMatmulInt32(layout_plan.rhs_matrix.stored_rows, "rhs rows");
        b_cols = checkedMatmulInt32(layout_plan.rhs_matrix.stored_cols, "rhs columns");
        ld_a = checkedMatmulInt32(layout_plan.lhs_matrix.leading_dimension, "lhs leading dimension");
        ld_b = checkedMatmulInt32(layout_plan.rhs_matrix.leading_dimension, "rhs leading dimension");
        ld_d = checkedMatmulInt32(layout_plan.output_matrix.leading_dimension, "output leading dimension");
        ld_c = ld_d;
        backend_transpose_a = layout_plan.lhs_matrix.backend_transpose;
        backend_transpose_b = layout_plan.rhs_matrix.backend_transpose;
        backend_transpose_c = false;

        if (layout_plan.grouping.batch_count > 1) {
            batch_config = CublasStridedBatchConfig::strided(
                checkedMatmulInt32(layout_plan.grouping.batch_count, "batch count"),
                checkedMatmulInt64(layout_plan.grouping.lhs_batch_stride_elements, "lhs batch stride"),
                checkedMatmulInt64(layout_plan.grouping.rhs_batch_stride_elements, "rhs batch stride"),
                checkedMatmulInt64(layout_plan.grouping.output_batch_stride_elements, "output C batch stride"),
                checkedMatmulInt64(layout_plan.grouping.output_batch_stride_elements, "output D batch stride"));
        }
    } else {
        // GEMM and epilogue stages read dense row-major operands (the stage guard keeps strided values away).
        if (!lhs.isDenseContiguous() || !rhs.isDenseContiguous()) {
            throw std::runtime_error("GEMM and fused MATMUL epilogues require dense lhs and rhs operands.");
        }
        const std::vector<uint64_t>& lhs_dims = lhs.getDimensions();
        const std::vector<uint64_t>& rhs_dims = rhs.getDimensions();
        a_rows = checkedMatmulInt32(lhs_dims[0], "lhs rows");
        a_cols = checkedMatmulInt32(lhs_dims[1], "lhs columns");
        b_rows = checkedMatmulInt32(rhs_dims[0], "rhs rows");
        b_cols = checkedMatmulInt32(rhs_dims[1], "rhs columns");
        ld_a = checkedMatmulInt32(lhs_dims[1], "lhs leading dimension");
        ld_b = checkedMatmulInt32(rhs_dims[1], "rhs leading dimension");
        ld_d = leadingDimensionForStoredMatrix(output);
        ld_c = addend.has_value() ? (use_bias_epilogue ? ld_d : leadingDimensionForStoredMatrix(addend.value())) : ld_d;
    }

    if (bucketed_packed_rows) {
        if (batch_config.isBatched() && !column_groups) {
            throw std::runtime_error("Packed-row bucketed expression matmul does not support strided-batched layouts.");
        }
        const int32_t capacity = checkedMatmulInt32(compiled_matmul->packed_row_capacity, "packed row capacity");
        if ((compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsA ||
             compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB) && a_rows != capacity) {
            throw std::runtime_error("Packed-row expression matmul rowsA does not match its declared full capacity.");
        }
        if ((compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsB ||
             compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB) && b_rows != capacity) {
            throw std::runtime_error("Packed-row expression matmul rowsB does not match its declared full capacity.");
        }
    }

    const CublasMatrixMultiply::MatmulDataTypes dataTypes{
        lhs.getDataType(),
        rhs.getDataType(),
        addend.has_value() ? (use_bias_epilogue ? output.getDescriptor().getDataType() : addend.value().getDescriptor().getDataType())
                           : output.getDescriptor().getDataType(),
        output.getDescriptor().getDataType(),
        compiled_matmul->compute_dtype};

    if (use_bias_epilogue && addend.value().getDescriptor().getDataType() != output.getDescriptor().getDataType()) {
        throw std::runtime_error("GEMM bias epilogue requires the bias dtype to match the output dtype.");
    }
    const bool use_backward_epilogue = compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default;
    if ((compiled_matmul->epilogue != MatmulEpilogue::Default || use_bias_epilogue || use_backward_epilogue) &&
        (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs || compiled_matmul->transpose_aux)) {
        throw std::runtime_error("cuBLASLt GEMM epilogue fusion currently supports only non-transposed row-major matmul/gemm stages.");
    }
    if (use_backward_epilogue && epilogue_aux.has_value() && compiled_matmul->epilogue_aux_dtype.has_value() &&
        epilogue_aux.value().getDescriptor().getDataType() != compiled_matmul->epilogue_aux_dtype.value()) {
        throw std::runtime_error("buildMatmul epilogue_aux dtype does not match the compiled matmul dtype plan.");
    }
    if (compiled_matmul->forward_epilogue_aux) {
        if (use_backward_epilogue || compiled_matmul->epilogue != MatmulEpilogue::Gelu) {
            throw std::runtime_error("buildMatmul forward epilogue aux is valid only for a forward GELU epilogue.");
        }
        if (!epilogue_aux.has_value()) {
            throw std::runtime_error("buildMatmul forward GELU epilogue requires an auxiliary output tensor.");
        }
        if (epilogue_aux.value().getDescriptor() != output.getDescriptor()) {
            throw std::runtime_error("buildMatmul forward GELU epilogue aux descriptor must match the output descriptor.");
        }
        if (output.getDimensions().size() != 2 || (output.getDimensions()[1] % 8U) != 0U) {
            throw std::runtime_error("buildMatmul forward GELU epilogue aux requires output columns divisible by 8.");
        }
    }
    if (bgrad_output.has_value()) {
        if (bgrad_output.value().getDimensions().size() != 1 || bgrad_output.value().getDimensions()[0] != output.getDimensions()[1]) {
            throw std::runtime_error("buildMatmul bgrad_output must be a rank-1 tensor with one element per output column.");
        }
        if (bgrad_output.value().getDescriptor().getDataType() != compiled_matmul->bgrad_output_dtype.value()) {
            throw std::runtime_error("buildMatmul bgrad_output dtype does not match the compiled matmul dtype plan.");
        }
    }
    if (dataTypes.A != compiled_matmul->lhs_dtype || dataTypes.B != compiled_matmul->rhs_dtype ||
        dataTypes.C != (compiled_matmul->op == ExprOp::GEMM ? compiled_matmul->aux_dtype : compiled_matmul->output_dtype) ||
        dataTypes.D != compiled_matmul->output_dtype) {
        throw std::runtime_error("buildMatmul tensor dtypes do not match the compiled matmul dtype plan.");
    }

    const bool use_cublaslt_epilogue_wrapper =
        use_bias_epilogue || compiled_matmul->epilogue != MatmulEpilogue::Default || use_backward_epilogue;

    MatmulCacheKey key(compiled_matmul->op,
                       a_rows,
                       a_cols,
                       b_rows,
                       b_cols,
                       ld_a,
                       ld_b,
                       ld_c,
                       ld_d,
                       backend_transpose_a,
                       backend_transpose_b,
                       backend_transpose_c,
                       batch_config,
                       use_bias_epilogue,
                       compiled_matmul->epilogue,
                       compiled_matmul->backward_epilogue,
                       compiled_matmul->forward_epilogue_aux,
                       bgrad_output.has_value(),
                       dataTypes.A,
                       dataTypes.B,
                       dataTypes.C,
                       dataTypes.D,
                       dataTypes.compute,
                       device_num);

    // cuBLASLt picks algorithms assuming 256-byte-aligned operand pointers unless told otherwise; a
    // grouped-matmul group or a slice can start anywhere. C is the matrix addend or the output.
    const TensorSpan lhs_operand = group.has_value() ? group->lhs.getStorage() : lhs.getStorage();
    const TensorSpan rhs_operand = group.has_value() ? group->rhs.getStorage() : rhs.getStorage();
    const TensorSpan output_operand = group.has_value() ? group->output.getStorage() : TensorSpan(output);
    const TensorSpan c_operand = addend.has_value() && !use_bias_epilogue ? TensorSpan(addend.value()) : output_operand;
    const CublasOperandAlignment alignment = CublasKernel::operandAlignmentOf(lhs_operand, rhs_operand, c_operand, output_operand);

    auto built = std::make_unique<BuiltMatmul>(key);
    bool kernelWillRunOnGpu = false;
    const bool print_verbose_matmul_diagnostics = thorMatmulDiagnosticsVerbose();
    const char* diagnostic_path = "unknown";

    if (bucketed_packed_rows) {
        BucketedCublasGemmShape shape{a_rows, a_cols, b_rows, b_cols, ld_a, ld_b, ld_c, ld_d,
                                      backend_transpose_a, backend_transpose_b, backend_transpose_c};
        built->bucketed_cublas_gemm = BucketedCublasGemm::build(device_num,
                                                                 compiled_matmul->packed_row_capacity,
                                                                 shape,
                                                                 toBucketedRowBinding(compiled_matmul->packed_row_binding),
                                                                 dataTypes,
                                                                 print_verbose_matmul_diagnostics,
                                                                 alignment,
                                                                 batch_config);
        built->workspace_bytes = built->bucketed_cublas_gemm->getWorkspaceSizeInBytes();
        kernelWillRunOnGpu = true;
        diagnostic_path = "packed-row-bucketed-matmul";
    } else if (compiled_matmul->op == ExprOp::MATMUL && !use_cublaslt_epilogue_wrapper) {
        if (batch_config.isBatched()) {
            if (dataTypes.A == DataType::FP8_E4M3 || dataTypes.A == DataType::FP8_E5M2 || dataTypes.B == DataType::FP8_E4M3 ||
                dataTypes.B == DataType::FP8_E5M2) {
                throw std::runtime_error(
                    "Expression strided-batched MATMUL does not yet support FP8: CublasMatrixMultiply has not enabled strided-batched "
                    "FP8 GEMM.");
            }
            CublasMatrixMultiply::instance().chooseOptimalStridedBatchedGemmKernel(device_num,
                                                                                    a_rows,
                                                                                    a_cols,
                                                                                    b_rows,
                                                                                    b_cols,
                                                                                    ld_a,
                                                                                    ld_b,
                                                                                    ld_c,
                                                                                    ld_d,
                                                                                    backend_transpose_a,
                                                                                    backend_transpose_b,
                                                                                    backend_transpose_c,
                                                                                    dataTypes,
                                                                                    batch_config,
                                                                                    print_verbose_matmul_diagnostics,
                                                                                    alignment);
            diagnostic_path = "optimal-strided-batched-matmul-picker";
        } else {
            CublasMatrixMultiply::instance().chooseOptimalMatrixMultiplyKernel(device_num,
                                                                               a_rows,
                                                                               a_cols,
                                                                               b_rows,
                                                                               b_cols,
                                                                               ld_a,
                                                                               ld_b,
                                                                               ld_d,
                                                                               backend_transpose_a,
                                                                               backend_transpose_b,
                                                                               dataTypes,
                                                                               print_verbose_matmul_diagnostics,
                                                                               alignment);
            diagnostic_path = "optimal-matmul-picker";
        }
        built->cublas_kernel = CublasMatrixMultiply::instance().materializeSelectedGemmKernel(device_num,
                                                                                    a_rows,
                                                                                    a_cols,
                                                                                    b_rows,
                                                                                    b_cols,
                                                                                    ld_a,
                                                                                    ld_b,
                                                                                    ld_c,
                                                                                    ld_d,
                                                                                    backend_transpose_a,
                                                                                    backend_transpose_b,
                                                                                    backend_transpose_c,
                                                                                    dataTypes,
                                                                                    true,
                                                                                    batch_config,
                                                                                    alignment);
        built->workspace_bytes = built->cublas_kernel->getWorkspaceSizeInBytes(device_num);
        kernelWillRunOnGpu = true;
    } else if (use_cublaslt_epilogue_wrapper) {
        diagnostic_path = "epilogue-workspace-wrapper";
        if (use_backward_epilogue) {
            if (!epilogue_aux.has_value()) {
                throw std::runtime_error("buildMatmul backward cuBLASLt epilogue requires epilogue_aux.");
            }
            built->epilogue_plan = CublasMatrixMultiply::instance().buildGemmWithBackwardEpiloguePlan(
                device_num,
                a_rows,
                a_cols,
                b_rows,
                b_cols,
                ld_a,
                ld_b,
                ld_c,
                ld_d,
                compiled_matmul->transpose_lhs,
                compiled_matmul->transpose_rhs,
                dataTypes,
                toCublasBackwardEpilogueFusion(compiled_matmul->backward_epilogue),
                addend.has_value(),
                epilogue_aux.value(),
                bgrad_output,
                std::nullopt,
                std::nullopt,
                alignment);
            kernelWillRunOnGpu = static_cast<bool>(built->epilogue_plan);
            if (kernelWillRunOnGpu) {
                built->epilogue_algorithm = built->epilogue_plan->algorithm;
                built->workspace_bytes = built->epilogue_plan->algorithm.workspace_size_in_bytes;
            }
        } else {
            built->epilogue_plan =
                CublasMatrixMultiply::instance().buildGemmWithEpiloguePlan(device_num,
                                                                           a_rows,
                                                                           a_cols,
                                                                           b_rows,
                                                                           b_cols,
                                                                           ld_a,
                                                                           ld_b,
                                                                           ld_c,
                                                                           ld_d,
                                                                           compiled_matmul->transpose_lhs,
                                                                           compiled_matmul->transpose_rhs,
                                                                           dataTypes,
                                                                           toCublasEpilogueFusion(compiled_matmul->epilogue),
                                                                           addend,
                                                                           use_bias_epilogue,
                                                                           std::nullopt,
                                                                           std::nullopt,
                                                                           compiled_matmul->forward_epilogue_aux ? epilogue_aux : std::nullopt,
                                                                           alignment);
            kernelWillRunOnGpu = static_cast<bool>(built->epilogue_plan);
            if (kernelWillRunOnGpu) {
                built->epilogue_algorithm = built->epilogue_plan->algorithm;
                built->workspace_bytes = built->epilogue_plan->algorithm.workspace_size_in_bytes;
            }
        }
    } else {
        CublasMatrixMultiply::instance().chooseOptimalGemmKernel(device_num,
                                                                 a_rows,
                                                                 a_cols,
                                                                 b_rows,
                                                                 b_cols,
                                                                 ld_a,
                                                                 ld_b,
                                                                 ld_c,
                                                                 ld_d,
                                                                 compiled_matmul->transpose_lhs,
                                                                 compiled_matmul->transpose_rhs,
                                                                 compiled_matmul->transpose_aux,
                                                                 dataTypes,
                                                                 print_verbose_matmul_diagnostics,
                                                                 alignment);
        diagnostic_path = "optimal-gemm-picker";
        built->cublas_kernel = CublasMatrixMultiply::instance().materializeSelectedGemmKernel(device_num,
                                                                                    a_rows,
                                                                                    a_cols,
                                                                                    b_rows,
                                                                                    b_cols,
                                                                                    ld_a,
                                                                                    ld_b,
                                                                                    ld_c,
                                                                                    ld_d,
                                                                                    compiled_matmul->transpose_lhs,
                                                                                    compiled_matmul->transpose_rhs,
                                                                                    compiled_matmul->transpose_aux,
                                                                                    dataTypes,
                                                                                    true,
                                                                                    CublasStridedBatchConfig::single(),
                                                                                    alignment);
        built->workspace_bytes = built->cublas_kernel->getWorkspaceSizeInBytes(device_num);
        kernelWillRunOnGpu = true;
    }

    if (!kernelWillRunOnGpu) {
        throw std::runtime_error("No GPU kernel available for the staged matmul/gemm configuration.");
    }

    if (thorMatmulDiagnosticsEnabled()) {
        std::ostringstream diagnostic_key;
        diagnostic_key << "build:" << diagnostic_path << ':' << device_num << ':' << matmulExprOpName(compiled_matmul->op) << ':' << a_rows
                       << 'x' << a_cols << ':' << b_rows << 'x' << b_cols << ":ld=" << ld_a << ',' << ld_b << ',' << ld_c << ',' << ld_d
                       << ":trans=" << static_cast<int>(compiled_matmul->transpose_lhs) << static_cast<int>(compiled_matmul->transpose_rhs)
                       << static_cast<int>(compiled_matmul->transpose_aux) << ":bias=" << static_cast<int>(use_bias_epilogue)
                       << ":epilogue=" << matmulEpilogueName(compiled_matmul->epilogue)
                       << ":backward_epilogue=" << matmulBackwardEpilogueName(compiled_matmul->backward_epilogue)
                       << ":bgrad=" << static_cast<int>(bgrad_output.has_value())
                       << ":dtypes=" << TensorDescriptor::getElementTypeName(dataTypes.A) << ','
                       << TensorDescriptor::getElementTypeName(dataTypes.B) << ',' << TensorDescriptor::getElementTypeName(dataTypes.C)
                       << ',' << TensorDescriptor::getElementTypeName(dataTypes.D) << ','
                       << TensorDescriptor::getElementTypeName(dataTypes.compute) << ":batch=" << batch_config.batchCount
                       << ":backend_transpose=" << static_cast<int>(backend_transpose_a) << static_cast<int>(backend_transpose_b)
                       << static_cast<int>(backend_transpose_c) << ":align=" << alignment.a << ',' << alignment.b << ',' << alignment.c << ',' << alignment.d;
        // The chosen kernel, so two builds of one shape show whether they run the same cuBLASLt algorithm.
        std::string chosen_kernel =
            built->cublas_kernel.has_value() ? built->cublas_kernel->toString(device_num) : std::string("(not a selected CublasKernel)");
        while (!chosen_kernel.empty() && (chosen_kernel.back() == '\n' || chosen_kernel.back() == ' ')) {
            chosen_kernel.pop_back();
        }
        diagnostic_key << ":kernel=" << chosen_kernel;
        if (shouldPrintStampedMatmulDiagnosticOnce(diagnostic_key.str())) {
            std::fprintf(stderr,
                         "THOR_MATMUL_DIAGNOSTIC build path=%s op=%s gpu=%d A=%dx%d B=%dx%d ld=%d,%d,%d,%d "
                         "transpose=%d,%d,%d bias_epilogue=%d epilogue=%s backward_epilogue=%s bgrad_epilogue=%d "
                         "workspace_bytes=%zu dtypes=%s,%s,%s,%s compute=%s\n",
                         diagnostic_path,
                         matmulExprOpName(compiled_matmul->op),
                         device_num,
                         a_rows,
                         a_cols,
                         b_rows,
                         b_cols,
                         ld_a,
                         ld_b,
                         ld_c,
                         ld_d,
                         static_cast<int>(compiled_matmul->transpose_lhs),
                         static_cast<int>(compiled_matmul->transpose_rhs),
                         static_cast<int>(compiled_matmul->transpose_aux),
                         static_cast<int>(use_bias_epilogue),
                         matmulEpilogueName(compiled_matmul->epilogue),
                         matmulBackwardEpilogueName(compiled_matmul->backward_epilogue),
                         static_cast<int>(bgrad_output.has_value()),
                         built->workspace_bytes,
                         TensorDescriptor::getElementTypeName(dataTypes.A).c_str(),
                         TensorDescriptor::getElementTypeName(dataTypes.B).c_str(),
                         TensorDescriptor::getElementTypeName(dataTypes.C).c_str(),
                         TensorDescriptor::getElementTypeName(dataTypes.D).c_str(),
                         TensorDescriptor::getElementTypeName(dataTypes.compute).c_str());
            std::fprintf(stderr,
                         "THOR_MATMUL_DIAGNOSTIC   batch=%llu backend_transpose=%d,%d,%d align=%u,%u,%u,%u kernel=%s\n",
                         static_cast<unsigned long long>(batch_config.batchCount),
                         static_cast<int>(backend_transpose_a),
                         static_cast<int>(backend_transpose_b),
                         static_cast<int>(backend_transpose_c),
                         alignment.a,
                         alignment.b,
                         alignment.c,
                         alignment.d,
                         chosen_kernel.c_str());
        }
    }

    return built;
}

// A stage's private workspace. A StampedExecutionPlan swaps it for a lease on its stream's shared scratch when its
// schedule runs the stage on that stream (StageScratch::bindToStream).
static StageScratch allocateExpressionWorkspace(const TensorPlacement& placement,
                                                uint64_t workspace_bytes,
                                                std::string_view category,
                                                std::string_view detail) {
    return StageScratch::privateBuffer(placement, workspace_bytes, category, detail);
}

static bool optionalRuntimeInputIsTensorLike(const std::optional<RuntimeInputValue>& value) {
    return value.has_value() &&
           (runtimeInputIsTensor(value.value()) || std::holds_alternative<TensorScalarBinding>(value.value()));
}

static bool dimsResolveToSingleElement(const std::vector<uint64_t>& dims) {
    if (dims.empty()) {
        return true;
    }
    uint64_t numel = 1;
    for (uint64_t d : dims) {
        numel *= d;
    }
    return numel == 1;
}

static std::vector<uint64_t> resolveMatmulOutputDimsFromInputs(const CompiledMatmul& compiled_stage,
                                                               const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    const size_t min_expected_inputs = compiled_stage.op == ExprOp::MATMUL ? 2u : 3u;
    if (stage_input_dims.size() < min_expected_inputs) {
        throw std::runtime_error("Matmul/gemm stage expected at least " + std::to_string(min_expected_inputs) + " input shapes.");
    }

    const auto& a_dims = stage_input_dims[0];
    const auto& b_dims = stage_input_dims[1];

    std::vector<uint64_t> out_dims;
    if (compiled_stage.op == ExprOp::MATMUL && compiled_stage.column_groups != 1) {
        out_dims = columnGroupMatmulOutputDims(compiled_stage.column_groups,
                                               compiled_stage.packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB,
                                               a_dims,
                                               b_dims,
                                               compiled_stage.transpose_lhs,
                                               compiled_stage.transpose_rhs);
    } else if (compiled_stage.op == ExprOp::MATMUL) {
        out_dims = planBatchedMatmulShape(a_dims, b_dims, compiled_stage.transpose_lhs, compiled_stage.transpose_rhs).output_dimensions;
    } else {
        if (a_dims.size() != 2 || b_dims.size() != 2) {
            throw std::runtime_error("GEMM stage currently only supports rank-2 matrix operands.");
        }
        const uint64_t a_rows = compiled_stage.transpose_lhs ? a_dims[1] : a_dims[0];
        const uint64_t a_cols = compiled_stage.transpose_lhs ? a_dims[0] : a_dims[1];
        const uint64_t b_rows = compiled_stage.transpose_rhs ? b_dims[1] : b_dims[0];
        const uint64_t b_cols = compiled_stage.transpose_rhs ? b_dims[0] : b_dims[1];
        if (a_cols != b_rows) {
            throw std::runtime_error("GEMM stage has incompatible matrix dimensions.");
        }
        out_dims = {a_rows, b_cols};
    }

    if (compiled_stage.op == ExprOp::GEMM) {
        const auto& c_dims = stage_input_dims[2];
        if (c_dims.size() == 1) {
            if (compiled_stage.transpose_aux || c_dims[0] != out_dims[1]) {
                throw std::runtime_error("GEMM bias epilogue addend must have shape [output_columns].");
            }
        } else if (c_dims.size() == 2) {
            std::vector<uint64_t> expected_c = compiled_stage.transpose_aux ? std::vector<uint64_t>{out_dims[1], out_dims[0]} : out_dims;
            if (c_dims != expected_c) {
                throw std::runtime_error("GEMM addend tensor dimensions are incompatible with the matmul output.");
            }
        } else {
            throw std::runtime_error("GEMM addend currently must be rank-2 or a rank-1 bias epilogue vector.");
        }
    }

    auto validate_scalar_input_dims = [&](uint32_t input_slot, const char* label) {
        if (input_slot == UINT32_MAX) {
            return;
        }
        if (input_slot >= stage_input_dims.size()) {
            throw std::runtime_error(std::string("Matmul/gemm ") + label + " scale input slot is out of range.");
        }
        if (!dimsResolveToSingleElement(stage_input_dims[input_slot])) {
            throw std::runtime_error(std::string("Matmul/gemm ") + label + " scale expression must resolve to a single element.");
        }
    };

    validate_scalar_input_dims(compiled_stage.alpha_input_slot, "alpha");
    validate_scalar_input_dims(compiled_stage.beta_input_slot, "beta");
    if (compiled_stage.backward_epilogue != MatmulBackwardEpilogue::Default) {
        if (compiled_stage.epilogue_aux_input_slot == UINT32_MAX || compiled_stage.epilogue_aux_input_slot >= stage_input_dims.size()) {
            throw std::runtime_error("Matmul/gemm backward epilogue aux input slot is out of range.");
        }
        if (stage_input_dims[compiled_stage.epilogue_aux_input_slot] != out_dims) {
            throw std::runtime_error("Matmul/gemm backward epilogue aux dimensions must match the matrix output dimensions.");
        }
    }
    return out_dims;
}

static void addMatmulParameterFanOverrides(const CompiledExecutionStage& stage,
                                           const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                           const std::unordered_map<uint32_t, std::string>& root_input_name_by_slot,
                                           const std::unordered_set<std::string>& parameter_names,
                                           FusedEquation::ParameterFanOverrideMap& result) {
    if (stage.kind != CompiledExecutionStage::Kind::Matmul || !stage.matmul) {
        return;
    }
    if (stage_input_dims.size() < 2 || stage.input_value_ids.size() < 2) {
        throw std::runtime_error("Matmul/gemm stage expected at least two inputs for parameter fan override inference.");
    }

    const CompiledMatmul& compiled = *stage.matmul;
    const std::vector<uint64_t>& lhs_dims = stage_input_dims[0];
    const std::vector<uint64_t>& rhs_dims = stage_input_dims[1];

    uint64_t lhs_rows = 0;
    uint64_t lhs_cols = 0;
    uint64_t rhs_rows = 0;
    uint64_t rhs_cols = 0;
    if (compiled.op == ExprOp::MATMUL && compiled.column_groups != 1) {
        // A MATMUL by column group: a group's matrix has the group's fans. Its gradients' forms hold no parameter.
        if (compiled.packed_row_binding != MatmulPackedRowBinding::RowsA || compiled.transpose_lhs || compiled.transpose_rhs) {
            return;
        }
        (void)columnGroupMatmulOutputDims(compiled.column_groups, false, lhs_dims, rhs_dims, false, false);
        lhs_rows = lhs_dims[0];
        lhs_cols = lhs_dims[1] / compiled.column_groups;
        rhs_rows = lhs_cols;
        rhs_cols = rhs_dims[1];
    } else if (compiled.op == ExprOp::MATMUL) {
        const BatchedMatmulShapePlan shape =
            planBatchedMatmulShape(lhs_dims, rhs_dims, compiled.transpose_lhs, compiled.transpose_rhs);
        lhs_rows = shape.m;
        lhs_cols = shape.k;
        rhs_rows = shape.k;
        rhs_cols = shape.n;
    } else {
        if (lhs_dims.size() != 2 || rhs_dims.size() != 2) {
            throw std::runtime_error("GEMM parameter fan override inference currently only supports rank-2 inputs.");
        }
        lhs_rows = compiled.transpose_lhs ? lhs_dims[1] : lhs_dims[0];
        lhs_cols = compiled.transpose_lhs ? lhs_dims[0] : lhs_dims[1];
        rhs_rows = compiled.transpose_rhs ? rhs_dims[1] : rhs_dims[0];
        rhs_cols = compiled.transpose_rhs ? rhs_dims[0] : rhs_dims[1];
        if (lhs_cols != rhs_rows) {
            throw std::runtime_error("GEMM parameter fan override inference found incompatible matrix dimensions.");
        }
    }

    auto maybe_add = [&](size_t operand_idx, uint64_t fan_in, uint64_t fan_out) {
        if (operand_idx >= stage.input_value_ids.size()) {
            return;
        }

        auto name_it = root_input_name_by_slot.find(stage.input_value_ids[operand_idx]);
        if (name_it == root_input_name_by_slot.end()) {
            return;
        }
        if (!parameter_names.contains(name_it->second)) {
            return;
        }

        mergeParameterFanOverride(result,
                                  ParameterFanOverride{
                                      .input_name = name_it->second,
                                      .fan_in = std::max<uint64_t>(1, fan_in),
                                      .fan_out = std::max<uint64_t>(1, fan_out),
                                  });
    };

    // For effective op(A)[m, k] @ op(B)[k, n], dense-initializer semantics are:
    //  - lhs parameter: fan_in = k, fan_out = m
    //  - rhs parameter: fan_in = k, fan_out = n
    maybe_add(0, lhs_cols, lhs_rows);
    maybe_add(1, rhs_rows, rhs_cols);
}

static uint64_t computeMatmulStageFlops(const CompiledMatmul& matmul, const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    const std::vector<uint64_t> out_dims = resolveMatmulOutputDimsFromInputs(matmul, stage_input_dims);
    const uint64_t out_numel = numelFromDims(out_dims);

    const auto& a_dims = stage_input_dims.at(0);
    if (a_dims.size() < 2) {
        throw std::runtime_error("Matmul/gemm FLOP accounting requires rank >= 2 matrix operands.");
    }
    uint64_t k = matmul.transpose_lhs ? a_dims.at(a_dims.size() - 2) : a_dims.back();
    // A group of a MATMUL by column group contracts its own block of lhs's columns.
    if (matmul.column_groups != 1 && !matmul.transpose_lhs) k /= matmul.column_groups;

    const bool alpha_dynamic = (matmul.alpha_input_slot != UINT32_MAX);
    const bool beta_dynamic = (matmul.beta_input_slot != UINT32_MAX);

    const bool has_matmul_term = alpha_dynamic || (matmul.alpha != 0.0);
    const bool has_beta_term = (matmul.op == ExprOp::GEMM) && (beta_dynamic || (matmul.beta != 0.0));

    uint64_t total = 0;

    if (has_matmul_term) {
        total = checkedAddU64(total,
                              checkedMulU64(checkedMulU64(out_numel, k, "computeMatmulStageFlops"), 2, "computeMatmulStageFlops"),
                              "computeMatmulStageFlops");

        if (alpha_dynamic || (matmul.alpha != 1.0)) {
            total = checkedAddU64(total, out_numel, "computeMatmulStageFlops");
        }
    }

    if (has_beta_term) {
        if (beta_dynamic || (matmul.beta != 1.0)) {
            total = checkedAddU64(total, out_numel, "computeMatmulStageFlops");
        }
        if (has_matmul_term) {
            total = checkedAddU64(total, out_numel, "computeMatmulStageFlops");
        }
    }

    return total;
}

DataType CompiledMatmul::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    if (output_idx == 0) {
        return output_dtype;
    }
    if (bgrad_output_dtype.has_value()) {
        return bgrad_output_dtype.value();
    }
    throw std::runtime_error("Matmul stage secondary output requested but no bias-gradient output dtype is available.");
}

uint64_t CompiledMatmul::stageFlops(const CompiledExecutionStage& stage,
                                    const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    return computeMatmulStageFlops(*this, stage_input_dims);
}

// The operands of a plain, unpacked MATMUL read their spans in place (the layout planner and cuBLASLt).
bool CompiledMatmul::stageInputTakesStridedSpan(const CompiledExecutionStage& stage,
                                                size_t input_idx,
                                                const StridedSpan& span) const {
    (void)span;
    return input_idx < 2 && stage.matmul && stage.matmul->op == ExprOp::MATMUL &&
           stage.matmul->epilogue == MatmulEpilogue::Default &&
           stage.matmul->backward_epilogue == MatmulBackwardEpilogue::Default &&
           !stage.matmul->bgrad_output_dtype.has_value() &&
           stage.matmul->packed_row_binding == MatmulPackedRowBinding::None;
}

std::vector<uint64_t> CompiledMatmul::stageOutputDims(const CompiledExecutionStage& stage,
                                                      size_t output_idx,
                                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    const std::vector<uint64_t> matrix_dims = resolveMatmulOutputDimsFromInputs(*this, stage_input_dims);
    if (output_idx == 0) {
        return matrix_dims;
    }
    if (bgrad_output_dtype.has_value()) {
        if (matrix_dims.size() != 2) {
            throw std::runtime_error("Matmul bias-gradient output requires a rank-2 matrix output.");
        }
        return std::vector<uint64_t>{matrix_dims[1]};
    }
    throw std::runtime_error("Matmul stage requested secondary output but has no bias-gradient epilogue.");
}

void CompiledMatmul::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.outputs.empty() || stage.outputs.size() > 2) {
        throw std::runtime_error("Matmul/gemm stage expected one matrix output and at most one bias-gradient output.");
    }
    if (stage.outputs.size() > 1 && !bgrad_output_dtype.has_value()) {
        throw std::runtime_error("Matmul/gemm stage has a secondary output but no compiled bias-gradient output dtype.");
    }
}

std::shared_ptr<StampedMatmul> FusedEquation::stampMatmul(const std::shared_ptr<CompiledMatmul>& compiledStage,
                                                          const StridedSpan& lhs,
                                                          const StridedSpan& rhs,
                                                          const std::optional<Tensor>& preallocatedOutput,
                                                          const Stream& stream,
                                                          const std::optional<RuntimeInputValue>& alpha_input,
                                                          const std::optional<RuntimeInputValue>& beta_input,
                                                          const std::optional<std::string>& alpha_runtime_name,
                                                          const std::optional<std::string>& beta_runtime_name,
                                                          const std::optional<Tensor>& epilogue_aux,
                                                          const std::optional<Tensor>& preallocatedBgradOutput,
                                                          const std::optional<Tensor>& rowPartitionOffsets,
                                                          bool packedTailsPreparedExternally,
                                                          const std::optional<MatmulOperands>& group) const {
    if (!compiledStage) {
        throw std::runtime_error("stampMatmul requires non-null compiled stage.");
    }
    if (compiledStage->op != ExprOp::MATMUL) {
        throw std::runtime_error("stampMatmul(lhs, rhs, ...) called for a non-matmul stage.");
    }
    if (group.has_value() && !preallocatedOutput.has_value()) {
        throw std::runtime_error("stampMatmul for one grouped MATMUL group requires the whole output tensor it writes into.");
    }

    if (lhs.getDataType() != compiledStage->lhs_dtype) {
        throw std::runtime_error(
            "Matmul lhs tensor dtype does not match the compiled lhs dtype. "
            "Thor will not implicitly convert matmul operands during stamping.");
    }
    if (rhs.getDataType() != compiledStage->rhs_dtype) {
        throw std::runtime_error(
            "Matmul rhs tensor dtype does not match the compiled rhs dtype. "
            "Thor will not implicitly convert matmul operands or parameter storage during stamping.");
    }

    std::vector<std::vector<uint64_t>> stage_input_dims(2);
    stage_input_dims[0] = lhs.getDimensions();
    stage_input_dims[1] = rhs.getDimensions();

    auto assign_scale_dims = [&](uint32_t slot, const std::optional<RuntimeInputValue>& input, const char* label) {
        if (slot == UINT32_MAX) {
            return;
        }
        if (!input.has_value()) {
            throw std::runtime_error(std::string("Matmul stage missing bound ") + label + " scale input.");
        }
        if (stage_input_dims.size() <= slot) {
            stage_input_dims.resize(slot + 1);
        }
        stage_input_dims[slot] = runtimeInputDims(input.value());
    };

    assign_scale_dims(compiledStage->alpha_input_slot, alpha_input, "alpha");
    assign_scale_dims(compiledStage->beta_input_slot, beta_input, "beta");
    if (compiledStage->epilogue_aux_input_slot != UINT32_MAX) {
        if (!epilogue_aux.has_value()) {
            throw std::runtime_error("Matmul stage missing backward epilogue aux tensor.");
        }
        if (stage_input_dims.size() <= compiledStage->epilogue_aux_input_slot) {
            stage_input_dims.resize(compiledStage->epilogue_aux_input_slot + 1);
        }
        stage_input_dims[compiledStage->epilogue_aux_input_slot] = epilogue_aux->getDimensions();
    }

    const std::vector<uint64_t> output_dims = resolveMatmulOutputDimsFromInputs(*compiledStage, stage_input_dims);

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != lhs.getPlacement()) {
            throw std::runtime_error("Preallocated matmul output tensor placement does not match the input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated matmul output tensor dtype does not match the compiled output dtype.");
        }
        if (output.getDimensions() != output_dims) {
            throw std::runtime_error("Preallocated matmul output tensor dimensions are incompatible with the matmul output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dims);
        output = Tensor(lhs.getPlacement(), outputDescriptor);
    }

    std::optional<Tensor> effective_epilogue_aux = epilogue_aux;
    if (compiledStage->forward_epilogue_aux) {
        if (epilogue_aux.has_value()) {
            throw std::runtime_error("Forward MATMUL GELU auxiliary output cannot alias a backward epilogue auxiliary input.");
        }
        if (output_dims.size() != 2 || (output_dims[1] % 8U) != 0U) {
            throw std::runtime_error("Forward MATMUL GELU auxiliary output requires output columns divisible by 8.");
        }
        effective_epilogue_aux = Tensor(lhs.getPlacement(), TensorDescriptor(compiledStage->output_dtype, output_dims));
    }

    std::optional<Tensor> bgrad_output = std::nullopt;
    if (compiledStage->bgrad_output_dtype.has_value()) {
        if (output_dims.size() != 2) {
            throw std::runtime_error("Matmul bias-gradient epilogue requires a rank-2 output matrix.");
        }
        const std::vector<uint64_t> bgrad_dims{output_dims[1]};
        if (preallocatedBgradOutput.has_value()) {
            bgrad_output = preallocatedBgradOutput.value();
            if (bgrad_output->getPlacement() != lhs.getPlacement()) {
                throw std::runtime_error("Preallocated matmul bias-gradient output tensor placement does not match the input placement.");
            }
            if (bgrad_output->getDescriptor().getDataType() != compiledStage->bgrad_output_dtype.value()) {
                throw std::runtime_error("Preallocated matmul bias-gradient output tensor dtype does not match the compiled dtype.");
            }
            if (bgrad_output->getDimensions() != bgrad_dims) {
                throw std::runtime_error("Preallocated matmul bias-gradient output tensor dimensions are incompatible with the output shape.");
            }
        } else {
            bgrad_output = Tensor(lhs.getPlacement(), TensorDescriptor(compiledStage->bgrad_output_dtype.value(), bgrad_dims));
        }
    }

    std::unique_ptr<BuiltMatmul> built = StampedEquation::buildMatmul(compiledStage,
                                                                      lhs,
                                                                      rhs,
                                                                      std::nullopt,
                                                                      output,
                                                                      lhs.getPlacement().getDeviceNum(),
                                                                      effective_epilogue_aux,
                                                                      bgrad_output,
                                                                      group);

    StageScratch workspace = allocateExpressionWorkspace(
        lhs.getPlacement(),
        built->workspace_bytes,
        "matmul",
        "lhs=" + lhs.getDescriptor().toString() + " rhs=" + rhs.getDescriptor().toString() +
            " output=" + output.getDescriptor().toString());

    return make_shared<StampedMatmul>(compiledStage,
                                      std::move(built),
                                      lhs,
                                      rhs,
                                      std::nullopt,
                                      output,
                                      stream,
                                      workspace,
                                      alpha_input,
                                      beta_input,
                                      alpha_runtime_name,
                                      beta_runtime_name,
                                      std::nullopt,
                                      std::nullopt,
                                      std::nullopt,
                                      std::nullopt,
                                      effective_epilogue_aux,
                                      bgrad_output,
                                      rowPartitionOffsets,
                                      packedTailsPreparedExternally,
                                      group);
}

std::shared_ptr<StampedMatmul> FusedEquation::stampMatmul(const std::shared_ptr<CompiledMatmul>& compiledStage,
                                                          Tensor& lhs,
                                                          Tensor& rhs,
                                                          Tensor& addend,
                                                          const std::optional<Tensor>& preallocatedOutput,
                                                          const Stream& stream,
                                                          const std::optional<RuntimeInputValue>& alpha_input,
                                                          const std::optional<RuntimeInputValue>& beta_input,
                                                          const std::optional<std::string>& alpha_runtime_name,
                                                          const std::optional<std::string>& beta_runtime_name,
                                                          const std::optional<Tensor>& epilogue_aux,
                                                          const std::optional<Tensor>& preallocatedBgradOutput,
                                                          const std::optional<Tensor>& rowPartitionOffsets,
                                                          bool packedTailsPreparedExternally) const {
    if (!compiledStage) {
        throw std::runtime_error("stampMatmul requires non-null compiled stage.");
    }
    if (compiledStage->op != ExprOp::GEMM) {
        throw std::runtime_error("stampMatmul(lhs, rhs, addend, ...) called for a non-gemm stage.");
    }

    if (lhs.getDataType() != compiledStage->lhs_dtype) {
        throw std::runtime_error(
            "GEMM lhs tensor dtype does not match the compiled lhs dtype. "
            "Thor will not implicitly convert matmul operands during stamping.");
    }
    if (rhs.getDataType() != compiledStage->rhs_dtype) {
        throw std::runtime_error(
            "GEMM rhs tensor dtype does not match the compiled rhs dtype. "
            "Thor will not implicitly convert matmul operands or parameter storage during stamping.");
    }
    const bool use_bias_epilogue = addend.getDimensions().size() == 1;
    if (use_bias_epilogue && addend.getDataType() != compiledStage->output_dtype) {
        throw std::runtime_error(
            "GEMM bias epilogue requires the bias tensor dtype to match the matmul output dtype; Thor will not insert an implicit conversion for a cuBLASLt bias epilogue.");
    }
    if (!use_bias_epilogue && addend.getDataType() != compiledStage->aux_dtype) {
        throw std::runtime_error(
            "GEMM addend tensor dtype does not match the compiled auxiliary dtype. "
            "Thor will not implicitly convert GEMM operands during stamping.");
    }

    std::vector<std::vector<uint64_t>> stage_input_dims(3);
    stage_input_dims[0] = lhs.getDimensions();
    stage_input_dims[1] = rhs.getDimensions();
    stage_input_dims[2] = addend.getDimensions();

    auto assign_scale_dims = [&](uint32_t slot, const std::optional<RuntimeInputValue>& input, const char* label) {
        if (slot == UINT32_MAX) {
            return;
        }
        if (!input.has_value()) {
            throw std::runtime_error(std::string("Matmul stage missing bound ") + label + " scale input.");
        }
        if (stage_input_dims.size() <= slot) {
            stage_input_dims.resize(slot + 1);
        }
        stage_input_dims[slot] = runtimeInputDims(input.value());
    };

    assign_scale_dims(compiledStage->alpha_input_slot, alpha_input, "alpha");
    assign_scale_dims(compiledStage->beta_input_slot, beta_input, "beta");
    if (compiledStage->epilogue_aux_input_slot != UINT32_MAX) {
        if (!epilogue_aux.has_value()) {
            throw std::runtime_error("Matmul stage missing backward epilogue aux tensor.");
        }
        if (stage_input_dims.size() <= compiledStage->epilogue_aux_input_slot) {
            stage_input_dims.resize(compiledStage->epilogue_aux_input_slot + 1);
        }
        stage_input_dims[compiledStage->epilogue_aux_input_slot] = epilogue_aux->getDimensions();
    }

    const std::vector<uint64_t> output_dims = resolveMatmulOutputDimsFromInputs(*compiledStage, stage_input_dims);

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != lhs.getPlacement()) {
            throw std::runtime_error("Preallocated gemm output tensor placement does not match the input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated gemm output tensor dtype does not match the compiled output dtype.");
        }
        if (output.getDimensions() != output_dims) {
            throw std::runtime_error("Preallocated gemm output tensor dimensions are incompatible with the gemm output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dims);
        output = Tensor(lhs.getPlacement(), outputDescriptor);
    }

    std::optional<Tensor> effective_epilogue_aux = epilogue_aux;
    if (compiledStage->forward_epilogue_aux) {
        if (epilogue_aux.has_value()) {
            throw std::runtime_error("Forward MATMUL GELU auxiliary output cannot alias a backward epilogue auxiliary input.");
        }
        if (output_dims.size() != 2 || (output_dims[1] % 8U) != 0U) {
            throw std::runtime_error("Forward MATMUL GELU auxiliary output requires output columns divisible by 8.");
        }
        effective_epilogue_aux = Tensor(lhs.getPlacement(), TensorDescriptor(compiledStage->output_dtype, output_dims));
    }

    std::optional<Tensor> bgrad_output = std::nullopt;
    if (compiledStage->bgrad_output_dtype.has_value()) {
        if (output_dims.size() != 2) {
            throw std::runtime_error("GEMM bias-gradient epilogue requires a rank-2 output matrix.");
        }
        const std::vector<uint64_t> bgrad_dims{output_dims[1]};
        if (preallocatedBgradOutput.has_value()) {
            bgrad_output = preallocatedBgradOutput.value();
            if (bgrad_output->getPlacement() != lhs.getPlacement()) {
                throw std::runtime_error("Preallocated GEMM bias-gradient output tensor placement does not match the input placement.");
            }
            if (bgrad_output->getDescriptor().getDataType() != compiledStage->bgrad_output_dtype.value()) {
                throw std::runtime_error("Preallocated GEMM bias-gradient output tensor dtype does not match the compiled dtype.");
            }
            if (bgrad_output->getDimensions() != bgrad_dims) {
                throw std::runtime_error("Preallocated GEMM bias-gradient output tensor dimensions are incompatible with the output shape.");
            }
        } else {
            bgrad_output = Tensor(lhs.getPlacement(), TensorDescriptor(compiledStage->bgrad_output_dtype.value(), bgrad_dims));
        }
    }

    std::unique_ptr<BuiltMatmul> built = StampedEquation::buildMatmul(compiledStage,
                                                                      lhs,
                                                                      rhs,
                                                                      std::optional<Tensor>(addend),
                                                                      output,
                                                                      lhs.getPlacement().getDeviceNum(),
                                                                      effective_epilogue_aux,
                                                                      bgrad_output);

    StageScratch workspace = allocateExpressionWorkspace(
        lhs.getPlacement(),
        built->workspace_bytes,
        "matmul",
        "lhs=" + lhs.getDescriptor().toString() + " rhs=" + rhs.getDescriptor().toString() +
            " output=" + output.getDescriptor().toString());

    std::optional<Tensor> alpha_device_scratch = std::nullopt;
    std::optional<Tensor> beta_device_scratch = std::nullopt;
    std::optional<Tensor> alpha_host_scratch = std::nullopt;
    std::optional<Tensor> beta_host_scratch = std::nullopt;
    const bool any_device_scale_scratch_required = optionalRuntimeInputIsTensorLike(alpha_input) ||
                                                  optionalRuntimeInputIsTensorLike(beta_input) ||
                                                  alpha_runtime_name.has_value() || beta_runtime_name.has_value();
    if (any_device_scale_scratch_required) {
        TensorDescriptor scalarDescriptor(DataType::FP32, {1});
        alpha_device_scratch = Tensor(lhs.getPlacement(), scalarDescriptor);
        beta_device_scratch = Tensor(lhs.getPlacement(), scalarDescriptor);
        const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
        alpha_host_scratch = Tensor(cpuPlacement, scalarDescriptor);
        beta_host_scratch = Tensor(cpuPlacement, scalarDescriptor);
    }

    return make_shared<StampedMatmul>(compiledStage,
                                      std::move(built),
                                      lhs,
                                      rhs,
                                      std::optional<Tensor>(addend),
                                      output,
                                      stream,
                                      workspace,
                                      alpha_input,
                                      beta_input,
                                      alpha_runtime_name,
                                      beta_runtime_name,
                                      alpha_device_scratch,
                                      beta_device_scratch,
                                      alpha_host_scratch,
                                      beta_host_scratch,
                                      effective_epilogue_aux,
                                      bgrad_output,
                                      rowPartitionOffsets,
                                      packedTailsPreparedExternally);
}

void FusedEquation::StampContext::stampMatmulStage(const CompiledExecutionStage& stage,
                                                   std::vector<RuntimeInputValue>& stageInputs,
                                                   std::vector<uint32_t>& dependency_stage_indices,
                                                   uint64_t stage_flops,
                                                   uint64_t logical_stage_bytes) {
    if (!stage.matmul) {
        throw std::runtime_error("Matmul/gemm stage missing compiled payload.");
    }
    if (stage.outputs.empty() || stage.outputs.size() > 2) {
        throw std::runtime_error("Matmul/gemm stage expects one matrix output and at most one bias-gradient output.");
    }
    const CompiledStageOutput& matrixStageOutput = stage.outputs[0];
    const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    std::optional<Tensor> preallocated = preallocatedForStageOutput(matrixStageOutput, output_dims);
    // A dense matmul writes its whole output on every run, unless it accumulates into it (beta on a MATMUL).
    // A packed-row one writes its bucket's rows: a temporary where only active rows are read (a
    // channel-mixing convolution's tap planes, between its GEMM and its fold).
    const bool dense_matmul = stage.matmul->ragged_offsets_input_slot == UINT32_MAX &&
                              stage.matmul->packed_row_binding == MatmulPackedRowBinding::None;
    if (!preallocated.has_value() && (dense_matmul || readByActiveRowsAlone(matrixStageOutput.value_id)) &&
        (stage.matmul->op != ExprOp::MATMUL ||
         (stage.matmul->beta == 0.0 && stage.matmul->beta_input_slot == UINT32_MAX))) {
        preallocated = planTemporaryForStageOutput(
            matrixStageOutput, stage.matmul->output_dtype, output_dims, pickStageOutputPlacement(stageInputs, values));
    }
    std::optional<Tensor> preallocated_bgrad = std::nullopt;
    std::vector<uint64_t> bgrad_output_dims;
    if (stage.outputs.size() > 1) {
        bgrad_output_dims = resolveOutputDimsForStageOutput(stage, 1, stageInputs);
        preallocated_bgrad = preallocatedForStageOutput(stage.outputs[1], bgrad_output_dims);
    }

    std::shared_ptr<StampedMatmul> stampedMatmul;
    std::optional<RuntimeInputValue> alpha_input = std::nullopt;
    std::optional<RuntimeInputValue> beta_input = std::nullopt;
    std::optional<std::string> alpha_runtime_name = std::nullopt;
    std::optional<std::string> beta_runtime_name = std::nullopt;
    std::optional<Tensor> epilogue_aux = std::nullopt;
    std::optional<Tensor> rowPartitionOffsets = std::nullopt;
    bool packedTailsPreparedExternally = false;
    if (stage.matmul->ragged_offsets_input_slot != UINT32_MAX) {
        if (stage.matmul->ragged_offsets_input_slot >= stageInputs.size()) {
            throw std::runtime_error("Matmul row-partition runtime input slot is out of range.");
        }
        rowPartitionOffsets = runtimeInputTensor(stageInputs[stage.matmul->ragged_offsets_input_slot]);
    }

    auto preparePackedMatmulTails = [&](const Tensor& lhsTensor, const Tensor& rhsTensor) {
        if (!rowPartitionOffsets.has_value() || stage.matmul->packed_row_binding == MatmulPackedRowBinding::None) {
            return;
        }
        const uint32_t offsets_value_id =
            stage.input_value_ids.at(stage.matmul->ragged_offsets_input_slot);
        const bool binds_lhs = stage.matmul->packed_row_binding == MatmulPackedRowBinding::RowsA ||
                               stage.matmul->packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB;
        const bool binds_rhs = stage.matmul->packed_row_binding == MatmulPackedRowBinding::RowsB ||
                               stage.matmul->packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB;
        if (binds_lhs) {
            ensurePackedTailSanitized(stage.input_value_ids.at(0),
                                      offsets_value_id,
                                      lhsTensor,
                                      rowPartitionOffsets.value(),
                                      stage.matmul->ragged_batch_size,
                                      stage.matmul->packed_row_capacity,
                                      dependency_stage_indices);
        }
        if (binds_rhs) {
            ensurePackedTailSanitized(stage.input_value_ids.at(1),
                                      offsets_value_id,
                                      rhsTensor,
                                      rowPartitionOffsets.value(),
                                      stage.matmul->ragged_batch_size,
                                      stage.matmul->packed_row_capacity,
                                      dependency_stage_indices);
        }
        packedTailsPreparedExternally = true;
        std::sort(dependency_stage_indices.begin(), dependency_stage_indices.end());
    };

    auto runtimeScalarNameForStageLocalSlot = [&](uint32_t local_slot) -> std::optional<std::string> {
        if (local_slot == UINT32_MAX) {
            return std::nullopt;
        }
        if (local_slot >= stage.input_value_ids.size()) {
            throw std::runtime_error("Matmul stage runtime scalar local slot is out of range.");
        }

        const uint32_t root_value_id = stage.input_value_ids[local_slot];
        if (root_value_id >= equation.root_inputs.size()) {
            return std::nullopt;
        }

        const NamedInput& root_input = equation.root_inputs[root_value_id];
        if (root_input.kind != NamedInput::Kind::RuntimeScalarFp32) {
            return std::nullopt;
        }

        return root_input.name;
    };

    if (stage.matmul->alpha_input_slot != UINT32_MAX) {
        if (stage.matmul->alpha_input_slot >= stageInputs.size()) {
            throw std::runtime_error("Matmul stage alpha runtime scalar slot is out of range.");
        }
        alpha_input = stageInputs[stage.matmul->alpha_input_slot];
        alpha_runtime_name = runtimeScalarNameForStageLocalSlot(stage.matmul->alpha_input_slot);
    }

    if (stage.matmul->beta_input_slot != UINT32_MAX) {
        if (stage.matmul->beta_input_slot >= stageInputs.size()) {
            throw std::runtime_error("Matmul stage beta runtime scalar slot is out of range.");
        }
        beta_input = stageInputs[stage.matmul->beta_input_slot];
        beta_runtime_name = runtimeScalarNameForStageLocalSlot(stage.matmul->beta_input_slot);
    }

    if (stage.matmul->epilogue_aux_input_slot != UINT32_MAX) {
        if (stage.matmul->epilogue_aux_input_slot >= stageInputs.size()) {
            throw std::runtime_error("Matmul stage backward epilogue aux input slot is out of range.");
        }
        epilogue_aux = runtimeInputTensor(stageInputs[stage.matmul->epilogue_aux_input_slot]);
    }

    if (stage.matmul->op == ExprOp::MATMUL) {
        if (stageInputs.size() < 2) {
            throw std::runtime_error("Matmul stage expects at least two inputs.");
        }
        // A plain, unpacked MATMUL reads strided operands in place (spans of their sources); every other
        // matmul receives dense tensors here (a span's dense copy; see stageInputTakesStridedSpan).
        const StridedSpan lhsOperand = runtimeInputStridedSpan(stageInputs[0]);
        const StridedSpan rhsOperand = runtimeInputStridedSpan(stageInputs[1]);
        if (stage.matmul->packed_row_binding != MatmulPackedRowBinding::None) {
            preparePackedMatmulTails(runtimeInputTensor(stageInputs[0]), runtimeInputTensor(stageInputs[1]));
        }

        // A MATMUL by column group is not a batched layout to plan: its operands are rank-2, and its one
        // stage takes its shape and its batch from its groups (StampedEquation::buildMatmul).
        const bool plain_groupable_matmul =
            stage.matmul->epilogue == MatmulEpilogue::Default &&
            stage.matmul->backward_epilogue == MatmulBackwardEpilogue::Default &&
            !stage.matmul->bgrad_output_dtype.has_value() && stage.matmul->column_groups == 1;
        if (plain_groupable_matmul) {
            Tensor fullOutput;
            if (preallocated.has_value()) {
                fullOutput = preallocated.value();
                if (fullOutput.getPlacement() != lhsOperand.getPlacement()) {
                    throw std::runtime_error(
                        "Preallocated grouped matmul output tensor placement does not match the input placement.");
                }
                if (fullOutput.getDataType() != stage.matmul->output_dtype) {
                    throw std::runtime_error(
                        "Preallocated grouped matmul output tensor dtype does not match the compiled output dtype.");
                }
                if (fullOutput.getDimensions() != output_dims) {
                    throw std::runtime_error(
                        "Preallocated grouped matmul output tensor dimensions are incompatible with the matmul output shape.");
                }
            } else {
                fullOutput =
                    Tensor(lhsOperand.getPlacement(), TensorDescriptor(stage.matmul->output_dtype, output_dims));
            }

            const BatchedMatmulLayoutPlan layoutPlan =
                planBatchedMatmulLayout(lhsOperand,
                                       rhsOperand,
                                       fullOutput,
                                       stage.matmul->transpose_lhs,
                                       stage.matmul->transpose_rhs);
            if (!layoutPlan.canLowerWithoutMaterialization()) {
                throw std::runtime_error(
                    "Expression MATMUL layout cannot be consumed directly by cuBLASLt without "
                    "materialization/postprocessing. Grouped MATMUL lowering does not materialize operands.");
            }

            // A row by a column (M = N = 1) is one dot product per batch entry: Thor's kernel
            // (BatchedDot.h) reads the operands at the device's rate, where cuBLASLt does not. Few dots stay
            // on cuBLASLt, as do scaled-by-runtime-scalar, accumulating and packed-row matmuls.
            if (!alpha_input.has_value() && !beta_input.has_value() && stage.matmul->beta == 0.0 &&
                stage.matmul->packed_row_binding == MatmulPackedRowBinding::None &&
                !rowPartitionOffsets.has_value() && stage.matmul->compute_dtype == DataType::FP32) {
                if (const std::optional<BatchedDotPlan> dotPlan =
                        planBatchedDot(layoutPlan, lhsOperand, rhsOperand, fullOutput, stage.matmul->alpha)) {
                    auto stampedDot = std::make_shared<StampedBatchedDot>(
                        *dotPlan, lhsOperand, rhsOperand, fullOutput, stream);
                    values[matrixStageOutput.value_id] = fullOutput;
                    producer_stage_by_value_id[matrixStageOutput.value_id] =
                        static_cast<uint32_t>(stampedStages.size());
                    stampedStages.emplace_back(
                        stampedDot, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
                    return;
                }
            }

            if (!layoutPlan.grouping.isSingleStridedBatch()) {
                const std::vector<MatmulBatchGroup> groups = materializeBatchedMatmulGroups(layoutPlan);
                if (groups.empty()) {
                    throw std::runtime_error("Grouped MATMUL planner returned no execution groups.");
                }
                if (stage_flops % groups.size() != 0) {
                    throw std::runtime_error("Grouped MATMUL FLOP accounting does not divide evenly across groups.");
                }
                const uint64_t group_flops = stage_flops / groups.size();

                std::vector<uint32_t> group_stage_indices;
                group_stage_indices.reserve(groups.size());
                for (const MatmulBatchGroup& group : groups) {
                    // Each group reads and writes spans of the whole operands, addressed with the group's
                    // own [batch, rows, cols] layout: no view and no copy.
                    std::shared_ptr<StampedMatmul> groupMatmul =
                        equation.stampMatmul(stage.matmul,
                                    lhsOperand,
                                    rhsOperand,
                                    std::optional<Tensor>(fullOutput),
                                    stream,
                                    alpha_input,
                                    beta_input,
                                    alpha_runtime_name,
                                    beta_runtime_name,
                                    epilogue_aux,
                                    std::nullopt,
                                    rowPartitionOffsets,
                                    packedTailsPreparedExternally,
                                    matmulGroupOperands(lhsOperand, rhsOperand, fullOutput, group));
                    if (!(groupMatmul->getOutputTensor() == fullOutput)) {
                        throw std::runtime_error("Grouped MATMUL group did not write into the planned output tensor.");
                    }

                    const uint32_t group_stage_idx = static_cast<uint32_t>(stampedStages.size());
                    group_stage_indices.push_back(group_stage_idx);
                    stampedStages.emplace_back(groupMatmul, dependency_stage_indices, group_flops);
                }

                const uint32_t barrier_stage_idx = static_cast<uint32_t>(stampedStages.size());
                stampedStages.emplace_back(StampedExecutionStage::dependencyBarrier(
                    lhsOperand.getPlacement().getDeviceNum(),
                    std::move(group_stage_indices),
                    logical_stage_bytes));

                values[matrixStageOutput.value_id] = fullOutput;
                producer_stage_by_value_id[matrixStageOutput.value_id] = barrier_stage_idx;
                return;
            }
        }

        stampedMatmul = equation.stampMatmul(stage.matmul,
                                    lhsOperand,
                                    rhsOperand,
                                    preallocated,
                                    stream,
                                    alpha_input,
                                    beta_input,
                                    alpha_runtime_name,
                                    beta_runtime_name,
                                    epilogue_aux,
                                    preallocated_bgrad,
                                    rowPartitionOffsets,
                                    packedTailsPreparedExternally);
    } else {
        if (stageInputs.size() < 3) {
            throw std::runtime_error("GEMM stage expects at least three inputs.");
        }
        Tensor lhsTensor = runtimeInputTensor(stageInputs[0]);
        Tensor rhsTensor = runtimeInputTensor(stageInputs[1]);
        Tensor addendTensor = runtimeInputTensor(stageInputs[2]);
        preparePackedMatmulTails(lhsTensor, rhsTensor);
        stampedMatmul = equation.stampMatmul(stage.matmul,
                                    lhsTensor,
                                    rhsTensor,
                                    addendTensor,
                                    preallocated,
                                    stream,
                                    alpha_input,
                                    beta_input,
                                    alpha_runtime_name,
                                    beta_runtime_name,
                                    epilogue_aux,
                                    preallocated_bgrad,
                                    rowPartitionOffsets,
                                    packedTailsPreparedExternally);
    }
    Tensor outputTensor = stampedMatmul->getOutputTensor();
    if (outputTensor.getDimensions() != output_dims) {
        throw std::runtime_error("Stamped matmul/gemm output tensor dimensions are incompatible with the staged output shape.");
    }
    values[matrixStageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[matrixStageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());

    auto retained_aux_it = retained_forward_epilogue_aux_node_by_value_id.find(matrixStageOutput.value_id);
    if (retained_aux_it != retained_forward_epilogue_aux_node_by_value_id.end()) {
        std::optional<Tensor> auxTensor = stampedMatmul->getEpilogueAuxTensor();
        if (!auxTensor.has_value() || !stage.matmul->forward_epilogue_aux ||
            stage.matmul->epilogue != MatmulEpilogue::Gelu) {
            throw std::runtime_error(
                "Expected a fused forward GELU matmul auxiliary tensor, but the stamped producer did not provide one.");
        }
        auto [existing_it, inserted] =
            retained_forward_epilogue_aux_values.emplace(retained_aux_it->second, auxTensor.value());
        if (!inserted && !(existing_it->second == auxTensor.value())) {
            throw std::runtime_error(
                "One retained forward GELU auxiliary node resolved to multiple physical tensors.");
        }
    }

    if (stage.outputs.size() > 1) {
        std::optional<Tensor> bgradTensor = stampedMatmul->getBiasGradientTensor();
        if (!bgradTensor.has_value()) {
            throw std::runtime_error("Matmul stage expected a fused bias-gradient output but none was stamped.");
        }
        if (bgradTensor->getDimensions() != bgrad_output_dims) {
            throw std::runtime_error("Stamped matmul/gemm bias-gradient tensor dimensions are incompatible with the staged output shape.");
        }
        values[stage.outputs[1].value_id] = bgradTensor.value();
        producer_stage_by_value_id[stage.outputs[1].value_id] = static_cast<uint32_t>(stampedStages.size());
    }

    stampedStages.emplace_back(stampedMatmul, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledMatmul::stampStage(StageStampRequest& request) const {
    request.context.stampMatmulStage(request.stage,
                                     request.stage_inputs,
                                     request.dependency_stage_indices,
                                     request.stage_flops,
                                     request.logical_stage_bytes);
}

void CompiledMatmul::addStageParameterFans(StageParameterFanContext& context) const {
    const CompiledExecutionStage& stage = context.stage;
    const std::vector<std::vector<uint64_t>>& stage_input_dims = context.stage_input_dims;
    addMatmulParameterFanOverrides(stage, stage_input_dims, context.root_input_name_by_slot, context.parameter_names, context.result);
    if (op == ExprOp::MATMUL && !transpose_lhs && !transpose_rhs && stage_input_dims.size() >= 2 &&
        stage_input_dims[0].size() == 2 && stage_input_dims[1].size() == 2 && !stage.outputs.empty()) {
        context.gemm_by_output_value[stage.outputs[0].value_id] = FoldPlanesGemm{
            .filter_value_id = stage.input_value_ids[1],
            .input_channels = stage_input_dims[1][0],
            .tap_columns = stage_input_dims[1][1],
        };
    }
}

shared_ptr<CompiledMatmul> EquationCompiler::compileMatmul(const PhysicalExpression& expr,
                                                           const std::vector<CompiledStageOutput>& outputs) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Matmul stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isMatmulOp(node.op)) {
        throw std::runtime_error("Matmul stage output node is not a supported matmul/gemm op.");
    }

    const uint32_t min_expected_inputs = node.op == ExprOp::MATMUL ? 2u : 3u;
    if (expr.numInputs() < min_expected_inputs) {
        throw std::runtime_error("Matmul stage must have at least " + std::to_string(min_expected_inputs) + " inputs.");
    }

    auto validate_local_input = [&](uint32_t local_idx, const char* label) -> const ExprNode& {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Matmul stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT) {
            throw std::runtime_error(std::string("Matmul stage ") + label + " input must be a local INPUT node.");
        }
        if (!input_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error(std::string("Matmul stage ") + label + " input missing resolved input_tensor_dtype.");
        }
        return input_node;
    };

    auto resolve_dynamic_scale_input_slot = [&](uint32_t local_idx, const char* label, double& scale_fp) -> uint32_t {
        if (local_idx == UINT32_MAX) {
            return UINT32_MAX;
        }
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Matmul stage ") + label + " scale node index is out of range.");
        }
        const ExprNode& scale_node = expr.nodes[local_idx];
        if (scale_node.op == ExprOp::SCALAR_FP) {
            scale_fp *= scale_node.scalar_fp;
            return UINT32_MAX;
        }
        if (scale_node.op != ExprOp::INPUT && scale_node.op != ExprOp::RUNTIME_SCALAR && scale_node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            throw std::runtime_error(std::string("Matmul stage ") + label +
                                     " dynamic scale must be a local INPUT, RUNTIME_SCALAR, TENSOR_RUNTIME_SCALAR, or SCALAR_FP node.");
        }
        if (scale_node.input_slot >= expr.inputs.size()) {
            throw std::runtime_error(std::string("Matmul stage ") + label + " dynamic scale input slot is out of range.");
        }
        return scale_node.input_slot;
    };

    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || (node.op == ExprOp::GEMM && node.aux == UINT32_MAX)) {
        throw std::runtime_error("Matmul/gemm node is missing required input(s).");
    }

    const ExprNode& lhs_input = validate_local_input(node.lhs, "lhs");
    const ExprNode& rhs_input = validate_local_input(node.rhs, "rhs");
    const ExprNode* aux_input = nullptr;
    if (node.op == ExprOp::GEMM) {
        aux_input = &validate_local_input(node.aux, "aux");
    }

    uint32_t epilogue_aux_input_slot = UINT32_MAX;
    std::optional<DataType> epilogue_aux_dtype = std::nullopt;
    if (node.matmul_backward_epilogue != MatmulBackwardEpilogue::Default) {
        if (node.matmul_epilogue_aux == UINT32_MAX) {
            throw std::runtime_error("Matmul backward epilogue requires an aux input node.");
        }
        const ExprNode& epilogue_aux_input = validate_local_input(node.matmul_epilogue_aux, "backward epilogue aux");
        epilogue_aux_input_slot = epilogue_aux_input.input_slot;
        epilogue_aux_dtype = epilogue_aux_input.input_tensor_dtype.value();
    }

    std::optional<DataType> bgrad_output_dtype = std::nullopt;
    for (const CompiledStageOutput& output : outputs) {
        if (output.local_node_idx == UINT32_MAX || output.local_node_idx == expr.output_node) {
            continue;
        }
        if (output.local_node_idx >= expr.nodes.size()) {
            throw std::runtime_error("Matmul stage output local node index is out of range.");
        }
        const ExprNode& output_node = expr.nodes.at(output.local_node_idx);
        if (output_node.op != ExprOp::REDUCE_SUM || output_node.lhs != expr.output_node || output_node.reduction_axes.size() != 1 ||
            output_node.reduction_axes[0] != 0 || output_node.squeeze_axes.size() != 1 || output_node.squeeze_axes[0] != 0) {
            throw std::runtime_error("Matmul stage secondary output must be a reduce_sum(axis=0) bias-gradient output.");
        }
        if (!output_node.output_dtype.has_value()) {
            throw std::runtime_error("Matmul stage bias-gradient output missing resolved output_dtype.");
        }
        if (bgrad_output_dtype.has_value() && bgrad_output_dtype.value() != output_node.output_dtype.value()) {
            throw std::runtime_error("Matmul stage has incompatible bias-gradient output dtypes.");
        }
        bgrad_output_dtype = output_node.output_dtype.value();
    }

    if (bgrad_output_dtype.has_value() && node.matmul_backward_epilogue == MatmulBackwardEpilogue::Default) {
        throw std::runtime_error("Matmul stage bias-gradient output requires a backward epilogue matmul plan.");
    }

    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Matmul/gemm node missing resolved output_dtype.");
    }

    std::vector<DataType> input_dtypes;
    input_dtypes.push_back(lhs_input.input_tensor_dtype.value());
    input_dtypes.push_back(rhs_input.input_tensor_dtype.value());
    if (aux_input != nullptr) {
        input_dtypes.push_back(aux_input->input_tensor_dtype.value());
    }

    const DataType logical_input_dtype = promoteTensorValueDTypes(input_dtypes);
    const DataType supported_input_dtype = toSupportedInputDType(node.op, logical_input_dtype);
    const DataType supported_lhs_dtype = toSupportedInputDType(node.op, lhs_input.input_tensor_dtype.value());
    const DataType supported_rhs_dtype = toSupportedInputDType(node.op, rhs_input.input_tensor_dtype.value());
    const DataType raw_supported_aux_dtype =
        aux_input != nullptr ? toSupportedInputDType(node.op, aux_input->input_tensor_dtype.value()) : node.output_dtype.value();

    auto is_fp8_dtype = [](DataType dtype) { return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2; };
    auto supports_fp8_matmul_plan = [&](DataType lhs_dtype, DataType rhs_dtype, DataType aux_dtype, DataType output_dtype) {
        if (!is_fp8_dtype(lhs_dtype) || !is_fp8_dtype(rhs_dtype)) {
            return false;
        }
        if (lhs_dtype == DataType::FP8_E5M2 && rhs_dtype == DataType::FP8_E5M2) {
            return false;
        }
        if (aux_dtype == DataType::FP32) {
            return output_dtype == DataType::FP32;
        }
        if (aux_dtype == DataType::BF16 || aux_dtype == DataType::FP16) {
            if (output_dtype == aux_dtype || output_dtype == DataType::FP8_E4M3) {
                return true;
            }
            if (output_dtype == DataType::FP8_E5M2) {
                return lhs_dtype != DataType::FP8_E4M3 || rhs_dtype != DataType::FP8_E4M3;
            }
        }
        return false;
    };
    auto supports_regular_matmul_plan = [](DataType lhs_dtype, DataType rhs_dtype, DataType output_dtype) {
        if (lhs_dtype != rhs_dtype) {
            return false;
        }
        if (lhs_dtype == DataType::FP32) {
            return output_dtype == DataType::FP32;
        }
        if (lhs_dtype == DataType::FP16 || lhs_dtype == DataType::BF16) {
            return output_dtype == lhs_dtype || output_dtype == DataType::FP32;
        }
        return false;
    };

    auto describe_stage_input = [&](const ExprNode& input_node, const char* role) {
        std::ostringstream out;
        out << role << "={";
        if (input_node.input_slot < expr.inputs.size()) {
            out << "name='" << expr.inputs[input_node.input_slot].name << "',slot=" << input_node.input_slot;
        } else {
            out << "name='<invalid>',slot=" << input_node.input_slot;
        }
        out << ",storage=" << TensorDescriptor::getElementTypeName(input_node.input_tensor_dtype.value());
        if (input_node.output_dtype.has_value()) {
            out << ",logical=" << TensorDescriptor::getElementTypeName(input_node.output_dtype.value());
        }
        if (input_node.compute_dtype.has_value()) {
            out << ",compute=" << TensorDescriptor::getElementTypeName(input_node.compute_dtype.value());
        }
        out << "}";
        return out.str();
    };

    auto output_names = [&]() {
        std::ostringstream out;
        out << "[";
        for (size_t i = 0; i < outputs.size(); ++i) {
            if (i != 0) {
                out << ",";
            }
            out << "'" << outputs[i].name << "'";
        }
        out << "]";
        return out.str();
    };

    DataType compiled_lhs_dtype = supported_lhs_dtype;
    DataType compiled_rhs_dtype = supported_rhs_dtype;
    DataType compiled_aux_dtype = node.output_dtype.value();

    if (supports_fp8_matmul_plan(supported_lhs_dtype, supported_rhs_dtype, raw_supported_aux_dtype, node.output_dtype.value())) {
        compiled_aux_dtype = raw_supported_aux_dtype;
    } else if (!supports_regular_matmul_plan(supported_lhs_dtype, supported_rhs_dtype, node.output_dtype.value())) {
        throw std::runtime_error(
            "Matmul requested an unsupported operand/output dtype combination and Thor will not implicitly convert matrix "
            "operands. Add an explicit expression conversion or choose a directly supported plan. op=" + opName(node.op) +
            ", stage_outputs=" + output_names() + ", " + describe_stage_input(lhs_input, "lhs") + ", " +
            describe_stage_input(rhs_input, "rhs") + ", output=" +
            TensorDescriptor::getElementTypeName(node.output_dtype.value()) + ", compute=" +
            (node.compute_dtype.has_value() ? TensorDescriptor::getElementTypeName(node.compute_dtype.value()) : std::string("<unset>")) +
            ", transpose_lhs=" + std::string(node.transpose_lhs ? "true" : "false") + ", transpose_rhs=" +
            std::string(node.transpose_rhs ? "true" : "false") + ".");
    }

    double alpha_scale = node.alpha_fp;
    double beta_scale = node.beta_fp;
    const uint32_t alpha_input_slot = resolve_dynamic_scale_input_slot(node.alpha_node, "alpha", alpha_scale);
    const uint32_t beta_input_slot = resolve_dynamic_scale_input_slot(node.beta_node, "beta", beta_scale);

    if (node.matmul_packed_row_binding != MatmulPackedRowBinding::None) {
        if (node.matmul_packed_row_capacity == 0 || node.ragged_runtime_offsets_input_slot == UINT32_MAX ||
            node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values != node.matmul_packed_row_capacity) {
            throw std::runtime_error("Packed MATMUL stage is missing its explicit row-partition runtime binding.");
        }
        if (node.ragged_runtime_offsets_input_slot >= expr.inputs.size()) {
            throw std::runtime_error("Packed MATMUL row-partition input slot is out of range.");
        }
        bool found_partition_carrier_input = false;
        for (const ExprNode& candidate : expr.nodes) {
            if (candidate.op == ExprOp::INPUT && candidate.input_slot == node.ragged_runtime_offsets_input_slot) {
                if (!candidate.input_tensor_dtype.has_value()) {
                    throw std::runtime_error("Packed MATMUL row-partition host carrier is missing its resolved dtype.");
                }
                found_partition_carrier_input = true;
                break;
            }
        }
        if (!found_partition_carrier_input) {
            throw std::runtime_error("Packed MATMUL row-partition input slot does not reference a local INPUT node.");
        }
    } else if (node.ragged_runtime_offsets_input_slot != UINT32_MAX) {
        throw std::runtime_error("Dense MATMUL stage unexpectedly carries a row-partition runtime binding.");
    }

    return make_shared<CompiledMatmul>(node.op,
                                       node.transpose_lhs,
                                       node.transpose_rhs,
                                       node.transpose_aux,
                                       alpha_scale,
                                       beta_scale,
                                       alpha_input_slot,
                                       beta_input_slot,
                                       supported_input_dtype,
                                       compiled_lhs_dtype,
                                       compiled_rhs_dtype,
                                       compiled_aux_dtype,
                                       node.output_dtype.value(),
                                       node.compute_dtype,
                                       node.matmul_epilogue,
                                       node.matmul_backward_epilogue,
                                       epilogue_aux_input_slot,
                                       node.matmul_packed_row_binding,
                                       node.matmul_packed_row_capacity,
                                       node.ragged_runtime_offsets_input_slot,
                                       node.ragged_runtime_batch_size,
                                       epilogue_aux_dtype,
                                       bgrad_output_dtype,
                                       node.matmul_forward_epilogue_aux,
                                       node.matmul_column_groups);
}

}  // namespace ThorImplementation
