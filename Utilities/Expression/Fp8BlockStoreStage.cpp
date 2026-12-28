#include "Utilities/Expression/Fp8BlockStoreStage.h"

#include <algorithm>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>

#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/DirectConvSourceText.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/Fp16TensorScale.h"
#include "Utilities/Expression/Fp16TensorStoreStage.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StageFusion.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/RaggedMatmulCapacityBuckets.h"

namespace ThorImplementation {

namespace {

bool isFp8ElementDType(DataType dtype) { return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2; }
bool isValueDType(DataType dtype) { return dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16; }

void replaceAll(std::string& text, const std::string& from, const std::string& to) {
    for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) text.replace(at, from.size(), to);
}

std::string inputPlaceholder(size_t k) { return "{in" + std::to_string(k) + "}"; }

// What an input of the producer is to the kernel, by its dims: the value quantized (of rank 2 or more, its matrix its
// leading dimensions together by its last: fp8BlockMatrixDimensions), or a row of it ([columns], or ones and then the
// columns).
enum class InputRole { MATRIX, ROW };

bool isRowOf(const std::vector<uint64_t>& dims, uint64_t columns) {
    return !dims.empty() && dims.back() == columns && std::all_of(dims.begin(), dims.end() - 1, [](uint64_t d) { return d == 1; });
}

InputRole roleOf(const std::vector<uint64_t>& dims, const std::vector<uint64_t>& matrix) {
    if (dims.size() >= 2 && fp8BlockMatrixDimensions(dims) == matrix) return InputRole::MATRIX;
    if (isRowOf(dims, matrix[1])) return InputRole::ROW;
    throw std::runtime_error("The FP8 block store computes its matrix from the value's [..., columns] and rows of it ([columns] or "
                             "[1, ..., columns]); an input of its producer has other dims.");
}

// The nodes `root` reads, itself included.
std::vector<bool> reachedFrom(const PhysicalExpression& expr, uint32_t root) {
    std::vector<bool> reached(expr.nodes.size(), false);
    if (root >= expr.nodes.size()) return reached;
    reached[root] = true;
    for (int64_t i = root; i >= 0; --i) {
        if (!reached[static_cast<size_t>(i)]) continue;
        const ExprNode& node = expr.nodes[static_cast<size_t>(i)];
        for (const uint32_t parent : {node.lhs, node.rhs, node.aux}) {
            if (parent != UINT32_MAX && parent < static_cast<uint32_t>(i)) reached[parent] = true;
        }
    }
    return reached;
}

// The kernel's spec for a store of these inputs, and where each input goes: z, a channel operand {eN}, or a value
// operand {vN}. pitch(k): the elements between input k's rows, where it is rows at a pitch, each dense
// (Fp8BlockStoreKernel::rowPitch). Throws where an input that is read by rows is not.
struct Placement {
    Fp8BlockStore::Spec spec;
    std::optional<size_t> z;             // the input that is z; none with windows
    std::vector<size_t> channel_inputs;  // operand N's input
    std::vector<size_t> value_inputs;
    uint64_t rows = 0;
};

Placement placementOf(const CompiledFp8BlockStore& store,
                      const std::vector<std::vector<uint64_t>>& input_dims,
                      const std::function<std::optional<uint64_t>(size_t)>& pitch) {
    Placement placement;
    const std::vector<uint64_t> matrix = store.matrixDims(input_dims);
    placement.rows = matrix[0];
    Fp8BlockStore::Spec& spec = placement.spec;
    spec.columns = matrix[1];
    spec.along_rows = store.along_rows;
    spec.along_columns = store.along_columns;
    spec.values = store.values_dtype;
    const auto pitchOf = [&](size_t k, uint64_t dense) {
        const std::optional<uint64_t> found = pitch(k);
        if (!found.has_value()) throw std::runtime_error("The FP8 block store reads rows at a pitch, each dense.");
        return found.value() == dense ? 0 : found.value();
    };
    std::vector<std::string> statements = store.producer_statements;
    std::string result = store.producer_result;
    if (!store.windows.empty()) {
        // Every input is a value operand, at its pitch; each window's epilogue reads input k as {vk}. No z.
        spec.input_dtype = store.input_dtypes.front();
        spec.windows = store.windows;
        const uint64_t width = store.windows.front().width;
        for (size_t k = 0; k < input_dims.size(); ++k) {
            placement.value_inputs.push_back(k);
            spec.epilogue.value_operands.push_back(store.input_dtypes[k]);
            spec.value_operand_pitches.push_back(pitchOf(k, width));
            for (Fp8BlockStore::Window& window : spec.windows) {
                for (std::string& statement : window.statements) replaceAll(statement, inputPlaceholder(k), "{v" + std::to_string(k) + "}");
                replaceAll(window.result, inputPlaceholder(k), "{v" + std::to_string(k) + "}");
            }
        }
        return placement;
    }
    // The first matrix-shaped input is z, the others value operands, the rows of it channel operands. z and the value
    // operands are read at their pitch (rows of a wider tensor: a GLU's halves), a dense one at its columns.
    for (size_t k = 0; k < input_dims.size(); ++k) {
        std::string placed;
        if (roleOf(input_dims[k], matrix) == InputRole::MATRIX && !placement.z.has_value()) {
            placement.z = k;
            spec.input_dtype = store.input_dtypes[k];
            spec.z_pitch = pitchOf(k, spec.columns);
            placed = "{acc}";
        } else if (roleOf(input_dims[k], matrix) == InputRole::MATRIX) {
            placed = "{v" + std::to_string(placement.value_inputs.size()) + "}";
            placement.value_inputs.push_back(k);
            spec.epilogue.value_operands.push_back(store.input_dtypes[k]);
            spec.value_operand_pitches.push_back(pitchOf(k, spec.columns));
        } else {
            placed = "{e" + std::to_string(placement.channel_inputs.size()) + "}";
            placement.channel_inputs.push_back(k);
            spec.epilogue.channel_operands.push_back(store.input_dtypes[k]);
        }
        for (std::string& statement : statements) replaceAll(statement, inputPlaceholder(k), placed);
        replaceAll(result, inputPlaceholder(k), placed);
    }
    spec.epilogue.statements = std::move(statements);
    spec.epilogue.result = std::move(result);
    return placement;
}

}  // namespace

std::vector<Fp8BlockStoreWindowOf> fp8BlockStoreWindowsOf(const PhysicalExpression& expr, uint32_t root) {
    std::vector<Fp8BlockStoreWindowOf> windows;
    if (root >= expr.nodes.size()) return {};
    // The scatters under the sum.
    std::vector<uint32_t> pending = {root};
    std::vector<uint32_t> scatters;
    while (!pending.empty()) {
        const uint32_t at = pending.back();
        pending.pop_back();
        if (at >= expr.nodes.size()) return {};
        const ExprNode& node = expr.nodes[at];
        if (node.op == ExprOp::ADD && node.rhs != UINT32_MAX) {
            pending.push_back(node.lhs);
            pending.push_back(node.rhs);
        } else if (node.op == ExprOp::STRIDED_VIEW_BACKWARD) {
            scatters.push_back(at);
        } else {
            return {};
        }
    }
    for (const uint32_t at : scatters) {
        const ExprNode& scatter = expr.nodes[at];
        const std::vector<uint64_t>& value = scatter.fill_dims;
        const std::vector<uint64_t>& view = scatter.view_dims;
        const size_t rank = value.size();
        if (rank < 2 || view.size() != rank || scatter.view_strides.size() != rank || scatter.lhs >= at) return {};
        // A column window: the value's leading dims, its own strides, its first element in the first row.
        uint64_t stride = 1;
        for (size_t axis = rank; axis-- > 0;) {
            if (scatter.view_strides[axis] != stride || (axis + 1 < rank && view[axis] != value[axis])) return {};
            stride *= value[axis];
        }
        const uint64_t begin = scatter.view_element_offset;
        const uint64_t width = view.back();
        if (width == 0 || begin + width > value.back() || begin % Fp8BlockStore::kTile != 0 || width % Fp8BlockStore::kTile != 0) return {};
        // What it scatters is pointwise, of the stage's inputs and constants.
        const std::vector<bool> reached = reachedFrom(expr, scatter.lhs);
        for (size_t i = 0; i < reached.size(); ++i) {
            if (reached[i] && !isDirectKernelEpilogueOp(expr.nodes[i].op)) return {};
        }
        windows.push_back({at, begin, width, value.back()});
    }
    std::sort(windows.begin(), windows.end(), [](const auto& a, const auto& b) { return a.begin < b.begin; });
    for (size_t w = 0; w < windows.size(); ++w) {
        const ExprNode& scatter = expr.nodes[windows[w].scatter];
        if (scatter.fill_dims != expr.nodes[windows.front().scatter].fill_dims || windows[w].width != windows.front().width ||
            (w > 0 && windows[w - 1].begin + windows[w - 1].width > windows[w].begin)) {
            return {};
        }
    }
    return windows;
}

std::vector<uint64_t> CompiledFp8BlockStore::valueDims(const std::vector<std::vector<uint64_t>>& input_dims) const {
    if (input_dims.size() != input_dtypes.size() || input_dims.empty()) {
        throw std::runtime_error("An FP8 block store stage reads " + std::to_string(input_dtypes.size()) + " inputs.");
    }
    if (!windows.empty()) {
        // Every input is [..., width] of the value's leading dims.
        const std::vector<uint64_t>& first = input_dims.front();
        for (const std::vector<uint64_t>& dims : input_dims) {
            if (dims.size() < 2 || dims != first || dims.back() != windows.front().width) {
                throw std::runtime_error("The FP8 block store's windows read inputs of the windows' width and the value's rows.");
            }
        }
        std::vector<uint64_t> value(first.begin(), first.end() - 1);
        value.push_back(window_value_columns);
        return value;
    }
    // The value's dims are its producer's largest operand's: every other operand is it or a row of it.
    std::vector<uint64_t> value;
    uint64_t rows = 0;
    for (const std::vector<uint64_t>& dims : input_dims) {
        if (dims.size() < 2) continue;
        const std::vector<uint64_t> matrix = fp8BlockMatrixDimensions(dims);
        if (value.empty() || matrix[0] > rows) {
            value = dims;
            rows = matrix[0];
        }
    }
    if (value.size() < 2 || numelFromDims(value) == 0) {
        throw std::runtime_error("The FP8 block store quantizes a non-empty value of rank 2 or more ([..., columns]).");
    }
    const std::vector<uint64_t> matrix = fp8BlockMatrixDimensions(value);
    for (const std::vector<uint64_t>& dims : input_dims) {
        if (roleOf(dims, matrix) == InputRole::MATRIX && dims != value) {
            throw std::runtime_error("The FP8 block store's producer reads values of two shapes.");
        }
    }
    return value;
}

std::vector<uint64_t> CompiledFp8BlockStore::matrixDims(const std::vector<std::vector<uint64_t>>& input_dims) const {
    return fp8BlockMatrixDimensions(valueDims(input_dims));
}

std::vector<std::vector<uint64_t>> CompiledFp8BlockStore::valueInputDims(const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    if (stage_input_dims.size() != input_dtypes.size() + (packed() ? 1u : 0u)) {
        throw std::runtime_error("An FP8 block store stage reads " + std::to_string(input_dtypes.size()) + " values" +
                                 (packed() ? " and its row partition's offsets." : "."));
    }
    return std::vector<std::vector<uint64_t>>(stage_input_dims.begin(), stage_input_dims.begin() + input_dtypes.size());
}

bool CompiledFp8BlockStore::stageInputTakesStridedSpan(const CompiledExecutionStage& stage, size_t input_idx, const StridedSpan& span) const {
    (void)stage;
    // Rows at a pitch, each dense, from 16 bytes: the kernel reads them where they are (a GLU's halves). Any other
    // span is read as its dense copy; so is a packed store's matrix (its tail is zeroed in place) and its offsets, and
    // the matrix of a tensor-scaled FP16 copy.
    if (packed() || tensorScaledFp16()) return false;
    (void)input_idx;
    const std::optional<uint64_t> pitch = Fp8BlockStoreKernel::rowPitch(span);
    return span.isInitialized() && pitch.has_value() && (pitch.value() * DirectConvText::elementBytes(span.getDataType())) % 16 == 0 &&
           span.alignmentBytes(16) >= 16;
}

DataType CompiledFp8BlockStore::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    if (values_output == output_idx) return values_dtype.value();
    const ExprOp route = route_ops.at(output_idx);
    if (isFp8BlockScalesRouteOp(route)) return tensorScaledFp16() ? DataType::UINT32 : DataType::UINT8;
    return isFp8BlockAlongRowsRouteOp(route) ? along_rows.value() : along_columns.value();
}

void CompiledFp8BlockStore::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.input_value_ids.size() != input_dtypes.size() + (packed() ? 1u : 0u) || stage.outputs.empty() ||
        stage.outputs.size() != route_ops.size()) {
        throw std::runtime_error("An FP8 block store stage reads its matrix (or its producer's inputs) and writes its routes.");
    }
}

std::vector<uint64_t> CompiledFp8BlockStore::stageOutputDims(const CompiledExecutionStage& stage,
                                                             size_t output_idx,
                                                             const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    const std::vector<std::vector<uint64_t>> value_dims = valueInputDims(stage_input_dims);
    const std::vector<uint64_t> matrix = matrixDims(value_dims);
    if (values_output == output_idx) return valueDims(value_dims);  // the value itself, in its own dims
    const ExprOp route = route_ops.at(output_idx);
    if (!isFp8BlockScalesRouteOp(route)) return matrix;
    if (tensorScaledFp16()) return {Fp16TensorScale::kScaleElements};
    Fp8BlockStore::Spec spec;
    spec.columns = matrix[1];
    return {isFp8BlockAlongRowsRouteOp(route) ? Fp8BlockStore::alongRowsScaleBytes(spec, matrix[0])
                                              : Fp8BlockStore::alongColumnsScaleBytes(spec, matrix[0])};
}

// Per copy and element: its block's amax, the scaling and the conversion; and the producer's statements once an element.
uint64_t CompiledFp8BlockStore::stageFlops(const CompiledExecutionStage& stage,
                                           const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    const uint64_t copies = (along_rows.has_value() ? 1u : 0u) + (along_columns.has_value() ? 1u : 0u);
    uint64_t statements = producer_statements.size();
    for (const Fp8BlockStore::Window& window : windows) statements = std::max<uint64_t>(statements, window.statements.size() + 1);
    return (2 * copies + statements) * numelFromDims(matrixDims(valueInputDims(stage_input_dims)));
}

StampedFp8BlockStore::StampedFp8BlockStore(std::shared_ptr<CompiledFp8BlockStore> compiled,
                                           std::vector<StridedSpan> inputs,
                                           std::vector<Tensor> outputs,
                                           const Stream& stream,
                                           std::optional<Tensor> row_partition_offsets)
    : compiled_fp8_block_store(std::move(compiled)),
      inputs(std::move(inputs)),
      outputs(std::move(outputs)),
      stream(stream),
      row_partition_offsets(std::move(row_partition_offsets)) {
    if (!compiled_fp8_block_store) {
        throw std::runtime_error("StampedFp8BlockStore requires a compiled descriptor.");
    }
    const CompiledFp8BlockStore& compiled_store = *compiled_fp8_block_store;
    if (compiled_store.packed() != this->row_partition_offsets.has_value()) {
        throw std::runtime_error("A packed-row FP8 block store is stamped with its row partition's offsets, and only it.");
    }
    if (this->inputs.size() != compiled_store.input_dtypes.size()) {
        throw std::runtime_error("StampedFp8BlockStore takes one tensor for each of its inputs.");
    }
    std::vector<std::vector<uint64_t>> input_dims;
    for (size_t k = 0; k < this->inputs.size(); ++k) {
        if (this->inputs[k].getDataType() != compiled_store.input_dtypes[k]) {
            throw std::runtime_error("StampedFp8BlockStore input dtype does not match the compiled descriptor.");
        }
        input_dims.push_back(this->inputs[k].getDimensions());
    }
    const Placement placement =
        placementOf(compiled_store, input_dims, [&](size_t k) { return Fp8BlockStoreKernel::rowPitch(this->inputs[k]); });
    rows = placement.rows;
    if (compiled_store.packed()) {
        if (rows != compiled_store.packed_row_capacity || !placement.z.has_value() || this->inputs.size() != 1) {
            throw std::runtime_error("A packed-row FP8 block store stores its matrix as it is, [capacity rows, columns].");
        }
        capacity_buckets = makeRaggedMatmulCapacityBuckets(compiled_store.packed_row_capacity);
    }
    input = placement.z.has_value() ? this->inputs[placement.z.value()] : this->inputs.front();
    for (const size_t k : placement.channel_inputs) channel_operands.push_back(this->inputs[k]);
    for (const size_t k : placement.value_inputs) value_operands.push_back(this->inputs[k]);
    const Fp8BlockStore::Spec& spec = placement.spec;

    if (this->outputs.size() != compiled_store.route_ops.size()) {
        throw std::runtime_error("StampedFp8BlockStore takes one tensor for each of its outputs.");
    }
    for (size_t i = 0; i < this->outputs.size(); ++i) {
        Tensor* const tensor = &this->outputs[i];
        if (compiled_store.values_output == i) {
            kernel_outputs.values = tensor;
        } else {
            switch (compiled_store.route_ops[i]) {
                case ExprOp::FP8_BLOCKS_ALONG_ROWS:
                    kernel_outputs.along_rows = tensor;
                    break;
                case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
                    kernel_outputs.along_rows_scales = tensor;
                    break;
                case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
                    kernel_outputs.along_columns = tensor;
                    break;
                case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
                    kernel_outputs.along_columns_scales = tensor;
                    break;
                default:
                    throw std::runtime_error("StampedFp8BlockStore: an output is not a route of the block store.");
            }
        }
        for (const StridedSpan& read : this->inputs) {
            if (tensor->getMemPtr() == read.getMemPtr()) {
                throw std::runtime_error("StampedFp8BlockStore output must not share storage with its inputs.");
            }
        }
    }
    kernel = std::make_shared<const Fp8BlockStoreKernel>(spec, static_cast<int>(input.getPlacement().getDeviceNum()));
}

StageIoDiagnostic StampedFp8BlockStore::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    // What it computes of its inputs is in its compiled descriptor: stages of one descriptor do the same work.
    diagnostic.detail = "FP8 block store";
    diagnostic.executable = reinterpret_cast<uintptr_t>(compiled_fp8_block_store.get());
    for (const StridedSpan& read : inputs) diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", read));
    for (const Tensor& written : outputs) detail::addStageTensor(diagnostic.writes, "output", written);
    return diagnostic;
}

uint64_t StampedFp8BlockStore::rowsOfRun() const {
    if (!row_partition_offsets.has_value()) return rows;
    // The GEMM's bucket for the active rows (BucketedCublasGemm, SanitizePackedTail: the same choice).
    const CompiledFp8BlockStore& store = *compiled_fp8_block_store;
    RowPartitionRuntime row_partition =
        RowPartitionRuntime::fromHostStateCarrier(row_partition_offsets.value(), store.packed_batch_size, store.packed_row_capacity);
    const uint64_t active_rows = row_partition.requireHostActiveValueCount();
    const uint64_t bucket = active_rows == 0 ? capacity_buckets.front() : chooseRaggedMatmulCapacityBucket(active_rows, capacity_buckets);
    if (bucket < active_rows || bucket > rows) {
        throw std::runtime_error("A packed-row FP8 block store selected an invalid row extent.");
    }
    return bucket;
}

void StampedFp8BlockStore::runOn(Stream& run_stream) const {
    kernel->runOnSpans(input, channel_operands, value_operands, kernel_outputs, rowsOfRun(), run_stream);
}

void FusedEquation::StampContext::stampFp8BlockStoreStage(const CompiledExecutionStage& stage,
                                                          std::vector<RuntimeInputValue>& stageInputs,
                                                          std::vector<uint32_t>& dependency_stage_indices,
                                                          uint64_t stage_flops,
                                                          uint64_t logical_stage_bytes) {
    if (!stage.fp8_block_store) {
        throw std::runtime_error("FP8 block store stage missing compiled payload.");
    }
    stage.fp8_block_store->checkStageArity(stage);
    if (stageInputs.size() != stage.fp8_block_store->input_dtypes.size() + (stage.fp8_block_store->packed() ? 1u : 0u)) {
        throw std::runtime_error("FP8 block store stage input count does not match its compiled inputs.");
    }
    // Whole tensors, and spans of rows at a pitch (stageInputTakesStridedSpan), read in place. A packed store's offsets
    // are its last input; the rows between its matrix's active ones and the GEMM's bucket are zeroed before it runs.
    const CompiledFp8BlockStore& packed_store = *stage.fp8_block_store;
    std::optional<Tensor> rowPartitionOffsets;
    std::vector<StridedSpan> inputTensors;
    for (size_t k = 0; k < stage.fp8_block_store->input_dtypes.size(); ++k) inputTensors.push_back(runtimeInputStridedSpan(stageInputs[k]));
    if (packed_store.packed()) {
        rowPartitionOffsets = runtimeInputTensor(stageInputs.back());
        ensurePackedTailSanitized(stage.input_value_ids.at(0),
                                  stage.input_value_ids.back(),
                                  runtimeInputTensor(stageInputs.at(0)),
                                  rowPartitionOffsets.value(),
                                  packed_store.packed_batch_size,
                                  packed_store.packed_row_capacity,
                                  dependency_stage_indices);
        std::sort(dependency_stage_indices.begin(), dependency_stage_indices.end());
    }

    // A matrix quantized as it is (nothing computed, the matrix not an output of the stage) that an earlier store of
    // this plan already quantized: the same value; or the same storage, dims and dtype where both are inputs of the plan
    // and the plan writes none of its inputs' storage (no caller's output aliases an input). Then every route this stage
    // writes that the earlier one wrote in the same element dtype is the earlier one's tensor, and where that is all of
    // them no kernel runs. A route that outlives the plan (one of its outputs, or kept for the backward) or that the
    // caller gave a tensor for has storage of its own, so such a stage is stamped as usual.
    const CompiledFp8BlockStore& store = *stage.fp8_block_store;
    const bool plain = !store.packed() && !store.computesItsMatrix() && !store.values_output.has_value() && inputTensors.size() == 1 &&
                       stage.input_value_ids.size() == 1 && inputTensors[0].isInitialized() && inputTensors[0].isWholeTensor();
    const bool readsPlanInput =
        plain && !producer_stage_by_value_id.contains(stage.input_value_ids[0]) && aliased_preallocated_tensor_ids.empty();
    if (plain) {
        bool ownStorage = false;
        for (const CompiledStageOutput& output : stage.outputs) {
            ownStorage = ownStorage || persistent_value_ids.contains(output.value_id) ||
                         preallocatedDestinationForStageOutput(output).has_value();
        }
        for (const StampedFp8BlockQuantization& earlier : stamped_fp8_block_quantizations) {
            if (ownStorage) {
                break;
            }
            const bool sameValue = earlier.value_id == stage.input_value_ids[0];
            const bool sameStorage = readsPlanInput && earlier.reads_plan_input &&
                                     earlier.matrix.getMemPtr<void>() == inputTensors[0].getMemPtr<void>() &&
                                     earlier.matrix.getDimensions() == inputTensors[0].getDimensions() &&
                                     earlier.matrix.getDataType() == inputTensors[0].getDataType();
            if (!sameValue && !sameStorage) {
                continue;
            }
            if ((store.along_rows.has_value() && store.along_rows != earlier.along_rows) ||
                (store.along_columns.has_value() && store.along_columns != earlier.along_columns)) {
                continue;
            }
            for (size_t i = 0; i < stage.outputs.size(); ++i) {
                values[stage.outputs[i].value_id] = earlier.routes.at(store.route_ops[i]);
                producer_stage_by_value_id[stage.outputs[i].value_id] = earlier.stage_index;
            }
            return;
        }
    }

    std::vector<Tensor> outputTensors;
    outputTensors.reserve(stage.outputs.size());
    for (size_t i = 0; i < stage.outputs.size(); ++i) {
        const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, i, stageInputs);
        const std::optional<Tensor> preallocated = preallocatedForStageOutput(stage.outputs[i], output_dims);
        outputTensors.push_back(preallocated.has_value()
                                    ? preallocated.value()
                                    : Tensor(inputTensors.front().getPlacement(), TensorDescriptor(stage.outputDType(i), output_dims)));
    }

    // A tensor-scaled FP16 copy is the FP16 tensor store's: its matrix whole and dense, its copy and the copy's scale.
    std::shared_ptr<StampedStage> stamped;
    if (store.tensorScaledFp16()) {
        if (inputTensors.size() != 1 || !inputTensors[0].isInitialized() || !inputTensors[0].isWholeTensor() || outputTensors.size() != 2) {
            throw std::runtime_error("A tensor-scaled FP16 store reads one whole matrix and writes its copy and the copy's scale.");
        }
        const size_t scale_output = isFp8BlockScalesRouteOp(store.route_ops[0]) ? 0 : 1;
        stamped = std::make_shared<StampedFp16TensorStore>(inputTensors[0].getSourceTensor(), outputTensors[1 - scale_output],
                                                           outputTensors[scale_output], stream);
    } else {
        stamped = std::make_shared<StampedFp8BlockStore>(stage.fp8_block_store, inputTensors, outputTensors, stream, rowPartitionOffsets);
    }

    const uint32_t stage_index = static_cast<uint32_t>(stampedStages.size());
    for (size_t i = 0; i < stage.outputs.size(); ++i) {
        values[stage.outputs[i].value_id] = outputTensors[i];
        producer_stage_by_value_id[stage.outputs[i].value_id] = stage_index;
    }
    if (plain) {
        StampedFp8BlockQuantization quantization;
        quantization.value_id = stage.input_value_ids[0];
        quantization.reads_plan_input = readsPlanInput;
        quantization.matrix = inputTensors[0].getSourceTensor();
        quantization.along_rows = store.along_rows;
        quantization.along_columns = store.along_columns;
        for (size_t i = 0; i < stage.outputs.size(); ++i) {
            quantization.routes.emplace(store.route_ops[i], outputTensors[i]);
        }
        quantization.stage_index = stage_index;
        stamped_fp8_block_quantizations.push_back(std::move(quantization));
    }
    stampedStages.emplace_back(stamped, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

// The store joins the kernel that makes its matrix (or its producer's input of the matrix's dims, z), across layers: a
// pointwise JIT kernel before it runs in its loop at z's load (Fp8BlockStore::fusableSource). Of whole tensors: its inputs
// dense, so no windows.
StageFusion CompiledFp8BlockStore::stageFusion(const CompiledExecutionStage& stage,
                                               const std::vector<StageFusionTensor>& inputs,
                                               const std::vector<StageFusionTensor>& outputs) const {
    checkStageArity(stage);
    if (tensorScaledFp16()) return StageFusion::no("it stores a tensor-scaled FP16 copy, whose store joins no kernel yet");
    if (packed()) return StageFusion::no("it stores a packed-row GEMM's copies over the rows of its bucket");
    if (inputs.size() != input_dtypes.size() || outputs.size() != route_ops.size())
        throw std::invalid_argument("An FP8 block store stage's fusion takes a tensor for each of its inputs and outputs.");
    if (!windows.empty()) return StageFusion::no("it computes its value in column windows");
    std::vector<std::vector<uint64_t>> input_dims;
    for (const StageFusionTensor& tensor : inputs) {
        if (tensor.number_at.has_value()) return StageFusion::no("it reads no number");
        input_dims.push_back(tensor.dims);
    }
    Placement placement;
    try {
        placement = placementOf(*this, input_dims, [&](size_t k) { return std::optional<uint64_t>(input_dims[k].empty() ? 1 : input_dims[k].back()); });
        Fp8BlockStore::validate(placement.spec);
    } catch (const std::exception& why) {
        return StageFusion::no(why.what());
    }
    if (!placement.z.has_value() || placement.rows == 0) return StageFusion::no("it has no rows of a matrix to load");
    std::map<std::string, std::string> tensors = {{"z", inputs[placement.z.value()].tensor}};
    for (size_t n = 0; n < placement.channel_inputs.size(); ++n) tensors.emplace("e" + std::to_string(n), inputs[placement.channel_inputs[n]].tensor);
    for (size_t n = 0; n < placement.value_inputs.size(); ++n) tensors.emplace("v" + std::to_string(n), inputs[placement.value_inputs[n]].tensor);
    for (size_t i = 0; i < outputs.size(); ++i) {
        const char* name = values_output == i ? "y" : nullptr;
        if (name == nullptr) {
            switch (route_ops[i]) {
                case ExprOp::FP8_BLOCKS_ALONG_ROWS:
                    name = "yr";
                    break;
                case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
                    name = "yr_scales";
                    break;
                case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
                    name = "yc";
                    break;
                case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
                    name = "yc_scales";
                    break;
                default:
                    return StageFusion::no("an output is not a route of the block store");
            }
        }
        tensors.emplace(name, outputs[i].tensor);
    }
    try {
        return {{Fp8BlockStoreKernel::fusable(placement.spec, placement.rows, tensors)}, {}};
    } catch (const std::invalid_argument& why) {
        return StageFusion::no(why.what());
    }
}

void CompiledFp8BlockStore::stampStage(StageStampRequest& request) const {
    request.context.stampFp8BlockStoreStage(
        request.stage, request.stage_inputs, request.dependency_stage_indices, request.stage_flops, request.logical_stage_bytes);
}

std::shared_ptr<CompiledFp8BlockStore> EquationCompiler::compileFp8BlockStore(const PhysicalExpression& expr,
                                                                             const std::vector<CompiledStageOutput>& outputs) {
    if (expr.numInputs() == 0) {
        throw std::runtime_error("An FP8 block store stage reads its matrix, or its producer's inputs.");
    }
    if (outputs.empty()) {
        throw std::runtime_error("An FP8 block store stage writes at least one route.");
    }
    auto compiled = std::make_shared<CompiledFp8BlockStore>();
    // A packed-row GEMM's copies: every route carries the partition, its offsets the stage's last input.
    uint32_t offsets_slot = UINT32_MAX;
    for (const CompiledStageOutput& output : outputs) {
        if (output.local_node_idx >= expr.nodes.size()) continue;
        const ExprNode& route = expr.nodes[output.local_node_idx];
        if (!isFp8BlockRouteOp(route.op)) continue;
        if (route.ragged_runtime_max_active_values != 0 &&
            (route.ragged_runtime_batch_size == 0 || route.ragged_runtime_offsets_input_slot + 1 != expr.numInputs())) {
            throw std::runtime_error("A packed-row FP8 block store's routes carry its partition, the offsets its last input.");
        }
        if (offsets_slot == UINT32_MAX && compiled->packed_row_capacity == 0 && route.ragged_runtime_max_active_values != 0) {
            compiled->packed_row_capacity = route.ragged_runtime_max_active_values;
            compiled->packed_batch_size = route.ragged_runtime_batch_size;
            offsets_slot = route.ragged_runtime_offsets_input_slot;
        } else if (route.ragged_runtime_max_active_values != compiled->packed_row_capacity ||
                   route.ragged_runtime_batch_size != compiled->packed_batch_size) {
            throw std::runtime_error("The routes of an FP8 block store stage store one matrix over one row partition.");
        }
    }
    const uint32_t value_inputs = expr.numInputs() - (compiled->packed() ? 1u : 0u);
    if (compiled->packed() && value_inputs != 1) {
        throw std::runtime_error("A packed-row FP8 block store stores its matrix as it is.");
    }
    compiled->input_dtypes.assign(value_inputs, DataType::FP32);
    std::vector<bool> slot_seen(value_inputs, false);
    for (const ExprNode& node : expr.nodes) {
        if (node.op != ExprOp::INPUT || node.input_slot == offsets_slot) continue;
        if (node.input_slot >= expr.numInputs() || !node.input_tensor_dtype.has_value()) {
            throw std::runtime_error("FP8 block store stage input is malformed.");
        }
        if (!isValueDType(node.input_tensor_dtype.value())) {
            throw std::runtime_error("The FP8 block store reads FP32, FP16 or BF16 values, not " +
                                     TensorDescriptor::getElementTypeName(node.input_tensor_dtype.value()) + ".");
        }
        compiled->input_dtypes[node.input_slot] = node.input_tensor_dtype.value();
        slot_seen[node.input_slot] = true;
    }
    for (bool seen : slot_seen) {
        if (!seen) throw std::runtime_error("An FP8 block store stage input is read by no local INPUT node.");
    }

    uint32_t matrix = UINT32_MAX;
    bool rows_scales = false;
    bool columns_scales = false;
    std::optional<DataType> scales_dtype;
    for (size_t i = 0; i < outputs.size(); ++i) {
        const CompiledStageOutput& output = outputs[i];
        if (output.local_node_idx >= expr.nodes.size()) {
            throw std::runtime_error("FP8 block store stage output node is out of range.");
        }
        const ExprNode& route = expr.nodes[output.local_node_idx];
        if (!isFp8BlockRouteOp(route.op)) {
            // The matrix itself, for its other readers: the producer's result.
            if (compiled->values_output.has_value() || !route.output_dtype.has_value() || !isValueDType(route.output_dtype.value())) {
                throw std::runtime_error("An FP8 block store stage writes its routes and at most the FP32, FP16 or BF16 matrix itself.");
            }
            compiled->values_output = i;
            compiled->values_dtype = route.output_dtype.value();
            compiled->route_ops.push_back(ExprOp::FP8_QUANTIZE_BLOCKS);
            continue;
        }
        if (route.lhs >= expr.nodes.size() || (matrix != UINT32_MAX && route.lhs != matrix)) {
            throw std::runtime_error("The routes of an FP8 block store stage quantize one matrix.");
        }
        matrix = route.lhs;
        if (!route.output_dtype.has_value()) {
            throw std::runtime_error("FP8 block store route is missing its resolved dtype.");
        }
        const bool along_rows = isFp8BlockAlongRowsRouteOp(route.op);
        if (isFp8BlockScalesRouteOp(route.op)) {
            // UINT8, a byte a block; a tensor-scaled FP16 copy's scale is UINT32 (checked against the copy below).
            if (route.output_dtype.value() != DataType::UINT8 && route.output_dtype.value() != DataType::UINT32) {
                throw std::runtime_error("FP8 block scales are UINT8, and a tensor-scaled FP16 copy's scale UINT32.");
            }
            if (scales_dtype.has_value() && scales_dtype != route.output_dtype) {
                throw std::runtime_error("One store stage writes scales of one kind.");
            }
            scales_dtype = route.output_dtype;
            (along_rows ? rows_scales : columns_scales) = true;
        } else {
            if (!isFp8ElementDType(route.output_dtype.value()) && !(route.output_dtype.value() == DataType::FP16 && along_rows)) {
                throw std::runtime_error("An FP8 block store copy is FP8_E4M3 or FP8_E5M2 (and a tensor-scaled copy FP16, as the one along "
                                         "rows), not " + TensorDescriptor::getElementTypeName(route.output_dtype.value()) + ".");
            }
            std::optional<DataType>& copy = along_rows ? compiled->along_rows : compiled->along_columns;
            if (copy.has_value() && copy.value() != route.output_dtype.value()) {
                throw std::runtime_error("One FP8 block store stage stores one element type along each axis.");
            }
            copy = route.output_dtype.value();
        }
        if (std::find(compiled->route_ops.begin(), compiled->route_ops.end(), route.op) != compiled->route_ops.end()) {
            throw std::runtime_error("An FP8 block store stage writes each route once.");
        }
        compiled->route_ops.push_back(route.op);
    }
    if (matrix == UINT32_MAX || rows_scales != compiled->along_rows.has_value() || columns_scales != compiled->along_columns.has_value()) {
        throw std::runtime_error("An FP8 block store stage writes each copy with its scales.");
    }
    if (compiled->values_output.has_value() && outputs[*compiled->values_output].local_node_idx != matrix) {
        throw std::runtime_error("An FP8 block store stage's values output is the matrix it quantizes.");
    }
    if (scales_dtype != (compiled->tensorScaledFp16() ? DataType::UINT32 : DataType::UINT8)) {
        throw std::runtime_error("FP8 block scales are UINT8, and a tensor-scaled FP16 copy's scale UINT32.");
    }
    if (compiled->tensorScaledFp16()) {
        // The FP16 tensor store: one matrix as it is into its copy and the copy's scale.
        if (compiled->along_columns.has_value() || compiled->packed() || compiled->values_output.has_value() || value_inputs != 1 ||
            expr.nodes[matrix].op != ExprOp::INPUT || expr.nodes[matrix].input_slot != 0) {
            throw std::runtime_error("A tensor-scaled FP16 store writes one copy of a matrix as it is and the copy's scale: no copy down the "
                                     "columns, packed rows, producer or values output.");
        }
        return compiled;
    }

    const ExprNode& matrix_node = expr.nodes[matrix];
    if (matrix_node.op == ExprOp::INPUT) {
        if (value_inputs != 1 || matrix_node.input_slot != 0 || compiled->values_output.has_value()) {
            throw std::runtime_error("An FP8 block store stage of a matrix as it is reads that matrix alone.");
        }
        return compiled;
    }
    // A producer in column windows: each window's scattered value, written as an epilogue over the inputs.
    const std::vector<Fp8BlockStoreWindowOf> windows = fp8BlockStoreWindowsOf(expr, matrix);
    if (!windows.empty()) {
        for (const ExprNode& node : expr.nodes) {
            if (!isFp8BlockRouteOp(node.op) && !isDirectKernelEpilogueOp(node.op) && node.op != ExprOp::STRIDED_VIEW_BACKWARD) {
                throw std::runtime_error("An FP8 block store computes a value in windows of pointwise values; it holds " + opName(node.op) + ".");
            }
        }
        for (const Fp8BlockStoreWindowOf& window : windows) {
            const CudaSourceEmitter::ScalarFragment fragment = CudaSourceEmitter::emitScalarFragment(
                expr, expr.nodes[window.scatter].lhs, [](uint32_t slot) { return inputPlaceholder(slot); }, "_fq{j}");
            compiled->windows.push_back({window.begin, window.width, fragment.statements, fragment.result});
        }
        compiled->window_value_columns = windows.front().columns;
        compiled->producer_result.clear();
        return compiled;
    }
    // The producer: pointwise, of the stage's inputs and constants, written as an epilogue over its inputs.
    for (const ExprNode& node : expr.nodes) {
        if (!isFp8BlockRouteOp(node.op) && !isDirectKernelEpilogueOp(node.op)) {
            throw std::runtime_error("An FP8 block store computes a pointwise producer only; it holds " + opName(node.op) + ".");
        }
    }
    const CudaSourceEmitter::ScalarFragment fragment =
        CudaSourceEmitter::emitScalarFragment(expr, matrix, [](uint32_t slot) { return inputPlaceholder(slot); }, "_fq{j}");
    compiled->producer_statements = fragment.statements;
    compiled->producer_result = fragment.result;
    return compiled;
}

}  // namespace ThorImplementation
