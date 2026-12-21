#include "Utilities/Expression/Fp8BlockStoreStage.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/FusedEquationInternal.h"

namespace ThorImplementation {

namespace {

bool isFp8ElementDType(DataType dtype) { return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2; }
bool isValueDType(DataType dtype) { return dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16; }

void replaceAll(std::string& text, const std::string& from, const std::string& to) {
    for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) text.replace(at, from.size(), to);
}

std::string inputPlaceholder(size_t k) { return "{in" + std::to_string(k) + "}"; }

// What an input of the producer is to the kernel, by its dims.
enum class InputRole { MATRIX, ROW };

InputRole roleOf(const std::vector<uint64_t>& dims, const std::vector<uint64_t>& matrix) {
    if (dims == matrix) return InputRole::MATRIX;
    if (dims == std::vector<uint64_t>{matrix[1]} || dims == std::vector<uint64_t>{1, matrix[1]}) return InputRole::ROW;
    throw std::runtime_error("The FP8 block store computes its matrix from the matrix's [rows, columns] and rows of it ([columns] or "
                             "[1, columns]); an input of its producer has other dims.");
}

}  // namespace

std::vector<uint64_t> CompiledFp8BlockStore::matrixDims(const std::vector<std::vector<uint64_t>>& input_dims) const {
    if (input_dims.size() != input_dtypes.size() || input_dims.empty()) {
        throw std::runtime_error("An FP8 block store stage reads " + std::to_string(input_dtypes.size()) + " inputs.");
    }
    // The matrix's dims are its producer's largest operand's: every other operand is it or a row of it.
    std::vector<uint64_t> matrix;
    for (const std::vector<uint64_t>& dims : input_dims) {
        if (dims.size() == 2 && (matrix.empty() || dims[0] > matrix[0])) matrix = dims;
    }
    if (matrix.size() != 2 || matrix[0] == 0 || matrix[1] == 0) {
        throw std::runtime_error("The FP8 block store quantizes a non-empty matrix ([rows, columns]).");
    }
    bool has_matrix = false;
    for (const std::vector<uint64_t>& dims : input_dims) has_matrix = roleOf(dims, matrix) == InputRole::MATRIX || has_matrix;
    if (!has_matrix) throw std::runtime_error("The FP8 block store's producer reads no [rows, columns] matrix.");
    return matrix;
}

DataType CompiledFp8BlockStore::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    if (values_output == output_idx) return values_dtype.value();
    const ExprOp route = route_ops.at(output_idx);
    if (isFp8BlockScalesRouteOp(route)) return DataType::UINT8;
    return isFp8BlockAlongRowsRouteOp(route) ? along_rows.value() : along_columns.value();
}

void CompiledFp8BlockStore::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.input_value_ids.size() != input_dtypes.size() || stage.outputs.empty() || stage.outputs.size() != route_ops.size()) {
        throw std::runtime_error("An FP8 block store stage reads its matrix (or its producer's inputs) and writes its routes.");
    }
}

std::vector<uint64_t> CompiledFp8BlockStore::stageOutputDims(const CompiledExecutionStage& stage,
                                                             size_t output_idx,
                                                             const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    const std::vector<uint64_t> matrix = matrixDims(stage_input_dims);
    if (values_output == output_idx) return matrix;
    const ExprOp route = route_ops.at(output_idx);
    if (!isFp8BlockScalesRouteOp(route)) return matrix;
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
    return (2 * copies + producer_statements.size()) * numelFromDims(matrixDims(stage_input_dims));
}

StampedFp8BlockStore::StampedFp8BlockStore(std::shared_ptr<CompiledFp8BlockStore> compiled,
                                           std::vector<Tensor> inputs,
                                           std::vector<Tensor> outputs,
                                           const Stream& stream)
    : compiled_fp8_block_store(std::move(compiled)), inputs(std::move(inputs)), outputs(std::move(outputs)), stream(stream) {
    if (!compiled_fp8_block_store) {
        throw std::runtime_error("StampedFp8BlockStore requires a compiled descriptor.");
    }
    const CompiledFp8BlockStore& compiled_store = *compiled_fp8_block_store;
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
    const std::vector<uint64_t> matrix = compiled_store.matrixDims(input_dims);
    rows = matrix[0];

    // The producer's inputs as the kernel takes them: the first matrix-shaped one is z, the others value operands, the
    // rows of it channel operands.
    Fp8BlockStore::Spec spec;
    spec.columns = matrix[1];
    spec.along_rows = compiled_store.along_rows;
    spec.along_columns = compiled_store.along_columns;
    spec.values = compiled_store.values_dtype;
    std::vector<std::string> statements = compiled_store.producer_statements;
    std::string result = compiled_store.producer_result;
    bool have_z = false;
    for (size_t k = 0; k < this->inputs.size(); ++k) {
        std::string placed;
        if (roleOf(input_dims[k], matrix) == InputRole::MATRIX && !have_z) {
            have_z = true;
            input = this->inputs[k];
            spec.input_dtype = compiled_store.input_dtypes[k];
            placed = "{acc}";
        } else if (roleOf(input_dims[k], matrix) == InputRole::MATRIX) {
            placed = "{v" + std::to_string(value_operands.size()) + "}";
            value_operands.push_back(this->inputs[k]);
            spec.epilogue.value_operands.push_back(compiled_store.input_dtypes[k]);
        } else {
            placed = "{e" + std::to_string(channel_operands.size()) + "}";
            channel_operands.push_back(this->inputs[k]);
            spec.epilogue.channel_operands.push_back(compiled_store.input_dtypes[k]);
        }
        for (std::string& statement : statements) replaceAll(statement, inputPlaceholder(k), placed);
        replaceAll(result, inputPlaceholder(k), placed);
    }
    spec.epilogue.statements = std::move(statements);
    spec.epilogue.result = std::move(result);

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
        for (const Tensor& read : this->inputs) {
            if (tensor->getMemPtr() == read.getMemPtr()) {
                throw std::runtime_error("StampedFp8BlockStore output must not share storage with its inputs.");
            }
        }
    }
    kernel = std::make_shared<const Fp8BlockStoreKernel>(spec, static_cast<int>(input.getPlacement().getDeviceNum()));
}

void StampedFp8BlockStore::runOn(Stream& run_stream) const {
    kernel->run(input, channel_operands, value_operands, kernel_outputs, rows, run_stream);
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
    if (stageInputs.size() != stage.fp8_block_store->input_dtypes.size()) {
        throw std::runtime_error("FP8 block store stage input count does not match its compiled inputs.");
    }
    std::vector<Tensor> inputTensors;
    for (const RuntimeInputValue& input : stageInputs) inputTensors.push_back(runtimeInputTensor(input));

    // A matrix quantized as it is (nothing computed, the matrix not an output of the stage) that an earlier store of
    // this plan already quantized: the same value; or the same storage, dims and dtype where both are inputs of the plan
    // and the plan writes none of its inputs' storage (no caller's output aliases an input). Then every route this stage
    // writes that the earlier one wrote in the same element dtype is the earlier one's tensor, and where that is all of
    // them no kernel runs. A route that outlives the plan (one of its outputs, or kept for the backward) or that the
    // caller gave a tensor for has storage of its own, so such a stage is stamped as usual.
    const CompiledFp8BlockStore& store = *stage.fp8_block_store;
    const bool plain = !store.computesItsMatrix() && !store.values_output.has_value() && inputTensors.size() == 1 &&
                       stage.input_value_ids.size() == 1 && inputTensors[0].isInitialized();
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

    std::shared_ptr<StampedFp8BlockStore> stamped =
        std::make_shared<StampedFp8BlockStore>(stage.fp8_block_store, inputTensors, outputTensors, stream);

    const uint32_t stage_index = static_cast<uint32_t>(stampedStages.size());
    for (size_t i = 0; i < stage.outputs.size(); ++i) {
        values[stage.outputs[i].value_id] = outputTensors[i];
        producer_stage_by_value_id[stage.outputs[i].value_id] = stage_index;
    }
    if (plain) {
        StampedFp8BlockQuantization quantization;
        quantization.value_id = stage.input_value_ids[0];
        quantization.reads_plan_input = readsPlanInput;
        quantization.matrix = inputTensors[0];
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
    compiled->input_dtypes.assign(expr.numInputs(), DataType::FP32);
    std::vector<bool> slot_seen(expr.numInputs(), false);
    for (const ExprNode& node : expr.nodes) {
        if (node.op != ExprOp::INPUT) continue;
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
            if (route.output_dtype.value() != DataType::UINT8) {
                throw std::runtime_error("FP8 block scales are UINT8.");
            }
            (along_rows ? rows_scales : columns_scales) = true;
        } else {
            if (!isFp8ElementDType(route.output_dtype.value())) {
                throw std::runtime_error("An FP8 block store copy is FP8_E4M3 or FP8_E5M2, not " +
                                         TensorDescriptor::getElementTypeName(route.output_dtype.value()) + ".");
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

    const ExprNode& matrix_node = expr.nodes[matrix];
    if (matrix_node.op == ExprOp::INPUT) {
        if (expr.numInputs() != 1 || matrix_node.input_slot != 0 || compiled->values_output.has_value()) {
            throw std::runtime_error("An FP8 block store stage of a matrix as it is reads that matrix alone.");
        }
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
