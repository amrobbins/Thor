#include "Utilities/Expression/CudaKernelStage.h"

#include <stdexcept>
#include <string>

#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedEquationInternal.h"

namespace ThorImplementation {

StampedCudaKernel::StampedCudaKernel(std::shared_ptr<CompiledCudaKernel> compiled,
                                     std::vector<Tensor> inputs,
                                     std::vector<TensorScalarBinding> tensor_runtime_scalars,
                                     std::vector<Tensor> outputs,
                                     std::vector<StampedCudaKernelParam> params,
                                     CudaKernelLaunchConfig launch_config,
                                     const Stream& stream)
    : compiled(std::move(compiled)),
      inputs(std::move(inputs)),
      tensor_runtime_scalars(std::move(tensor_runtime_scalars)),
      outputs(std::move(outputs)),
      params(std::move(params)),
      launch_config(launch_config),
      stream(stream) {
    if (!this->compiled) {
        throw std::runtime_error("StampedCudaKernel requires a compiled CUDA kernel.");
    }
    if (this->compiled->kernel == nullptr) {
        throw std::runtime_error("StampedCudaKernel compiled kernel handle is null.");
    }
    if (this->outputs.empty()) {
        throw std::runtime_error("StampedCudaKernel requires at least one output tensor.");
    }
    for (const Tensor& input : this->inputs) {
        if (!input.isInitialized()) {
            throw std::runtime_error("StampedCudaKernel input tensor is not initialized.");
        }
        if (input.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
            throw std::runtime_error("StampedCudaKernel input tensor is not on GPU.");
        }
        if (input.getPlacement().getDeviceNum() != this->compiled->device_num) {
            throw std::runtime_error("StampedCudaKernel input tensor GPU does not match compiled kernel GPU.");
        }
    }
    for (const TensorScalarBinding& binding : this->tensor_runtime_scalars) {
        if (!binding.buffer.isInitialized()) {
            throw std::runtime_error("StampedCudaKernel tensor runtime scalar buffer is not initialized.");
        }
        if (binding.buffer.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
            throw std::runtime_error("StampedCudaKernel tensor runtime scalar buffer is not on GPU.");
        }
        if (binding.buffer.getPlacement().getDeviceNum() != this->compiled->device_num) {
            throw std::runtime_error("StampedCudaKernel tensor runtime scalar GPU does not match compiled kernel GPU.");
        }
    }
    for (const Tensor& output : this->outputs) {
        if (!output.isInitialized()) {
            throw std::runtime_error("StampedCudaKernel output tensor is not initialized.");
        }
        if (output.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
            throw std::runtime_error("StampedCudaKernel output tensor is not on GPU.");
        }
        if (output.getPlacement().getDeviceNum() != this->compiled->device_num) {
            throw std::runtime_error("StampedCudaKernel output tensor GPU does not match compiled kernel GPU.");
        }
    }
    if (this->stream.getGpuNum() != this->compiled->device_num) {
        throw std::runtime_error("StampedCudaKernel stream GPU does not match compiled kernel GPU.");
    }
}

uint32_t StampedCudaKernel::gpuNum() const {
    if (!compiled) {
        throw std::runtime_error("StampedCudaKernel::gpuNum called with no compiled kernel.");
    }
    return static_cast<uint32_t>(compiled->device_num);
}

Tensor StampedCudaKernel::getOutputTensor() const {
    if (outputs.size() != 1) {
        throw std::runtime_error("StampedCudaKernel::getOutputTensor called for a multi-output kernel.");
    }
    return outputs.front();
}

StageIoDiagnostic StampedCudaKernel::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    // Two launches of one kernel may differ in scalars that are not said here: each stage is a thing of its own.
    diagnostic.detail = compiled->kernel_name;
    diagnostic.executable = reinterpret_cast<uintptr_t>(this);
    for (const Tensor& input : inputs) detail::addStageTensor(diagnostic.reads, "input", input);
    for (const TensorScalarBinding& scalar : tensor_runtime_scalars) detail::addStageTensor(diagnostic.reads, "scalar", scalar.buffer);
    for (const Tensor& output : outputs) detail::addStageTensor(diagnostic.writes, "output", output);
    return diagnostic;
}

void StampedCudaKernel::run() { runOn(stream); }

void StampedCudaKernel::run(const std::unordered_map<std::string, float>& runtime_scalars) { runOnWithRuntimeScalars(stream, runtime_scalars); }

void StampedCudaKernel::runOn(Stream& run_stream) const { runOnWithRuntimeScalars(run_stream, {}); }

void StampedCudaKernel::runOnWithRuntimeScalars(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    if (!compiled || compiled->kernel == nullptr) {
        throw std::runtime_error("StampedCudaKernel::runOn called with no compiled kernel.");
    }
    if (run_stream.getGpuNum() != compiled->device_num) {
        throw std::runtime_error("StampedCudaKernel::runOn stream GPU does not match compiled kernel GPU.");
    }
    if (launch_config.grid.x == 0 || launch_config.grid.y == 0 || launch_config.grid.z == 0 || launch_config.block.x == 0 ||
        launch_config.block.y == 0 || launch_config.block.z == 0) {
        throw std::runtime_error("StampedCudaKernel launch grid/block dimensions must be non-zero.");
    }

    ScopedGpu scoped_gpu(compiled->device_num);

    if (runtime_scalars.empty() && requiresRuntimeScalars()) {
        throw std::runtime_error("StampedCudaKernel::runOn requires runtime scalar values. Call run(runtime_scalars).");
    }

    std::unordered_set<std::string> consumed_runtime_scalar_names;
    consumed_runtime_scalar_names.reserve(runtime_scalars.size());

    std::vector<void*> pointer_values;
    pointer_values.reserve(params.size());
    std::vector<float> runtime_scalar_values;
    runtime_scalar_values.reserve(params.size());
    std::vector<void*> kernel_args;
    kernel_args.reserve(params.size());

    for (const StampedCudaKernelParam& param : params) {
        switch (param.kind) {
            case StampedCudaKernelParam::Kind::TensorInput: {
                if (param.tensor_index >= inputs.size()) {
                    throw std::runtime_error("StampedCudaKernel tensor input parameter index out of range: " + param.name);
                }
                void* ptr = const_cast<void*>(static_cast<const void*>(inputs[param.tensor_index].getMemPtr<void>()));
                pointer_values.push_back(ptr);
                kernel_args.push_back(&pointer_values.back());
                break;
            }
            case StampedCudaKernelParam::Kind::TensorRuntimeScalar: {
                if (param.tensor_index >= tensor_runtime_scalars.size()) {
                    throw std::runtime_error("StampedCudaKernel tensor runtime scalar parameter index out of range: " + param.name);
                }
                const TensorScalarBinding& binding = tensor_runtime_scalars[param.tensor_index];
                auto* base = static_cast<const uint8_t*>(binding.buffer.getMemPtr());
                void* ptr = (void*)(base + binding.byteOffset);
                pointer_values.push_back(ptr);
                kernel_args.push_back(&pointer_values.back());
                break;
            }
            case StampedCudaKernelParam::Kind::HostRuntimeScalar: {
                auto it = runtime_scalars.find(param.name);
                if (it == runtime_scalars.end()) {
                    throw std::runtime_error("Missing value for runtime scalar: " + param.name +
                                             "  - if it was meant to be constant, use a constant scalar instead.");
                }
                runtime_scalar_values.push_back(it->second);
                kernel_args.push_back(&runtime_scalar_values.back());
                consumed_runtime_scalar_names.insert(param.name);
                break;
            }
            case StampedCudaKernelParam::Kind::TensorOutput: {
                if (param.tensor_index >= outputs.size()) {
                    throw std::runtime_error("StampedCudaKernel tensor output parameter index out of range: " + param.name);
                }
                void* ptr = (void*)outputs[param.tensor_index].getMemPtr<void>();
                pointer_values.push_back(ptr);
                kernel_args.push_back(&pointer_values.back());
                break;
            }
            case StampedCudaKernelParam::Kind::Scalar: {
                std::visit([&](const auto& value) { kernel_args.push_back(const_cast<void*>(static_cast<const void*>(&value))); },
                           param.scalar_value);
                break;
            }
            default:
                throw std::runtime_error("StampedCudaKernel encountered unknown parameter kind.");
        }
    }

    for (const auto& [name, _] : runtime_scalars) {
        if (!consumed_runtime_scalar_names.contains(name)) {
            throw std::runtime_error("Unexpected runtime scalar override for stamped CUDA kernel: " + name);
        }
    }

    CU_CHECK(cuLaunchKernel(compiled->kernel,
                            launch_config.grid.x,
                            launch_config.grid.y,
                            launch_config.grid.z,
                            launch_config.block.x,
                            launch_config.block.y,
                            launch_config.block.z,
                            launch_config.dynamic_shared_bytes,
                            reinterpret_cast<CUstream>(run_stream.getStream()),
                            kernel_args.data(),
                            nullptr));
}

bool StampedCudaKernel::requiresRuntimeScalars() const {
    for (const StampedCudaKernelParam& param : params) {
        if (param.kind == StampedCudaKernelParam::Kind::HostRuntimeScalar) {
            return true;
        }
    }
    return false;
}

std::unordered_set<std::string> StampedCudaKernel::runtimeScalarNames() const {
    std::unordered_set<std::string> names;
    for (const StampedCudaKernelParam& param : params) {
        if (param.kind == StampedCudaKernelParam::Kind::HostRuntimeScalar) {
            names.insert(param.name);
        }
    }
    return names;
}

static bool runtimeInputIsRuntimeScalar(const RuntimeInputValue& value) { return std::holds_alternative<float>(value); }

DataType CompiledCudaKernel::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    return stage.cuda_kernel_output_dtypes.at(output_idx);
}

uint64_t CompiledCudaKernel::stageFlops(const CompiledExecutionStage& stage,
                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)stage_input_dims;
    return 0;
}

std::vector<uint64_t> CompiledCudaKernel::stageOutputDims(const CompiledExecutionStage& stage,
                                                          size_t output_idx,
                                                          const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    if (!stage.cuda_kernel_expression) {
        throw std::runtime_error("resolveOutputDimsForStageOutput CUDA kernel stage missing expression spec.");
    }
    std::unordered_map<std::string, std::vector<uint64_t>> input_shapes;
    const auto& input_specs = stage.cuda_kernel_expression->inputs();
    if (input_specs.size() != stage_input_dims.size()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput CUDA kernel input shape count mismatch.");
    }
    for (size_t i = 0; i < input_specs.size(); ++i) {
        input_shapes.emplace(input_specs[i].name, stage_input_dims[i]);
    }
    const std::vector<std::vector<uint64_t>> output_shapes =
        stage.cuda_kernel_expression->inferOutputShapesFromInputShapes(input_shapes);
    if (stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput CUDA kernel output node index out of range.");
    }
    const ExprNode& output_node = stage.expr.nodes[stage.outputs[output_idx].local_node_idx];
    if (output_node.cuda_kernel_output_index >= output_shapes.size()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput CUDA kernel output spec index out of range.");
    }
    return output_shapes[output_node.cuda_kernel_output_index];
}

void CompiledCudaKernel::checkStageArity(const CompiledExecutionStage& stage) const {
    if (!stage.cuda_kernel_expression) {
        throw std::runtime_error("Missing compiled CUDA kernel expression stage.");
    }
}

void FusedEquation::StampContext::stampCudaKernelStage(const CompiledExecutionStage& stage,
                                                       std::vector<RuntimeInputValue>& stageInputs,
                                                       std::vector<uint32_t>& dependency_stage_indices,
                                                       uint64_t stage_flops,
                                                       uint64_t logical_stage_bytes) {
    if (!stage.cuda_kernel_expression || !stage.cuda_kernel) {
        throw std::runtime_error("CudaKernel compiled stage missing expression or compiled kernel.");
    }
    const auto& input_specs = stage.cuda_kernel_expression->inputs();
    if (input_specs.size() != stageInputs.size()) {
        throw std::runtime_error("CudaKernel stage input count mismatch while stamping.");
    }

    std::unordered_map<std::string, Tensor> bound_inputs;
    std::unordered_map<std::string, TensorScalarBinding> bound_tensor_scalar_inputs;
    bound_inputs.reserve(input_specs.size());
    bound_tensor_scalar_inputs.reserve(input_specs.size());
    for (size_t i = 0; i < input_specs.size(); ++i) {
        if (input_specs[i].kind == CudaKernelExpression::TensorParamSpec::Kind::TensorRuntimeScalar) {
            if (!runtimeInputIsTensorScalarBinding(stageInputs[i])) {
                throw std::runtime_error("CudaKernel stage expected tensor runtime scalar input: " + input_specs[i].name);
            }
            bound_tensor_scalar_inputs.emplace(input_specs[i].name, runtimeInputTensorScalarBinding(stageInputs[i]));
        } else if (input_specs[i].kind == CudaKernelExpression::TensorParamSpec::Kind::HostRuntimeScalar) {
            if (!runtimeInputIsRuntimeScalar(stageInputs[i])) {
                throw std::runtime_error("CudaKernel stage expected host runtime scalar input: " + input_specs[i].name);
            }
        } else {
            if (!runtimeInputIsTensor(stageInputs[i])) {
                throw std::runtime_error("CudaKernel stage expected tensor input: " + input_specs[i].name);
            }
            bound_inputs.emplace(input_specs[i].name, runtimeInputTensor(stageInputs[i]));
        }
    }

    std::unordered_map<std::string, Tensor> preallocated_outputs;
    std::unordered_map<std::string, std::vector<uint64_t>> requested_output_shapes;
    for (const CompiledStageOutput& stage_output : stage.outputs) {
        if (stage_output.local_node_idx >= stage.expr.nodes.size()) {
            throw std::runtime_error("CudaKernel stage output local node index out of range.");
        }
        const ExprNode& output_node = stage.expr.nodes[stage_output.local_node_idx];
        if (output_node.cuda_kernel_output_index >= stage.cuda_kernel_expression->outputs().size()) {
            throw std::runtime_error("CudaKernel stage output spec index out of range.");
        }
        const std::string& output_name = stage.cuda_kernel_expression->outputs()[output_node.cuda_kernel_output_index].name;
        const DataType output_dtype = stage.cuda_kernel_expression->outputs()[output_node.cuda_kernel_output_index].dtype;
        // The caller's tensor for this output by its name or its value (not one reached only through an alias of it,
        // which may hold another element count: the kernel's outputs are dense and sized by its own spec).
        std::optional<Tensor> destination;
        if (auto named_it = preallocated_final_outputs_by_name.find(stage_output.name); named_it != preallocated_final_outputs_by_name.end()) {
            destination = named_it->second;
        } else if (auto direct_it = direct_preallocated_final_by_value_id.find(stage_output.value_id);
                   direct_it != direct_preallocated_final_by_value_id.end() && direct_it->second.getDataType() == output_dtype) {
            destination = direct_it->second;
        }
        if (destination.has_value()) {
            preallocated_outputs.emplace(output_name, destination.value());
        }
        if (!stage_output.name.empty()) {
            auto requested_it = effectiveRequestedOutputShapes.find(stage_output.name);
            if (requested_it != effectiveRequestedOutputShapes.end()) {
                requested_output_shapes.emplace(output_name, requested_it->second);
            }
        }
    }

    std::unordered_map<std::string, Tensor> resolved_outputs;
    std::shared_ptr<StampedCudaKernel> stampedCudaKernel = stage.cuda_kernel_expression->stampCompiled(
        stage.cuda_kernel,
        bound_inputs,
        preallocated_outputs,
        requested_output_shapes,
        stream,
        resolved_outputs,
        bound_tensor_scalar_inputs);

    const uint32_t cuda_kernel_stage_idx = static_cast<uint32_t>(stampedStages.size());
    for (const CompiledStageOutput& stage_output : stage.outputs) {
        const ExprNode& output_node = stage.expr.nodes.at(stage_output.local_node_idx);
        const std::string& output_name = stage.cuda_kernel_expression->outputs()[output_node.cuda_kernel_output_index].name;
        auto output_it = resolved_outputs.find(output_name);
        if (output_it == resolved_outputs.end()) {
            throw std::runtime_error("CudaKernel stage did not resolve requested output '" + output_name + "'.");
        }
        values[stage_output.value_id] = output_it->second;
        producer_stage_by_value_id[stage_output.value_id] = cuda_kernel_stage_idx;
    }

    stampedStages.emplace_back(stampedCudaKernel, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledCudaKernel::stampStage(StageStampRequest& request) const {
    request.context.stampCudaKernelStage(request.stage,
                                         request.stage_inputs,
                                         request.dependency_stage_indices,
                                         request.stage_flops,
                                         request.logical_stage_bytes);
}

}  // namespace ThorImplementation
