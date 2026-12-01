#include "Utilities/Expression/EquationRunner.h"
#include <algorithm>
#include <limits>
#include "DeepLearning/Implementation/ThorError.h"

namespace ThorImplementation {

static size_t runtimeInputScalarSizeBytes(DataType dtype) {
    switch (dtype) {
        case DataType::BOOLEAN:
        case DataType::INT8:
        case DataType::UINT8:
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return 1;
        case DataType::FP16:
        case DataType::BF16:
        case DataType::INT16:
        case DataType::UINT16:
            return 2;
        case DataType::FP32:
        case DataType::INT32:
        case DataType::UINT32:
            return 4;
        case DataType::FP64:
        case DataType::INT64:
        case DataType::UINT64:
            return 8;
        default:
            throw std::runtime_error("Unsupported dtype in runtimeInputScalarSizeBytes.");
    }
}

void EquationRunner::run(const std::shared_ptr<CompiledEquation>& compiledEquation,
                         const std::vector<RuntimeInputValue>& inputs,
                         const std::vector<Tensor>& outputs,
                         Stream& stream,
                         std::optional<uint64_t> numElements) {
    run(compiledEquation, inputs, outputs, stream, numElements, std::span<const float>());
}

void EquationRunner::run(const std::shared_ptr<CompiledEquation>& compiledEquation,
                         const std::vector<RuntimeInputValue>& inputs,
                         const std::vector<Tensor>& outputs,
                         Stream& stream,
                         std::optional<uint64_t> numElements,
                         std::span<const float> runtimeScalarValues) {
    if (!compiledEquation) {
        throw std::runtime_error("EquationInstance has no compiled equation.");
    }

    if (inputs.size() != compiledEquation->numInputs()) {
        std::string error_message = "Wrong number of inputs actual " + std::to_string(inputs.size()) + " vs expected " +
                                    std::to_string(compiledEquation->numInputs()) + "\n";
        throw std::runtime_error(error_message.c_str());
    }
    if (outputs.size() != compiledEquation->numOutputs()) {
        throw std::runtime_error("Wrong number of outputs passed to EquationRunner::run.");
    }

    const bool is_fused_tiled_transpose_launch = compiledEquation->launch_kind == CompiledEquation::LaunchKind::FusedTiledTranspose;

    uint64_t max_numel = 0;
    for (size_t i = 0; i < outputs.size(); ++i) {
        const Tensor& output = outputs[i];
        if (output.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
            throw std::runtime_error("Output tensor is not located on a GPU.");
        }
        uint64_t numel = output.getTotalNumElements();
        if (numel > max_numel)
            max_numel = numel;

        if (output.getDataType() != compiledEquation->output_dtypes[i]) {
            throw std::runtime_error("Output type mismatch. Got: " + TensorDescriptor::getElementTypeName(output.getDataType()) +
                                     " Expected: " + TensorDescriptor::getElementTypeName(compiledEquation->output_dtypes[i]));
        }
        if (output.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
            throw std::runtime_error("Output tensor is not located on a GPU.");
        }
        if (output.getPlacement().getDeviceNum() != compiledEquation->deviceNum) {
            throw std::runtime_error("Output tensor GPU does not match compiled fused equation device.");
        }
    }

    size_t runtimeScalarSlots = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::Tensor) {
            // A tensor input is a Tensor or a StridedSpan (an expression strided view, read through the strides the
            // kernel was specialized for, from the span's first element).
            if (!std::holds_alternative<Tensor>(inputs[i]) && !std::holds_alternative<StridedSpan>(inputs[i])) {
                throw std::runtime_error("Fused equation expected a tensor input at slot " + std::to_string(i) + ".");
            }

            const Tensor& t = std::holds_alternative<Tensor>(inputs[i]) ? std::get<Tensor>(inputs[i])
                                                                        : std::get<StridedSpan>(inputs[i]).getSourceTensor();
            if (!t.isInitialized()) {
                throw std::runtime_error("All input tensors must be initialized.");
            }

            if (t.getDescriptorRef().getDataType() != compiledEquation->input_dtypes[i]) {
                throw std::runtime_error("Fused equation input dtype mismatch");
            }

            if (t.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
                throw std::runtime_error("Input tensor is not located on a GPU.");
            }

            if (t.getPlacement().getDeviceNum() != compiledEquation->deviceNum) {
                throw std::runtime_error("Input tensor GPU does not match compiled fused equation device.");
            }
        } else if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            ++runtimeScalarSlots;
            if (runtimeScalarValues.empty() && !std::holds_alternative<float>(inputs[i])) {
                throw std::runtime_error("Fused equation expected a runtime scalar input at slot " + std::to_string(i) + ".");
            }
            if (compiledEquation->input_dtypes[i] != DataType::FP32) {
                throw std::runtime_error("Runtime scalar inputs currently require FP32 compiled input dtype.");
            }
        } else {
            if (!std::holds_alternative<TensorScalarBinding>(inputs[i])) {
                throw std::runtime_error("Fused equation expected a tensor-backed runtime scalar input at slot " + std::to_string(i) + ".");
            }
            const TensorScalarBinding& binding = std::get<TensorScalarBinding>(inputs[i]);
            if (!binding.buffer.isInitialized()) {
                throw std::runtime_error("Tensor-backed runtime scalar buffer is not initialized.");
            }
            if (binding.buffer.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
                throw std::runtime_error("Tensor-backed runtime scalar buffer is not located on a GPU.");
            }
            if (binding.buffer.getPlacement().getDeviceNum() != compiledEquation->deviceNum) {
                throw std::runtime_error("Tensor-backed runtime scalar GPU does not match compiled fused equation device.");
            }
            if (binding.sourceDType != compiledEquation->input_dtypes[i]) {
                throw std::runtime_error("Tensor-backed runtime scalar dtype mismatch.");
            }
            if (binding.byteOffset + runtimeInputScalarSizeBytes(binding.sourceDType) > binding.buffer.getArraySizeInBytes()) {
                throw std::runtime_error("Tensor-backed runtime scalar binding exceeds backing buffer size.");
            }
        }
    }

    if (!runtimeScalarValues.empty() && runtimeScalarValues.size() != runtimeScalarSlots) {
        throw std::runtime_error("EquationRunner::run was given " + std::to_string(runtimeScalarValues.size()) +
                                 " runtime scalar values for " + std::to_string(runtimeScalarSlots) + " runtime scalar slots.");
    }

    if (numElements.has_value()) {
        if (is_fused_tiled_transpose_launch) {
            throw std::runtime_error("An explicit element count applies only to flat fused kernels, not tiled transposes.");
        }
        for (const Tensor& output : outputs) {
            if (numElements.value() > output.getTotalNumElements()) {
                throw std::runtime_error("Fused equation element count " + std::to_string(numElements.value()) +
                                         " exceeds an output's " + std::to_string(output.getTotalNumElements()) + " elements.");
            }
        }
        max_numel = numElements.value();
    }
    if (!is_fused_tiled_transpose_launch) {
        THOR_THROW_IF_FALSE(max_numel != 0);
    }
    // The launch's argument arrays are per-thread scratch, reused launch to launch: four heap allocations a launch
    // otherwise. cuLaunchKernel copies the arguments before it returns, and nothing below re-enters run(). Each array is
    // reserved to its full size before any pointer into it is taken, so the pointers stay valid.
    thread_local std::vector<const void*> input_ptrs;
    thread_local std::vector<float> scalar_inputs_fp32;
    thread_local std::vector<const void*> output_ptrs;
    thread_local std::vector<void*> args;
    input_ptrs.clear();
    scalar_inputs_fp32.clear();
    output_ptrs.clear();
    args.clear();
    input_ptrs.reserve(inputs.size());
    scalar_inputs_fp32.reserve(inputs.size());
    size_t next_runtime_scalar_value = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::Tensor) {
            if (const StridedSpan* span = std::get_if<StridedSpan>(&inputs[i])) {
                input_ptrs.push_back(span->getMemPtr<void>());
            } else {
                input_ptrs.push_back(std::get<Tensor>(inputs[i]).getMemPtr());
            }
        } else if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            scalar_inputs_fp32.push_back(runtimeScalarValues.empty() ? std::get<float>(inputs[i])
                                                                     : runtimeScalarValues[next_runtime_scalar_value++]);
            input_ptrs.push_back(&scalar_inputs_fp32.back());
        } else {
            const TensorScalarBinding& binding = std::get<TensorScalarBinding>(inputs[i]);
            const uint8_t* base = static_cast<const uint8_t*>(binding.buffer.getMemPtr());
            input_ptrs.push_back(base + binding.byteOffset);
        }
    }

    output_ptrs.reserve(outputs.size());
    for (const auto& t : outputs) {
        output_ptrs.push_back(t.getMemPtr());
    }

    args.reserve(inputs.size() + outputs.size() + (is_fused_tiled_transpose_launch ? 3 : 0));

    size_t next_scalar_index = 0;
    for (size_t i = 0; i < input_ptrs.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            args.push_back((void*)&scalar_inputs_fp32[next_scalar_index++]);
        } else {
            args.push_back((void*)&input_ptrs[i]);
        }
    }
    for (size_t i = 0; i < output_ptrs.size(); ++i) {
        args.push_back((void*)&output_ptrs[i]);
    }

    if (is_fused_tiled_transpose_launch) {
        if (outputs.empty()) {
            throw std::runtime_error("Fused tiled-transpose launch expects at least one output.");
        }
        const Tensor& output_tensor = outputs[0];
        const std::vector<uint64_t> output_dims = output_tensor.getDimensions();
        if (output_dims.size() < 2) {
            throw std::runtime_error("Fused tiled-transpose launch requires rank >= 2 outputs.");
        }
        for (size_t i = 1; i < outputs.size(); ++i) {
            if (outputs[i].getDimensions() != output_dims) {
                throw std::runtime_error("Fused tiled-transpose launch requires all outputs to have identical dimensions.");
            }
        }
        if (output_tensor.getTotalNumElements() == 0) {
            return;
        }

        // Transposed materialization stores logical [..., numRows, numCols] output into
        // a physical row-major [..., numCols, numRows] tensor, so infer the logical
        // trailing matrix dimensions by swapping the allocated output tensor's last two dims.
        uint64_t batchCount64 = 1;
        for (size_t i = 0; i + 2 < output_dims.size(); ++i) {
            if (output_dims[i] != 0 && batchCount64 > std::numeric_limits<uint64_t>::max() / output_dims[i]) {
                throw std::runtime_error("Fused tiled-transpose launch batch dimensions exceed uint64_t index range.");
            }
            batchCount64 *= output_dims[i];
        }
        const uint64_t numRows64 = output_dims[output_dims.size() - 1];
        const uint64_t numCols64 = output_dims[output_dims.size() - 2];
        if (numRows64 != 0 && numCols64 > std::numeric_limits<uint64_t>::max() / numRows64) {
            throw std::runtime_error("Fused tiled-transpose launch matrix dimensions exceed uint64_t index range.");
        }
        const uint64_t matrixNumel64 = numRows64 * numCols64;
        if (batchCount64 != 0 && matrixNumel64 > std::numeric_limits<uint64_t>::max() / batchCount64) {
            throw std::runtime_error("Fused tiled-transpose launch dimensions exceed uint64_t index range.");
        }

        uint32_t numRows32 = 0;
        uint32_t numCols32 = 0;
        uint32_t batchCount32 = 0;
        if (compiledEquation->uses_uint32_tiled_transpose_index_math) {
            const uint64_t max_u32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
            if (numRows64 > max_u32 || numCols64 > max_u32 || batchCount64 > max_u32 || matrixNumel64 > max_u32 ||
                (batchCount64 != 0 && matrixNumel64 > max_u32 / batchCount64)) {
                throw std::runtime_error(
                    "Fused tiled-transpose kernel compiled for uint32_t indexing was launched with dimensions whose indexes exceed uint32_t.");
            }
            numRows32 = static_cast<uint32_t>(numRows64);
            numCols32 = static_cast<uint32_t>(numCols64);
            batchCount32 = static_cast<uint32_t>(batchCount64);
            args.push_back((void*)&numRows32);
            args.push_back((void*)&numCols32);
            args.push_back((void*)&batchCount32);
        } else {
            args.push_back((void*)&numRows64);
            args.push_back((void*)&numCols64);
            args.push_back((void*)&batchCount64);
        }

        constexpr uint32_t TILE_DIM = 32;
        constexpr uint32_t BLOCK_ROWS = 8;
        const uint32_t pack_scalars = std::max<uint32_t>(1U, compiledEquation->tiled_transpose_pack_scalars);
        const uint32_t tile_col_scalars = TILE_DIM * pack_scalars;
        const uint64_t row_tiles_64 = (numRows64 + static_cast<uint64_t>(TILE_DIM) - 1ULL) / static_cast<uint64_t>(TILE_DIM);
        const uint64_t grid_x_64 = (numCols64 + static_cast<uint64_t>(tile_col_scalars) - 1ULL) / static_cast<uint64_t>(tile_col_scalars);
        if (batchCount64 != 0 && row_tiles_64 > std::numeric_limits<uint64_t>::max() / batchCount64) {
            throw std::runtime_error("Fused tiled-transpose launch grid dimensions exceed uint64_t.");
        }
        const uint64_t flat_grid_y_64 = batchCount64 * row_tiles_64;

        // CUDA supports a much larger X grid than Y/Z. A tall transpose can require more than 65,535
        // row/batch tiles, so spill that logical dimension across Y and Z. The generated tiled-transpose
        // kernels reconstruct the flat tile index as blockIdx.y + blockIdx.z * gridDim.y.
        constexpr uint64_t MAX_CUDA_GRID_X = 2147483647ULL;
        constexpr uint64_t MAX_CUDA_GRID_YZ = 65535ULL;
        if (grid_x_64 > MAX_CUDA_GRID_X) {
            throw std::runtime_error("Fused tiled-transpose launch grid X dimension exceeds the CUDA limit.");
        }

        const uint64_t grid_y_64 = std::max<uint64_t>(1ULL, std::min<uint64_t>(flat_grid_y_64, MAX_CUDA_GRID_YZ));
        const uint64_t grid_z_64 =
            flat_grid_y_64 == 0 ? 1ULL : flat_grid_y_64 / grid_y_64 + static_cast<uint64_t>(flat_grid_y_64 % grid_y_64 != 0);
        if (grid_z_64 > MAX_CUDA_GRID_YZ) {
            throw std::runtime_error("Fused tiled-transpose launch flattened Y dimension exceeds CUDA Y/Z grid capacity.");
        }

        const uint32_t grid_x = static_cast<uint32_t>(grid_x_64);
        const uint32_t grid_y = static_cast<uint32_t>(grid_y_64);
        const uint32_t grid_z = static_cast<uint32_t>(grid_z_64);
        CU_CHECK(cuLaunchKernel(
            compiledEquation->kernel, grid_x, grid_y, grid_z, TILE_DIM, BLOCK_ROWS, 1, 0, stream, args.data(), nullptr));
        return;
    }

    uint32_t max_numel_u32 = 0;
    if (compiledEquation->uses_uint32_numel_arg) {
        if (max_numel > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::runtime_error("Flat kernel compiled for uint32_t numel was launched with numel exceeding uint32_t.");
        }
        max_numel_u32 = static_cast<uint32_t>(max_numel);
        args.push_back((void*)&max_numel_u32);
    } else {
        args.push_back((void*)&max_numel);
    }

    const uint64_t launch_numel = (max_numel + static_cast<uint64_t>(compiledEquation->elements_per_thread) - 1ULL) /
                                  static_cast<uint64_t>(compiledEquation->elements_per_thread);
    uint32_t block = static_cast<uint32_t>(std::min<uint64_t>(launch_numel, 256ULL));
    const uint64_t grid64 = (launch_numel + block - 1ULL) / block;
    uint32_t grid;
    if (compiledEquation->uses_device_runtime_extent) {
        // The kernel reads its explicit device runtime-extent input and uses a
        // grid-stride loop. Size the persistent worker grid from the occupancy
        // of this exact compiled kernel instead of an arbitrary fixed cap. This
        // fully populates the device while keeping launch overhead independent
        // of potentially much larger reserved ragged capacity and requires no
        // host readback of the active extent.
        if (compiledEquation->device_runtime_extent_occupancy_grid_blocks == 0) {
            throw std::runtime_error("Ragged fused kernel is missing its stamped occupancy launch grid.");
        }
        grid = static_cast<uint32_t>(std::min<uint64_t>(
            grid64, compiledEquation->device_runtime_extent_occupancy_grid_blocks));
    } else {
        // Preserve the existing dense launch behavior exactly.
        grid = static_cast<uint32_t>(grid64);
    }

    CU_CHECK(cuLaunchKernel(compiledEquation->kernel, grid, 1, 1, block, 1, 1, 0, stream, args.data(), nullptr));
}

}  // namespace ThorImplementation
