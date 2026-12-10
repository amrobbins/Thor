#pragma once

// The CUDA kernel stage family: a user-supplied CUDA C++ kernel (CudaKernelExpression) compiled to a module and
// launched with bound tensors, tensor and host runtime scalars, and fixed scalar parameters. It holds the compiled
// payload (the loaded module and function), the launch configuration, the stamped parameter list and the stamped
// stage. The stamped stage's definitions, the stamp function and the payload's answers are CudaKernelStage.cpp.

#include <cuda.h>
#include <vector_types.h>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledEquation.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/StampedStage.h"

namespace ThorImplementation {

namespace detail {
struct ConditionalGraphCaptureAccess;
}  // namespace detail

struct CompiledCudaKernel : public CompiledStagePayload {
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

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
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

class StampedCudaKernel final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::CudaKernel;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    StampedCudaKernel(std::shared_ptr<CompiledCudaKernel> compiled,
                      std::vector<Tensor> inputs,
                      std::vector<TensorScalarBinding> tensor_runtime_scalars,
                      std::vector<Tensor> outputs,
                      std::vector<StampedCudaKernelParam> params,
                      CudaKernelLaunchConfig launch_config,
                      const Stream& stream);

    void run();
    void runOn(Stream& run_stream) const override;
    void run(const std::unordered_map<std::string, float>& runtime_scalars);
    void runOnWithRuntimeScalars(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const override;

    [[nodiscard]] bool requiresRuntimeScalars() const;
    [[nodiscard]] std::unordered_set<std::string> runtimeScalarNames() const override;
    [[nodiscard]] uint32_t gpuNum() const override;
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

}  // namespace ThorImplementation
