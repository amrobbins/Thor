#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/RoundingSetting.h"

#include <cuda_runtime.h>
#include <nvrtc.h>

#include <algorithm>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <variant>

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/LogicalExpression.h"

#include <functional>
#include <numeric>

using json = nlohmann::json;

namespace ThorImplementation {
namespace {

std::string dtypeName(DataType dtype) { return TensorDescriptor::getElementTypeName(dtype); }

std::string inputKindName(CudaKernelExpression::TensorParamSpec::Kind kind) {
    switch (kind) {
        case CudaKernelExpression::TensorParamSpec::Kind::Tensor:
            return "tensor";
        case CudaKernelExpression::TensorParamSpec::Kind::TensorRuntimeScalar:
            return "tensor_runtime_scalar";
        case CudaKernelExpression::TensorParamSpec::Kind::HostRuntimeScalar:
            return "host_runtime_scalar";
        default:
            return "unknown";
    }
}

void validateHostRuntimeScalarDataType(DataType type) {
    if (type != DataType::FP32) {
        throw std::invalid_argument("CudaKernelExpression host runtime scalar dtype '" + dtypeName(type) +
                                    "' is not supported. Host runtime scalars are currently bound as fp32 values.");
    }
}

void validateScalarDataType(DataType type) {
    switch (type) {
        case DataType::INT32:
        case DataType::UINT32:
        case DataType::INT64:
        case DataType::UINT64:
        case DataType::FP32:
        case DataType::FP64:
            return;
        default:
            throw std::invalid_argument("CudaKernelExpression scalar dtype '" + dtypeName(type) +
                                        "' is not supported for by-value kernel scalar arguments. Supported scalar dtypes are int32, "
                                        "uint32, int64, uint64, fp32, and fp64.");
    }
}

void validateName(const std::string& name, const char* what) {
    if (name.empty()) {
        throw std::invalid_argument(std::string("CudaKernelExpression ") + what + " name cannot be empty.");
    }
    if (name.rfind("__", 0) == 0) {
        throw std::invalid_argument(std::string("CudaKernelExpression ") + what + " name cannot start with reserved prefix '__': " + name);
    }
}

uint64_t checkedNumel(const std::vector<uint64_t>& dims) {
    uint64_t n = 1;
    for (uint64_t d : dims) {
        if (d != 0 && n > std::numeric_limits<uint64_t>::max() / d) {
            throw std::runtime_error("CudaKernelExpression tensor numel overflow.");
        }
        n *= d;
    }
    return n;
}

std::string stableSourceHash(const std::string& text) {
    constexpr uint64_t kOffset = 1469598103934665603ULL;
    constexpr uint64_t kPrime = 1099511628211ULL;

    uint64_t hash = kOffset;
    for (unsigned char c : text) {
        hash ^= static_cast<uint64_t>(c);
        hash *= kPrime;
    }

    std::ostringstream ss;
    ss << "fnv1a64:" << std::hex << std::setw(16) << std::setfill('0') << hash;
    return ss.str();
}

void ensureCudaContextCurrentForCudaKernelExpression(int device_num) {
    CU_CHECK(cuInit(0));

    CUdevice device;
    CU_CHECK(cuDeviceGet(&device, device_num));

    CUcontext ctx = nullptr;
    CU_CHECK(cuCtxGetCurrent(&ctx));

    if (ctx == nullptr) {
        CUcontext primary;
        CU_CHECK(cuDevicePrimaryCtxRetain(&primary, device));
        CU_CHECK(cuCtxSetCurrent(primary));
        ScopedGpu::noteCurrentDevice(device_num);
        return;
    }

    CUdevice current_device;
    CU_CHECK(cuCtxGetDevice(&current_device));
    if (static_cast<int>(current_device) != device_num) {
        CUcontext primary;
        CU_CHECK(cuDevicePrimaryCtxRetain(&primary, device));
        CU_CHECK(cuCtxSetCurrent(primary));
        ScopedGpu::noteCurrentDevice(device_num);
    }
}

EquationSignature buildSignature(uint32_t num_params, int device_num) {
    cudaDeviceProp prop{};
    cudaError_t cuda_status = cudaGetDeviceProperties(&prop, device_num);
    if (cuda_status != cudaSuccess) {
        throw std::runtime_error(std::string("cudaGetDeviceProperties failed: ") + cudaGetErrorString(cuda_status));
    }

    EquationSignature sig{};
    sig.num_inputs = num_params;
    sig.sm_major = prop.major;
    sig.sm_minor = prop.minor;
    sig.device_num = device_num;
    sig.use_fast_math = false;
    sig.stochastic_rounding = thor::rounding::stochasticRoundingSetting();
    return sig;
}

std::string customKernelCompiledSource(const std::string& user_source) {
    // CudaKernelExpression is intended to feel like writing a normal CUDA kernel.
    // NVRTC does not implicitly provide the fixed-width integer typedefs, and in
    // this runtime compilation path it may not have a host standard include path
    // that can satisfy <stdint.h>. Provide the small ABI prelude directly instead
    // of requiring every custom kernel to carry boilerplate includes.
    //
    // Keep this intentionally minimal: users still own CUDA-specific includes
    // they need for half/bfloat16/etc. Reset the line mapping before the user
    // source so NVRTC diagnostics point at the kernel they wrote.
    static constexpr const char* prelude = R"cuda(
#ifndef THOR_CUDA_KERNEL_EXPRESSION_FIXED_WIDTH_TYPES
#define THOR_CUDA_KERNEL_EXPRESSION_FIXED_WIDTH_TYPES
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef signed short int16_t;
typedef unsigned short uint16_t;
typedef signed int int32_t;
typedef unsigned int uint32_t;
typedef signed long long int64_t;
typedef unsigned long long uint64_t;
#endif
#line 1 "fused.cu"
)cuda";
    return std::string(prelude) + user_source;
}

std::string customKernelCacheKey(const std::string& name,
                                 const std::string& compiled_source,
                                 const std::string& entry,
                                 const EquationSignature& sig) {
    std::ostringstream oss;
    oss << "cuda_kernel_expression:v4\n";
    oss << "name=" << name << "\n";
    oss << "entry=" << entry << "\n";
    oss << "sm=" << sig.sm_major << sig.sm_minor << "\n";
    oss << "stochastic_rounding=" << sig.stochastic_rounding << "\n";
    oss << "source_hash=" << stableSourceHash(compiled_source) << "\n";
    oss << compiled_source;
    return oss.str();
}

std::mutex compiled_kernel_cache_mutex;
std::unordered_map<std::string, std::weak_ptr<CompiledCudaKernel>> compiled_kernel_cache;

std::shared_ptr<CompiledCudaKernel> cacheLookup(const std::string& key) {
    std::lock_guard<std::mutex> lock(compiled_kernel_cache_mutex);
    auto it = compiled_kernel_cache.find(key);
    if (it == compiled_kernel_cache.end()) {
        return nullptr;
    }
    std::shared_ptr<CompiledCudaKernel> hit = it->second.lock();
    if (!hit) {
        compiled_kernel_cache.erase(it);
    }
    return hit;
}

void cacheInsert(const std::string& key, const std::shared_ptr<CompiledCudaKernel>& compiled) {
    std::lock_guard<std::mutex> lock(compiled_kernel_cache_mutex);
    compiled_kernel_cache[key] = compiled;
}

void validateDenseContiguous(const Tensor& tensor, const std::string& name, const char* what) {
    if (!tensor.isInitialized()) {
        throw std::invalid_argument(std::string("CudaKernelExpression ") + what + " tensor '" + name + "' is not initialized.");
    }
    if (tensor.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        throw std::invalid_argument(std::string("CudaKernelExpression ") + what + " tensor '" + name + "' is not on GPU.");
    }
    if (!tensor.isDenseContiguous()) {
        throw std::invalid_argument(std::string("CudaKernelExpression ") + what + " tensor '" + name +
                                    "' is not dense-contiguous. CudaKernelExpression raw pointer ABI requires contiguous tensors.");
    }
}

const Tensor& lookupTensor(const std::unordered_map<std::string, Tensor>& tensors, const std::string& name, const char* where) {
    auto it = tensors.find(name);
    if (it == tensors.end()) {
        throw std::runtime_error(std::string("CudaKernelExpression missing tensor '") + name + "' while resolving " + where + ".");
    }
    return it->second;
}

std::string joinNames(const std::vector<std::string>& names) {
    std::ostringstream oss;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i)
            oss << ", ";
        oss << names[i];
    }
    return oss.str();
}

const char* tensorParamKindName(CudaKernelExpression::TensorParamSpec::Kind kind) {
    switch (kind) {
        case CudaKernelExpression::TensorParamSpec::Kind::Tensor:
            return "tensor";
        case CudaKernelExpression::TensorParamSpec::Kind::TensorRuntimeScalar:
            return "tensor_runtime_scalar";
        case CudaKernelExpression::TensorParamSpec::Kind::HostRuntimeScalar:
            return "host_runtime_scalar";
    }
    throw std::runtime_error("Unknown CudaKernelExpression tensor param kind.");
}

CudaKernelExpression::TensorParamSpec::Kind tensorParamKindFromName(const std::string& kind) {
    if (kind == "tensor")
        return CudaKernelExpression::TensorParamSpec::Kind::Tensor;
    if (kind == "tensor_runtime_scalar")
        return CudaKernelExpression::TensorParamSpec::Kind::TensorRuntimeScalar;
    if (kind == "host_runtime_scalar")
        return CudaKernelExpression::TensorParamSpec::Kind::HostRuntimeScalar;
    throw std::runtime_error("Unknown CudaKernelExpression tensor param kind in serialized expression: " + kind);
}

const char* dimExprKindName(CudaKernelExpression::DimExpr::Kind kind) {
    switch (kind) {
        case CudaKernelExpression::DimExpr::Kind::Constant:
            return "constant";
        case CudaKernelExpression::DimExpr::Kind::TensorDim:
            return "tensor_dim";
        case CudaKernelExpression::DimExpr::Kind::TensorNumel:
            return "tensor_numel";
    }
    throw std::runtime_error("Unknown CudaKernelExpression DimExpr kind.");
}

const char* launchSpecKindName(CudaKernelExpression::LaunchSpec::Kind kind) {
    switch (kind) {
        case CudaKernelExpression::LaunchSpec::Kind::Grid1D:
            return "grid_1d";
    }
    throw std::runtime_error("Unknown CudaKernelExpression launch spec kind.");
}

}  // namespace

uint64_t CudaKernelExpression::DimExpr::resolve(const std::unordered_map<std::string, Tensor>& tensors) const {
    switch (kind_) {
        case Kind::Constant:
            return value_;
        case Kind::TensorDim: {
            const Tensor& tensor = lookupTensor(tensors, tensor_name_, "dimension expression");
            const auto dims = tensor.getDimensions();
            if (axis_ >= dims.size()) {
                throw std::runtime_error("CudaKernelExpression dimension expression axis " + std::to_string(axis_) +
                                         " is out of range for tensor '" + tensor_name_ + "' with rank " + std::to_string(dims.size()) +
                                         ".");
            }
            return dims[axis_];
        }
        case Kind::TensorNumel: {
            const Tensor& tensor = lookupTensor(tensors, tensor_name_, "numel expression");
            return checkedNumel(tensor.getDimensions());
        }
    }
    throw std::runtime_error("CudaKernelExpression encountered unknown dimension expression kind.");
}

uint64_t CudaKernelExpression::DimExpr::resolve(const std::unordered_map<std::string, std::vector<uint64_t>>& tensor_shapes) const {
    switch (kind_) {
        case Kind::Constant:
            return value_;
        case Kind::TensorDim: {
            auto it = tensor_shapes.find(tensor_name_);
            if (it == tensor_shapes.end()) {
                throw std::runtime_error("CudaKernelExpression dimension expression references unknown tensor shape '" + tensor_name_ +
                                         "'.");
            }
            if (axis_ >= it->second.size()) {
                throw std::runtime_error("CudaKernelExpression dimension expression axis " + std::to_string(axis_) +
                                         " is out of range for tensor shape '" + tensor_name_ + "'.");
            }
            return it->second[axis_];
        }
        case Kind::TensorNumel: {
            auto it = tensor_shapes.find(tensor_name_);
            if (it == tensor_shapes.end()) {
                throw std::runtime_error("CudaKernelExpression numel expression references unknown tensor shape '" + tensor_name_ + "'.");
            }
            return checkedNumel(it->second);
        }
    }
    throw std::runtime_error("CudaKernelExpression encountered unknown dimension expression kind.");
}

std::string CudaKernelExpression::DimExpr::describe() const {
    switch (kind_) {
        case Kind::Constant:
            return std::to_string(value_);
        case Kind::TensorDim:
            return "dim(" + tensor_name_ + ", " + std::to_string(axis_) + ")";
        case Kind::TensorNumel:
            return "numel(" + tensor_name_ + ")";
    }
    return "<unknown>";
}

json CudaKernelExpression::DimExpr::architectureJson() const {
    json j;
    j["kind"] = dimExprKindName(kind_);
    j["tensor_name"] = tensor_name_;
    j["axis"] = axis_;
    j["value"] = value_;
    return j;
}

CudaKernelExpression::DimExpr CudaKernelExpression::DimExpr::deserialize(const json& j) {
    const std::string kind = j.at("kind").get<std::string>();
    if (kind == "constant") {
        return constant(j.at("value").get<uint64_t>());
    }
    if (kind == "tensor_dim") {
        return dim(j.at("tensor_name").get<std::string>(), j.at("axis").get<uint32_t>());
    }
    if (kind == "tensor_numel") {
        return numel(j.at("tensor_name").get<std::string>());
    }
    throw std::runtime_error("Unknown CudaKernelExpression DimExpr kind in serialized expression: " + kind);
}

CudaKernelExpression::LaunchSpec CudaKernelExpression::LaunchSpec::grid1D(DimExpr elements,
                                                                          uint32_t block_size,
                                                                          uint32_t dynamic_shared_bytes) {
    if (block_size == 0) {
        throw std::invalid_argument("CudaKernelExpression grid_1d launch block_size must be nonzero.");
    }
    return LaunchSpec{Kind::Grid1D, std::move(elements), block_size, dynamic_shared_bytes};
}

CudaKernelLaunchConfig CudaKernelExpression::LaunchSpec::resolve(const LaunchContext& launch_context) const {
    switch (kind) {
        case Kind::Grid1D: {
            if (block_size == 0) {
                throw std::runtime_error("CudaKernelExpression grid_1d launch block_size must be nonzero.");
            }
            std::unordered_map<std::string, Tensor> tensors = launch_context.inputs;
            for (const auto& [name, tensor] : launch_context.outputs) {
                tensors.emplace(name, tensor);
            }
            uint64_t n = elements.resolve(tensors);
            uint64_t grid_x = (n + block_size - 1) / block_size;
            if (grid_x == 0) {
                grid_x = 1;
            }
            if (grid_x > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("CudaKernelExpression grid_1d launch grid.x exceeds uint32_t range.");
            }
            return CudaKernelLaunchConfig{dim3(static_cast<uint32_t>(grid_x), 1, 1), dim3(block_size, 1, 1), dynamic_shared_bytes};
        }
    }
    throw std::runtime_error("Unknown CudaKernelExpression launch spec kind.");
}

json CudaKernelExpression::LaunchSpec::architectureJson() const {
    json j;
    j["kind"] = launchSpecKindName(kind);
    j["elements"] = elements.architectureJson();
    j["block_size"] = block_size;
    j["dynamic_shared_bytes"] = dynamic_shared_bytes;
    return j;
}

CudaKernelExpression::LaunchSpec CudaKernelExpression::LaunchSpec::deserialize(const json& j) {
    const std::string kind_name = j.at("kind").get<std::string>();
    if (kind_name == "grid_1d") {
        return grid1D(
            DimExpr::deserialize(j.at("elements")), j.at("block_size").get<uint32_t>(), j.at("dynamic_shared_bytes").get<uint32_t>());
    }
    throw std::runtime_error("Unknown CudaKernelExpression launch spec kind in serialized expression: " + kind_name);
}

const Tensor& CudaKernelExpression::LaunchContext::input(const std::string& name) const {
    return lookupTensor(inputs, name, "launch input");
}

const Tensor& CudaKernelExpression::LaunchContext::output(const std::string& name) const {
    return lookupTensor(outputs, name, "launch output");
}

uint64_t CudaKernelExpression::LaunchContext::dim(const std::string& tensor_name, uint32_t axis) const {
    auto input_it = inputs.find(tensor_name);
    const Tensor* tensor = nullptr;
    if (input_it != inputs.end()) {
        tensor = &input_it->second;
    } else {
        auto output_it = outputs.find(tensor_name);
        if (output_it != outputs.end()) {
            tensor = &output_it->second;
        }
    }
    if (!tensor) {
        throw std::runtime_error("CudaKernelExpression launch context has no tensor named '" + tensor_name + "'.");
    }
    const auto dims = tensor->getDimensions();
    if (axis >= dims.size()) {
        throw std::runtime_error("CudaKernelExpression launch context dim axis out of range for tensor '" + tensor_name + "'.");
    }
    return dims[axis];
}

uint64_t CudaKernelExpression::LaunchContext::numel(const std::string& tensor_name) const {
    auto input_it = inputs.find(tensor_name);
    if (input_it != inputs.end()) {
        return checkedNumel(input_it->second.getDimensions());
    }
    auto output_it = outputs.find(tensor_name);
    if (output_it != outputs.end()) {
        return checkedNumel(output_it->second.getDimensions());
    }
    throw std::runtime_error("CudaKernelExpression launch context has no tensor named '" + tensor_name + "'.");
}

DataType CudaKernelExpression::LaunchContext::dtype(const std::string& tensor_name) const {
    auto input_it = inputs.find(tensor_name);
    if (input_it != inputs.end()) {
        return input_it->second.getDataType();
    }
    auto output_it = outputs.find(tensor_name);
    if (output_it != outputs.end()) {
        return output_it->second.getDataType();
    }
    throw std::runtime_error("CudaKernelExpression launch context has no tensor named '" + tensor_name + "'.");
}

CudaKernelExpression::Builder::Builder(std::string name) : name_(std::move(name)) { validateName(name_, "kernel"); }

CudaKernelExpression::Builder& CudaKernelExpression::Builder::source(std::string cuda_source) {
    source_ = std::move(cuda_source);
    return *this;
}

CudaKernelExpression::Builder& CudaKernelExpression::Builder::entry(std::string entrypoint) {
    validateName(entrypoint, "entrypoint");
    entry_ = std::move(entrypoint);
    return *this;
}

CudaKernelExpression::Builder& CudaKernelExpression::Builder::input(std::string name, DataType dtype) {
    validateName(name, "input");
    inputs_.push_back(TensorParamSpec{std::move(name), dtype, TensorParamSpec::Kind::Tensor});
    return *this;
}

CudaKernelExpression::Builder& CudaKernelExpression::Builder::tensorRuntimeScalarInput(std::string name, DataType dtype) {
    validateName(name, "tensor runtime scalar input");
    inputs_.push_back(TensorParamSpec{std::move(name), dtype, TensorParamSpec::Kind::TensorRuntimeScalar});
    return *this;
}

CudaKernelExpression::Builder& CudaKernelExpression::Builder::hostRuntimeScalarInput(std::string name, DataType dtype) {
    validateName(name, "host runtime scalar input");
    validateHostRuntimeScalarDataType(dtype);
    inputs_.push_back(TensorParamSpec{std::move(name), dtype, TensorParamSpec::Kind::HostRuntimeScalar});
    return *this;
}

CudaKernelExpression::Builder& CudaKernelExpression::Builder::output(std::string name, DataType dtype, std::vector<DimExpr> shape) {
    validateName(name, "output");
    if (shape.empty()) {
        throw std::invalid_argument("CudaKernelExpression output '" + name +
                                    "' requires a non-empty shape. Use scalar outputs as shape {1}.");
    }
    outputs_.push_back(OutputParamSpec{std::move(name), dtype, std::move(shape), {}});
    return *this;
}

CudaKernelExpression::Builder& CudaKernelExpression::Builder::outputLike(std::string name, DataType dtype, const std::string& input_name) {
    validateName(name, "output");
    validateName(input_name, "input");
    outputs_.push_back(OutputParamSpec{std::move(name), dtype, {}, input_name});
    return *this;
}

CudaKernelExpression::Builder& CudaKernelExpression::Builder::scalar(
    std::string name, DataType type, std::variant<int32_t, uint32_t, int64_t, uint64_t, float, double, DimExpr> value) {
    validateName(name, "scalar");
    validateScalarDataType(type);
    scalars_.push_back(ScalarParamSpec{std::move(name), type, std::move(value)});
    return *this;
}

CudaKernelExpression::Builder& CudaKernelExpression::Builder::launch(LaunchFn launch_fn) {
    launch_fn_ = std::move(launch_fn);
    launch_spec_ = std::nullopt;
    return *this;
}

CudaKernelExpression::Builder& CudaKernelExpression::Builder::launchGrid1D(DimExpr elements,
                                                                           uint32_t block_size,
                                                                           uint32_t dynamic_shared_bytes) {
    launch_spec_ = LaunchSpec::grid1D(std::move(elements), block_size, dynamic_shared_bytes);
    launch_fn_ = nullptr;
    return *this;
}

CudaKernelExpression::Builder& CudaKernelExpression::Builder::backward(
    std::string forward_output_name,
    CudaKernelExpression backward_kernel,
    std::string upstream_gradient_input_name,
    std::unordered_map<std::string, std::string> input_gradients) {
    validateName(forward_output_name, "forward output");
    validateName(upstream_gradient_input_name, "backward upstream-gradient input");
    if (input_gradients.empty()) {
        throw std::invalid_argument("CudaKernelExpression backward specification requires at least one input-gradient output mapping.");
    }
    backward_specs_.push_back(BackwardSpec{std::move(forward_output_name),
                                           std::make_shared<CudaKernelExpression>(std::move(backward_kernel)),
                                           std::move(upstream_gradient_input_name),
                                           std::move(input_gradients)});
    return *this;
}

CudaKernelExpression CudaKernelExpression::Builder::build() const {
    if (source_.empty()) {
        throw std::invalid_argument("CudaKernelExpression requires CUDA source.");
    }
    if (entry_.empty()) {
        throw std::invalid_argument("CudaKernelExpression requires an entrypoint.");
    }
    if (inputs_.empty()) {
        throw std::invalid_argument("CudaKernelExpression requires at least one input.");
    }
    if (outputs_.empty()) {
        throw std::invalid_argument("CudaKernelExpression requires at least one output tensor.");
    }
    if (!launch_fn_ && !launch_spec_.has_value()) {
        throw std::invalid_argument("CudaKernelExpression requires a launch function or serializable launch spec.");
    }

    std::unordered_set<std::string> names;
    std::unordered_set<std::string> tensor_input_names;
    auto insert = [&](const std::string& name, const char* kind) {
        if (!names.insert(name).second) {
            throw std::invalid_argument(std::string("CudaKernelExpression duplicate parameter name for ") + kind + ": " + name);
        }
    };
    for (const auto& input : inputs_) {
        insert(input.name, "input");
        if (input.kind == TensorParamSpec::Kind::Tensor) {
            tensor_input_names.insert(input.name);
        }
    }
    for (const auto& output : outputs_) {
        insert(output.name, "output");
        if (!output.like_input_name.empty() && !tensor_input_names.contains(output.like_input_name)) {
            throw std::invalid_argument("CudaKernelExpression output '" + output.name +
                                        "' must be declared like a tensor input, got unknown/non-tensor input '" + output.like_input_name +
                                        "'.");
        }
    }
    for (const auto& scalar : scalars_)
        insert(scalar.name, "scalar");

    std::unordered_map<std::string, const TensorParamSpec*> forward_inputs_by_name;
    forward_inputs_by_name.reserve(inputs_.size());
    for (const auto& input : inputs_) {
        forward_inputs_by_name.emplace(input.name, &input);
    }
    std::unordered_map<std::string, const OutputParamSpec*> forward_outputs_by_name;
    forward_outputs_by_name.reserve(outputs_.size());
    for (const auto& output : outputs_) {
        forward_outputs_by_name.emplace(output.name, &output);
    }
    std::unordered_set<std::string> backward_outputs_seen;
    for (const BackwardSpec& backward : backward_specs_) {
        if (!backward.kernel) {
            throw std::invalid_argument("CudaKernelExpression backward specification contains a null kernel.");
        }
        if (!backward_outputs_seen.insert(backward.forward_output_name).second) {
            throw std::invalid_argument("CudaKernelExpression has more than one backward kernel for forward output '" +
                                        backward.forward_output_name + "'.");
        }
        auto forward_output_it = forward_outputs_by_name.find(backward.forward_output_name);
        if (forward_output_it == forward_outputs_by_name.end()) {
            throw std::invalid_argument("CudaKernelExpression backward specification references unknown forward output '" +
                                        backward.forward_output_name + "'.");
        }
        if (!backward.kernel->backwardSpecs().empty()) {
            throw std::invalid_argument(
                "CudaKernelExpression backward kernels cannot themselves declare backward kernels. Higher-order custom CUDA derivatives "
                "are not currently supported.");
        }

        const TensorParamSpec* upstream_spec = nullptr;
        for (const TensorParamSpec& backward_input : backward.kernel->inputs()) {
            if (backward_input.name == backward.upstream_gradient_input_name) {
                upstream_spec = &backward_input;
                continue;
            }
            auto forward_input_it = forward_inputs_by_name.find(backward_input.name);
            if (forward_input_it == forward_inputs_by_name.end()) {
                throw std::invalid_argument("CudaKernelExpression backward kernel '" + backward.kernel->name() + "' input '" +
                                            backward_input.name +
                                            "' must either be the configured upstream-gradient input or have the same name as a forward "
                                            "kernel input.");
            }
            const TensorParamSpec& forward_input = *forward_input_it->second;
            if (backward_input.kind != forward_input.kind || backward_input.dtype != forward_input.dtype) {
                throw std::invalid_argument("CudaKernelExpression backward kernel input '" + backward_input.name +
                                            "' must match the corresponding forward input kind and dtype.");
            }
        }
        if (upstream_spec == nullptr) {
            throw std::invalid_argument("CudaKernelExpression backward kernel '" + backward.kernel->name() +
                                        "' is missing configured upstream-gradient input '" + backward.upstream_gradient_input_name + "'.");
        }
        if (forward_inputs_by_name.contains(backward.upstream_gradient_input_name)) {
            throw std::invalid_argument("CudaKernelExpression backward upstream-gradient input name '" +
                                        backward.upstream_gradient_input_name +
                                        "' must not collide with a forward-kernel input name.");
        }
        if (upstream_spec->kind != TensorParamSpec::Kind::Tensor) {
            throw std::invalid_argument("CudaKernelExpression backward upstream-gradient input must be a tensor input.");
        }
        if (upstream_spec->dtype != forward_output_it->second->dtype) {
            throw std::invalid_argument("CudaKernelExpression backward upstream-gradient input dtype must match forward output '" +
                                        backward.forward_output_name + "'.");
        }

        std::unordered_map<std::string, const OutputParamSpec*> backward_outputs_by_name;
        for (const OutputParamSpec& output : backward.kernel->outputs()) {
            backward_outputs_by_name.emplace(output.name, &output);
        }
        if (backward.input_gradients.size() != backward_outputs_by_name.size()) {
            throw std::invalid_argument("CudaKernelExpression backward kernel outputs must each be mapped to exactly one forward input gradient.");
        }
        std::unordered_set<std::string> gradient_targets;
        for (const auto& [backward_output_name, forward_input_name] : backward.input_gradients) {
            auto backward_output_it = backward_outputs_by_name.find(backward_output_name);
            if (backward_output_it == backward_outputs_by_name.end()) {
                throw std::invalid_argument("CudaKernelExpression backward gradient mapping references unknown backward output '" +
                                            backward_output_name + "'.");
            }
            auto forward_input_it = forward_inputs_by_name.find(forward_input_name);
            if (forward_input_it == forward_inputs_by_name.end()) {
                throw std::invalid_argument("CudaKernelExpression backward gradient mapping references unknown forward input '" +
                                            forward_input_name + "'.");
            }
            if (forward_input_it->second->kind != TensorParamSpec::Kind::Tensor) {
                throw std::invalid_argument("CudaKernelExpression backward gradients may only target tensor-valued forward inputs: '" +
                                            forward_input_name + "'.");
            }
            if (!gradient_targets.insert(forward_input_name).second) {
                throw std::invalid_argument("CudaKernelExpression backward kernel maps more than one output to forward input gradient '" +
                                            forward_input_name + "'.");
            }
            if (backward_output_it->second->dtype != forward_input_it->second->dtype) {
                throw std::invalid_argument("CudaKernelExpression backward output '" + backward_output_name +
                                            "' dtype must match target forward input '" + forward_input_name + "'.");
            }
        }
    }

    return CudaKernelExpression(name_, source_, entry_, inputs_, outputs_, scalars_, launch_fn_, launch_spec_, backward_specs_, true);
}

CudaKernelExpression::CudaKernelExpression(std::string name,
                                           std::string source,
                                           std::string entry,
                                           std::vector<TensorParamSpec> inputs,
                                           std::vector<OutputParamSpec> outputs,
                                           std::vector<ScalarParamSpec> scalars,
                                           LaunchFn launch_fn,
                                           std::optional<LaunchSpec> launch_spec,
                                           std::vector<BackwardSpec> backward_specs,
                                           bool loaded_source_compilation_allowed)
    : name_(std::move(name)),
      source_(std::move(source)),
      entry_(std::move(entry)),
      inputs_(std::move(inputs)),
      outputs_(std::move(outputs)),
      scalars_(std::move(scalars)),
      launch_fn_(std::move(launch_fn)),
      launch_spec_(std::move(launch_spec)),
      backward_specs_(std::move(backward_specs)),
      loaded_source_compilation_allowed_(loaded_source_compilation_allowed) {}

const CudaKernelExpression::BackwardSpec* CudaKernelExpression::backwardSpecForOutput(const std::string& output_name) const {
    for (const BackwardSpec& spec : backward_specs_) {
        if (spec.forward_output_name == output_name) {
            return &spec;
        }
    }
    return nullptr;
}

std::string CudaKernelExpression::cacheSignature() const {
    std::ostringstream oss;
    oss << "name=" << name_ << "\n";
    oss << "entry=" << entry_ << "\n";
    oss << "source_hash=" << stableSourceHash(source_) << "\n";
    oss << "inputs=";
    for (const TensorParamSpec& input : inputs_) {
        oss << input.name << ":" << inputKindName(input.kind) << ":" << dtypeName(input.dtype) << ";";
    }
    oss << "\noutputs=";
    for (const OutputParamSpec& output : outputs_) {
        oss << output.name << ":" << dtypeName(output.dtype) << ":";
        if (!output.like_input_name.empty()) {
            oss << "like(" << output.like_input_name << ")";
        } else {
            oss << "shape(";
            for (const DimExpr& dim : output.shape) {
                oss << dim.describe() << ",";
            }
            oss << ")";
        }
        oss << ";";
    }
    // A scalar's value is part of what the kernel computes: two kernels that differ only in a scalar constant are
    // different expressions (canonicalize and expressionHash use this signature as the kernel's identity).
    oss << "\nscalars=";
    for (const ScalarParamSpec& scalar : scalars_) {
        oss << scalar.name << ":" << static_cast<int>(scalar.type) << "=";
        std::visit(
            [&](const auto& value) {
                using T = std::decay_t<decltype(value)>;
                if constexpr (std::is_same_v<T, DimExpr>) {
                    oss << "dim(" << value.describe() << ")";
                } else if constexpr (std::is_floating_point_v<T>) {
                    oss << (std::is_same_v<T, float> ? "f" : "d") << std::hexfloat << value << std::defaultfloat;
                } else {
                    oss << (std::is_signed_v<T> ? "i" : "u") << sizeof(T) * 8 << ":" << value;
                }
            },
            scalar.value);
        oss << ";";
    }
    if (launch_spec_.has_value()) {
        oss << "\nlaunch=" << launch_spec_->architectureJson().dump();
    } else {
        oss << "\nlaunch=<runtime_callback>";
    }
    // So is how its gradient is taken.
    oss << "\nbackward=";
    for (const BackwardSpec& backward : backward_specs_) {
        if (!backward.kernel) {
            throw std::runtime_error("CudaKernelExpression '" + name_ + "' contains a null backward kernel.");
        }
        std::vector<std::pair<std::string, std::string>> gradients(backward.input_gradients.begin(), backward.input_gradients.end());
        std::sort(gradients.begin(), gradients.end());
        const std::string kernel_signature = backward.kernel->cacheSignature();
        oss << "{output=" << backward.forward_output_name << ";upstream=" << backward.upstream_gradient_input_name << ";gradients=";
        for (const auto& [backward_output, forward_input] : gradients) {
            oss << backward_output << "->" << forward_input << ",";
        }
        oss << ";kernel=" << kernel_signature.size() << ":" << kernel_signature << "}";
    }
    return oss.str();
}

std::string cudaKernelExpressionCompiledSourceForInspection(const std::string& user_source) {
    return customKernelCompiledSource(user_source);
}

std::string CudaKernelExpression::compiledSource() const { return customKernelCompiledSource(source_); }

CudaKernelExpression::SourceInfo CudaKernelExpression::sourceInfo() const {
    const std::string compiled = compiledSource();
    return SourceInfo{
        .name = name_,
        .entrypoint = entry_,
        .source = source_,
        .compiled_source = compiled,
        .source_hash = stableSourceHash(compiled),
        .loaded_source_compilation_allowed = loaded_source_compilation_allowed_,
    };
}

std::vector<CudaKernelExpression::SourceInfo> CudaKernelExpression::sourceInfos() const {
    std::vector<SourceInfo> result;
    result.push_back(sourceInfo());
    for (const BackwardSpec& backward : backward_specs_) {
        if (!backward.kernel) {
            throw std::runtime_error("CudaKernelExpression '" + name_ + "' contains a null backward kernel.");
        }
        std::vector<SourceInfo> nested = backward.kernel->sourceInfos();
        for (SourceInfo& info : nested) {
            result.push_back(std::move(info));
        }
    }
    return result;
}

json CudaKernelExpression::architectureJson() const {
    if (!launch_spec_.has_value()) {
        throw std::runtime_error("CudaKernelExpression '" + name_ +
                                 "' was built with a non-serializable launch callback. Use launchGrid1D(...) for CudaKernelExpressions "
                                 "that may be saved/loaded.");
    }

    json j;
    j["schema_version"] = 1;
    j["name"] = name_;
    j["source"] = source_;
    j["entry"] = entry_;
    j["compiled_source_hash"] = stableSourceHash(compiledSource());
    j["loaded_source_compilation_allowed"] = loaded_source_compilation_allowed_;

    j["inputs"] = json::array();
    for (const TensorParamSpec& input : inputs_) {
        j["inputs"].push_back(json{{"name", input.name}, {"dtype", input.dtype}, {"kind", tensorParamKindName(input.kind)}});
    }

    j["outputs"] = json::array();
    for (const OutputParamSpec& output : outputs_) {
        json output_json{{"name", output.name}, {"dtype", output.dtype}};
        if (!output.like_input_name.empty()) {
            output_json["like_input_name"] = output.like_input_name;
        } else {
            output_json["shape"] = json::array();
            for (const DimExpr& dim : output.shape) {
                output_json["shape"].push_back(dim.architectureJson());
            }
        }
        j["outputs"].push_back(std::move(output_json));
    }

    auto scalar_value_to_json = [](const ScalarParamSpec& scalar) {
        return std::visit(
            [](const auto& v) -> json {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, DimExpr>) {
                    return json{{"kind", "dim_expr"}, {"value", v.architectureJson()}};
                } else {
                    return json{{"kind", "literal"}, {"value", v}};
                }
            },
            scalar.value);
    };

    j["scalars"] = json::array();
    for (const ScalarParamSpec& scalar : scalars_) {
        j["scalars"].push_back(json{{"name", scalar.name}, {"dtype", scalar.type}, {"value", scalar_value_to_json(scalar)}});
    }

    j["launch"] = launch_spec_->architectureJson();
    if (!backward_specs_.empty()) {
        j["backward"] = json::array();
        for (const BackwardSpec& backward : backward_specs_) {
            if (!backward.kernel) {
                throw std::runtime_error("CudaKernelExpression '" + name_ + "' contains a null backward kernel.");
            }
            json input_gradients = json::object();
            for (const auto& [backward_output_name, forward_input_name] : backward.input_gradients) {
                input_gradients[backward_output_name] = forward_input_name;
            }
            j["backward"].push_back(json{{"forward_output_name", backward.forward_output_name},
                                         {"upstream_gradient_input_name", backward.upstream_gradient_input_name},
                                         {"input_gradients", std::move(input_gradients)},
                                         {"kernel", backward.kernel->architectureJson()}});
        }
    }
    return j;
}

CudaKernelExpression CudaKernelExpression::deserialize(const json& j, bool allow_unsafe_loaded_cuda_source) {
    // backward is present exactly when the kernel has backward kernels; the version does not say so.
    const int schema_version = j.at("schema_version").get<int>();
    if (schema_version != 1) {
        throw std::runtime_error("Unsupported CudaKernelExpression schema_version: " + std::to_string(schema_version));
    }

    Builder builder(j.at("name").get<std::string>());
    if (!j.contains("source")) {
        throw std::runtime_error(
            "CudaKernelExpression serialized kernel does not contain plaintext CUDA source. Encrypted CUDA source must be verified and "
            "decrypted by ExpressionDefinition::deserialize before individual kernels are deserialized.");
    }
    builder.source(j.at("source").get<std::string>());
    builder.entry(j.at("entry").get<std::string>());

    for (const json& input_json : j.at("inputs")) {
        const std::string name = input_json.at("name").get<std::string>();
        const DataType dtype = input_json.at("dtype").get<DataType>();
        const TensorParamSpec::Kind kind = tensorParamKindFromName(input_json.at("kind").get<std::string>());
        switch (kind) {
            case TensorParamSpec::Kind::Tensor:
                builder.input(name, dtype);
                break;
            case TensorParamSpec::Kind::TensorRuntimeScalar:
                builder.tensorRuntimeScalarInput(name, dtype);
                break;
            case TensorParamSpec::Kind::HostRuntimeScalar:
                builder.hostRuntimeScalarInput(name, dtype);
                break;
        }
    }

    for (const json& output_json : j.at("outputs")) {
        const std::string name = output_json.at("name").get<std::string>();
        const DataType dtype = output_json.at("dtype").get<DataType>();
        if (output_json.contains("like_input_name")) {
            builder.outputLike(name, dtype, output_json.at("like_input_name").get<std::string>());
        } else {
            std::vector<DimExpr> shape;
            for (const json& dim_json : output_json.at("shape")) {
                shape.push_back(DimExpr::deserialize(dim_json));
            }
            builder.output(name, dtype, std::move(shape));
        }
    }

    auto parse_scalar_value = [](DataType dtype,
                                 const json& value_json) -> std::variant<int32_t, uint32_t, int64_t, uint64_t, float, double, DimExpr> {
        const std::string kind = value_json.at("kind").get<std::string>();
        if (kind == "dim_expr") {
            return DimExpr::deserialize(value_json.at("value"));
        }
        if (kind != "literal") {
            throw std::runtime_error("Unknown CudaKernelExpression scalar value kind in serialized expression: " + kind);
        }
        switch (dtype) {
            case DataType::INT32:
                return value_json.at("value").get<int32_t>();
            case DataType::UINT32:
                return value_json.at("value").get<uint32_t>();
            case DataType::INT64:
                return value_json.at("value").get<int64_t>();
            case DataType::UINT64:
                return value_json.at("value").get<uint64_t>();
            case DataType::FP32:
                return value_json.at("value").get<float>();
            case DataType::FP64:
                return value_json.at("value").get<double>();
            default:
                throw std::runtime_error("Unsupported CudaKernelExpression scalar dtype in serialized expression: " + dtypeName(dtype));
        }
    };

    for (const json& scalar_json : j.at("scalars")) {
        const std::string name = scalar_json.at("name").get<std::string>();
        const DataType dtype = scalar_json.at("dtype").get<DataType>();
        builder.scalar(name, dtype, parse_scalar_value(dtype, scalar_json.at("value")));
    }

    LaunchSpec launch_spec = LaunchSpec::deserialize(j.at("launch"));
    builder.launchGrid1D(launch_spec.elements, launch_spec.block_size, launch_spec.dynamic_shared_bytes);

    if (j.contains("backward")) {
        if (!j.at("backward").is_array()) {
            throw std::runtime_error("CudaKernelExpression serialized backward field must be an array.");
        }
        for (const json& backward_json : j.at("backward")) {
            std::unordered_map<std::string, std::string> input_gradients;
            for (auto it = backward_json.at("input_gradients").begin(); it != backward_json.at("input_gradients").end(); ++it) {
                input_gradients.emplace(it.key(), it.value().get<std::string>());
            }
            builder.backward(backward_json.at("forward_output_name").get<std::string>(),
                             CudaKernelExpression::deserialize(backward_json.at("kernel"), allow_unsafe_loaded_cuda_source),
                             backward_json.at("upstream_gradient_input_name").get<std::string>(),
                             std::move(input_gradients));
        }
    }

    CudaKernelExpression result = builder.build();
    result.loaded_source_compilation_allowed_ = allow_unsafe_loaded_cuda_source;

    const std::string expected_hash = j.at("compiled_source_hash").get<std::string>();
    if (expected_hash != stableSourceHash(result.compiledSource())) {
        throw std::runtime_error("CudaKernelExpression compiled_source_hash mismatch for loaded kernel '" + result.name_ + "'.");
    }

    return result;
}

std::vector<std::vector<uint64_t>> CudaKernelExpression::inferOutputShapesFromInputShapes(
    const std::unordered_map<std::string, std::vector<uint64_t>>& input_shapes) const {
    std::vector<std::vector<uint64_t>> result;
    result.reserve(outputs_.size());
    std::unordered_map<std::string, std::vector<uint64_t>> shapes = input_shapes;

    for (const OutputParamSpec& output : outputs_) {
        std::vector<uint64_t> dims;
        if (!output.like_input_name.empty()) {
            auto it = shapes.find(output.like_input_name);
            if (it == shapes.end()) {
                throw std::runtime_error("CudaKernelExpression output '" + output.name + "' is like unknown input shape '" +
                                         output.like_input_name + "'.");
            }
            dims = it->second;
        } else {
            dims.reserve(output.shape.size());
            for (const DimExpr& dim : output.shape) {
                dims.push_back(dim.resolve(shapes));
            }
        }
        shapes.emplace(output.name, dims);
        result.push_back(std::move(dims));
    }

    return result;
}

std::shared_ptr<CompiledCudaKernel> CudaKernelExpression::compile(int device_num) const {
    if (!loaded_source_compilation_allowed_) {
        throw std::runtime_error(
            "Refusing to compile CudaKernelExpression '" + name_ +
            "' because its CUDA source was loaded from a serialized model. Custom CUDA source in loaded models is unsafe code execution. "
            "If you will be running it, you should then load it with "
            "allow_unsafe_loaded_cuda_source=true, the trusted Ed25519 public key, and the AES-256-GCM source decryption "
            "key that were provided when the model was saved. Signature verification provides evidence of the identity of the signed CUDA "
            "manifest. You should inspect the resultant CUDA source.");
    }

    EquationSignature sig =
        buildSignature(static_cast<uint32_t>(inputs_.size() + outputs_.size() + scalars_.size()), device_num);
    const std::string compiled_source = customKernelCompiledSource(source_);
    const std::string key = customKernelCacheKey(name_, compiled_source, entry_, sig);

    if (auto hit = cacheLookup(key)) {
        return hit;
    }

    ScopedGpu scoped_gpu(device_num);
    ensureCudaContextCurrentForCudaKernelExpression(device_num);

    std::vector<char> ltoir = EquationCompiler::compileToLtoIr(compiled_source, entry_, sig);
    std::vector<char> cubin = EquationCompiler::linkToCubin(ltoir, sig);

    auto compiled = std::make_shared<CompiledCudaKernel>();
    compiled->cache_key = key;
    compiled->kernel_name = entry_;
    compiled->device_num = device_num;
    {
        // Lazy loading allocates at cuModuleGetFunction, so the census measures both.
        ThorImplementation::ScopedGpuModuleLoadMeasurement moduleLoadMeasurement;
        compiled->module = LoadedCudaModule::load(cubin, device_num);
        compiled->kernel = compiled->module.function(entry_.c_str());
    }
    cacheInsert(key, compiled);
    return compiled;
}

std::unordered_map<std::string, Tensor> CudaKernelExpression::allocateAndValidateOutputs(
    const std::unordered_map<std::string, Tensor>& inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes,
    const TensorPlacement& placement) const {
    std::unordered_map<std::string, Tensor> all_tensors = inputs;
    std::unordered_map<std::string, Tensor> outputs;
    outputs.reserve(outputs_.size());

    for (const OutputParamSpec& spec : outputs_) {
        std::vector<uint64_t> dims;
        if (!spec.like_input_name.empty()) {
            const Tensor& like = lookupTensor(inputs, spec.like_input_name, "output-like shape");
            dims = like.getDimensions();
        } else {
            dims.reserve(spec.shape.size());
            for (const DimExpr& dim : spec.shape) {
                dims.push_back(dim.resolve(all_tensors));
            }
        }

        auto requested_it = requested_output_shapes.find(spec.name);
        if (requested_it != requested_output_shapes.end() && !requested_it->second.empty()) {
            if (requested_it->second != dims) {
                throw std::runtime_error("CudaKernelExpression requested output shape for '" + spec.name + "' does not match spec.");
            }
        }

        auto pre_it = preallocated_outputs.find(spec.name);
        Tensor output;
        if (pre_it != preallocated_outputs.end()) {
            output = pre_it->second;
            validateDenseContiguous(output, spec.name, "output");
            if (output.getDataType() != spec.dtype) {
                throw std::runtime_error("CudaKernelExpression output '" + spec.name + "' dtype mismatch. Got " +
                                         dtypeName(output.getDataType()) + ", expected " + dtypeName(spec.dtype) + ".");
            }
            if (output.getDimensions() != dims) {
                // A destination reached through a reshape alias holds the same dense elements in another shape.
                const auto count = [](const std::vector<uint64_t>& d) {
                    return std::accumulate(d.begin(), d.end(), uint64_t{1}, std::multiplies<uint64_t>());
                };
                if (count(output.getDimensions()) != count(dims)) {
                    throw std::runtime_error("CudaKernelExpression output '" + spec.name + "' shape mismatch.");
                }
                output.reshape(dims);
            }
        } else {
            output = Tensor(placement, TensorDescriptor(spec.dtype, dims));
        }

        outputs.emplace(spec.name, output);
        all_tensors.emplace(spec.name, output);
    }

    for (const auto& [name, _] : preallocated_outputs) {
        bool known = std::any_of(outputs_.begin(), outputs_.end(), [&](const OutputParamSpec& spec) { return spec.name == name; });
        if (!known) {
            throw std::runtime_error("CudaKernelExpression received unknown preallocated output: " + name);
        }
    }

    return outputs;
}

CudaKernelScalarValue CudaKernelExpression::resolveScalar(const ScalarParamSpec& scalar,
                                                          const std::unordered_map<std::string, Tensor>& tensors) const {
    auto numeric_u64 = [&]() -> uint64_t {
        return std::visit(
            [&](const auto& v) -> uint64_t {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, DimExpr>) {
                    return v.resolve(tensors);
                } else {
                    if constexpr (std::is_floating_point_v<T>) {
                        if (v < 0.0) {
                            throw std::runtime_error("CudaKernelExpression cannot convert negative floating scalar to unsigned value.");
                        }
                    } else if constexpr (std::is_signed_v<T>) {
                        if (v < 0) {
                            throw std::runtime_error("CudaKernelExpression cannot convert negative signed scalar to unsigned value.");
                        }
                    }
                    return static_cast<uint64_t>(v);
                }
            },
            scalar.value);
    };

    auto numeric_i64 = [&]() -> int64_t {
        return std::visit(
            [&](const auto& v) -> int64_t {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, DimExpr>) {
                    const uint64_t u = v.resolve(tensors);
                    if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                        throw std::runtime_error("CudaKernelExpression scalar expression exceeds int64_t range for scalar '" + scalar.name +
                                                 "'.");
                    }
                    return static_cast<int64_t>(u);
                } else {
                    return static_cast<int64_t>(v);
                }
            },
            scalar.value);
    };

    switch (scalar.type) {
        case DataType::INT32: {
            const int64_t v = numeric_i64();
            if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
                throw std::runtime_error("CudaKernelExpression scalar '" + scalar.name + "' is outside int32 range.");
            }
            return static_cast<int32_t>(v);
        }
        case DataType::UINT32: {
            const uint64_t v = numeric_u64();
            if (v > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("CudaKernelExpression scalar '" + scalar.name + "' is outside uint32 range.");
            }
            return static_cast<uint32_t>(v);
        }
        case DataType::INT64:
            return numeric_i64();
        case DataType::UINT64:
            return numeric_u64();
        case DataType::FP32:
            return std::visit(
                [&](const auto& v) -> float {
                    using T = std::decay_t<decltype(v)>;
                    if constexpr (std::is_same_v<T, DimExpr>) {
                        return static_cast<float>(v.resolve(tensors));
                    } else {
                        return static_cast<float>(v);
                    }
                },
                scalar.value);
        case DataType::FP64:
            return std::visit(
                [&](const auto& v) -> double {
                    using T = std::decay_t<decltype(v)>;
                    if constexpr (std::is_same_v<T, DimExpr>) {
                        return static_cast<double>(v.resolve(tensors));
                    } else {
                        return static_cast<double>(v);
                    }
                },
                scalar.value);
        default:
            throw std::runtime_error("CudaKernelExpression scalar '" + scalar.name + "' has unsupported dtype '" + dtypeName(scalar.type) +
                                     "'.");
    }
}

std::shared_ptr<StampedCudaKernel> CudaKernelExpression::stampCompiled(
    const std::shared_ptr<CompiledCudaKernel>& compiled,
    const std::unordered_map<std::string, Tensor>& bound_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes,
    const Stream& stream,
    std::unordered_map<std::string, Tensor>& resolved_outputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const {
    if (!compiled) {
        throw std::runtime_error("CudaKernelExpression::stampCompiled requires a compiled kernel.");
    }
    size_t expected_tensor_inputs = 0;
    size_t expected_tensor_runtime_scalars = 0;
    size_t expected_host_runtime_scalars = 0;
    std::unordered_set<std::string> expected_tensor_names;
    std::unordered_set<std::string> expected_tensor_scalar_names;
    std::unordered_set<std::string> expected_host_scalar_names;
    for (const TensorParamSpec& input : inputs_) {
        switch (input.kind) {
            case TensorParamSpec::Kind::Tensor:
                ++expected_tensor_inputs;
                expected_tensor_names.insert(input.name);
                break;
            case TensorParamSpec::Kind::TensorRuntimeScalar:
                ++expected_tensor_runtime_scalars;
                expected_tensor_scalar_names.insert(input.name);
                break;
            case TensorParamSpec::Kind::HostRuntimeScalar:
                ++expected_host_runtime_scalars;
                expected_host_scalar_names.insert(input.name);
                break;
            default:
                throw std::runtime_error("CudaKernelExpression encountered unknown input parameter kind.");
        }
    }
    if (bound_inputs.size() != expected_tensor_inputs) {
        throw std::invalid_argument("CudaKernelExpression tensor input count mismatch. Expected {" +
                                    joinNames(std::vector<std::string>(expected_tensor_names.begin(), expected_tensor_names.end())) + "}.");
    }
    if (tensor_scalar_inputs.size() != expected_tensor_runtime_scalars) {
        throw std::invalid_argument(
            "CudaKernelExpression tensor runtime scalar input count mismatch. Expected {" +
            joinNames(std::vector<std::string>(expected_tensor_scalar_names.begin(), expected_tensor_scalar_names.end())) + "}.");
    }
    for (const auto& [name, _] : bound_inputs) {
        if (!expected_tensor_names.contains(name)) {
            throw std::invalid_argument("CudaKernelExpression received unexpected input tensor: " + name);
        }
    }
    for (const auto& [name, _] : tensor_scalar_inputs) {
        if (!expected_tensor_scalar_names.contains(name)) {
            throw std::invalid_argument("CudaKernelExpression received unexpected tensor runtime scalar input: " + name);
        }
    }

    TensorPlacement placement(TensorPlacement::MemDevices::GPU, stream.getGpuNum());
    resolved_outputs = allocateAndValidateOutputs(bound_inputs, preallocated_outputs, requested_output_shapes, placement);

    LaunchContext launch_context{bound_inputs, resolved_outputs, stream.getGpuNum()};
    CudaKernelLaunchConfig launch_config = launch_fn_ ? launch_fn_(launch_context) : launch_spec_->resolve(launch_context);

    std::unordered_map<std::string, Tensor> all_tensors = bound_inputs;
    for (const auto& [name, tensor] : resolved_outputs) {
        all_tensors.emplace(name, tensor);
    }

    std::vector<Tensor> ordered_inputs;
    ordered_inputs.reserve(expected_tensor_inputs);
    std::vector<TensorScalarBinding> ordered_tensor_scalars;
    ordered_tensor_scalars.reserve(expected_tensor_runtime_scalars);
    std::vector<Tensor> ordered_outputs;
    ordered_outputs.reserve(outputs_.size());
    (void)expected_host_runtime_scalars;

    std::vector<StampedCudaKernelParam> params;
    params.reserve(inputs_.size() + outputs_.size() + scalars_.size());

    int expected_device = stream.getGpuNum();
    for (const TensorParamSpec& spec : inputs_) {
        if (spec.kind == TensorParamSpec::Kind::Tensor) {
            const Tensor& input = lookupTensor(bound_inputs, spec.name, "kernel input parameter");
            validateDenseContiguous(input, spec.name, "input");
            if (input.getDataType() != spec.dtype) {
                throw std::runtime_error("CudaKernelExpression input '" + spec.name + "' dtype mismatch. Got " +
                                         dtypeName(input.getDataType()) + ", expected " + dtypeName(spec.dtype) + ".");
            }
            if (input.getPlacement().getDeviceNum() != expected_device) {
                throw std::runtime_error("CudaKernelExpression input '" + spec.name + "' GPU does not match stream GPU.");
            }
            const size_t idx = ordered_inputs.size();
            ordered_inputs.push_back(input);
            params.push_back(StampedCudaKernelParam{StampedCudaKernelParam::Kind::TensorInput, spec.name, idx, int32_t{0}});
        } else if (spec.kind == TensorParamSpec::Kind::HostRuntimeScalar) {
            validateHostRuntimeScalarDataType(spec.dtype);
            params.push_back(StampedCudaKernelParam{StampedCudaKernelParam::Kind::HostRuntimeScalar, spec.name, 0, float{0.0f}});
        } else {
            auto scalar_it = tensor_scalar_inputs.find(spec.name);
            if (scalar_it == tensor_scalar_inputs.end()) {
                throw std::runtime_error("CudaKernelExpression missing tensor runtime scalar input: " + spec.name);
            }
            const TensorScalarBinding& binding = scalar_it->second;
            if (!binding.buffer.isInitialized()) {
                throw std::runtime_error("CudaKernelExpression tensor runtime scalar '" + spec.name + "' buffer is not initialized.");
            }
            if (binding.buffer.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
                throw std::runtime_error("CudaKernelExpression tensor runtime scalar '" + spec.name + "' buffer must be on GPU.");
            }
            if (binding.buffer.getPlacement().getDeviceNum() != expected_device) {
                throw std::runtime_error("CudaKernelExpression tensor runtime scalar '" + spec.name + "' GPU does not match stream GPU.");
            }
            if (binding.sourceDType != spec.dtype) {
                throw std::runtime_error("CudaKernelExpression tensor runtime scalar '" + spec.name + "' dtype mismatch. Got " +
                                         dtypeName(binding.sourceDType) + ", expected " + dtypeName(spec.dtype) + ".");
            }
            const size_t elem_bytes = static_cast<size_t>(TensorDescriptor::getElementSizeInBytes(spec.dtype));
            if (binding.byteOffset + elem_bytes > binding.buffer.getArraySizeInBytes()) {
                throw std::runtime_error("CudaKernelExpression tensor runtime scalar '" + spec.name +
                                         "' binding exceeds backing buffer size.");
            }
            const size_t idx = ordered_tensor_scalars.size();
            ordered_tensor_scalars.push_back(binding);
            params.push_back(StampedCudaKernelParam{StampedCudaKernelParam::Kind::TensorRuntimeScalar, spec.name, idx, int32_t{0}});
        }
    }

    for (const OutputParamSpec& spec : outputs_) {
        const Tensor& output = lookupTensor(resolved_outputs, spec.name, "kernel output parameter");
        const size_t idx = ordered_outputs.size();
        ordered_outputs.push_back(output);
        params.push_back(StampedCudaKernelParam{StampedCudaKernelParam::Kind::TensorOutput, spec.name, idx, int32_t{0}});
    }

    for (const ScalarParamSpec& spec : scalars_) {
        params.push_back(StampedCudaKernelParam{StampedCudaKernelParam::Kind::Scalar, spec.name, 0, resolveScalar(spec, all_tensors)});
    }

    return std::make_shared<StampedCudaKernel>(
        compiled, ordered_inputs, ordered_tensor_scalars, ordered_outputs, params, launch_config, stream);
}

StampedExecutionPlan CudaKernelExpression::stamp(const std::unordered_map<std::string, Tensor>& bound_inputs,
                                                 const std::unordered_map<std::string, Tensor>& preallocated_outputs,
                                                 Stream& stream,
                                                 const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const {
    std::unordered_map<std::string, std::vector<uint64_t>> requested_output_shapes;
    std::unordered_map<std::string, Tensor> outputs;
    std::shared_ptr<StampedCudaKernel> stamped = stampCompiled(
        compile(stream.getGpuNum()), bound_inputs, preallocated_outputs, requested_output_shapes, stream, outputs, tensor_scalar_inputs);
    std::vector<StampedExecutionStage> stages;
    stages.emplace_back(stamped);
    return StampedExecutionPlan(std::move(stages), std::move(outputs), stream);
}

Outputs CudaKernelExpression::apply(const std::unordered_map<std::string, Expression>& input_exprs) const {
    if (input_exprs.size() != inputs_.size()) {
        std::vector<std::string> expected;
        expected.reserve(inputs_.size());
        for (const TensorParamSpec& input : inputs_) {
            expected.push_back(input.name);
        }
        throw std::invalid_argument("CudaKernelExpression apply input count mismatch. Expected {" + joinNames(expected) + "}.");
    }

    struct AdaptedRuntimeScalar {
        const LogicalExpressionNode* source = nullptr;
        DataType dtype = DataType::FP32;
        LogicalExpression adapted;
    };
    std::vector<AdaptedRuntimeScalar> adapted_runtime_scalars;

    auto adaptRuntimeScalarForAbi = [&](const LogicalExpression& input, DataType dtype) -> LogicalExpression {
        for (const AdaptedRuntimeScalar& cached : adapted_runtime_scalars) {
            if (cached.source == input.get() && cached.dtype == dtype) {
                return cached.adapted;
            }
        }

        const ExprNode& original = input->semantics();
        const bool already_adapted = original.input_tensor_dtype == dtype && original.compute_dtype == dtype &&
                                     original.output_dtype == dtype && original.backward_output_dtype == dtype &&
                                     original.backward_compute_dtype == dtype;
        if (already_adapted) {
            return input;
        }

        ExprNode semantics = original;
        semantics.input_tensor_dtype = dtype;
        semantics.compute_dtype = dtype;
        semantics.output_dtype = dtype;
        semantics.backward_output_dtype = dtype;
        semantics.backward_compute_dtype = dtype;
        LogicalExpression adapted = LogicalExpressionNode::create(std::move(semantics),
                                                                   input->dependencies(),
                                                                   input->inputBinding(),
                                                                   input->raggedRuntimeOffsetsBinding(),
                                                                   input->cudaKernelApplication());
        adapted_runtime_scalars.push_back(AdaptedRuntimeScalar{input.get(), dtype, adapted});
        return adapted;
    };

    std::vector<LogicalExpression> application_inputs;
    application_inputs.reserve(inputs_.size());
    for (const TensorParamSpec& input : inputs_) {
        auto it = input_exprs.find(input.name);
        if (it == input_exprs.end()) {
            throw std::invalid_argument("CudaKernelExpression apply missing input expression: " + input.name);
        }
        if (!it->second.node) {
            throw std::invalid_argument("CudaKernelExpression apply input expression has no logical root: " + input.name);
        }

        const ExprOp actual_op = it->second.node->op();
        if (input.kind == TensorParamSpec::Kind::TensorRuntimeScalar && actual_op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            throw std::invalid_argument("CudaKernelExpression input '" + input.name + "' expects Expression::tensorRuntimeScalar.");
        }
        if (input.kind == TensorParamSpec::Kind::HostRuntimeScalar && actual_op != ExprOp::RUNTIME_SCALAR) {
            throw std::invalid_argument("CudaKernelExpression input '" + input.name + "' expects Expression::runtimeScalar.");
        }
        if (input.kind == TensorParamSpec::Kind::Tensor &&
            (actual_op == ExprOp::TENSOR_RUNTIME_SCALAR || actual_op == ExprOp::RUNTIME_SCALAR)) {
            throw std::invalid_argument("CudaKernelExpression tensor input '" + input.name + "' received a runtime scalar expression.");
        }

        LogicalExpression logical_input = it->second.node;
        if (input.kind == TensorParamSpec::Kind::TensorRuntimeScalar || input.kind == TensorParamSpec::Kind::HostRuntimeScalar) {
            // Historical custom-CUDA construction stamped runtime-scalar leaf
            // dtypes to the ABI-declared dtype. Preserve that contract
            // immutably rather than mutating or physically cloning the input.
            logical_input = adaptRuntimeScalarForAbi(logical_input, input.dtype);
        }
        application_inputs.push_back(std::move(logical_input));
    }
    for (const auto& [name, _] : input_exprs) {
        const bool known = std::any_of(inputs_.begin(), inputs_.end(), [&](const TensorParamSpec& spec) { return spec.name == name; });
        if (!known) {
            throw std::invalid_argument("CudaKernelExpression apply received unexpected input expression: " + name);
        }
    }

    std::shared_ptr<const CudaKernelExpression> specification = std::make_shared<CudaKernelExpression>(*this);
    const LogicalCudaKernelApplicationPtr application =
        LogicalCudaKernelApplication::create(std::move(specification), std::move(application_inputs));

    std::vector<std::pair<std::string, Expression>> named_outputs;
    named_outputs.reserve(outputs_.size());
    for (uint32_t output_idx = 0; output_idx < outputs_.size(); ++output_idx) {
        ExprNode semantics{};
        semantics.op = ExprOp::CUDA_KERNEL_OUTPUT;
        semantics.cuda_kernel_output_index = output_idx;
        semantics.output_dtype = outputs_[output_idx].dtype;
        semantics.compute_dtype = outputs_[output_idx].dtype;
        semantics.backward_output_dtype = outputs_[output_idx].dtype;
        semantics.backward_compute_dtype = outputs_[output_idx].dtype;

        LogicalExpression logical_output = LogicalExpressionNode::create(std::move(semantics),
                                                                          {},
                                                                          std::nullopt,
                                                                          std::nullopt,
                                                                          application);
        named_outputs.emplace_back(outputs_[output_idx].name, Expression(std::move(logical_output)));
    }

    return Expression::outputs(named_outputs);
}

DynamicExpression CudaKernelExpression::asDynamicExpression() const {
    std::unordered_map<std::string, Expression> expression_inputs;
    expression_inputs.reserve(inputs_.size());
    std::vector<std::string> expected_inputs;
    expected_inputs.reserve(inputs_.size());
    for (const TensorParamSpec& input : inputs_) {
        if (input.kind == TensorParamSpec::Kind::TensorRuntimeScalar) {
            expression_inputs.emplace(input.name, Expression::tensorRuntimeScalar(input.name, input.dtype, input.dtype));
        } else if (input.kind == TensorParamSpec::Kind::HostRuntimeScalar) {
            expression_inputs.emplace(input.name, Expression::runtimeScalar(input.name, input.dtype, input.dtype));
        } else {
            expression_inputs.emplace(input.name, Expression::input(input.name, input.dtype, input.dtype));
        }
        expected_inputs.push_back(input.name);
    }

    Outputs outputs = apply(expression_inputs);
    ExpressionDefinition definition = ExpressionDefinition::fromOutputs(outputs);
    definition.expected_input_names = expected_inputs;
    definition.expected_output_names.clear();
    definition.expected_output_names.reserve(outputs_.size());
    for (const OutputParamSpec& output : outputs_) {
        definition.expected_output_names.push_back(output.name);
    }
    return DynamicExpression::fromExpressionDefinition(definition);
}

}  // namespace ThorImplementation
