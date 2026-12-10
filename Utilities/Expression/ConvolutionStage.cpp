#include "Utilities/Expression/ConvolutionStage.h"
#include "Utilities/Expression/CudnnFusedConv1dProbe.h"

#include <cudnn_frontend.h>

#include <chrono>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "Utilities/Common/CudnnFrontendPlanContest.h"
#include "Utilities/CudaDriver/CudaGraph.h"
#include "Utilities/Expression/ConvolutionKernelValidation.h"
#include "Utilities/Expression/ConvolutionWorkspacePolicy.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StampedEquationInternal.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnTensorContract.h"

// The compile functions came from EquationCompiler.cpp, which uses namespace std.
using namespace std;

namespace ThorImplementation {

namespace fe = cudnn_frontend;

namespace {

constexpr int64_t CUDNN_FRONTEND_CONV_X_UID = 7'100'001;

constexpr int64_t CUDNN_FRONTEND_CONV_W_UID = 7'100'002;

constexpr int64_t CUDNN_FRONTEND_CONV_Y_UID = 7'100'003;

static bool thorConvolutionDiagnosticsEnabled() {
    const char* value = std::getenv("THOR_CONVOLUTION_DIAGNOSTICS");
    return value != nullptr && value[0] != '\0' && std::string(value) != "0";
}

// THOR_CONVOLUTION_DIAGNOSTICS: 1 prints each selection; 2 / verbose / full adds every candidate's score; 3 / trace
// also prints every convolution execution.
static bool thorConvolutionDiagnosticsTrace() {
    const char* value = std::getenv("THOR_CONVOLUTION_DIAGNOSTICS");
    if (value == nullptr) {
        return false;
    }
    const std::string mode(value);
    return mode == "3" || mode == "trace" || mode == "TRACE";
}

static bool thorConvolutionDiagnosticsVerbose() {
    const char* value = std::getenv("THOR_CONVOLUTION_DIAGNOSTICS");
    if (value == nullptr) {
        return false;
    }
    const std::string mode(value);
    return mode == "2" || mode == "verbose" || mode == "VERBOSE" || mode == "full" || mode == "FULL" ||
           thorConvolutionDiagnosticsTrace();
}

}  // namespace

// CudnnConvolutionLaunch (ConvolutionStage.h).
struct CudnnConvolutionLaunch {
    // cuDNN Frontend's variant pack takes a non-const map; the mutex guards it with the graph state.
    std::mutex mutex;
    std::unordered_map<int64_t, void*> tensor_pack;
    CudnnConvolutionGraphMode graph_mode = CudnnConvolutionGraphMode::AUTO;
    std::optional<CudaGraphExecutable> graph;
    void* graph_workspace = nullptr;
    uint64_t captures = 0;
    bool capture_failed = false;
    // Direct runs so far: the first does a fresh executable's one-time setup; AUTO times the second.
    uint32_t direct_runs = 0;
    // AUTO: the second run's queueing time, and whether it is worth a graph (decided after that run).
    double direct_host_us = -1.0;
    bool graph_decided = false;
    bool graph_worthwhile = false;
};

// THOR_CONVOLUTION_CUDA_GRAPH at stamp: 0 off, 1 always, unset or anything else automatic.
static CudnnConvolutionGraphMode thorConvolutionCudaGraphMode() {
    const char* value = std::getenv("THOR_CONVOLUTION_CUDA_GRAPH");
    if (value != nullptr && std::string(value) == "0") {
        return CudnnConvolutionGraphMode::OFF;
    }
    if (value != nullptr && std::string(value) == "1") {
        return CudnnConvolutionGraphMode::ALWAYS;
    }
    return CudnnConvolutionGraphMode::AUTO;
}

// True while `stream` is capturing into a CUDA graph (or its status can't be read: then don't start a capture on it).
static bool streamCapturing(const Stream& stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaError_t query = cudaStreamIsCapturing(stream.getStream(), &status);
    if (query != cudaSuccess) {
        (void)cudaGetLastError();
        return true;
    }
    return status != cudaStreamCaptureStatusNone;
}

bool cudnnConvolutionGraphWorthwhile(double direct_host_us) { return direct_host_us >= kCudnnConvolutionGraphMinHostMicroseconds; }

static std::shared_ptr<CudnnConvolutionLaunch> makeConvolutionLaunch(std::unordered_map<int64_t, void*> tensor_pack) {
    auto launch = std::make_shared<CudnnConvolutionLaunch>();
    launch->tensor_pack = std::move(tensor_pack);
    launch->graph_mode = thorConvolutionCudaGraphMode();
    return launch;
}

static void executeFrontendConvolutionGraph(const BuiltConvolution& built,
                                            const Stream& run_stream,
                                            CudnnConvolutionLaunch& launch,
                                            const StageScratch& workspace,
                                            const char* op_name);

static CudnnFrontendConvolutionOwnershipDiagnostic convolutionOwnershipDiagnostic(
    const std::shared_ptr<BuiltConvolution>& built,
    const StageScratch& workspace,
    const std::shared_ptr<CudnnConvolutionLaunch>& launch) {
    if (!built || !built->frontend_plan.has_value()) {
        throw std::runtime_error("Convolution ownership diagnostic requires a prepared local cuDNN Frontend executable.");
    }
    CudnnFrontendConvolutionOwnershipDiagnostic diagnostic;
    diagnostic.selection = built->frontend_plan->selection();
    diagnostic.executable_id = built->frontend_plan->executableId();
    diagnostic.workspace_bytes = built->workspace_bytes;
    diagnostic.workspace_id = workspace.identity();
    diagnostic.workspace_scratch_stream_id = workspace.leaseStreamId();
    if (launch) {
        std::lock_guard<std::mutex> lock(launch->mutex);
        diagnostic.cuda_graph_mode = launch->graph_mode;
        diagnostic.cuda_graph_direct_host_us = launch->direct_host_us;
        diagnostic.cuda_graph_worthwhile = launch->graph_worthwhile;
        diagnostic.cuda_graph_captures = launch->captures;
        diagnostic.cuda_graph_workspace_id = launch->graph.has_value() ? reinterpret_cast<uintptr_t>(launch->graph_workspace) : 0;
        diagnostic.cuda_graph_capture_failed = launch->capture_failed;
    }
    return diagnostic;
}

// cuDNN Frontend's variant pack takes non-const pointers, the read-only operands' too.
static void* cudnnPackPointer(const Tensor& tensor) { return const_cast<void*>(static_cast<const void*>(tensor.getMemPtr<void>())); }

StampedConvolution::StampedConvolution(std::shared_ptr<CompiledConvolution> compiled,
                                       std::shared_ptr<BuiltConvolution> built,
                                       const Tensor& input,
                                       const Tensor& filter,
                                       const Tensor& output,
                                       const Stream& stream,
                                       StageScratch workspace)
    : compiled_convolution(std::move(compiled)),
      built_convolution(std::move(built)),
      input(input),
      filter(filter),
      output(output),
      stream(stream),
      workspace(std::move(workspace)),
      launch(makeConvolutionLaunch({{CUDNN_FRONTEND_CONV_X_UID, cudnnPackPointer(input)},
                                    {CUDNN_FRONTEND_CONV_W_UID, cudnnPackPointer(filter)},
                                    {CUDNN_FRONTEND_CONV_Y_UID, cudnnPackPointer(output)}})) {
    const char* operation = compiled_convolution && compiled_convolution->is_3d ? "CONV3D forward" : "CONV2D forward";
    requireCudnnContractTensor(input, operation, "input");
    requireCudnnContractTensor(filter, operation, "filter");
    requireCudnnContractTensor(output, operation, "output");
}

CudnnFrontendConvolutionOwnershipDiagnostic StampedConvolution::ownershipDiagnostic() const {
    return convolutionOwnershipDiagnostic(built_convolution, workspace, launch);
}

void StampedConvolution::run() { runOn(stream); }

void StampedConvolution::runOn(Stream& run_stream) const {
    if (!built_convolution) {
        throw std::runtime_error("StampedConvolution missing built convolution payload.");
    }
    if (run_stream != stream) {
        throw std::runtime_error(
            "StampedConvolution must execute on the same Stream used for stamping because Thor assigns its "
            "operation-local cuDNN Frontend plan to that stamping execution domain.");
    }

    executeFrontendConvolutionGraph(
        *built_convolution, run_stream, *launch, workspace, compiled_convolution->is_3d ? "CONV3D forward" : "CONV2D forward");
}

// The backward's variant pack: data gradient W = input, dY = grad_output, dX = output; filter gradient X = input,
// dY = grad_output, dW = output.
static std::unordered_map<int64_t, void*> backwardTensorPack(const std::shared_ptr<CompiledConvolutionBackward>& compiled,
                                                             const Tensor& input,
                                                             const Tensor& grad_output,
                                                             const Tensor& output) {
    if (!compiled) {
        throw std::runtime_error("StampedConvolutionBackward missing compiled convolution payload.");
    }
    if (compiled->op == ExprOp::CONV2D_BACKWARD_DATA || compiled->op == ExprOp::CONV3D_BACKWARD_DATA) {
        return {{CUDNN_FRONTEND_CONV_W_UID, cudnnPackPointer(input)},
                {CUDNN_FRONTEND_CONV_Y_UID, cudnnPackPointer(grad_output)},
                {CUDNN_FRONTEND_CONV_X_UID, cudnnPackPointer(output)}};
    }
    if (compiled->op == ExprOp::CONV2D_BACKWARD_FILTER || compiled->op == ExprOp::CONV3D_BACKWARD_FILTER) {
        return {{CUDNN_FRONTEND_CONV_X_UID, cudnnPackPointer(input)},
                {CUDNN_FRONTEND_CONV_Y_UID, cudnnPackPointer(grad_output)},
                {CUDNN_FRONTEND_CONV_W_UID, cudnnPackPointer(output)}};
    }
    throw std::runtime_error("StampedConvolutionBackward received unsupported cuDNN Frontend convolution backward op.");
}

StampedConvolutionBackward::StampedConvolutionBackward(std::shared_ptr<CompiledConvolutionBackward> compiled,
                                                       std::shared_ptr<BuiltConvolution> built,
                                                       const Tensor& input,
                                                       const Tensor& grad_output,
                                                       const Tensor& output,
                                                       const Stream& stream,
                                                       StageScratch workspace)
    : compiled_convolution_backward(std::move(compiled)),
      built_convolution(std::move(built)),
      input(input),
      grad_output(grad_output),
      output(output),
      stream(stream),
      workspace(std::move(workspace)),
      launch(makeConvolutionLaunch(backwardTensorPack(compiled_convolution_backward, input, grad_output, output))) {
    requireCudnnContractTensor(input, "Convolution backward", "input");
    requireCudnnContractTensor(grad_output, "Convolution backward", "grad_output");
    requireCudnnContractTensor(output, "Convolution backward", "output");
}

CudnnFrontendConvolutionOwnershipDiagnostic StampedConvolutionBackward::ownershipDiagnostic() const {
    return convolutionOwnershipDiagnostic(built_convolution, workspace, launch);
}

void StampedConvolutionBackward::run() { runOn(stream); }

void StampedConvolutionBackward::runOn(Stream& run_stream) const {
    if (!built_convolution) {
        throw std::runtime_error("StampedConvolutionBackward missing built convolution payload.");
    }
    if (run_stream != stream) {
        throw std::runtime_error(
            "StampedConvolutionBackward must execute on the same Stream used for stamping because Thor assigns its "
            "operation-local cuDNN Frontend plan to that stamping execution domain.");
    }
    if (!compiled_convolution_backward) {
        throw std::runtime_error("StampedConvolutionBackward missing compiled convolution payload.");
    }

    const ExprOp op = compiled_convolution_backward->op;
    const char* op_name = op == ExprOp::CONV2D_BACKWARD_DATA     ? "CONV2D backward-data"
                          : op == ExprOp::CONV3D_BACKWARD_DATA   ? "CONV3D backward-data"
                          : op == ExprOp::CONV2D_BACKWARD_FILTER ? "CONV2D backward-filter"
                                                                 : "CONV3D backward-filter";
    executeFrontendConvolutionGraph(*built_convolution, run_stream, *launch, workspace, op_name);
}

static fe::DataType_t toFrontendDataType(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
        case DataType::TF32:
            // cuDNN represents both strict FP32 and TF32 convolution compute with
            // FLOAT graph compute. Thor distinguishes the two through execution-plan
            // numerical-note filtering below; TF32 is never a storage dtype.
            return fe::DataType_t::FLOAT;
        case DataType::FP16:
            return fe::DataType_t::HALF;
        case DataType::BF16:
            return fe::DataType_t::BFLOAT16;
        case DataType::FP8_E4M3:
            return fe::DataType_t::FP8_E4M3;
        case DataType::FP8_E5M2:
            return fe::DataType_t::FP8_E5M2;
        case DataType::INT32:
            return fe::DataType_t::INT32;
        case DataType::INT64:
            return fe::DataType_t::INT64;
        default:
            throw std::runtime_error("Unsupported dtype for cuDNN Frontend convolution: " + TensorDescriptor::getElementTypeName(dtype));
    }
}

static std::vector<int64_t> toFrontendInt64Vector(const std::vector<uint64_t>& dims, const char* what) {
    std::vector<int64_t> out;
    out.reserve(dims.size());
    for (uint64_t dim : dims) {
        if (dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            throw std::runtime_error(std::string(what) + " dimension exceeds cuDNN Frontend int64 descriptor limit.");
        }
        out.push_back(static_cast<int64_t>(dim));
    }
    return out;
}

static std::vector<int64_t> packedFrontendStrides(const std::vector<int64_t>& dims) {
    std::vector<int64_t> strides(dims.size(), 1);
    for (int64_t i = static_cast<int64_t>(dims.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * dims[static_cast<size_t>(i + 1)];
    }
    return strides;
}

// Thor's convolution tensors are packed channels-last: data [N, spatial..., C], filters [K, taps..., C / groups].
// cuDNN's graph API has no layout field: it always lists a convolution operand's extents as (N, C, spatial...) and
// reads the memory layout from the strides alone. So a channels-last tensor is described by its extents in that order
// and the strides of its own packing (the channel stride 1); cuDNN then runs its channels-last kernels on the tensor
// as it lies in memory.
struct FrontendConvolutionDescriptor {
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
};

static FrontendConvolutionDescriptor frontendConvolutionDescriptor(const std::vector<uint64_t>& dims, const std::string& name) {
    const std::vector<int64_t> extents = toFrontendInt64Vector(dims, name.c_str());
    const std::vector<int64_t> strides = packedFrontendStrides(extents);
    FrontendConvolutionDescriptor descriptor;
    descriptor.dims = {extents.front(), extents.back()};
    descriptor.strides = {strides.front(), strides.back()};
    descriptor.dims.insert(descriptor.dims.end(), extents.begin() + 1, extents.end() - 1);
    descriptor.strides.insert(descriptor.strides.end(), strides.begin() + 1, strides.end() - 1);
    return descriptor;
}

static std::shared_ptr<fe::graph::Tensor_attributes> createFrontendConvolutionTensor(const std::shared_ptr<fe::graph::Graph>& graph,
                                                                                     const std::string& name,
                                                                                     int64_t uid,
                                                                                     const std::vector<uint64_t>& dims,
                                                                                     DataType dtype) {
    const FrontendConvolutionDescriptor descriptor = frontendConvolutionDescriptor(dims, name);
    return graph->tensor(fe::graph::Tensor_attributes()
                             .set_name(name)
                             .set_uid(uid)
                             .set_dim(descriptor.dims)
                             .set_stride(descriptor.strides)
                             .set_data_type(toFrontendDataType(dtype)));
}

static void setFrontendConvolutionOutputTensor(std::shared_ptr<fe::graph::Tensor_attributes>& tensor,
                                               const std::string& name,
                                               int64_t uid,
                                               const std::vector<uint64_t>& dims,
                                               DataType dtype) {
    const FrontendConvolutionDescriptor descriptor = frontendConvolutionDescriptor(dims, name);
    tensor->set_output(true)
        .set_name(name)
        .set_uid(uid)
        .set_dim(descriptor.dims)
        .set_stride(descriptor.strides)
        .set_data_type(toFrontendDataType(dtype));
}

static void validateConv3dSpatial(const ConvolutionSpatial3d& spatial) {
    if (spatial.stride_d <= 0 || spatial.stride_h <= 0 || spatial.stride_w <= 0) {
        throw std::runtime_error("Conv3D spatial descriptor stride must be positive.");
    }
    if (spatial.dilation_d <= 0 || spatial.dilation_h <= 0 || spatial.dilation_w <= 0) {
        throw std::runtime_error("Conv3D spatial descriptor dilation must be positive.");
    }
    if (spatial.pre_padding_d < 0 || spatial.pre_padding_h < 0 || spatial.pre_padding_w < 0 ||
        spatial.post_padding_d < 0 || spatial.post_padding_h < 0 || spatial.post_padding_w < 0) {
        throw std::runtime_error("Conv3D spatial descriptor padding must be non-negative.");
    }
}

static std::vector<int64_t> convolutionFrontendPrePadding(const ConvolutionSpatial3d& spatial) {
    return {static_cast<int64_t>(spatial.pre_padding_d),
            static_cast<int64_t>(spatial.pre_padding_h),
            static_cast<int64_t>(spatial.pre_padding_w)};
}

static std::vector<int64_t> convolutionFrontendPostPadding(const ConvolutionSpatial3d& spatial) {
    return {static_cast<int64_t>(spatial.post_padding_d),
            static_cast<int64_t>(spatial.post_padding_h),
            static_cast<int64_t>(spatial.post_padding_w)};
}

static std::vector<int64_t> convolutionFrontendPrePadding(const ConvolutionSpatial2d& spatial) {
    return {static_cast<int64_t>(spatial.pre_padding_h), static_cast<int64_t>(spatial.pre_padding_w)};
}

static std::vector<int64_t> convolutionFrontendPostPadding(const ConvolutionSpatial2d& spatial) {
    return {static_cast<int64_t>(spatial.post_padding_h), static_cast<int64_t>(spatial.post_padding_w)};
}

static std::vector<int64_t> convolutionFrontendStrides(const ConvolutionSpatial3d& spatial) {
    return {static_cast<int64_t>(spatial.stride_d),
            static_cast<int64_t>(spatial.stride_h),
            static_cast<int64_t>(spatial.stride_w)};
}

static std::vector<int64_t> convolutionFrontendStrides(const ConvolutionSpatial2d& spatial) {
    return {static_cast<int64_t>(spatial.stride_h), static_cast<int64_t>(spatial.stride_w)};
}

static std::vector<int64_t> convolutionFrontendDilations(const ConvolutionSpatial3d& spatial) {
    return {static_cast<int64_t>(spatial.dilation_d),
            static_cast<int64_t>(spatial.dilation_h),
            static_cast<int64_t>(spatial.dilation_w)};
}

static std::vector<int64_t> convolutionFrontendDilations(const ConvolutionSpatial2d& spatial) {
    return {static_cast<int64_t>(spatial.dilation_h), static_cast<int64_t>(spatial.dilation_w)};
}

static void checkFrontendStatus(cudnn_frontend::error_t status, const std::string& message) {
    if (!status.is_good()) {
        throw std::runtime_error(message + ": " + status.get_message());
    }
}

static void buildFrontendConvolutionCandidatePlans(fe::graph::Graph& graph,
                                                   const Stream& stream,
                                                   const char* op_name,
                                                   DataType compute_dtype,
                                                   DataType lhs_dtype,
                                                   DataType rhs_dtype) {
    ScopedGpu scopedGpu(stream.getGpuNum());
    checkFrontendStatus(graph.validate(), std::string("Failed to validate cuDNN Frontend ") + op_name + " graph");
    checkFrontendStatus(graph.build_operation_graph(stream.getCudnnHandle()),
                        std::string("Failed to build cuDNN Frontend ") + op_name + " operation graph");
    checkFrontendStatus(graph.create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::B, fe::HeurMode_t::FALLBACK}),
                        std::string("Failed to enumerate cuDNN Frontend ") + op_name + " execution plans");
    // Numerical-note policy (owner's decision, 2026-11-29):
    // - NONDETERMINISTIC engines (atomic split-K, mostly backward-filter) are allowed: Thor accepts library results
    //   that are not bitwise identical run to run when they are faster. Every winner still passes Thor's independent
    //   full-output oracle, which is what guards against cuDNN engines that return wrong answers.
    // - FP32 compute may use TF32 tensor cores (TENSOR_CORE is allowed), as TF32 compute always could. Neither may
    //   down-convert FP32 storage to FP16/BF16 or reduce below FP32 precision.
    // - FP16/BF16/FP8 storage with FP32 accumulation may use tensor cores, but not reduced-precision reduction.
    const bool fp32_compute_contract = compute_dtype == DataType::FP32 || compute_dtype == DataType::TF32;
    const bool any_operand_fp32 = lhs_dtype == DataType::FP32 || rhs_dtype == DataType::FP32;
    if (compute_dtype == DataType::TF32 || (fp32_compute_contract && any_operand_fp32)) {
        graph.deselect_numeric_notes(
            {fe::NumericalNote_t::DOWN_CONVERT_INPUTS, fe::NumericalNote_t::REDUCED_PRECISION_REDUCTION});
    } else if (fp32_compute_contract) {
        graph.deselect_numeric_notes({fe::NumericalNote_t::REDUCED_PRECISION_REDUCTION});
    }
    checkFrontendStatus(graph.check_support(stream.getCudnnHandle()),
                        std::string("Failed to check support for cuDNN Frontend ") + op_name + " execution plans");
}

namespace {

constexpr int64_t kConvolutionAutotuneMaxCandidatePlans = 16;

// The contest's candidate cap: kConvolutionAutotuneMaxCandidatePlans, or THOR_CONVOLUTION_AUTOTUNE_MAX_CANDIDATES (a
// positive integer) for diagnosis, e.g. to time every eligible plan and see whether a faster one sits past the cap.
int64_t convolutionAutotuneMaxCandidatePlans() {
    static const int64_t cap = [] {
        const char* value = std::getenv("THOR_CONVOLUTION_AUTOTUNE_MAX_CANDIDATES");
        if (value == nullptr || value[0] == '\0') {
            return kConvolutionAutotuneMaxCandidatePlans;
        }
        char* end = nullptr;
        const long long parsed = std::strtoll(value, &end, 10);
        if (end == value || *end != '\0' || parsed <= 0) {
            throw std::runtime_error("THOR_CONVOLUTION_AUTOTUNE_MAX_CANDIDATES must be a positive integer.");
        }
        return static_cast<int64_t>(parsed);
    }();
    return cap;
}

constexpr size_t kConvolutionSelectionCacheCapacity = 1024;

struct FrontendConvolutionAutotuneBinding {
    int64_t uid;
    // The operand the plan is built for: trial buffers and the cache key use its dims, the real-memory run its storage.
    Tensor reference;
    bool rotate_for_timing = true;
};

// The contest's fields (plan index, failure, score, samples) are CudnnFrontendContestCandidate's
// (CudnnFrontendPlanContest.h).
struct FrontendConvolutionAutotuneCandidate : CudnnFrontendContestCandidate {
    CudnnFrontendPlanSelection selection;
    bool correctness_validated = false;
};

struct FrontendConvolutionAutotuneTensorPool {
    std::vector<std::vector<Tensor>> rotating_tensors_by_binding;
    std::vector<std::unordered_map<int64_t, void*>> tensor_packs;
    // One workspace for every slot. Rotating operands keeps them cold; a stamped convolution's workspace is its
    // stream's shared scratch, reused by every launch on that stream, so the timing does not rotate it either.
    std::optional<Tensor> workspace;
};

constexpr double kConvolutionValidationOutputSentinel = 1.0 / 512.0;

struct FrontendConvolutionCorrectnessValidation {
    int64_t lhs_uid = -1;
    int64_t rhs_uid = -1;
    int64_t output_uid = -1;
    ConvolutionKernelValidationSpec spec;
};

static CudnnFrontendPlanSelectionCache<std::string>& frontendConvolutionSelectionCache() {
    // C11: this is deliberately the only process-global convolution cache.  Its
    // value type is the immutable C2 recipe; live Frontend graphs and workspaces
    // remain owned by the individual stamped operation.
    static CudnnFrontendPlanSelectionCache<std::string> selections(kConvolutionSelectionCacheCapacity);
    return selections;
}

static void appendFrontendConvolutionCacheVector(std::ostringstream& out,
                                                  std::string_view name,
                                                  const std::vector<int64_t>& values) {
    out << name << '=';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        out << values[i];
    }
    out << ';';
}

static std::string frontendConvolutionSelectionCacheKey(
    const Stream& stream,
    ConvolutionKernelValidationKind kind,
    bool is_3d,
    uint64_t groups,
    DataType compute_dtype,
    const std::vector<int64_t>& strides,
    const std::vector<int64_t>& dilations,
    const std::vector<int64_t>& pre_padding,
    const std::vector<int64_t>& post_padding,
    const std::vector<FrontendConvolutionAutotuneBinding>& bindings) {
    std::ostringstream out;
    out << "cudnn_frontend_convolution:v1;gpu=" << stream.getGpuNum() << ";cudnn=" << static_cast<uint64_t>(cudnnGetVersion())
        << ";kind=" << static_cast<int>(kind) << ";rank=" << (is_3d ? 5 : 4) << ";groups=" << groups
        << ";compute=" << static_cast<int>(compute_dtype) << ';';
    appendFrontendConvolutionCacheVector(out, "stride", strides);
    appendFrontendConvolutionCacheVector(out, "dilation", dilations);
    appendFrontendConvolutionCacheVector(out, "pre", pre_padding);
    appendFrontendConvolutionCacheVector(out, "post", post_padding);

    std::vector<const FrontendConvolutionAutotuneBinding*> ordered_bindings;
    ordered_bindings.reserve(bindings.size());
    for (const FrontendConvolutionAutotuneBinding& binding : bindings) {
        ordered_bindings.push_back(&binding);
    }
    std::sort(ordered_bindings.begin(), ordered_bindings.end(), [](const auto* lhs, const auto* rhs) {
        return lhs->uid < rhs->uid;
    });
    for (const FrontendConvolutionAutotuneBinding* binding : ordered_bindings) {
        out << "uid=" << binding->uid << ":dtype=" << static_cast<int>(binding->reference.getDataType()) << ":dims=";
        const std::vector<uint64_t> dims = binding->reference.getDimensions();
        for (size_t i = 0; i < dims.size(); ++i) {
            if (i != 0) {
                out << ',';
            }
            out << dims[i];
        }
        out << ';';
    }
    return out.str();
}

static std::string frontendConvolutionCandidateIdentityString(const FrontendConvolutionAutotuneCandidate& candidate) {
    std::ostringstream out;
    out << "plan=" << candidate.plan_index << " engine=" << candidate.selection.engine_id << " knobs={";
    for (size_t i = 0; i < candidate.selection.knobs.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        out << candidate.selection.knobs[i].first << ':' << candidate.selection.knobs[i].second;
    }
    out << "} workspace=" << candidate.selection.expected_workspace_bytes;
    return out.str();
}

static bool sameFrontendConvolutionCandidateIdentity(const FrontendConvolutionAutotuneCandidate& lhs,
                                                     const FrontendConvolutionAutotuneCandidate& rhs) {
    return lhs.selection == rhs.selection;
}

struct FrontendConvolutionValidationBuffers {
    std::vector<Tensor> tensors;
    std::unordered_map<int64_t, size_t> tensor_index_by_uid;
    std::unordered_map<int64_t, uint64_t> input_seed_by_uid;
    std::unordered_map<int64_t, void*> tensor_pack;
};

static FrontendConvolutionValidationBuffers createFrontendConvolutionValidationBuffers(
    const std::vector<FrontendConvolutionAutotuneBinding>& bindings,
    const FrontendConvolutionCorrectnessValidation& validation,
    const Stream& stream) {
    FrontendConvolutionValidationBuffers buffers;
    buffers.tensors.reserve(bindings.size());
    buffers.tensor_index_by_uid.reserve(bindings.size());
    buffers.input_seed_by_uid.reserve(bindings.size());
    buffers.tensor_pack.reserve(bindings.size());

    bool saw_lhs = false;
    bool saw_rhs = false;
    bool saw_output = false;
    Stream fill_stream = stream;
    for (const FrontendConvolutionAutotuneBinding& binding : bindings) {
        const size_t tensor_index = buffers.tensors.size();
        buffers.tensors.emplace_back(binding.reference.getPlacement(), binding.reference.getDescriptor());
        Tensor& tensor = buffers.tensors.back();
        buffers.tensor_index_by_uid.emplace(binding.uid, tensor_index);
        buffers.tensor_pack.emplace(binding.uid, const_cast<void*>(static_cast<const void*>(tensor.getMemPtr<void>())));

        if (binding.uid == validation.output_uid) {
            // Do not initialize to zero: many legitimate convolution canary outputs
            // are zero because of padding or cancellation.  A non-lattice sentinel
            // makes an engine that silently leaves an output element unwritten fail
            // validation instead of accidentally matching the reference.
            tensor.fill(kConvolutionValidationOutputSentinel, fill_stream);
            saw_output = true;
        } else {
            const uint64_t seed = static_cast<uint64_t>(binding.uid);
            buffers.input_seed_by_uid.emplace(binding.uid, seed);
            fillConvolutionKernelValidationTensor(tensor, seed, fill_stream);
        }
        saw_lhs = saw_lhs || binding.uid == validation.lhs_uid;
        saw_rhs = saw_rhs || binding.uid == validation.rhs_uid;
    }

    if (!saw_lhs || !saw_rhs || !saw_output) {
        throw std::runtime_error("Internal cuDNN convolution correctness validation binding UID mismatch.");
    }
    fill_stream.synchronize();
    return buffers;
}

static Tensor& frontendConvolutionValidationTensor(FrontendConvolutionValidationBuffers& buffers, int64_t uid) {
    const auto it = buffers.tensor_index_by_uid.find(uid);
    if (it == buffers.tensor_index_by_uid.end()) {
        throw std::runtime_error("Internal cuDNN convolution correctness validation tensor UID was not allocated.");
    }
    return buffers.tensors.at(it->second);
}

static uint64_t frontendConvolutionValidationInputSeed(const FrontendConvolutionValidationBuffers& buffers, int64_t uid) {
    const auto it = buffers.input_seed_by_uid.find(uid);
    if (it == buffers.input_seed_by_uid.end()) {
        throw std::runtime_error("Internal cuDNN convolution correctness validation input seed UID was not allocated.");
    }
    return it->second;
}

static ConvolutionKernelValidationResult validateFrontendConvolutionCandidate(
    const CudnnFrontendExecutablePlan& candidate_plan,
    const Stream& stream,
    FrontendConvolutionValidationBuffers& buffers,
    const TensorPlacement& workspace_placement,
    const FrontendConvolutionCorrectnessValidation& validation,
    uint64_t workspace_bytes,
    const char* op_name) {

    Tensor& output = frontendConvolutionValidationTensor(buffers, validation.output_uid);
    Stream validation_stream = stream;

    // Every candidate starts from pristine validation operands. A rejected kernel
    // may itself have illegally overwritten an input; never let that corruption
    // poison the next-fastest candidate's correctness trial.
    for (const auto& [uid, seed] : buffers.input_seed_by_uid) {
        Tensor& input = frontendConvolutionValidationTensor(buffers, uid);
        fillConvolutionKernelValidationTensor(input, seed, validation_stream);
    }
    output.fill(kConvolutionValidationOutputSentinel, validation_stream);

    std::optional<Tensor> workspace;
    if (workspace_bytes > 0) {
        workspace.emplace(workspace_placement, TensorDescriptor(DataType::UINT8, {static_cast<uint64_t>(workspace_bytes)}));
        workspace->memsetAsync(validation_stream, 0);
    }
    void* workspace_ptr = workspace.has_value()
                              ? const_cast<void*>(static_cast<const void*>(workspace->getMemPtr<void>()))
                              : nullptr;

    try {
        candidate_plan.execute(stream.getCudnnHandle(), buffers.tensor_pack, workspace_ptr);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Failed to execute exact-replay cuDNN Frontend ") + op_name +
                                 " candidate during correctness validation: " + e.what());
    }

    Tensor& lhs = frontendConvolutionValidationTensor(buffers, validation.lhs_uid);
    Tensor& rhs = frontendConvolutionValidationTensor(buffers, validation.rhs_uid);

    const ConvolutionKernelValidationResult lhs_preserved = validateConvolutionKernelValidationInputUnchanged(
        lhs, frontendConvolutionValidationInputSeed(buffers, validation.lhs_uid), validation_stream);
    if (!lhs_preserved.passed) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " candidate modified validation lhs input: " +
                                 describeConvolutionKernelValidationFailure(lhs_preserved));
    }
    const ConvolutionKernelValidationResult rhs_preserved = validateConvolutionKernelValidationInputUnchanged(
        rhs, frontendConvolutionValidationInputSeed(buffers, validation.rhs_uid), validation_stream);
    if (!rhs_preserved.passed) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " candidate modified validation rhs input: " +
                                 describeConvolutionKernelValidationFailure(rhs_preserved));
    }

    return validateConvolutionKernelOutput(lhs, rhs, output, validation.spec, validation_stream);
}

static uint64_t safeAddAutotuneBytes(uint64_t a, uint64_t b) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
}

static int chooseFrontendConvolutionAutotuneRotationSlots(const std::vector<FrontendConvolutionAutotuneBinding>& bindings,
                                                          const TensorPlacement& placement,
                                                          uint64_t workspace_bytes,
                                                          size_t candidate_count) {
    uint64_t rotating_slot_bytes = 0;
    for (const FrontendConvolutionAutotuneBinding& binding : bindings) {
        if (binding.rotate_for_timing) {
            rotating_slot_bytes = safeAddAutotuneBytes(rotating_slot_bytes, binding.reference.getArraySizeInBytes());
        }
    }
    return cudnnFrontendContestRotationSlots(rotating_slot_bytes, placement, workspace_bytes, candidate_count);
}

static FrontendConvolutionAutotuneTensorPool createFrontendConvolutionAutotuneTensorPool(
    const std::vector<FrontendConvolutionAutotuneBinding>& bindings,
    const TensorPlacement& workspace_placement,
    uint64_t workspace_bytes,
    size_t candidate_count) {
    FrontendConvolutionAutotuneTensorPool pool;
    const int rotation_slots =
        chooseFrontendConvolutionAutotuneRotationSlots(bindings, workspace_placement, workspace_bytes, candidate_count);

    pool.rotating_tensors_by_binding.resize(bindings.size());
    pool.tensor_packs.resize(rotation_slots);
    for (std::unordered_map<int64_t, void*>& tensor_pack : pool.tensor_packs) {
        tensor_pack.reserve(bindings.size());
    }

    for (size_t binding_index = 0; binding_index < bindings.size(); ++binding_index) {
        const FrontendConvolutionAutotuneBinding& binding = bindings[binding_index];
        if (binding.rotate_for_timing) {
            std::vector<Tensor>& rotating_tensors = pool.rotating_tensors_by_binding[binding_index];
            rotating_tensors.reserve(rotation_slots);
            for (int slot = 0; slot < rotation_slots; ++slot) {
                rotating_tensors.emplace_back(binding.reference.getPlacement(), binding.reference.getDescriptor());
                pool.tensor_packs[slot][binding.uid] =
                    const_cast<void*>(static_cast<const void*>(rotating_tensors.back().getMemPtr<void>()));
            }
        } else {
            void* ptr = cudnnPackPointer(binding.reference);
            for (std::unordered_map<int64_t, void*>& tensor_pack : pool.tensor_packs) {
                tensor_pack[binding.uid] = ptr;
            }
        }
    }

    if (workspace_bytes > 0) {
        pool.workspace.emplace(workspace_placement, TensorDescriptor(DataType::UINT8, {static_cast<uint64_t>(workspace_bytes)}), 256);
    }

    return pool;
}

static void touchFrontendConvolutionAutotuneTensorPool(FrontendConvolutionAutotuneTensorPool& pool, const Stream& stream) {
    Stream touch_stream = stream;
    for (std::vector<Tensor>& tensors : pool.rotating_tensors_by_binding) {
        for (Tensor& tensor : tensors) {
            tensor.memsetAsync(touch_stream, 0);
        }
    }
    if (pool.workspace.has_value()) {
        pool.workspace->memsetAsync(touch_stream, 0);
    }
    touch_stream.synchronize();
}

static void* frontendConvolutionAutotuneWorkspacePointer(FrontendConvolutionAutotuneTensorPool& pool) {
    if (!pool.workspace.has_value()) {
        return nullptr;
    }
    return const_cast<void*>(static_cast<const void*>(pool.workspace->getMemPtr<void>()));
}

static void executeFrontendConvolutionPlanOnce(fe::graph::Graph& graph,
                                               const Stream& stream,
                                               FrontendConvolutionAutotuneTensorPool& pool,
                                               int iteration,
                                               const char* op_name) {
    if (pool.tensor_packs.empty()) {
        throw std::runtime_error(std::string(op_name) + " autotune tensor pack rotation pool is empty.");
    }

    std::unordered_map<int64_t, void*>& tensor_pack = pool.tensor_packs[static_cast<size_t>(iteration) % pool.tensor_packs.size()];
    void* workspace_ptr = frontendConvolutionAutotuneWorkspacePointer(pool);
    auto status = graph.execute(stream.getCudnnHandle(), tensor_pack, workspace_ptr);
    if (!status.is_good()) {
        throw std::runtime_error(std::string("Failed to execute cuDNN Frontend ") + op_name +
                                 " plan during autotune: " + status.get_message());
    }
}

}  // namespace

void clearCudnnFrontendConvolutionSelectionCacheForTests() { frontendConvolutionSelectionCache().clear(); }

size_t cachedCudnnFrontendConvolutionSelectionCountForTests() { return frontendConvolutionSelectionCache().size(); }

uint64_t cudnnFrontendConvolutionSelectionCacheHitCountForTests() { return frontendConvolutionSelectionCache().hitCount(); }

uint64_t cudnnFrontendConvolutionSelectionCacheMissCountForTests() { return frontendConvolutionSelectionCache().missCount(); }

static CudnnFrontendPlanSelection autotuneFrontendConvolutionSelection(
    const Stream& stream,
    const std::vector<FrontendConvolutionAutotuneBinding>& autotune_bindings,
    const TensorPlacement& workspace_placement,
    const char* op_name,
    const std::function<std::shared_ptr<fe::graph::Graph>()>& graph_factory,
    DataType compute_dtype,
    DataType lhs_dtype,
    DataType rhs_dtype,
    const FrontendConvolutionCorrectnessValidation& correctness_validation,
    uint64_t workspace_limit_bytes) {
    if (!graph_factory) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name + " autotune requires a graph factory.");
    }

    // Wall time of each phase, for the diagnostics: the graph and cuDNN's heuristics, building the candidates, the
    // timing pool, the contest, the correctness validation.
    const auto phase_clock = []() { return std::chrono::steady_clock::now(); };
    const auto phase_ms = [](std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    };
    const auto autotune_start = phase_clock();

    std::shared_ptr<fe::graph::Graph> autotune_graph = graph_factory();
    if (!autotune_graph || autotune_graph.use_count() != 1) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " autotune requires a pristine operation-local scratch graph.");
    }
    buildFrontendConvolutionCandidatePlans(
        *autotune_graph, stream, op_name, compute_dtype, lhs_dtype, rhs_dtype);
    const auto graph_done = phase_clock();

    const int64_t plan_count = autotune_graph->get_execution_plan_count();
    if (plan_count <= 0) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name + " produced no execution plans.");
    }

    // cuDNN Frontend returns execution plans in heuristic-ranked order for the requested modes.
    // Autotune only the front of that ordered pool so placement does not devolve into measuring
    // every possible engine/configuration. If this pool cannot produce a runnable plan, fail loudly.
    const int64_t candidate_limit = std::min(plan_count, convolutionAutotuneMaxCandidatePlans());

    std::vector<FrontendConvolutionAutotuneCandidate> candidates;
    candidates.reserve(static_cast<size_t>(candidate_limit));
    uint64_t max_workspace_bytes = 0;
    // Plans whose workspace is over the limit are not timed (ConvolutionWorkspacePolicy.h). If every plan is, the one
    // with the smallest workspace is timed alone, so there is still a plan.
    size_t over_limit_count = 0;
    std::optional<FrontendConvolutionAutotuneCandidate> smallest_over_limit;

    // Numerical-note and support filtering may bar some of the highest-ranked raw
    // plan indices. Scan the heuristic list until we have the desired number of
    // buildable eligible candidates rather than letting barred plans consume the cap.
    // Modes A, B and FALLBACK can list one configuration more than once: a repeat is skipped before it is built.
    std::vector<CudnnFrontendPlanConfigIdentity> seen_configs;
    size_t repeated_config_count = 0;
    for (int64_t plan_index = 0; plan_index < plan_count &&
                                 static_cast<int64_t>(candidates.size()) < candidate_limit;
         ++plan_index) {
        if (const std::optional<CudnnFrontendPlanConfigIdentity> config =
                cudnnFrontendPlanConfigIdentityAtIndex(*autotune_graph, plan_index);
            config.has_value()) {
            if (std::find(seen_configs.begin(), seen_configs.end(), config.value()) != seen_configs.end()) {
                ++repeated_config_count;
                continue;
            }
            seen_configs.push_back(config.value());
        }
        auto status = autotune_graph->build_plan_at_index(stream.getCudnnHandle(), plan_index);
        if (!status.is_good()) {
            continue;
        }

        FrontendConvolutionAutotuneCandidate candidate;
        candidate.plan_index = plan_index;
        try {
            candidate.selection = cudnnFrontendPlanSelectionAtIndex(*autotune_graph, plan_index, op_name);
        } catch (const std::exception&) {
            // A candidate that cannot expose a stable structured identity cannot be
            // replayed safely on an operation-local production graph. Do not autotune it.
            continue;
        }
        bool duplicate_identity = false;
        for (const FrontendConvolutionAutotuneCandidate& existing : candidates) {
            if (sameFrontendConvolutionCandidateIdentity(existing, candidate)) {
                duplicate_identity = true;
                break;
            }
        }
        if (duplicate_identity) {
            continue;
        }
        if (candidate.selection.expected_workspace_bytes > workspace_limit_bytes) {
            ++over_limit_count;
            if (!smallest_over_limit.has_value() ||
                candidate.selection.expected_workspace_bytes < smallest_over_limit->selection.expected_workspace_bytes) {
                smallest_over_limit = candidate;
            }
            continue;
        }
        max_workspace_bytes = std::max(max_workspace_bytes, candidate.selection.expected_workspace_bytes);
        candidates.push_back(std::move(candidate));
    }

    if (candidates.empty() && smallest_over_limit.has_value()) {
        max_workspace_bytes = smallest_over_limit->selection.expected_workspace_bytes;
        candidates.push_back(std::move(smallest_over_limit.value()));
        if (thorConvolutionDiagnosticsEnabled()) {
            std::fprintf(stderr,
                         "[thor convolution] %s every plan's workspace is over the %llu-byte limit; timing only the "
                         "smallest, %s\n",
                         op_name,
                         static_cast<unsigned long long>(workspace_limit_bytes),
                         frontendConvolutionCandidateIdentityString(candidates.back()).c_str());
            std::fflush(stderr);
        }
    }

    if (candidates.empty()) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " autotune could not build any eligible heuristic-ranked execution plan.");
    }

    const auto builds_done = phase_clock();

    auto mark_candidate_failed = [&](FrontendConvolutionAutotuneCandidate& candidate, std::string reason) {
        candidate.correctness_validated = false;
        markCudnnFrontendContestCandidateFailed(candidate, stream, std::move(reason));
    };

    if (thorConvolutionDiagnosticsVerbose()) {
        std::fprintf(stderr,
                     "[thor convolution] %s stream=%llu cudnn=%zu plans=%lld repeats=%zu candidates=%zu (cap %lld) "
                     "workspace_limit=%llu over_limit=%zu\n",
                     op_name,
                     static_cast<unsigned long long>(stream.getId()),
                     static_cast<size_t>(cudnnGetVersion()),
                     static_cast<long long>(plan_count),
                     repeated_config_count,
                     candidates.size(),
                     static_cast<long long>(convolutionAutotuneMaxCandidatePlans()),
                     static_cast<unsigned long long>(workspace_limit_bytes),
                     over_limit_count);
        for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            std::fprintf(stderr, "[thor convolution]   candidate %s\n", frontendConvolutionCandidateIdentityString(candidate).c_str());
        }
        std::fflush(stderr);
    }

    auto pool_done = builds_done;
    // First rank the runnable candidates strictly by measured performance.  Correctness
    // validation is intentionally *not* paid for every candidate: Thor validates the
    // fastest remaining candidate, rejects it permanently for this placement if it is
    // numerically wrong, then walks down the measured ranking until one proves correct.
    // This preserves normal autotune cost while making correctness a hard eligibility
    // requirement for the production plan.
    {
        FrontendConvolutionAutotuneTensorPool timing_pool =
            createFrontendConvolutionAutotuneTensorPool(autotune_bindings, workspace_placement, max_workspace_bytes, candidates.size());
        touchFrontendConvolutionAutotuneTensorPool(timing_pool, stream);
        pool_done = phase_clock();

        // The contest (CudnnFrontendPlanContest.h): warm-up, calibration and timed rounds on rotating operands.
        std::vector<CudnnFrontendContestCandidate*> contestants;
        contestants.reserve(candidates.size());
        for (FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            contestants.push_back(&candidate);
        }
        runCudnnFrontendPlanContest(
            *autotune_graph,
            stream,
            contestants,
            [&](fe::graph::Graph& graph, int iteration) {
                executeFrontendConvolutionPlanOnce(graph, stream, timing_pool, iteration, op_name);
            },
            op_name);
    }

    const auto contest_done = phase_clock();

    // The timing pool can be hundreds of MiB.  It is intentionally out of scope before
    // correctness validation allocates exact-geometry non-zero tensors.
    Stream post_timing_stream = stream;
    post_timing_stream.synchronize();

    size_t timed_candidate_count = 0;
    for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
        if (!candidate.failed && std::isfinite(candidate.score_ms)) {
            ++timed_candidate_count;
        }
    }
    if (timed_candidate_count == 0) {
        std::ostringstream message;
        message << "cuDNN Frontend " << op_name << " autotune could not time any runnable candidate.";
        for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            if (!candidate.rejection_reason.empty()) {
                message << " [" << frontendConvolutionCandidateIdentityString(candidate) << " => "
                        << candidate.rejection_reason << ']';
            }
        }
        throw std::runtime_error(message.str());
    }

    if (thorConvolutionDiagnosticsVerbose()) {
        for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            if (!candidate.failed && std::isfinite(candidate.score_ms)) {
                std::fprintf(stderr,
                             "[thor convolution] %s timed candidate %s score_ms=%.9g host_us=%.1f%s%s\n",
                             op_name,
                             frontendConvolutionCandidateIdentityString(candidate).c_str(),
                             static_cast<double>(candidate.score_ms),
                             candidate.host_us,
                             candidate.screened_out ? " " : "",
                             candidate.screened_out ? candidate.rejection_reason.c_str() : "");
            }
        }
        std::fflush(stderr);
    }

    FrontendConvolutionValidationBuffers validation_buffers =
        createFrontendConvolutionValidationBuffers(autotune_bindings, correctness_validation, stream);

    FrontendConvolutionAutotuneCandidate* best_candidate = nullptr;
    float best_score_ms = std::numeric_limits<float>::infinity();
    std::optional<CudnnFrontendExecutablePlan> selected_plan;
    std::vector<std::string> correctness_rejections;

    while (true) {
        // The fastest remaining candidate, or a near-tie with a much smaller workspace (ConvolutionWorkspacePolicy.h).
        std::vector<ConvolutionContestScore> contestants;
        contestants.reserve(candidates.size());
        for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            const bool eligible = !candidate.failed && !candidate.correctness_validated && std::isfinite(candidate.score_ms);
            contestants.push_back(ConvolutionContestScore{
                .score_ms = eligible ? candidate.score_ms : std::numeric_limits<float>::infinity(),
                .workspace_bytes = candidate.selection.expected_workspace_bytes,
                .plan_index = candidate.plan_index,
            });
        }
        const std::optional<size_t> chosen = chooseConvolutionContestant(contestants);
        if (!chosen.has_value()) {
            break;
        }
        FrontendConvolutionAutotuneCandidate* candidate_to_validate = &candidates[chosen.value()];

        try {
            // Recreate the exact structured winner through the common cuDNN Frontend
            // recipe replay path. This move-only executable exists only long enough
            // to prove the recipe correct; C11 publishes the immutable recipe and
            // production subsequently replays a fresh stamp-local executable from it.
            ScopedGpu candidate_graph_gpu(stream.getGpuNum());
            CudnnFrontendExecutablePlan candidate_plan = replayCudnnFrontendExecutablePlan(
                graph_factory, candidate_to_validate->selection, stream.getCudnnHandle(), op_name);

            const uint64_t candidate_workspace_bytes = candidate_plan.workspaceBytes();
            const ConvolutionKernelValidationResult validation_result = validateFrontendConvolutionCandidate(candidate_plan,
                                                                                                               stream,
                                                                                                               validation_buffers,
                                                                                                               workspace_placement,
                                                                                                               correctness_validation,
                                                                                                               candidate_workspace_bytes,
                                                                                                               op_name);
            if (!validation_result.passed) {
                const std::string reason = describeConvolutionKernelValidationFailure(validation_result);
                correctness_rejections.push_back(frontendConvolutionCandidateIdentityString(*candidate_to_validate) + " => " + reason);
                if (thorConvolutionDiagnosticsEnabled()) {
                    std::fprintf(stderr,
                                 "[thor convolution] %s correctness rejected %s: %s\n",
                                 op_name,
                                 frontendConvolutionCandidateIdentityString(*candidate_to_validate).c_str(),
                                 reason.c_str());
                    std::fflush(stderr);
                }
                mark_candidate_failed(*candidate_to_validate, std::string("independent reference mismatch: ") + reason);
                continue;
            }

            candidate_to_validate->correctness_validated = true;
            best_candidate = candidate_to_validate;
            best_score_ms = candidate_to_validate->score_ms;
            selected_plan.emplace(std::move(candidate_plan));
            if (thorConvolutionDiagnosticsEnabled()) {
                std::fprintf(stderr,
                             "[thor convolution] %s correctness validated %s checked_elements=%llu max_abs_error=%.9g\n",
                             op_name,
                             frontendConvolutionCandidateIdentityString(*candidate_to_validate).c_str(),
                             static_cast<unsigned long long>(validation_result.checked_elements),
                             static_cast<double>(validation_result.max_abs_error));
                std::fflush(stderr);
            }
            break;
        } catch (const std::exception& e) {
            const std::string reason = std::string("exact-replay/correctness validation failed: ") + e.what();
            correctness_rejections.push_back(frontendConvolutionCandidateIdentityString(*candidate_to_validate) + " => " + reason);
            if (thorConvolutionDiagnosticsEnabled()) {
                std::fprintf(stderr,
                             "[thor convolution] %s correctness rejected %s: %s\n",
                             op_name,
                             frontendConvolutionCandidateIdentityString(*candidate_to_validate).c_str(),
                             reason.c_str());
                std::fflush(stderr);
            }
            mark_candidate_failed(*candidate_to_validate, reason);
        }
    }

    const auto validation_done = phase_clock();

    if (best_candidate == nullptr) {
        std::ostringstream message;
        message << "cuDNN Frontend " << op_name
                << " autotune found no candidate that passed Thor's independent full-output correctness validation.";
        if (!correctness_rejections.empty()) {
            message << " Rejections:";
            for (const std::string& rejection : correctness_rejections) {
                message << " [" << rejection << ']';
            }
        }
        throw std::runtime_error(message.str());
    }

    if (!selected_plan.has_value() || !best_candidate->correctness_validated) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " lost the independently validated exact execution plan before placement completed.");
    }
    if (selected_plan->selection() != best_candidate->selection ||
        selected_plan->workspaceBytes() != best_candidate->selection.expected_workspace_bytes) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " validated exact plan no longer matches its timed selection recipe.");
    }

    if (thorConvolutionDiagnosticsEnabled()) {
        // The fastest timed score, rejected or not, shows what a smaller workspace cost.
        float fastest_score_ms = std::numeric_limits<float>::infinity();
        for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            if (std::isfinite(candidate.score_ms)) {
                fastest_score_ms = std::min(fastest_score_ms, candidate.score_ms);
            }
        }
        std::fprintf(stderr,
                     "[thor convolution] %s selected %s score_ms=%.9g fastest_ms=%.9g host_us=%.1f workspace_limit=%llu "
                     "validation_plan=%lld validated=1 stream=%llu\n",
                     op_name,
                     frontendConvolutionCandidateIdentityString(*best_candidate).c_str(),
                     static_cast<double>(best_score_ms),
                     static_cast<double>(fastest_score_ms),
                     best_candidate->host_us,
                     static_cast<unsigned long long>(workspace_limit_bytes),
                     static_cast<long long>(selected_plan->planIndex()),
                     static_cast<unsigned long long>(stream.getId()));
        size_t screened = 0;
        size_t failed = 0;
        for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            screened += candidate.screened_out ? 1 : 0;
            failed += candidate.failed ? 1 : 0;
        }
        std::fprintf(stderr,
                     "[thor convolution] %s autotune ms: graph=%.1f builds=%.1f pool=%.1f contest=%.1f validation=%.1f "
                     "total=%.1f candidates=%zu screened=%zu failed=%zu\n",
                     op_name,
                     phase_ms(autotune_start, graph_done),
                     phase_ms(graph_done, builds_done),
                     phase_ms(builds_done, pool_done),
                     phase_ms(pool_done, contest_done),
                     phase_ms(contest_done, validation_done),
                     phase_ms(autotune_start, phase_clock()),
                     candidates.size(),
                     screened,
                     failed);
        std::fflush(stderr);
    }

    // This is the C11 publication boundary.  Nothing leaves selection until an
    // exact replay of this recipe has passed Thor's independent mathematical
    // reference.  The caller may therefore publish only this immutable value to
    // the process-global cache; the validated executable itself remains local
    // scratch state and is destroyed on return.
    return selected_plan->selection();
}

static void prepareFrontendConvolutionExecutable(
    BuiltConvolution& built,
    const Stream& stream,
    const std::string& base_selection_cache_key,
    const std::vector<FrontendConvolutionAutotuneBinding>& autotune_bindings,
    const TensorPlacement& workspace_placement,
    const char* op_name,
    const CudnnFrontendGraphFactory& graph_factory,
    DataType compute_dtype,
    DataType lhs_dtype,
    DataType rhs_dtype,
    const FrontendConvolutionCorrectnessValidation& correctness_validation) {
    ScopedGpu scoped_gpu(stream.getGpuNum());

    // The workspace limit depends on free memory, so it is part of the key: a choice made with room to spare is not
    // reused once memory is scarce. It is a power of two, so it changes only when free memory halves.
    const uint64_t workspace_limit_bytes = convolutionWorkspaceLimitBytes(
        static_cast<uint64_t>(MachineEvaluator::instance().getFreeMemBytes(stream.getGpuNum())));
    const std::string selection_cache_key =
        base_selection_cache_key + "workspace_limit=" + std::to_string(workspace_limit_bytes) + ';';

    // The selector is the only path that can publish a new recipe.  It returns
    // only after exact replay plus Thor's independent full-output oracle has
    // accepted the candidate, so a cache hit carries the same correctness
    // qualification as the miss that originally populated it.
    const auto selection_start = std::chrono::steady_clock::now();
    const uint64_t misses_before = frontendConvolutionSelectionCache().missCount();
    const CudnnFrontendPlanSelection selection = frontendConvolutionSelectionCache().getOrSelect(selection_cache_key, [&]() {
        return autotuneFrontendConvolutionSelection(stream,
                                                    autotune_bindings,
                                                    workspace_placement,
                                                    op_name,
                                                    graph_factory,
                                                    compute_dtype,
                                                    lhs_dtype,
                                                    rhs_dtype,
                                                    correctness_validation,
                                                    workspace_limit_bytes);
    });

    // Cache values are recipes, never executables.  Every stamp replays its own
    // fresh graph/plan even on a cache hit so descriptors, handles and workspace
    // ownership cannot cross execution domains.
    const auto replay_start = std::chrono::steady_clock::now();
    CudnnFrontendExecutablePlan executable =
        replayCudnnFrontendExecutablePlan(graph_factory, selection, stream.getCudnnHandle(), op_name);
    if (thorConvolutionDiagnosticsEnabled()) {
        const auto replay_done = std::chrono::steady_clock::now();
        std::fprintf(stderr,
                     "[thor convolution] %s stamp ms: selection=%.1f (%s) replay=%.1f\n",
                     op_name,
                     std::chrono::duration<double, std::milli>(replay_start - selection_start).count(),
                     frontendConvolutionSelectionCache().missCount() != misses_before ? "contest" : "cached",
                     std::chrono::duration<double, std::milli>(replay_done - replay_start).count());
        std::fflush(stderr);
    }
    if (executable.selection() != selection || executable.workspaceBytes() != selection.expected_workspace_bytes) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " local replay diverged from its correctness-validated cached selection recipe.");
    }
    if (executable.workspaceBytes() > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name + " workspace does not fit size_t.");
    }

    built.workspace_bytes = static_cast<size_t>(executable.workspaceBytes());
    built.frontend_plan.emplace(std::move(executable));
    built.correctness_validated = true;
}

static void executeFrontendConvolutionGraph(const BuiltConvolution& built,
                                            const Stream& run_stream,
                                            CudnnConvolutionLaunch& launch,
                                            const StageScratch& workspace,
                                            const char* op_name) {
    if (!built.frontend_plan.has_value()) {
        throw std::runtime_error(std::string(op_name) + " missing operation-local cuDNN Frontend executable plan.");
    }
    if (!built.correctness_validated) {
        throw std::runtime_error(std::string(op_name) +
                                 " has no independently correctness-validated cuDNN Frontend execution plan.");
    }
    if (built.workspace_bytes != built.frontend_plan->workspaceBytes()) {
        throw std::runtime_error(std::string(op_name) + " cuDNN Frontend workspace metadata diverged from its executable plan.");
    }

    void* workspace_ptr = nullptr;
    if (built.workspace_bytes > 0) {
        if (workspace.empty()) {
            throw std::runtime_error(std::string(op_name) + " requires cuDNN Frontend workspace, but none was allocated.");
        }
        if (workspace.bytes() < built.workspace_bytes) {
            throw std::runtime_error(std::string(op_name) + " received undersized cuDNN Frontend workspace.");
        }
        // Leased stream scratch can move between stampings, so read it at every launch.
        workspace_ptr = workspace.pointerFor(run_stream, op_name);
    }

    cudnnHandle_t handle = run_stream.getCudnnHandle();
    if (thorConvolutionDiagnosticsEnabled()) {
        cudaStream_t handle_stream = nullptr;
        const cudnnStatus_t stream_status = cudnnGetStream(handle, &handle_stream);
        if (stream_status != CUDNN_STATUS_SUCCESS) {
            throw std::runtime_error(std::string(op_name) + " failed to query its cuDNN handle stream: " +
                                     cudnnGetErrorString(stream_status));
        }
        if (handle_stream != run_stream.getStream()) {
            std::ostringstream message;
            message << op_name << " cuDNN handle/stream invariant is broken: Thor Stream id=" << run_stream.getId()
                    << " owns cudaStream=" << static_cast<const void*>(run_stream.getStream())
                    << " but cudnnGetStream(handle) returned " << static_cast<const void*>(handle_stream) << '.';
            throw std::runtime_error(message.str());
        }
        if (thorConvolutionDiagnosticsTrace()) {
            const CudnnFrontendPlanSelection& selection = built.frontend_plan->selection();
            std::ostringstream knobs;
            knobs << '{';
            for (size_t i = 0; i < selection.knobs.size(); ++i) {
                if (i != 0) {
                    knobs << ',';
                }
                knobs << selection.knobs[i].first << ':' << selection.knobs[i].second;
            }
            knobs << '}';
            std::fprintf(stderr,
                         "[thor convolution] execute %s stream=%llu cuda_stream=%p cudnn_handle=%p engine=%lld knobs=%s "
                         "plan=%lld executable=%llu workspace=%zu scratch=%s graph=%s\n",
                         op_name,
                         static_cast<unsigned long long>(run_stream.getId()),
                         static_cast<void*>(run_stream.getStream()),
                         static_cast<void*>(handle),
                         static_cast<long long>(selection.engine_id),
                         knobs.str().c_str(),
                         static_cast<long long>(built.frontend_plan->planIndex()),
                         static_cast<unsigned long long>(built.frontend_plan->executableId()),
                         built.workspace_bytes,
                         workspace.empty() ? "none" : (workspace.isLeased() ? "stream" : "private"),
                         launch.graph_mode == CudnnConvolutionGraphMode::OFF    ? "off"
                         : launch.graph_mode == CudnnConvolutionGraphMode::AUTO ? "auto"
                                                                                : "always");
            std::fflush(stderr);
        }
    }

    const auto execute = [&]() {
        try {
            built.frontend_plan->execute(handle, launch.tensor_pack, workspace_ptr);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Failed to execute autotuned cuDNN Frontend ") + op_name + " graph: " + e.what());
        }
    };

    std::lock_guard<std::mutex> lock(launch.mutex);
    if (launch.graph_mode == CudnnConvolutionGraphMode::OFF || launch.capture_failed || streamCapturing(run_stream)) {
        // Graphs off; a plan that could not be captured; or a run inside another capture, which takes the plan's work.
        execute();
        return;
    }
    if (launch.direct_runs == 0) {
        // A fresh executable's one-time setup stays out of the graph.
        ++launch.direct_runs;
        execute();
        return;
    }
    if (launch.graph_mode == CudnnConvolutionGraphMode::AUTO && !launch.graph_decided) {
        // The second run, timed: a plan that queues one or two launches gains nothing from a graph, whose launch costs
        // the GPU 2-4 us more than a kernel launch (Convolution1d Close log 8).
        ++launch.direct_runs;
        const auto queue_start = std::chrono::steady_clock::now();
        execute();
        launch.direct_host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queue_start).count();
        launch.graph_decided = true;
        launch.graph_worthwhile = cudnnConvolutionGraphWorthwhile(launch.direct_host_us);
        if (thorConvolutionDiagnosticsEnabled()) {
            std::fprintf(stderr,
                         "[thor convolution] %s plan=%lld engine=%lld queues in %.1f us: %s\n",
                         op_name,
                         static_cast<long long>(built.frontend_plan->planIndex()),
                         static_cast<long long>(built.frontend_plan->selection().engine_id),
                         launch.direct_host_us,
                         launch.graph_worthwhile ? "replays as a CUDA graph" : "executes directly");
            std::fflush(stderr);
        }
        return;
    }
    if (launch.graph_mode == CudnnConvolutionGraphMode::AUTO && !launch.graph_worthwhile) {
        execute();
        return;
    }
    if (!launch.graph.has_value() || launch.graph_workspace != workspace_ptr) {
        // The first graph run, or the leased workspace moved: capture the plan's execution with this workspace. A
        // replaced graph still in flight is freed by CUDA when it completes.
        launch.graph.reset();
        try {
            CudaGraphCaptureBuilder capture(run_stream, cudaStreamCaptureModeThreadLocal);
            execute();
            launch.graph.emplace(capture.endCaptureAndInstantiate(run_stream, /*upload=*/true));
            launch.graph_workspace = workspace_ptr;
            ++launch.captures;
        } catch (const std::exception& e) {
            // The capture builder ended the capture; clear its error so the direct execution below starts clean.
            (void)cudaGetLastError();
            launch.graph.reset();
            launch.capture_failed = true;
            if (thorConvolutionDiagnosticsEnabled()) {
                std::fprintf(stderr,
                             "[thor convolution] %s plan=%lld engine=%lld cannot be captured as a CUDA graph; it executes "
                             "directly: %s\n",
                             op_name,
                             static_cast<long long>(built.frontend_plan->planIndex()),
                             static_cast<long long>(built.frontend_plan->selection().engine_id),
                             e.what());
                std::fflush(stderr);
            }
            execute();
            return;
        }
        if (thorConvolutionDiagnosticsEnabled()) {
            std::fprintf(stderr,
                         "[thor convolution] %s plan=%lld engine=%lld captured as a CUDA graph (capture %llu, workspace=%p) "
                         "stream=%llu\n",
                         op_name,
                         static_cast<long long>(built.frontend_plan->planIndex()),
                         static_cast<long long>(built.frontend_plan->selection().engine_id),
                         static_cast<unsigned long long>(launch.captures),
                         workspace_ptr,
                         static_cast<unsigned long long>(run_stream.getId()));
            std::fflush(stderr);
        }
    }
    launch.graph->launch(run_stream);
}

std::shared_ptr<BuiltConvolution> StampedEquation::buildConvolution(const std::shared_ptr<CompiledConvolution>& compiled_convolution,
                                                                    const Tensor& input,
                                                                    const Tensor& filter,
                                                                    const Tensor& output,
                                                                    const Stream& stream,
                                                                    int device_num) {
    (void)device_num;
    if (!compiled_convolution) {
        throw std::runtime_error("buildConvolution requires non-null compiled payload.");
    }
    const bool is_3d = compiled_convolution->is_3d;
    const size_t expected_rank = is_3d ? 5 : 4;
    if (input.getDimensions().size() != expected_rank || filter.getDimensions().size() != expected_rank ||
        output.getDimensions().size() != expected_rank) {
        throw std::runtime_error(is_3d ? "buildConvolution expected rank-5 tensors for CONV3D."
                                       : "buildConvolution expected rank-4 tensors for CONV2D.");
    }
    const uint64_t groups = compiled_convolution->groups;
    if (groups == 0 || input.getDimensions().back() != filter.getDimensions().back() * groups ||
        output.getDimensions().back() != filter.getDimensions().front() || output.getDimensions().back() % groups != 0) {
        throw std::runtime_error("buildConvolution received invalid grouped convolution channel geometry.");
    }

    auto built = std::make_shared<BuiltConvolution>();
    const char* prefix = is_3d ? "conv3d" : "conv2d";
    if (is_3d) {
        validateConv3dSpatial(compiled_convolution->spatial_3d);
    }
    const auto strides = is_3d ? convolutionFrontendStrides(compiled_convolution->spatial_3d)
                               : convolutionFrontendStrides(compiled_convolution->spatial_2d);
    const auto dilations = is_3d ? convolutionFrontendDilations(compiled_convolution->spatial_3d)
                                 : convolutionFrontendDilations(compiled_convolution->spatial_2d);
    const auto pre_padding = is_3d ? convolutionFrontendPrePadding(compiled_convolution->spatial_3d)
                                   : convolutionFrontendPrePadding(compiled_convolution->spatial_2d);
    const auto post_padding = is_3d ? convolutionFrontendPostPadding(compiled_convolution->spatial_3d)
                                    : convolutionFrontendPostPadding(compiled_convolution->spatial_2d);

    const auto graph_factory = [&]() {
        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_io_data_type(toFrontendDataType(compiled_convolution->output_dtype))
            .set_intermediate_data_type(toFrontendDataType(compiled_convolution->compute_dtype))
            .set_compute_data_type(toFrontendDataType(compiled_convolution->compute_dtype));

        auto x = createFrontendConvolutionTensor(graph,
                                                 std::string(prefix) + "_x",
                                                 CUDNN_FRONTEND_CONV_X_UID,
                                                 input.getDimensions(),
                                                 compiled_convolution->input_dtype);
        auto w = createFrontendConvolutionTensor(graph,
                                                 std::string(prefix) + "_w",
                                                 CUDNN_FRONTEND_CONV_W_UID,
                                                 filter.getDimensions(),
                                                 compiled_convolution->filter_dtype);

        auto conv_attrs = fe::graph::Conv_fprop_attributes()
                              .set_name(std::string("thor_expr_") + prefix + "_fprop")
                              .set_stride(strides)
                              .set_dilation(dilations)
                              .set_compute_data_type(toFrontendDataType(compiled_convolution->compute_dtype))
                              .set_convolution_mode(fe::ConvolutionMode_t::CROSS_CORRELATION);
        conv_attrs.set_pre_padding(pre_padding);
        conv_attrs.set_post_padding(post_padding);

        auto y = graph->conv_fprop(x, w, conv_attrs);
        setFrontendConvolutionOutputTensor(
            y, std::string(prefix) + "_y", CUDNN_FRONTEND_CONV_Y_UID, output.getDimensions(), compiled_convolution->output_dtype);
        return graph;
    };

    std::vector<FrontendConvolutionAutotuneBinding> autotune_bindings = {
        {CUDNN_FRONTEND_CONV_X_UID, input, true}, {CUDNN_FRONTEND_CONV_W_UID, filter, true}, {CUDNN_FRONTEND_CONV_Y_UID, output, true}};
    FrontendConvolutionCorrectnessValidation correctness_validation;
    correctness_validation.lhs_uid = CUDNN_FRONTEND_CONV_X_UID;
    correctness_validation.rhs_uid = CUDNN_FRONTEND_CONV_W_UID;
    correctness_validation.output_uid = CUDNN_FRONTEND_CONV_Y_UID;
    correctness_validation.spec.kind = ConvolutionKernelValidationKind::Forward;
    correctness_validation.spec.is_3d = is_3d;
    correctness_validation.spec.groups = groups;
    correctness_validation.spec.stride_d = is_3d ? compiled_convolution->spatial_3d.stride_d : 1;
    correctness_validation.spec.stride_h = is_3d ? compiled_convolution->spatial_3d.stride_h : compiled_convolution->spatial_2d.stride_h;
    correctness_validation.spec.stride_w = is_3d ? compiled_convolution->spatial_3d.stride_w : compiled_convolution->spatial_2d.stride_w;
    correctness_validation.spec.pre_padding_d = is_3d ? compiled_convolution->spatial_3d.pre_padding_d : 0;
    correctness_validation.spec.pre_padding_h = is_3d ? compiled_convolution->spatial_3d.pre_padding_h : compiled_convolution->spatial_2d.pre_padding_h;
    correctness_validation.spec.pre_padding_w = is_3d ? compiled_convolution->spatial_3d.pre_padding_w : compiled_convolution->spatial_2d.pre_padding_w;
    correctness_validation.spec.dilation_d = is_3d ? compiled_convolution->spatial_3d.dilation_d : 1;
    correctness_validation.spec.dilation_h =
        is_3d ? compiled_convolution->spatial_3d.dilation_h : compiled_convolution->spatial_2d.dilation_h;
    correctness_validation.spec.dilation_w =
        is_3d ? compiled_convolution->spatial_3d.dilation_w : compiled_convolution->spatial_2d.dilation_w;
    correctness_validation.spec.compute_dtype = compiled_convolution->compute_dtype;
    const std::string selection_cache_key = frontendConvolutionSelectionCacheKey(stream,
                                                                                  ConvolutionKernelValidationKind::Forward,
                                                                                  is_3d,
                                                                                  groups,
                                                                                  compiled_convolution->compute_dtype,
                                                                                  strides,
                                                                                  dilations,
                                                                                  pre_padding,
                                                                                  post_padding,
                                                                                  autotune_bindings);
    prepareFrontendConvolutionExecutable(*built,
                                         stream,
                                         selection_cache_key,
                                         autotune_bindings,
                                         input.getPlacement(),
                                         is_3d ? "CONV3D forward" : "CONV2D forward",
                                         graph_factory,
                                         compiled_convolution->compute_dtype,
                                         compiled_convolution->input_dtype,
                                         compiled_convolution->filter_dtype,
                                         correctness_validation);
    return built;
}

std::shared_ptr<BuiltConvolution> StampedEquation::buildConvolutionBackward(
    const std::shared_ptr<CompiledConvolutionBackward>& compiled_convolution_backward,
    const Tensor& input,
    const Tensor& grad_output,
    const Tensor& output,
    const Stream& stream,
    int device_num) {
    (void)device_num;
    if (!compiled_convolution_backward) {
        throw std::runtime_error("buildConvolutionBackward requires non-null compiled payload.");
    }

    const bool is_backward_data = compiled_convolution_backward->op == ExprOp::CONV2D_BACKWARD_DATA ||
                                  compiled_convolution_backward->op == ExprOp::CONV3D_BACKWARD_DATA;
    const bool is_backward_filter = compiled_convolution_backward->op == ExprOp::CONV2D_BACKWARD_FILTER ||
                                    compiled_convolution_backward->op == ExprOp::CONV3D_BACKWARD_FILTER;
    if (!is_backward_data && !is_backward_filter) {
        throw std::runtime_error("buildConvolutionBackward received unsupported convolution backward op.");
    }

    const bool is_3d = compiled_convolution_backward->op == ExprOp::CONV3D_BACKWARD_DATA ||
                       compiled_convolution_backward->op == ExprOp::CONV3D_BACKWARD_FILTER;
    const size_t expected_rank = is_3d ? 5 : 4;
    if (input.getDimensions().size() != expected_rank || grad_output.getDimensions().size() != expected_rank ||
        output.getDimensions().size() != expected_rank) {
        throw std::runtime_error(is_3d ? "buildConvolutionBackward expected rank-5 tensors for CONV3D backward."
                                       : "buildConvolutionBackward expected rank-4 tensors for CONV2D backward.");
    }
    const uint64_t groups = compiled_convolution_backward->groups;
    if (groups == 0 || grad_output.getDimensions().back() % groups != 0) {
        throw std::runtime_error("buildConvolutionBackward received invalid grouped convolution channel geometry.");
    }
    if (is_backward_data) {
        if (output.getDimensions().back() != input.getDimensions().back() * groups ||
            grad_output.getDimensions().back() != input.getDimensions().front()) {
            throw std::runtime_error("buildConvolutionBackward received invalid grouped dgrad channel geometry.");
        }
    } else if (input.getDimensions().back() != output.getDimensions().back() * groups ||
               grad_output.getDimensions().back() != output.getDimensions().front()) {
        throw std::runtime_error("buildConvolutionBackward received invalid grouped wgrad channel geometry.");
    }

    auto built = std::make_shared<BuiltConvolution>();
    const char* prefix = is_3d ? "conv3d" : "conv2d";
    if (is_3d) {
        validateConv3dSpatial(compiled_convolution_backward->spatial_3d);
    }
    const auto strides = is_3d ? convolutionFrontendStrides(compiled_convolution_backward->spatial_3d)
                               : convolutionFrontendStrides(compiled_convolution_backward->spatial_2d);
    const auto dilations = is_3d ? convolutionFrontendDilations(compiled_convolution_backward->spatial_3d)
                                 : convolutionFrontendDilations(compiled_convolution_backward->spatial_2d);
    const auto pre_padding = is_3d ? convolutionFrontendPrePadding(compiled_convolution_backward->spatial_3d)
                                   : convolutionFrontendPrePadding(compiled_convolution_backward->spatial_2d);
    const auto post_padding = is_3d ? convolutionFrontendPostPadding(compiled_convolution_backward->spatial_3d)
                                    : convolutionFrontendPostPadding(compiled_convolution_backward->spatial_2d);
    const fe::DataType_t compute_dtype = toFrontendDataType(compiled_convolution_backward->compute_dtype);

    if (is_backward_data) {
        const auto graph_factory = [&]() {
            auto graph = std::make_shared<fe::graph::Graph>();
            graph->set_io_data_type(toFrontendDataType(compiled_convolution_backward->output_dtype))
                .set_intermediate_data_type(toFrontendDataType(compiled_convolution_backward->compute_dtype))
                .set_compute_data_type(toFrontendDataType(compiled_convolution_backward->compute_dtype));

            auto w = createFrontendConvolutionTensor(graph,
                                                     std::string(prefix) + "_bwd_data_w",
                                                     CUDNN_FRONTEND_CONV_W_UID,
                                                     input.getDimensions(),
                                                     compiled_convolution_backward->input_dtype);
            auto dy = createFrontendConvolutionTensor(graph,
                                                      std::string(prefix) + "_bwd_data_dy",
                                                      CUDNN_FRONTEND_CONV_Y_UID,
                                                      grad_output.getDimensions(),
                                                      compiled_convolution_backward->grad_output_dtype);
            auto conv_attrs = fe::graph::Conv_dgrad_attributes()
                                  .set_name(std::string("thor_expr_") + prefix + "_dgrad")
                                  .set_stride(strides)
                                  .set_dilation(dilations)
                                  .set_compute_data_type(compute_dtype)
                                  .set_convolution_mode(fe::ConvolutionMode_t::CROSS_CORRELATION);
            conv_attrs.set_pre_padding(pre_padding);
            conv_attrs.set_post_padding(post_padding);

            auto dx = graph->conv_dgrad(dy, w, conv_attrs);
            setFrontendConvolutionOutputTensor(dx,
                                               std::string(prefix) + "_bwd_data_dx",
                                               CUDNN_FRONTEND_CONV_X_UID,
                                               output.getDimensions(),
                                               compiled_convolution_backward->output_dtype);
            return graph;
        };

        std::vector<FrontendConvolutionAutotuneBinding> autotune_bindings = {{CUDNN_FRONTEND_CONV_W_UID, input, true},
                                                                             {CUDNN_FRONTEND_CONV_Y_UID, grad_output, true},
                                                                             {CUDNN_FRONTEND_CONV_X_UID, output, true}};
        FrontendConvolutionCorrectnessValidation correctness_validation;
        correctness_validation.lhs_uid = CUDNN_FRONTEND_CONV_W_UID;
        correctness_validation.rhs_uid = CUDNN_FRONTEND_CONV_Y_UID;
        correctness_validation.output_uid = CUDNN_FRONTEND_CONV_X_UID;
        correctness_validation.spec.kind = ConvolutionKernelValidationKind::BackwardData;
        correctness_validation.spec.is_3d = is_3d;
        correctness_validation.spec.groups = groups;
        correctness_validation.spec.stride_d = is_3d ? compiled_convolution_backward->spatial_3d.stride_d : 1;
        correctness_validation.spec.stride_h =
            is_3d ? compiled_convolution_backward->spatial_3d.stride_h : compiled_convolution_backward->spatial_2d.stride_h;
        correctness_validation.spec.stride_w =
            is_3d ? compiled_convolution_backward->spatial_3d.stride_w : compiled_convolution_backward->spatial_2d.stride_w;
        correctness_validation.spec.pre_padding_d = is_3d ? compiled_convolution_backward->spatial_3d.pre_padding_d : 0;
        correctness_validation.spec.pre_padding_h =
            is_3d ? compiled_convolution_backward->spatial_3d.pre_padding_h : compiled_convolution_backward->spatial_2d.pre_padding_h;
        correctness_validation.spec.pre_padding_w =
            is_3d ? compiled_convolution_backward->spatial_3d.pre_padding_w : compiled_convolution_backward->spatial_2d.pre_padding_w;
        correctness_validation.spec.dilation_d = is_3d ? compiled_convolution_backward->spatial_3d.dilation_d : 1;
        correctness_validation.spec.dilation_h =
            is_3d ? compiled_convolution_backward->spatial_3d.dilation_h : compiled_convolution_backward->spatial_2d.dilation_h;
        correctness_validation.spec.dilation_w =
            is_3d ? compiled_convolution_backward->spatial_3d.dilation_w : compiled_convolution_backward->spatial_2d.dilation_w;
        correctness_validation.spec.compute_dtype = compiled_convolution_backward->compute_dtype;
        const std::string selection_cache_key = frontendConvolutionSelectionCacheKey(stream,
                                                                                      ConvolutionKernelValidationKind::BackwardData,
                                                                                      is_3d,
                                                                                      groups,
                                                                                      compiled_convolution_backward->compute_dtype,
                                                                                      strides,
                                                                                      dilations,
                                                                                      pre_padding,
                                                                                      post_padding,
                                                                                      autotune_bindings);
        prepareFrontendConvolutionExecutable(*built,
                                             stream,
                                             selection_cache_key,
                                             autotune_bindings,
                                             output.getPlacement(),
                                             is_3d ? "CONV3D backward-data" : "CONV2D backward-data",
                                             graph_factory,
                                             compiled_convolution_backward->compute_dtype,
                                             compiled_convolution_backward->input_dtype,
                                             compiled_convolution_backward->grad_output_dtype,
                                             correctness_validation);
        return built;
    }

    const auto graph_factory = [&]() {
        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_io_data_type(toFrontendDataType(compiled_convolution_backward->output_dtype))
            .set_intermediate_data_type(toFrontendDataType(compiled_convolution_backward->compute_dtype))
            .set_compute_data_type(toFrontendDataType(compiled_convolution_backward->compute_dtype));

        auto x = createFrontendConvolutionTensor(graph,
                                                 std::string(prefix) + "_bwd_filter_x",
                                                 CUDNN_FRONTEND_CONV_X_UID,
                                                 input.getDimensions(),
                                                 compiled_convolution_backward->input_dtype);
        auto dy = createFrontendConvolutionTensor(graph,
                                                  std::string(prefix) + "_bwd_filter_dy",
                                                  CUDNN_FRONTEND_CONV_Y_UID,
                                                  grad_output.getDimensions(),
                                                  compiled_convolution_backward->grad_output_dtype);
        auto conv_attrs = fe::graph::Conv_wgrad_attributes()
                              .set_name(std::string("thor_expr_") + prefix + "_wgrad")
                              .set_stride(strides)
                              .set_dilation(dilations)
                              .set_compute_data_type(compute_dtype)
                              .set_convolution_mode(fe::ConvolutionMode_t::CROSS_CORRELATION);
        conv_attrs.set_pre_padding(pre_padding);
        conv_attrs.set_post_padding(post_padding);

        auto dw = graph->conv_wgrad(dy, x, conv_attrs);
        setFrontendConvolutionOutputTensor(dw,
                                           std::string(prefix) + "_bwd_filter_dw",
                                           CUDNN_FRONTEND_CONV_W_UID,
                                           output.getDimensions(),
                                           compiled_convolution_backward->output_dtype);
        return graph;
    };

    std::vector<FrontendConvolutionAutotuneBinding> autotune_bindings = {{CUDNN_FRONTEND_CONV_X_UID, input, true},
                                                                         {CUDNN_FRONTEND_CONV_Y_UID, grad_output, true},
                                                                         {CUDNN_FRONTEND_CONV_W_UID, output, true}};
    FrontendConvolutionCorrectnessValidation correctness_validation;
    correctness_validation.lhs_uid = CUDNN_FRONTEND_CONV_X_UID;
    correctness_validation.rhs_uid = CUDNN_FRONTEND_CONV_Y_UID;
    correctness_validation.output_uid = CUDNN_FRONTEND_CONV_W_UID;
    correctness_validation.spec.kind = ConvolutionKernelValidationKind::BackwardFilter;
    correctness_validation.spec.is_3d = is_3d;
    correctness_validation.spec.groups = groups;
    correctness_validation.spec.stride_d = is_3d ? compiled_convolution_backward->spatial_3d.stride_d : 1;
    correctness_validation.spec.stride_h =
        is_3d ? compiled_convolution_backward->spatial_3d.stride_h : compiled_convolution_backward->spatial_2d.stride_h;
    correctness_validation.spec.stride_w =
        is_3d ? compiled_convolution_backward->spatial_3d.stride_w : compiled_convolution_backward->spatial_2d.stride_w;
    correctness_validation.spec.pre_padding_d = is_3d ? compiled_convolution_backward->spatial_3d.pre_padding_d : 0;
    correctness_validation.spec.pre_padding_h =
        is_3d ? compiled_convolution_backward->spatial_3d.pre_padding_h : compiled_convolution_backward->spatial_2d.pre_padding_h;
    correctness_validation.spec.pre_padding_w =
        is_3d ? compiled_convolution_backward->spatial_3d.pre_padding_w : compiled_convolution_backward->spatial_2d.pre_padding_w;
    correctness_validation.spec.dilation_d = is_3d ? compiled_convolution_backward->spatial_3d.dilation_d : 1;
    correctness_validation.spec.dilation_h =
        is_3d ? compiled_convolution_backward->spatial_3d.dilation_h : compiled_convolution_backward->spatial_2d.dilation_h;
    correctness_validation.spec.dilation_w =
        is_3d ? compiled_convolution_backward->spatial_3d.dilation_w : compiled_convolution_backward->spatial_2d.dilation_w;
    correctness_validation.spec.compute_dtype = compiled_convolution_backward->compute_dtype;
    const std::string selection_cache_key = frontendConvolutionSelectionCacheKey(stream,
                                                                                  ConvolutionKernelValidationKind::BackwardFilter,
                                                                                  is_3d,
                                                                                  groups,
                                                                                  compiled_convolution_backward->compute_dtype,
                                                                                  strides,
                                                                                  dilations,
                                                                                  pre_padding,
                                                                                  post_padding,
                                                                                  autotune_bindings);
    prepareFrontendConvolutionExecutable(*built,
                                         stream,
                                         selection_cache_key,
                                         autotune_bindings,
                                         output.getPlacement(),
                                         is_3d ? "CONV3D backward-filter" : "CONV2D backward-filter",
                                         graph_factory,
                                         compiled_convolution_backward->compute_dtype,
                                         compiled_convolution_backward->input_dtype,
                                         compiled_convolution_backward->grad_output_dtype,
                                         correctness_validation);
    return built;
}

static std::vector<uint64_t> resolveConvolutionOutputDimsFromInputs(const CompiledConvolution& compiled_stage,
                                                                    const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage_input_dims.size() < 2) {
        throw std::runtime_error("Convolution stage expected at least two input shapes.");
    }

    ExprNode node{};
    node.op = compiled_stage.is_3d ? ExprOp::CONV3D : ExprOp::CONV2D;
    node.conv_groups = compiled_stage.groups;
    if (compiled_stage.is_3d) {
        node.conv_spatial_3d = compiled_stage.spatial_3d;
    } else {
        node.conv_spatial_2d = compiled_stage.spatial_2d;
    }
    return inferExpressionConvolutionOutputDims(node, stage_input_dims[0], stage_input_dims[1]);
}

static std::vector<uint64_t> resolveConvolutionBackwardOutputDimsFromInputs(const CompiledConvolutionBackward& compiled_stage,
                                                                            const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage_input_dims.size() < 2) {
        throw std::runtime_error("Convolution backward stage expected at least two input shapes.");
    }

    ExprNode node{};
    node.op = compiled_stage.op;
    node.conv_groups = compiled_stage.groups;
    if (compiled_stage.op == ExprOp::CONV2D_BACKWARD_DATA || compiled_stage.op == ExprOp::CONV2D_BACKWARD_FILTER) {
        node.conv_spatial_2d = compiled_stage.spatial_2d;
    } else {
        node.conv_spatial_3d = compiled_stage.spatial_3d;
    }
    node.fill_dims = compiled_stage.explicit_output_dims;
    if (compiled_stage.op == ExprOp::CONV2D_BACKWARD_DATA || compiled_stage.op == ExprOp::CONV3D_BACKWARD_DATA) {
        return inferExpressionConvolutionBackwardDataOutputDims(node, stage_input_dims[0], stage_input_dims[1]);
    }
    if (compiled_stage.op == ExprOp::CONV2D_BACKWARD_FILTER || compiled_stage.op == ExprOp::CONV3D_BACKWARD_FILTER) {
        return inferExpressionConvolutionBackwardFilterOutputDims(node, stage_input_dims[0], stage_input_dims[1]);
    }
    throw std::runtime_error("resolveConvolutionBackwardOutputDimsFromInputs received unsupported op.");
}

static void addConvolutionParameterFanOverrides(const CompiledExecutionStage& stage,
                                                const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                                const std::unordered_map<uint32_t, std::string>& root_input_name_by_slot,
                                                const std::unordered_set<std::string>& parameter_names,
                                                FusedEquation::ParameterFanOverrideMap& result) {
    if (stage.kind != CompiledExecutionStage::Kind::Convolution || !stage.convolution) {
        return;
    }
    if (stage_input_dims.size() < 2 || stage.input_value_ids.size() < 2) {
        throw std::runtime_error("Convolution stage expected at least two inputs for parameter fan override inference.");
    }

    const std::vector<uint64_t>& input_dims = stage_input_dims[0];
    const std::vector<uint64_t>& filter_dims = stage_input_dims[1];
    if (input_dims.size() != filter_dims.size() || (input_dims.size() != 4 && input_dims.size() != 5)) {
        throw std::runtime_error(
            "Convolution parameter fan override inference supports rank-4 and rank-5 channels-last input/filter tensors.");
    }

    // Channels-last: input [N, spatial..., C], filter [K, taps..., C / groups].
    const uint64_t input_channels = input_dims.back();
    const uint64_t filter_out_channels = filter_dims.front();
    const uint64_t filter_in_channels = filter_dims.back();

    uint64_t receptive_field = 1;
    for (size_t dim = 1; dim + 1 < filter_dims.size(); ++dim) {
        receptive_field *= filter_dims[dim];
    }

    const uint64_t groups = stage.convolution->groups;
    if (groups == 0 || input_channels != filter_in_channels * groups || filter_out_channels % groups != 0) {
        throw std::runtime_error("Convolution parameter fan override inference found invalid grouped channel geometry.");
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

    receptive_field = std::max<uint64_t>(1, receptive_field);

    // For filter[K, spatial..., C], convolution initializer semantics match standard conv kernels:
    //  - filter parameter: fan_in = C * product(spatial dims)
    //  - filter parameter: fan_out = K * product(spatial dims)
    // If someone intentionally makes the activation tensor itself a parameterized stage input,
    // give it the symmetric swapped interpretation.
    maybe_add(0, (filter_out_channels / groups) * receptive_field, filter_in_channels * receptive_field);
    maybe_add(1, filter_in_channels * receptive_field, (filter_out_channels / groups) * receptive_field);
}

static uint64_t multiplyDimsForFlops(uint64_t value, const std::vector<uint64_t>& dims, size_t begin, const char* where) {
    for (size_t i = begin; i < dims.size(); ++i) {
        value = checkedMulU64(value, dims.at(i), where);
    }
    return value;
}

// Multiply-adds a convolution pass performs: one per element of its [N, spatial..., K]-shaped tensor (the output
// forward, the output gradient backward) per filter element feeding it, the filter's [taps..., C / groups].
static uint64_t convolutionPassFlops(const std::vector<uint64_t>& output_like_dims, const std::vector<uint64_t>& filter_dims) {
    const char* where = "convolutionPassFlops";
    uint64_t macs = multiplyDimsForFlops(1, output_like_dims, 0, where);
    macs = multiplyDimsForFlops(macs, filter_dims, 1, where);
    return checkedMulU64(macs, 2, where);
}

static uint64_t computeConvolutionStageFlops(const CompiledConvolution& convolution,
                                             const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    return convolutionPassFlops(resolveConvolutionOutputDimsFromInputs(convolution, stage_input_dims), stage_input_dims.at(1));
}

static uint64_t computeConvolutionBackwardStageFlops(const CompiledConvolutionBackward& convolution_backward,
                                                     const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (convolution_backward.op == ExprOp::CONV2D_BACKWARD_DATA || convolution_backward.op == ExprOp::CONV3D_BACKWARD_DATA) {
        return convolutionPassFlops(stage_input_dims.at(1), stage_input_dims.at(0));
    }
    if (convolution_backward.op == ExprOp::CONV2D_BACKWARD_FILTER || convolution_backward.op == ExprOp::CONV3D_BACKWARD_FILTER) {
        return convolutionPassFlops(stage_input_dims.at(1),
                                    resolveConvolutionBackwardOutputDimsFromInputs(convolution_backward, stage_input_dims));
    }
    throw std::runtime_error("Unsupported convolution backward op while computing FLOPs.");
}

DataType CompiledConvolution::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

DataType CompiledConvolutionBackward::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

uint64_t CompiledConvolution::stageFlops(const CompiledExecutionStage& stage,
                                         const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    return computeConvolutionStageFlops(*this, stage_input_dims);
}

uint64_t CompiledConvolutionBackward::stageFlops(const CompiledExecutionStage& stage,
                                                 const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    return computeConvolutionBackwardStageFlops(*this, stage_input_dims);
}

std::vector<uint64_t> CompiledConvolution::stageOutputDims(const CompiledExecutionStage& stage,
                                                           size_t output_idx,
                                                           const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    return resolveConvolutionOutputDimsFromInputs(*this, stage_input_dims);
}

std::vector<uint64_t> CompiledConvolutionBackward::stageOutputDims(const CompiledExecutionStage& stage,
                                                                   size_t output_idx,
                                                                   const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    return resolveConvolutionBackwardOutputDimsFromInputs(*this, stage_input_dims);
}

void CompiledConvolution::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("Convolution stage expected exactly one output.");
    }
}

void CompiledConvolutionBackward::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("Convolution-backward stage expected exactly one output.");
    }
}

std::shared_ptr<StampedConvolution> FusedEquation::stampConvolution(const std::shared_ptr<CompiledConvolution>& compiledStage,
                                                                    Tensor& input,
                                                                    Tensor& filter,
                                                                    const std::optional<Tensor>& preallocatedOutput,
                                                                    const Stream& stream) const {
    if (!compiledStage) {
        throw std::runtime_error("stampConvolution requires non-null compiled stage.");
    }
    if (input.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error(
            "Convolution input tensor dtype does not match the compiled convolution input dtype. "
            "Thor will not implicitly convert convolution operands during stamping.");
    }
    if (filter.getDataType() != compiledStage->filter_dtype) {
        throw std::runtime_error(
            "Convolution filter tensor dtype does not match the compiled convolution filter dtype. "
            "Thor will not implicitly convert convolution parameters during stamping.");
    }

    const std::vector<std::vector<uint64_t>> stage_input_dims = {input.getDimensions(), filter.getDimensions()};
    const std::vector<uint64_t> output_dims = resolveConvolutionOutputDimsFromInputs(*compiledStage, stage_input_dims);

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Preallocated convolution output tensor placement does not match input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated convolution output tensor dtype does not match compiled output dtype.");
        }
        if (output.getDimensions() != output_dims) {
            throw std::runtime_error(
                "Preallocated convolution output tensor dimensions are incompatible with the convolution output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dims);
        output = Tensor(input.getPlacement(), outputDescriptor);
    }

    std::shared_ptr<BuiltConvolution> built =
        StampedEquation::buildConvolution(compiledStage, input, filter, output, stream, input.getPlacement().getDeviceNum());

    // Convolution stages always run on their stamping stream, so they share its scratch buffer.
    StageScratch workspace = StageScratch::leased(
        stream, built->workspace_bytes, "convolution_forward", "input=" + input.getDescriptor().toString());

    return std::make_shared<StampedConvolution>(compiledStage, built, input, filter, output, stream, std::move(workspace));
}

std::shared_ptr<StampedConvolutionBackward> FusedEquation::stampConvolutionBackward(
    const std::shared_ptr<CompiledConvolutionBackward>& compiledStage,
    Tensor& input,
    Tensor& grad_output,
    const std::optional<Tensor>& preallocatedOutput,
    const Stream& stream) const {
    if (!compiledStage) {
        throw std::runtime_error("stampConvolutionBackward requires non-null compiled stage.");
    }
    if (input.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error(
            "Convolution-backward input tensor dtype does not match the compiled input dtype. "
            "Thor will not implicitly convert convolution operands during stamping.");
    }
    if (grad_output.getDataType() != compiledStage->grad_output_dtype) {
        throw std::runtime_error(
            "Convolution-backward gradient tensor dtype does not match the compiled gradient dtype. "
            "Thor will not implicitly convert convolution operands during stamping.");
    }

    const std::vector<std::vector<uint64_t>> stage_input_dims = {input.getDimensions(), grad_output.getDimensions()};
    const std::vector<uint64_t> output_dims = resolveConvolutionBackwardOutputDimsFromInputs(*compiledStage, stage_input_dims);

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Preallocated convolution-backward output tensor placement does not match input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated convolution-backward output tensor dtype does not match compiled output dtype.");
        }
        if (output.getDimensions() != output_dims) {
            throw std::runtime_error(
                "Preallocated convolution-backward output tensor dimensions are incompatible with the convolution-backward output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dims);
        output = Tensor(input.getPlacement(), outputDescriptor);
    }

    std::shared_ptr<BuiltConvolution> built = StampedEquation::buildConvolutionBackward(
        compiledStage, input, grad_output, output, stream, input.getPlacement().getDeviceNum());

    StageScratch workspace = StageScratch::leased(
        stream, built->workspace_bytes, "convolution_backward", "input=" + input.getDescriptor().toString());

    return std::make_shared<StampedConvolutionBackward>(
        compiledStage, built, input, grad_output, output, stream, std::move(workspace));
}

void FusedEquation::StampContext::stampConvolutionStage(const CompiledExecutionStage& stage,
                                                        std::vector<RuntimeInputValue>& stageInputs,
                                                        std::vector<uint32_t>& dependency_stage_indices,
                                                        uint64_t stage_flops,
                                                        uint64_t logical_stage_bytes) {
    if (!stage.convolution) {
        throw std::runtime_error("Convolution stage missing compiled payload.");
    }
    if (stageInputs.size() != 2) {
        throw std::runtime_error("Convolution stage expects exactly two inputs.");
    }
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("Convolution stage expects exactly one output.");
    }
    Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    Tensor filterTensor = runtimeInputTensor(stageInputs[1]);
    const CompiledStageOutput& stageOutput = stage.outputs[0];
    const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
    std::optional<Tensor> preallocated = std::nullopt;
    if (preallocated_it != preallocated_final_outputs_by_name.end()) {
        preallocated = preallocated_it->second;
    }
    std::shared_ptr<StampedConvolution> stampedConvolution =
        equation.stampConvolution(stage.convolution, inputTensor, filterTensor, preallocated, stream);
    Tensor outputTensor = stampedConvolution->getOutputTensor();
    if (outputTensor.getDimensions() != output_dims) {
        throw std::runtime_error("Stamped convolution output tensor dimensions are incompatible with the staged output shape.");
    }
    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedConvolution, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledConvolution::stampStage(StageStampRequest& request) const {
    request.context.stampConvolutionStage(request.stage,
                                          request.stage_inputs,
                                          request.dependency_stage_indices,
                                          request.stage_flops,
                                          request.logical_stage_bytes);
}

void FusedEquation::StampContext::stampConvolutionBackwardStage(const CompiledExecutionStage& stage,
                                                                std::vector<RuntimeInputValue>& stageInputs,
                                                                std::vector<uint32_t>& dependency_stage_indices,
                                                                uint64_t stage_flops,
                                                                uint64_t logical_stage_bytes) {
    if (!stage.convolution_backward) {
        throw std::runtime_error("Convolution-backward stage missing compiled payload.");
    }
    if (stageInputs.size() != 2) {
        throw std::runtime_error("Convolution-backward stage expects exactly two inputs.");
    }
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("Convolution-backward stage expects exactly one output.");
    }
    Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    Tensor gradOutputTensor = runtimeInputTensor(stageInputs[1]);
    const CompiledStageOutput& stageOutput = stage.outputs[0];
    const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
    std::optional<Tensor> preallocated = std::nullopt;
    if (preallocated_it != preallocated_final_outputs_by_name.end()) {
        preallocated = preallocated_it->second;
    }
    std::shared_ptr<StampedConvolutionBackward> stampedConvolutionBackward =
        equation.stampConvolutionBackward(stage.convolution_backward, inputTensor, gradOutputTensor, preallocated, stream);
    Tensor outputTensor = stampedConvolutionBackward->getOutputTensor();
    if (outputTensor.getDimensions() != output_dims) {
        throw std::runtime_error(
            "Stamped convolution-backward output tensor dimensions are incompatible with the staged output shape.");
    }
    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedConvolutionBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledConvolutionBackward::stampStage(StageStampRequest& request) const {
    request.context.stampConvolutionBackwardStage(request.stage,
                                                  request.stage_inputs,
                                                  request.dependency_stage_indices,
                                                  request.stage_flops,
                                                  request.logical_stage_bytes);
}

void CompiledConvolution::addStageParameterFans(StageParameterFanContext& context) const {
    addConvolutionParameterFanOverrides(context.stage,
                                        context.stage_input_dims,
                                        context.root_input_name_through_reshapes,
                                        context.parameter_names,
                                        context.result);
}

static bool isThorCudnnConvolutionFloatingDType(DataType dtype) {
    switch (dtype) {
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
            return true;
        default:
            return false;
    }
}

static const char* thorCudnnConvolutionFloatingDTypesMessage() {
    return "supported Thor/cuDNN convolution floating dtypes are FP8_E4M3, FP8_E5M2, FP16, BF16, and FP32";
}

static bool convolutionComputeDTypeIsCompatibleWithTensorDTypes(const std::vector<DataType>& tensor_dtypes, DataType compute_dtype) {
    if (compute_dtype == DataType::TF32) {
        // TF32 is a compute-only opt-in for FP32 convolution tensors. It is not a
        // storage dtype and must not be used as a generic replacement for FP32
        // accumulation on FP16/BF16/FP8 inputs.
        return std::all_of(tensor_dtypes.begin(), tensor_dtypes.end(), [](DataType dtype) { return dtype == DataType::FP32; });
    }

    bool requires_fp32_compute = false;
    for (DataType dtype : tensor_dtypes) {
        if (dtype == DataType::FP32 || dtype == DataType::BF16 || dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2) {
            requires_fp32_compute = true;
            break;
        }
    }

    if (requires_fp32_compute) {
        return compute_dtype == DataType::FP32;
    }
    return compute_dtype == DataType::FP16 || compute_dtype == DataType::FP32;
}

shared_ptr<CompiledConvolution> EquationCompiler::compileConvolution(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Convolution stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isConvolutionForwardOp(node.op)) {
        throw std::runtime_error("Convolution stage output node is not a supported convolution forward op.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX) {
        throw std::runtime_error("Convolution forward node is missing required inputs.");
    }
    if (expr.numInputs() < 2) {
        throw std::runtime_error("Convolution stage must have at least two inputs.");
    }

    auto validate_local_input = [&](uint32_t local_idx, const char* label) -> const ExprNode& {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Convolution stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT) {
            throw std::runtime_error(std::string("Convolution stage ") + label + " input must be a local INPUT node.");
        }
        if (!input_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error(std::string("Convolution stage ") + label + " input missing resolved input_tensor_dtype.");
        }
        return input_node;
    };

    const ExprNode& input_node = validate_local_input(node.lhs, "lhs");
    const ExprNode& filter_node = validate_local_input(node.rhs, "rhs");

    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Convolution forward node missing resolved output_dtype.");
    }

    if (!node.compute_dtype.has_value()) {
        throw std::runtime_error("Convolution forward node missing resolved compute_dtype.");
    }
    if ((node.op == ExprOp::CONV2D || node.op == ExprOp::CONV3D) && node.conv_groups == 0) {
        throw std::runtime_error("Convolution forward node groups must be positive.");
    }

    const DataType supported_input_dtype = toSupportedInputDType(node.op, input_node.input_tensor_dtype.value());
    const DataType supported_filter_dtype = toSupportedInputDType(node.op, filter_node.input_tensor_dtype.value());
    const DataType output_dtype = node.output_dtype.value();
    const DataType compute_dtype = node.compute_dtype.value();

    if (!isThorCudnnConvolutionFloatingDType(supported_input_dtype) || !isThorCudnnConvolutionFloatingDType(supported_filter_dtype) ||
        !isThorCudnnConvolutionFloatingDType(output_dtype)) {
        throw std::runtime_error(std::string(fusedOpTag(node.op)) + " staged path uses cuDNN Frontend; " +
                                 thorCudnnConvolutionFloatingDTypesMessage() + ".");
    }
    if (!convolutionComputeDTypeIsCompatibleWithTensorDTypes({supported_input_dtype, supported_filter_dtype, output_dtype},
                                                             compute_dtype)) {
        throw std::runtime_error(std::string(fusedOpTag(node.op)) +
                                 " staged path received an unsupported cuDNN compute dtype for the tensor dtypes. "
                                 "FP8 and BF16 tensors require FP32 compute; FP32 tensors support strict FP32 or explicit TF32 compute; "
                                 "FP16 tensors support FP16 or FP32 compute.");
    }

    if (node.op == ExprOp::CONV2D) {
        return make_shared<CompiledConvolution>(
            node.conv_spatial_2d, supported_input_dtype, supported_filter_dtype, output_dtype, compute_dtype, node.conv_groups);
    }
    return make_shared<CompiledConvolution>(
        node.conv_spatial_3d, supported_input_dtype, supported_filter_dtype, output_dtype, compute_dtype, node.conv_groups);
}

shared_ptr<CompiledConvolutionBackward> EquationCompiler::compileConvolutionBackward(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Convolution-backward stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isConvolutionBackwardOp(node.op)) {
        throw std::runtime_error("Convolution-backward stage output node is not a supported convolution backward op.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX) {
        throw std::runtime_error("Convolution backward node is missing required inputs.");
    }
    if (expr.numInputs() != 2) {
        throw std::runtime_error("Convolution backward stage must have exactly two inputs.");
    }

    auto validate_local_input = [&](uint32_t local_idx, const char* label) -> const ExprNode& {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Convolution backward stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT) {
            throw std::runtime_error(std::string("Convolution backward stage ") + label + " input must be a local INPUT node.");
        }
        if (!input_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error(std::string("Convolution backward stage ") + label + " input missing resolved input_tensor_dtype.");
        }
        return input_node;
    };

    const ExprNode& input_node = validate_local_input(node.lhs, "lhs");
    const ExprNode& grad_node = validate_local_input(node.rhs, "rhs");

    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Convolution backward node missing resolved output_dtype.");
    }

    if (!node.compute_dtype.has_value()) {
        throw std::runtime_error("Convolution backward node missing resolved compute_dtype.");
    }
    if (isConvolutionBackwardOp(node.op) && node.conv_groups == 0) {
        throw std::runtime_error("Convolution backward node groups must be positive.");
    }

    const DataType supported_input_dtype = toSupportedInputDType(node.op, input_node.input_tensor_dtype.value());
    const DataType supported_grad_output_dtype = toSupportedInputDType(node.op, grad_node.input_tensor_dtype.value());
    const DataType output_dtype = node.output_dtype.value();
    const DataType compute_dtype = node.compute_dtype.value();

    if (!isThorCudnnConvolutionFloatingDType(supported_input_dtype) || !isThorCudnnConvolutionFloatingDType(supported_grad_output_dtype) ||
        !isThorCudnnConvolutionFloatingDType(output_dtype)) {
        throw std::runtime_error(std::string(fusedOpTag(node.op)) + " staged path uses cuDNN Frontend; " +
                                 thorCudnnConvolutionFloatingDTypesMessage() + ".");
    }
    if (!convolutionComputeDTypeIsCompatibleWithTensorDTypes({supported_input_dtype, supported_grad_output_dtype, output_dtype},
                                                             compute_dtype)) {
        throw std::runtime_error(std::string(fusedOpTag(node.op)) +
                                 " staged path received an unsupported cuDNN compute dtype for the tensor dtypes. "
                                 "FP8 and BF16 tensors require FP32 compute; FP32 tensors support strict FP32 or explicit TF32 compute; "
                                 "FP16 tensors support FP16 or FP32 compute.");
    }

    if (node.op == ExprOp::CONV2D_BACKWARD_DATA || node.op == ExprOp::CONV2D_BACKWARD_FILTER) {
        return make_shared<CompiledConvolutionBackward>(node.op,
                                                        node.conv_spatial_2d,
                                                        supported_input_dtype,
                                                        supported_grad_output_dtype,
                                                        output_dtype,
                                                        compute_dtype,
                                                        node.fill_dims,
                                                        node.conv_groups);
    }
    return make_shared<CompiledConvolutionBackward>(node.op,
                                                    node.conv_spatial_3d,
                                                    supported_input_dtype,
                                                    supported_grad_output_dtype,
                                                    output_dtype,
                                                    compute_dtype,
                                                    node.fill_dims,
                                                    node.conv_groups);
}


// CudnnFusedConv1dProbe.h.
namespace {

constexpr int64_t CUDNN_FRONTEND_PROBE_BIAS_UID = 7'100'004;
constexpr int64_t CUDNN_FRONTEND_PROBE_Z_UID = 7'100'005;
constexpr int64_t CUDNN_FRONTEND_PROBE_DZ_UID = 7'100'006;

// Strides of [N, C, H, W]: packed NCHW, or NHWC.
std::vector<int64_t> fusedConv1dProbeStrides(const std::vector<int64_t>& dims, bool channels_last) {
    if (!channels_last) {
        return packedFrontendStrides(dims);
    }
    const int64_t c = dims[1];
    const int64_t h = dims[2];
    const int64_t w = dims[3];
    return {c * h * w, 1, w * c, c};
}

void requireFusedConv1dProbeTensor(const Tensor& tensor, const std::vector<uint64_t>& dims, DataType dtype, const char* what) {
    if (tensor.getDimensions() != dims || tensor.getDataType() != dtype ||
        tensor.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        throw std::invalid_argument(std::string("cuDNN Conv1d probe: ") + what + " does not match the spec (dims, dtype, GPU).");
    }
}

// The geometry every probe shares: the four-dim descriptors of x, w and y, and the probe tensors' dims (NCW, or NWC for
// channels_last: the filter's taps then precede its channels).
struct FusedConv1dProbeGeometry {
    uint64_t w_out = 0;
    std::vector<int64_t> x_dims, w_dims, y_dims, b_dims;
    std::vector<uint64_t> x_tensor, w_tensor, y_tensor;
};

FusedConv1dProbeGeometry fusedConv1dProbeGeometry(const CudnnFusedConv1dProbeSpec& spec) {
    if (spec.groups == 0 || spec.c_in % spec.groups != 0 || spec.c_out % spec.groups != 0 || spec.kernel_width == 0) {
        throw std::invalid_argument("cuDNN Conv1d probe: invalid channel or filter geometry.");
    }
    FusedConv1dProbeGeometry g;
    g.w_out = spec.spatial.outputWidth(spec.width, spec.kernel_width);
    const auto i64 = [](uint64_t v) { return static_cast<int64_t>(v); };
    const uint64_t cg = spec.c_in / spec.groups;
    g.x_dims = {i64(spec.n), i64(spec.c_in), 1, i64(spec.width)};
    g.w_dims = {i64(spec.c_out), i64(cg), 1, i64(spec.kernel_width)};
    g.y_dims = {i64(spec.n), i64(spec.c_out), 1, i64(g.w_out)};
    g.b_dims = {1, i64(spec.c_out), 1, 1};
    const auto ncw = [&](uint64_t n, uint64_t c, uint64_t width) {
        return spec.channels_last ? std::vector<uint64_t>{n, width, c} : std::vector<uint64_t>{n, c, width};
    };
    g.x_tensor = ncw(spec.n, spec.c_in, spec.width);
    g.w_tensor = ncw(spec.c_out, cg, spec.kernel_width);
    g.y_tensor = ncw(spec.n, spec.c_out, g.w_out);
    return g;
}

std::shared_ptr<fe::graph::Graph> fusedConv1dProbeGraph(const CudnnFusedConv1dProbeSpec& spec) {
    auto graph = std::make_shared<fe::graph::Graph>();
    graph->set_io_data_type(toFrontendDataType(spec.dtype))
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(toFrontendDataType(spec.compute_dtype));
    return graph;
}

std::shared_ptr<fe::graph::Tensor_attributes> fusedConv1dProbeInput(fe::graph::Graph& graph,
                                                                    const CudnnFusedConv1dProbeSpec& spec,
                                                                    const char* name,
                                                                    int64_t uid,
                                                                    const std::vector<int64_t>& dims) {
    return graph.tensor(fe::graph::Tensor_attributes()
                            .set_name(name)
                            .set_uid(uid)
                            .set_dim(dims)
                            .set_stride(fusedConv1dProbeStrides(dims, spec.channels_last))
                            .set_data_type(toFrontendDataType(spec.dtype)));
}

void setFusedConv1dProbeOutput(const std::shared_ptr<fe::graph::Tensor_attributes>& tensor,
                               const CudnnFusedConv1dProbeSpec& spec,
                               const char* name,
                               int64_t uid,
                               const std::vector<int64_t>& dims) {
    tensor->set_output(true)
        .set_name(name)
        .set_uid(uid)
        .set_dim(dims)
        .set_stride(fusedConv1dProbeStrides(dims, spec.channels_last))
        .set_data_type(toFrontendDataType(spec.dtype));
}

// The convolution's attributes (forward, data gradient or filter gradient alike).
template <typename Attributes>
Attributes fusedConv1dProbeConvolution(const CudnnFusedConv1dProbeSpec& spec, const char* name) {
    Attributes attributes;
    attributes.set_name(name)
        .set_stride({1, spec.spatial.stride})
        .set_dilation({1, spec.spatial.dilation})
        .set_compute_data_type(toFrontendDataType(spec.compute_dtype))
        .set_convolution_mode(fe::ConvolutionMode_t::CROSS_CORRELATION);
    attributes.set_pre_padding({0, spec.spatial.pre_padding});
    attributes.set_post_padding({0, spec.spatial.post_padding});
    return attributes;
}

fe::PointwiseMode_t fusedConv1dProbeActivationMode(CudnnFusedConv1dActivation activation, bool backward) {
    if (activation == CudnnFusedConv1dActivation::RELU) {
        return backward ? fe::PointwiseMode_t::RELU_BWD : fe::PointwiseMode_t::RELU_FWD;
    }
    return backward ? fe::PointwiseMode_t::GELU_BWD : fe::PointwiseMode_t::GELU_FWD;
}

// Lists the graph's plans, builds the distinct ones within the contest's cap and the workspace limit, runs Thor's plan
// contest on rotating copies of the bindings' operands (the stage's pool: cold, as a stamped convolution's contest
// times them), then runs the winner once on the bindings' own tensors so the outputs hold its result.
CudnnFusedConv1dProbeResult runFusedConv1dProbeGraph(fe::graph::Graph& graph,
                                                     const std::vector<FrontendConvolutionAutotuneBinding>& bindings,
                                                     const CudnnFusedConv1dProbeSpec& spec,
                                                     const Stream& stream,
                                                     const char* op_name) {
    CudnnFusedConv1dProbeResult result;
    ScopedGpu scoped_gpu(stream.getGpuNum());
    try {
        buildFrontendConvolutionCandidatePlans(graph, stream, op_name, spec.compute_dtype, spec.dtype, spec.dtype);
    } catch (const std::exception& e) {
        result.message = e.what();
        return result;
    }
    result.plans = graph.get_execution_plan_count();

    const uint64_t workspace_limit_bytes =
        convolutionWorkspaceLimitBytes(static_cast<uint64_t>(MachineEvaluator::instance().getFreeMemBytes(stream.getGpuNum())));
    std::vector<FrontendConvolutionAutotuneCandidate> candidates;
    std::vector<CudnnFrontendPlanConfigIdentity> seen_configs;
    std::string last_build_failure;
    for (int64_t plan_index = 0;
         plan_index < result.plans && static_cast<int64_t>(candidates.size()) < convolutionAutotuneMaxCandidatePlans();
         ++plan_index) {
        if (const std::optional<CudnnFrontendPlanConfigIdentity> config = cudnnFrontendPlanConfigIdentityAtIndex(graph, plan_index);
            config.has_value()) {
            if (std::find(seen_configs.begin(), seen_configs.end(), config.value()) != seen_configs.end()) {
                continue;
            }
            seen_configs.push_back(config.value());
        }
        auto status = graph.build_plan_at_index(stream.getCudnnHandle(), plan_index);
        if (!status.is_good()) {
            last_build_failure = status.get_message();
            continue;
        }
        FrontendConvolutionAutotuneCandidate candidate;
        candidate.plan_index = plan_index;
        try {
            candidate.selection = cudnnFrontendPlanSelectionAtIndex(graph, plan_index, op_name);
        } catch (const std::exception&) {
            continue;
        }
        if (candidate.selection.expected_workspace_bytes > workspace_limit_bytes) {
            continue;
        }
        candidates.push_back(std::move(candidate));
    }
    result.candidates = candidates.size();
    if (candidates.empty()) {
        result.message = "no plan could be built" + (last_build_failure.empty() ? std::string() : ": " + last_build_failure);
        return result;
    }

    uint64_t workspace_bytes = 0;
    for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
        workspace_bytes = std::max(workspace_bytes, candidate.selection.expected_workspace_bytes);
    }
    FrontendConvolutionAutotuneTensorPool pool = createFrontendConvolutionAutotuneTensorPool(
        bindings, TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()), workspace_bytes, candidates.size());
    touchFrontendConvolutionAutotuneTensorPool(pool, stream);
    const auto execute = [&](fe::graph::Graph& selected, int iteration) {
        executeFrontendConvolutionPlanOnce(selected, stream, pool, iteration, op_name);
    };

    std::vector<CudnnFrontendContestCandidate*> contestants;
    contestants.reserve(candidates.size());
    for (FrontendConvolutionAutotuneCandidate& candidate : candidates) {
        contestants.push_back(&candidate);
    }
    runCudnnFrontendPlanContest(graph, stream, contestants, execute, op_name);
    const std::optional<size_t> chosen = fastestCudnnFrontendContestCandidate(contestants);
    if (!chosen.has_value()) {
        result.message = "no plan ran";
        for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            if (!candidate.rejection_reason.empty()) {
                result.message += ": " + candidate.rejection_reason;
                break;
            }
        }
        return result;
    }
    const FrontendConvolutionAutotuneCandidate& winner = candidates[chosen.value()];

    // Leave the winner's result in the caller's outputs.
    checkFrontendStatus(graph.build_plan_at_index(stream.getCudnnHandle(), winner.plan_index),
                        std::string("Failed to select the ") + op_name + " winner");
    std::unordered_map<int64_t, void*> tensor_pack;
    for (const FrontendConvolutionAutotuneBinding& binding : bindings) {
        tensor_pack[binding.uid] = cudnnPackPointer(binding.reference);
    }
    auto status = graph.execute(stream.getCudnnHandle(), tensor_pack, frontendConvolutionAutotuneWorkspacePointer(pool));
    if (!status.is_good()) {
        throw std::runtime_error(std::string("Failed to execute cuDNN Frontend ") + op_name + " winner: " + status.get_message());
    }
    Stream done_stream = stream;
    done_stream.synchronize();

    result.supported = true;
    result.us = 1000.0 * static_cast<double>(winner.score_ms);
    result.host_us = std::isfinite(winner.host_us) ? winner.host_us : 0.0;
    result.winner = frontendConvolutionCandidateIdentityString(winner);
    return result;
}

}  // namespace

CudnnFusedConv1dProbeResult probeCudnnFusedConv1d(const CudnnFusedConv1dProbeSpec& spec,
                                                  const Tensor& x,
                                                  const Tensor& w,
                                                  const Tensor* bias,
                                                  Tensor& y,
                                                  Tensor* z,
                                                  const Stream& stream) {
    const FusedConv1dProbeGeometry g = fusedConv1dProbeGeometry(spec);
    if (spec.bias != (bias != nullptr) || spec.keep_preactivation != (z != nullptr)) {
        throw std::invalid_argument("probeCudnnFusedConv1d: pass bias and z exactly when the spec has them.");
    }
    if (spec.keep_preactivation && spec.activation == CudnnFusedConv1dActivation::NONE) {
        throw std::invalid_argument("probeCudnnFusedConv1d: keep_preactivation needs an activation.");
    }
    requireFusedConv1dProbeTensor(x, g.x_tensor, spec.dtype, "x");
    requireFusedConv1dProbeTensor(w, g.w_tensor, spec.dtype, "w");
    requireFusedConv1dProbeTensor(y, g.y_tensor, spec.dtype, "y");
    if (bias != nullptr) {
        requireFusedConv1dProbeTensor(*bias, {spec.c_out}, spec.dtype, "bias");
    }
    if (z != nullptr) {
        requireFusedConv1dProbeTensor(*z, g.y_tensor, spec.dtype, "z");
    }

    auto graph = fusedConv1dProbeGraph(spec);
    auto x_tensor = fusedConv1dProbeInput(*graph, spec, "probe_x", CUDNN_FRONTEND_CONV_X_UID, g.x_dims);
    auto w_tensor = fusedConv1dProbeInput(*graph, spec, "probe_w", CUDNN_FRONTEND_CONV_W_UID, g.w_dims);
    std::shared_ptr<fe::graph::Tensor_attributes> out =
        graph->conv_fprop(x_tensor, w_tensor, fusedConv1dProbeConvolution<fe::graph::Conv_fprop_attributes>(spec, "probe_fprop"));
    if (spec.bias) {
        auto b_tensor = fusedConv1dProbeInput(*graph, spec, "probe_bias", CUDNN_FRONTEND_PROBE_BIAS_UID, g.b_dims);
        out = graph->pointwise(out,
                               b_tensor,
                               fe::graph::Pointwise_attributes()
                                   .set_name("probe_add_bias")
                                   .set_mode(fe::PointwiseMode_t::ADD)
                                   .set_compute_data_type(fe::DataType_t::FLOAT));
    }
    std::shared_ptr<fe::graph::Tensor_attributes> preactivation = out;
    if (spec.activation != CudnnFusedConv1dActivation::NONE) {
        out = graph->pointwise(out,
                               fe::graph::Pointwise_attributes()
                                   .set_name("probe_activation")
                                   .set_mode(fusedConv1dProbeActivationMode(spec.activation, /*backward=*/false))
                                   .set_compute_data_type(fe::DataType_t::FLOAT));
    }
    if (spec.keep_preactivation) {
        setFusedConv1dProbeOutput(preactivation, spec, "probe_z", CUDNN_FRONTEND_PROBE_Z_UID, g.y_dims);
    }
    setFusedConv1dProbeOutput(out, spec, "probe_y", CUDNN_FRONTEND_CONV_Y_UID, g.y_dims);

    std::vector<FrontendConvolutionAutotuneBinding> bindings = {
        {CUDNN_FRONTEND_CONV_X_UID, x, true}, {CUDNN_FRONTEND_CONV_W_UID, w, true}, {CUDNN_FRONTEND_CONV_Y_UID, y, true}};
    if (bias != nullptr) {
        bindings.push_back({CUDNN_FRONTEND_PROBE_BIAS_UID, *bias, true});
    }
    if (z != nullptr) {
        bindings.push_back({CUDNN_FRONTEND_PROBE_Z_UID, *z, true});
    }
    return runFusedConv1dProbeGraph(*graph, bindings, spec, stream, "fused conv1d probe");
}

CudnnFusedConv1dProbeResult probeCudnnConv1dBackwardData(const CudnnFusedConv1dProbeSpec& spec,
                                                         const Tensor& dy,
                                                         const Tensor* z,
                                                         const Tensor& w,
                                                         Tensor& dx,
                                                         Tensor* dz,
                                                         const Stream& stream) {
    const FusedConv1dProbeGeometry g = fusedConv1dProbeGeometry(spec);
    const bool activation = spec.activation != CudnnFusedConv1dActivation::NONE;
    if (activation != (z != nullptr) || (dz != nullptr && !activation)) {
        throw std::invalid_argument("probeCudnnConv1dBackwardData: pass z exactly with an activation, and dz only with one.");
    }
    requireFusedConv1dProbeTensor(dy, g.y_tensor, spec.dtype, "dy");
    requireFusedConv1dProbeTensor(w, g.w_tensor, spec.dtype, "w");
    requireFusedConv1dProbeTensor(dx, g.x_tensor, spec.dtype, "dx");
    if (z != nullptr) {
        requireFusedConv1dProbeTensor(*z, g.y_tensor, spec.dtype, "z");
    }
    if (dz != nullptr) {
        requireFusedConv1dProbeTensor(*dz, g.y_tensor, spec.dtype, "dz");
    }

    auto graph = fusedConv1dProbeGraph(spec);
    auto dy_tensor = fusedConv1dProbeInput(*graph, spec, "probe_dy", CUDNN_FRONTEND_CONV_Y_UID, g.y_dims);
    auto w_tensor = fusedConv1dProbeInput(*graph, spec, "probe_w", CUDNN_FRONTEND_CONV_W_UID, g.w_dims);
    std::shared_ptr<fe::graph::Tensor_attributes> gradient = dy_tensor;
    if (activation) {
        // dZ = dY * act'(z): the backward pointwise takes the incoming gradient first, the forward input second.
        auto z_tensor = fusedConv1dProbeInput(*graph, spec, "probe_z", CUDNN_FRONTEND_PROBE_Z_UID, g.y_dims);
        gradient = graph->pointwise(dy_tensor,
                                    z_tensor,
                                    fe::graph::Pointwise_attributes()
                                        .set_name("probe_activation_backward")
                                        .set_mode(fusedConv1dProbeActivationMode(spec.activation, /*backward=*/true))
                                        .set_compute_data_type(fe::DataType_t::FLOAT));
        if (dz != nullptr) {
            setFusedConv1dProbeOutput(gradient, spec, "probe_dz", CUDNN_FRONTEND_PROBE_DZ_UID, g.y_dims);
        }
    }
    auto dx_tensor =
        graph->conv_dgrad(gradient, w_tensor, fusedConv1dProbeConvolution<fe::graph::Conv_dgrad_attributes>(spec, "probe_dgrad"));
    setFusedConv1dProbeOutput(dx_tensor, spec, "probe_dx", CUDNN_FRONTEND_CONV_X_UID, g.x_dims);

    std::vector<FrontendConvolutionAutotuneBinding> bindings = {
        {CUDNN_FRONTEND_CONV_Y_UID, dy, true}, {CUDNN_FRONTEND_CONV_W_UID, w, true}, {CUDNN_FRONTEND_CONV_X_UID, dx, true}};
    if (z != nullptr) {
        bindings.push_back({CUDNN_FRONTEND_PROBE_Z_UID, *z, true});
    }
    if (dz != nullptr) {
        bindings.push_back({CUDNN_FRONTEND_PROBE_DZ_UID, *dz, true});
    }
    return runFusedConv1dProbeGraph(*graph, bindings, spec, stream, "conv1d backward-data probe");
}

CudnnFusedConv1dProbeResult probeCudnnConv1dBackwardFilter(const CudnnFusedConv1dProbeSpec& spec,
                                                           const Tensor& x,
                                                           const Tensor& dy,
                                                           Tensor& dw,
                                                           const Stream& stream) {
    const FusedConv1dProbeGeometry g = fusedConv1dProbeGeometry(spec);
    requireFusedConv1dProbeTensor(x, g.x_tensor, spec.dtype, "x");
    requireFusedConv1dProbeTensor(dy, g.y_tensor, spec.dtype, "dy");
    requireFusedConv1dProbeTensor(dw, g.w_tensor, spec.dtype, "dw");

    auto graph = fusedConv1dProbeGraph(spec);
    auto x_tensor = fusedConv1dProbeInput(*graph, spec, "probe_x", CUDNN_FRONTEND_CONV_X_UID, g.x_dims);
    auto dy_tensor = fusedConv1dProbeInput(*graph, spec, "probe_dy", CUDNN_FRONTEND_CONV_Y_UID, g.y_dims);
    auto dw_tensor =
        graph->conv_wgrad(dy_tensor, x_tensor, fusedConv1dProbeConvolution<fe::graph::Conv_wgrad_attributes>(spec, "probe_wgrad"));
    setFusedConv1dProbeOutput(dw_tensor, spec, "probe_dw", CUDNN_FRONTEND_CONV_W_UID, g.w_dims);

    const std::vector<FrontendConvolutionAutotuneBinding> bindings = {
        {CUDNN_FRONTEND_CONV_X_UID, x, true}, {CUDNN_FRONTEND_CONV_Y_UID, dy, true}, {CUDNN_FRONTEND_CONV_W_UID, dw, true}};
    return runFusedConv1dProbeGraph(*graph, bindings, spec, stream, "conv1d backward-filter probe");
}

}  // namespace ThorImplementation
