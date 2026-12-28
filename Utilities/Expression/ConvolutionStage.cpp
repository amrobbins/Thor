#include "Utilities/Expression/ConvolutionStage.h"
#include "Utilities/Expression/CudnnChannelSliceConv2dProbe.h"
#include "Utilities/Expression/CudnnConvNdPassProbe.h"
#include "Utilities/Expression/CudnnFusedConv1dProbe.h"
#include "Utilities/Expression/CudnnFusedConvolution.h"

#include "Utilities/Common/CudnnFrontendInclude.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>

#include "Utilities/Common/CudnnFrontendPlanContest.h"
#include "Utilities/Common/DiagnosticsLevel.h"
#include "Utilities/CudaDriver/CudaGraph.h"
#include "Utilities/Expression/ConvolutionKernelValidation.h"
#include "Utilities/Expression/ConvolutionForms.h"
#include "Utilities/Expression/ConvolutionWorkspacePolicy.h"
#include "Utilities/Expression/CudnnConvolutionEpilogue.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/Fp8ConvolutionStage.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StampedEquationInternal.h"
#include "Utilities/TensorOperations/Copy/StridedCopy.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnTensorContract.h"

// The compile functions came from EquationCompiler.cpp, which uses namespace std.
using namespace std;

namespace ThorImplementation {

namespace fe = cudnn_frontend;

namespace {

constexpr int64_t CUDNN_FRONTEND_CONV_X_UID = 7'100'001;

constexpr int64_t CUDNN_FRONTEND_CONV_W_UID = 7'100'002;

constexpr int64_t CUDNN_FRONTEND_CONV_Y_UID = 7'100'003;

// THOR_CONVOLUTION_DIAGNOSTICS: 1 prints each selection; 2 / verbose / full adds every candidate's score; 3 / trace
// also prints every convolution execution. Read once: every launch checks it.
static DiagnosticsLevel thorConvolutionDiagnosticsLevel() {
    static const DiagnosticsLevel level = diagnosticsLevelFromEnvironment("THOR_CONVOLUTION_DIAGNOSTICS");
    return level;
}

static bool thorConvolutionDiagnosticsEnabled() { return thorConvolutionDiagnosticsLevel() >= DiagnosticsLevel::ON; }

static bool thorConvolutionDiagnosticsVerbose() { return thorConvolutionDiagnosticsLevel() >= DiagnosticsLevel::VERBOSE; }

static bool thorConvolutionDiagnosticsTrace() { return thorConvolutionDiagnosticsLevel() >= DiagnosticsLevel::TRACE; }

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

uint64_t bytesOf(const std::vector<MovedPlanTensor>& moved) {
    uint64_t bytes = 0;
    for (const MovedPlanTensor& tensor : moved) bytes += tensor.bytes();
    return bytes;
}

static void launchMove(const MovedPlanTensor& tensor, const void* from, void* to, const Stream& stream) {
    if (const auto* const turn = std::get_if<FilterTurn>(&tensor.move)) return launchFilterTurn(*turn, from, to, tensor.element_bytes, stream);
    if (const auto* const scaled = std::get_if<ScaledOperand>(&tensor.move)) return launchScaledOperand(*scaled, from, to, stream);
    launchCopyToDense(std::get<DenseCopyPlan>(tensor.move), from, to, stream);
}

// The exponents of the scaled operand of that UID among the pass's tensors, at the plan's addresses `at`.
static const int32_t* scaledExponents(const std::vector<MovedPlanTensor>& moved, const std::array<const void*, 3>& at, int64_t uid) {
    for (size_t i = 0; i < moved.size(); ++i) {
        const auto* const scaled = std::get_if<ScaledOperand>(&moved[i].move);
        if (scaled == nullptr || moved[i].uid != uid) continue;
        return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(at[i]) + scaled->exponentsAt());
    }
    throw std::logic_error("A filter gradient of scaled operands has none of that UID.");
}

// Queues a plan on the pass's tensors: run(pack, workspace). Those that the plan has otherwise lie in front of its own
// workspace, one after another, made before the plan or read after it.
template <typename Run>
static void queueConvolutionPlan(const std::vector<MovedPlanTensor>& moved,
                                 std::unordered_map<int64_t, void*>& pack,
                                 void* workspace,
                                 const Stream& stream,
                                 const Run& run) {
    if (moved.empty()) {
        run(pack, workspace);
        return;
    }
    struct Bound {
        void** in_pack = nullptr;
        void* layers = nullptr;
    };
    struct Restore {  // the layer's tensors back in the pack, whatever happens
        std::array<Bound, 3> bound;  // a convolution has x, w and y
        ~Restore() {
            for (const Bound& of : bound)
                if (of.in_pack != nullptr) *of.in_pack = of.layers;
        }
    } tensors;
    auto* own = static_cast<uint8_t*>(workspace);
    std::array<const void*, 3> plans{};
    for (size_t i = 0; i < moved.size(); ++i) {
        void*& in_pack = pack.at(moved[i].uid);
        plans.at(i) = own;
        tensors.bound.at(i) = {&in_pack, in_pack};
        if (!moved[i].written) launchMove(moved[i], in_pack, own, stream);
        in_pack = own;
        own += moved[i].bytes();
    }
    run(pack, own);
    for (size_t i = 0; i < moved.size(); ++i) {
        if (!moved[i].written) continue;
        if (const auto* const unscaled = std::get_if<UnscaledFilter>(&moved[i].move)) {
            launchUnscaledFilter(*unscaled, plans[i], scaledExponents(moved, plans, CUDNN_FRONTEND_CONV_X_UID),
                                 scaledExponents(moved, plans, CUDNN_FRONTEND_CONV_Y_UID), tensors.bound[i].layers, stream);
        } else {
            launchMove(moved[i], plans[i], tensors.bound[i].layers, stream);
        }
    }
}

static CudnnFrontendConvolutionOwnershipDiagnostic convolutionOwnershipDiagnostic(
    const std::shared_ptr<BuiltConvolution>& built,
    const StageScratch& workspace,
    const std::shared_ptr<CudnnConvolutionLaunch>& launch) {
    if (!built || !built->frontend_plan.has_value()) {
        throw std::runtime_error("Convolution ownership diagnostic requires a prepared local cuDNN Frontend executable.");
    }
    CudnnFrontendConvolutionOwnershipDiagnostic diagnostic;
    diagnostic.selection = built->frontend_plan->selection();
    diagnostic.form = built->form.name;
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

std::function<void(Stream&)> StampedConvolution::launchOn(const Tensor& x, const Tensor& w, const Tensor& sums) const {
    std::shared_ptr<CudnnConvolutionLaunch> other = makeConvolutionLaunch(
        {{CUDNN_FRONTEND_CONV_X_UID, cudnnPackPointer(x)}, {CUDNN_FRONTEND_CONV_W_UID, cudnnPackPointer(w)}, {CUDNN_FRONTEND_CONV_Y_UID, cudnnPackPointer(sums)}});
    return [built = built_convolution, workspace = workspace, other = std::move(other), x, w, sums](Stream& run_stream) {
        executeFrontendConvolutionGraph(*built, run_stream, *other, workspace, "convolution on other tensors");
    };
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

// Which plans of a graph a contest takes, by where their kernels come from.
struct FrontendPlanKernels {
    bool from_cache = false;        // the graph has a kernel cache (kernelCacheOf), in which its plans find what they compile
    bool precompiled_only = false;  // cuDNN's own: a plan that would compile one is left out
};

// Bars the plans that Thor does not take, by their notes.
static void barFrontendConvolutionPlans(fe::graph::Graph& graph, DataType compute_dtype, DataType lhs_dtype, DataType rhs_dtype, const FrontendPlanKernels& kernels) {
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
    if (kernels.precompiled_only) graph.deselect_behavior_notes({fe::BehaviorNote_t::RUNTIME_COMPILATION});
}

static void buildFrontendConvolutionCandidatePlans(fe::graph::Graph& graph,
                                                   const Stream& stream,
                                                   const char* op_name,
                                                   DataType compute_dtype,
                                                   DataType lhs_dtype,
                                                   DataType rhs_dtype,
                                                   const FrontendPlanKernels& kernels = {}) {
    ScopedGpu scopedGpu(stream.getGpuNum());
    checkFrontendStatus(graph.validate(), std::string("Failed to validate cuDNN Frontend ") + op_name + " graph");
    checkFrontendStatus(graph.build_operation_graph(stream.getCudnnHandle()),
                        std::string("Failed to build cuDNN Frontend ") + op_name + " operation graph");
    checkFrontendStatus(graph.create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::B, fe::HeurMode_t::FALLBACK}),
                        std::string("Failed to enumerate cuDNN Frontend ") + op_name + " execution plans");
    barFrontendConvolutionPlans(graph, compute_dtype, lhs_dtype, rhs_dtype, kernels);
    checkFrontendStatus(graph.check_support(stream.getCudnnHandle()),
                        std::string("Failed to check support for cuDNN Frontend ") + op_name + " execution plans");
}

namespace {

constexpr int64_t kConvolutionAutotuneMaxCandidatePlans = 16;
// cuDNN's engine that takes every convolution and is 150 to 530 times slower than its best (seconds a run on a 3x3x3 at
// 128^3): one graph of a pass has it timed, in case there is no other.
constexpr int64_t kReferenceEngine = 0;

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
    // This is deliberately the only process-global convolution cache. Its
    // value type is the immutable selected recipe; live Frontend graphs and workspaces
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
    if (candidate.selection.graph != 0) out << "form=" << candidate.selection.graph << ' ';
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
    const std::vector<MovedPlanTensor>& moved,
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
        queueConvolutionPlan(moved, buffers.tensor_pack, workspace_ptr, stream,
                             [&](std::unordered_map<int64_t, void*>& pack, void* own) { candidate_plan.execute(stream.getCudnnHandle(), pack, own); });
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

// Random values in the contest's tensors, as a layer's are. On zeros, which they were through patch 2587, plans of 1 ms and more
// timed up to 1.3 times as fast as in a layer (FP32 filter gradients on engine 20 the most, BF16 ones by about 8%: Log 285), and not
// all by the same, so what was chosen on zeros need not be the fastest there. Likely it is the clock: a core that multiplies zeros
// draws less power.
static void fillFrontendConvolutionAutotuneTensorPool(FrontendConvolutionAutotuneTensorPool& pool, const Stream& stream) {
    Stream fill_stream = stream;
    for (std::vector<Tensor>& tensors : pool.rotating_tensors_by_binding) {
        for (Tensor& tensor : tensors) {
            tensor.fillRandom(-1.0, 1.0, fill_stream);
        }
    }
    if (pool.workspace.has_value()) {
        pool.workspace->memsetAsync(fill_stream, 0);
    }
    fill_stream.synchronize();
}

static void* frontendConvolutionAutotuneWorkspacePointer(FrontendConvolutionAutotuneTensorPool& pool) {
    if (!pool.workspace.has_value()) {
        return nullptr;
    }
    return const_cast<void*>(static_cast<const void*>(pool.workspace->getMemPtr<void>()));
}

static void executeFrontendConvolutionPlanOnce(fe::graph::Graph& graph,
                                               const std::vector<MovedPlanTensor>& moved,
                                               const Stream& stream,
                                               FrontendConvolutionAutotuneTensorPool& pool,
                                               int iteration,
                                               const char* op_name) {
    if (pool.tensor_packs.empty()) {
        throw std::runtime_error(std::string(op_name) + " autotune tensor pack rotation pool is empty.");
    }

    std::unordered_map<int64_t, void*>& tensor_pack = pool.tensor_packs[static_cast<size_t>(iteration) % pool.tensor_packs.size()];
    void* workspace_ptr = frontendConvolutionAutotuneWorkspacePointer(pool);
    queueConvolutionPlan(moved, tensor_pack, workspace_ptr, stream, [&](std::unordered_map<int64_t, void*>& pack, void* own) {
        auto status = graph.execute(stream.getCudnnHandle(), pack, own);
        if (!status.is_good()) {
            throw std::runtime_error(std::string("Failed to execute cuDNN Frontend ") + op_name +
                                     " plan during autotune: " + status.get_message());
        }
    });
}

}  // namespace

void clearCudnnFrontendConvolutionSelectionCacheForTests() { frontendConvolutionSelectionCache().clear(); }

size_t cachedCudnnFrontendConvolutionSelectionCountForTests() { return frontendConvolutionSelectionCache().size(); }

uint64_t cudnnFrontendConvolutionSelectionCacheHitCountForTests() { return frontendConvolutionSelectionCache().hitCount(); }

uint64_t cudnnFrontendConvolutionSelectionCacheMissCountForTests() { return frontendConvolutionSelectionCache().missCount(); }

// One of the graphs that run a pass: a form of its convolution (ConvolutionForms.h).
struct FrontendConvolutionGraph {
    CudnnFrontendGraphFactory make;
    std::string name = "as it is";
    std::vector<MovedPlanTensor> moved;
    FrontendPlanKernels kernels;
};

// Runs a candidate on tensors of its own and compares what it writes with what it should.
using FrontendConvolutionValidator = std::function<ConvolutionKernelValidationResult(const CudnnFrontendExecutablePlan& candidate, uint64_t workspace_bytes)>;
// Makes one, once the contest's tensors are gone.
using FrontendConvolutionValidatorFactory = std::function<FrontendConvolutionValidator()>;

// Builds the plans of those indices on graphs of their own, on threads: their kernels are then in the graphs' kernel cache, and
// built again on another graph each takes no compile. What does not build says so there.
static void compileFrontendPlansAhead(const std::vector<int64_t>& plan_indices,
                                      const std::function<std::shared_ptr<fe::graph::Graph>()>& graph_factory,
                                      int device_num,
                                      const char* op_name,
                                      DataType compute_dtype,
                                      DataType lhs_dtype,
                                      DataType rhs_dtype) {
    std::atomic<size_t> next{0};
    const auto compile = [&]() {
        try {
            ScopedGpu gpu(device_num);
            const Stream stream(device_num);  // for a cuDNN handle of the thread's own
            std::shared_ptr<fe::graph::Graph> graph;
            for (size_t i = next++; i < plan_indices.size(); i = next++) {
                if (graph == nullptr) {
                    graph = graph_factory();
                    buildFrontendConvolutionCandidatePlans(*graph, stream, op_name, compute_dtype, lhs_dtype, rhs_dtype);
                }
                if (plan_indices[i] < graph->get_execution_plan_count()) (void)graph->build_plan_at_index(stream.getCudnnHandle(), plan_indices[i]);
            }
        } catch (const std::exception& error) {
            if (thorConvolutionDiagnosticsEnabled()) std::fprintf(stderr, "[thor convolution] %s compiling ahead stopped: %s\n", op_name, error.what());
        }
    };
    std::vector<std::jthread> threads;
    const size_t count = std::min<size_t>(plan_indices.size(), std::max(1U, std::thread::hardware_concurrency()));
    for (size_t thread = 0; thread < count; ++thread) threads.emplace_back(compile);
}

static CudnnFrontendPlanSelection autotuneFrontendConvolutionSelection(
    const Stream& stream,
    const std::vector<FrontendConvolutionAutotuneBinding>& autotune_bindings,
    const TensorPlacement& workspace_placement,
    const char* op_name,
    const std::vector<FrontendConvolutionGraph>& graphs,
    DataType compute_dtype,
    DataType lhs_dtype,
    DataType rhs_dtype,
    const FrontendConvolutionValidatorFactory& make_validator,
    const ConvolutionWorkspaceLimits& workspace_limits) {
    if (graphs.empty()) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name + " autotune requires a graph.");
    }

    // Wall time of each phase, for the diagnostics: the graph and cuDNN's heuristics, building the candidates, the
    // timing pool, the contest, the correctness validation.
    const auto phase_clock = []() { return std::chrono::steady_clock::now(); };
    const auto phase_ms = [](std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    };
    const auto autotune_start = phase_clock();

    std::vector<std::shared_ptr<fe::graph::Graph>> autotune_graphs;
    for (const FrontendConvolutionGraph& graph : graphs) {
        std::shared_ptr<fe::graph::Graph> made = graph.make();
        if (!made || made.use_count() != 1) {
            throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                     " autotune requires a pristine operation-local scratch graph.");
        }
        try {
            buildFrontendConvolutionCandidatePlans(*made, stream, op_name, compute_dtype, lhs_dtype, rhs_dtype, graph.kernels);
        } catch (const std::exception&) {
            // The convolution as it is says why there is no plan; another form of it that cuDNN does not take is none.
            if (autotune_graphs.empty()) throw;
            made.reset();
        }
        autotune_graphs.push_back(std::move(made));
    }
    const auto graph_done = phase_clock();

    if (autotune_graphs.front()->get_execution_plan_count() <= 0) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name + " produced no execution plans.");
    }

    // cuDNN Frontend returns execution plans in heuristic-ranked order for the requested modes.
    // Autotune only the front of that ordered pool, a graph, so placement does not devolve into measuring
    // every possible engine/configuration. If this pool cannot produce a runnable plan, fail loudly.
    std::vector<FrontendConvolutionAutotuneCandidate> candidates;
    const auto workspaceOf = [&](const FrontendConvolutionAutotuneCandidate& candidate) {
        return candidate.selection.expected_workspace_bytes + bytesOf(graphs[candidate.selection.graph].moved);
    };
    uint64_t max_workspace_bytes = 0;
    // Plans whose workspace is over the ceiling are not timed (ConvolutionWorkspacePolicy.h). If every plan is, the one
    // with the smallest workspace is timed alone, so there is still a plan.
    size_t over_limit_count = 0;
    std::optional<FrontendConvolutionAutotuneCandidate> smallest_over_limit;
    size_t repeated_config_count = 0;
    int64_t listed_plans = 0;
    bool reference_engine = false;  // the first graph has a plan of kReferenceEngine

    for (uint32_t form = 0; form < autotune_graphs.size(); ++form) {
        if (autotune_graphs[form] == nullptr) continue;
        fe::graph::Graph& autotune_graph = *autotune_graphs[form];
        const int64_t plan_count = autotune_graph.get_execution_plan_count();
        const int64_t candidate_limit = std::min(plan_count, convolutionAutotuneMaxCandidatePlans());
        listed_plans += plan_count;
        const size_t before = candidates.size();
        const auto built = [&]() { return static_cast<int64_t>(candidates.size() - before); };

        // Numerical-note and support filtering may bar some of the highest-ranked raw
        // plan indices. Scan the heuristic list until we have the desired number of
        // buildable eligible candidates rather than letting barred plans consume the cap.
        // Modes A, B and FALLBACK can list one configuration more than once: a repeat is skipped before it is built.
        std::vector<CudnnFrontendPlanConfigIdentity> seen_configs;
        int64_t compiled_ahead = 0;  // the plans before this index
        const auto compileNextAhead = [&](int64_t first) {
            std::vector<CudnnFrontendPlanConfigIdentity> configs = seen_configs;
            std::vector<int64_t> indices;
            for (compiled_ahead = first; compiled_ahead < plan_count && static_cast<int64_t>(indices.size()) + built() < candidate_limit; ++compiled_ahead) {
                const std::optional<CudnnFrontendPlanConfigIdentity> config = cudnnFrontendPlanConfigIdentityAtIndex(autotune_graph, compiled_ahead);
                if (config.has_value() && std::find(configs.begin(), configs.end(), *config) != configs.end()) continue;
                if (config.has_value()) configs.push_back(*config);
                indices.push_back(compiled_ahead);
            }
            compileFrontendPlansAhead(indices, graphs[form].make, stream.getGpuNum(), op_name, compute_dtype, lhs_dtype, rhs_dtype);
        };
        for (int64_t plan_index = 0; plan_index < plan_count && built() < candidate_limit; ++plan_index) {
            if (graphs[form].kernels.from_cache && plan_index >= compiled_ahead) compileNextAhead(plan_index);
            if (const std::optional<CudnnFrontendPlanConfigIdentity> config =
                    cudnnFrontendPlanConfigIdentityAtIndex(autotune_graph, plan_index);
                config.has_value()) {
                if (std::find(seen_configs.begin(), seen_configs.end(), config.value()) != seen_configs.end()) {
                    ++repeated_config_count;
                    continue;
                }
                seen_configs.push_back(config.value());
                if (form != 0 && reference_engine && config->engine_id == kReferenceEngine) continue;
            }
            auto status = autotune_graph.build_plan_at_index(stream.getCudnnHandle(), plan_index);
            if (!status.is_good()) {
                continue;
            }

            FrontendConvolutionAutotuneCandidate candidate;
            candidate.plan_index = plan_index;
            try {
                candidate.selection = cudnnFrontendPlanSelectionAtIndex(autotune_graph, plan_index, op_name);
                candidate.selection.graph = form;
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
            reference_engine = reference_engine || (form == 0 && candidate.selection.engine_id == kReferenceEngine);
            if (workspaceOf(candidate) > workspace_limits.ceiling_bytes) {
                ++over_limit_count;
                if (!smallest_over_limit.has_value() || workspaceOf(candidate) < workspaceOf(*smallest_over_limit)) {
                    smallest_over_limit = candidate;
                }
                continue;
            }
            max_workspace_bytes = std::max(max_workspace_bytes, workspaceOf(candidate));
            candidates.push_back(std::move(candidate));
        }
    }

    if (candidates.empty() && smallest_over_limit.has_value()) {
        max_workspace_bytes = workspaceOf(*smallest_over_limit);
        candidates.push_back(std::move(smallest_over_limit.value()));
        if (thorConvolutionDiagnosticsEnabled()) {
            std::fprintf(stderr,
                         "[thor convolution] %s every plan's workspace is over the %llu-byte ceiling; timing only the "
                         "smallest, %s\n",
                         op_name,
                         static_cast<unsigned long long>(workspace_limits.ceiling_bytes),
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
                     "workspace_limit=%llu ceiling=%llu over_ceiling=%zu\n",
                     op_name,
                     static_cast<unsigned long long>(stream.getId()),
                     static_cast<size_t>(cudnnGetVersion()),
                     static_cast<long long>(listed_plans),
                     repeated_config_count,
                     candidates.size(),
                     static_cast<long long>(convolutionAutotuneMaxCandidatePlans()),
                     static_cast<unsigned long long>(workspace_limits.limit_bytes),
                     static_cast<unsigned long long>(workspace_limits.ceiling_bytes),
                     over_limit_count);
        for (size_t form = 1; form < graphs.size(); ++form) {
            const char* const refused = autotune_graphs[form] == nullptr ? ": cuDNN does not take it" : "";
            std::fprintf(stderr, "[thor convolution]   form=%zu %s%s\n", form, graphs[form].name.c_str(), refused);
        }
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
        fillFrontendConvolutionAutotuneTensorPool(timing_pool, stream);
        pool_done = phase_clock();

        // The contest (CudnnFrontendPlanContest.h): warm-up, calibration and timed rounds on rotating operands.
        std::vector<CudnnFrontendContestCandidate*> contestants;
        contestants.reserve(candidates.size());
        for (FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            contestants.push_back(&candidate);
        }
        uint32_t running = 0;  // the graph of the candidate that runs
        runCudnnFrontendPlanContest(
            [&](const CudnnFrontendContestCandidate& candidate) -> fe::graph::Graph& {
                running = static_cast<const FrontendConvolutionAutotuneCandidate&>(candidate).selection.graph;
                return *autotune_graphs[running];
            },
            stream,
            contestants,
            [&](fe::graph::Graph& graph, int iteration) {
                executeFrontendConvolutionPlanOnce(graph, graphs[running].moved, stream, timing_pool, iteration, op_name);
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

    const FrontendConvolutionValidator validate = make_validator();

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
                .workspace_bytes = workspaceOf(candidate),
                // In a tie the convolution as it is, and then cuDNN's rank.
                .plan_index = (static_cast<int64_t>(candidate.selection.graph) << 32) + candidate.plan_index,
            });
        }
        const std::optional<size_t> chosen = chooseConvolutionContestant(contestants, workspace_limits.limit_bytes);
        if (!chosen.has_value()) {
            break;
        }
        FrontendConvolutionAutotuneCandidate* candidate_to_validate = &candidates[chosen.value()];

        try {
            // Recreate the exact structured winner through the common cuDNN Frontend
            // recipe replay path. This move-only executable exists only long enough
            // to prove the recipe correct; selection publishes the immutable recipe and
            // production subsequently replays a fresh stamp-local executable from it.
            ScopedGpu candidate_graph_gpu(stream.getGpuNum());
            CudnnFrontendExecutablePlan candidate_plan = replayCudnnFrontendExecutablePlan(
                graphs[candidate_to_validate->selection.graph].make, candidate_to_validate->selection, stream.getCudnnHandle(), op_name,
                graphs[candidate_to_validate->selection.graph].kernels.from_cache);

            const ConvolutionKernelValidationResult validation_result = validate(candidate_plan, workspaceOf(*candidate_to_validate));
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
                     static_cast<unsigned long long>(workspace_limits.limit_bytes),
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

    // This is the publication boundary. Nothing leaves selection until an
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
    const std::vector<FrontendConvolutionGraph>& graphs,
    DataType compute_dtype,
    DataType lhs_dtype,
    DataType rhs_dtype,
    const FrontendConvolutionValidatorFactory& make_validator) {
    ScopedGpu scoped_gpu(stream.getGpuNum());

    // The workspace limits depend on free memory, so they are part of the key: a choice made with room to spare is not
    // reused once memory is scarce. They are powers of two, so they change only when free memory halves.
    const ConvolutionWorkspaceLimits workspace_limits = convolutionWorkspaceLimits(
        static_cast<uint64_t>(MachineEvaluator::instance().getFreeMemBytes(stream.getGpuNum())));
    std::string selection_cache_key = base_selection_cache_key + "workspace_limit=" + std::to_string(workspace_limits.limit_bytes) + ',' +
                                      std::to_string(workspace_limits.ceiling_bytes) + ';';
    for (const FrontendConvolutionGraph& graph : graphs) selection_cache_key += graph.name + ';';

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
                                                    graphs,
                                                    compute_dtype,
                                                    lhs_dtype,
                                                    rhs_dtype,
                                                    make_validator,
                                                    workspace_limits);
    });

    // Cache values are recipes, never executables.  Every stamp replays its own
    // fresh graph/plan even on a cache hit so descriptors, handles and workspace
    // ownership cannot cross execution domains.
    const auto replay_start = std::chrono::steady_clock::now();
    const FrontendConvolutionGraph& graph = graphs.at(selection.graph);
    CudnnFrontendExecutablePlan executable =
        replayCudnnFrontendExecutablePlan(graph.make, selection, stream.getCudnnHandle(), op_name, graph.kernels.from_cache);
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
    if (executable.workspaceBytes() > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) - bytesOf(graph.moved)) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name + " workspace does not fit size_t.");
    }

    built.workspace_bytes = static_cast<size_t>(executable.workspaceBytes() + bytesOf(graph.moved));
    built.moved = graph.moved;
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
    if (built.workspace_bytes != built.frontend_plan->workspaceBytes() + bytesOf(built.moved)) {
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
        const std::lock_guard<std::mutex> queueing(built.queueing);
        try {
            queueConvolutionPlan(built.moved, launch.tensor_pack, workspace_ptr, run_stream,
                                 [&](std::unordered_map<int64_t, void*>& pack, void* own) { built.frontend_plan->execute(handle, pack, own); });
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

// One convolution pass on its tensors: which of them are its two operands and its output.
//   forward:          lhs x, rhs w,  out y
//   backward-data:    lhs w, rhs dy, out dx
//   backward-filter:  lhs x, rhs dy, out dw
struct FrontendConvolutionPass {
    ConvolutionKernelValidationKind kind;
    bool is_3d;
    uint64_t groups;
    const ConvolutionSpatial2d& spatial_2d;
    const ConvolutionSpatial3d& spatial_3d;
    DataType compute_dtype;
    DataType output_dtype;
    const Tensor& lhs;
    DataType lhs_dtype;
    const Tensor& rhs;
    DataType rhs_dtype;
    const Tensor& out;
};

// The dtypes of the tensors where a convolution's x, w and y lie.
struct ConvolutionPassTypes {
    DataType x, w, y, compute;
};

// THOR_CUDNN_KERNEL_CACHE=0, to compare: no graph has a kernel cache.
static bool kernelCacheTurnedOff() {
    const char* const setting = std::getenv("THOR_CUDNN_KERNEL_CACHE");
    return setting != nullptr && std::string(setting) == "0";
}
static bool kernelCacheUsed() { return !kernelCacheTurnedOff() && cudnnGetVersion() >= 90500; }  // cuDNN before it has none

// The kernels cuDNN has compiled for graphs of the same operations, whatever their sizes: the convolution of that form with
// `behind` it. A graph has it with set_dynamic_shape_enabled(true), for it caches for graphs of any shape alone. The fastest
// engines behind a small filter compile a kernel for the graph (engine 1: about 300 ms), and a graph is built again for every
// layer: without the cache ResNet's two graphs took 5.7 s to choose, and 0.3 to 0.4 s a layer after that (RTX 5090, 27 Dec 2026).
// It is of compiled code alone; plans stay each layer's own.
static std::shared_ptr<fe::KernelCache> kernelCacheOf(const ConvolutionForm& form, const ConvolutionPassTypes& types, const std::string& behind, int device_num) {
    std::ostringstream key;
    key << "gpu=" << device_num << ";rank=" << form.y.size() << ";groups=" << form.groups << ";turned=" << form.turned
        << ";exchanged=" << form.exchanged << ";x=" << static_cast<int>(types.x) << ";w=" << static_cast<int>(types.w)
        << ";y=" << static_cast<int>(types.y) << ";compute=" << static_cast<int>(types.compute) << ';';
    appendFrontendConvolutionCacheVector(key, "stride", form.strides);
    appendFrontendConvolutionCacheVector(key, "dilation", form.dilations);
    appendFrontendConvolutionCacheVector(key, "pre", form.pre_padding);
    appendFrontendConvolutionCacheVector(key, "post", form.post_padding);
    key << behind;
    // Never freed: cuDNN may be unloaded before a static of this file.
    static std::mutex mutex;
    static auto& caches = *new std::map<std::string, std::shared_ptr<fe::KernelCache>>();
    const std::lock_guard<std::mutex> lock(mutex);
    std::shared_ptr<fe::KernelCache>& cache = caches[key.str()];
    if (cache == nullptr) cache = std::make_shared<fe::KernelCache>();
    return cache;
}

// What a pass of the layer's is to cuDNN in that form.
static ConvolutionKernelValidationKind nodeOf(const ConvolutionForm& form, ConvolutionKernelValidationKind pass) {
    using Kind = ConvolutionKernelValidationKind;
    if (form.exchanged) return Kind::Forward;
    if (!form.turned || pass == Kind::BackwardFilter) return pass;
    return pass == Kind::Forward ? Kind::BackwardData : Kind::Forward;
}

// A pass as a cuDNN Frontend graph of one node, by a form of its convolution. A tensor keeps the UID of what it is to the layer
// (X, W or Y), whatever it is to the graph: of a convolution turned round x is the layer's y or its gradient, and its forward is
// the layer's input gradient (conv_fprop(dy, w')), its input gradient the layer's forward (conv_dgrad(x, w')), and its filter
// gradient the layer's, turned (conv_wgrad(x, dy)). With the examples as channels it is the layer's filter gradient as
// conv_fprop(x, dy).
static std::shared_ptr<fe::graph::Graph> frontendConvolutionPassGraph(const ConvolutionForm& form,
                                                                      ConvolutionKernelValidationKind kind,
                                                                      const ConvolutionPassTypes& types,
                                                                      const std::shared_ptr<fe::KernelCache>& kernel_cache) {
    using Kind = ConvolutionKernelValidationKind;
    const std::string prefix = "thor_expr_conv" + std::to_string(form.strides.size()) + "d";
    struct Operand {
        const char* name;
        int64_t uid;
        const std::vector<uint64_t>& dims;
        DataType dtype;
    };
    const auto layersX = [&](const std::vector<uint64_t>& dims) { return Operand{"_x", CUDNN_FRONTEND_CONV_X_UID, dims, types.x}; };
    const auto layersW = [&](const std::vector<uint64_t>& dims) { return Operand{"_w", CUDNN_FRONTEND_CONV_W_UID, dims, types.w}; };
    const auto layersY = [&](const std::vector<uint64_t>& dims) { return Operand{"_y", CUDNN_FRONTEND_CONV_Y_UID, dims, types.y}; };
    const Operand x = form.turned ? layersY(form.x) : layersX(form.x);
    const Operand w = form.exchanged ? layersY(form.w) : layersW(form.w);
    const Operand y = form.turned ? layersX(form.y) : form.exchanged ? layersW(form.y) : layersY(form.y);
    const Kind node = nodeOf(form, kind);
    const Operand& written = node == Kind::Forward ? y : node == Kind::BackwardData ? x : w;

    const fe::DataType_t compute_dtype = toFrontendDataType(types.compute);
    auto graph = std::make_shared<fe::graph::Graph>();
    if (kernel_cache != nullptr) graph->set_dynamic_shape_enabled(true).set_kernel_cache(kernel_cache);
    graph->set_io_data_type(toFrontendDataType(written.dtype)).set_intermediate_data_type(compute_dtype).set_compute_data_type(compute_dtype);
    const auto read = [&](const Operand& operand) { return createFrontendConvolutionTensor(graph, prefix + operand.name, operand.uid, operand.dims, operand.dtype); };
    const auto configure = [&](auto attributes, const char* name) {
        attributes.set_name(prefix + name)
            .set_stride(form.strides)
            .set_dilation(form.dilations)
            .set_compute_data_type(compute_dtype)
            .set_convolution_mode(fe::ConvolutionMode_t::CROSS_CORRELATION);
        attributes.set_pre_padding(form.pre_padding);
        attributes.set_post_padding(form.post_padding);
        return attributes;
    };
    std::shared_ptr<fe::graph::Tensor_attributes> out;
    switch (node) {
        case Kind::Forward:
            out = graph->conv_fprop(read(x), read(w), configure(fe::graph::Conv_fprop_attributes(), "_fprop"));
            break;
        case Kind::BackwardData:
            out = graph->conv_dgrad(read(y), read(w), configure(fe::graph::Conv_dgrad_attributes(), "_dgrad"));
            break;
        case Kind::BackwardFilter:
            out = graph->conv_wgrad(read(y), read(x), configure(fe::graph::Conv_wgrad_attributes(), "_wgrad"));
            break;
    }
    setFrontendConvolutionOutputTensor(out, prefix + written.name + "_out", written.uid, written.dims, written.dtype);
    return graph;
}

static std::shared_ptr<BuiltConvolution> buildFrontendConvolutionPass(const FrontendConvolutionPass& pass, const Stream& stream) {
    using Kind = ConvolutionKernelValidationKind;
    const bool is_3d = pass.is_3d;
    if (is_3d) {
        validateConv3dSpatial(pass.spatial_3d);
    }
    struct PassNames {
        int64_t lhs_uid, rhs_uid, out_uid;
        const char* op;
    };
    const PassNames names = [&]() -> PassNames {
        switch (pass.kind) {
            case Kind::Forward:
                return {CUDNN_FRONTEND_CONV_X_UID, CUDNN_FRONTEND_CONV_W_UID, CUDNN_FRONTEND_CONV_Y_UID, is_3d ? "CONV3D forward" : "CONV2D forward"};
            case Kind::BackwardData:
                return {CUDNN_FRONTEND_CONV_W_UID, CUDNN_FRONTEND_CONV_Y_UID, CUDNN_FRONTEND_CONV_X_UID, is_3d ? "CONV3D backward-data" : "CONV2D backward-data"};
            case Kind::BackwardFilter:
                return {CUDNN_FRONTEND_CONV_X_UID, CUDNN_FRONTEND_CONV_Y_UID, CUDNN_FRONTEND_CONV_W_UID, is_3d ? "CONV3D backward-filter" : "CONV2D backward-filter"};
        }
        throw std::runtime_error("Unknown convolution pass kind.");
    }();
    const auto at = [&](int64_t uid) { return names.lhs_uid == uid ? &pass.lhs : names.rhs_uid == uid ? &pass.rhs : &pass.out; };
    const auto dtypeAt = [&](int64_t uid) { return names.lhs_uid == uid ? pass.lhs_dtype : names.rhs_uid == uid ? pass.rhs_dtype : pass.output_dtype; };

    ConvolutionForm as_it_is;
    as_it_is.x = at(CUDNN_FRONTEND_CONV_X_UID)->getDimensions();
    as_it_is.w = at(CUDNN_FRONTEND_CONV_W_UID)->getDimensions();
    as_it_is.y = at(CUDNN_FRONTEND_CONV_Y_UID)->getDimensions();
    as_it_is.groups = pass.groups;
    const auto setSpatial = [&](const auto& spatial) {
        as_it_is.strides = convolutionFrontendStrides(spatial);
        as_it_is.dilations = convolutionFrontendDilations(spatial);
        as_it_is.pre_padding = convolutionFrontendPrePadding(spatial);
        as_it_is.post_padding = convolutionFrontendPostPadding(spatial);
    };
    is_3d ? setSpatial(pass.spatial_3d) : setSpatial(pass.spatial_2d);

    // A forward is not timed turned round: what follows it in a network may run in one graph with it (CudnnFusedConvolution.h),
    // which reads the layer's own filter. Convolution3d times that form as an expression (ConvNdLayerContest.h).
    std::vector<ConvolutionForm> forms = convolutionFormsTimed() ? convolutionForms(as_it_is) : std::vector<ConvolutionForm>{as_it_is};
    if (pass.kind == Kind::Forward) std::erase_if(forms, [](const ConvolutionForm& form) { return form.turned; });
    // And what is a forward to cuDNN, its input gradient turned round among them, once more as a graph of any size, for which
    // cuDNN has another engine (71): RegNetX's 432 channels in 9 groups at 14x14 in 29 us and not 45 (BF16), ResNet-50's 1x1 at
    // stride 2 in 81 and not 178 (FP32); ResNeXt's 4 channels a group in 1300 and not 59 (Log 282). It takes no gradient so.
    // A grouped filter gradient is one as well with the examples as the channels, and timed as that of any size alone: 3-d ResNeXt's
    // 512 channels in 32 groups at 2x7x7 took 45 us so and 4 to write x and dY in that order, not 216 (FP32), RegNetX's 1008 in 21
    // at 7x7 14 and 8, not 57 (BF16). What cuDNN lists for the size itself was slower wherever this won, and no dense one gained (Log 284).
    if (convolutionFormsTimed() && kernelCacheUsed()) {
        if (pass.kind == Kind::BackwardFilter && pass.groups > 1 && as_it_is.w.back() > 1)
            if (std::optional<ConvolutionForm> exchanged = filterGradientAsForward(as_it_is)) forms.push_back(*std::move(exchanged));
        for (size_t form = 0, sized = forms.size(); form < sized; ++form) {
            if (nodeOf(forms[form], pass.kind) != Kind::Forward) continue;
            ConvolutionForm any_size = forms[form];
            any_size.name += kAnySizeForm;
            any_size.any_size = true;
            forms.push_back(std::move(any_size));
        }
        std::erase_if(forms, [](const ConvolutionForm& form) { return form.exchanged && !form.any_size; });
    }
    // An FP32 filter gradient of FP16 tensors is of scaled operands in every form (ScaledFp16.h; the owner's decision, 27 Dec 2026):
    // cuDNN writes none in FP32 (Log 289). Not in the one that is a forward, whose operands are moved already.
    if (pass.kind == Kind::BackwardFilter && pass.lhs_dtype == DataType::FP16 && pass.rhs_dtype == DataType::FP16 && pass.output_dtype == DataType::FP32) {
        std::erase_if(forms, [](const ConvolutionForm& form) { return form.exchanged; });
        for (ConvolutionForm& form : forms) {
            form.name += kScaledFp16Form;
            form.scaled_fp16 = true;
        }
    }
    if (const std::optional<std::string>& only = convolutionFormForTests()) {
        const auto found = std::find_if(forms.begin(), forms.end(), [&](const ConvolutionForm& form) { return form.name == *only; });
        if (found != forms.end()) forms = {ConvolutionForm(*found)};
    }
    const ConvolutionPassTypes types{dtypeAt(CUDNN_FRONTEND_CONV_X_UID), dtypeAt(CUDNN_FRONTEND_CONV_W_UID), dtypeAt(CUDNN_FRONTEND_CONV_Y_UID), pass.compute_dtype};
    // The tensor of the pass that a plan has in another order: turned, or by an order of the layer's elements or of its own.
    const auto movedTensor = [&](int64_t uid, bool written, const auto& how) {
        const Tensor& layers = *at(uid);
        MovedPlanTensor tensor{.uid = uid, .written = written, .elements = layers.getTotalNumElements()};
        tensor.element_bytes = static_cast<uint32_t>(layers.getArraySizeInBytes() / tensor.elements);
        if constexpr (std::is_same_v<std::decay_t<decltype(how)>, FilterTurn>) {
            tensor.move = written ? how.back() : how;
        } else {
            // The layer's tensor may lie at any element, the plan's at 256 bytes.
            const uintptr_t layers_at = tensor.element_bytes, plans_at = 256;
            tensor.move = planCopyToDense(how.dims, how.strides, tensor.element_bytes, written ? plans_at : layers_at, written ? layers_at : plans_at);
        }
        return tensor;
    };
    // An FP16 operand of a filter gradient, its channels scaled, and the gradient that the plan writes of the two.
    const auto scaledTensor = [&](int64_t uid) {
        const uint64_t elements = at(uid)->getTotalNumElements(), channels = at(uid)->getDimensions().back();
        return MovedPlanTensor{.uid = uid,
                               .move = ScaledOperand{.rows = elements / channels, .channels = static_cast<uint32_t>(channels)},
                               .elements = elements,
                               .element_bytes = 2};
    };
    const auto unscaledTensor = [&](const ConvolutionForm& form) {
        const uint64_t elements = at(CUDNN_FRONTEND_CONV_W_UID)->getTotalNumElements(), outputs = as_it_is.w.front(), group_inputs = as_it_is.w.back();
        return MovedPlanTensor{.uid = CUDNN_FRONTEND_CONV_W_UID,
                               .written = true,
                               .move = UnscaledFilter{.outputs = outputs,
                                                      .taps = elements / outputs / group_inputs,
                                                      .group_inputs = group_inputs,
                                                      .groups = as_it_is.groups,
                                                      .turned = form.turned},
                               .elements = elements,
                               .element_bytes = 2};
    };
    std::vector<FrontendConvolutionGraph> graphs;
    for (const ConvolutionForm& form : forms) {
        FrontendConvolutionGraph& graph = graphs.emplace_back();
        const ConvolutionPassTypes graph_types =
            form.scaled_fp16 ? ConvolutionPassTypes{DataType::FP16, DataType::FP16, DataType::FP16, pass.compute_dtype} : types;
        const std::shared_ptr<fe::KernelCache> kernel_cache = form.any_size ? kernelCacheOf(form, types, "alone", stream.getGpuNum()) : nullptr;
        graph.make = [&form, &pass, graph_types, kernel_cache]() { return frontendConvolutionPassGraph(form, pass.kind, graph_types, kernel_cache); };
        graph.kernels.from_cache = form.any_size;
        graph.name = form.name;
        if (form.scaled_fp16) {
            graph.moved = {scaledTensor(CUDNN_FRONTEND_CONV_X_UID), scaledTensor(CUDNN_FRONTEND_CONV_Y_UID), unscaledTensor(form)};
            continue;
        }
        if (form.turned) graph.moved = {movedTensor(CUDNN_FRONTEND_CONV_W_UID, pass.kind == Kind::BackwardFilter, form.turn())};
        if (form.exchanged) {
            const ConvolutionForm::Exchange exchange = form.exchange();
            graph.moved = {movedTensor(CUDNN_FRONTEND_CONV_X_UID, false, exchange.x), movedTensor(CUDNN_FRONTEND_CONV_Y_UID, false, exchange.dy),
                           movedTensor(CUDNN_FRONTEND_CONV_W_UID, true, exchange.dw)};
        }
    }

    const std::vector<FrontendConvolutionAutotuneBinding> autotune_bindings = {
        {names.lhs_uid, pass.lhs, true}, {names.rhs_uid, pass.rhs, true}, {names.out_uid, pass.out, true}};

    FrontendConvolutionCorrectnessValidation correctness_validation;
    correctness_validation.lhs_uid = names.lhs_uid;
    correctness_validation.rhs_uid = names.rhs_uid;
    correctness_validation.output_uid = names.out_uid;
    ConvolutionKernelValidationSpec& spec = correctness_validation.spec;
    spec.kind = pass.kind;
    spec.is_3d = is_3d;
    spec.groups = pass.groups;
    spec.stride_d = is_3d ? pass.spatial_3d.stride_d : 1;
    spec.stride_h = is_3d ? pass.spatial_3d.stride_h : pass.spatial_2d.stride_h;
    spec.stride_w = is_3d ? pass.spatial_3d.stride_w : pass.spatial_2d.stride_w;
    spec.pre_padding_d = is_3d ? pass.spatial_3d.pre_padding_d : 0;
    spec.pre_padding_h = is_3d ? pass.spatial_3d.pre_padding_h : pass.spatial_2d.pre_padding_h;
    spec.pre_padding_w = is_3d ? pass.spatial_3d.pre_padding_w : pass.spatial_2d.pre_padding_w;
    spec.dilation_d = is_3d ? pass.spatial_3d.dilation_d : 1;
    spec.dilation_h = is_3d ? pass.spatial_3d.dilation_h : pass.spatial_2d.dilation_h;
    spec.dilation_w = is_3d ? pass.spatial_3d.dilation_w : pass.spatial_2d.dilation_w;
    spec.compute_dtype = pass.compute_dtype;

    const std::string selection_cache_key = frontendConvolutionSelectionCacheKey(
        stream, pass.kind, is_3d, pass.groups, pass.compute_dtype, as_it_is.strides, as_it_is.dilations, as_it_is.pre_padding, as_it_is.post_padding, autotune_bindings);
    const TensorPlacement workspace_placement = pass.kind == Kind::Forward ? pass.lhs.getPlacement() : pass.out.getPlacement();
    // By Thor's independent oracle.
    const auto make_validator = [&]() -> FrontendConvolutionValidator {
        auto buffers = std::make_shared<FrontendConvolutionValidationBuffers>(createFrontendConvolutionValidationBuffers(autotune_bindings, correctness_validation, stream));
        return [&, buffers](const CudnnFrontendExecutablePlan& candidate, uint64_t workspace_bytes) {
            const uint32_t graph = candidate.selection().graph;
            FrontendConvolutionCorrectnessValidation validation = correctness_validation;
            validation.spec.rounded_to = forms[graph].scaled_fp16 ? DataType::FP16 : DataType::FP32;
            return validateFrontendConvolutionCandidate(candidate, stream, *buffers, workspace_placement, validation, graphs[graph].moved, workspace_bytes,
                                                        names.op);
        };
    };
    auto built = std::make_shared<BuiltConvolution>();
    prepareFrontendConvolutionExecutable(*built,
                                         stream,
                                         selection_cache_key,
                                         autotune_bindings,
                                         workspace_placement,
                                         names.op,
                                         graphs,
                                         pass.compute_dtype,
                                         pass.lhs_dtype,
                                         pass.rhs_dtype,
                                         make_validator);
    built->form = forms[built->frontend_plan->selection().graph];
    return built;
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

    return buildFrontendConvolutionPass({.kind = ConvolutionKernelValidationKind::Forward,
                                         .is_3d = is_3d,
                                         .groups = groups,
                                         .spatial_2d = compiled_convolution->spatial_2d,
                                         .spatial_3d = compiled_convolution->spatial_3d,
                                         .compute_dtype = compiled_convolution->compute_dtype,
                                         .output_dtype = compiled_convolution->output_dtype,
                                         .lhs = input,
                                         .lhs_dtype = compiled_convolution->input_dtype,
                                         .rhs = filter,
                                         .rhs_dtype = compiled_convolution->filter_dtype,
                                         .out = output},
                                        stream);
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

    const auto& compiled = *compiled_convolution_backward;
    return buildFrontendConvolutionPass({.kind = is_backward_data ? ConvolutionKernelValidationKind::BackwardData
                                                                  : ConvolutionKernelValidationKind::BackwardFilter,
                                         .is_3d = is_3d,
                                         .groups = groups,
                                         .spatial_2d = compiled.spatial_2d,
                                         .spatial_3d = compiled.spatial_3d,
                                         .compute_dtype = compiled.compute_dtype,
                                         .output_dtype = compiled.output_dtype,
                                         .lhs = input,
                                         .lhs_dtype = compiled.input_dtype,
                                         .rhs = grad_output,
                                         .rhs_dtype = compiled.grad_output_dtype,
                                         .out = output},
                                        stream);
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

static std::string fp8RivalKey(DataType compute_dtype) { return "compute=" + std::to_string(static_cast<int>(compute_dtype)); }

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
    // The destination a caller gave for this output, or for a final output that is a reshape of it (a rank-1
    // convolution's, of this stage's [N, W, 1, K]): the convolution writes it there, in the stage's dims, and nothing
    // is copied after the stages.
    std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
    if (stage.convolution->fp8 && !stage.convolution->is_3d) {
        if (!preallocated.has_value()) {
            preallocated = Tensor(inputTensor.getPlacement(), TensorDescriptor(stage.convolution->output_dtype, output_dims));
        }
        const std::optional<Fp8ConvolutionSpec> spec = fp8ConvolutionSpec(Fp8ConvolutionPass::FORWARD,
                                                                          stage.convolution->spatial_2d,
                                                                          stage.convolution->groups,
                                                                          inputTensor.getDimensions(),
                                                                          inputTensor.getDataType(),
                                                                          filterTensor.getDimensions(),
                                                                          filterTensor.getDataType(),
                                                                          output_dims,
                                                                          stage.convolution->output_dtype);
        std::shared_ptr<StampedFp8Convolution> fp8;
        if (spec.has_value()) {
            fp8 = stampFp8Convolution(spec.value(),
                                      fp8ConvolutionTensors(Fp8ConvolutionPass::FORWARD, inputTensor, filterTensor, preallocated.value()),
                                      stream,
                                      fp8RivalKey(stage.convolution->compute_dtype),
                                      [&](Fp8ConvolutionTensors& tensors) -> std::function<void()> {
                                          const std::shared_ptr<StampedConvolution> cudnn =
                                              equation.stampConvolution(stage.convolution, tensors.x, tensors.filter, tensors.y, stream);
                                          return [cudnn]() { cudnn->run(); };
                                      });
        }
        if (fp8) {
            values[stageOutput.value_id] = preallocated.value();
            producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
            stampedStages.emplace_back(fp8, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
            return;
        }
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
    // As the forward stage: a gradient that is a reshape of this stage's result (a rank-1 convolution's dX and dW)
    // is written into the tensor the caller gave for it. (Through patch 2238 both stages took a destination only by
    // their own output's name, so a reshaped one was copied into place after the stages, every run: a tenth of a dense
    // Convolution1d's backward on cuDNN, plans/Thor_Convolution_Performance_Log89 and Log90.)
    std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
    const CompiledConvolutionBackward& compiled = *stage.convolution_backward;
    std::optional<Fp8ConvolutionSpec> fp8Spec;
    if (compiled.fp8 && (compiled.op == ExprOp::CONV2D_BACKWARD_DATA || compiled.op == ExprOp::CONV2D_BACKWARD_FILTER)) {
        if (!preallocated.has_value()) {
            preallocated = Tensor(inputTensor.getPlacement(), TensorDescriptor(compiled.output_dtype, output_dims));
        }
        fp8Spec = fp8ConvolutionSpec(
            compiled.op == ExprOp::CONV2D_BACKWARD_DATA ? Fp8ConvolutionPass::INPUT_GRADIENT : Fp8ConvolutionPass::FILTER_GRADIENT,
            compiled.spatial_2d,
            compiled.groups,
            inputTensor.getDimensions(),
            inputTensor.getDataType(),
            gradOutputTensor.getDimensions(),
            gradOutputTensor.getDataType(),
            output_dims,
            compiled.output_dtype);
    }
    if (fp8Spec.has_value()) {
        const Fp8ConvolutionTensors tensors = fp8ConvolutionTensors(fp8Spec->pass, inputTensor, gradOutputTensor, preallocated.value());
        const std::shared_ptr<StampedFp8Convolution> fp8 =
            stampFp8Convolution(fp8Spec.value(),
                                tensors,
                                stream,
                                fp8RivalKey(compiled.compute_dtype),
                                [&](Fp8ConvolutionTensors& slot) -> std::function<void()> {
                                    const bool writes_dx = fp8Spec->writesDx();
                                    const std::shared_ptr<StampedConvolutionBackward> cudnn = equation.stampConvolutionBackward(
                                        stage.convolution_backward, writes_dx ? slot.filter : slot.x, slot.y, writes_dx ? slot.dx : slot.dw, stream);
                                    return [cudnn]() { cudnn->run(); };
                                });
        const Fp8GradientStage gradient{.stage_index = static_cast<uint32_t>(stampedStages.size()),
                                        .compiled = stage.convolution_backward,
                                        .spec = fp8Spec.value(),
                                        .tensors = tensors,
                                        .output_value_id = stageOutput.value_id};
        if (joinFp8Gradients(gradient, dependency_stage_indices, stage_flops, logical_stage_bytes)) {
            return;
        }
        last_fp8_gradient = gradient;
        if (fp8) {
            values[stageOutput.value_id] = preallocated.value();
            producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
            stampedStages.emplace_back(fp8, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
            return;
        }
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

// The gradient about to be stamped together with the other one of its convolution, where that is the stage before it and
// the two as one FP8 pass are what should run: that stage is taken back and one that writes both is put in its place.
bool FusedEquation::StampContext::joinFp8Gradients(const Fp8GradientStage& gradient,
                                                   const std::vector<uint32_t>& dependency_stage_indices,
                                                   uint64_t stage_flops,
                                                   uint64_t logical_stage_bytes) {
    if (!last_fp8_gradient.has_value()) {
        return false;
    }
    const Fp8GradientStage other = last_fp8_gradient.value();
    // Where a caller's output is an input of the plan, the order of reads and writes is recorded by stage: left alone.
    if (other.stage_index + 1 != gradient.stage_index || !aliased_preallocated_tensor_ids.empty() ||
        std::find(dependency_stage_indices.begin(), dependency_stage_indices.end(), other.stage_index) != dependency_stage_indices.end()) {
        return false;
    }
    const Fp8GradientStage& dx = gradient.spec.writesDx() ? gradient : other;
    const Fp8GradientStage& dw = gradient.spec.writesDx() ? other : gradient;
    if (!fp8GradientsSpec(dx.spec, dw.spec).has_value() || dx.compiled->compute_dtype != dw.compiled->compute_dtype ||
        dx.tensors.y.getMemPtr<void>() != dw.tensors.y.getMemPtr<void>()) {
        return false;
    }
    Fp8ConvolutionTensors tensors = dx.tensors;
    tensors.x = dw.tensors.x;
    tensors.dw = dw.tensors.dw;
    const std::shared_ptr<StampedFp8Convolution> both =
        stampFp8Gradients(dx.spec,
                          dw.spec,
                          tensors,
                          stream,
                          fp8RivalKey(dx.compiled->compute_dtype),
                          [&](Fp8ConvolutionTensors& slot) -> std::function<void()> {
                              const std::shared_ptr<StampedConvolutionBackward> cudnn_dx =
                                  equation.stampConvolutionBackward(dx.compiled, slot.filter, slot.y, slot.dx, stream);
                              const std::shared_ptr<StampedConvolutionBackward> cudnn_dw =
                                  equation.stampConvolutionBackward(dw.compiled, slot.x, slot.y, slot.dw, stream);
                              return [cudnn_dx, cudnn_dw]() {
                                  cudnn_dx->run();
                                  cudnn_dw->run();
                              };
                          });
    if (!both) {
        return false;
    }
    const StampedExecutionStage& before = stampedStages.back();
    std::vector<uint32_t> dependencies = before.dependency_stage_indices;
    dependencies.insert(dependencies.end(), dependency_stage_indices.begin(), dependency_stage_indices.end());
    std::sort(dependencies.begin(), dependencies.end());
    dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());
    const uint64_t flops = before.flop_count + stage_flops, bytes = before.logical_byte_count + logical_stage_bytes;
#ifdef THOR_DEBUG
    const ExpressionExecutionProvenance provenance = before.execution_provenance;
#endif
    stampedStages.pop_back();
    stampedStages.emplace_back(both, std::move(dependencies), flops, bytes);
#ifdef THOR_DEBUG
    // stampCompiledStage marks the stages it finds added, and this stage takes another's place.
    stampedStages.back().execution_provenance = provenance;
#endif
    values[gradient.output_value_id] = gradient.spec.writesDx() ? tensors.dx : tensors.dw;
    producer_stage_by_value_id[gradient.output_value_id] = other.stage_index;
    last_fp8_gradient.reset();
    return true;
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
            node.conv_spatial_2d, supported_input_dtype, supported_filter_dtype, output_dtype, compute_dtype, node.conv_groups, node.conv_fp8);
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
                                                        node.conv_groups,
                                                        node.conv_fp8);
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
        convolutionWorkspaceLimits(static_cast<uint64_t>(MachineEvaluator::instance().getFreeMemBytes(stream.getGpuNum()))).ceiling_bytes;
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
    fillFrontendConvolutionAutotuneTensorPool(pool, stream);
    const auto execute = [&](fe::graph::Graph& selected, int iteration) {
        executeFrontendConvolutionPlanOnce(selected, {}, stream, pool, iteration, op_name);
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
    std::vector<const FrontendConvolutionAutotuneCandidate*> by_time;
    for (const FrontendConvolutionAutotuneCandidate& candidate : candidates)
        if (candidate.rejection_reason.empty() && std::isfinite(candidate.score_ms)) by_time.push_back(&candidate);
    std::sort(by_time.begin(), by_time.end(), [](const auto* a, const auto* b) { return a->score_ms < b->score_ms; });
    std::set<int64_t> engines;
    for (const FrontendConvolutionAutotuneCandidate* const candidate : by_time) {
        if (!engines.insert(candidate->selection.engine_id).second) continue;
        std::ostringstream one;
        one << (result.timed.empty() ? "e" : " e") << candidate->selection.engine_id << ' ';
        one << std::fixed << std::setprecision(1) << 1000.0 * candidate->score_ms;
        result.timed += one.str();
    }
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

// One convolution pass as a graph of its own on operands described to cuDNN by extents and strides, by the plan contest
// (runFusedConv1dProbeGraph): the probes below.
struct ConvolutionPassProbe {
    CudnnConv2dProbePass pass = CudnnConv2dProbePass::FORWARD;
    FrontendConvolutionDescriptor x, w, y;
    std::vector<int64_t> stride, dilation, pre_padding, post_padding;
    DataType dtype = DataType::BF16;
    std::optional<DataType> written_dtype = std::nullopt;  // CudnnConvNdPassProbeSpec's
    DataType compute_dtype = DataType::FP32;
    const char* forward_name = "";
    const char* backward_data_name = "";
    const char* backward_filter_name = "";
    CudnnBehindPass behind = CudnnBehindPass::NOTHING;
    bool any_size = false;  // CudnnConvNdPassProbeSpec's
};

static CudnnFusedConv1dProbeResult runConvolutionPassProbe(const ConvolutionPassProbe& probe, Tensor& x, Tensor& w, Tensor& y, const Stream& stream) {
    CudnnFusedConv1dProbeSpec types;  // the graph's and the contest's types
    types.dtype = probe.dtype;
    types.compute_dtype = probe.compute_dtype;
    auto graph = fusedConv1dProbeGraph(types);
    if (probe.any_size) graph->set_dynamic_shape_enabled(true).set_kernel_cache(std::make_shared<fe::KernelCache>());
    const DataType written = probe.written_dtype.value_or(probe.dtype);
    const auto tensorOf = [&](const char* name, int64_t uid, const FrontendConvolutionDescriptor& described, DataType dtype) {
        return graph->tensor(fe::graph::Tensor_attributes()
                                 .set_name(name)
                                 .set_uid(uid)
                                 .set_dim(described.dims)
                                 .set_stride(described.strides)
                                 .set_data_type(toFrontendDataType(dtype)));
    };
    const auto input = [&](const char* name, int64_t uid, const FrontendConvolutionDescriptor& described) {
        return tensorOf(name, uid, described, probe.dtype);
    };
    std::vector<FrontendConvolutionAutotuneBinding> bindings = {
        {CUDNN_FRONTEND_CONV_X_UID, x, true}, {CUDNN_FRONTEND_CONV_W_UID, w, true}, {CUDNN_FRONTEND_CONV_Y_UID, y, true}};
    const auto output = [&](std::shared_ptr<fe::graph::Tensor_attributes> tensor,
                            const char* name,
                            int64_t uid,
                            const FrontendConvolutionDescriptor& described) {
        fe::graph::Pointwise_attributes step;
        step.set_name("probe_step").set_compute_data_type(fe::DataType_t::FLOAT);
        if (probe.behind == CudnnBehindPass::IDENTITY) {
            tensor = graph->pointwise(tensor, step.set_mode(fe::PointwiseMode_t::IDENTITY));
        } else if (probe.behind != CudnnBehindPass::NOTHING) {
            constexpr int64_t kZerosUid = 7'100'000;
            std::vector<uint64_t> channels(described.dims.size(), 1);  // a packed channels-last tensor of one position
            channels.back() = static_cast<uint64_t>(described.dims[1]);
            Tensor zeros(y.getPlacement(), TensorDescriptor(written, channels));
            zeros.fill(0.0F, stream);
            bindings.push_back({kZerosUid, zeros, true});
            tensor = graph->pointwise(tensor, tensorOf("probe_zeros", kZerosUid, frontendConvolutionDescriptor(channels, "probe_zeros"), written),
                                      step.set_mode(fe::PointwiseMode_t::ADD));
            if (probe.behind == CudnnBehindPass::ZERO_BIAS_RELU)
                tensor = graph->pointwise(tensor, step.set_name("probe_relu").set_mode(fe::PointwiseMode_t::RELU_FWD));
        }
        tensor->set_output(true)
            .set_name(name)
            .set_uid(uid)
            .set_dim(described.dims)
            .set_stride(described.strides)
            .set_data_type(toFrontendDataType(written));
    };
    const auto configure = [&](auto attributes, const char* name) {
        attributes.set_name(name)
            .set_stride(probe.stride)
            .set_dilation(probe.dilation)
            .set_compute_data_type(toFrontendDataType(probe.compute_dtype))
            .set_convolution_mode(fe::ConvolutionMode_t::CROSS_CORRELATION);
        attributes.set_pre_padding(probe.pre_padding);
        attributes.set_post_padding(probe.post_padding);
        return attributes;
    };
    const char* op_name = probe.forward_name;
    switch (probe.pass) {
        case CudnnConv2dProbePass::FORWARD: {
            auto x_tensor = input("probe_x", CUDNN_FRONTEND_CONV_X_UID, probe.x);
            auto w_tensor = input("probe_w", CUDNN_FRONTEND_CONV_W_UID, probe.w);
            output(graph->conv_fprop(x_tensor, w_tensor, configure(fe::graph::Conv_fprop_attributes(), "probe_fprop")), "probe_y",
                   CUDNN_FRONTEND_CONV_Y_UID, probe.y);
            break;
        }
        case CudnnConv2dProbePass::BACKWARD_DATA: {
            auto dy_tensor = input("probe_dy", CUDNN_FRONTEND_CONV_Y_UID, probe.y);
            auto w_tensor = input("probe_w", CUDNN_FRONTEND_CONV_W_UID, probe.w);
            output(graph->conv_dgrad(dy_tensor, w_tensor, configure(fe::graph::Conv_dgrad_attributes(), "probe_dgrad")), "probe_dx",
                   CUDNN_FRONTEND_CONV_X_UID, probe.x);
            op_name = probe.backward_data_name;
            break;
        }
        case CudnnConv2dProbePass::BACKWARD_FILTER: {
            auto x_tensor = input("probe_x", CUDNN_FRONTEND_CONV_X_UID, probe.x);
            auto dy_tensor = input("probe_dy", CUDNN_FRONTEND_CONV_Y_UID, probe.y);
            output(graph->conv_wgrad(dy_tensor, x_tensor, configure(fe::graph::Conv_wgrad_attributes(), "probe_wgrad")), "probe_dw",
                   CUDNN_FRONTEND_CONV_W_UID, probe.w);
            op_name = probe.backward_filter_name;
            break;
        }
    }
    return runFusedConv1dProbeGraph(*graph, bindings, types, stream, op_name);
}

CudnnFusedConv1dProbeResult probeCudnnChannelSliceConv2d(const CudnnChannelSliceConv2dProbeSpec& spec,
                                                         Tensor& x,
                                                         Tensor& w,
                                                         Tensor& y,
                                                         const Stream& stream) {
    const std::vector<uint64_t> xd = x.getDimensions(), wd = w.getDimensions(), yd = y.getDimensions();
    const auto probed = [&](const Tensor& tensor) {
        return tensor.getDataType() == spec.dtype && tensor.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU;
    };
    if (xd.size() != 4 || wd.size() != 4 || yd.size() != 4 || !probed(x) || !probed(w) || !probed(y) || spec.filter_channels == 0 ||
        spec.channels_in % spec.filter_channels != 0 || spec.channels_out % (spec.channels_in / spec.filter_channels) != 0 ||
        xd[3] < spec.channels_in || yd[3] < spec.channels_out || xd[0] != yd[0] ||
        wd != std::vector<uint64_t>{spec.channels_out, spec.kernel_height, spec.kernel_width, spec.filter_channels}) {
        throw std::invalid_argument("cuDNN channel slice probe: x, w and y do not match the spec (dims, dtype, GPU).");
    }
    // The first `channels` channels of a channels-last tensor: cuDNN's [N, C, H, W] extents with the strides of the tensor
    // they lie in. For all of the tensor's channels that is its packed description, as the stage gives it.
    const auto firstChannels = [](const std::vector<uint64_t>& tensor, uint64_t channels) {
        const auto i64 = [](uint64_t v) { return static_cast<int64_t>(v); };
        FrontendConvolutionDescriptor described;
        described.dims = {i64(tensor[0]), i64(channels), i64(tensor[1]), i64(tensor[2])};
        described.strides = {i64(tensor[1] * tensor[2] * tensor[3]), 1, i64(tensor[2] * tensor[3]), i64(tensor[3])};
        return described;
    };
    ConvolutionPassProbe probe;
    probe.pass = spec.pass;
    probe.x = firstChannels(xd, spec.channels_in);
    probe.w = firstChannels(wd, spec.filter_channels);
    probe.y = firstChannels(yd, spec.channels_out);
    probe.stride = convolutionFrontendStrides(spec.spatial);
    probe.dilation = convolutionFrontendDilations(spec.spatial);
    probe.pre_padding = convolutionFrontendPrePadding(spec.spatial);
    probe.post_padding = convolutionFrontendPostPadding(spec.spatial);
    probe.dtype = spec.dtype;
    probe.compute_dtype = spec.compute_dtype;
    probe.forward_name = "conv2d channel slice forward probe";
    probe.backward_data_name = "conv2d channel slice backward-data probe";
    probe.backward_filter_name = "conv2d channel slice backward-filter probe";
    return runConvolutionPassProbe(probe, x, w, y, stream);
}

CudnnFusedConv1dProbeResult probeCudnnConvNdPass(const CudnnConvNdPassProbeSpec& spec, Tensor& x, Tensor& w, Tensor& y, const Stream& stream) {
    const std::vector<uint64_t> xd = x.getDimensions(), wd = w.getDimensions(), yd = y.getDimensions();
    const size_t axes = spec.stride.size();
    using Pass = CudnnConv2dProbePass;
    const auto probed = [&](const Tensor& tensor, Pass writes_it) {
        return tensor.getDimensions().size() == axes + 2 &&
               tensor.getDataType() == (spec.pass == writes_it ? spec.written_dtype.value_or(spec.dtype) : spec.dtype) &&
               tensor.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU;
    };
    if ((axes != 2 && axes != 3) || spec.dilation.size() != axes || spec.pre_padding.size() != axes || spec.post_padding.size() != axes ||
        !probed(x, Pass::BACKWARD_DATA) || !probed(w, Pass::BACKWARD_FILTER) || !probed(y, Pass::FORWARD) || xd.front() != yd.front() || wd.front() != yd.back() || wd.back() == 0 ||
        xd.back() % wd.back() != 0 || yd.back() % (xd.back() / wd.back()) != 0) {
        throw std::invalid_argument("cuDNN convNd pass probe: x, w and y do not match the spec (rank, dims, dtype, GPU).");
    }
    const bool grouped = xd.back() != wd.back(), strided = std::any_of(spec.stride.begin(), spec.stride.end(), [](int64_t stride) { return stride != 1; });
    if (spec.behind != CudnnBehindPass::NOTHING && (spec.pass == CudnnConv2dProbePass::BACKWARD_FILTER ||
                                                    (spec.pass == CudnnConv2dProbePass::BACKWARD_DATA && (grouped || strided)))) {
        CudnnFusedConv1dProbeResult refused;
        refused.message = "cuDNN takes nothing behind a filter gradient (9.29 ends the process) "
                          "nor, by its documentation, behind a grouped or a strided backward-data pass";
        return refused;
    }
    ConvolutionPassProbe probe;
    probe.pass = spec.pass;
    probe.x = frontendConvolutionDescriptor(xd, "probe_x");
    probe.w = frontendConvolutionDescriptor(wd, "probe_w");
    probe.y = frontendConvolutionDescriptor(yd, "probe_y");
    probe.stride = spec.stride;
    probe.dilation = spec.dilation;
    probe.pre_padding = spec.pre_padding;
    probe.post_padding = spec.post_padding;
    probe.dtype = spec.dtype;
    probe.written_dtype = spec.written_dtype;
    probe.compute_dtype = spec.compute_dtype;
    probe.behind = spec.behind;
    probe.any_size = spec.any_size;
    probe.forward_name = "convNd forward probe";
    probe.backward_data_name = "convNd backward-data probe";
    probe.backward_filter_name = "convNd backward-filter probe";
    return runConvolutionPassProbe(probe, x, w, y, stream);
}

// A convolution with the pointwise kernels behind it as one graph (CudnnFusedConvolution.h).
namespace {

constexpr int64_t CUDNN_FUSED_INPUT_UID = 7'200'000;   // of the epilogue's first; the others follow
constexpr int64_t CUDNN_FUSED_OUTPUT_UID = 7'300'000;
constexpr const char* kFusedConvolution = "convolution with its epilogue";

std::optional<CudnnFusedGraph> scoped_fused_graph;  // ScopedCudnnFusedGraph's

fe::PointwiseMode_t toFrontendMode(CudnnEpilogue::Op op) {
    using Op = CudnnEpilogue::Op;
    using Mode = fe::PointwiseMode_t;
    switch (op) {
        case Op::Add: return Mode::ADD;
        case Op::Subtract: return Mode::SUB;
        case Op::Multiply: return Mode::MUL;
        case Op::Divide: return Mode::DIV;
        case Op::Maximum: return Mode::MAX;
        case Op::Minimum: return Mode::MIN;
        case Op::Negate: return Mode::NEG;
        case Op::Absolute: return Mode::ABS;
        case Op::Exponential: return Mode::EXP;
        case Op::Logarithm: return Mode::LOG;
        case Op::SquareRoot: return Mode::SQRT;
        case Op::Sine: return Mode::SIN;
        case Op::Cosine: return Mode::COS;
        case Op::Tangent: return Mode::TAN;
        case Op::Floor: return Mode::FLOOR;
        case Op::Ceiling: return Mode::CEIL;
        case Op::ErrorFunction: return Mode::ERF;
        case Op::Sigmoid: return Mode::SIGMOID_FWD;
        case Op::Tanh: return Mode::TANH_FWD;
        case Op::Relu: return Mode::RELU_FWD;
        case Op::Gelu: return Mode::GELU_FWD;
        case Op::Swish: return Mode::SWISH_FWD;
    }
    throw std::logic_error("CudnnEpilogue: an unknown operation.");
}

// What makes the plans of a convolution with its epilogue. Each has the fastest somewhere: with a bias alone behind the
// convolution, cuDNN's precompiled kernels at 512 channels (28x28) and those compiled for graphs of any size at 64 (112x112).
enum class FusedKernels {
    Precompiled,
    AnySize,  // compiled for these operations, whatever the sizes, and kept (kernelCacheOf)
    OneSize,  // for this one size: oneSizeGraphs'; or, for comparison, all of cuDNN's, compiled again for each graph (THOR_CUDNN_KERNEL_CACHE=0)
};
const char* nameOf(FusedKernels kernels) { return kernels == FusedKernels::Precompiled ? "precompiled" : kernels == FusedKernels::AnySize ? "for any size" : "for one size"; }

std::vector<FusedKernels> fusedKernelsTried() {
    if (kernelCacheTurnedOff()) return {FusedKernels::OneSize};
    if (!kernelCacheUsed()) return {FusedKernels::Precompiled};
    return {FusedKernels::Precompiled, FusedKernels::AnySize};
}

std::shared_ptr<fe::graph::Graph> fusedConvolutionGraph(const CompiledConvolution& convolution,
                                                        const ConvolutionForm& geometry,
                                                        const CudnnEpilogue& epilogue,
                                                        const std::shared_ptr<fe::KernelCache>& kernel_cache) {
    using Value = CudnnEpilogue::Value;
    auto graph = std::make_shared<fe::graph::Graph>();
    if (kernel_cache != nullptr) graph->set_dynamic_shape_enabled(true).set_kernel_cache(kernel_cache);
    graph->set_io_data_type(toFrontendDataType(convolution.output_dtype)).set_intermediate_data_type(fe::DataType_t::FLOAT).set_compute_data_type(toFrontendDataType(convolution.compute_dtype));

    const auto x = createFrontendConvolutionTensor(graph, "fused_x", CUDNN_FRONTEND_CONV_X_UID, geometry.x, convolution.input_dtype);
    const auto w = createFrontendConvolutionTensor(graph, "fused_w", CUDNN_FRONTEND_CONV_W_UID, geometry.w, convolution.filter_dtype);
    fe::graph::Conv_fprop_attributes attributes;
    attributes.set_name("thor_fused_fprop")
        .set_stride(geometry.strides)
        .set_dilation(geometry.dilations)
        .set_compute_data_type(toFrontendDataType(convolution.compute_dtype))
        .set_convolution_mode(fe::ConvolutionMode_t::CROSS_CORRELATION);
    attributes.set_pre_padding(geometry.pre_padding);
    attributes.set_post_padding(geometry.post_padding);
    const std::shared_ptr<fe::graph::Tensor_attributes> sums = graph->conv_fprop(x, w, attributes);

    std::vector<uint64_t> channels(geometry.y.size(), 1);  // a packed channels-last tensor of one position
    channels.back() = geometry.y.back();
    std::vector<std::shared_ptr<fe::graph::Tensor_attributes>> inputs, steps;
    for (size_t i = 0; i < epilogue.inputs.size(); ++i) {
        const CudnnEpilogue::Input& input = epilogue.inputs[i];
        inputs.push_back(createFrontendConvolutionTensor(graph, "fused_in" + std::to_string(i), CUDNN_FUSED_INPUT_UID + static_cast<int64_t>(i), input.by_channel ? channels : geometry.y, input.dtype));
    }
    const auto valueOf = [&](const Value& value) {
        switch (value.kind) {
            case Value::Kind::Sums: return sums;
            case Value::Kind::Input: return inputs.at(value.index);
            case Value::Kind::Step: return steps.at(value.index);
            case Value::Kind::Constant: break;
        }
        return graph->tensor(fe::graph::Tensor_attributes(value.constant));
    };
    for (size_t s = 0; s < epilogue.steps.size(); ++s) {
        const CudnnEpilogue::Step& step = epilogue.steps[s];
        fe::graph::Pointwise_attributes pointwise;
        pointwise.set_name("thor_fused_step" + std::to_string(s)).set_mode(toFrontendMode(step.op)).set_compute_data_type(fe::DataType_t::FLOAT);
        if (step.most.has_value()) pointwise.set_relu_upper_clip(*step.most);
        if (step.slope != 0.0F) pointwise.set_relu_lower_clip_slope(step.slope);
        steps.push_back(step.b.has_value() ? graph->pointwise(valueOf(step.a), valueOf(*step.b), pointwise) : graph->pointwise(valueOf(step.a), pointwise));
    }
    for (size_t o = 0; o < epilogue.outputs.size(); ++o) {
        std::shared_ptr<fe::graph::Tensor_attributes> value = valueOf(epilogue.outputs[o].value);
        setFrontendConvolutionOutputTensor(value, "fused_out" + std::to_string(o), CUDNN_FUSED_OUTPUT_UID + static_cast<int64_t>(o), geometry.y, epilogue.outputs[o].dtype);
    }
    return graph;
}

using NamedTensorsOf = std::unordered_map<std::string, Tensor>;

// The tensors of the graph on those of these names.
std::unordered_map<int64_t, void*> fusedConvolutionPack(const ConvolutionWithKernels& of, const CudnnEpilogue& epilogue, const NamedTensorsOf& tensors) {
    std::unordered_map<int64_t, void*> pack = {{CUDNN_FRONTEND_CONV_X_UID, cudnnPackPointer(tensors.at(of.x))}, {CUDNN_FRONTEND_CONV_W_UID, cudnnPackPointer(tensors.at(of.w))}};
    for (size_t i = 0; i < epilogue.inputs.size(); ++i) pack.emplace(CUDNN_FUSED_INPUT_UID + static_cast<int64_t>(i), cudnnPackPointer(tensors.at(epilogue.inputs[i].tensor)));
    for (size_t o = 0; o < epilogue.outputs.size(); ++o) pack.emplace(CUDNN_FUSED_OUTPUT_UID + static_cast<int64_t>(o), cudnnPackPointer(tensors.at(epilogue.outputs[o].tensor)));
    return pack;
}

std::vector<float> valuesOnHost(const Tensor& tensor, Stream& stream) {
    const std::vector<uint64_t> elements = {tensor.getTotalNumElements()};
    Tensor values = tensor;
    if (tensor.getDataType() != DataType::FP32) {
        values = Tensor(tensor.getPlacement(), TensorDescriptor(DataType::FP32, elements));
        values.copyFromAsync(tensor, stream);
    }
    std::vector<float> host(elements.front());
    CUDA_CHECK(cudaMemcpyAsync(host.data(), values.getMemPtr<void>(), host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.getStream()));
    stream.synchronize();
    return host;
}

// Whether each value is that of the convolution and the kernels run apart, up to rounding. The operands are +-1/16
// (fillConvolutionKernelValidationTensor), so the sums are some tenths, and a term too few or a wrong one shows as sixteenths.
void compareWithKernels(const std::vector<float>& actual, const std::vector<float>& expected, float rounding, ConvolutionKernelValidationResult& result) {
    float largest = 0.0F;
    for (const float value : expected)
        if (std::isfinite(value)) largest = std::max(largest, std::fabs(value));
    const float tolerance = rounding * largest;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float difference = std::fabs(actual[i] - expected[i]);
        if (actual[i] == expected[i] || (std::isnan(actual[i]) && std::isnan(expected[i]))) continue;
        if (difference <= tolerance) {
            result.max_abs_error = std::max(result.max_abs_error, difference);
            continue;
        }
        if (result.bad_elements++ == 0) {
            result.first_bad_index = i;
            result.first_bad_actual = actual[i];
            result.first_bad_expected = expected[i];
            result.first_bad_tolerance = tolerance;
        }
        result.max_abs_error = std::max(result.max_abs_error, std::isnan(difference) ? std::numeric_limits<float>::infinity() : difference);
    }
    result.checked_elements += expected.size();
}

// made: the epilogue's kernels, storing its outputs.
FrontendConvolutionValidator fusedConvolutionValidator(const ConvolutionWithKernels& of, const CudnnEpilogue& epilogue, const StitchedKernels& made, Stream stream) {
    struct Reference {
        NamedTensorsOf tensors;
        std::map<std::string, uint64_t> seeds;                        // of the inputs
        std::map<std::string, std::vector<float>> expected;           // of the outputs
    };
    auto reference = std::make_shared<Reference>();
    const TensorPlacement placement(TensorPlacement::MemDevices::GPU, stream.getGpuNum());
    const auto likeNetworks = [&](const std::string& name) -> Tensor& {
        const auto found = reference->tensors.find(name);
        return found != reference->tensors.end() ? found->second : reference->tensors.emplace(name, Tensor(placement, of.tensors.at(name).getDescriptor())).first->second;
    };
    const auto addInput = [&](const std::string& name) {
        if (reference->seeds.emplace(name, reference->seeds.size() + 1).second) (void)likeNetworks(name);
    };
    addInput(of.x);
    addInput(of.w);
    (void)likeNetworks(of.sums);
    for (const auto& [name, need] : made.tensors()) {
        if (need.written || name == of.sums) {
            (void)likeNetworks(name);
        } else {
            addInput(name);
        }
    }
    for (const auto& [name, seed] : reference->seeds) fillConvolutionKernelValidationTensor(reference->tensors.at(name), seed, stream);
    of.convolution->launchOn(reference->tensors.at(of.x), reference->tensors.at(of.w), reference->tensors.at(of.sums))(stream);
    made.run(reference->tensors, stream);
    bool all_fp32 = of.convolution->compiled().output_dtype == DataType::FP32;
    for (const CudnnEpilogue::Input& input : epilogue.inputs) all_fp32 = all_fp32 && input.dtype == DataType::FP32;
    for (const CudnnEpilogue::Output& output : epilogue.outputs) {
        all_fp32 = all_fp32 && output.dtype == DataType::FP32;
        reference->expected.emplace(output.tensor, valuesOnHost(reference->tensors.at(output.tensor), stream));
    }
    // Sixteen bits round to 2^-9 of a value, twice on the way of the kernels and once on the graph's.
    const float rounding = all_fp32 ? 0x1p-10F : 0x1p-6F;
    return [&of, &epilogue, reference, rounding, stream](const CudnnFrontendExecutablePlan& candidate, uint64_t workspace_bytes) mutable {
        for (const auto& [name, seed] : reference->seeds) fillConvolutionKernelValidationTensor(reference->tensors.at(name), seed, stream);
        for (const CudnnEpilogue::Output& output : epilogue.outputs) reference->tensors.at(output.tensor).fill(kConvolutionValidationOutputSentinel, stream);
        std::optional<Tensor> workspace;
        if (workspace_bytes > 0) workspace.emplace(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()), TensorDescriptor(DataType::UINT8, {workspace_bytes}), 256);
        std::unordered_map<int64_t, void*> pack = fusedConvolutionPack(of, epilogue, reference->tensors);
        candidate.execute(stream.getCudnnHandle(), pack, workspace.has_value() ? cudnnPackPointer(*workspace) : nullptr);
        for (const auto& [name, seed] : reference->seeds)
            if (const ConvolutionKernelValidationResult unchanged = validateConvolutionKernelValidationInputUnchanged(reference->tensors.at(name), seed, stream); !unchanged.passed)
                throw std::runtime_error("it writes over an input: " + describeConvolutionKernelValidationFailure(unchanged));
        ConvolutionKernelValidationResult result;
        for (const CudnnEpilogue::Output& output : epilogue.outputs) compareWithKernels(valuesOnHost(reference->tensors.at(output.tensor), stream), reference->expected.at(output.tensor), rounding, result);
        result.passed = result.bad_elements == 0;
        return result;
    };
}

// The graph and the kernels after it, on their tensors.
class FusedConvolutionLaunch final : public FusedLaunch {
   public:
    FusedConvolutionLaunch(std::shared_ptr<const BuiltConvolution> built, StageScratch workspace, std::unordered_map<int64_t, void*> pack, std::optional<StitchedKernels::Bound> rest, NamedTensorsOf tensors)
        : built_(std::move(built)), workspace_(std::move(workspace)), launch_(makeConvolutionLaunch(std::move(pack))), rest_(std::move(rest)), tensors_(std::move(tensors)) {}

    void run(Stream& stream) const override {
        executeFrontendConvolutionGraph(*built_, stream, *launch_, workspace_, kFusedConvolution);
        if (rest_.has_value()) rest_->run(stream);
    }

   private:
    std::shared_ptr<const BuiltConvolution> built_;
    StageScratch workspace_;
    std::shared_ptr<CudnnConvolutionLaunch> launch_;
    std::optional<StitchedKernels::Bound> rest_;
    NamedTensorsOf tensors_;  // kept
};

// What a contest times is a plan past its first runs, which set it up and may capture it (CudnnConvolutionLaunch).
std::function<void(Stream&)> pastItsFirstRuns(std::function<void(Stream&)> run, Stream stream) {
    for (int first = 0; first < 3; ++first) run(stream);
    return run;
}

struct GraphOfKernels {
    FusedKernels kernels = FusedKernels::Precompiled;
    std::shared_ptr<const BuiltConvolution> built;
    std::string name;     // for the contest's key
    bool shared = false;  // by all graphs of the size, whatever stream launches them
};

// cuDNN's kernels for exactly this size, by the engine it has for that alone: 3 to 7 % faster than those for any size where its
// engine 7 is the fastest of these, and 175 ms to compile, for no cache of cuDNN's keeps them. So only the two of its kernels are
// compiled that won (KERNEL_CFG 9 for 3x3 filters and 64 channels, 10 for 3x3 and 128 and for 1x1; ConvNeXt's and residual blocks,
// RTX 5090 and cuDNN 9.29, 27 Dec 2026), side by side, and every layer of the size runs the one plan of each. Kept for the life of the
// process. Called under NoFusedGraphs' mutex.
constexpr int64_t kOneSizeEngine = 1, kAnySizeEngineBesideIt = 7;
constexpr std::array<int64_t, 2> kOneSizeKernels = {9, 10};

std::vector<GraphOfKernels> oneSizeGraphs(const std::string& key,
                                          const CudnnFrontendGraphFactory& graph_factory,
                                          const std::function<void(fe::graph::Graph&)>& bar_plans,
                                          const FrontendConvolutionValidatorFactory& make_validator,
                                          int device_num) {
    // Neither is ever freed: cuDNN may be unloaded before a static of this file. The handles the plans were built with stay too.
    static auto& kept = *new std::map<std::string, std::shared_ptr<const BuiltConvolution>>();  // null: cuDNN has none, or a wrong one
    static auto& streams = *new std::map<std::pair<int, size_t>, Stream>();
    const auto keyOf = [&](size_t kernel) { return key + "one_size=" + std::to_string(kOneSizeKernels[kernel]); };

    std::array<std::optional<CudnnFrontendExecutablePlan>, kOneSizeKernels.size()> plans;
    std::array<std::string, kOneSizeKernels.size()> why;
    {
        std::vector<std::jthread> threads;
        for (size_t kernel = 0; kernel < kOneSizeKernels.size(); ++kernel) {
            if (kept.contains(keyOf(kernel))) continue;
            const cudnnHandle_t handle = streams.try_emplace({device_num, kernel}, device_num).first->second.getCudnnHandle();  // this thread's alone meanwhile
            threads.emplace_back([&, kernel, handle]() {
                try {
                    ScopedGpu gpu(device_num);
                    const CudnnFrontendPlanConfigIdentity config{kOneSizeEngine, {{static_cast<int64_t>(fe::KnobType_t::KERNEL_CFG), kOneSizeKernels[kernel]}}};
                    plans[kernel].emplace(buildCudnnFrontendExecutablePlan(graph_factory, config, bar_plans, handle, kFusedConvolution));
                } catch (const std::exception& error) {
                    why[kernel] = error.what();
                }
            });
        }
    }
    std::vector<GraphOfKernels> graphs;
    for (size_t kernel = 0; kernel < kOneSizeKernels.size(); ++kernel) {
        auto found = kept.find(keyOf(kernel));
        if (found == kept.end()) {
            std::shared_ptr<BuiltConvolution> built;
            if (plans[kernel].has_value()) {
                try {
                    const ConvolutionKernelValidationResult result = make_validator()(*plans[kernel], plans[kernel]->workspaceBytes());
                    if (!result.passed) throw std::runtime_error(describeConvolutionKernelValidationFailure(result));
                    built = std::make_shared<BuiltConvolution>();
                    built->workspace_bytes = static_cast<size_t>(plans[kernel]->workspaceBytes());
                    built->frontend_plan = std::move(plans[kernel]);
                    built->correctness_validated = true;
                } catch (const std::exception& error) {
                    built.reset();
                    why[kernel] = error.what();
                }
            }
            if (built == nullptr && thorConvolutionDiagnosticsEnabled())
                std::fprintf(stderr, "[thor convolution] %s has no kernel %lld for one size: %s\n", kFusedConvolution, static_cast<long long>(kOneSizeKernels[kernel]), why[kernel].c_str());
            found = kept.emplace(keyOf(kernel), std::move(built)).first;
        }
        if (found->second != nullptr) graphs.push_back({FusedKernels::OneSize, found->second, std::to_string(kOneSizeKernels[kernel]), true});
    }
    return graphs;
}

// Why cuDNN has no graph of a kind, so that it is asked once. By frontendConvolutionSelectionCacheKey.
struct NoFusedGraphs {
    std::mutex mutex;
    std::map<std::string, std::string> why;
};
NoFusedGraphs& noFusedGraphs() {
    static NoFusedGraphs none;
    return none;
}

}  // namespace

CudnnFusedGraph cudnnFusedGraphSetting() {
    if (scoped_fused_graph.has_value()) return *scoped_fused_graph;
    const char* const setting = std::getenv("THOR_CUDNN_FUSED_GRAPH");
    if (setting == nullptr) return CudnnFusedGraph::WhereFaster;
    return std::string(setting) == "0" ? CudnnFusedGraph::Never : std::string(setting) == "always" ? CudnnFusedGraph::Always : CudnnFusedGraph::WhereFaster;
}

ScopedCudnnFusedGraph::ScopedCudnnFusedGraph(CudnnFusedGraph setting) : previous_(scoped_fused_graph) { scoped_fused_graph = setting; }
ScopedCudnnFusedGraph::~ScopedCudnnFusedGraph() { scoped_fused_graph = previous_; }

FusedConvolution fuseWithConvolution(const ConvolutionWithKernels& of, const Stream& stream) {
    FusedConvolution fused;
    const CompiledConvolution& convolution = of.convolution->compiled();
    const auto isTaken = [](DataType dtype) { return dtype == DataType::FP32 || dtype == DataType::BF16 || dtype == DataType::FP16; };
    if (convolution.fp8 || !isTaken(convolution.input_dtype) || !isTaken(convolution.filter_dtype) || !isTaken(convolution.output_dtype)) {
        fused.why_not = "the convolution is not of FP32, BF16 or FP16 tensors";
        return fused;
    }
    // In the form that is the fastest without them.
    const ConvolutionForm& geometry = of.convolution->form();
    const Tensor sums = of.convolution->getOutputTensor();

    // As many of the kernels as cuDNN takes; the others run after the graph and read what it writes.
    std::optional<CudnnEpilogue> epilogue;
    std::set<std::string> stored_by_graph;
    std::vector<FusableKernel> taken, rest;
    for (size_t count = of.kernels.size(); count > 0 && !epilogue.has_value(); --count) {
        const auto after = of.kernels.begin() + static_cast<std::ptrdiff_t>(count);
        taken.assign(of.kernels.begin(), after);
        rest.assign(after, of.kernels.end());
        stored_by_graph = of.stored;
        for (const FusableKernel& kernel : rest)
            for (const KernelStitcher::KernelPort& port : kernel.source.inputs) stored_by_graph.insert(port.tensor);
        CudnnEpilogueFound found = cudnnEpilogueOf(taken, of.sums, sums.getTotalNumElements(), geometry.y.back(), stored_by_graph);
        epilogue = std::move(found.epilogue);
        fused.why_not = std::move(found.why_not);
        fused.kernels = count;
    }
    if (!epilogue.has_value()) {
        fused.kernels = 0;
        return fused;
    }
    if (stored_by_graph.contains(of.sums)) epilogue->outputs.push_back({of.sums, convolution.output_dtype, {CudnnEpilogue::Value::Kind::Sums, 0, 0.0F}});
    const auto storedOf = [&](const std::vector<FusableKernel>& kernels) {
        std::set<std::string> stored;
        for (const FusableKernel& kernel : kernels)
            for (const KernelStitcher::KernelPort& port : kernel.source.outputs)
                if (stored_by_graph.contains(port.tensor)) stored.insert(port.tensor);
        return stored;
    };

    // The convolution's own plan runs on the stream it was stamped on, and so do the contests.
    Stream stamping = of.convolution->stampingStream();
    std::vector<FrontendConvolutionAutotuneBinding> bindings = {{CUDNN_FRONTEND_CONV_X_UID, of.tensors.at(of.x)}, {CUDNN_FRONTEND_CONV_W_UID, of.tensors.at(of.w)}};
    for (size_t i = 0; i < epilogue->inputs.size(); ++i) bindings.push_back({CUDNN_FUSED_INPUT_UID + static_cast<int64_t>(i), of.tensors.at(epilogue->inputs[i].tensor)});
    for (size_t o = 0; o < epilogue->outputs.size(); ++o) bindings.push_back({CUDNN_FUSED_OUTPUT_UID + static_cast<int64_t>(o), of.tensors.at(epilogue->outputs[o].tensor)});
    const std::string key = frontendConvolutionSelectionCacheKey(stamping, ConvolutionKernelValidationKind::Forward, geometry.strides.size() == 3, convolution.groups, convolution.compute_dtype, geometry.strides,
                                                                 geometry.dilations, geometry.pre_padding, geometry.post_padding, bindings) +
                            "epilogue=" + epilogue->key() + ';';
    NoFusedGraphs& none = noFusedGraphs();
    const std::lock_guard<std::mutex> lock(none.mutex);
    std::optional<FrontendConvolutionValidator> validator;  // one for all of the contests
    const auto make_validator = [&]() {
        if (!validator.has_value()) validator = fusedConvolutionValidator(of, *epilogue, StitchedKernels(taken, storedOf(taken), {}, stamping), stamping);
        return *validator;
    };
    // What is FP32 among the operands is not to be rounded to 16 bits (buildFrontendConvolutionCandidatePlans).
    const bool reads_fp32 = std::any_of(epilogue->inputs.begin(), epilogue->inputs.end(), [](const CudnnEpilogue::Input& input) { return input.dtype == DataType::FP32; });
    const DataType lhs_dtype = reads_fp32 ? DataType::FP32 : convolution.input_dtype;
    const auto build = [&](FusedKernels kernels, const Stream& on) {
        const ConvolutionPassTypes types{convolution.input_dtype, convolution.filter_dtype, convolution.output_dtype, convolution.compute_dtype};
        const std::shared_ptr<fe::KernelCache> kernel_cache = kernels == FusedKernels::AnySize ? kernelCacheOf(geometry, types, epilogue->key(), on.getGpuNum()) : nullptr;
        const auto graph_factory = [&]() { return fusedConvolutionGraph(convolution, geometry, *epilogue, kernel_cache); };
        auto built = std::make_shared<BuiltConvolution>();
        prepareFrontendConvolutionExecutable(*built, on, key + "kernels=" + nameOf(kernels) + ';', bindings, sums.getPlacement(), kFusedConvolution,
                                             {{.make = graph_factory, .kernels = {.from_cache = kernel_cache != nullptr, .precompiled_only = kernels == FusedKernels::Precompiled}}},
                                             convolution.compute_dtype, lhs_dtype, convolution.filter_dtype, make_validator);
        return built;
    };
    const auto workspaceOn = [&](const Stream& on, const BuiltConvolution& built) { return StageScratch::leased(on, built.workspace_bytes, "convolution_forward", kFusedConvolution); };
    // The fastest plan of each kind.
    std::vector<GraphOfKernels> graphs;
    for (const FusedKernels kernels : fusedKernelsTried()) {
        const std::string of_kind = key + nameOf(kernels);
        if (const auto found = none.why.find(of_kind); found != none.why.end()) {
            fused.why_not = found->second;
            continue;
        }
        try {
            graphs.push_back({kernels, build(kernels, stamping), nameOf(kernels)});
        } catch (const std::exception& error) {
            fused.why_not = error.what();
            none.why.emplace(of_kind, fused.why_not);
        }
    }
    if (!graphs.empty() && graphs.back().kernels == FusedKernels::AnySize && graphs.back().built->frontend_plan->selection().engine_id == kAnySizeEngineBesideIt) {
        const std::vector<GraphOfKernels> one_size = oneSizeGraphs(
            key, [&]() { return fusedConvolutionGraph(convolution, geometry, *epilogue, nullptr); },
            [&](fe::graph::Graph& graph) { barFrontendConvolutionPlans(graph, convolution.compute_dtype, lhs_dtype, convolution.filter_dtype, {}); }, make_validator, stamping.getGpuNum());
        graphs.insert(graphs.end(), one_size.begin(), one_size.end());
    }
    validator.reset();  // and with it its tensors
    if (graphs.empty()) return fused;
    fused.why_not.clear();

    std::optional<StitchedKernels> after;
    if (!rest.empty()) {
        StitchedKernels::LastUses last_uses = of.last_uses_of_kernels;
        for (const CudnnEpilogue::Output& output : epilogue->outputs) last_uses[output.tensor] = 0;  // just written
        after.emplace(rest, storedOf(rest), last_uses, stamping);
    }
    std::string ways_key = key;
    for (const GraphOfKernels& graph : graphs) ways_key += graph.name + ';';
    std::unordered_map<std::string, StitchedKernels::TensorNeed> needs;
    const auto need = [&](const std::string& name, const Tensor& tensor, bool written) {
        StitchedKernels::TensorNeed& of_name = needs[name];
        of_name.dtype = tensor.getDataType();
        of_name.elements = std::max(of_name.elements, tensor.getTotalNumElements());
        of_name.written = of_name.written || written;
    };
    need(of.x, of.tensors.at(of.x), false);
    need(of.w, of.tensors.at(of.w), false);
    need(of.sums, sums, true);
    for (const CudnnEpilogue::Input& input : epilogue->inputs) need(input.tensor, of.tensors.at(input.tensor), false);
    for (const CudnnEpilogue::Output& output : epilogue->outputs) need(output.tensor, of.tensors.at(output.tensor), true);
    for (const StitchedKernels* const kernels : std::initializer_list<const StitchedKernels*>{&of.stitched, after.has_value() ? &*after : nullptr}) {
        if (kernels == nullptr) continue;
        for (const auto& [name, tensor] : kernels->tensors()) need(name, of.tensors.at(name), tensor.written);
        for (const StitchedKernels::Kernel& kernel : kernels->kernels()) ways_key += "\n|kernel=" + std::to_string(kernel.register_limit) + kernel.text.source;
        ways_key += "\n|";
    }
    std::vector<WayToRun> ways = {{[&](const NamedTensorsOf& tensors) -> std::function<void(Stream&)> {
        return pastItsFirstRuns([convolution = of.convolution->launchOn(tensors.at(of.x), tensors.at(of.w), tensors.at(of.sums)),
                                 kernels = std::make_shared<const StitchedKernels::Bound>(of.stitched.bind(tensors, stamping.getGpuNum()))](Stream& on) {
                                    convolution(on);
                                    kernels->run(on);
                                },
                                stamping);
    }}};
    for (const GraphOfKernels& graph : graphs) {
        ways.push_back({[&, built = graph.built](const NamedTensorsOf& tensors) -> std::function<void(Stream&)> {
            auto launch = std::make_shared<const FusedConvolutionLaunch>(built, workspaceOn(stamping, *built), fusedConvolutionPack(of, *epilogue, tensors),
                                                                         after.has_value() ? std::optional<StitchedKernels::Bound>(after->bind(tensors, stamping.getGpuNum())) : std::nullopt, tensors);
            return pastItsFirstRuns([launch](Stream& on) { launch->run(on); }, stamping);
        }});
    }
    const std::vector<WayTimed> timed = timeWaysToRun(ways_key, ways, needs, of.last_uses, stamping);
    fused.apart_microseconds = timed.front().microseconds;
    size_t fastest = 1;
    for (size_t way = 2; way < timed.size(); ++way)
        if (timed[way].microseconds < timed[fastest].microseconds) fastest = way;
    fused.graph_microseconds = timed[fastest].microseconds;
    if (!std::isfinite(fused.graph_microseconds)) {
        fused.why_not = "the graph does not run: " + timed[fastest].failure;
        return fused;
    }
    const GraphOfKernels& graph = graphs[fastest - 1];
    fused.engine = "engine " + std::to_string(graph.built->frontend_plan->selection().engine_id) + ", " + nameOf(graph.kernels) + (graph.shared ? ", its kernel " + graph.name : "");
    // Not in a tie, as the stitcher's contests have it: there is no text of Thor's that the graph saves.
    if (cudnnFusedGraphSetting() != CudnnFusedGraph::Always && fused.graph_microseconds >= fused.apart_microseconds) return fused;

    std::shared_ptr<const BuiltConvolution> launched = graph.shared || stream == stamping ? graph.built : build(graph.kernels, stream);
    StageScratch workspace = workspaceOn(stream, *launched);
    fused.launch = std::make_shared<const FusedConvolutionLaunch>(std::move(launched), std::move(workspace), fusedConvolutionPack(of, *epilogue, of.tensors),
                                                                  after.has_value() ? std::optional<StitchedKernels::Bound>(after->bind(of.tensors, stream.getGpuNum())) : std::nullopt, of.tensors);
    return fused;
}

}  // namespace ThorImplementation
