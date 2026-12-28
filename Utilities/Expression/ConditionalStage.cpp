#include "Utilities/Expression/ConditionalStage.h"

#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Utilities/CudaDriver/CudaGraphConditional.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/MatmulScalarKernel.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedEquationInternal.h"

namespace ThorImplementation {

static uint64_t conditionalPredicateNumel(const Tensor& predicate) {
    uint64_t numel = 1;
    for (uint64_t d : predicate.getDimensions()) {
        numel *= d;
    }
    return numel;
}

static void validateConditionalPredicateTensor(const Tensor& predicate) {
    if (!predicate.isInitialized()) {
        throw std::runtime_error("Graph-level conditional predicate output tensor is not initialized.");
    }
    if (predicate.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        throw std::runtime_error("Graph-level conditional predicate output must live on GPU.");
    }
    if (predicate.getDataType() != DataType::BOOLEAN) {
        throw std::runtime_error("Graph-level conditional predicate output must have BOOLEAN dtype.");
    }
    if (conditionalPredicateNumel(predicate) != 1) {
        throw std::runtime_error("Graph-level conditional predicate output must contain exactly one element.");
    }
}

static std::vector<cudaGraphNode_t> graphNodes(cudaGraph_t graph) {
    size_t node_count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));

    std::vector<cudaGraphNode_t> nodes(node_count);
    if (node_count != 0) {
        CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));
        nodes.resize(node_count);
    }
    return nodes;
}

static std::vector<cudaGraphNode_t> graphLeafNodes(cudaGraph_t graph) {
    std::vector<cudaGraphNode_t> nodes = graphNodes(graph);
    std::vector<cudaGraphNode_t> leaves;
    leaves.reserve(nodes.size());
    for (cudaGraphNode_t node : nodes) {
        size_t dependent_count = 0;
        CUDA_CHECK(cudaGraphNodeGetDependentNodes(node, nullptr, nullptr, &dependent_count));
        if (dependent_count == 0) {
            leaves.push_back(node);
        }
    }
    return leaves;
}

namespace detail {
struct ConditionalGraphCaptureAccess {
    static const std::vector<StampedExecutionStage>& steps(const StampedExecutionPlan& plan) { return plan.steps; }

    static Stream stampedStream(const StampedExecutionPlan& plan) { return plan.stream; }

    static bool hasOutputMaterializations(const StampedExecutionPlan& plan) { return !plan.output_materializations.empty(); }

    static void materializeOutputs(const StampedExecutionPlan& plan, Stream& capture_stream) {
        plan.materializeOutputsOn(capture_stream);
    }

    static const StampedExecutionPlan& predicatePlan(const StampedConditional& conditional) {
        return *conditional.predicate_plan;
    }

    static const StampedExecutionPlan& thenPlan(const StampedConditional& conditional) { return *conditional.then_plan; }

    static const StampedExecutionPlan& elsePlan(const StampedConditional& conditional) { return *conditional.else_plan; }

    static std::vector<ConditionalRuntimeScalarKernelArgument> fusedRuntimeScalarArguments(const StampedEquation& equation) {
        std::vector<ConditionalRuntimeScalarKernelArgument> arguments;
        THOR_THROW_IF_FALSE(equation.compiledEquation != nullptr);
        for (uint32_t i = 0; i < equation.compiledEquation->input_kinds.size(); ++i) {
            if (equation.compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
                arguments.push_back(ConditionalRuntimeScalarKernelArgument{
                    .kernel_argument_index = i,
                    .name = equation.inputNames.at(i),
                    .multiplier = 1.0f,
                });
            }
        }
        return arguments;
    }

    static uint32_t fusedKernelArgumentCount(const StampedEquation& equation) {
        THOR_THROW_IF_FALSE(equation.compiledEquation != nullptr);
        uint32_t count = static_cast<uint32_t>(equation.compiledEquation->numInputs() + equation.outputs.size());
        count += equation.compiledEquation->launch_kind == CompiledEquation::LaunchKind::FusedTiledTranspose ? 3U : 1U;
        return count;
    }

    static std::vector<ConditionalRuntimeScalarKernelArgument> cudaRuntimeScalarArguments(const StampedCudaKernel& kernel) {
        std::vector<ConditionalRuntimeScalarKernelArgument> arguments;
        for (uint32_t i = 0; i < kernel.params.size(); ++i) {
            if (kernel.params[i].kind == StampedCudaKernelParam::Kind::HostRuntimeScalar) {
                arguments.push_back(ConditionalRuntimeScalarKernelArgument{
                    .kernel_argument_index = i,
                    .name = kernel.params[i].name,
                    .multiplier = 1.0f,
                });
            }
        }
        return arguments;
    }

    static uint32_t cudaKernelArgumentCount(const StampedCudaKernel& kernel) {
        return static_cast<uint32_t>(kernel.params.size());
    }

    static std::optional<std::tuple<std::string, float, float*>> matmulAlphaHostRuntimeScalar(StampedMatmul& matmul) {
        if (!matmul.alpha_runtime_name.has_value()) {
            return std::nullopt;
        }
        if (!matmul.alpha_device_scratch.has_value()) {
            throw std::runtime_error("Conditional graph dynamic GEMM alpha is missing device scalar scratch.");
        }
        return std::make_tuple(*matmul.alpha_runtime_name,
                               static_cast<float>(matmul.compiled_matmul->alpha),
                               const_cast<float*>(matmul.alpha_device_scratch->getMemPtr<float>()));
    }

    static std::optional<std::tuple<std::string, float, float*>> matmulBetaHostRuntimeScalar(StampedMatmul& matmul) {
        if (!matmul.beta_runtime_name.has_value()) {
            return std::nullopt;
        }
        if (!matmul.beta_device_scratch.has_value()) {
            throw std::runtime_error("Conditional graph dynamic GEMM beta is missing device scalar scratch.");
        }
        return std::make_tuple(*matmul.beta_runtime_name,
                               static_cast<float>(matmul.compiled_matmul->beta),
                               const_cast<float*>(matmul.beta_device_scratch->getMemPtr<float>()));
    }

    static void runMatmulForConditionalGraphCapture(const StampedMatmul& matmul, Stream& stream) {
        matmul.runOnConditionalGraphCapture(stream);
    }
};
}  // namespace detail

template <typename CaptureFn>
static void captureIntoExistingGraph(cudaGraph_t graph,
                                     Stream& capture_stream,
                                     const std::vector<cudaGraphNode_t>& dependencies,
                                     CaptureFn&& capture_fn) {
    cudaGraph_t captured_graph = nullptr;
    const cudaGraphNode_t* deps = dependencies.empty() ? nullptr : dependencies.data();
    CUDA_CHECK(
        cudaStreamBeginCaptureToGraph(capture_stream.getStream(), graph, deps, nullptr, dependencies.size(), cudaStreamCaptureModeGlobal));

    try {
        capture_fn();
        CUDA_CHECK(cudaStreamEndCapture(capture_stream.getStream(), &captured_graph));
    } catch (...) {
        cudaGraph_t aborted_graph = nullptr;
        cudaError_t end_status = cudaStreamEndCapture(capture_stream.getStream(), &aborted_graph);
        if (end_status == cudaSuccess && aborted_graph != nullptr && aborted_graph != graph) {
            (void)cudaGraphDestroy(aborted_graph);
        } else if (end_status != cudaSuccess) {
            (void)cudaGetLastError();
        }
        throw;
    }

    if (captured_graph != graph) {
        throw std::runtime_error("CUDA graph capture did not return the requested target graph.");
    }
}

static cudaGraphNode_t uniqueNewKernelNode(cudaGraph_t graph, const std::vector<cudaGraphNode_t>& before_nodes) {
    std::unordered_set<cudaGraphNode_t> before(before_nodes.begin(), before_nodes.end());
    cudaGraphNode_t kernel_node = nullptr;
    for (cudaGraphNode_t node : graphNodes(graph)) {
        if (before.contains(node)) {
            continue;
        }
        cudaGraphNodeType type{};
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        if (kernel_node != nullptr) {
            throw std::runtime_error("Conditional runtime scalar capture produced multiple kernel nodes for one scalar-bound stage.");
        }
        kernel_node = node;
    }
    if (kernel_node == nullptr) {
        throw std::runtime_error("Conditional runtime scalar capture did not produce a CUDA kernel node.");
    }
    return kernel_node;
}

static void registerConditionalRuntimeScalarKernelBinding(
    cudaGraphNode_t kernel_node,
    uint32_t kernel_argument_count,
    std::vector<detail::ConditionalRuntimeScalarKernelArgument> runtime_arguments,
    bool use_driver_api,
    std::vector<detail::ConditionalRuntimeScalarKernelBinding>& bindings) {
    if (runtime_arguments.empty()) {
        return;
    }

    detail::ConditionalRuntimeScalarKernelBinding binding;
    binding.source_node = kernel_node;
    binding.use_driver_api = use_driver_api;
    if (use_driver_api) {
        CUDA_KERNEL_NODE_PARAMS params{};
        CU_CHECK(graphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(kernel_node), &params));
        if (params.kernelParams == nullptr || params.extra != nullptr) {
            throw std::runtime_error(
                "Conditional host runtime scalar updates require CUDA driver kernel nodes captured with kernelParams arguments.");
        }
        binding.driver_template_params = params;
        binding.template_kernel_params.assign(params.kernelParams, params.kernelParams + kernel_argument_count);
    } else {
        cudaKernelNodeParams params{};
        CUDA_CHECK(cudaGraphKernelNodeGetParams(kernel_node, &params));
        if (params.kernelParams == nullptr || params.extra != nullptr) {
            throw std::runtime_error(
                "Conditional host runtime scalar updates require CUDA runtime kernel nodes captured with kernelParams arguments.");
        }
        binding.runtime_template_params = params;
        binding.template_kernel_params.assign(params.kernelParams, params.kernelParams + kernel_argument_count);
    }
    binding.launch_kernel_params = binding.template_kernel_params;
    binding.runtime_arguments = std::move(runtime_arguments);
    binding.runtime_values.resize(binding.runtime_arguments.size());
    for (const auto& argument : binding.runtime_arguments) {
        if (argument.kernel_argument_index >= binding.template_kernel_params.size()) {
            throw std::runtime_error("Conditional runtime scalar kernel argument index is out of range.");
        }
    }
    bindings.push_back(std::move(binding));
}

static std::unordered_map<std::string, float> placeholderRuntimeScalarsForStage(const StampedExecutionStage& stage) {
    std::unordered_map<std::string, float> placeholders;
    std::unordered_set<std::string> names = stage.runtimeScalarNames();
    placeholders.reserve(names.size());
    for (const std::string& name : names) {
        placeholders.emplace(name, 1.0f);
    }
    return placeholders;
}

static cudaGraphNode_t appendConditionalPlansIntoGraph(
    const StampedExecutionPlan& predicate_plan,
    const StampedExecutionPlan& then_plan,
    const StampedExecutionPlan& else_plan,
    cudaGraph_t graph,
    Stream& capture_stream,
    const std::vector<cudaGraphNode_t>& dependencies,
    std::vector<detail::ConditionalRuntimeScalarKernelBinding>& runtime_scalar_bindings);

static std::vector<cudaGraphNode_t> appendPlanSequentiallyIntoGraph(
    const StampedExecutionPlan& plan,
    cudaGraph_t graph,
    Stream& capture_stream,
    std::vector<detail::ConditionalRuntimeScalarKernelBinding>& runtime_scalar_bindings,
    const std::vector<cudaGraphNode_t>& dependencies = {}) {
    std::vector<cudaGraphNode_t> current_dependencies = dependencies;
    for (const StampedExecutionStage& stage : detail::ConditionalGraphCaptureAccess::steps(plan)) {
        if (StampedConditional* const nested = stage.stageAs<StampedConditional>(); nested != nullptr) {
            const StampedConditional& conditional = *nested;
            cudaGraphNode_t conditional_node = appendConditionalPlansIntoGraph(
                detail::ConditionalGraphCaptureAccess::predicatePlan(conditional),
                detail::ConditionalGraphCaptureAccess::thenPlan(conditional),
                detail::ConditionalGraphCaptureAccess::elsePlan(conditional),
                graph,
                capture_stream,
                current_dependencies,
                runtime_scalar_bindings);
            current_dependencies = {conditional_node};
            continue;
        }

        // Allocates, so it must happen before capture begins.
        stage.privatizeScratchForGraphCapture();

        const std::unordered_set<std::string> stage_runtime_scalar_names = stage.runtimeScalarNames();
        if (stage_runtime_scalar_names.empty()) {
            if (stage.requiresStampedStream()) {
                // Thor gives convolution stages stamping-stream affinity so their
                // operation-local plan/workspace state remains in one execution domain,
                // even while capturing into a conditional CUDA graph. This is Thor's
                // ownership policy, not a cuDNN exact-handle-affinity requirement.
                Stream stamped_stream = detail::ConditionalGraphCaptureAccess::stampedStream(plan);
                captureIntoExistingGraph(graph, stamped_stream, current_dependencies, [&]() { stage.runOn(stamped_stream); });
            } else {
                captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() { stage.runOn(capture_stream); });
            }
            current_dependencies = graphLeafNodes(graph);
            continue;
        }

        if (StampedEquation* const kernel = stage.stageAs<StampedEquation>(); kernel != nullptr) {
            const std::unordered_map<std::string, float> placeholders = placeholderRuntimeScalarsForStage(stage);
            // A stage launched one broadcast group at a time is one kernel node per group.
            const std::vector<std::shared_ptr<StampedEquation>> group_launches = kernel->groupLaunches();
            std::vector<const StampedEquation*> launches;
            for (const std::shared_ptr<StampedEquation>& launch : group_launches) {
                launches.push_back(launch.get());
            }
            if (launches.empty()) {
                launches.push_back(kernel);
            }
            for (const StampedEquation* launch : launches) {
                const std::vector<cudaGraphNode_t> before_nodes = graphNodes(graph);
                captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
                    launch->runOnWithRuntimeScalars(capture_stream, placeholders);
                });
                cudaGraphNode_t kernel_node = uniqueNewKernelNode(graph, before_nodes);
                registerConditionalRuntimeScalarKernelBinding(
                    kernel_node,
                    detail::ConditionalGraphCaptureAccess::fusedKernelArgumentCount(*launch),
                    detail::ConditionalGraphCaptureAccess::fusedRuntimeScalarArguments(*launch),
                    /*use_driver_api=*/true,
                    runtime_scalar_bindings);
                current_dependencies = graphLeafNodes(graph);
            }
            continue;
        }

        if (StampedCudaKernel* const cuda_kernel = stage.stageAs<StampedCudaKernel>(); cuda_kernel != nullptr) {
            const std::vector<cudaGraphNode_t> before_nodes = graphNodes(graph);
            const std::unordered_map<std::string, float> placeholders = placeholderRuntimeScalarsForStage(stage);
            captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
                cuda_kernel->runOnWithRuntimeScalars(capture_stream, placeholders);
            });
            cudaGraphNode_t kernel_node = uniqueNewKernelNode(graph, before_nodes);
            registerConditionalRuntimeScalarKernelBinding(
                kernel_node,
                detail::ConditionalGraphCaptureAccess::cudaKernelArgumentCount(*cuda_kernel),
                detail::ConditionalGraphCaptureAccess::cudaRuntimeScalarArguments(*cuda_kernel),
                /*use_driver_api=*/true,
                runtime_scalar_bindings);
            current_dependencies = graphLeafNodes(graph);
            continue;
        }

        if (StampedMatmul* const stamped_matmul = stage.stageAs<StampedMatmul>(); stamped_matmul != nullptr) {
            StampedMatmul& matmul = *stamped_matmul;

            auto capture_runtime_scalar_write = [&](const std::optional<std::tuple<std::string, float, float*>>& spec) {
                if (!spec.has_value()) {
                    return;
                }
                const auto& [name, multiplier, destination] = spec.value();
                const std::vector<cudaGraphNode_t> before_nodes = graphNodes(graph);
                captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
                    launchWriteFp32DeviceScalar(destination, multiplier, capture_stream.getStream());
                });
                cudaGraphNode_t kernel_node = uniqueNewKernelNode(graph, before_nodes);
                registerConditionalRuntimeScalarKernelBinding(
                    kernel_node,
                    2,
                    {detail::ConditionalRuntimeScalarKernelArgument{
                        .kernel_argument_index = 1,
                        .name = name,
                        .multiplier = multiplier,
                    }},
                    /*use_driver_api=*/false,
                    runtime_scalar_bindings);
                current_dependencies = graphLeafNodes(graph);
            };

            capture_runtime_scalar_write(detail::ConditionalGraphCaptureAccess::matmulAlphaHostRuntimeScalar(matmul));
            capture_runtime_scalar_write(detail::ConditionalGraphCaptureAccess::matmulBetaHostRuntimeScalar(matmul));
            captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
                detail::ConditionalGraphCaptureAccess::runMatmulForConditionalGraphCapture(matmul, capture_stream);
            });
            current_dependencies = graphLeafNodes(graph);
            continue;
        }

        throw std::runtime_error(
            "Conditional CUDA graph capture encountered a host runtime scalar on an unsupported execution stage kind: " +
            stampedStageKindName(stage.kind));
    }

    if (detail::ConditionalGraphCaptureAccess::hasOutputMaterializations(plan)) {
        captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
            detail::ConditionalGraphCaptureAccess::materializeOutputs(plan, capture_stream);
        });
        current_dependencies = graphLeafNodes(graph);
    }

    return current_dependencies;
}

static std::vector<cudaGraphNode_t> captureConditionalSetterIntoGraph(cudaGraphConditionalHandle conditional_handle,
                                                                     const Tensor& predicate,
                                                                     cudaGraph_t graph,
                                                                     Stream& capture_stream,
                                                                     const std::vector<cudaGraphNode_t>& dependencies) {
    captureIntoExistingGraph(graph, capture_stream, dependencies, [&]() {
        launchSetCudaGraphConditionalFromBool(conditional_handle, predicate, capture_stream);
    });
    return graphLeafNodes(graph);
}

static cudaGraphNode_t appendConditionalPlansIntoGraph(
    const StampedExecutionPlan& predicate_plan,
    const StampedExecutionPlan& then_plan,
    const StampedExecutionPlan& else_plan,
    cudaGraph_t graph,
    Stream& capture_stream,
    const std::vector<cudaGraphNode_t>& dependencies,
    std::vector<detail::ConditionalRuntimeScalarKernelBinding>& runtime_scalar_bindings) {
    Tensor predicate = predicate_plan.output();
    validateConditionalPredicateTensor(predicate);

    // A conditional predicate plan may legitimately contain no executable stages.
    // This is the normal shape of a backward conditional whose predicate was
    // retained from the real forward execution: predicate_plan.output() is the
    // saved BOOLEAN tensor itself, so there is nothing to recompute before the
    // setter reads it.  In that case predicate_leaves is simply the incoming
    // dependency set (possibly empty for a top-level conditional), and the
    // setter kernel is allowed to become a root node of this CUDA graph.
    std::vector<cudaGraphNode_t> predicate_leaves =
        appendPlanSequentiallyIntoGraph(predicate_plan, graph, capture_stream, runtime_scalar_bindings, dependencies);

    cudaGraphConditionalHandle conditional_handle{};
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&conditional_handle, graph, 0, 0));

    std::vector<cudaGraphNode_t> setter_leaves =
        captureConditionalSetterIntoGraph(conditional_handle, predicate, graph, capture_stream, predicate_leaves);
    if (setter_leaves.empty()) {
        throw std::runtime_error("Graph-level conditional setter graph produced no CUDA graph leaf nodes.");
    }

    cudaGraphNodeParams conditional_params{};
    conditional_params.type = cudaGraphNodeTypeConditional;
    conditional_params.conditional.handle = conditional_handle;
    conditional_params.conditional.type = cudaGraphCondTypeIf;
    conditional_params.conditional.size = 2;

    cudaGraphNode_t conditional_node = nullptr;
    CUDA_CHECK(cudaGraphAddNode(
        &conditional_node, graph, setter_leaves.data(), nullptr, setter_leaves.size(), &conditional_params));

    if (conditional_params.conditional.phGraph_out == nullptr) {
        throw std::runtime_error("CUDA did not return body graphs for graph-level conditional node.");
    }

    (void)appendPlanSequentiallyIntoGraph(
        then_plan, conditional_params.conditional.phGraph_out[0], capture_stream, runtime_scalar_bindings);
    (void)appendPlanSequentiallyIntoGraph(
        else_plan, conditional_params.conditional.phGraph_out[1], capture_stream, runtime_scalar_bindings);
    return conditional_node;
}

struct BuiltConditionalCudaGraph {
    CudaGraphExecutable executable;
    std::vector<detail::ConditionalRuntimeScalarKernelBinding> runtime_scalar_bindings;
};

static BuiltConditionalCudaGraph buildConditionalCudaGraph(const StampedExecutionPlan& predicate_plan,
                                                            const StampedExecutionPlan& then_plan,
                                                            const StampedExecutionPlan& else_plan,
                                                            const Stream& stream) {
    Stream capture_stream(stream.getGpuNum());

    // Pre-create common library handles outside capture. Some stage types lazily create
    // cuDNN/cuBLAS handles from the stream; doing that while capture is active would make
    // the conditional graph path fragile.
    (void)capture_stream.getCudnnHandle();
    (void)capture_stream.getCublasHandle();

    cudaGraph_t root_graph = nullptr;
    CUDA_CHECK(cudaGraphCreate(&root_graph, 0));

    try {
        std::vector<detail::ConditionalRuntimeScalarKernelBinding> runtime_scalar_bindings;
        (void)appendConditionalPlansIntoGraph(
            predicate_plan, then_plan, else_plan, root_graph, capture_stream, {}, runtime_scalar_bindings);

        CudaGraph graph(root_graph, stream.getGpuNum(), false);
        root_graph = nullptr;
        // Runtime scalar bindings retain source-node handles, including handles from nested
        // conditional body graphs. Keep the captured source graph alive with the executable
        // for as long as those handles may be used by cudaGraphExecKernelNodeSetParams().
        CudaGraphExecutable executable = graph.instantiate(/*retainSourceGraph=*/true);
        executable.upload(capture_stream);
        return BuiltConditionalCudaGraph{
            .executable = std::move(executable),
            .runtime_scalar_bindings = std::move(runtime_scalar_bindings),
        };
    } catch (...) {
        if (root_graph != nullptr) {
            (void)cudaGraphDestroy(root_graph);
        }
        throw;
    }
}

StampedConditional::StampedConditional(std::shared_ptr<StampedExecutionPlan> predicate_plan,
                                       std::shared_ptr<StampedExecutionPlan> then_plan,
                                       std::shared_ptr<StampedExecutionPlan> else_plan,
                                       std::vector<std::string> output_names,
                                       const Stream& stream,
                                       bool defer_graph_build)
    : predicate_plan(std::move(predicate_plan)),
      then_plan(std::move(then_plan)),
      else_plan(std::move(else_plan)),
      output_names(std::move(output_names)),
      stream(stream) {
    if (!this->predicate_plan || !this->then_plan || !this->else_plan) {
        throw std::runtime_error("StampedConditional requires predicate, then, and else plans.");
    }
    if (this->output_names.empty()) {
        throw std::runtime_error("StampedConditional requires at least one output name.");
    }

    if (!defer_graph_build) {
        rebuildGraph();
    }
}

void StampedConditional::rebuildGraph() {
    BuiltConditionalCudaGraph built =
        buildConditionalCudaGraph(*predicate_plan, *then_plan, *else_plan, stream);
    conditional_graph = std::move(built.executable);
    runtime_scalar_kernel_bindings = std::move(built.runtime_scalar_bindings);
}

uint32_t StampedConditional::gpuNum() const {
    Tensor predicate = predicate_plan->output();
    if (predicate.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU) {
        return static_cast<uint32_t>(predicate.getPlacement().getDeviceNum());
    }
    for (const std::string& name : output_names) {
        Tensor out = then_plan->output(name);
        if (out.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU) {
            return static_cast<uint32_t>(out.getPlacement().getDeviceNum());
        }
    }
    return 0;
}

bool StampedConditional::requiresRuntimeScalars() const { return !runtimeScalarNames().empty(); }

std::unordered_set<std::string> StampedConditional::runtimeScalarNames() const {
    std::unordered_set<std::string> names = predicate_plan->runtimeScalarNames();
    std::unordered_set<std::string> then_names = then_plan->runtimeScalarNames();
    std::unordered_set<std::string> else_names = else_plan->runtimeScalarNames();
    names.insert(then_names.begin(), then_names.end());
    names.insert(else_names.begin(), else_names.end());
    return names;
}

// Everything any of its three plans may read or write: which branch runs is not known here.
StageIoDiagnostic StampedConditional::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    diagnostic.detail = "conditional";
    diagnostic.executable = reinterpret_cast<uintptr_t>(this);  // the plans' stages are not said: it is like no other
    for (const StampedExecutionPlan* const plan : {predicate_plan.get(), then_plan.get(), else_plan.get()}) {
        std::vector<StageIoDiagnostic> parts = plan->stageIoDiagnostics();
        for (StageIoDiagnostic& copy : plan->outputCopyIoDiagnostics()) parts.push_back(std::move(copy));
        for (StageIoDiagnostic& part : parts) {
            std::move(part.reads.begin(), part.reads.end(), std::back_inserter(diagnostic.reads));
            std::move(part.writes.begin(), part.writes.end(), std::back_inserter(diagnostic.writes));
        }
    }
    return diagnostic;
}

void StampedConditional::run() { run({}); }

void StampedConditional::run(const std::unordered_map<std::string, float>& runtime_scalars) { runOnWithRuntimeScalars(stream, runtime_scalars); }

void StampedConditional::runOn(Stream& run_stream) const { runOnWithRuntimeScalars(run_stream, {}); }

void StampedConditional::runOnWithRuntimeScalars(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    if (!conditional_graph.isInitialized()) {
        throw std::runtime_error(
            "StampedConditional execution graph was deferred for cross-plan state linking but was not rebuilt before runtime.");
    }
    const std::unordered_set<std::string> expected_names = runtimeScalarNames();
    for (const std::string& name : expected_names) {
        if (!runtime_scalars.contains(name)) {
            throw std::runtime_error("Missing value for runtime scalar: " + name +
                                     "  - if it was meant to be constant, use a constant scalar instead.");
        }
    }
    for (const auto& [name, _] : runtime_scalars) {
        if (!expected_names.contains(name)) {
            throw std::runtime_error("Unexpected runtime scalar override for graph-level conditional: " + name);
        }
    }

    for (detail::ConditionalRuntimeScalarKernelBinding& binding : runtime_scalar_kernel_bindings) {
        binding.launch_kernel_params = binding.template_kernel_params;
        for (uint32_t i = 0; i < binding.runtime_arguments.size(); ++i) {
            const detail::ConditionalRuntimeScalarKernelArgument& argument = binding.runtime_arguments[i];
            auto it = runtime_scalars.find(argument.name);
            if (it == runtime_scalars.end()) {
                throw std::runtime_error("Missing value for conditional runtime scalar kernel binding: " + argument.name);
            }
            binding.runtime_values[i] = it->second * argument.multiplier;
            binding.launch_kernel_params[argument.kernel_argument_index] = &binding.runtime_values[i];
        }

        if (binding.use_driver_api) {
            CUDA_KERNEL_NODE_PARAMS params = binding.driver_template_params;
            params.kernelParams = binding.launch_kernel_params.data();
            params.extra = nullptr;
            conditional_graph.setDriverKernelNodeParams(reinterpret_cast<CUgraphNode>(binding.source_node), params);
        } else {
            cudaKernelNodeParams params = binding.runtime_template_params;
            params.kernelParams = binding.launch_kernel_params.data();
            params.extra = nullptr;
            conditional_graph.setKernelNodeParams(binding.source_node, params);
        }
    }

    // CUDA snapshots executable-node parameters for each cudaGraphLaunch. Thor's network scheduler
    // calls this method from a single host thread, so patching and enqueueing the launch are one
    // ordered scheduling operation while previously enqueued launches retain their own scalar values.
    conditional_graph.launch(run_stream);
}

}  // namespace ThorImplementation
