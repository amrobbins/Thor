#pragma once

// The conditional stage family: a graph-level if/else over three stamped child plans (predicate, then, else), run as
// one CUDA graph with a conditional node. It holds the runtime-scalar kernel bindings the captured graph keeps (so a
// launch can patch runtime scalars into captured kernels) and the stamped stage. The graph capture and build
// (ConditionalGraphCaptureAccess, the sequential capture of each child plan, the conditional setter) and the stamped
// stage's definitions are ConditionalStage.cpp. FusedEquation::stampImpl stamps the conditional's branches.

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Utilities/Common/Stream.h"
#include "Utilities/CudaDriver/CudaGraph.h"
#include "Utilities/Expression/StampedStage.h"

namespace ThorImplementation {

class StampedExecutionPlan;

namespace detail {
struct ConditionalGraphCaptureAccess;

struct ConditionalRuntimeScalarKernelArgument {
    uint32_t kernel_argument_index = 0;
    std::string name;
    float multiplier = 1.0f;
};

struct ConditionalRuntimeScalarKernelBinding {
    cudaGraphNode_t source_node = nullptr;
    bool use_driver_api = false;
    cudaKernelNodeParams runtime_template_params{};
    CUDA_KERNEL_NODE_PARAMS driver_template_params{};
    std::vector<void*> template_kernel_params;
    std::vector<void*> launch_kernel_params;
    std::vector<float> runtime_values;
    std::vector<ConditionalRuntimeScalarKernelArgument> runtime_arguments;
};
}  // namespace detail

class StampedConditional final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Conditional;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    StampedConditional(std::shared_ptr<StampedExecutionPlan> predicate_plan,
                       std::shared_ptr<StampedExecutionPlan> then_plan,
                       std::shared_ptr<StampedExecutionPlan> else_plan,
                       std::vector<std::string> output_names,
                       const Stream& stream,
                       bool defer_graph_build = false);

    void run();
    void run(const std::unordered_map<std::string, float>& runtime_scalars);
    void runOn(Stream& run_stream) const override;
    void runOnWithRuntimeScalars(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const override;
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;
    [[nodiscard]] bool requiresRuntimeScalars() const;
    [[nodiscard]] std::unordered_set<std::string> runtimeScalarNames() const override;
    uint32_t gpuNum() const override;

    // Graph-level conditional retained-forward state is owned by the exact
    // stamped child plan that produces it. These accessors let the enclosing
    // execution plan resolve a branch-qualified retained value recursively.
    [[nodiscard]] StampedExecutionPlan& predicatePlan() { return *predicate_plan; }
    [[nodiscard]] const StampedExecutionPlan& predicatePlan() const { return *predicate_plan; }
    [[nodiscard]] StampedExecutionPlan& thenPlan() { return *then_plan; }
    [[nodiscard]] const StampedExecutionPlan& thenPlan() const { return *then_plan; }
    [[nodiscard]] StampedExecutionPlan& elsePlan() { return *else_plan; }
    [[nodiscard]] const StampedExecutionPlan& elsePlan() const { return *else_plan; }

    // Re-capture the conditional CUDA graph after stamp-time mutation of child
    // execution state (for example, linking RMSNorm/Attention backward to its
    // matching real-forward provider). This is a stamping operation; runOn()
    // never prepares or rebuilds graphs.
    void rebuildGraph();

   private:
    friend struct detail::ConditionalGraphCaptureAccess;

    std::shared_ptr<StampedExecutionPlan> predicate_plan;
    std::shared_ptr<StampedExecutionPlan> then_plan;
    std::shared_ptr<StampedExecutionPlan> else_plan;
    std::vector<std::string> output_names;
    Stream stream;
    mutable CudaGraphExecutable conditional_graph;
    mutable std::vector<detail::ConditionalRuntimeScalarKernelBinding> runtime_scalar_kernel_bindings;
};

}  // namespace ThorImplementation
