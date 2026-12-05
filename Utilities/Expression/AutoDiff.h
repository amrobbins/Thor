#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/SqueezeAxes.h"

namespace ThorImplementation {

inline constexpr const char* DEFAULT_BACKWARD_UPSTREAM_INPUT_NAME = "__grad_output";

// A caller may retain selected forward values and bind them as explicit inputs
// of its backward graph. The key is the node index in the physical forward
// expression. AutoDiff never replays a forward stage (matmul, convolution,
// reduction, norm, ...): such a primal is supplied by the real forward
// execution. Deterministic elementwise primals are recomputed inside backward
// from the one retained value they depend on (or from inputs alone), unless
// they are public forward outputs (kept anyway) or depend on two or more
// retained values.
using SavedForwardValueInputNames = std::unordered_map<uint32_t, std::string>;

// Selective terminal-gradient accumulation. A requested wrt name in this set
// reads its existing `<wrt>_grad` tensor and adds the newly computed
// contribution. Requested wrt names not in the set overwrite their gradient
// output. This lets one multi-target VJP overwrite activation/input gradients
// while accumulating parameter gradients.
using GradientAccumulationTargets = std::unordered_set<std::string>;

// A backward expression records every non-root primal value that must be
// supplied from the real forward execution. Requirement identity is the
// branch-local physical forward node plus kind: one node may legitimately need
// both NodeOutput and MatmulEpilogueAux, but repeated requests for the same
// (conditional_branch_path, forward_node_index, kind) reuse one retained
// artifact/binding.
enum class ForwardValueRequirementKind : uint8_t {
    NodeOutput = 0,
    // The pre-activation the node's own forward operation stores beside its output: a fused GELU matmul's
    // (cuBLASLt GELU_AUX), or a direct Conv1D fold's (ExprNode::direct_conv1d_fold) for an epilogue whose derivative
    // its output does not give.
    MatmulEpilogueAux = 1,
    // Graph-level conditional backward must consume the exact predicate value
    // produced by the matching real forward rather than re-evaluating the
    // predicate expression. conditional_branch_path identifies the conditional
    // whose predicate is required.
    ConditionalPredicate = 2,
};

struct ForwardValueRequirement {
    uint32_t forward_node_index = UINT32_MAX;
    std::string backward_input_name;
    ForwardValueRequirementKind kind = ForwardValueRequirementKind::NodeOutput;

    // Empty for an ordinary flat forward expression or for the predicate of a
    // root conditional. For graph-level conditionals, each element identifies
    // the selected child at one nesting level: 0 = then, 1 = else. For
    // NodeOutput/MatmulEpilogueAux the path identifies the branch-local forward
    // expression containing forward_node_index. For ConditionalPredicate it
    // identifies the conditional whose already-materialized predicate output is
    // required.
    std::vector<uint8_t> conditional_branch_path;
};

struct BackwardBuildResult {
    PhysicalOutputs outputs;
    std::vector<ForwardValueRequirement> forward_value_requirements;
};

// PhysicalOutputs-only entry points are intentionally limited to VJPs whose
// computed-primal dependencies are already known to the caller. If AutoDiff
// discovers a retained-forward requirement that is not satisfied by an explicit
// saved_forward_value_input_names binding, these entry points fail immediately.
// Callers that need AutoDiff to discover retained real-forward state must use
// buildBackwardOutputsWithForwardValueRequirements().

PhysicalOutputs buildBackwardOutputs(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names = {},
    const std::optional<std::string>& upstream_input_name = std::nullopt,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims = std::nullopt,
    bool accumulate_grad_outputs = false);

PhysicalOutputs buildBackwardOutputs(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims = std::nullopt,
    bool accumulate_grad_outputs = false);

// As above, but records the runtime dtype of each upstream gradient seed.  The map
// is keyed by forward-output name, matching upstream_input_names_by_output.  This
// lets autodiff deliberately lower widened FP32 gradients before low-precision
// matrix-gradient GEMMs without guessing from the forward node's output dtype.
PhysicalOutputs buildBackwardOutputs(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::unordered_map<std::string, DataType>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims = std::nullopt,
    bool accumulate_grad_outputs = false,
    const SavedForwardValueInputNames& saved_forward_value_input_names = {});

// Build a backward graph and return every computed primal value that must be
// supplied from the real forward execution. forwardValue() turns each required
// retained value into a synthetic backward input (elementwise values it can
// recompute are rebuilt in backward instead; see above). Explicit
// saved_forward_value_input_names may be supplied to preserve stable ABI names
// for values already retained by specialized callers; an explicitly saved
// value is always bound, never recomputed.
BackwardBuildResult buildBackwardOutputsWithForwardValueRequirements(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names = {},
    const std::optional<std::string>& upstream_input_name = std::nullopt,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims = std::nullopt,
    bool accumulate_grad_outputs = false,
    const SavedForwardValueInputNames& saved_forward_value_input_names = {});

// Selective-accumulation overload. Only names in accumulate_wrt_names
// accumulate into caller-provided gradient outputs; every other requested wrt
// overwrites. accumulate_wrt_names must be a subset of the normalized wrt set.
BackwardBuildResult buildBackwardOutputsWithForwardValueRequirements(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::optional<std::string>& upstream_input_name,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    const GradientAccumulationTargets& accumulate_wrt_names,
    const SavedForwardValueInputNames& saved_forward_value_input_names = {});

BackwardBuildResult buildBackwardOutputsWithForwardValueRequirements(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::unordered_map<std::string, DataType>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims = std::nullopt,
    bool accumulate_grad_outputs = false,
    const SavedForwardValueInputNames& saved_forward_value_input_names = {});

BackwardBuildResult buildBackwardOutputsWithForwardValueRequirements(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::unordered_map<std::string, DataType>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    const GradientAccumulationTargets& accumulate_wrt_names,
    const SavedForwardValueInputNames& saved_forward_value_input_names = {});

PhysicalOutputs buildBackwardOutputs(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::unordered_map<std::string, uint32_t>& upstream_node_indices_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims = std::nullopt,
    bool accumulate_grad_outputs = false);

// Builds the initial backward equation template used by FusedEquation::compileBackward when
// forward input dimensions are not known yet. Shape-sensitive backward aliases may be
// placeholders in this template; FusedEquation rebuilds the real backward graph with
// runtime forward dimensions during stamping/shape-specialization.
PhysicalOutputs buildDeferredShapeBackwardOutputsTemplate(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names = {},
    const std::optional<std::string>& upstream_input_name = std::nullopt,
    bool accumulate_grad_outputs = false);

PhysicalOutputs buildDeferredShapeBackwardOutputsTemplate(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    bool accumulate_grad_outputs = false);

}  // namespace ThorImplementation
