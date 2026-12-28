#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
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
// both NodeOutput and Preactivation, but repeated requests for the same
// (conditional_branch_path, forward_node_index, kind) reuse one retained
// artifact/binding.
enum class ForwardValueRequirementKind : uint8_t {
    NodeOutput = 0,
    // The pre-activation a direct Conv1D fold (ExprNode::direct_conv1d_fold) or a DIRECT_CONVND stores beside its
    // output, for an epilogue whose derivative its output does not give. And the second value a POOL of overlapping
    // max windows stores beside its output: each maximum's place in its window (UINT8 or UINT32, the output's dims),
    // which its gradient is gathered by.
    Preactivation = 1,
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
    // NodeOutput/Preactivation the path identifies the branch-local forward
    // expression containing forward_node_index. For ConditionalPredicate it
    // identifies the conditional whose already-materialized predicate output is
    // required.
    std::vector<uint8_t> conditional_branch_path;
};

// The gradient of an EMBEDDING_LOOKUP for its table, as the route to Thor's embedding backward
// (Utilities/TensorOperations/Embedding/EmbeddingSparseGradient.h), which reduces the lookup's gradient rows by index
// and applies the optimizer's update to the rows that were hit. The table's gradient is row-sparse: row t of the
// lookup output's gradient belongs to table row indices[t]. AutoDiff never sums it into a dense
// [vocabulary_size, embedding_dim] tensor, and a routed table has no `<wrt>_grad` output.
struct EmbeddingTableGradientRoute {
    std::string table_input_name;    // the requested wrt: the lookup's table, a forward input
    std::string indices_input_name;  // the lookup's indices, a forward input
    // The lookup output's gradient [indices..., embedding_dim]: the backward output of this name, stored in the lookup
    // output's gradient dtype, or, when lookup_grad_is_backward_input, the backward input of this name (the lookup's
    // output is a forward output and its gradient is the upstream gradient itself, so the backward has nothing to
    // compute for the table).
    std::string lookup_grad_name;
    bool lookup_grad_is_backward_input = false;
    std::optional<uint64_t> padding_index;  // the lookup's: that table row gets no gradient
};

// The gradient targets of a backward request, normalized. Empty: every tensor input that can carry a gradient, that is
// all but structural metadata (inputs whose values reach a Structure operand: row partitions, attention's sequence
// lengths, ragged offsets and page tables, RoPE's effective length) and inputs that are read but have no Value / Scale path
// to an output (indices, seeds, conditions); an input nothing reads is kept. Otherwise the names as given, refusing a
// duplicate, an unknown name, a runtime scalar and structural metadata.
[[nodiscard]] std::vector<std::string> normalizeBackwardWrtNames(const PhysicalOutputs& forward_outputs,
                                                                 const std::vector<std::string>& wrt_names);

// For each node of expr, whether a gradient of one of `wrt_names` flows through it: an INPUT bound to one of them, or a
// node with an operand whose role is Value or Scale (ExprOperandRole, exprOperandRole) through which one flows.
[[nodiscard]] std::vector<bool> computeGradientReach(const PhysicalExpression& expr, const std::vector<std::string>& wrt_names);

// An activation of several operations (or of one whose rule reads its operand) whose result y gives its derivative by its
// operand x. Its constants are as y's dtype stores them: what a y at a bound is compared with.
struct GradientAtResult {
    // Bounds that take no gradient themselves (ExprNode::tie_passes_no_gradient): 1 where lower < y < upper, else 0. ReLU
    // (0 and none), ReLU6 (0 and 6), hard tanh.
    struct Bounded {
        std::optional<double> lower, upper;
        bool operator==(const Bounded&) const = default;
    };
    // slope * max(x, 0) + alpha * expm1(min(x, 0)): slope where y > 0, else alpha * exp(x) = y + alpha. ELU (slope 1), SELU.
    struct Exponential {
        double slope = 1.0, alpha = 1.0;
        bool operator==(const Exponential&) const = default;
    };
    uint32_t operand = UINT32_MAX;  // x's node
    std::variant<Bounded, Exponential> derivative;
    bool operator==(const GradientAtResult&) const = default;
};
// Of the value `node_index` where it is stored in `stored_dtype`; nothing for any other value, and where that dtype does
// not hold the constants (or tell the bounds apart).
[[nodiscard]] std::optional<GradientAtResult> gradientAtResult(const PhysicalExpression& expr,
                                                               uint32_t node_index,
                                                               std::optional<DataType> stored_dtype);

// For a caller whose backward runs beside the real forward: names for the outputs whose gradient is taken at the result
// (GradientAtResult), to pass as saved_forward_value_input_names. The forward keeps its outputs anyway, and nothing then
// reads the operand for the gradient: a forward that fuses what makes the operand with the activation need not store it.
// It is the gradient at the operand but for what the result's rounding hides: an operand that rounds to a bound is at it,
// and ELU's below 0 is off by up to half a step of y (in BF16 0.002 where alpha is 1), as tanh's is. At exactly 0 ELU's is
// alpha, where the operand's rules split the tie: (slope + alpha) / 2.
// Without the names it is taken at the operand, so that a backward that has only the forward's inputs needs no more.
// An output the forward does not write (forward_unwritten_outputs) gets no name. Empty for a conditional.
[[nodiscard]] SavedForwardValueInputNames gradientAtResultInputNames(const PhysicalOutputs& forward_outputs);

struct BackwardBuildResult {
    PhysicalOutputs outputs;
    std::vector<ForwardValueRequirement> forward_value_requirements;
    // Filled only by buildBackwardOutputsWithEmbeddingTableGradientRoutes(), in wrt order.
    std::vector<EmbeddingTableGradientRoute> embedding_table_gradient_routes;
};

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

// One upstream gradient input per forward output that receives one (upstream_input_names_by_output, keyed by forward
// output; a partial map is fine). upstream_input_dtypes_by_output, when given, records each seed's runtime dtype for
// every output in the names map, so autodiff can deliberately lower widened FP32 gradients before low-precision
// matrix-gradient GEMMs rather than guess from the forward node's output dtype.
BackwardBuildResult buildBackwardOutputsWithForwardValueRequirements(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::optional<std::unordered_map<std::string, DataType>>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims = std::nullopt,
    bool accumulate_grad_outputs = false,
    const SavedForwardValueInputNames& saved_forward_value_input_names = {});

BackwardBuildResult buildBackwardOutputsWithForwardValueRequirements(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::optional<std::unordered_map<std::string, DataType>>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    const GradientAccumulationTargets& accumulate_wrt_names,
    const SavedForwardValueInputNames& saved_forward_value_input_names = {});

// As the selective-accumulation overload above, for a caller that trains embedding tables through Thor's embedding
// backward. A requested wrt that is the table of an EMBEDDING_LOOKUP gets an EmbeddingTableGradientRoute in place of a
// `<wrt>_grad` output. Every other entry point refuses such a wrt by name, as this one refuses, by name, what the route
// does not cover yet: a table the expression computes or also uses outside the lookup, more than one lookup of a
// table, indices the expression computes, a ragged lookup, accumulation into the table's gradient, and a lookup inside
// a graph-level conditional.
BackwardBuildResult buildBackwardOutputsWithEmbeddingTableGradientRoutes(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::unordered_map<std::string, DataType>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    const GradientAccumulationTargets& accumulate_wrt_names);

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

// The (input, output) pairs of a forward whose input's gradient is that output's incoming gradient, unchanged: the
// output is the input plus or minus terms that do not read it, and nothing else reads the input. On the path from the
// output down to the input every step passes the gradient on as it is: ADD (either side), SUB (left side), a GEMM's
// added operand C (beta 1, not transposed), RESHAPE, a ragged extent marker's values, CAST; and no node on it computes
// (forward or backward) in a dtype other than FP32 or the input's own, or is read by anything else. A caller whose gradient tensors for the two have the
// same descriptor can hand the output's incoming gradient upstream as the input's (CustomLayer's identity-gradient
// sharing). Conditional forwards and inputs that are not tensors give nothing.
[[nodiscard]] std::vector<std::pair<std::string, std::string>> identityGradientInputOutputPairs(const PhysicalOutputs& forward);
// Every (input, output) pair where the output reads the input: an empty string where the gradient passes through
// unchanged (identityGradientInputOutputPairs), else why not (diagnostics).
[[nodiscard]] std::map<std::pair<std::string, std::string>, std::string> identityGradientPathRefusals(const PhysicalOutputs& forward);
// The (input, input) pairs of a forward whose two gradients are one value: from each input, read once, up through steps
// that hand the gradient down unchanged (ADD either side, SUB left side, a GEMM's added operand C at beta 1 not
// transposed, a ragged extent marker's values, CAST to FP32 or the input's dtype), every node on the way read once, the
// two walks reach the same node (they meet at an ADD, one operand each), so both inputs receive that node's gradient.
// No RESHAPE on either walk: with the same descriptor, two inputs broadcast to the meeting node the same way (summed
// back over the same axes) only when neither reshapes. A caller whose gradient tensors for the two have one descriptor
// can hand both upstream layers one tensor (CustomLayer's equal-gradient sharing). Conditional forwards give nothing.
[[nodiscard]] std::vector<std::pair<std::string, std::string>> equalGradientInputPairs(const PhysicalOutputs& forward);

}  // namespace ThorImplementation
