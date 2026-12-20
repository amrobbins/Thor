#pragma once

// buildSelfContainedBackwardOutputs: AutoDiff for a test whose backward needs nothing from the real forward execution,
// or only the values saved_forward_value_input_names binds. It builds through
// buildBackwardOutputsWithForwardValueRequirements, AutoDiff's one entry point family, and throws std::runtime_error,
// naming the value, if that returned a forward value the test did not bind. That is the check the PhysicalOutputs-only
// buildBackwardOutputs overloads made; nothing but tests used them, and they are gone.

#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Utilities/Expression/AutoDiff.h"

namespace ThorImplementation {

namespace autodiff_test_detail {

inline PhysicalOutputs requireNoUnboundForwardValues(BackwardBuildResult result,
                                                     const SavedForwardValueInputNames& saved_forward_value_input_names) {
    for (const ForwardValueRequirement& requirement : result.forward_value_requirements) {
        const auto binding = saved_forward_value_input_names.find(requirement.forward_node_index);
        const bool bound = requirement.kind == ForwardValueRequirementKind::NodeOutput &&
                           requirement.conditional_branch_path.empty() && binding != saved_forward_value_input_names.end() &&
                           binding->second == requirement.backward_input_name;
        if (!bound) {
            throw std::runtime_error("buildSelfContainedBackwardOutputs: the backward needs retained real-forward state, forward node " +
                                     std::to_string(requirement.forward_node_index) + " (backward input '" +
                                     requirement.backward_input_name +
                                     "'). Use buildBackwardOutputsWithForwardValueRequirements() and bind it.");
        }
    }
    return std::move(result.outputs);
}

}  // namespace autodiff_test_detail

inline PhysicalOutputs buildSelfContainedBackwardOutputs(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names = {},
    const std::optional<std::string>& upstream_input_name = std::nullopt,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims = std::nullopt,
    bool accumulate_grad_outputs = false) {
    return autodiff_test_detail::requireNoUnboundForwardValues(
        buildBackwardOutputsWithForwardValueRequirements(
            forward_outputs, wrt_names, upstream_input_name, forward_input_dims, accumulate_grad_outputs),
        {});
}

// Upstream seeds by forward output, without their runtime dtypes.
inline PhysicalOutputs buildSelfContainedBackwardOutputs(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims = std::nullopt,
    bool accumulate_grad_outputs = false) {
    return autodiff_test_detail::requireNoUnboundForwardValues(
        buildBackwardOutputsWithForwardValueRequirements(
            forward_outputs, wrt_names, upstream_input_names_by_output, std::nullopt, forward_input_dims, accumulate_grad_outputs),
        {});
}

// Upstream seeds by forward output with their runtime dtypes, and optionally forward values the test binds itself.
inline PhysicalOutputs buildSelfContainedBackwardOutputs(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::unordered_map<std::string, DataType>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims = std::nullopt,
    bool accumulate_grad_outputs = false,
    const SavedForwardValueInputNames& saved_forward_value_input_names = {}) {
    return autodiff_test_detail::requireNoUnboundForwardValues(
        buildBackwardOutputsWithForwardValueRequirements(forward_outputs,
                                                         wrt_names,
                                                         upstream_input_names_by_output,
                                                         upstream_input_dtypes_by_output,
                                                         forward_input_dims,
                                                         accumulate_grad_outputs,
                                                         saved_forward_value_input_names),
        saved_forward_value_input_names);
}

}  // namespace ThorImplementation
