#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Utilities/Expression/CompiledEquation.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/ReshapeSinking.h"
#include "Utilities/Expression/StampedEquation.h"

namespace ThorImplementation {

using DynamicExpressionVariantId = uint32_t;
inline constexpr DynamicExpressionVariantId kPrimaryDynamicExpressionVariant = 0;

struct DynamicExpressionVariant {
    using TensorScalarMap = std::unordered_map<std::string, TensorScalarBinding>;

    std::shared_ptr<FusedEquation> equation;
    TensorScalarMap tensor_scalar_inputs;
    std::function<void(Stream&)> pre_forward_hook;
    bool supports_backward = false;
};

struct DynamicExpressionBuild {
    using TensorMap = std::unordered_map<std::string, Tensor>;
    using TensorScalarMap = std::unordered_map<std::string, TensorScalarBinding>;
    using ShapeMap = std::unordered_map<std::string, std::vector<uint64_t>>;

    std::shared_ptr<FusedEquation> equation;
    std::unordered_map<std::string, Tensor> stamp_inputs;
    std::unordered_map<std::string, TensorScalarBinding> tensor_scalar_inputs;
    std::unordered_map<std::string, Tensor> preallocated_outputs;
    std::unordered_map<std::string, std::vector<uint64_t>> requested_output_shapes;
    std::function<void(Stream&)> pre_forward_hook;
    std::shared_ptr<const ExpressionDefinition> serialized_definition = nullptr;

    // Optional alternate execution variants. Variants share the primary tensor
    // inputs, preallocated outputs, and requested output shapes, but may provide a
    // different equation, runtime scalar bindings, and pre-forward hook. Variant
    // zero is reserved for the primary fields above.
    std::unordered_map<DynamicExpressionVariantId, DynamicExpressionVariant> execution_variants;
    std::optional<DynamicExpressionVariantId> evaluation_variant_id;

    // Input tensors consumed by pre_forward_hook but intentionally not bound into the
    // fused equation. Kept last so existing positional aggregate initializers remain
    // source-compatible.
    std::unordered_map<std::string, Tensor> pre_forward_only_inputs;
};

class PreparedDynamicExpression {
   public:
    using TensorMap = std::unordered_map<std::string, Tensor>;
    using TensorScalarMap = std::unordered_map<std::string, TensorScalarBinding>;
    using ShapeMap = std::unordered_map<std::string, std::vector<uint64_t>>;

    PreparedDynamicExpression(DynamicExpressionBuild build, const Stream& stream) : build_(std::move(build)), stream_(stream) {
        if (!build_.equation) {
            throw std::invalid_argument("PreparedDynamicExpression requires a non-null equation.");
        }

        validateTensorMap(build_.stamp_inputs, stream_, true, "stamp input");
        validateTensorScalarMap(build_.tensor_scalar_inputs, stream_, "tensor scalar input");
        validateTensorMap(build_.preallocated_outputs, stream_, false, "preallocated output");
        validateTensorMap(build_.pre_forward_only_inputs, stream_, false, "pre-forward-only input");
        for (const auto& [name, tensor] : build_.pre_forward_only_inputs) {
            (void)tensor;
            if (build_.stamp_inputs.contains(name)) {
                throw std::invalid_argument("PreparedDynamicExpression pre-forward-only input '" + name +
                                            "' is also present in stamp inputs.");
            }
        }
        if (!build_.pre_forward_only_inputs.empty() && !build_.pre_forward_hook) {
            throw std::invalid_argument(
                "PreparedDynamicExpression pre-forward-only inputs require a pre-forward hook.");
        }
        for (const auto& [variant_id, variant] : build_.execution_variants) {
            if (variant_id == kPrimaryDynamicExpressionVariant) {
                throw std::invalid_argument("PreparedDynamicExpression execution variant zero is reserved for the primary equation.");
            }
            if (!variant.equation) {
                throw std::invalid_argument("PreparedDynamicExpression execution variant " + std::to_string(variant_id) +
                                            " requires a non-null equation.");
            }
            validateTensorScalarMap(
                variant.tensor_scalar_inputs, stream_, "execution variant " + std::to_string(variant_id) + " tensor scalar input");
        }
        if (build_.evaluation_variant_id.has_value() &&
            !build_.execution_variants.contains(build_.evaluation_variant_id.value())) {
            throw std::invalid_argument("PreparedDynamicExpression evaluation variant " +
                                        std::to_string(build_.evaluation_variant_id.value()) + " is not defined.");
        }
    }

    [[nodiscard]] StampedExecutionPlan stamp() const { return stamp({}, {}); }

    [[nodiscard]] bool hasExecutionVariant(DynamicExpressionVariantId variant_id) const {
        return variant_id == kPrimaryDynamicExpressionVariant || build_.execution_variants.contains(variant_id);
    }

    [[nodiscard]] std::vector<DynamicExpressionVariantId> executionVariantIds() const {
        std::vector<DynamicExpressionVariantId> ids;
        ids.reserve(build_.execution_variants.size() + 1);
        ids.push_back(kPrimaryDynamicExpressionVariant);

        std::vector<DynamicExpressionVariantId> alternate_ids;
        alternate_ids.reserve(build_.execution_variants.size());
        for (const auto& [variant_id, _] : build_.execution_variants) {
            alternate_ids.push_back(variant_id);
        }
        std::sort(alternate_ids.begin(), alternate_ids.end());
        ids.insert(ids.end(), alternate_ids.begin(), alternate_ids.end());
        return ids;
    }

    [[nodiscard]] std::optional<DynamicExpressionVariantId> evaluationVariantId() const {
        return build_.evaluation_variant_id;
    }

    [[nodiscard]] bool executionVariantSupportsBackward(DynamicExpressionVariantId variant_id) const {
        if (variant_id == kPrimaryDynamicExpressionVariant) {
            return true;
        }
        return executionVariant(variant_id).supports_backward;
    }

    [[nodiscard]] StampedExecutionPlan stampExecutionVariant(DynamicExpressionVariantId variant_id) const {
        return stampExecutionVariant(variant_id, {}, {});
    }

    [[nodiscard]] StampedExecutionPlan stampExecutionVariant(
        DynamicExpressionVariantId variant_id,
        const TensorMap& preallocated_outputs_override,
        const ShapeMap& requested_output_shapes_override = {}) const {
        validateTensorMap(preallocated_outputs_override,
                          stream_,
                          false,
                          "execution variant " + std::to_string(variant_id) + " preallocated output override");

        TensorMap final_preallocated_outputs = build_.preallocated_outputs;
        for (const auto& [name, tensor] : preallocated_outputs_override) {
            final_preallocated_outputs[name] = tensor;
        }

        ShapeMap final_requested_output_shapes = build_.requested_output_shapes;
        for (const auto& [name, shape] : requested_output_shapes_override) {
            final_requested_output_shapes[name] = shape;
        }

        return equationForVariant(variant_id).stamp(build_.stamp_inputs,
                                                    stream_,
                                                    tensorScalarInputsForVariant(variant_id),
                                                    final_preallocated_outputs,
                                                    final_requested_output_shapes);
    }

    [[nodiscard]] StampedExecutionPlan stampExecutionVariantRetainingForwardValues(
        DynamicExpressionVariantId variant_id,
        const std::vector<uint32_t>& logical_forward_node_indices,
        const TensorMap& preallocated_outputs_override,
        const ShapeMap& requested_output_shapes_override = {}) const {
        static const std::vector<uint32_t> no_preactivation_nodes;
        return stampExecutionVariantRetainingForwardValues(variant_id,
                                                           logical_forward_node_indices,
                                                           no_preactivation_nodes,
                                                           preallocated_outputs_override,
                                                           requested_output_shapes_override);
    }

    [[nodiscard]] StampedExecutionPlan stampExecutionVariantRetainingForwardValues(
        DynamicExpressionVariantId variant_id,
        const std::vector<uint32_t>& logical_forward_node_indices,
        const std::vector<uint32_t>& logical_forward_preactivation_node_indices,
        const TensorMap& preallocated_outputs_override,
        const ShapeMap& requested_output_shapes_override = {}) const {
        validateTensorMap(preallocated_outputs_override,
                          stream_,
                          false,
                          "execution variant " + std::to_string(variant_id) + " preallocated output override");

        TensorMap final_preallocated_outputs = build_.preallocated_outputs;
        for (const auto& [name, tensor] : preallocated_outputs_override) {
            final_preallocated_outputs[name] = tensor;
        }

        ShapeMap final_requested_output_shapes = build_.requested_output_shapes;
        for (const auto& [name, shape] : requested_output_shapes_override) {
            final_requested_output_shapes[name] = shape;
        }

        return equationForVariant(variant_id).stampRetainingForwardValues(logical_forward_node_indices,
                                                                          logical_forward_preactivation_node_indices,
                                                                          build_.stamp_inputs,
                                                                          stream_,
                                                                          tensorScalarInputsForVariant(variant_id),
                                                                          final_preallocated_outputs,
                                                                          final_requested_output_shapes);
    }

    [[nodiscard]] StampedExecutionPlan stampExecutionVariantRetainingForwardValues(
        DynamicExpressionVariantId variant_id,
        const ConditionalForwardRetentionMap& logical_forward_node_indices_by_branch_path,
        const ConditionalForwardRetentionMap& logical_forward_preactivation_node_indices_by_branch_path,
        const TensorMap& preallocated_outputs_override,
        const ShapeMap& requested_output_shapes_override = {}) const {
        validateTensorMap(preallocated_outputs_override,
                          stream_,
                          false,
                          "execution variant " + std::to_string(variant_id) + " preallocated output override");

        TensorMap final_preallocated_outputs = build_.preallocated_outputs;
        for (const auto& [name, tensor] : preallocated_outputs_override) {
            final_preallocated_outputs[name] = tensor;
        }

        ShapeMap final_requested_output_shapes = build_.requested_output_shapes;
        for (const auto& [name, shape] : requested_output_shapes_override) {
            final_requested_output_shapes[name] = shape;
        }

        return equationForVariant(variant_id).stampRetainingForwardValues(
            logical_forward_node_indices_by_branch_path,
            logical_forward_preactivation_node_indices_by_branch_path,
            build_.stamp_inputs,
            stream_,
            tensorScalarInputsForVariant(variant_id),
            final_preallocated_outputs,
            final_requested_output_shapes);
    }

    [[nodiscard]] StampedExecutionPlan stamp(const TensorMap& preallocated_outputs_override,
                                             const ShapeMap& requested_output_shapes_override = {}) const {
        validateTensorMap(preallocated_outputs_override, stream_, false, "preallocated output override");

        TensorMap final_preallocated_outputs = build_.preallocated_outputs;
        for (const auto& [name, tensor] : preallocated_outputs_override) {
            final_preallocated_outputs[name] = tensor;
        }

        ShapeMap final_requested_output_shapes = build_.requested_output_shapes;
        for (const auto& [name, shape] : requested_output_shapes_override) {
            final_requested_output_shapes[name] = shape;
        }

        return build_.equation->stamp(
            build_.stamp_inputs, stream_, build_.tensor_scalar_inputs, final_preallocated_outputs, final_requested_output_shapes);
    }

    [[nodiscard]] PreparedDynamicExpression compileBackward(const std::vector<std::string>& wrt_names = {},
                                                            const std::optional<std::string>& upstream_input_name = std::nullopt,
                                                            bool accumulate_grad_outputs = false,
                                                            const TensorMap& additional_inputs = {},
                                                            const TensorScalarMap& additional_tensor_scalar_inputs = {},
                                                            const TensorMap& preallocated_grad_outputs = {},
                                                            const ShapeMap& requested_grad_output_shapes = {}) const {
        auto backward_equation =
            std::make_shared<FusedEquation>(build_.equation->compileBackward(wrt_names, upstream_input_name, accumulate_grad_outputs));

        return PreparedDynamicExpression(
            DynamicExpressionBuild{
                backward_equation,
                mergeTensorMaps(build_.stamp_inputs, additional_inputs, "backward additional input"),
                mergeTensorScalarMaps(
                    build_.tensor_scalar_inputs, additional_tensor_scalar_inputs, "backward additional tensor scalar input"),
                preallocated_grad_outputs,
                requested_grad_output_shapes,
            },
            stream_);
    }

    [[nodiscard]] PreparedDynamicExpression compileBackward(
        const std::vector<std::string>& wrt_names,
        const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
        bool accumulate_grad_outputs = false,
        const TensorMap& additional_inputs = {},
        const TensorScalarMap& additional_tensor_scalar_inputs = {},
        const TensorMap& preallocated_grad_outputs = {},
        const ShapeMap& requested_grad_output_shapes = {}) const {
        auto backward_equation = std::make_shared<FusedEquation>(
            build_.equation->compileBackward(wrt_names, upstream_input_names_by_output, accumulate_grad_outputs));

        return PreparedDynamicExpression(
            DynamicExpressionBuild{
                backward_equation,
                mergeTensorMaps(build_.stamp_inputs, additional_inputs, "backward additional input"),
                mergeTensorScalarMaps(
                    build_.tensor_scalar_inputs, additional_tensor_scalar_inputs, "backward additional tensor scalar input"),
                preallocated_grad_outputs,
                requested_grad_output_shapes,
            },
            stream_);
    }

    [[nodiscard]] StampedExecutionPlan stampBackward(const std::vector<std::string>& wrt_names = {},
                                                     const std::optional<std::string>& upstream_input_name = std::nullopt,
                                                     bool accumulate_grad_outputs = false,
                                                     const TensorMap& additional_inputs = {},
                                                     const TensorScalarMap& additional_tensor_scalar_inputs = {},
                                                     const TensorMap& preallocated_grad_outputs = {},
                                                     const ShapeMap& requested_grad_output_shapes = {}) const {
        return compileBackward(wrt_names,
                               upstream_input_name,
                               accumulate_grad_outputs,
                               additional_inputs,
                               additional_tensor_scalar_inputs,
                               preallocated_grad_outputs,
                               requested_grad_output_shapes)
            .stamp();
    }

    [[nodiscard]] StampedExecutionPlan stampBackward(const std::vector<std::string>& wrt_names,
                                                     const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
                                                     bool accumulate_grad_outputs = false,
                                                     const TensorMap& additional_inputs = {},
                                                     const TensorScalarMap& additional_tensor_scalar_inputs = {},
                                                     const TensorMap& preallocated_grad_outputs = {},
                                                     const ShapeMap& requested_grad_output_shapes = {}) const {
        return compileBackward(wrt_names,
                               upstream_input_names_by_output,
                               accumulate_grad_outputs,
                               additional_inputs,
                               additional_tensor_scalar_inputs,
                               preallocated_grad_outputs,
                               requested_grad_output_shapes)
            .stamp();
    }

    [[nodiscard]] const FusedEquation& equation() const { return equationForVariant(kPrimaryDynamicExpressionVariant); }

    [[nodiscard]] const FusedEquation& equationForVariant(DynamicExpressionVariantId variant_id) const {
        if (variant_id == kPrimaryDynamicExpressionVariant) {
            return *build_.equation;
        }
        return *executionVariant(variant_id).equation;
    }

    [[nodiscard]] const TensorMap& stampInputs() const { return build_.stamp_inputs; }

    [[nodiscard]] const TensorMap& preForwardOnlyInputs() const { return build_.pre_forward_only_inputs; }

    [[nodiscard]] const TensorScalarMap& tensorScalarInputs() const {
        return tensorScalarInputsForVariant(kPrimaryDynamicExpressionVariant);
    }

    [[nodiscard]] const TensorScalarMap& tensorScalarInputsForVariant(DynamicExpressionVariantId variant_id) const {
        if (variant_id == kPrimaryDynamicExpressionVariant) {
            return build_.tensor_scalar_inputs;
        }
        return executionVariant(variant_id).tensor_scalar_inputs;
    }

    [[nodiscard]] const TensorMap& preallocatedOutputs() const { return build_.preallocated_outputs; }

    [[nodiscard]] const ShapeMap& requestedOutputShapes() const { return build_.requested_output_shapes; }

    [[nodiscard]] const std::function<void(Stream&)>& preForwardHook() const {
        return preForwardHookForVariant(kPrimaryDynamicExpressionVariant);
    }

    [[nodiscard]] const std::function<void(Stream&)>& preForwardHookForVariant(DynamicExpressionVariantId variant_id) const {
        if (variant_id == kPrimaryDynamicExpressionVariant) {
            return build_.pre_forward_hook;
        }
        return executionVariant(variant_id).pre_forward_hook;
    }

    [[nodiscard]] FusedEquation::ParameterFanOverrideMap getParameterFanOverrides(
        const std::unordered_set<std::string>& parameter_names) const {
        return build_.equation->getParameterFanOverrides(
            build_.stamp_inputs, parameter_names, build_.tensor_scalar_inputs, build_.requested_output_shapes);
    }

   private:
    [[nodiscard]] const DynamicExpressionVariant& executionVariant(DynamicExpressionVariantId variant_id) const {
        auto it = build_.execution_variants.find(variant_id);
        if (it == build_.execution_variants.end()) {
            throw std::logic_error("PreparedDynamicExpression has no execution variant " + std::to_string(variant_id) + ".");
        }
        return it->second;
    }

    static void validateTensorMap(const TensorMap& tensors, const Stream& stream, bool require_non_empty, const std::string& what) {
        if (require_non_empty && tensors.empty()) {
            throw std::invalid_argument("PreparedDynamicExpression requires at least one " + what + ".");
        }

        for (const auto& [name, tensor] : tensors) {
            if (!tensor.isInitialized()) {
                throw std::invalid_argument("PreparedDynamicExpression " + what + " '" + name + "' is not initialized.");
            }

            const auto placement = tensor.getPlacement();
            if (placement.getMemDevice() != TensorPlacement::MemDevices::GPU) {
                throw std::invalid_argument("PreparedDynamicExpression " + what + " '" + name + "' is not on GPU.");
            }
            if (placement.getDeviceNum() != stream.getGpuNum()) {
                throw std::invalid_argument("PreparedDynamicExpression " + what + " '" + name + "' is on a different GPU than the stream.");
            }
        }
    }

    static void validateTensorScalarMap(const TensorScalarMap& bindings, const Stream& stream, const std::string& what) {
        for (const auto& [name, binding] : bindings) {
            if (!binding.buffer.isInitialized()) {
                throw std::invalid_argument("PreparedDynamicExpression " + what + " '" + name + "' buffer is not initialized.");
            }

            const auto placement = binding.buffer.getPlacement();
            if (placement.getMemDevice() != TensorPlacement::MemDevices::GPU) {
                throw std::invalid_argument("PreparedDynamicExpression " + what + " '" + name + "' buffer is not on GPU.");
            }
            if (placement.getDeviceNum() != stream.getGpuNum()) {
                throw std::invalid_argument("PreparedDynamicExpression " + what + " '" + name +
                                            "' buffer is on a different GPU than the stream.");
            }
        }
    }

    static TensorMap mergeTensorMaps(const TensorMap& base, const TensorMap& extra, const std::string& extra_what) {
        TensorMap merged = base;
        for (const auto& [name, tensor] : extra) {
            auto [it, inserted] = merged.emplace(name, tensor);
            if (!inserted) {
                throw std::invalid_argument("PreparedDynamicExpression duplicate name '" + name + "' in " + extra_what + ".");
            }
        }
        return merged;
    }

    static TensorScalarMap mergeTensorScalarMaps(const TensorScalarMap& base, const TensorScalarMap& extra, const std::string& extra_what) {
        TensorScalarMap merged = base;
        for (const auto& [name, binding] : extra) {
            auto [it, inserted] = merged.emplace(name, binding);
            if (!inserted) {
                throw std::invalid_argument("PreparedDynamicExpression duplicate name '" + name + "' in " + extra_what + ".");
            }
        }
        return merged;
    }

    DynamicExpressionBuild build_;
    Stream stream_;
};

class DynamicExpression {
   public:
    using TensorMap = std::unordered_map<std::string, Tensor>;
    using BuilderFn = std::function<DynamicExpressionBuild(const TensorMap& inputs, const TensorMap& outputs, Stream& stream)>;

    explicit DynamicExpression(BuilderFn builder) : builder_(std::move(builder)) {
        if (!builder_) {
            throw std::invalid_argument("DynamicExpression requires a non-empty builder.");
        }
    }

    DynamicExpression(std::vector<std::string> expected_input_names, std::vector<std::string> expected_output_names, BuilderFn builder)
        : expected_input_names_(std::move(expected_input_names)),
          expected_output_names_(std::move(expected_output_names)),
          builder_(std::move(builder)) {
        if (!builder_) {
            throw std::invalid_argument("DynamicExpression requires a non-empty builder.");
        }
        validateExpectedNames(expected_input_names_, "input");
        validateExpectedNames(expected_output_names_, "output");
    }

    DynamicExpression(std::vector<std::string> expected_input_names,
                      std::vector<std::string> expected_output_names,
                      BuilderFn builder,
                      std::shared_ptr<const ExpressionDefinition> serialized_definition)
        : expected_input_names_(std::move(expected_input_names)),
          expected_output_names_(std::move(expected_output_names)),
          builder_(std::move(builder)),
          serialized_definition_(std::move(serialized_definition)) {
        if (!builder_) {
            throw std::invalid_argument("DynamicExpression requires a non-empty builder.");
        }
        validateExpectedNames(expected_input_names_, "input");
        validateExpectedNames(expected_output_names_, "output");
    }

    [[nodiscard]] const std::vector<std::string>& getExpectedInputNames() const { return expected_input_names_; }
    [[nodiscard]] const std::vector<std::string>& getExpectedOutputNames() const { return expected_output_names_; }
    [[nodiscard]] std::shared_ptr<const ExpressionDefinition> getSerializedDefinition() const { return serialized_definition_; }

    // A change to every build, after the builder's build is validated (and its serialized definition kept): this
    // expression, with `transform` run on each build after those it already runs. For what a layer adds to its
    // expression at stamping and its builder does not know of, such as the FP8 copies of an output a reading layer
    // asked for (CustomLayer). The transform keeps the build consistent itself: an output it adds is in every execution
    // variant's equation.
    using BuildTransform = std::function<void(DynamicExpressionBuild&)>;
    [[nodiscard]] DynamicExpression withBuildTransform(BuildTransform transform) const {
        if (!transform) {
            throw std::invalid_argument("DynamicExpression::withBuildTransform requires a transform.");
        }
        DynamicExpression transformed = *this;
        transformed.build_transforms_.push_back(std::move(transform));
        return transformed;
    }

    // Compiled with each stamp's inputs through sinkReshapesInUserExpression, so a pointwise op written after a reshape
    // of a matmul's result can fold into the GEMM. The definition kept for serialization stays as written.
    [[nodiscard]] static DynamicExpression fromExpressionDefinition(const ExpressionDefinition& definition) {
        definition.validate();

        if (!definition.outputs.expr) {
            throw std::invalid_argument("DynamicExpression::fromExpressionDefinition requires a non-null PhysicalExpression.");
        }

        for (const NamedInput& input : definition.outputs.expr->inputs) {
            if (input.kind != NamedInput::Kind::Tensor) {
                throw std::invalid_argument(
                    "DynamicExpression::fromExpressionDefinition currently supports tensor inputs only. Unsupported input '" + input.name +
                    "'.");
            }
        }

        auto serialized_definition = std::make_shared<ExpressionDefinition>(definition);
        std::vector<std::string> expected_input_names = definition.expected_input_names;
        std::vector<std::string> expected_output_names = definition.expected_output_names;
        if (expected_input_names.empty()) {
            for (const NamedInput& input : definition.outputs.expr->inputs) {
                expected_input_names.push_back(input.name);
            }
        }
        if (expected_output_names.empty()) {
            for (const NamedOutput& output : definition.outputs.outputs) {
                expected_output_names.push_back(output.name);
            }
        }

        return DynamicExpression(
            expected_input_names,
            expected_output_names,
            [serialized_definition](const TensorMap& inputs, const TensorMap& outputs, Stream& stream) {
                return DynamicExpressionBuild{
                    .equation = std::make_shared<FusedEquation>(FusedEquation::compile(
                        sinkReshapesInUserExpression(serialized_definition->outputs, inputs), stream.getGpuNum())),
                    .stamp_inputs = inputs,
                    .tensor_scalar_inputs = {},
                    .preallocated_outputs = outputs,
                    .requested_output_shapes = {},
                    .pre_forward_hook = {},
                    .serialized_definition = serialized_definition,
                };
            },
            serialized_definition);
    }

    [[nodiscard]] DynamicExpressionBuild build(const TensorMap& inputs, const TensorMap& outputs, Stream& stream) const {
        validateExpectedTensorNames(inputs, expected_input_names_, "input");
        if (!outputs.empty()) {
            validateExpectedTensorNames(outputs, expected_output_names_, "output");
        }

        DynamicExpressionBuild build = builder_(inputs, outputs, stream);
        validateBuild(build, outputs);
        rememberSerializedDefinition(build);
        for (const BuildTransform& transform : build_transforms_) transform(build);
        return build;
    }

    [[nodiscard]] PreparedDynamicExpression prepare(const TensorMap& inputs, const TensorMap& outputs, Stream& stream) const {
        validateExpectedTensorNames(inputs, expected_input_names_, "input");
        if (!outputs.empty()) {
            validateExpectedTensorNames(outputs, expected_output_names_, "output");
        }
        validateInputs(inputs, stream);
        validateOutputs(outputs, stream);

        DynamicExpressionBuild build = builder_(inputs, outputs, stream);
        validateBuild(build, outputs);
        rememberSerializedDefinition(build);
        for (const BuildTransform& transform : build_transforms_) transform(build);
        return PreparedDynamicExpression(std::move(build), stream);
    }

    [[nodiscard]] StampedExecutionPlan stamp(const TensorMap& inputs, const TensorMap& outputs, Stream& stream) const {
        return prepare(inputs, outputs, stream).stamp();
    }

    [[nodiscard]] StampedExecutionPlan stamp(
        const TensorMap& inputs,
        const TensorMap& outputs,
        Stream& stream,
        const TensorMap& preallocated_outputs,
        const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes = {}) const {
        return prepare(inputs, outputs, stream).stamp(preallocated_outputs, requested_output_shapes);
    }

    [[nodiscard]] StampedExecutionPlan stampBackward(
        const TensorMap& inputs,
        const TensorMap& outputs,
        Stream& stream,
        const std::vector<std::string>& wrt_names = {},
        const std::optional<std::string>& upstream_input_name = std::nullopt,
        bool accumulate_grad_outputs = false,
        const TensorMap& additional_inputs = {},
        const std::unordered_map<std::string, TensorScalarBinding>& additional_tensor_scalar_inputs = {},
        const TensorMap& preallocated_grad_outputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requested_grad_output_shapes = {}) const {
        return prepare(inputs, outputs, stream)
            .stampBackward(wrt_names,
                           upstream_input_name,
                           accumulate_grad_outputs,
                           additional_inputs,
                           additional_tensor_scalar_inputs,
                           preallocated_grad_outputs,
                           requested_grad_output_shapes);
    }

    [[nodiscard]] StampedExecutionPlan stampBackward(
        const TensorMap& inputs,
        const TensorMap& outputs,
        Stream& stream,
        const std::vector<std::string>& wrt_names,
        const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
        bool accumulate_grad_outputs = false,
        const TensorMap& additional_inputs = {},
        const std::unordered_map<std::string, TensorScalarBinding>& additional_tensor_scalar_inputs = {},
        const TensorMap& preallocated_grad_outputs = {},
        const std::unordered_map<std::string, std::vector<uint64_t>>& requested_grad_output_shapes = {}) const {
        return prepare(inputs, outputs, stream)
            .stampBackward(wrt_names,
                           upstream_input_names_by_output,
                           accumulate_grad_outputs,
                           additional_inputs,
                           additional_tensor_scalar_inputs,
                           preallocated_grad_outputs,
                           requested_grad_output_shapes);
    }

   private:
    void rememberSerializedDefinition(const DynamicExpressionBuild& build) const {
        if (serialized_definition_ == nullptr && build.serialized_definition != nullptr) {
            serialized_definition_ = build.serialized_definition;
        }
    }

    static void validateInputs(const TensorMap& inputs, const Stream& stream) {
        if (inputs.empty()) {
            throw std::invalid_argument("DynamicExpression requires at least one input tensor.");
        }

        const auto firstPlacement = inputs.begin()->second.getPlacement();
        const bool onGpu = firstPlacement.getMemDevice() == TensorPlacement::MemDevices::GPU;
        if (!onGpu) {
            throw std::invalid_argument("DynamicExpression currently requires GPU input tensors.");
        }

        const int32_t gpuNum = firstPlacement.getDeviceNum();

        for (const auto& [name, tensor] : inputs) {
            if (!tensor.isInitialized()) {
                throw std::invalid_argument("DynamicExpression input tensor '" + name + "' is not initialized.");
            }

            const auto placement = tensor.getPlacement();
            if (placement.getMemDevice() != TensorPlacement::MemDevices::GPU) {
                throw std::invalid_argument("DynamicExpression input tensor '" + name + "' is not on GPU.");
            }
            if (placement.getDeviceNum() != gpuNum) {
                throw std::invalid_argument("DynamicExpression input tensor '" + name + "' is on a different GPU than the other inputs.");
            }
        }

        if (stream.getGpuNum() != gpuNum) {
            throw std::runtime_error("DynamicExpression stream GPU does not match input tensor GPU.");
        }
    }

    static void validateOutputs(const TensorMap& outputs, const Stream& stream) {
        for (const auto& [name, tensor] : outputs) {
            if (!tensor.isInitialized()) {
                throw std::invalid_argument("DynamicExpression output tensor '" + name + "' is not initialized.");
            }

            const auto placement = tensor.getPlacement();
            if (placement.getMemDevice() != TensorPlacement::MemDevices::GPU) {
                throw std::invalid_argument("DynamicExpression output tensor '" + name + "' is not on GPU.");
            }
            if (placement.getDeviceNum() != stream.getGpuNum()) {
                throw std::invalid_argument("DynamicExpression output tensor '" + name + "' is on a different GPU than the stream.");
            }
        }
    }

    static std::set<std::string> tensorMapKeys(const TensorMap& tensors) {
        std::set<std::string> names;
        for (const auto& [name, _] : tensors) {
            names.insert(name);
        }
        return names;
    }

    static std::set<std::string> shapeMapKeys(const std::unordered_map<std::string, std::vector<uint64_t>>& shapes) {
        std::set<std::string> names;
        for (const auto& [name, _] : shapes) {
            names.insert(name);
        }
        return names;
    }

    static std::set<std::string> vectorToSet(const std::vector<std::string>& names) {
        return std::set<std::string>(names.begin(), names.end());
    }

    static std::string joinNames(const std::set<std::string>& names) {
        if (names.empty()) {
            return "<none>";
        }

        std::ostringstream oss;
        bool first = true;
        for (const auto& name : names) {
            if (!first) {
                oss << ", ";
            }
            oss << name;
            first = false;
        }
        return oss.str();
    }

    static std::set<std::string> setDifference(const std::set<std::string>& lhs, const std::set<std::string>& rhs) {
        std::set<std::string> difference;
        for (const auto& name : lhs) {
            if (!rhs.contains(name)) {
                difference.insert(name);
            }
        }
        return difference;
    }

    static void validateBuild(const DynamicExpressionBuild& build, const TensorMap& requested_outputs) {
        if (!build.equation) {
            throw std::invalid_argument("DynamicExpression builder returned no equation.");
        }

        const std::set<std::string> built_output_names = vectorToSet(build.equation->getOutputNames());
        for (const auto& [variant_id, variant] : build.execution_variants) {
            if (variant_id == kPrimaryDynamicExpressionVariant) {
                throw std::invalid_argument("DynamicExpression execution variant zero is reserved for the primary equation.");
            }
            if (!variant.equation) {
                throw std::invalid_argument("DynamicExpression execution variant " + std::to_string(variant_id) +
                                            " has no equation.");
            }
            const std::set<std::string> variant_output_names = vectorToSet(variant.equation->getOutputNames());
            if (variant_output_names != built_output_names) {
                throw std::invalid_argument("DynamicExpression execution variant " + std::to_string(variant_id) + " outputs {" +
                                            joinNames(variant_output_names) + "} do not match primary equation outputs {" +
                                            joinNames(built_output_names) + "}.");
            }
        }
        if (build.evaluation_variant_id.has_value() &&
            !build.execution_variants.contains(build.evaluation_variant_id.value())) {
            throw std::invalid_argument("DynamicExpression evaluation variant " +
                                        std::to_string(build.evaluation_variant_id.value()) + " is not defined.");
        }
        const std::set<std::string> requested_output_names = tensorMapKeys(requested_outputs);
        const std::set<std::string> preallocated_output_names = tensorMapKeys(build.preallocated_outputs);
        const std::set<std::string> requested_output_shape_names = shapeMapKeys(build.requested_output_shapes);

        if (!requested_output_names.empty() && built_output_names != requested_output_names) {
            throw std::invalid_argument("DynamicExpression builder returned equation outputs {" + joinNames(built_output_names) +
                                        "} but caller requested outputs {" + joinNames(requested_output_names) +
                                        "}. Prune the equation outputs in the builder or provide matching outputs.");
        }

        const std::set<std::string> unknown_preallocated_output_names = setDifference(preallocated_output_names, built_output_names);
        if (!unknown_preallocated_output_names.empty()) {
            throw std::invalid_argument("DynamicExpression builder returned preallocated outputs {" + joinNames(preallocated_output_names) +
                                        "} but the equation only produces {" + joinNames(built_output_names) +
                                        "}. Unknown preallocated outputs: {" + joinNames(unknown_preallocated_output_names) + "}.");
        }

        const std::set<std::string> unknown_requested_output_shape_names = setDifference(requested_output_shape_names, built_output_names);
        if (!unknown_requested_output_shape_names.empty()) {
            throw std::invalid_argument("DynamicExpression builder returned requested output shapes for names {" +
                                        joinNames(requested_output_shape_names) + "} but the equation only produces {" +
                                        joinNames(built_output_names) + "}. Unknown requested output shape names: {" +
                                        joinNames(unknown_requested_output_shape_names) + "}.");
        }

        if (!requested_output_names.empty()) {
            if (preallocated_output_names != requested_output_names) {
                throw std::invalid_argument(
                    "DynamicExpression builder must return preallocated outputs exactly matching the caller-requested outputs. "
                    "Requested outputs: {" +
                    joinNames(requested_output_names) +
                    "} "
                    "Builder returned preallocated outputs: {" +
                    joinNames(preallocated_output_names) + "}.");
            }

            for (const auto& [name, requested_tensor] : requested_outputs) {
                const auto it = build.preallocated_outputs.find(name);
                if (it == build.preallocated_outputs.end()) {
                    throw std::invalid_argument("DynamicExpression builder did not return caller-requested output tensor '" + name + "'.");
                }
                if (!(it->second == requested_tensor)) {
                    throw std::invalid_argument("DynamicExpression builder returned a different tensor for caller-requested output '" +
                                                name + "'. Reuse the caller-provided tensor or prune the output in the builder.");
                }
            }
        }
    }

    static void validateExpectedNames(const std::vector<std::string>& names, const std::string& what) {
        std::set<std::string> seen;
        for (const auto& name : names) {
            if (name.empty()) {
                throw std::invalid_argument("DynamicExpression expected " + what + " name cannot be empty.");
            }
            if (!seen.insert(name).second) {
                throw std::invalid_argument("DynamicExpression duplicate expected " + what + " name: " + name);
            }
        }
    }

    static void validateExpectedTensorNames(const TensorMap& tensors,
                                            const std::vector<std::string>& expected_names,
                                            const std::string& what) {
        if (expected_names.empty()) {
            return;
        }

        const std::set<std::string> actual = tensorMapKeys(tensors);
        const std::set<std::string> expected = vectorToSet(expected_names);
        if (actual != expected) {
            throw std::invalid_argument("DynamicExpression " + what + " name mismatch. Expected {" + joinNames(expected) + "}, got {" +
                                        joinNames(actual) + "}.");
        }
    }

    std::vector<std::string> expected_input_names_;
    std::vector<std::string> expected_output_names_;
    BuilderFn builder_;
    std::vector<BuildTransform> build_transforms_;
    mutable std::shared_ptr<const ExpressionDefinition> serialized_definition_ = nullptr;
};

}  // namespace ThorImplementation
