#include "DeepLearning/Api/Layers/Utility/RMSNorm.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitivePlacement.h"

#include "DeepLearning/Api/Layers/Activations/Swish.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/RaggedRMSNorm.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionDescriptor.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/ExpressionInternal.h"
#include "Utilities/Expression/ReshapeSinking.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnRmsNorm.h"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <set>

using namespace std;
using json = nlohmann::json;

namespace Thor {

namespace {

constexpr const char* RAGGED_ROW_PARTITION_EXPRESSION_INPUT = "__ragged_row_partition_runtime";

// 1.0.0 and 1.1.0 are the established RMSNorm layer grammars; 1.1.0
// supports epilogue auxiliary bindings. The superseded 1.2.0-1.4.0 writer
// versions encoded a transitional logical-versus-fixed distinction and remain
// readable as historical grammars, never as distinct model geometries.
void validateCanonicalRmsTensorReference(const json& record, const Tensor& live) {
    if (!record.is_object() || record.size() != 4 ||
        record.at("version").get<string>() != "1.0.0" ||
        record.at("id").get<uint64_t>() != live.getOriginalId() ||
        record.at("data_type").get<DataType>() != live.getDataType() ||
        record.at("dimensions").get<vector<uint64_t>>() != live.getDimensions()) {
        throw runtime_error("RMSNorm canonical tensor reference does not match the live graph tensor.");
    }
}

void validateCanonicalRmsRaggedReference(const json& record, const RaggedTensor& live) {
    if (!SegmentedPrimitiveDetail::hasCanonicalLayerRaggedReferenceFields(record) ||
        SegmentedPrimitiveDetail::layerRaggedReferenceGrammar(record, "RMSNorm") !=
            SegmentedPrimitiveDetail::LayerRaggedReferenceGrammar::CANONICAL_LOGICAL ||
        record.at("ragged_rank").get<uint32_t>() != 1 ||
        record.at("max_values_per_row").get<uint64_t>() != live.getMaxValuesPerRow() ||
        record.contains("batch_size") || record.contains("max_total_values")) {
        throw runtime_error("RMSNorm canonical ragged reference has invalid semantic geometry.");
    }
    validateCanonicalRmsTensorReference(record.at("values"), live.getValues());
    validateCanonicalRmsTensorReference(record.at("offsets"), live.getRowPartitionToken());
}

uint64_t checkedRmsRaggedOutputBytes(const vector<Tensor>& outputs, uint32_t batchSize) {
    if (outputs.empty() || batchSize == 0)
        throw overflow_error("RMSNorm output geometry requires a positive placement batch size.");
    uint64_t total = 0;
    for (const Tensor& output : outputs) {
        const uint64_t bytes = output.getTotalSizeInBytes();
        const uint64_t scale = batchSize;
        if (bytes > numeric_limits<uint64_t>::max() / scale ||
            total > numeric_limits<uint64_t>::max() - bytes * scale)
            throw overflow_error("RMSNorm placed output capacity overflows uint64_t.");
        total += bytes * scale;
    }
    return total;
}

uint64_t checkedProductForRmsNorm(const std::vector<uint64_t>& dims, const std::string& what) {
    uint64_t product = 1;
    for (uint64_t dim : dims) {
        if (dim == 0) {
            throw std::runtime_error("RMSNorm " + what + " dimensions must be non-zero.");
        }
        if (product > std::numeric_limits<uint64_t>::max() / dim) {
            throw std::runtime_error("RMSNorm " + what + " product overflows uint64_t.");
        }
        product *= dim;
    }
    return product;
}

using ExpressionInputDataTypes = ThorImplementation::ExpressionInputAnnotations;

ExpressionInputDataTypes expressionInputDataTypes(const ThorImplementation::Expression& expression,
                                                   const std::string& inputName) {
    const std::vector<ExpressionInputDataTypes> annotations =
        ThorImplementation::ExpressionInternalAccess::inputAnnotations(expression, inputName);
    if (annotations.empty()) {
        throw std::runtime_error("RMSNorm epilogue expression does not contain expected input '" + inputName + "'.");
    }

    const ExpressionInputDataTypes& resolved = annotations.front();
    for (const ExpressionInputDataTypes& candidate : annotations) {
        if (resolved != candidate) {
            throw std::runtime_error("RMSNorm epilogue input '" + inputName +
                                     "' is used with inconsistent dtype annotations.");
        }
    }
    return resolved;
}

// Backend optimization probe only: the public RMSNorm epilogue contract is an
// Expression.  Recognizing this canonical form must not create a second
// Activation-valued epilogue API.
bool isSwishEpilogueExpression(const ThorImplementation::Expression& epilogue) {
    Swish swish;
    ThorImplementation::Expression reference = swish.toExpression(RMSNorm::epilogueInput());
    return LayerEpilogue::hasSameCanonicalForm(epilogue, reference, RMSNorm::epilogueInputName(), {}, RMSNorm::epilogueOutputName(), "RMSNorm");
}

bool isUnavailableCudnnRmsNormFusion(const std::runtime_error& error) {
    const std::string_view message(error.what());

    // This probe is intentionally asking whether the optional fused RMSNorm+Swish
    // backend exists for one concrete descriptor.  C6 changed the placement-time
    // ownership path from Graph::build() to selection/replay, so the same ordinary
    // "fusion unavailable" outcome can now surface at several Frontend selection
    // stages.  Treat only those backend-availability failures as a reason to use
    // the already-existing algebraic RMSNorm + Swish fallback; malformed descriptors
    // and unrelated runtime errors must still propagate.
    for (const std::string_view unavailable : {
             std::string_view("Failed to build cuDNN Frontend RMSNorm graph with primary heuristics only"),
             std::string_view("Failed to enumerate cuDNN Frontend RMSNorm forward primary-heuristic execution plans"),
             std::string_view("Failed to check support for cuDNN Frontend RMSNorm forward primary-heuristic execution plans"),
             std::string_view("cuDNN Frontend RMSNorm forward produced no exactly replayable primary-heuristic execution plan")}) {
        if (message.find(unavailable) != std::string_view::npos) {
            return true;
        }
    }
    return false;
}

ThorImplementation::DynamicExpression buildRmsNormExpression(ThorImplementation::TensorPlacement placement,
                                                             std::vector<uint64_t> normalizedShape,
                                                             uint64_t hidden,
                                                             double epsilon,
                                                             DataType parameterDataType,
                                                             std::optional<ThorImplementation::Expression> epilogue,
                                                             std::vector<std::string> epilogueAuxInputNames,
                                                             bool inferenceOnly,
                                                             std::optional<uint64_t> packedRowCapacity = std::nullopt,
                                                             std::optional<std::string> rowPartitionInputName = std::nullopt,
                                                             std::optional<ThorImplementation::RowPartitionDescriptor> rowPartitionDescriptor = std::nullopt) {
    using ThorImplementation::DynamicExpression;
    using ThorImplementation::DynamicExpressionBuild;
    using ThorImplementation::Expression;
    using ThorImplementation::FusedEquation;
    using ThorImplementation::Tensor;

    const bool epilogueIsSwish =
        epilogue.has_value() && epilogueAuxInputNames.empty() && isSwishEpilogueExpression(epilogue.value());

    std::vector<std::string> expectedInputNames = {"feature_input"};
    expectedInputNames.insert(expectedInputNames.end(), epilogueAuxInputNames.begin(), epilogueAuxInputNames.end());
    if (rowPartitionInputName.has_value()) {
        expectedInputNames.push_back(rowPartitionInputName.value());
    }
    expectedInputNames.push_back("weights");

    return DynamicExpression(
        std::move(expectedInputNames),
        {"feature_output"},
        [placement,
         normalizedShape = std::move(normalizedShape),
         hidden,
         epsilon,
         parameterDataType,
         epilogue = std::move(epilogue),
         epilogueAuxInputNames = std::move(epilogueAuxInputNames),
         epilogueIsSwish,
         inferenceOnly,
         packedRowCapacity,
         rowPartitionInputName = std::move(rowPartitionInputName),
         rowPartitionDescriptor](
            const DynamicExpression::TensorMap& inputs,
            const DynamicExpression::TensorMap& outputs,
            Stream& stream) -> DynamicExpressionBuild {
            Tensor featureInputTensor = inputs.at("feature_input");
            std::optional<Tensor> rowPartitionTensor;
            if (rowPartitionInputName.has_value()) {
                if (!rowPartitionDescriptor.has_value()) {
                    throw std::runtime_error("Ragged RMSNorm is missing its logical row-partition descriptor.");
                }
                rowPartitionTensor = inputs.at(rowPartitionInputName.value());
                if (rowPartitionTensor->getPlacement() != placement) {
                    throw std::runtime_error("Ragged RMSNorm row-partition carrier placement does not match the layer placement.");
                }
            } else if (rowPartitionDescriptor.has_value()) {
                throw std::runtime_error("Dense RMSNorm unexpectedly received row-partition metadata.");
            }
            const Tensor& weightsTensor = inputs.at("weights");
            const std::vector<uint64_t> originalInputDims = featureInputTensor.getDimensions();
            const DataType inputDataType = featureInputTensor.getDataType();

            if (featureInputTensor.getPlacement() != placement) {
                throw std::runtime_error("RMSNorm feature input tensor placement does not match the layer placement.");
            }
            if (weightsTensor.getPlacement() != placement) {
                throw std::runtime_error("RMSNorm weights tensor placement does not match the layer placement.");
            }
            if (weightsTensor.getDataType() != parameterDataType) {
                throw std::runtime_error("RMSNorm weights tensor dtype does not match parameterDataType.");
            }
            if (weightsTensor.getDimensions().size() != 1 || weightsTensor.getDimensions()[0] != hidden) {
                throw std::runtime_error("RMSNorm weights tensor must have shape [normalized_feature_count].");
            }
            if (originalInputDims.size() < normalizedShape.size()) {
                throw std::runtime_error("RMSNorm normalizedShape rank cannot exceed feature input rank.");
            }
            const size_t normalizedOffset = originalInputDims.size() - normalizedShape.size();
            for (size_t i = 0; i < normalizedShape.size(); ++i) {
                if (originalInputDims[normalizedOffset + i] != normalizedShape[i]) {
                    throw std::runtime_error("RMSNorm normalizedShape must match trailing feature input dimensions.");
                }
            }

            const uint64_t outer = checkedProductForRmsNorm(
                std::vector<uint64_t>(originalInputDims.begin(), originalInputDims.begin() + static_cast<std::ptrdiff_t>(normalizedOffset)),
                "outer");
            const std::vector<uint64_t> flattenedInputDims{outer, hidden};
            const bool needsFlattenedExpressionView = originalInputDims != flattenedInputDims;

            if (outputs.contains("feature_output")) {
                const Tensor& featureOutputTensor = outputs.at("feature_output");
                if (featureOutputTensor.getPlacement() != placement) {
                    throw std::runtime_error("RMSNorm feature output tensor placement does not match the layer placement.");
                }
                if (featureOutputTensor.getDataType() != inputDataType) {
                    throw std::runtime_error("RMSNorm feature output tensor dtype must match the feature input dtype.");
                }
                if (featureOutputTensor.getDimensions() != originalInputDims) {
                    throw std::runtime_error("RMSNorm feature output tensor dimensions must match the feature input dimensions.");
                }
            }
            const ThorImplementation::RaggedRuntimeExtentSource raggedRuntimeExtentSource =
                !rowPartitionTensor.has_value()
                    ? ThorImplementation::RaggedRuntimeExtentSource::DEVICE_OFFSETS
                    : epilogue.has_value()
                          ? ThorImplementation::RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT
                          : ThorImplementation::RaggedRuntimeExtentSource::HOST_EXTENT;
            for (const std::string& auxInputName : epilogueAuxInputNames) {
                const Tensor& auxTensor = inputs.at(auxInputName);
                if (auxTensor.getPlacement() != placement) {
                    throw std::runtime_error("RMSNorm epilogue auxiliary input placement does not match the layer placement.");
                }
                if (auxTensor.getDataType() != inputDataType) {
                    throw std::runtime_error("RMSNorm epilogue auxiliary input '" + auxInputName +
                                             "' dtype must match the feature output dtype.");
                }
                if (auxTensor.getDimensions() != originalInputDims) {
                    throw std::runtime_error("RMSNorm epilogue auxiliary input '" + auxInputName +
                                             "' shape must match the feature output shape.");
                }
            }

            Expression fin = Expression::input("feature_input", inputDataType, inputDataType);
            if (needsFlattenedExpressionView) {
                fin = fin.reshape(flattenedInputDims);
            }
            if (rowPartitionTensor.has_value()) {
                if (!packedRowCapacity.has_value() || originalInputDims.empty() || originalInputDims[0] != packedRowCapacity.value()) {
                    throw std::runtime_error("Ragged RMSNorm packed capacity does not match its values tensor first dimension.");
                }
                const ThorImplementation::RowPartitionDescriptor& partition = rowPartitionDescriptor.value();
                const uint64_t raggedBatchSize = partition.getBatchSize();
                if (outer % packedRowCapacity.value() != 0) {
                    throw std::runtime_error("Ragged RMSNorm flattened outer dimension is not divisible by packed capacity.");
                }
                const uint64_t elementsPerPackedValue = (outer / packedRowCapacity.value()) * hidden;
                Expression offsets = Expression::input(RAGGED_ROW_PARTITION_EXPRESSION_INPUT,
                                                       partition.getOffsetsDataType(),
                                                       partition.getOffsetsDataType());
                fin = fin.withRaggedRuntimeExtent(offsets,
                                                  raggedBatchSize,
                                                  packedRowCapacity.value(),
                                                  elementsPerPackedValue,
                                                  raggedRuntimeExtentSource);
            }
            Expression weights = Expression::input("weights", parameterDataType, parameterDataType);
            const bool cudnnSwishFusionCandidate = epilogueIsSwish && parameterDataType == DataType::BF16 &&
                                                   inputDataType == DataType::BF16;
            bool useCudnnSwishFusion = cudnnSwishFusionCandidate;
            if (cudnnSwishFusionCandidate) {
                if (!inferenceOnly) {
                    throw std::runtime_error(
                        "RMSNorm Swish epilogue can use cuDNN Frontend RMSNorm + SiLU only for inference; "
                        "training should use fp32 RMSNorm weights so the Swish epilogue can run as a separate expression.");
                }

                // RMSNorm + SiLU is an optional cuDNN fusion. Some otherwise-supported
                // GPUs/cuDNN versions reject the pointwise epilogue graph pattern. Probe
                // the exact concrete descriptor while stamping; if the fused plan is not
                // available for a dense CustomLayer, preserve API semantics by lowering
                // RMSNorm algebraically in fp32 and applying the Swish epilogue separately.
                ThorImplementation::CudnnRmsNormDescriptor fusedDescriptor;
                fusedDescriptor.outerSize = outer;
                fusedDescriptor.normalizedFeatureCount = hidden;
                fusedDescriptor.inputDataType = inputDataType;
                fusedDescriptor.outputDataType = inputDataType;
                fusedDescriptor.parameterDataType = parameterDataType;
                fusedDescriptor.computeDataType = DataType::FP32;
                fusedDescriptor.epsilon = static_cast<float>(epsilon);
                fusedDescriptor.training = false;
                fusedDescriptor.fusedActivation = ThorImplementation::CudnnRmsNormFusedActivation::SWISH;
                fusedDescriptor.debugName = "thor_api_rms_norm_swish_probe";
                try {
                    (void)ThorImplementation::CudnnRmsNorm::instance().forwardWorkspaceSizeInBytes(
                        fusedDescriptor, stream.getGpuNum());
                } catch (const std::runtime_error& error) {
                    if (rowPartitionTensor.has_value() || !isUnavailableCudnnRmsNormFusion(error)) {
                        throw;
                    }
                    useCudnnSwishFusion = false;
                }
            }

            // On a dense input the epilogue runs on the input's shape (LayerEpilogue's note); a ragged input's packed
            // values have none, so there it runs on them and must be pointwise (refused when the layer is built).
            const bool epilogueOnPublicShape = epilogue.has_value() && !rowPartitionTensor.has_value();
            // Whether fout comes back in the input's shape rather than the [rows, hidden] view.
            bool foutInInputShape = false;
            Expression fout = [&]() -> Expression {
                if (useCudnnSwishFusion) {
                    Expression fused = Expression::rmsNorm(fin,
                                                           weights,
                                                           hidden,
                                                           epsilon,
                                                           DataType::FP32,
                                                           inputDataType,
                                                           packedRowCapacity);
                    return ThorImplementation::ExpressionInternalAccess::withRmsNormFusedActivation(
                        fused, ThorImplementation::CudnnRmsNormFusedActivation::SWISH);
                }

                if (cudnnSwishFusionCandidate) {
                    // BF16 scale parameters are retained in model storage, but the generic
                    // fallback computes the normalization and scale application in fp32.
                    // This path is inference-only, so there is no parameter-gradient contract
                    // to preserve. It exists specifically so an optional backend fusion cannot
                    // make a valid RMSNorm+Swish API graph unplaceable.
                    Expression finFp32 = fin.cast(DataType::FP32);
                    Expression weightsFp32 = weights.cast(DataType::FP32);
                    Expression meanSquare =
                        fin.reduce_sum_squares({1}, {}, DataType::FP32) / Expression(static_cast<double>(hidden));
                    Expression invRms = Expression(1.0) / (meanSquare + Expression(epsilon)).sqrt();
                    Expression fallback = (finFp32 * invRms * weightsFp32).cast(inputDataType);
                    return RMSNorm::applyEpilogue(fallback, epilogue.value());
                }

                Expression rmsNorm = Expression::rmsNorm(fin,
                                                          weights,
                                                          hidden,
                                                          epsilon,
                                                          DataType::FP32,
                                                          inputDataType,
                                                          packedRowCapacity);
                if (!epilogue.has_value()) {
                    return rmsNorm;
                }
                if (epilogueOnPublicShape) {
                    // Unfold, then run the epilogue as written, on its input-shape auxiliaries.
                    // sinkReshapesBelowPointwiseOps moves a pointwise epilogue back onto [rows, hidden] before the
                    // expression is compiled. The build checked the epilogue keeps the input's shape for a batch of 2;
                    // this checks it for the real batch.
                    LayerEpilogue::validateShapePreserving(
                        RMSNorm::makeEpilogueDefinition(epilogue.value(), epilogueAuxInputNames), originalInputDims, "RMSNorm");
                    foutInInputShape = true;
                    return RMSNorm::applyEpilogue(needsFlattenedExpressionView ? rmsNorm.reshape(originalInputDims) : rmsNorm,
                                                  epilogue.value());
                }

                if (rowPartitionTensor.has_value()) {
                    if (!packedRowCapacity.has_value() || originalInputDims.empty() ||
                        originalInputDims[0] != packedRowCapacity.value()) {
                        throw std::runtime_error(
                            "Ragged RMSNorm epilogue primary geometry does not match its packed row capacity.");
                    }
                    const ThorImplementation::RowPartitionDescriptor& partition = rowPartitionDescriptor.value();
                    const uint64_t raggedBatchSize = partition.getBatchSize();
                    if (outer % packedRowCapacity.value() != 0) {
                        throw std::runtime_error(
                            "Ragged RMSNorm epilogue primary flattened outer dimension is not divisible by packed capacity.");
                    }
                    const uint64_t elementsPerPackedValue = (outer / packedRowCapacity.value()) * hidden;
                    Expression offsets = Expression::input(RAGGED_ROW_PARTITION_EXPRESSION_INPUT,
                                                           partition.getOffsetsDataType(),
                                                           partition.getOffsetsDataType());
                    // RMSNorm consumes its input's runtime extent at the cuDNN stage boundary.
                    // Re-wrap the normalized result before the custom epilogue so both the
                    // primary branch and every same-partition auxiliary remain active-prefix-aware.
                    rmsNorm = rmsNorm.withRaggedRuntimeExtent(offsets,
                                                              raggedBatchSize,
                                                              packedRowCapacity.value(),
                                                              elementsPerPackedValue,
                                                              raggedRuntimeExtentSource);
                }

                ThorImplementation::Expression effectiveEpilogue = epilogue.value();
                for (const std::string& auxInputName : epilogueAuxInputNames) {
                    const ExpressionInputDataTypes inputDataTypes = expressionInputDataTypes(effectiveEpilogue, auxInputName);
                    ThorImplementation::Expression auxInput =
                        Expression::input(auxInputName, inputDataTypes.computeDataType, inputDataTypes.outputDataType);
                    if (needsFlattenedExpressionView) {
                        auxInput = auxInput.reshape(flattenedInputDims);
                    }
                    if (rowPartitionTensor.has_value()) {
                        if (!packedRowCapacity.has_value() || originalInputDims.empty() ||
                            originalInputDims[0] != packedRowCapacity.value()) {
                            throw std::runtime_error(
                                "Ragged RMSNorm epilogue auxiliary geometry does not match its packed row capacity.");
                        }
                        const ThorImplementation::RowPartitionDescriptor& partition = rowPartitionDescriptor.value();
                        const uint64_t raggedBatchSize = partition.getBatchSize();
                        if (outer % packedRowCapacity.value() != 0) {
                            throw std::runtime_error(
                                "Ragged RMSNorm epilogue auxiliary flattened outer dimension is not divisible by packed capacity.");
                        }
                        const uint64_t elementsPerPackedValue = (outer / packedRowCapacity.value()) * hidden;
                        Expression offsets = Expression::input(RAGGED_ROW_PARTITION_EXPRESSION_INPUT,
                                                               partition.getOffsetsDataType(),
                                                               partition.getOffsetsDataType());
                        auxInput = auxInput.withRaggedRuntimeExtent(offsets,
                                                                   raggedBatchSize,
                                                                   packedRowCapacity.value(),
                                                                   elementsPerPackedValue,
                                                                   raggedRuntimeExtentSource);
                    }
                    effectiveEpilogue = effectiveEpilogue.substituteInput(auxInputName, auxInput);
                }
                return RMSNorm::applyEpilogue(rmsNorm, effectiveEpilogue);
            }();
            if (needsFlattenedExpressionView && !foutInInputShape) {
                fout = fout.reshape(originalInputDims);
            }
            fout = fout.withOutputDType(inputDataType);

            auto expressionOutputs = Expression::outputs({{"feature_output", fout}});

            DynamicExpression::TensorMap stampInputs = inputs;
            DynamicExpression::TensorMap preForwardOnlyInputs;
            std::function<void(Stream&)> preForwardHook;
            if (rowPartitionInputName.has_value()) {
                const std::string& name = rowPartitionInputName.value();
                stampInputs.erase(name);
                stampInputs.emplace(RAGGED_ROW_PARTITION_EXPRESSION_INPUT, rowPartitionTensor.value());
                preForwardOnlyInputs.emplace(name, rowPartitionTensor.value());
                // Keep the public offsets port non-differentiable while binding the same
                // canonical offsets tensor privately into packed Expression execution.
                preForwardHook = [](Stream&) {};
            }

            return DynamicExpressionBuild{
                .equation = std::make_shared<FusedEquation>(FusedEquation::compile(
                    ThorImplementation::sinkReshapesBelowPointwiseOps(expressionOutputs.physicalOutputs(), stampInputs),
                    placement.getDeviceNum())),
                .stamp_inputs = std::move(stampInputs),
                .tensor_scalar_inputs = {},
                .preallocated_outputs = outputs,
                .requested_output_shapes = {},
                .pre_forward_hook = std::move(preForwardHook),
                .serialized_definition = nullptr,
                .execution_variants = {},
                .evaluation_variant_id = std::nullopt,
                .pre_forward_only_inputs = std::move(preForwardOnlyInputs),
            };
        });
}

}  // namespace

bool RMSNorm::isRMSNormInputDataType(DataType dataType) {
    switch (dataType) {
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
            return true;
        default:
            return false;
    }
}

void RMSNorm::validateEpilogueAuxInputName(const std::string& inputName) {
    if (inputName.empty()) {
        throw std::invalid_argument("RMSNorm epilogue auxiliary input name cannot be empty.");
    }
    if (inputName.rfind("__", 0) == 0) {
        throw std::invalid_argument("RMSNorm epilogue auxiliary input names cannot start with __: " + inputName + ".");
    }
    static const std::set<std::string> reservedNames = {
        "feature_input",
        "feature_output",
        "weights",
        ThorImplementation::RaggedRMSNorm::ROW_PARTITION_INPUT_NAME,
        epilogueInputName(),
        epilogueOutputName(),
    };
    if (reservedNames.contains(inputName)) {
        throw std::invalid_argument("RMSNorm epilogue auxiliary input name is reserved: " + inputName + ".");
    }
}

std::vector<std::string> RMSNorm::epilogueAuxInputNames() const {
    std::vector<std::string> names;
    names.reserve(epilogueInputBindings.size());
    for (const auto& [name, tensor] : epilogueInputBindings) {
        (void)tensor;
        names.push_back(name);
    }
    return names;
}

uint64_t RMSNorm::raggedOutputBytesForPlacement(uint32_t batchSize) const {
    return checkedRmsRaggedOutputBytes(featureOutputs, batchSize);
}

std::vector<Tensor> RMSNorm::getFeatureInputs() const {
    if (!raggedFeatureInputs.empty()) {
        std::vector<Tensor> inputs;
        inputs.reserve(raggedFeatureInputs.size() * 2 + epilogueInputBindings.size());
        for (const RaggedTensor& ragged : raggedFeatureInputs) {
            inputs.push_back(ragged.getValues());
            inputs.push_back(ragged.getOffsets());
        }
        for (const auto& [name, tensor] : epilogueInputBindings) {
            (void)name;
            inputs.push_back(tensor);
        }
        return inputs;
    }

    std::vector<Tensor> inputs = featureInputs;
    inputs.reserve(inputs.size() + epilogueInputBindings.size());
    for (const auto& [name, tensor] : epilogueInputBindings) {
        (void)name;
        inputs.push_back(tensor);
    }
    return inputs;
}

std::vector<uint32_t> RMSNorm::inputPortIndicesForTensor(Tensor tensor) const {
    std::vector<uint32_t> ports;
    if (!raggedFeatureInputs.empty()) {
        for (uint32_t i = 0; i < raggedFeatureInputs.size(); ++i) {
            if (tensor.getOriginalId() == raggedFeatureInputs[i].getValues().getOriginalId()) {
                ports.push_back(i * 2);
            }
            if (tensor.getOriginalId() == raggedFeatureInputs[i].getOffsets().getOriginalId()) {
                ports.push_back(i * 2 + 1);
            }
        }
        const uint32_t firstAuxPort = static_cast<uint32_t>(raggedFeatureInputs.size() * 2);
        for (uint32_t i = 0; i < epilogueInputBindings.size(); ++i) {
            if (tensor.getOriginalId() == epilogueInputBindings[i].second.getOriginalId()) {
                ports.push_back(firstAuxPort + i);
            }
        }
        return ports;
    }

    if (!featureInputs.empty() && tensor.getOriginalId() == featureInputs[0].getOriginalId()) {
        ports.push_back(0);
    }
    for (uint32_t i = 0; i < epilogueInputBindings.size(); ++i) {
        if (tensor.getOriginalId() == epilogueInputBindings[i].second.getOriginalId()) {
            ports.push_back(i + 1);
        }
    }
    return ports;
}

Tensor RMSNorm::getFeatureOutput(Tensor inputTensor) const {
    auto it = outputTensorFromInputTensor.find(inputTensor);
    if (it == outputTensorFromInputTensor.end()) {
        throw std::runtime_error("Tensor is not connected to this RMSNorm layer.");
    }
    return it->second;
}

std::vector<Tensor> RMSNorm::getOutputsFromInput(Tensor inputTensor) {
    if (!raggedFeatureInputs.empty()) {
        if (inputPortIndicesForTensor(inputTensor).empty()) {
            throw std::runtime_error("RMSNorm received an unknown ragged input tensor.");
        }
        if (!epilogueInputBindings.empty()) {
            if (emittedFeatureOutputAfterAllInputsConnected) return {};
            const uint32_t requiredInputPorts =
                static_cast<uint32_t>(raggedFeatureInputs.size() * 2 + epilogueInputBindings.size());
            if (connectedInputPortIndices.size() != requiredInputPorts) return {};
            emittedFeatureOutputAfterAllInputsConnected = true;
            return {featureOutputs[0]};
        }

        std::vector<Tensor> readyOutputs;
        for (uint32_t applicationIndex = 0; applicationIndex < raggedFeatureInputs.size(); ++applicationIndex) {
            const uint32_t valuesPort = applicationIndex * 2;
            const uint32_t offsetsPort = valuesPort + 1;
            if (!connectedInputPortIndices.contains(valuesPort) || !connectedInputPortIndices.contains(offsetsPort) ||
                emittedRaggedOutputApplications.contains(applicationIndex)) {
                continue;
            }
            THOR_THROW_IF_FALSE(applicationIndex < featureOutputs.size());
            emittedRaggedOutputApplications.insert(applicationIndex);
            readyOutputs.push_back(featureOutputs[applicationIndex]);
        }
        return readyOutputs;
    }

    if (epilogueInputBindings.empty()) {
        return {getFeatureOutput(inputTensor)};
    }
    (void)getFeatureOutput(inputTensor);
    if (emittedFeatureOutputAfterAllInputsConnected) {
        return {};
    }
    const uint32_t requiredInputPorts = static_cast<uint32_t>(1 + epilogueInputBindings.size());
    if (connectedInputPortIndices.size() != requiredInputPorts) {
        return {};
    }
    emittedFeatureOutputAfterAllInputsConnected = true;
    return {featureOutputs[0]};
}

void RMSNorm::informThatInputConnectionMade(Tensor inputTensor) {
    if (!raggedFeatureInputs.empty()) {
        std::vector<uint32_t> ports = inputPortIndicesForTensor(inputTensor);
        if (ports.empty()) {
            throw std::runtime_error("RMSNorm informed of connection for unknown ragged input tensor.");
        }
        uint32_t& cursor = nextTraversalInputCursorByTensorOriginalId[inputTensor.getOriginalId()];
        connectedInputPortIndices.insert(ports[cursor % ports.size()]);
        ++cursor;
        return;
    }

    if (epilogueInputBindings.empty()) {
        return;
    }
    std::vector<uint32_t> ports = inputPortIndicesForTensor(inputTensor);
    if (ports.empty()) {
        throw std::runtime_error("RMSNorm informed of connection for unknown input tensor.");
    }
    for (uint32_t port : ports) {
        connectedInputPortIndices.insert(port);
    }
}

void RMSNorm::resetGraphTraversalState() {
    connectedInputPortIndices.clear();
    emittedRaggedOutputApplications.clear();
    emittedFeatureOutputAfterAllInputsConnected = false;
    nextInputConnectionCursorByTensorOriginalId.clear();
    nextTraversalInputCursorByTensorOriginalId.clear();
}

int RMSNorm::getConnectionType(Tensor connectingTensor) const {
    if (!raggedFeatureInputs.empty() || !epilogueInputBindings.empty()) {
        std::vector<uint32_t> inputPorts = inputPortIndicesForTensor(connectingTensor);
        if (!inputPorts.empty()) {
            uint32_t& cursor = nextInputConnectionCursorByTensorOriginalId[connectingTensor.getOriginalId()];
            const uint32_t port = inputPorts[cursor % inputPorts.size()];
            ++cursor;
            return static_cast<int>(port);
        }
    } else {
        for (uint32_t i = 0; i < featureInputs.size(); ++i) {
            if (connectingTensor == featureInputs[i])
                return static_cast<int>(i);
        }
    }
    for (uint32_t i = 0; i < featureOutputs.size(); ++i) {
        if (connectingTensor == featureOutputs[i])
            return static_cast<int>(i);
    }
    throw std::runtime_error("Tensor is not connected to this RMSNorm layer.");
}

uint64_t RMSNorm::checkedFeatureCount(const vector<uint64_t>& shape, const string& what) {
    if (shape.empty()) {
        throw invalid_argument("RMSNorm " + what + " must contain at least one dimension.");
    }
    uint64_t count = 1;
    for (uint64_t dim : shape) {
        if (dim == 0) {
            throw invalid_argument("RMSNorm " + what + " dimensions must be non-zero.");
        }
        if (count > numeric_limits<uint64_t>::max() / dim) {
            throw invalid_argument("RMSNorm " + what + " feature count overflows uint64_t.");
        }
        count *= dim;
    }
    return count;
}

void RMSNorm::validateNormalizedShapeForInput(const vector<uint64_t>& inputDims, const vector<uint64_t>& normalizedShape) {
    if (inputDims.empty()) {
        throw invalid_argument("RMSNorm feature input must have at least one feature dimension.");
    }
    if (inputDims.size() < normalizedShape.size()) {
        throw invalid_argument("RMSNorm normalizedShape rank cannot exceed feature input rank.");
    }
    const size_t offset = inputDims.size() - normalizedShape.size();
    for (size_t i = 0; i < normalizedShape.size(); ++i) {
        if (inputDims[offset + i] != normalizedShape[i]) {
            throw invalid_argument("RMSNorm normalizedShape must match trailing feature input dimensions.");
        }
    }
}

RMSNorm RMSNorm::Builder::build() {
    if (_featureInputs.empty()) {
        throw invalid_argument("RMSNorm::Builder requires at least one featureInput().");
    }
    if (_normalizedShape.empty()) {
        const vector<uint64_t> dims = _featureInputs.front().getDimensions();
        if (dims.empty()) {
            throw invalid_argument("RMSNorm feature input must have at least one feature dimension.");
        }
        _normalizedShape = {dims.back()};
    }
    if (!_epsilon.has_value())
        _epsilon = 1.0e-5;
    if (!_parameterDataType.has_value()) {
        _parameterDataType = DataType::FP32;
    }
    if (_weightsInitializer == nullptr)
        _weightsInitializer = UniformRandom::Builder().minValue(1.0f).maxValue(1.0f).build();

    verifyConfig();

    if (!_epilogueInputBindings.empty() && _featureInputs.size() != 1) {
        throw invalid_argument("RMSNorm epilogue auxiliary inputs currently require exactly one feature input.");
    }

    RMSNorm layer(_epilogue, _epilogueInputBindings, _raggedEpilogueInputBindings);
    layer.featureInputs = _featureInputs;
    layer.raggedFeatureInputs = _raggedFeatureInputs;
    layer.normalizedShape = _normalizedShape;
    layer.epsilon = _epsilon.value();
    layer.parameterDataType = _parameterDataType.value();
    const uint64_t hidden = RMSNorm::checkedFeatureCount(layer.normalizedShape, "normalizedShape");

    ParameterSpecification::Builder weightsBuilder;
    weightsBuilder.name("weights").shape({hidden}).dtype(layer.parameterDataType).initializer(_weightsInitializer).trainable(true);
    if (_weightsOptimizer != nullptr)
        weightsBuilder.optimizer(_weightsOptimizer);
    layer.addParameter(make_shared<ParameterSpecification>(weightsBuilder.build()));

    layer.initialized = true;

    for (uint32_t i = 0; i < layer.featureInputs.size(); ++i) {
        Tensor out = layer.featureInputs[i].clone();
        layer.featureOutputs.push_back(out);
        layer.outputTensorFromInputTensor[layer.featureInputs[i]] = out;
        layer.inputTensorFromOutputTensor[out] = layer.featureInputs[i];
        if (!layer.raggedFeatureInputs.empty()) {
            layer.raggedFeatureOutputs.push_back(layer.raggedFeatureInputs[i].withValues(out));
        }
    }
    for (const auto& [name, tensor] : layer.epilogueInputBindings) {
        (void)name;
        THOR_THROW_IF_FALSE(tensor.getDataType() == layer.featureOutputs[0].getDataType());
        THOR_THROW_IF_FALSE(tensor.getDimensions() == layer.featureOutputs[0].getDimensions());
        layer.outputTensorFromInputTensor[tensor] = layer.featureOutputs[0];
    }

    layer.addToNetwork(_network.value());
    return layer;
}

void RMSNorm::Builder::verifyConfig() const {
    if (!_network.has_value()) {
        throw invalid_argument("RMSNorm::Builder requires network().");
    }
    if (_featureInputs.empty()) {
        throw invalid_argument("RMSNorm::Builder requires featureInput().");
    }
    checkedFeatureCount(_normalizedShape, "normalizedShape");
    if (!_epsilon.has_value() || !(_epsilon.value() > 0.0)) {
        throw invalid_argument("RMSNorm epsilon must be > 0.");
    }
    const DataType inputDataType = _featureInputs.front().getDataType();
    const bool swishEpilogue = _epilogue.has_value() && _epilogueInputBindings.empty() && isSwishEpilogueExpression(_epilogue.value());
    if (_epilogue.has_value()) {
        RMSNorm::validateEpilogueExpression(_epilogue.value(), epilogueAuxInputNames());
    } else if (!_epilogueInputBindings.empty()) {
        throw invalid_argument("RMSNorm epilogue_inputs were provided without an epilogue expression.");
    }
    if (_parameterDataType.value() == DataType::BF16) {
        if (!swishEpilogue) {
            throw invalid_argument(
                "RMSNorm bf16 weights are only supported for the cuDNN Frontend RMSNorm + Swish epilogue inference fusion; "
                "use fp32 weights for standard RMSNorm or non-Swish epilogues.");
        }
        if (inputDataType != DataType::BF16) {
            throw invalid_argument(
                "RMSNorm Swish epilogue fusion with bf16 weights requires bf16 feature inputs; use fp32 weights for generic epilogue execution.");
        }
    } else if (_parameterDataType.value() != DataType::FP32) {
        throw invalid_argument("RMSNorm currently requires fp32 weights, except bf16 weights for the Swish epilogue inference fusion.");
    }
    if (!RMSNorm::isRMSNormInputDataType(inputDataType)) {
        throw invalid_argument("RMSNorm feature input dtype must be fp16, bf16, or fp32.");
    }
    const vector<uint64_t> inputDims = _featureInputs.front().getDimensions();
    RMSNorm::validateNormalizedShapeForInput(inputDims, _normalizedShape);
    for (uint32_t i = 0; i < _featureInputs.size(); ++i) {
        if (!_featureInputs[i].isInitialized()) {
            throw invalid_argument("RMSNorm feature input is not initialized.");
        }
        if (_featureInputs[i].getDataType() != inputDataType) {
            throw invalid_argument("RMSNorm all feature inputs must have the same dtype.");
        }
        if (_featureInputs[i].getDimensions() != inputDims) {
            throw invalid_argument("RMSNorm all feature inputs must have the same dimensions.");
        }
    }
    if (_epilogue.has_value()) {
        // A ragged input's epilogue must be pointwise; a dense one must keep the input's shape
        // (LayerEpilogue::validateForFoldingLayer).
        LayerEpilogue::validateForFoldingLayer(RMSNorm::makeEpilogueDefinition(_epilogue.value(), epilogueAuxInputNames()),
                                               !_raggedFeatureInputs.empty(),
                                               LayerEpilogue::withBuildCheckBatch(inputDims),
                                               "RMSNorm");
    }
    if (!_raggedFeatureInputs.empty()) {
        if (_raggedFeatureInputs.size() != _featureInputs.size()) {
            throw invalid_argument("RMSNorm cannot mix dense and ragged feature inputs.");
        }
        if (_raggedFeatureInputs.size() != 1 ||
                        _epilogueInputBindings.size() > 1 ||
                        _raggedEpilogueInputBindings.size() != _epilogueInputBindings.size() ||
                        (!_epilogueInputBindings.empty() && !_epilogue.has_value())) {
            throw invalid_argument("RMSNorm ragged execution requires one application "
                                   "and at most one same-partition ragged epilogue auxiliary.");
        }
        if (_epilogue.has_value() && _parameterDataType.value_or(DataType::FP32) != DataType::FP32) {
            throw invalid_argument("RMSNorm ragged epilogue requires fp32 learned weights.");
        }
        if (_epilogueInputBindings.size() != _raggedEpilogueInputBindings.size()) {
            throw invalid_argument(
                "RMSNorm(RaggedTensor) epilogue auxiliary inputs must be RaggedTensor values with the exact feature row partition.");
        }
        for (uint32_t i = 0; i < _raggedFeatureInputs.size(); ++i) {
            const RaggedTensor& ragged = _raggedFeatureInputs[i];
            if (ragged.getValues() != _featureInputs[i]) {
                throw invalid_argument("RMSNorm ragged feature input values do not match the packed feature tensor.");
            }
            const vector<uint64_t> trailingDims = ragged.getTrailingDimensions();
            if (trailingDims.empty()) {
                throw invalid_argument("RMSNorm(RaggedTensor) requires at least one trailing value dimension.");
            }
            if (_normalizedShape.size() > trailingDims.size()) {
                throw invalid_argument("RMSNorm(RaggedTensor) normalizedShape may not include the packed ragged row dimension.");
            }
            RMSNorm::validateNormalizedShapeForInput(trailingDims, _normalizedShape);
        }
        if (!_raggedEpilogueInputBindings.empty()) {
            if (_raggedFeatureInputs.size() != 1) {
                throw invalid_argument("RMSNorm ragged epilogue auxiliary inputs require exactly one feature input.");
            }
            const RaggedTensor& feature = _raggedFeatureInputs.front();
            for (const auto& [name, auxiliary] : _raggedEpilogueInputBindings) {
                if (!auxiliary.sharesPartitionWith(feature) ||
                    auxiliary.getMaxValuesPerRow() != feature.getMaxValuesPerRow() ||
                    auxiliary.getValuesDimensions() != feature.getValuesDimensions() ||
                    auxiliary.getOffsetsDataType() != feature.getOffsetsDataType()) {
                    throw invalid_argument("RMSNorm ragged epilogue input '" + name +
                                           "' must preserve the exact feature-input row partition.");
                }
            }
        }
    } else if (!_raggedEpilogueInputBindings.empty()) {
        throw invalid_argument("RMSNorm dense feature input cannot use ragged epilogue auxiliary inputs.");
    }

    for (const auto& [name, tensor] : _epilogueInputBindings) {
        RMSNorm::validateEpilogueAuxInputName(name);
        if (!tensor.isInitialized()) {
            throw invalid_argument("RMSNorm epilogue auxiliary input is not initialized.");
        }
        if (tensor.getDataType() != inputDataType) {
            throw invalid_argument("RMSNorm epilogue auxiliary input dtype must match the feature output dtype.");
        }
        if (tensor.getDimensions() != inputDims) {
            throw invalid_argument("RMSNorm epilogue auxiliary input dimensions must match the feature output dimensions.");
        }
    }
}

shared_ptr<ThorImplementation::Layer> RMSNorm::stamp(ThorImplementation::TensorPlacement placement,
                                                     shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     const bool inferenceOnly) const {
    (void)drivingApiLayer;
    THOR_THROW_IF_FALSE(initialized);
    if (!raggedFeatureInputs.empty()) {
        THOR_THROW_IF_FALSE(!inputPortIndicesForTensor(connectingApiTensor).empty());
    } else {
        THOR_THROW_IF_FALSE(outputTensorFromInputTensor.find(connectingApiTensor) != outputTensorFromInputTensor.end());
    }

    vector<shared_ptr<ThorImplementation::PhysicalParameter>> physicalParameters;
    for (const auto& parameter : getParameters()) {
        THOR_THROW_IF_FALSE(parameter != nullptr);
        physicalParameters.push_back(parameter->stamp());
    }

    const uint64_t hidden = RMSNorm::checkedFeatureCount(normalizedShape, "normalizedShape");
    std::vector<std::string> inputNames = {"feature_input"};
    std::vector<std::string> auxNames = epilogueAuxInputNames();

    // A ragged RMSNorm API layer has one physical implementation shared by all of
    // its values/offsets edges. Stamping may begin from either edge, so do not infer
    // whether the physical layer is ragged from the particular tensor that happened
    // to arrive first. Doing so would decode an offsets connection (port 1) as
    // application 1 on a one-input dense CustomLayer.
    const RaggedTensor* raggedTemplate = raggedFeatureInputs.empty() ? nullptr : &raggedFeatureInputs.front();
    // HOST_EXTENT may drive the partition port through the original packed-values
    // fanout, whose trailing dimensions can differ after an upstream projection.
    const bool drivingPartitionPort =
        raggedTemplate != nullptr && connectingApiTensor == raggedTemplate->getOffsets();
    const std::optional<ThorImplementation::RaggedTensorDescriptor> physicalRagged =
        raggedTemplate == nullptr ? std::nullopt
        : std::optional<ThorImplementation::RaggedTensorDescriptor>(
              SegmentedPrimitivePlacementDetail::physicalRaggedDescriptorForStamp(
                  *raggedTemplate, drivingLayer, "RMSNorm", drivingPartitionPort));
    const std::optional<uint64_t> packedRowCapacity =
        physicalRagged.has_value() ? std::optional<uint64_t>(physicalRagged->getMaxTotalValues()) : std::nullopt;
    if (physicalRagged.has_value()) {
        const uint64_t b = physicalRagged->getBatchSize();
        const uint64_t m = raggedTemplate->getMaxValuesPerRow();
        if (b == 0 || b > numeric_limits<uint32_t>::max() ||
            m > numeric_limits<uint64_t>::max() / b ||
            physicalRagged->getMaxTotalValues() != b * m ||
            physicalRagged->getValuesDescriptor().getDataType() != raggedTemplate->getValuesDataType()) {
            throw runtime_error("RMSNorm placement has invalid physical capacity or values dtype.");
        }
    }
    const std::optional<std::string> rowPartitionInputName =
        raggedTemplate == nullptr
            ? std::nullopt
            : std::optional<std::string>(ThorImplementation::RaggedRMSNorm::ROW_PARTITION_INPUT_NAME);
    if (rowPartitionInputName.has_value()) {
        inputNames.push_back(rowPartitionInputName.value());
    }
    inputNames.insert(inputNames.end(), auxNames.begin(), auxNames.end());

    ThorImplementation::DynamicExpression expression = buildRmsNormExpression(
        placement,
        normalizedShape,
        hidden,
        epsilon,
        parameterDataType,
        epilogue,
        auxNames,
        inferenceOnly,
        packedRowCapacity,
        rowPartitionInputName,
        physicalRagged.has_value()
            ? std::optional<ThorImplementation::RowPartitionDescriptor>(physicalRagged->getRowPartition())
            : std::nullopt);

    shared_ptr<ThorImplementation::CustomLayer> physicalRmsNorm;
    if (raggedTemplate != nullptr) {
        physicalRmsNorm = make_shared<ThorImplementation::RaggedRMSNorm>(
            std::move(expression),
            inputNames,
            std::vector<std::string>{"feature_output"},
            placement,
            physicalParameters,
            inferenceOnly,
            getId(),
            static_cast<uint32_t>(auxNames.size()));
    } else {
        physicalRmsNorm = make_shared<ThorImplementation::CustomLayer>(
            std::move(expression),
            inputNames,
            std::vector<std::string>{"feature_output"},
            placement,
            physicalParameters,
            inferenceOnly,
            getId());
    }
    physicalRmsNorm->setLayerName(getLayerType());
    return physicalRmsNorm;
}

json RMSNorm::architectureJson() const {
    json j;
    j["factory"] = Layer::Factory::Learning.value();
    // Schema versions describe layer features, never whether the logical
    // ragged model originated before or after the batch-geometry correction.
    j["version"] = raggedEpilogueInputBindings.empty() ? getLayerVersion() : "1.1.0";
    j["layer_type"] = "rms_norm";
    j["layer_name"] = string("layer") + to_string(getId());
    j["normalized_shape"] = normalizedShape;
    j["epsilon"] = epsilon;
    j["parameter_data_type"] = parameterDataType;
    j["use_ragged"] = !raggedFeatureInputs.empty();
    if (!raggedFeatureInputs.empty()) {
        json raggedInputsJson = json::array();
        json raggedOutputsJson = json::array();
        for (const RaggedTensor& input : raggedFeatureInputs)
            raggedInputsJson.push_back(SegmentedPrimitiveDetail::architectureJsonForLayerRaggedReference(input));
        for (const RaggedTensor& output : raggedFeatureOutputs)
            raggedOutputsJson.push_back(SegmentedPrimitiveDetail::architectureJsonForLayerRaggedReference(output));
        j["ragged_inputs"] = std::move(raggedInputsJson);
        j["ragged_outputs"] = std::move(raggedOutputsJson);
    }
    if (epilogue.has_value()) {
        if (!serializableEpilogue.has_value())
            serializableEpilogue = makeEpilogueDefinition(epilogue.value(), epilogueAuxInputNames());
        j["epilogue"] = serializableEpilogue.value().architectureJson();
    } else {
        j["epilogue"] = nullptr;
    }

    json inputs = json::array();
    for (uint32_t i = 0; i < featureInputs.size(); ++i)
        inputs.push_back(featureInputs[i].architectureJson());
    j["inputs"] = inputs;

    json epilogueInputs = json::array();
    for (uint32_t i = 0; i < epilogueInputBindings.size(); ++i) {
        const auto& [name, tensor] = epilogueInputBindings[i];
        json binding{{"name", name}, {"tensor", tensor.architectureJson()}};
        if (!raggedEpilogueInputBindings.empty()) {
            THOR_THROW_IF_FALSE(i < raggedEpilogueInputBindings.size());
            THOR_THROW_IF_FALSE(raggedEpilogueInputBindings[i].first == name);
            const RaggedTensor& auxiliary = raggedEpilogueInputBindings[i].second;
            binding["ragged_tensor"] = SegmentedPrimitiveDetail::architectureJsonForLayerRaggedReference(auxiliary);
        }
        epilogueInputs.push_back(std::move(binding));
    }
    j["epilogue_inputs"] = epilogueInputs;

    json outputs = json::array();
    for (uint32_t i = 0; i < featureOutputs.size(); ++i)
        outputs.push_back(featureOutputs[i].architectureJson());
    j["outputs"] = outputs;

    j["parameters"] = getParametersArchitectureJson()["parameters"];
    return j;
}

json RMSNorm::serialize(thor_file::TarWriter& archiveWriter,
                        Stream stream,
                        bool saveOptimizerState,
                        ThorImplementation::StampedNetwork& stampedNetwork) const {
    json j = architectureJson();
    Parameterizable::serializeParameters(j["parameters"], archiveWriter, stream, saveOptimizerState, stampedNetwork, "layer" + to_string(getId()));
    return j;
}

void RMSNorm::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j, Network* network) {
    const string serializedVersion = j.at("version").get<string>();
    if (serializedVersion != "1.0.0" && serializedVersion != "1.1.0" &&
        serializedVersion != "1.2.0" && serializedVersion != "1.3.0" && serializedVersion != "1.4.0")
        throw runtime_error("Unsupported version in RMSNorm::deserialize: " + serializedVersion);
    if (j.at("layer_type").get<string>() != "rms_norm")
        throw runtime_error("Layer type mismatch in RMSNorm::deserialize: " + j.at("layer_type").get<string>());
    // The former 1.2.0/1.3.0/1.4.0 layer versions describe historical
    // reference grammars, not alternate placement or execution modes.
    const bool archivedRaggedBasic = serializedVersion == "1.2.0";
    const bool archivedRaggedEpilogue = serializedVersion == "1.3.0";
    const bool archivedRaggedAuxiliary = serializedVersion == "1.4.0";
    const bool archivedCanonicalVersion =
        archivedRaggedBasic || archivedRaggedEpilogue || archivedRaggedAuxiliary;
    const bool canonicalRaggedReferences =
        j.value("use_ragged", false) && j.contains("ragged_inputs") &&
        j.at("ragged_inputs").is_array() && !j.at("ragged_inputs").empty() &&
        SegmentedPrimitiveDetail::layerRaggedReferenceGrammar(j.at("ragged_inputs").at(0), "RMSNorm") ==
            SegmentedPrimitiveDetail::LayerRaggedReferenceGrammar::CANONICAL_LOGICAL;
    if (archivedCanonicalVersion && !canonicalRaggedReferences)
        throw runtime_error("RMSNorm archived canonical layer version requires canonical ragged references.");
    if (canonicalRaggedReferences &&
        (!j.is_object() || j.size() != 15 || !j.at("use_ragged").get<bool>() ||
         !j.at("ragged_inputs").is_array() || j.at("ragged_inputs").size() != 1 ||
         !j.at("ragged_outputs").is_array() || j.at("ragged_outputs").size() != 1 ||
         !j.at("inputs").is_array() || j.at("inputs").size() != 1 ||
         !j.at("outputs").is_array() || j.at("outputs").size() != 1 ||
         !j.at("epilogue_inputs").is_array() || j.at("epilogue_inputs").size() > 1 ||
         (!j.at("epilogue_inputs").empty() && !j.at("epilogue").is_object()) ||
         (!j.at("epilogue").is_null() && !j.at("epilogue").is_object()) ||
         (archivedRaggedAuxiliary ? j.at("epilogue_inputs").size() != 1 :
          ((archivedRaggedBasic || archivedRaggedEpilogue) && !j.at("epilogue_inputs").empty())) ||
         (archivedRaggedBasic && !j.at("epilogue").is_null()) ||
         ((archivedRaggedEpilogue || archivedRaggedAuxiliary) && !j.at("epilogue").is_object()))) {
        throw runtime_error("RMSNorm canonical ragged reference schema has invalid epilogue or application inventory.");
    }

    std::vector<std::pair<std::string, Tensor>> epilogueInputBindings;
    std::vector<std::pair<std::string, RaggedTensor>> raggedEpilogueInputBindings;
    if (j.contains("epilogue_inputs")) {
        for (const json& epilogueInputJson : j.at("epilogue_inputs")) {
            if (canonicalRaggedReferences && (!epilogueInputJson.is_object() || epilogueInputJson.size() != 3 ||
                                     !epilogueInputJson.contains("tensor") ||
                                     !epilogueInputJson.contains("ragged_tensor"))) {
                throw runtime_error("RMSNorm canonical auxiliary binding has invalid shape.");
            }
            std::string inputName = epilogueInputJson.at("name").get<std::string>();
            validateEpilogueAuxInputName(inputName);
            uint64_t originalTensorId = epilogueInputJson.at("tensor").at("id").get<uint64_t>();
            Tensor values = network->getApiTensorByOriginalId(originalTensorId);
            if (canonicalRaggedReferences) {
                validateCanonicalRmsTensorReference(epilogueInputJson.at("tensor"), values);
                if (!epilogueInputBindings.empty())
                    throw runtime_error("RMSNorm canonical auxiliary input name is duplicated.");
            }
            epilogueInputBindings.emplace_back(inputName, values);
            if (epilogueInputJson.contains("ragged_tensor")) {
                const json& raggedJson = epilogueInputJson.at("ragged_tensor");
                if (raggedJson.at("values").at("id").get<uint64_t>() != originalTensorId) {
                    throw runtime_error("RMSNorm serialized ragged epilogue input values metadata is inconsistent.");
                }
                // The graph owns semantic M and partition identity for either archive grammar.
                RaggedTensor ragged = SegmentedPrimitiveDetail::reconstructInput(
                    raggedJson, network, "RMSNorm auxiliary");
                if (canonicalRaggedReferences)
                    validateCanonicalRmsRaggedReference(raggedJson, ragged);
                if (ragged.getValues().getOriginalId() != values.getOriginalId())
                    throw runtime_error("RMSNorm auxiliary values identity does not match the graph.");
                raggedEpilogueInputBindings.emplace_back(inputName, ragged);
            }
        }
    }
    std::vector<std::string> auxInputNames;
    auxInputNames.reserve(epilogueInputBindings.size());
    for (const auto& [name, tensor] : epilogueInputBindings) {
        (void)tensor;
        auxInputNames.push_back(name);
    }

    std::optional<ThorImplementation::Expression> epilogue = std::nullopt;
    if (j.contains("epilogue") && !j.at("epilogue").is_null()) {
        ThorImplementation::ExpressionDefinition epilogueDefinition =
            ThorImplementation::ExpressionDefinition::deserialize(j.at("epilogue"));
        epilogue = epilogueExpressionFromDefinition(epilogueDefinition, auxInputNames);
    } else if (!epilogueInputBindings.empty()) {
        throw runtime_error("RMSNorm serialized epilogue_inputs require a non-null epilogue expression.");
    // Backward compatibility for archives from the old fused-activation API:
    // translate the legacy field into the canonical expression representation.
    } else if (j.contains("fused_activation") &&
               ThorImplementation::cudnnRmsNormFusedActivationFromString(j.at("fused_activation").get<string>()) ==
                   ThorImplementation::CudnnRmsNormFusedActivation::SWISH) {
        Swish swish;
        epilogue = swish.toExpression(RMSNorm::epilogueInput());
    }

    if (!raggedEpilogueInputBindings.empty() &&
        serializedVersion != "1.1.0" && !archivedRaggedAuxiliary) {
        throw runtime_error("RMSNorm serialized ragged epilogue inputs require version 1.1.0 or 1.4.0.");
    }

    if (archivedRaggedEpilogue && (!epilogue.has_value() || !auxInputNames.empty())) {
        throw runtime_error("RMSNorm archived 1.3.0 requires an epilogue without auxiliary inputs.");
    }
    if (archivedRaggedAuxiliary && (!epilogue.has_value() || auxInputNames.size() != 1 ||
                                    raggedEpilogueInputBindings.size() != 1)) {
        throw runtime_error("RMSNorm archived 1.4.0 requires one ragged expression auxiliary.");
    }
    RMSNorm layer(epilogue, epilogueInputBindings, raggedEpilogueInputBindings);
    layer.normalizedShape = j.at("normalized_shape").get<vector<uint64_t>>();
    layer.epsilon = j.at("epsilon").get<double>();
    layer.parameterDataType = j.at("parameter_data_type").get<DataType>();
    if (canonicalRaggedReferences && (!(layer.epsilon > 0.0) || !std::isfinite(layer.epsilon) ||
                    layer.parameterDataType != DataType::FP32 || layer.normalizedShape.empty())) {
        throw runtime_error("RMSNorm canonical normalization settings are invalid.");
    }

    for (const json& inputJson : j.at("inputs")) {
        const uint64_t originalTensorId = inputJson.at("id").get<uint64_t>();
        layer.featureInputs.push_back(network->getApiTensorByOriginalId(originalTensorId));
    }
    for (size_t i = 0; i < j.at("outputs").size(); ++i) {
        const json& outputJson = j.at("outputs").at(i);
        if (j.value("use_ragged", false)) {
            const RaggedTensor logicalInput = SegmentedPrimitiveDetail::reconstructInput(
                j.at("ragged_inputs").at(i), network, "RMSNorm");
            layer.featureOutputs.push_back(SegmentedPrimitiveDetail::reconstructPreservedOutputValues(
                outputJson, j.at("ragged_outputs").at(i), logicalInput, "RMSNorm"));
        } else {
            layer.featureOutputs.push_back(Tensor::deserialize(outputJson, archiveReader.get()));
        }
    }
    if (layer.featureInputs.size() != layer.featureOutputs.size()) {
        throw runtime_error("RMSNorm deserialize expected equal numbers of inputs and outputs.");
    }
    const bool useRagged = j.value("use_ragged", false);
    if (useRagged) {
        if (!j.contains("ragged_inputs") || !j.contains("ragged_outputs") ||
            j.at("ragged_inputs").size() != layer.featureInputs.size() ||
            j.at("ragged_outputs").size() != layer.featureOutputs.size()) {
            throw runtime_error("RMSNorm serialized ragged metadata does not match its input/output arity.");
        }
        for (uint32_t i = 0; i < layer.featureInputs.size(); ++i) {
            const json& raggedInputJson = j.at("ragged_inputs").at(i);
            RaggedTensor raggedInput = SegmentedPrimitiveDetail::reconstructInput(
                raggedInputJson, network, "RMSNorm");
            const RaggedTensor raggedOutput = raggedInput.withValues(layer.featureOutputs[i]);
            if (canonicalRaggedReferences) {
                validateCanonicalRmsTensorReference(j.at("inputs").at(i), layer.featureInputs[i]);
                validateCanonicalRmsTensorReference(j.at("outputs").at(i), layer.featureOutputs[i]);
                validateCanonicalRmsRaggedReference(raggedInputJson, raggedInput);
                validateCanonicalRmsRaggedReference(j.at("ragged_outputs").at(i), raggedOutput);
            }
            SegmentedPrimitiveDetail::validateSerializedPreservedPartition(
                j.at("ragged_outputs").at(i), raggedInputJson, raggedInput, "RMSNorm");
            if (raggedInput.getValues().getOriginalId() != layer.featureInputs[i].getOriginalId() ||
                raggedOutput.getValues().getOriginalId() == raggedInput.getValues().getOriginalId() ||
                raggedInput.getTrailingDimensions().empty() ||
                raggedInput.getValuesDataType() != layer.featureInputs[i].getDataType() ||
                !RMSNorm::isRMSNormInputDataType(raggedInput.getValuesDataType()) ||
                raggedOutput.getValuesDataType() != raggedInput.getValuesDataType() ||
                raggedOutput.getTrailingDimensions() != raggedInput.getTrailingDimensions() ||
                layer.normalizedShape.size() > raggedInput.getTrailingDimensions().size()) {
                throw runtime_error("RMSNorm reconstructed tensors violate normalization semantics.");
            }
            RMSNorm::validateNormalizedShapeForInput(raggedInput.getTrailingDimensions(), layer.normalizedShape);
            layer.raggedFeatureInputs.push_back(raggedInput);
            layer.raggedFeatureOutputs.push_back(raggedOutput);
        }
    }
    if (useRagged) {
        if (layer.epilogueInputBindings.size() != layer.raggedEpilogueInputBindings.size()) {
            throw runtime_error("RMSNorm serialized ragged epilogue auxiliary inputs must carry ragged metadata.");
        }
        if (!layer.raggedEpilogueInputBindings.empty()) {
            if (serializedVersion != "1.1.0" && !archivedRaggedAuxiliary) {
                throw runtime_error("RMSNorm serialized ragged epilogue inputs require version 1.1.0 or 1.4.0.");
            }
            if (layer.raggedFeatureInputs.size() != 1) {
                throw runtime_error("RMSNorm serialized ragged epilogue inputs require exactly one feature input.");
            }
            const RaggedTensor& feature = layer.raggedFeatureInputs.front();
            for (const auto& [name, auxiliary] : layer.raggedEpilogueInputBindings) {
                const bool sameMaxValuesPerRow =
                    auxiliary.hasMaxValuesPerRow() == feature.hasMaxValuesPerRow() &&
                    (!feature.hasMaxValuesPerRow() || auxiliary.getMaxValuesPerRow() == feature.getMaxValuesPerRow());
                if (!auxiliary.sharesPartitionWith(feature) || !sameMaxValuesPerRow ||
                    auxiliary.getValuesDataType() != feature.getValuesDataType() ||
                    auxiliary.getTrailingDimensions() != feature.getTrailingDimensions()) {
                    throw runtime_error("RMSNorm serialized ragged epilogue input '" + name +
                                        "' does not preserve the feature row partition.");
                }
            }
        }
    } else if (!layer.raggedEpilogueInputBindings.empty()) {
        throw runtime_error("RMSNorm dense serialized epilogue inputs cannot contain ragged metadata.");
    }
    if (epilogue.has_value() && !layer.featureInputs.empty()) {
        LayerEpilogue::validateForFoldingLayer(makeEpilogueDefinition(epilogue.value(), auxInputNames),
                                               useRagged,
                                               LayerEpilogue::withBuildCheckBatch(layer.featureInputs.front().getDimensions()),
                                               "RMSNorm");
    }
    for (uint32_t i = 0; i < layer.featureInputs.size(); ++i) {
        layer.outputTensorFromInputTensor[layer.featureInputs[i]] = layer.featureOutputs[i];
        layer.inputTensorFromOutputTensor[layer.featureOutputs[i]] = layer.featureInputs[i];
    }
    if (!layer.epilogueInputBindings.empty()) {
        if (layer.featureOutputs.size() != 1) {
            throw runtime_error("RMSNorm serialized epilogue_inputs require exactly one primary feature output.");
        }
        for (const auto& [name, tensor] : layer.epilogueInputBindings) {
            (void)name;
            if (tensor.getDataType() != layer.featureOutputs[0].getDataType()) {
                throw runtime_error("RMSNorm serialized epilogue input dtype does not match the feature output dtype.");
            }
            if (tensor.getDimensions() != layer.featureOutputs[0].getDimensions()) {
                throw runtime_error("RMSNorm serialized epilogue input shape does not match the feature output shape.");
            }
            layer.outputTensorFromInputTensor[tensor] = layer.featureOutputs[0];
        }
    }

    if (j.contains("parameters")) {
        const json& parametersJson = j.at("parameters");
        if (!parametersJson.is_object()) {
            throw runtime_error("RMSNorm parameters must be an object keyed by parameter name.");
        }
        if (canonicalRaggedReferences) {
            if (parametersJson.size() != 1 || !parametersJson.contains("weights"))
                throw runtime_error("RMSNorm canonical parameter inventory must contain exactly weights.");
            const json& weights = parametersJson.at("weights");
            const uint64_t hidden = RMSNorm::checkedFeatureCount(layer.normalizedShape, "normalizedShape");
            if (!weights.is_object() || weights.at("name").get<string>() != "weights")
                throw runtime_error("RMSNorm canonical weights have invalid identity.");
            if (weights.contains("storage")) {
                const json& storage = weights.at("storage");
                if (storage.at("dimensions").get<vector<uint64_t>>() != vector<uint64_t>{hidden} ||
                    storage.at("data_type").get<DataType>() != layer.parameterDataType)
                    throw runtime_error("RMSNorm canonical learned weights geometry is invalid.");
            } else if (weights.at("shape").get<vector<uint64_t>>() != vector<uint64_t>{hidden} ||
                       weights.at("dtype").get<DataType>() != layer.parameterDataType) {
                throw runtime_error("RMSNorm canonical parameter shape or dtype is invalid.");
            }
        }
        for (auto it = parametersJson.begin(); it != parametersJson.end(); ++it) {
            ParameterSpecification parameter = ParameterSpecification::deserialize(it.value(), archiveReader);
            layer.addParameter(make_shared<ParameterSpecification>(std::move(parameter)));
        }
    }
    if (!layer.hasParameter("weights")) {
        throw runtime_error("RMSNorm deserialize did not find required weights parameter.");
    }

    layer.initialized = true;
    layer.addToNetwork(network);
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::TrainableLayer::register_layer("rms_norm", &Thor::RMSNorm::deserialize);
    return true;
}();
}  // namespace
