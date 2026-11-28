#include "DeepLearning/Implementation/Layers/NeuralNetwork/RaggedRMSNorm.h"

#include <optional>
#include <utility>

namespace ThorImplementation {

namespace {

std::vector<bool> raggedRmsNormInputDimensionsIncludeBatch(uint32_t epilogueAuxInputCount) {
    std::vector<bool> dimensionsIncludeBatch{false, true};
    dimensionsIncludeBatch.insert(dimensionsIncludeBatch.end(), epilogueAuxInputCount, false);
    return dimensionsIncludeBatch;
}

}  // namespace

RaggedRMSNorm::RaggedRMSNorm(DynamicExpression expression,
                             std::vector<std::string> inputNames,
                             std::vector<std::string> outputNames,
                             TensorPlacement placement,
                             std::vector<std::shared_ptr<PhysicalParameter>> physicalParameters,
                             bool inferenceOnly,
                             int64_t stampedId,
                             uint32_t epilogueAuxInputCount)
    : CustomLayer(std::move(expression),
                  std::move(inputNames),
                  std::move(outputNames),
                  placement,
                  std::move(physicalParameters),
                  inferenceOnly,
                  stampedId,
                  {},
                  false,
                  false,
                  raggedRmsNormInputDimensionsIncludeBatch(epilogueAuxInputCount),
                  std::nullopt) {
    // Port 0 the values, 1 the row partition, 2+ same-partition epilogue auxiliaries.
    std::vector<uint32_t> valuesInputPorts{0};
    for (uint32_t i = 0; i < epilogueAuxInputCount; ++i) valuesInputPorts.push_back(2 + i);
    declarePackedRowsInputs(std::move(valuesInputPorts), 1);
}

}  // namespace ThorImplementation
