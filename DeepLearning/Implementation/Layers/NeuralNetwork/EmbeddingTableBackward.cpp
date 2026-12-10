#include "DeepLearning/Implementation/Layers/NeuralNetwork/EmbeddingTableBackward.h"

#include "DeepLearning/Implementation/ThorError.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ThorImplementation {

EmbeddingTableBackward::EmbeddingTableBackward(const Tensor& indices,
                                               const Tensor& lookupGradient,
                                               const Tensor& table,
                                               std::shared_ptr<Optimizer> optimizer,
                                               uint64_t vocabularySize,
                                               uint64_t embeddingDim,
                                               std::optional<uint64_t> paddingIndex,
                                               Stream& gradientUpdateStream,
                                               const RaggedRuntimeExtent* raggedRuntimeExtent)
    : optimizer(std::move(optimizer)) {
    THOR_THROW_IF_FALSE(this->optimizer != nullptr);
    if (!this->optimizer->supportsSparseRowGradients()) {
        throw std::invalid_argument(
            "Embedding weights produce reduced sparse row gradients, but the attached optimizer does not support sparse row "
            "gradients. Dense-gradient fallback is intentionally forbidden.");
    }

    const uint64_t maxSparseRows = std::min<uint64_t>(indices.getTotalNumElements(), vocabularySize);
    if (!this->optimizer->supportsSparseRowUpdateFusion()) {
        throw std::invalid_argument(
            "Embedding production training requires an optimizer with fused sparse-row update support. The legacy "
            "materialized SparseRowGradient update path has been removed from Embedding.");
    }
    if (!supportsEmbeddingSparseGradientFusedSparseRowUpdate(embeddingDim)) {
        throw std::invalid_argument(
            "Embedding production training requires fused sparse-row update support for embedding_dim=" +
            std::to_string(embeddingDim) + ". The legacy materialized SparseRowGradient update path has been removed from "
            "Embedding.");
    }

    if (this->optimizer->isCompiled()) {
        // The table's backward is being built again: a CustomLayer recompiles when a parameter's training state
        // changes. The optimizer's sparse rows compile once, so take them as they are.
        sparseGradient = this->optimizer->getSparseRowGradient();
        if (!sparseGradient.has_value()) {
            throw std::invalid_argument(
                "Embedding weights produce reduced sparse row gradients, but the attached optimizer was already compiled for "
                "dense gradients.");
        }
        if (sparseGradient->capacity != maxSparseRows || sparseGradient->vocabularySize != vocabularySize ||
            sparseGradient->embeddingDim != embeddingDim) {
            throw std::invalid_argument(
                "Embedding weights' optimizer was compiled for sparse rows of a different capacity, vocabulary size or "
                "embedding dimension.");
        }
    } else {
        sparseGradient = this->optimizer->compileSparseRows(table, maxSparseRows, gradientUpdateStream);
    }
    THOR_THROW_IF_FALSE(sparseGradient.has_value());

    SparseRowOptimizerExpression updateExpression = this->optimizer->toSparseRowUpdateExpression(table, sparseGradient.value());
    if (raggedRuntimeExtent != nullptr) {
        producer = prepareEmbeddingSparseGradientWithSparseRowUpdateRagged(indices,
                                                                           lookupGradient,
                                                                           sparseGradient.value(),
                                                                           updateExpression.outputs,
                                                                           updateExpression.inputs,
                                                                           updateExpression.indexedOutputs,
                                                                           paddingIndex,
                                                                           *raggedRuntimeExtent);
    } else {
        producer = prepareEmbeddingSparseGradientWithSparseRowUpdate(indices,
                                                                     lookupGradient,
                                                                     sparseGradient.value(),
                                                                     updateExpression.outputs,
                                                                     updateExpression.inputs,
                                                                     updateExpression.indexedOutputs,
                                                                     paddingIndex);
    }

    capturedGraph.emplace(table.getPlacement().getDeviceNum());
    CudaGraphCaptureBuilder builder(gradientUpdateStream);
    capturePreparedEmbeddingSparseGradientWithSparseRowUpdateRuntimeScalarStorage(
        builder, *producer, indices, lookupGradient, sparseGradient.value(), capturedGraph.value());
    graphExecutable.emplace(
        endCaptureAndInstantiatePreparedEmbeddingSparseGradientGraph(builder, capturedGraph.value(), gradientUpdateStream));
    capturedGraph->uploadTargetNodes(gradientUpdateStream);
}

void EmbeddingTableBackward::launch(uint32_t batchSize, Stream& gradientUpdateStream) {
    THOR_THROW_IF_FALSE(sparseGradient.has_value());
    THOR_THROW_IF_FALSE(producer != nullptr);
    THOR_THROW_IF_FALSE(graphExecutable.has_value());
    THOR_THROW_IF_FALSE(capturedGraph.has_value());
    updateCapturedEmbeddingSparseGradientSparseRowUpdateRuntimeScalars(
        *producer, capturedGraph.value(), graphExecutable.value(), optimizer->sparseRowUpdateRuntimeScalars(batchSize));
    graphExecutable->launch(gradientUpdateStream);
}

uint64_t embeddingTableBackwardLogicalBytes(const Tensor& indices,
                                            const Tensor& lookupGradient,
                                            DataType tableDType,
                                            uint64_t embeddingDim) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t lookupElements = indices.getTotalNumElements();
    if (embeddingDim != 0 && lookupElements > kMax / embeddingDim) {
        throw std::runtime_error("Embedding backward selected-gradient element count overflow.");
    }
    const uint64_t selectedGradientElements = lookupElements * embeddingDim;
    const uint64_t tableElementBytes = static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(tableDType));
    if (tableElementBytes != 0 && selectedGradientElements > kMax / tableElementBytes) {
        throw std::runtime_error("Embedding backward selected-gradient byte count overflow.");
    }
    uint64_t bytes = selectedGradientElements * tableElementBytes;
    for (const uint64_t operandBytes : {lookupGradient.getArraySizeInBytes(), indices.getArraySizeInBytes()}) {
        if (operandBytes > kMax - bytes) {
            throw std::runtime_error("Embedding backward logical byte accounting overflow.");
        }
        bytes += operandBytes;
    }
    return bytes;
}

}  // namespace ThorImplementation
