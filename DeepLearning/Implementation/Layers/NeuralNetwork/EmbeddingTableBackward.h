#pragma once

// The embedding backward for one trainable table: the lookup's gradient rows reduced by index, and the optimizer's
// update applied to the table rows that were hit, fused, as one CUDA graph on the gradient-update stream
// (Utilities/TensorOperations/Embedding/EmbeddingSparseGradient.h). No dense [vocabulary_size, embedding_dim] gradient
// is built. This is the Embedding layer's backward, and where an expression's EMBEDDING_LOOKUP sends its table's
// gradient (AutoDiff.h, EmbeddingTableGradientRoute).

#include "DeepLearning/Implementation/Layers/Optimizers/Optimizer.h"
#include "DeepLearning/Implementation/Layers/Optimizers/SparseRowGradient.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/CudaDriver/CudaGraph.h"
#include "Utilities/TensorOperations/Embedding/EmbeddingSparseGradient.h"
#include "Utilities/TensorOperations/Ragged/RuntimeExtent.h"

#include <cstdint>
#include <memory>
#include <optional>

namespace ThorImplementation {

class EmbeddingTableBackward {
   public:
    // Compiles the backward and captures its graph on gradientUpdateStream.
    //   indices:        the lookup's indices
    //   lookupGradient: the gradient of the lookup's output, [indices..., embeddingDim]
    //   table:          the table's storage, [vocabularySize, embeddingDim], which the optimizer updates in place
    //   optimizer:      the table's; it must support fused sparse-row updates (refused by name otherwise). Its sparse
    //                   rows are compiled here, or taken as they are when an earlier backward of this table compiled
    //                   them (a layer that recompiles builds the backward again)
    //   raggedRuntimeExtent: a ragged lookup's active extent (only the active values' rows are read), else null
    EmbeddingTableBackward(const Tensor& indices,
                           const Tensor& lookupGradient,
                           const Tensor& table,
                           std::shared_ptr<Optimizer> optimizer,
                           uint64_t vocabularySize,
                           uint64_t embeddingDim,
                           std::optional<uint64_t> paddingIndex,
                           Stream& gradientUpdateStream,
                           const RaggedRuntimeExtent* raggedRuntimeExtent = nullptr);

    EmbeddingTableBackward(const EmbeddingTableBackward&) = delete;
    EmbeddingTableBackward& operator=(const EmbeddingTableBackward&) = delete;

    // Launches the graph on gradientUpdateStream, with the optimizer's runtime scalars for batchSize. The caller makes
    // the stream wait for the lookup's gradient first.
    void launch(uint32_t batchSize, Stream& gradientUpdateStream);

   private:
    std::shared_ptr<Optimizer> optimizer;
    std::optional<SparseRowGradient> sparseGradient;
    std::shared_ptr<PreparedEmbeddingSparseGradient> producer;
    std::optional<CapturedEmbeddingSparseGradient> capturedGraph;
    std::optional<CudaGraphExecutable> graphExecutable;
};

// The logical bytes of one table's backward: the lookup's gradient and its indices read, and the table gradient's
// selected rows written (embeddingDim elements in the table's dtype for each index). The sparse row ids are
// representation metadata, not counted. The Embedding layer and a CustomLayer's table count their backward with this
// (Layer.h, logicalByteCountBackward), for a whole batch.
[[nodiscard]] uint64_t embeddingTableBackwardLogicalBytes(const Tensor& indices,
                                                          const Tensor& lookupGradient,
                                                          DataType tableDType,
                                                          uint64_t embeddingDim);

}  // namespace ThorImplementation
