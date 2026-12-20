#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TensorOperations/Ragged/RuntimeExtent.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation {

inline constexpr RaggedPartitionRequirement kRaggedEmbeddingPartitionRequirement =
    RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT;

struct PreparedEmbeddingForward;

// The value dtypes a lookup's table and an epilogue's inputs may have.
[[nodiscard]] inline bool isEmbeddingEpilogueInputDType(DataType dtype) {
    return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32;
}

struct EmbeddingForwardEpilogue {
    // C++ scalar expression evaluated per output element, in FP32: `v` is the gathered embedding value as a float, an
    // extra tensor input i is read as `static_cast<float>(arg<i>[THOR_EMBEDDING_ARG<i>_INDEX])`, and the result is
    // rounded once to the output dtype. The output index is `linear`.
    std::string expression;
    // Each extra input's storage dtype (FP16, BF16 or FP32) and dims. An input broadcasts to the output numpy-style
    // (right-aligned, size-1 axes repeat); THOR_EMBEDDING_ARG<i>_INDEX is its element for output element `linear`.
    // Empty dims: the output's.
    std::vector<DataType> extra_input_dtypes;
    std::vector<std::vector<uint64_t>> extra_input_dims;
    // Filled by prepareEmbeddingForward from the output's dims: the THOR_EMBEDDING_ARG<i>_INDEX definitions.
    std::string argument_index_definitions;

    [[nodiscard]] bool enabled() const { return !expression.empty(); }
};

std::shared_ptr<PreparedEmbeddingForward> prepareEmbeddingForward(const Tensor& indices,
                                                                 const Tensor& weights,
                                                                 const Tensor& output,
                                                                 std::optional<uint64_t> paddingIndex,
                                                                 const EmbeddingForwardEpilogue& epilogue = {});

// With an epilogue the output is the lookup ([indices..., embedding_dim]) broadcast with the epilogue's inputs: equal to
// the lookup, or larger where an input has an axis the lookup repeats along.
//
// Ragged Embedding uses the row partition's authoritative active-value scalar
// to bound lookup work.  The physical indices/output allocations still have
// their placement-time packed capacity; values beyond activeValueCount are
// undefined and must never be read or written by the logical operation.
std::shared_ptr<PreparedEmbeddingForward> prepareEmbeddingForwardRagged(const Tensor& indices,
                                                                       const Tensor& weights,
                                                                       const Tensor& output,
                                                                       std::optional<uint64_t> paddingIndex,
                                                                       const RaggedRuntimeExtent& runtimeExtent,
                                                                       const EmbeddingForwardEpilogue& epilogue = {});

// What a prepared lookup launches, for diagnostics (the fused-kernel census). path names the kernel: tiny_g<group>,
// exact_e<elements per lane>, row_packets (the packet is the launch's), row_packets_epilogue_p<packet bytes>,
// elementwise_epilogue; tiny and exact add _epilogue when they carry one. The attributes are a generated kernel's.
struct EmbeddingForwardLaunchReport {
    std::string path;
    uint32_t grid_x = 0;
    uint32_t block_x = 0;
    uint32_t elements_per_lane = 0;
    uint32_t packet_bytes = 0;
    bool generated = false;
    bool epilogue = false;
    int registers_per_thread = 0;
    int local_bytes_per_thread = 0;
    int static_shared_bytes = 0;
};

[[nodiscard]] EmbeddingForwardLaunchReport describePreparedEmbeddingForward(const PreparedEmbeddingForward& prepared);

void launchPreparedEmbeddingForward(const PreparedEmbeddingForward& prepared,
                                    const Tensor& indices,
                                    const Tensor& weights,
                                    Tensor& output,
                                    Stream stream,
                                    const std::vector<Tensor>& epilogue_inputs = {});

void launchEmbeddingForward(const Tensor& indices,
                            const Tensor& weights,
                            Tensor& output,
                            std::optional<uint64_t> paddingIndex,
                            Stream stream);



}  // namespace ThorImplementation
