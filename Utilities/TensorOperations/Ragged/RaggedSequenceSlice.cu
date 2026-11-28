#include "Utilities/TensorOperations/Ragged/RaggedSequenceSlice.h"

#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/Ragged/RaggedSpanCopy.cuh"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ThorImplementation {
namespace {

// The sequence-axis slice moves, for every row b of the batch, one run of packed values: the window [start, start +
// length) of the row, clipped to it. The forward copies the window of input row b to output values [outOffsets[b], ...);
// the backward writes the whole of input-gradient row b once: zeros before and after the window, the window's output
// gradient inside it. Both are span copies (RaggedSpanCopy.cuh), a span a batch row, from the device offsets (two input
// offsets and one output offset, loaded together), so nothing is read on the host.

struct SliceOffsets {
    const void* inputOffsets;
    const void* outputOffsets;
    uint64_t start;
    uint64_t length;
    bool offsets64;
};

// Row b: where it begins in the input, its length, where its window goes in the output, and the window's values
// (the slice clipped to the row).
struct SliceRow {
    uint64_t inputBegin;
    uint64_t rowValues;
    uint64_t outputBegin;
    uint64_t skipped;  // values of the row before the window: min(start, rowValues)
    uint64_t windowValues;
};

__device__ __forceinline__ SliceRow loadSliceRow(const SliceOffsets& o, uint64_t b) {
    const uint64_t inputBegin = RaggedSpanCopy::loadOffset(o.inputOffsets, o.offsets64, b);
    const uint64_t inputEnd = RaggedSpanCopy::loadOffset(o.inputOffsets, o.offsets64, b + 1);
    const uint64_t outputBegin = RaggedSpanCopy::loadOffset(o.outputOffsets, o.offsets64, b);
    const uint64_t rowValues = inputEnd - inputBegin;
    const uint64_t skipped = rowValues < o.start ? rowValues : o.start;
    const uint64_t available = rowValues - skipped;
    return SliceRow{inputBegin, rowValues, outputBegin, skipped, available < o.length ? available : o.length};
}

// Forward: the window of input row b to output [outOffsets[b], ...).
struct SliceForwardSpans {
    static constexpr bool kFills = false;
    SliceOffsets offsets;
    __device__ __forceinline__ RaggedSpanCopy::Span span(uint64_t b) const {
        const SliceRow row = loadSliceRow(offsets, b);
        return RaggedSpanCopy::Span{row.inputBegin + row.skipped, row.outputBegin, row.windowValues, 0, row.windowValues};
    }
};

// Backward: the whole of input-gradient row b, the window from the output gradient, zeros around it.
struct SliceBackwardSpans {
    static constexpr bool kFills = true;
    SliceOffsets offsets;
    __device__ __forceinline__ RaggedSpanCopy::Span span(uint64_t b) const {
        const SliceRow row = loadSliceRow(offsets, b);
        return RaggedSpanCopy::Span{row.outputBegin, row.inputBegin, row.rowValues, row.skipped, row.windowValues};
    }
};

void requireGpu(const Tensor& tensor, const char* name) {
    if (!tensor.isInitialized() || tensor.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        throw std::invalid_argument(std::string("RaggedSequenceSlice ") + name + " must be an initialized GPU tensor.");
    }
}

void requireSamePlacement(const Tensor& a, const Tensor& b, const char* what) {
    if (a.getPlacement() != b.getPlacement()) {
        throw std::invalid_argument(std::string("RaggedSequenceSlice ") + what + " must share one GPU placement.");
    }
}

void validateOffsets(const Tensor& offsets, uint64_t batchSize, const char* name) {
    requireGpu(offsets, name);
    if (!isCanonicalRowPartitionOffsetDataType(offsets.getDataType())) {
        throw std::invalid_argument(std::string("RaggedSequenceSlice ") + name + " must use UINT32 or UINT64 offsets.");
    }
    if (offsets.getDimensions() != std::vector<uint64_t>{batchSize + 1}) {
        throw std::invalid_argument(std::string("RaggedSequenceSlice ") + name + " must have shape [batch_size + 1].");
    }
}

uint64_t elementsPerValue(const Tensor& values) {
    const std::vector<uint64_t> dimensions = values.getDimensions();
    if (dimensions.empty()) throw std::invalid_argument("RaggedSequenceSlice values must have a packed leading dimension.");
    uint64_t elements = 1;
    for (uint64_t d = 1; d < dimensions.size(); ++d) {
        if (elements > std::numeric_limits<uint64_t>::max() / dimensions[d]) {
            throw std::overflow_error("RaggedSequenceSlice trailing value element count overflow.");
        }
        elements *= dimensions[d];
    }
    return elements;
}

// A value's bytes: its trailing elements x the element size.
uint64_t valueBytes(const Tensor& values) {
    const uint64_t elements = elementsPerValue(values);
    const uint64_t elementBytes = TensorDescriptor::getElementSizeInBytes(values.getDataType());
    if (elements > std::numeric_limits<uint64_t>::max() / elementBytes) {
        throw std::overflow_error("RaggedSequenceSlice value byte count overflow.");
    }
    return elements * elementBytes;
}

void validateValuesPair(const Tensor& inputValues, const Tensor& outputValues) {
    requireGpu(inputValues, "input values");
    requireGpu(outputValues, "output values");
    requireSamePlacement(inputValues, outputValues, "input/output values");
    const std::vector<uint64_t> inputDimensions = inputValues.getDimensions();
    const std::vector<uint64_t> outputDimensions = outputValues.getDimensions();
    if (inputValues.getDataType() != outputValues.getDataType() || inputDimensions.size() != outputDimensions.size() ||
        inputDimensions.empty()) {
        throw std::invalid_argument("RaggedSequenceSlice input/output values must share dtype and trailing rank.");
    }
    if (!std::equal(inputDimensions.begin() + 1, inputDimensions.end(), outputDimensions.begin() + 1)) {
        throw std::invalid_argument("RaggedSequenceSlice input/output values must share identical trailing dimensions.");
    }
}

}  // namespace

void launchRaggedSequenceSliceValues(const Tensor& input_values,
                                     const Tensor& input_offsets,
                                     const Tensor& output_offsets,
                                     Tensor& output_values,
                                     uint64_t start,
                                     uint64_t length,
                                     uint64_t batch_size,
                                     Stream& stream) {
    if (length == 0) throw std::invalid_argument("RaggedSequenceSlice length must be greater than zero.");
    validateOffsets(input_offsets, batch_size, "input offsets");
    validateOffsets(output_offsets, batch_size, "output offsets");
    requireSamePlacement(input_offsets, output_offsets, "input/output offsets");
    if (input_offsets.getDataType() != output_offsets.getDataType()) {
        throw std::invalid_argument("RaggedSequenceSlice input/output offsets must share dtype.");
    }
    validateValuesPair(input_values, output_values);
    requireSamePlacement(input_values, input_offsets, "values/offsets");

    if (batch_size == 0) return;

    ScopedGpu scopedGpu(stream.getGpuNum());
    RaggedSpanCopy::Launch<SliceForwardSpans> launch{};
    launch.spans.offsets = SliceOffsets{input_offsets.getMemPtr(), output_offsets.getMemPtr(), start, length, input_offsets.getDataType() == DataType::UINT64};
    launch.source = input_values.getMemPtr();
    launch.destination = output_values.getMemPtr();
    launch.spanCount = batch_size;
    launch.packetsPerValue = valueBytes(input_values);
    RaggedSpanCopy::launchSpanCopy(launch, output_values.getDimensions()[0], stream.getStream());
}

void launchRaggedSequenceSliceBackward(const Tensor& input_offsets,
                                       const Tensor& output_offsets,
                                       const Tensor& output_gradient,
                                       Tensor& input_gradient,
                                       uint64_t start,
                                       uint64_t length,
                                       uint64_t batch_size,
                                       Stream& stream) {
    if (length == 0) throw std::invalid_argument("RaggedSequenceSlice backward length must be greater than zero.");
    validateOffsets(input_offsets, batch_size, "input offsets");
    validateOffsets(output_offsets, batch_size, "output offsets");
    requireSamePlacement(input_offsets, output_offsets, "input/output offsets");
    if (input_offsets.getDataType() != output_offsets.getDataType()) {
        throw std::invalid_argument("RaggedSequenceSlice backward input/output offsets must share dtype.");
    }
    validateValuesPair(input_gradient, output_gradient);
    requireSamePlacement(input_gradient, input_offsets, "gradient/offsets");

    if (batch_size == 0) return;

    ScopedGpu scopedGpu(stream.getGpuNum());
    RaggedSpanCopy::Launch<SliceBackwardSpans> launch{};
    launch.spans.offsets = SliceOffsets{input_offsets.getMemPtr(), output_offsets.getMemPtr(), start, length, input_offsets.getDataType() == DataType::UINT64};
    launch.source = output_gradient.getMemPtr();
    launch.destination = input_gradient.getMemPtr();
    launch.spanCount = batch_size;
    launch.packetsPerValue = valueBytes(input_gradient);
    launch.fill = make_uint4(0, 0, 0, 0);
    RaggedSpanCopy::launchSpanCopy(launch, input_gradient.getDimensions()[0], stream.getStream());
}

}  // namespace ThorImplementation
