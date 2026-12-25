#include "Utilities/TensorOperations/Reduction/KR/FusableKRSum.h"

#include "Utilities/Expression/AnnotatedKernels.h"
#include "Utilities/Expression/DirectConvSourceText.h"
#include "Utilities/TensorOperations/Reduction/Kernels/KRValueText.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ThorImplementation::ReductionInternal::KR {
namespace {

using KernelStitcher::PortAccess;

constexpr uint64_t kMaxBlocks = 2147483647ULL;  // KR.cu's
constexpr uint32_t kWidestSlot = 4;             // elements; KRValueKernels.cuh takes 1 or an even number
constexpr uint64_t kSumBytes = 4;               // of an element, as the fused kernel counts it

uint64_t ceilDiv(uint64_t a, uint64_t b) { return a / b + (a % b != 0); }

uint32_t groupShift(const KRSegmentShape& shape) {
    uint32_t shift = 0;
    while ((1U << shift) < shape.group_lanes) ++shift;
    return shift;
}

// Slots a thread can take without one that crosses the end of a row or a chunk.
uint32_t widestSlot(uint64_t row_elements, uint64_t chunk_elements) {
    uint32_t slot = kWidestSlot;
    while (slot > 1 && (row_elements % slot != 0 || chunk_elements % slot != 0)) slot /= 2;
    return slot;
}

}  // namespace

std::string whyNoFusableKRSum(const KRSegmentShape& shape, DataType input_dtype) {
    if (!DirectConvText::isValueDType(input_dtype)) return "its input is not FP32, FP16 or BF16";
    if (shape.family() == KRFamily::Pack) return "a thread of it takes several short rows";
    const uint32_t bytes = DirectConvText::elementBytes(input_dtype);
    if (shape.rows == 0 || shape.row_bytes == 0 || shape.row_bytes % bytes != 0 || (shape.staged() && shape.chunk_bytes % bytes != 0)) return "its rows or chunks are not whole elements";
    return {};
}

uint64_t fusableKRSumValues(const KRSegmentShape& shape) { return shape.segments(); }

FusableKernel fusableKRSum(const KRSegmentShape& shape, DataType input_dtype, const std::string& input, const std::string& sums, float output_scale) {
    if (const std::string why = whyNoFusableKRSum(shape, input_dtype); !why.empty()) throw std::invalid_argument("Fusable KR sum: " + why + ".");
    const uint64_t bytes = DirectConvText::elementBytes(input_dtype), row_elements = shape.row_bytes / bytes;
    const uint64_t chunk_elements = shape.staged() ? shape.chunk_bytes / bytes : row_elements;
    const KRFamily family = shape.family();
    const char* const name = family == KRFamily::Split ? "krValueSplitKernel" : family == KRFamily::Block ? "krValueBlockKernel" : "krValueGroupKernel";

    FusableKernel kernel;
    kernel.source = annotatedKernel(thor::krvalue::kHeaderSource, name, {"float", "0", "0"});  // a sum of the values as they are
    KernelStitcher::KernelSource& source = kernel.source;
    source.label = family == KRFamily::Split ? "sum_split" : family == KRFamily::Block ? "sum_block" : "sum_group";
    source.block_threads = KR_THREADS;
    source.widest_slot = widestSlot(row_elements, chunk_elements);
    source.only_fused = input_dtype != DataType::FP32;
    source.inputs = {{"words", input, input_dtype, PortAccess::Elementwise, shape.rows * row_elements}};
    source.outputs = {{family == KRFamily::Split ? "partials" : "output", sums, DataType::FP32, PortAccess::Other, fusableKRSumValues(shape)}};

    FusableLaunch launch;
    launch.scalars = {0U, static_cast<unsigned long long>(shape.rows), static_cast<unsigned long long>(row_elements * kSumBytes)};  // head, rows, row_bytes
    switch (family) {
        case KRFamily::Split:
            launch.blocks = shape.segments();
            launch.scalars.insert(launch.scalars.end(), {static_cast<unsigned long long>(chunk_elements * kSumBytes), static_cast<unsigned long long>(shape.chunks())});
            break;
        case KRFamily::Block:
            launch.blocks = shape.rows;
            break;
        case KRFamily::Group:
            launch.blocks = ceilDiv(shape.rows, KR_THREADS >> groupShift(shape));
            launch.scalars.emplace_back(groupShift(shape));
            break;
        case KRFamily::Pack:
            break;  // refused above
    }
    launch.blocks = std::min(launch.blocks, kMaxBlocks);
    launch.scalars.emplace_back(0U);  // the fold: a sum has none
    if (family != KRFamily::Split) {
        launch.scalars.insert(launch.scalars.end(), {0U, 0U});  // the output's dtype and finalizer: FP32, none
        launch.scalars.emplace_back(output_scale);
    }
    for (const KernelStitcher::KernelParameter& parameter : source.parameters)
        if (parameter.name != "words" && parameter.name != "partials" && parameter.name != "output") source.scalars.push_back({parameter.type, parameter.name});
    if (source.scalars.size() != launch.scalars.size()) throw std::logic_error("Fusable KR sum: the launch has other parameters than the kernel.");
    kernel.launch = [launch = std::move(launch)](const DirectConv1dKernel&) { return launch; };
    return kernel;
}

}  // namespace ThorImplementation::ReductionInternal::KR
