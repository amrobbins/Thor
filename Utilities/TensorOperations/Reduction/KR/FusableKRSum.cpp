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

// The parameters that are no tensor are its scalars, of which the launch has the values.
void nameScalars(FusableKernel& kernel, FusableLaunch launch) {
    KernelStitcher::KernelSource& source = kernel.source;
    const auto is_tensor = [&](const std::string& name) {
        const auto named = [&](const KernelStitcher::KernelPort& port) { return port.name == name; };
        return std::any_of(source.inputs.begin(), source.inputs.end(), named) || std::any_of(source.outputs.begin(), source.outputs.end(), named);
    };
    for (const KernelStitcher::KernelParameter& parameter : source.parameters)
        if (!is_tensor(parameter.name)) source.scalars.push_back({parameter.type, parameter.name});
    if (source.scalars.size() != launch.scalars.size()) throw std::logic_error("Fusable KR sum: the launch has other parameters than the kernel.");
    kernel.launch = [launch = std::move(launch)](const DirectConv1dKernel&) { return launch; };
}

}  // namespace

std::string whyNoFusableKRSum(const KRSegmentShape& shape, DataType input_dtype) {
    if (!DirectConvText::isValueDType(input_dtype) && !DirectConvText::isFp8DType(input_dtype)) return "its input is not FP32, FP16, BF16 or FP8";
    if (shape.family() == KRFamily::Pack) return "a thread of it takes several short rows";
    const uint32_t bytes = DirectConvText::elementBytes(input_dtype);
    if (shape.rows == 0 || shape.row_bytes == 0 || shape.row_bytes % bytes != 0 || (shape.staged() && shape.chunk_bytes % bytes != 0)) return "its rows or chunks are not whole elements";
    return {};
}

uint64_t fusableKRSumValues(const KRSegmentShape& shape) { return shape.segments(); }

uint64_t fusableKRSumBlocks(const KRSegmentShape& shape) {
    switch (shape.family()) {
        case KRFamily::Split: return shape.segments();
        case KRFamily::Block: return shape.rows;
        case KRFamily::Group: return ceilDiv(shape.rows * shape.group_lanes, KR_THREADS);
        case KRFamily::Pack: break;
    }
    return 0;
}

std::vector<KRSegmentShape> fusedKRSumShapes(const KRSegmentShape& selected, uint32_t multiprocessors) {
    std::vector<KRSegmentShape> shapes = {selected};
    const uint64_t most_blocks = 32 * static_cast<uint64_t>(multiprocessors);
    const auto offer = [&](const KRSegmentShape& shape) {
        if (shapes.size() >= 4 || !fp8KRSegmentShapeLegal(shape) || fusableKRSumBlocks(shape) > most_blocks ||
            fusableKRSumBlocks(shape) <= fusableKRSumBlocks(shapes.back()))
            return false;
        shapes.push_back(shape);
        return true;
    };
    KRSegmentShape shape = selected;
    switch (selected.family()) {
        case KRFamily::Split:
            // Chunks halved. A Split stays one: its partials and finish are its fused kernel's target either way.
            for (int halving = 0; halving < 3; ++halving) {
                shape.chunk_bytes /= 2;
                if (!offer(shape)) break;
            }
            break;
        case KRFamily::Group: {
            // A Block alone, untimed, where the reducer itself times one first (krBlockFirst), however many blocks that is.
            // Its own choice between lanes and a Block differs from one process to the next (they tie for the sum alone);
            // fused with a loss the Block is as fast or faster in every case measured: at 4096 x 4096 in FP8 20.8 us a
            // batch against 26.6 for 32 lanes (BCE); at 8192 x 8192, the predictions written just before as in a network,
            // 116 against 128 (MSE FP8) and 119 against 133 (BCE FP8) for 16 lanes, BF16 within 2 us. A contest of the two
            // there chose the lanes, 10 % faster on its own operands, where the network's step was 7 to 11 % slower: its one
            // launch on a just-written L2 does not pay for the write-back a steady run does (Thor_Reducer_Fusion_Log8,
            // sections 10, 23 and 24).
            KRSegmentShape block = selected;
            block.group_lanes = KR_THREADS;
            if (krBlockFirst(block.rows, block.row_bytes, multiprocessors) && fp8KRSegmentShapeLegal(block)) return {block};
            // Else lanes a row doubled, to a warp's: more threads to a row, and so more blocks. Not a Split, whose partials
            // would be another target.
            while (shape.group_lanes < 32) {
                shape.group_lanes *= 2;
                if (!offer(shape)) break;
            }
            break;
        }
        case KRFamily::Block:
        case KRFamily::Pack:
            break;
    }
    return shapes;
}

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
    source.outputs = {{family == KRFamily::Split ? "partials" : "output", sums, DataType::FP32, family == KRFamily::Split ? PortAccess::Other : PortAccess::Elementwise, fusableKRSumValues(shape)}};
    source.output_slot = family == KRFamily::Split ? 0 : 1;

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
    nameScalars(kernel, std::move(launch));
    return kernel;
}

FusableKernel fusableKRFinish(const KRSegmentShape& shape, const std::string& partials, const std::string& sums, float output_scale) {
    if (shape.family() != KRFamily::Split || shape.rows == 0) throw std::invalid_argument("Fusable KR sum: only a Split has a finish.");
    FusableKernel kernel;
    kernel.source = annotatedKernel(thor::krvalue::kHeaderSource, "krValueFinishKernel", {"0"});
    KernelStitcher::KernelSource& source = kernel.source;
    source.label = "sum_finish";
    source.block_threads = KR_THREADS;
    source.inputs = {{"partials", partials, DataType::FP32, PortAccess::Other, shape.segments()}};
    source.outputs = {{"output", sums, DataType::FP32, PortAccess::Elementwise, shape.rows}};
    source.output_slot = 1;

    FusableLaunch launch;
    launch.blocks = std::min<uint64_t>(shape.rows, kMaxBlocks);  // a row each
    // rows, chunks, no fold, the output's dtype and finalizer (FP32, none), the scale
    launch.scalars = {static_cast<unsigned long long>(shape.rows), static_cast<unsigned long long>(shape.chunks()), 0U, 0U, 0U, output_scale};
    nameScalars(kernel, std::move(launch));
    return kernel;
}

}  // namespace ThorImplementation::ReductionInternal::KR
