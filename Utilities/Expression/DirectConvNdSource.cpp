#include "Utilities/Expression/DirectConvNdSource.h"

#include "Utilities/Expression/DirectConvSourceText.h"

#include <algorithm>
#include <functional>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ThorImplementation::DirectConvNd {
using namespace DirectConvText;
namespace {

constexpr uint64_t kWarpSize = 32;
// The most rows a step takes in (the first axis' stride): their loads are written out one by one.
constexpr uint32_t kMaxWalkStride = 16;

uint64_t ceilDiv(uint64_t a, uint64_t b) { return a / b + (a % b != 0); }

uint32_t tapsOf(const ForwardSpec& spec) {
    uint64_t taps = 1;
    for (uint32_t k : spec.kernel) taps *= k;
    return static_cast<uint32_t>(taps);
}

// The taps of an axis a window kernel takes: a part's run of them where the axis is the one it is a part on
// (ForwardSpec::part_taps and part_axis), else the filter's.
uint32_t axisTapsOf(const ForwardSpec& spec, size_t axis) { return spec.part_taps != 0 && spec.part_axis == axis ? spec.part_taps : spec.kernel[axis]; }
uint32_t walkTapsOf(const ForwardSpec& spec) { return axisTapsOf(spec, 0); }
// All the taps it takes: each tap of its run with every tap of the other axes.
uint32_t windowTapsOf(const ForwardSpec& spec) {
    return spec.part_taps != 0 ? tapsOf(spec) / spec.kernel[spec.part_axis] * spec.part_taps : tapsOf(spec);
}
// The filter's taps from one tap of an axis to the next: the product of the kernel's sizes after it.
uint32_t tapStrideOf(const ForwardSpec& spec, size_t axis) {
    uint32_t stride = 1;
    for (size_t after = axis + 1; after < spec.kernel.size(); ++after) stride *= spec.kernel[after];
    return stride;
}
// The most taps an axis a filter may be cut on has: its cut_axis', or without one any axis'.
uint32_t mostTapsOfACut(const ForwardSpec& spec) {
    return spec.cut_axis.has_value() ? spec.kernel[*spec.cut_axis] : *std::max_element(spec.kernel.begin(), spec.kernel.end());
}
// Groups of several channels: a thread is one output channel with its group's input channels.
bool isGrouped(const ForwardSpec& spec) { return spec.channels_per_group != 1 || spec.outputs_per_group != 1; }
// The channels of one load of a group's inputs at a position: the most that divide the group and are a power of two
// within 16 bytes, so that a load is whole and aligned wherever the group begins.
uint32_t groupLoadElements(const ForwardSpec& spec) {
    uint32_t elements = 1;
    while (spec.channels_per_group % (elements * 2) == 0 && elements * 2 * elementBytes(spec.input_dtype) <= 16) elements *= 2;
    return elements;
}
// The outputs of the last axis the threads of a filter's kernels are wanted to take (kPartOutputs' rule; with
// groups of several channels kGroupPartOutputs'), or all `last_outputs` of the axis.
uint64_t wantedOutputs(const ForwardSpec& spec) {
    return std::min<uint64_t>(isGrouped(spec) ? kGroupPartOutputs : kPartOutputs, spec.output_size.back());
}
// A forward's part that begins its sums from the part before's, and one that leaves them to the part after.
bool readsPartial(const ForwardSpec& spec) { return spec.part_taps != 0 && spec.first_part_tap != 0; }
bool writesPartial(const ForwardSpec& spec) { return spec.part_taps != 0 && spec.first_part_tap + spec.part_taps < spec.kernel[spec.part_axis]; }

// The window kernel: the input positions of the last axis that `outputs` adjacent outputs reach, by the taps it takes.
uint64_t windowColumns(const ForwardSpec& spec, uint64_t outputs) {
    const size_t last = spec.input_size.size() - 1;
    return (outputs - 1) * spec.stride[last] + static_cast<uint64_t>(axisTapsOf(spec, last) - 1) * spec.dilation[last] + 1;
}

// The rows of the first axis a step of the window kernel reaches, first to last: of the taps it takes.
uint32_t walkRows(const ForwardSpec& spec) { return (walkTapsOf(spec) - 1) * spec.dilation[0] + 1; }

// A lattice's parts on its window: the taps they have together, and the window's middle rows and (for `outputs`
// outputs of the last axis a thread) columns one of them reads. Every row of the walk is read: at a stride of 1 a
// row is at each of the window's rows in turn.
struct LatticeReads {
    uint32_t taps = 0;
    std::vector<bool> middle, column;
    uint64_t middles = 0, columns = 0;
};
LatticeReads latticeReads(const ForwardSpec& spec, uint32_t outputs) {
    const size_t rank = spec.kernel.size();
    const uint32_t last_taps = spec.kernel[rank - 1];
    const uint32_t middle_taps = rank == 3 ? spec.kernel[1] : 1;
    LatticeReads reads;
    reads.middle.assign(middle_taps, false);
    reads.column.assign(outputs + last_taps - 1, false);
    for (const ForwardSpec::Lattice::Part& part : spec.lattice->parts) {
        reads.taps += static_cast<uint32_t>(part.window_tap.size());
        for (uint32_t tap : part.window_tap) {
            reads.middle[(tap / last_taps) % middle_taps] = true;
            for (uint32_t o = 0; o < outputs; ++o) reads.column[o + tap % last_taps] = true;
        }
    }
    reads.middles = static_cast<uint64_t>(std::count(reads.middle.begin(), reads.middle.end(), true));
    reads.columns = static_cast<uint64_t>(std::count(reads.column.begin(), reads.column.end(), true));
    return reads;
}

// The outputs a lattice part has on an axis.
uint64_t partOutputs(const ForwardSpec::Lattice& lattice, const ForwardSpec::Lattice::Part& part, size_t axis) {
    return (lattice.grid[axis] - part.offset[axis] + lattice.step[axis] - 1) / lattice.step[axis];
}

std::string axisList(const std::vector<uint32_t>& values) {
    std::string text;
    for (size_t i = 0; i < values.size(); ++i) text += (i == 0 ? "" : " x ") + std::to_string(values[i]);
    return text;
}

}  // namespace

void validate(const ForwardSpec& spec) {
    if (!isValueDType(spec.input_dtype) || !isValueDType(spec.filter_dtype) || !isValueDType(spec.output_dtype))
        throw std::invalid_argument("Direct convNd supports FP16, BF16 and FP32 values, filter and output.");
    for (DataType dtype : spec.epilogue.channel_operands) {
        if (!isValueDType(dtype)) throw std::invalid_argument("Direct convNd supports FP16, BF16 and FP32 channel operands.");
    }
    if (!spec.epilogue.value_operands.empty()) throw std::invalid_argument("Direct convNd takes no value operands.");
    if (spec.epilogue.result.empty()) throw std::invalid_argument("Direct convNd epilogue result must not be empty.");
    const size_t rank = spec.input_size.size();
    if (rank < kMinRank || rank > kMaxRank) throw std::invalid_argument("Direct convNd has 2 or 3 spatial axes.");
    if (spec.output_size.size() != rank || spec.kernel.size() != rank || spec.stride.size() != rank || spec.dilation.size() != rank ||
        spec.pre_padding.size() != rank)
        throw std::invalid_argument("Direct convNd: one size, kernel, stride, dilation and pre_padding a spatial axis.");
    if (spec.channels == 0 || spec.channels > (1ULL << 31)) throw std::invalid_argument("Direct convNd channels must be 1 ... 2^31.");
    if (spec.channels_per_group == 0 || spec.channels_per_group > kMaxGroupChannels)
        throw std::invalid_argument("Direct convNd: a group has 1 ... " + std::to_string(kMaxGroupChannels) + " input channels.");
    if (spec.outputs_per_group == 0 || spec.channels % spec.outputs_per_group != 0)
        throw std::invalid_argument("Direct convNd: outputs_per_group is at least 1 and divides the channels.");
    if (spec.channels / spec.outputs_per_group * spec.channels_per_group > (1ULL << 31))
        throw std::invalid_argument("Direct convNd input channels must be at most 2^31.");
    if (spec.filter_transposed && !isGrouped(spec))
        throw std::invalid_argument("Direct convNd: filter_transposed is of groups of several channels (a depthwise filter is its own).");
    uint64_t taps = 1;
    for (size_t axis = 0; axis < rank; ++axis) {
        if (spec.input_size[axis] == 0 || spec.input_size[axis] > (1ULL << 31) || spec.output_size[axis] == 0 ||
            spec.output_size[axis] > (1ULL << 31))
            throw std::invalid_argument("Direct convNd sizes must be 1 ... 2^31.");
        if (spec.kernel[axis] == 0 || spec.kernel[axis] > kMaxTaps) throw std::invalid_argument("Direct convNd: a kernel size of 0, or too many taps.");
        if (spec.stride[axis] == 0 || spec.stride[axis] > (1U << 16)) throw std::invalid_argument("Direct convNd stride must be 1 ... 2^16.");
        if (spec.dilation[axis] == 0 || spec.dilation[axis] > (1U << 16))
            throw std::invalid_argument("Direct convNd dilation must be 1 ... 2^16.");
        if (spec.pre_padding[axis] > static_cast<uint64_t>(spec.dilation[axis]) * (spec.kernel[axis] - 1))
            throw std::invalid_argument("Direct convNd pre_padding must be at most dilation * (kernel - 1).");
        taps *= spec.kernel[axis];
        if (taps > kMaxTaps) throw std::invalid_argument("Direct convNd: at most " + std::to_string(kMaxTaps) + " taps.");
    }
    if (spec.stride[0] > kMaxWalkStride)
        throw std::invalid_argument("Direct convNd: the first axis' stride is at most " + std::to_string(kMaxWalkStride) + ".");
    if (spec.max_packet_elements != 1 && spec.max_packet_elements != 2 && spec.max_packet_elements != 4 && spec.max_packet_elements != 8)
        throw std::invalid_argument("Direct convNd max_packet_elements must be 1, 2, 4 or 8.");
    if (spec.lattice.has_value()) {
        const ForwardSpec::Lattice& lattice = spec.lattice.value();
        if (spec.filter_flipped) throw std::invalid_argument("Direct convNd: a lattice names its taps; filter_flipped is not set with it.");
        if (lattice.grid.size() != rank || lattice.step.size() != rank || lattice.parts.empty())
            throw std::invalid_argument("Direct convNd: a lattice has one grid and step a spatial axis, and a part.");
        std::vector<bool> filter_tap_taken(lattice.filter_taps, false);
        for (const ForwardSpec::Lattice::Part& part : lattice.parts) {
            if (part.offset.size() != rank || part.window_tap.size() != part.filter_tap.size())
                throw std::invalid_argument("Direct convNd: a lattice part has one offset a spatial axis and a filter tap a window tap.");
            for (uint32_t tap : part.window_tap) {
                if (tap >= tapsOf(spec)) throw std::invalid_argument("Direct convNd: a lattice part's window taps are the window's.");
            }
            for (uint32_t tap : part.filter_tap) {
                if (tap >= lattice.filter_taps || filter_tap_taken[tap])
                    throw std::invalid_argument("Direct convNd: a lattice's filter taps are the filter's, each in one part.");
                filter_tap_taken[tap] = true;
            }
        }
        for (size_t axis = 0; axis < rank; ++axis) {
            if (spec.stride[axis] != 1 || spec.dilation[axis] != 1) throw std::invalid_argument("Direct convNd: a lattice's window is at strides and dilations of 1.");
            if (lattice.step[axis] == 0 || lattice.grid[axis] > (1ULL << 31)) throw std::invalid_argument("Direct convNd: a lattice's step is at least 1.");
            uint64_t most = 0;
            for (const ForwardSpec::Lattice::Part& part : lattice.parts) {
                if (part.offset[axis] >= lattice.grid[axis]) throw std::invalid_argument("Direct convNd: a lattice part's offset is inside its grid.");
                most = std::max(most, partOutputs(lattice, part, axis));
            }
            if (spec.output_size[axis] != most) throw std::invalid_argument("Direct convNd: a lattice's output_size is the most outputs a part has.");
        }
    }
    if (spec.ragged.has_value()) {
        if (spec.ragged->offsets_dtype != DataType::UINT32 && spec.ragged->offsets_dtype != DataType::UINT64)
            throw std::invalid_argument("Direct convNd: ragged offsets are UINT32 or UINT64.");
        if (!isGrouped(spec))
            throw std::invalid_argument("Direct convNd: ragged rows are of groups of several channels (the depthwise ragged kernels are DirectConv1d's).");
        if (rank != 2 || spec.kernel[1] != 1 || spec.stride[0] != 1 || spec.stride[1] != 1 || spec.dilation[1] != 1 || spec.pre_padding[1] != 0)
            throw std::invalid_argument("Direct convNd: ragged rows are a sequence at stride 1 (two axes, the last of one position and one tap).");
        if (spec.input_size != std::vector<uint64_t>{1, 1} || spec.output_size != std::vector<uint64_t>{1, 1})
            throw std::invalid_argument("Direct convNd: a ragged spec's sizes are 1 (a row's length is its offsets').");
        if (spec.lattice.has_value()) throw std::invalid_argument("Direct convNd: ragged rows have no lattice.");
        if (spec.part_taps != 0 && spec.part_axis != 0) throw std::invalid_argument("Direct convNd: a ragged filter's parts are on the walk.");
        if (spec.cut_axis.has_value() && *spec.cut_axis != 0) throw std::invalid_argument("Direct convNd: a ragged filter is cut on the walk.");
        // A thread tests a row against its row's ends in 32 bits (emitWindowForward; kRaggedWalkReach).
        if ((static_cast<uint64_t>(spec.kernel[0]) - 1) * spec.dilation[0] + spec.pre_padding[0] >= kRaggedWalkReach / 4)
            throw std::invalid_argument("Direct convNd: a ragged filter reaches under 2^28 values.");
    }
    if (spec.kept_sums.has_value()) {
        if (!isValueDType(spec.kept_sums.value())) throw std::invalid_argument("Direct convNd: the kept sums are FP16, BF16 or FP32.");
        // A lattice's kernels store a grid of several windows' outputs (the gradient of x at a stride): no forward's sums.
        if (spec.lattice.has_value()) throw std::invalid_argument("Direct convNd: a lattice keeps no sums.");
    }
    if (spec.part_axis >= rank || (spec.cut_axis.has_value() && *spec.cut_axis >= rank))
        throw std::invalid_argument("Direct convNd: part_axis and cut_axis are spatial axes.");
    if (spec.cut_axis.has_value() && spec.part_taps != 0)
        throw std::invalid_argument("Direct convNd: cut_axis is of a filter that is taken in parts, not of a part (part_axis is a part's).");
    if (spec.part_taps == 0 ? spec.first_part_tap != 0
                            : (spec.part_taps >= spec.kernel[spec.part_axis] || spec.first_part_tap > spec.kernel[spec.part_axis] - spec.part_taps))
        throw std::invalid_argument("Direct convNd: a kernel of some of an axis' taps (part_taps) takes taps the filter has on it, and not all of them.");
    if (spec.part_taps != 0 && (spec.lattice.has_value() || spec.form == ForwardForm::Parts))
        throw std::invalid_argument("Direct convNd: a kernel of some of an axis' taps is one window kernel, and not of a lattice.");
    if (spec.part_tap_at_launch && spec.part_taps == 0)
        throw std::invalid_argument("Direct convNd: the first tap is a launch's for a kernel of some of an axis' taps (part_taps).");
    if (spec.form == ForwardForm::Parts) {
        if (spec.lattice.has_value()) throw std::invalid_argument("Direct convNd: a lattice is one window kernel.");
        if (spec.part_count == 1 || spec.part_count > mostTapsOfACut(spec))
            throw std::invalid_argument("Direct convNd: part_count is 0 (the rule), or from 2 to the taps of the axis the filter is cut on.");
    } else if (spec.part_count != 0) {
        throw std::invalid_argument("Direct convNd: part_count is set with the form of parts.");
    }
    if (spec.form == ForwardForm::Window || spec.form == ForwardForm::Parts) {
        if (spec.window_outputs > kWindowMaxOutputs || spec.window_outputs > spec.output_size[rank - 1])
            throw std::invalid_argument("Direct convNd window_outputs is at most " + std::to_string(kWindowMaxOutputs) +
                                        " and the last axis' outputs.");
        if (spec.window_block_threads % kWarpSize != 0 || spec.window_block_threads > kMaxBlockThreads)
            throw std::invalid_argument("Direct convNd window_block_threads is a multiple of 32 up to " + std::to_string(kMaxBlockThreads) + ".");
    } else if (spec.window_outputs != 0 || spec.window_block_threads != 0) {
        throw std::invalid_argument("Direct convNd: window_outputs and window_block_threads are set with a form (one window kernel, or parts).");
    }
    if (spec.load_ahead > 2) throw std::invalid_argument("Direct convNd load_ahead is 1 or 2 steps (0: the rule's).");
}

namespace {
// A sequence of groups of several channels at stride 1 (rank 1: two axes, the last of one position and one tap): a
// step takes in one position of a thread's group.
bool isSequenceOfGroups(const ForwardSpec& spec) {
    return spec.input_size.size() == 2 && spec.kernel.size() == 2 && spec.stride.size() == 2 && spec.input_size[1] == 1 && spec.kernel[1] == 1 &&
           spec.stride[0] == 1 && isGrouped(spec) && !spec.lattice.has_value();
}
}  // namespace

uint32_t loadAhead(const ForwardSpec& spec) {
    if (spec.load_ahead != 0) return spec.load_ahead;
    return spec.ragged.has_value() || isSequenceOfGroups(spec) ? 2U : 1U;
}

uint64_t inputChannels(const ForwardSpec& spec) { return spec.channels / spec.outputs_per_group * spec.channels_per_group; }

uint64_t filterElements(const ForwardSpec& spec) {
    const uint64_t taps = spec.lattice.has_value() ? spec.lattice->filter_taps : tapsOf(spec);
    return spec.filter_transposed ? inputChannels(spec) * taps * spec.outputs_per_group : spec.channels * taps * spec.channels_per_group;
}

uint32_t packetElements(const ForwardSpec& spec) {
    validate(spec);
    if (isGrouped(spec)) return 1;
    const uint32_t widest = std::max(elementBytes(spec.input_dtype), elementBytes(spec.output_dtype));
    uint32_t packet = 1;
    while (packet * 2 <= spec.max_packet_elements && spec.channels % (packet * 2) == 0 && packet * 2 * widest <= 16) packet *= 2;
    return packet;
}

uint64_t windowValues(const ForwardSpec& spec, uint32_t P, uint32_t outputs) {
    validate(spec);
    const uint64_t middle_rows = spec.input_size.size() == 3 ? axisTapsOf(spec, 1) : 1;
    const uint64_t rows = walkRows(spec);
    const uint64_t rows_in_flight = std::min<uint64_t>(spec.stride[0], rows);
    if (spec.lattice.has_value()) {
        // The window's positions a part reads, every tap of the filter the parts have, and a part's sums at a time:
        // of a thread's channels, or with groups of several channels of its group's inputs (a chain of each).
        const LatticeReads reads = latticeReads(spec, outputs);
        return ((rows + rows_in_flight) * reads.middles * reads.columns + reads.taps + outputs) * (isGrouped(spec) ? spec.channels_per_group : P);
    }
    // A group's inputs at every position of the window, a tap's values of them, and a sum of each an output; an
    // output channel's partial sum is one.
    if (isGrouped(spec))
        return ((rows + rows_in_flight) * middle_rows * windowColumns(spec, outputs) + windowTapsOf(spec) + outputs) * spec.channels_per_group +
               (readsPartial(spec) ? outputs : 0);
    // A part: its own taps' rows, columns and taps; and the next step's partial sums, loaded with its rows.
    return ((rows + rows_in_flight) * middle_rows * windowColumns(spec, outputs) + windowTapsOf(spec) + outputs + (readsPartial(spec) ? outputs : 0)) * P;
}

namespace {

// preferredWindow's rule on a count of a thread's values by its outputs; 0 where one output is past the limit.
uint32_t preferredOutputs(uint64_t last_outputs, uint64_t preferred_values, const std::function<uint64_t(uint32_t)>& values) {
    const uint32_t low = static_cast<uint32_t>(std::min<uint64_t>(kWindowPreferredOutputsLow, last_outputs));
    const uint32_t high = static_cast<uint32_t>(std::min<uint64_t>(kWindowPreferredOutputsHigh, last_outputs));
    uint32_t most = 0;  // outputs within what the rule prefers
    while (most < high && values(most + 1) <= preferred_values) ++most;
    if (most >= low) {
        uint32_t best = low;
        uint64_t best_waste = ceilDiv(last_outputs, low) * low - last_outputs;
        for (uint32_t outputs = low + 1; outputs <= most; ++outputs) {
            const uint64_t waste = ceilDiv(last_outputs, outputs) * outputs - last_outputs;
            if (waste <= best_waste) {
                best = outputs;
                best_waste = waste;
            }
        }
        return best;
    }
    if (most >= 1) return most;
    for (uint32_t outputs = low; outputs >= 1; --outputs) {
        if (values(outputs) <= kWindowValueLimit) return outputs;
    }
    return 0;
}

// The outputs the rule gives a thread of a window spec; 0 where no thread holds it. A part's are within the gradient
// kernel's preferred count: the kernels of a filter's parts that are measured are the gradient's (kPartOutputs).
// So are a kernel's of groups of several channels: measured to 188 values (the header's "Groups of several channels").
uint32_t ruleOutputs(const ForwardSpec& spec) {
    return preferredOutputs(spec.output_size.back(), spec.part_taps != 0 || isGrouped(spec) ? kGradientPreferredValues : kWindowPreferredValues,
                            [&](uint32_t m) { return windowValues(spec, 1, m); });
}

// A run of an axis' taps: what one of the kernels a filter is taken in takes.
struct TapRun {
    uint32_t first = 0;
    uint32_t taps = 0;
};

// The runs a filter of `walk` taps on the axis it is cut on is taken in (kPartOutputs' rule): `count` of them, or where count
// is 0 the fewest whose kernels' threads each take `wanted_outputs` outputs (wantedOutputs), or
// where none do, those whose threads take the most. As even as they come, the longer first. outputsOf: the outputs
// a thread of a run's kernel takes, 0 where no thread holds it. Empty where a run of them is not held.
std::vector<TapRun> tapRuns(uint32_t walk, uint32_t count, uint64_t wanted_outputs, const std::function<uint32_t(const TapRun&)>& outputsOf) {
    const auto runsOf = [&](uint32_t n) {
        std::vector<TapRun> runs;
        uint32_t first = 0;
        for (uint32_t i = 0; i < n; ++i) {
            runs.push_back(TapRun{first, walk / n + (i < walk % n ? 1U : 0U)});
            first += runs.back().taps;
        }
        return runs;
    };
    // The fewest outputs a thread of them takes; 0 where a thread does not hold one of them.
    const auto fewestOutputs = [&](const std::vector<TapRun>& runs) {
        uint32_t fewest = UINT32_MAX;
        for (const TapRun& run : runs) fewest = std::min(fewest, outputsOf(run));
        return fewest;
    };
    if (count != 0) {
        std::vector<TapRun> runs = runsOf(count);
        return fewestOutputs(runs) == 0 ? std::vector<TapRun>() : runs;
    }
    const uint32_t wanted = static_cast<uint32_t>(wanted_outputs);
    std::vector<TapRun> best;
    uint32_t best_outputs = 0;
    for (uint32_t n = 2; n <= walk; ++n) {
        std::vector<TapRun> runs = runsOf(n);
        const uint32_t outputs = fewestOutputs(runs);
        if (outputs > best_outputs) {
            best = std::move(runs);
            best_outputs = outputs;
        }
        if (best_outputs >= wanted) break;
    }
    return best;
}

// A forward's part: spec's window kernel of a run of an axis' taps.
ForwardSpec forwardPartOf(const ForwardSpec& spec, uint32_t axis, const TapRun& run) {
    ForwardSpec part = spec;
    part.form = ForwardForm::Window;
    part.part_count = 0;
    part.cut_axis.reset();
    part.part_axis = axis;
    part.first_part_tap = run.first;
    part.part_taps = run.taps;
    return part;
}

// The runs a filter is taken in, and the axis they are of. No runs: no window kernels hold the filter in parts.
struct Cut {
    uint32_t axis = 0;
    std::vector<TapRun> runs;
};

// The rule's cut of a filter that is taken in parts: which axis its runs are of. runsOn(axis) is that axis' runs (by
// tapRuns: empty where no kernels hold them) and outputsOf(axis, run) the outputs a thread of a run's kernel takes.
// The axes in the order they measured (RTX 5090, plans/Thor_Convolution_Performance_Log66; forward, BF16 / FP32 us):
//   - rank 3: the middle axis, then the first, then the last. A part on the middle axis keeps every row of the walk
//     and takes in a row of them a step, where a part of some of the first axis' taps takes in a plane (7x7x7
//     81 / 91 for 203 / 192 on the first and 299 / 247 on the last; 5x5x5 32 / 36 for 47 / 59 and 90 / 85; 3x9x9,
//     which the first axis does not hold, 73 / 71 for 200 / 238 on the last).
//   - rank 2: the first axis, then the last (13x13 90 / 109 for 106 / 115 on the last, 21x21 261 / 303 for
//     467 / 486, 31x31 759 / 868 for 1678 / 1956; 1x71, whose first axis has one tap, 48 / 63 on the last).
// The first of them whose every kernel's threads take `wanted` outputs (wantedOutputs);
// where none does, the one whose threads take the most, of equals the earlier.
template <typename RunsOn, typename OutputsOf>
Cut ruleCut(size_t rank, uint64_t wanted, RunsOn&& runsOn, OutputsOf&& outputsOf) {
    const std::vector<uint32_t> order = rank == 3 ? std::vector<uint32_t>{1, 0, 2} : rank == 2 ? std::vector<uint32_t>{0, 1} : std::vector<uint32_t>{0};
    Cut best;
    uint64_t best_outputs = 0;
    for (uint32_t axis : order) {
        Cut cut{axis, runsOn(axis)};
        if (cut.runs.empty()) continue;
        uint64_t outputs = UINT64_MAX;
        for (const TapRun& run : cut.runs) outputs = std::min<uint64_t>(outputs, outputsOf(axis, run));
        if (outputs >= wanted) return cut;
        if (outputs > best_outputs) {
            best = std::move(cut);
            best_outputs = outputs;
        }
    }
    return best;
}

// Which of a filter's kernels of some taps take their first tap at the launch (ForwardSpec::part_tap_at_launch):
// those alike another, which are then one source. alike(i, j) says so of two of them.
template <typename Alike>
std::vector<bool> tapsAtLaunch(size_t parts, Alike&& alike) {
    std::vector<bool> at_launch(parts, false);
    for (size_t i = 0; i < parts; ++i) {
        for (size_t j = 0; j < parts && !at_launch[i]; ++j) at_launch[i] = j != i && alike(i, j);
    }
    return at_launch;
}

// A forward's parts are alike with as many taps and the same use of the partial sums.
void setTapsAtLaunch(std::vector<ForwardSpec>& parts) {
    const std::vector<bool> at_launch = tapsAtLaunch(parts.size(), [&](size_t i, size_t j) {
        return parts[j].part_taps == parts[i].part_taps && readsPartial(parts[j]) == readsPartial(parts[i]) && writesPartial(parts[j]) == writesPartial(parts[i]);
    });
    for (size_t i = 0; i < parts.size(); ++i) parts[i].part_tap_at_launch = parts[i].part_taps != 0 && at_launch[i];
}

// The outputs a thread of a forward's part takes: the spec's (0 where a thread does not hold them), or the rule's.
uint32_t forwardPartOutputs(const ForwardSpec& part) {
    if (part.window_outputs == 0) return ruleOutputs(part);
    return windowValues(part, packetElements(part), part.window_outputs) <= kWindowValueLimit ? part.window_outputs : 0U;
}

// The cut a forward is taken in as parts: spec's cut_axis' runs, or the rule's cut (ruleCut), spec's part_count of
// runs where it is set; no runs where no window kernels hold them. A lattice is one kernel.
Cut forwardCut(const ForwardSpec& spec) {
    if (spec.lattice.has_value()) return {};
    const auto outputsOf = [&](uint32_t axis, const TapRun& run) { return forwardPartOutputs(forwardPartOf(spec, axis, run)); };
    const auto runsOn = [&](uint32_t axis) {
        if (spec.part_count > spec.kernel[axis]) return std::vector<TapRun>();  // a count the axis does not have
        return tapRuns(spec.kernel[axis], spec.part_count, wantedOutputs(spec), [&](const TapRun& run) { return outputsOf(axis, run); });
    };
    if (spec.cut_axis.has_value()) return Cut{*spec.cut_axis, runsOn(*spec.cut_axis)};
    return ruleCut(spec.kernel.size(), wantedOutputs(spec), runsOn, outputsOf);
}

// The form of a spec: its own, or the rule's.
ForwardForm formOf(const ForwardSpec& spec) { return spec.form.has_value() ? spec.form.value() : preferredForm(spec); }

}  // namespace

Window preferredWindow(const ForwardSpec& spec) {
    validate(spec);
    const uint32_t outputs = ruleOutputs(spec);
    if (outputs == 0)
        throw std::invalid_argument("Direct convNd: no window kernel holds this filter (" + axisList(spec.kernel) + " taps at dilation " +
                                    axisList(spec.dilation) + "): more than " + std::to_string(kWindowValueLimit) + " values a thread.");
    if (spec.lattice.has_value() && packetElements(spec) >= 2 && windowValues(spec, 2, outputs) <= kLatticeTwoChannelValues) return Window{2, outputs};
    return Window{1, outputs};
}

ForwardForm preferredForm(const ForwardSpec& spec) {
    // A part is one kernel whatever it holds, and so is a lattice.
    if (spec.part_taps != 0) return ForwardForm::Window;
    if (isGrouped(spec)) {
        // Groups of several channels: one kernel where its threads take kGroupPartOutputs outputs; else parts where
        // every part's threads take more than the one kernel's (8 a group at 3 x 3: two kernels of 3 and 4 outputs
        // for one of 1, measured: the header). Where no cut holds the filter either, Parts: forwardParts throws.
        const uint32_t one = ruleOutputs(spec);
        if (one >= wantedOutputs(spec)) return ForwardForm::Window;
        ForwardSpec rule = spec;
        rule.form.reset();
        rule.cut_axis.reset();
        rule.part_count = 0;
        rule.window_outputs = 0;
        const Cut cut = forwardCut(rule);
        uint32_t fewest = cut.runs.empty() ? 0 : UINT32_MAX;
        for (const TapRun& run : cut.runs) fewest = std::min(fewest, forwardPartOutputs(forwardPartOf(rule, cut.axis, run)));
        return one != 0 && fewest <= one ? ForwardForm::Window : ForwardForm::Parts;
    }
    if (windowValues(spec, 1, 1) <= kWindowValueLimit || spec.lattice.has_value()) return ForwardForm::Window;
    // Past one thread: window kernels of parts of the filter (forwardParts, which throws where threads hold none).
    return ForwardForm::Parts;
}

std::vector<ForwardSpec> inputGradientSpecs(const ForwardSpec& forward, StridedGradientKernels kernels) {
    validate(forward);
    const size_t rank = forward.kernel.size();
    if (std::all_of(forward.stride.begin(), forward.stride.end(), [](uint32_t stride) { return stride == 1; })) return {inputGradientSpec(forward)};
    // An axis' classes: the elements of dX with index p modulo the stride, and what they sum: a tap of the forward
    // times dZ `at` places from the element's own index in its class. The forward's last tap first: dZ in its order.
    struct Term {
        int64_t at = 0;
        uint32_t tap = 0;
    };
    struct AxisClass {
        uint32_t offset = 0;
        std::vector<Term> terms;
    };
    std::vector<std::vector<AxisClass>> classes(rank);
    for (size_t axis = 0; axis < rank; ++axis) {
        const int64_t s = forward.stride[axis], d = forward.dilation[axis], pre = forward.pre_padding[axis];
        for (int64_t p = 0; p < s && p < static_cast<int64_t>(forward.input_size[axis]); ++p) {
            AxisClass c;
            c.offset = static_cast<uint32_t>(p);
            for (int64_t t = static_cast<int64_t>(forward.kernel[axis]) - 1; t >= 0; --t) {
                const int64_t reach = p + pre - t * d;
                if (reach % s == 0) c.terms.push_back(Term{reach / s, static_cast<uint32_t>(t)});
            }
            classes[axis].push_back(std::move(c));
        }
    }
    // The kernel of some of the classes: `chosen[axis]` are the classes of the axis, and its parts every one of an
    // axis with every one of the others. Its window on an axis is from the least to the most of their terms' places.
    const auto kernelOf = [&](const std::vector<std::vector<size_t>>& chosen) {
        ForwardSpec spec;
        spec.input_dtype = forward.output_dtype;
        spec.filter_dtype = forward.filter_dtype;
        spec.output_dtype = forward.input_dtype;
        // As inputGradientSpec: dX's channels, and with groups of several channels forward's two counts the other way
        // round and its filter by input channel. A lattice names its taps, so nothing is flipped.
        spec.channels = inputChannels(forward);
        spec.channels_per_group = forward.outputs_per_group;
        spec.outputs_per_group = forward.channels_per_group;
        spec.filter_transposed = isGrouped(forward);
        spec.input_size = forward.output_size;
        spec.epilogue = Epilogue::none();
        ForwardSpec::Lattice lattice;
        lattice.grid = forward.input_size;
        lattice.step = forward.stride;
        lattice.filter_taps = tapsOf(forward);
        std::vector<int64_t> before(rank, 0);
        for (size_t axis = 0; axis < rank; ++axis) {
            int64_t least = 0, most = 0;
            uint64_t outputs = 0;
            for (size_t index : chosen[axis]) {
                const AxisClass& c = classes[axis][index];
                for (const Term& term : c.terms) {
                    least = std::min(least, term.at);
                    most = std::max(most, term.at);
                }
                outputs = std::max(outputs, (forward.input_size[axis] - c.offset + forward.stride[axis] - 1) / forward.stride[axis]);
            }
            before[axis] = -least;
            spec.output_size.push_back(outputs);
            spec.kernel.push_back(static_cast<uint32_t>(most - least + 1));
            spec.stride.push_back(1);
            spec.dilation.push_back(1);
            spec.pre_padding.push_back(static_cast<uint32_t>(-least));
        }
        std::vector<size_t> at(rank, 0);
        for (;;) {
            ForwardSpec::Lattice::Part part;
            part.window_tap.assign(1, 0);
            part.filter_tap.assign(1, 0);
            for (size_t axis = 0; axis < rank; ++axis) {
                const AxisClass& c = classes[axis][chosen[axis][at[axis]]];
                part.offset.push_back(c.offset);
                std::vector<uint32_t> window_tap, filter_tap;
                for (size_t outer = 0; outer < part.window_tap.size(); ++outer) {
                    for (const Term& term : c.terms) {
                        window_tap.push_back(part.window_tap[outer] * spec.kernel[axis] + static_cast<uint32_t>(term.at + before[axis]));
                        filter_tap.push_back(part.filter_tap[outer] * forward.kernel[axis] + term.tap);
                    }
                }
                part.window_tap = std::move(window_tap);
                part.filter_tap = std::move(filter_tap);
            }
            lattice.parts.push_back(std::move(part));
            size_t axis = rank;
            while (axis > 0 && ++at[axis - 1] == chosen[axis - 1].size()) at[--axis] = 0;
            if (axis == 0) break;
        }
        spec.lattice = std::move(lattice);
        validate(spec);
        return spec;
    };
    std::vector<std::vector<size_t>> all(rank);
    for (size_t axis = 0; axis < rank; ++axis) {
        for (size_t index = 0; index < classes[axis].size(); ++index) all[axis].push_back(index);
    }
    ForwardSpec together = kernelOf(all);
    // A kernel a class.
    const auto each = [&] {
        std::vector<ForwardSpec> specs;
        std::vector<size_t> at(rank, 0);
        for (;;) {
            std::vector<std::vector<size_t>> one(rank);
            for (size_t axis = 0; axis < rank; ++axis) one[axis] = {at[axis]};
            specs.push_back(kernelOf(one));
            size_t axis = rank;
            while (axis > 0 && ++at[axis - 1] == classes[axis - 1].size()) at[--axis] = 0;
            if (axis == 0) break;
        }
        return specs;
    };
    if (kernels == StridedGradientKernels::Together) return {std::move(together)};
    if (kernels == StridedGradientKernels::AClass) return each();
    // One kernel wherever a thread holds it, with groups of several channels too (zip 2211's run, in the header).
    if (windowValues(together, 1, 1) <= kWindowValueLimit) return {std::move(together)};
    return each();
}

ForwardSpec inputGradientSpec(const ForwardSpec& forward) {
    validate(forward);
    for (uint32_t stride : forward.stride) {
        if (stride != 1) throw std::invalid_argument("Direct convNd: the gradient of x is one forward where every stride is 1 (inputGradientSpecs for a stride).");
    }
    ForwardSpec spec;
    spec.input_dtype = forward.output_dtype;
    spec.filter_dtype = forward.filter_dtype;
    spec.output_dtype = forward.input_dtype;
    // dX's channels are forward's inputs, and a group of it takes forward's outputs of the group in.
    spec.channels = inputChannels(forward);
    spec.channels_per_group = forward.outputs_per_group;
    spec.outputs_per_group = forward.channels_per_group;
    // The forward's filter read by the other end of its groups: by input channel, or, where the forward itself reads
    // it so (a ragged forward's GEMM layout), by output channel, which is then the filter's own order.
    spec.filter_transposed = isGrouped(forward) && !forward.filter_transposed;
    spec.ragged = forward.ragged;  // dZ's rows are x's
    spec.load_ahead = forward.load_ahead;
    spec.input_size = forward.output_size;
    spec.output_size = forward.input_size;
    spec.kernel = forward.kernel;
    spec.stride = forward.stride;
    spec.dilation = forward.dilation;
    for (size_t axis = 0; axis < forward.kernel.size(); ++axis)
        spec.pre_padding.push_back(forward.dilation[axis] * (forward.kernel[axis] - 1) - forward.pre_padding[axis]);
    spec.epilogue = Epilogue::none();
    spec.filter_flipped = true;
    // With groups of several channels it is a spec of its own limits: a group of forward's outputs in.
    validate(spec);
    return spec;
}

namespace {

ForwardLayout windowLayout(const ForwardSpec& spec, Window window, uint64_t values);

ForwardLayout windowLayout(const ForwardSpec& spec) {
    Window window;
    if (spec.window_outputs == 0) {
        window = preferredWindow(spec);
    } else {
        window = Window{packetElements(spec), spec.window_outputs};
    }
    return windowLayout(spec, window, windowValues(spec, window.packet_elements, window.outputs));
}

// The layout of a window thread of `values` values (the forward's count, or the gradient kernel's).
ForwardLayout windowLayout(const ForwardSpec& spec, Window window, uint64_t values) {
    const size_t rank = spec.input_size.size();
    if (values > kWindowValueLimit)
        throw std::invalid_argument("Direct convNd: a window thread holds at most " + std::to_string(kWindowValueLimit) + " values (" +
                                    std::to_string(values) + ").");
    ForwardLayout layout;
    layout.rank = static_cast<uint32_t>(rank);
    layout.packet_elements = window.packet_elements;
    layout.channel_packets = spec.channels / window.packet_elements;
    layout.input_elements = isGrouped(spec) ? spec.channels_per_group : window.packet_elements;
    layout.warm_rows = walkRows(spec);
    layout.taps = spec.lattice.has_value() ? latticeReads(spec, window.outputs).taps : windowTapsOf(spec);  // the filter's taps a thread holds
    layout.window_outputs = window.outputs;
    layout.window_columns = static_cast<uint32_t>(windowColumns(spec, window.outputs));
    layout.window_values = static_cast<uint32_t>(values);
    layout.groups = ceilDiv(spec.output_size.back(), window.outputs);
    layout.lane_threads = layout.groups * layout.channel_packets * (rank == 3 ? spec.output_size[1] : 1);
    layout.block_threads = spec.window_block_threads != 0 ? spec.window_block_threads : kWindowBlockThreads;
    layout.blocks_per_lane = ceilDiv(layout.lane_threads, layout.block_threads);
    return layout;
}

}  // namespace

ForwardLayout forwardLayout(const ForwardSpec& spec) {
    validate(spec);
    if (formOf(spec) == ForwardForm::Parts)
        throw std::invalid_argument("Direct convNd: a forward in parts is several kernels, each with its layout (forwardParts).");
    return windowLayout(spec);
}

namespace {

// Where a forward is written for the kernel stitcher (emitFusableForward): with marks in place of its stores and where
// other kernels may load, begin and end. No other source has any of it.
struct StitcherMarks {
    std::streamoff body_begin = 0;  // of the source: what follows the signature's brace
};

// The window kernel (the header's second list); with `gradient`, the gradient kernel of gradient->forward == spec.
ForwardSource emitWindowForward(const ForwardSpec& spec,
                                const ForwardLayout& layout,
                                const GradientSpec* gradient = nullptr,
                                StitcherMarks* marks = nullptr) {
    // Packed ragged rows (ForwardSpec::ragged): the walk is the packed values, a lane a run of them, and a thread
    // takes its lane a row at a time, the walk inside a loop over the lane's rows. A row's ends are the walk's.
    // The gradient kernel's threads there sum their lane, every row of it, into one set.
    const bool ragged = spec.ragged.has_value();
    // The gradient kernel's threads of a dense tensor take several batch items: the walk inside a loop over them.
    const bool item_loop = gradient != nullptr && !ragged;
    const bool walk_loop = item_loop || ragged;
    // Whether the walk's row `row` is one the tensor has (on ragged rows, one of the thread's row). A dense kernel's
    // two compares with constants are one to a compiler. On ragged rows the walk is counted from the lane's first
    // value, so that a row is within 32 bits of its ends, and the test is written as the one compare: of the low
    // words, with the row's length. (To zip 2249 it was two compares of 64 bits with the offsets' values, each a
    // branch: by clang's NVPTX output of that text, a forward of 17 window rows had 93 basic blocks for the dense
    // kernel's 59; with this, 61. plans/Thor_Convolution_Performance_Log93.)
    const std::string row_is_in = ragged ? "static_cast<unsigned int>(row) - static_cast<unsigned int>(row_begin) < row_values" : "row >= 0 && row < IN_0";

    const bool on_lattice = spec.lattice.has_value();
    // A step's loads for the next step are held as they were loaded, and decoded where the window takes them in, after
    // the step's sums and stores. Decoded where they are loaded (as this kernel's text was to zip 2128), a 16-bit
    // value's decode is a use of the load, and the compiler put the load beside it: after the step's sums, where a
    // thread waits for the row with no arithmetic left to do (the header has the SASS and the times).
    // A gradient kernel whose derivative is taken at the forward's stored result (GradientSpec::derivative_from_result)
    // reads that in dY's places and sums no Z.
    const bool from_result = gradient != nullptr && gradient->derivative_from_result && !spec.epilogue.derivative.empty();
    const bool sums_z = gradient == nullptr || (!spec.epilogue.derivative.empty() && !from_result);
    const bool stores_dz = gradient != nullptr && gradient->store_dz && !spec.epilogue.derivative.empty();
    const bool sums_filter = gradient != nullptr && gradient->filter_gradient;
    const uint32_t rank = layout.rank;
    const size_t last = rank - 1;
    const uint32_t P = layout.packet_elements;
    // Groups of several channels: a thread is one output channel (P is 1), its window the I input channels of its
    // group at every position, loaded `load` channels at a time; its sums are a chain an input channel, added.
    const bool grouped = isGrouped(spec);
    const uint32_t I = layout.input_elements;
    const uint32_t load = grouped ? groupLoadElements(spec) : P;
    const uint32_t loads = I / load;
    const std::string in_channels = grouped ? "IN_CHANNELS" : "CHANNELS";
    const uint32_t M = layout.window_outputs;
    const uint32_t taps = layout.taps;
    const uint32_t rows = layout.warm_rows;                              // window rows along the walk
    const uint32_t middle_taps = rank == 3 ? axisTapsOf(spec, 1) : 1;    // window rows of the middle axis
    const uint32_t last_taps = axisTapsOf(spec, last);
    const uint32_t columns = layout.window_columns;
    const uint32_t walk_stride = spec.stride[0];
    // A kernel of some of the filter's taps (ForwardSpec::part_taps, of the axis part_axis): the window is those taps'
    // positions, its first of that axis first_part_tap taps after the whole filter's (layout.warm_rows,
    // layout.window_columns and layout.taps are those taps'). On the first axis that is a row of the walk; on another
    // it is where a thread's window begins there, its first middle row or column.
    const uint32_t walk_taps = walkTapsOf(spec);
    const uint32_t part_axis = spec.part_taps != 0 ? spec.part_axis : 0;
    // Which taps they are is the launch's where the spec says so (part_tap_at_launch: first_part_tap is the kernel's
    // last argument), so that a filter's kernels that are alike are one source, compiled once; else the source's.
    const bool tap_at_launch = spec.part_taps != 0 && spec.part_tap_at_launch;
    const uint64_t part_first_position = spec.part_taps != 0 ? static_cast<uint64_t>(spec.first_part_tap) * spec.dilation[part_axis] : 0;
    const std::string part_first = tap_at_launch               ? (part_axis == 0 ? " + FIRST_ROW" : " + FIRST_POSITION")
                                   : part_first_position == 0 ? std::string()
                                                              : " + " + std::to_string(part_first_position) + "LL";
    const std::string first_row = part_axis == 0 ? part_first : std::string();
    const auto firstOnAxis = [&](size_t axis) { return part_axis != 0 && part_axis == axis ? part_first : std::string(); };
    // A forward's part: its sums begin from the part before's and are left to the part after. The gradient kernel of
    // some taps sums no Z, but for dZ's where Z is taken in parts (z_part): the last of them, whose sums of Z begin
    // from the forward parts' before it.
    const bool forward_part = gradient == nullptr && spec.part_taps != 0;
    const bool z_part = gradient != nullptr && spec.part_taps != 0 && sums_z;
    const bool reads_partial = (forward_part || z_part) && readsPartial(spec);
    const bool writes_partial = forward_part && writesPartial(spec);
    // The forward's sums as they are, kept beside y by the kernel that stores y.
    const bool keeps_sums = gradient == nullptr && spec.kept_sums.has_value() && !writes_partial;
    const bool of_filter_taps = forward_part || z_part;  // its taps are indexed in the whole filter
    const uint32_t filter_taps = tapsOf(spec);
    const uint32_t tap_stride = tapStrideOf(spec, part_axis);  // the filter's taps from one tap of the part's axis to the next
    const uint32_t first_tap = spec.first_part_tap * tap_stride;
    // The kernel's taps, in its order (the first axis outermost), by their place in a filter whose first tap of the
    // part's axis is the kernel's: first_tap after that in the whole filter. A part on the first axis has them
    // adjacent; on another they are runs of the filter's taps.
    std::vector<uint32_t> tap_place;
    for (uint32_t t0 = 0; t0 < walk_taps; ++t0) {
        for (uint32_t t1 = 0; t1 < middle_taps; ++t1) {
            for (uint32_t t2 = 0; t2 < last_taps; ++t2) tap_place.push_back((t0 * (rank == 3 ? spec.kernel[1] : 1U) + t1) * spec.kernel[last] + t2);
        }
    }
    // The rows a step takes in, and the places the window's first row can be among its register rows: a row stays
    // in the register row it was loaded to, and the window's first row moves on by the stride every step.
    const uint32_t fresh = std::min(walk_stride, rows);
    const uint32_t phases = walk_stride >= rows ? 1 : rows / std::gcd(rows, walk_stride);
    const auto slot = [&](uint32_t phase, uint32_t offset) { return walk_stride >= rows ? offset : (phase * walk_stride + offset) % rows; };
    // A row `offset` rows after a window's first is read at some step iff a tap's row is a whole number of steps
    // before it: the others are not loaded. A column is loaded iff a tap of one of the thread's outputs is there.
    const auto rowRead = [&](uint32_t offset) {
        if (on_lattice) return true;  // a stride of 1: every row is at every row of the window in its turn
        for (uint32_t t = 0; t < walk_taps; ++t) {
            const int64_t before = static_cast<int64_t>(offset) - static_cast<int64_t>(t) * spec.dilation[0];
            if (before % static_cast<int64_t>(walk_stride) == 0) return true;
        }
        return false;
    };
    std::vector<bool> column_read(columns, false), middle_read(middle_taps, true);
    for (uint32_t o = 0; !on_lattice && o < M; ++o) {
        for (uint32_t t = 0; t < last_taps; ++t) column_read[o * spec.stride[last] + t * spec.dilation[last]] = true;
    }
    if (on_lattice) {
        // A lattice's window: the middle rows and columns one of its parts reads.
        LatticeReads reads = latticeReads(spec, M);
        column_read = std::move(reads.column);
        middle_read = std::move(reads.middle);
    }

    const size_t operands = spec.epilogue.channel_operands.size();
    const uint32_t in_bytes = load * elementBytes(spec.input_dtype);
    const uint32_t out_bytes = P * elementBytes(spec.output_dtype);
    const std::string in_type = storageType(spec.input_dtype);
    const std::string out_type = storageType(spec.output_dtype);
    const std::string in_packet = packetType(in_bytes, spec.input_dtype);

    ForwardSource out;
    out.kernel_name = z_part               ? (ragged ? "thor_direct_convnd_ragged_dz_part" : "thor_direct_convnd_window_dz_part")
                      : gradient != nullptr ? (ragged ? "thor_direct_convnd_ragged_gradient" : "thor_direct_convnd_window_gradient")
                      : ragged              ? (forward_part ? "thor_direct_convnd_ragged_part" : "thor_direct_convnd_ragged_forward")
                      : forward_part        ? "thor_direct_convnd_window_part"
                                            : "thor_direct_convnd_window_forward";
    out.layout = layout;
    out.input_packet_bytes = in_bytes;
    out.output_packet_bytes = out_bytes;
    out.filter_taps = on_lattice ? spec.lattice->filter_taps : filter_taps;
    out.first_tap = first_tap;
    if (part_axis != 0) {
        out.tap_run = spec.part_taps * tap_stride;
        out.tap_period = spec.kernel[part_axis] * tap_stride;
    }
    out.tap_at_launch = tap_at_launch;
    out.first_part_tap = spec.first_part_tap;
    out.reads_partial = reads_partial;
    out.writes_partial = writes_partial;
    out.keeps_sums = keeps_sums;
    if (keeps_sums) out.kept_sums_packet_bytes = P * elementBytes(spec.kept_sums.value());

    std::vector<DataType> dtypes = {spec.input_dtype, spec.filter_dtype, spec.output_dtype};
    if (keeps_sums) dtypes.push_back(spec.kept_sums.value());
    dtypes.insert(dtypes.end(), spec.epilogue.channel_operands.begin(), spec.epilogue.channel_operands.end());

    std::ostringstream ss;
    const auto num = [](uint64_t value) { return std::to_string(value) + "LL"; };
    // Channel i of the value at (register row or name, middle row, column).
    const auto value = [](const std::string& row, uint32_t middle, uint32_t column, uint32_t i) {
        return row + "_" + std::to_string(middle) + "_" + std::to_string(column) + "_" + std::to_string(i);
    };
    // One row of the walk into the values named <row>_...: every middle row and column that is read, each load under
    // its own position's check. `at` is the row's index on the first axis, inside the tensor.
    // The packet at (name, middle row, column) as it was loaded.
    const auto held = [&](const std::string& row, uint32_t middle, uint32_t column, uint32_t k = 0) {
        return row + "_" + std::to_string(middle) + "_" + std::to_string(column) + (loads == 1 ? std::string() : "_l" + std::to_string(k));
    };
    const auto emitRowLoads = [&](const std::string& indent, const std::string& row, const std::string& at, bool as_loaded = false) {
        for (uint32_t r = 0; r < middle_taps; ++r) {
            if (!middle_read[r]) continue;
            for (uint32_t j = 0; j < columns; ++j) {
                if (!column_read[j]) continue;
                ss << indent << "if (" << (rank == 3 ? "mv_" + std::to_string(r) + " && " : std::string()) << "cv_" << j << ") ";
                // Load k of the position: its channels from k * load.
                const auto address = [&](uint32_t k) {
                    return "x + (x_base + (" + at + ") * PLANE_ELEMENTS + " + num(static_cast<uint64_t>(r) * (rank == 3 ? spec.dilation[1] : 0)) +
                           " * ROW_ELEMENTS + " + num(j) + " * " + in_channels + (k == 0 ? std::string() : " + " + num(static_cast<uint64_t>(k) * load)) + ")";
                };
                if (as_loaded && loads == 1) {
                    ss << held(row, r, j) << " = *reinterpret_cast<const " << in_packet << "*>(" << address(0) << ");\n";
                    continue;
                }
                ss << "{\n";
                for (uint32_t k = 0; k < loads; ++k) {
                    if (as_loaded) {
                        ss << indent << "  " << held(row, r, j, k) << " = *reinterpret_cast<const " << in_packet << "*>(" << address(k) << ");\n";
                        continue;
                    }
                    const std::string packet = loads == 1 ? std::string("packet") : "packet" + std::to_string(k);
                    ss << indent << "  const " << in_packet << " " << packet << " = *reinterpret_cast<const " << in_packet << "*>(" << address(k) << ");\n";
                    for (uint32_t i = 0; i < load; ++i) {
                        ss << indent << "  " << value(row, r, j, k * load + i) << " = "
                           << decode(packetLane(packet, in_bytes, spec.input_dtype, i, /*for_write=*/false), spec.input_dtype) << ";\n";
                    }
                }
                ss << indent << "}\n";
            }
        }
    };
    const auto declareRow = [&](const std::string& indent, const std::string& row, bool as_loaded = false) {
        for (uint32_t r = 0; r < middle_taps; ++r) {
            if (!middle_read[r]) continue;
            for (uint32_t j = 0; j < columns; ++j) {
                if (!column_read[j]) continue;
                if (as_loaded) {
                    for (uint32_t k = 0; k < loads; ++k) ss << indent << in_packet << " " << held(row, r, j, k) << "{};\n";  // zero bits: 0.0f in every dtype
                    continue;
                }
                for (uint32_t i = 0; i < I; ++i) ss << indent << "float " << value(row, r, j, i) << " = 0.0f;\n";
            }
        }
    };

    ss << formatIncludes(dtypes) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(const " << in_type << "* x, "
       << (ragged ? "const " + storageType(spec.ragged->offsets_dtype) + "* offsets, " : std::string()) << "const " << storageType(spec.filter_dtype)
       << "* filter";
    for (size_t i = 0; i < operands; ++i) ss << ", const " << storageType(spec.epilogue.channel_operands[i]) << "* e" << i;
    if (gradient != nullptr) {
        // dZ's kernel of Z's last part has no sums: Z's partial sums are in their place.
        // (On ragged rows a set is a lane's: no batch items to take several of.)
        ss << ", const " << out_type << "* dy, " << (from_result ? "const " + out_type + "* result, " : std::string()) << out_type << "* dz, "
           << (z_part ? "const float* partial" : "float* sums")
           << (ragged ? ", unsigned long long active_values, unsigned int num_rows, unsigned int steps_per_lane"
                      : ", unsigned int active_rows, unsigned int steps_per_lane, unsigned int rows_per_set")
           << (tap_at_launch ? ", unsigned int first_part_tap" : "") << ") {\n";
        ss << "  constexpr long long SETS_PER_LANE = " << num(layout.lane_threads / spec.channels) << ";  // sets of sums a lane stores\n";
    } else {
        ss << ", " << out_type << "* y" << (forward_part ? ", float* partial" : "")
           << (keeps_sums ? ", " + storageType(spec.kept_sums.value()) + "* kept_sums" : std::string())
           << (ragged ? ", unsigned long long active_values, unsigned int num_rows" : ", unsigned int active_rows") << ", unsigned int steps_per_lane"
           << (tap_at_launch ? ", unsigned int first_part_tap" : "") << ") {\n";
    }
    if (marks != nullptr) marks->body_begin = ss.tellp();
    ss << "  constexpr long long CHANNELS = " << num(spec.channels) << ";\n";
    if (grouped) {
        ss << "  constexpr long long IN_CHANNELS = " << num(inputChannels(spec)) << ", GROUP_INPUTS = " << num(spec.channels_per_group)
           << ", GROUP_OUTPUTS = " << num(spec.outputs_per_group) << ";  // x's channels; a group's in and out\n";
    }
    ss << "  constexpr long long PACKET = " << num(P) << ";\n";
    ss << "  constexpr long long CHANNEL_PACKETS = " << num(layout.channel_packets) << ";\n";
    ss << "  constexpr long long OUTPUTS = " << num(M) << ";  // of the last axis, a thread\n";
    ss << "  constexpr long long GROUPS = " << num(layout.groups) << ";\n";
    for (uint32_t axis = 0; axis < rank; ++axis) {
        if (ragged && axis == 0) {
            // The walk is the packed values: its length is the launch's, and a row's ends are the offsets'.
            ss << "  constexpr long long STRIDE_0 = 1LL, DILATION_0 = " << num(spec.dilation[0]) << ", PRE_0 = " << num(spec.pre_padding[0]) << ";\n";
            ss << "  constexpr long long WALK_REACH = " << num(kRaggedWalkReach)
               << ";  // a lane's values and a window's reach are under it: a row is within 32 bits of its ends\n";
            continue;
        }
        ss << "  constexpr long long IN_" << axis << " = " << num(spec.input_size[axis]) << ", OUT_" << axis << " = "
           << num(spec.output_size[axis]) << ", STRIDE_" << axis << " = " << num(spec.stride[axis]) << ", DILATION_" << axis << " = "
           << num(spec.dilation[axis]) << ", PRE_" << axis << " = " << num(spec.pre_padding[axis]) << ";\n";
    }
    ss << "  constexpr long long WINDOW_ROWS = " << num(rows) << ";\n";
    ss << "  constexpr long long TAPS = " << num(taps) << ";\n";
    if (of_filter_taps) ss << "  constexpr long long FILTER_TAPS = " << num(filter_taps) << ";  // the whole filter's: TAPS of them are this kernel's\n";
    if (tap_at_launch) {
        if (part_axis == 0) {
            ss << "  const long long FIRST_ROW = static_cast<long long>(first_part_tap) * DILATION_0;  // of the window, after the whole filter's\n";
        } else {
            ss << "  const long long FIRST_POSITION = static_cast<long long>(first_part_tap) * DILATION_" << part_axis << ";  // of the window on axis "
               << part_axis << ", after the whole filter's\n";
        }
        if (of_filter_taps) {
            ss << "  const long long FIRST_TAP = static_cast<long long>(first_part_tap) * " << num(tap_stride)
               << ";  // this launch's first tap, in the whole filter\n";
        }
    }
    ss << "  constexpr long long ROW_ELEMENTS = IN_" << last << " * " << in_channels << ";\n";
    ss << "  constexpr long long PLANE_ELEMENTS = " << (rank == 3 ? "IN_1 * ROW_ELEMENTS" : "ROW_ELEMENTS") << ";  // a row of the walk\n";
    if (on_lattice) {
        // y is the lattice's grid, and a part's output every Y_STEP-th element of it from the part's offset.
        const ForwardSpec::Lattice& lattice = spec.lattice.value();
        for (uint32_t axis = 0; axis < rank; ++axis) {
            ss << "  constexpr long long GRID_" << axis << " = " << num(lattice.grid[axis]) << ", Y_STEP_" << axis << " = " << num(lattice.step[axis])
               << ";\n";
        }
        ss << "  constexpr long long FILTER_TAPS = " << num(lattice.filter_taps) << ";\n";
        ss << "  constexpr long long Y_ROW_ELEMENTS = GRID_" << last << " * CHANNELS;\n";
        ss << "  constexpr long long Y_PLANE_ELEMENTS = " << (rank == 3 ? "GRID_1 * Y_ROW_ELEMENTS" : "Y_ROW_ELEMENTS") << ";\n";
    } else {
        ss << "  constexpr long long Y_ROW_ELEMENTS = OUT_" << last << " * CHANNELS;\n";
        ss << "  constexpr long long Y_PLANE_ELEMENTS = " << (rank == 3 ? "OUT_1 * Y_ROW_ELEMENTS" : "Y_ROW_ELEMENTS") << ";\n";
    }
    ss << "  constexpr long long BLOCK_THREADS = " << num(layout.block_threads) << ";\n";
    ss << "  constexpr long long LANE_THREADS = " << num(layout.lane_threads) << ";\n";
    ss << "  constexpr long long BLOCKS_PER_LANE = " << num(layout.blocks_per_lane) << ";\n\n";

    ss << "  unsigned long long block = blockIdx.x;\n";
    ss << "  const long long lane_thread = static_cast<long long>(block % BLOCKS_PER_LANE) * BLOCK_THREADS + threadIdx.x;\n";
    ss << "  block /= BLOCKS_PER_LANE;\n";
    ss << "  const long long lane_steps = static_cast<long long>(steps_per_lane);\n";
    if (ragged) {
        // A lane: lane_steps consecutive values of the packed rows.
        // The walk counts them from the lane's first (lane_begin is in the bases).
        ss << "  const long long lane_begin = static_cast<long long>(block) * lane_steps;\n";
        ss << "  if (lane_begin >= static_cast<long long>(active_values) || lane_thread >= LANE_THREADS) return;\n";
        ss << "  const long long lane_left = static_cast<long long>(active_values) - lane_begin;\n";
        ss << "  const int lane_values = static_cast<int>(lane_left < lane_steps ? lane_left : lane_steps);\n\n";
    } else {
        ss << "  const long long lanes = (OUT_0 + lane_steps - 1) / lane_steps;\n";
        if (item_loop) {
            // A thread takes its lane of rows_per_set batch items one after another, into the same sums.
            ss << "  const long long item_begin = static_cast<long long>(block / lanes) * static_cast<long long>(rows_per_set);\n";
            ss << "  if (item_begin >= static_cast<long long>(active_rows) || lane_thread >= LANE_THREADS) return;\n";
            ss << "  const long long item_end = (item_begin + static_cast<long long>(rows_per_set) < static_cast<long long>(active_rows))\n";
            ss << "                                 ? (item_begin + static_cast<long long>(rows_per_set)) : static_cast<long long>(active_rows);\n";
        } else {
            ss << "  const long long item = static_cast<long long>(block / lanes);\n";
            ss << "  if (item >= static_cast<long long>(active_rows) || lane_thread >= LANE_THREADS) return;\n";
        }
        ss << "  const long long step_begin = static_cast<long long>(block % lanes) * lane_steps;\n";
        ss << "  const long long step_end = (step_begin + lane_steps < OUT_0) ? (step_begin + lane_steps) : OUT_0;\n\n";
    }

    // Adjacent threads are adjacent channels: a warp's load of one position is one run of the tensor.
    ss << "  const long long c0 = (lane_thread % CHANNEL_PACKETS) * PACKET;\n";
    ss << "  const long long first_out = ((lane_thread / CHANNEL_PACKETS) % GROUPS) * OUTPUTS;\n";
    ss << "  const long long first_column = first_out * STRIDE_" << last << " - PRE_" << last << firstOnAxis(last) << ";\n";
    if (rank == 3) {
        ss << "  const long long middle = lane_thread / (CHANNEL_PACKETS * GROUPS);\n";
        ss << "  const long long first_middle = middle * STRIDE_1 - PRE_1" << firstOnAxis(1) << ";\n";
    }
    const auto emitBases = [&] {
        // A thread's inputs: its own channels, or with groups of several channels its group's.
        // (On ragged rows there is one walk, the packed values: no batch item. A step is counted from the lane's first.)
        ss << "  const long long x_base = " << (ragged ? "lane_begin * PLANE_ELEMENTS + " : "item * IN_0 * PLANE_ELEMENTS + ")
           << (rank == 3 ? "first_middle * ROW_ELEMENTS + " : "") << "first_column * " << in_channels
           << (grouped ? " + (c0 / GROUP_OUTPUTS) * GROUP_INPUTS" : " + c0") << ";\n";
        if (ragged) {
            ss << "  const long long y_base = lane_begin * Y_PLANE_ELEMENTS + first_out * CHANNELS + c0;\n";
        } else if (on_lattice) {
            ss << "  const long long y_base = item * GRID_0 * Y_PLANE_ELEMENTS" << (rank == 3 ? " + middle * Y_STEP_1 * Y_ROW_ELEMENTS" : "")
               << " + first_out * Y_STEP_" << last << " * CHANNELS + c0;\n";
        } else {
            ss << "  const long long y_base = item * OUT_0 * Y_PLANE_ELEMENTS" << (rank == 3 ? " + middle * Y_ROW_ELEMENTS" : "")
               << " + first_out * CHANNELS + c0;\n";
        }
    };
    if (!item_loop) emitBases();
    for (uint32_t j = 0; j < columns; ++j) {
        if (!column_read[j]) continue;
        ss << "  const bool cv_" << j << " = first_column + " << num(j) << " >= 0 && first_column + " << num(j) << " < IN_" << last << ";\n";
    }
    if (rank == 3) {
        for (uint32_t r = 0; r < middle_taps; ++r) {
            if (!middle_read[r]) continue;
            const std::string at = "first_middle + " + num(static_cast<uint64_t>(r) * spec.dilation[1]);
            ss << "  const bool mv_" << r << " = " << at << " >= 0 && " << at << " < IN_1;\n";
        }
    }
    for (uint32_t o = 1; o < M; ++o) ss << "  const bool so_" << o << " = first_out + " << num(o) << " < OUT_" << last << ";\n";
    // A lattice part with fewer outputs on an axis than the kernel walks: where its own end.
    std::vector<std::vector<uint32_t>> short_offsets(rank);
    if (on_lattice) {
        const ForwardSpec::Lattice& lattice = spec.lattice.value();
        for (uint32_t axis = 0; axis < rank; ++axis) {
            for (const ForwardSpec::Lattice::Part& part : lattice.parts) {
                if (partOutputs(lattice, part, axis) < spec.output_size[axis] &&
                    std::find(short_offsets[axis].begin(), short_offsets[axis].end(), part.offset[axis]) == short_offsets[axis].end())
                    short_offsets[axis].push_back(part.offset[axis]);
            }
        }
        for (uint32_t offset : short_offsets[last]) {
            for (uint32_t o = 0; o < M; ++o) {
                ss << "  const bool sl" << offset << "_" << o << " = (first_out + " << num(o) << ") * Y_STEP_" << last << " + " << num(offset) << " < GRID_"
                   << last << ";\n";
            }
        }
        for (uint32_t offset : rank == 3 ? short_offsets[1] : std::vector<uint32_t>()) {
            ss << "  const bool sm" << offset << " = middle * Y_STEP_1 + " << num(offset) << " < GRID_1;\n";
        }
    }
    ss << "\n";

    // A tap's values, the tap `at` in a filter of `of_taps` taps: a channel's own; with groups, the output channel's
    // of its group's input i, which are adjacent, or (transposed) the other convolution's output channel i of the
    // group at this input.
    const auto filterElement = [&](uint32_t i, const std::string& of_taps, const std::string& at) {
        return !grouped ? "filter[(c0 + " + num(i) + ") * " + of_taps + " + " + at + "]"
               : spec.filter_transposed
                   ? "filter[(((c0 / GROUP_OUTPUTS) * GROUP_INPUTS + " + num(i) + ") * " + of_taps + " + " + at + ") * GROUP_OUTPUTS + c0 % GROUP_OUTPUTS]"
                   : "filter[(c0 * " + of_taps + " + " + at + ") * GROUP_INPUTS + " + num(i) + "]";
    };
    for (uint32_t t = 0; !on_lattice && sums_z && t < taps; ++t) {
        // A part's taps by their place in the whole filter: from the launch's first, or the source's.
        const uint32_t place = tap_place[t];
        const std::string at = !tap_at_launch         ? num(spec.filter_flipped ? filter_taps - 1 - (first_tap + place) : first_tap + place)
                               : spec.filter_flipped ? num(filter_taps - 1 - place) + " - FIRST_TAP"
                                                     : "FIRST_TAP + " + num(place);
        const std::string of_taps = of_filter_taps ? "FILTER_TAPS" : "TAPS";
        for (uint32_t i = 0; i < I; ++i) {
            ss << "  const float w" << t << "_" << i << " = " << decode(filterElement(i, of_taps, at), spec.filter_dtype) << ";\n";
        }
    }
    if (on_lattice) {
        // The taps of the filter the parts have, by the filter's own index.
        for (const ForwardSpec::Lattice::Part& part : spec.lattice->parts) {
            for (uint32_t tap : part.filter_tap) {
                for (uint32_t i = 0; i < I; ++i) {
                    ss << "  const float w" << tap << "_" << i << " = " << decode(filterElement(i, "FILTER_TAPS", num(tap)), spec.filter_dtype) << ";\n";
                }
            }
        }
    }
    if (gradient != nullptr) {
        // The set of sums this thread stores, and its sums: the taps, then the bias'.
        ss << "  const long long set = static_cast<long long>(block) * SETS_PER_LANE + lane_thread / CHANNEL_PACKETS;\n";
        // (With groups a tap's sums are one an input of the group, in the filter's order: I of them a tap.)
        for (uint32_t t = 0; sums_filter && t <= taps * I; ++t) ss << "  float g" << t << " = 0.0f;\n";
    }
    for (size_t e = 0; (sums_z || from_result) && !writes_partial && e < operands; ++e) {
        for (uint32_t i = 0; i < P; ++i) {
            ss << "  const float e" << e << "_" << i << " = "
               << decode("e" + std::to_string(e) + "[c0 + " + num(i) + "]", spec.epilogue.channel_operands[e]) << ";\n";
        }
    }
    const auto storedAt = [&](uint32_t o) { return "y_base + step * Y_PLANE_ELEMENTS + " + num(o) + " * CHANNELS"; };
    if (marks != nullptr) {
        ss << KernelStitcher::Marks::setup("c0");
    }
    ss << "\n";

    if (ragged) {
        // The row holding the lane's first value: offsets[row] <= lane_begin < offsets[row + 1]. offsets[0] is 0 and
        // offsets[num_rows] the active values, so the search stays in [0, num_rows) and a row of no values is not it.
        ss << "  unsigned int ragged_row = 0U;\n";
        ss << "  for (unsigned int row_above = num_rows; row_above - ragged_row > 1U;) {\n";
        ss << "    const unsigned int middle = ragged_row + ((row_above - ragged_row) >> 1);\n";
        ss << "    if (static_cast<long long>(offsets[middle]) <= lane_begin) ragged_row = middle; else row_above = middle;\n";
        ss << "  }\n\n";
    }
    // The loop over a thread's batch items, or over the rows its lane has values of: from here to the end of the walk,
    // indented below.
    if (item_loop) ss << "  for (long long item = item_begin; item < item_end; ++item) {\n";
    if (ragged) ss << "  for (long long step_begin = 0; step_begin < lane_values;) {\n";
    const std::streamoff item_body_begin = ss.tellp();
    if (item_loop) emitBases();
    if (ragged) {
        // The row of the value at step_begin (the rows that end at or before it are passed, those of no values among
        // them), and the walk: the row's values that the lane has. Offsets that do not partition the active values
        // end no walk early: what is past the last row is walked as that row's, and its loads are not made.
        // The row's ends are counted from the lane's first value too, and kept within WALK_REACH of it: no row the walk
        // tests is that far (a lane is at most half of it and a window reaches under half), so a row before the row's
        // first value is, as an unsigned difference, past any length. row_values: the row's length there, 0 for ends
        // that are not in order. (Each end is kept within WALK_REACH on both sides, so that offsets that are not a
        // partition still give a row no value outside their own ends: 40 million rows and ends, any ends, against
        // the two compares of 64 bits, none differing.)
        ss << "  while (ragged_row + 1U < num_rows && static_cast<long long>(offsets[ragged_row + 1U]) <= lane_begin + step_begin) ++ragged_row;\n";
        ss << "  const long long row_first = static_cast<long long>(offsets[ragged_row]) - lane_begin;\n";
        ss << "  const long long row_last = static_cast<long long>(offsets[ragged_row + 1U]) - lane_begin;\n";
        ss << "  const int row_begin = static_cast<int>(row_first < -WALK_REACH ? -WALK_REACH : (row_first > WALK_REACH ? WALK_REACH : row_first));\n";
        ss << "  const int row_end = static_cast<int>(row_last < -WALK_REACH ? -WALK_REACH : (row_last > WALK_REACH ? WALK_REACH : row_last));\n";
        ss << "  const unsigned int row_values = row_end > row_begin ? static_cast<unsigned int>(row_end) - static_cast<unsigned int>(row_begin) : 0U;\n";
        ss << "  const long long step_end = (row_last > step_begin && row_last < lane_values) ? row_last : lane_values;\n\n";
    }

    // The window of the lane's first step (on ragged rows, of the row's first step in the lane); zero where the
    // tensor (the row) is not.
    for (uint32_t s = 0; s < rows; ++s) declareRow("  ", "v" + std::to_string(s));
    for (uint32_t offset = 0; offset < rows; ++offset) {
        if (!rowRead(offset)) continue;
        ss << "  {\n";
        ss << "    const long long row = step_begin * STRIDE_0 - PRE_0 + " << num(offset) << first_row << ";\n";
        ss << "    if (" << row_is_in << ") {\n";
        emitRowLoads("      ", "v" + std::to_string(slot(0, offset)), "row");
        ss << "    }\n";
        ss << "  }\n";
    }
    ss << "\n";

    // dY of the lane's first step.
    for (uint32_t o = 0; gradient != nullptr && o < M; ++o) {
        ss << "  float dy_" << o << " = 0.0f;\n";
        ss << "  " << (o == 0 ? std::string() : "if (so_" + std::to_string(o) + ") ") << "dy_" << o << " = "
           << decode("dy[y_base + step_begin * Y_PLANE_ELEMENTS + " + num(o) + " * CHANNELS]", spec.output_dtype) << ";\n";
    }
    // The forward's result at them, where the derivative is taken there.
    for (uint32_t o = 0; from_result && o < M; ++o) {
        ss << "  float yr_" << o << " = 0.0f;\n";
        ss << "  " << (o == 0 ? std::string() : "if (so_" + std::to_string(o) + ") ") << "yr_" << o << " = "
           << decode("result[y_base + step_begin * Y_PLANE_ELEMENTS + " + num(o) + " * CHANNELS]", spec.output_dtype) << ";\n";
    }
    // The partial sums of the lane's first step.
    const auto partialAt = [&](const std::string& step_text, uint32_t o, uint32_t i) {
        return "partial[y_base + " + step_text + " * Y_PLANE_ELEMENTS + " + num(o) + " * CHANNELS" + (i == 0 ? std::string() : " + " + num(i)) + "]";
    };
    for (uint32_t o = 0; reads_partial && o < M; ++o) {
        for (uint32_t i = 0; i < P; ++i) {
            ss << "  float p" << o << "_" << i << " = 0.0f;\n";
            ss << "  " << (o == 0 ? std::string() : "if (so_" + std::to_string(o) + ") ") << "p" << o << "_" << i << " = " << partialAt("step_begin", o, i) << ";\n";
        }
    }
    // Two steps ahead (loadAhead; the head's "A step's loads"): the rows the lane's second step takes in, loaded with
    // its first step's window and held as loaded (q) until the first step's end.
    const uint32_t ahead = loadAhead(spec);
    for (uint32_t f = 0; ahead == 2 && f < fresh; ++f) {
        const uint32_t offset = rows - fresh + f;
        if (!rowRead(offset)) continue;
        const std::string name = "q" + std::to_string(f);
        declareRow("  ", name, /*as_loaded=*/true);
        ss << "  if (step_begin + 1 < step_end) {\n";
        ss << "    const long long row = (step_begin + 1) * STRIDE_0 - PRE_0 + " << num(offset) << first_row << ";\n";
        ss << "    if (" << row_is_in << ") {\n";
        emitRowLoads("      ", name, "row", /*as_loaded=*/true);
        ss << "    }\n";
        ss << "  }\n";
    }
    ss << "  long long step = step_begin;\n";
    ss << "  for (;;) {\n";
    for (uint32_t phase = 0; phase < phases; ++phase) {
        const uint32_t next_phase = (phase + 1) % phases;
        ss << "    {\n";
        ss << "      const bool more = step + 1 < step_end;\n";
        // The rows of the step `ahead` steps on, issued before this step's sums.
        for (uint32_t f = 0; f < fresh; ++f) {
            const uint32_t offset = rows - fresh + f;  // in that step's window
            if (!rowRead(offset)) continue;
            const std::string name = "n" + std::to_string(f);
            declareRow("      ", name, /*as_loaded=*/true);
            ss << "      if (" << (ahead == 2 ? "step + 2 < step_end" : "more") << ") {\n";
            ss << "        const long long row = (step + " << ahead << ") * STRIDE_0 - PRE_0 + " << num(offset) << first_row << ";\n";
            ss << "        if (" << row_is_in << ") {\n";
            emitRowLoads("          ", name, "row", /*as_loaded=*/true);
            ss << "        }\n";
            ss << "      }\n";
        }
        // The next step's dY, with them.
        for (uint32_t o = 0; gradient != nullptr && o < M; ++o) {
            ss << "      " << out_type << " dn_" << o << "{};\n";
            ss << "      if (more" << (o == 0 ? std::string() : " && so_" + std::to_string(o)) << ") dn_" << o
               << " = dy[y_base + (step + 1) * Y_PLANE_ELEMENTS + " << num(o) << " * CHANNELS];\n";
        }
        for (uint32_t o = 0; from_result && o < M; ++o) {
            ss << "      " << out_type << " yn_" << o << "{};\n";
            ss << "      if (more" << (o == 0 ? std::string() : " && so_" + std::to_string(o)) << ") yn_" << o
               << " = result[y_base + (step + 1) * Y_PLANE_ELEMENTS + " << num(o) << " * CHANNELS];\n";
        }
        // The next step's partial sums, with them.
        for (uint32_t o = 0; reads_partial && o < M; ++o) {
            for (uint32_t i = 0; i < P; ++i) {
                ss << "      float pn" << o << "_" << i << " = 0.0f;\n";
                ss << "      if (more" << (o == 0 ? std::string() : " && so_" + std::to_string(o)) << ") pn" << o << "_" << i << " = " << partialAt("(step + 1)", o, i)
                   << ";\n";
            }
        }
        if (on_lattice) {
            // A part at a time: its sums from the window, its taps in their order and its outputs' sums side by
            // side, then its stores. The loads of the next step were issued before the first of them.
            const ForwardSpec::Lattice& lattice = spec.lattice.value();
            for (uint32_t offset : short_offsets[0]) {
                ss << "      const bool sr" << offset << " = step * Y_STEP_0 + " << num(offset) << " < GRID_0;\n";
            }
            for (const ForwardSpec::Lattice::Part& part : lattice.parts) {
                ss << "      {\n";
                for (size_t k = 0; k < part.window_tap.size(); ++k) {
                    const uint32_t at = part.window_tap[k];
                    const std::string row = "v" + std::to_string(slot(phase, at / (middle_taps * last_taps)));
                    for (uint32_t o = 0; o < M; ++o) {
                        for (uint32_t i = 0; i < I; ++i) {
                            const std::string sum = "a" + std::to_string(o) + "_" + std::to_string(i);
                            const std::string w = "w" + std::to_string(part.filter_tap[k]) + "_" + std::to_string(i);
                            const std::string x_value = value(row, (at / last_taps) % middle_taps, o + at % last_taps, i);
                            if (k == 0 && grouped) {
                                // A chain an input of the group, each begun by fmaf, as the window's sums are.
                                ss << "        float " << sum << " = fmaf(" << w << ", " << x_value << ", 0.0f);\n";
                            } else if (k == 0) {
                                ss << "        float " << sum << " = " << w << " * " << x_value << ";\n";
                            } else {
                                ss << "        " << sum << " = fmaf(" << w << ", " << x_value << ", " << sum << ");\n";
                            }
                        }
                    }
                }
                const auto isShort = [&](uint32_t axis) { return partOutputs(lattice, part, axis) < spec.output_size[axis]; };
                for (uint32_t o = 0; o < M; ++o) {
                    std::string when = isShort(static_cast<uint32_t>(last)) ? "sl" + std::to_string(part.offset[last]) + "_" + std::to_string(o)
                                                                            : o == 0 ? std::string() : "so_" + std::to_string(o);
                    if (rank == 3 && isShort(1)) when += (when.empty() ? "" : " && ") + ("sm" + std::to_string(part.offset[1]));
                    if (isShort(0)) when += (when.empty() ? "" : " && ") + ("sr" + std::to_string(part.offset[0]));
                    ss << "        " << (when.empty() ? std::string() : "if (" + when + ") ") << "{\n";
                    // With groups, the output channel's sum: its chains added, the group's inputs ascending.
                    std::string chains = "a" + std::to_string(o) + "_0";
                    for (uint32_t i = 1; grouped && i < I; ++i) chains += " + a" + std::to_string(o) + "_" + std::to_string(i);
                    for (uint32_t i = 0; i < P; ++i) {
                        ss << "          float acc_" << i << " = "
                           << (part.window_tap.empty() ? std::string("0.0f") : grouped ? chains : "a" + std::to_string(o) + "_" + std::to_string(i)) << ";\n";
                    }
                    const std::string place = "y + (y_base + (step * Y_STEP_0 + " + num(part.offset[0]) + ") * Y_PLANE_ELEMENTS" +
                                              (rank == 3 ? " + " + num(part.offset[1]) + " * Y_ROW_ELEMENTS" : std::string()) + " + " +
                                              num(static_cast<uint64_t>(o) * lattice.step[last] + part.offset[last]) + " * CHANNELS)";
                    epilogueAndStore(ss, "          ", P, spec.epilogue, spec.output_dtype, place);
                    ss << "        }\n";
                }
                ss << "      }\n";
            }
        }
        for (uint32_t o = 0; marks != nullptr && o < M; ++o)
            ss << KernelStitcher::Marks::early(o, o == 0 ? std::string() : "so_" + std::to_string(o), storedAt(o));
        // The sums, the taps in the filter's order; the outputs' and channels' sums side by side.
        // A part that does not start the filter goes on from the partial sum: the same chain of fmaf.
        uint32_t tap = 0;
        for (uint32_t t0 = 0; !on_lattice && sums_z && t0 < walk_taps; ++t0) {
            const std::string row = "v" + std::to_string(slot(phase, t0 * spec.dilation[0]));
            for (uint32_t t1 = 0; t1 < middle_taps; ++t1) {
                for (uint32_t t2 = 0; t2 < last_taps; ++t2, ++tap) {
                    for (uint32_t o = 0; o < M; ++o) {
                        const uint32_t column = o * spec.stride[last] + t2 * spec.dilation[last];
                        for (uint32_t i = 0; i < I; ++i) {
                            const std::string sum = "a" + std::to_string(o) + "_" + std::to_string(i);
                            const std::string w = "w" + std::to_string(tap) + "_" + std::to_string(i);
                            if (tap == 0 && grouped) {
                                // A chain an input channel, each begun by fmaf (no product is left for the compiler
                                // to join to the add of the chains): the first from the partial sum, where there is one.
                                ss << "      float " << sum << " = fmaf(" << w << ", " << value(row, t1, column, i) << ", "
                                   << (reads_partial && i == 0 ? "p" + std::to_string(o) + "_0" : std::string("0.0f")) << ");\n";
                            } else if (tap == 0 && reads_partial) {
                                ss << "      float " << sum << " = fmaf(" << w << ", " << value(row, t1, column, i) << ", p" << o << "_" << i << ");\n";
                            } else if (tap == 0) {
                                ss << "      float " << sum << " = " << w << " * " << value(row, t1, column, i) << ";\n";
                            } else {
                                ss << "      " << sum << " = fmaf(" << w << ", " << value(row, t1, column, i) << ", " << sum << ");\n";
                            }
                        }
                    }
                }
            }
        }
        if (gradient != nullptr) {
            // dZ of every output (zero past the axis, where dY was not loaded); the sums' terms, the taps in the filter's
            // order and no branch among them; then the stores. No load follows a store within a step.
            for (uint32_t o = 0; o < M; ++o) {
                if (sums_z) {
                    // Z: the output's sum; with groups its chains added, as the forward adds them.
                    std::string z = "a" + std::to_string(o) + "_0";
                    if (grouped) {
                        std::string chains = z;
                        for (uint32_t i = 1; i < I; ++i) chains += " + a" + std::to_string(o) + "_" + std::to_string(i);
                        z = "z" + std::to_string(o);
                        ss << "      const float " << z << " = " << chains << ";\n";
                    }
                    const std::string derivative =
                        derivativeAt(ss, "      ", spec.epilogue, z, [](size_t e) { return "e" + std::to_string(e) + "_0"; },
                                     "o" + std::to_string(o));
                    ss << "      const float d" << o << " = dy_" << o << " * " << derivative << ";\n";
                } else if (from_result) {
                    // The derivative the result gives (Epilogue::result_derivative), at the result this thread loaded.
                    const auto fill = [&](std::string text) {
                        replaceAll(text, "{y}", "yr_" + std::to_string(o));
                        for (size_t e = 0; e < operands; ++e) replaceAll(text, "{e" + std::to_string(e) + "}", "e" + std::to_string(e) + "_0");
                        replaceAll(text, "{j}", "_o" + std::to_string(o));
                        return text;
                    };
                    for (const std::string& statement : spec.epilogue.result_derivative_statements) ss << "      " << fill(statement) << "\n";
                    ss << "      const float d" << o << " = dy_" << o << " * " << fill(spec.epilogue.result_derivative) << ";\n";
                } else {
                    ss << "      const float d" << o << " = dy_" << o << ";\n";
                }
            }
            uint32_t g = 0;
            for (uint32_t t0 = 0; sums_filter && t0 < walk_taps; ++t0) {
                const std::string row = "v" + std::to_string(slot(phase, t0 * spec.dilation[0]));
                for (uint32_t t1 = 0; t1 < middle_taps; ++t1) {
                    for (uint32_t t2 = 0; t2 < last_taps; ++t2, ++g) {
                        for (uint32_t i = 0; i < I; ++i) {
                            const std::string sum = "g" + std::to_string(g * I + i);
                            for (uint32_t o = 0; o < M; ++o) {
                                ss << "      " << sum << " = fmaf(d" << o << ", " << value(row, t1, o * spec.stride[last] + t2 * spec.dilation[last], i) << ", " << sum
                                   << ");\n";
                            }
                        }
                    }
                }
            }
            for (uint32_t o = 0; sums_filter && o < M; ++o) ss << "      g" << taps * I << " += d" << o << ";\n";
            for (uint32_t o = 0; stores_dz && o < M; ++o) {
                ss << "      " << (o == 0 ? std::string() : "if (so_" + std::to_string(o) + ") ") << "dz[y_base + step * Y_PLANE_ELEMENTS + " << num(o)
                   << " * CHANNELS] = " << encode("d" + std::to_string(o), spec.output_dtype) << ";\n";
            }
        }
        for (uint32_t o = 0; gradient == nullptr && !on_lattice && o < M; ++o) {
            ss << "      " << (o == 0 ? std::string() : "if (so_" + std::to_string(o) + ") ") << "{\n";
            // With groups, the output channel's sum: its chains added, the input channels ascending.
            std::string chains = "a" + std::to_string(o) + "_0";
            for (uint32_t i = 1; grouped && i < I; ++i) chains += " + a" + std::to_string(o) + "_" + std::to_string(i);
            if (writes_partial) {
                // The sums as they are, for the part after this one.
                for (uint32_t i = 0; i < P; ++i) ss << "        " << partialAt("step", o, i) << " = " << (grouped ? chains : "a" + std::to_string(o) + "_" + std::to_string(i)) << ";\n";
            } else {
                for (uint32_t i = 0; i < P; ++i) ss << "        float acc_" << i << " = " << (grouped ? chains : "a" + std::to_string(o) + "_" + std::to_string(i)) << ";\n";
                if (keeps_sums) {
                    // The sums as they are, beside y: the same packet, of the kept dtype. At every launch: a run that
                    // stores y alone is the kernel of the spec without them (a test of the pointer here cost that
                    // run registers and blocks an SM, RaggedMixConv1dDirect.h).
                    ss << "        {\n";
                    epilogueAndStore(ss, "          ", P, Epilogue::none(), spec.kept_sums.value(),
                                     "kept_sums + (y_base + step * Y_PLANE_ELEMENTS + " + num(o) + " * CHANNELS)");
                    ss << "        }\n";
                }
                if (marks != nullptr) {
                    ss << KernelStitcher::Marks::store("y", o, storedAt(o), epilogueResults(ss, "        ", P, spec.epilogue));
                } else {
                    epilogueAndStore(ss, "        ", P, spec.epilogue, spec.output_dtype, "y + (" + storedAt(o) + ")");
                }
            }
            ss << "      }\n";
        }
        ss << "      if (!more) break;\n";
        for (uint32_t o = 0; reads_partial && o < M; ++o) {
            for (uint32_t i = 0; i < P; ++i) ss << "      p" << o << "_" << i << " = pn" << o << "_" << i << ";\n";
        }
        for (uint32_t o = 0; gradient != nullptr && o < M; ++o) {
            ss << "      dy_" << o << " = " << decode("dn_" + std::to_string(o), spec.output_dtype) << ";\n";
        }
        for (uint32_t o = 0; from_result && o < M; ++o) {
            ss << "      yr_" << o << " = " << decode("yn_" + std::to_string(o), spec.output_dtype) << ";\n";
        }
        for (uint32_t f = 0; f < fresh; ++f) {
            const uint32_t offset = rows - fresh + f;
            if (!rowRead(offset)) continue;
            const std::string to = "v" + std::to_string(slot(next_phase, offset));
            for (uint32_t r = 0; r < middle_taps; ++r) {
                if (!middle_read[r]) continue;
                for (uint32_t j = 0; j < columns; ++j) {
                    if (!column_read[j]) continue;
                    for (uint32_t i = 0; i < I; ++i) {
                        const std::string from = (ahead == 2 ? "q" : "n") + std::to_string(f);
                        ss << "      " << value(to, r, j, i) << " = "
                           << decode(packetLane(held(from, r, j, i / load), in_bytes, spec.input_dtype, i % load, /*for_write=*/false), spec.input_dtype) << ";\n";
                    }
                    // The rows this step loaded are the next step's to take in.
                    for (uint32_t k = 0; ahead == 2 && k < loads; ++k)
                        ss << "      " << held("q" + std::to_string(f), r, j, k) << " = " << held("n" + std::to_string(f), r, j, k) << ";\n";
                }
            }
        }
        ss << "      ++step;\n";
        ss << "    }\n";
    }
    ss << "  }\n";
    const std::streamoff item_body_end = ss.tellp();
    if (ragged) ss << "    step_begin = step_end;\n";
    if (walk_loop) ss << "  }\n";
    // The thread's sums: a set, each sum beside the other channels' (a warp's store is one run of scratch).
    for (uint32_t t = 0; sums_filter && t <= taps * I; ++t) {
        ss << "  sums[(set * (" << (grouped ? "TAPS * GROUP_INPUTS" : "TAPS") << " + 1) + " << num(t) << ") * CHANNELS + c0] = g" << t << ";\n";
    }
    ss << "}\n";

    out.source = ss.str();
    if (walk_loop) {
        // The loop's body, two spaces in.
        std::string indented;
        indented.reserve(out.source.size() + (out.source.size() >> 4));
        indented.append(out.source, 0, static_cast<size_t>(item_body_begin));
        for (size_t at = static_cast<size_t>(item_body_begin); at < static_cast<size_t>(item_body_end);) {
            const size_t line_end = out.source.find('\n', at) + 1;
            if (line_end - at > 1) indented += "  ";
            indented.append(out.source, at, line_end - at);
            at = line_end;
        }
        indented.append(out.source, static_cast<size_t>(item_body_end), std::string::npos);
        out.source = std::move(indented);
    }
    return out;
}

}  // namespace

void validate(const GradientSpec& spec) {
    validate(spec.forward);
    if (spec.forward.kept_sums.has_value()) throw std::invalid_argument("Direct convNd: a gradient's forward keeps no sums.");
    if (spec.forward.form == ForwardForm::Parts && (spec.forward.epilogue.derivative.empty() || spec.derivative_from_result))
        throw std::invalid_argument("Direct convNd: the form of parts on a gradient is of Z, which is summed for a derivative taken at Z.");
    if (spec.derivative_from_result) {
        if (spec.forward.epilogue.derivative.empty() || spec.forward.epilogue.result_derivative.empty())
            throw std::invalid_argument("Direct convNd: derivative_from_result is of an epilogue whose result gives its derivative.");
        if (!spec.filter_gradient)
            throw std::invalid_argument("Direct convNd: dZ alone from dY and the result reads no x: it is an elementwise kernel, not this one.");
    }
    if (spec.forward.filter_flipped) throw std::invalid_argument("Direct convNd: the gradient kernel reads the forward's filter, not flipped.");
    if (spec.forward.lattice.has_value()) throw std::invalid_argument("Direct convNd: the gradient kernel is of a whole forward, not of a lattice.");
    const Epilogue& epilogue = spec.forward.epilogue;
    if (epilogue.derivative.empty() && !spec.filter_gradient)
        throw std::invalid_argument("Direct convNd: a gradient kernel without a derivative and without filter_gradient has nothing to do.");
    if (epilogue.derivative.empty() && spec.store_dz)
        throw std::invalid_argument("Direct convNd: without a derivative dZ is dY and is not stored (store_dz).");
    if (!epilogue.derivative.empty() && !spec.store_dz && !spec.filter_gradient)
        throw std::invalid_argument("Direct convNd: a gradient kernel without store_dz and without filter_gradient has nothing to do.");
    if (spec.filter_gradient && (!isValueDType(spec.filter_gradient_dtype) || !isValueDType(spec.bias_gradient_dtype)))
        throw std::invalid_argument("Direct convNd supports FP16, BF16 and FP32 filter and bias gradients.");
    if (epilogue.bias_operand < -1 || epilogue.bias_operand >= static_cast<int>(epilogue.channel_operands.size()))
        throw std::invalid_argument("Direct convNd epilogue bias_operand must name a channel operand or be -1.");
    // A kernel of some of an axis' taps: of their sums, without a derivative; or dZ's where Z is taken in parts, which
    // has the filter's last taps of that axis and no sums.
    // (With derivative_from_result no Z is summed: a kernel of some taps' sums takes dZ from dY and the result.)
    if (spec.forward.part_taps != 0 && !epilogue.derivative.empty() && !spec.derivative_from_result &&
        (spec.filter_gradient || !spec.store_dz || !readsPartial(spec.forward) || writesPartial(spec.forward)))
        throw std::invalid_argument("Direct convNd: a gradient kernel of some of an axis' taps (part_taps) with a derivative is the last of Z's "
                                    "parts: it stores dZ and sums no gradient.");
    if (spec.sum_parts == 1 || spec.sum_parts > mostTapsOfACut(spec.forward))
        throw std::invalid_argument("Direct convNd: sum_parts is 0 (the rule), or from 2 to the taps of the axis the filter is cut on.");
}

uint64_t gradientValues(const GradientSpec& spec, uint32_t outputs) {
    const ForwardSpec& f = spec.forward;
    validate(f);
    const uint64_t middle_rows = f.input_size.size() == 3 ? axisTapsOf(f, 1) : 1;
    const uint64_t rows = walkRows(f);  // of the taps it sums
    const uint64_t rows_in_flight = std::min<uint64_t>(f.stride[0], rows);
    // With groups of several channels a thread is one output channel: its window, its taps, Z's chains and its sums
    // are of its group's inputs; dY, the partial sums and the bias' sum are its own.
    const uint64_t inputs = f.channels_per_group;
    uint64_t values = (rows + rows_in_flight) * middle_rows * windowColumns(f, outputs) * inputs + 2ULL * outputs;
    // The taps it sums Z from and Z's sums; where Z is taken in parts, the next step's partial sums as well. With the
    // derivative taken at the result: the result at its outputs.
    if (!f.epilogue.derivative.empty()) {
        values += spec.derivative_from_result ? outputs : (windowTapsOf(f) + outputs) * inputs + (readsPartial(f) ? outputs : 0);
    }
    if (spec.filter_gradient) values += windowTapsOf(f) * inputs + 1;
    return values;
}

namespace {

// The outputs a thread of spec's gradient kernel takes: the spec's, or the rule's; 0 where no thread holds the filter.
uint32_t gradientOutputs(const GradientSpec& spec) {
    const ForwardSpec& f = spec.forward;
    uint32_t outputs = f.window_outputs;
    if (outputs == 0) outputs = preferredOutputs(f.output_size.back(), kGradientPreferredValues, [&](uint32_t m) { return gradientValues(spec, m); });
    if (outputs > f.output_size.back() || outputs > kWindowMaxOutputs || (outputs != 0 && gradientValues(spec, outputs) > kWindowValueLimit)) return 0;
    return outputs;
}

std::string noGradientKernel(const ForwardSpec& f) {
    return "Direct convNd: no gradient kernel holds this filter (" + axisList(f.kernel) + " taps at dilation " + axisList(f.dilation) + "): more than " +
           std::to_string(kWindowValueLimit) + " values a thread.";
}

// The axis the kernels of a gradient are cut on, where that axis holds them: the one the rule cuts its forward on
// (forwardCut), so that a layer's kernels are cut alike; the first where the forward is one kernel.
uint32_t forwardCutAxis(const ForwardSpec& forward) {
    if (formOf(forward) != ForwardForm::Parts) return 0;
    ForwardSpec one_channel = forward;  // as Z's forward kernels are (dzKernels)
    one_channel.max_packet_elements = 1;
    return forwardCut(one_channel).axis;
}

// The kernels the sums of `sums` (no derivative) are taken in: gradientParts' rule. forward_axis: forwardCutAxis of
// the gradient's forward.
std::vector<GradientSpec> sumsParts(const GradientSpec& sums, uint32_t forward_axis) {
    const ForwardSpec& f = sums.forward;
    // One kernel where a thread holds the sums; with groups of several channels, where its threads take
    // wantedOutputs (kGroupPartOutputs' rule, as the forward's: preferredForm), or no cut's threads take more.
    const uint32_t one = sums.sum_parts == 0 ? gradientOutputs(sums) : 0;
    if (one != 0 && (!isGrouped(f) || one >= wantedOutputs(f))) return {sums};
    const auto partOf = [&](uint32_t axis, const TapRun& run) {
        GradientSpec part = sums;
        part.sum_parts = 0;
        part.forward.cut_axis.reset();
        part.forward.part_axis = axis;
        part.forward.first_part_tap = run.first;
        part.forward.part_taps = run.taps;
        return part;
    };
    const auto outputsOf = [&](uint32_t axis, const TapRun& run) { return gradientOutputs(partOf(axis, run)); };
    const auto runsOn = [&](uint32_t axis) {
        if (sums.sum_parts > f.kernel[axis]) return std::vector<TapRun>();  // a count the axis does not have
        return tapRuns(f.kernel[axis], sums.sum_parts, wantedOutputs(f), [&](const TapRun& run) { return outputsOf(axis, run); });
    };
    // The spec's axis; else the forward's, and where that holds no runs the rule's cut over the axes.
    Cut cut = f.cut_axis.has_value() ? Cut{*f.cut_axis, runsOn(*f.cut_axis)} : Cut{forward_axis, runsOn(forward_axis)};
    if (cut.runs.empty() && !f.cut_axis.has_value()) {
        cut = ruleCut(f.kernel.size(), wantedOutputs(f), runsOn, outputsOf);
    }
    if (one != 0) {
        uint32_t fewest = cut.runs.empty() ? 0 : UINT32_MAX;
        for (const TapRun& run : cut.runs) fewest = std::min(fewest, outputsOf(cut.axis, run));
        if (fewest <= one) return {sums};
    }
    std::vector<GradientSpec> parts;
    for (const TapRun& run : cut.runs) parts.push_back(partOf(cut.axis, run));
    if (parts.empty()) throw std::invalid_argument(noGradientKernel(sums.forward));
    // The kernels of the sums of as many taps are alike: the one with the filter's last tap too, whose finish alone
    // has the bias' sum.
    const std::vector<bool> at_launch = tapsAtLaunch(parts.size(), [&](size_t i, size_t j) { return parts[j].forward.part_taps == parts[i].forward.part_taps; });
    for (size_t i = 0; i < parts.size(); ++i) parts[i].forward.part_tap_at_launch = parts[i].forward.part_taps != 0 && at_launch[i];
    return parts;
}

// Whether one kernel takes all of spec: no setting asks for several, and a thread holds it.
// With groups of several channels a thread of it takes wantedOutputs: else dZ and the sums are kernels of their
// own, each by its own count (dzKernels, sumsParts).
bool oneGradientKernel(const GradientSpec& spec) {
    if (spec.sum_parts != 0 || spec.forward.form == ForwardForm::Parts) return false;
    const uint32_t outputs = gradientOutputs(spec);
    if (outputs == 0) return false;
    if (!isGrouped(spec.forward) || outputs >= wantedOutputs(spec.forward)) return true;
    // Fewer outputs: one kernel still where the two cannot be apart (the sums are of a dZ that is not stored).
    // (With derivative_from_result each kernel of the sums takes dZ from dY and the result itself.)
    return !spec.forward.epilogue.derivative.empty() && spec.filter_gradient && !spec.store_dz && !spec.derivative_from_result;
}

// Whether spec is one kernel as it is: a part.
bool isGradientKernel(const GradientSpec& spec) { return spec.forward.part_taps != 0; }

// dZ's kernel of a gradient with a derivative that is not one kernel, and the forward kernels that leave it Z's
// partial sums (gradientParts' first list).
struct DzKernels {
    std::vector<ForwardSpec> z;
    GradientSpec dz;
};

DzKernels dzKernels(const GradientSpec& spec) {
    const ForwardSpec& f = spec.forward;
    DzKernels out;
    out.dz = spec;
    out.dz.filter_gradient = false;
    out.dz.sum_parts = 0;
    // One kernel where a thread holds the filter; with groups of several channels, where its threads take
    // wantedOutputs, or (below) no cut's threads take more.
    const uint32_t one = f.form != ForwardForm::Parts ? gradientOutputs(out.dz) : 0;
    if (one != 0 && (!isGrouped(f) || one >= wantedOutputs(f))) return out;
    // No window thread holds the filter (or the spec asks for parts): Z in window kernels of runs of the filter, the
    // last of them dZ's kernel.
    const auto lastOf = [&](uint32_t axis, const TapRun& run) {
        GradientSpec last = out.dz;
        last.forward = forwardPartOf(f, axis, run);
        return last;
    };
    // The forward kernels' threads are one channel, as the gradient kernel's are, also at a set count of outputs.
    ForwardSpec one_channel = f;
    one_channel.max_packet_elements = 1;
    const auto outputsOf = [&](uint32_t axis, const TapRun& run) {
        return run.first + run.taps == f.kernel[axis] ? gradientOutputs(lastOf(axis, run)) : forwardPartOutputs(forwardPartOf(one_channel, axis, run));
    };
    const auto runsOn = [&](uint32_t axis) {
        if (f.part_count > f.kernel[axis]) return std::vector<TapRun>();  // a count the axis does not have
        return tapRuns(f.kernel[axis], f.part_count, wantedOutputs(f), [&](const TapRun& run) { return outputsOf(axis, run); });
    };
    // Z's cut. The spec's axis; else the axis the rule cuts the forward on. Cut on another axis than the first, a
    // sum's bits are its runs' (ForwardSpec::part_axis), so there Z has the forward's own runs wherever dZ's kernel
    // holds the last of them: Z is then the forward's sum bit for bit. Else the runs dZ's kernel holds on that axis,
    // and where it holds none the rule's cut over the axes.
    Cut cut;
    if (f.cut_axis.has_value()) {
        cut = Cut{*f.cut_axis, runsOn(*f.cut_axis)};
    } else {
        const Cut forward_cut = formOf(f) == ForwardForm::Parts ? forwardCut(one_channel) : Cut{};  // forwardCutAxis' cut
        // (With groups a part stores its chains added, so the forward's own runs are Z's on the first axis too.)
        if ((forward_cut.axis != 0 || isGrouped(f)) && !forward_cut.runs.empty() &&
            gradientOutputs(lastOf(forward_cut.axis, forward_cut.runs.back())) != 0) {
            cut = forward_cut;
        } else {
            cut = Cut{forward_cut.axis, runsOn(forward_cut.axis)};
        }
        if (cut.runs.empty()) cut = ruleCut(f.kernel.size(), wantedOutputs(f), runsOn, outputsOf);
    }
    if (one != 0) {
        uint32_t fewest = cut.runs.empty() ? 0 : UINT32_MAX;
        for (const TapRun& run : cut.runs) fewest = std::min(fewest, outputsOf(cut.axis, run));
        if (fewest <= one) return out;
    }
    if (!cut.runs.empty()) {
        for (size_t i = 0; i + 1 < cut.runs.size(); ++i) out.z.push_back(forwardPartOf(one_channel, cut.axis, cut.runs[i]));
        setTapsAtLaunch(out.z);
        out.dz = lastOf(cut.axis, cut.runs.back());  // like no other kernel: its taps are its source's
        return out;
    }
    throw std::invalid_argument("Direct convNd: no window kernels hold this filter in parts (" + axisList(f.kernel) + " taps at dilation " +
                                axisList(f.dilation) + "): more than " + std::to_string(kWindowValueLimit) + " values a thread.");
}

}  // namespace

std::vector<GradientSpec> gradientParts(const GradientSpec& spec) {
    validate(spec);
    if (isGradientKernel(spec) || oneGradientKernel(spec)) return {spec};
    std::vector<GradientSpec> parts;
    if (!spec.forward.epilogue.derivative.empty() && spec.derivative_from_result) {
        // No Z: the sums' kernels by their rule, each given dY and the result. With store_dz the first stores dZ and
        // those after it sum from that, as kernels without a derivative; else each takes dZ from dY and the result.
        parts = sumsParts(spec, forwardCutAxis(spec.forward));
        for (size_t i = 1; spec.store_dz && i < parts.size(); ++i) {
            parts[i].forward.epilogue.derivative.clear();
            parts[i].derivative_from_result = false;
            parts[i].store_dz = false;
        }
        return parts;
    }
    if (!spec.forward.epilogue.derivative.empty()) {
        // The sums are of a dZ that is stored.
        if (spec.filter_gradient && !spec.store_dz) throw std::invalid_argument(noGradientKernel(spec.forward));
        parts.push_back(dzKernels(spec).dz);
        if (!spec.filter_gradient) return parts;
    }
    // The sums' kernels are window kernels by their own rule: dZ's form and its tuning are not theirs.
    GradientSpec sums = spec;
    sums.forward.epilogue.derivative.clear();
    sums.store_dz = false;
    if (sums.forward.form == ForwardForm::Parts) {
        sums.forward.form = ForwardForm::Window;
        sums.forward.part_count = 0;
    }
    for (GradientSpec& part : sumsParts(sums, forwardCutAxis(spec.forward))) parts.push_back(std::move(part));
    return parts;
}

std::vector<ForwardSpec> gradientZParts(const GradientSpec& spec) {
    validate(spec);
    if (spec.forward.epilogue.derivative.empty() || spec.derivative_from_result || isGradientKernel(spec) || oneGradientKernel(spec)) return {};
    if (spec.filter_gradient && !spec.store_dz) throw std::invalid_argument(noGradientKernel(spec.forward));
    return dzKernels(spec).z;
}

bool derivativeFromResultByRule(const GradientSpec& spec) {
    GradientSpec at_z = spec;
    at_z.derivative_from_result = false;
    validate(at_z);
    const Epilogue& epilogue = at_z.forward.epilogue;
    if (epilogue.derivative.empty() || epilogue.result_derivative.empty() || !at_z.filter_gradient) return false;
    // A kernel as it is, or Z in the parts its caller set: Z's.
    if (isGradientKernel(at_z) || at_z.forward.form == ForwardForm::Parts) return false;
    return !oneGradientKernel(at_z);
}

Epilogue derivativeAtZAsTheResults(Epilogue epilogue) {
    if (epilogue.derivative.empty() || epilogue.result_derivative.empty()) return epilogue;
    // The forward's statements and its result under a name of the site's, then the result's derivative of that.
    const auto atTheResult = [](std::string text) {
        replaceAll(text, "{y}", "dcny{j}");
        return text;
    };
    std::vector<std::string> statements = epilogue.statements;
    statements.push_back("const float dcny{j} = " + epilogue.result + ";");
    for (const std::string& statement : epilogue.result_derivative_statements) statements.push_back(atTheResult(statement));
    epilogue.derivative_statements = std::move(statements);
    epilogue.derivative = atTheResult(epilogue.result_derivative);
    return epilogue;
}

Epilogue derivativeAtTheKeptSums(Epilogue epilogue) {
    if (epilogue.derivative.empty()) return epilogue;
    const auto atTheSums = [](std::string text) {
        replaceAll(text, "{acc}", "{y}");
        return text;
    };
    epilogue.result_derivative_statements.clear();
    for (const std::string& statement : epilogue.derivative_statements) epilogue.result_derivative_statements.push_back(atTheSums(statement));
    epilogue.result_derivative = atTheSums(epilogue.derivative);
    return epilogue;
}

GradientSource emitGradient(const GradientSpec& spec) {
    validate(spec);
    const ForwardSpec& f = spec.forward;
    GradientSource out;
    // An output channel's elements of the filter a tap: its group's inputs.
    const uint32_t inputs = f.channels_per_group;
    out.filter_taps = tapsOf(f) * inputs;
    if (f.form == ForwardForm::Parts) throw std::invalid_argument("Direct convNd: a gradient whose Z is in parts is several kernels (gradientParts).");
    const uint32_t outputs = gradientOutputs(spec);
    if (outputs == 0) throw std::invalid_argument(noGradientKernel(f));
    ForwardSpec window = f;
    window.form = ForwardForm::Window;
    const ForwardLayout layout = windowLayout(window, Window{1, outputs}, gradientValues(spec, outputs));
    const ForwardSource main = emitWindowForward(window, layout, &spec);
    out.source = main.source;
    out.kernel_name = main.kernel_name;
    out.layout = layout;
    out.reads_result = !f.epilogue.derivative.empty() && spec.derivative_from_result;
    out.sums_z = !f.epilogue.derivative.empty() && !out.reads_result;
    out.stores_dz = spec.store_dz && !f.epilogue.derivative.empty();
    out.reads_partial = main.reads_partial;
    out.sums = layout.taps * inputs;
    out.first_tap = main.first_tap * inputs;
    out.tap_run = main.tap_run * inputs;
    out.tap_period = main.tap_period * inputs;
    out.tap_at_launch = main.tap_at_launch;
    out.first_part_tap = main.first_part_tap;
    out.input_packet_bytes = main.input_packet_bytes;
    out.output_packet_bytes = main.output_packet_bytes;
    // The bias' sum is every kernel's; the one with the filter's last tap of the axis it is cut on writes it.
    out.bias_gradient = spec.filter_gradient && f.epilogue.bias_operand >= 0 && (f.part_taps == 0 || f.first_part_tap + f.part_taps == f.kernel[f.part_axis]);
    out.sets_per_lane = layout.lane_threads / f.channels;
    if (spec.filter_gradient) {
        out.finish_kernel_name = "thor_direct_convnd_gradient_finish";
        TapsOfFilter of;
        if (f.part_taps != 0) of = TapsOfFilter{out.filter_taps, out.first_tap, out.tap_at_launch, out.tap_run, out.tap_period};
        // dW is laid as the forward reads its filter: by input channel where that is (a ragged forward's GEMM layout).
        if (f.filter_transposed) {
            of.group_inputs = f.channels_per_group;
            of.group_outputs = f.outputs_per_group;
        }
        out.finish_source = gradientSumsFinishSource(out.finish_kernel_name, f.channels, out.sums, out.bias_gradient, spec.filter_gradient_dtype,
                                                     spec.bias_gradient_dtype, of);
        out.finish_threads = gradientSumsFinishThreads(f.channels, out.sums, out.bias_gradient);
    }
    return out;
}

std::vector<ForwardSpec> forwardParts(const ForwardSpec& spec) {
    validate(spec);
    if (formOf(spec) != ForwardForm::Parts) return {spec};
    std::vector<ForwardSpec> parts;
    const Cut cut = forwardCut(spec);
    for (const TapRun& run : cut.runs) parts.push_back(forwardPartOf(spec, cut.axis, run));
    setTapsAtLaunch(parts);
    if (parts.empty())
        throw std::invalid_argument("Direct convNd: no window kernels hold this filter in parts (" + axisList(spec.kernel) + " taps at dilation " +
                                    axisList(spec.dilation) + "): more than " + std::to_string(kWindowValueLimit) + " values a thread.");
    return parts;
}

ForwardSource emitForward(const ForwardSpec& spec) { return emitWindowForward(spec, forwardLayout(spec)); }

bool isFusableForward(const ForwardSpec& spec) {
    return !spec.ragged.has_value() && !spec.lattice.has_value() && spec.part_taps == 0 && !spec.kept_sums.has_value() && forwardParts(spec).size() == 1;
}

FusableForward emitFusableForward(const ForwardSpec& spec, uint64_t rows) {
    if (!isFusableForward(spec)) throw std::invalid_argument("Direct convNd: only a dense forward of one kernel is written for the kernel stitcher.");
    StitcherMarks marks;
    const ForwardSource forward = emitWindowForward(spec, forwardLayout(spec), nullptr, &marks);
    using KernelStitcher::PortAccess;
    uint64_t positions_in = rows, positions_out = rows;
    for (const uint64_t size : spec.input_size) positions_in *= size;
    for (const uint64_t size : spec.output_size) positions_out *= size;
    FusableForward out;
    out.layout = forward.layout;
    KernelStitcher::KernelSource& kernel = out.kernel;
    kernel.label = "convnd_forward";
    kernel.inputs = {{"x", "x", spec.input_dtype, PortAccess::Other, positions_in * inputChannels(spec), forward.input_packet_bytes},
                     {"filter", "filter", spec.filter_dtype, PortAccess::Other, filterElements(spec)}};
    for (size_t e = 0; e < spec.epilogue.channel_operands.size(); ++e)
        kernel.inputs.push_back({"e" + std::to_string(e), "e" + std::to_string(e), spec.epilogue.channel_operands[e], PortAccess::Channel, spec.channels});
    kernel.outputs = {{"y", "y", spec.output_dtype, PortAccess::Elementwise, positions_out * spec.channels}};
    kernel.channels = spec.channels;
    const size_t begin = static_cast<size_t>(marks.body_begin);
    kernel.body = forward.source.substr(begin, forward.source.rfind('}') - begin);
    kernel.scalars = {{"unsigned int", "active_rows"}, {"unsigned int", "steps_per_lane"}};
    kernel.block_threads = forward.layout.block_threads;
    kernel.elements_per_slot = forward.layout.packet_elements;
    kernel.sensitive = true;
    return out;
}

bool holdsPartialSums(const ForwardSpec& spec) { return readsPartial(spec) || writesPartial(spec); }

namespace {

// The significand bits a value of one of the kernels' dtypes keeps; 0 for a dtype the kernels do not take.
int significandBitsOf(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return 23;
        case DataType::FP16:
            return 10;
        case DataType::BF16:
            return 7;
        default:
            return 0;
    }
}

}  // namespace

bool keptSumsAreRead(DataType kept, DataType input, DataType filter) {
    const int kept_bits = significandBitsOf(kept);
    return kept_bits != 0 && kept_bits >= significandBitsOf(input) && kept_bits >= significandBitsOf(filter);
}

}  // namespace ThorImplementation::DirectConvNd
