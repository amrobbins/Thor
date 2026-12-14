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
// The most slab positions a thread loads a row, and the most rows a step loads: the loads are written out one by one.
constexpr uint32_t kMaxLoadsPerRow = 64;
constexpr uint32_t kMaxWalkStride = 16;

uint64_t ceilDiv(uint64_t a, uint64_t b) { return a / b + (a % b != 0); }

// The input positions a tile of `tile` outputs reaches on an axis.
uint64_t slabOf(const ForwardSpec& spec, size_t axis, uint64_t tile) {
    return (tile - 1) * spec.stride[axis] + static_cast<uint64_t>(spec.kernel[axis] - 1) * spec.dilation[axis] + 1;
}

uint32_t tapsOf(const ForwardSpec& spec) {
    uint64_t taps = 1;
    for (uint32_t k : spec.kernel) taps *= k;
    return static_cast<uint32_t>(taps);
}

uint32_t ringRowsOf(const ForwardSpec& spec) { return (spec.kernel[0] - 1) * spec.dilation[0] + 1 + spec.stride[0]; }

bool filterInRegisters(const ForwardSpec& spec, uint32_t P) {
    return spec.filter_in_registers.has_value() ? spec.filter_in_registers.value() : tapsOf(spec) * P <= kFilterRegisterBudget;
}

// A block of `tile` outputs on the inner axes and `packets` packets: its threads, and its shared memory in bytes.
struct BlockSize {
    uint64_t threads = 0;
    uint64_t shared_bytes = 0;
    uint64_t tile_positions = 1;
    uint64_t slab_positions = 1;
};

BlockSize blockSize(const ForwardSpec& spec, uint32_t P, const std::vector<uint32_t>& tile, uint64_t packets) {
    BlockSize size;
    for (size_t inner = 0; inner < tile.size(); ++inner) {
        size.tile_positions *= tile[inner];
        size.slab_positions *= slabOf(spec, inner + 1, tile[inner]);
        // Past any block: stop before the products overflow.
        if (size.tile_positions > (1ULL << 20) || size.slab_positions > (1ULL << 40)) {
            size.threads = size.shared_bytes = UINT64_MAX;
            return size;
        }
    }
    size.threads = ceilDiv(size.tile_positions * packets, kWarpSize) * kWarpSize;
    const uint64_t channels = packets * P;
    uint64_t floats = static_cast<uint64_t>(ringRowsOf(spec)) * size.slab_positions * channels;
    if (!filterInRegisters(spec, P)) floats += static_cast<uint64_t>(tapsOf(spec)) * channels;
    size.shared_bytes = floats * 4;
    return size;
}

bool fits(const BlockSize& size, uint64_t max_threads, uint64_t max_shared_bytes) {
    return size.threads <= max_threads && size.shared_bytes <= max_shared_bytes &&
           ceilDiv(size.slab_positions, size.tile_positions) <= kMaxLoadsPerRow;
}

// The input positions inside the tensor that the tiles of `tile` outputs load on an axis, all tiles together: what
// cutting the axis that way reads of a row. A whole axis loads each position once at most.
uint64_t loadedPositions(const ForwardSpec& spec, size_t axis, uint64_t tile) {
    const uint64_t slab = slabOf(spec, axis, tile);
    const uint64_t tiles = ceilDiv(spec.output_size[axis], tile);
    uint64_t loaded = 0;
    for (uint64_t t = 0; t < tiles; ++t) {
        const int64_t first = static_cast<int64_t>(t * tile * spec.stride[axis]) - static_cast<int64_t>(spec.pre_padding[axis]);
        const int64_t last = first + static_cast<int64_t>(slab) - 1;
        const int64_t low = std::max<int64_t>(first, 0);
        const int64_t high = std::min<int64_t>(last, static_cast<int64_t>(spec.input_size[axis]) - 1);
        if (high >= low) loaded += static_cast<uint64_t>(high - low + 1);
    }
    return loaded;
}

// The tile sizes an axis is cut into evenly: ceil(output / n) for every count n of tiles, at most `most` outputs.
std::vector<uint32_t> evenTiles(uint64_t output, uint64_t most) {
    std::vector<uint32_t> sizes;
    for (uint64_t n = ceilDiv(output, std::min(output, most)); n <= output;) {
        const uint64_t size = ceilDiv(output, n);
        sizes.push_back(static_cast<uint32_t>(size));
        if (size == 1) break;
        // The next count whose tiles are smaller.
        n = ceilDiv(output, size - 1);
    }
    return sizes;
}

uint32_t preferredBlockThreads(size_t rank) { return rank == 2 ? kPreferredBlockThreadsRank2 : kPreferredBlockThreadsRank3; }

// The window kernel: the input positions of the last axis that `outputs` adjacent outputs reach.
uint64_t windowColumns(const ForwardSpec& spec, uint64_t outputs) { return slabOf(spec, spec.input_size.size() - 1, outputs); }

// The rows of the first axis a step reaches, first to last.
uint32_t walkRows(const ForwardSpec& spec) { return (spec.kernel[0] - 1) * spec.dilation[0] + 1; }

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
    if (spec.tile.empty() != (spec.packets_per_block == 0))
        throw std::invalid_argument("Direct convNd: tile and packets_per_block are set together or not at all.");
    if (spec.rows_ahead > kMaxRowsAhead) throw std::invalid_argument("Direct convNd rows_ahead is at most " + std::to_string(kMaxRowsAhead) + ".");
    if (spec.form != ForwardForm::Ring && (!spec.tile.empty() || spec.filter_in_registers.has_value() || spec.rows_ahead != 0))
        throw std::invalid_argument("Direct convNd: tile, filter place and rows ahead are set with the ring kernel's form.");
    if (spec.form == ForwardForm::Window) {
        if (spec.window_outputs > kWindowMaxOutputs || spec.window_outputs > spec.output_size[rank - 1])
            throw std::invalid_argument("Direct convNd window_outputs is at most " + std::to_string(kWindowMaxOutputs) +
                                        " and the last axis' outputs.");
        if (spec.window_block_threads % kWarpSize != 0 || spec.window_block_threads > kMaxBlockThreads)
            throw std::invalid_argument("Direct convNd window_block_threads is a multiple of 32 up to " + std::to_string(kMaxBlockThreads) + ".");
    } else if (spec.window_outputs != 0 || spec.window_block_threads != 0) {
        throw std::invalid_argument("Direct convNd: window_outputs and window_block_threads are set with the window kernel's form.");
    }
    if (!spec.tile.empty()) {
        if (spec.tile.size() != rank - 1) throw std::invalid_argument("Direct convNd: one tile size an inner axis.");
        for (size_t inner = 0; inner < spec.tile.size(); ++inner) {
            if (spec.tile[inner] == 0 || spec.tile[inner] > spec.output_size[inner + 1])
                throw std::invalid_argument("Direct convNd: a tile is 1 ... the axis' outputs.");
        }
    }
}

uint32_t packetElements(const ForwardSpec& spec) {
    validate(spec);
    const uint32_t widest = std::max(elementBytes(spec.input_dtype), elementBytes(spec.output_dtype));
    uint32_t packet = 1;
    while (packet * 2 <= spec.max_packet_elements && spec.channels % (packet * 2) == 0 && packet * 2 * widest <= 16) packet *= 2;
    return packet;
}

uint64_t windowValues(const ForwardSpec& spec, uint32_t P, uint32_t outputs) {
    validate(spec);
    const uint64_t middle_rows = spec.input_size.size() == 3 ? spec.kernel[1] : 1;
    const uint64_t rows = walkRows(spec);
    const uint64_t rows_in_flight = std::min<uint64_t>(spec.stride[0], rows);
    return ((rows + rows_in_flight) * middle_rows * windowColumns(spec, outputs) + tapsOf(spec) + outputs) * P;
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

}  // namespace

Window preferredWindow(const ForwardSpec& spec) {
    validate(spec);
    const uint32_t outputs = preferredOutputs(spec.output_size.back(), kWindowPreferredValues, [&](uint32_t m) { return windowValues(spec, 1, m); });
    if (outputs == 0)
        throw std::invalid_argument("Direct convNd: no window kernel holds this filter (" + axisList(spec.kernel) + " taps at dilation " +
                                    axisList(spec.dilation) + "): more than " + std::to_string(kWindowValueLimit) + " values a thread.");
    return Window{1, outputs};
}

ForwardForm preferredForm(const ForwardSpec& spec) {
    return windowValues(spec, 1, 1) <= kWindowValueLimit ? ForwardForm::Window : ForwardForm::Ring;
}

ForwardSpec inputGradientSpec(const ForwardSpec& forward) {
    validate(forward);
    for (uint32_t stride : forward.stride) {
        if (stride != 1) throw std::invalid_argument("Direct convNd: the gradient of x is written for strides of 1 so far.");
    }
    ForwardSpec spec;
    spec.input_dtype = forward.output_dtype;
    spec.filter_dtype = forward.filter_dtype;
    spec.output_dtype = forward.input_dtype;
    spec.channels = forward.channels;
    spec.input_size = forward.output_size;
    spec.output_size = forward.input_size;
    spec.kernel = forward.kernel;
    spec.stride = forward.stride;
    spec.dilation = forward.dilation;
    for (size_t axis = 0; axis < forward.kernel.size(); ++axis)
        spec.pre_padding.push_back(forward.dilation[axis] * (forward.kernel[axis] - 1) - forward.pre_padding[axis]);
    spec.epilogue = Epilogue::none();
    spec.filter_flipped = true;
    return spec;
}

namespace {

// preferredBlock within most_shared bytes of shared memory; an empty tile where no cut of the inner axes fits.
Block preferredBlockWithin(const ForwardSpec& spec, uint64_t most_shared) {
    const uint32_t P = packetElements(spec);
    const uint64_t channel_packets = spec.channels / P;
    const size_t inner_axes = spec.input_size.size() - 1;

    // Every even cut of the inner axes that fits with one packet; the one that loads the least, then the largest.
    std::vector<std::vector<uint32_t>> candidates(inner_axes);
    const uint32_t most_threads = preferredBlockThreads(spec.input_size.size());
    for (size_t inner = 0; inner < inner_axes; ++inner) candidates[inner] = evenTiles(spec.output_size[inner + 1], most_threads);
    Block best;
    // loads as a product of at most two numbers below 2^33 each: compared as long doubles
    long double best_loads = 0.0L;
    uint64_t best_positions = 0;
    std::vector<uint32_t> tile(inner_axes);
    const auto consider = [&]() {
        const BlockSize size = blockSize(spec, P, tile, 1);
        if (!fits(size, most_threads, most_shared)) return;
        long double loads = 1.0L;
        for (size_t inner = 0; inner < inner_axes; ++inner) loads *= static_cast<long double>(loadedPositions(spec, inner + 1, tile[inner]));
        if (best.tile.empty() || loads < best_loads || (loads == best_loads && size.tile_positions > best_positions)) {
            best.tile = tile;
            best_loads = loads;
            best_positions = size.tile_positions;
        }
    };
    if (inner_axes == 1) {
        for (uint32_t a : candidates[0]) {
            tile[0] = a;
            consider();
        }
    } else {
        for (uint32_t a : candidates[0]) {
            for (uint32_t b : candidates[1]) {
                tile[0] = a;
                tile[1] = b;
                consider();
            }
        }
    }
    if (best.tile.empty()) return best;

    // The most packets that still fit; a divisor of the channel packets where one is at least half of that.
    uint64_t low = 1, high = channel_packets;
    while (low < high) {
        const uint64_t middle = low + (high - low + 1) / 2;
        if (fits(blockSize(spec, P, best.tile, middle), most_threads, most_shared)) {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    uint64_t packets = low;
    for (uint64_t divisor = low; divisor * 2 >= low && divisor >= 1; --divisor) {
        if (channel_packets % divisor == 0) {
            packets = divisor;
            break;
        }
    }
    best.packets_per_block = static_cast<uint32_t>(packets);
    return best;
}

}  // namespace

Block preferredBlock(const ForwardSpec& spec) {
    validate(spec);
    const bool tap_loads = spec.input_size.size() == 2 && !filterInRegisters(spec, packetElements(spec));
    for (uint64_t most_shared : {static_cast<uint64_t>(tap_loads ? kPreferredSharedBytesRank2 : kSharedBytes), static_cast<uint64_t>(kSharedBytes)}) {
        const Block block = preferredBlockWithin(spec, most_shared);
        if (!block.tile.empty()) return block;
    }
    throw std::invalid_argument("Direct convNd: no block holds this filter's reach (" + axisList(spec.kernel) + " taps at dilation " +
                                axisList(spec.dilation) + ").");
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
    layout.form = ForwardForm::Window;
    layout.rank = static_cast<uint32_t>(rank);
    layout.packet_elements = window.packet_elements;
    layout.channel_packets = spec.channels / window.packet_elements;
    layout.warm_rows = walkRows(spec);
    layout.taps = tapsOf(spec);
    layout.rows_ahead = 1;
    layout.filter_in_registers = true;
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
    if (spec.form.value_or(preferredForm(spec)) == ForwardForm::Window) return windowLayout(spec);
    const size_t rank = spec.input_size.size();
    Block block;
    if (spec.tile.empty()) {
        block = preferredBlock(spec);
    } else {
        block.tile = spec.tile;
        block.packets_per_block = spec.packets_per_block;
    }

    ForwardLayout layout;
    layout.rank = static_cast<uint32_t>(rank);
    layout.packet_elements = packetElements(spec);
    layout.channel_packets = spec.channels / layout.packet_elements;
    if (block.packets_per_block > layout.channel_packets)
        throw std::invalid_argument("Direct convNd: packets_per_block is at most the channels' packets.");
    layout.packets_per_block = block.packets_per_block;
    layout.slices = ceilDiv(layout.channel_packets, layout.packets_per_block);
    layout.tile = block.tile;
    const BlockSize size = blockSize(spec, layout.packet_elements, block.tile, block.packets_per_block);
    if (size.threads > kMaxBlockThreads)
        throw std::invalid_argument("Direct convNd: a block is at most " + std::to_string(kMaxBlockThreads) + " threads.");
    if (size.shared_bytes > kSharedBytes)
        throw std::invalid_argument("Direct convNd: a block's ring and filter are at most " + std::to_string(kSharedBytes) + " bytes.");
    if (ceilDiv(size.slab_positions, size.tile_positions) > kMaxLoadsPerRow)
        throw std::invalid_argument("Direct convNd: a thread loads at most " + std::to_string(kMaxLoadsPerRow) + " positions a row.");
    layout.blocks_per_lane = layout.slices;
    for (size_t inner = 0; inner + 1 < rank; ++inner) {
        layout.tiles.push_back(ceilDiv(spec.output_size[inner + 1], block.tile[inner]));
        layout.slab.push_back(static_cast<uint32_t>(slabOf(spec, inner + 1, block.tile[inner])));
        layout.blocks_per_lane *= layout.tiles.back();
    }
    layout.tile_positions = static_cast<uint32_t>(size.tile_positions);
    layout.slab_positions = static_cast<uint32_t>(size.slab_positions);
    layout.loads_per_row = static_cast<uint32_t>(ceilDiv(size.slab_positions, size.tile_positions));
    layout.ring_rows = ringRowsOf(spec);
    layout.warm_rows = (spec.kernel[0] - 1) * spec.dilation[0] + 1;
    layout.taps = tapsOf(spec);
    layout.rows_ahead = spec.rows_ahead != 0 ? spec.rows_ahead : kPreferredRowsAhead;
    layout.filter_in_registers = filterInRegisters(spec, layout.packet_elements);
    layout.block_threads = static_cast<uint32_t>(size.threads);
    layout.shared_bytes = static_cast<uint32_t>(size.shared_bytes);
    return layout;
}

namespace {

// The window kernel (the header's second list); with `gradient`, the gradient kernel of gradient->forward == spec.
ForwardSource emitWindowForward(const ForwardSpec& spec, const ForwardLayout& layout, const GradientSpec* gradient = nullptr, bool several_rows = false) {
    // The gradient kernel whose threads take several batch items: the same walk inside a loop over them.
    const bool item_loop = gradient != nullptr && several_rows;
    // In that kernel a step's loads for the next step are held as they were loaded, and decoded where the window takes
    // them in, after the step's sums: a 16-bit value decoded where it is loaded is a use of the load on the line after
    // it, and where the compiler keeps a load's check as a branch (in that kernel it kept ten of 3x3x3's 27 a third
    // step) the thread waits there for each load in turn. The first kernel's text is as it was: its checks compile
    // to predicates, and its decodes to the end of the step.
    const bool held_loads = item_loop;
    const bool sums_z = gradient == nullptr || !spec.epilogue.derivative.empty();
    const bool stores_dz = gradient != nullptr && gradient->store_dz && sums_z;
    const bool sums_filter = gradient != nullptr && gradient->filter_gradient;
    const uint32_t rank = layout.rank;
    const size_t last = rank - 1;
    const uint32_t P = layout.packet_elements;
    const uint32_t M = layout.window_outputs;
    const uint32_t taps = layout.taps;
    const uint32_t rows = layout.warm_rows;                       // window rows along the walk
    const uint32_t middle_taps = rank == 3 ? spec.kernel[1] : 1;  // window rows of the middle axis
    const uint32_t last_taps = spec.kernel[last];
    const uint32_t columns = layout.window_columns;
    const uint32_t walk_stride = spec.stride[0];
    // The rows a step takes in, and the places the window's first row can be among its register rows: a row stays
    // in the register row it was loaded to, and the window's first row moves on by the stride every step.
    const uint32_t fresh = std::min(walk_stride, rows);
    const uint32_t phases = walk_stride >= rows ? 1 : rows / std::gcd(rows, walk_stride);
    const auto slot = [&](uint32_t phase, uint32_t offset) { return walk_stride >= rows ? offset : (phase * walk_stride + offset) % rows; };
    // A row `offset` rows after a window's first is read at some step iff a tap's row is a whole number of steps
    // before it: the others are not loaded. A column is loaded iff a tap of one of the thread's outputs is there.
    const auto rowRead = [&](uint32_t offset) {
        for (uint32_t t = 0; t < spec.kernel[0]; ++t) {
            const int64_t before = static_cast<int64_t>(offset) - static_cast<int64_t>(t) * spec.dilation[0];
            if (before % static_cast<int64_t>(walk_stride) == 0) return true;
        }
        return false;
    };
    std::vector<bool> column_read(columns, false);
    for (uint32_t o = 0; o < M; ++o) {
        for (uint32_t t = 0; t < last_taps; ++t) column_read[o * spec.stride[last] + t * spec.dilation[last]] = true;
    }

    const size_t operands = spec.epilogue.channel_operands.size();
    const uint32_t in_bytes = P * elementBytes(spec.input_dtype);
    const uint32_t out_bytes = P * elementBytes(spec.output_dtype);
    const std::string in_type = storageType(spec.input_dtype);
    const std::string out_type = storageType(spec.output_dtype);
    const std::string in_packet = packetType(in_bytes, spec.input_dtype);

    ForwardSource out;
    out.kernel_name = item_loop ? "thor_direct_convnd_window_gradient_rows"
                                : gradient != nullptr ? "thor_direct_convnd_window_gradient" : "thor_direct_convnd_window_forward";
    out.layout = layout;
    out.input_packet_bytes = in_bytes;
    out.output_packet_bytes = out_bytes;

    std::vector<DataType> dtypes = {spec.input_dtype, spec.filter_dtype, spec.output_dtype};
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
    const auto held = [](const std::string& row, uint32_t middle, uint32_t column) {
        return row + "_" + std::to_string(middle) + "_" + std::to_string(column);
    };
    const auto emitRowLoads = [&](const std::string& indent, const std::string& row, const std::string& at, bool as_loaded = false) {
        for (uint32_t r = 0; r < middle_taps; ++r) {
            for (uint32_t j = 0; j < columns; ++j) {
                if (!column_read[j]) continue;
                ss << indent << "if (" << (rank == 3 ? "mv_" + std::to_string(r) + " && " : std::string()) << "cv_" << j << ") ";
                const std::string address = "x + (x_base + (" + at + ") * PLANE_ELEMENTS + " +
                                            num(static_cast<uint64_t>(r) * (rank == 3 ? spec.dilation[1] : 0)) + " * ROW_ELEMENTS + " + num(j) + " * CHANNELS)";
                if (as_loaded) {
                    ss << held(row, r, j) << " = *reinterpret_cast<const " << in_packet << "*>(" << address << ");\n";
                    continue;
                }
                ss << "{\n";
                ss << indent << "  const " << in_packet << " packet = *reinterpret_cast<const " << in_packet << "*>(" << address << ");\n";
                for (uint32_t i = 0; i < P; ++i) {
                    ss << indent << "  " << value(row, r, j, i) << " = "
                       << decode(packetLane("packet", in_bytes, spec.input_dtype, i, /*for_write=*/false), spec.input_dtype) << ";\n";
                }
                ss << indent << "}\n";
            }
        }
    };
    const auto declareRow = [&](const std::string& indent, const std::string& row, bool as_loaded = false) {
        for (uint32_t r = 0; r < middle_taps; ++r) {
            for (uint32_t j = 0; j < columns; ++j) {
                if (!column_read[j]) continue;
                if (as_loaded) {
                    ss << indent << in_packet << " " << held(row, r, j) << "{};\n";  // zero bits: 0.0f in every dtype
                    continue;
                }
                for (uint32_t i = 0; i < P; ++i) ss << indent << "float " << value(row, r, j, i) << " = 0.0f;\n";
            }
        }
    };

    ss << formatIncludes(dtypes) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(const " << in_type << "* x, const " << storageType(spec.filter_dtype) << "* filter";
    for (size_t i = 0; i < operands; ++i) ss << ", const " << storageType(spec.epilogue.channel_operands[i]) << "* e" << i;
    if (gradient != nullptr) {
        ss << ", const " << out_type << "* dy, " << out_type << "* dz, float* sums, unsigned int active_rows, unsigned int steps_per_lane"
           << (item_loop ? ", unsigned int rows_per_set" : "") << ") {\n";
        ss << "  constexpr long long SETS_PER_LANE = " << num(layout.lane_threads / spec.channels) << ";  // sets of sums a lane stores\n";
    } else {
        ss << ", " << out_type << "* y, unsigned int active_rows, unsigned int steps_per_lane) {\n";
    }
    ss << "  constexpr long long CHANNELS = " << num(spec.channels) << ";\n";
    ss << "  constexpr long long PACKET = " << num(P) << ";\n";
    ss << "  constexpr long long CHANNEL_PACKETS = " << num(layout.channel_packets) << ";\n";
    ss << "  constexpr long long OUTPUTS = " << num(M) << ";  // of the last axis, a thread\n";
    ss << "  constexpr long long GROUPS = " << num(layout.groups) << ";\n";
    for (uint32_t axis = 0; axis < rank; ++axis) {
        ss << "  constexpr long long IN_" << axis << " = " << num(spec.input_size[axis]) << ", OUT_" << axis << " = "
           << num(spec.output_size[axis]) << ", STRIDE_" << axis << " = " << num(spec.stride[axis]) << ", DILATION_" << axis << " = "
           << num(spec.dilation[axis]) << ", PRE_" << axis << " = " << num(spec.pre_padding[axis]) << ";\n";
    }
    ss << "  constexpr long long WINDOW_ROWS = " << num(rows) << ";\n";
    ss << "  constexpr long long TAPS = " << num(taps) << ";\n";
    ss << "  constexpr long long ROW_ELEMENTS = IN_" << last << " * CHANNELS;\n";
    ss << "  constexpr long long PLANE_ELEMENTS = " << (rank == 3 ? "IN_1 * ROW_ELEMENTS" : "ROW_ELEMENTS") << ";  // a row of the walk\n";
    ss << "  constexpr long long Y_ROW_ELEMENTS = OUT_" << last << " * CHANNELS;\n";
    ss << "  constexpr long long Y_PLANE_ELEMENTS = " << (rank == 3 ? "OUT_1 * Y_ROW_ELEMENTS" : "Y_ROW_ELEMENTS") << ";\n";
    ss << "  constexpr long long BLOCK_THREADS = " << num(layout.block_threads) << ";\n";
    ss << "  constexpr long long LANE_THREADS = " << num(layout.lane_threads) << ";\n";
    ss << "  constexpr long long BLOCKS_PER_LANE = " << num(layout.blocks_per_lane) << ";\n\n";

    ss << "  unsigned long long block = blockIdx.x;\n";
    ss << "  const long long lane_thread = static_cast<long long>(block % BLOCKS_PER_LANE) * BLOCK_THREADS + threadIdx.x;\n";
    ss << "  block /= BLOCKS_PER_LANE;\n";
    ss << "  const long long lane_steps = static_cast<long long>(steps_per_lane);\n";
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

    // Adjacent threads are adjacent channels: a warp's load of one position is one run of the tensor.
    ss << "  const long long c0 = (lane_thread % CHANNEL_PACKETS) * PACKET;\n";
    ss << "  const long long first_out = ((lane_thread / CHANNEL_PACKETS) % GROUPS) * OUTPUTS;\n";
    ss << "  const long long first_column = first_out * STRIDE_" << last << " - PRE_" << last << ";\n";
    if (rank == 3) {
        ss << "  const long long middle = lane_thread / (CHANNEL_PACKETS * GROUPS);\n";
        ss << "  const long long first_middle = middle * STRIDE_1 - PRE_1;\n";
    }
    const auto emitBases = [&] {
        ss << "  const long long x_base = item * IN_0 * PLANE_ELEMENTS" << (rank == 3 ? " + first_middle * ROW_ELEMENTS" : "")
           << " + first_column * CHANNELS + c0;\n";
        ss << "  const long long y_base = item * OUT_0 * Y_PLANE_ELEMENTS" << (rank == 3 ? " + middle * Y_ROW_ELEMENTS" : "")
           << " + first_out * CHANNELS + c0;\n";
    };
    if (!item_loop) emitBases();
    for (uint32_t j = 0; j < columns; ++j) {
        if (!column_read[j]) continue;
        ss << "  const bool cv_" << j << " = first_column + " << num(j) << " >= 0 && first_column + " << num(j) << " < IN_" << last << ";\n";
    }
    if (rank == 3) {
        for (uint32_t r = 0; r < middle_taps; ++r) {
            const std::string at = "first_middle + " + num(static_cast<uint64_t>(r) * spec.dilation[1]);
            ss << "  const bool mv_" << r << " = " << at << " >= 0 && " << at << " < IN_1;\n";
        }
    }
    for (uint32_t o = 1; o < M; ++o) ss << "  const bool so_" << o << " = first_out + " << num(o) << " < OUT_" << last << ";\n";
    ss << "\n";

    for (uint32_t t = 0; sums_z && t < taps; ++t) {
        for (uint32_t i = 0; i < P; ++i) {
            ss << "  const float w" << t << "_" << i << " = " << decode("filter[(c0 + " + num(i) + ") * TAPS + " + num(spec.filter_flipped ? taps - 1 - t : t) + "]", spec.filter_dtype)
               << ";\n";
        }
    }
    if (gradient != nullptr) {
        // The set of sums this thread stores, and its sums: the taps, then the bias'.
        ss << "  const long long set = static_cast<long long>(block) * SETS_PER_LANE + lane_thread / CHANNEL_PACKETS;\n";
        for (uint32_t t = 0; sums_filter && t <= taps; ++t) ss << "  float g" << t << " = 0.0f;\n";
    }
    for (size_t e = 0; sums_z && e < operands; ++e) {
        for (uint32_t i = 0; i < P; ++i) {
            ss << "  const float e" << e << "_" << i << " = "
               << decode("e" + std::to_string(e) + "[c0 + " + num(i) + "]", spec.epilogue.channel_operands[e]) << ";\n";
        }
    }
    ss << "\n";

    // The loop over a thread's batch items: from here to the end of the walk, indented below.
    if (item_loop) ss << "  for (long long item = item_begin; item < item_end; ++item) {\n";
    const std::streamoff item_body_begin = ss.tellp();
    if (item_loop) emitBases();

    // The window of the lane's first step; zero where the tensor is not.
    for (uint32_t s = 0; s < rows; ++s) declareRow("  ", "v" + std::to_string(s));
    for (uint32_t offset = 0; offset < rows; ++offset) {
        if (!rowRead(offset)) continue;
        ss << "  {\n";
        ss << "    const long long row = step_begin * STRIDE_0 - PRE_0 + " << num(offset) << ";\n";
        ss << "    if (row >= 0 && row < IN_0) {\n";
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
    ss << "  long long step = step_begin;\n";
    ss << "  for (;;) {\n";
    for (uint32_t phase = 0; phase < phases; ++phase) {
        const uint32_t next_phase = (phase + 1) % phases;
        ss << "    {\n";
        ss << "      const bool more = step + 1 < step_end;\n";
        // The next step's rows, issued before this step's sums.
        for (uint32_t f = 0; f < fresh; ++f) {
            const uint32_t offset = rows - fresh + f;  // in the next step's window
            if (!rowRead(offset)) continue;
            const std::string name = "n" + std::to_string(f);
            declareRow("      ", name, held_loads);
            ss << "      if (more) {\n";
            ss << "        const long long row = (step + 1) * STRIDE_0 - PRE_0 + " << num(offset) << ";\n";
            ss << "        if (row >= 0 && row < IN_0) {\n";
            emitRowLoads("          ", name, "row", held_loads);
            ss << "        }\n";
            ss << "      }\n";
        }
        // The next step's dY, with them.
        for (uint32_t o = 0; gradient != nullptr && held_loads && o < M; ++o) {
            ss << "      " << out_type << " dn_" << o << "{};\n";
            ss << "      if (more" << (o == 0 ? std::string() : " && so_" + std::to_string(o)) << ") dn_" << o
               << " = dy[y_base + (step + 1) * Y_PLANE_ELEMENTS + " << num(o) << " * CHANNELS];\n";
        }
        for (uint32_t o = 0; gradient != nullptr && !held_loads && o < M; ++o) {
            ss << "      float dn_" << o << " = 0.0f;\n";
            ss << "      if (more" << (o == 0 ? std::string() : " && so_" + std::to_string(o)) << ") dn_" << o << " = "
               << decode("dy[y_base + (step + 1) * Y_PLANE_ELEMENTS + " + num(o) + " * CHANNELS]", spec.output_dtype) << ";\n";
        }
        // The sums, the taps in the filter's order; the outputs' and channels' sums side by side.
        uint32_t tap = 0;
        for (uint32_t t0 = 0; sums_z && t0 < spec.kernel[0]; ++t0) {
            const std::string row = "v" + std::to_string(slot(phase, t0 * spec.dilation[0]));
            for (uint32_t t1 = 0; t1 < middle_taps; ++t1) {
                for (uint32_t t2 = 0; t2 < last_taps; ++t2, ++tap) {
                    for (uint32_t o = 0; o < M; ++o) {
                        const uint32_t column = o * spec.stride[last] + t2 * spec.dilation[last];
                        for (uint32_t i = 0; i < P; ++i) {
                            const std::string sum = "a" + std::to_string(o) + "_" + std::to_string(i);
                            const std::string w = "w" + std::to_string(tap) + "_" + std::to_string(i);
                            if (tap == 0) {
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
                    const std::string derivative =
                        derivativeAt(ss, "      ", spec.epilogue, "a" + std::to_string(o) + "_0", [](size_t e) { return "e" + std::to_string(e) + "_0"; },
                                     "o" + std::to_string(o));
                    ss << "      const float d" << o << " = dy_" << o << " * " << derivative << ";\n";
                } else {
                    ss << "      const float d" << o << " = dy_" << o << ";\n";
                }
            }
            uint32_t g = 0;
            for (uint32_t t0 = 0; sums_filter && t0 < spec.kernel[0]; ++t0) {
                const std::string row = "v" + std::to_string(slot(phase, t0 * spec.dilation[0]));
                for (uint32_t t1 = 0; t1 < middle_taps; ++t1) {
                    for (uint32_t t2 = 0; t2 < last_taps; ++t2, ++g) {
                        for (uint32_t o = 0; o < M; ++o) {
                            ss << "      g" << g << " = fmaf(d" << o << ", " << value(row, t1, o * spec.stride[last] + t2 * spec.dilation[last], 0) << ", g" << g
                               << ");\n";
                        }
                    }
                }
            }
            for (uint32_t o = 0; sums_filter && o < M; ++o) ss << "      g" << taps << " += d" << o << ";\n";
            for (uint32_t o = 0; stores_dz && o < M; ++o) {
                ss << "      " << (o == 0 ? std::string() : "if (so_" + std::to_string(o) + ") ") << "dz[y_base + step * Y_PLANE_ELEMENTS + " << num(o)
                   << " * CHANNELS] = " << encode("d" + std::to_string(o), spec.output_dtype) << ";\n";
            }
        }
        for (uint32_t o = 0; gradient == nullptr && o < M; ++o) {
            ss << "      " << (o == 0 ? std::string() : "if (so_" + std::to_string(o) + ") ") << "{\n";
            for (uint32_t i = 0; i < P; ++i) ss << "        float acc_" << i << " = a" << o << "_" << i << ";\n";
            epilogueAndStore(ss, "        ", P, spec.epilogue, spec.output_dtype, "y + (y_base + step * Y_PLANE_ELEMENTS + " + num(o) + " * CHANNELS)");
            ss << "      }\n";
        }
        ss << "      if (!more) break;\n";
        for (uint32_t o = 0; gradient != nullptr && o < M; ++o) {
            ss << "      dy_" << o << " = " << (held_loads ? decode("dn_" + std::to_string(o), spec.output_dtype) : "dn_" + std::to_string(o)) << ";\n";
        }
        for (uint32_t f = 0; f < fresh; ++f) {
            const uint32_t offset = rows - fresh + f;
            if (!rowRead(offset)) continue;
            const std::string to = "v" + std::to_string(slot(next_phase, offset));
            for (uint32_t r = 0; r < middle_taps; ++r) {
                for (uint32_t j = 0; j < columns; ++j) {
                    if (!column_read[j]) continue;
                    for (uint32_t i = 0; i < P; ++i) {
                        const std::string from = "n" + std::to_string(f);
                        ss << "      " << value(to, r, j, i) << " = "
                           << (held_loads ? decode(packetLane(held(from, r, j), in_bytes, spec.input_dtype, i, /*for_write=*/false), spec.input_dtype)
                                          : value(from, r, j, i))
                           << ";\n";
                    }
                }
            }
        }
        ss << "      ++step;\n";
        ss << "    }\n";
    }
    ss << "  }\n";
    const std::streamoff item_body_end = ss.tellp();
    if (item_loop) ss << "  }\n";
    // The thread's sums: a set, each sum beside the other channels' (a warp's store is one run of scratch).
    for (uint32_t t = 0; sums_filter && t <= taps; ++t) {
        ss << "  sums[(set * (TAPS + 1) + " << num(t) << ") * CHANNELS + c0] = g" << t << ";\n";
    }
    ss << "}\n";

    out.source = ss.str();
    if (item_loop) {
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
    if (spec.forward.form == ForwardForm::Ring) throw std::invalid_argument("Direct convNd: the gradient kernel is the window kernel's form.");
    if (spec.forward.filter_flipped) throw std::invalid_argument("Direct convNd: the gradient kernel reads the forward's filter, not flipped.");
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
}

uint64_t gradientValues(const GradientSpec& spec, uint32_t outputs) {
    const ForwardSpec& f = spec.forward;
    validate(f);
    const uint64_t middle_rows = f.input_size.size() == 3 ? f.kernel[1] : 1;
    const uint64_t rows = walkRows(f);
    const uint64_t rows_in_flight = std::min<uint64_t>(f.stride[0], rows);
    uint64_t values = (rows + rows_in_flight) * middle_rows * windowColumns(f, outputs) + 2ULL * outputs;
    if (!f.epilogue.derivative.empty()) values += tapsOf(f) + outputs;
    if (spec.filter_gradient) values += tapsOf(f) + 1;
    return values;
}

GradientSource emitGradient(const GradientSpec& spec) {
    validate(spec);
    const ForwardSpec& f = spec.forward;
    uint32_t outputs = f.window_outputs;
    if (outputs == 0) outputs = preferredOutputs(f.output_size.back(), kGradientPreferredValues, [&](uint32_t m) { return gradientValues(spec, m); });
    if (outputs == 0 || outputs > f.output_size.back() || outputs > kWindowMaxOutputs)
        throw std::invalid_argument("Direct convNd: no gradient kernel holds this filter (" + axisList(f.kernel) + " taps at dilation " +
                                    axisList(f.dilation) + "): more than " + std::to_string(kWindowValueLimit) + " values a thread.");
    ForwardSpec window = f;
    window.form = ForwardForm::Window;
    const ForwardLayout layout = windowLayout(window, Window{1, outputs}, gradientValues(spec, outputs));
    const ForwardSource main = emitWindowForward(window, layout, &spec);
    GradientSource out;
    out.source = main.source;
    out.kernel_name = main.kernel_name;
    out.layout = layout;
    out.sums_z = !f.epilogue.derivative.empty();
    out.stores_dz = spec.store_dz && out.sums_z;
    out.bias_gradient = spec.filter_gradient && f.epilogue.bias_operand >= 0;
    out.sets_per_lane = layout.lane_threads / f.channels;
    if (spec.filter_gradient) {
        const ForwardSource rows = emitWindowForward(window, layout, &spec, true);
        out.rows_source = rows.source;
        out.rows_kernel_name = rows.kernel_name;
        out.finish_kernel_name = "thor_direct_convnd_gradient_finish";
        out.finish_source = gradientSumsFinishSource(out.finish_kernel_name, f.channels, layout.taps, out.bias_gradient, spec.filter_gradient_dtype,
                                                     spec.bias_gradient_dtype);
        out.finish_threads = gradientSumsFinishThreads(f.channels, layout.taps, out.bias_gradient);
    }
    return out;
}

ForwardSource emitForward(const ForwardSpec& spec) {
    const ForwardLayout layout = forwardLayout(spec);
    if (layout.form == ForwardForm::Window) return emitWindowForward(spec, layout);
    const uint32_t rank = layout.rank;
    const uint32_t P = layout.packet_elements;
    // The ring's element: up to four floats, one or two of them a packet.
    const uint32_t VF = std::min<uint32_t>(P, 4);
    const uint32_t VP = P / VF;
    const std::string vec = VF == 4 ? "float4" : VF == 2 ? "float2" : "float";
    const uint32_t taps = layout.taps;
    const uint32_t L = layout.loads_per_row;
    const uint32_t walk_stride = spec.stride[0];
    const uint32_t ahead = layout.rows_ahead;

    const size_t operands = spec.epilogue.channel_operands.size();
    const uint32_t in_bytes = P * elementBytes(spec.input_dtype);
    const uint32_t out_bytes = P * elementBytes(spec.output_dtype);
    const std::string in_type = storageType(spec.input_dtype);
    const std::string out_type = storageType(spec.output_dtype);
    const std::string in_packet = packetType(in_bytes, spec.input_dtype);

    ForwardSource out;
    out.kernel_name = "thor_direct_convnd_forward";
    out.layout = layout;
    out.input_packet_bytes = in_bytes;
    out.output_packet_bytes = out_bytes;

    std::vector<DataType> dtypes = {spec.input_dtype, spec.filter_dtype, spec.output_dtype};
    dtypes.insert(dtypes.end(), spec.epilogue.channel_operands.begin(), spec.epilogue.channel_operands.end());

    std::ostringstream ss;
    const auto num = [](uint64_t value) { return std::to_string(value) + "LL"; };
    // Float j of a packet read as VP ring elements named <name>_0, <name>_1.
    const auto vecLane = [&](const std::string& name, uint32_t j) {
        static const char* const components[4] = {".x", ".y", ".z", ".w"};
        return name + "_" + std::to_string(j / VF) + (VF == 1 ? "" : components[j % VF]);
    };
    // `target` = a ring element of VF floats (value(i)), a component at a time: the kernel includes no header that
    // has the vector types' constructors.
    const auto assignVec = [&](const std::string& indent, const std::string& target, const std::function<std::string(uint32_t)>& value) {
        static const char* const components[4] = {".x", ".y", ".z", ".w"};
        if (VF == 1) {
            ss << indent << target << " = " << value(0) << ";\n";
            return;
        }
        ss << indent << "{\n";
        ss << indent << "  " << vec << " element;\n";
        for (uint32_t i = 0; i < VF; ++i) ss << indent << "  element" << components[i] << " = " << value(i) << ";\n";
        ss << indent << "  " << target << " = element;\n";
        ss << indent << "}\n";
    };

    ss << formatIncludes(dtypes) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(const " << in_type << "* x, const " << storageType(spec.filter_dtype) << "* filter";
    for (size_t i = 0; i < operands; ++i) ss << ", const " << storageType(spec.epilogue.channel_operands[i]) << "* e" << i;
    ss << ", " << out_type << "* y, unsigned int active_rows, unsigned int steps_per_lane) {\n";
    ss << "  constexpr long long CHANNELS = " << num(spec.channels) << ";\n";
    ss << "  constexpr long long PACKET = " << num(P) << ";\n";
    ss << "  constexpr long long BLOCK_PACKETS = " << num(layout.packets_per_block) << ";  // a slice\n";
    ss << "  constexpr long long SLICES = " << num(layout.slices) << ";\n";
    ss << "  constexpr long long VECS = " << num(VP) << ";  // ring elements a packet\n";
    ss << "  constexpr long long BLOCK_VECS = BLOCK_PACKETS * VECS;  // ring elements a slab position\n";
    for (uint32_t axis = 0; axis < rank; ++axis) {
        ss << "  constexpr long long IN_" << axis << " = " << num(spec.input_size[axis]) << ", OUT_" << axis << " = " << num(spec.output_size[axis])
           << ", STRIDE_" << axis << " = " << num(spec.stride[axis]) << ", DILATION_" << axis << " = " << num(spec.dilation[axis]) << ", PRE_"
           << axis << " = " << num(spec.pre_padding[axis]) << ";\n";
    }
    for (uint32_t axis = 1; axis < rank; ++axis) {
        ss << "  constexpr long long TILE_" << axis << " = " << num(layout.tile[axis - 1]) << ", TILES_" << axis << " = "
           << num(layout.tiles[axis - 1]) << ", SLAB_" << axis << " = " << num(layout.slab[axis - 1]) << ";\n";
    }
    ss << "  constexpr long long TILE_POSITIONS = " << num(layout.tile_positions) << ";\n";
    ss << "  constexpr long long SLAB_POSITIONS = " << num(layout.slab_positions) << ";\n";
    ss << "  constexpr long long SLAB_VECS = SLAB_POSITIONS * BLOCK_VECS;  // a row of the ring\n";
    ss << "  constexpr long long RING_ROWS = " << num(layout.ring_rows) << ";\n";
    ss << "  constexpr long long WARM_ROWS = " << num(layout.warm_rows) << ";  // the rows a step reads, first to last\n";
    ss << "  constexpr long long TAPS = " << num(taps) << ";\n";
    // Elements of x a step of the walk axis apart.
    ss << "  constexpr long long ROW_ELEMENTS = ";
    for (uint32_t axis = 1; axis < rank; ++axis) ss << "IN_" << axis << " * ";
    ss << "CHANNELS;\n";
    ss << "  __shared__ " << vec << " ring[RING_ROWS * SLAB_VECS];\n";
    if (!layout.filter_in_registers) ss << "  __shared__ " << vec << " taps[TAPS * BLOCK_VECS];  // tap t of the slice's channels at t * BLOCK_VECS\n";
    ss << "\n";

    // The block: a slice of the channels, a tile of the inner axes, a lane of the walk axis, a batch item.
    ss << "  unsigned long long block = blockIdx.x;\n";
    ss << "  const long long slice = static_cast<long long>(block % SLICES);\n";
    ss << "  block /= SLICES;\n";
    for (uint32_t axis = rank - 1; axis >= 1; --axis) {
        ss << "  const long long tile_" << axis << " = static_cast<long long>(block % TILES_" << axis << ");\n";
        ss << "  block /= TILES_" << axis << ";\n";
    }
    ss << "  const long long lane_steps = static_cast<long long>(steps_per_lane);\n";
    ss << "  const long long lanes = (OUT_0 + lane_steps - 1) / lane_steps;\n";
    ss << "  const long long item = static_cast<long long>(block / lanes);\n";
    ss << "  if (item >= static_cast<long long>(active_rows)) return;\n";
    ss << "  const long long step_begin = static_cast<long long>(block % lanes) * lane_steps;\n";
    ss << "  const long long step_end = (step_begin + lane_steps < OUT_0) ? (step_begin + lane_steps) : OUT_0;\n\n";

    // The thread: an output position of the tile and a packet of the slice. Threads past either take no part but
    // in the barriers.
    ss << "  const long long pos = threadIdx.x / BLOCK_PACKETS;\n";
    ss << "  const long long pk = threadIdx.x % BLOCK_PACKETS;\n";
    ss << "  const long long c0 = (slice * BLOCK_PACKETS + pk) * PACKET;\n";
    ss << "  const bool live = pos < TILE_POSITIONS && c0 < CHANNELS;\n";
    ss << "  const long long cw = live ? c0 : 0LL;\n";
    if (rank == 2) {
        ss << "  const long long p_1 = pos;\n";
    } else {
        ss << "  const long long p_1 = pos / TILE_2;\n";
        ss << "  const long long p_2 = pos % TILE_2;\n";
    }
    ss << "  bool stores = live;\n";
    for (uint32_t axis = 1; axis < rank; ++axis) {
        ss << "  const long long out_" << axis << " = tile_" << axis << " * TILE_" << axis << " + p_" << axis << ";\n";
        ss << "  stores = stores && out_" << axis << " < OUT_" << axis << ";\n";
        // The input position of the slab's first, on this axis.
        ss << "  const long long first_" << axis << " = tile_" << axis << " * TILE_" << axis << " * STRIDE_" << axis << " - PRE_" << axis << ";\n";
    }
    // Where the thread's first tap is in a row of the ring, and its output's packet at step 0.
    if (rank == 2) {
        ss << "  const long long own = (p_1 * STRIDE_1 * BLOCK_PACKETS + pk) * VECS;\n";
        ss << "  const long long y_own = (item * OUT_0 * OUT_1 + out_1) * CHANNELS + c0;\n";
        ss << "  constexpr long long Y_ROW_ELEMENTS = OUT_1 * CHANNELS;\n";
    } else {
        ss << "  const long long own = ((p_1 * STRIDE_1 * SLAB_2 + p_2 * STRIDE_2) * BLOCK_PACKETS + pk) * VECS;\n";
        ss << "  const long long y_own = ((item * OUT_0 * OUT_1 + out_1) * OUT_2 + out_2) * CHANNELS + c0;\n";
        ss << "  constexpr long long Y_ROW_ELEMENTS = OUT_1 * OUT_2 * CHANNELS;\n";
    }
    ss << "\n";

    // The slab positions the thread loads each row: position q is in the tensor or is zeros.
    for (uint32_t l = 0; l < L; ++l) {
        ss << "  const long long q_" << l << " = pos + " << num(l) << " * TILE_POSITIONS;\n";
        ss << "  const bool has_" << l << " = live && q_" << l << " < SLAB_POSITIONS;\n";
        if (rank == 2) {
            ss << "  const long long u_" << l << "_1 = first_1 + q_" << l << ";\n";
            ss << "  const bool in_" << l << " = has_" << l << " && u_" << l << "_1 >= 0 && u_" << l << "_1 < IN_1;\n";
            ss << "  const long long x_" << l << " = item * IN_0 * ROW_ELEMENTS + u_" << l << "_1 * CHANNELS + c0;\n";
        } else {
            ss << "  const long long u_" << l << "_1 = first_1 + q_" << l << " / SLAB_2;\n";
            ss << "  const long long u_" << l << "_2 = first_2 + q_" << l << " % SLAB_2;\n";
            ss << "  const bool in_" << l << " = has_" << l << " && u_" << l << "_1 >= 0 && u_" << l << "_1 < IN_1 && u_" << l << "_2 >= 0 && u_" << l
               << "_2 < IN_2;\n";
            ss << "  const long long x_" << l << " = item * IN_0 * ROW_ELEMENTS + (u_" << l << "_1 * IN_2 + u_" << l << "_2) * CHANNELS + c0;\n";
        }
        ss << "  const long long ring_" << l << " = (q_" << l << " * BLOCK_PACKETS + pk) * VECS;\n";
    }
    ss << "\n";

    // The thread's filter taps (where they are in registers) and its operands, read once.
    if (layout.filter_in_registers) {
        for (uint32_t t = 0; t < taps; ++t) {
            for (uint32_t j = 0; j < P; ++j) {
                ss << "  const float w" << t << "_" << j << " = "
                   << decode("filter[(cw + " + num(j) + ") * TAPS + " + num(spec.filter_flipped ? taps - 1 - t : t) + "]", spec.filter_dtype) << ";\n";
            }
        }
    }
    for (size_t i = 0; i < operands; ++i) {
        for (uint32_t j = 0; j < P; ++j) {
            ss << "  const float e" << i << "_" << j << " = "
               << decode("e" + std::to_string(i) + "[cw + " + num(j) + "]", spec.epilogue.channel_operands[i]) << ";\n";
        }
    }
    ss << "\n";

    // One packet of row `row` at the thread's slab position l: declared as `name`, loaded where `guard` holds and the
    // position is in the tensor, else zeros.
    const auto emitLoad = [&](const std::string& indent, const std::string& name, uint32_t l, const std::string& row, const std::string& guard) {
        ss << indent << in_packet << " " << name << "{};\n";
        ss << indent << "if (" << guard << "in_" << l << " && " << row << " >= 0 && " << row << " < IN_0) " << name << " = ";
        const std::string address = "x + (x_" + std::to_string(l) + " + " + row + " * ROW_ELEMENTS)";
        if (in_bytes == elementBytes(spec.input_dtype)) {
            ss << "*(" << address << ");\n";
        } else {
            ss << "*reinterpret_cast<const " << in_packet << "*>(" << address << ");\n";
        }
    };
    // That packet, decoded, to row `ring_row` of the ring.
    const auto emitRingStore = [&](const std::string& indent, const std::string& name, uint32_t l, const std::string& ring_row) {
        for (uint32_t v = 0; v < VP; ++v) {
            assignVec(indent, "ring[" + ring_row + " * SLAB_VECS + ring_" + std::to_string(l) + " + " + num(v) + "]", [&](uint32_t i) {
                return decode(packetLane(name, in_bytes, spec.input_dtype, v * VF + i, /*for_write=*/false), spec.input_dtype);
            });
        }
    };

    // Before the lane's first step: the rows it reads, and the filter where it is in shared memory.
    ss << "  for (long long r = 0; r < WARM_ROWS; ++r) {\n";
    ss << "    const long long row = step_begin * STRIDE_0 - PRE_0 + r;\n";
    ss << "    const long long ring_row = (step_begin * STRIDE_0 + r) % RING_ROWS;\n";
    for (uint32_t l = 0; l < L; ++l) {
        ss << "    if (has_" << l << ") {\n";
        emitLoad("      ", "packet", l, "row", "");
        emitRingStore("      ", "packet", l, "ring_row");
        ss << "    }\n";
    }
    ss << "  }\n";
    if (!layout.filter_in_registers) {
        ss << "  for (long long v = threadIdx.x; v < TAPS * BLOCK_VECS; v += blockDim.x) {\n";
        ss << "    const long long t = v / BLOCK_VECS;\n";
        ss << "    const long long c = slice * BLOCK_PACKETS * PACKET + (v % BLOCK_VECS) * " << num(VF) << ";\n";
        // A slice past the channels' end (the last one) has zeros there.
        ss << "    " << vec << " w{};\n";
        ss << "    if (c < CHANNELS) {\n";
        assignVec("      ", "w", [&](uint32_t i) { return decode(spec.filter_flipped ? "filter[(c + " + num(i) + ") * TAPS + (TAPS - 1 - t)]" : "filter[(c + " + num(i) + ") * TAPS + t]", spec.filter_dtype); });
        ss << "    }\n";
        ss << "    taps[v] = w;\n";
        ss << "  }\n";
    }
    // The loads of the rows that enter at the lane's next steps, issued now: they wait in registers, oldest first.
    for (uint32_t a = 0; a + 1 < ahead; ++a) {
        for (uint32_t rr = 0; rr < walk_stride; ++rr) {
            for (uint32_t l = 0; l < L; ++l) {
                emitLoad("  ", "ahead_" + std::to_string(a) + "_" + std::to_string(rr) + "_" + std::to_string(l), l,
                         "((step_begin + " + num(a) + ") * STRIDE_0 - PRE_0 + WARM_ROWS + " + num(rr) + ")",
                         "step_begin + " + num(a + 1) + " < step_end && ");
            }
        }
    }
    ss << "  __syncthreads();\n\n";

    // The offset of tap t from the thread's first, in ring elements within a row; and its walk tap.
    const auto tapOffset = [&](uint32_t t) {
        // t = (t_0 * K_1 + t_1) [* K_2 + t_2]
        uint64_t offset = 0;
        if (rank == 2) {
            const uint32_t t1 = t % spec.kernel[1];
            offset = static_cast<uint64_t>(t1) * spec.dilation[1];
        } else {
            const uint32_t t2 = t % spec.kernel[2];
            const uint32_t t1 = (t / spec.kernel[2]) % spec.kernel[1];
            offset = static_cast<uint64_t>(t1) * spec.dilation[1] * layout.slab[1] + static_cast<uint64_t>(t2) * spec.dilation[2];
        }
        return offset * layout.packets_per_block * VP;
    };
    const uint32_t inner_taps = taps / spec.kernel[0];

    ss << "  for (long long step = step_begin; step < step_end; ++step) {\n";
    ss << "    const long long base = step * STRIDE_0;  // the first row the step reads, PRE_0 before it counted\n";
    // The rows that enter `ahead` steps on: their loads issued before the sums. The next step's rows go into the ring
    // after the sums: these where ahead is 1, else the oldest waiting.
    ss << "    const bool more = step + 1 < step_end;\n";
    for (uint32_t rr = 0; rr < walk_stride; ++rr) {
        for (uint32_t l = 0; l < L; ++l) {
            emitLoad("    ", "next_" + std::to_string(rr) + "_" + std::to_string(l), l,
                     "(base + " + num(static_cast<uint64_t>(ahead - 1) * walk_stride) + " - PRE_0 + WARM_ROWS + " + num(rr) + ")",
                     "step + " + num(ahead) + " < step_end && ");
        }
    }
    ss << "    if (stores) {\n";
    for (uint32_t t0 = 0; t0 < spec.kernel[0]; ++t0) {
        ss << "      const " << vec << "* const row_" << t0 << " = ring + ((base + " << num(static_cast<uint64_t>(t0) * spec.dilation[0])
           << ") % RING_ROWS) * SLAB_VECS + own;\n";
    }
    if (!layout.filter_in_registers) ss << "      const " << vec << "* const tap = taps + pk * VECS;\n";
    for (uint32_t t = 0; t < taps; ++t) {
        const uint32_t t0 = t / inner_taps;
        const std::string value = "v" + std::to_string(t);
        const std::string weight = "w" + std::to_string(t);
        for (uint32_t v = 0; v < VP; ++v) {
            ss << "      const " << vec << " " << value << "_" << v << " = row_" << t0 << "[" << num(tapOffset(t) + v) << "];\n";
            if (!layout.filter_in_registers)
                ss << "      const " << vec << " " << weight << "_" << v << " = tap[" << num(static_cast<uint64_t>(t) * layout.packets_per_block * VP + v)
                   << "];\n";
        }
        for (uint32_t j = 0; j < P; ++j) {
            const std::string w = layout.filter_in_registers ? weight + "_" + std::to_string(j) : vecLane(weight, j);
            if (t == 0) {
                ss << "      float acc_" << j << " = " << w << " * " << vecLane(value, j) << ";\n";
            } else {
                ss << "      acc_" << j << " = fmaf(" << w << ", " << vecLane(value, j) << ", acc_" << j << ");\n";
            }
        }
    }
    epilogueAndStore(ss, "      ", P, spec.epilogue, spec.output_dtype, "y + (y_own + step * Y_ROW_ELEMENTS)");
    ss << "    }\n";
    ss << "    if (more) {\n";
    for (uint32_t rr = 0; rr < walk_stride; ++rr) {
        for (uint32_t l = 0; l < L; ++l) {
            const std::string suffix = "_" + std::to_string(rr) + "_" + std::to_string(l);
            ss << "      if (has_" << l << ") {\n";
            emitRingStore("        ", (ahead == 1 ? "next" : "ahead_0") + suffix, l, "((base + WARM_ROWS + " + num(rr) + ") % RING_ROWS)");
            ss << "      }\n";
        }
    }
    ss << "    }\n";
    for (uint32_t a = 0; a + 1 < ahead; ++a) {
        for (uint32_t rr = 0; rr < walk_stride; ++rr) {
            for (uint32_t l = 0; l < L; ++l) {
                const std::string suffix = "_" + std::to_string(rr) + "_" + std::to_string(l);
                ss << "    ahead_" << a << suffix << " = " << (a + 2 < ahead ? "ahead_" + std::to_string(a + 1) : std::string("next")) << suffix << ";\n";
            }
        }
    }
    ss << "    __syncthreads();\n";
    ss << "  }\n";
    ss << "}\n";

    out.source = ss.str();
    return out;
}

}  // namespace ThorImplementation::DirectConvNd
