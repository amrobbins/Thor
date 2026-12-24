#include "Utilities/Expression/Fp8UnfoldStoreSource.h"

#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/RoundingSource.h"
#include "Utilities/Expression/DirectConvSourceText.h"

#include <functional>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace ThorImplementation::Fp8UnfoldStore {

using namespace DirectConvText;

namespace {

std::string text(uint64_t value) { return std::to_string(value); }

// Where position s goes along one axis for each of the kernel's offsets: s - offset, around the edge where that is
// outside, and whether it was inside.
void axisTargets(std::ostringstream& ss, const std::string& name, uint32_t kernel, uint32_t size) {
    const int reach = static_cast<int>(kernel / 2);
    for (uint32_t k = 0; k < kernel; ++k) {
        const int offset = static_cast<int>(k) - reach;
        const std::string at = name + "_to_" + text(k), in = name + "_in_" + text(k);
        if (offset == 0) {
            ss << "    const bool " << in << " = true;\n    const unsigned int " << at << " = " << name << ";\n";
        } else if (offset > 0) {
            ss << "    const bool " << in << " = " << name << " >= " << offset << "u;\n";
            ss << "    const unsigned int " << at << " = " << in << " ? " << name << " - " << offset << "u : " << name << " + "
               << size - static_cast<uint32_t>(offset) << "u;\n";
        } else {
            const uint32_t back = static_cast<uint32_t>(-offset);
            ss << "    const bool " << in << " = " << name << " + " << back << "u < " << size << "u;\n";
            ss << "    const unsigned int " << at << " = " << in << " ? " << name << " + " << back << "u : " << name << " + " << back << "u - "
               << size << "u;\n";
        }
    }
}

// The two axes of a spec that is not same(); it has them (refusal).
struct Plans {
    AxisPlan h, w;
    [[nodiscard]] uint64_t positions() const { return static_cast<uint64_t>(h.count) * w.count; }
};
Plans plansOf(const Spec& spec) {
    return {axisPlan(spec.height, spec.kernel_height, spec.stride_height, spec.paddingHeight(), spec.outHeight()).value(),
            axisPlan(spec.width, spec.kernel_width, spec.stride_width, spec.paddingWidth(), spec.outWidth()).value()};
}

// The image's positions that get warps: all of them, or the taken rows by the taken columns.
uint64_t takenPositions(const Spec& spec) { return spec.same() ? spec.positions() : plansOf(spec).positions(); }

uint64_t tiles(const Spec& spec, uint64_t images) {
    return takenPositions(spec) * ((images + kTile - 1) / kTile) * spec.channelTiles();
}

// Not same(): for each of the kernel's offsets along one axis, whether the tile's row is stored in that plane at all, as
// what (its own bytes, or the plane's zeros), and at which of the planes' rows.
void axisStores(std::ostringstream& ss, const std::string& name, const AxisPlan& plan, uint32_t kernel, uint32_t stride, uint32_t padding,
                uint32_t out) {
    for (uint32_t k = 0; k < kernel; ++k) {
        const std::string at = name + "_to_" + text(k), in = name + "_in_" + text(k), stored = name + "_do_" + text(k), over = name + "_over_" + text(k);
        const int shift = static_cast<int>(padding) - static_cast<int>(k);
        ss << "    const int " << over << " = static_cast<int>(" << name << ")" << (shift < 0 ? " - " : " + ") << (shift < 0 ? -shift : shift) << ";\n";
        ss << "    const bool " << in << " = " << over << " >= 0";
        if (stride > 1) ss << " && " << over << " % " << stride << " == 0";
        ss << " && " << over << " / " << stride << " < " << out << ";\n";
        ss << "    const bool " << stored << " = " << in;
        for (const AxisPlan::Zero& zero : plan.zeros[k]) ss << " || " << name << " == " << zero.from << "u";
        ss << ";\n";
        ss << "    const unsigned int " << at << " = " << in << " ? static_cast<unsigned int>(" << over << ") / " << stride << "u : ";
        for (const AxisPlan::Zero& zero : plan.zeros[k]) ss << name << " == " << zero.from << "u ? " << zero.to << "u : ";
        ss << "0u;\n";
    }
}

// Positions to the next multiple of 32: a run of the scratch along rows.
uint64_t paddedPositions(const Spec& spec) { return (spec.positions() + kTile - 1) / kTile * kTile; }

// Tiles of the GEMM's scales: 128 outer indices by 4 blocks of K.
uint64_t scaleTiles(uint64_t bytes) { return bytes / 512; }

}  // namespace

std::optional<AxisPlan> axisPlan(uint32_t size, uint32_t kernel, uint32_t stride, uint32_t padding, uint32_t out, const char** refusal) {
    const auto refuse = [&](const char* why) -> std::optional<AxisPlan> {
        if (refusal != nullptr) *refusal = why;
        return std::nullopt;
    };
    if (size == 0 || kernel == 0 || stride == 0 || out == 0) return refuse("an empty axis");
    if (out > size) return refuse("the planes have more positions along an axis than the image");
    // Offset k's plane holds the image's row r at the planes' row (r + padding - k) / stride.
    const auto holds = [&](uint32_t k, uint32_t r) {
        const int64_t over = static_cast<int64_t>(r) + padding - k;
        return over >= 0 && over % stride == 0 && over / stride < out;
    };
    std::vector<bool> taken(size, false);
    for (uint32_t r = 0; r < size; ++r)
        for (uint32_t k = 0; k < kernel && !taken[r]; ++k) taken[r] = holds(k, r);
    AxisPlan plan;
    plan.zeros.resize(kernel);
    for (uint32_t k = 0; k < kernel; ++k) {
        // The planes' rows that are 0 at this offset, each to a row of the image that the plane holds nowhere: one that has
        // warps anyway where there is one.
        std::vector<uint32_t> empty;
        for (uint32_t row = 0; row < out; ++row) {
            const int64_t at = static_cast<int64_t>(row) * stride + k - padding;
            if (at < 0 || at >= size) empty.push_back(row);
        }
        size_t next = 0;
        for (const bool other : {false, true})
            for (uint32_t r = 0; r < size && next < empty.size(); ++r)
                if (taken[r] != other && !holds(k, r)) plan.zeros[k].push_back({r, empty[next++]});
        // out <= size: there are as many such rows as the plane has zeros.
        for (const AxisPlan::Zero& zero : plan.zeros[k]) taken[zero.from] = true;
    }
    std::vector<uint32_t> rows;
    for (uint32_t r = 0; r < size; ++r)
        if (taken[r]) rows.push_back(r);
    if (rows.empty()) return refuse("the planes hold nothing of the image");
    plan.first = rows.front();
    plan.step = rows.size() > 1 ? rows[1] - rows[0] : 1;
    plan.count = static_cast<uint32_t>(rows.size());
    for (size_t r = 0; r < rows.size(); ++r)
        if (rows[r] != plan.first + r * plan.step) return refuse("the image's rows that have warps are not evenly spaced: the kernel is narrower than its stride with more than one tap along an "
                          "axis, or is padded past the image");
    return plan;
}

const char* refusal(const Spec& spec) {
    if (!isValueDType(spec.input_dtype)) return "x is FP32, FP16 or BF16";
    if (spec.channels == 0 || spec.channels % kChannelStep != 0) return "the channels are a multiple of 16";
    if (spec.rows_by_image && (!spec.along_rows.has_value() || !spec.same() || spec.taps() != 1 || spec.reversed))
        return "a row is an image only along rows, with a 1 x 1 kernel at stride 1, not reversed";
    if (spec.height == 0 || spec.width == 0 || spec.positions() > (1ULL << 30)) return "the image's size";
    if (spec.kernel_height == 0 || spec.kernel_width == 0) return "the kernel has taps";
    if (static_cast<uint64_t>(spec.kernel_height) * spec.kernel_width > kMaxTaps) return "too many taps";
    if (spec.rowsColumns() > (1ULL << 31)) return "too many channels";
    if (!spec.along_rows.has_value() && !spec.along_columns.has_value()) return "it stores a tensor along rows, along columns, or both";
    for (const std::optional<DataType>& fp8 : {spec.along_rows, spec.along_columns})
        if (fp8.has_value() && !isFp8DType(fp8.value())) return "a block-scaled tensor is FP8";
    if (spec.same()) {
        if (spec.kernel_height / 2 > spec.height || spec.kernel_width / 2 > spec.width) return "the kernel reaches past the whole image";
        return nullptr;
    }
    if (spec.stride_height == 0 || spec.stride_width == 0) return "the stride is 1 or more";
    if (spec.paddingHeight() >= spec.kernel_height || spec.paddingWidth() >= spec.kernel_width) return "the padding is less than the kernel's side";
    if (spec.reversed) return "strided or padded otherwise than by half, nothing is reversed";
    if (spec.along_columns.has_value() && !spec.columns_unfolded) return "strided or padded otherwise than by half, the tensor along columns is the planes";
    const char* why = nullptr;
    if (!axisPlan(spec.height, spec.kernel_height, spec.stride_height, spec.paddingHeight(), spec.outHeight(), &why).has_value()) return why;
    if (!axisPlan(spec.width, spec.kernel_width, spec.stride_width, spec.paddingWidth(), spec.outWidth(), &why).has_value()) return why;
    return nullptr;
}

void validate(const Spec& spec) {
    if (const char* why = refusal(spec)) throw std::invalid_argument(std::string("FP8 unfold: ") + why + ".");
}

uint64_t gridBlocks(const Spec& spec, uint64_t images) {
    return (tiles(spec, images) + kWarpsPerBlock - 1) / kWarpsPerBlock;
}

uint64_t scalesGridBlocks(const Spec& spec, uint64_t images) {
    const uint64_t count = (spec.along_rows.has_value() ? scaleTiles(alongRowsScaleBytes(spec, images)) : 0) +
                           (spec.along_columns.has_value() ? scaleTiles(alongColumnsScaleBytes(spec, images)) : 0);
    return (count + kWarpsPerBlock - 1) / kWarpsPerBlock;
}

uint64_t rowsScratchBytes(const Spec& spec, uint64_t images) {
    return spec.along_rows.has_value() ? (images + kTile - 1) / kTile * kTile * spec.channelTiles() * paddedPositions(spec) : 0;
}

uint64_t scratchBytes(const Spec& spec, uint64_t images) {
    return rowsScratchBytes(spec, images) + (spec.along_columns.has_value() ? tiles(spec, images) * kTile : 0);
}

uint64_t alongRowsRows(const Spec& spec, uint64_t images) { return spec.rows_by_image ? images : images * spec.outPositions(); }
uint64_t alongColumnsRows(const Spec& spec, uint64_t images) { return (images + kTile - 1) / kTile * kTile * spec.outPositions(); }
uint64_t alongRowsScaleBytes(const Spec& spec, uint64_t images) {
    return thor::rounding::ue8m0ScaleBytes(alongRowsRows(spec, images), spec.rowsColumns());
}
uint64_t alongColumnsScaleBytes(const Spec& spec, uint64_t images) {
    return thor::rounding::ue8m0ScaleBytes(spec.columnsColumns(), alongColumnsRows(spec, images));
}

namespace {

// The second kernel: a warp a tile of 512 bytes of the GEMM's scales (128 outer indices by 4 blocks of K), the tiles of
// the planes along rows and then those of the tensor along columns; a lane its 16 bytes, those of the outer indices
// 32 apart from its own (Rounding.h, ue8m0ScaleOffset). A scale is the one of the block of x it came from, or 0.
std::string scalesSource(const Spec& spec, const std::string& kernel_name) {
    // The planes' positions; where the spec is same() they are the image's.
    const uint64_t positions = spec.outPositions(), channel_tiles = spec.channelTiles();
    const bool same = spec.same();
    const Plans plans = same ? Plans{} : plansOf(spec);
    std::ostringstream ss;
    ss << "extern \"C\" __global__\nvoid " << kernel_name << "(";
    if (spec.along_rows.has_value()) ss << "const unsigned char* sr, unsigned char* yr_scales, ";
    if (spec.along_columns.has_value()) ss << "const unsigned char* sc, unsigned char* yc_scales, ";
    ss << "unsigned int images) {\n";
    ss << "    const unsigned int lane = threadIdx.x & 31u;\n";
    ss << "    unsigned long long tile = static_cast<unsigned long long>(blockIdx.x) * " << kWarpsPerBlock << "ull + (threadIdx.x >> 5);\n";
    ss << "    const unsigned int image_blocks = (images + 31u) / 32u;\n";
    // The position whose planes a row holds: the row's own, or with the positions reversed the one as far from the end.
    const auto taken = [&](const std::string& position) {
        return spec.reversed ? text(positions - 1) + "u - " + position : position;
    };
    // One tensor's tiles. place: what (outer, block) is, its tap and position among them; at: where in scratch the scale
    // of the block at position `source` lies.
    const auto tensor = [&](const std::string& from, const std::string& to, const std::string& outers, const std::string& blocks,
                            const std::vector<std::string>& place, bool unfolded, const std::string& at) {
        ss << "    {\n";
        ss << "        const unsigned long long outers = " << outers << ", blocks = " << blocks << ";\n";
        ss << "        const unsigned long long across = (blocks + 3ull) / 4ull, tiles = (outers + 127ull) / 128ull * across;\n";
        ss << "        if (tile < tiles) {\n";
        ss << "            const unsigned long long outer0 = tile / across * 128ull + lane, block0 = tile % across * 4ull;\n";
        // Every place first and then every load, whether or not there is a scale to read (place 0 where not): the 16 loads
        // go out together, where a load behind a branch waits for the one before it.
        ss << "            unsigned long long from[16];\n";
        ss << "            bool inside[16];\n";
        ss << "            for (unsigned int k = 0; k < 16u; ++k) {\n";
        ss << "                const unsigned long long outer = outer0 + k / 4u * 32u;\n";
        ss << "                const unsigned int block = static_cast<unsigned int>(block0) + k % 4u;  // under 2^32: Fp8UnfoldStoreKernel::run\n";
        ss << "                bool in = outer < outers && block < blocks;\n";
        for (const std::string& line : place) ss << "                " << line << "\n";
        if (!same) {
            // The image's position that is the tap's neighbour of the planes' position, and which of the taken ones it is.
            ss << "                const int h = static_cast<int>(position / " << spec.outWidth() << "u * " << spec.stride_height << "u + tap / "
               << spec.kernel_width << "u) - " << spec.paddingHeight() << ";\n";
            ss << "                const int w = static_cast<int>(position % " << spec.outWidth() << "u * " << spec.stride_width << "u + tap % "
               << spec.kernel_width << "u) - " << spec.paddingWidth() << ";\n";
            ss << "                in = in && h >= 0 && h < " << spec.height << " && w >= 0 && w < " << spec.width << ";\n";
            ss << "                const unsigned int source = static_cast<unsigned int>(h * " << spec.width << " + w);\n";
            ss << "                const unsigned int taken = static_cast<unsigned int>((h - " << plans.h.first << ") / " << plans.h.step << " * "
               << plans.w.count << " + (w - " << plans.w.first << ") / " << plans.w.step << ");\n";
        } else if (unfolded) {
            ss << "                const int h = static_cast<int>(position / " << spec.width << "u + tap / " << spec.kernel_width << "u) - "
               << spec.kernel_height / 2 << ";\n";
            ss << "                const int w = static_cast<int>(position % " << spec.width << "u + tap % " << spec.kernel_width << "u) - "
               << spec.kernel_width / 2 << ";\n";
            ss << "                in = in && h >= 0 && h < " << spec.height << " && w >= 0 && w < " << spec.width << ";\n";
            ss << "                const unsigned int source = static_cast<unsigned int>(h * " << spec.width << " + w);\n";
        } else {
            ss << "                const unsigned int source = position;\n";
        }
        ss << "                inside[k] = in;\n";
        ss << "                from[k] = in ? " << at << " : 0ull;\n";
        ss << "            }\n";
        for (uint32_t k = 0; k < 16; ++k) ss << "            const unsigned int scale_" << k << " = " << from << "[from[" << k << "]];\n";
        ss << "            uint4 bytes;\n";
        for (uint32_t word = 0; word < 4; ++word) {
            ss << "            bytes." << "xyzw"[word] << " = ";
            for (uint32_t b = 0; b < 4; ++b) {
                const uint32_t k = word * 4 + b;
                ss << (b == 0 ? "" : " | ") << "(inside[" << k << "] ? scale_" << k << " : 0u)" << (b == 0 ? "" : " << " + text(8 * b));
            }
            ss << ";\n";
        }
        ss << "            *reinterpret_cast<uint4*>(" << to << " + tile * 512ull + lane * 16u) = bytes;\n";
        ss << "            return;\n";
        ss << "        }\n";
        ss << "        tile -= tiles;\n";
        ss << "    }\n";
    };
    const std::string rows_at = "(static_cast<unsigned long long>(image) * " + text(channel_tiles) + "ull + channel_tile) * " +
                                text(paddedPositions(spec)) + "ull + source";
    if (spec.along_rows.has_value() && spec.rows_by_image)
        // A row is an image, and K its positions' channels: block position * tiles + tile.
        tensor("sr", "yr_scales", "images", text(positions * channel_tiles) + "ull",
               {"const unsigned int image = static_cast<unsigned int>(outer);",
                "const unsigned int position = block / " + text(channel_tiles) + "u;",
                "const unsigned int channel_tile = block % " + text(channel_tiles) + "u;"},
               /*unfolded=*/false, rows_at);
    else if (spec.along_rows.has_value())
        tensor("sr", "yr_scales", "images * " + text(positions) + "ull", text(spec.taps() * channel_tiles) + "ull",
               {"const unsigned int image = static_cast<unsigned int>(outer / " + text(positions) + "ull);",
                "const unsigned int position = " + taken("static_cast<unsigned int>(outer % " + text(positions) + "ull)") + ";",
                "const unsigned int tap = block / " + text(channel_tiles) + "u;",
                "const unsigned int channel_tile = block % " + text(channel_tiles) + "u;"},
               /*unfolded=*/true,
               "(static_cast<unsigned long long>(image) * " + text(channel_tiles) + "ull + channel_tile) * " + text(paddedPositions(spec)) +
                   "ull + source");
    if (spec.along_columns.has_value()) {
        std::vector<std::string> place = {"const unsigned int position = " + taken("block / image_blocks") + ";",
                                          "const unsigned int image_block = block % image_blocks;",
                                          "const unsigned int channel = static_cast<unsigned int>(outer % " + text(spec.channels) + "ull);",
                                          "const unsigned int channel_tile = channel / 32u, owner = channel % 32u;"};
        if (spec.columns_unfolded) place.push_back("const unsigned int tap = static_cast<unsigned int>(outer / " + text(spec.channels) + "ull);");
        // The first kernel left a tile's scales by which of its positions the tile's is.
        tensor("sc", "yc_scales", text(spec.columnsColumns()) + "ull", text(positions) + "ull * image_blocks", place, spec.columns_unfolded,
               std::string("((static_cast<unsigned long long>(") + (same ? "source" : "taken") + ") * image_blocks + image_block) * " +
                   text(channel_tiles) + "ull + channel_tile) * 32ull + owner");
    }
    ss << "}\n";
    return ss.str();
}

}  // namespace

// Value k of a lane is its image of step k / P, its channel k % P.
Source emit(const Spec& spec) {
    validate(spec);
    const bool rows_store = spec.along_rows.has_value();
    const bool columns_store = spec.along_columns.has_value();
    const thor::rounding::Fp8BlockStoreText yr{"yr", rows_store && spec.along_rows.value() == DataType::FP8_E5M2};
    const thor::rounding::Fp8BlockStoreText yc{"yc", columns_store && spec.along_columns.value() == DataType::FP8_E5M2};
    const uint32_t P = 16U / elementBytes(spec.input_dtype);  // channels a lane holds: 16 bytes of x
    const uint32_t lanes_a_row = kTile / P;
    const uint32_t steps = lanes_a_row;  // of P images each
    const uint32_t taps = spec.taps();
    const uint32_t centre = taps / 2;
    const uint64_t channels = spec.channels;
    const uint64_t channel_tiles = spec.channelTiles();
    const uint64_t positions = spec.positions();
    // Channels that are 16 more than a multiple of 32: the last tile of them is half a tile.
    const bool half_tile = channels % kTile != 0;
    const bool same = spec.same();
    const Plans plans = same ? Plans{} : plansOf(spec);
    const uint32_t out_width = spec.outWidth();
    // Shared memory a warp, as the block store lays it: every access a bank a lane.
    const uint32_t row_parts = steps * (kTile + 1);
    const uint32_t column_stride = kTile + lanes_a_row;
    const uint32_t column_parts = P * column_stride;

    std::vector<DataType> dtypes = {spec.input_dtype};
    if (rows_store) dtypes.push_back(spec.along_rows.value());
    if (columns_store) dtypes.push_back(spec.along_columns.value());

    Source out;
    out.kernel_name = "thor_fp8_unfold_store";
    std::ostringstream ss;
    ss << formatIncludes(dtypes) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(const " << storageType(spec.input_dtype) << "* z";
    if (rows_store) ss << ", " << yr.storage() << "* yr, unsigned char* sr";
    if (columns_store) ss << ", " << yc.storage() << "* yc, unsigned char* sc";
    ss << ", unsigned int images) {\n";

    ss << "    // A warp a tile: " << kTile << " images at one position by " << kTile << " channels; " << lanes_a_row << " lanes an image, " << P
       << " channels each; " << P << " images a step, " << steps << " steps.\n";
    ss << "    const unsigned int lane = threadIdx.x & " << kTile - 1 << "u;\n";
    ss << "    const unsigned int warp = threadIdx.x >> 5;\n";
    ss << "    const unsigned long long tile = static_cast<unsigned long long>(blockIdx.x) * " << kWarpsPerBlock << "ull + warp;\n";
    ss << "    const unsigned int image_blocks = (images + " << kTile - 1 << "u) / " << kTile << "u;\n";
    ss << "    const unsigned int tile_channel = static_cast<unsigned int>(tile % " << channel_tiles << "ull);\n";
    ss << "    const unsigned long long strip = tile / " << channel_tiles << "ull;\n";
    ss << "    if (strip >= " << (same ? positions : plans.positions()) << "ull * image_blocks) return;\n";
    ss << "    const unsigned int tile_image = static_cast<unsigned int>(strip % image_blocks);\n";
    if (same) {
        ss << "    const unsigned int position = static_cast<unsigned int>(strip / image_blocks);\n";
        ss << "    const unsigned int h = position / " << spec.width << "u;\n";
        ss << "    const unsigned int w = position % " << spec.width << "u;\n";
    } else {
        ss << "    const unsigned int taken = static_cast<unsigned int>(strip / image_blocks);  // which of the image's positions that have warps\n";
        ss << "    const unsigned int h = " << plans.h.first << "u + taken / " << plans.w.count << "u * " << plans.h.step << "u;\n";
        ss << "    const unsigned int w = " << plans.w.first << "u + taken % " << plans.w.count << "u * " << plans.w.step << "u;\n";
        ss << "    const unsigned int position = h * " << spec.width << "u + w;\n";
    }
    ss << "    const unsigned int g = lane % " << lanes_a_row << "u;  // which of an image's lanes\n";
    ss << "    const unsigned int p = lane / " << lanes_a_row << "u;  // which of a step's images\n";
    ss << "    const unsigned int c0 = tile_channel * " << kTile << "u;\n";
    ss << "    const unsigned int c = c0 + g * " << P << "u;  // the lane's first channel\n";
    if (half_tile) ss << "    const bool channel_in = c < " << channels << "u;  // not the upper half of the channels' last tile\n";
    for (uint32_t i = 0; i < steps; ++i) {
        ss << "    const unsigned long long image_" << i << " = tile_image * " << kTile << "u + p + " << i * P << "u;\n";
        ss << "    const bool image_in_" << i << " = image_" << i << " < images;\n";
    }
    for (uint32_t k = 0; k < kTile; ++k) ss << (k % 8 == 0 ? "    float " : "") << "u_" << k << " = 0.0f" << (k % 8 == 7 ? ";\n" : ", ");
    for (uint32_t i = 0; i < steps; ++i) {
        const std::string type = packetType(16, spec.input_dtype), packet = "x_" + text(i);
        ss << "    if (image_in_" << i << (half_tile ? " && channel_in" : "") << ") {\n";
        ss << "        const " << type << " " << packet << " = *reinterpret_cast<const " << type << "*>(z + (image_" << i << " * " << positions
           << "ull + position) * " << channels << "ull + c);\n";
        for (uint32_t q = 0; q < P; ++q)
            ss << "        u_" << i * P + q << " = " << decode(packetLane(packet, 16, spec.input_dtype, q, /*for_write=*/false), spec.input_dtype)
               << ";\n";
        ss << "    }\n";
    }

    // Where the tile's position goes in each plane.
    if (same) {
        axisTargets(ss, "h", spec.kernel_height, spec.height);
        axisTargets(ss, "w", spec.kernel_width, spec.width);
    } else {
        axisStores(ss, "h", plans.h, spec.kernel_height, spec.stride_height, spec.paddingHeight(), spec.outHeight());
        axisStores(ss, "w", plans.w, spec.kernel_width, spec.stride_width, spec.paddingWidth(), spec.outWidth());
    }
    for (uint32_t t = 0; t < taps; ++t) {
        const std::string kh = text(t / spec.kernel_width), kw = text(t % spec.kernel_width);
        if (!same) ss << "    const bool do_" << t << " = h_do_" << kh << " && w_do_" << kw << ";\n";
        ss << "    const bool in_" << t << " = h_in_" << kh << " && w_in_" << kw << ";\n";
        ss << "    const unsigned int to_" << t << " = " << (spec.reversed ? text(positions - 1) + "u - (" : "") << "h_to_" << kh << " * "
           << out_width << "u + w_to_" << kw << (spec.reversed ? ")" : "") << ";\n";
    }

    // The amax of the lane's part of each block, to shared memory.
    if (rows_store) {
        ss << "    __shared__ float row_parts[" << kWarpsPerBlock * row_parts << "];\n";
        ss << "    __shared__ float row_reciprocals[" << kWarpsPerBlock * kTile << "];\n";
        ss << "    float* const rp = row_parts + warp * " << row_parts << "u;\n";
        ss << "    float* const rr = row_reciprocals + warp * " << kTile << "u;\n";
        for (uint32_t i = 0; i < steps; ++i) {
            std::vector<std::string> part;
            for (uint32_t q = 0; q < P; ++q) part.push_back("u_" + text(i * P + q));
            ss << yr.amax("row_part_" + text(i), part, "    ");
            ss << "    rp[" << i * (kTile + 1) << "u + lane] = row_part_" << i << ";\n";
        }
    }
    if (columns_store) {
        ss << "    __shared__ float column_parts[" << kWarpsPerBlock * column_parts << "];\n";
        ss << "    __shared__ float column_reciprocals[" << kWarpsPerBlock * kTile << "];\n";
        ss << "    float* const cp = column_parts + warp * " << column_parts << "u;\n";
        ss << "    float* const cr = column_reciprocals + warp * " << kTile << "u;\n";
        for (uint32_t q = 0; q < P; ++q) {
            std::vector<std::string> part;
            for (uint32_t i = 0; i < steps; ++i) part.push_back("u_" + text(i * P + q));
            ss << yc.amax("column_part_" + text(q), part, "    ");
            ss << "    cp[" << q * column_stride << "u + lane] = column_part_" << q << ";\n";
        }
    }
    ss << "    __syncwarp();\n";

    // Lane L owns the tile's image L and its channel L: each block's parts together, its scale left in scratch for
    // the second kernel, and what its values are multiplied by for the lanes that hold them.
    ss << "    {\n";
    ss << "        const unsigned int high = lane / " << P << "u, low = lane % " << P << "u;\n";
    if (rows_store) {
        std::vector<std::string> parts;
        for (uint32_t other = 0; other < lanes_a_row; ++other)
            parts.push_back("rp[high * " + text(kTile + 1) + "u + low * " + text(lanes_a_row) + "u + " + text(other) + "u]");
        ss << yr.amax("row_amax", parts, "        ");
        ss << yr.scaleOf("row_scale", "row_amax", "        ");
        ss << "        rr[lane] = " << yr.reciprocal("row_scale") << ";\n";
        ss << "        sr[((tile_image * " << kTile << "ull + lane) * " << channel_tiles << "ull + tile_channel) * " << paddedPositions(spec)
           << "ull + position] = row_scale;\n";
    }
    if (columns_store) {
        std::vector<std::string> parts;
        for (uint32_t other = 0; other < P; ++other)
            parts.push_back("cp[low * " + text(column_stride) + "u + " + text(other * lanes_a_row) + "u + high]");
        ss << yc.amax("column_amax", parts, "        ");
        ss << yc.scaleOf("column_scale", "column_amax", "        ");
        ss << "        cr[lane] = " << yc.reciprocal("column_scale") << ";\n";
        ss << "        sc[tile * " << kTile << "ull + lane] = column_scale;\n";
    }
    ss << "    }\n";
    ss << "    __syncwarp();\n";

    // The lane's bytes of each tensor, P a step, made once.
    if (rows_store)
        for (uint32_t i = 0; i < steps; ++i) ss << "    const float row_reciprocal_" << i << " = rr[" << i * P << "u + p];\n";
    if (columns_store)
        for (uint32_t q = 0; q < P; ++q) ss << "    const float column_reciprocal_" << q << " = cr[g * " << P << "u + " << q << "u];\n";
    const std::string word = P == 4 ? "unsigned int" : "unsigned long long";
    const auto bytesOf = [&](const thor::rounding::Fp8BlockStoreText& store, uint32_t i, const std::function<std::string(uint32_t)>& reciprocal) {
        const auto quad = [&](uint32_t q0) {
            const auto scaled = [&](uint32_t q) { return "u_" + text(i * P + q) + " * " + reciprocal(q); };
            return store.encodedQuad(scaled(q0), scaled(q0 + 1), scaled(q0 + 2), scaled(q0 + 3));
        };
        ss << "    const " << word << " " << store.tensor << "_bytes_" << i << " = " << quad(0);
        if (P == 8) ss << " | static_cast<unsigned long long>(" << quad(4) << ") << 32";
        ss << ";\n";
    };
    if (rows_store) {
        for (uint32_t i = 0; i < steps; ++i) {
            bytesOf(yr, i, [&](uint32_t) { return "row_reciprocal_" + text(i); });
            ss << "    " << yr.storage() << "* const yr_" << i << " = yr + image_" << i << " * " << spec.outPositions() * spec.rowsStride()
               << "ull + c;\n";
        }
    }
    if (columns_store) {
        ss << "    const unsigned long long position_stride = image_blocks * " << kTile * spec.columnsColumns() << "ull;\n";
        for (uint32_t i = 0; i < steps; ++i) {
            bytesOf(yc, i, [&](uint32_t q) { return "column_reciprocal_" + text(q); });
            ss << "    " << yc.storage() << "* const yc_" << i << " = yc + image_" << i << " * " << spec.columnsColumns() << "ull + c;\n";
        }
    }
    for (uint32_t t = 0; t < taps; ++t) {
        // Not same(): a warp's lanes are at one position, so all of them store a plane or none does.
        ss << (same ? "    {\n" : "    if (do_" + text(t) + ") {\n");
        if (rows_store) {
            ss << "        const unsigned long long at = to_" << t << " * " << spec.rowsStride() << "ull + " << t * spec.paddedChannels() << "ull;\n";
            for (uint32_t i = 0; i < steps; ++i)
                ss << "        if (image_in_" << i << ") *reinterpret_cast<" << word << "*>(yr_" << i << " + at) = in_" << t << " ? yr_bytes_" << i
                   << " : 0u;\n";
        }
        if (columns_store && (spec.columns_unfolded || t == centre)) {
            ss << "        const unsigned long long down = to_" << t << " * position_stride + " << (spec.columns_unfolded ? t * channels : 0) << "ull;\n";
            // Along columns the tensor is exactly the channels wide: half a tile's upper lanes have no bytes in it.
            if (half_tile) ss << "        if (channel_in) {\n";
            for (uint32_t i = 0; i < steps; ++i)
                ss << (half_tile ? "    " : "") << "        *reinterpret_cast<" << word << "*>(yc_" << i << " + down) = in_" << t << " ? yc_bytes_" << i
                   << " : 0u;\n";
            if (half_tile) ss << "        }\n";
        }
        ss << "    }\n";
    }
    ss << "}\n";
    out.source = ss.str();
    out.scales_kernel_name = "thor_fp8_unfold_scales";
    out.scales_source = scalesSource(spec, out.scales_kernel_name);
    return out;
}

}  // namespace ThorImplementation::Fp8UnfoldStore
