#pragma once

// The unfold that writes FP8 blocks: channels-last x [images, H, W, C] into the operands of the GEMMs that a dense
// convolution is (one group, no dilation). A filter of kh x kw taps is one matrix [taps * C_in, C_out], and the
// convolution is the planes times it: plane q of an output position holds the C values of x at that position's
// neighbour q (0 outside the image), the planes side by side in a row, taps * C values. In the tensors' sizes below, H * W
// are the output's positions: the image's own at stride 1 with half a side of padding all around ("same"), which is what a
// spec is unless it says otherwise.
//
//   along rows     [images * H * W, taps * C], FP8 in blocks of 32 along the row: the forward's operand, and with dY for x
//                  the input gradient's (dX is the planes of dY times the filter mirrored, its inputs and outputs
//                  exchanged). Row image * H * W + position, so the GEMM's output is [images, H, W, ...] as it lies.
//   along columns  [H * W * images', taps * C], FP8 in blocks of 32 down the rows: the weight gradient's operand, whose K
//                  is the rows. Row position * images' + image, images' the images to the next multiple of 32 (rows past
//                  the last image hold 0). With columns_unfolded false it is x alone, [H * W * images', C]: what the
//                  weight gradient reads of dY, its rows in the same order. The order of K's rows is free where both of a
//                  GEMM's operands have it.
//
// Why these orders: a block of x is quantized once. Along rows a block is 32 channels of one position of one image, and
// every plane that holds it holds the same 32 values: the same bytes under the same scale. Along columns a block is 32
// images at one position and one channel, and with the images innermost a plane's shift moves whole blocks: again the
// same bytes and scale, elsewhere. So the kernel reads x once, makes each block once, and stores it taps times. (Down the
// rows in x's own order a shift by one position would cut other blocks, each with an amax and bytes of its own.)
//
// The kernel is the block store's (Fp8BlockStoreSource.h): a warp a tile of 32 rows by 32 columns, here 32 images at one
// position by 32 channels; the same lanes, shared memory and two warp barriers. Then each lane stores its bytes at every
// plane: position s is neighbour q of position s - offset(q). Where that lies outside the image it is taken around the
// image's other edge, which is exactly the position whose neighbour q is outside, and 0 is stored there. So every byte of
// every plane is stored once, by one instruction, and no lane decides what to store by reading.
//
// C is a multiple of 16. Where it is a multiple of 32, a block of a plane's K is one plane's. Where it is 16 more than
// one, a plane's last 16 channels would share a block with the next plane's first 16, of another position: two halves
// under one scale, so neither's bytes could be made without the other. So along rows a plane is as wide as the next
// multiple of 32, its last 16 columns 0 (paddedChannels: the GEMM's other operand is laid out the same, and its K is
// taps * 16 longer), and a block is again one plane's, half of it zeros. Along columns the tensor is exactly taps * C
// wide: its blocks run down the rows, and a column more or less is no block's business. The last tile of the channels is
// then half a tile: its upper lanes read nothing, store zeros along rows and nothing along columns.
//
// Strided, or padded otherwise (Spec::same() false): the same kernel by the same rule. A position of x is neighbour q of
// the output position (it + padding - q's offset) / stride where that divides and is an output's, so it is stored in
// taps / stride^2 planes and not in all (9 / 4 of a 3x3's at stride 2), each by a store that is skipped where it is not.
// The zeros of a plane (its neighbours outside the image) are stored by rows and columns of x that are not that plane's,
// chosen when the kernel is written: one for each (axisPlan below). Rows and columns of x that no plane holds get no
// warp (every other one of a 1x1's at stride 2). Then the tensor along columns is the planes (columns_unfolded), and
// nothing is reversed.
//
// The scales take a second launch. In the GEMM's tiles the scales of a warp's blocks lie 16 bytes or more apart in every
// plane, and a one-byte store costs as much as a whole sector's or more: storing them where they belong was what the
// first form of this kernel took its time for (Log 218: 288 such stores a tile beside 288 of data). So the first kernel
// leaves each tile's 32 scales side by side in scratch, one sector by one instruction, and the second reads them (they
// are a 32nd of x: 100 KB for 64 images of 14 x 14 x 256) and stores the planes' scales by whole tiles of the GEMM's
// layout, 512 bytes a warp, the padding's zeros among them.
// The scales along rows lie in scratch by position, [image, 32 channels, position] with the positions to the next
// multiple of 32: a row of the planes is a position, so the second kernel's lanes read 32 bytes side by side. The first
// kernel stores a tile's 32 of them apart (its 32 images), once and not once a plane. (Through patch 2437 they lay by
// tile, a sector a tile, and the second kernel read 32 sectors an instruction: 4.5 to 8.5 us of an unfold, Log 220.)
//
//   void thor_fp8_unfold_store(const Z* z, [FP8* yr, unsigned char* sr,] [FP8* yc, unsigned char* sc,] unsigned int images)
//   void thor_fp8_unfold_scales([const unsigned char* sr, unsigned char* yr_scales,]
//                               [const unsigned char* sc, unsigned char* yc_scales,] unsigned int images)

#include "DeepLearning/Implementation/Tensor/DataType.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation::Fp8UnfoldStore {

struct Spec {
    DataType input_dtype = DataType::BF16;  // x: FP32, FP16 or BF16
    uint32_t height = 1;
    uint32_t width = 1;
    uint32_t channels = 0;
    uint32_t kernel_height = 3;  // odd where same()
    uint32_t kernel_width = 3;
    // The convolution's stride; the zeros above the image and to its left (unset: half the kernel's side); the planes'
    // size, the convolution's output's (0: the image's). What lies below and to the right of the image is 0 as far as the
    // planes reach.
    uint32_t stride_height = 1;
    uint32_t stride_width = 1;
    std::optional<uint32_t> padding_height;
    std::optional<uint32_t> padding_width;
    uint32_t out_height = 0;
    uint32_t out_width = 0;
    std::optional<DataType> along_rows;     // FP8 E4M3 or E5M2
    std::optional<DataType> along_columns;  // FP8 E4M3 or E5M2
    bool columns_unfolded = true;           // false: along columns holds x alone
    // The positions in reverse order in every tensor stored (a row's planes hold the neighbours of the position it had).
    // A filter [C_out, taps, C_in] taken as C_out images of 1 x taps positions, 1 x 1 kernel, along columns, is then the
    // filter mirrored with its sides exchanged, [taps * C_out', C_in]: what an input gradient's GEMM multiplies by.
    bool reversed = false;
    // Along rows a row is an image, its positions side by side in it: [images, H * W * C'], the same bytes under scales
    // laid out for that matrix. A filter [C_out, taps, C_in] taken as C_out images of taps positions, 1 x 1 kernel, is then
    // the filter with each tap as wide as a plane, [C_out, taps * C_in']: what a forward's GEMM multiplies planes of such
    // channels by. Only with a 1 x 1 kernel at stride 1, not reversed.
    bool rows_by_image = false;

    [[nodiscard]] uint32_t taps() const { return kernel_height * kernel_width; }
    [[nodiscard]] uint64_t positions() const { return static_cast<uint64_t>(height) * width; }  // the image's
    [[nodiscard]] uint32_t paddingHeight() const { return padding_height.value_or(kernel_height / 2); }
    [[nodiscard]] uint32_t paddingWidth() const { return padding_width.value_or(kernel_width / 2); }
    [[nodiscard]] uint32_t outHeight() const { return out_height == 0 ? height : out_height; }
    [[nodiscard]] uint32_t outWidth() const { return out_width == 0 ? width : out_width; }
    [[nodiscard]] uint64_t outPositions() const { return static_cast<uint64_t>(outHeight()) * outWidth(); }  // the planes'
    // Stride 1, odd sides, half a side of padding, the planes as large as the image.
    [[nodiscard]] bool same() const {
        return stride_height == 1 && stride_width == 1 && kernel_height % 2 == 1 && kernel_width % 2 == 1 && paddingHeight() == kernel_height / 2 &&
               paddingWidth() == kernel_width / 2 && outHeight() == height && outWidth() == width;
    }
    // A plane's width along rows: the channels to the next multiple of 32.
    [[nodiscard]] uint32_t paddedChannels() const { return (channels + 31U) / 32U * 32U; }
    [[nodiscard]] uint32_t channelTiles() const { return paddedChannels() / 32U; }
    // The planes of one position of one image, side by side along rows.
    [[nodiscard]] uint64_t rowsStride() const { return static_cast<uint64_t>(taps()) * paddedChannels(); }
    // The columns of each tensor.
    [[nodiscard]] uint64_t rowsColumns() const { return rows_by_image ? positions() * paddedChannels() : rowsStride(); }
    [[nodiscard]] uint64_t columnsColumns() const { return static_cast<uint64_t>(columns_unfolded ? taps() : 1U) * channels; }
};

inline constexpr uint32_t kTile = 32;
inline constexpr uint32_t kChannelStep = 16;  // the channels are a multiple of it
// A launch of 64 images at ResNet's last two stages has 1568 and 3136 tiles for an RTX 5090's 170 SMs: in blocks of 8 some
// SMs get 2 blocks where the mean is 1.2 (3 where it is 2.3); in blocks of 4 it is 3 for 2.3 and 5 for 4.6. No warp waits
// for another.
inline constexpr uint32_t kWarpsPerBlock = 4;
inline constexpr uint32_t kBlockThreads = kWarpsPerBlock * kTile;
inline constexpr uint32_t kMaxTaps = 25;

struct Source {
    std::string source;
    std::string kernel_name;
    std::string scales_source;
    std::string scales_kernel_name;
};

// One axis of a spec that is not same(): which of the image's rows (or columns) the kernel's warps take, and for each
// of the kernel's offsets the rows that store its plane's zeros.
struct AxisPlan {
    uint32_t first = 0;  // the rows taken: first + r * step, r < count
    uint32_t step = 1;
    uint32_t count = 0;
    struct Zero {
        uint32_t from = 0;  // the image's row whose warps store it
        uint32_t to = 0;    // the planes' row that is 0 at this offset
    };
    std::vector<std::vector<Zero>> zeros;  // by the kernel's offset
};
// nullopt, with why in *refusal where one is given, for an axis the kernel does not run: more rows of planes than of the
// image, rows taken that are not evenly spaced (a kernel narrower than its stride with more than one tap; or one of one
// tap padded past the image, whose zeros no row it takes can store), or planes that hold nothing of the image.
[[nodiscard]] std::optional<AxisPlan> axisPlan(
    uint32_t size, uint32_t kernel, uint32_t stride, uint32_t padding, uint32_t out, const char** refusal = nullptr);

// Why the kernel does not run a spec, or null. validate throws std::invalid_argument with it.
[[nodiscard]] const char* refusal(const Spec& spec);
void validate(const Spec& spec);
[[nodiscard]] Source emit(const Spec& spec);

[[nodiscard]] uint64_t gridBlocks(const Spec& spec, uint64_t images);
[[nodiscard]] uint64_t scalesGridBlocks(const Spec& spec, uint64_t images);
// The scratch between the two kernels: for each tensor the spec has, a byte a block of x (rows' first, then columns').
[[nodiscard]] uint64_t scratchBytes(const Spec& spec, uint64_t images);
[[nodiscard]] uint64_t rowsScratchBytes(const Spec& spec, uint64_t images);

// The rows of each tensor, and the bytes of its scales (whole tiles of the GEMM's layout, all of them written).
[[nodiscard]] uint64_t alongRowsRows(const Spec& spec, uint64_t images);
[[nodiscard]] uint64_t alongColumnsRows(const Spec& spec, uint64_t images);
[[nodiscard]] uint64_t alongRowsScaleBytes(const Spec& spec, uint64_t images);
[[nodiscard]] uint64_t alongColumnsScaleBytes(const Spec& spec, uint64_t images);

}  // namespace ThorImplementation::Fp8UnfoldStore
