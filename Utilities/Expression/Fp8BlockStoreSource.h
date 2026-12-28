#pragma once

// The block-quantizing epilogue: a kernel that takes a matrix z [rows, columns] (a GEMM's output, a layer's values),
// runs an epilogue on each element (a bias, an activation, a residual: DirectConv1d::Epilogue, the text the direct
// convolution kernels run), and stores the result as the FP8 operands of the GEMMs that read it, quantized by the block
// with a scale a block (thor/Rounding.h, "Block scales"; thor::rounding::Fp8BlockStoreText is the store's text):
//
//   along rows     blocks of 32 columns of a row: the tensor as an operand whose K is its columns (a layer's forward
//                  reads X so, its input gradient reads dY so). Scales by (row, block of columns).
//   along columns  blocks of 32 rows of a column: the tensor as an operand whose K is its rows (the weight gradient
//                  X^T dY reads both so). Scales by (column, block of rows).
//
// Either or both, each a tensor [rows, columns] of FP8 in the layout z has (cuBLASLt takes the second as it is stored:
// its NT and TT layouts run under these scales, thor_library_support_probe), and beside them the values themselves in
// a 16- or 32-bit type where something else reads them. An FP8 GEMM under block scales writes 16 or 32 bits, never
// FP8, so this kernel is where a GEMM's FP8 operand comes from, in the store that had to happen anyway.
//
// The kernel works in tiles of 32 rows by 32 columns, a warp a tile. A lane holds 16 bytes of z of each of several
// rows, so that a warp's every load and store is whole rows of the tile side by side: whole 32-byte sectors, each read
// or written once, by one instruction. With P the elements of 16 bytes of z (8 for 16 bits, 4 for FP32), 32 / P lanes
// hold a row, a step (an instruction) covers P rows, and 32 / P steps the tile: a lane holds P columns of 32 / P rows,
// 32 values.
//   - A block (a row's 32 columns, or a column's 32 rows) is spread over lanes. Each lane writes the amax of its part
//     of each block it holds to shared memory; lane L, the owner of the tile's row L and column L, puts the parts
//     together, and leaves those two blocks' scales, and what their values are multiplied by, in shared memory;
//     every lane reads that for its blocks and stores its bytes, P at a time. Two warp barriers, about 2 KB of shared
//     memory a warp, no shuffles and no atomics; every shared access a bank a lane.
//   - The scales are stored last, after a barrier, by one warp for the kernel block's 8 tiles: 2 tiles of rows by 4 of
//     columns (4 by 2 for a tensor along columns alone), so that a lane stores 8 bytes at once where 4 blocks of K are
//     the kernel block's, 2 bytes where 2 are. One byte at a time they were what the kernel's time was: on an RTX
//     5090, 19 of 20 launches (this kernel's and the unfold's, warm) took 2 us and 34 ps for each 32-byte sector that an
//     instruction wrote in part, to within 12%, whatever the bytes of the tensors (Log 218).
//   - The grid covers the rows and the columns each to the next multiple of 128, so every scale of both tensors' tiles
//     is written by exactly one lane, the padding's as the scale of no values, 0 (cuBLASLt reads the scales of K's
//     padding). Values outside the matrix are 0 in a block's amax and are not stored.
// Why this shape (an RTX 5090, zips 2326 and 2327): what a store instruction covers decides the kernel's time. A first
// form with a lane a row (16 bytes a lane at 32 rows an instruction, each sector written half at a time, and read so)
// took 1.4 to 2.5 times this one's time at shapes that stay in L2 with fewer instructions; and of that form's own two
// tensors, the one whose stores were a row's 32 contiguous bytes was the faster with 40% more instructions and less
// than half the blocks on an SM.
//
// Columns must be a multiple of 16: the FP8 GEMMs that read either tensor refuse another count (the columns are the
// rows of a matrix they are handed, and cuBLASLt takes those in multiples of 16 bytes), and with it a row starts on 16
// bytes in every tensor. The row count is free, and is the launch's.
//
// z and the value operands may be rows of a wider tensor: a row of z every z_pitch elements, of value operand n every
// value_operand_pitches[n] (a GLU's halves, [rows, F] of its [rows, 2F] input at columns 0 and F). A pitch is a
// multiple of 16 bytes and each row starts on 16 bytes. What the kernel writes is dense.
//
// Windows (Spec::windows): the value at a column is the epilogue of the window it lies in, at the column less the
// window's first, and 0 in no window: a GLU's gradient, its two halves' gradients side by side in one [rows, 2F] row
// (the sum of two STRIDED_VIEW_BACKWARD scatters). There is no z then: every operand is a value operand of a window's
// width, at its own pitch, and an epilogue reads them by {vN}. A window's first column and its width are multiples of
// 32, so a tile lies in one window and a warp takes one branch.
//
//   void thor_fp8_block_store(const Z* z, [const E0* e0, ...] [const V0* v0, ...] [Y* y,]
//                             [FP8* yr, unsigned char* yr_scales,] [FP8* yc, unsigned char* yc_scales,]
//                             unsigned long long rows)
//   with windows: the same without z and the channel operands.

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Expression/DirectConv1dSource.h"
#include "Utilities/Expression/KernelStitcher.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation::Fp8BlockStore {

// Columns [begin, begin + width) of the matrix, computed by `epilogue` (its statements and result; the operand lists
// are the spec's) at column c - begin.
struct Window {
    uint64_t begin = 0;
    uint64_t width = 0;
    std::vector<std::string> statements;
    std::string result;

    bool operator==(const Window&) const = default;
};

struct Spec {
    DataType input_dtype = DataType::BF16;  // z: FP32, FP16 or BF16; with windows, the dtype a lane holds 16 bytes of
    uint64_t columns = 0;
    // Over {acc}, z's element. Channel operands are read by column ([columns]); value operands at the element
    // ([rows, columns]). The derivative fields are not used.
    DirectConv1d::Epilogue epilogue;
    std::optional<DataType> values;         // the results themselves: FP32, FP16 or BF16
    std::optional<DataType> along_rows;     // FP8 E4M3 or E5M2
    std::optional<DataType> along_columns;  // FP8 E4M3 or E5M2
    // Elements from a row of z to the next, and of each value operand's: 0 (or none given) is the columns, a dense
    // matrix.
    uint64_t z_pitch = 0;
    std::vector<uint64_t> value_operand_pitches;
    // Non-empty: no z and no channel operands; every value operand is [rows, width] of the windows' one width, each at
    // its pitch (given for every one).
    std::vector<Window> windows;
};

// The columns of a value operand: the windows' width, or the matrix's.
[[nodiscard]] uint64_t operandColumns(const Spec& spec);

// z's pitch, and value operand n's: the columns where the spec gives none.
[[nodiscard]] uint64_t zPitch(const Spec& spec);
[[nodiscard]] uint64_t valueOperandPitch(const Spec& spec, size_t n);

inline constexpr uint32_t kTile = 32;
inline constexpr uint32_t kWarpsPerBlock = 8;
inline constexpr uint32_t kBlockThreads = kWarpsPerBlock * kTile;

struct Source {
    std::string source;
    std::string kernel_name;
};

// Throws std::invalid_argument for a spec the kernel does not run.
void validate(const Spec& spec);
[[nodiscard]] Source emit(const Spec& spec);

// The kernel as the kernel stitcher joins it (KernelStitcher.h), for `rows` rows: a loop of its own, whose z is loaded at a
// load mark, a step's slot of P columns of one row (P: 16 bytes of z), so that a kernel that runs in any loop and makes z
// (a pointwise JIT kernel) runs there, in FP32, and z is not written for it. The channels are the columns, set up once a
// lane. Alone, it is this kernel. Its ports are named as its parameters (z, e0.., v0.., y, yr, yr_scales, yc, yc_scales) and
// their tensors are the caller's to name; z is elementwise, every other one Other, so nothing joins after it (its copies are
// GEMM operands) and what a kernel before it makes is z alone. Sensitive: a group with it is timed.
// Throws std::invalid_argument for windows, rows at a pitch, or no rows.
[[nodiscard]] KernelStitcher::KernelSource fusableSource(const Spec& spec, uint64_t rows);

// The tiles of a launch on `rows` rows, and the blocks they are launched in.
[[nodiscard]] uint64_t tiles(const Spec& spec, uint64_t rows);
[[nodiscard]] uint64_t gridBlocks(const Spec& spec, uint64_t rows);

// The bytes of each tensor's scales for `rows` rows: whole tiles of the GEMM's layout, all of them written.
[[nodiscard]] uint64_t alongRowsScaleBytes(const Spec& spec, uint64_t rows);
[[nodiscard]] uint64_t alongColumnsScaleBytes(const Spec& spec, uint64_t rows);

}  // namespace ThorImplementation::Fp8BlockStore
