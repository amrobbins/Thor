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
// The kernel works in tiles of 32 rows by 32 columns, a warp a tile, a lane a row:
//   - a lane loads its row's 32 elements (and operands) in packets, runs the epilogue, and holds the 32 values;
//   - along rows, that is a block: the lane takes its amax and scale and stores 32 bytes and the scale;
//   - along columns, the tile goes through shared memory (33 floats a row, so neither the rows' writes nor the
//     columns' reads meet in a bank), lane j takes column j's 32 values, and stores its block the same way, a byte
//     a row (a row's 32 bytes are the warp's one store).
// The grid covers the rows and the columns each to the next multiple of 128, so every scale of both tensors' tiles is
// written by exactly one lane, the padding's as the scale of no values, 0 (cuBLASLt reads the scales of K's padding).
// Values outside the matrix are 0 in a block's amax and are not stored.
//
// Columns must be a multiple of 16: the FP8 GEMMs that read either tensor refuse another count (the columns are the
// rows of a matrix they are handed, and cuBLASLt takes those in multiples of 16 bytes), and with it a row starts on 16
// bytes in every tensor. The row count is free, and is the launch's.
//
//   void thor_fp8_block_store(const Z* z, [const E0* e0, ...] [const V0* v0, ...] [Y* y,]
//                             [FP8* yr, unsigned char* yr_scales,] [FP8* yc, unsigned char* yc_scales,]
//                             unsigned long long rows)

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Expression/DirectConv1dSource.h"

#include <cstdint>
#include <optional>
#include <string>

namespace ThorImplementation::Fp8BlockStore {

struct Spec {
    DataType input_dtype = DataType::BF16;  // z: FP32, FP16 or BF16
    uint64_t columns = 0;
    // Over {acc}, z's element. Channel operands are read by column ([columns]); value operands at the element
    // ([rows, columns]). The derivative fields are not used.
    DirectConv1d::Epilogue epilogue;
    std::optional<DataType> values;         // the results themselves: FP32, FP16 or BF16
    std::optional<DataType> along_rows;     // FP8 E4M3 or E5M2
    std::optional<DataType> along_columns;  // FP8 E4M3 or E5M2
};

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

// The tiles of a launch on `rows` rows, and the blocks they are launched in.
[[nodiscard]] uint64_t tiles(const Spec& spec, uint64_t rows);
[[nodiscard]] uint64_t gridBlocks(const Spec& spec, uint64_t rows);

// The bytes of each tensor's scales for `rows` rows: whole tiles of the GEMM's layout, all of them written.
[[nodiscard]] uint64_t alongRowsScaleBytes(const Spec& spec, uint64_t rows);
[[nodiscard]] uint64_t alongColumnsScaleBytes(const Spec& spec, uint64_t rows);

}  // namespace ThorImplementation::Fp8BlockStore
