#pragma once

#include <vector>

#include "Utilities/Expression/Expression.h"

namespace ThorImplementation {

// Lowers each FP8_QUANTIZE_BLOCKS (Expression::quantizeFp8Blocks) to the copies of it the MATMULs that read it need,
// and gives each such MATMUL its operands' scales. An operand whose K runs along its stored columns (lhs not
// transposed, rhs transposed) reads the copy whose blocks run along the rows; one whose K runs down its stored rows
// (lhs transposed, rhs not) reads the copy down the columns. Each copy is two routes of the quantized tensor
// (FP8_BLOCKS_ALONG_* and FP8_BLOCK_SCALES_ALONG_*), made once however many MATMULs read it, before the first that
// does; the planner merges a tensor's routes into one Fp8BlockStore stage. The MATMUL reads the FP8 copy as its
// operand and the scales through matmul_block_scales_lhs_node / matmul_block_scales_rhs_node. The quantize nodes go.
//
// FP8 and wider operands (the owner's rule, 27 Dec 2026): in a MATMUL that reads FP8 (an operand stored as FP8, or a
// quantization), a wider float operand (FP16, BF16, FP32) is block-scaled and quantized to E4M3 as quantizeFp8Blocks
// would, and an operand stored as FP8 is taken for what it is: read as stored, its scales left UINT32_MAX (every block
// 2^0, which the matmul stage gives it). quantizeFp8Blocks of a tensor stored as FP8 is that tensor. Two operands stored
// as FP8 stay the unscaled FP8 GEMM. A block-scaled GEMM computes in FP32.
//
// Tensor-scaled FP16 (Expression::quantizeFp16TensorScaled, Fp16TensorScale.h): a quantization of element type FP16 is
// lowered the same way, to one copy of its matrix (FP8_BLOCKS_ALONG_ROWS of FP16, whichever way a GEMM's K runs) and the
// copy's scale (FP8_BLOCK_SCALES_ALONG_ROWS of UINT32), which the FP16 tensor store writes; the MATMUL reads the copies
// and, through the same two references, their scales. A MATMUL with such an operand quantizes its other operand alike
// where that is FP32 or BF16, and reads a tensor stored as FP16 as it is (its values the values it holds, no scale).
// It is one dense GEMM: packed rows, column groups and FP8 operands are refused.
//
// A matmul's output (MATMUL or GEMM) is FP16, BF16 or FP32, never FP8 (the owner, 27 Dec 2026: what cuBLASLt's FP8 GEMMs
// write, with no conversion on Thor's side): one asked to write FP8 is refused here.
//
// Throws std::runtime_error, naming what is not supported, where a matmul's output is FP8, where a quantized tensor is a
// requested output or is read other than as a MATMUL's lhs or rhs, where an FP8 MATMUL's other operand is not a float
// tensor, where both of a block-scaled MATMUL's FP8 operands are FP8_E5M2, and where it is packed by rows or by column
// groups. The expression's dtypes are resolved.
void lowerFp8BlockQuantization(PhysicalExpression& expr, std::vector<NamedOutput>& outputs);

// Whether lowerFp8BlockQuantization has anything to do in this dtype-resolved expression: a quantization or its routes,
// a MATMUL reading FP8, or a matmul asked to write FP8 (to refuse).
[[nodiscard]] bool expressionHasFp8MatmulWork(const PhysicalExpression& expr);

}  // namespace ThorImplementation
