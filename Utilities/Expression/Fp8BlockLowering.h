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
// Throws std::runtime_error, naming what is not supported, where a quantized tensor is a requested output or is read
// other than as a MATMUL's lhs or rhs, where a MATMUL reads one quantized operand and not the other, where both are
// FP8_E5M2, and where the MATMUL is packed by rows or by column groups. The expression's dtypes are resolved.
void lowerFp8BlockQuantization(PhysicalExpression& expr, std::vector<NamedOutput>& outputs);

}  // namespace ThorImplementation
