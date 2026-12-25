#pragma once

#include <compare>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "Utilities/Expression/Expression.h"

namespace ThorImplementation {

// Fp8BlockCopyKey (Tensor.h) names one block-scaled FP8 copy of a matrix: the way its blocks run and its element dtype.
// Between layers the copies travel on the matrix's tensor (Tensor::getFp8BlockCopy), each carrying its scales.

// The names a copy of the expression input or output `tensor_name`, and the copy's scales, are bound under inside an
// expression: "__thor_fp8_<tensor_name>_rows_e4m3" and the same with "_scales". Internal ("__") names: never a layer's
// port.
[[nodiscard]] std::string fp8BlockCopyName(const std::string& tensor_name, Fp8BlockCopyKey key);
[[nodiscard]] std::string fp8BlockCopyScalesName(const std::string& tensor_name, Fp8BlockCopyKey key);
// The tensor a copy's name (fp8BlockCopyName) copies, or nothing for any other name (a copy's scales included).
[[nodiscard]] std::optional<std::string> fp8BlockCopySourceName(const std::string& name);

// The copies of the input `input_name` that this expression's block-scaled FP8 matmuls read: each quantization of the
// input's matrix read as a matmul's operand, along the axis its K runs; and with `training`, the other axis too where
// the matmul's recipe runs the gradient GEMM that reads this operand in FP8 (Expression::Fp8MatmulRecipe: lhs is read
// by the rhs-gradient GEMM, rhs by the lhs-gradient GEMM). The input's matrix is the INPUT itself, and, given the
// input's dims `input_dims`, a reshape of it to fp8BlockMatrixDimensions of them (Tensor.h: a [batch, tokens,
// features] input flattened for a GEMM), whose copies are the tensor's; no other view of it. Empty for a conditional
// expression.
[[nodiscard]] std::set<Fp8BlockCopyKey> fp8BlockCopiesReadOfInput(const PhysicalOutputs& outputs,
                                                                  const std::string& input_name,
                                                                  bool training,
                                                                  const std::vector<uint64_t>& input_dims = {});

// `outputs` with the output `output_name`'s copies added as outputs, named by fp8BlockCopyName / fp8BlockCopyScalesName
// of output_name: of its matrix, for an output of rank 2 or more (fp8BlockMatrixDimensions). The planner writes them
// from one store kernel, which also computes the output where its producer is pointwise. Throws std::invalid_argument
// for a conditional expression or an output it does not have.
[[nodiscard]] PhysicalOutputs withFp8BlockCopyOutputs(const PhysicalOutputs& outputs,
                                                      const std::string& output_name,
                                                      const std::set<Fp8BlockCopyKey>& copies);

// `outputs` with its quantizations of the input `input_name`'s matrix (as fp8BlockCopiesReadOfInput takes it, of
// `input_dims`) given the copies (StoredFp8Blocks): each a new input named by fp8BlockCopyName / fp8BlockCopyScalesName
// of input_name. A quantization is given the copies in its own element dtype; one with none is left as it is. Throws
// std::invalid_argument for a conditional expression.
[[nodiscard]] PhysicalOutputs withStoredFp8BlockInputs(const PhysicalOutputs& outputs,
                                                       const std::string& input_name,
                                                       const std::set<Fp8BlockCopyKey>& copies,
                                                       const std::vector<uint64_t>& input_dims = {});

// Whether this expression reads the input `input_name` only through the copies `stored` (given to it as
// StoredFp8Blocks), forward and, with `training`, backward: every read of the input is a quantization of its matrix (as
// fp8BlockCopiesReadOfInput takes it, of `input_dims`) read only as matmul operands; each such matmul's forward reads a
// stored copy; and in training the gradient GEMM that reads the operand runs FP8 (its recipe) on the other stored copy.
// Then the input's values are never read, and the layer computing it need not write them. False for a conditional
// expression or one that does not quantize the input.
[[nodiscard]] bool fp8BlockInputReadOnlyThroughCopies(const PhysicalOutputs& outputs,
                                                      const std::string& input_name,
                                                      const std::set<Fp8BlockCopyKey>& stored,
                                                      bool training,
                                                      const std::vector<uint64_t>& input_dims = {});

}  // namespace ThorImplementation
