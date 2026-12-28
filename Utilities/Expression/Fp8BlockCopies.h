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
//
// A tensor-scaled FP16 copy (Expression::quantizeFp16TensorScaled, Fp16TensorScale.h) travels the same way, under the key
// {along_rows = true, FP16}: it has no direction, so the one copy serves every GEMM that reads the matrix, forward and
// backward, and what it carries is its scale (4 UINT32: the exponent its values were stored with), written by the store
// that writes it. The functions below take either kind; they differ in what follows.
//   - A matrix stored as FP16 is read as it is (Fp8BlockLowering.h): it has no FP16 copy to ask for.
//   - The FP16 store computes nothing in front of its matrix, so a tensor read only through its FP16 copy is written all
//     the same (fp8BlockInputReadOnlyThroughCopies is false of it).

// Whether `key` names a tensor-scaled FP16 copy.
[[nodiscard]] inline bool isFp16TensorCopy(Fp8BlockCopyKey key) { return key.element_dtype == DataType::FP16; }

// A new tensor for the copy `key` of a [rows, columns] matrix, on `placement`, carrying a new tensor for its scales
// (Tensor::setFp8BlockScales): a UE8M0 byte a block for an FP8 copy, the scale's 4 UINT32 for a tensor-scaled FP16 one.
[[nodiscard]] Tensor newFp8BlockCopyTensor(const TensorPlacement& placement, Fp8BlockCopyKey key, uint64_t rows, uint64_t columns);

// "2 FP8 copies", "1 tensor-scaled FP16 copy", or both kinds counted: for a plan audit's notes.
[[nodiscard]] std::string fp8BlockCopiesText(const std::set<Fp8BlockCopyKey>& copies);

// The names a copy of the expression input or output `tensor_name`, and the copy's scales, are bound under inside an
// expression: "__thor_fp8_<tensor_name>_rows_e4m3" and the same with "_scales" ("__thor_fp8_<tensor_name>_rows_fp16" for
// a tensor-scaled FP16 copy). Internal ("__") names: never a layer's port.
[[nodiscard]] std::string fp8BlockCopyName(const std::string& tensor_name, Fp8BlockCopyKey key);
[[nodiscard]] std::string fp8BlockCopyScalesName(const std::string& tensor_name, Fp8BlockCopyKey key);
// The tensor a copy's name (fp8BlockCopyName) copies, or nothing for any other name (a copy's scales included).
[[nodiscard]] std::optional<std::string> fp8BlockCopySourceName(const std::string& name);

// The copies of the input `input_name` that this expression's block-scaled FP8 matmuls read: each quantization of the
// input's matrix read as a matmul's operand, along the axis its K runs; and with `training`, the other axis too where
// the matmul's recipe runs the gradient GEMM that reads this operand in FP8 (Expression::Fp8MatmulRecipe: lhs is read
// by the rhs-gradient GEMM, rhs by the lhs-gradient GEMM). A tensor-scaled FP16 quantization read as a matmul's operand
// asks for the one FP16 copy, training or not. The input's matrix is the INPUT itself, and, given the
// input's dims `input_dims`, a reshape of it to fp8BlockMatrixDimensions of them (Tensor.h: a [batch, tokens,
// features] input flattened for a GEMM), whose copies are the tensor's; no other view of it. Empty for a conditional
// expression.
[[nodiscard]] std::set<Fp8BlockCopyKey> fp8BlockCopiesReadOfInput(const PhysicalOutputs& outputs,
                                                                  const std::string& input_name,
                                                                  bool training,
                                                                  const std::vector<uint64_t>& input_dims = {});

// `outputs` with the output `output_name`'s copies added as outputs, named by fp8BlockCopyName / fp8BlockCopyScalesName
// of output_name: of its matrix, for an output of rank 2 or more (fp8BlockMatrixDimensions). The planner writes them
// from one store kernel, which also computes the output where its producer is pointwise (an FP16 copy's store reads the
// output as it was written). Throws std::invalid_argument for a conditional expression or an output it does not have.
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
// expression or one that does not quantize the input, and of an input read through a tensor-scaled FP16 copy (its store
// reads the values).
[[nodiscard]] bool fp8BlockInputReadOnlyThroughCopies(const PhysicalOutputs& outputs,
                                                      const std::string& input_name,
                                                      const std::set<Fp8BlockCopyKey>& stored,
                                                      bool training,
                                                      const std::vector<uint64_t>& input_dims = {});

}  // namespace ThorImplementation
