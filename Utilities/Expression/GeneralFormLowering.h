#pragma once

// An op with kernels of its own that at some shapes is exactly a broadcast or a reduction is planned as one there: the
// general way is as fast, and it fuses with what is around it. The kernels are for the shapes that are neither.
// Measured on an RTX 5090 (plans/Thor_Convolution_Performance_Log262 to Log271).
//
//   UPSAMPLE, nearest, each output size a whole multiple of its input
//       forward   x.reshape([N, in0, 1, in1, 1, C]).broadcastTo([N, in0, f0, in1, f1, C]).reshape([N, in0 f0, in1 f1, C]):
//                 the kernel's time, and with an add behind it one launch, 1.4 to 2.1 times as fast as two
//       backward  dy summed over each input position's repeats, on the reducer: 0.2 to 1.02 of the kernel's time
//   POOL, average, windows that tile the input (each one's stride its window, nothing padded or left over), or one
//   window an axis with all of it inside
//       forward   the mean over [N, out0, w0, out1, w1, C]'s w axes, on the reducer: 0.98 to 1.01 of the kernel's time, and
//                 0.4 to 0.8 of it over the whole of a head's map
//       backward  dy / (w0 w1) broadcast over those axes: 1.02 to 1.08 of the kernel's time, 0.5 to 1.03 of it over the
//                 whole of a head's map
//
// A maximum over such windows is a reduction too, but its gradient goes to one input of each window, by the pooling
// kernels' rule of which; so both its passes are theirs.
//
// Whether an op is one takes the dims, so it is lowered where they are known: the forward by
// FusedEquation::compileForRootValues, the gradient by the op's VJP rule.

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "Utilities/Expression/Expression.h"

namespace ThorImplementation {

// The input's dims with an axis of 1 behind each spatial axis that is repeated, and with those axes the factors.
struct UpsamplingRepeat {
    std::vector<uint64_t> apart;
    std::vector<uint64_t> repeated;
};

// How UPSAMPLE node repeats an input of these dims, where it only does that: a nearest one by whole factors, not all of
// them 1 (a copy, which stays the kernel's: a broadcast of nothing would be its input under another name). Else nullopt.
[[nodiscard]] std::optional<UpsamplingRepeat> upsamplingRepeatOf(const ExprNode& node, const std::vector<uint64_t>& input_dims);

// The input's dims cut into the windows, the axes of them that are inside a window, and how many positions a window has.
struct PoolingTiles {
    std::vector<uint64_t> apart;
    std::vector<uint64_t> window_axes;
    uint64_t positions = 1;
    // apart with the window axes 1 long: the output's elements in their order.
    [[nodiscard]] std::vector<uint64_t> perWindow() const;
};

// How the windows of POOL node, an average, tile an input of these dims; nullopt where they do not, for a maximum, and
// for windows of one position (a copy, as above).
[[nodiscard]] std::optional<PoolingTiles> poolingTilesOf(const ExprNode& node, const std::vector<uint64_t>& input_dims);

// Whether an op of expr may have a general form, given its dims.
[[nodiscard]] bool expressionMayHaveGeneralForms(const PhysicalExpression& expr);

// Each op of expr that has a general form becomes it, given every node's dims and output dtype; the nodes and the outputs
// that name them are renumbered. One whose input is a view that is not dense (operand_is_non_dense_view) stays as it is:
// a reshape reads dense storage. True when any was lowered.
bool lowerToGeneralForms(PhysicalExpression& expr,
                         std::vector<NamedOutput>& outputs,
                         const std::vector<std::vector<uint64_t>>& node_dims,
                         const std::vector<DataType>& node_dtypes,
                         const std::function<bool(uint32_t)>& operand_is_non_dense_view);

}  // namespace ThorImplementation
