#pragma once

// Any pointwise expression, whose kernel Thor emits, in the kernel stitcher's form (KernelStitcher.h). A kernel written by
// hand is given in that form by its own source, with marks in it (DirectConvNdForward::fusable): there is no second version
// of a kernel for fusing.

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <cstdint>
#include <map>
#include <string>

namespace ThorImplementation {

struct FusableTensor {
    std::string tensor;  // its name in the sequence
    DataType dtype = DataType::FP32;
    uint64_t elements = 0;
    bool by_row = false;  // an input that is one value a row: element i of the outputs reads its value i / (elements / its elements)
};

// Any pointwise expression of the inputs (isDirectKernelEpilogueOp's ops, in FP32), as a kernel that runs in any loop.
// inputs and outputs: by their names in the expression. An input with the outputs' elements is read an element at a
// time; one with `channels` elements is one value a channel (element i is of channel i % channels); 0 channels: every
// input is of the first kind. The dtypes of the expression's nodes may be resolved or not: its values are in FP32 between
// them, as in Thor's own kernels, and an output is rounded once, to its tensor's dtype. An input no output needs is none of
// the kernel's. Throws std::invalid_argument, with
// why, for an expression that is not pointwise, or that asks for a rounding or 16-bit arithmetic of its own.
[[nodiscard]] FusableKernel fusablePointwise(const std::string& label,
                                             const PhysicalOutputs& expression,
                                             const std::map<std::string, FusableTensor>& inputs,
                                             const std::map<std::string, FusableTensor>& outputs,
                                             uint64_t channels = 0);

}  // namespace ThorImplementation
