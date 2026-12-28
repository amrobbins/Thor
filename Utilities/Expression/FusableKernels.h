#pragma once

// Any pointwise expression, whose kernel Thor emits, in the kernel stitcher's form (KernelStitcher.h). A kernel written by
// hand is given in that form by its own source, with marks in it (DirectConvNdForward::fusable): there is no second version
// of a kernel for fusing.

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation {

// What an emitted pointwise kernel computes, beside its text: for an engine that takes operations and not text (cuDNN's graph,
// CudnnConvolutionEpilogue.h). Its values are FP32 between the operations; what only gives a value other axes is out of it.
struct PointwiseValues {
    PhysicalExpression expr;        // input slot s is the kernel's input port "in" + s
    std::vector<uint32_t> outputs;  // the node each of the kernel's outputs is
};

struct FusableTensor {
    std::string tensor;  // its name in the sequence
    DataType dtype = DataType::FP32;
    uint64_t elements = 0;
    std::optional<KernelStitcher::IndexMap> map;  // of an input, where element i of the outputs reads it (KernelStitcher.h, Mapped)
};

// Any pointwise expression of the inputs (isDirectKernelEpilogueOp's ops, in FP32, and dropouts of values that have the
// outputs' elements in their order), as a kernel that runs in any loop. A dropout's seed and sequence are INT64 inputs, each
// with a map that is only an offset.
// inputs and outputs: by their names in the expression. An input with the outputs' elements is read an element at a
// time, or by its map; one with `channels` elements is one value a channel (element i is of channel i % channels); 0 channels:
// no input is. The dtypes of the expression's nodes may be resolved or not: its values are in FP32 between
// them, as in Thor's own kernels, and an output is rounded once, to its tensor's dtype. An input no output needs is none of
// the kernel's. Throws std::invalid_argument, with
// why, for an expression that is not pointwise, or that asks for a rounding or 16-bit arithmetic of its own.
[[nodiscard]] FusableKernel fusablePointwise(const std::string& label,
                                             const PhysicalOutputs& expression,
                                             const std::map<std::string, FusableTensor>& inputs,
                                             const std::map<std::string, FusableTensor>& outputs,
                                             uint64_t channels = 0);

// One input's part of a concatenation: of each of `slices` slices of [slice] elements, the [span] from `offset` on.
struct ConcatenatedSpan {
    uint64_t slices = 0, slice = 0, offset = 0, span = 0;
};
// The copy of the input into its place in the concatenation, or (`apart`) of that place into a tensor of the input's elements, as
// a kernel that runs in any loop: what makes the input then writes it there, and what reads the tensor reads it there. An
// element is converted as it moves. Throws std::invalid_argument for a dtype no fused kernel has.
[[nodiscard]] FusableKernel fusableSpanCopy(const std::string& from, DataType from_dtype, const std::string& to, DataType to_dtype, const ConcatenatedSpan& span, bool apart);

// A tensor and the spans of its slices that other tensors have: a split and its outputs, or their gradients.
struct SplitTensor {
    struct Part {
        std::string tensor;
        DataType dtype = DataType::FP32;
        uint64_t offset = 0, span = 0;  // of each slice; the parts are the whole slice, in order
    };
    std::string whole;
    DataType dtype = DataType::FP32;
    uint64_t slices = 0, slice = 0;
    std::vector<Part> parts;
};
// The split, as a kernel that runs in any loop: what makes the whole then writes it into the parts. Or (`join`) the parts put
// together, which what reads the whole then reads in place. An element is converted as it moves. Throws std::invalid_argument
// for parts that are not the whole, and for a dtype no fused kernel has.
[[nodiscard]] FusableKernel fusableSplit(const SplitTensor& split, bool join);
// The copy of a tensor into another of its elements and dtype, as such a kernel (what a dropout is in validation).
[[nodiscard]] FusableKernel fusableCopy(const std::string& from, const std::string& to, DataType dtype, uint64_t elements);
// Dropout (DropOutMask.h) of a tensor into another of its elements and dtype, as a kernel that runs in any loop: the mask is a
// function of an element's index, so it is what Expression::dropout gives. `numbers`: an INT64 tensor of the seed and the
// sequence. Throws std::invalid_argument for a dtype no fused kernel has.
[[nodiscard]] FusableKernel fusableDropOut(const std::string& from, const std::string& to, DataType dtype, uint64_t elements, const std::string& numbers, float probability);

}  // namespace ThorImplementation
