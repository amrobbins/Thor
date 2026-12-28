#pragma once

// The kernel of a joined pass (JoinedPass.h): several separate runs of reduced axes at once. It is for small factors: a thread
// reads every input slot that reduces into its output slot.
//
// One JIT kernel (Kernels/JoinedReductionKernels.cuh), compiled for the factors, the dtypes, the operation and the slot; the
// other extents are the launch's. The kernel stitcher takes it too (fusableJoinedReduction): it reads its input and writes its
// output an element at a time, so what makes the one and what reads the other can be in it, and they are then no tensors.

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "DeepLearning/Implementation/Tensor/StridedSpan.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/StitchedKernels.h"
#include "Utilities/TensorOperations/Reduction/Joined/JoinedPass.h"
#include "Utilities/TensorOperations/Reduction/Kernels/StageSemantics.h"

#include <cstdint>
#include <string>

namespace ThorImplementation::ReductionInternal::Joined {

// Elements a thread takes at once: the most, a power of two, that are at most 16 bytes and the alignment of each tensor
// and that `inner` is a multiple of.
[[nodiscard]] uint32_t joinedSlotElements(uint64_t inner, DataType input_dtype, uint32_t input_alignment, DataType output_dtype, uint32_t output_alignment);

class JoinedReductionKernel {
   public:
    // Compiles it for the device. The alignments are the tensors' (Tensor::alignmentBytes), which a launch's are at least.
    JoinedReductionKernel(const JoinedShape& shape,
                          const ReductionStageSemantics& semantics,
                          DataType input_dtype,
                          DataType output_dtype,
                          int device_num,
                          uint32_t input_alignment = kSlotBytes,
                          uint32_t output_alignment = kSlotBytes);

    // Queues it. Dense spans of the shape's elements, on the kernel's device.
    void launch(const StridedSpan& input, const StridedSpan& output, float output_scale, const Stream& stream) const;

    // What it was compiled to compute.
    [[nodiscard]] const ReductionStageSemantics& semantics() const { return semantics_; }
    [[nodiscard]] uint32_t slotElements() const { return slot_elements_; }
    [[nodiscard]] const DirectConv1dKernel& kernel() const { return kernel_; }

   private:
    JoinedShape shape_;
    ReductionStageSemantics semantics_;
    DataType input_dtype_, output_dtype_;
    int device_num_ = 0;
    uint32_t slot_elements_ = 1;
    DirectConv1dKernel kernel_;
};

// The same kernel as the kernel stitcher takes it, from `input` to `output`, dense tensors at least as aligned as given. Values
// that a kernel before it makes are reduced as they were made, in FP32: they are not rounded to the input's dtype. A slot is at
// most 8 elements, the stitcher's most. It is fused untimed, as the KR sums are: with a kernel before it, after it or both it was
// 1.02 to 2.01 times as fast as apart in all 54 cases measured, at up to 93 registers (RTX 5090, patch 2542's run).
[[nodiscard]] FusableKernel fusableJoinedReduction(const JoinedShape& shape,
                                                   const ReductionStageSemantics& semantics,
                                                   DataType input_dtype,
                                                   DataType output_dtype,
                                                   const std::string& input,
                                                   const std::string& output,
                                                   float output_scale,
                                                   uint32_t input_alignment = kSlotBytes,
                                                   uint32_t output_alignment = kSlotBytes);

}  // namespace ThorImplementation::ReductionInternal::Joined
