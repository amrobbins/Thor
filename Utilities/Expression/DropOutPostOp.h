#pragma once

#include "Utilities/Expression/CompiledEquation.h"
#include "Utilities/Common/Stream.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"

#include <cstdint>
#include <string>

namespace ThorImplementation {

// The one tensor-backed Philox state for every dropout user: Expression::dropout (FullyConnected's and Attention's
// output dropout; DropOutMask.h) and cuDNN attention (where the sequence is cuDNN's dropout offset). The forward pass
// uploads (seed, sequence), then advances sequence so backward can deterministically regenerate that forward mask from
// the device scalar values, which remain unchanged until the next forward on this physical layer.
class DropOutRuntimeState {
   public:
    DropOutRuntimeState(int64_t seed, int64_t initialSequence, std::string ownerName);

    void setSequenceAdvance(uint64_t advance);
    TensorScalarBinding seedBinding(TensorPlacement placement);
    TensorScalarBinding sequenceBinding(TensorPlacement placement);
    void uploadForForward(Stream& stream);

   private:
    // The seed and sequence are separate one-element tensors; one launch writes both every forward.
    void ensureBuffer(TensorPlacement placement);

    int64_t seed;
    int64_t nextSequence;
    uint64_t sequenceAdvance = 1;
    std::string ownerName;
    Tensor seedTensor;
    Tensor sequenceTensor;
};

}  // namespace ThorImplementation
