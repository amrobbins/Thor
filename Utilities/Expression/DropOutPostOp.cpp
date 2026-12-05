#include "Utilities/Expression/DropOutPostOp.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "Utilities/TensorOperations/Scalar/SetScalar.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace ThorImplementation {

DropOutRuntimeState::DropOutRuntimeState(int64_t seed, int64_t initialSequence, std::string ownerName)
    : seed(seed), nextSequence(initialSequence), ownerName(std::move(ownerName)) {
    if (initialSequence < 0) {
        throw std::invalid_argument(this->ownerName + " dropout sequence must be non-negative.");
    }
}

void DropOutRuntimeState::setSequenceAdvance(uint64_t advance) {
    if (advance == 0) advance = 1;
    if (advance > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::overflow_error(ownerName + " dropout sequence advance exceeds int64_t range.");
    }
    sequenceAdvance = advance;
}

TensorScalarBinding DropOutRuntimeState::seedBinding(TensorPlacement placement) {
    ensureBuffer(placement);
    return TensorScalarBinding{seedTensor, 0, DataType::INT64};
}

TensorScalarBinding DropOutRuntimeState::sequenceBinding(TensorPlacement placement) {
    ensureBuffer(placement);
    return TensorScalarBinding{sequenceTensor, 0, DataType::INT64};
}

void DropOutRuntimeState::uploadForForward(Stream& stream) {
    TensorPlacement placement(TensorPlacement::MemDevices::GPU, stream.getGpuNum());
    ensureBuffer(placement);
    launchSetInt64Pair(seedTensor.getMemPtr<int64_t>(), seed, sequenceTensor.getMemPtr<int64_t>(), nextSequence, stream);

    const uint64_t remaining = static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - nextSequence);
    if (sequenceAdvance > remaining) {
        throw std::overflow_error(ownerName + " automatic dropout sequence advance would exceed int64_t range.");
    }
    nextSequence += static_cast<int64_t>(sequenceAdvance);
}

void DropOutRuntimeState::ensureBuffer(TensorPlacement placement) {
    if (seedTensor.isInitialized() && seedTensor.getPlacement() == placement) return;
    const TensorDescriptor descriptor(DataType::INT64, {1});
    seedTensor = Tensor(placement, descriptor);
    sequenceTensor = Tensor(placement, descriptor);
}

}  // namespace ThorImplementation
