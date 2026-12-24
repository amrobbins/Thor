#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include <cstdint>
#include <optional>

namespace ThorImplementation {

// How a contest (runTimedContest) empties the cache before a sample, so that nothing a run reads is in it: the
// device's L2 in bytes copied from one buffer of that size onto another. The caller then writes what the kernels
// before the timed one would just have written (the owner's decision, 18 Dec 2026; ConvNdLayerContest.h has what was
// measured of it).
class ContestColdStart {
   public:
    // The device's L2 in bytes: 0 where the device does not say.
    [[nodiscard]] static uint64_t bytes(int device_num);

    // The two buffers. Where there is no room for them (or no L2 is known), emptyCache does nothing: the contest runs
    // on what its operands' rotation leaves cold.
    ContestColdStart(const TensorPlacement& placement, Stream& stream);
    void emptyCache(Stream& stream);
    // Uses `bytes` of other memory, as kernels between the last use of an operand and the timed one do. Up to twice the
    // L2 since the cache was emptied; more is no colder.
    void useOtherMemory(uint64_t bytes, Stream& stream);

   private:
    std::optional<Tensor> from_, to_;
    uint64_t used_ = 0;  // of each buffer, since the cache was emptied
};

}  // namespace ThorImplementation
