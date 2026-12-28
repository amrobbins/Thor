#pragma once

// The filter of the convolution the other way round (ForwardAsBackwardDataFilter.h), kept in a tensor of its own for a
// layer whose filter does not change between forwards: an inference layer's.
//
// A grouped convolution's forward run as a backward-data pass reads its filter with the taps reversed and each group's
// input and output channels exchanged. A training layer gathers that from its filter in its plan, every step: the
// filter has just changed. An inference layer's filter changes when it is initialized, copied or loaded, so the other
// filter is written then and not in the forward: a kernel of 4 to 5 us out of every forward
// (plans/Thor_Convolution_Performance_Log244). The layer's parameter stays what it holds, saves and returns.
//
// refresh() is the layer's pre-forward hook. It writes the tensor before the first forward and again when the
// filter's values generation has changed (PhysicalParameter::getValuesGeneration; whoever writes a parameter's storage
// any other way calls noteValuesChanged). The write is on the host: the filter is read back, its elements moved by
// the index, and the result copied to the device, the stream waited for both ways. It happens once a change of the
// weights, and needs no kernel.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/ForwardAsBackwardDataFilter.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ThorImplementation {

class ForwardAsBackwardDataFilterTensor {
   public:
    // filter: the convolution's [K, taps..., C / groups] in `groups` groups, where it is stored. filterGeneration:
    // the count of the writes of its values from outside the layer's plans.
    ForwardAsBackwardDataFilterTensor(Tensor filter, uint64_t groups, std::function<uint64_t()> filterGeneration)
        : filter(std::move(filter)), filterGeneration(std::move(filterGeneration)) {
        const std::vector<uint64_t> dims = this->filter.getDimensions();
        if (dims.size() < 3 || groups == 0 || dims.front() % groups != 0 || !this->filterGeneration) {
            throw std::invalid_argument("ForwardAsBackwardDataFilterTensor: a filter [K, taps..., C / groups], K a multiple of groups, and its generation.");
        }
        const uint64_t outputs = dims.front(), groupInputs = dims.back();
        uint64_t taps = 1;
        for (size_t axis = 1; axis + 1 < dims.size(); ++axis) taps *= dims[axis];
        // Element e of the other filter is element index[e] of this one.
        std::vector<uint32_t> identity(outputs * taps * groupInputs);
        for (size_t e = 0; e < identity.size(); ++e) identity[e] = static_cast<uint32_t>(e);
        index = forwardAsBackwardDataFilter(identity, outputs, taps, groupInputs, groups);
        std::vector<uint64_t> otherDims = dims;
        otherDims.front() = groupInputs * groups;
        otherDims.back() = outputs / groups;
        otherWay = Tensor(this->filter.getPlacement(), TensorDescriptor(this->filter.getDataType(), otherDims));
    }

    // [C, taps..., K / groups] in the filter's type, beside it. The same tensor at every call.
    [[nodiscard]] const Tensor& tensor() const { return otherWay; }

    // Writes the tensor if the filter's values have changed since it was last written (the first call always writes).
    // Returns whether it wrote. Waits for `stream`, which is the one the layer's forward runs on.
    bool refresh(Stream& stream) {
        const uint64_t generation = filterGeneration();
        if (written.has_value() && written.value() == generation) {
            return false;
        }
        const TensorPlacement host(TensorPlacement::MemDevices::CPU);
        Tensor filterOnHost = filter.clone(host);
        filterOnHost.copyFromAsync(filter, stream);
        stream.synchronize();
        Tensor otherOnHost = otherWay.clone(host);
        const uint64_t elementBytes = filter.getArraySizeInBytes() / index.size();
        const uint8_t* from = static_cast<const uint8_t*>(filterOnHost.getMemPtr<void>());
        uint8_t* to = static_cast<uint8_t*>(otherOnHost.getMemPtr<void>());
        for (size_t e = 0; e < index.size(); ++e) {
            std::memcpy(to + e * elementBytes, from + static_cast<uint64_t>(index[e]) * elementBytes, elementBytes);
        }
        otherWay.copyFromAsync(otherOnHost, stream);
        stream.synchronize();
        written = generation;
        ++writeCount();
        return true;
    }

    // How many times any of these has been written in this process, for tests.
    [[nodiscard]] static uint64_t writesForTests() { return writeCount().load(); }

   private:
    static std::atomic<uint64_t>& writeCount() {
        static std::atomic<uint64_t> count{0};
        return count;
    }

    Tensor filter;
    Tensor otherWay;
    std::function<uint64_t()> filterGeneration;
    std::vector<uint32_t> index;
    std::optional<uint64_t> written;
};

}  // namespace ThorImplementation
