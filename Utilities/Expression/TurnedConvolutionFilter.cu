#include "Utilities/Expression/TurnedConvolutionFilter.h"

#include "Utilities/Expression/CudaHelpers.h"

#include <limits>
#include <stdexcept>

namespace ThorImplementation {

namespace {

constexpr uint32_t kThreads = 256;

template <typename T>
__global__ void turnFilterKernel(const T* __restrict__ filter, T* __restrict__ turned, uint32_t elements, uint32_t group_outputs, uint32_t taps, uint32_t group_inputs) {
    const uint32_t e = blockIdx.x * kThreads + threadIdx.x;
    if (e < elements) turned[e] = filter[turnedFilterSource(e, group_outputs, taps, group_inputs)];
}

template <typename T>
void launchTurn(const FilterTurn& turn, const void* filter, void* turned, const Stream& stream) {
    const uint32_t elements = static_cast<uint32_t>(turn.elements()), blocks = (elements - 1) / kThreads + 1;
    turnFilterKernel<T><<<blocks, kThreads, 0, stream.getStream()>>>(static_cast<const T*>(filter), static_cast<T*>(turned), elements,
                                                                     static_cast<uint32_t>(turn.outputs / turn.groups), static_cast<uint32_t>(turn.taps),
                                                                     static_cast<uint32_t>(turn.group_inputs));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void launchFilterTurn(const FilterTurn& turn, const void* filter, void* turned, uint32_t element_bytes, const Stream& stream) {
    if (turn.groups == 0 || turn.elements() == 0 || turn.elements() > std::numeric_limits<uint32_t>::max() - kThreads || turn.outputs % turn.groups != 0) {
        throw std::invalid_argument("launchFilterTurn: a filter [outputs, taps, group_inputs] of 1 to 2^32 elements, outputs a multiple of its groups.");
    }
    switch (element_bytes) {
        case 2: return launchTurn<uint16_t>(turn, filter, turned, stream);
        case 4: return launchTurn<uint32_t>(turn, filter, turned, stream);
        default: throw std::invalid_argument("launchFilterTurn: elements of two or four bytes.");
    }
}

}  // namespace ThorImplementation
