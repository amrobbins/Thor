#pragma once

#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Implementation/Layers/Layer.h"
#include "DeepLearning/Implementation/Layers/MultiConnectionLayer.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Random/SeedDerivation.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "Utilities/Common/Rounding.h"
#include "omp.h"

#include <algorithm>
#include <memory>
#include <optional>

namespace ThorImplementation {

class Initializer {
   public:
    virtual ~Initializer() = default;

    virtual void compile(const Tensor &weights, const uint64_t layerFanIn, const uint64_t layerFanOut) {
        this->weights = weights;

        // They are needed for Glorot. Glorot is important.
        // Seems special case it here or change the shape, so just adding Glorot special case support.
        this->layerFanIn = layerFanIn;
        this->layerFanOut = layerFanOut;
        THOR_THROW_IF_FALSE(this->layerFanIn > 0);
        THOR_THROW_IF_FALSE(this->layerFanOut > 0);
    }

    virtual void initialize(Stream initStream) = 0;
    virtual std::shared_ptr<Initializer> clone();

    // The seed of the values initialize() writes: the same seed gives the same values bitwise, on any machine and for
    // any number of threads. A placed network sets it from its seed (Thor::Network::setSeed). Unset, the first
    // initialize() draws one from the process's entropy and keeps it.
    void setSeed(uint64_t seed) { seed_ = seed; }
    [[nodiscard]] std::optional<uint64_t> getSeed() const { return seed_; }

   protected:
    uint64_t resolveSeed() {
        if (!seed_.has_value())
            seed_ = entropySeed();
        return seed_.value();
    }

    // Fills a host copy of the weights with valueOf(i) for every element i (in parallel; valueOf must depend on i and
    // the seed only), then copies it into the weights on initStream.
    template <typename ValueOf>
    void fillWeights(Stream initStream, ValueOf valueOf) {
        Tensor buffer = weights.clone(TensorPlacement(TensorPlacement::MemDevices::CPU));
        const uint64_t totalNumWeights = weights.getDescriptor().getTotalNumElements();
        int numThreads = std::max(1, std::min(omp_get_max_threads(), omp_get_num_procs() - 1));
        numThreads = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(numThreads), (totalNumWeights + 99999) / 100000));
        numThreads = std::max(1, numThreads);
        const int64_t count = static_cast<int64_t>(totalNumWeights);
        const DataType dataType = buffer.getDataType();
        if (dataType == DataType::FP16) {
            half *mem = buffer.getMemPtr<half>();
#pragma omp parallel for num_threads(numThreads) schedule(static)
            for (int64_t i = 0; i < count; ++i) mem[i] = thor::rounding::toFp16(valueOf(static_cast<uint64_t>(i)));
        } else if (dataType == DataType::BF16) {
            __nv_bfloat16 *mem = buffer.getMemPtr<__nv_bfloat16>();
#pragma omp parallel for num_threads(numThreads) schedule(static)
            for (int64_t i = 0; i < count; ++i) mem[i] = thor::rounding::toBf16(valueOf(static_cast<uint64_t>(i)));
        } else if (dataType == DataType::FP32) {
            float *mem = buffer.getMemPtr<float>();
#pragma omp parallel for num_threads(numThreads) schedule(static)
            for (int64_t i = 0; i < count; ++i) mem[i] = valueOf(static_cast<uint64_t>(i));
        } else {
            THOR_UNREACHABLE();
        }
        weights.copyFromAsync(buffer, initStream);
    }

    std::optional<uint64_t> seed_;

    // virtual Event performCopy(Tensor buffer, Tensor tensorToInitialize, std::vector<Stream> streams);

    Tensor weights;
    uint64_t layerFanIn = 0;
    uint64_t layerFanOut = 0;
};

}  // namespace ThorImplementation
