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
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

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

    // Refuses a range of values the weights' dtype cannot hold (a NaN bound too), as Tensor::fillRandom does: there is
    // no saturating policy for initial values. E4M3's 448 is the limit a user is most likely to reach.
    void refuseRangeOutsideWeights(const char *initializerName, double minValue, double maxValue) const {
        double largest = 0.0;
        switch (weights.getDataType()) {
            case DataType::FP8_E4M3:
                largest = 448.0;
                break;
            case DataType::FP8_E5M2:
                largest = 57344.0;
                break;
            case DataType::FP16:
                largest = 65504.0;
                break;
            case DataType::BF16:
                largest = 3.3895313892515355e38;
                break;
            case DataType::FP32:
                largest = static_cast<double>(std::numeric_limits<float>::max());
                break;
            default:
                return;  // fillWeights refuses the dtype itself
        }
        if (!(minValue >= -largest && maxValue <= largest)) {
            std::ostringstream message;
            message << initializerName << " range [" << minValue << ", " << maxValue << "] is outside the range of "
                    << TensorDescriptor::getElementTypeName(weights.getDataType()) << " weights [" << -largest << ", "
                    << largest << "].";
            throw std::invalid_argument(message.str());
        }
    }

    // Fills a host copy of the weights with valueOf(i) for every element i (in parallel; valueOf must depend on i and
    // the seed only), then copies it into the weights on initStream. Each value is rounded to nearest into the weights'
    // dtype (an initial value is not an accumulating store, so the stochastic-rounding setting does not apply); FP8
    // saturates to its largest finite value, as every FP8 store in Thor does.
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
        } else if (dataType == DataType::FP8_E4M3) {
            __nv_fp8_e4m3 *mem = buffer.getMemPtr<__nv_fp8_e4m3>();
#pragma omp parallel for num_threads(numThreads) schedule(static)
            for (int64_t i = 0; i < count; ++i) mem[i] = thor::rounding::toE4m3(valueOf(static_cast<uint64_t>(i)));
        } else if (dataType == DataType::FP8_E5M2) {
            __nv_fp8_e5m2 *mem = buffer.getMemPtr<__nv_fp8_e5m2>();
#pragma omp parallel for num_threads(numThreads) schedule(static)
            for (int64_t i = 0; i < count; ++i) mem[i] = thor::rounding::toE5m2(valueOf(static_cast<uint64_t>(i)));
        } else {
            throw std::invalid_argument("Initializer: weights of dtype " + TensorDescriptor::getElementTypeName(dataType) +
                                        " cannot be initialized; floating weights are FP8 E4M3, FP8 E5M2, FP16, BF16 or "
                                        "FP32.");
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
