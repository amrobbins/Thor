#pragma once
#include <optional>

#include "DeepLearning/Implementation/Layers/Layer.h"

namespace ThorImplementation {

class GradientRivet : public Layer {
   public:
    virtual ~GradientRivet() {}

    GradientRivet() {}

    // passThrough: the output is the input tensor itself, and forward copies nothing (a benchmark's rivet, where a copy
    // in front of an operation that runs at copy speed would be a whole operation of its own). Otherwise the output is
    // a tensor of its own, a copy of the input.
    explicit GradientRivet(bool passThrough) : passThrough(passThrough) {}

    virtual std::optional<Tensor> createFeatureOutputTensor() {
        assert(featureInput.has_value());
        featureOutput = passThrough ? featureInput.value() : featureInput.value().clone();
        return featureOutput;
    }

    // Keeps its gradient path (a prune, to no tensor, is ignored: that is the rivet's purpose), but follows a swap of its
    // error tensor for another (gradient sharing, the backward tensor pool): it reads whatever its downstream writes.
    virtual void replaceErrorInput(std::optional<Tensor> oldErrorInput, std::optional<Tensor> newErrorInput) {
        if (oldErrorInput.has_value() && newErrorInput.has_value() && errorInput.has_value() && errorInput.value() == oldErrorInput.value())
            errorInput = newErrorInput;
    }

    virtual void connectToNextLayer(Layer *nextLayer, int driverConnectionType = 0, int loaderConnectionType = 0) {
        assert(!compiled);

        assert(!this->nextLayer.has_value());
        this->nextLayer = nextLayer;
        if (nextLayer->hasFeatureInput())
            featureOutput = createFeatureOutputTensor();
        else
            featureOutput = std::nullopt;

        errorInput = nextLayer->connectToPreviousLayer(this, featureOutput, stream, true, loaderConnectionType);

        if (errorInput.has_value() && featureOutput.has_value()) {
            assert(errorInput.value().getDescriptor() == featureOutput.value().getDescriptor());
            assert(errorInput.value().getPlacement() == featureOutput.value().getPlacement());
        }

        ensureNoDeviceCrossing();
    }

    virtual void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream stream) {
        assert(inputTensor.has_value());
        assert(outputTensor.has_value());
        if (passThrough) {
            assert(outputTensor.value() == inputTensor.value());
            return;
        }
        outputTensor.value().copyFromAsync(inputTensor.value(), stream);
    }

    virtual void backProp(std::optional<Tensor> dataIn, std::optional<Tensor> errorIn, std::optional<Tensor> errorOut, Stream stream) {
        assert(errorIn.has_value());
        if (errorOut.has_value())
            errorOut.value().copyFromAsync(errorIn.value(), stream);
    }

   private:
    bool passThrough = false;
};

}  // namespace ThorImplementation
