#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/Activations/Activation.h"

namespace Thor {

class Swish : public Activation {
   public:
    class Builder;
    Swish() {}

    ~Swish() override {}

    std::shared_ptr<Layer> clone() const override {
        // The clone keeps the id, as every layer's clone does, so the network's copy is named by the layer build() returned.
        return std::make_shared<Swish>(*this);
    }

    ThorImplementation::Expression toExpression(const ThorImplementation::Expression& input) const override {
        return input.swish();
    }

    std::string getLayerType() const override { return "Swish"; }

   protected:
    std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                     std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     const bool inferenceOnly) const override {
        (void)drivingApiLayer;
        return stampExpressionBackedActivation(placement, connectingApiTensor, inferenceOnly, drivingLayer);
    }

    uint64_t getFirstInstanceMemRequirementInBytes(uint32_t batchSize, ThorImplementation::TensorPlacement tensorPlacement) const override {
        (void)tensorPlacement;
        return getExpressionBackedActivationMemRequirementInBytes(batchSize);
    }
};

class Swish::Builder : public Activation::Builder {
   public:
    std::shared_ptr<Activation> build() override {
        std::shared_ptr<Swish> swish = std::make_shared<Swish>();
        if (_featureInput.has_value()) {
            THOR_THROW_IF_FALSE(_network.has_value());
            applyStandaloneConfiguration(*swish);
            swish->initialized = true;
            swish->addToNetwork(_network.value());
        } else {
            swish->initialized = true;
        }

        return swish;
    }

    Swish::Builder &network(Network &_network) override {
        Activation::Builder::network(_network);
        return *this;
    }

    Swish::Builder &featureInput(Tensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }

    Swish::Builder &featureInput(RaggedTensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }
};

}  // namespace Thor
