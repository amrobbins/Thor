#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/Activations/Activation.h"

namespace Thor {

class Exponential : public Activation {
   public:
    class Builder;
    Exponential() {}

    ~Exponential() override {}

    std::shared_ptr<Layer> clone() const override {
        // The clone keeps the id, as every layer's clone does, so the network's copy is named by the layer build() returned.
        return std::make_shared<Exponential>(*this);
    }

    ThorImplementation::Expression toExpression(const ThorImplementation::Expression& input) const override {
        return input.exp();
    }

    std::string getLayerType() const override { return "Exponential"; }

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

class Exponential::Builder : public Activation::Builder {
   public:
    std::shared_ptr<Activation> build() override {
        std::shared_ptr<Exponential> exponential = std::make_shared<Exponential>();
        if (_featureInput.has_value()) {
            THOR_THROW_IF_FALSE(_network.has_value());
            applyStandaloneConfiguration(*exponential);
            exponential->initialized = true;
            exponential->addToNetwork(_network.value());
        } else {
            exponential->initialized = true;
        }

        return exponential;
    }

    Exponential::Builder &network(Network &_network) override {
        Activation::Builder::network(_network);
        return *this;
    }

    Exponential::Builder &featureInput(Tensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }

    Exponential::Builder &featureInput(RaggedTensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }
};

}  // namespace Thor
