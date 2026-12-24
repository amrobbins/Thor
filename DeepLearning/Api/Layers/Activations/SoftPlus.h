#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/Activations/Activation.h"

namespace Thor {

class SoftPlus : public Activation {
   public:
    class Builder;
    SoftPlus() {}

    ~SoftPlus() override {}

    std::shared_ptr<Layer> clone() const override {
        // The clone keeps the id, as every layer's clone does, so the network's copy is named by the layer build() returned.
        return std::make_shared<SoftPlus>(*this);
    }

    ThorImplementation::Expression toExpression(const ThorImplementation::Expression& input) const override {
        return input.softplus();
    }

    std::string getLayerType() const override { return "SoftPlus"; }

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

class SoftPlus::Builder : public Activation::Builder {
   public:
    std::shared_ptr<Activation> build() override {
        std::shared_ptr<SoftPlus> softPlus = std::make_shared<SoftPlus>();
        if (_featureInput.has_value()) {
            THOR_THROW_IF_FALSE(_network.has_value());
            applyStandaloneConfiguration(*softPlus);
            softPlus->initialized = true;
            softPlus->addToNetwork(_network.value());
        } else {
            softPlus->initialized = true;
        }

        return softPlus;
    }

    SoftPlus::Builder &network(Network &_network) override {
        Activation::Builder::network(_network);
        return *this;
    }

    SoftPlus::Builder &featureInput(Tensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }

    SoftPlus::Builder &featureInput(RaggedTensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }
};

}  // namespace Thor
