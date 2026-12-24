#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/Activations/Activation.h"

namespace Thor {

class Relu : public Activation {
   public:
    class Builder;
    Relu() {}

    ~Relu() override {}

    std::shared_ptr<Layer> clone() const override {
        // The clone keeps the id, as every layer's clone does, so the network's copy is named by the layer build() returned.
        return std::make_shared<Relu>(*this);
    }

    ThorImplementation::Expression toExpression(const ThorImplementation::Expression& input) const override {
        return input.relu();
    }

    std::string getLayerType() const override { return "Relu"; }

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

class Relu::Builder : public Activation::Builder {
   public:
    std::shared_ptr<Activation> build() override {
        std::shared_ptr<Relu> relu = std::make_shared<Relu>();
        if (_featureInput.has_value()) {
            // Standalone layer support.
            THOR_THROW_IF_FALSE(_network.has_value());
            applyStandaloneConfiguration(*relu);
            relu->initialized = true;
            relu->addToNetwork(_network.value());
        } else {
            // Template activation support
            relu->initialized = true;
        }

        return relu;
    }

    Relu::Builder &network(Network &_network) override {
        Activation::Builder::network(_network);
        return *this;
    }

    Relu::Builder &featureInput(Tensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }

    Relu::Builder &featureInput(RaggedTensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }

    Relu::Builder &epilogue(const ThorImplementation::Expression& expression) override {
        Activation::Builder::epilogue(expression);
        return *this;
    }

    Relu::Builder &epilogueInput(const std::string& inputName, Tensor tensor) override {
        Activation::Builder::epilogueInput(inputName, tensor);
        return *this;
    }
};

}  // namespace Thor
