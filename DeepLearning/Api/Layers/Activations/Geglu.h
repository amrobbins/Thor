#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/Activations/GatedLinearUnitActivation.h"

namespace Thor {

class Geglu : public GatedLinearUnitActivation {
   public:
    class Builder;
    Geglu() : GatedLinearUnitActivation(GateKind::Gelu) {}

    ~Geglu() override = default;

    std::shared_ptr<Layer> clone() const override {
        // The clone keeps the id, as every layer's clone does, so the network's copy is named by the layer build() returned.
        return std::make_shared<Geglu>(*this);
    }

    std::string getLayerType() const override { return "Geglu"; }

};

class Geglu::Builder : public Activation::Builder {
   public:
    std::shared_ptr<Activation> build() override {
        if (_epilogue.has_value() || !_epilogueInputBindings.empty()) {
            throw std::invalid_argument(
                "Standalone gated linear unit activations do not currently support activation epilogues.");
        }
        std::shared_ptr<Geglu> activation = std::make_shared<Geglu>();
        if (_featureInput.has_value()) {
            THOR_THROW_IF_FALSE(_network.has_value());
            applyStandaloneConfiguration(*activation);
            activation->initialized = true;
            activation->addToNetwork(_network.value());
        } else {
            activation->initialized = true;
        }
        return activation;
    }

    Geglu::Builder& network(Network& _network) override {
        Activation::Builder::network(_network);
        return *this;
    }

    Geglu::Builder& featureInput(Tensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }

    Geglu::Builder& featureInput(RaggedTensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }
};

}  // namespace Thor
