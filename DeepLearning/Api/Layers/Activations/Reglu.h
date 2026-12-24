#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/Activations/GatedLinearUnitActivation.h"

namespace Thor {

class Reglu : public GatedLinearUnitActivation {
   public:
    class Builder;
    Reglu() : GatedLinearUnitActivation(GateKind::Relu) {}

    ~Reglu() override = default;

    std::shared_ptr<Layer> clone() const override {
        // The clone keeps the id, as every layer's clone does, so the network's copy is named by the layer build() returned.
        return std::make_shared<Reglu>(*this);
    }

    std::string getLayerType() const override { return "Reglu"; }

};

class Reglu::Builder : public Activation::Builder {
   public:
    std::shared_ptr<Activation> build() override {
        if (_epilogue.has_value() || !_epilogueInputBindings.empty()) {
            throw std::invalid_argument(
                "Standalone gated linear unit activations do not currently support activation epilogues.");
        }
        std::shared_ptr<Reglu> activation = std::make_shared<Reglu>();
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

    Reglu::Builder& network(Network& _network) override {
        Activation::Builder::network(_network);
        return *this;
    }

    Reglu::Builder& featureInput(Tensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }

    Reglu::Builder& featureInput(RaggedTensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }
};

}  // namespace Thor
