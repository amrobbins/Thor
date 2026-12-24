#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include <optional>

namespace Thor {

class Elu : public Activation {
   public:
    class Builder;
    Elu(float alpha) : alpha(alpha) {}

    ~Elu() override {}

    std::shared_ptr<Layer> clone() const override {
        // The clone keeps the id, as every layer's clone does, so the network's copy is named by the layer build() returned.
        return std::make_shared<Elu>(*this);
    }

    ThorImplementation::Expression toExpression(const ThorImplementation::Expression& input) const override {
        return input.elu(alpha);
    }

    std::string getLayerType() const override { return "Elu"; }

    nlohmann::json architectureJson() const override {
        nlohmann::json j = Activation::architectureJson();
        j["alpha"] = alpha;
        return j;
    }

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

    const float alpha;
};

class Elu::Builder : public Activation::Builder {
   public:
    std::shared_ptr<Activation> build() override {
        float alpha = 1.0f;
        if (_alpha.has_value())
            alpha = _alpha.value();

        std::shared_ptr<Elu> elu = std::make_shared<Elu>(alpha);
        if (_featureInput.has_value()) {
            THOR_THROW_IF_FALSE(_network.has_value());
            applyStandaloneConfiguration(*elu);
            elu->initialized = true;
            elu->addToNetwork(_network.value());
        } else {
            elu->initialized = true;
        }

        return elu;
    }

    virtual Elu::Builder &alpha(float _alpha) {
        THOR_THROW_IF_FALSE(!this->_alpha.has_value());
        THOR_THROW_IF_FALSE(_alpha >= 0);
        this->_alpha = _alpha;
        return *this;
    }

    Elu::Builder &network(Network &_network) override {
        Activation::Builder::network(_network);
        return *this;
    }

    Elu::Builder &featureInput(Tensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }

    Elu::Builder &featureInput(RaggedTensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }

   private:
    std::optional<float> _alpha;
};

}  // namespace Thor
