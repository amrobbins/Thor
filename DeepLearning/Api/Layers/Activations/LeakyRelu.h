#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/Activations/Activation.h"

#include <cmath>
#include <optional>

namespace Thor {

// x where x > 0, else negativeSlope * x. Its gradient is 1 above 0 and negativeSlope at and below it, so with a slope of 0
// it is Relu's, at 0 as well.
class LeakyRelu : public Activation {
   public:
    class Builder;
    LeakyRelu(double negativeSlope = 0.01) : negativeSlope(negativeSlope) { THOR_THROW_IF_FALSE(std::isfinite(negativeSlope)); }

    ~LeakyRelu() override {}

    std::shared_ptr<Layer> clone() const override {
        // The clone keeps the id, as every layer's clone does, so the network's copy is named by the layer build() returned.
        return std::make_shared<LeakyRelu>(*this);
    }

    ThorImplementation::Expression toExpression(const ThorImplementation::Expression& input) const override {
        return input.leakyRelu(negativeSlope);
    }

    std::string getLayerType() const override { return "LeakyRelu"; }

    nlohmann::json architectureJson() const override {
        nlohmann::json j = Activation::architectureJson();
        j["negative_slope"] = negativeSlope;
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

    const double negativeSlope;
};

class LeakyRelu::Builder : public Activation::Builder {
   public:
    virtual LeakyRelu::Builder& negativeSlope(double negativeSlope) {
        THOR_THROW_IF_FALSE(!this->_negativeSlope.has_value());
        THOR_THROW_IF_FALSE(std::isfinite(negativeSlope));
        this->_negativeSlope = negativeSlope;
        return *this;
    }

    std::shared_ptr<Activation> build() override {
        std::shared_ptr<LeakyRelu> activation = std::make_shared<LeakyRelu>(_negativeSlope.value_or(0.01));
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

    LeakyRelu::Builder &network(Network &_network) override {
        Activation::Builder::network(_network);
        return *this;
    }

    LeakyRelu::Builder &featureInput(Tensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }

    LeakyRelu::Builder &featureInput(RaggedTensor _featureInput) override {
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }

   private:
    std::optional<double> _negativeSlope;
};

}  // namespace Thor
