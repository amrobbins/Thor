#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Implementation/Layers/Activation/Softmax.h"
#include "DeepLearning/Implementation/Layers/Loss/LossDType.h"
#include <optional>

namespace Thor {

class CategoricalCrossEntropy;

class Softmax : public Activation {
   public:
    class Builder;
    Softmax() : backwardComputedExternally(false) {}

    ~Softmax() override {}

    std::shared_ptr<Layer> clone() const override {
        // The clone keeps the id, as every layer's clone does, so the network's copy is named by the layer build() returned.
        return std::make_shared<Softmax>(*this);
    }

    static void validateFeatureInputDataType(DataType dataType) {
        switch (dataType) {
            case DataType::FP16:
            case DataType::BF16:
            case DataType::FP32:
                return;
            case DataType::FP8_E4M3:
            case DataType::FP8_E5M2:
                throw std::invalid_argument(
                    "Softmax does not accept FP8 input tensors. Cast to FP16, BF16, or FP32 before Softmax.");
            default:
                throw std::invalid_argument("Softmax supports FP16, BF16, and FP32 input tensors.");
        }
    }

    bool supportsRaggedStandalone() const override { return true; }
    bool supportsRaggedLearningLayerFusion() const override { return false; }

    ThorImplementation::Expression toExpression(const ThorImplementation::Expression& input) const override {
        return input.softmax();
    }

    ThorImplementation::RaggedExpression toRaggedExpression(
        const ThorImplementation::RaggedExpression& input) const override {
        // Ordinary ragged Softmax is tokenwise: normalize independently over the
        // final trailing/channel dimension for every active packed value.  Do not
        // route this through the default mapValues(toExpression) hook:
        // RaggedExpression::softmax() carries the exact active-prefix metadata and
        // lowers to the dedicated ragged softmax forward/backward boundary.
        return input.softmax();
    }

    std::string getLayerType() const override { return "Softmax"; }

    // The predictions of a loss's probabilities output where the loss is not stamped (the inference placement of a
    // loaded training artifact): softmax(logits) into that same tensor, by the loss-owned implementation softmax (the
    // same kernel and bits as the loss's output). Not added to the network's layer list: Network puts it in the graph
    // indexes of that placement only. FP8 logits too (their probabilities FP16, as the loss writes them).
    static std::shared_ptr<Softmax> predictionsOfLogits(Tensor logits, Tensor probabilities) {
        if (!ThorImplementation::LossDType::isFp8DType(logits.getDataType())) validateFeatureInputDataType(logits.getDataType());
        THOR_THROW_IF_FALSE(probabilities.getDataType() == ThorImplementation::LossDType::probabilitiesDTypeOf(logits.getDataType()));
        THOR_THROW_IF_FALSE(probabilities.getDimensions() == logits.getDimensions());
        std::shared_ptr<Softmax> softmax = std::make_shared<Softmax>();
        softmax->backwardComputedExternally = true;
        softmax->featureInput = logits;
        softmax->featureOutput = probabilities;
        softmax->initialized = true;
        return softmax;
    }

   protected:
    void validateStandaloneInputDataType(DataType dataType) const override { validateFeatureInputDataType(dataType); }

    std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                     std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     const bool inferenceOnly) const override {
        (void)drivingApiLayer;
        THOR_THROW_IF_FALSE(initialized);
        if (featureInput.has_value() && connectingApiTensor == featureInput.value() &&
            !(backwardComputedExternally && ThorImplementation::LossDType::isFp8DType(connectingApiTensor.getDataType()))) {
            validateFeatureInputDataType(connectingApiTensor.getDataType());
        }

        if (backwardComputedExternally) {
            // Loss-owned softmax keeps the legacy dense external-backward physical-layer contract.
            // CategoricalCrossEntropy's softmax is dense, so this path has no
            // row-partition input and must be driven by the values tensor itself.
            THOR_THROW_IF_FALSE(connectingApiTensor == featureInput.value());
            return std::make_shared<ThorImplementation::Softmax>(true);
        }

        return stampExpressionBackedActivation(placement, connectingApiTensor, inferenceOnly, drivingLayer);
    }

    uint64_t getFirstInstanceMemRequirementInBytes(uint32_t batchSize, ThorImplementation::TensorPlacement tensorPlacement) const override {
        (void)tensorPlacement;
        if (!backwardComputedExternally) return getExpressionBackedActivationMemRequirementInBytes(batchSize);
        // Loss-owned dense softmax keeps the legacy physical-layer accounting.
        return batchSize * (featureOutput.value().getTotalSizeInBytes() + featureInput.value().getTotalSizeInBytes());
    }

    bool backwardComputedExternally;
};

class Softmax::Builder : public Activation::Builder {
   public:
    std::shared_ptr<Activation> build() override {
        std::shared_ptr<Softmax> softmax = std::make_shared<Softmax>();
        softmax->backwardComputedExternally = _backwardComputedExternally.value_or(false);
        if (_featureInput.has_value()) {
            // Standalone layer support.  Use the common initializer so a RaggedTensor
            // remains ragged and preserves its logical row partition exactly.
            THOR_THROW_IF_FALSE(_network.has_value());
            applyStandaloneConfiguration(*softmax);
            softmax->initialized = true;
            softmax->addToNetwork(_network.value());
        } else {
            // Template activation support.
            softmax->initialized = true;
        }

        return softmax;
    }

    Softmax::Builder &network(Network &_network) override {
        Activation::Builder::network(_network);
        return *this;
    }

    Softmax::Builder &featureInput(Tensor _featureInput) override {
        Softmax::validateFeatureInputDataType(_featureInput.getDataType());
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }

    Softmax::Builder &featureInput(RaggedTensor _featureInput) override {
        Softmax::validateFeatureInputDataType(_featureInput.getValuesDataType());
        Activation::Builder::featureInput(_featureInput);
        return *this;
    }

   protected:
    Softmax::Builder &backwardComputedExternally() {
        THOR_THROW_IF_FALSE(!_backwardComputedExternally.has_value());
        _backwardComputedExternally = true;
        return *this;
    }

   private:
    std::optional<bool> _backwardComputedExternally;

    friend class Thor::CategoricalCrossEntropy;
};

}  // namespace Thor
