#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include <memory>
#include <optional>
#include <stdexcept>
#include "DeepLearning/Api/Initializers/UniformRandom.h"
#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Api/Layers/Learning/TrainableLayer.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Parameter/ParameterSpecification.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/BatchNormalization.h"

namespace Thor {

/**
 * BatchNormalization trains its batch statistics and trainable parameters only
 * on full-capacity training batches. Validation, inference, and partial-capacity
 * training batches use the stored running statistics. Partial training batches
 * still propagate gradients to earlier layers, but do not update this layer's
 * scale, bias, running mean, or running variance.
 *
 * An activation (Builder::activation) runs in the normalization's kernels: the layer's output is activation(BN(x)), with
 * neither the normalized value nor the activation's input stored or read again (the backward recomputes them from x). It
 * must be pointwise (takesActivation: ReLU, ReLU6, GELU, Swish, Tanh and the like; not Softmax or a gated linear unit).
 * Convolution1d/2d/3d's batchNormalization() hands the convolution's activation to the normalization this way.
 *
 * Placed for inference only behind a Convolution1d, 2d or 3d whose output it alone reads, the layer is folded into the
 * convolution (Convolution2d::foldsNextLayerAtInference): the convolution's kernels give this layer's output, and this
 * layer launches nothing. Its parameters are what they were: saved, loaded and returned as trained.
 */
class BatchNormalization : public TrainableLayer {
   public:
    class Builder;
    BatchNormalization() {}

    ~BatchNormalization() override {}

    std::shared_ptr<Layer> clone() const override { return std::make_shared<BatchNormalization>(*this); }

    // The batches the running statistics average: the next training batch's weight in them is 1 / (that + 1) until the
    // configured factor is larger, so a placement that took the statistics without it would overwrite them with its
    // first batch's.
    void copyPlacedState(ThorImplementation::Layer &destination, const ThorImplementation::Layer &source) const override;
    void loadPlacedState(ThorImplementation::Layer &destination, const nlohmann::json &savedLayer) const override;

    virtual std::optional<double> getExponentialRunningAverageFactor() { return exponentialRunningAverageFactor; }
    virtual std::optional<double> getEpsilon() { return epsilon; }
    // The activation the layer applies after the normalization, or nullptr.
    std::shared_ptr<Activation> getActivation() const { return activation; }

    // Whether the normalization's kernels can run `activation` as their epilogue (nullptr: none, which they always can).
    static bool takesActivation(const std::shared_ptr<Activation> &activation);

    std::string getLayerType() const override { return "BatchNormalization"; }

    nlohmann::json serialize(thor_file::TarWriter &archiveWriter,
                             Stream stream,
                             bool saveOptimizerState,
                             ThorImplementation::StampedNetwork &stampedNetwork) const override;
    static void deserialize(std::shared_ptr<thor_file::TarReader> &archiveReader, const nlohmann::json &j, Network *network);
    nlohmann::json architectureJson() const override;

   protected:
    std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                     std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     const bool inferenceOnly) const override {
        THOR_THROW_IF_FALSE(initialized);

        std::vector<std::shared_ptr<ThorImplementation::PhysicalParameter>> physicalParameters;
        for (const auto& parameter : getParameters()) {
            THOR_THROW_IF_FALSE(parameter != nullptr);
            physicalParameters.push_back(parameter->stamp());
        }

        std::shared_ptr<ThorImplementation::BatchNormalization> physicalBatchNormalization =
            std::make_shared<ThorImplementation::BatchNormalization>(placement,
                                                                     inferenceOnly,
                                                                     numItemsObserved,
                                                                     exponentialRunningAverageFactor,
                                                                     epsilon,
                                                                     DataType::FP32,
                                                                     physicalParameters,
                                                                     getId(),
                                                                     activationExpression());

        // An inference-only stamp behind a convolution that takes this layer (Layer::foldsNextLayerAtInference): the
        // convolution's stamp reads a filter and a bias with this normalization folded in and runs its activation, and
        // this layer hands its parameters over and its input on.
        if (inferenceOnly && stampFoldPartner_ != nullptr)
            foldInto(drivingLayer, physicalBatchNormalization);

        return physicalBatchNormalization;
    }

   private:
    // The activation as the implementation layer takes it: an expression of z (kDirectConv1dEpilogueInput).
    std::optional<ThorImplementation::Expression> activationExpression() const;
    // Folds `stamped` into the fold `convolution`, the layer stamped in front of it, holds.
    static void foldInto(const std::shared_ptr<ThorImplementation::Layer> &convolution,
                         const std::shared_ptr<ThorImplementation::BatchNormalization> &stamped);

    double exponentialRunningAverageFactor;
    double epsilon;
    uint64_t numItemsObserved = 0;
    std::shared_ptr<Activation> activation;
};

class BatchNormalization::Builder {
   public:
    virtual ~Builder() = default;

    virtual BatchNormalization build() {
        THOR_THROW_IF_FALSE(_network.has_value());
        THOR_THROW_IF_FALSE(!_featureInputs.empty());

        BatchNormalization batchNormalization;
        batchNormalization.featureInputs = _featureInputs;
        batchNormalization.exponentialRunningAverageFactor = 0.05;
        if (_exponentialRunningAverageFactor.has_value())
            batchNormalization.exponentialRunningAverageFactor = _exponentialRunningAverageFactor.value();
        batchNormalization.epsilon = 0.0001;
        if (_epsilon.has_value())
            batchNormalization.epsilon = _epsilon.value();
        if (_activation != nullptr) {
            if (!BatchNormalization::takesActivation(_activation))
                throw std::invalid_argument("BatchNormalization cannot take the " + _activation->getLayerType() +
                                            " activation: its kernels run a pointwise activation only. Add it as its own layer "
                                            "after the normalization.");
            batchNormalization.activation = _activation;
        }

        // BatchNorm owns trainable scale/bias plus persistent non-trainable running statistics. Register all four as API
        // parameters so initialization and save/load use the same ParameterSpecification machinery as other trainable layers.
        const std::vector<uint64_t>& inputDims = batchNormalization.featureInputs.front().getDimensions();
        THOR_THROW_IF_FALSE(!inputDims.empty());
        const uint64_t channelCount = inputDims.back();  // channels-last: [C], [H, W, C] or [D, H, W, C]

        std::shared_ptr<Initializer> weightsInitializer = UniformRandom::Builder().minValue(1.0f).maxValue(1.0f).build();
        ParameterSpecification::Builder weightsBuilder;
        weightsBuilder.name("weights").shape({channelCount}).dtype(DataType::FP32).initializer(weightsInitializer).trainable(true);
        if (_layerOptimizer != nullptr)
            weightsBuilder.optimizer(_layerOptimizer);
        batchNormalization.addParameter(std::make_shared<ParameterSpecification>(weightsBuilder.build()));

        std::shared_ptr<Initializer> biasesInitializer = UniformRandom::Builder().minValue(0.0f).maxValue(0.0f).build();
        ParameterSpecification::Builder biasesBuilder;
        biasesBuilder.name("biases").shape({channelCount}).dtype(DataType::FP32).initializer(biasesInitializer).trainable(true);
        if (_layerOptimizer != nullptr)
            biasesBuilder.optimizer(_layerOptimizer);
        batchNormalization.addParameter(std::make_shared<ParameterSpecification>(biasesBuilder.build()));

        std::shared_ptr<Initializer> runningMeanInitializer = UniformRandom::Builder().minValue(0.0f).maxValue(0.0f).build();
        ParameterSpecification::Builder runningMeanBuilder;
        runningMeanBuilder.name("running_mean")
            .shape({channelCount})
            .dtype(DataType::FP32)
            .initializer(runningMeanInitializer)
            .trainable(false);
        batchNormalization.addParameter(std::make_shared<ParameterSpecification>(runningMeanBuilder.build()));

        std::shared_ptr<Initializer> runningVarianceInitializer = UniformRandom::Builder().minValue(1.0f).maxValue(1.0f).build();
        ParameterSpecification::Builder runningVarianceBuilder;
        runningVarianceBuilder.name("running_variance")
            .shape({channelCount})
            .dtype(DataType::FP32)
            .initializer(runningVarianceInitializer)
            .trainable(false);
        batchNormalization.addParameter(std::make_shared<ParameterSpecification>(runningVarianceBuilder.build()));

        batchNormalization.initialized = true;

        for (uint32_t i = 0; i < batchNormalization.featureInputs.size(); ++i) {
            batchNormalization.featureOutputs.push_back(batchNormalization.featureInputs[i].clone());
            batchNormalization.outputTensorFromInputTensor[batchNormalization.featureInputs[i]] = batchNormalization.featureOutputs[i];
            batchNormalization.inputTensorFromOutputTensor[batchNormalization.featureOutputs[i]] = batchNormalization.featureInputs[i];
        }
        batchNormalization.addToNetwork(_network.value());

        return batchNormalization;
    }

    virtual BatchNormalization::Builder &network(Network &_network) {
        THOR_THROW_IF_FALSE(!this->_network.has_value());
        this->_network = &_network;
        return *this;
    }

    virtual BatchNormalization::Builder &featureInput(Tensor _featureInput) {
        this->_featureInputs.push_back(_featureInput);
        if (_featureInputs.size() > 1) {
            THOR_THROW_IF_FALSE(_featureInputs.back().getDataType() == _featureInputs.front().getDataType());
            THOR_THROW_IF_FALSE(_featureInputs.back().getDimensions() == _featureInputs.front().getDimensions());
        }
        return *this;
    }

    virtual BatchNormalization::Builder &exponentialRunningAverageFactor(double exponentialRunningAverageFactor) {
        THOR_THROW_IF_FALSE(!_exponentialRunningAverageFactor.has_value());
        THOR_THROW_IF_FALSE(exponentialRunningAverageFactor > 0.0);
        THOR_THROW_IF_FALSE(exponentialRunningAverageFactor <= 1.0);
        this->_exponentialRunningAverageFactor = exponentialRunningAverageFactor;
        return *this;
    }

    virtual BatchNormalization::Builder &epsilon(double epsilon) {
        THOR_THROW_IF_FALSE(!_epsilon.has_value());
        THOR_THROW_IF_FALSE(epsilon > 0.0);
        this->_epsilon = epsilon;
        return *this;
    }

    // Applied in the normalization's kernels: the layer's output is activation(BN(x)). Pointwise only (takesActivation).
    virtual BatchNormalization::Builder &activation(std::shared_ptr<Activation> _activation) {
        THOR_THROW_IF_FALSE(this->_activation == nullptr);
        THOR_THROW_IF_FALSE(_activation != nullptr);
        this->_activation = std::move(_activation);
        return *this;
    }

    virtual BatchNormalization::Builder &optimizer(std::shared_ptr<Optimizer> _layerOptimizer) {
        THOR_THROW_IF_FALSE(this->_layerOptimizer == nullptr);
        this->_layerOptimizer = _layerOptimizer;
        return *this;
    }

   private:
    std::optional<Network *> _network;
    std::vector<Tensor> _featureInputs;
    std::optional<double> _exponentialRunningAverageFactor;
    std::optional<double> _epsilon;
    std::shared_ptr<Optimizer> _layerOptimizer;
    std::shared_ptr<Activation> _activation;
};

}  // namespace Thor
