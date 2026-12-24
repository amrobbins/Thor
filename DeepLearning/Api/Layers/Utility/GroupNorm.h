#pragma once

#include "DeepLearning/Api/Initializers/Initializer.h"
#include "DeepLearning/Api/Initializers/UniformRandom.h"
#include "DeepLearning/Api/Layers/Learning/TrainableLayer.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Parameter/ParameterSpecification.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/GroupNorm.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace Thor {

// Group normalization (Wu and He, 2018) of a channels-last input [spatial..., C] (the batch dimension is added by
// stamping): each sample's channels in `groups` groups of C / groups neighbouring channels, a group normalized by its
// mean and variance over its channels and every spatial position, then a learned scale and bias a channel. No batch
// statistics: training and inference compute the same thing, at any batch size. groups == C is instance
// normalization (Thor::InstanceNorm); groups == 1 normalizes a sample over all its channels and positions. The input
// may have no spatial dimension ([C]): the statistics are then over a group's channels alone.
class GroupNorm : public TrainableLayer {
   public:
    class Builder;

    GroupNorm() = default;
    ~GroupNorm() override = default;

    std::shared_ptr<Layer> clone() const override { return std::make_shared<GroupNorm>(*this); }

    std::string getLayerType() const override { return "GroupNorm"; }

    uint64_t getChannelCount() const { return channelCount; }
    uint64_t getGroupCount() const { return groupCount; }
    double getEpsilon() const { return epsilon; }
    DataType getParameterDataType() const { return parameterDataType; }

    nlohmann::json serialize(thor_file::TarWriter& archiveWriter,
                             Stream stream,
                             bool saveOptimizerState,
                             ThorImplementation::StampedNetwork& stampedNetwork) const override;
    static void deserialize(std::shared_ptr<thor_file::TarReader>& archiveReader, const nlohmann::json& j, Network* network);
    nlohmann::json architectureJson() const override;

   protected:
    std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                     std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     const bool inferenceOnly) const override;

   private:
    static bool isGroupNormInputDataType(DataType dataType);
    static uint64_t checkedChannelCount(uint64_t channelCount);
    static uint64_t checkedGroupCount(uint64_t groupCount, uint64_t channelCount);
    static uint64_t channelCountFromInputDims(const std::vector<uint64_t>& inputDims);
    static void validateInputShape(const std::vector<uint64_t>& inputDims);

    uint64_t channelCount = 0;
    uint64_t groupCount = 0;
    double epsilon = 1.0e-5;
    DataType parameterDataType = DataType::FP32;

    friend class Network;
    friend class Builder;
};

class GroupNorm::Builder {
   public:
    virtual ~Builder() = default;

    virtual GroupNorm build();

    virtual GroupNorm::Builder& network(Network& network) {
        THOR_THROW_IF_FALSE(!this->_network.has_value());
        this->_network = &network;
        return *this;
    }

    virtual GroupNorm::Builder& featureInput(Tensor featureInput) {
        THOR_THROW_IF_FALSE(featureInput.isInitialized());
        this->_featureInputs.push_back(featureInput);
        if (_featureInputs.size() > 1) {
            THOR_THROW_IF_FALSE(_featureInputs.back().getDataType() == _featureInputs.front().getDataType());
            THOR_THROW_IF_FALSE(_featureInputs.back().getDimensions() == _featureInputs.front().getDimensions());
        }
        return *this;
    }

    // The groups a sample's channels are normalized in: 1 to the channel count, dividing it. Required.
    virtual GroupNorm::Builder& groups(uint64_t groups) {
        THOR_THROW_IF_FALSE(!this->_groups.has_value());
        this->_groups = groups;
        return *this;
    }

    virtual GroupNorm::Builder& epsilon(double epsilon) {
        THOR_THROW_IF_FALSE(!this->_epsilon.has_value());
        this->_epsilon = epsilon;
        return *this;
    }

    virtual GroupNorm::Builder& parameterDataType(DataType dtype) {
        THOR_THROW_IF_FALSE(!this->_parameterDataType.has_value());
        this->_parameterDataType = dtype;
        return *this;
    }

    virtual GroupNorm::Builder& weightsInitializer(std::shared_ptr<Initializer> initializer) {
        THOR_THROW_IF_FALSE(this->_weightsInitializer == nullptr);
        this->_weightsInitializer = initializer;
        return *this;
    }

    virtual GroupNorm::Builder& biasesInitializer(std::shared_ptr<Initializer> initializer) {
        THOR_THROW_IF_FALSE(this->_biasesInitializer == nullptr);
        this->_biasesInitializer = initializer;
        return *this;
    }

    virtual GroupNorm::Builder& weightsOptimizer(std::shared_ptr<Optimizer> optimizer) {
        THOR_THROW_IF_FALSE(this->_weightsOptimizer == nullptr);
        this->_weightsOptimizer = optimizer;
        return *this;
    }

    virtual GroupNorm::Builder& biasesOptimizer(std::shared_ptr<Optimizer> optimizer) {
        THOR_THROW_IF_FALSE(this->_biasesOptimizer == nullptr);
        this->_biasesOptimizer = optimizer;
        return *this;
    }

   private:
    void verifyConfig() const;

    std::optional<Network*> _network;
    std::vector<Tensor> _featureInputs;
    std::optional<uint64_t> _groups;
    std::optional<double> _epsilon;
    std::optional<DataType> _parameterDataType;
    std::shared_ptr<Initializer> _weightsInitializer = nullptr;
    std::shared_ptr<Initializer> _biasesInitializer = nullptr;
    std::shared_ptr<Optimizer> _weightsOptimizer = nullptr;
    std::shared_ptr<Optimizer> _biasesOptimizer = nullptr;
};

}  // namespace Thor
