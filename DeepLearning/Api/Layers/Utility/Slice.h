#pragma once

#include "DeepLearning/Api/Layers/Layer.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace Thor {

/**
 * Slice keeps the entries [start, start + length) of one axis (a negative start counts from the end). The axis counts
 * the per-example dimensions (the batch is not one of them); a RaggedTensor input slices a trailing value axis and the
 * output shares its row partition. The output is a dense tensor of its own: forward is one dense copy of the window
 * of the valid examples (ragged: the active packed values), backward one launch that writes the window's gradient
 * into the input's and zeros around it.
 *
 * The output keeps the input's data type unless outputDataType is set; then the window is converted as it moves (one
 * launch), and its gradient is converted back to the input's type. A gradient passes only between floating-point
 * types: an integral output takes none.
 */
class Slice : public Layer {
   public:
    class Builder;

    Slice() = default;
    ~Slice() override = default;

    std::shared_ptr<Layer> clone() const override { return std::make_shared<Slice>(*this); }
    std::string getLayerType() const override { return "Slice"; }

    uint64_t getAxis() const { return axis; }
    int64_t getStart() const { return start; }
    uint64_t getLength() const { return length; }
    DataType getOutputDataType() const { return featureOutput.value().getDataType(); }

    [[nodiscard]] bool getUseRagged() const { return raggedFeatureInput.has_value(); }
    [[nodiscard]] std::optional<RaggedTensor> getRaggedFeatureInput() const { return raggedFeatureInput; }
    [[nodiscard]] std::optional<RaggedTensor> getRaggedFeatureOutput() const { return raggedFeatureOutput; }

    std::vector<Tensor> getAllInputTensors() const override {
        if (!raggedFeatureInput.has_value()) return Layer::getAllInputTensors();
        return {raggedFeatureInput->getValues(), raggedFeatureInput->getRowPartitionToken()};
    }
    std::vector<Tensor> getOutputsFromInput(Tensor inputTensor) override;
    bool mustConnectAllInputsToDriveOutput() const override { return raggedFeatureInput.has_value(); }
    void informThatInputConnectionMade(Tensor inputTensor) override;
    void resetGraphTraversalState() override;
    int getConnectionType(Tensor connectingTensor) const override;
    [[nodiscard]] ThorImplementation::RaggedPartitionRequirement
    getRaggedPartitionRequirementForInput(const Tensor& inputTensor) const override {
        if (raggedFeatureInput.has_value() && inputTensor == raggedFeatureInput->getRowPartitionToken())
            return ThorImplementation::RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT;
        return Layer::getRaggedPartitionRequirementForInput(inputTensor);
    }

    [[nodiscard]] uint64_t getOutputTensorBytes(uint32_t batchSize) const override;

    nlohmann::json architectureJson() const override;
    static void deserialize(const nlohmann::json& j, Network* network);

   protected:
    std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                     std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     bool inferenceOnly) const override;

    uint64_t getFirstInstanceMemRequirementInBytes(uint32_t batchSize,
                                                   ThorImplementation::TensorPlacement tensorPlacement) const override;

   private:
    static uint64_t normalizeStart(int64_t start, uint64_t axisLength);

    uint64_t axis = 0;
    int64_t start = 0;
    uint64_t length = 0;
    std::optional<RaggedTensor> raggedFeatureInput;
    std::optional<RaggedTensor> raggedFeatureOutput;
    std::set<uint32_t> connectedInputPortIndices;
    bool emittedFeatureOutputAfterAllInputsConnected = false;

    friend class Builder;
};

class Slice::Builder {
   public:
    virtual ~Builder() = default;

    virtual Slice build();

    virtual Builder& network(Network& network) {
        if (_network.has_value())
            throw std::runtime_error("Slice network may only be set once.");
        _network = &network;
        return *this;
    }

    virtual Builder& featureInput(Tensor featureInput) {
        if (_featureInput.has_value() || _raggedFeatureInput.has_value())
            throw std::runtime_error("Slice feature input may only be set once.");
        _featureInput = std::move(featureInput);
        return *this;
    }

    virtual Builder& featureInput(RaggedTensor featureInput) {
        if (_featureInput.has_value() || _raggedFeatureInput.has_value())
            throw std::runtime_error("Slice feature input may only be set once.");
        if (!featureInput.isInitialized())
            throw std::invalid_argument("Slice ragged feature input must be initialized.");
        _raggedFeatureInput = featureInput;
        _featureInput = featureInput.getValues();
        return *this;
    }

    virtual Builder& axis(uint64_t axis) {
        if (_axis.has_value())
            throw std::runtime_error("Slice axis may only be set once.");
        _axis = axis;
        return *this;
    }

    virtual Builder& start(int64_t start) {
        if (_start.has_value())
            throw std::runtime_error("Slice start may only be set once.");
        _start = start;
        return *this;
    }

    virtual Builder& length(uint64_t length) {
        if (_length.has_value())
            throw std::runtime_error("Slice length may only be set once.");
        _length = length;
        return *this;
    }

    // The output's data type; the input's when not set.
    virtual Builder& outputDataType(DataType outputDataType) {
        if (_outputDataType.has_value())
            throw std::runtime_error("Slice output data type may only be set once.");
        if (!Tensor::dataTypeValid(outputDataType))
            throw std::invalid_argument("Slice output data type is not a valid data type.");
        _outputDataType = outputDataType;
        return *this;
    }

   private:
    std::optional<Network*> _network;
    std::optional<Tensor> _featureInput;
    std::optional<RaggedTensor> _raggedFeatureInput;
    std::optional<uint64_t> _axis;
    std::optional<int64_t> _start;
    std::optional<uint64_t> _length;
    std::optional<DataType> _outputDataType;
};

}  // namespace Thor
