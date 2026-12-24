#include "DeepLearning/Api/Layers/Utility/GroupNorm.h"

#include <limits>
#include <stdexcept>
#include <string>

using namespace std;
using json = nlohmann::json;

namespace Thor {

bool GroupNorm::isGroupNormInputDataType(DataType dataType) {
    switch (dataType) {
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
            return true;
        default:
            return false;
    }
}

uint64_t GroupNorm::checkedChannelCount(uint64_t channelCount) {
    if (channelCount == 0) {
        throw invalid_argument("GroupNorm channel count must be non-zero.");
    }
    return channelCount;
}

uint64_t GroupNorm::checkedGroupCount(uint64_t groupCount, uint64_t channelCount) {
    if (groupCount == 0 || groupCount > channelCount || channelCount % groupCount != 0) {
        throw invalid_argument("GroupNorm groups must be 1 to the channel count and divide it; got " + to_string(groupCount) + " groups for " +
                               to_string(channelCount) + " channels.");
    }
    return groupCount;
}

uint64_t GroupNorm::channelCountFromInputDims(const vector<uint64_t>& inputDims) {
    validateInputShape(inputDims);
    return checkedChannelCount(inputDims.back());
}

void GroupNorm::validateInputShape(const vector<uint64_t>& inputDims) {
    if (inputDims.empty()) {
        throw invalid_argument("GroupNorm feature input dimensions must be [spatial..., C].");
    }
    if (inputDims.back() == 0) {
        throw invalid_argument("GroupNorm channel dimension must be non-zero.");
    }
    uint64_t spatial = 1;
    for (size_t i = 0; i + 1 < inputDims.size(); ++i) {
        if (inputDims[i] == 0) {
            throw invalid_argument("GroupNorm spatial dimensions must be non-zero.");
        }
        if (spatial > numeric_limits<uint64_t>::max() / inputDims[i]) {
            throw invalid_argument("GroupNorm spatial element count overflows uint64_t.");
        }
        spatial *= inputDims[i];
    }
}

GroupNorm GroupNorm::Builder::build() {
    if (_featureInputs.empty()) {
        throw invalid_argument("GroupNorm::Builder requires at least one featureInput().");
    }
    if (!_epsilon.has_value())
        _epsilon = 1.0e-5;
    if (!_parameterDataType.has_value())
        _parameterDataType = DataType::FP32;
    if (_weightsInitializer == nullptr)
        _weightsInitializer = UniformRandom::Builder().minValue(1.0f).maxValue(1.0f).build();
    if (_biasesInitializer == nullptr)
        _biasesInitializer = UniformRandom::Builder().minValue(0.0f).maxValue(0.0f).build();

    verifyConfig();

    GroupNorm layer;
    layer.featureInputs = _featureInputs;
    layer.channelCount = GroupNorm::channelCountFromInputDims(_featureInputs.front().getDimensions());
    layer.groupCount = GroupNorm::checkedGroupCount(_groups.value(), layer.channelCount);
    layer.epsilon = _epsilon.value();
    layer.parameterDataType = _parameterDataType.value();

    ParameterSpecification::Builder weightsBuilder;
    weightsBuilder.name("weights").shape({layer.channelCount}).dtype(layer.parameterDataType).initializer(_weightsInitializer).trainable(true);
    if (_weightsOptimizer != nullptr)
        weightsBuilder.optimizer(_weightsOptimizer);
    layer.addParameter(make_shared<ParameterSpecification>(weightsBuilder.build()));

    ParameterSpecification::Builder biasesBuilder;
    biasesBuilder.name("biases").shape({layer.channelCount}).dtype(layer.parameterDataType).initializer(_biasesInitializer).trainable(true);
    if (_biasesOptimizer != nullptr)
        biasesBuilder.optimizer(_biasesOptimizer);
    layer.addParameter(make_shared<ParameterSpecification>(biasesBuilder.build()));

    layer.initialized = true;

    for (uint32_t i = 0; i < layer.featureInputs.size(); ++i) {
        Tensor out = layer.featureInputs[i].clone();
        layer.featureOutputs.push_back(out);
        layer.outputTensorFromInputTensor[layer.featureInputs[i]] = out;
        layer.inputTensorFromOutputTensor[out] = layer.featureInputs[i];
    }

    layer.addToNetwork(_network.value());
    return layer;
}

void GroupNorm::Builder::verifyConfig() const {
    if (!_network.has_value()) {
        throw invalid_argument("GroupNorm::Builder requires network().");
    }
    if (_featureInputs.empty()) {
        throw invalid_argument("GroupNorm::Builder requires featureInput().");
    }
    if (!_groups.has_value()) {
        throw invalid_argument("GroupNorm::Builder requires groups().");
    }
    if (!_epsilon.has_value() || !(_epsilon.value() > 0.0)) {
        throw invalid_argument("GroupNorm epsilon must be > 0.");
    }
    if (_parameterDataType.value() != DataType::FP32) {
        throw invalid_argument("GroupNorm requires fp32 weights/biases.");
    }
    const DataType inputDataType = _featureInputs.front().getDataType();
    if (!GroupNorm::isGroupNormInputDataType(inputDataType)) {
        throw invalid_argument("GroupNorm feature input dtype must be fp16, bf16, or fp32.");
    }
    const vector<uint64_t> inputDims = _featureInputs.front().getDimensions();
    GroupNorm::validateInputShape(inputDims);
    (void)GroupNorm::checkedGroupCount(_groups.value(), inputDims.back());
    for (uint32_t i = 0; i < _featureInputs.size(); ++i) {
        if (!_featureInputs[i].isInitialized()) {
            throw invalid_argument("GroupNorm feature input is not initialized.");
        }
        if (_featureInputs[i].getDataType() != inputDataType) {
            throw invalid_argument("GroupNorm all feature inputs must have the same dtype.");
        }
        if (_featureInputs[i].getDimensions() != inputDims) {
            throw invalid_argument("GroupNorm all feature inputs must have the same dimensions.");
        }
    }
}

shared_ptr<ThorImplementation::Layer> GroupNorm::stamp(ThorImplementation::TensorPlacement placement,
                                                          shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                          shared_ptr<Thor::Layer> drivingApiLayer,
                                                          Thor::Tensor connectingApiTensor,
                                                          const bool inferenceOnly) const {
    (void)drivingLayer;
    (void)drivingApiLayer;
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(outputTensorFromInputTensor.find(connectingApiTensor) != outputTensorFromInputTensor.end());

    vector<shared_ptr<ThorImplementation::PhysicalParameter>> physicalParameters;
    for (const auto& parameter : getParameters()) {
        THOR_THROW_IF_FALSE(parameter != nullptr);
        physicalParameters.push_back(parameter->stamp());
    }

    return make_shared<ThorImplementation::GroupNorm>(
        placement, inferenceOnly, channelCount, groupCount, epsilon, parameterDataType, physicalParameters, getId());
}

json GroupNorm::architectureJson() const {
    json j;
    j["factory"] = Layer::Factory::Learning.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = "group_norm";
    j["layer_name"] = string("layer") + to_string(getId());
    j["channel_count"] = channelCount;
    j["group_count"] = groupCount;
    j["epsilon"] = epsilon;
    j["parameter_data_type"] = parameterDataType;

    json inputs = json::array();
    for (uint32_t i = 0; i < featureInputs.size(); ++i)
        inputs.push_back(featureInputs[i].architectureJson());
    j["inputs"] = inputs;

    json outputs = json::array();
    for (uint32_t i = 0; i < featureOutputs.size(); ++i)
        outputs.push_back(featureOutputs[i].architectureJson());
    j["outputs"] = outputs;

    j["parameters"] = getParametersArchitectureJson()["parameters"];
    return j;
}

json GroupNorm::serialize(thor_file::TarWriter& archiveWriter,
                             Stream stream,
                             bool saveOptimizerState,
                             ThorImplementation::StampedNetwork& stampedNetwork) const {
    json j = architectureJson();
    Parameterizable::serializeParameters(j["parameters"], archiveWriter, stream, saveOptimizerState, stampedNetwork, "layer" + to_string(getId()));
    return j;
}

void GroupNorm::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j, Network* network) {
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in GroupNorm::deserialize: " + j.at("version").get<string>());
    if (j.at("layer_type").get<string>() != "group_norm")
        throw runtime_error("Layer type mismatch in GroupNorm::deserialize: " + j.at("layer_type").get<string>());

    GroupNorm layer;
    layer.channelCount = j.at("channel_count").get<uint64_t>();
    layer.groupCount = checkedGroupCount(j.at("group_count").get<uint64_t>(), checkedChannelCount(layer.channelCount));
    layer.epsilon = j.at("epsilon").get<double>();
    layer.parameterDataType = j.at("parameter_data_type").get<DataType>();

    for (const json& inputJson : j.at("inputs")) {
        const uint64_t originalTensorId = inputJson.at("id").get<uint64_t>();
        layer.featureInputs.push_back(network->getApiTensorByOriginalId(originalTensorId));
    }
    for (const json& outputJson : j.at("outputs")) {
        layer.featureOutputs.push_back(Tensor::deserialize(outputJson, archiveReader.get()));
    }
    if (layer.featureInputs.size() != layer.featureOutputs.size()) {
        throw runtime_error("GroupNorm deserialize expected equal numbers of inputs and outputs.");
    }
    for (uint32_t i = 0; i < layer.featureInputs.size(); ++i) {
        layer.outputTensorFromInputTensor[layer.featureInputs[i]] = layer.featureOutputs[i];
        layer.inputTensorFromOutputTensor[layer.featureOutputs[i]] = layer.featureInputs[i];
    }

    if (j.contains("parameters")) {
        const json& parametersJson = j.at("parameters");
        if (!parametersJson.is_object()) {
            throw runtime_error("GroupNorm parameters must be an object keyed by parameter name.");
        }
        for (auto it = parametersJson.begin(); it != parametersJson.end(); ++it) {
            ParameterSpecification parameter = ParameterSpecification::deserialize(it.value(), archiveReader);
            layer.addParameter(make_shared<ParameterSpecification>(std::move(parameter)));
        }
    }
    if (!layer.hasParameter("weights") || !layer.hasParameter("biases")) {
        throw runtime_error("GroupNorm deserialize did not find required weights/biases parameters.");
    }

    layer.initialized = true;
    layer.addToNetwork(network);
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::TrainableLayer::register_layer("group_norm", &Thor::GroupNorm::deserialize);
    return true;
}();
}  // namespace
