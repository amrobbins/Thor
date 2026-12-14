#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Api/Layers/Utility/DropOut.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Network/Network.h"

using namespace std;
using json = nlohmann::json;

namespace Thor {

std::vector<Tensor> DropOut::getOutputsFromInput(Tensor inputTensor) {
    (void)getConnectionType(inputTensor);
    if (!raggedFeatureInput.has_value()) {
        THOR_THROW_IF_FALSE(featureOutput.has_value());
        return {featureOutput.value()};
    }
    if (emittedFeatureOutputAfterAllInputsConnected || connectedInputPortIndices.size() != 2) {
        return {};
    }
    emittedFeatureOutputAfterAllInputsConnected = true;
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    return {featureOutput.value()};
}

void DropOut::informThatInputConnectionMade(Tensor inputTensor) {
    if (!raggedFeatureInput.has_value()) return;
    connectedInputPortIndices.insert(static_cast<uint32_t>(getConnectionType(inputTensor)));
}

void DropOut::resetGraphTraversalState() {
    connectedInputPortIndices.clear();
    emittedFeatureOutputAfterAllInputsConnected = false;
}

int DropOut::getConnectionType(Tensor connectingTensor) const {
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    if (connectingTensor == featureInput.value()) return 0;
    if (raggedFeatureInput.has_value() && connectingTensor == raggedFeatureInput->getRowPartitionToken()) return 1;
    if (connectingTensor == featureOutput.value()) return 0;
    throw std::runtime_error("Tensor is not connected to this DropOut layer.");
}

json DropOut::architectureJson() const {
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());


    json j;
    j["factory"] = Layer::Factory::Layer.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = to_snake_case(getLayerType());

    SegmentedPrimitiveDetail::writeOptionallyRaggedLayerTensors(
        j, featureInput.value(), featureOutput.value(), raggedFeatureInput, raggedFeatureOutput);

    j["drop_proportion"] = dropProportion;
    return j;
}

void DropOut::deserialize(const json &j, Network *network) {
    const string version = j.at("version").get<string>();
    if (version != "1.0.0")
        throw runtime_error("Unsupported version in DropOut::deserialize: " + version);
    if (j.at("layer_type").get<string>() != "drop_out")
        throw runtime_error("Layer type mismatch in DropOut::deserialize: " + j.at("layer_type").get<string>());

    DropOut dropOut;
    const SegmentedPrimitiveDetail::OptionallyRaggedLayerTensors tensors =
        SegmentedPrimitiveDetail::readOptionallyRaggedLayerTensors(j, network, "DropOut");
    if (!ThorImplementation::DropOut::supportsDataType(tensors.input.getDataType()))
        throw runtime_error("Serialized DropOut input dtype is unsupported.");
    if (tensors.output.getDimensions() != tensors.input.getDimensions() ||
        tensors.output.getDataType() != tensors.input.getDataType())
        throw runtime_error("DropOut serialized output descriptor must match its input.");
    dropOut.featureInput = tensors.input;
    dropOut.featureOutput = tensors.output;
    dropOut.raggedFeatureInput = tensors.raggedInput;
    dropOut.raggedFeatureOutput = tensors.raggedOutput;

    dropOut.dropProportion = j.at("drop_proportion").get<float>();
    if (dropOut.dropProportion < 0.0f || dropOut.dropProportion > 1.0f)
        throw runtime_error("Serialized DropOut drop_proportion must be in [0, 1].");
    dropOut.initialized = true;
    dropOut.addToNetwork(network);
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Layer::register_layer("drop_out", &Thor::DropOut::deserialize);
    return true;
}();
}  // namespace
