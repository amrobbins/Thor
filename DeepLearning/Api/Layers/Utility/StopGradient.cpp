#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Api/Layers/Utility/StopGradient.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Network/Network.h"

#include <stdexcept>

using json = nlohmann::json;
using namespace std;

namespace Thor {

StopGradient::StopGradient() = default;
StopGradient::~StopGradient() = default;

json StopGradient::architectureJson() const {
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());


    json j;
    j["factory"] = Layer::Factory::Layer.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = to_snake_case(getLayerType());
    SegmentedPrimitiveDetail::writeOptionallyRaggedLayerTensors(
        j, featureInput.value(), featureOutput.value(), raggedFeatureInput, raggedFeatureOutput);
    return j;
}

void StopGradient::deserialize(const json &j, Network *network) {
    const string version = j.at("version").get<string>();
    if (version != "1.0.0")
        throw runtime_error("Unsupported version in StopGradient::deserialize: " + version);
    if (j.at("layer_type").get<string>() != "stop_gradient")
        throw runtime_error("Layer type mismatch in StopGradient::deserialize: " + j.at("layer_type").get<string>());

    StopGradient stopGradient;
    const SegmentedPrimitiveDetail::OptionallyRaggedLayerTensors tensors =
        SegmentedPrimitiveDetail::readOptionallyRaggedLayerTensors(j, network, "StopGradient");
    if (tensors.output.getDataType() != tensors.input.getDataType() ||
        tensors.output.getDimensions() != tensors.input.getDimensions()) {
        throw runtime_error("StopGradient serialized output descriptor must match its input.");
    }
    stopGradient.featureInput = tensors.input;
    stopGradient.featureOutput = tensors.output;
    stopGradient.raggedFeatureInput = tensors.raggedInput;
    stopGradient.raggedFeatureOutput = tensors.raggedOutput;
    stopGradient.initialized = true;
    stopGradient.addToNetwork(network);
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Layer::register_layer("stop_gradient", &Thor::StopGradient::deserialize);
    return true;
}();
}  // namespace
