#include "DeepLearning/Api/Layers/Utility/ScaleGradient.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <cmath>
#include <stdexcept>

using json = nlohmann::json;
using namespace std;

namespace Thor {

ScaleGradient::ScaleGradient() = default;
ScaleGradient::~ScaleGradient() = default;

json ScaleGradient::architectureJson() const {
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    THOR_THROW_IF_FALSE(scale.has_value());


    json j;
    j["factory"] = Layer::Factory::Layer.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = to_snake_case(getLayerType());
    j["scale"] = scale.value();
    SegmentedPrimitiveDetail::writeOptionallyRaggedLayerTensors(
        j, featureInput.value(), featureOutput.value(), raggedFeatureInput, raggedFeatureOutput);
    return j;
}

void ScaleGradient::deserialize(const json &j, Network *network) {
    const string version = j.at("version").get<string>();
    if (version != "1.0.0")
        throw runtime_error("Unsupported version in ScaleGradient::deserialize: " + version);
    if (j.at("layer_type").get<string>() != "scale_gradient")
        throw runtime_error("Layer type mismatch in ScaleGradient::deserialize: " + j.at("layer_type").get<string>());

    const float serializedScale = j.at("scale").get<float>();
    if (!std::isfinite(serializedScale))
        throw runtime_error("ScaleGradient::deserialize requires a finite scale.");

    ScaleGradient scaleGradient;
    scaleGradient.scale = serializedScale;
    const SegmentedPrimitiveDetail::OptionallyRaggedLayerTensors tensors =
        SegmentedPrimitiveDetail::readOptionallyRaggedLayerTensors(j, network, "ScaleGradient");
    if (tensors.output.getDataType() != tensors.input.getDataType() ||
        tensors.output.getDimensions() != tensors.input.getDimensions()) {
        throw runtime_error("ScaleGradient serialized output descriptor must match its input.");
    }
    scaleGradient.featureInput = tensors.input;
    scaleGradient.featureOutput = tensors.output;
    scaleGradient.raggedFeatureInput = tensors.raggedInput;
    scaleGradient.raggedFeatureOutput = tensors.raggedOutput;
    scaleGradient.initialized = true;
    scaleGradient.addToNetwork(network);
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Layer::register_layer("scale_gradient", &Thor::ScaleGradient::deserialize);
    return true;
}();
}  // namespace
