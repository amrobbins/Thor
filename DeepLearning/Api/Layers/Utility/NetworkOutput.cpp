#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"

using namespace std;
using json = nlohmann::json;

namespace Thor {

void NetworkOutput::buildSupportLayersAndAddToNetwork() {
    Tensor currentFeatureInput = featureInput.value();

    // An explicit NetworkOutput dtype override is represented by an explicit TypeConverter layer.
    if (featureInput.value().getDataType() != dataType) {
        currentFeatureInput =
            TypeConverter::Builder().network(*network).featureInput(currentFeatureInput).newDataType(dataType).build().getFeatureOutput().value();
    }

    NetworkOutput output =
        NetworkOutput::Builder().network(*network).name(name).inputTensor(currentFeatureInput).dataType(dataType).external(external_).build();
    currentFeatureInput = output.getFeatureOutput().value();
    // The layer build() returns names the network's output, as a compound Convolution2d names its convolution: this
    // layer is not in the network, and with an id of its own it would name nothing there (nor in a placement).
    this->id = output.getId();

    // Replace the output on the compound layer to be the outputs of the last stage
    // i.e. tunnel the actual inputs to actual output of the compound layer,
    // Network uses single layers, user uses compound layer.
    featureOutput = currentFeatureInput;
}

json NetworkOutput::architectureJson() const {
    return json{{"factory", Layer::Factory::Layer.value()},
                {"version", "1.0.0"},
                {"layer_type", "network_output"},
                {"name", name},
                {"data_type", json(getDataType())},
                {"external", isExternal()},
                {"feature_input", featureInput.value().architectureJson()},
                {"feature_output", featureOutput.value().architectureJson()}};
}

void NetworkOutput::deserialize(const json &j, Network *network) {
    std::string name = j.at("name").get<std::string>();
    DataType dataType = j.at("data_type").get<DataType>();
    bool external = j.value("external", true);

    NetworkOutput networkOutput;
    networkOutput.name = name;
    networkOutput.dataType = dataType;
    networkOutput.external_ = external;
    uint64_t originalTensorId = j["feature_input"].at("id").get<uint64_t>();
    networkOutput.featureInput = network->getApiTensorByOriginalId(originalTensorId);
    networkOutput.featureOutput = Tensor::deserialize(j.at("feature_output"));
    networkOutput.initialized = true;
    networkOutput.addToNetwork(network);
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Layer::register_layer("network_output", &Thor::NetworkOutput::deserialize);
    return true;
}();
}  // namespace
