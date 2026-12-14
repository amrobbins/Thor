#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Api/Layers/Utility/Flatten.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Network/Network.h"

#include <limits>
#include <stdexcept>
#include <vector>

using namespace std;
using json = nlohmann::json;

namespace Thor {
namespace {

vector<uint64_t> flattenedDimensions(const vector<uint64_t>& inputDimensions, uint32_t numOutputDimensions, const char* what) {
    if (inputDimensions.empty() || numOutputDimensions == 0 || numOutputDimensions >= inputDimensions.size()) {
        throw invalid_argument(string("Flatten ") + what + " requires 0 < numOutputDimensions < input rank.");
    }
    vector<uint64_t> outputDimensions;
    outputDimensions.reserve(numOutputDimensions);
    for (uint32_t i = 0; i < inputDimensions.size(); ++i) {
        if (i < numOutputDimensions) {
            outputDimensions.push_back(inputDimensions[i]);
        } else {
            if (inputDimensions[i] == 0 || outputDimensions.back() > numeric_limits<uint64_t>::max() / inputDimensions[i]) {
                throw invalid_argument(string("Flatten ") + what + " element count overflows uint64_t.");
            }
            outputDimensions.back() *= inputDimensions[i];
        }
    }
    return outputDimensions;
}

}  // namespace

Flatten Flatten::Builder::build() {
    THOR_THROW_IF_FALSE(_network.has_value());
    THOR_THROW_IF_FALSE(_featureInput.has_value());
    THOR_THROW_IF_FALSE(_numOutputDimensions.has_value());

    Flatten flatten;
    flatten.featureInput = _featureInput;
    if (_raggedFeatureInput.has_value()) {
        const vector<uint64_t> inputTrailing = _raggedFeatureInput->getTrailingDimensions();
        const vector<uint64_t> outputTrailing = flattenedDimensions(inputTrailing, _numOutputDimensions.value(), "ragged input");
        vector<uint64_t> outputValueDimensions;
        outputValueDimensions.reserve(outputTrailing.size() + 1);
        outputValueDimensions.push_back(_raggedFeatureInput->getMaxValuesPerRow());
        outputValueDimensions.insert(outputValueDimensions.end(), outputTrailing.begin(), outputTrailing.end());
        flatten.featureOutput = Tensor(_featureInput->getDataType(), outputValueDimensions);
        flatten.raggedFeatureInput = _raggedFeatureInput;
        flatten.raggedFeatureOutput = _raggedFeatureInput->withValues(flatten.featureOutput.value());
    } else {
        const vector<uint64_t> outputDimensions =
            flattenedDimensions(_featureInput->getDimensions(), _numOutputDimensions.value(), "dense input");
        flatten.featureOutput = Tensor(_featureInput->getDataType(), outputDimensions);
    }
    flatten.initialized = true;
    flatten.addToNetwork(_network.value());
    return flatten;
}

json Flatten::architectureJson() const {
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

void Flatten::deserialize(const json &j, Network *network) {
    const string version = j.at("version").get<string>();
    if (version != "1.0.0")
        throw runtime_error("Unsupported version in Flatten::deserialize: " + version);
    if (j.at("layer_type").get<string>() != "flatten")
        throw runtime_error("Layer type mismatch in Flatten::deserialize: " + j.at("layer_type").get<string>());

    Flatten flatten;
    const SegmentedPrimitiveDetail::OptionallyRaggedLayerTensors tensors =
        SegmentedPrimitiveDetail::readOptionallyRaggedLayerTensors(j, network, "Flatten");
    if (tensors.raggedInput.has_value()) {
        const RaggedTensor& input = tensors.raggedInput.value();
        const vector<uint64_t> outputDimensions = tensors.output.getDimensions();
        if (outputDimensions.size() < 2) {
            throw runtime_error("Ragged Flatten serialized output must keep the logical packed-row dimension.");
        }
        const vector<uint64_t> inputTrailing = input.getTrailingDimensions();
        const vector<uint64_t> outputTrailing(outputDimensions.begin() + 1, outputDimensions.end());
        if (outputTrailing.size() >= inputTrailing.size()) {
            throw runtime_error("Ragged Flatten serialized output must reduce the trailing value rank.");
        }
        const vector<uint64_t> expectedTrailing =
            flattenedDimensions(inputTrailing, static_cast<uint32_t>(outputTrailing.size()), "serialized ragged input");
        if (expectedTrailing != outputTrailing || tensors.output.getDataType() != input.getValuesDataType()) {
            throw runtime_error("Ragged Flatten serialized output dimensions are inconsistent with its input.");
        }
    } else {
        const vector<uint64_t> expectedDimensions = flattenedDimensions(
            tensors.input.getDimensions(), static_cast<uint32_t>(tensors.output.getDimensions().size()), "serialized dense input");
        if (tensors.output.getDimensions() != expectedDimensions) {
            throw runtime_error("Flatten serialized output dimensions are inconsistent with its input.");
        }
    }
    flatten.featureInput = tensors.input;
    flatten.featureOutput = tensors.output;
    flatten.raggedFeatureInput = tensors.raggedInput;
    flatten.raggedFeatureOutput = tensors.raggedOutput;
    flatten.initialized = true;
    flatten.addToNetwork(network);
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Layer::register_layer("flatten", &Thor::Flatten::deserialize);
    return true;
}();
}  // namespace
