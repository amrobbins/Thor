#include "DeepLearning/Api/Layers/Utility/Upsample.h"

#include "DeepLearning/Api/Layers/Utility/FeatureExpression.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Expression/Expression.h"

#include <algorithm>
#include <stdexcept>
#include <string>

using namespace std;
using json = nlohmann::json;

namespace Thor {

void Upsample::resolveOutput() {
    THOR_THROW_IF_FALSE(featureInput.has_value());
    const string givenInput = " The feature input is " + featureInput.value().getDescriptorString() + ".";
    if (scale.has_value() == outputSize.has_value()) {
        throw invalid_argument("Upsample takes either a scale, a whole factor for each spatial axis, or an output size.");
    }
    const vector<uint32_t>& given = scale.has_value() ? scale.value() : outputSize.value();
    vector<uint64_t> outputDimensions = featureInput.value().getDimensions();
    const size_t rank = given.size();
    if (rank < 1 || rank > 3 || outputDimensions.size() != rank + 1) {
        throw invalid_argument(
            "Upsample takes a channels-last feature input without the batch, [spatial..., C] of 1 to 3 spatial axes, and an entry of its scale or output "
            "size for each: it has " +
            to_string(rank) + "." + givenInput);
    }
    const ThorImplementation::DataType dataType = featureInput.value().getDataType();
    if (dataType != ThorImplementation::DataType::FP32 && dataType != ThorImplementation::DataType::FP16 &&
        dataType != ThorImplementation::DataType::BF16) {
        throw invalid_argument("Upsample takes an fp32, fp16 or bf16 feature input." + givenInput);
    }
    if (alignCorners && mode != Mode::LINEAR) {
        throw invalid_argument("Upsample aligns the corners of a linear upsampling, not of a nearest one.");
    }
    if (find(outputDimensions.begin(), outputDimensions.end(), 0) != outputDimensions.end()) {
        throw invalid_argument("Upsample takes a feature input with no dimension of 0." + givenInput);
    }
    for (size_t a = 0; a < rank; ++a) {
        const uint64_t extent = scale.has_value() ? outputDimensions[a] * given[a] : given[a];
        if (extent == 0 || outputDimensions[a] > UINT32_MAX || extent > UINT32_MAX) {
            throw invalid_argument("Upsample's output along spatial axis " + to_string(a) + " is from 1 to 2^32 - 1: it would be " + to_string(extent) + "." +
                                   givenInput);
        }
        outputDimensions[a] = extent;
    }
    featureOutput = Tensor(dataType, outputDimensions);
}

vector<uint32_t> Upsample::getOutputSize() const {
    const vector<uint64_t> dimensions = featureOutput.value().getDimensions();
    return vector<uint32_t>(dimensions.begin(), dimensions.end() - 1);
}

Upsample Upsample::Builder::build() {
    THOR_THROW_IF_FALSE(_network.has_value());
    THOR_THROW_IF_FALSE(_featureInput.has_value());

    Upsample upsample;
    upsample.featureInput = _featureInput;
    upsample.scale = _scale;
    upsample.outputSize = _outputSize;
    upsample.mode = _mode.value_or(Mode::NEAREST);
    upsample.alignCorners = _alignCorners.value_or(false);
    upsample.resolveOutput();
    upsample.initialized = true;
    upsample.addToNetwork(_network.value());
    return upsample;
}

ThorImplementation::Expression Upsample::outputExpression() const {
    THOR_THROW_IF_FALSE(initialized);
    using ThorImplementation::Expression;
    using ThorImplementation::UpsamplingKind;
    const Expression input = Expression::input(kFeatureInputName, std::nullopt, featureInput.value().getDataType());
    const UpsamplingKind kind = mode == Mode::LINEAR ? UpsamplingKind::Linear : UpsamplingKind::Nearest;
    if (scale.has_value()) {
        return input.upsample(vector<uint64_t>(scale->begin(), scale->end()), kind, alignCorners);
    }
    return input.upsampleTo(vector<uint64_t>(outputSize->begin(), outputSize->end()), kind, alignCorners);
}

shared_ptr<ThorImplementation::Layer> Upsample::stamp(ThorImplementation::TensorPlacement placement,
                                                      shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                      shared_ptr<Thor::Layer> drivingApiLayer,
                                                      Thor::Tensor connectingApiTensor,
                                                      const bool inferenceOnly) const {
    (void)drivingLayer;
    (void)drivingApiLayer;
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(connectingApiTensor == getFeatureInput().value());
    return stampFeatureExpression(*this, outputExpression(), placement, inferenceOnly);
}

uint64_t Upsample::getFirstInstanceMemRequirementInBytes(uint32_t batchSize, ThorImplementation::TensorPlacement tensorPlacement) const {
    (void)tensorPlacement;
    return batchSize * featureOutput.value().getTotalSizeInBytes();
}

json Upsample::architectureJson() const {
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());

    json j;
    j["factory"] = Layer::Factory::Layer.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = to_snake_case(getLayerType());

    j["feature_input"] = featureInput.value().architectureJson();
    j["feature_output"] = featureOutput.value().architectureJson();

    j["mode"] = mode;
    j["align_corners"] = alignCorners;
    // Whichever the layer was given, an entry a spatial axis, outermost first.
    json given = json::array();
    for (const uint32_t entry : scale.has_value() ? scale.value() : outputSize.value()) given.push_back(entry);
    j[scale.has_value() ? "scale" : "output_size"] = given;
    return j;
}

void Upsample::deserialize(const json &j, Network *network) {
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in Upsample::deserialize: " + j["version"].get<string>());
    if (j.at("layer_type").get<string>() != "upsample")
        throw runtime_error("Layer type mismatch in Upsample::deserialize: " + j.at("layer_type").get<string>());

    const uint64_t originalTensorId = j.at("feature_input").at("id").get<uint64_t>();
    Upsample upsample;
    upsample.featureInput = network->getApiTensorByOriginalId(originalTensorId);
    upsample.mode = j.at("mode").get<Upsample::Mode>();
    upsample.alignCorners = j.at("align_corners").get<bool>();
    if (j.contains("scale")) upsample.scale = j.at("scale").get<vector<uint32_t>>();
    if (j.contains("output_size")) upsample.outputSize = j.at("output_size").get<vector<uint32_t>>();
    // The factors or the size give the output's dimensions; the record's are the same tensor, with its id.
    const Tensor recorded = Tensor::deserialize(j.at("feature_output").get<nlohmann::json>());
    upsample.resolveOutput();
    if (upsample.featureOutput.value().getDimensions() != recorded.getDimensions() ||
        upsample.featureOutput.value().getDataType() != recorded.getDataType())
        throw runtime_error("Upsample::deserialize: the recorded feature output is not the upsampling of its feature input.");
    upsample.featureOutput = recorded;

    upsample.initialized = true;
    upsample.addToNetwork(network);
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Layer::register_layer("upsample", &Thor::Upsample::deserialize);
    return true;
}();
}  // namespace
