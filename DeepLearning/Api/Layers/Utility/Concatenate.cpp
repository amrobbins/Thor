#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Api/Layers/Utility/Concatenate.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"

#include <limits>
#include <set>

using namespace std;
using json = nlohmann::json;

namespace Thor {

namespace {
// Validate geometry again during deserialize: a forged artifact can have
// individually valid input references yet an invalid output/axis relationship.
void validateLogicalConcatGeometry(const vector<RaggedTensor>& inputs, const Tensor& output,
                                   uint32_t axis) {
    if (inputs.size() < 2)
        throw runtime_error("Concatenate canonical ragged artifact requires two or more canonical schema inputs.");
    const RaggedTensor& reference = inputs.front();
    const vector<uint64_t> trailing = reference.getTrailingDimensions();
    if (axis >= trailing.size()) throw runtime_error("Concatenate canonical ragged artifact axis out of range.");
    vector<uint64_t> expected = reference.getValuesDimensions();
    expected.at(axis + 1) = 0;
    set<uint64_t> valueIds;
    for (const RaggedTensor& input : inputs) {
        if (!input.sharesPartitionWith(reference) ||
            input.getRowPartitionToken() != reference.getRowPartitionToken() ||
            input.getMaxValuesPerRow() != reference.getMaxValuesPerRow() ||
            input.getOffsetsDataType() != reference.getOffsetsDataType() ||
            input.getTrailingDimensions().size() != trailing.size() ||
            !valueIds.insert(input.getValues().getOriginalId()).second) {
            throw runtime_error("Concatenate canonical schema inputs disagree on partition, offsets dtype, M or port identity.");
        }
        const auto dims = input.getTrailingDimensions();
        for (uint32_t d = 0; d < dims.size(); ++d) {
            if (d != axis && dims[d] != trailing[d])
                throw runtime_error("Concatenate logical non-concatenated dimensions disagree.");
        }
        if (expected[axis + 1] > numeric_limits<uint64_t>::max() - dims[axis])
            throw overflow_error("Concatenate canonical schema output dimension overflows.");
        expected[axis + 1] += dims[axis];
    }
    // The inputs may have their own values types; the output's is the artifact's (set at build, converted to).
    if (output.getDimensions() != expected || valueIds.count(output.getOriginalId())) {
        throw runtime_error("Concatenate canonical schema output does not match concatenated semantic dimensions.");
    }
}
} // namespace

Concatenate::Concatenate() = default;
Concatenate::~Concatenate() = default;

json Concatenate::architectureJson() const {
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(!featureInputs.empty());
    THOR_THROW_IF_FALSE(featureOutputs.size() == 1);

    json j;
    j["factory"] = Layer::Factory::Layer.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = to_snake_case(getLayerType());
    j["concatenation_axis"] = concatenationAxis;
    j["use_ragged"] = getUseRagged();

    // Ragged: the inputs' values and the output lie on the inputs' one row partition (featureInputs holds its token
    // last, which is not an input).
    json inputs = json::array();
    if (getUseRagged()) {
        for (const RaggedTensor &input : raggedFeatureInputs) inputs.push_back(input.getValues().architectureJson());
        SegmentedPrimitiveDetail::writeRowPartition(j, "row_partition", raggedFeatureOutput.value());
    } else {
        for (const Tensor &input : featureInputs) inputs.push_back(input.architectureJson());
    }
    j["inputs"] = inputs;

    json outputs = json::array();
    for (const Tensor &output : featureOutputs) outputs.push_back(output.architectureJson());
    j["outputs"] = outputs;
    return j;
}

void Concatenate::deserialize(const json &j, Network *network) {
    const string version = j.at("version").get<string>();
    if (version != "1.0.0")
        throw runtime_error("Unsupported version in Concatenate::deserialize: " + version);
    if (j.at("layer_type").get<string>() != "concatenate")
        throw runtime_error("Layer type mismatch in Concatenate::deserialize: " + j.at("layer_type").get<string>());

    Concatenate concatenate;
    concatenate.concatenationAxis = j.at("concatenation_axis").get<uint32_t>();
    concatenate.numInputConnectionsMade = 0;
    if (!j.at("outputs").is_array() || j.at("outputs").size() != 1)
        throw runtime_error("Concatenate serialized outputs must hold exactly one tensor.");

    const json& inputsJson = j.at("inputs");
    if (!inputsJson.is_array() || inputsJson.size() < 2)
        throw runtime_error("Concatenate serialized inputs must hold two or more tensors.");
    vector<Tensor> inputs;
    for (const json &input : inputsJson) inputs.push_back(SegmentedPrimitiveDetail::readGraphTensor(input, network, "Concatenate"));
    const Tensor outputValues = SegmentedPrimitiveDetail::readOwnedTensor(j.at("outputs").at(0), "Concatenate");

    if (j.at("use_ragged").get<bool>()) {
        const Tensor token = SegmentedPrimitiveDetail::readRowPartition(j.at("row_partition"), network, "Concatenate");
        for (const Tensor &input : inputs)
            concatenate.raggedFeatureInputs.push_back(SegmentedPrimitiveDetail::onRowPartition(input, token, "Concatenate"));
        concatenate.featureInputs = inputs;
        concatenate.featureInputs.push_back(token);

        // The output keeps the inputs' shared row partition and owns its values.
        if (outputValues.getDimensions().empty() ||
            outputValues.getDimensions().front() != concatenate.raggedFeatureInputs.front().getMaxValuesPerRow())
            throw runtime_error("Concatenate ragged output must have the inputs' M.");
        concatenate.featureOutputs = {outputValues};
        concatenate.raggedFeatureOutput = concatenate.raggedFeatureInputs.front().withValues(outputValues);
        validateLogicalConcatGeometry(concatenate.raggedFeatureInputs, outputValues, concatenate.concatenationAxis);
    } else {
        SegmentedPrimitiveDetail::requireNoRowPartition(j, {"row_partition"}, "Concatenate");
        concatenate.featureInputs = inputs;
        concatenate.featureOutputs = {outputValues};
    }

    for (const Tensor &input : concatenate.featureInputs)
        concatenate.outputTensorFromInputTensor[input] = concatenate.featureOutputs[0];
    concatenate.initialized = true;
    concatenate.addToNetwork(network);
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Layer::register_layer("concatenate", &Thor::Concatenate::deserialize);
    return true;
}();
}  // namespace
