#include "DeepLearning/Api/Layers/Utility/Transpose.h"

#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitivePlacement.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Implementation/Layers/RaggedCustomLayer.h"
#include "Utilities/Expression/RaggedExpression.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

using namespace std;
using json = nlohmann::json;

namespace Thor {
namespace {

uint64_t elementsPerValue(const RaggedTensor& ragged) {
    uint64_t elements = 1;
    for (uint64_t dim : ragged.getTrailingDimensions()) {
        if (elements > numeric_limits<uint64_t>::max() / dim) {
            throw invalid_argument("Ragged Transpose trailing element count overflows uint64_t.");
        }
        elements *= dim;
    }
    return elements;
}



}  // namespace

Transpose::Transpose() = default;
Transpose::Transpose(std::optional<ThorImplementation::Expression> epilogue) : epilogue(std::move(epilogue)) {}
Transpose::~Transpose() = default;

Transpose Transpose::Builder::build() {
    THOR_THROW_IF_FALSE(_network.has_value());
    THOR_THROW_IF_FALSE(_featureInput.has_value());
    if (_epilogue.has_value()) {
        Transpose::validateEpilogueExpression(_epilogue.value());
        // On a ragged input the epilogue runs on the packed values (RaggedExpression::mapValues).
        if (_raggedFeatureInput.has_value()) {
            LayerEpilogue::validatePointwise(Transpose::makeEpilogueDefinition(_epilogue.value()), "Transpose");
        }
    }

    Transpose transpose(_epilogue);
    transpose.outputDataType = _outputDataType.value_or(_featureInput->getDataType());
    transpose.featureInput = _featureInput.value();

    if (_raggedFeatureInput.has_value()) {
        vector<uint64_t> trailing = _raggedFeatureInput->getTrailingDimensions();
        if (trailing.size() < 2) {
            throw invalid_argument("Ragged Transpose requires at least two trailing value dimensions.");
        }
        swap(trailing[trailing.size() - 2], trailing[trailing.size() - 1]);
        vector<uint64_t> outputDimensions;
        outputDimensions.reserve(trailing.size() + 1);
        outputDimensions.push_back(_raggedFeatureInput->getMaxValuesPerRow());
        outputDimensions.insert(outputDimensions.end(), trailing.begin(), trailing.end());
        transpose.featureOutput = Tensor(transpose.outputDataType, outputDimensions);
        transpose.raggedFeatureInput = _raggedFeatureInput;
        transpose.raggedFeatureOutput = _raggedFeatureInput->withValues(transpose.featureOutput.value());
    } else {
        vector<uint64_t> outputDimensions = _featureInput->getDimensions();
        if (outputDimensions.size() < 2) {
            throw invalid_argument("Transpose requires feature input rank >= 2.");
        }
        swap(outputDimensions[outputDimensions.size() - 2], outputDimensions[outputDimensions.size() - 1]);
        transpose.featureOutput = Tensor(transpose.outputDataType, outputDimensions);
    }

    transpose.initialized = true;
    transpose.addToNetwork(_network.value());
    return transpose;
}

vector<Tensor> Transpose::getAllInputTensors() const {
    THOR_THROW_IF_FALSE(featureInput.has_value());
    if (!raggedFeatureInput.has_value()) return {featureInput.value()};
    return {raggedFeatureInput->getValues(), raggedFeatureInput->getRowPartitionToken()};
}

vector<Tensor> Transpose::getOutputsFromInput(Tensor inputTensor) {
    (void)getConnectionType(inputTensor);
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    if (!raggedFeatureInput.has_value()) return {featureOutput.value()};
    if (emittedFeatureOutputAfterAllInputsConnected || connectedInputPortIndices.size() != 2) return {};
    emittedFeatureOutputAfterAllInputsConnected = true;
    return {featureOutput.value()};
}

void Transpose::informThatInputConnectionMade(Tensor inputTensor) {
    if (!raggedFeatureInput.has_value()) return;
    const int port = getConnectionType(inputTensor);
    if (port < 0 || port > 1) throw runtime_error("Transpose received an invalid ragged input port.");
    connectedInputPortIndices.insert(static_cast<uint32_t>(port));
}

void Transpose::resetGraphTraversalState() {
    connectedInputPortIndices.clear();
    emittedFeatureOutputAfterAllInputsConnected = false;
}

int Transpose::getConnectionType(Tensor connectingTensor) const {
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    if (connectingTensor == featureInput.value()) return 0;
    if (raggedFeatureInput.has_value() && connectingTensor == raggedFeatureInput->getRowPartitionToken()) return 1;
    if (connectingTensor == featureOutput.value()) return 0;
    throw runtime_error("Tensor is not connected to this Transpose layer.");
}

shared_ptr<ThorImplementation::Layer> Transpose::stamp(ThorImplementation::TensorPlacement placement,
                                                        shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                        shared_ptr<Thor::Layer> drivingApiLayer,
                                                        Thor::Tensor connectingApiTensor,
                                                        const bool inferenceOnly) const {
    (void)drivingApiLayer;
    THOR_THROW_IF_FALSE(initialized);
    (void)getConnectionType(connectingApiTensor);

    using ThorImplementation::DynamicExpression;
    using ThorImplementation::Expression;
    using ThorImplementation::ExpressionDefinition;

    if (raggedFeatureInput.has_value()) {
        THOR_THROW_IF_FALSE(raggedFeatureOutput.has_value());
        const ThorImplementation::RaggedTensorDescriptor physicalInputDescriptor =
            SegmentedPrimitivePlacementDetail::physicalRaggedDescriptorForStamp(
                raggedFeatureInput.value(), drivingLayer, "Transpose");
        const ThorImplementation::RaggedTensorDescriptor physicalOutputDescriptor =
            raggedFeatureOutput->getDescriptorForPlacement(physicalInputDescriptor.getBatchSize());
        ThorImplementation::RaggedExpression input = ThorImplementation::RaggedExpression::input(
            "feature_input",
            "feature_offsets",
            physicalInputDescriptor,
            ThorImplementation::RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);
        ThorImplementation::RaggedExpression output = input.transposeTrailingDimensions().cast(outputDataType);
        if (epilogue.has_value()) {
            output = output.mapValues([&](const Expression& values) {
                return Transpose::applyEpilogue(values, epilogue.value()).withOutputDType(outputDataType);
            });
        }
        if (output.getDescriptor() != physicalOutputDescriptor) {
            throw runtime_error("Ragged Transpose expression output descriptor does not match its API output.");
        }
        ExpressionDefinition definition =
            ExpressionDefinition::fromOutputs(Expression::outputs({{"feature_output", output.getValues()}}));
        const uint64_t rowWidth = elementsPerValue(raggedFeatureInput.value());
        auto physical = make_shared<ThorImplementation::RaggedCustomLayer>(
            DynamicExpression::fromExpressionDefinition(definition),
            vector<string>{"feature_input", "feature_offsets"},
            vector<string>{"feature_output"},
            placement,
            inferenceOnly,
            physicalInputDescriptor.getMaxTotalValues(),
            rowWidth,
            rowWidth,
            0,
            1,
            getId());
        physical->setLayerName(getLayerType());
        return physical;
    }

    Expression input = Expression::input("feature_input");
    Expression output = input.transpose().withOutputDType(outputDataType);
    if (epilogue.has_value()) {
        output = Transpose::applyEpilogue(output, epilogue.value()).withOutputDType(outputDataType);
    }
    ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Expression::outputs({{"feature_output", output}}));

    auto physical = make_shared<ThorImplementation::CustomLayer>(
        DynamicExpression::fromExpressionDefinition(definition),
        vector<string>{"feature_input"},
        vector<string>{"feature_output"},
        placement,
        vector<shared_ptr<ThorImplementation::PhysicalParameter>>{},
        inferenceOnly);
    physical->setLayerName("Transpose");
    return physical;
}

json Transpose::architectureJson() const {
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());

    THOR_THROW_IF_FALSE(raggedFeatureInput.has_value() == raggedFeatureOutput.has_value());

    json j;
    j["factory"] = Layer::Factory::Layer.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = to_snake_case(getLayerType());
    j["output_data_type"] = outputDataType;
    if (epilogue.has_value()) {
        if (!serializableEpilogue.has_value()) serializableEpilogue = makeEpilogueDefinition(epilogue.value());
        j["epilogue"] = serializableEpilogue.value().architectureJson();
    } else {
        j["epilogue"] = nullptr;
    }
    SegmentedPrimitiveDetail::writeOptionallyRaggedLayerTensors(
        j, featureInput.value(), featureOutput.value(), raggedFeatureInput, raggedFeatureOutput);
    return j;
}

void Transpose::deserialize(const json &j, Network *network) {
    const string version = j.at("version").get<string>();
    if (version != "1.0.0")
        throw runtime_error("Unsupported version in Transpose::deserialize: " + version);
    if (j.at("layer_type").get<string>() != "transpose")
        throw runtime_error("Layer type mismatch in Transpose::deserialize: " + j.at("layer_type").get<string>());

    optional<ThorImplementation::Expression> epilogue = nullopt;
    if (!j.at("epilogue").is_null()) {
        ThorImplementation::ExpressionDefinition definition = ThorImplementation::ExpressionDefinition::deserialize(j.at("epilogue"));
        epilogue = epilogueExpressionFromDefinition(definition);
    }

    Transpose transpose(epilogue);
    const SegmentedPrimitiveDetail::OptionallyRaggedLayerTensors tensors =
        SegmentedPrimitiveDetail::readOptionallyRaggedLayerTensors(j, network, "Transpose");
    if (tensors.raggedInput.has_value() && epilogue.has_value()) {
        // As in Builder::build: on a ragged input the epilogue runs on the packed values.
        LayerEpilogue::validatePointwise(makeEpilogueDefinition(epilogue.value()), "Transpose");
    }
    transpose.outputDataType = j.at("output_data_type").get<DataType>();
    if (tensors.output.getDataType() != transpose.outputDataType) {
        throw runtime_error("Transpose::deserialize feature_output dtype must match output_data_type.");
    }
    // A ragged input transposes its two last trailing dimensions; its leading dimension is M.
    vector<uint64_t> expectedDimensions = tensors.input.getDimensions();
    if (expectedDimensions.size() < (tensors.raggedInput.has_value() ? 3U : 2U)) {
        throw runtime_error("Transpose::deserialize requires two dimensions to transpose.");
    }
    swap(expectedDimensions[expectedDimensions.size() - 2], expectedDimensions[expectedDimensions.size() - 1]);
    if (tensors.output.getDimensions() != expectedDimensions) {
        throw runtime_error("Transpose::deserialize feature_output dimensions do not match the trailing-dimension transpose.");
    }
    transpose.featureInput = tensors.input;
    transpose.featureOutput = tensors.output;
    transpose.raggedFeatureInput = tensors.raggedInput;
    transpose.raggedFeatureOutput = tensors.raggedOutput;

    transpose.initialized = true;
    transpose.addToNetwork(network);
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Layer::register_layer("transpose", &Thor::Transpose::deserialize);
    return true;
}();
}  // namespace
