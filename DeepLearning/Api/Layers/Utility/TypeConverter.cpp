#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitivePlacement.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/RaggedCustomLayer.h"
#include "DeepLearning/Implementation/Layers/Utility/Reshape.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/RaggedExpression.h"

#include <limits>
#include <stdexcept>

using namespace std;
using json = nlohmann::json;

namespace Thor {

namespace {

uint64_t elementsPerValue(const RaggedTensor& ragged) {
    uint64_t elements = 1;
    for (uint64_t dim : ragged.getTrailingDimensions()) {
        elements *= dim;
    }
    return elements;
}

}  // namespace

TypeConverter::TypeConverter() = default;
TypeConverter::~TypeConverter() = default;

TypeConverter TypeConverter::Builder::build() {
    THOR_THROW_IF_FALSE(_network.has_value());
    THOR_THROW_IF_FALSE(_featureInput.has_value());
    THOR_THROW_IF_FALSE(_newDataType.has_value());

    TypeConverter typeConverter;
    Tensor outputValues(_newDataType.value(), _featureInput.value().getDimensions());

    if (_raggedFeatureInput.has_value()) {
        typeConverter.raggedFeatureInput = _raggedFeatureInput.value();
        typeConverter.raggedFeatureOutput = _raggedFeatureInput->withValues(outputValues);
        typeConverter.featureInputs = {_raggedFeatureInput->getValues(), _raggedFeatureInput->getRowPartitionToken()};
    } else {
        typeConverter.featureInputs = {_featureInput.value()};
    }
    typeConverter.featureOutputs = {outputValues};
    typeConverter.initialized = true;
    typeConverter.addToNetwork(_network.value());
    return typeConverter;
}

vector<Tensor> TypeConverter::getOutputsFromInput(Tensor inputTensor) {
    (void)getConnectionType(inputTensor);
    if (!raggedFeatureInput.has_value()) {
        return {featureOutputs.front()};
    }

    if (emittedFeatureOutputAfterAllInputsConnected) {
        return {};
    }
    if (connectedInputPortIndices.size() != featureInputs.size()) {
        return {};
    }

    emittedFeatureOutputAfterAllInputsConnected = true;
    return {featureOutputs.front()};
}

void TypeConverter::informThatInputConnectionMade(Tensor inputTensor) {
    if (!raggedFeatureInput.has_value()) {
        return;
    }
    const int port = getConnectionType(inputTensor);
    if (port < 0 || static_cast<size_t>(port) >= featureInputs.size()) {
        throw runtime_error("TypeConverter informed of connection for an invalid input port.");
    }
    connectedInputPortIndices.insert(static_cast<uint32_t>(port));
}

void TypeConverter::resetGraphTraversalState() {
    connectedInputPortIndices.clear();
    emittedFeatureOutputAfterAllInputsConnected = false;
}

int TypeConverter::getConnectionType(Tensor connectingTensor) const {
    for (uint32_t i = 0; i < featureInputs.size(); ++i) {
        if (connectingTensor == featureInputs[i]) {
            return static_cast<int>(i);
        }
    }
    if (!featureOutputs.empty() && connectingTensor == featureOutputs.front()) {
        return 0;
    }
    throw runtime_error("Tensor is not connected to this TypeConverter layer.");
}

uint64_t TypeConverter::getOutputTensorBytes(uint32_t batchSize) const {
    THOR_THROW_IF_FALSE(!featureOutputs.empty());
    const uint64_t outputBytes = featureOutputs.front().getTotalSizeInBytes();
    if (raggedFeatureInput.has_value()) THOR_THROW_IF_FALSE(batchSize > 0);
    THOR_THROW_IF_FALSE(outputBytes <= std::numeric_limits<uint64_t>::max() / batchSize);
    return outputBytes * batchSize;
}

uint64_t TypeConverter::getFirstInstanceMemRequirementInBytes(uint32_t batchSize,
                                                               ThorImplementation::TensorPlacement tensorPlacement) const {
    (void)tensorPlacement;
    THOR_THROW_IF_FALSE(!featureInputs.empty());
    THOR_THROW_IF_FALSE(!featureOutputs.empty());

    if (raggedFeatureInput.has_value()) {
        THOR_THROW_IF_FALSE(featureInputs.size() == 2);
        THOR_THROW_IF_FALSE(batchSize > 0);
        const uint64_t valuesInputBytes = featureInputs.front().getTotalSizeInBytes();
        const uint64_t offsetsCarrierBytes = featureInputs[1].getTotalSizeInBytes();
        const uint64_t outputBytes = featureOutputs.front().getTotalSizeInBytes();
        THOR_THROW_IF_FALSE(valuesInputBytes <= std::numeric_limits<uint64_t>::max() / batchSize);
        THOR_THROW_IF_FALSE(outputBytes <= std::numeric_limits<uint64_t>::max() / batchSize);
        const uint64_t physicalInputBytes = valuesInputBytes * batchSize;
        const uint64_t physicalOutputBytes = outputBytes * batchSize;
        THOR_THROW_IF_FALSE(physicalInputBytes <= std::numeric_limits<uint64_t>::max() - offsetsCarrierBytes);
        const uint64_t inputAndOffsetsBytes = physicalInputBytes + offsetsCarrierBytes;
        THOR_THROW_IF_FALSE(inputAndOffsetsBytes <= std::numeric_limits<uint64_t>::max() - physicalOutputBytes);
        return inputAndOffsetsBytes + physicalOutputBytes;
    }

    uint64_t bytes = 0;
    for (const Tensor& input : featureInputs) {
        bytes += input.getTotalSizeInBytes();
    }
    if (isDenseIdentity()) {
        return 0;  // stamped as a view of its input: nothing is allocated
    }
    bytes += featureOutputs.front().getTotalSizeInBytes();
    return bytes * batchSize;
}

bool TypeConverter::isDenseIdentity() const {
    return !raggedFeatureInput.has_value() && !featureInputs.empty() && !featureOutputs.empty() &&
           featureInputs.front().getDataType() == featureOutputs.front().getDataType();
}

shared_ptr<ThorImplementation::Layer> TypeConverter::stamp(ThorImplementation::TensorPlacement placement,
                                                            shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                            shared_ptr<Thor::Layer> drivingApiLayer,
                                                            Thor::Tensor connectingApiTensor,
                                                            const bool inferenceOnly) const {
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(!featureInputs.empty());
    THOR_THROW_IF_FALSE(featureOutputs.size() == 1);

    bool knownInput = false;
    for (const Tensor& input : featureInputs) {
        if (connectingApiTensor == input) {
            knownInput = true;
            break;
        }
    }
    THOR_THROW_IF_FALSE(knownInput);

    using ThorImplementation::DynamicExpression;
    using ThorImplementation::Expression;
    using ThorImplementation::ExpressionDefinition;

    const DataType outputDataType = featureOutputs.front().getDataType();
    if (raggedFeatureInput.has_value()) {
        THOR_THROW_IF_FALSE(raggedFeatureOutput.has_value());
        const RaggedTensor& raggedInput = raggedFeatureInput.value();
        const ThorImplementation::RaggedTensorDescriptor physicalInputDescriptor =
            SegmentedPrimitivePlacementDetail::physicalRaggedDescriptorForStamp(
                raggedInput, drivingLayer, "TypeConverter");
        const ThorImplementation::RaggedTensorDescriptor physicalOutputDescriptor =
            raggedFeatureOutput->getDescriptorForPlacement(physicalInputDescriptor.getBatchSize());
        ThorImplementation::RaggedExpression input =
            ThorImplementation::RaggedExpression::input(
                "feature_input",
                "feature_offsets",
                physicalInputDescriptor,
                ThorImplementation::RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);
        ThorImplementation::RaggedExpression output = input.cast(outputDataType);
        if (output.getDescriptor() != physicalOutputDescriptor) {
            throw runtime_error("Ragged TypeConverter expression output descriptor does not match its API output.");
        }

        ExpressionDefinition definition =
            ExpressionDefinition::fromOutputs(Expression::outputs({{"feature_output", output.getValues()}}));
        const uint64_t rowWidth = elementsPerValue(raggedInput);
        auto physicalLayer = make_shared<ThorImplementation::RaggedCustomLayer>(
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
        physicalLayer->setLayerName(getLayerType());
        return physicalLayer;
    }

    const DataType inputDataType = featureInputs.front().getDataType();
    Expression input = Expression::input("feature_input", std::nullopt, inputDataType);
    Expression output = input.cast(outputDataType);
    ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Expression::outputs({{"feature_output", output}}));

    // Batch-shape semantics are an API graph property, not something that can be
    // reconstructed reliably from a physical descriptor. In particular, placement
    // may insert a TensorFanout whose descriptor obscures the semantic producer.
    const bool inputDimensionsIncludeBatch =
        drivingApiLayer != nullptr && drivingApiLayer->outputTensorDimensionsIncludeBatch(connectingApiTensor);
    if (dimensionsIncludeBatch_.has_value() && dimensionsIncludeBatch_.value() != inputDimensionsIncludeBatch) {
        throw runtime_error("TypeConverter input batch-dimension contract changed across stamps.");
    }
    dimensionsIncludeBatch_ = inputDimensionsIncludeBatch;

    // A conversion to the dtype the input already has is the input: stamp it as a metadata-only view (as Reshape is),
    // so its output shares the input's memory and its gradient passes through, instead of a kernel copying the tensor
    // each forward and its gradient each backward. A leading 0 takes the physical batch from the connected input.
    if (inputDataType == outputDataType) {
        const vector<uint64_t> apiDimensions = featureInputs.front().getDimensions();
        vector<uint64_t> physicalDimensions{0};
        physicalDimensions.insert(physicalDimensions.end(),
                                  apiDimensions.begin() + (inputDimensionsIncludeBatch && !apiDimensions.empty() ? 1 : 0),
                                  apiDimensions.end());
        auto view = make_shared<ThorImplementation::Reshape>(physicalDimensions);
        return view;
    }

    auto physicalLayer = make_shared<ThorImplementation::CustomLayer>(
        DynamicExpression::fromExpressionDefinition(definition),
        vector<string>{"feature_input"},
        vector<string>{"feature_output"},
        placement,
        vector<shared_ptr<ThorImplementation::PhysicalParameter>>{},
        inferenceOnly,
        getId(),
        vector<ThorImplementation::CustomLayer::DeclaredOutputDescriptor>{},
        false,
        false,
        vector<bool>{inputDimensionsIncludeBatch},
        std::nullopt);
    physicalLayer->setLayerName(getLayerType());
    return physicalLayer;
}

json TypeConverter::architectureJson() const {
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(!featureInputs.empty());
    THOR_THROW_IF_FALSE(featureOutputs.size() == 1);

    THOR_THROW_IF_FALSE(raggedFeatureInput.has_value() == raggedFeatureOutput.has_value());

    json j;
    j["factory"] = Layer::Factory::Layer.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = to_snake_case(getLayerType());

    SegmentedPrimitiveDetail::writeOptionallyRaggedLayerTensors(
        j, featureInputs.front(), featureOutputs.front(), raggedFeatureInput, raggedFeatureOutput);

    return j;
}

void TypeConverter::deserialize(const json &j, Network *network) {
    const string version = j.at("version").get<string>();
    if (version != "1.0.0")
        throw runtime_error("Unsupported version in TypeConverter::deserialize: " + version);
    if (j.at("layer_type").get<string>() != "type_converter")
        throw runtime_error("Layer type mismatch in TypeConverter::deserialize: " + j.at("layer_type").get<string>());

    TypeConverter typeConverter;
    const SegmentedPrimitiveDetail::OptionallyRaggedLayerTensors tensors =
        SegmentedPrimitiveDetail::readOptionallyRaggedLayerTensors(j, network, "TypeConverter");
    if (tensors.output.getOriginalId() == tensors.input.getOriginalId()) {
        throw runtime_error("TypeConverter output values must have a distinct graph identity.");
    }
    if (tensors.output.getDimensions() != tensors.input.getDimensions()) {
        throw runtime_error("TypeConverter serialized output shape must match its input.");
    }
    typeConverter.raggedFeatureInput = tensors.raggedInput;
    typeConverter.raggedFeatureOutput = tensors.raggedOutput;
    typeConverter.featureInputs = tensors.raggedInput.has_value()
        ? vector<Tensor>{tensors.input, tensors.raggedInput->getRowPartitionToken()}
        : vector<Tensor>{tensors.input};
    typeConverter.featureOutputs = {tensors.output};

    typeConverter.initialized = true;
    typeConverter.addToNetwork(network);
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Layer::register_layer("type_converter", &Thor::TypeConverter::deserialize);
    return true;
}();
}  // namespace
