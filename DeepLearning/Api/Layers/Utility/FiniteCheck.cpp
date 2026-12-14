#include "DeepLearning/Api/Layers/Utility/FiniteCheck.h"

#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitivePlacement.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

using json = nlohmann::json;
using namespace std;

namespace Thor {
namespace {

std::mutex finiteCheckWarningMutex;
std::unordered_set<uint64_t> warnedFiniteCheckLayerIds;

void warnIfEnabled(const FiniteCheck &finiteCheck) {
    if (!finiteCheck.getEnabled())
        return;

    std::lock_guard<std::mutex> lock(finiteCheckWarningMutex);
    if (!warnedFiniteCheckLayerIds.insert(finiteCheck.getId()).second)
        return;

    std::cerr << "Thor warning: FiniteCheck layer is enabled"
              << " label=\"" << (finiteCheck.getTensorLabel().empty() ? "<unnamed>" : finiteCheck.getTensorLabel()) << '"'
              << " api_layer_id=" << finiteCheck.getId()
              << ". FiniteCheck is intended for diagnostic runs and will hurt performance because it synchronizes execution. "
                 "Disable it for performance runs."
              << std::endl;
}


}  // namespace

FiniteCheck::FiniteCheck() = default;
FiniteCheck::~FiniteCheck() = default;

vector<Tensor> FiniteCheck::getAllInputTensors() const {
    if (!raggedFeatureInput.has_value()) return Layer::getAllInputTensors();
    return {raggedFeatureInput->getValues(), raggedFeatureInput->getRowPartitionToken()};
}

vector<Tensor> FiniteCheck::getOutputsFromInput(Tensor inputTensor) {
    (void)getConnectionType(inputTensor);
    if (!raggedFeatureInput.has_value()) {
        THOR_THROW_IF_FALSE(featureOutput.has_value());
        return {featureOutput.value()};
    }
    if (emittedFeatureOutputAfterAllInputsConnected || connectedInputPortIndices.size() != 2) return {};
    emittedFeatureOutputAfterAllInputsConnected = true;
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    return {featureOutput.value()};
}

void FiniteCheck::informThatInputConnectionMade(Tensor inputTensor) {
    if (!raggedFeatureInput.has_value()) return;
    connectedInputPortIndices.insert(static_cast<uint32_t>(getConnectionType(inputTensor)));
}

void FiniteCheck::resetGraphTraversalState() {
    connectedInputPortIndices.clear();
    emittedFeatureOutputAfterAllInputsConnected = false;
}

int FiniteCheck::getConnectionType(Tensor connectingTensor) const {
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    if (connectingTensor == featureInput.value()) return 0;
    if (raggedFeatureInput.has_value() && connectingTensor == raggedFeatureInput->getRowPartitionToken()) return 1;
    if (connectingTensor == featureOutput.value()) return 0;
    throw runtime_error("Tensor is not connected to this FiniteCheck layer.");
}

shared_ptr<ThorImplementation::Layer> FiniteCheck::stamp(ThorImplementation::TensorPlacement placement,
                                                         shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                         shared_ptr<Thor::Layer> drivingApiLayer,
                                                         Thor::Tensor connectingApiTensor,
                                                         const bool inferenceOnly) const {
    (void)placement;
    (void)drivingApiLayer;
    (void)inferenceOnly;
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(featureInput.has_value());
    bool knownInput = connectingApiTensor == featureInput.value();
    if (raggedFeatureInput.has_value() && connectingApiTensor == raggedFeatureInput->getRowPartitionToken()) knownInput = true;
    THOR_THROW_IF_FALSE(knownInput);

    warnIfEnabled(*this);

    optional<ThorImplementation::FiniteCheck::RaggedConfiguration> raggedConfiguration;
    if (raggedFeatureInput.has_value()) {
        const ThorImplementation::RaggedTensorDescriptor physicalDescriptor =
            SegmentedPrimitivePlacementDetail::physicalRaggedDescriptorForStamp(
                raggedFeatureInput.value(), drivingLayer, "FiniteCheck");
        const uint64_t elementsPerValue =
            SegmentedPrimitiveDetail::elementsPerValue(raggedFeatureInput->getTrailingDimensions(), "FiniteCheck");
        if (physicalDescriptor.getTrailingDimensions() != raggedFeatureInput->getTrailingDimensions() ||
            physicalDescriptor.getOffsetsDataType() != raggedFeatureInput->getOffsetsDataType()) {
            throw runtime_error("Ragged FiniteCheck physical placement descriptor does not match its logical tensor semantics.");
        }
        raggedConfiguration = ThorImplementation::FiniteCheck::RaggedConfiguration{
            .batchSize = physicalDescriptor.getBatchSize(),
            .maxTotalValues = physicalDescriptor.getMaxTotalValues(),
            .elementsPerValue = elementsPerValue,
            .offsetsDataType = physicalDescriptor.getOffsetsDataType(),
        };
    }

    return make_shared<ThorImplementation::FiniteCheck>(tensorLabel,
                                                         featureInput.value().getId(),
                                                         featureInput.value().getOriginalId(),
                                                         checkForward,
                                                         checkBackward,
                                                         failOnNonFinite,
                                                         maxReportedIndices,
                                                         enabled,
                                                         raggedConfiguration);
}

uint64_t FiniteCheck::getFirstInstanceMemRequirementInBytes(uint32_t batchSize,
                                                            ThorImplementation::TensorPlacement tensorPlacement) const {
    (void)batchSize;
    if (!enabled)
        return 0;
    if (!featureInput.has_value() || ThorImplementation::TensorDescriptor::isIntegralType(featureInput.value().getDataType()) ||
        tensorPlacement.getMemDevice() != ThorImplementation::TensorPlacement::MemDevices::GPU) {
        return 0;
    }
    return sizeof(ThorImplementation::FiniteCheckResult);
}

json FiniteCheck::architectureJson() const {
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());

    json j;
    j["factory"] = Layer::Factory::Layer.value();
    THOR_THROW_IF_FALSE(raggedFeatureInput.has_value() == raggedFeatureOutput.has_value());

    j["version"] = getLayerVersion();
    j["layer_type"] = to_snake_case(getLayerType());
    SegmentedPrimitiveDetail::writeOptionallyRaggedLayerTensors(
        j, featureInput.value(), featureOutput.value(), raggedFeatureInput, raggedFeatureOutput);
    j["tensor_label"] = tensorLabel;
    j["enabled"] = enabled;
    j["check_forward"] = checkForward;
    j["check_backward"] = checkBackward;
    j["fail_on_non_finite"] = failOnNonFinite;
    j["max_reported_indices"] = maxReportedIndices;
    return j;
}

void FiniteCheck::deserialize(const json &j, Network *network) {
    const string version = j.at("version").get<string>();
    if (version != "1.0.0")
        throw runtime_error("Unsupported version in FiniteCheck::deserialize: " + version);
    if (j.at("layer_type").get<string>() != "finite_check")
        throw runtime_error("Layer type mismatch in FiniteCheck::deserialize: " + j.at("layer_type").get<string>());

    const SegmentedPrimitiveDetail::OptionallyRaggedLayerTensors tensors =
        SegmentedPrimitiveDetail::readOptionallyRaggedLayerTensors(j, network, "FiniteCheck");
    if (tensors.output.getDimensions() != tensors.input.getDimensions() ||
        tensors.output.getDataType() != tensors.input.getDataType()) {
        throw runtime_error("FiniteCheck serialized output must preserve its input descriptor.");
    }

    FiniteCheck finiteCheck;
    finiteCheck.featureInput = tensors.input;
    finiteCheck.featureOutput = tensors.output;
    finiteCheck.raggedFeatureInput = tensors.raggedInput;
    finiteCheck.raggedFeatureOutput = tensors.raggedOutput;
    finiteCheck.tensorLabel = j.at("tensor_label").get<string>();
    finiteCheck.enabled = j.at("enabled").get<bool>();
    finiteCheck.checkForward = j.at("check_forward").get<bool>();
    finiteCheck.checkBackward = j.at("check_backward").get<bool>();
    finiteCheck.failOnNonFinite = j.at("fail_on_non_finite").get<bool>();
    finiteCheck.maxReportedIndices = j.at("max_reported_indices").get<uint32_t>();
    if (!finiteCheck.checkForward && !finiteCheck.checkBackward)
        throw runtime_error("Deserialized FiniteCheck must check forward, backward, or both.");
    if (finiteCheck.maxReportedIndices > ThorImplementation::FINITE_CHECK_MAX_REPORTED_INDICES)
        throw runtime_error("Deserialized FiniteCheck max_reported_indices exceeds the supported maximum.");

    finiteCheck.initialized = true;
    finiteCheck.addToNetwork(network);
}

FiniteCheck FiniteCheck::Builder::build() {
    THOR_THROW_IF_FALSE(_network.has_value());
    THOR_THROW_IF_FALSE(_featureInput.has_value());
    if (!_checkForward && !_checkBackward)
        throw invalid_argument("FiniteCheck must check forward, backward, or both.");
    if (_maxReportedIndices > ThorImplementation::FINITE_CHECK_MAX_REPORTED_INDICES) {
        throw invalid_argument("FiniteCheck maxReportedIndices exceeds the supported maximum of " +
                               to_string(ThorImplementation::FINITE_CHECK_MAX_REPORTED_INDICES) + ".");
    }

    FiniteCheck finiteCheck;
    finiteCheck.featureInput = _featureInput.value();
    finiteCheck.featureOutput = _featureInput.value().clone();
    if (_raggedFeatureInput.has_value()) {
        finiteCheck.raggedFeatureInput = _raggedFeatureInput;
        finiteCheck.raggedFeatureOutput = _raggedFeatureInput->withValues(finiteCheck.featureOutput.value());
    }
    finiteCheck.tensorLabel = std::move(_tensorLabel);
    finiteCheck.enabled = _enabled;
    finiteCheck.checkForward = _checkForward;
    finiteCheck.checkBackward = _checkBackward;
    finiteCheck.failOnNonFinite = _failOnNonFinite;
    finiteCheck.maxReportedIndices = _maxReportedIndices;
    finiteCheck.initialized = true;
    finiteCheck.addToNetwork(_network.value());
    return finiteCheck;
}

FiniteCheck::Builder &FiniteCheck::Builder::network(Network &network) {
    THOR_THROW_IF_FALSE(!_network.has_value());
    _network = &network;
    return *this;
}

FiniteCheck::Builder &FiniteCheck::Builder::featureInput(Tensor featureInput) {
    THOR_THROW_IF_FALSE(!_featureInput.has_value());
    THOR_THROW_IF_FALSE(!_raggedFeatureInput.has_value());
    THOR_THROW_IF_FALSE(featureInput.isInitialized());
    _featureInput = featureInput;
    return *this;
}

FiniteCheck::Builder &FiniteCheck::Builder::featureInput(RaggedTensor featureInput) {
    THOR_THROW_IF_FALSE(!_featureInput.has_value());
    THOR_THROW_IF_FALSE(!_raggedFeatureInput.has_value());
    THOR_THROW_IF_FALSE(featureInput.isInitialized());
    _raggedFeatureInput = featureInput;
    _featureInput = featureInput.getValues();
    return *this;
}

FiniteCheck::Builder &FiniteCheck::Builder::tensorLabel(string tensorLabel) {
    _tensorLabel = std::move(tensorLabel);
    return *this;
}

FiniteCheck::Builder &FiniteCheck::Builder::enabled(bool enabled) {
    _enabled = enabled;
    return *this;
}

FiniteCheck::Builder &FiniteCheck::Builder::checkForward(bool checkForward) {
    _checkForward = checkForward;
    return *this;
}

FiniteCheck::Builder &FiniteCheck::Builder::checkBackward(bool checkBackward) {
    _checkBackward = checkBackward;
    return *this;
}

FiniteCheck::Builder &FiniteCheck::Builder::failOnNonFinite(bool failOnNonFinite) {
    _failOnNonFinite = failOnNonFinite;
    return *this;
}

FiniteCheck::Builder &FiniteCheck::Builder::maxReportedIndices(uint32_t maxReportedIndices) {
    _maxReportedIndices = maxReportedIndices;
    return *this;
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Layer::register_layer("finite_check", &Thor::FiniteCheck::deserialize);
    return true;
}();
}  // namespace
