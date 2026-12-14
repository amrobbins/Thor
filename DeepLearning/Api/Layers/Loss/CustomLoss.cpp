#include "DeepLearning/Api/Layers/Loss/CustomLoss.h"

#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Implementation/Layers/Loss/LossGradientExpression.h"
#include "Utilities/Expression/FusedEquation.h"

#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

using namespace std;
using json = nlohmann::json;

namespace Thor {


CustomLoss::CustomLoss(ThorImplementation::DynamicExpression lossExpression,
                       std::optional<ThorImplementation::DynamicExpression> gradientExpression,
                       Tensor predictions,
                       Tensor labels,
                       std::string predictionsName,
                       std::string labelsName,
                       std::string lossName,
                       std::optional<Tensor> lossTensor,
                       std::optional<DataType> requestedLossDataType,
                       std::optional<float> lossWeight,
                       bool usesBatchValidity,
                       bool requiresFullBatch)
    : lossExpression(std::move(lossExpression)),
      gradientExpression(std::move(gradientExpression)),
      predictionsName(std::move(predictionsName)),
      labelsName(std::move(labelsName)),
      lossName(std::move(lossName)),
      batchValidityMaskEnabled(usesBatchValidity),
      fullBatchRequired(requiresFullBatch) {
    if (batchValidityMaskEnabled && fullBatchRequired)
        throw runtime_error("CustomLoss cannot both use batch validity and require a full batch.");
    this->lossWeight = ThorImplementation::normalizeLossWeight(lossWeight);
    validateName(this->predictionsName, "predictions input");
    validateName(this->labelsName, "labels input");
    validateName(this->lossName, "loss output");
    if (this->predictionsName == this->labelsName)
        throw runtime_error("CustomLoss predictions and labels input names must be distinct.");

    predictionsTensor = std::move(predictions);
    labelsTensor = std::move(labels);

    validateExpressionNames(this->lossExpression, this->lossName, "loss");
    if (this->gradientExpression.has_value()) {
        validateExpressionNames(
            this->gradientExpression.value(), ThorImplementation::lossGradientName(this->predictionsName), "gradient");
    }

    Tensor inferredLossTensor = inferLossTensor();
    lossDataType = requestedLossDataType.value_or(inferredLossTensor.getDataType());
    THOR_THROW_IF_FALSE(lossDataType == DataType::FP16 || lossDataType == DataType::FP32);
    if (inferredLossTensor.getDataType() != lossDataType) {
        throw runtime_error("CustomLoss loss_data_type must match the expression output dtype. Expected " +
                            inferredLossTensor.getDescriptorString() + ".");
    }

    if (lossTensor.has_value()) {
        if (lossTensor.value().getDataType() != inferredLossTensor.getDataType() ||
            lossTensor.value().getDimensions() != inferredLossTensor.getDimensions()) {
            throw runtime_error("CustomLoss loss tensor must match the expression output descriptor. Expected " +
                                inferredLossTensor.getDescriptorString() + ", got " + lossTensor.value().getDescriptorString() + ".");
        }
        this->lossTensor = lossTensor.value();
    } else {
        this->lossTensor = inferredLossTensor;
    }
    lossShaperInput = this->lossTensor;
    lossShape = LossShape::RAW;
    validateGradientTensor();
    initialized = true;
}

void CustomLoss::validateName(const std::string& name, const std::string& what) {
    if (name.empty())
        throw runtime_error("CustomLoss " + what + " name cannot be empty.");
    if (name.length() >= 2 && name[0] == '_' && name[1] == '_')
        throw runtime_error("CustomLoss " + what + " names cannot start with __ that is reserved. Name " + name + " is illegal.");
}

std::set<std::string> CustomLoss::toNameSet(const std::vector<std::string>& names) { return std::set<std::string>(names.begin(), names.end()); }

std::string CustomLoss::joinNames(const std::set<std::string>& names) {
    if (names.empty())
        return "<none>";

    std::ostringstream oss;
    bool first = true;
    for (const std::string& name : names) {
        if (!first)
            oss << ", ";
        oss << name;
        first = false;
    }
    return oss.str();
}

CustomLoss::PhysicalTensor CustomLoss::makeFakePlacedTensor(const Tensor& apiTensor) {
    std::vector<uint64_t> fakeDims;
    fakeDims.reserve(apiTensor.getDimensions().size() + 1);
    fakeDims.push_back(1);
    for (uint64_t dim : apiTensor.getDimensions())
        fakeDims.push_back(dim);

    ThorImplementation::TensorPlacement placement(ThorImplementation::TensorPlacement::MemDevices::CPU, 0);
    ThorImplementation::TensorDescriptor descriptor(apiTensor.getDataType(), fakeDims);
    return PhysicalTensor(placement, descriptor);
}

Tensor CustomLoss::logicalLossTensorFromFakeOutput(const std::vector<uint64_t>& fakeOutputDims, DataType dtype) {
    std::vector<uint64_t> logicalDims = fakeOutputDims;
    if (logicalDims.size() >= 2 && logicalDims.front() == 1)
        logicalDims.erase(logicalDims.begin());
    if (logicalDims.empty())
        logicalDims.push_back(1);
    return Tensor(dtype, logicalDims);
}

void CustomLoss::validateExpressionNames(const ThorImplementation::DynamicExpression& expression,
                                         const std::string& outputName,
                                         const std::string& what) const {
    const std::vector<std::string>& expectedInputs = expression.getExpectedInputNames();
    if (!expectedInputs.empty()) {
        std::set<std::string> expected{predictionsName, labelsName};
        if (batchValidityMaskEnabled)
            expected.insert(Thor::BATCH_VALIDITY_MASK_NAME);
        std::set<std::string> actual(expectedInputs.begin(), expectedInputs.end());
        if (actual != expected) {
            throw runtime_error("CustomLoss " + what + " expression input name mismatch. Expected {" + joinNames(expected) +
                                "}, got {" + joinNames(actual) + "}.");
        }
    }

    const std::vector<std::string>& expectedOutputs = expression.getExpectedOutputNames();
    if (!expectedOutputs.empty()) {
        std::set<std::string> expected{outputName};
        std::set<std::string> actual(expectedOutputs.begin(), expectedOutputs.end());
        if (actual != expected) {
            throw runtime_error("CustomLoss " + what + " expression output name mismatch. Expected {" + joinNames(expected) +
                                "}, got {" + joinNames(actual) + "}.");
        }
    }
}

Tensor CustomLoss::inferExpressionTensor(const ThorImplementation::DynamicExpression& expression,
                                         const std::string& outputName,
                                         const std::string& what) const {
    PhysicalTensorMap fakeInputs;
    fakeInputs.emplace(predictionsName, makeFakePlacedTensor(getPredictions()));
    fakeInputs.emplace(labelsName, makeFakePlacedTensor(getLabels()));
    if (batchValidityMaskEnabled) {
        PhysicalTensor predictions = fakeInputs.at(predictionsName);
        std::vector<uint64_t> maskDimensions(predictions.getDimensions().size(), 1);
        maskDimensions.front() = predictions.getDimensions().front();
        fakeInputs.emplace(Thor::BATCH_VALIDITY_MASK_NAME,
                           PhysicalTensor(predictions.getPlacement(),
                                          ThorImplementation::TensorDescriptor(ThorImplementation::DataType::FP32, maskDimensions)));
    }

    Stream fakeStream(0);
    ThorImplementation::DynamicExpressionBuild build = expression.build(fakeInputs, {}, fakeStream);

    const std::set<std::string> actualOutputNames = toNameSet(build.equation->getOutputNames());
    const std::set<std::string> expectedOutputNames{outputName};
    if (actualOutputNames != expectedOutputNames) {
        throw runtime_error("CustomLoss " + what + " expression output name mismatch. Expected {" + joinNames(expectedOutputNames) +
                            "}, got {" + joinNames(actualOutputNames) + "}.");
    }

    std::unordered_map<std::string, std::vector<uint64_t>> fakeOutputShapes =
        build.equation->getOutputShapes(build.stamp_inputs, build.tensor_scalar_inputs);
    auto shapeIt = fakeOutputShapes.find(outputName);
    if (shapeIt == fakeOutputShapes.end())
        throw runtime_error("CustomLoss failed to infer output shape for '" + outputName + "'.");

    const std::unordered_map<std::string, DataType> outputDTypes =
        build.equation->getOutputDataTypes(build.stamp_inputs, build.tensor_scalar_inputs);
    auto dtypeIt = outputDTypes.find(outputName);
    if (dtypeIt == outputDTypes.end())
        throw runtime_error("CustomLoss failed to infer output dtype for '" + outputName + "'.");

    return logicalLossTensorFromFakeOutput(shapeIt->second, dtypeIt->second);
}

Tensor CustomLoss::inferLossTensor() const { return inferExpressionTensor(lossExpression, lossName, "loss"); }

void CustomLoss::validateGradientTensor() const {
    // A derived gradient is derived here too, so a loss autodiff can't differentiate is reported when it is built.
    const std::string gradientName = ThorImplementation::lossGradientName(predictionsName);
    const ThorImplementation::DynamicExpression gradient =
        gradientExpression.has_value()
            ? gradientExpression.value()
            : ThorImplementation::autodiffLossGradientExpression(
                  lossExpression, {predictionsName}, {{gradientName, predictionsTensor.getDataType()}}, "CustomLoss");
    Tensor inferredGradientTensor = inferExpressionTensor(gradient, gradientName, "gradient");
    if (inferredGradientTensor.getDataType() != predictionsTensor.getDataType() ||
        inferredGradientTensor.getDimensions() != predictionsTensor.getDimensions()) {
        throw runtime_error("CustomLoss gradient expression output must match predictions. Expected " +
                            predictionsTensor.getDescriptorString() + ", got " + inferredGradientTensor.getDescriptorString() + ".");
    }
}

std::shared_ptr<ThorImplementation::Layer> CustomLoss::stamp(ThorImplementation::TensorPlacement placement,
                                                             std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                             std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                             Thor::Tensor connectingApiTensor,
                                                             const bool inferenceOnly) const {
    (void)placement;
    (void)drivingLayer;
    (void)drivingApiLayer;
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(connectingApiTensor == predictionsTensor || connectingApiTensor == labelsTensor);

    std::shared_ptr<ThorImplementation::CustomLoss> customLoss = std::make_shared<ThorImplementation::CustomLoss>(
        lossExpression,
        gradientExpression,
        predictionsName,
        labelsName,
        lossName,
        lossDataType,
        lossWeight,
        batchValidityMaskEnabled,
        fullBatchRequired);
    customLoss->setConstructForInferenceOnly(inferenceOnly);
    return customLoss;
}

void CustomLoss::buildSupportLayersAndAddToNetwork() {
    CustomLoss::Builder rawLossBuilder;
    rawLossBuilder.network(*network)
        .lossExpression(lossExpression)
        .predictions(predictionsTensor)
        .labels(labelsTensor)
        .predictionsName(predictionsName)
        .labelsName(labelsName)
        .lossName(lossName)
        .lossDataType(lossDataType)
        .lossWeight(lossWeight.value_or(1.0f))
        .reportsRawLoss();
    if (gradientExpression.has_value())
        rawLossBuilder.gradientExpression(gradientExpression.value());
    if (batchValidityMaskEnabled)
        rawLossBuilder.usesBatchValidity();
    if (fullBatchRequired)
        rawLossBuilder.requiresFullBatch();
    CustomLoss rawLoss = rawLossBuilder.build();

    lossShaperInput = rawLoss.getLoss();

    finalizeLossReporting();
}

uint64_t CustomLoss::getFirstInstanceMemRequirementInBytes(uint32_t batchSize,
                                                           ThorImplementation::TensorPlacement tensorPlacement) const {
    uint64_t lossShaperBytes = 0;
    if (isMultiLayer()) {
        lossShaperBytes = LossShaper::Builder()
                              .lossInput(lossTensor)
                              .reportsBatchLoss()
                              .getFirstInstanceMemRequirementInBytes(batchSize, tensorPlacement);
    }

    const uint64_t standardLossBytes = Loss::getFirstInstanceMemRequirementInBytes(batchSize, tensorPlacement);
    uint64_t featureVectorCountPerExample = 1;
    const std::vector<uint64_t>& predictionDimensions = predictionsTensor.getDimensions();
    for (size_t axis = 0; axis + 1 < predictionDimensions.size(); ++axis) {
        if (predictionDimensions[axis] != 0 &&
            featureVectorCountPerExample > std::numeric_limits<uint64_t>::max() / predictionDimensions[axis]) {
            throw std::overflow_error("CustomLoss batch-validity mask size overflows uint64_t.");
        }
        featureVectorCountPerExample *= predictionDimensions[axis];
    }
    if (featureVectorCountPerExample > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(batchSize) ||
        featureVectorCountPerExample * static_cast<uint64_t>(batchSize) >
            std::numeric_limits<uint64_t>::max() / sizeof(float)) {
        throw std::overflow_error("CustomLoss batch-validity mask byte size overflows uint64_t.");
    }
    const uint64_t batchValidityMaskBytes =
        featureVectorCountPerExample * static_cast<uint64_t>(batchSize) * sizeof(float);
    return standardLossBytes + lossShaperBytes + batchValidityMaskBytes;
}

json CustomLoss::architectureJson() const {
    json j = Loss::architectureJson();
    j["layer_type"] = "custom_loss";
    j["predictions_name"] = predictionsName;
    j["labels_name"] = labelsName;
    j["loss_name"] = lossName;
    j["uses_batch_validity"] = batchValidityMaskEnabled;
    j["requires_full_batch"] = fullBatchRequired;
    ThorImplementation::addLossWeightToJson(j, lossWeight);

    auto serializedLossDefinition = lossExpression.getSerializedDefinition();
    if (serializedLossDefinition == nullptr) {
        throw runtime_error(
            "CustomLoss loss expression is not serializable. Construct it from a ThorImplementation::ExpressionDefinition or "
            "DynamicExpression::fromExpressionDefinition(...). Arbitrary DynamicExpression builders cannot be saved.");
    }
    j["loss_expression"] = serializedLossDefinition->architectureJson();
    // Present exactly when the gradient is supplied rather than derived by autodiff.
    if (gradientExpression.has_value()) {
        auto serializedGradientDefinition = gradientExpression.value().getSerializedDefinition();
        if (serializedGradientDefinition == nullptr) {
            throw runtime_error(
                "CustomLoss gradient expression is not serializable. Construct it from a ThorImplementation::ExpressionDefinition "
                "or DynamicExpression::fromExpressionDefinition(...). Arbitrary DynamicExpression builders cannot be saved.");
        }
        j["gradient_expression"] = serializedGradientDefinition->architectureJson();
    }
    return j;
}

void CustomLoss::deserialize(const json& j, Network* network) {
    if (j.at("version").get<std::string>() != "1.0.0")
        throw runtime_error("Unsupported version in CustomLoss::deserialize: " + j["version"].get<std::string>());
    if (j.at("layer_type").get<std::string>() != "custom_loss")
        throw runtime_error("Layer type mismatch in CustomLoss::deserialize: " + j.at("layer_type").get<std::string>());

    THOR_THROW_IF_FALSE(j.at("loss_shape").get<LossShape>() == LossShape::RAW);

    const std::string predictionsName = j.at("predictions_name").get<std::string>();
    const std::string labelsName = j.at("labels_name").get<std::string>();
    const std::string lossName = j.at("loss_name").get<std::string>();
    if (j.contains("uses_batch_validity_mask"))
        throw runtime_error("CustomLoss field uses_batch_validity_mask is no longer supported; use uses_batch_validity.");
    const bool usesBatchValidity = j.at("uses_batch_validity").get<bool>();
    const bool requiresFullBatch = j.at("requires_full_batch").get<bool>();

    uint64_t originalTensorId = j["predictions_tensor"].at("id").get<uint64_t>();
    Tensor predictions = network->getApiTensorByOriginalId(originalTensorId);
    originalTensorId = j["labels_tensor"].at("id").get<uint64_t>();
    Tensor labels = network->getApiTensorByOriginalId(originalTensorId);

    Tensor rawLossTensor = Tensor::deserialize(j["loss_shaper_input_tensor"]);

    ThorImplementation::ExpressionDefinition lossDefinition = ThorImplementation::ExpressionDefinition::deserialize(
        j.at("loss_expression"),
        network != nullptr && network->allowUnsafeLoadedCudaKernelSourceCompilation(),
        network != nullptr ? network->trustedLoadedCudaKernelPublicKey() : std::string{},
        network != nullptr ? network->trustedLoadedCudaKernelSourceDecryptionKey() : std::string{});
    std::optional<ThorImplementation::DynamicExpression> gradientExpression;
    if (j.contains("gradient_expression")) {
        gradientExpression = ThorImplementation::DynamicExpression::fromExpressionDefinition(
            ThorImplementation::ExpressionDefinition::deserialize(
                j.at("gradient_expression"),
                network != nullptr && network->allowUnsafeLoadedCudaKernelSourceCompilation(),
                network != nullptr ? network->trustedLoadedCudaKernelPublicKey() : std::string{},
                network != nullptr ? network->trustedLoadedCudaKernelSourceDecryptionKey() : std::string{}));
    }

    CustomLoss customLoss(ThorImplementation::DynamicExpression::fromExpressionDefinition(lossDefinition),
                          std::move(gradientExpression),
                          predictions,
                          labels,
                          predictionsName,
                          labelsName,
                          lossName,
                          rawLossTensor,
                          j.at("loss_data_type").get<DataType>(),
                          ThorImplementation::lossWeightFromJson(j),
                          usesBatchValidity,
                          requiresFullBatch);
    customLoss.lossShape = LossShape::RAW;
    customLoss.addToNetwork(network);
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::Loss::register_layer("custom_loss", &Thor::CustomLoss::deserialize);
    return true;
}();
}  // namespace
