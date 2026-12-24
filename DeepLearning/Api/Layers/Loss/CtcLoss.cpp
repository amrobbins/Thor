#include "DeepLearning/Api/Layers/Loss/CtcLoss.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"

using namespace std;
using json = nlohmann::json;

namespace Thor {

void CtcLoss::buildSupportLayersAndAddToNetwork() {
    // cuDNN's CTC reads FP32 log-probabilities: other floating predictions are widened first (exactly), and the gradient
    // comes back through the same conversion.
    Tensor cudnnPredictions = predictionsTensor;
    if (cudnnPredictions.getDataType() != DataType::FP32)
        cudnnPredictions =
            TypeConverter::Builder().network(*network).featureInput(cudnnPredictions).newDataType(DataType::FP32).build().getFeatureOutput().value();
    CtcLoss::Builder rawBuilder;
    rawBuilder.network(*network)
        .predictions(cudnnPredictions)
        .labels(labelsRaggedTensor)
        .inputLengths(inputLengthsTensor)
        .rawLossAddedToNetwork()
        .reportsRawLoss();
    rawBuilder.lossWeight(lossWeight.value_or(1.0f));
    if (oobGradientMode == ThorImplementation::CtcLossOobGradientMode::ZERO)
        rawBuilder.zeroOutOfBoundsGradients();
    else
        rawBuilder.skipOutOfBoundsGradients();

    CtcLoss rawLoss;
    rawBuilder.populateAndAdd(rawLoss);
    lossShaperInput = rawLoss.getLoss();

    finalizeLossReporting();
}

json CtcLoss::architectureJson() const {
    json j;
    j["factory"] = Layer::Factory::Loss.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = "ctc_loss";
    j["layer_name"] = string("layer") + to_string(getId());
    j["loss_shape"] = LossShape::RAW;
    ThorImplementation::addLossWeightToJson(j, lossWeight);
    j["predictions_tensor"] = predictionsTensor.architectureJson();
    // The labels are ragged: their values, and their row partition once.
    j["labels_tensor"] = labelsRaggedTensor.getValues().architectureJson();
    SegmentedPrimitiveDetail::writeRowPartition(j, "row_partition", labelsRaggedTensor);
    j["input_lengths_tensor"] = inputLengthsTensor.architectureJson();
    j["loss_shaper_input_tensor"] = lossShaperInput.architectureJson();
    j["loss_tensor"] = lossTensor.architectureJson();
    j["oob_gradient_mode"] = oobGradientMode == ThorImplementation::CtcLossOobGradientMode::ZERO ? "zero" : "skip";
    return j;
}

void CtcLoss::deserialize(const json& j, Network* network) {
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in CtcLoss::deserialize: " + j.at("version").get<string>());
    if (j.at("layer_type").get<string>() != "ctc_loss")
        throw runtime_error("Layer type mismatch in CtcLoss::deserialize: " + j.at("layer_type").get<string>());

    THOR_THROW_IF_FALSE(j.at("loss_shape").get<LossShape>() == LossShape::RAW);

    CtcLoss ctcLoss;
    ctcLoss.rawLossAddedToNetwork = true;
    ctcLoss.predictionsTensor = SegmentedPrimitiveDetail::readGraphTensor(j.at("predictions_tensor"), network, "CtcLoss");
    ctcLoss.labelsRaggedTensor = SegmentedPrimitiveDetail::readGraphTensorOnRowPartition(
        j.at("labels_tensor"), SegmentedPrimitiveDetail::readRowPartition(j.at("row_partition"), network, "CtcLoss"),
        network, "CtcLoss.labels");
    THOR_THROW_IF_FALSE(ctcLoss.predictionsTensor.getDataType() == DataType::FP32);
    THOR_THROW_IF_FALSE(ctcLoss.predictionsTensor.getDimensions().size() == 2);
    THOR_THROW_IF_FALSE(ctcLoss.labelsRaggedTensor.getValuesDataType() == DataType::INT32);
    THOR_THROW_IF_FALSE(ctcLoss.labelsRaggedTensor.getTrailingDimensions().empty());
    THOR_THROW_IF_FALSE(ThorImplementation::RowPartitionDescriptor::isValidOffsetsDataType(
        ctcLoss.labelsRaggedTensor.getOffsetsDataType()));
    ctcLoss.labelsTensor = ctcLoss.labelsRaggedTensor.getValues();
    ctcLoss.inputLengthsTensor = SegmentedPrimitiveDetail::readGraphTensor(j.at("input_lengths_tensor"), network, "CtcLoss");
    THOR_THROW_IF_FALSE(ThorImplementation::isCudnnCtcLengthDataType(ctcLoss.inputLengthsTensor.getDataType()));
    THOR_THROW_IF_FALSE(ctcLoss.inputLengthsTensor.getDimensions() == vector<uint64_t>{1});
    ctcLoss.lossWeight = ThorImplementation::lossWeightFromJson(j);
    ctcLoss.lossShape = LossShape::RAW;
    ctcLoss.lossTensor = Tensor::deserialize(j.at("loss_shaper_input_tensor"));
    ctcLoss.lossShaperInput = ctcLoss.lossTensor;
    const string oobMode = j.at("oob_gradient_mode").get<string>();
    if (oobMode == "zero")
        ctcLoss.oobGradientMode = ThorImplementation::CtcLossOobGradientMode::ZERO;
    else if (oobMode == "skip")
        ctcLoss.oobGradientMode = ThorImplementation::CtcLossOobGradientMode::SKIP;
    else
        throw runtime_error("Unsupported CtcLoss oob_gradient_mode: " + oobMode);
    ctcLoss.initialized = true;
    ctcLoss.addToNetwork(network);
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::Loss::register_layer("ctc_loss", &Thor::CtcLoss::deserialize);
    return true;
}();
}  // namespace
