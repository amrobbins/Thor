#include "DeepLearning/Api/Layers/Utility/Pooling.h"

#include "DeepLearning/Api/Layers/Utility/FeatureExpression.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Expression/Expression.h"

#include <algorithm>

using namespace std;
using json = nlohmann::json;

namespace Thor {

uint32_t Pooling::computeOutputDimension(uint32_t inputSize, uint32_t stride, uint32_t windowSize, uint32_t paddingBefore, uint32_t paddingAfter) {
    const uint64_t padded = static_cast<uint64_t>(inputSize) + paddingBefore + paddingAfter;
    THOR_THROW_IF_FALSE(windowSize <= padded);
    THOR_THROW_IF_FALSE(stride > 0);
    return static_cast<uint32_t>(1 + (padded - windowSize) / stride);
}

void Pooling::computeSamePadding(uint32_t inputSize, uint32_t stride, uint32_t windowSize, uint32_t &paddingBefore, uint32_t &paddingAfter) {
    THOR_THROW_IF_FALSE(inputSize > 0 && stride > 0 && windowSize > 0);
    // ceil(inputSize / stride) outputs, the last window starting at (outputs - 1) * stride - paddingBefore.
    const uint64_t outputs = (static_cast<uint64_t>(inputSize) + stride - 1) / stride;
    const uint64_t covered = (outputs - 1) * stride + windowSize;
    const uint64_t total = covered > inputSize ? covered - inputSize : 0;
    paddingBefore = static_cast<uint32_t>(total / 2);
    paddingAfter = static_cast<uint32_t>(total - total / 2);
}

void Pooling::resolveOutput() {
    THOR_THROW_IF_FALSE(featureInput.has_value());
    const vector<uint64_t> inputDimensions = featureInput.value().getDimensions();
    const size_t rank = window.size();
    // Channels-last without the batch: [spatial..., C] over one to three spatial axes.
    if (rank < 1 || rank > 3 || inputDimensions.size() != rank + 1) {
        throw invalid_argument("Pooling takes a channels-last feature input [spatial..., C] of 1 to 3 spatial axes, with a window for each.");
    }
    if (stride.size() != rank || paddingBefore.size() != rank || paddingAfter.size() != rank) {
        throw invalid_argument("Pooling takes a stride and a padding for each spatial axis of its window.");
    }
    const ThorImplementation::DataType dataType = featureInput.value().getDataType();
    if (dataType != ThorImplementation::DataType::FP32 && dataType != ThorImplementation::DataType::FP16 &&
        dataType != ThorImplementation::DataType::BF16) {
        throw invalid_argument("Pooling takes an FP32, FP16 or BF16 feature input.");
    }
    vector<uint64_t> outputDimensions = inputDimensions;
    for (size_t a = 0; a < rank; ++a) {
        THOR_THROW_IF_FALSE(inputDimensions[a] > 0 && inputDimensions[a] <= UINT32_MAX);
        THOR_THROW_IF_FALSE(window[a] > 0);
        THOR_THROW_IF_FALSE(stride[a] > 0);
        // A window of padding only has nothing to pool.
        THOR_THROW_IF_FALSE(paddingBefore[a] < window[a]);
        const uint32_t input = static_cast<uint32_t>(inputDimensions[a]);
        const uint32_t outputs = computeOutputDimension(input, stride[a], window[a], paddingBefore[a], paddingAfter[a]);
        THOR_THROW_IF_FALSE(static_cast<uint64_t>(outputs - 1) * stride[a] < static_cast<uint64_t>(input) + paddingBefore[a]);
        outputDimensions[a] = outputs;
    }
    THOR_THROW_IF_FALSE(inputDimensions.back() > 0);
    featureOutput = Tensor(dataType, outputDimensions);
}

bool Pooling::keepsPlaces() const {
    if (type != Type::MAX) return false;
    const vector<uint64_t> outputDimensions = featureOutput.value().getDimensions();
    for (size_t a = 0; a < window.size(); ++a) {
        if (stride[a] < window[a] && outputDimensions[a] > 1) return true;
    }
    return false;
}

Pooling Pooling::Builder::build() {
    THOR_THROW_IF_FALSE(_network.has_value());
    THOR_THROW_IF_FALSE(_featureInput.has_value());
    THOR_THROW_IF_FALSE(_type.has_value());
    THOR_THROW_IF_FALSE(_window.has_value());
    const vector<uint64_t> dimensions = _featureInput.value().getDimensions();
    // [spatial..., C]: the window has an entry for each spatial axis; resolveOutput refuses another rank.
    THOR_THROW_IF_FALSE(dimensions.size() == _window->size() + 1);
    const size_t rank = _window->size();

    Pooling pooling;
    pooling.featureInput = _featureInput;
    pooling.type = _type.value();
    pooling.window = _window.value();
    pooling.stride = _stride.value_or(vector<uint32_t>(rank, 1));
    THOR_THROW_IF_FALSE(pooling.stride.size() == rank);
    pooling.paddingBefore.assign(rank, 0);
    pooling.paddingAfter.assign(rank, 0);
    if (_paddingBefore.has_value()) {
        THOR_THROW_IF_FALSE(_paddingBefore->size() == rank && _paddingAfter.has_value() && _paddingAfter->size() == rank);
        pooling.paddingBefore = _paddingBefore.value();
        pooling.paddingAfter = _paddingAfter.value();
    }
    for (size_t a = 0; a < rank; ++a) {
        THOR_THROW_IF_FALSE(pooling.window[a] > 0 && pooling.stride[a] > 0);
        if (_samePadding) {
            THOR_THROW_IF_FALSE(dimensions[a] > 0 && dimensions[a] <= UINT32_MAX);
            computeSamePadding(
                static_cast<uint32_t>(dimensions[a]), pooling.stride[a], pooling.window[a], pooling.paddingBefore[a], pooling.paddingAfter[a]);
        }
    }

    pooling.resolveOutput();
    pooling.initialized = true;
    pooling.addToNetwork(_network.value());
    return pooling;
}

ThorImplementation::Expression Pooling::outputExpression() const {
    THOR_THROW_IF_FALSE(initialized);
    using ThorImplementation::Expression;
    const ThorImplementation::DataType dataType = featureInput.value().getDataType();
    const vector<uint64_t> outputDimensions = featureOutput.value().getDimensions();
    const size_t rank = window.size();
    const Expression input = Expression::input(kFeatureInputName, std::nullopt, dataType);
    vector<uint64_t> windows(window.begin(), window.end()), strides(stride.begin(), stride.end());
    const vector<uint64_t> before(paddingBefore.begin(), paddingBefore.end()), after(paddingAfter.begin(), paddingAfter.end());
    // An axis with one output has no second window to step to: its stride is its window's there, so that its windows
    // do not count as sharing positions (a maximum over the whole of every axis then keeps no places).
    for (size_t a = 0; a < rank; ++a) {
        if (outputDimensions[a] == 1) strides[a] = std::max(strides[a], windows[a]);
    }
    return type == Type::MAX ? input.maxPool(windows, strides, before, after) : input.averagePool(windows, strides, before, after);
}

shared_ptr<ThorImplementation::Layer> Pooling::stamp(ThorImplementation::TensorPlacement placement,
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

uint64_t Pooling::getFirstInstanceMemRequirementInBytes(uint32_t batchSize, ThorImplementation::TensorPlacement tensorPlacement) const {
    (void)tensorPlacement;
    uint64_t bytes = featureOutput.value().getTotalSizeInBytes();
    if (keepsPlaces()) {
        // Each maximum's place beside the output: a byte an element, four where a window has more than 255 positions.
        uint64_t positions = 1;
        for (const uint32_t extent : window) positions *= extent;
        bytes += featureOutput.value().getTotalNumElements() * (positions <= 255 ? 1 : 4);
    }
    return batchSize * bytes;
}

json Pooling::architectureJson() const {
    THOR_THROW_IF_FALSE(initialized);
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());

    json j;
    j["factory"] = Layer::Factory::Layer.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = to_snake_case(getLayerType());

    j["feature_input"] = featureInput.value().architectureJson();
    j["feature_output"] = featureOutput.value().architectureJson();

    j["type"] = type;
    // Each an entry a spatial axis, outermost first; padding a [before, after] pair an axis.
    json windowJ = json::array(), strideJ = json::array(), paddingJ = json::array();
    for (size_t a = 0; a < window.size(); ++a) {
        windowJ.push_back(window[a]);
        strideJ.push_back(stride[a]);
        json beforeAfter = json::array();
        beforeAfter.push_back(paddingBefore[a]);
        beforeAfter.push_back(paddingAfter[a]);
        paddingJ.push_back(beforeAfter);
    }
    j["window"] = windowJ;
    j["stride"] = strideJ;
    j["padding"] = paddingJ;

    return j;
}

void Pooling::deserialize(const json &j, Network *network) {
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in Pooling::deserialize: " + j["version"].get<string>());
    if (j.at("layer_type").get<string>() != "pooling")
        throw runtime_error("Layer type mismatch in Pooling::deserialize: " + j.at("layer_type").get<string>());

    nlohmann::json input = j["feature_input"].get<nlohmann::json>();
    uint64_t originalTensorId = input.at("id").get<uint64_t>();
    Tensor featureInput = network->getApiTensorByOriginalId(originalTensorId);

    Tensor featureOutput = Tensor::deserialize(j.at("feature_output").get<nlohmann::json>());

    Pooling pooling;
    pooling.featureInput = featureInput;
    pooling.type = j.at("type").get<Pooling::Type>();
    pooling.window = j.at("window").get<vector<uint32_t>>();
    pooling.stride = j.at("stride").get<vector<uint32_t>>();
    for (const json &beforeAfter : j.at("padding")) {
        if (!beforeAfter.is_array() || beforeAfter.size() != 2)
            throw runtime_error("Pooling::deserialize: padding is a [before, after] pair for each spatial axis.");
        pooling.paddingBefore.push_back(beforeAfter.at(0).get<uint32_t>());
        pooling.paddingAfter.push_back(beforeAfter.at(1).get<uint32_t>());
    }
    // The windows give the output's dimensions; the record's are the same tensor, with its id.
    pooling.resolveOutput();
    if (pooling.featureOutput.value().getDimensions() != featureOutput.getDimensions() ||
        pooling.featureOutput.value().getDataType() != featureOutput.getDataType())
        throw runtime_error("Pooling::deserialize: the recorded feature output is not the pooling of its feature input.");
    pooling.featureOutput = featureOutput;

    pooling.initialized = true;
    pooling.addToNetwork(network);
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Layer::register_layer("pooling", &Thor::Pooling::deserialize);
    return true;
}();
}  // namespace
