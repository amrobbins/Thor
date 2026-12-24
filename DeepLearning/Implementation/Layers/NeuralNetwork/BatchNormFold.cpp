#include "DeepLearning/Implementation/Layers/NeuralNetwork/BatchNormFold.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/FusedEquation.h"

#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ThorImplementation {

namespace {

constexpr const char* kFilter = "filter";
constexpr const char* kBias = "bias";
constexpr const char* kScale = "scale";
constexpr const char* kShift = "shift";
constexpr const char* kMean = "mean";
constexpr const char* kVariance = "variance";
constexpr const char* kChannelScale = "channel_scale";
constexpr const char* kFoldedFilter = "folded_filter";
constexpr const char* kFoldedBias = "folded_bias";

// A node of the fold: computed in FP32, its value FP32.
Expression fp32(const Expression& node) { return node.withDTypes(DataType::FP32, DataType::FP32); }

bool foldsDataType(DataType dtype) { return dtype == DataType::FP32 || dtype == DataType::BF16 || dtype == DataType::FP16; }

Tensor storageOf(const std::shared_ptr<PhysicalParameter>& parameter, const char* what) {
    const std::optional<Tensor> storage = parameter->getStorage();
    if (!storage.has_value()) {
        throw std::runtime_error(std::string("BatchNormFold: the ") + what + "'s storage is not compiled.");
    }
    return storage.value();
}

}  // namespace

BatchNormFold::BatchNormFold(std::shared_ptr<PhysicalParameter> filter, std::shared_ptr<PhysicalParameter> bias, std::string biasName)
    : filter(std::move(filter)), bias(std::move(bias)), biasName(std::move(biasName)) {
    THOR_THROW_IF_FALSE(this->filter != nullptr);
    THOR_THROW_IF_FALSE(!this->biasName.empty() && this->biasName != this->filter->getName());
    THOR_THROW_IF_FALSE(this->bias == nullptr || this->bias->getName() == this->biasName);
}

void BatchNormFold::setNormalization(std::shared_ptr<PhysicalParameter> scale,
                                     std::shared_ptr<PhysicalParameter> shift,
                                     std::shared_ptr<PhysicalParameter> mean,
                                     std::shared_ptr<PhysicalParameter> variance,
                                     double epsilon) {
    THOR_THROW_IF_FALSE(scale != nullptr && shift != nullptr && mean != nullptr && variance != nullptr);
    if (hasNormalization()) {
        throw std::runtime_error("BatchNormFold: a convolution folds one batch normalization, and it has one.");
    }
    if (!(epsilon > 0.0)) {
        throw std::invalid_argument("BatchNormFold: epsilon must be positive.");
    }
    this->scale = std::move(scale);
    this->shift = std::move(shift);
    this->mean = std::move(mean);
    this->variance = std::move(variance);
    this->epsilon = epsilon;
}

std::array<std::shared_ptr<PhysicalParameter>, 6> BatchNormFold::sources() const { return {filter, bias, scale, shift, mean, variance}; }

PreparedDynamicExpression::TensorMap BatchNormFold::tensors() {
    if (!foldedFilterTensor.has_value()) {
        const Tensor weights = storageOf(filter, "filter");
        const std::vector<uint64_t> dimensions = weights.getDimensions();
        if (dimensions.size() < 2 || !foldsDataType(weights.getDataType()) ||
            weights.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
            throw std::runtime_error("BatchNormFold: the filter must be an FP32, BF16 or FP16 tensor [K, ...] on a GPU.");
        }
        DataType biasDataType = weights.getDataType();
        if (bias != nullptr) {
            const Tensor biases = storageOf(bias, "bias");
            if (biases.getDimensions() != std::vector<uint64_t>{dimensions[0]} || !foldsDataType(biases.getDataType())) {
                throw std::runtime_error("BatchNormFold: the bias must be an FP32, BF16 or FP16 tensor [K].");
            }
            biasDataType = biases.getDataType();
        }
        ScopedGpuAllocationContext label("batchnorm_fold");
        foldedFilterTensor = Tensor(weights.getPlacement(), weights.getDescriptor());
        foldedBiasTensor = Tensor(weights.getPlacement(), TensorDescriptor(biasDataType, {dimensions[0]}));
        channelScaleTensor = Tensor(weights.getPlacement(), TensorDescriptor(DataType::FP32, {dimensions[0]}));
    }
    return {{filter->getName(), foldedFilterTensor.value()}, {biasName, foldedBiasTensor.value()}};
}

Expression BatchNormFold::channelScale(const Expression& scale, const Expression& variance, double epsilon) {
    return fp32(scale / fp32(fp32(variance + Expression(epsilon)).sqrt()));
}

Expression BatchNormFold::foldedFilter(const Expression& filter, const Expression& s, size_t filterRank, DataType filterDataType) {
    THOR_THROW_IF_FALSE(filterRank >= 2);
    // [K] against [K, ...]: one factor an output channel.
    std::vector<uint64_t> trailingAxes;
    for (uint64_t axis = 1; axis < filterRank; ++axis) {
        trailingAxes.push_back(axis);
    }
    return (filter * s.unsqueeze(trailingAxes)).withDTypes(DataType::FP32, filterDataType);
}

Expression BatchNormFold::foldedBias(const std::optional<Expression>& bias,
                                     const Expression& s,
                                     const Expression& shift,
                                     const Expression& mean,
                                     DataType biasDataType) {
    const Expression folded = bias.has_value() ? fp32(fp32(bias.value() - mean) * s) + shift : shift - fp32(mean * s);
    return folded.withDTypes(DataType::FP32, biasDataType);
}

bool BatchNormFold::readyToStamp() const {
    if (!stream.has_value() || !hasNormalization()) {
        return false;
    }
    for (const std::shared_ptr<PhysicalParameter>& source : sources()) {
        if (source != nullptr && !source->getStorage().has_value()) {
            return false;
        }
    }
    return true;
}

void BatchNormFold::compile(Stream stream) {
    if (plan != nullptr && this->stream.has_value() && this->stream.value() == stream) {
        return;
    }
    this->stream = stream;
    plan.reset();
    filterPlan.reset();
    if (readyToStamp()) {
        stamp();
    }
}

void BatchNormFold::normalizationCompiled() {
    if (plan == nullptr && readyToStamp()) {
        stamp();
    }
}

void BatchNormFold::stamp() {
    if (!hasNormalization()) {
        throw std::runtime_error("BatchNormFold: the batch normalization's parameters were not handed in (BatchNormalization::foldInto).");
    }
    if (!stream.has_value()) {
        throw std::runtime_error("BatchNormFold: the convolution's layer has not compiled (its forward stream is not known).");
    }
    (void)tensors();
    const Tensor weights = storageOf(filter, "filter");
    const uint64_t channels = weights.getDimensions()[0];
    const int gpuNum = weights.getPlacement().getDeviceNum();
    ScopedGpu scopedGpu(gpuNum);

    // s and b': every tensor [K].
    std::unordered_map<std::string, Tensor> inputs;
    std::optional<Expression> b;
    if (bias != nullptr) {
        const Tensor biases = storageOf(bias, "bias");
        inputs.emplace(kBias, biases);
        b = Expression::input(kBias, biases.getDataType(), biases.getDataType());
    }
    const auto statistic = [&](const char* name, const std::shared_ptr<PhysicalParameter>& parameter) {
        const Tensor values = storageOf(parameter, name);
        if (values.getDimensions() != std::vector<uint64_t>{channels} || values.getDataType() != DataType::FP32 ||
            values.getPlacement() != weights.getPlacement()) {
            throw std::runtime_error(std::string("BatchNormFold: the normalization's ") + name + " must be FP32 [" + std::to_string(channels) +
                                     "] beside the filter (the convolution's output channels).");
        }
        inputs.emplace(name, values);
        return Expression::input(name, DataType::FP32, DataType::FP32);
    };
    const Expression gamma = statistic(kScale, scale);
    const Expression beta = statistic(kShift, shift);
    const Expression mu = statistic(kMean, mean);
    const Expression sigma2 = statistic(kVariance, variance);
    const Expression s = channelScale(gamma, sigma2, epsilon);
    const Outputs channelOutputs = Expression::outputs({
        {kChannelScale, s},
        {kFoldedBias, foldedBias(b, s, beta, mu, foldedBiasTensor->getDataType())},
    });
    const FusedEquation channelEquation = FusedEquation::compile(channelOutputs.physicalOutputs(), gpuNum);
    plan = std::make_shared<StampedExecutionPlan>(
        channelEquation.stamp(inputs, stream.value(), {}, {{kChannelScale, channelScaleTensor.value()}, {kFoldedBias, foldedBiasTensor.value()}}));

    // W' = s W, s read from its tensor.
    const Expression w = Expression::input(kFilter, weights.getDataType(), weights.getDataType());
    const Expression written = Expression::input(kChannelScale, DataType::FP32, DataType::FP32);
    const Outputs filterOutputs =
        Expression::outputs({{kFoldedFilter, foldedFilter(w, written, weights.getDimensions().size(), weights.getDataType())}});
    const FusedEquation filterEquation = FusedEquation::compile(filterOutputs.physicalOutputs(), gpuNum);
    filterPlan = std::make_shared<StampedExecutionPlan>(filterEquation.stamp(
        {{kFilter, weights}, {kChannelScale, channelScaleTensor.value()}}, stream.value(), {}, {{kFoldedFilter, foldedFilterTensor.value()}}));
    foldedGenerations.reset();
}

bool BatchNormFold::refresh() {
    if (plan == nullptr) {
        stamp();
    }
    std::array<uint64_t, 6> generations{};
    const std::array<std::shared_ptr<PhysicalParameter>, 6> from = sources();
    for (size_t i = 0; i < from.size(); ++i) {
        generations[i] = from[i] != nullptr ? from[i]->getValuesGeneration() : 0;
    }
    if (foldedGenerations.has_value() && foldedGenerations.value() == generations) {
        return false;
    }
    plan->run();
    filterPlan->run();
    foldedGenerations = generations;
    ++timesFolded;
    return true;
}

}  // namespace ThorImplementation
