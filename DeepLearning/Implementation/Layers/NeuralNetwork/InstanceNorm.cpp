#include "DeepLearning/Implementation/Layers/NeuralNetwork/InstanceNorm.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"

#include "DeepLearning/Implementation/Initializers/ConstantInitializer.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormFrontendHelpers.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnInstanceNorm.h"

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

using namespace std;

namespace ThorImplementation {
namespace {

bool isInstanceNormIoDataType(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
            return true;
        default:
            return false;
    }
}

bool isReducedPrecisionInstanceNormIoDataType(DataType dtype) {
    return dtype == DataType::FP16 || dtype == DataType::BF16;
}

void validateCudnnFrontendContract(uint64_t channelCount, DataType inputDataType) {
    if (isReducedPrecisionInstanceNormIoDataType(inputDataType) && channelCount % 8 != 0) {
        throw runtime_error(
            "InstanceNorm cuDNN Frontend primary engines require fp16/bf16 channel count to be a multiple of 8; got " +
            to_string(channelCount) + ".");
    }
}

string dtypeName(DataType dtype) { return TensorDescriptor::getElementTypeName(dtype); }

class InstanceNormParameter final : public PhysicalParameter {
   public:
    InstanceNormParameter(string name, uint64_t channelCount, DataType dtype, bool trainable)
        : PhysicalParameter(std::move(name), trainable), channelCount(channelCount), dtype(dtype) {}

    void createStorage(const StorageContext& context) override {
        const Tensor& input = context.getFeatureInput();
        storage = Tensor(input.getPlacement(), TensorDescriptor(dtype, {channelCount}));
    }

   private:
    uint64_t channelCount;
    DataType dtype;
};

void validateEpsilon(double epsilon) {
    if (!(epsilon > 0.0)) {
        throw runtime_error("InstanceNorm epsilon must be > 0.");
    }
}

// cuDNN reads nothing from the workspace after the call, so it is a lease on the stream the call runs on: every
// stage and layer launched on that stream shares one buffer (StageScratch).
StageScratch allocateInstanceNormWorkspace(const Stream& stream, uint64_t requiredBytes) {
    return StageScratch::leased(stream, requiredBytes, "instancenorm_physical");
}

shared_ptr<PhysicalParameter> makeDefaultParameter(const string& name,
                                                   uint64_t channelCount,
                                                   DataType dtype,
                                                   bool trainable,
                                                   float initialValue) {
    auto parameter = make_shared<InstanceNormParameter>(name, channelCount, dtype, trainable);
    shared_ptr<Initializer> initializer = make_shared<ConstantInitializer>(initialValue);
    parameter->setInitializer(optional<shared_ptr<Initializer>>(initializer));
    return parameter;
}

}  // namespace

InstanceNorm::InstanceNorm(const TensorPlacement& placement,
                           bool inferenceOnly,
                           uint64_t channelCount,
                           optional<double> epsilon,
                           optional<DataType> parameterDataType,
                           vector<shared_ptr<PhysicalParameter>> physicalParameters,
                           int64_t stampedId)
    : TrainableLayer(placement, inferenceOnly, stampedId),
      channelCount(checkedChannelCount(channelCount)),
      epsilon(epsilon.has_value() ? epsilon.value() : 1.0e-5),
      parameterDataType(parameterDataType.has_value() ? parameterDataType.value() : DataType::FP32) {
    validateEpsilon(this->epsilon);
    if (this->parameterDataType != DataType::FP32) {
        throw runtime_error("InstanceNorm currently requires fp32 scale/bias parameters for cuDNN Frontend InstanceNorm; got " +
                            dtypeName(this->parameterDataType) + ".");
    }

    if (physicalParameters.empty()) {
        addParameter(makeDefaultParameter("weights", this->channelCount, this->parameterDataType, true, 1.0f));
        addParameter(makeDefaultParameter("biases", this->channelCount, this->parameterDataType, true, 0.0f));
    } else {
        for (const auto& parameter : physicalParameters) {
            THOR_THROW_IF_FALSE(parameter != nullptr);
            addParameter(parameter);
        }
        THOR_THROW_IF_FALSE(getParameter("weights") != nullptr);
        THOR_THROW_IF_FALSE(getParameter("biases") != nullptr);
    }
}

InstanceNorm::~InstanceNorm() { cleanup(); }

void InstanceNorm::setEpsilon(double value) {
    validateEpsilon(value);
    epsilon = value;
}

uint64_t InstanceNorm::checkedChannelCount(uint64_t channelCount) {
    if (channelCount == 0) {
        throw runtime_error("InstanceNorm channel count must be non-zero.");
    }
    return channelCount;
}

void InstanceNorm::validateConfiguredInput(const Tensor& input) const {
    const vector<uint64_t> dims = input.getDimensions();
    if (dims.size() < 3) {
        throw runtime_error("InstanceNorm input must have physical dimensions [N, spatial..., C] with at least one spatial dimension.");
    }
    if (!isInstanceNormIoDataType(input.getDataType())) {
        throw runtime_error("InstanceNorm supports fp16, bf16, and fp32 inputs with cuDNN Frontend; got " + dtypeName(input.getDataType()) + ".");
    }
    if (dims[0] == 0) {
        throw runtime_error("InstanceNorm batch dimension must be non-zero.");
    }
    if (dims.back() != channelCount) {
        throw runtime_error("InstanceNorm input channel dimension does not match configured channel count.");
    }
    validateCudnnFrontendContract(channelCount, input.getDataType());
    (void)computeSpatialElementCount(input);
}

uint64_t InstanceNorm::computeSpatialElementCount(const Tensor& input) const {
    const vector<uint64_t> dims = input.getDimensions();
    if (dims.size() < 3) {
        throw runtime_error("InstanceNorm input must have physical dimensions [N, spatial..., C] with at least one spatial dimension.");
    }
    uint64_t spatial = 1;
    for (size_t i = 1; i + 1 < dims.size(); ++i) {
        if (dims[i] == 0) {
            throw runtime_error("InstanceNorm spatial dimensions must be non-zero.");
        }
        if (spatial > numeric_limits<uint64_t>::max() / dims[i]) {
            throw runtime_error("InstanceNorm spatial element count overflows uint64_t.");
        }
        spatial *= dims[i];
    }
    return spatial;
}

optional<Tensor> InstanceNorm::createFeatureOutputTensor() {
    optional<Tensor> maybeInput = getFirstPresentTensor(featureInputs);
    THOR_THROW_IF_FALSE(maybeInput.has_value());
    return maybeInput.value().clone();
}

optional<Tensor> InstanceNorm::createErrorOutputTensor(bool backPropagateError, uint32_t connectionNumber) {
    if (backPropagateError && !isInferenceOnly()) {
        THOR_THROW_IF_FALSE(featureInputs.size() > connectionNumber);
        THOR_THROW_IF_FALSE(featureInputs[connectionNumber].has_value());
        return featureInputs[connectionNumber].value().clone();
    }
    return nullopt;
}

uint64_t InstanceNorm::flopCountForward() {
    optional<Tensor> maybeInput = getFirstPresentTensor(featureInputs);
    if (!maybeInput.has_value())
        return 0;
    return maybeInput.value().getTotalNumElements() * 8;
}

uint64_t InstanceNorm::flopCountBackward() {
    optional<Tensor> maybeInput = getFirstPresentTensor(featureInputs);
    if (!maybeInput.has_value())
        return 0;
    return maybeInput.value().getTotalNumElements() * 16;
}

uint64_t InstanceNorm::logicalByteCountForward() {
    uint64_t bytes = 0;
    const uint64_t weightsBytes = weights.getArraySizeInBytes();
    const uint64_t biasesBytes = biases.getArraySizeInBytes();
    for (size_t i = 0; i < featureInputs.size(); ++i) {
        if (!featureInputs[i].has_value()) continue;
        bytes = checkedLogicalByteAdd(bytes, featureInputs[i]->getArraySizeInBytes(), "InstanceNorm forward");
        bytes = checkedLogicalByteAdd(bytes, weightsBytes, "InstanceNorm forward");
        bytes = checkedLogicalByteAdd(bytes, biasesBytes, "InstanceNorm forward");
        if (i < featureOutputs.size() && featureOutputs[i].has_value()) {
            bytes = checkedLogicalByteAdd(bytes, featureOutputs[i]->getArraySizeInBytes(), "InstanceNorm forward");
        }
    }
    return bytes;
}

uint64_t InstanceNorm::logicalByteCountBackward() {
    uint64_t bytes = 0;
    const uint64_t weightsBytes = weights.getArraySizeInBytes();
    const uint64_t biasesBytes = biases.getArraySizeInBytes();
    const bool weightsTraining = hasParameter("weights") && getParameter("weights")->isTrainingEnabled();
    const bool biasesTraining = hasParameter("biases") && getParameter("biases")->isTrainingEnabled();
    for (size_t i = 0; i < errorInputs.size(); ++i) {
        if (!errorInputs[i].has_value()) continue;
        bytes = checkedLogicalByteAdd(bytes, errorInputs[i]->getArraySizeInBytes(), "InstanceNorm backward");
        if (i < featureInputs.size() && featureInputs[i].has_value()) {
            bytes = checkedLogicalByteAdd(bytes, featureInputs[i]->getArraySizeInBytes(), "InstanceNorm backward");
        }
        bytes = checkedLogicalByteAdd(bytes, weightsBytes, "InstanceNorm backward");
        if (i < errorOutputs.size() && errorOutputs[i].has_value()) {
            bytes = checkedLogicalByteAdd(bytes, errorOutputs[i]->getArraySizeInBytes(), "InstanceNorm backward");
        }
        if (weightsTraining) bytes = checkedLogicalByteAdd(bytes, weightsBytes, "InstanceNorm backward");
        if (biasesTraining) bytes = checkedLogicalByteAdd(bytes, biasesBytes, "InstanceNorm backward");
    }
    return bytes;
}

void InstanceNorm::compileImpl() {
    TrainableLayer::compileImpl();

    THOR_THROW_IF_FALSE(!featureInputs.empty());
    THOR_THROW_IF_FALSE(!featureOutputs.empty());
    THOR_THROW_IF_FALSE(featureInputs.size() == featureOutputs.size());

    optional<Tensor> maybeInput = getFirstPresentTensor(featureInputs);
    THOR_THROW_IF_FALSE(maybeInput.has_value());
    const Tensor& input = maybeInput.value();

    placement = input.getPlacement();
    THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::GPU);
    ensureNoDeviceCrossing(placement);

    validateConfiguredInput(input);
    const vector<uint64_t> inputDims = input.getDimensions();
    batchSize = inputDims[0];
    spatialElementCount = computeSpatialElementCount(input);

    attachGradientUpdateStream();

    for (const auto& parameter : parameters) {
        if (!parameter->isStorageInitialized()) {
            parameter->compileStorage(input);
            parameter->compileInitializer(getFanIn(), getFanOut());
        }
        if (parameter->isTrainable()) {
            parameter->compileOptimizer(gradientUpdateStream, isInferenceOnly());
        }
    }

    weights = getParameter("weights")->getStorage().value();
    biases = getParameter("biases")->getStorage().value();
    THOR_THROW_IF_FALSE(weights.getDataType() == parameterDataType);
    THOR_THROW_IF_FALSE(biases.getDataType() == parameterDataType);
    THOR_THROW_IF_FALSE(weights.getTotalNumElements() == channelCount);
    THOR_THROW_IF_FALSE(biases.getTotalNumElements() == channelCount);
    THOR_THROW_IF_FALSE(weights.getPlacement() == placement);
    THOR_THROW_IF_FALSE(biases.getPlacement() == placement);

    saveMean.clear();
    saveInvVariance.clear();
    scratchDScale.clear();
    scratchDBias.clear();
    scratchErrorOutput.reset();
    backwardCompletionEvents.clear();
    backwardCompletionEvents.resize(featureInputs.size());
    forwardPlans.clear();
    backwardPlans.clear();
    forwardWorkspaces.clear();
    backwardWorkspaces.clear();

    saveMean.reserve(featureInputs.size());
    saveInvVariance.reserve(featureInputs.size());
    scratchDScale.reserve(featureInputs.size());
    scratchDBias.reserve(featureInputs.size());
    forwardPlans.reserve(featureInputs.size());
    backwardPlans.reserve(featureInputs.size());
    forwardWorkspaces.reserve(featureInputs.size());
    backwardWorkspaces.reserve(featureInputs.size());

    for (uint32_t i = 0; i < featureInputs.size(); ++i) {
        if (featureInputs[i].has_value()) {
            const Tensor& in = featureInputs[i].value();
            validateConfiguredInput(in);
            if (in.getDimensions() != inputDims) {
                throw runtime_error("InstanceNorm all feature inputs must have the same dimensions.");
            }
        }
        saveMean.emplace_back(placement, TensorDescriptor(DataType::FP32, {batchSize, channelCount}));
        saveInvVariance.emplace_back(placement, TensorDescriptor(DataType::FP32, {batchSize, channelCount}));
        scratchDScale.emplace_back(weights.clone());
        scratchDBias.emplace_back(biases.clone());
        if (errorInputs.size() > i && errorInputs[i].has_value() && (errorOutputs.size() <= i || !errorOutputs[i].has_value())) {
            THOR_THROW_IF_FALSE(featureInputs[i].has_value());
            if (!scratchErrorOutput.has_value()) {
                scratchErrorOutput = featureInputs[i].value().clone();
            }
        }

        optional<CudnnInstanceNormExecutablePlan> forwardPlan = nullopt;
        optional<CudnnInstanceNormExecutablePlan> backwardPlan = nullopt;
        StageScratch forwardWorkspace;
        StageScratch backwardWorkspace;
        if (featureInputs[i].has_value() && featureOutputs[i].has_value()) {
            const Tensor& in = featureInputs[i].value();
            const Tensor& out = featureOutputs[i].value();

            CudnnInstanceNormDescriptor forwardDescriptor;
            forwardDescriptor.batchSize = in.getDimensions()[0];
            forwardDescriptor.channelCount = channelCount;
            forwardDescriptor.spatialElementCount = computeSpatialElementCount(in);
            forwardDescriptor.inputDataType = in.getDataType();
            forwardDescriptor.outputDataType = out.getDataType();
            forwardDescriptor.parameterDataType = parameterDataType;
            forwardDescriptor.computeDataType = DataType::FP32;
            forwardDescriptor.epsilon = static_cast<float>(epsilon);
            forwardDescriptor.training = !isInferenceOnly();
            forwardPlan.emplace(CudnnInstanceNorm::instance().prepareForward(forwardDescriptor, streams[i]));
            forwardWorkspace = allocateInstanceNormWorkspace(streams[i], forwardPlan->workspaceBytes());

            if (!isInferenceOnly() && errorInputs.size() > i && errorInputs[i].has_value()) {
                CudnnInstanceNormDescriptor backwardDescriptor = forwardDescriptor;
                backwardDescriptor.outputDataType = errorInputs[i].value().getDataType();
                backwardDescriptor.training = true;
                backwardPlan.emplace(CudnnInstanceNorm::instance().prepareBackward(backwardDescriptor, streams[i]));
                // Backward runs on the gradient-update stream when the parameters train (see backward()).
                backwardWorkspace = allocateInstanceNormWorkspace(gradientUpdateStream.has_value() ? gradientUpdateStream.value() : streams[i], backwardPlan->workspaceBytes());
            }
        }
        forwardPlans.emplace_back(std::move(forwardPlan));
        backwardPlans.emplace_back(std::move(backwardPlan));
        forwardWorkspaces.emplace_back(std::move(forwardWorkspace));
        backwardWorkspaces.emplace_back(std::move(backwardWorkspace));
    }
}

void InstanceNorm::cleanup() {
    saveMean.clear();
    saveInvVariance.clear();
    scratchDScale.clear();
    scratchDBias.clear();
    scratchErrorOutput.reset();
    backwardCompletionEvents.clear();
    forwardPlans.clear();
    backwardPlans.clear();
    forwardWorkspaces.clear();
    backwardWorkspaces.clear();
    TrainableLayer::cleanup();
}

void InstanceNorm::computeFeatureOut(uint32_t connectionNumber) {
    THOR_THROW_IF_FALSE(featureInputs[connectionNumber].has_value());
    THOR_THROW_IF_FALSE(featureOutputs[connectionNumber].has_value());
    Tensor input = featureInputs[connectionNumber].value();
    Tensor output = featureOutputs[connectionNumber].value();

    validateConfiguredInput(input);
    THOR_THROW_IF_FALSE(output.getDescriptor() == input.getDescriptor());
    THOR_THROW_IF_FALSE(output.getPlacement() == input.getPlacement());

    CudnnInstanceNormForwardArgs args;
    args.x = input;
    args.scale = weights;
    args.bias = biases;
    args.y = output;
    if (!isInferenceOnly()) {
        args.mean = saveMean[connectionNumber];
        args.invVariance = saveInvVariance[connectionNumber];
    }

    THOR_THROW_IF_FALSE(connectionNumber < forwardPlans.size());
    THOR_THROW_IF_FALSE(forwardPlans[connectionNumber].has_value());
    THOR_THROW_IF_FALSE(connectionNumber < forwardWorkspaces.size());
    std::optional<Tensor> workspace = forwardWorkspaces[connectionNumber].tensorFor(streams[connectionNumber], "InstanceNorm forward");
    CudnnInstanceNorm::instance().forward(
        forwardPlans[connectionNumber].value(), args, workspace, streams[connectionNumber]);
}

optional<detail::ProducerCompletionEvent> InstanceNorm::computeErrorOutAccumulateWeightsGradienFused(uint32_t connectionNumber,
                                                                           bool clearWeightsGradientFirstIfFused) {
    if (!errorInputs[connectionNumber].has_value() || isInferenceOnly())
        return nullopt;

    THOR_THROW_IF_FALSE(featureInputs[connectionNumber].has_value());
    THOR_THROW_IF_FALSE(connectionNumber < scratchDScale.size());
    THOR_THROW_IF_FALSE(connectionNumber < scratchDBias.size());

    auto weightsParameter = getParameter("weights");
    auto biasesParameter = getParameter("biases");
    const bool needInputGradient = errorOutputs.size() > connectionNumber && errorOutputs[connectionNumber].has_value();
    const bool needWeightsGradient = weightsParameter->isTrainingEnabled();
    const bool needBiasesGradient = biasesParameter->isTrainingEnabled();
    if (!needInputGradient && !needWeightsGradient && !needBiasesGradient)
        return nullopt;

    optional<Tensor> weightsGradient = nullopt;
    optional<Tensor> biasesGradient = nullopt;
    if (needWeightsGradient) {
        THOR_THROW_IF_FALSE(weightsParameter->hasOptimizer());
        shared_ptr<Optimizer> optimizer = weightsParameter->getOptimizer();
        THOR_THROW_IF_FALSE(optimizer != nullptr);
        weightsGradient = optimizer->getWeightsGradient();
        THOR_THROW_IF_FALSE(weightsGradient.has_value());
    }
    if (needBiasesGradient) {
        THOR_THROW_IF_FALSE(biasesParameter->hasOptimizer());
        shared_ptr<Optimizer> optimizer = biasesParameter->getOptimizer();
        THOR_THROW_IF_FALSE(optimizer != nullptr);
        biasesGradient = optimizer->getWeightsGradient();
        THOR_THROW_IF_FALSE(biasesGradient.has_value());
    }

    optional<Tensor> errorOut = needInputGradient ? errorOutputs[connectionNumber] : scratchErrorOutput;
    THOR_THROW_IF_FALSE(errorOut.has_value());

    Tensor dscaleOutput = needWeightsGradient && clearWeightsGradientFirstIfFused
                              ? weightsGradient.value()
                              : scratchDScale[connectionNumber];
    Tensor dbiasOutput = needBiasesGradient && clearWeightsGradientFirstIfFused
                             ? biasesGradient.value()
                             : scratchDBias[connectionNumber];

    Stream executionStream = streams[connectionNumber];
    if (needWeightsGradient || needBiasesGradient) {
        THOR_THROW_IF_FALSE(gradientUpdateStream.has_value());
        executionStream = gradientUpdateStream.value();
    }

    const Tensor& input = featureInputs[connectionNumber].value();
    CudnnInstanceNormBackwardArgs args;
    args.dy = errorInputs[connectionNumber].value();
    args.x = input;
    args.scale = weights;
    args.mean = saveMean[connectionNumber];
    args.invVariance = saveInvVariance[connectionNumber];
    args.dx = errorOut.value();
    args.dscale = dscaleOutput;
    args.dbias = dbiasOutput;

    THOR_THROW_IF_FALSE(connectionNumber < backwardPlans.size());
    THOR_THROW_IF_FALSE(backwardPlans[connectionNumber].has_value());
    THOR_THROW_IF_FALSE(connectionNumber < backwardWorkspaces.size());
    std::optional<Tensor> workspace = backwardWorkspaces[connectionNumber].tensorFor(executionStream, "InstanceNorm backward");
    CudnnInstanceNorm::instance().backward(
        backwardPlans[connectionNumber].value(), args, workspace, executionStream);

    if (needWeightsGradient && !clearWeightsGradientFirstIfFused) {
        launchAccumulateBatchNormGradientFp32(weightsGradient->getMemPtr<float>(),
                                             scratchDScale[connectionNumber].getMemPtr<float>(),
                                             channelCount,
                                             executionStream);
    }
    if (needBiasesGradient && !clearWeightsGradientFirstIfFused) {
        launchAccumulateBatchNormGradientFp32(biasesGradient->getMemPtr<float>(),
                                             scratchDBias[connectionNumber].getMemPtr<float>(),
                                             channelCount,
                                             executionStream);
    }

    THOR_THROW_IF_FALSE(connectionNumber < backwardCompletionEvents.size());
    executionStream.putEvent(backwardCompletionEvents[connectionNumber]);
    return detail::ProducerCompletionEvent{
        executionStream.getId(), backwardCompletionEvents[connectionNumber]};
}

void InstanceNorm::accumulateWeightsGradient(uint32_t connectionNumber, bool clearGradientFirst) {
    (void)connectionNumber;
    (void)clearGradientFirst;
    // No-op: cuDNN Frontend InstanceNorm backward produces dx, dscale, and dbias together.
}

}  // namespace ThorImplementation
