#include "DeepLearning/Implementation/Layers/NeuralNetwork/GroupNorm.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"

#include "DeepLearning/Implementation/Initializers/ConstantInitializer.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormFrontendHelpers.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

using namespace std;

namespace ThorImplementation {
namespace {

bool isGroupNormIoDataType(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
            return true;
        default:
            return false;
    }
}

string dtypeName(DataType dtype) { return TensorDescriptor::getElementTypeName(dtype); }

class GroupNormParameter final : public PhysicalParameter {
   public:
    GroupNormParameter(string name, uint64_t channelCount, DataType dtype, bool trainable)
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
        throw runtime_error("GroupNorm epsilon must be > 0.");
    }
}

// The kernels read nothing from the workspace after a call, so it is a lease on the stream the call runs on: every
// stage and layer launched on that stream shares one buffer (StageScratch).
StageScratch allocateGroupNormWorkspace(const Stream& stream, uint64_t requiredBytes) {
    return StageScratch::leased(stream, requiredBytes, "groupnorm_physical");
}

shared_ptr<PhysicalParameter> makeDefaultParameter(const string& name,
                                                   uint64_t channelCount,
                                                   DataType dtype,
                                                   bool trainable,
                                                   float initialValue) {
    auto parameter = make_shared<GroupNormParameter>(name, channelCount, dtype, trainable);
    shared_ptr<Initializer> initializer = make_shared<ConstantInitializer>(initialValue);
    parameter->setInitializer(optional<shared_ptr<Initializer>>(initializer));
    return parameter;
}

}  // namespace

GroupNorm::GroupNorm(const TensorPlacement& placement,
                     bool inferenceOnly,
                     uint64_t channelCount,
                     uint64_t groupCount,
                     optional<double> epsilon,
                     optional<DataType> parameterDataType,
                     vector<shared_ptr<PhysicalParameter>> physicalParameters,
                     int64_t stampedId)
    : TrainableLayer(placement, inferenceOnly, stampedId),
      channelCount(checkedChannelCount(channelCount)),
      groupCount(checkedGroupCount(groupCount, channelCount)),
      epsilon(epsilon.has_value() ? epsilon.value() : 1.0e-5),
      parameterDataType(parameterDataType.has_value() ? parameterDataType.value() : DataType::FP32) {
    validateEpsilon(this->epsilon);
    if (this->parameterDataType != DataType::FP32) {
        throw runtime_error("GroupNorm requires fp32 scale/bias parameters; got " +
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

GroupNorm::~GroupNorm() { cleanup(); }

void GroupNorm::setEpsilon(double value) {
    validateEpsilon(value);
    epsilon = value;
}

uint64_t GroupNorm::checkedChannelCount(uint64_t channelCount) {
    if (channelCount == 0) {
        throw runtime_error("GroupNorm channel count must be non-zero.");
    }
    return channelCount;
}

uint64_t GroupNorm::checkedGroupCount(uint64_t groupCount, uint64_t channelCount) {
    if (groupCount == 0 || groupCount > channelCount || channelCount % groupCount != 0) {
        throw runtime_error("GroupNorm group count must be 1 to the channel count and divide it; got " + to_string(groupCount) + " groups of " +
                            to_string(channelCount) + " channels.");
    }
    return groupCount;
}

void GroupNorm::validateConfiguredInput(const Tensor& input) const {
    const vector<uint64_t> dims = input.getDimensions();
    if (dims.size() < 2) {
        throw runtime_error("GroupNorm input must have physical dimensions [N, spatial..., C].");
    }
    if (!isGroupNormIoDataType(input.getDataType())) {
        throw runtime_error("GroupNorm supports fp16, bf16, and fp32 inputs; got " + dtypeName(input.getDataType()) + ".");
    }
    if (dims[0] == 0) {
        throw runtime_error("GroupNorm batch dimension must be non-zero.");
    }
    if (dims.back() != channelCount) {
        throw runtime_error("GroupNorm input channel dimension does not match configured channel count.");
    }
    (void)computeSpatialElementCount(input);
}

// The positions of a sample: the product of the spatial dimensions (1 for [N, C]).
uint64_t GroupNorm::computeSpatialElementCount(const Tensor& input) const {
    const vector<uint64_t> dims = input.getDimensions();
    if (dims.size() < 2) {
        throw runtime_error("GroupNorm input must have physical dimensions [N, spatial..., C].");
    }
    uint64_t spatial = 1;
    for (size_t i = 1; i + 1 < dims.size(); ++i) {
        if (dims[i] == 0) {
            throw runtime_error("GroupNorm spatial dimensions must be non-zero.");
        }
        if (spatial > numeric_limits<uint64_t>::max() / dims[i]) {
            throw runtime_error("GroupNorm spatial element count overflows uint64_t.");
        }
        spatial *= dims[i];
    }
    return spatial;
}

optional<Tensor> GroupNorm::createFeatureOutputTensor() {
    optional<Tensor> maybeInput = getFirstPresentTensor(featureInputs);
    THOR_THROW_IF_FALSE(maybeInput.has_value());
    return maybeInput.value().clone();
}

optional<Tensor> GroupNorm::createErrorOutputTensor(bool backPropagateError, uint32_t connectionNumber) {
    if (backPropagateError && !isInferenceOnly()) {
        THOR_THROW_IF_FALSE(featureInputs.size() > connectionNumber);
        THOR_THROW_IF_FALSE(featureInputs[connectionNumber].has_value());
        return featureInputs[connectionNumber].value().clone();
    }
    return nullopt;
}

uint64_t GroupNorm::flopCountForward() {
    optional<Tensor> maybeInput = getFirstPresentTensor(featureInputs);
    if (!maybeInput.has_value())
        return 0;
    return maybeInput.value().getTotalNumElements() * 8;
}

uint64_t GroupNorm::flopCountBackward() {
    optional<Tensor> maybeInput = getFirstPresentTensor(featureInputs);
    if (!maybeInput.has_value())
        return 0;
    return maybeInput.value().getTotalNumElements() * 16;
}

uint64_t GroupNorm::logicalByteCountForward() {
    uint64_t bytes = 0;
    const uint64_t weightsBytes = weights.getArraySizeInBytes();
    const uint64_t biasesBytes = biases.getArraySizeInBytes();
    for (size_t i = 0; i < featureInputs.size(); ++i) {
        if (!featureInputs[i].has_value()) continue;
        bytes = checkedLogicalByteAdd(bytes, featureInputs[i]->getArraySizeInBytes(), "GroupNorm forward");
        bytes = checkedLogicalByteAdd(bytes, weightsBytes, "GroupNorm forward");
        bytes = checkedLogicalByteAdd(bytes, biasesBytes, "GroupNorm forward");
        if (i < featureOutputs.size() && featureOutputs[i].has_value()) {
            bytes = checkedLogicalByteAdd(bytes, featureOutputs[i]->getArraySizeInBytes(), "GroupNorm forward");
        }
    }
    return bytes;
}

uint64_t GroupNorm::logicalByteCountBackward() {
    uint64_t bytes = 0;
    const uint64_t weightsBytes = weights.getArraySizeInBytes();
    const uint64_t biasesBytes = biases.getArraySizeInBytes();
    const bool weightsTraining = hasParameter("weights") && getParameter("weights")->isTrainingEnabled();
    const bool biasesTraining = hasParameter("biases") && getParameter("biases")->isTrainingEnabled();
    for (size_t i = 0; i < errorInputs.size(); ++i) {
        if (!errorInputs[i].has_value()) continue;
        bytes = checkedLogicalByteAdd(bytes, errorInputs[i]->getArraySizeInBytes(), "GroupNorm backward");
        if (i < featureInputs.size() && featureInputs[i].has_value()) {
            bytes = checkedLogicalByteAdd(bytes, featureInputs[i]->getArraySizeInBytes(), "GroupNorm backward");
        }
        bytes = checkedLogicalByteAdd(bytes, weightsBytes, "GroupNorm backward");
        if (i < errorOutputs.size() && errorOutputs[i].has_value()) {
            bytes = checkedLogicalByteAdd(bytes, errorOutputs[i]->getArraySizeInBytes(), "GroupNorm backward");
        }
        if (weightsTraining) bytes = checkedLogicalByteAdd(bytes, weightsBytes, "GroupNorm backward");
        if (biasesTraining) bytes = checkedLogicalByteAdd(bytes, biasesBytes, "GroupNorm backward");
    }
    return bytes;
}

void GroupNorm::compileImpl() {
    TrainableLayer::compileImpl();
    normCompiled();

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
    kernelPlans.clear();
    forwardWorkspaces.clear();
    backwardWorkspaces.clear();

    saveMean.reserve(featureInputs.size());
    saveInvVariance.reserve(featureInputs.size());
    scratchDScale.reserve(featureInputs.size());
    scratchDBias.reserve(featureInputs.size());
    kernelPlans.reserve(featureInputs.size());
    forwardWorkspaces.reserve(featureInputs.size());
    backwardWorkspaces.reserve(featureInputs.size());

    for (uint32_t i = 0; i < featureInputs.size(); ++i) {
        if (featureInputs[i].has_value()) {
            const Tensor& in = featureInputs[i].value();
            validateConfiguredInput(in);
            if (in.getDimensions() != inputDims) {
                throw runtime_error("GroupNorm all feature inputs must have the same dimensions.");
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

        optional<BatchNormKernelPlan> plan = nullopt;
        StageScratch forwardWorkspace;
        StageScratch backwardWorkspace;
        if (featureInputs[i].has_value() && featureOutputs[i].has_value()) {
            const Tensor& in = featureInputs[i].value();
            // One type in and out (the output and the gradients are the input's clones). The packet form takes 16-byte
            // aligned tensors.
            bool aligned = in.isAligned(16) && featureOutputs[i].value().isAligned(16);
            THOR_THROW_IF_FALSE(featureOutputs[i].value().getDataType() == in.getDataType());
            if (errorInputs.size() > i && errorInputs[i].has_value()) {
                THOR_THROW_IF_FALSE(errorInputs[i].value().getDataType() == in.getDataType());
                aligned = aligned && errorInputs[i].value().isAligned(16);
            }
            if (errorOutputs.size() > i && errorOutputs[i].has_value())
                aligned = aligned && errorOutputs[i].value().isAligned(16);
            {
                ScopedGpu scopedGpu(streams[i].getGpuNum());
                plan = planGroupNormKernels(in.getDataType(), in.getDimensions()[0], computeSpatialElementCount(in), channelCount, groupCount,
                                            streams[i].getGpuNum(), aligned);
            }
            const bool backward = !isInferenceOnly() && errorInputs.size() > i && errorInputs[i].has_value();
            prepareBatchNormKernels(plan.value(), {.statistics = true, .backward = backward});
            forwardWorkspace = allocateGroupNormWorkspace(streams[i], plan->workspaceBytes);
            if (backward) {
                // Backward runs on the gradient-update stream when the parameters train (see backward()).
                backwardWorkspace = allocateGroupNormWorkspace(gradientUpdateStream.has_value() ? gradientUpdateStream.value() : streams[i],
                                                                  plan->workspaceBytes);
            }
        }
        kernelPlans.emplace_back(std::move(plan));
        forwardWorkspaces.emplace_back(std::move(forwardWorkspace));
        backwardWorkspaces.emplace_back(std::move(backwardWorkspace));
    }
}

void GroupNorm::cleanup() {
    saveMean.clear();
    saveInvVariance.clear();
    scratchDScale.clear();
    scratchDBias.clear();
    scratchErrorOutput.reset();
    backwardCompletionEvents.clear();
    kernelPlans.clear();
    forwardWorkspaces.clear();
    backwardWorkspaces.clear();
    TrainableLayer::cleanup();
}

void GroupNorm::computeFeatureOut(uint32_t connectionNumber) {
    THOR_THROW_IF_FALSE(featureInputs[connectionNumber].has_value());
    THOR_THROW_IF_FALSE(featureOutputs[connectionNumber].has_value());
    Tensor input = featureInputs[connectionNumber].value();
    Tensor output = featureOutputs[connectionNumber].value();

    validateConfiguredInput(input);
    THOR_THROW_IF_FALSE(output.getDescriptor() == input.getDescriptor());
    THOR_THROW_IF_FALSE(output.getPlacement() == input.getPlacement());

    THOR_THROW_IF_FALSE(connectionNumber < kernelPlans.size());
    THOR_THROW_IF_FALSE(kernelPlans[connectionNumber].has_value());
    THOR_THROW_IF_FALSE(connectionNumber < forwardWorkspaces.size());
    // Each sample's own statistics (a group's), training and inference alike; the backward reads the saved ones.
    std::optional<Tensor> workspace = forwardWorkspaces[connectionNumber].tensorFor(streams[connectionNumber], "GroupNorm forward");
    THOR_THROW_IF_FALSE(workspace.has_value());
    const BatchNormKernelPlan& plan = kernelPlans[connectionNumber].value();
    Stream stream = streams[connectionNumber];
    const bool summed = sumsAreFused(forwardPass);
    if (summed) launchFusedSums(forwardPass, stream);
    launchBatchNormSampleStatistics(plan, input, weights, biases, saveMean[connectionNumber], saveInvVariance[connectionNumber], epsilon,
                                    workspace.value(), stream, summed);
    if (applyIsFused(forwardPass)) {
        launchFusedApply(forwardPass, stream);
    } else {
        launchBatchNormApply(plan, input, output, workspace.value(), stream);
    }
}

void GroupNorm::forward(optional<Tensor> featureInput, bool isValidation, uint32_t batchSize) {
    forwardPass = isInferenceOnly() || isValidation ? LayerPass::Evaluation : LayerPass::Training;
    TrainableLayer::forward(featureInput, isValidation, batchSize);
}

optional<FusableNormApply::NormInPass> GroupNorm::normIn(LayerPass pass) const {
    if (kernelPlans.size() != 1 || !kernelPlans[0].has_value())
        return nullopt;
    const Tensor x = featureInputs[0].value();
    NormInPass norm{.plan = &kernelPlans[0].value(), .rows = {x}, .read_before = {weights, biases}};
    if (pass == LayerPass::Backward) {
        if (isInferenceOnly() || !errorInputs.at(0).has_value() || !errorOutputs.at(0).has_value())
            return nullopt;
        norm.rows.push_back(errorInputs[0].value());
        norm.result = errorOutputs[0].value();
        norm.read_before.insert(norm.read_before.end(), {saveMean.at(0), saveInvVariance.at(0)});
        norm.read_by_sums = norm.read_before;
        norm.written_before = {scratchDScale.at(0), scratchDBias.at(0)};
        norm.workspace = backwardWorkspaces.at(0);
        norm.stream = gradientUpdateStream.has_value() ? gradientUpdateStream.value() : streams.at(0);
        norm.next = previousLayers.at(0);
        return norm;
    }
    norm.result = featureOutputs[0].value();
    norm.written_before = {saveMean.at(0), saveInvVariance.at(0)};
    norm.workspace = forwardWorkspaces.at(0);
    norm.stream = streams.at(0);
    norm.next = nextLayers.at(0);
    return norm;
}

void GroupNorm::replaceErrorInput(optional<Tensor> oldErrorInput, optional<Tensor> newErrorInput) {
    TrainableLayer::replaceErrorInput(oldErrorInput, newErrorInput);
    normGradientsChanged();
}

optional<detail::ProducerCompletionEvent> GroupNorm::computeErrorOutAccumulateWeightsGradienFused(uint32_t connectionNumber,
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

    THOR_THROW_IF_FALSE(connectionNumber < kernelPlans.size());
    THOR_THROW_IF_FALSE(kernelPlans[connectionNumber].has_value());
    THOR_THROW_IF_FALSE(connectionNumber < backwardWorkspaces.size());
    std::optional<Tensor> workspace = backwardWorkspaces[connectionNumber].tensorFor(executionStream, "GroupNorm backward");
    THOR_THROW_IF_FALSE(workspace.has_value());
    // dscale and dbias are written (the sums over the samples); without an input gradient no pass writes a dx. Nor where that is a
    // fused kernel's, launched after the rest.
    const bool fused = applyIsFused(LayerPass::Backward);
    const bool summed = sumsAreFused(LayerPass::Backward);
    if (summed) launchFusedSums(LayerPass::Backward, executionStream);
    launchBatchNormBackward(kernelPlans[connectionNumber].value(),
                            featureInputs[connectionNumber].value(),
                            errorInputs[connectionNumber].value(),
                            needInputGradient && !fused ? errorOut : std::nullopt,
                            weights,
                            biases,
                            saveMean[connectionNumber],
                            saveInvVariance[connectionNumber],
                            dscaleOutput,
                            dbiasOutput,
                            workspace.value(),
                            executionStream,
                            summed);
    if (fused)
        launchFusedApply(LayerPass::Backward, executionStream);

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

void GroupNorm::accumulateWeightsGradient(uint32_t connectionNumber, bool clearGradientFirst) {
    (void)connectionNumber;
    (void)clearGradientFirst;
    // No-op: the backward produces dx, dscale, and dbias together.
}

}  // namespace ThorImplementation
