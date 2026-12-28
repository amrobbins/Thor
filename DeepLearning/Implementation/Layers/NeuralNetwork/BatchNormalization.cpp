#include "DeepLearning/Implementation/Layers/NeuralNetwork/BatchNormalization.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/BatchNormFold.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormalizationInferenceBackward.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormFrontendHelpers.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/BatchNormEpilogueKernels.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace std;

namespace ThorImplementation {

namespace {

class BNParameter final : public PhysicalParameter {
   public:
    BNParameter(const string& name, const std::optional<DataType>& storageDataType, bool trainable)
        : PhysicalParameter(name, trainable), storageDataType(storageDataType) {}

    void createStorage(const StorageContext& context) override {
        const Tensor& inputTensor = context.getFeatureInput();
        THOR_THROW_IF_FALSE(inputTensor.getDimensions().size() >= 2 && inputTensor.getDimensions().size() <= 5);
        const uint64_t channels = inputTensor.getDimensions().back();  // channels-last
        DataType resolvedDataType;
        if (storageDataType.has_value())
            resolvedDataType = storageDataType.value();
        else
            resolvedDataType = inputTensor.getDataType();

        storage = Tensor(inputTensor.getPlacement(), TensorDescriptor(resolvedDataType, {channels}));
    }

   private:
    const std::optional<DataType> storageDataType;
};

// BatchNormalization's tensors are channels-last: [N, C], [N, W, C], [N, H, W, C] or [N, D, H, W, C], each channel
// normalized over every other axis (the rows of Thor's batch normalization kernels).
static void requireChannelsLastRank(const Tensor& tensor) {
    const size_t rank = tensor.getDimensions().size();
    if (rank < 2 || rank > 5) {
        throw std::runtime_error(
            "BatchNormalization requires rank-2 [N, C], rank-3 [N, W, C], rank-4 [N, H, W, C], or rank-5 [N, D, H, W, C] input tensors.");
    }
}

static void validateBatchNormIoTensors(const Tensor& input, const Tensor& output) {
    if (input.getDimensions() != output.getDimensions()) {
        throw std::runtime_error("BatchNormalization input and output dimensions must match.");
    }
    if (input.getDataType() != output.getDataType()) {
        throw std::runtime_error("BatchNormalization input and output dtypes must match.");
    }
    requireChannelsLastRank(input);
}

static void validateRunningAverageFactor(double exponentialRunningAverageFactor) {
    if (exponentialRunningAverageFactor <= 0.0 || exponentialRunningAverageFactor > 1.0) {
        throw std::runtime_error("BatchNormalization exponential running average factor must be in the interval (0, 1].");
    }
}

static double computeEffectiveRunningAverageFactor(uint64_t itemsObserved, double exponentialRunningAverageFactor) {
    validateRunningAverageFactor(exponentialRunningAverageFactor);

    // cuDNN's exponentialAverageFactor is the new-batch weight in:
    //   running = running * (1 - factor) + batch_stat * factor
    // Use the exact cumulative moving-average factor while it is larger than the configured EMA floor, then keep the configured
    // factor once EMA would adapt faster than 1/N. This gives unbiased early running statistics without changing the steady-state EMA.
    if (itemsObserved == 0) {
        return 1.0;
    }
    return std::max(1.0 / static_cast<double>(itemsObserved), exponentialRunningAverageFactor);
}

}  // namespace

BatchNormalization::BatchNormalization(const TensorPlacement& placement,
                                       bool inferenceOnly,
                                       uint64_t numItemsObserved,
                                       std::optional<double> exponentialRunningAverageFactor,
                                       std::optional<double> epsilon,
                                       std::optional<DataType> storageDataType,
                                       vector<shared_ptr<PhysicalParameter>> physicalParameters,
                                       int64_t stampedId,
                                       std::optional<Expression> activation)
    : TrainableLayer(placement, inferenceOnly, stampedId),
      exponentialRunningAverageFactor(exponentialRunningAverageFactor.has_value() ? exponentialRunningAverageFactor.value() : 0.05),
      epsilon(epsilon.has_value() ? epsilon.value() : 0.0001),
      activation(std::move(activation)) {
    if (this->activation.has_value() && !batchNormKernelsTakeEpilogue(this->activation.value()))
        throw std::invalid_argument(
            "BatchNormalization's activation must be pointwise in the normalized value, with a derivative the kernels can compute "
            "(an expression of the input z alone).");
    for (const auto& parameter : physicalParameters) {
        THOR_THROW_IF_FALSE(parameter != nullptr);
        addParameter(parameter);
    }

    if (!hasParameter("weights"))
        addParameter(make_shared<BNParameter>("weights", DataType::FP32, true));
    if (!hasParameter("biases"))
        addParameter(make_shared<BNParameter>("biases", DataType::FP32, true));
    if (!hasParameter("running_mean"))
        addParameter(make_shared<BNParameter>("running_mean", DataType::FP32, false));
    if (!hasParameter("running_variance"))
        addParameter(make_shared<BNParameter>("running_variance", DataType::FP32, false));

    itemsObserved = numItemsObserved;
}

BatchNormalization::~BatchNormalization() { cleanup(); }

void BatchNormalization::foldInto(std::shared_ptr<BatchNormFold> fold) {
    THOR_THROW_IF_FALSE(fold != nullptr);
    if (!isInferenceOnly()) {
        throw std::runtime_error("BatchNormalization: only an inference-only layer folds into a convolution (training normalizes by the "
                                 "batch's statistics).");
    }
    if (isCompiled() || !featureInputs.empty() || this->fold != nullptr) {
        throw std::runtime_error("BatchNormalization: foldInto is called once, before the layer connects.");
    }
    fold->setNormalization(getParameter("weights"), getParameter("biases"), getParameter("running_mean"), getParameter("running_variance"),
                           epsilon);
    this->fold = std::move(fold);
}

std::optional<Tensor> BatchNormalization::createFeatureOutputTensor() {
    std::optional<Tensor> maybeInput = getFirstPresentTensor(featureInputs);
    THOR_THROW_IF_FALSE(maybeInput.has_value());
    // Folded: the convolution's kernels have written this layer's output where its input is.
    if (isFolded())
        return maybeInput.value();
    return maybeInput.value().clone();
}

std::optional<Tensor> BatchNormalization::createErrorOutputTensor(bool backPropagateError, uint32_t connectionNumber) {
    if (backPropagateError && !isInferenceOnly()) {
        THOR_THROW_IF_FALSE(featureInputs.size() > connectionNumber);
        THOR_THROW_IF_FALSE(featureInputs[connectionNumber].has_value());
        return featureInputs[connectionNumber].value().clone();
    }
    return std::nullopt;
}

uint64_t BatchNormalization::flopCountForward() {
    std::optional<Tensor> maybeInput = getFirstPresentTensor(featureInputs);
    if (!maybeInput.has_value())
        return 0;
    if (isFolded())
        return 0;
    return maybeInput.value().getTotalNumElements() * 8;
}

uint64_t BatchNormalization::flopCountBackward() {
    std::optional<Tensor> maybeInput = getFirstPresentTensor(featureInputs);
    if (!maybeInput.has_value())
        return 0;
    return maybeInput.value().getTotalNumElements() * 16;
}

uint64_t BatchNormalization::logicalByteCountForward() {
    if (featureInputs.empty() || isFolded()) return 0;
    uint64_t bytes = 0;
    const uint64_t weightsBytes = weights.getArraySizeInBytes();
    const uint64_t biasesBytes = biases.getArraySizeInBytes();
    const uint64_t runningMeanBytes = resultRunningMean.getArraySizeInBytes();
    const uint64_t runningVarianceBytes = resultRunningVariance.getArraySizeInBytes();
    for (size_t i = 0; i < featureInputs.size(); ++i) {
        if (!featureInputs[i].has_value()) continue;
        bytes = checkedLogicalByteAdd(bytes, featureInputs[i]->getArraySizeInBytes(), "BatchNormalization forward");
        if (i < featureOutputs.size() && featureOutputs[i].has_value()) {
            bytes = checkedLogicalByteAdd(bytes, featureOutputs[i]->getArraySizeInBytes(), "BatchNormalization forward");
        }
        bytes = checkedLogicalByteAdd(bytes, weightsBytes, "BatchNormalization forward");
        bytes = checkedLogicalByteAdd(bytes, biasesBytes, "BatchNormalization forward");
        bytes = checkedLogicalByteAdd(bytes, runningMeanBytes, "BatchNormalization forward");
        bytes = checkedLogicalByteAdd(bytes, runningVarianceBytes, "BatchNormalization forward");
        const bool updatesRunningStatistics =
            i < forwardUsedTrainingStatistics.size() && forwardUsedTrainingStatistics[i];
        if (updatesRunningStatistics) {
            // Running statistics are model state, not backend workspace. A
            // training-statistics forward logically reads and updates them.
            bytes = checkedLogicalByteAdd(bytes, runningMeanBytes, "BatchNormalization forward");
            bytes = checkedLogicalByteAdd(bytes, runningVarianceBytes, "BatchNormalization forward");
        }
    }
    return bytes;
}

uint64_t BatchNormalization::logicalByteCountBackward() {
    uint64_t bytes = 0;
    const uint64_t weightsBytes = weights.getArraySizeInBytes();
    const uint64_t biasesBytes = biases.getArraySizeInBytes();
    const uint64_t runningVarianceBytes = resultRunningVariance.getArraySizeInBytes();
    const bool weightsTraining = hasParameter("weights") && getParameter("weights")->isTrainingEnabled();
    const bool biasesTraining = hasParameter("biases") && getParameter("biases")->isTrainingEnabled();
    for (size_t i = 0; i < errorInputs.size(); ++i) {
        if (!errorInputs[i].has_value()) continue;
        bytes = checkedLogicalByteAdd(bytes, errorInputs[i]->getArraySizeInBytes(), "BatchNormalization backward");
        if (i < featureInputs.size() && featureInputs[i].has_value()) {
            bytes = checkedLogicalByteAdd(bytes, featureInputs[i]->getArraySizeInBytes(), "BatchNormalization backward");
        }
        bytes = checkedLogicalByteAdd(bytes, weightsBytes, "BatchNormalization backward");
        if (i < errorOutputs.size() && errorOutputs[i].has_value()) {
            bytes = checkedLogicalByteAdd(bytes, errorOutputs[i]->getArraySizeInBytes(), "BatchNormalization backward");
        }
        const bool usedTrainingStatistics =
            i < forwardUsedTrainingStatistics.size() && forwardUsedTrainingStatistics[i];
        if (usedTrainingStatistics) {
            if (weightsTraining) bytes = checkedLogicalByteAdd(bytes, weightsBytes, "BatchNormalization backward");
            if (biasesTraining) bytes = checkedLogicalByteAdd(bytes, biasesBytes, "BatchNormalization backward");
        } else {
            // Frozen/partial-batch backward uses fixed running variance and does
            // not produce BatchNorm parameter gradients.
            bytes = checkedLogicalByteAdd(bytes, runningVarianceBytes, "BatchNormalization backward");
        }
    }
    return bytes;
}

// The smallest epsilon the layer takes (cuDNN's minimum, which the layer has always required).
static constexpr double kMinimumEpsilon = 1.0e-5;

void BatchNormalization::compileImpl() {
    TrainableLayer::compileImpl();
    normCompiled();

    THOR_THROW_IF_FALSE(!featureInputs.empty());
    THOR_THROW_IF_FALSE(!featureOutputs.empty());
    THOR_THROW_IF_FALSE(featureInputs.size() == featureOutputs.size());

    std::optional<Tensor> maybeInput = getFirstPresentTensor(featureInputs);
    THOR_THROW_IF_FALSE(maybeInput.has_value());
    const Tensor& input = maybeInput.value();

    placement = input.getPlacement();
    THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::GPU);
    ensureNoDeviceCrossing(placement);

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
    resultRunningMean = getParameter("running_mean")->getStorage().value();
    resultRunningVariance = getParameter("running_variance")->getStorage().value();
    THOR_THROW_IF_FALSE(weights.getDataType() == DataType::FP32);
    THOR_THROW_IF_FALSE(biases.getDataType() == DataType::FP32);
    THOR_THROW_IF_FALSE(resultRunningMean.getDataType() == DataType::FP32);
    THOR_THROW_IF_FALSE(resultRunningVariance.getDataType() == DataType::FP32);
    THOR_THROW_IF_FALSE(weights.getDimensions() == biases.getDimensions());
    THOR_THROW_IF_FALSE(weights.getDimensions() == resultRunningMean.getDimensions());
    THOR_THROW_IF_FALSE(weights.getDimensions() == resultRunningVariance.getDimensions());

    requireChannelsLastRank(input);
    const vector<uint64_t> inputDimensions = input.getDescriptor().getDimensions();
    batchSize = inputDimensions.front();
    numChannels = inputDimensions.back();

    if (isFolded()) {
        // The convolution in front gives this layer's output: no kernels, plans or workspaces here.
        if (featureInputs.size() != 1 || weights.getDimensions() != vector<uint64_t>{numChannels}) {
            throw std::runtime_error("BatchNormalization: a layer folded into a convolution has one connection, of the convolution's "
                                     "output channels.");
        }
        if (epsilon < kMinimumEpsilon) {
            throw std::runtime_error("BatchNormalization epsilon must be >= 1e-5.");
        }
        forwardUsedTrainingStatistics.assign(featureInputs.size(), false);
        kernelPlans.assign(featureInputs.size(), std::nullopt);
        epilogueKernels.assign(featureInputs.size(), nullptr);
        fold->normalizationCompiled();
        return;
    }

    if (!batchNormKernelsCover(input.getDataType(), numChannels)) {
        throw std::runtime_error("BatchNormalization supports FP32, FP16 and BF16 inputs of 1 to 2^24 channels; got " +
                                 TensorDescriptor::getElementTypeName(input.getDataType()) + " with " + std::to_string(numChannels) +
                                 " channels.");
    }
    if (epsilon < kMinimumEpsilon) {
        throw std::runtime_error("BatchNormalization epsilon must be >= 1e-5.");
    }

    resultSaveMean.clear();
    resultSaveInvVariance.clear();
    forwardUsedTrainingStatistics.assign(featureInputs.size(), false);
    scratchDScale.clear();
    scratchDBias.clear();
    backwardCompletionEvents.clear();
    backwardCompletionEvents.resize(featureInputs.size());
    forwardWorkspaces.clear();
    backwardWorkspaces.clear();
    kernelPlans.assign(featureInputs.size(), std::nullopt);
    epilogueKernels.assign(featureInputs.size(), nullptr);

    resultSaveMean.reserve(featureInputs.size());
    resultSaveInvVariance.reserve(featureInputs.size());
    scratchDScale.reserve(featureInputs.size());
    scratchDBias.reserve(featureInputs.size());
    for (unsigned int i = 0; i < featureInputs.size(); ++i) {
        resultSaveMean.push_back(weights.clone());
        resultSaveInvVariance.push_back(weights.clone());
        scratchDScale.push_back(weights.clone());
        scratchDBias.push_back(biases.clone());
        if (!featureInputs[i].has_value()) {
            forwardWorkspaces.emplace_back();
            backwardWorkspaces.emplace_back();
            continue;
        }
        // The plan, and a workspace for each call (partials and coefficients, nothing kept between calls) leased on the
        // stream the call runs on: the backward runs on the gradient-update stream when the parameters train (see
        // computeErrorOutAccumulateWeightsGradienFused; a workspace used on another stream gets a private buffer).
        kernelPlans[i] = planFor(i);
        const BatchNormKernelPlan& plan = kernelPlans[i].value();
        if (activation.has_value()) {
            // The activation's kernels for this connection's type and form; an inference-only layer has no backward.
            ScopedGpu scopedGpu(plan.gpuNum);
            epilogueKernels[i] = std::make_shared<const BatchNormEpilogueKernels>(activation.value(), plan.dtype, plan.form, plan.gpuNum,
                                                                                  !isInferenceOnly());
        }
        prepareBatchNormKernels(plan, {.statistics = !isInferenceOnly(), .runningStatistics = true, .backward = !isInferenceOnly(), .epilogue = activation.has_value(),
                                       .backwardMayFuse = ScopedKernelFusion::active()});
        const uint64_t workspaceBytes = plan.workspaceBytes;
        forwardWorkspaces.push_back(StageScratch::leased(streams[i], workspaceBytes, "batchnorm_physical", "forward"));
        if (isInferenceOnly()) {
            backwardWorkspaces.emplace_back();
        } else {
            backwardWorkspaces.push_back(StageScratch::leased(
                gradientUpdateStream.has_value() ? gradientUpdateStream.value() : streams[i], workspaceBytes, "batchnorm_physical", "backward"));
        }
    }

    validateRunningAverageFactor(exponentialRunningAverageFactor);
}

// The kernels' plan for a connection: their 16-byte packet form when every tensor a launch touches starts on a 16-byte
// boundary (and a row is a whole number of packets), their element form otherwise.
BatchNormKernelPlan BatchNormalization::planFor(uint32_t connectionNumber) const {
    const Tensor& x = featureInputs[connectionNumber].value();
    bool aligned = x.isAligned(16);
    if (connectionNumber < featureOutputs.size() && featureOutputs[connectionNumber].has_value())
        aligned = aligned && featureOutputs[connectionNumber].value().isAligned(16);
    if (connectionNumber < errorInputs.size() && errorInputs[connectionNumber].has_value())
        aligned = aligned && errorInputs[connectionNumber].value().isAligned(16);
    if (connectionNumber < errorOutputs.size() && errorOutputs[connectionNumber].has_value())
        aligned = aligned && errorOutputs[connectionNumber].value().isAligned(16);
    ScopedGpu scopedGpu(streams[connectionNumber].getGpuNum());
    return planBatchNormKernels(x.getDataType(), x.getTotalNumElements() / numChannels, numChannels, streams[connectionNumber].getGpuNum(),
                                aligned);
}

void BatchNormalization::forward(std::optional<Tensor> featureInput,
                                 bool isValidation,
                                 uint32_t validExampleCount) {
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(batchSize >= 1);
    const uint32_t resolvedValidExampleCount =
        validExampleCount == 0 ? batchSize : validExampleCount;
    THOR_THROW_IF_FALSE(resolvedValidExampleCount >= 1);
    THOR_THROW_IF_FALSE(resolvedValidExampleCount <= batchSize);

    uint32_t connectionNumber = 0;
    for (; connectionNumber < featureInputs.size(); ++connectionNumber) {
        if (featureInputs[connectionNumber].has_value() &&
            featureInputs[connectionNumber].value() == featureInput.value()) {
            break;
        }
    }
    THOR_THROW_IF_FALSE(connectionNumber < featureInputs.size());
    forwardUsedTrainingStatistics.at(connectionNumber) =
        !isInferenceOnly() && !isValidation &&
        resolvedValidExampleCount == batchSize;
    forwardPass = isInferenceOnly() || isValidation ? LayerPass::Evaluation : LayerPass::Training;

    TrainableLayer::forward(featureInput,
                            isValidation,
                            resolvedValidExampleCount);
}

void BatchNormalization::cleanup() {
    resultSaveMean.clear();
    resultSaveInvVariance.clear();
    forwardUsedTrainingStatistics.clear();
    scratchDScale.clear();
    scratchDBias.clear();
    backwardCompletionEvents.clear();
    forwardWorkspaces.clear();
    backwardWorkspaces.clear();
    kernelPlans.clear();
    epilogueKernels.clear();

    TrainableLayer::cleanup();
}

void BatchNormalization::runForward(std::optional<Tensor> inputTensor,
                                    std::optional<Tensor> outputTensor,
                                    Stream stream,
                                    unsigned int connectionNumber,
                                    Tensor weights,
                                    std::optional<Tensor> biases) {}

void BatchNormalization::computeFeatureOut(uint32_t connectionNumber) {
    // Folded: the convolution's kernels wrote the output, which is the input's tensor.
    if (isFolded())
        return;
    std::optional<Tensor> inputTensor = featureInputs[connectionNumber];
    std::optional<Tensor> outputTensor = featureOutputs[connectionNumber];
    Stream stream = streams[connectionNumber];
    THOR_THROW_IF_FALSE(inputTensor.has_value());
    THOR_THROW_IF_FALSE(outputTensor.has_value());
    validateBatchNormIoTensors(inputTensor.value(), outputTensor.value());

    THOR_THROW_IF_FALSE(connectionNumber < forwardUsedTrainingStatistics.size());
    const bool useTrainingStatistics =
        forwardUsedTrainingStatistics.at(connectionNumber);

    double effectiveRunningAverageFactor = exponentialRunningAverageFactor;
    if (useTrainingStatistics) {
        if (itemsObserved != UINT64_MAX) {
            itemsObserved += 1;
        }
        effectiveRunningAverageFactor = computeEffectiveRunningAverageFactor(
            itemsObserved,
            exponentialRunningAverageFactor);
    }

    THOR_THROW_IF_FALSE(connectionNumber < kernelPlans.size() && kernelPlans[connectionNumber].has_value());
    const BatchNormKernelPlan& plan = kernelPlans[connectionNumber].value();
    ScopedGpu scopedGpu(stream.getGpuNum());
    std::optional<Tensor> workspace = forwardWorkspaces[connectionNumber].tensorFor(stream, "BatchNormalization forward");
    THOR_THROW_IF_FALSE(workspace.has_value());
    const std::shared_ptr<const BatchNormEpilogueKernels> kernels =
        connectionNumber < epilogueKernels.size() ? epilogueKernels[connectionNumber] : nullptr;
    THOR_THROW_IF_FALSE(activation.has_value() == (kernels != nullptr));
    const Tensor& x = inputTensor.value();
    // The sums, the apply's coefficients, then the apply, the first and the last by themselves or in kernels fused with other
    // layers'. (A partial batch has no sums, but the kernel fused with them makes x.)
    const bool summed = sumsAreFused(forwardPass);
    if (summed) launchFusedSums(forwardPass, stream);
    if (useTrainingStatistics) {
        launchBatchNormStatistics(plan, x, weights, biases, resultRunningMean, resultRunningVariance, resultSaveMean[connectionNumber],
                                  resultSaveInvVariance[connectionNumber], effectiveRunningAverageFactor, epsilon, workspace.value(), stream, summed);
    } else {
        launchBatchNormInferenceCoefficients(plan, x, weights, biases, resultRunningMean, resultRunningVariance, epsilon, workspace.value(), stream);
    }
    if (applyIsFused(forwardPass))
        return launchFusedApply(forwardPass, stream);
    if (kernels != nullptr) {
        kernels->apply(plan, x, outputTensor.value(), workspace.value(), stream);
    } else {
        launchBatchNormApply(plan, x, outputTensor.value(), workspace.value(), stream);
    }
}

std::optional<FusableNormApply::NormInPass> BatchNormalization::normIn(LayerPass pass) const {
    if (isFolded() || kernelPlans.size() != 1 || !kernelPlans[0].has_value() || !featureOutputs.at(0).has_value())
        return std::nullopt;
    const Tensor x = featureInputs[0].value();
    NormInPass norm{.plan = &kernelPlans[0].value(), .epilogue = epilogueKernels.at(0).get(), .rows = {x}, .read_before = {weights, biases}};
    if (pass == LayerPass::Backward) {
        if (isInferenceOnly() || !errorInputs.at(0).has_value() || !errorOutputs.at(0).has_value())
            return std::nullopt;
        norm.rows.push_back(errorInputs[0].value());
        norm.result = errorOutputs[0].value();
        norm.read_before.insert(norm.read_before.end(), {resultSaveMean.at(0), resultSaveInvVariance.at(0)});
        norm.read_by_sums = norm.read_before;
        norm.written_before = {scratchDScale.at(0), scratchDBias.at(0)};
        norm.workspace = backwardWorkspaces.at(0);
        norm.stream = gradientUpdateStream.has_value() ? gradientUpdateStream.value() : streams.at(0);
        norm.next = previousLayers.at(0);
        return norm;
    }
    norm.result = featureOutputs[0].value();
    norm.workspace = forwardWorkspaces.at(0);
    norm.stream = streams.at(0);
    norm.next = nextLayers.at(0);
    norm.read_before.insert(norm.read_before.end(), {resultRunningMean, resultRunningVariance});
    norm.sums = pass == LayerPass::Training;
    if (norm.sums) {
        norm.written_before = {resultRunningMean, resultRunningVariance, resultSaveMean.at(0), resultSaveInvVariance.at(0)};
    }
    return norm;
}

void BatchNormalization::replaceErrorInput(std::optional<Tensor> oldErrorInput, std::optional<Tensor> newErrorInput) {
    TrainableLayer::replaceErrorInput(oldErrorInput, newErrorInput);
    normGradientsChanged();
}

// Error in is up-to-date by the end of the gradient stream.
// Gradient accumulation must be performed on the gradient stream, for serialization.
std::optional<detail::ProducerCompletionEvent> BatchNormalization::computeErrorOutAccumulateWeightsGradienFused(uint32_t connectionNumber,
                                                                                      bool clearWeightsGradientFirstIfFused) {
    if (!errorInputs[connectionNumber].has_value())
        return std::nullopt;

    THOR_THROW_IF_FALSE(featureInputs[connectionNumber].has_value());
    THOR_THROW_IF_FALSE(connectionNumber < forwardUsedTrainingStatistics.size());

    const bool needInputGradient = errorOutputs.size() > connectionNumber && errorOutputs[connectionNumber].has_value();

    if (!forwardUsedTrainingStatistics.at(connectionNumber)) {
        if (!needInputGradient)
            return std::nullopt;

        validateBatchNormIoTensors(featureInputs[connectionNumber].value(), errorOutputs[connectionNumber].value());
        validateBatchNormIoTensors(featureInputs[connectionNumber].value(), errorInputs[connectionNumber].value());
        const std::shared_ptr<const BatchNormEpilogueKernels> kernels =
            connectionNumber < epilogueKernels.size() ? epilogueKernels[connectionNumber] : nullptr;
        if (applyIsFused(LayerPass::Backward)) {
            // The kernel fused for the training backward, on the running statistics' coefficients.
            const Tensor workspace = backwardWorkspaces[connectionNumber].tensorFor(streams[connectionNumber], "BatchNormalization backward").value();
            launchBatchNormRunningBackwardCoefficients(kernelPlans[connectionNumber].value(), featureInputs[connectionNumber].value(), weights, biases,
                                                       resultRunningMean, resultRunningVariance, epsilon, workspace, streams[connectionNumber]);
            launchFusedApply(LayerPass::Backward, streams[connectionNumber]);
        } else if (kernels != nullptr) {
            // With an activation dx needs its derivative at the forward's pre-activation, from x. The forward's workspace
            // serves: it is leased on this stream, and nothing in it outlives a call.
            THOR_THROW_IF_FALSE(connectionNumber < kernelPlans.size() && kernelPlans[connectionNumber].has_value());
            ScopedGpu scopedGpu(streams[connectionNumber].getGpuNum());
            std::optional<Tensor> workspace =
                forwardWorkspaces[connectionNumber].tensorFor(streams[connectionNumber], "BatchNormalization backward on the running statistics");
            THOR_THROW_IF_FALSE(workspace.has_value());
            Tensor errorOut = errorOutputs[connectionNumber].value();
            kernels->backwardOnRunningStatistics(kernelPlans[connectionNumber].value(),
                                                 featureInputs[connectionNumber].value(),
                                                 errorInputs[connectionNumber].value(),
                                                 errorOut,
                                                 weights,
                                                 biases,
                                                 resultRunningMean,
                                                 resultRunningVariance,
                                                 epsilon,
                                                 workspace.value(),
                                                 streams[connectionNumber]);
        } else {
            launchBatchNormalizationInferenceBackward(errorInputs[connectionNumber].value(),
                                                      errorOutputs[connectionNumber].value(),
                                                      weights,
                                                      resultRunningVariance,
                                                      epsilon,
                                                      numChannels,
                                                      streams[connectionNumber]);
        }
        THOR_THROW_IF_FALSE(connectionNumber < backwardCompletionEvents.size());
        streams[connectionNumber].putEvent(backwardCompletionEvents[connectionNumber]);
        return detail::ProducerCompletionEvent{
            streams[connectionNumber].getId(), backwardCompletionEvents[connectionNumber]};
    }

    THOR_THROW_IF_FALSE(connectionNumber < scratchDScale.size());
    THOR_THROW_IF_FALSE(connectionNumber < scratchDBias.size());

    auto weightsParameter = getParameter("weights");
    auto biasesParameter = getParameter("biases");
    const bool needWeightsGradient = weightsParameter->isTrainingEnabled();
    const bool needBiasesGradient = biasesParameter->isTrainingEnabled();
    if (!needInputGradient && !needWeightsGradient && !needBiasesGradient)
        return std::nullopt;

    std::optional<Tensor> weightsGradient = std::nullopt;
    std::optional<Tensor> biasesGradient = std::nullopt;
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

    // Without an error output the backward is the parameter gradients alone: no dx is written.
    std::optional<Tensor> errorOut = needInputGradient ? errorOutputs[connectionNumber] : std::nullopt;
    if (errorOut.has_value())
        validateBatchNormIoTensors(featureInputs[connectionNumber].value(), errorOut.value());
    const bool fused = applyIsFused(LayerPass::Backward);
    if (fused)
        errorOut.reset();  // dx is a fused kernel's, launched after the rest
    validateBatchNormIoTensors(featureInputs[connectionNumber].value(), errorInputs[connectionNumber].value());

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

    ScopedGpu scopedGpu(executionStream.getGpuNum());
    THOR_THROW_IF_FALSE(connectionNumber < backwardWorkspaces.size());
    std::optional<Tensor> workspace = backwardWorkspaces[connectionNumber].tensorFor(executionStream, "BatchNormalization backward");
    THOR_THROW_IF_FALSE(workspace.has_value());
    THOR_THROW_IF_FALSE(connectionNumber < kernelPlans.size() && kernelPlans[connectionNumber].has_value());
    const std::shared_ptr<const BatchNormEpilogueKernels> kernels =
        connectionNumber < epilogueKernels.size() ? epilogueKernels[connectionNumber] : nullptr;
    const bool summed = sumsAreFused(LayerPass::Backward);
    if (summed)
        launchFusedSums(LayerPass::Backward, executionStream);
    if (kernels != nullptr)
        kernels->backward(kernelPlans[connectionNumber].value(),
                          featureInputs[connectionNumber].value(),
                          errorInputs[connectionNumber].value(),
                          errorOut,
                          weights,
                          biases,
                          resultSaveMean[connectionNumber],
                          resultSaveInvVariance[connectionNumber],
                          dscaleOutput,
                          dbiasOutput,
                          workspace.value(),
                          executionStream,
                          summed);
    else
        launchBatchNormBackward(kernelPlans[connectionNumber].value(),
                                featureInputs[connectionNumber].value(),
                                errorInputs[connectionNumber].value(),
                                errorOut,
                                weights,
                                biases,
                                resultSaveMean[connectionNumber],
                                resultSaveInvVariance[connectionNumber],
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
                                             numChannels,
                                             executionStream);
    }
    if (needBiasesGradient && !clearWeightsGradientFirstIfFused) {
        launchAccumulateBatchNormGradientFp32(biasesGradient->getMemPtr<float>(),
                                             scratchDBias[connectionNumber].getMemPtr<float>(),
                                             numChannels,
                                             executionStream);
    }

    THOR_THROW_IF_FALSE(connectionNumber < backwardCompletionEvents.size());
    executionStream.putEvent(backwardCompletionEvents[connectionNumber]);
    return detail::ProducerCompletionEvent{
        executionStream.getId(), backwardCompletionEvents[connectionNumber]};
}

void BatchNormalization::accumulateWeightsGradient(uint32_t connectionNumber, bool clearGradientFirst) {
    (void)connectionNumber;
    (void)clearGradientFirst;
    // No-op: the backward already produced dscale/dbias on the gradient stream.
}

bool BatchNormalization::shouldApplyParameterUpdatesForBatch(
    uint32_t validExampleCount) const {
    if (validExampleCount != batchSize) {
        return false;
    }
    for (size_t connectionNumber = 0;
         connectionNumber < errorInputs.size();
         ++connectionNumber) {
        if (errorInputs.at(connectionNumber).has_value() &&
            !forwardUsedTrainingStatistics.at(connectionNumber)) {
            return false;
        }
    }
    return true;
}

}  // namespace ThorImplementation
