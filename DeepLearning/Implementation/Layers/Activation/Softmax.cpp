#include <cstdint>
#include <optional>
#include <vector>
#include "DeepLearning/Implementation/Layers/Activation/Softmax.h"

#include <cudnn.h>

#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Layers/Loss/LossDType.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/TensorOperations/Loss/SparseCategoricalCrossEntropyWithLogitsLoss.h"
using namespace ThorImplementation;

namespace {

// FP8 logits only for the loss-owned softmax (backward computed externally: the predictions of a cross-entropy loss's
// probabilities output, FP16 as the loss writes them), which runs Thor's kernel alone (cuDNN has no FP8 softmax).
void validateSoftmaxInputDataType(DataType dataType, bool backwardComputedExternally) {
    switch (dataType) {
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
            return;
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            if (backwardComputedExternally) return;
            throw std::invalid_argument(
                "Softmax does not accept FP8 input tensors. Cast to FP16, BF16, or FP32 before Softmax.");
        default:
            throw std::invalid_argument("Softmax supports FP16, BF16, and FP32 input tensors.");
    }
}

std::vector<unsigned long> flattenLastDimensionForSoftmax(const std::vector<unsigned long>& dims) {
    THOR_THROW_IF_FALSE(dims.size() >= 2);
    const unsigned long classes = dims.back();
    THOR_THROW_IF_FALSE(classes > 0);
    unsigned long effectiveBatch = 1;
    for (size_t i = 0; i + 1 < dims.size(); ++i) {
        THOR_THROW_IF_FALSE(dims[i] > 0);
        effectiveBatch *= dims[i];
    }
    return {effectiveBatch, classes};
}

}  // namespace

const float Softmax::ALPHA_NO_SCALE = 1.0f;
const float Softmax::BETA_CLEAR = 0.0f;

Softmax::Softmax() { backwardComputedExternally = false; }

Softmax::Softmax(bool backwardComputedExternally) { this->backwardComputedExternally = backwardComputedExternally; }

std::optional<Tensor> Softmax::createFeatureOutputTensor() {
    THOR_THROW_IF_FALSE(featureInput.has_value());
    THOR_THROW_IF_FALSE(featureInput.value().getDescriptor().getDimensions().size() >= 2);
    THOR_THROW_IF_FALSE(featureInput.value().getDescriptor().getDimensions().back() > 0);
    validateSoftmaxInputDataType(featureInput.value().getDataType(), backwardComputedExternally);
    return featureInput.value().clone(LossDType::probabilitiesDTypeOf(featureInput.value().getDataType()));
}

void Softmax::postCompile() {
    validateSoftmaxInputDataType(featureInput.value().getDataType(), backwardComputedExternally);
    std::vector<unsigned long> softmaxDimensions =
        flattenLastDimensionForSoftmax(featureInput.value().getDescriptor().getDimensions());
    numRows = softmaxDimensions[0];
    numClasses = softmaxDimensions[1];
    // The descriptor serves the backward pass, and the forward pass of a row of one class (FP8 logits use neither: an
    // FP16 descriptor is made so that cleanup is the same).
    cudnnTensorDescriptor = createCudnnTensorDescriptor(softmaxDimensions, LossDType::probabilitiesDTypeOf(featureInput.value().getDescriptor().getDataType()));

    if (backwardComputedExternally) {
        // ErrorInput to the previous layer is the errorInput coming to this layer,
        // then backProp is a no op
        if (errorInput.has_value() && errorOutput.has_value() && previousLayer.has_value()) {
            previousLayer.value()->replaceErrorInput(errorOutput, errorInput);
        }
        errorOutput = errorInput;
    }
    Layer::postCompile();
}

void Softmax::cleanup() {
    if (compiled) {
        cudnnStatus_t cudnnStatus;
        cudnnStatus = cudnnDestroyTensorDescriptor(cudnnTensorDescriptor);
        THOR_THROW_IF_FALSE(cudnnStatus == CUDNN_STATUS_SUCCESS);
        compiled = false;
    }
}

void Softmax::infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream stream) {
    THOR_THROW_IF_FALSE(inputTensor.has_value());
    THOR_THROW_IF_FALSE(outputTensor.has_value());
    TensorPlacement placement = inputTensor.value().getPlacement();
    THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::GPU);

    // Thor's softmax kernel (the probabilities kernel of the cross-entropy losses on logits, without labels): one read,
    // one write, at the memory rate for rows of any length, where cuDNN's falls to 0.55-0.87 TB/s from 32768 classes up
    // (RTX 5090). The same bits as a cross-entropy loss's probabilities output for the same logits.
    const uintptr_t inputAddress = reinterpret_cast<uintptr_t>(inputTensor.value().getMemPtr());
    const uintptr_t outputAddress = reinterpret_cast<uintptr_t>(outputTensor.value().getMemPtr());
    // The kernel's 16-byte vectors (tensors are): the output at the input's element offset from a vector boundary.
    const uint64_t inputBytes = TensorDescriptor::getArraySizeInBytes(1, inputTensor.value().getDataType());
    const uint64_t outputBytes = TensorDescriptor::getArraySizeInBytes(1, outputTensor.value().getDataType());
    const bool alignedAlike = (outputAddress / outputBytes) % (16 / inputBytes) == (inputAddress / inputBytes) % (16 / inputBytes);
    const bool fp8 = LossDType::isFp8DType(inputTensor.value().getDataType());
    if (fp8 && !(numClasses >= 2 && numClasses <= 0x7FFFFFFFull && alignedAlike))
        throw std::invalid_argument("Softmax of FP8 logits: at least 2 classes, the probabilities at the logits' element offset from a vector.");
    if (numClasses >= 2 && numClasses <= 0x7FFFFFFFull && alignedAlike) {
        SoftmaxOfLogitsArgs args;
        args.logits = inputTensor.value().getMemPtr();
        args.logitsDataType = inputTensor.value().getDescriptor().getDataType();
        args.probabilities = outputTensor.value().getMemPtr();
        args.rows = numRows;
        args.classes = numClasses;
        ScopedGpu scopedGpu(placement.getDeviceNum());
        launchSoftmaxOfLogits(args, stream);
        return;
    }

    cudnnStatus_t cudnnStatus;
    cudnnStatus = cudnnSoftmaxForward(stream.getCudnnHandle(),
                                      CUDNN_SOFTMAX_ACCURATE,
                                      CUDNN_SOFTMAX_MODE_CHANNEL,
                                      &ALPHA_NO_SCALE,
                                      cudnnTensorDescriptor,
                                      inputTensor.value().getMemPtr(),
                                      &BETA_CLEAR,
                                      cudnnTensorDescriptor,
                                      outputTensor.value().getMemPtr());
    THOR_THROW_IF_FALSE(cudnnStatus == CUDNN_STATUS_SUCCESS);
}

void Softmax::backProp(std::optional<Tensor> dataIn, std::optional<Tensor> errorIn, std::optional<Tensor> errorOut, Stream stream) {
    THOR_THROW_IF_FALSE(dataIn.has_value());
    THOR_THROW_IF_FALSE(errorIn.has_value());
    THOR_THROW_IF_FALSE(errorOut.has_value());
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    TensorPlacement placement = errorOut.value().getPlacement();
    THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::GPU);

    if (backwardComputedExternally)
        return;

    cudnnStatus_t cudnnStatus;
    cudnnStatus = cudnnSoftmaxBackward(stream.getCudnnHandle(),
                                       CUDNN_SOFTMAX_ACCURATE,
                                       CUDNN_SOFTMAX_MODE_CHANNEL,
                                       &ALPHA_NO_SCALE,
                                       cudnnTensorDescriptor,
                                       // cudnn softmax wants y instead of x, hopefully that is because the math works out
                                       // to where the already computed y can be used for backpropagation.
                                       featureOutput.value().getMemPtr(),
                                       cudnnTensorDescriptor,
                                       errorIn.value().getMemPtr(),
                                       &BETA_CLEAR,
                                       cudnnTensorDescriptor,
                                       errorOut.value().getMemPtr());
    THOR_THROW_IF_FALSE(cudnnStatus == CUDNN_STATUS_SUCCESS);
}

bool Softmax::isBackwardComputedExternally() { return backwardComputedExternally; }

std::string Softmax::getType() { return "Softmax"; }
