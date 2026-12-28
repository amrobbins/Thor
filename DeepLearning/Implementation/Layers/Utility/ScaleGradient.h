#pragma once

#include "DeepLearning/Implementation/Layers/Layer.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"

#include <cmath>
#include <memory>
#include <optional>
#include <unordered_map>

namespace ThorImplementation {

/**
 * The value unchanged in the forward (the output aliases the input); in the backward the error times the scale. A scale
 * of -1 is a gradient reversal layer; 0 stops the gradient.
 *
 * The backward is a stamped JIT stage, errorOut = errorIn * scale, computed in FP32 and rounded once to the storage
 * dtype (FP8 E4M3 / E5M2, FP16, BF16 or FP32). It runs over the whole tensor: for ragged values the packed tail past the
 * active rows is undefined in and undefined out. Inside an expression, the same thing is Expression::scaleGradient.
 */
class ScaleGradient : public Layer {
   public:
    explicit ScaleGradient(float scale) : scale(scale) { THOR_THROW_IF_FALSE(std::isfinite(scale)); }
    ~ScaleGradient() override = default;

    std::optional<Tensor> createFeatureOutputTensor() override {
        THOR_THROW_IF_FALSE(featureInput.has_value());
        THOR_THROW_IF_FALSE(supportsDataType(featureInput.value().getDataType()));
        return featureInput.value();
    }

    std::optional<Tensor> createErrorOutputTensor(bool backPropagateError) override {
        if (!backPropagateError || isInferenceOnly())
            return std::nullopt;
        THOR_THROW_IF_FALSE(featureInput.has_value());
        THOR_THROW_IF_FALSE(supportsDataType(featureInput.value().getDataType()));
        return gradientTensorLike(featureInput.value());
    }

    void compileImpl() override {
        Layer::compileImpl();
        if (errorInput.has_value() && errorOutput.has_value()) {
            stampBackwardPlan(errorInput.value(), errorOutput.value(), stream);
        }
    }

    void cleanup() override {
        backwardPlan.reset();
        backwardPlanErrorIn.reset();
        backwardPlanErrorOut.reset();
        Layer::cleanup();
    }

    void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream stream) override {
        (void)inputTensor;
        (void)outputTensor;
        (void)stream;
        // Forward is an identity alias. The output tensor shares storage with the input tensor.
    }

    void backProp(std::optional<Tensor> dataIn, std::optional<Tensor> errorIn, std::optional<Tensor> errorOut, Stream stream) override {
        (void)dataIn;
        if (!errorOut.has_value())
            return;

        THOR_THROW_IF_FALSE(errorIn.has_value());
        THOR_THROW_IF_FALSE(errorIn.value().getDimensions() == errorOut.value().getDimensions());
        if (backwardPlan == nullptr || backwardPlanErrorIn.value() != errorIn.value() || backwardPlanErrorOut.value() != errorOut.value()) {
            // The compiled layer stamps its own error tensors once; a caller passing others gets a plan for those.
            stampBackwardPlan(errorIn.value(), errorOut.value(), stream);
        }
        ScopedGpu scopedGpu(stream.getGpuNum());
        backwardPlan->runOn(stream);
    }

    float getScale() const { return scale; }
    std::string getType() override { return "ScaleGradient"; }

    uint64_t logicalByteCountForward(uint64_t validExampleCount) override {
        (void)validExampleCount;
        return 0;
    }

    // The storage dtypes of the value (fused stages have no FP64).
    static bool supportsDataType(DataType dataType) {
        switch (dataType) {
            case DataType::FP8_E4M3:
            case DataType::FP8_E5M2:
            case DataType::FP16:
            case DataType::BF16:
            case DataType::FP32:
                return true;
            default:
                return false;
        }
    }

   private:
    void stampBackwardPlan(const Tensor &errorIn, const Tensor &errorOut, Stream &planStream) {
        // The gradient in, as the layer after writes it; out, in the input's gradient dtype (gradientDataTypeOf).
        const DataType dataType = errorIn.getDataType();
        const DataType outDataType = errorOut.getDataType();
        THOR_THROW_IF_FALSE(supportsDataType(dataType) && supportsDataType(outDataType));
        THOR_THROW_IF_FALSE(errorIn.getDimensions() == errorOut.getDimensions());
        const TensorPlacement placement = errorIn.getPlacement();
        THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::GPU);
        const Expression dy = Expression::input("dy", dataType, dataType);
        const Expression dx = (dy * Expression(static_cast<double>(scale))).withComputeDType(DataType::FP32).withOutputDType(outDataType);
        const FusedEquation equation =
            FusedEquation::compile(Expression::outputs({{"dx", dx}}).physicalOutputs(), placement.getDeviceNum());
        ScopedGpu scopedGpu(placement.getDeviceNum());
        backwardPlan = std::make_unique<StampedExecutionPlan>(equation.stamp({{"dy", errorIn}}, planStream, {}, {{"dx", errorOut}}));
        backwardPlanErrorIn = errorIn;
        backwardPlanErrorOut = errorOut;
    }

    float scale;
    std::unique_ptr<StampedExecutionPlan> backwardPlan;
    std::optional<Tensor> backwardPlanErrorIn;
    std::optional<Tensor> backwardPlanErrorOut;
};

}  // namespace ThorImplementation
