#pragma once

#include "DeepLearning/Api/BatchValidity.h"
#include "Utilities/TensorOperations/Masking/BatchValidity.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "Utilities/Expression/DynamicExpression.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ThorImplementation {

class CustomLoss : public Loss {
   public:
    CustomLoss(DynamicExpression lossExpression,
               DynamicExpression gradientExpression,
               std::string predictionsName = "predictions",
               std::string labelsName = "labels",
               std::string lossName = "loss",
               std::string gradientName = "predictions_grad",
               DataType lossDataType = DataType::FP32,
               std::optional<float> lossWeight = std::nullopt,
               bool usesBatchValidity = false,
               bool requiresFullBatch = false);

    ~CustomLoss() override = default;

    std::optional<Tensor> createFeatureOutputTensor() override;
    std::optional<Tensor> connectToPredictionsInputLayer(Layer* predictionsInputLayer,
                                                         std::optional<Tensor> featureInput,
                                                         Stream stream,
                                                         bool backPropagateError) override;
    std::optional<Tensor> connectToLabelsInputLayer(Layer* labelsLayer, std::optional<Tensor> labels, Stream labelsStream) override;
    void compileImpl() override;
    void cleanup() override;

    void infer(std::optional<Tensor> predictions, std::optional<Tensor> loss, Stream stream) override;
    void backProp(std::optional<Tensor> labels, std::optional<Tensor> predictions, std::optional<Tensor> lossGradient, Stream stream) override;
    void notifyFusedGradientUnregisteredFromDrivingLayer(const Tensor& predictions) override;
    void notifyFusedGradientConsumptionComplete(const Event& consumersDone) override;

    std::string getType() override { return "CustomLoss"; }
    bool supportsPartialBatches() const override { return !fullBatchRequired; }
    bool isGradientFusedIntoDrivingLayer() const { return gradientFusedIntoDrivingLayer; }
    // When the producing layer computes the (validity-masked) gradient, this loss's gradient tensor is never written or
    // read, so there is no tail to zero.
    bool predictionGradientTailNeedsZeroing() const override { return !gradientFusedIntoDrivingLayer; }

   protected:
    using TensorMap = std::unordered_map<std::string, Tensor>;

    TensorMap buildLossInputs() const;
    TensorMap buildLossOutputs() const;
    TensorMap buildGradientOutputs() const;

    void validateExpressionOutputNames(const DynamicExpression& expression,
                                       const std::string& expectedOutputName,
                                       const std::string& what) const;
    std::pair<std::vector<uint64_t>, DataType> inferExpressionOutputDescriptor(const DynamicExpression& expression,
                                                                                const std::string& outputName,
                                                                                const std::string& what) const;

    DynamicExpression lossExpression;
    DynamicExpression gradientExpression;
    std::string predictionsName;
    std::string labelsName;
    std::string lossName;
    std::string gradientName;
    std::optional<float> lossWeight;
    bool gradientFusedIntoDrivingLayer = false;
    bool batchValidityMaskEnabled = false;
    bool fullBatchRequired = false;
    Tensor batchValidityMask;
    BatchValidityMaskWritten batchValidityMaskWritten;

    ThorImplementation::DynamicExpression weightedLossExpression() const;
    ThorImplementation::DynamicExpression weightedGradientExpression() const;
    ThorImplementation::DynamicExpression maskedWeightedGradientExpression() const;
    void tryFuseGradientIntoDrivingLayer();

    std::shared_ptr<PreparedDynamicExpression> lossPrepared;
    std::shared_ptr<StampedExecutionPlan> lossStamped;
    std::function<void(Stream&)> lossPreRunHook;

    // Used in training passes when the gradient is not fused into the driving layer and the loss and gradient expressions
    // can be compiled together (same shape, ordinary outputs): one launch reads predictions and labels once and writes
    // both. Otherwise the gradient plan below runs after the loss plan.
    std::shared_ptr<PreparedDynamicExpression> lossAndGradientPrepared;
    std::shared_ptr<StampedExecutionPlan> lossAndGradientStamped;
    std::function<void(Stream&)> lossAndGradientPreRunHook;

    std::shared_ptr<PreparedDynamicExpression> gradientPrepared;
    std::shared_ptr<StampedExecutionPlan> gradientStamped;
    std::function<void(Stream&)> gradientPreRunHook;

    bool hasGradientPlan() const { return lossAndGradientStamped != nullptr || gradientStamped != nullptr; }
};

}  // namespace ThorImplementation
