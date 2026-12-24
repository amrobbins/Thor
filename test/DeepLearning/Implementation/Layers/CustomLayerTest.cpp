#include <optional>
#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Loss/CustomLoss.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Implementation/Layers/Utility/TensorFanout.h"

#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionInternal.h"
#include "Utilities/Expression/FusedEquation.h"

#include "cuda_fp16.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_set>
#include <vector>

#include "DeepLearning/Implementation/Layers/Optimizers/Adam.h"
#include "DeepLearning/Implementation/Layers/Optimizers/CustomOptimizer.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Parameter/ParameterConstraint.h"
#include "Helpers/GradientRivet.h"

using namespace ThorImplementation;

namespace {

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

uint64_t tensorNumel(const Tensor& tensor) {
    uint64_t numel = 1;
    for (uint64_t d : tensor.getDimensions())
        numel *= d;
    return numel;
}

void writeCpuTensor(Tensor& tensor, const std::vector<float>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensorNumel(tensor), values.size());
    ASSERT_EQ(tensor.getDataType(), DataType::FP32);

    auto* ptr = static_cast<float*>(tensor.getMemPtr());
    for (uint64_t i = 0; i < values.size(); ++i)
        ptr[i] = values[i];
}

std::vector<float> readCpuTensor(const Tensor& tensor) {
    EXPECT_EQ(tensor.getPlacement(), cpuPlacement);
    EXPECT_EQ(tensor.getDataType(), DataType::FP32);

    std::vector<float> values(tensorNumel(tensor));
    const auto* ptr = static_cast<const float*>(tensor.getMemPtr());
    for (uint64_t i = 0; i < values.size(); ++i)
        values[i] = ptr[i];
    return values;
}

Tensor copyTensorToCpu(const Tensor& tensor, Stream& stream) {
    Tensor cpuTensor = tensor.clone(cpuPlacement);
    cpuTensor.copyFromAsync(tensor, stream);
    Event copied = stream.putEvent();
    copied.synchronize();
    return cpuTensor;
}

void expectAllClose(const std::vector<float>& actual, const std::vector<float>& expected, float atol = 1e-5f, float rtol = 1e-5f) {
    ASSERT_EQ(actual.size(), expected.size());
    for (uint64_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        const float tol = atol + rtol * std::fabs(expected[i]);
        EXPECT_LE(diff, tol) << "Mismatch at index " << i << ": actual=" << actual[i] << ", expected=" << expected[i];
    }
}

void requireSameSize(const std::vector<float>& a, const std::vector<float>& b, const char* what) {
    if (a.size() != b.size()) {
        throw std::runtime_error(std::string("Mismatched vector sizes in ") + what);
    }
}

std::vector<float> scaleBiasForward(const std::vector<float>& input, const std::vector<float>& scale, const std::vector<float>& bias) {
    requireSameSize(scale, bias, "scaleBiasForward scale/bias");
    std::vector<float> out(input.size());
    for (uint64_t i = 0; i < input.size(); ++i) {
        const uint64_t f = i % scale.size();
        out[i] = input[i] * scale[f] + bias[f];
    }
    return out;
}

std::vector<float> scaleInputGradient(const std::vector<float>& outputGradient, const std::vector<float>& scale) {
    std::vector<float> inputGradient(outputGradient.size());
    for (uint64_t i = 0; i < outputGradient.size(); ++i) {
        inputGradient[i] = outputGradient[i] * scale[i % scale.size()];
    }
    return inputGradient;
}

std::vector<float> featureWiseScaleGradient(const std::vector<std::vector<float>>& inputs,
                                            const std::vector<std::vector<float>>& outputGradients,
                                            uint64_t features) {
    if (inputs.size() != outputGradients.size()) {
        throw std::runtime_error("Mismatched branch counts in featureWiseScaleGradient");
    }
    std::vector<float> gradient(features, 0.0f);
    for (uint64_t branch = 0; branch < inputs.size(); ++branch) {
        requireSameSize(inputs[branch], outputGradients[branch], "featureWiseScaleGradient input/gradient");
        for (uint64_t i = 0; i < inputs[branch].size(); ++i) {
            gradient[i % features] += inputs[branch][i] * outputGradients[branch][i];
        }
    }
    return gradient;
}

std::vector<float> featureWiseBiasGradient(const std::vector<std::vector<float>>& outputGradients, uint64_t features) {
    std::vector<float> gradient(features, 0.0f);
    for (const std::vector<float>& branchGradient : outputGradients) {
        for (uint64_t i = 0; i < branchGradient.size(); ++i) {
            gradient[i % features] += branchGradient[i];
        }
    }
    return gradient;
}

void subtractInPlace(std::vector<float>& lhs, const std::vector<float>& rhs) {
    requireSameSize(lhs, rhs, "subtractInPlace");
    for (uint64_t i = 0; i < lhs.size(); ++i) {
        lhs[i] -= rhs[i];
    }
}

void subtractScaledInPlace(std::vector<float>& lhs, const std::vector<float>& rhs, float scale) {
    requireSameSize(lhs, rhs, "subtractScaledInPlace");
    for (uint64_t i = 0; i < lhs.size(); ++i) {
        lhs[i] -= scale * rhs[i];
    }
}

float sgdReferenceStep(float learningRate, uint64_t effectiveBatchSize) {
    const float lossScalingFactor = Loss::getLossScalingFactor();
    if (effectiveBatchSize == 0 || lossScalingFactor <= 0.0f) {
        throw std::runtime_error("Invalid SGD reference step inputs.");
    }
    return learningRate / (static_cast<float>(effectiveBatchSize) * lossScalingFactor);
}

std::vector<float> applySgdReferenceUpdate(std::vector<float> weights,
                                           const std::vector<float>& rawGradient,
                                           float learningRate,
                                           uint64_t effectiveBatchSize) {
    subtractScaledInPlace(weights, rawGradient, sgdReferenceStep(learningRate, effectiveBatchSize));
    return weights;
}

struct AdamDenseReferenceState {
    std::vector<float> weights;
    std::vector<float> m;
    std::vector<float> v;
    float t = 0.0f;
};

std::vector<float> featureWiseScaleGradient(const std::vector<float>& input, const std::vector<float>& outputGradient, uint64_t features) {
    requireSameSize(input, outputGradient, "featureWiseScaleGradient flat input/gradient");
    std::vector<float> gradient(features, 0.0f);
    for (uint64_t i = 0; i < input.size(); ++i) {
        gradient[i % features] += input[i] * outputGradient[i];
    }
    return gradient;
}

void applyAdamDenseReference(AdamDenseReferenceState& state,
                             const std::vector<float>& rawGradient,
                             uint32_t batchSize,
                             float alpha,
                             float beta1,
                             float beta2,
                             float epsilon) {
    requireSameSize(state.weights, rawGradient, "applyAdamDenseReference weights/gradient");
    requireSameSize(state.m, rawGradient, "applyAdamDenseReference m/gradient");
    requireSameSize(state.v, rawGradient, "applyAdamDenseReference v/gradient");

    const float lossScalingFactor = Loss::getLossScalingFactor();
    state.t += 1.0f;
    const float alphaT = alpha * std::sqrt(1.0f - std::pow(beta2, state.t)) / (1.0f - std::pow(beta1, state.t));
    const float invBatchLossScale = 1.0f / (static_cast<float>(batchSize) * lossScalingFactor);

    for (uint64_t i = 0; i < rawGradient.size(); ++i) {
        const float g = rawGradient[i] * invBatchLossScale;
        const float mNext = beta1 * state.m[i] + (1.0f - beta1) * g;
        const float vNext = beta2 * state.v[i] + (1.0f - beta2) * g * g;
        state.weights[i] = state.weights[i] - alphaT * mNext / (std::sqrt(vNext) + epsilon);
        state.m[i] = mNext;
        state.v[i] = vNext;
    }
}

void compileAndInitialize(const std::vector<Layer*>& layers) {
    for (Layer* layer : layers)
        layer->compile();
    for (Layer* layer : layers)
        layer->initialize();
}

void cleanupLayers(const std::vector<Layer*>& layers) {
    for (Layer* layer : layers)
        layer->cleanup();
}

class CountingPassthrough : public Layer {
   public:
    int forwardCalls = 0;
    int backwardCalls = 0;

    void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream stream) override {
        if (inputTensor.has_value() && outputTensor.has_value())
            outputTensor.value().copyFromAsync(inputTensor.value(), stream);
    }

    void backProp(std::optional<Tensor> dataIn, std::optional<Tensor> errorIn, std::optional<Tensor> errorOut, Stream stream) override {
        (void)dataIn;
        if (errorIn.has_value() && errorOut.has_value())
            errorOut.value().copyFromAsync(errorIn.value(), stream);
    }

    void forward(std::optional<Tensor> featureInput, bool validationPass, uint32_t batchSize = 0) override {
        ++forwardCalls;
        Layer::forward(featureInput, validationPass, batchSize);
    }

    void backward(std::optional<Tensor> errorInput, uint32_t batchSize = 0) override {
        ++backwardCalls;
        Layer::backward(errorInput, batchSize);
    }
};

class ForwardOnlySink : public CountingPassthrough {
   public:
    std::optional<Tensor> createErrorOutputTensor(bool backPropagateError) override {
        (void)backPropagateError;
        return std::nullopt;
    }
};

class ContextAwareBiasParameter : public PhysicalParameter {
   public:
    ContextAwareBiasParameter() : PhysicalParameter("bias", false) {}

    size_t seenFeatureInputCount = 0;
    bool sawLhs = false;
    bool sawRhs = false;
    std::vector<unsigned long> rhsDimensions;

    void createStorage(const StorageContext& context) override {
        seenFeatureInputCount = context.namedInputs.size();
        sawLhs = context.namedInputs.contains("lhs");
        sawRhs = context.namedInputs.contains("rhs");
        if (!sawLhs || !sawRhs)
            throw std::runtime_error("ContextAwareBiasParameter expected lhs and rhs named inputs.");

        const Tensor& rhs = context.namedInputs.at("rhs");
        rhsDimensions = rhs.getDimensions();
        storage = Tensor(rhs.getPlacement(), TensorDescriptor(rhs.getDataType(), {rhsDimensions.back()}));
    }
};

class FixedVectorParameter : public PhysicalParameter {
   public:
    FixedVectorParameter(std::string name, std::vector<float> initialValues, bool trainable)
        : PhysicalParameter(std::move(name), trainable), initialValues(std::move(initialValues)) {}

    void createStorage(const StorageContext& context) override {
        const Tensor& primary = context.getInput("x");
        if (primary.getDataType() != DataType::FP32)
            throw std::runtime_error("FixedVectorParameter currently supports FP32 only.");

        storage =
            Tensor(primary.getPlacement(), TensorDescriptor(primary.getDataType(), {static_cast<unsigned long>(initialValues.size())}));

        Tensor init_h(cpuPlacement, TensorDescriptor(primary.getDataType(), {static_cast<unsigned long>(initialValues.size())}));
        writeCpuTensor(init_h, initialValues);

        Stream initStream = gradientUpdateStream.has_value() ? gradientUpdateStream.value() : Stream(primary.getPlacement());
        storage.value().copyFromAsync(init_h, initStream);
        Event ready = initStream.putEvent();
        ready.synchronize();
    }

   private:
    std::vector<float> initialValues;
};

class VariantSelectableCustomLayer : public CustomLayer {
   public:
    using CustomLayer::CustomLayer;

    void selectTrainingVariant(DynamicExpressionVariantId variantId) { setActiveTrainingExecutionVariant(variantId); }
};

class FixedMatrixParameter : public PhysicalParameter {
   public:
    FixedMatrixParameter(std::string name,
                         uint64_t rows,
                         uint64_t columns,
                         std::vector<float> initialValues,
                         bool trainable)
        : PhysicalParameter(std::move(name), trainable),
          rows(rows),
          columns(columns),
          initialValues(std::move(initialValues)) {
        if (rows == 0 || columns == 0 || this->initialValues.size() != rows * columns) {
            throw std::invalid_argument("FixedMatrixParameter dimensions do not match initial values.");
        }
    }

    void createStorage(const StorageContext& context) override {
        const Tensor& primary = context.getInput("x");
        if (primary.getDataType() != DataType::FP32)
            throw std::runtime_error("FixedMatrixParameter currently supports FP32 only.");

        storage = Tensor(primary.getPlacement(), TensorDescriptor(primary.getDataType(), {rows, columns}));
        Tensor init_h(cpuPlacement, TensorDescriptor(primary.getDataType(), {rows, columns}));
        writeCpuTensor(init_h, initialValues);

        Stream initStream = gradientUpdateStream.has_value() ? gradientUpdateStream.value() : Stream(primary.getPlacement());
        storage.value().copyFromAsync(init_h, initStream);
        Event ready = initStream.putEvent();
        ready.synchronize();
    }

   private:
    uint64_t rows;
    uint64_t columns;
    std::vector<float> initialValues;
};

class ToggleDenseFusionOptimizer final : public CustomOptimizer {
   public:
    ToggleDenseFusionOptimizer(uint64_t id, bool allowDenseFusion)
        : CustomOptimizer(
              id,
              {},
              [](const CustomOptimizerUpdateContext& context) {
                  const DataType weightsDType = context.weightsTensor().getDescriptor().getDataType();
                  const Expression weights = context.weights(DataType::FP32, DataType::FP32);
                  const Expression gradient = context.gradient();
                  const Expression step = Expression::constantScalar(0.25);
                  return CustomOptimizerUpdateExpression{{
                      {"weights", (weights - step * gradient).withOutputDType(weightsDType)},
                  }};
              }),
          allowDenseFusion(allowDenseFusion) {}

    [[nodiscard]] bool supportsDenseUpdateFusion() const override { return allowDenseFusion; }

    std::shared_ptr<Optimizer> clone() const override {
        return std::make_shared<ToggleDenseFusionOptimizer>(getId(), allowDenseFusion);
    }

   private:
    bool allowDenseFusion;
};

class SharedBackwardInspectableCustomLayer : public CustomLayer {
   public:
    using CustomLayer::CustomLayer;

    struct Build {
        uint32_t applicationIndex;
        DynamicExpressionVariantId variantId;
        BackwardBuildResult backwardBuild;
        GradientAccumulationTargets accumulateWrtNames;
    };

    struct StampedPlan {
        uint32_t applicationIndex;
        DynamicExpressionVariantId variantId;
        std::shared_ptr<StampedExecutionPlan> backwardPlan;
        GradientAccumulationTargets accumulateWrtNames;
    };

    const std::vector<Build>& sharedBackwardBuilds() const { return builds; }
    const std::vector<StampedPlan>& stampedSharedBackwardPlans() const { return stampedPlans; }

   protected:
    void onGenericSharedBackwardBuildCreated(
        uint32_t applicationIndex,
        DynamicExpressionVariantId variantId,
        const BackwardBuildResult& backwardBuild,
        const GradientAccumulationTargets& accumulateWrtNames) override {
        builds.push_back({applicationIndex, variantId, backwardBuild, accumulateWrtNames});
    }

    void onGenericSharedBackwardExecutionVariantStamped(
        uint32_t applicationIndex,
        DynamicExpressionVariantId variantId,
        const std::shared_ptr<StampedExecutionPlan>& backwardPlan,
        const GradientAccumulationTargets& accumulateWrtNames) override {
        stampedPlans.push_back({applicationIndex, variantId, backwardPlan, accumulateWrtNames});
    }

   private:
    std::vector<Build> builds;
    std::vector<StampedPlan> stampedPlans;
};

DynamicExpression buildRmsNormSharedBackwardExpression(const TensorPlacement& placement, uint64_t features) {
    return DynamicExpression([placement, features](const DynamicExpression::TensorMap& inputs,
                                                    const DynamicExpression::TensorMap& outputs,
                                                    Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
        const Expression scale = Expression::input("scale", DataType::FP32, DataType::FP32);
        const Expression y = Expression::rmsNorm(x, scale, features, 1.0e-5, DataType::FP32, DataType::FP32);
        const Outputs expressionOutputs = Expression::outputs({{"out", y}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

DynamicExpression buildTwoOutputIndependentScaleSharedBackwardExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
        const Expression scaleA = Expression::input("scale_a", DataType::FP32, DataType::FP32);
        const Expression scaleB = Expression::input("scale_b", DataType::FP32, DataType::FP32);
        const Outputs expressionOutputs = Expression::outputs({{"out_a", x * scaleA}, {"out_b", x * scaleB}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

DynamicExpression buildMatmulGeluSharedBackwardExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
        const Expression weights = Expression::input("weights", DataType::FP32, DataType::FP32);
        const Expression affine = Expression::matmul(x, weights, false, false, DataType::FP32, DataType::FP32);
        const Outputs expressionOutputs = Expression::outputs({{"out", affine.gelu()}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

DynamicExpression buildMatmulSinCosSharedBackwardExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
        const Expression weights = Expression::input("weights", DataType::FP32, DataType::FP32);
        const Expression projection =
            Expression::matmul(x, weights, false, false, DataType::FP32, DataType::FP32);
        const Outputs expressionOutputs =
            Expression::outputs({{"out", projection.sin() + projection.cos()}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

const SharedBackwardInspectableCustomLayer::Build& clearSharedBackwardBuild(
    const SharedBackwardInspectableCustomLayer& layer) {
    const auto& builds = layer.sharedBackwardBuilds();
    auto it = std::find_if(builds.begin(), builds.end(), [](const auto& build) {
        return build.accumulateWrtNames.empty();
    });
    if (it == builds.end()) {
        throw std::runtime_error("Expected clear shared-backward build was not built.");
    }
    return *it;
}

const SharedBackwardInspectableCustomLayer::StampedPlan& clearStampedSharedBackwardPlan(
    const SharedBackwardInspectableCustomLayer& layer) {
    const auto& plans = layer.stampedSharedBackwardPlans();
    auto it = std::find_if(plans.begin(), plans.end(), [](const auto& plan) {
        return plan.accumulateWrtNames.empty();
    });
    if (it == plans.end()) {
        throw std::runtime_error("Expected clear shared-backward plan was not stamped.");
    }
    return *it;
}


const SharedBackwardInspectableCustomLayer::Build& sharedBackwardBuildForApplication(
    const SharedBackwardInspectableCustomLayer& layer,
    uint32_t applicationIndex,
    bool accumulate) {
    const auto& builds = layer.sharedBackwardBuilds();
    auto it = std::find_if(builds.begin(), builds.end(), [applicationIndex, accumulate](const auto& build) {
        return build.applicationIndex == applicationIndex &&
               (accumulate ? !build.accumulateWrtNames.empty() : build.accumulateWrtNames.empty());
    });
    if (it == builds.end()) {
        throw std::runtime_error(
            std::string("Expected shared-backward ") + (accumulate ? "accumulate" : "clear") +
            " build for application " + std::to_string(applicationIndex) + ".");
    }
    return *it;
}

void expectOneSharedMatmulProducerVjp(const BackwardBuildResult& backwardBuild, const std::string& context) {
    ASSERT_NE(backwardBuild.outputs.expr, nullptr) << context;
    const PhysicalExpression& expr = *backwardBuild.outputs.expr;

    std::vector<uint32_t> matmulNodes;
    for (uint32_t nodeIdx = 0; nodeIdx < expr.nodes.size(); ++nodeIdx) {
        const ExprOp op = expr.nodes[nodeIdx].op;
        if (op == ExprOp::MATMUL || op == ExprOp::GEMM) {
            matmulNodes.push_back(nodeIdx);
        }
    }
    ASSERT_EQ(matmulNodes.size(), 2u)
        << context << ": one authored projection must produce exactly dInput and dWeights matrix multiplies.";

    const ExprNode& first = expr.nodes.at(matmulNodes[0]);
    const ExprNode& second = expr.nodes.at(matmulNodes[1]);
    const std::vector<uint32_t> firstOperands{first.lhs, first.rhs};
    const std::vector<uint32_t> secondOperands{second.lhs, second.rhs};
    std::vector<uint32_t> sharedOperands;
    for (uint32_t operand : firstOperands) {
        if (operand != UINT32_MAX &&
            std::find(secondOperands.begin(), secondOperands.end(), operand) != secondOperands.end()) {
            sharedOperands.push_back(operand);
        }
    }
    std::sort(sharedOperands.begin(), sharedOperands.end());
    sharedOperands.erase(std::unique(sharedOperands.begin(), sharedOperands.end()), sharedOperands.end());
    ASSERT_EQ(sharedOperands.size(), 1u)
        << context << ": dInput and dWeights must consume one accumulated activation adjoint.";
    ASSERT_LT(sharedOperands.front(), expr.nodes.size());
    EXPECT_EQ(expr.nodes.at(sharedOperands.front()).op, ExprOp::ADD)
        << context << ": SIN and COS branch adjoints must accumulate before the projection VJP.";
}

DynamicExpression buildSingleInputSingleOutputExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto x = Expression::input("feature_input");
        auto expressionOutputs = Expression::outputs({{"feature_output", x + 1.5f}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}


// feature_output = einsum("bf,bf->bf", x, x): x squared through an einsum stage, the one operand passed twice. Built
// from an ExpressionDefinition, so the CustomLayer reads the einsum back from its saved form.
DynamicExpression buildEinsumSquareExpression() {
    const Expression x = Expression::input("feature_input", DataType::FP32, DataType::FP32);
    ExpressionDefinition definition =
        ExpressionDefinition::fromOutputs(Expression::outputs({{"feature_output", Expression::einsum("bf,bf->bf", {x, x})}}));
    return DynamicExpression::fromExpressionDefinition(std::move(definition));
}

DynamicExpression buildCudaSquareWithExplicitBackwardExpression() {
    auto backward = CudaKernelExpression::builder("custom_layer_square_backward")
                        .source(R"cuda(
extern "C" __global__
void custom_layer_square_backward_kernel(const float* feature_input,
                                         const float* upstream_gradient,
                                         float* feature_input_grad,
                                         int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        feature_input_grad[i] = 2.0f * feature_input[i] * upstream_gradient[i];
    }
}
)cuda")
                        .entry("custom_layer_square_backward_kernel")
                        .input("feature_input", DataType::FP32)
                        .input("upstream_gradient", DataType::FP32)
                        .outputLike("feature_input_grad", DataType::FP32, "feature_input")
                        .scalar("n", DataType::INT64, CudaKernelExpression::DimExpr::numel("feature_input_grad"))
                        .launchGrid1D(CudaKernelExpression::DimExpr::numel("feature_input_grad"), 128)
                        .build();

    auto forward = CudaKernelExpression::builder("custom_layer_square")
                       .source(R"cuda(
extern "C" __global__
void custom_layer_square_kernel(const float* feature_input, float* feature_output, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        feature_output[i] = feature_input[i] * feature_input[i];
    }
}
)cuda")
                       .entry("custom_layer_square_kernel")
                       .input("feature_input", DataType::FP32)
                       .outputLike("feature_output", DataType::FP32, "feature_input")
                       .scalar("n", DataType::INT64, CudaKernelExpression::DimExpr::numel("feature_output"))
                       .launchGrid1D(CudaKernelExpression::DimExpr::numel("feature_output"), 128)
                       .backward("feature_output",
                                 std::move(backward),
                                 "upstream_gradient",
                                 {{"feature_input_grad", "feature_input"}})
                       .build();

    ExpressionDefinition definition = ExpressionDefinition::fromOutputs(
        forward.apply({{"feature_input", Expression::input("feature_input", DataType::FP32, DataType::FP32)}}));
    return DynamicExpression::fromExpressionDefinition(std::move(definition));
}

DynamicExpression buildEvaluationVariantExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto x = Expression::input("feature_input");
        auto trainingOutputs = Expression::outputs({{"feature_output", x + 1.0f}});
        auto validationOutputs = Expression::outputs({{"feature_output", x + 10.0f}});
        DynamicExpressionBuild build{
            std::make_shared<FusedEquation>(FusedEquation::compile(trainingOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
        constexpr DynamicExpressionVariantId evaluationVariant = 1;
        build.execution_variants.emplace(evaluationVariant,
                                         DynamicExpressionVariant{
                                             .equation = std::make_shared<FusedEquation>(
                                                 FusedEquation::compile(validationOutputs.physicalOutputs(), placement.getDeviceNum())),
                                             .tensor_scalar_inputs = {},
                                             .pre_forward_hook = {},
                                             .supports_backward = false,
                                         });
        build.evaluation_variant_id = evaluationVariant;
        return build;
    });
}

DynamicExpression buildBackwardCapableVariantExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto x = Expression::input("feature_input");
        auto primaryOutputs = Expression::outputs({{"feature_output", x * 2.0f}});
        auto alternateOutputs = Expression::outputs({{"feature_output", x * x}});
        DynamicExpressionBuild build{
            std::make_shared<FusedEquation>(FusedEquation::compile(primaryOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
        constexpr DynamicExpressionVariantId alternateVariant = 7;
        build.execution_variants.emplace(alternateVariant,
                                         DynamicExpressionVariant{
                                             .equation = std::make_shared<FusedEquation>(
                                                 FusedEquation::compile(alternateOutputs.physicalOutputs(), placement.getDeviceNum())),
                                             .tensor_scalar_inputs = {},
                                             .pre_forward_hook = {},
                                             .supports_backward = true,
                                         });
        return build;
    });
}

DynamicExpression buildFlopDistinctTrainingVariantExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        const Expression x = Expression::input("feature_input", DataType::FP32, DataType::FP32);
        const Outputs primaryOutputs = Expression::outputs({{"feature_output", x * 2.0f}});

        // Deliberately make the alternate variant substantially more expensive
        // in both forward and backward so stale primary-variant accounting cannot
        // accidentally satisfy this regression.
        const Expression alternate = x.sin().exp() + x.cos();
        const Outputs alternateOutputs = Expression::outputs({{"feature_output", alternate}});

        DynamicExpressionBuild build{
            std::make_shared<FusedEquation>(FusedEquation::compile(primaryOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
        constexpr DynamicExpressionVariantId alternateVariant = 7;
        build.execution_variants.emplace(alternateVariant,
                                         DynamicExpressionVariant{
                                             .equation = std::make_shared<FusedEquation>(
                                                 FusedEquation::compile(alternateOutputs.physicalOutputs(), placement.getDeviceNum())),
                                             .tensor_scalar_inputs = {},
                                             .pre_forward_hook = {},
                                             .supports_backward = true,
                                         });
        return build;
    });
}

DynamicExpression buildFlopDistinctEvaluationVariantExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        const Expression x = Expression::input("feature_input", DataType::FP32, DataType::FP32);
        const Outputs trainingOutputs = Expression::outputs({{"feature_output", x + 1.0f}});
        const Outputs evaluationOutputs = Expression::outputs({{"feature_output", x.sin().exp() + x.cos()}});

        DynamicExpressionBuild build{
            std::make_shared<FusedEquation>(FusedEquation::compile(trainingOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
        constexpr DynamicExpressionVariantId evaluationVariant = 11;
        build.execution_variants.emplace(evaluationVariant,
                                         DynamicExpressionVariant{
                                             .equation = std::make_shared<FusedEquation>(
                                                 FusedEquation::compile(evaluationOutputs.physicalOutputs(), placement.getDeviceNum())),
                                             .tensor_scalar_inputs = {},
                                             .pre_forward_hook = {},
                                             .supports_backward = false,
                                         });
        build.evaluation_variant_id = evaluationVariant;
        return build;
    });
}

DynamicExpression buildTailSliceExpression(const TensorPlacement& placement) {
    return DynamicExpression(
        {"x"},
        {"y"},
        [placement](const DynamicExpression::TensorMap& inputs,
                    const DynamicExpression::TensorMap& outputs,
                    Stream& stream) -> DynamicExpressionBuild {
            const Tensor& input = inputs.at("x");
            const std::vector<uint64_t> dims = input.getDimensions();
            if (dims.size() != 3 || dims[1] < 3) {
                throw std::runtime_error("buildTailSliceExpression expects [batch, sequence>=3, channels].");
            }
            const std::vector<uint64_t> strides = input.getStridesElements();
            auto x = Expression::input("x");
            auto y = x.stridedView({dims[0], 3, dims[2]}, strides, (dims[1] - 3) * strides[1]);
            auto expressionOutputs = Expression::outputs({{"y", y}});
            auto definition = std::make_shared<ExpressionDefinition>(ExpressionDefinition::fromOutputs(expressionOutputs));
            return DynamicExpressionBuild{
                .equation = std::make_shared<FusedEquation>(FusedEquation::compile(definition->outputs, placement.getDeviceNum())),
                .stamp_inputs = inputs,
                .tensor_scalar_inputs = {},
                .preallocated_outputs = outputs,
                .requested_output_shapes = {},
                .pre_forward_hook = {},
                .serialized_definition = definition,
            };
        });
}

DynamicExpression buildPreForwardOnlyInputExpression(const TensorPlacement& placement) {
    return DynamicExpression(
        {"x", "control"},
        {"y"},
        [placement](const DynamicExpression::TensorMap& inputs,
                    const DynamicExpression::TensorMap& outputs,
                    Stream& stream) -> DynamicExpressionBuild {
            (void)stream;
            auto x = Expression::input("x", DataType::FP32, DataType::FP32);
            auto expressionOutputs = Expression::outputs({{"y", x + 1.0f}});
            DynamicExpressionBuild build{
                .equation = std::make_shared<FusedEquation>(
                    FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
                .stamp_inputs = {{"x", inputs.at("x")}},
                .tensor_scalar_inputs = {},
                .preallocated_outputs = outputs,
                .requested_output_shapes = {},
                .pre_forward_hook = [control = inputs.at("control")](Stream& runStream) {
                    // The hook dependency is intentionally not an equation root. Merely
                    // retaining it here models operations such as ragged Attention RoPE,
                    // where the hook consumes one public input to populate a separate
                    // internal equation input before execution.
                    (void)control;
                    (void)runStream;
                },
            };
            build.pre_forward_only_inputs.emplace("control", inputs.at("control"));
            return build;
        });
}

DynamicExpression buildBf16BroadcastContextExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        // Deliberately leave feature-input dtype annotations unspecified.  Python
        // CustomLayerBuildContext.input() has this same contract, and CustomLayer
        // must specialize the forward graph from the concrete runtime tensors before
        // asking AutoDiff to choose gradient materialization dtypes.
        auto futureTokens = Expression::input("future_tokens");
        auto seriesContext = Expression::input("series_context");
        auto broadcastContext = seriesContext.unsqueeze({1});
        auto expressionOutputs = Expression::outputs({{"feature_output", futureTokens + broadcastContext}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

DynamicExpression buildPromotedBf16SquareExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        // Mirror the ProductTransformer diagnostic pattern: physical BF16 storage is
        // intentionally promoted to an FP32 logical value for the CustomLayer compute.
        // Backward still has to return the graph-boundary dInput in BF16 storage.
        auto values = Expression::input("values", DataType::FP32, DataType::FP32);
        auto expressionOutputs = Expression::outputs({{"square", values * values}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

DynamicExpression buildTwoInputTwoOutputExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto lhs = Expression::input("lhs");
        auto rhs = Expression::input("rhs");
        auto expressionOutputs = Expression::outputs({
            {"sum", lhs + rhs},
            {"diff", lhs - rhs},
        });
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

DynamicExpression buildTwoInputParameterizedExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto lhs = Expression::input("lhs");
        auto rhs = Expression::input("rhs");
        auto bias = Expression::input("bias");
        auto expressionOutputs = Expression::outputs({{"out", lhs + rhs + bias}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

DynamicExpression buildSharedScaleBiasTwoInputTwoOutputExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto x = Expression::input("x");
        auto y = Expression::input("y");
        auto scale = Expression::input("scale");
        auto bias = Expression::input("bias");
        auto expressionOutputs = Expression::outputs({
            {"out_x", x * scale + bias},
            {"out_y", y * scale + bias},
        });
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

DynamicExpression buildAuthoredDuplicateCseExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
        const Expression a = x.sin().exp();
        const Expression b = x.sin().cos();
        const Outputs expressionOutputs = Expression::outputs({{"a", a}, {"b", b}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

DynamicExpression buildSingleInputScaleExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto x = Expression::input("x");
        auto scale = Expression::input("scale");
        auto expressionOutputs = Expression::outputs({{"out", x * scale}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

DynamicExpression buildConditionalScaleExpression(const TensorPlacement& placement) {
    return DynamicExpression(
        {"x", "scale"},
        {"out"},
        [placement](const DynamicExpression::TensorMap& inputs,
                    const DynamicExpression::TensorMap& outputs,
                    Stream& stream) -> DynamicExpressionBuild {
            (void)stream;
            auto x = Expression::input("x", DataType::FP32, DataType::FP32);
            auto scale = Expression::input("scale", DataType::FP32, DataType::FP32);
            auto predicate = x.reduce_sum().greaterThan(Expression::constantScalar(0.0));
            Outputs conditional = Outputs::conditional(
                predicate,
                Expression::outputs({{"out", x * scale}}),
                Expression::outputs({{"out", x * scale * Expression::constantScalar(2.0)}}));
            return DynamicExpressionBuild{
                std::make_shared<FusedEquation>(FusedEquation::compile(conditional.physicalOutputs(), placement.getDeviceNum())),
                inputs,
                {},
                outputs,
                {}};
        });
}

DynamicExpression buildConditionalBranchLocalScaleExpression(const TensorPlacement& placement) {
    return DynamicExpression(
        {"x", "scale_a", "scale_b"},
        {"out"},
        [placement](const DynamicExpression::TensorMap& inputs,
                    const DynamicExpression::TensorMap& outputs,
                    Stream& stream) -> DynamicExpressionBuild {
            (void)stream;
            const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
            const Expression scaleA = Expression::input("scale_a", DataType::FP32, DataType::FP32);
            const Expression scaleB = Expression::input("scale_b", DataType::FP32, DataType::FP32);
            const Expression predicate = x.reduce_sum().greaterThan(Expression::constantScalar(0.0));
            const Outputs conditional = Outputs::conditional(
                predicate,
                Expression::outputs({{"out", x.exp() * scaleA}}),
                Expression::outputs({{"out", x.tanh() * scaleB}}));
            return DynamicExpressionBuild{
                std::make_shared<FusedEquation>(
                    FusedEquation::compile(conditional.physicalOutputs(), placement.getDeviceNum())),
                inputs,
                {},
                outputs,
                {}};
        });
}

DynamicExpression buildConditionalSavedForwardExpression(const TensorPlacement& placement) {
    return DynamicExpression(
        {"x"},
        {"out"},
        [placement](const DynamicExpression::TensorMap& inputs,
                    const DynamicExpression::TensorMap& outputs,
                    Stream& stream) -> DynamicExpressionBuild {
            (void)stream;
            auto x = Expression::input("x", DataType::FP32, DataType::FP32);
            auto predicate = x.reduce_sum().greaterThan(Expression::constantScalar(0.0));
            Outputs conditional = Outputs::conditional(
                predicate,
                Expression::outputs({{"out", x.exp()}}),
                Expression::outputs({{"out", x.tanh()}}));
            return DynamicExpressionBuild{
                std::make_shared<FusedEquation>(
                    FusedEquation::compile(conditional.physicalOutputs(), placement.getDeviceNum())),
                inputs,
                {},
                outputs,
                {}};
        });
}

DynamicExpression buildConditionalCudaSquareWithExplicitBackwardExpression(const TensorPlacement& placement) {
    auto backward = CudaKernelExpression::builder("conditional_custom_layer_square_backward")
                        .source(R"cuda(
extern "C" __global__
void conditional_custom_layer_square_backward_kernel(const float* x,
                                                      const float* upstream_gradient,
                                                      float* x_grad,
                                                      int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x_grad[i] = 2.0f * x[i] * upstream_gradient[i];
    }
}
)cuda")
                        .entry("conditional_custom_layer_square_backward_kernel")
                        .input("x", DataType::FP32)
                        .input("upstream_gradient", DataType::FP32)
                        .outputLike("x_grad", DataType::FP32, "x")
                        .scalar("n", DataType::INT64, CudaKernelExpression::DimExpr::numel("x_grad"))
                        .launchGrid1D(CudaKernelExpression::DimExpr::numel("x_grad"), 128)
                        .build();

    auto forward = CudaKernelExpression::builder("conditional_custom_layer_square")
                       .source(R"cuda(
extern "C" __global__
void conditional_custom_layer_square_kernel(const float* x, float* y, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = x[i] * x[i];
    }
}
)cuda")
                       .entry("conditional_custom_layer_square_kernel")
                       .input("x", DataType::FP32)
                       .outputLike("y", DataType::FP32, "x")
                       .scalar("n", DataType::INT64, CudaKernelExpression::DimExpr::numel("y"))
                       .launchGrid1D(CudaKernelExpression::DimExpr::numel("y"), 128)
                       .backward("y", std::move(backward), "upstream_gradient", {{"x_grad", "x"}})
                       .build();

    return DynamicExpression(
        {"x"},
        {"y"},
        [placement, forward = std::move(forward)](const DynamicExpression::TensorMap& inputs,
                                                  const DynamicExpression::TensorMap& outputs,
                                                  Stream& stream) -> DynamicExpressionBuild {
            (void)stream;
            auto x = Expression::input("x", DataType::FP32, DataType::FP32);
            auto predicate = x.reduce_sum().greaterThan(Expression::constantScalar(0.0));
            Outputs conditional = Outputs::conditional(
                predicate,
                forward.apply({{"x", x}}),
                Expression::outputs({{"y", x * Expression::constantScalar(3.0)}}));
            return DynamicExpressionBuild{
                std::make_shared<FusedEquation>(FusedEquation::compile(conditional.physicalOutputs(), placement.getDeviceNum())),
                inputs,
                {},
                outputs,
                {}};
        });
}

DynamicExpression buildSingleInputScaleVariantExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto x = Expression::input("x");
        auto scale = Expression::input("scale");
        auto primaryOutputs = Expression::outputs({{"out", x * scale}});
        auto alternateOutputs = Expression::outputs({{"out", x * scale * scale}});
        DynamicExpressionBuild build{
            std::make_shared<FusedEquation>(FusedEquation::compile(primaryOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
        constexpr DynamicExpressionVariantId alternateVariant = 7;
        build.execution_variants.emplace(alternateVariant,
                                         DynamicExpressionVariant{
                                             .equation = std::make_shared<FusedEquation>(
                                                 FusedEquation::compile(alternateOutputs.physicalOutputs(), placement.getDeviceNum())),
                                             .tensor_scalar_inputs = {},
                                             .pre_forward_hook = {},
                                             .supports_backward = true,
                                         });
        return build;
    });
}

DynamicExpression buildSquaredErrorLossExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto predictions = Expression::input("predictions");
        auto labels = Expression::input("labels");
        auto diff = predictions - labels;
        auto expressionOutputs = Expression::outputs({{"loss", diff * diff}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

DynamicExpression buildSquaredErrorGradientExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto predictions = Expression::input("predictions");
        auto labels = Expression::input("labels");
        auto scale = Expression(2.0f);
        auto expressionOutputs = Expression::outputs({{"predictions_grad", (predictions - labels) * scale}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

// (x * y) * scale: the two inputs' gradients differ (g * scale * y, g * scale * x).
DynamicExpression buildTwoInputProductScaleExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto x = Expression::input("x");
        auto y = Expression::input("y");
        auto scale = Expression::input("scale");
        auto expressionOutputs = Expression::outputs({{"out", (x * y) * scale}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

DynamicExpression buildTwoInputSharedScaleExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto x = Expression::input("x");
        auto y = Expression::input("y");
        auto scale = Expression::input("scale");
        auto expressionOutputs = Expression::outputs({{"out", (x + y) * scale}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

DynamicExpression buildThreeInputThreeOutputExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto a = Expression::input("a");
        auto b = Expression::input("b");
        auto c = Expression::input("c");
        auto expressionOutputs = Expression::outputs({
            {"out_a", a + 1.0f},
            {"out_b", b + 2.0f},
            {"out_c", c + 3.0f},
        });
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

TEST(CustomLayer, SingleInputSingleOutputForwardCompatibility) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(featureIn_h, {1.0f, 2.0f, 3.0f, -4.0f, 0.5f, 7.0f});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CustomLayer custom(buildSingleInputSingleOutputExpression(gpuPlacement), gpuPlacement, {}, true);
    CountingPassthrough sink;

    input.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &custom, &sink});

    input.forward(featureIn_h, false, batchSize);

    ASSERT_EQ(sink.forwardCalls, 1);
    ASSERT_TRUE(sink.getFeatureInput().has_value());
    Tensor result_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
    const std::vector<float> actual = readCpuTensor(result_h);
    const std::vector<float> expected{2.5f, 3.5f, 4.5f, -2.5f, 2.0f, 8.5f};
    expectAllClose(actual, expected);

    cleanupLayers({&input, &custom, &sink});
}

TEST(CustomLayer, ValidationForwardUsesEvaluationVariant) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(featureIn_h, {1.0f, 2.0f, 3.0f, -4.0f, 0.5f, 7.0f});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CustomLayer custom(buildEvaluationVariantExpression(gpuPlacement), gpuPlacement, {}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &custom, &sink});

    input.forward(featureIn_h, false, batchSize);
    ASSERT_TRUE(sink.getFeatureInput().has_value());
    Tensor trainingResult_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(trainingResult_h), {2.0f, 3.0f, 4.0f, -3.0f, 1.5f, 8.0f});

    input.forward(featureIn_h, true, batchSize);
    ASSERT_TRUE(sink.getFeatureInput().has_value());
    Tensor validationResult_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(validationResult_h), {11.0f, 12.0f, 13.0f, 6.0f, 10.5f, 17.0f});

    EXPECT_EQ(sink.forwardCalls, 2);
    cleanupLayers({&input, &custom, &sink});
}

TEST(CustomLayer, InferenceOnlyUsesEvaluationVariant) {
    const uint64_t batchSize = 1;
    const uint64_t features = 2;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(featureIn_h, {2.0f, -3.0f});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CustomLayer custom(buildEvaluationVariantExpression(gpuPlacement), gpuPlacement, {}, true);
    CountingPassthrough sink;

    input.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &custom, &sink});

    input.forward(featureIn_h, false, batchSize);
    ASSERT_TRUE(sink.getFeatureInput().has_value());
    Tensor result_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(result_h), {12.0f, 7.0f});

    cleanupLayers({&input, &custom, &sink});
}


TEST(CustomLayer, CudaKernelExplicitBackwardPropagatesNumericallyThroughCustomLayer) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(featureIn_h, {1.0f, -2.0f, 3.0f, 4.0f, -5.0f, 6.0f});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    CustomLayer custom(buildCudaSquareWithExplicitBackwardExpression(), gpuPlacement, {}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    input.forward(featureIn_h, false, batchSize);
    ASSERT_TRUE(sink.getFeatureInput().has_value());
    Tensor result_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(result_h), {1.0f, 4.0f, 9.0f, 16.0f, 25.0f, 36.0f});

    Tensor gradOut_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOut_h, {0.5f, 1.0f, -2.0f, 3.0f, -0.25f, 4.0f});
    ASSERT_TRUE(sink.getErrorOutput().has_value());
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();

    sink.backward(sink.getErrorOutput(), batchSize);
    ASSERT_EQ(bridge.backwardCalls, 1);
    ASSERT_EQ(custom.getErrorOutputs().size(), 1u);
    ASSERT_TRUE(custom.getErrorOutputs()[0].has_value());
    Tensor inputGradient_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(inputGradient_h), {1.0f, -4.0f, -12.0f, 24.0f, 2.5f, 48.0f});

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

// Expression::einsum inside a CustomLayer: the forward runs the einsum stage, and the backward the einsum's gradient
// stages, each operand's term (2 x dy, the one input passed twice) summed.
TEST(CustomLayer, EinsumForwardAndBackwardRunNumericallyThroughCustomLayer) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(featureIn_h, {1.0f, -2.0f, 3.0f, 4.0f, -5.0f, 6.0f});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    CustomLayer custom(buildEinsumSquareExpression(), gpuPlacement, {}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    input.forward(featureIn_h, false, batchSize);
    ASSERT_TRUE(sink.getFeatureInput().has_value());
    Tensor result_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(result_h), {1.0f, 4.0f, 9.0f, 16.0f, 25.0f, 36.0f});

    Tensor gradOut_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOut_h, {0.5f, 1.0f, -2.0f, 3.0f, -0.25f, 4.0f});
    ASSERT_TRUE(sink.getErrorOutput().has_value());
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();

    sink.backward(sink.getErrorOutput(), batchSize);
    ASSERT_EQ(bridge.backwardCalls, 1);
    ASSERT_EQ(custom.getErrorOutputs().size(), 1u);
    ASSERT_TRUE(custom.getErrorOutputs()[0].has_value());
    Tensor inputGradient_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(inputGradient_h), {1.0f, -4.0f, -12.0f, 24.0f, 2.5f, 48.0f});

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(CustomLayer, BackwardCapableExecutionVariantUsesMatchingForwardAndBackwardPlans) {
    const uint64_t batchSize = 1;
    const uint64_t features = 2;
    constexpr DynamicExpressionVariantId alternateVariant = 7;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(featureIn_h, {2.0f, -3.0f});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    VariantSelectableCustomLayer custom(buildBackwardCapableVariantExpression(gpuPlacement), gpuPlacement, {}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    custom.selectTrainingVariant(alternateVariant);
    input.forward(featureIn_h, false, batchSize);

    ASSERT_TRUE(sink.getFeatureInput().has_value());
    Tensor alternateResult_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(alternateResult_h), {4.0f, 9.0f});

    EXPECT_THROW(custom.selectTrainingVariant(kPrimaryDynamicExpressionVariant), std::runtime_error)
        << "An execution variant may not change after forward until the pass has drained.";

    Tensor gradOut_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOut_h, {1.0f, 2.0f});
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();

    sink.backward(sink.getErrorOutput(), batchSize);
    ASSERT_EQ(bridge.backwardCalls, 1);
    ASSERT_TRUE(custom.getErrorOutputs()[0].has_value());
    Tensor alternateInputGradient_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(alternateInputGradient_h), {4.0f, -12.0f});

    custom.selectTrainingVariant(kPrimaryDynamicExpressionVariant);
    input.forward(featureIn_h, false, batchSize);

    ASSERT_TRUE(sink.getFeatureInput().has_value());
    Tensor primaryResult_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(primaryResult_h), {4.0f, -6.0f});

    writeCpuTensor(gradOut_h, {1.0f, 2.0f});
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();

    sink.backward(sink.getErrorOutput(), batchSize);
    ASSERT_EQ(bridge.backwardCalls, 2);
    Tensor primaryInputGradient_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(primaryInputGradient_h), {2.0f, 4.0f});

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(CustomLayer, LogicalFlopsFollowSubmittedTrainingVariant) {
    const uint64_t batchSize = 1;
    const uint64_t features = 3;
    constexpr DynamicExpressionVariantId alternateVariant = 7;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(featureIn_h, {0.25f, -0.5f, 1.0f});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    VariantSelectableCustomLayer custom(buildFlopDistinctTrainingVariantExpression(gpuPlacement), gpuPlacement, {}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    input.forward(featureIn_h, false, batchSize);
    const uint64_t primaryForwardFlops = custom.flopCountForward();
    const uint64_t primaryBackwardFlops = custom.flopCountBackward();
    ASSERT_GT(primaryForwardFlops, 0u);
    ASSERT_GT(primaryBackwardFlops, 0u);

    Tensor gradOut_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOut_h, {1.0f, 1.0f, 1.0f});
    ASSERT_TRUE(sink.getErrorOutput().has_value());
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();
    sink.backward(sink.getErrorOutput(), batchSize);

    custom.selectTrainingVariant(alternateVariant);
    input.forward(featureIn_h, false, batchSize);
    const uint64_t alternateForwardFlops = custom.flopCountForward();
    const uint64_t alternateBackwardFlops = custom.flopCountBackward();

    EXPECT_GT(alternateForwardFlops, primaryForwardFlops)
        << "Forward logical FLOPs must follow the execution variant submitted for this pass.";
    EXPECT_GT(alternateBackwardFlops, primaryBackwardFlops)
        << "Backward logical FLOPs must match the forward variant whose retained state owns this pass.";

    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();
    sink.backward(sink.getErrorOutput(), batchSize);

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(CustomLayer, ForwardFlopsRetainSubmittedEvaluationVariantAfterForwardOnlyReset) {
    const uint64_t batchSize = 1;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(featureIn_h, {0.25f, -0.5f, 1.0f});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CustomLayer custom(buildFlopDistinctEvaluationVariantExpression(gpuPlacement), gpuPlacement, {}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &custom, &sink});

    const uint64_t primaryForwardFlops = custom.flopCountForward();
    ASSERT_GT(primaryForwardFlops, 0u);

    // Validation clears forwardVariantThisPass immediately because there is no
    // matching backward drain. Logical-work accounting still needs the post-submit
    // query to see the evaluation variant that actually executed.
    input.forward(featureIn_h, true, batchSize);
    const uint64_t evaluationForwardFlops = custom.flopCountForward();
    EXPECT_GT(evaluationForwardFlops, primaryForwardFlops)
        << "Post-submit validation accounting must not fall back to the primary execution variant.";

    cleanupLayers({&input, &custom, &sink});
}

TEST(CustomLayer, ForwardOnlyExecutionVariantCannotBeSelectedForTraining) {
    const uint64_t batchSize = 1;
    const uint64_t features = 2;
    constexpr DynamicExpressionVariantId evaluationVariant = 1;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    VariantSelectableCustomLayer custom(buildEvaluationVariantExpression(gpuPlacement), gpuPlacement, {}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &custom, &sink});

    EXPECT_THROW(custom.selectTrainingVariant(evaluationVariant), std::runtime_error);

    cleanupLayers({&input, &custom, &sink});
}

TEST(CustomLayer, BackwardCapableExecutionVariantUsesMatchingMaterializedOptimizerPlan) {
    const uint64_t batchSize = 2;
    const uint64_t features = 2;
    constexpr DynamicExpressionVariantId alternateVariant = 7;
    constexpr float learningRate = 0.25f;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    const std::vector<float> featureIn{1.0f, 2.0f, 3.0f, 4.0f};
    writeCpuTensor(featureIn_h, featureIn);

    const std::vector<float> initialScale{2.0f, 3.0f};
    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(9905, learningRate, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    VariantSelectableCustomLayer custom(buildSingleInputScaleVariantExpression(gpuPlacement), {"x"}, {"out"}, gpuPlacement, {scale}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value())
        << "Must allocate the reusable parameter-gradient bridge before any execution variant runs.";

    custom.selectTrainingVariant(alternateVariant);
    input.forward(featureIn_h, false, batchSize);

    ASSERT_TRUE(sink.getFeatureInput().has_value());
    Tensor result_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(result_h), {4.0f, 18.0f, 12.0f, 36.0f});

    Tensor gradOut_h(cpuPlacement, descriptor);
    const std::vector<float> outputGradient{1.0f, 1.0f, 1.0f, 1.0f};
    writeCpuTensor(gradOut_h, outputGradient);
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();

    sink.backward(sink.getErrorOutput(), batchSize);

    Tensor inputGradient_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(inputGradient_h), {4.0f, 9.0f, 4.0f, 9.0f});

    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    Stream stream = custom.getGradientUpdateStream().value();
    Tensor scaleWeights_h = copyTensorToCpu(scale->getStorage().value(), stream);
    const std::vector<float> expectedScaleGradient{16.0f, 36.0f};
    expectAllClose(readCpuTensor(scaleWeights_h), applySgdReferenceUpdate(initialScale, expectedScaleGradient, learningRate, batchSize));

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(SliceImplementation, TerminalAliasMaterializesDenseForwardOutputAndScattersBackwardGradient) {
    const uint64_t batchSize = 4;
    const uint64_t sequenceSteps = 6;
    const uint64_t channels = 2;

    TensorDescriptor inputDescriptor(DataType::FP32, {batchSize, sequenceSteps, channels});
    Tensor featureIn_h(cpuPlacement, inputDescriptor);
    std::vector<float> inputValues(batchSize * sequenceSteps * channels);
    for (uint64_t i = 0; i < inputValues.size(); ++i)
        inputValues[i] = static_cast<float>(i);
    writeCpuTensor(featureIn_h, inputValues);

    NetworkInput input(gpuPlacement, DataType::FP32, inputDescriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    CustomLayer custom(
        buildTailSliceExpression(gpuPlacement), {"x"}, {"y"}, gpuPlacement, {}, false, 7001, {{DataType::FP32, {3, channels}}});
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    input.forward(featureIn_h, false, batchSize);
    ASSERT_EQ(sink.forwardCalls, 1);
    ASSERT_TRUE(sink.getFeatureInput().has_value());
    Tensor output_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);

    std::vector<float> expectedForward;
    for (uint64_t batch = 0; batch < batchSize; ++batch) {
        const uint64_t batchOffset = batch * sequenceSteps * channels;
        for (uint64_t i = (sequenceSteps - 3) * channels; i < sequenceSteps * channels; ++i)
            expectedForward.push_back(inputValues[batchOffset + i]);
    }
    expectAllClose(readCpuTensor(output_h), expectedForward);

    TensorDescriptor outputDescriptor(DataType::FP32, {batchSize, 3, channels});
    Tensor gradOut_h(cpuPlacement, outputDescriptor);
    std::vector<float> outputGradient(batchSize * 3 * channels);
    for (uint64_t i = 0; i < outputGradient.size(); ++i)
        outputGradient[i] = static_cast<float>(i + 1);
    writeCpuTensor(gradOut_h, outputGradient);
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();

    sink.backward(sink.getErrorOutput(), batchSize);
    ASSERT_EQ(bridge.backwardCalls, 1);
    ASSERT_TRUE(custom.getErrorOutputs()[0].has_value());
    Tensor inputGradient_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);

    std::vector<float> expectedBackward(batchSize * sequenceSteps * channels, 0.0f);
    for (uint64_t batch = 0; batch < batchSize; ++batch) {
        const uint64_t sourceOffset = batch * 3 * channels;
        const uint64_t destinationOffset = batch * sequenceSteps * channels + (sequenceSteps - 3) * channels;
        for (uint64_t i = 0; i < 3 * channels; ++i)
            expectedBackward[destinationOffset + i] = outputGradient[sourceOffset + i];
    }
    expectAllClose(readCpuTensor(inputGradient_h), expectedBackward);

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(CustomLayer, ConditionalCudaBranchBackpropagatesNumericallyThroughCustomLayer) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    CustomLayer custom(buildConditionalCudaSquareWithExplicitBackwardExpression(gpuPlacement),
                       {"x"},
                       {"y"},
                       gpuPlacement,
                       {},
                       false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    auto runPass = [&](const std::vector<float>& inputValues,
                       const std::vector<float>& outputGradient,
                       const std::vector<float>& expectedForward,
                       const std::vector<float>& expectedInputGradient,
                       uint32_t expectedCalls) {
        Tensor x_h(cpuPlacement, descriptor);
        Tensor grad_h(cpuPlacement, descriptor);
        writeCpuTensor(x_h, inputValues);
        writeCpuTensor(grad_h, outputGradient);

        input.forward(x_h, false, batchSize);
        ASSERT_EQ(sink.forwardCalls, expectedCalls);
        Tensor y_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
        expectAllClose(readCpuTensor(y_h), expectedForward, 3e-5f, 3e-5f);

        sink.getErrorOutput().value().copyFromAsync(grad_h, custom.getStreams()[0]);
        custom.getStreams()[0].synchronize();
        sink.backward(sink.getErrorOutput(), batchSize);
        ASSERT_EQ(bridge.backwardCalls, expectedCalls);

        Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
        expectAllClose(readCpuTensor(xGrad_h), expectedInputGradient, 4e-5f, 4e-5f);
    };

    runPass({1.0f, -2.0f, 3.0f, 4.0f, -1.0f, 2.0f},
            {0.5f, 1.0f, -2.0f, 3.0f, -0.25f, 4.0f},
            {1.0f, 4.0f, 9.0f, 16.0f, 1.0f, 4.0f},
            {1.0f, -4.0f, -12.0f, 24.0f, 0.5f, 16.0f},
            1);
    runPass({-1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f},
            {1.0f, 2.0f, -1.0f, 0.5f, -0.25f, 3.0f},
            {-3.0f, -6.0f, -9.0f, -12.0f, -15.0f, -18.0f},
            {3.0f, 6.0f, -3.0f, 1.5f, -0.75f, 9.0f},
            2);

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(CustomLayer, ConditionalAutodiffConsumesBranchLocalRetainedForwardValues) {
    const uint64_t batchSize = 1;
    const uint64_t features = 4;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    CustomLayer custom(buildConditionalSavedForwardExpression(gpuPlacement), {"x"}, {"out"}, gpuPlacement, {}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    auto runPass = [&](const std::vector<float>& inputValues,
                       const std::vector<float>& outputGradient,
                       bool thenBranch,
                       uint32_t expectedCalls) {
        Tensor x_h(cpuPlacement, descriptor);
        Tensor grad_h(cpuPlacement, descriptor);
        writeCpuTensor(x_h, inputValues);
        writeCpuTensor(grad_h, outputGradient);

        input.forward(x_h, false, batchSize);
        ASSERT_EQ(sink.forwardCalls, expectedCalls);
        sink.getErrorOutput().value().copyFromAsync(grad_h, custom.getStreams()[0]);
        custom.getStreams()[0].synchronize();
        sink.backward(sink.getErrorOutput(), batchSize);
        ASSERT_EQ(bridge.backwardCalls, expectedCalls);

        Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
        std::vector<float> expectedGradient(inputValues.size());
        for (size_t i = 0; i < inputValues.size(); ++i) {
            if (thenBranch) {
                expectedGradient[i] = outputGradient[i] * std::exp(inputValues[i]);
            } else {
                const float t = std::tanh(inputValues[i]);
                expectedGradient[i] = outputGradient[i] * (1.0f - t * t);
            }
        }
        expectAllClose(readCpuTensor(xGrad_h), expectedGradient, 4e-5f, 4e-5f);
    };

    runPass({1.0f, -0.25f, 0.5f, 0.75f}, {0.5f, -2.0f, 1.5f, 3.0f}, true, 1);
    runPass({-1.0f, -0.5f, -0.25f, -0.75f}, {1.0f, 2.0f, -1.0f, 0.5f}, false, 2);

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(CustomLayer, ConditionalTrainingFallsBackToMaterializedCustomLossAndOptimizerGradients) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;
    const float learningRate = 0.5f;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    const std::vector<float> initialScale{1.5f, -2.0f, 0.5f};
    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(9910, learningRate, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput labelsInput(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    CustomLayer custom(buildConditionalScaleExpression(gpuPlacement), {"x"}, {"out"}, gpuPlacement, {scale}, false);
    CustomLoss loss(buildSquaredErrorLossExpression(gpuPlacement), buildSquaredErrorGradientExpression(gpuPlacement));
    CountingPassthrough lossSink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD));
    labelsInput.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::LABELS));
    loss.connectToNextLayer(&lossSink);

    compileAndInitialize({&input, &labelsInput, &gradientRivet, &bridge, &custom, &loss, &lossSink});

    EXPECT_FALSE(loss.isGradientFusedIntoDrivingLayer())
        << "Conditional CustomLayer backward should use the ordinary materialized CustomLoss gradient path.";
    ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value())
        << "Conditional parameter gradients should fall back from flat dense optimizer fusion.";

    std::vector<float> expectedScale = initialScale;
    auto runPass = [&](const std::vector<float>& inputValues,
                       const std::vector<float>& labels,
                       float branchFactor,
                       uint32_t expectedCalls) {
        Tensor x_h(cpuPlacement, descriptor);
        Tensor labels_h(cpuPlacement, descriptor);
        writeCpuTensor(x_h, inputValues);
        writeCpuTensor(labels_h, labels);

        std::vector<float> expectedLoss(inputValues.size());
        std::vector<float> expectedInputGrad(inputValues.size());
        std::vector<float> rawScaleGradient(features, 0.0f);
        for (uint64_t i = 0; i < inputValues.size(); ++i) {
            const uint64_t f = i % features;
            const float prediction = inputValues[i] * expectedScale[f] * branchFactor;
            const float diff = prediction - labels[i];
            const float predictionGrad = 2.0f * Loss::getLossScalingFactor() * diff;
            expectedLoss[i] = diff * diff;
            expectedInputGrad[i] = predictionGrad * expectedScale[f] * branchFactor;
            rawScaleGradient[f] += inputValues[i] * predictionGrad * branchFactor;
        }
        const std::vector<float> nextScale =
            applySgdReferenceUpdate(expectedScale, rawScaleGradient, learningRate, batchSize);

        input.forward(x_h, false, batchSize);
        labelsInput.forward(labels_h, false, batchSize);
        ASSERT_EQ(lossSink.forwardCalls, expectedCalls);
        ASSERT_EQ(bridge.backwardCalls, expectedCalls);

        Stream lossStream = loss.getStream();
        Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
        Tensor loss_h = copyTensorToCpu(lossSink.getFeatureInput().value(), lossStream);
        Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
        Tensor scaleGrad_h = copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);
        Tensor scaleWeights_h = copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream);

        expectAllClose(readCpuTensor(loss_h), expectedLoss, 3e-5f, 3e-5f);
        expectAllClose(readCpuTensor(xGrad_h), expectedInputGrad, 4e-5f, 4e-5f);
        expectAllClose(readCpuTensor(scaleGrad_h), rawScaleGradient, 5e-5f, 5e-5f);
        expectAllClose(readCpuTensor(scaleWeights_h), nextScale, 5e-5f, 5e-5f);
        expectedScale = nextScale;
    };

    runPass({1.0f, 2.0f, -1.0f, 0.5f, -2.0f, 3.0f},
            {0.0f, -1.0f, 2.0f, 1.0f, -2.0f, 4.0f},
            1.0f,
            1);
    runPass({-1.0f, -2.0f, -0.5f, -3.0f, -1.5f, -2.0f},
            {0.5f, -1.5f, 1.0f, -2.0f, 0.25f, -0.75f},
            2.0f,
            2);

    cleanupLayers({&input, &labelsInput, &gradientRivet, &bridge, &custom, &loss, &lossSink});
}

TEST(CustomLayer, ConditionalSharedBackwardOwnsDxAndBranchLocalParameterGradientsAcrossApplications) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    const std::vector<float> initialScaleA{2.0f, -3.0f, 4.0f};
    const std::vector<float> initialScaleB{-5.0f, 6.0f, 7.0f};
    auto scaleA = std::make_shared<FixedVectorParameter>("scale_a", initialScaleA, true);
    auto scaleB = std::make_shared<FixedVectorParameter>("scale_b", initialScaleB, true);
    // Keep weights fixed so both passes can independently validate clear/accumulate
    // semantics while inspecting the raw materialized gradients.
    scaleA->setOptimizer(
        std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99120, 0.0f, 0.0f, 0.0f, false)));
    scaleB->setOptimizer(
        std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99121, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput input0(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput input1(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet rivet0, rivet1;
    CountingPassthrough bridge0, bridge1;
    SharedBackwardInspectableCustomLayer custom(
        buildConditionalBranchLocalScaleExpression(gpuPlacement),
        {"x"},
        {"out"},
        gpuPlacement,
        {scaleA, scaleB},
        false);
    CountingPassthrough sink0, sink1;

    input0.connectToNextLayer(&rivet0);
    rivet0.connectToNextLayer(&bridge0);
    input1.connectToNextLayer(&rivet1);
    rivet1.connectToNextLayer(&bridge1);
    bridge0.connectToNextLayer(&custom, 0, 0);
    bridge1.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&sink0, 0, 0);
    custom.connectToNextLayer(&sink1, 1, 0);
    compileAndInitialize(
        {&input0, &input1, &rivet0, &rivet1, &bridge0, &bridge1, &custom, &sink0, &sink1});

    ASSERT_TRUE(scaleA->getOptimizer()->getWeightsGradient().has_value());
    ASSERT_TRUE(scaleB->getOptimizer()->getWeightsGradient().has_value());
    ASSERT_EQ(custom.sharedBackwardBuilds().size(), 4u)
        << "Must build clear+accumulate shared conditional VJPs for both applications.";
    ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 4u)
        << "Must stamp clear+accumulate shared conditional plans for both applications.";
    for (const auto& build : custom.sharedBackwardBuilds()) {
        EXPECT_TRUE(build.backwardBuild.outputs.isConditional());
        if (!build.accumulateWrtNames.empty()) {
            EXPECT_TRUE(build.accumulateWrtNames.contains("scale_a"));
            EXPECT_TRUE(build.accumulateWrtNames.contains("scale_b"));
            EXPECT_FALSE(build.accumulateWrtNames.contains("x"));
        }
    }

    auto runPass = [&](const std::vector<float>& x0Values,
                       const std::vector<float>& x1Values,
                       const std::vector<float>& grad0Values,
                       const std::vector<float>& grad1Values,
                       bool app0ThenBranch,
                       bool app1ThenBranch,
                       bool backwardApp1First,
                       uint32_t expectedCallCount) {
        Tensor x0_h(cpuPlacement, descriptor);
        Tensor x1_h(cpuPlacement, descriptor);
        Tensor grad0_h(cpuPlacement, descriptor);
        Tensor grad1_h(cpuPlacement, descriptor);
        writeCpuTensor(x0_h, x0Values);
        writeCpuTensor(x1_h, x1Values);
        writeCpuTensor(grad0_h, grad0Values);
        writeCpuTensor(grad1_h, grad1Values);

        input0.forward(x0_h, false, batchSize);
        input1.forward(x1_h, false, batchSize);
        ASSERT_EQ(sink0.forwardCalls, expectedCallCount);
        ASSERT_EQ(sink1.forwardCalls, expectedCallCount);

        sink0.getErrorOutput().value().copyFromAsync(grad0_h, custom.getStreams()[0]);
        sink1.getErrorOutput().value().copyFromAsync(grad1_h, custom.getStreams()[1]);
        custom.getStreams()[0].synchronize();
        custom.getStreams()[1].synchronize();

        if (backwardApp1First) {
            sink1.backward(sink1.getErrorOutput(), batchSize);
            sink0.backward(sink0.getErrorOutput(), batchSize);
        } else {
            sink0.backward(sink0.getErrorOutput(), batchSize);
            sink1.backward(sink1.getErrorOutput(), batchSize);
        }
        ASSERT_EQ(bridge0.backwardCalls, expectedCallCount);
        ASSERT_EQ(bridge1.backwardCalls, expectedCallCount);

        std::vector<float> expectedDx0(x0Values.size());
        std::vector<float> expectedDx1(x1Values.size());
        std::vector<float> expectedScaleAGrad(features, 0.0f);
        std::vector<float> expectedScaleBGrad(features, 0.0f);
        for (size_t i = 0; i < x0Values.size(); ++i) {
            const size_t f = i % features;
            if (app0ThenBranch) {
                const float activation = std::exp(x0Values[i]);
                expectedDx0[i] = grad0Values[i] * initialScaleA[f] * activation;
                expectedScaleAGrad[f] += activation * grad0Values[i];
            } else {
                const float activation = std::tanh(x0Values[i]);
                expectedDx0[i] = grad0Values[i] * initialScaleB[f] * (1.0f - activation * activation);
                expectedScaleBGrad[f] += activation * grad0Values[i];
            }
        }
        for (size_t i = 0; i < x1Values.size(); ++i) {
            const size_t f = i % features;
            if (app1ThenBranch) {
                const float activation = std::exp(x1Values[i]);
                expectedDx1[i] = grad1Values[i] * initialScaleA[f] * activation;
                expectedScaleAGrad[f] += activation * grad1Values[i];
            } else {
                const float activation = std::tanh(x1Values[i]);
                expectedDx1[i] = grad1Values[i] * initialScaleB[f] * (1.0f - activation * activation);
                expectedScaleBGrad[f] += activation * grad1Values[i];
            }
        }

        expectAllClose(
            readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0])),
            expectedDx0);
        expectAllClose(
            readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[1])),
            expectedDx1);

        Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
        expectAllClose(
            readCpuTensor(copyTensorToCpu(scaleA->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream)),
            expectedScaleAGrad);
        expectAllClose(
            readCpuTensor(copyTensorToCpu(scaleB->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream)),
            expectedScaleBGrad);
    };

    // App1/else arrives first and owns clear: scale_a must become zero there;
    // app0/then then accumulates scale_a without clobbering scale_b.
    runPass({1.0f, 2.0f, 3.0f, 0.5f, 1.5f, 2.5f},
            {-1.0f, -2.0f, -3.0f, -0.5f, -1.5f, -2.5f},
            {0.5f, -1.0f, 2.0f, 1.5f, 0.25f, -0.5f},
            {-2.0f, 1.0f, 0.5f, 3.0f, -1.0f, 2.0f},
            true,
            false,
            true,
            1);

    // Reverse both branch roles and arrival order on a fresh pass. App0/else now
    // owns clear, so scale_a must again be explicitly zeroed before app1/then
    // accumulates it while preserving scale_b.
    runPass({-2.0f, -1.0f, -0.5f, -3.0f, -2.0f, -1.0f},
            {2.0f, 1.0f, 0.5f, 3.0f, 2.0f, 1.0f},
            {1.0f, 0.5f, -1.0f, 2.0f, 1.5f, 0.25f},
            {-0.5f, 2.0f, 1.0f, -1.0f, 0.75f, 3.0f},
            false,
            true,
            false,
            2);

#ifdef THOR_DEBUG
    const auto app0Diagnostic = custom.genericSharedBackwardDebugDiagnostic(0);
    const auto app1Diagnostic = custom.genericSharedBackwardDebugDiagnostic(1);
    ASSERT_TRUE(app0Diagnostic.has_value());
    ASSERT_TRUE(app1Diagnostic.has_value());
    EXPECT_EQ(app0Diagnostic->clearExecutionCount, 1u);
    EXPECT_EQ(app0Diagnostic->accumulateExecutionCount, 1u);
    EXPECT_EQ(app1Diagnostic->clearExecutionCount, 1u);
    EXPECT_EQ(app1Diagnostic->accumulateExecutionCount, 1u);
#endif

    cleanupLayers(
        {&input0, &input1, &rivet0, &rivet1, &bridge0, &bridge1, &custom, &sink0, &sink1});
}

TEST(CustomLayer, CombinedRmsNormBuildOwnsDxAndDscaleInOnePhysicalBackwardStage) {
    const uint64_t batchSize = 2;
    const uint64_t features = 8;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    std::vector<float> initialScale(features, 1.0f);
    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99001, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    SharedBackwardInspectableCustomLayer custom(
        buildRmsNormSharedBackwardExpression(gpuPlacement, features),
        {"x"},
        {"out"},
        gpuPlacement,
        {scale},
        false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    ASSERT_EQ(custom.sharedBackwardBuilds().size(), 1u)
        << "Should not build an unreachable accumulate VJP for a single-application layer.";

    const auto& clear = clearSharedBackwardBuild(custom);
    EXPECT_TRUE(clear.accumulateWrtNames.empty());
    ASSERT_NE(clear.backwardBuild.outputs.expr, nullptr);

    bool sawDx = false;
    bool sawDscale = false;
    for (const NamedOutput& output : clear.backwardBuild.outputs.outputs) {
        sawDx = sawDx || output.name == "x_grad";
        sawDscale = sawDscale || output.name == "scale_grad";
    }
    EXPECT_TRUE(sawDx);
    EXPECT_TRUE(sawDscale);

    size_t dxRoutes = 0;
    size_t dscaleRoutes = 0;
    for (const ExprNode& node : clear.backwardBuild.outputs.expr->nodes) {
        dxRoutes += node.op == ExprOp::RMSNORM_BACKWARD_X ? 1u : 0u;
        dscaleRoutes += node.op == ExprOp::RMSNORM_BACKWARD_SCALE ? 1u : 0u;
    }
    EXPECT_EQ(dxRoutes, 1u);
    EXPECT_EQ(dscaleRoutes, 1u);

    const std::vector<PhysicalExecutionStage> stages =
        planStagesForTest(clear.backwardBuild.outputs);
    size_t rmsBackwardStages = 0;
    for (const PhysicalExecutionStage& stage : stages) {
        if (stage.kind == PhysicalExecutionStage::Kind::RmsNormBackward) {
            ++rmsBackwardStages;
            EXPECT_EQ(stage.outputs.size(), 2u)
                << "One physical RmsNormBackward stage should own both dX and dScale.";
        }
    }
    EXPECT_EQ(rmsBackwardStages, 1u)
        << "Combined CustomLayer VJP must collapse RMSNorm dX/dScale into one physical backward stage.";

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(CustomLayer, CombinedRmsNormPlansStampAgainstRealDxAndDscaleDestinations) {
    const uint64_t batchSize = 2;
    const uint64_t features = 8;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    auto scale = std::make_shared<FixedVectorParameter>("scale", std::vector<float>(features, 1.0f), true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99101, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    SharedBackwardInspectableCustomLayer custom(
        buildRmsNormSharedBackwardExpression(gpuPlacement, features),
        {"x"},
        {"out"},
        gpuPlacement,
        {scale},
        false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 1u)
        << "Should stamp only the reachable clear shared VJP for a single-application layer.";

    const auto& clear = clearStampedSharedBackwardPlan(custom);
    ASSERT_NE(clear.backwardPlan, nullptr);
    EXPECT_TRUE(clear.accumulateWrtNames.empty());
    EXPECT_EQ(custom.flopCountBackward(), clear.backwardPlan->flopCount())
        << "Single-application backward FLOP accounting must report the only runnable shared plan.";

    size_t clearRmsBackwardStages = 0;
    for (const std::string& stageKind : clear.backwardPlan->stageKindNames()) {
        clearRmsBackwardStages += stageKind == "RmsNormBackward" ? 1u : 0u;
    }
    EXPECT_EQ(clearRmsBackwardStages, 1u)
        << "The stamped clear shared plan must preserve the one-physical-RMSNorm-backward structure.";

    ASSERT_EQ(custom.getErrorOutputs().size(), 1u);
    ASSERT_TRUE(custom.getErrorOutputs()[0].has_value());
    ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value());
    EXPECT_EQ(clear.backwardPlan->output("x_grad").getTensorId(),
              custom.getErrorOutputs()[0].value().getTensorId());
    EXPECT_EQ(clear.backwardPlan->output("scale_grad").getTensorId(),
              scale->getOptimizer()->getWeightsGradient().value().getTensorId());

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}


TEST(CustomLayer, GenericRmsNormExecutesOneRealForwardAndOneSharedBackward) {
    const uint64_t batchSize = 2;
    const uint64_t features = 8;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(
        featureIn_h,
        {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f,
         -1.0f, 0.5f, 2.0f, -2.5f, 3.0f, -3.5f, 4.0f, -4.5f});

    auto scale = std::make_shared<FixedVectorParameter>(
        "scale", std::vector<float>(features, 1.0f), true);
    scale->setOptimizer(
        std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99102, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    SharedBackwardInspectableCustomLayer custom(
        buildRmsNormSharedBackwardExpression(gpuPlacement, features),
        {"x"},
        {"out"},
        gpuPlacement,
        {scale},
        false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 1u);
    ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value());

#ifdef THOR_DEBUG
    resetExpressionTestExecutionCounters();
#endif
    input.forward(featureIn_h, false, batchSize);
    ASSERT_EQ(sink.forwardCalls, 1);
#ifdef THOR_DEBUG
    const ExpressionTestExecutionCounters forwardCounters = expressionTestExecutionCounters();
    EXPECT_EQ(forwardCounters.rms_norm.forward, 1u)
        << "Must execute the real RMSNorm forward exactly once.";
    EXPECT_EQ(forwardCounters.rms_norm.backward_gradient, 0u);
#endif

    Tensor gradOut_h(cpuPlacement, descriptor);
    writeCpuTensor(
        gradOut_h,
        {1.0f, -0.5f, 0.25f, -1.5f, 2.0f, -2.5f, 3.0f, -3.5f,
         -1.0f, 0.75f, -0.25f, 1.25f, -1.75f, 2.25f, -2.75f, 3.25f});
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    Event gradReady = custom.getStreams()[0].putEvent();
    gradReady.synchronize();

#ifdef THOR_DEBUG
    resetExpressionTestExecutionCounters();
#endif
    sink.backward(sink.getErrorOutput(), batchSize);
    ASSERT_EQ(bridge.backwardCalls, 1);

    // Force completion of both externally visible shared-plan outputs before
    // reading the physical-execution counters.
    Tensor dx_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    Tensor dscale_h =
        copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);
    for (float value : readCpuTensor(dx_h)) {
        EXPECT_TRUE(std::isfinite(value));
    }
    for (float value : readCpuTensor(dscale_h)) {
        EXPECT_TRUE(std::isfinite(value));
    }

#ifdef THOR_DEBUG
    const ExpressionTestExecutionCounters counters = expressionTestExecutionCounters();
    EXPECT_EQ(counters.rms_norm.forward, 0u)
        << "Backward must consume retained RMSNorm state rather than replaying forward.";
    EXPECT_EQ(counters.rms_norm.backward_gradient, 1u)
        << "Must execute exactly one physical RmsNormBackward for the shared dX+dScale VJP.";
#endif

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}


TEST(CustomLayer, SharedBackwardSerializesCrossApplicationParameterGradientWritesInArrivalOrder) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    const std::vector<float> x0Values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> x1Values{-2.0f, 1.0f, 0.5f, 3.0f, -4.0f, 2.0f};
    const std::vector<float> grad0Values{1.0f, -0.5f, 2.0f, -1.0f, 0.25f, 0.75f};
    const std::vector<float> grad1Values{-0.25f, 1.5f, -1.0f, 0.5f, 2.0f, -2.5f};

    Tensor x0_h(cpuPlacement, descriptor);
    Tensor x1_h(cpuPlacement, descriptor);
    Tensor grad0_h(cpuPlacement, descriptor);
    Tensor grad1_h(cpuPlacement, descriptor);
    writeCpuTensor(x0_h, x0Values);
    writeCpuTensor(x1_h, x1Values);
    writeCpuTensor(grad0_h, grad0Values);
    writeCpuTensor(grad1_h, grad1Values);

    const std::vector<float> scaleValues{2.0f, 3.0f, 4.0f};
    auto scale = std::make_shared<FixedVectorParameter>("scale", scaleValues, true);
    scale->setOptimizer(
        std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99103, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput input0(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput input1(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet rivet0, rivet1;
    CountingPassthrough bridge0, bridge1;
    SharedBackwardInspectableCustomLayer custom(
        buildSingleInputScaleExpression(gpuPlacement),
        {"x"},
        {"out"},
        gpuPlacement,
        {scale},
        false);
    CountingPassthrough sink0, sink1;

    input0.connectToNextLayer(&rivet0);
    rivet0.connectToNextLayer(&bridge0);
    input1.connectToNextLayer(&rivet1);
    rivet1.connectToNextLayer(&bridge1);
    bridge0.connectToNextLayer(&custom, 0, 0);
    bridge1.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&sink0, 0, 0);
    custom.connectToNextLayer(&sink1, 1, 0);

    compileAndInitialize(
        {&input0, &input1, &rivet0, &rivet1, &bridge0, &bridge1, &custom, &sink0, &sink1});

    ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 4u)
        << "Each of the two applications should own one clear and one accumulate shared plan.";
    uint64_t expectedBackwardFlops = 0;
    bool foundApp0Clear = false;
    bool foundApp1Accumulate = false;
    for (const auto& plan : custom.stampedSharedBackwardPlans()) {
        if (plan.applicationIndex == 0 && plan.accumulateWrtNames.empty()) {
            expectedBackwardFlops += plan.backwardPlan->flopCount();
            foundApp0Clear = true;
        }
        if (plan.applicationIndex == 1 && !plan.accumulateWrtNames.empty()) {
            expectedBackwardFlops += plan.backwardPlan->flopCount();
            foundApp1Accumulate = true;
        }
    }
    ASSERT_TRUE(foundApp0Clear);
    ASSERT_TRUE(foundApp1Accumulate);
    EXPECT_EQ(custom.flopCountBackward(), expectedBackwardFlops)
        << "Backward FLOP accounting must model one clear contribution plus later accumulate contributions.";
    ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value());

    input0.forward(x0_h, false, batchSize);
    input1.forward(x1_h, false, batchSize);
    ASSERT_EQ(sink0.forwardCalls, 1);
    ASSERT_EQ(sink1.forwardCalls, 1);

    sink0.getErrorOutput().value().copyFromAsync(grad0_h, custom.getStreams()[0]);
    sink1.getErrorOutput().value().copyFromAsync(grad1_h, custom.getStreams()[1]);
    Event grad0Ready = custom.getStreams()[0].putEvent();
    Event grad1Ready = custom.getStreams()[1].putEvent();
    grad0Ready.synchronize();
    grad1Ready.synchronize();

    // Application 1 intentionally arrives first. Its clear shared plan establishes
    // the gradient buffer. Application 0 then has to wait for that contribution
    // before its accumulate shared plan performs the read/add/write.
    sink1.backward(sink1.getErrorOutput(), batchSize);
    ASSERT_EQ(bridge1.backwardCalls, 1);
    ASSERT_EQ(bridge0.backwardCalls, 0);

    sink0.backward(sink0.getErrorOutput(), batchSize);
    ASSERT_EQ(bridge0.backwardCalls, 1);

    Tensor dx0_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor dx1_h = copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[1]);
    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    Tensor dscale_h =
        copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);

    expectAllClose(readCpuTensor(dx0_h), scaleInputGradient(grad0Values, scaleValues));
    expectAllClose(readCpuTensor(dx1_h), scaleInputGradient(grad1Values, scaleValues));
    expectAllClose(
        readCpuTensor(dscale_h),
        featureWiseScaleGradient({x0Values, x1Values}, {grad0Values, grad1Values}, features));

    cleanupLayers(
        {&input0, &input1, &rivet0, &rivet1, &bridge0, &bridge1, &custom, &sink0, &sink1});
}


TEST(CustomLayer, GraphScopedBackwardAndOptimizerImportsPreserveSharedAncestry) {
    const Expression upstream = Expression::input("upstream", DataType::FP32, DataType::FP32);
    const Expression activation = Expression::input("activation", DataType::FP32, DataType::FP32);
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression scale = Expression::input("scale", DataType::FP32, DataType::FP32);
    const Expression sharedAdjoint = (upstream * activation).sin();

    const PhysicalOutputs physicalBackward = Expression::outputs({
        {"x_grad", sharedAdjoint * scale},
        {"scale_grad", sharedAdjoint * x},
    }).physicalOutputs();
    const Outputs logicalBackward = Outputs::fromPhysicalOutputs(physicalBackward);

    const Expression ordinaryGradient = logicalBackward.outputExpression("x_grad");
    const Expression fusedParameterGradient = logicalBackward.outputExpression("scale_grad");
    const std::optional<Expression> ordinaryShared = ExpressionInternalAccess::lhsDependency(ordinaryGradient);
    const std::optional<Expression> fusedShared = ExpressionInternalAccess::lhsDependency(fusedParameterGradient);
    ASSERT_TRUE(ordinaryShared.has_value());
    ASSERT_TRUE(fusedShared.has_value());
    EXPECT_TRUE(ordinaryShared->isSameLogicalNode(*fusedShared))
        << "Routing one imported backward root to the ordinary output path and another to fused-parameter handling "
           "must not split their shared source ancestry.";
    EXPECT_NE(ExpressionInternalAccess::rootOp(*ordinaryShared), ExprOp::INPUT);
    const PhysicalOutputs routedBackward =
        Expression::outputs({{"x_grad", ordinaryGradient}, {"scale_grad", fusedParameterGradient}}).physicalOutputs();
    EXPECT_EQ(std::count_if(routedBackward.expr->nodes.begin(),
                            routedBackward.expr->nodes.end(),
                            [](const ExprNode& node) { return node.op == ExprOp::SIN; }),
              1u)
        << "Lowering the differently routed backward roots together must retain one shared nontrivial producer.";

    const Expression velocityInput = Expression::input("velocity_in", DataType::FP32, DataType::FP32);
    const Expression weightsInput = Expression::input("weights_in", DataType::FP32, DataType::FP32);
    const Expression velocityNext = velocityInput + fusedParameterGradient;
    const PhysicalOutputs physicalUpdate = Expression::outputs({
        {"weights", weightsInput + velocityNext},
        {"velocity", velocityNext},
    }).physicalOutputs();
    const Outputs logicalUpdate = Outputs::fromPhysicalOutputs(physicalUpdate);

    const Expression importedWeights = logicalUpdate.outputExpression("weights");
    const Expression importedVelocity = logicalUpdate.outputExpression("velocity");
    const std::optional<Expression> importedWeightsRhs = ExpressionInternalAccess::rhsDependency(importedWeights);
    ASSERT_TRUE(importedWeightsRhs.has_value());
    EXPECT_TRUE(importedWeightsRhs->isSameLogicalNode(importedVelocity))
        << "All optimizer update roots from one physical graph must share one importer context.";

    auto constrainedParameter = std::make_shared<FixedMatrixParameter>(
        "constrained", 1, 1, std::vector<float>{1.0f}, true);
    constrainedParameter->addConstraint(std::make_shared<NonNegativeParameterConstraint>());
    const Expression constrainedWeights =
        constrainedParameter->applyDenseExpressionConstraints(importedWeights, "__graph_scoped_constraint__");
    const std::optional<Expression> unconstrainedDependency =
        ExpressionInternalAccess::lhsDependency(constrainedWeights);
    ASSERT_TRUE(unconstrainedDependency.has_value());
    EXPECT_TRUE(unconstrainedDependency->isSameLogicalNode(importedWeights))
        << "A weights-only persistent constraint transform must preserve the imported optimizer root unchanged.";
    const std::optional<Expression> constrainedWeightsRhs =
        ExpressionInternalAccess::rhsDependency(*unconstrainedDependency);
    ASSERT_TRUE(constrainedWeightsRhs.has_value());
    EXPECT_TRUE(constrainedWeightsRhs->isSameLogicalNode(importedVelocity))
        << "Constraint path-copying must retain the shared optimizer-update ancestry used by the untouched state output.";

    const PhysicalOutputs constrainedUpdate = Expression::outputs({
        {"weights", constrainedWeights},
        {"velocity", importedVelocity},
    }).physicalOutputs();
    EXPECT_EQ(std::count_if(constrainedUpdate.expr->nodes.begin(),
                            constrainedUpdate.expr->nodes.end(),
                            [](const ExprNode& node) { return node.op == ExprOp::ADD; }),
              2u)
        << "The constrained weights output and untouched velocity output must lower with one shared velocity-update ADD.";
}

TEST(CustomLayer, SingleApplicationExpressionLocalGradientFusesOptimizerIntoSharedBackward) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;
    constexpr float learningRate = 4.0f;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    const std::vector<float> inputValues{1.0f, -2.0f, 3.0f, 4.0f, 0.5f, -1.0f};
    const std::vector<float> gradientValues{0.5f, -1.0f, 2.0f, -0.25f, 3.0f, 1.5f};
    const std::vector<float> initialWeights{2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f};

    Tensor input_h(cpuPlacement, descriptor);
    Tensor gradient_h(cpuPlacement, descriptor);
    writeCpuTensor(input_h, inputValues);
    writeCpuTensor(gradient_h, gradientValues);

    auto scale = std::make_shared<FixedMatrixParameter>(
        "scale", batchSize, features, initialWeights, true);
    scale->setOptimizer(
        std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99104, learningRate, 0.0f, 0.5f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    SharedBackwardInspectableCustomLayer custom(
        buildSingleInputScaleExpression(gpuPlacement),
        {"x"},
        {"out"},
        gpuPlacement,
        {scale},
        false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    ASSERT_TRUE(scale->getStorage().has_value());
    EXPECT_FALSE(scale->getOptimizer()->getWeightsGradient().has_value())
        << "Expression-local single-application dW must not allocate an optimizer-owned dense gradient.";

    const auto& builds = custom.sharedBackwardBuilds();
    auto clearIt = std::find_if(builds.begin(), builds.end(), [](const auto& build) {
        return build.accumulateWrtNames.empty();
    });
    ASSERT_NE(clearIt, builds.end());
    ASSERT_NE(clearIt->backwardBuild.outputs.expr, nullptr);
    std::optional<uint32_t> dWeightNode;
    for (const NamedOutput& output : clearIt->backwardBuild.outputs.outputs) {
        if (output.name == "scale_grad") {
            dWeightNode = output.node_idx;
            break;
        }
    }
    ASSERT_TRUE(dWeightNode.has_value());
    EXPECT_FALSE(expressionSubgraphContainsStageBoundary(
        *clearIt->backwardBuild.outputs.expr, dWeightNode.value()))
        << "The test parameter gradient must remain entirely inside a fused Expression region.";

    ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 1u)
        << "A single-application expression-fused optimizer should be grafted onto the one shared clear plan.";
    const auto fusedSharedOutputNames = custom.stampedSharedBackwardPlans().front().backwardPlan->outputNames();
    EXPECT_NE(std::find(fusedSharedOutputNames.begin(), fusedSharedOutputNames.end(), "x_grad"),
              fusedSharedOutputNames.end());
    EXPECT_EQ(std::find(fusedSharedOutputNames.begin(), fusedSharedOutputNames.end(), "scale_grad"),
              fusedSharedOutputNames.end())
        << "Expression-fused dW must remain an internal value consumed directly by the optimizer.";
    EXPECT_GT(fusedSharedOutputNames.size(), 1u)
        << "The same shared plan must also expose the optimizer's preallocated weight/state outputs.";
    EXPECT_NE(std::find(fusedSharedOutputNames.begin(),
                        fusedSharedOutputNames.end(),
                        "__optimizer_fused_scale__velocity"),
              fusedSharedOutputNames.end())
        << "Momentum SGD exercises the multi-output optimizer import path; its velocity output must remain in the fused plan.";

    input.forward(input_h, false, batchSize);
    sink.getErrorOutput().value().copyFromAsync(gradient_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();
    sink.backward(sink.getErrorOutput(), batchSize);
    ASSERT_EQ(bridge.backwardCalls, 1);

    std::vector<float> expectedDx(gradientValues.size());
    std::vector<float> expectedDw(gradientValues.size());
    for (size_t i = 0; i < gradientValues.size(); ++i) {
        expectedDx[i] = gradientValues[i] * initialWeights[i];
        expectedDw[i] = gradientValues[i] * inputValues[i];
    }
    const std::vector<float> expectedWeights =
        applySgdReferenceUpdate(initialWeights, expectedDw, learningRate, batchSize);

    Tensor dx_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    Tensor weights_h = copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream);
    expectAllClose(readCpuTensor(dx_h), expectedDx);
    expectAllClose(readCpuTensor(weights_h), expectedWeights);

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(CustomLayer, ForwardFlopsUsePreCseLogicalAccounting) {
    const uint64_t batchSize = 4;
    const uint64_t features = 16;
    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CustomLayer custom(
        buildAuthoredDuplicateCseExpression(gpuPlacement),
        {"x"},
        {"a", "b"},
        gpuPlacement,
        {},
        true);
    CountingPassthrough sinkA;
    CountingPassthrough sinkB;

    input.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sinkA, 0, 0);
    custom.connectToNextLayer(&sinkB, 1, 0);
    compileAndInitialize({&input, &custom, &sinkA, &sinkB});

    constexpr uint64_t logicalFlopsPerElement = 40;
    EXPECT_EQ(custom.flopCountForward(), batchSize * features * logicalFlopsPerElement)
        << "CustomLayer forward telemetry must consume the pre-CSE logical FLOP count.";

    cleanupLayers({&input, &custom, &sinkA, &sinkB});
}

TEST(CustomLayer, LogicalBackwardFlopsAreInvariantToDenseOptimizerFusion) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;
    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    const std::vector<float> initialWeights(batchSize * features, 1.0f);

    uint64_t fusedModelLogicalFlops = 0;
    {
        auto scale = std::make_shared<FixedMatrixParameter>(
            "scale", batchSize, features, initialWeights, true);
        scale->addConstraint(std::make_shared<NonNegativeParameterConstraint>());
        scale->setOptimizer(std::static_pointer_cast<Optimizer>(
            std::make_shared<ToggleDenseFusionOptimizer>(99201, true)));

        NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
        GradientRivet gradientRivet;
        CountingPassthrough bridge;
        SharedBackwardInspectableCustomLayer custom(
            buildSingleInputScaleExpression(gpuPlacement),
            {"x"},
            {"out"},
            gpuPlacement,
            {scale},
            false);
        CountingPassthrough sink;

        input.connectToNextLayer(&gradientRivet);
        gradientRivet.connectToNextLayer(&bridge);
        bridge.connectToNextLayer(&custom);
        custom.connectToNextLayer(&sink);
        compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

        ASSERT_FALSE(scale->getOptimizer()->getWeightsGradient().has_value())
            << "The fusion-enabled case must actually graft the optimizer onto shared backward.";
        ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 1u);
        const auto& fusedPlan = custom.stampedSharedBackwardPlans().front().backwardPlan;
        ASSERT_NE(fusedPlan, nullptr);

        const uint64_t combinedLogicalFlops = fusedPlan->logicalFlopCount();
        fusedModelLogicalFlops = custom.flopCountBackward();
        EXPECT_LT(fusedModelLogicalFlops, combinedLogicalFlops)
            << "CustomLayer model logical FLOPs must exclude optimizer math physically fused into backward.";

        cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
    }

    uint64_t unfusedModelLogicalFlops = 0;
    {
        auto scale = std::make_shared<FixedMatrixParameter>(
            "scale", batchSize, features, initialWeights, true);
        scale->addConstraint(std::make_shared<NonNegativeParameterConstraint>());
        scale->setOptimizer(std::static_pointer_cast<Optimizer>(
            std::make_shared<ToggleDenseFusionOptimizer>(99202, false)));

        NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
        GradientRivet gradientRivet;
        CountingPassthrough bridge;
        SharedBackwardInspectableCustomLayer custom(
            buildSingleInputScaleExpression(gpuPlacement),
            {"x"},
            {"out"},
            gpuPlacement,
            {scale},
            false);
        CountingPassthrough sink;

        input.connectToNextLayer(&gradientRivet);
        gradientRivet.connectToNextLayer(&bridge);
        bridge.connectToNextLayer(&custom);
        custom.connectToNextLayer(&sink);
        compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

        ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value())
            << "The fusion-disabled case must keep the ordinary materialized-gradient optimizer path.";
        ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 1u);
        const auto& modelOnlyPlan = custom.stampedSharedBackwardPlans().front().backwardPlan;
        ASSERT_NE(modelOnlyPlan, nullptr);

        unfusedModelLogicalFlops = custom.flopCountBackward();
        EXPECT_EQ(unfusedModelLogicalFlops, modelOnlyPlan->logicalFlopCount())
            << "Without optimizer fusion, the shared backward plan itself is exactly the model logical work.";

        cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
    }

    EXPECT_EQ(fusedModelLogicalFlops, unfusedModelLogicalFlops)
        << "Enabling dense optimizer fusion must not change CustomLayer model logical FLOP accounting.";
}


TEST(CustomLayer, ForwardBytesUsePreCseLogicalAccounting) {
    const uint64_t batchSize = 4;
    const uint64_t features = 16;
    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CustomLayer custom(
        buildAuthoredDuplicateCseExpression(gpuPlacement),
        {"x"},
        {"a", "b"},
        gpuPlacement,
        {},
        true);
    CountingPassthrough sinkA;
    CountingPassthrough sinkB;

    input.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sinkA, 0, 0);
    custom.connectToNextLayer(&sinkB, 1, 0);
    compileAndInitialize({&input, &custom, &sinkA, &sinkB});

    // a = exp(sin(x)), b = cos(sin(x)) contains four separately authored
    // FP32 pointwise operations. Each operation logically reads one tensor and
    // writes one tensor: 4 ops * 2 movements * 4 bytes = 32 B/element.
    constexpr uint64_t logicalBytesPerElement = 32;
    EXPECT_EQ(custom.logicalByteCountForward(), batchSize * features * logicalBytesPerElement)
        << "CustomLayer must aggregate the pre-CSE authored logical-byte sidecar rather than physical fused traffic.";

    cleanupLayers({&input, &custom, &sinkA, &sinkB});
}

TEST(CustomLayer, LogicalBackwardBytesAreInvariantToDenseOptimizerFusion) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;
    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    const std::vector<float> initialWeights(batchSize * features, 1.0f);

    uint64_t fusedModelLogicalBytes = 0;
    {
        auto scale = std::make_shared<FixedMatrixParameter>(
            "scale", batchSize, features, initialWeights, true);
        scale->addConstraint(std::make_shared<NonNegativeParameterConstraint>());
        scale->setOptimizer(std::static_pointer_cast<Optimizer>(
            std::make_shared<ToggleDenseFusionOptimizer>(99301, true)));

        NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
        GradientRivet gradientRivet;
        CountingPassthrough bridge;
        SharedBackwardInspectableCustomLayer custom(
            buildSingleInputScaleExpression(gpuPlacement),
            {"x"},
            {"out"},
            gpuPlacement,
            {scale},
            false);
        CountingPassthrough sink;

        input.connectToNextLayer(&gradientRivet);
        gradientRivet.connectToNextLayer(&bridge);
        bridge.connectToNextLayer(&custom);
        custom.connectToNextLayer(&sink);
        compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

        ASSERT_FALSE(scale->getOptimizer()->getWeightsGradient().has_value())
            << "The fusion-enabled case must actually graft the optimizer onto shared backward.";
        ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 1u);
        const auto& fusedPlan = custom.stampedSharedBackwardPlans().front().backwardPlan;
        ASSERT_NE(fusedPlan, nullptr);

        const uint64_t combinedLogicalBytes = fusedPlan->logicalByteCount();
        fusedModelLogicalBytes = custom.logicalByteCountBackward();
        EXPECT_LT(fusedModelLogicalBytes, combinedLogicalBytes)
            << "CustomLayer model logical bytes must exclude optimizer/constraint traffic physically fused into backward.";

        cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
    }

    uint64_t unfusedModelLogicalBytes = 0;
    {
        auto scale = std::make_shared<FixedMatrixParameter>(
            "scale", batchSize, features, initialWeights, true);
        scale->addConstraint(std::make_shared<NonNegativeParameterConstraint>());
        scale->setOptimizer(std::static_pointer_cast<Optimizer>(
            std::make_shared<ToggleDenseFusionOptimizer>(99302, false)));

        NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
        GradientRivet gradientRivet;
        CountingPassthrough bridge;
        SharedBackwardInspectableCustomLayer custom(
            buildSingleInputScaleExpression(gpuPlacement),
            {"x"},
            {"out"},
            gpuPlacement,
            {scale},
            false);
        CountingPassthrough sink;

        input.connectToNextLayer(&gradientRivet);
        gradientRivet.connectToNextLayer(&bridge);
        bridge.connectToNextLayer(&custom);
        custom.connectToNextLayer(&sink);
        compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

        ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value())
            << "The fusion-disabled case must keep the ordinary materialized-gradient optimizer path.";
        ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 1u);
        const auto& modelOnlyPlan = custom.stampedSharedBackwardPlans().front().backwardPlan;
        ASSERT_NE(modelOnlyPlan, nullptr);

        unfusedModelLogicalBytes = custom.logicalByteCountBackward();
        EXPECT_EQ(unfusedModelLogicalBytes, modelOnlyPlan->logicalByteCount())
            << "Without optimizer fusion, the shared backward plan itself is exactly the model logical byte work.";

        cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
    }

    EXPECT_EQ(fusedModelLogicalBytes, unfusedModelLogicalBytes)
        << "Enabling dense optimizer fusion must not change CustomLayer model logical byte accounting.";
}

TEST(CustomLayer, LogicalBytesFollowSubmittedTrainingVariant) {
    const uint64_t batchSize = 1;
    const uint64_t features = 3;
    constexpr DynamicExpressionVariantId alternateVariant = 7;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(featureIn_h, {0.25f, -0.5f, 1.0f});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    VariantSelectableCustomLayer custom(buildFlopDistinctTrainingVariantExpression(gpuPlacement), gpuPlacement, {}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    input.forward(featureIn_h, false, batchSize);
    const uint64_t primaryForwardBytes = custom.logicalByteCountForward();
    const uint64_t primaryBackwardBytes = custom.logicalByteCountBackward();
    ASSERT_GT(primaryForwardBytes, 0u);
    ASSERT_GT(primaryBackwardBytes, 0u);

    Tensor gradOut_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOut_h, {1.0f, 1.0f, 1.0f});
    ASSERT_TRUE(sink.getErrorOutput().has_value());
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();
    sink.backward(sink.getErrorOutput(), batchSize);

    custom.selectTrainingVariant(alternateVariant);
    input.forward(featureIn_h, false, batchSize);
    const uint64_t alternateForwardBytes = custom.logicalByteCountForward();
    const uint64_t alternateBackwardBytes = custom.logicalByteCountBackward();

    EXPECT_GT(alternateForwardBytes, primaryForwardBytes)
        << "Forward logical bytes must follow the execution variant submitted for this pass.";
    EXPECT_GT(alternateBackwardBytes, primaryBackwardBytes)
        << "Backward logical bytes must match the forward variant whose retained state owns this pass.";

    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();
    sink.backward(sink.getErrorOutput(), batchSize);

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(CustomLayer, ForwardBytesRetainSubmittedEvaluationVariantAfterForwardOnlyReset) {
    const uint64_t batchSize = 1;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(featureIn_h, {0.25f, -0.5f, 1.0f});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CustomLayer custom(buildFlopDistinctEvaluationVariantExpression(gpuPlacement), gpuPlacement, {}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &custom, &sink});

    const uint64_t primaryForwardBytes = custom.logicalByteCountForward();
    ASSERT_GT(primaryForwardBytes, 0u);

    input.forward(featureIn_h, true, batchSize);
    const uint64_t evaluationForwardBytes = custom.logicalByteCountForward();
    EXPECT_GT(evaluationForwardBytes, primaryForwardBytes)
        << "Post-submit validation byte accounting must retain the evaluation variant that actually executed.";

    cleanupLayers({&input, &custom, &sink});
}

TEST(CustomLayer, SingleApplicationStageBoundaryGradientRemainsMaterialized) {
    const uint64_t batchSize = 2;
    const uint64_t inputFeatures = 8;
    const uint64_t outputFeatures = 8;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, inputFeatures});
    std::vector<float> initialWeights(inputFeatures * outputFeatures, 0.125f);
    auto weights = std::make_shared<FixedMatrixParameter>(
        "weights", inputFeatures, outputFeatures, initialWeights, true);
    weights->setOptimizer(
        std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99106, 1.0f, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    SharedBackwardInspectableCustomLayer custom(
        buildMatmulGeluSharedBackwardExpression(gpuPlacement),
        {"x"},
        {"out"},
        gpuPlacement,
        {weights},
        false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    ASSERT_TRUE(weights->getOptimizer()->getWeightsGradient().has_value())
        << "A stage-boundary dW (Matmul/GEMM here) must remain materialized even with one application.";

    const auto& clear = clearSharedBackwardBuild(custom);
    ASSERT_NE(clear.backwardBuild.outputs.expr, nullptr);
    std::optional<uint32_t> dWeightNode;
    for (const NamedOutput& output : clear.backwardBuild.outputs.outputs) {
        if (output.name == "weights_grad") {
            dWeightNode = output.node_idx;
            break;
        }
    }
    ASSERT_TRUE(dWeightNode.has_value());
    EXPECT_TRUE(expressionSubgraphContainsStageBoundary(*clear.backwardBuild.outputs.expr, dWeightNode.value()))
        << "Optimizer fusion must stop at the physical Matmul/GEMM backward stage boundary.";

    ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 1u);
    const auto& stampedClear = clearStampedSharedBackwardPlan(custom);
    const auto clearOutputNames = stampedClear.backwardPlan->outputNames();
    EXPECT_NE(std::find(clearOutputNames.begin(), clearOutputNames.end(), "weights_grad"), clearOutputNames.end())
        << "The stage-boundary gradient must remain a real shared-plan output bound to the optimizer gradient buffer.";
    EXPECT_EQ(stampedClear.backwardPlan->output("weights_grad").getTensorId(),
              weights->getOptimizer()->getWeightsGradient().value().getTensorId());

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(CustomLayer, MultipleApplicationsKeepExpressionLocalGradientMaterializedAndAccumulated) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    const std::vector<float> x0Values{1.0f, 2.0f, -3.0f, 4.0f, -5.0f, 6.0f};
    const std::vector<float> x1Values{-2.0f, 1.0f, 0.5f, 3.0f, 4.0f, -1.0f};
    const std::vector<float> grad0Values{0.5f, -1.0f, 2.0f, -0.25f, 0.75f, 1.5f};
    const std::vector<float> grad1Values{-1.0f, 0.25f, 1.5f, 2.0f, -0.5f, 3.0f};
    const std::vector<float> initialWeights{2.0f, -3.0f, 4.0f, 5.0f, 6.0f, -7.0f};

    Tensor x0_h(cpuPlacement, descriptor);
    Tensor x1_h(cpuPlacement, descriptor);
    Tensor grad0_h(cpuPlacement, descriptor);
    Tensor grad1_h(cpuPlacement, descriptor);
    writeCpuTensor(x0_h, x0Values);
    writeCpuTensor(x1_h, x1Values);
    writeCpuTensor(grad0_h, grad0Values);
    writeCpuTensor(grad1_h, grad1Values);

    auto scale = std::make_shared<FixedMatrixParameter>(
        "scale", batchSize, features, initialWeights, true);
    scale->setOptimizer(
        std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99105, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput input0(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput input1(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet rivet0, rivet1;
    CountingPassthrough bridge0, bridge1;
    SharedBackwardInspectableCustomLayer custom(
        buildSingleInputScaleExpression(gpuPlacement), {"x"}, {"out"}, gpuPlacement, {scale}, false);
    CountingPassthrough sink0, sink1;

    input0.connectToNextLayer(&rivet0);
    rivet0.connectToNextLayer(&bridge0);
    input1.connectToNextLayer(&rivet1);
    rivet1.connectToNextLayer(&bridge1);
    bridge0.connectToNextLayer(&custom, 0, 0);
    bridge1.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&sink0, 0, 0);
    custom.connectToNextLayer(&sink1, 1, 0);
    compileAndInitialize(
        {&input0, &input1, &rivet0, &rivet1, &bridge0, &bridge1, &custom, &sink0, &sink1});

    ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value())
        << "Must not fuse an optimizer into one application when another application still contributes dW.";

    input0.forward(x0_h, false, batchSize);
    input1.forward(x1_h, false, batchSize);
    sink1.getErrorOutput().value().copyFromAsync(grad1_h, custom.getStreams()[1]);
    sink0.getErrorOutput().value().copyFromAsync(grad0_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();
    custom.getStreams()[1].synchronize();

    // Deliberately reverse arrival order to exercise clear -> accumulate ordering.
    sink1.backward(sink1.getErrorOutput(), batchSize);
    sink0.backward(sink0.getErrorOutput(), batchSize);

    std::vector<float> expectedDw(initialWeights.size());
    std::vector<float> expectedDx0(initialWeights.size());
    std::vector<float> expectedDx1(initialWeights.size());
    for (size_t i = 0; i < expectedDw.size(); ++i) {
        expectedDw[i] = x0Values[i] * grad0Values[i] + x1Values[i] * grad1Values[i];
        expectedDx0[i] = grad0Values[i] * initialWeights[i];
        expectedDx1[i] = grad1Values[i] * initialWeights[i];
    }

    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    expectAllClose(
        readCpuTensor(copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream)),
        expectedDw);
    expectAllClose(
        readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0])),
        expectedDx0);
    expectAllClose(
        readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[1])),
        expectedDx1);

    cleanupLayers(
        {&input0, &input1, &rivet0, &rivet1, &bridge0, &bridge1, &custom, &sink0, &sink1});
}

TEST(CustomLayer, SingleApplicationClearBuildIncludesInactiveParameterAndSkipsAccumulatePlan) {
    const uint64_t batchSize = 2;
    const uint64_t features = 4;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    auto scaleA = std::make_shared<FixedVectorParameter>("scale_a", std::vector<float>(features, 1.0f), true);
    auto scaleB = std::make_shared<FixedVectorParameter>("scale_b", std::vector<float>(features, 2.0f), true);
    scaleA->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99003, 0.0f, 0.0f, 0.0f, false)));
    scaleB->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99004, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    SharedBackwardInspectableCustomLayer custom(
        buildTwoOutputIndependentScaleSharedBackwardExpression(gpuPlacement),
        {"x"},
        {"out_a", "out_b"},
        gpuPlacement,
        {scaleA, scaleB},
        false);
    CountingPassthrough backwardSink;
    ForwardOnlySink forwardOnlySink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&backwardSink, 0, 0);
    custom.connectToNextLayer(&forwardOnlySink, 1, 0);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &backwardSink, &forwardOnlySink});

    const auto& clear = clearSharedBackwardBuild(custom);
    std::unordered_set<std::string> clearOutputs;
    for (const NamedOutput& output : clear.backwardBuild.outputs.outputs) clearOutputs.insert(output.name);
    EXPECT_TRUE(clearOutputs.contains("x_grad"));
    EXPECT_TRUE(clearOutputs.contains("scale_a_grad"));
    EXPECT_TRUE(clearOutputs.contains("scale_b_grad"))
        << "The first/clear combined VJP must explicitly establish the inactive parameter gradient as zero.";

    ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 1u)
        << "A single application never executes an accumulate contribution.";
    const auto& stampedClear = clearStampedSharedBackwardPlan(custom);
    const auto clearOutputNames = stampedClear.backwardPlan->outputNames();
    EXPECT_NE(std::find(clearOutputNames.begin(), clearOutputNames.end(), "scale_b_grad"), clearOutputNames.end())
        << "The clear shared plan must bind the inactive parameter's explicit zero to its real gradient buffer.";
    ASSERT_TRUE(scaleB->getOptimizer()->getWeightsGradient().has_value());
    EXPECT_EQ(stampedClear.backwardPlan->output("scale_b_grad").getTensorId(),
              scaleB->getOptimizer()->getWeightsGradient().value().getTensorId());

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &backwardSink, &forwardOnlySink});
}

// Shared-backward cardinality invariant:
// A generic shared MATMUL producer with two different downstream derivative
// branches must contribute one accumulated activation adjoint to one producer
// VJP.  This deliberately avoids GELU so the cardinality rule is sealed at the
// CustomLayer shared-backward layer rather than only through the historical
// GELU regression cases.
TEST(CustomLayer, GenericMatmulFanoutUsesOneProducerVjpInClearPlanAndRuntime) {
    const uint64_t batchSize = 2;
    const uint64_t features = 8;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    std::vector<float> initialWeights(features * features, 0.125f);
    auto weights = std::make_shared<FixedMatrixParameter>(
        "weights", features, features, initialWeights, true);
    weights->setOptimizer(
        std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99301, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    SharedBackwardInspectableCustomLayer custom(
        buildMatmulSinCosSharedBackwardExpression(gpuPlacement),
        {"x"},
        {"out"},
        gpuPlacement,
        {weights},
        false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    ASSERT_EQ(custom.sharedBackwardBuilds().size(), 1u)
        << "A single application should only need the clear contribution plan.";
    const auto& clear = clearSharedBackwardBuild(custom);
    expectOneSharedMatmulProducerVjp(clear.backwardBuild, "generic shared-clear MATMUL fan-out");

    ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 1u);
    const auto& stampedClear = clearStampedSharedBackwardPlan(custom);
    size_t matmulStages = 0;
    for (const std::string& stageKind : stampedClear.backwardPlan->stageKindNames()) {
        matmulStages += stageKind == "Matmul" ? 1u : 0u;
    }
    EXPECT_EQ(matmulStages, 2u)
        << "The stamped shared-clear plan must contain exactly dInput and dWeights MATMUL stages.";

    Tensor featureIn_h(cpuPlacement, descriptor);
    std::vector<float> featureValues(batchSize * features);
    for (uint64_t i = 0; i < featureValues.size(); ++i) {
        featureValues[i] = 0.05f * static_cast<float>(i + 1);
    }
    writeCpuTensor(featureIn_h, featureValues);

#ifdef THOR_DEBUG
    resetExpressionTestExecutionCounters();
#endif
    input.forward(featureIn_h, false, batchSize);
    ASSERT_EQ(sink.forwardCalls, 1);
#ifdef THOR_DEBUG
    const ExpressionTestExecutionCounters forwardCounters = expressionTestExecutionCounters();
    EXPECT_EQ(forwardCounters.matmul.forward, 1u)
        << "The shared projection must execute exactly once in the real forward pass.";
    EXPECT_EQ(forwardCounters.matmul.backward_gradient, 0u);
    resetExpressionTestExecutionCounters();
#endif

    Tensor gradOut_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOut_h, std::vector<float>(batchSize * features, 1.0f));
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    Event gradReady = custom.getStreams()[0].putEvent();
    gradReady.synchronize();

    sink.backward(sink.getErrorOutput(), batchSize);
    ASSERT_EQ(bridge.backwardCalls, 1);

    ASSERT_TRUE(weights->getOptimizer()->getWeightsGradient().has_value());
    Tensor dx_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    Tensor dw_h = copyTensorToCpu(weights->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);
    for (float value : readCpuTensor(dx_h)) EXPECT_TRUE(std::isfinite(value));
    for (float value : readCpuTensor(dw_h)) EXPECT_TRUE(std::isfinite(value));

#ifdef THOR_DEBUG
    const ExpressionTestExecutionCounters backwardCounters = expressionTestExecutionCounters();
    EXPECT_EQ(backwardCounters.matmul.forward, 0u)
        << "Generic shared backward must consume retained forward state, not replay the projection.";
    EXPECT_EQ(backwardCounters.matmul.backward_gradient, 2u)
        << "One shared projection must execute exactly its dInput/dWeights VJP pair.";

    const auto diagnostic = custom.genericSharedBackwardDebugDiagnostic();
    ASSERT_TRUE(diagnostic.has_value());
    EXPECT_EQ(diagnostic->clearExecutionCount, 1u)
        << "The clear contribution plan must be submitted exactly once.";
    EXPECT_EQ(diagnostic->accumulateExecutionCount, 0u);
#endif

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

// Shared-backward cardinality invariant:
// Clear versus accumulate selects how a parameter-gradient contribution is
// committed across applications.  It must not change VJP cardinality inside one
// contribution: every clear/accumulate build for this shared producer still has
// one dInput/dWeights pair after the SIN/COS branch adjoints are combined.
TEST(CustomLayer, ClearAndAccumulatePlansKeepOneProducerVjpPerContribution) {
    const uint64_t batchSize = 2;
    const uint64_t features = 8;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    auto weights = std::make_shared<FixedMatrixParameter>(
        "weights", features, features, std::vector<float>(features * features, 0.125f), true);
    weights->setOptimizer(
        std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99302, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput input0(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput input1(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet rivet0, rivet1;
    CountingPassthrough bridge0, bridge1;
    SharedBackwardInspectableCustomLayer custom(
        buildMatmulSinCosSharedBackwardExpression(gpuPlacement),
        {"x"},
        {"out"},
        gpuPlacement,
        {weights},
        false);
    CountingPassthrough sink0, sink1;

    input0.connectToNextLayer(&rivet0);
    rivet0.connectToNextLayer(&bridge0);
    input1.connectToNextLayer(&rivet1);
    rivet1.connectToNextLayer(&bridge1);
    bridge0.connectToNextLayer(&custom, 0, 0);
    bridge1.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&sink0, 0, 0);
    custom.connectToNextLayer(&sink1, 1, 0);
    compileAndInitialize(
        {&input0, &input1, &rivet0, &rivet1, &bridge0, &bridge1, &custom, &sink0, &sink1});

    ASSERT_EQ(custom.sharedBackwardBuilds().size(), 4u)
        << "Two applications should each have a clear and accumulate contribution variant.";
    for (uint32_t applicationIndex = 0; applicationIndex < 2; ++applicationIndex) {
        const auto& clear = sharedBackwardBuildForApplication(custom, applicationIndex, false);
        const auto& accumulate = sharedBackwardBuildForApplication(custom, applicationIndex, true);
        expectOneSharedMatmulProducerVjp(
            clear.backwardBuild, "application " + std::to_string(applicationIndex) + " clear");
        expectOneSharedMatmulProducerVjp(
            accumulate.backwardBuild, "application " + std::to_string(applicationIndex) + " accumulate");
        EXPECT_TRUE(clear.accumulateWrtNames.empty());
        EXPECT_TRUE(accumulate.accumulateWrtNames.contains("weights"));
    }

    ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 4u)
        << "Both contribution variants must remain stampable for both applications.";
    for (const auto& plan : custom.stampedSharedBackwardPlans()) {
        size_t matmulStages = 0;
        for (const std::string& stageKind : plan.backwardPlan->stageKindNames()) {
            matmulStages += stageKind == "Matmul" ? 1u : 0u;
        }
        EXPECT_EQ(matmulStages, 2u)
            << "Clear/accumulate policy must not multiply producer VJP stages within one contribution.";
    }

    cleanupLayers(
        {&input0, &input1, &rivet0, &rivet1, &bridge0, &bridge1, &custom, &sink0, &sink1});
}

TEST(CustomLayer, CombinedMatmulGeluBuildSharesOneActivationAdjointBeforeDxAndDw) {
    const uint64_t batchSize = 2;
    const uint64_t inputFeatures = 8;
    const uint64_t outputFeatures = 8;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, inputFeatures});
    std::vector<float> initialWeights(inputFeatures * outputFeatures, 0.125f);
    auto weights = std::make_shared<FixedMatrixParameter>(
        "weights", inputFeatures, outputFeatures, initialWeights, true);
    weights->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(99002, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    SharedBackwardInspectableCustomLayer custom(
        buildMatmulGeluSharedBackwardExpression(gpuPlacement),
        {"x"},
        {"out"},
        gpuPlacement,
        {weights},
        false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    const auto& clear = clearSharedBackwardBuild(custom);
    ASSERT_NE(clear.backwardBuild.outputs.expr, nullptr);
    const PhysicalExpression& expr = *clear.backwardBuild.outputs.expr;

    uint32_t dxNode = UINT32_MAX;
    uint32_t dwNode = UINT32_MAX;
    for (const NamedOutput& output : clear.backwardBuild.outputs.outputs) {
        if (output.name == "x_grad") dxNode = output.node_idx;
        if (output.name == "weights_grad") dwNode = output.node_idx;
    }
    ASSERT_NE(dxNode, UINT32_MAX);
    ASSERT_NE(dwNode, UINT32_MAX);
    ASSERT_LT(dxNode, expr.nodes.size());
    ASSERT_LT(dwNode, expr.nodes.size());

    const ExprNode& dx = expr.nodes.at(dxNode);
    const ExprNode& dw = expr.nodes.at(dwNode);
    ASSERT_TRUE(dx.op == ExprOp::MATMUL || dx.op == ExprOp::GEMM)
        << "FP32 dInput should terminate in the legitimate gradient matrix multiply.";
    ASSERT_TRUE(dw.op == ExprOp::MATMUL || dw.op == ExprOp::GEMM)
        << "FP32 dWeights should terminate in the legitimate gradient matrix multiply.";

    std::vector<uint32_t> dxOperands{dx.lhs, dx.rhs};
    std::vector<uint32_t> dwOperands{dw.lhs, dw.rhs};
    std::vector<uint32_t> sharedOperands;
    for (uint32_t lhsOperand : dxOperands) {
        if (lhsOperand != UINT32_MAX &&
            std::find(dwOperands.begin(), dwOperands.end(), lhsOperand) != dwOperands.end()) {
            sharedOperands.push_back(lhsOperand);
        }
    }
    std::sort(sharedOperands.begin(), sharedOperands.end());
    sharedOperands.erase(std::unique(sharedOperands.begin(), sharedOperands.end()), sharedOperands.end());
    ASSERT_EQ(sharedOperands.size(), 1u)
        << "dX and dW should fork from one shared post-GELU adjoint value.";
    ASSERT_LT(sharedOperands.front(), expr.nodes.size());
    EXPECT_NE(expr.nodes.at(sharedOperands.front()).op, ExprOp::INPUT)
        << "The shared operand must be the activation adjoint, not merely the raw upstream gradient input.";

    size_t gradientMatmuls = 0;
    for (const ExprNode& node : expr.nodes) {
        gradientMatmuls += (node.op == ExprOp::MATMUL || node.op == ExprOp::GEMM) ? 1u : 0u;
    }
    EXPECT_EQ(gradientMatmuls, 2u)
        << "The combined VJP should contain only the legitimate dX and dW matrix multiplies; no affine replay is allowed.";

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(CustomLayer, SingleInputTrainableParameterUsesMaterializedSgdGradientBridge) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(featureIn_h, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

    constexpr float learningRate = 8.0f;
    const std::vector<float> initialScale{2.0f, 3.0f, 4.0f};
    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(901, learningRate, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    CustomLayer custom(buildSingleInputScaleExpression(gpuPlacement), {"x"}, {"out"}, gpuPlacement, {scale}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    ASSERT_TRUE(scale->getStorage().has_value());
    EXPECT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value())
        << "Generic shared-backward preparation must materialize the SGD gradient buffer.";

    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();

    input.forward(featureIn_h, false, batchSize);
    ASSERT_EQ(sink.forwardCalls, 1);
    Tensor out_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(out_h), {2.0f, 6.0f, 12.0f, 8.0f, 15.0f, 24.0f});

    Tensor gradOut_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOut_h, {1.0f, 0.0f, -1.0f, 2.0f, 1.0f, 0.5f});
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    Event gradsReady = custom.getStreams()[0].putEvent();
    gradsReady.synchronize();

    sink.backward(sink.getErrorOutput(), batchSize);
    ASSERT_EQ(bridge.backwardCalls, 1);

    Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor scaleGrad_h = copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);
    Tensor scaleWeights_h = copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream);

    const std::vector<float> expectedScaleGrad =
        featureWiseScaleGradient({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {1.0f, 0.0f, -1.0f, 2.0f, 1.0f, 0.5f}, features);
    expectAllClose(readCpuTensor(xGrad_h), {2.0f, 0.0f, -4.0f, 4.0f, 3.0f, 2.0f});
    expectAllClose(readCpuTensor(scaleGrad_h), expectedScaleGrad);
    expectAllClose(readCpuTensor(scaleWeights_h), applySgdReferenceUpdate(initialScale, expectedScaleGrad, learningRate, batchSize));

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(CustomLayer, SingleInputTrainableParameterUsesMaterializedAdamGradientBridgeAcrossPasses) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;
    const float alpha = 0.2f;
    const float beta1 = 0.5f;
    const float beta2 = 0.25f;
    const float epsilon = 1.0e-4f;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    const std::vector<float> initialScale{1.5f, -2.0f, 0.5f};
    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    auto adam = std::make_shared<Adam>(902, alpha, beta1, beta2, epsilon);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(adam));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    CustomLayer custom(buildSingleInputScaleExpression(gpuPlacement), {"x"}, {"out"}, gpuPlacement, {scale}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    ASSERT_TRUE(scale->getStorage().has_value());
    EXPECT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value())
        << "Generic shared-backward preparation must materialize the Adam gradient buffer.";

    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();

    AdamDenseReferenceState expected{initialScale, std::vector<float>(features, 0.0f), std::vector<float>(features, 0.0f), 0.0f};

    auto runPass = [&](const std::vector<float>& featureIn,
                       const std::vector<float>& outputGradient,
                       int expectedForwardCalls,
                       int expectedBackwardCalls) {
        Tensor featureIn_h(cpuPlacement, descriptor);
        writeCpuTensor(featureIn_h, featureIn);

        const std::vector<float> expectedOut = scaleBiasForward(featureIn, expected.weights, std::vector<float>(features, 0.0f));
        const std::vector<float> expectedInputGrad = scaleInputGradient(outputGradient, expected.weights);
        const std::vector<float> rawScaleGradient = featureWiseScaleGradient(featureIn, outputGradient, features);
        applyAdamDenseReference(expected, rawScaleGradient, static_cast<uint32_t>(batchSize), alpha, beta1, beta2, epsilon);

        input.forward(featureIn_h, false, batchSize);
        ASSERT_EQ(sink.forwardCalls, expectedForwardCalls);
        Tensor out_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
        expectAllClose(readCpuTensor(out_h), expectedOut, 2e-5f, 2e-5f);

        Tensor gradOut_h(cpuPlacement, descriptor);
        writeCpuTensor(gradOut_h, outputGradient);
        sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
        Event gradsReady = custom.getStreams()[0].putEvent();
        gradsReady.synchronize();

        sink.backward(sink.getErrorOutput(), batchSize);
        ASSERT_EQ(bridge.backwardCalls, expectedBackwardCalls);

        Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
        expectAllClose(readCpuTensor(xGrad_h), expectedInputGrad, 3e-5f, 3e-5f);
    };

    runPass({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {0.5f, -1.0f, 2.0f, -0.25f, 0.75f, -1.5f}, 1, 1);
    runPass({-2.0f, 1.0f, 0.5f, 3.0f, -4.0f, 2.0f}, {1.25f, -0.5f, 0.75f, -1.0f, 2.0f, -0.25f}, 2, 2);

    Tensor scaleWeights_h = copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream);
    Tensor m_h = copyTensorToCpu(adam->getOptimizerParameterTensor("m"), gradientUpdateStream);
    Tensor v_h = copyTensorToCpu(adam->getOptimizerParameterTensor("v"), gradientUpdateStream);

    expectAllClose(readCpuTensor(scaleWeights_h), expected.weights, 4e-5f, 4e-5f);
    expectAllClose(readCpuTensor(m_h), expected.m, 4e-5f, 4e-5f);
    expectAllClose(readCpuTensor(v_h), expected.v, 4e-5f, 4e-5f);
    EXPECT_FLOAT_EQ(adam->getT(), expected.t);

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

TEST(CustomLayer, CustomLossGradientFusesIntoDrivingCustomLayerAndMatchesNumericalReference) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor x_h(cpuPlacement, descriptor);
    Tensor y_h(cpuPlacement, descriptor);
    Tensor labels_h(cpuPlacement, descriptor);

    const std::vector<float> xValues{1.0f, 2.0f, -1.0f, 0.5f, -2.0f, 3.0f};
    const std::vector<float> yValues{-0.5f, 1.5f, 2.0f, 1.0f, 0.25f, -1.0f};
    const std::vector<float> labelValues{0.0f, -1.0f, 2.0f, 1.0f, -2.0f, 4.0f};
    const std::vector<float> initialScale{1.5f, -2.0f, 0.5f};

    writeCpuTensor(x_h, xValues);
    writeCpuTensor(y_h, yValues);
    writeCpuTensor(labels_h, labelValues);

    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    // Two input ports intentionally keep this test on the materialized-gradient path so the
    // CustomLoss fusion can be validated independently from optimizer-update fusion.
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(904, 1.0f, 0.0f, 0.0f, false)));

    NetworkInput xInput(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput yInput(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput labelsInput(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet xRivet;
    GradientRivet yRivet;
    CountingPassthrough xBridge;
    CountingPassthrough yBridge;
    CustomLayer custom(buildTwoInputSharedScaleExpression(gpuPlacement), {"x", "y"}, {"out"}, gpuPlacement, {scale}, false);
    CustomLoss loss(buildSquaredErrorLossExpression(gpuPlacement), buildSquaredErrorGradientExpression(gpuPlacement));
    CountingPassthrough lossSink;

    xInput.connectToNextLayer(&xRivet);
    xRivet.connectToNextLayer(&xBridge);
    xBridge.connectToNextLayer(&custom, 0, 0);
    yInput.connectToNextLayer(&yRivet);
    yRivet.connectToNextLayer(&yBridge);
    yBridge.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD));
    labelsInput.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::LABELS));
    loss.connectToNextLayer(&lossSink);

    compileAndInitialize({&xInput, &yInput, &labelsInput, &xRivet, &yRivet, &xBridge, &yBridge, &custom, &loss, &lossSink});

    ASSERT_TRUE(loss.isGradientFusedIntoDrivingLayer());
    EXPECT_EQ(custom.getNumFusedCustomLossGradients(), 1u);
    ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value())
        << "The two-input layer should not use the optimizer-update fusion path in this test.";

    std::vector<float> expectedLoss(xValues.size());
    std::vector<float> expectedPredictionGrad(xValues.size());
    std::vector<float> expectedXGrad(xValues.size());
    std::vector<float> expectedYGrad(yValues.size());
    std::vector<float> expectedScaleGrad(features, 0.0f);

    for (uint64_t i = 0; i < xValues.size(); ++i) {
        const uint64_t f = i % features;
        const float summedInput = xValues[i] + yValues[i];
        const float prediction = summedInput * initialScale[f];
        const float diff = prediction - labelValues[i];
        expectedLoss[i] = diff * diff;
        expectedPredictionGrad[i] = 2.0f * Loss::getLossScalingFactor() * diff;
        expectedXGrad[i] = expectedPredictionGrad[i] * initialScale[f];
        expectedYGrad[i] = expectedXGrad[i];
        expectedScaleGrad[f] += summedInput * expectedPredictionGrad[i];
    }

    xInput.forward(x_h, false, batchSize);
    yInput.forward(y_h, false, batchSize);
    labelsInput.forward(labels_h, false, batchSize);

    ASSERT_EQ(lossSink.forwardCalls, 1);
    ASSERT_EQ(xBridge.backwardCalls, 1);
    ASSERT_EQ(yBridge.backwardCalls, 1);

    Stream lossStream = loss.getStream();
    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();

    Tensor loss_h = copyTensorToCpu(lossSink.getFeatureInput().value(), lossStream);
    Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor yGrad_h = copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0]);
    Tensor scaleGrad_h = copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);

    expectAllClose(readCpuTensor(loss_h), expectedLoss, 2e-5f, 2e-5f);
    expectAllClose(readCpuTensor(xGrad_h), expectedXGrad, 3e-5f, 3e-5f);
    expectAllClose(readCpuTensor(yGrad_h), expectedYGrad, 3e-5f, 3e-5f);
    expectAllClose(readCpuTensor(scaleGrad_h), expectedScaleGrad, 4e-5f, 4e-5f);

    cleanupLayers({&xInput, &yInput, &labelsInput, &xRivet, &yRivet, &xBridge, &yBridge, &custom, &loss, &lossSink});
}

// Two inputs whose gradients differ, with the loss's gradient fused in: each input's gradient is its own value, and both
// match the numerical reference.
TEST(CustomLayer, CustomLossGradientFusesIntoATwoInputLayerWhoseInputGradientsDiffer) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor x_h(cpuPlacement, descriptor);
    Tensor y_h(cpuPlacement, descriptor);
    Tensor labels_h(cpuPlacement, descriptor);

    const std::vector<float> xValues{1.0f, 2.0f, -1.0f, 0.5f, -2.0f, 3.0f};
    const std::vector<float> yValues{-0.5f, 1.5f, 2.0f, 1.0f, 0.25f, -1.0f};
    const std::vector<float> labelValues{0.0f, -1.0f, 2.0f, 1.0f, -2.0f, 4.0f};
    const std::vector<float> initialScale{1.5f, -2.0f, 0.5f};

    writeCpuTensor(x_h, xValues);
    writeCpuTensor(y_h, yValues);
    writeCpuTensor(labels_h, labelValues);

    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(905, 1.0f, 0.0f, 0.0f, false)));

    NetworkInput xInput(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput yInput(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput labelsInput(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet xRivet;
    GradientRivet yRivet;
    CountingPassthrough xBridge;
    CountingPassthrough yBridge;
    CustomLayer custom(buildTwoInputProductScaleExpression(gpuPlacement), {"x", "y"}, {"out"}, gpuPlacement, {scale}, false);
    CustomLoss loss(buildSquaredErrorLossExpression(gpuPlacement), buildSquaredErrorGradientExpression(gpuPlacement));
    CountingPassthrough lossSink;

    xInput.connectToNextLayer(&xRivet);
    xRivet.connectToNextLayer(&xBridge);
    xBridge.connectToNextLayer(&custom, 0, 0);
    yInput.connectToNextLayer(&yRivet);
    yRivet.connectToNextLayer(&yBridge);
    yBridge.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD));
    labelsInput.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::LABELS));
    loss.connectToNextLayer(&lossSink);

    compileAndInitialize({&xInput, &yInput, &labelsInput, &xRivet, &yRivet, &xBridge, &yBridge, &custom, &loss, &lossSink});

    ASSERT_TRUE(loss.isGradientFusedIntoDrivingLayer());
    EXPECT_EQ(custom.getNumFusedCustomLossGradients(), 1u);
    ASSERT_NE(custom.getErrorOutputs()[0].value().getTensorId(), custom.getErrorOutputs()[1].value().getTensorId());

    std::vector<float> expectedXGrad(xValues.size());
    std::vector<float> expectedYGrad(yValues.size());
    std::vector<float> expectedScaleGrad(features, 0.0f);
    for (uint64_t i = 0; i < xValues.size(); ++i) {
        const uint64_t f = i % features;
        const float product = xValues[i] * yValues[i];
        const float diff = product * initialScale[f] - labelValues[i];
        const float predictionGrad = 2.0f * Loss::getLossScalingFactor() * diff;
        expectedXGrad[i] = predictionGrad * initialScale[f] * yValues[i];
        expectedYGrad[i] = predictionGrad * initialScale[f] * xValues[i];
        expectedScaleGrad[f] += product * predictionGrad;
    }

    xInput.forward(x_h, false, batchSize);
    yInput.forward(y_h, false, batchSize);
    labelsInput.forward(labels_h, false, batchSize);

    ASSERT_EQ(lossSink.forwardCalls, 1);
    ASSERT_EQ(xBridge.backwardCalls, 1);
    ASSERT_EQ(yBridge.backwardCalls, 1);

    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor yGrad_h = copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0]);
    Tensor scaleGrad_h = copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);

    expectAllClose(readCpuTensor(xGrad_h), expectedXGrad, 3e-5f, 3e-5f);
    expectAllClose(readCpuTensor(yGrad_h), expectedYGrad, 3e-5f, 3e-5f);
    expectAllClose(readCpuTensor(scaleGrad_h), expectedScaleGrad, 4e-5f, 4e-5f);

    cleanupLayers({&xInput, &yInput, &labelsInput, &xRivet, &yRivet, &xBridge, &yBridge, &custom, &loss, &lossSink});
}

TEST(CustomLayer, CustomLossGradientFusionFeedsMaterializedSgdOptimizerUpdateNumerically) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;
    const float learningRate = 0.5f;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor x_h(cpuPlacement, descriptor);
    Tensor labels_h(cpuPlacement, descriptor);

    const std::vector<float> xValues{1.0f, -2.0f, 0.5f, 3.0f, 1.5f, -1.0f};
    const std::vector<float> labelValues{0.0f, 1.0f, -1.0f, 2.0f, -0.5f, 0.25f};
    const std::vector<float> initialScale{1.0f, -1.5f, 2.0f};

    writeCpuTensor(x_h, xValues);
    writeCpuTensor(labels_h, labelValues);

    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(905, learningRate, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput labelsInput(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    CustomLayer custom(buildSingleInputScaleExpression(gpuPlacement), {"x"}, {"out"}, gpuPlacement, {scale}, false);
    CustomLoss loss(buildSquaredErrorLossExpression(gpuPlacement), buildSquaredErrorGradientExpression(gpuPlacement));
    CountingPassthrough lossSink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD));
    labelsInput.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::LABELS));
    loss.connectToNextLayer(&lossSink);

    compileAndInitialize({&input, &labelsInput, &gradientRivet, &bridge, &custom, &loss, &lossSink});

    ASSERT_TRUE(loss.isGradientFusedIntoDrivingLayer());
    EXPECT_EQ(custom.getNumFusedCustomLossGradients(), 1u);
    EXPECT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value())
        << "CustomLoss seeding may remain fused, but shared backward must materialize the parameter gradient for shared backward.";

    std::vector<float> expectedLoss(xValues.size());
    std::vector<float> expectedInputGrad(xValues.size());
    std::vector<float> rawScaleGradient(features, 0.0f);
    std::vector<float> expectedScale = initialScale;

    for (uint64_t i = 0; i < xValues.size(); ++i) {
        const uint64_t f = i % features;
        const float prediction = xValues[i] * initialScale[f];
        const float diff = prediction - labelValues[i];
        const float predictionGrad = 2.0f * Loss::getLossScalingFactor() * diff;
        expectedLoss[i] = diff * diff;
        expectedInputGrad[i] = predictionGrad * initialScale[f];
        rawScaleGradient[f] += xValues[i] * predictionGrad;
    }

    const float optimizerScale = learningRate / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
    subtractScaledInPlace(expectedScale, rawScaleGradient, optimizerScale);

    input.forward(x_h, false, batchSize);
    labelsInput.forward(labels_h, false, batchSize);

    ASSERT_EQ(lossSink.forwardCalls, 1);
    ASSERT_EQ(bridge.backwardCalls, 1);

    Stream lossStream = loss.getStream();
    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();

    Tensor loss_h = copyTensorToCpu(lossSink.getFeatureInput().value(), lossStream);
    Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor scaleWeights_h = copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream);

    expectAllClose(readCpuTensor(loss_h), expectedLoss, 2e-5f, 2e-5f);
    expectAllClose(readCpuTensor(xGrad_h), expectedInputGrad, 3e-5f, 3e-5f);
    expectAllClose(readCpuTensor(scaleWeights_h), expectedScale, 4e-5f, 4e-5f);

    cleanupLayers({&input, &labelsInput, &gradientRivet, &bridge, &custom, &loss, &lossSink});
}

void expectMaterializedSgdOptimizerAppliesConstraintNumericallyDuringBr63a(std::shared_ptr<ParameterConstraint> constraint,
                                                                          const std::vector<float>& labelValues,
                                                                          const std::function<float(float)>& projectValue) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;
    const float learningRate = 1.0f;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor x_h(cpuPlacement, descriptor);
    Tensor labels_h(cpuPlacement, descriptor);

    const std::vector<float> xValues{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const std::vector<float> initialScale{0.10f, 0.20f, 0.30f};

    ASSERT_EQ(labelValues.size(), xValues.size());
    writeCpuTensor(x_h, xValues);
    writeCpuTensor(labels_h, labelValues);

    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    scale->addConstraint(std::move(constraint));
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(906, learningRate, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput labelsInput(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    CustomLayer custom(buildSingleInputScaleExpression(gpuPlacement), {"x"}, {"out"}, gpuPlacement, {scale}, false);
    CustomLoss loss(buildSquaredErrorLossExpression(gpuPlacement), buildSquaredErrorGradientExpression(gpuPlacement));
    CountingPassthrough lossSink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD));
    labelsInput.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::LABELS));
    loss.connectToNextLayer(&lossSink);

    compileAndInitialize({&input, &labelsInput, &gradientRivet, &bridge, &custom, &loss, &lossSink});

    ASSERT_TRUE(loss.isGradientFusedIntoDrivingLayer());
    EXPECT_EQ(custom.getNumFusedCustomLossGradients(), 1u);
    EXPECT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value())
        << "CustomLoss seeding may remain fused, but shared backward must materialize the parameter gradient for shared backward.";

    std::vector<float> expectedLoss(xValues.size());
    std::vector<float> expectedInputGrad(xValues.size());
    std::vector<float> rawScaleGradient(features, 0.0f);
    std::vector<float> expectedScale = initialScale;

    for (uint64_t i = 0; i < xValues.size(); ++i) {
        const uint64_t f = i % features;
        const float prediction = xValues[i] * initialScale[f];
        const float diff = prediction - labelValues[i];
        const float predictionGrad = 2.0f * Loss::getLossScalingFactor() * diff;
        expectedLoss[i] = diff * diff;
        expectedInputGrad[i] = predictionGrad * initialScale[f];
        rawScaleGradient[f] += xValues[i] * predictionGrad;
    }

    const float optimizerScale = learningRate / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
    subtractScaledInPlace(expectedScale, rawScaleGradient, optimizerScale);
    for (float& value : expectedScale) {
        value = projectValue(value);
    }

    input.forward(x_h, false, batchSize);
    labelsInput.forward(labels_h, false, batchSize);

    ASSERT_EQ(lossSink.forwardCalls, 1);
    ASSERT_EQ(bridge.backwardCalls, 1);

    Stream lossStream = loss.getStream();
    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();

    Tensor loss_h = copyTensorToCpu(lossSink.getFeatureInput().value(), lossStream);
    Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor scaleWeights_h = copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream);

    expectAllClose(readCpuTensor(loss_h), expectedLoss, 2e-5f, 2e-5f);
    expectAllClose(readCpuTensor(xGrad_h), expectedInputGrad, 3e-5f, 3e-5f);
    expectAllClose(readCpuTensor(scaleWeights_h), expectedScale, 4e-5f, 4e-5f);

    cleanupLayers({&input, &labelsInput, &gradientRivet, &bridge, &custom, &loss, &lossSink});
}

TEST(CustomLayer, MaterializedSgdOptimizerAppliesNonNegativeConstraintNumerically) {
    expectMaterializedSgdOptimizerAppliesConstraintNumericallyDuringBr63a(
        std::make_shared<NonNegativeParameterConstraint>(),
        std::vector<float>({-10.0f, -10.0f, -10.0f, -10.0f, -10.0f, -10.0f}),
        [](float value) { return std::max(value, 0.0f); });
}

TEST(CustomLayer, MaterializedSgdOptimizerAppliesNonPositiveConstraintNumerically) {
    expectMaterializedSgdOptimizerAppliesConstraintNumericallyDuringBr63a(std::make_shared<NonPositiveParameterConstraint>(),
                                                                         std::vector<float>({10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f}),
                                                                         [](float value) { return std::min(value, 0.0f); });
}

TEST(CustomLayer, MaterializedSgdOptimizerAppliesMinConstraintNumerically) {
    expectMaterializedSgdOptimizerAppliesConstraintNumericallyDuringBr63a(
        std::make_shared<MinParameterConstraint>(-0.5),
        std::vector<float>({-10.0f, -10.0f, -10.0f, -10.0f, -10.0f, -10.0f}),
        [](float value) { return std::max(value, -0.5f); });
}

TEST(CustomLayer, MaterializedSgdOptimizerAppliesMaxConstraintNumerically) {
    expectMaterializedSgdOptimizerAppliesConstraintNumericallyDuringBr63a(std::make_shared<MaxParameterConstraint>(0.75),
                                                                         std::vector<float>({10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f}),
                                                                         [](float value) { return std::min(value, 0.75f); });
}

TEST(CustomLayer, MaterializedSgdOptimizerAppliesMinMaxConstraintNumerically) {
    expectMaterializedSgdOptimizerAppliesConstraintNumericallyDuringBr63a(
        std::make_shared<MinMaxParameterConstraint>(-0.5, 0.75),
        std::vector<float>({-10.0f, 0.25f, 10.0f, -10.0f, 0.25f, 10.0f}),
        [](float value) { return std::min(std::max(value, -0.5f), 0.75f); });
}

TEST(CustomLayer, CustomLossGradientStaysFusedWhenLossIsMaterializedToNetworkOutput) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;
    const float learningRate = 0.5f;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor x_h(cpuPlacement, descriptor);
    Tensor labels_h(cpuPlacement, descriptor);

    const std::vector<float> xValues{1.0f, -2.0f, 0.5f, 3.0f, 1.5f, -1.0f};
    const std::vector<float> labelValues{0.0f, 1.0f, -1.0f, 2.0f, -0.5f, 0.25f};
    const std::vector<float> initialScale{1.0f, -1.5f, 2.0f};

    writeCpuTensor(x_h, xValues);
    writeCpuTensor(labels_h, labelValues);

    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(907, learningRate, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput labelsInput(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    CustomLayer custom(buildSingleInputScaleExpression(gpuPlacement), {"x"}, {"out"}, gpuPlacement, {scale}, false);
    CustomLoss loss(buildSquaredErrorLossExpression(gpuPlacement), buildSquaredErrorGradientExpression(gpuPlacement));
    NetworkOutput lossOutput(cpuPlacement);

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD));
    labelsInput.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::LABELS));
    loss.connectToNextLayer(&lossOutput);

    compileAndInitialize({&input, &labelsInput, &gradientRivet, &bridge, &custom, &loss, &lossOutput});

    ASSERT_TRUE(loss.isGradientFusedIntoDrivingLayer());
    EXPECT_EQ(custom.getNumFusedCustomLossGradients(), 1u);
    EXPECT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value())
        << "Materializing the loss output must preserve fused loss seeding while shared backward keeps dW materialized.";
    ASSERT_TRUE(loss.getLossOutput().has_value());
    ASSERT_TRUE(lossOutput.getFeatureInput().has_value());
    ASSERT_TRUE(lossOutput.getFeatureOutput().has_value());
    EXPECT_TRUE(lossOutput.getFeatureInput().value() == loss.getLossOutput().value())
        << "NetworkOutput should consume the loss tensor materialized by CustomLoss, not a second scratch/copy tensor.";
    EXPECT_EQ(lossOutput.getFeatureOutput().value().getPlacement(), cpuPlacement);

    std::vector<float> expectedLoss(xValues.size());
    std::vector<float> expectedInputGrad(xValues.size());
    std::vector<float> rawScaleGradient(features, 0.0f);
    std::vector<float> expectedScale = initialScale;

    for (uint64_t i = 0; i < xValues.size(); ++i) {
        const uint64_t f = i % features;
        const float prediction = xValues[i] * initialScale[f];
        const float diff = prediction - labelValues[i];
        const float predictionGrad = 2.0f * Loss::getLossScalingFactor() * diff;
        expectedLoss[i] = diff * diff;
        expectedInputGrad[i] = predictionGrad * initialScale[f];
        rawScaleGradient[f] += xValues[i] * predictionGrad;
    }

    const float optimizerScale = learningRate / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
    subtractScaledInPlace(expectedScale, rawScaleGradient, optimizerScale);

    input.forward(x_h, false, batchSize);
    labelsInput.forward(labels_h, false, batchSize);
    lossOutput.getOutputReadyEvent().synchronize();

    ASSERT_EQ(bridge.backwardCalls, 1);

    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor scaleWeights_h = copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream);

    expectAllClose(readCpuTensor(lossOutput.getFeatureOutput().value()), expectedLoss, 2e-5f, 2e-5f);
    expectAllClose(readCpuTensor(xGrad_h), expectedInputGrad, 3e-5f, 3e-5f);
    expectAllClose(readCpuTensor(scaleWeights_h), expectedScale, 4e-5f, 4e-5f);

    cleanupLayers({&input, &labelsInput, &gradientRivet, &bridge, &custom, &loss, &lossOutput});
}

TEST(CustomLayer, CustomLossGradientFusesThroughForwardOnlyFanoutAndStillMaterializesLossOutput) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;
    const float learningRate = 0.5f;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor x_h(cpuPlacement, descriptor);
    Tensor labels_h(cpuPlacement, descriptor);

    const std::vector<float> xValues{1.0f, -2.0f, 0.5f, 3.0f, 1.5f, -1.0f};
    const std::vector<float> labelValues{0.0f, 1.0f, -1.0f, 2.0f, -0.5f, 0.25f};
    const std::vector<float> initialScale{1.0f, -1.5f, 2.0f};

    writeCpuTensor(x_h, xValues);
    writeCpuTensor(labels_h, labelValues);

    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(906, learningRate, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput labelsInput(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    CustomLayer custom(buildSingleInputScaleExpression(gpuPlacement), {"x"}, {"out"}, gpuPlacement, {scale}, false);
    TensorFanout fanout;
    CustomLoss loss(buildSquaredErrorLossExpression(gpuPlacement), buildSquaredErrorGradientExpression(gpuPlacement));
    CountingPassthrough lossSink;
    ForwardOnlySink scoresSink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&fanout);
    fanout.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD));
    fanout.connectToNextLayer(&scoresSink);
    labelsInput.connectToNextLayer(&loss, 0, static_cast<int>(Loss::ConnectionType::LABELS));
    loss.connectToNextLayer(&lossSink);

    // Match Network placement ordering: non-API fanout compiles before the upstream
    // trainable layer, so its single live backward edge can be fused/pruned first.
    compileAndInitialize({&input, &labelsInput, &gradientRivet, &bridge, &fanout, &custom, &loss, &lossSink, &scoresSink});

    ASSERT_TRUE(loss.isGradientFusedIntoDrivingLayer());
    EXPECT_EQ(custom.getNumFusedCustomLossGradients(), 1u);
    ASSERT_TRUE(loss.getLossOutput().has_value());
    ASSERT_TRUE(lossSink.getFeatureInput().has_value());
    EXPECT_TRUE(lossSink.getFeatureInput().value() == loss.getLossOutput().value())
        << "The loss forward expression should materialize directly into the loss output tensor consumed by reporting.";
    EXPECT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value())
        << "Forward-only fanout must preserve fused loss seeding while shared backward keeps dW materialized.";

    std::vector<float> expectedLoss(xValues.size());
    std::vector<float> expectedInputGrad(xValues.size());
    std::vector<float> expectedScores(xValues.size());
    std::vector<float> rawScaleGradient(features, 0.0f);
    std::vector<float> expectedScale = initialScale;

    for (uint64_t i = 0; i < xValues.size(); ++i) {
        const uint64_t f = i % features;
        const float prediction = xValues[i] * initialScale[f];
        const float diff = prediction - labelValues[i];
        const float predictionGrad = 2.0f * Loss::getLossScalingFactor() * diff;
        expectedScores[i] = prediction;
        expectedLoss[i] = diff * diff;
        expectedInputGrad[i] = predictionGrad * initialScale[f];
        rawScaleGradient[f] += xValues[i] * predictionGrad;
    }

    const float optimizerScale = learningRate / (static_cast<float>(batchSize) * Loss::getLossScalingFactor());
    subtractScaledInPlace(expectedScale, rawScaleGradient, optimizerScale);

    input.forward(x_h, false, batchSize);
    labelsInput.forward(labels_h, false, batchSize);

    ASSERT_EQ(lossSink.forwardCalls, 1);
    ASSERT_EQ(scoresSink.forwardCalls, 1);
    ASSERT_EQ(bridge.backwardCalls, 1);
    ASSERT_EQ(scoresSink.backwardCalls, 0);

    Stream lossStream = loss.getStream();
    Stream scoresStream = scoresSink.getStream();
    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();

    Tensor loss_h = copyTensorToCpu(lossSink.getFeatureInput().value(), lossStream);
    Tensor scores_h = copyTensorToCpu(scoresSink.getFeatureInput().value(), scoresStream);
    Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor scaleWeights_h = copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream);

    expectAllClose(readCpuTensor(loss_h), expectedLoss, 2e-5f, 2e-5f);
    expectAllClose(readCpuTensor(scores_h), expectedScores, 2e-5f, 2e-5f);
    expectAllClose(readCpuTensor(xGrad_h), expectedInputGrad, 3e-5f, 3e-5f);
    expectAllClose(readCpuTensor(scaleWeights_h), expectedScale, 4e-5f, 4e-5f);

    cleanupLayers({&input, &labelsInput, &gradientRivet, &bridge, &fanout, &custom, &loss, &lossSink, &scoresSink});
}

TEST(CustomLayer, MultipleApplicationsDoNotUseSingleApplicationOptimizerFusion) {
    const uint64_t batchSize = 1;
    const uint64_t features = 2;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureA_h(cpuPlacement, descriptor);
    Tensor featureB_h(cpuPlacement, descriptor);
    writeCpuTensor(featureA_h, {2.0f, 3.0f});
    writeCpuTensor(featureB_h, {-1.0f, 4.0f});

    constexpr float learningRate = 8.0f;
    const std::vector<float> initialScale{1.0f, -2.0f};
    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(903, learningRate, 0.0f, 0.0f, false)));

    NetworkInput inputA(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput inputB(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivetA;
    GradientRivet gradientRivetB;
    CountingPassthrough bridgeA;
    CountingPassthrough bridgeB;
    CustomLayer custom(buildSingleInputScaleExpression(gpuPlacement), {"x"}, {"out"}, gpuPlacement, {scale}, false);
    CountingPassthrough sinkA;
    CountingPassthrough sinkB;

    inputA.connectToNextLayer(&gradientRivetA);
    inputB.connectToNextLayer(&gradientRivetB);
    gradientRivetA.connectToNextLayer(&bridgeA);
    gradientRivetB.connectToNextLayer(&bridgeB);
    bridgeA.connectToNextLayer(&custom, 0, 0);
    bridgeB.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&sinkA, 0, 0);
    custom.connectToNextLayer(&sinkB, 1, 0);
    compileAndInitialize({&inputA, &inputB, &gradientRivetA, &gradientRivetB, &bridgeA, &bridgeB, &custom, &sinkA, &sinkB});

    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value());

    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    Tensor sentinelGrad_h(cpuPlacement, TensorDescriptor(DataType::FP32, {features}));
    writeCpuTensor(sentinelGrad_h, {501.0f, 502.0f});
    scale->getOptimizer()->getWeightsGradient().value().copyFromAsync(sentinelGrad_h, gradientUpdateStream);
    Event sentinelReady = gradientUpdateStream.putEvent();
    sentinelReady.synchronize();

    inputA.forward(featureA_h, false, batchSize);
    inputB.forward(featureB_h, false, batchSize);

    Tensor gradA_h(cpuPlacement, descriptor);
    Tensor gradB_h(cpuPlacement, descriptor);
    writeCpuTensor(gradA_h, {0.5f, -2.0f});
    writeCpuTensor(gradB_h, {1.5f, 0.25f});
    sinkA.getErrorOutput().value().copyFromAsync(gradA_h, custom.getStreams()[0]);
    sinkB.getErrorOutput().value().copyFromAsync(gradB_h, custom.getStreams()[1]);
    Event gradAReady = custom.getStreams()[0].putEvent();
    Event gradBReady = custom.getStreams()[1].putEvent();
    gradAReady.synchronize();
    gradBReady.synchronize();

    sinkA.backward(sinkA.getErrorOutput(), batchSize);
    Tensor scaleAfterFirstBackward_h = copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream);
    expectAllClose(readCpuTensor(scaleAfterFirstBackward_h), {1.0f, -2.0f});

    sinkB.backward(sinkB.getErrorOutput(), batchSize);

    Tensor scaleWeights_h = copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream);
    Tensor scaleGrad_h = copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);

    // Combined raw dScale = {2*0.5 + (-1)*1.5, 3*(-2) + 4*0.25} = {-0.5, -5.0}.
    const std::vector<float> expectedScaleGrad{-0.5f, -5.0f};
    expectAllClose(readCpuTensor(scaleGrad_h), expectedScaleGrad, 3e-5f, 3e-5f);
    expectAllClose(
        readCpuTensor(scaleWeights_h), applySgdReferenceUpdate(initialScale, expectedScaleGrad, learningRate, 2 * batchSize), 3e-5f, 3e-5f);

    cleanupLayers({&inputA, &inputB, &gradientRivetA, &gradientRivetB, &bridgeA, &bridgeB, &custom, &sinkA, &sinkB});
}

TEST(CustomLayer, PreForwardOnlyDeclaredInputIsNotForwardedToFusedEquation) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor x_h(cpuPlacement, descriptor);
    Tensor control_h(cpuPlacement, descriptor);
    writeCpuTensor(x_h, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    writeCpuTensor(control_h, {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f});

    NetworkInput xIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput controlIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CustomLayer custom(buildPreForwardOnlyInputExpression(gpuPlacement), {"x", "control"}, {"y"}, gpuPlacement, {}, true);
    CountingPassthrough sink;

    xIn.connectToNextLayer(&custom, 0, 0);
    controlIn.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&xIn, &controlIn, &custom, &sink});

    xIn.forward(x_h, false, batchSize);
    EXPECT_EQ(sink.forwardCalls, 0);
    controlIn.forward(control_h, false, batchSize);
    ASSERT_EQ(sink.forwardCalls, 1);

    Tensor result_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(result_h), {2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f});

    cleanupLayers({&xIn, &controlIn, &custom, &sink});
}

TEST(CustomLayer, MultiInputMultiOutputWaitsForAllInputsAndRoutesByPortIndex) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor lhs_h(cpuPlacement, descriptor);
    Tensor rhs_h(cpuPlacement, descriptor);
    writeCpuTensor(lhs_h, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    writeCpuTensor(rhs_h, {10.0f, 20.0f, 30.0f, 1.0f, 2.0f, 3.0f});

    NetworkInput lhsIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhsIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CountingPassthrough lhsBridge;
    CountingPassthrough rhsBridge;
    CustomLayer custom(buildTwoInputTwoOutputExpression(gpuPlacement), {"lhs", "rhs"}, {"sum", "diff"}, gpuPlacement, {}, true);
    CountingPassthrough diffSink;
    CountingPassthrough sumSink;

    lhsIn.connectToNextLayer(&lhsBridge);
    rhsIn.connectToNextLayer(&rhsBridge);
    lhsBridge.connectToNextLayer(&custom, 0, 0);
    rhsBridge.connectToNextLayer(&custom, 0, 1);

    // Intentionally connect the outputs in reverse order to validate port-index routing.
    custom.connectToNextLayer(&diffSink, 1, 0);
    custom.connectToNextLayer(&sumSink, 0, 0);

    compileAndInitialize({&lhsIn, &rhsIn, &lhsBridge, &rhsBridge, &custom, &diffSink, &sumSink});

    lhsIn.forward(lhs_h, false, batchSize);
    ASSERT_EQ(sumSink.forwardCalls, 0);
    ASSERT_EQ(diffSink.forwardCalls, 0);

    rhsIn.forward(rhs_h, false, batchSize);
    ASSERT_EQ(sumSink.forwardCalls, 1);
    ASSERT_EQ(diffSink.forwardCalls, 1);

    Tensor sum_h = copyTensorToCpu(sumSink.getFeatureInput().value(), custom.getStreams()[0]);
    Tensor diff_h = copyTensorToCpu(diffSink.getFeatureInput().value(), custom.getStreams()[0]);

    expectAllClose(readCpuTensor(sum_h), {11.0f, 22.0f, 33.0f, 5.0f, 7.0f, 9.0f});
    expectAllClose(readCpuTensor(diff_h), {-9.0f, -18.0f, -27.0f, 3.0f, 3.0f, 3.0f});

    cleanupLayers({&lhsIn, &rhsIn, &lhsBridge, &rhsBridge, &custom, &diffSink, &sumSink});
}

TEST(CustomLayer, MultiInputInferenceOnlyForwardCycleResetsStateWithoutBackward) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor lhsPass1_h(cpuPlacement, descriptor);
    Tensor rhsPass1_h(cpuPlacement, descriptor);
    Tensor lhsPass2_h(cpuPlacement, descriptor);
    Tensor rhsPass2_h(cpuPlacement, descriptor);
    writeCpuTensor(lhsPass1_h, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    writeCpuTensor(rhsPass1_h, {10.0f, 20.0f, 30.0f, 1.0f, 2.0f, 3.0f});
    writeCpuTensor(lhsPass2_h, {-1.0f, -2.0f, -3.0f, 8.0f, 9.0f, 10.0f});
    writeCpuTensor(rhsPass2_h, {5.0f, 4.0f, 3.0f, -2.0f, -4.0f, -6.0f});

    NetworkInput lhsIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhsIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CountingPassthrough lhsBridge;
    CountingPassthrough rhsBridge;
    CustomLayer custom(buildTwoInputTwoOutputExpression(gpuPlacement), {"lhs", "rhs"}, {"sum", "diff"}, gpuPlacement, {}, true);
    CountingPassthrough sumSink;
    CountingPassthrough diffSink;

    lhsIn.connectToNextLayer(&lhsBridge);
    rhsIn.connectToNextLayer(&rhsBridge);
    lhsBridge.connectToNextLayer(&custom, 0, 0);
    rhsBridge.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&sumSink, 0, 0);
    custom.connectToNextLayer(&diffSink, 1, 0);

    compileAndInitialize({&lhsIn, &rhsIn, &lhsBridge, &rhsBridge, &custom, &sumSink, &diffSink});

    auto runPass = [&](const Tensor& lhs_h,
                       const Tensor& rhs_h,
                       const std::vector<float>& expectedSum,
                       const std::vector<float>& expectedDiff,
                       int expectedCalls) {
        lhsIn.forward(lhs_h, false, batchSize);
        ASSERT_EQ(sumSink.forwardCalls, expectedCalls - 1);
        ASSERT_EQ(diffSink.forwardCalls, expectedCalls - 1);

        rhsIn.forward(rhs_h, false, batchSize);
        ASSERT_EQ(sumSink.forwardCalls, expectedCalls);
        ASSERT_EQ(diffSink.forwardCalls, expectedCalls);

        Tensor sum_h = copyTensorToCpu(sumSink.getFeatureInput().value(), custom.getStreams()[0]);
        Tensor diff_h = copyTensorToCpu(diffSink.getFeatureInput().value(), custom.getStreams()[0]);
        expectAllClose(readCpuTensor(sum_h), expectedSum);
        expectAllClose(readCpuTensor(diff_h), expectedDiff);
    };

    runPass(lhsPass1_h, rhsPass1_h, {11.0f, 22.0f, 33.0f, 5.0f, 7.0f, 9.0f}, {-9.0f, -18.0f, -27.0f, 3.0f, 3.0f, 3.0f}, 1);
    runPass(lhsPass2_h, rhsPass2_h, {4.0f, 2.0f, 0.0f, 6.0f, 5.0f, 4.0f}, {-6.0f, -6.0f, -6.0f, 10.0f, 13.0f, 16.0f}, 2);

    cleanupLayers({&lhsIn, &rhsIn, &lhsBridge, &rhsBridge, &custom, &sumSink, &diffSink});
}

TEST(CustomLayer, PromotedBf16InputBackwardRequirementsPreservePhysicalGradientStorageDType) {
    const uint64_t batchSize = 2;
    const uint64_t width = 4;

    NetworkInput valuesIn(gpuPlacement, DataType::BF16, std::vector<unsigned long>{batchSize, width});
    GradientRivet valuesGradientRivet;
    CountingPassthrough valuesBridge;
    CustomLayer custom(buildPromotedBf16SquareExpression(gpuPlacement),
                       {"values"},
                       {"square"},
                       gpuPlacement,
                       {},
                       false);
    CountingPassthrough sink;

    valuesIn.connectToNextLayer(&valuesGradientRivet);
    valuesGradientRivet.connectToNextLayer(&valuesBridge);
    valuesBridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);

    // Requirement-mode (saved-forward) backward differentiates a training-build forward
    // expression.  That build is already dtype-resolved inside FusedEquation, so
    // CustomLayer must still restore the physical input-gradient storage contract
    // before AutoDiff chooses the terminal values_grad materialization dtype.
    EXPECT_NO_THROW(compileAndInitialize({&valuesIn, &valuesGradientRivet, &valuesBridge, &custom, &sink}));

    ASSERT_EQ(custom.getErrorOutputs().size(), 1u);
    ASSERT_TRUE(custom.getErrorOutputs()[0].has_value());
    EXPECT_EQ(custom.getErrorOutputs()[0]->getDataType(), DataType::BF16);

    cleanupLayers({&valuesIn, &valuesGradientRivet, &valuesBridge, &custom, &sink});
}

TEST(CustomLayer, Bf16BroadcastBackwardSpecializesReductionOutputToPreallocatedGradientDType) {
    const uint64_t batchSize = 2;
    const uint64_t forecastDays = 3;
    const uint64_t width = 4;

    NetworkInput futureIn(
        gpuPlacement, DataType::BF16, std::vector<unsigned long>{batchSize, forecastDays, width});
    NetworkInput contextIn(gpuPlacement, DataType::BF16, std::vector<unsigned long>{batchSize, width});
    GradientRivet futureGradientRivet;
    GradientRivet contextGradientRivet;
    CountingPassthrough futureBridge;
    CountingPassthrough contextBridge;
    CustomLayer custom(buildBf16BroadcastContextExpression(gpuPlacement),
                       {"future_tokens", "series_context"},
                       {"feature_output"},
                       gpuPlacement,
                       {},
                       false);
    CountingPassthrough sink;

    futureIn.connectToNextLayer(&futureGradientRivet);
    futureGradientRivet.connectToNextLayer(&futureBridge);
    contextIn.connectToNextLayer(&contextGradientRivet);
    contextGradientRivet.connectToNextLayer(&contextBridge);
    futureBridge.connectToNextLayer(&custom, 0, 0);
    contextBridge.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&sink);

    // Compilation/initialization stamps the CustomLayer backward plan into the
    // graph-level BF16 input-gradient buffers.  Before runtime dtype specialization,
    // AutoDiff defaulted the broadcast REDUCE_SUM output to FP32 and this step threw
    // "Preallocated reduction output tensor dtype does not match...".
    EXPECT_NO_THROW(compileAndInitialize(
        {&futureIn, &contextIn, &futureGradientRivet, &contextGradientRivet, &futureBridge, &contextBridge, &custom, &sink}));

    ASSERT_EQ(custom.getErrorOutputs().size(), 2u);
    ASSERT_TRUE(custom.getErrorOutputs()[0].has_value());
    ASSERT_TRUE(custom.getErrorOutputs()[1].has_value());
    EXPECT_EQ(custom.getErrorOutputs()[0]->getDataType(), DataType::BF16);
    EXPECT_EQ(custom.getErrorOutputs()[1]->getDataType(), DataType::BF16);

    cleanupLayers(
        {&futureIn, &contextIn, &futureGradientRivet, &contextGradientRivet, &futureBridge, &contextBridge, &custom, &sink});
}

TEST(CustomLayer, MultiInputMultiOutputBackwardWaitsForAllOutputGradients) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor lhs_h(cpuPlacement, descriptor);
    Tensor rhs_h(cpuPlacement, descriptor);
    writeCpuTensor(lhs_h, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    writeCpuTensor(rhs_h, {10.0f, 20.0f, 30.0f, 1.0f, 2.0f, 3.0f});

    NetworkInput lhsIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhsIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CountingPassthrough lhsBridge;
    CountingPassthrough rhsBridge;
    CustomLayer custom(buildTwoInputTwoOutputExpression(gpuPlacement), {"lhs", "rhs"}, {"sum", "diff"}, gpuPlacement, {}, false);
    CountingPassthrough sumSink;
    CountingPassthrough diffSink;
    GradientRivet gradientRivetLhs, gradientRivetRhs;

    lhsIn.connectToNextLayer(&gradientRivetLhs);
    gradientRivetLhs.connectToNextLayer(&lhsBridge);

    rhsIn.connectToNextLayer(&gradientRivetRhs);
    gradientRivetRhs.connectToNextLayer(&rhsBridge);

    lhsBridge.connectToNextLayer(&custom, 0, 0);
    rhsBridge.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&sumSink, 0, 0);
    custom.connectToNextLayer(&diffSink, 1, 0);

    compileAndInitialize({&lhsIn, &rhsIn, &lhsBridge, &rhsBridge, &custom, &sumSink, &diffSink, &gradientRivetLhs, &gradientRivetRhs});

    lhsIn.forward(lhs_h, false, batchSize);
    rhsIn.forward(rhs_h, false, batchSize);

    ASSERT_TRUE(sumSink.getErrorOutput().has_value());
    ASSERT_TRUE(diffSink.getErrorOutput().has_value());

    Tensor sumGrad_h(cpuPlacement, descriptor);
    Tensor diffGrad_h(cpuPlacement, descriptor);
    writeCpuTensor(sumGrad_h, {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});
    writeCpuTensor(diffGrad_h, {2.0f, 2.0f, 2.0f, -1.0f, -1.0f, -1.0f});

    sumSink.getErrorOutput().value().copyFromAsync(sumGrad_h, custom.getStreams()[0]);
    diffSink.getErrorOutput().value().copyFromAsync(diffGrad_h, custom.getStreams()[0]);
    Event gradsReady = custom.getStreams()[0].putEvent();
    gradsReady.synchronize();

    sumSink.backward(sumSink.getErrorOutput(), batchSize);
    ASSERT_EQ(lhsBridge.backwardCalls, 0);
    ASSERT_EQ(rhsBridge.backwardCalls, 0);

    diffSink.backward(diffSink.getErrorOutput(), batchSize);
    ASSERT_EQ(lhsBridge.backwardCalls, 1);
    ASSERT_EQ(rhsBridge.backwardCalls, 1);

    ASSERT_EQ(custom.getErrorOutputs().size(), 2u);
    ASSERT_TRUE(custom.getErrorOutputs()[0].has_value());
    ASSERT_TRUE(custom.getErrorOutputs()[1].has_value());

    Tensor lhsGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor rhsGrad_h = copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0]);

    // d(sum)/d(lhs)=1, d(diff)/d(lhs)=1 => lhs_grad = grad_sum + grad_diff
    expectAllClose(readCpuTensor(lhsGrad_h), {3.0f, 3.0f, 3.0f, 0.0f, 0.0f, 0.0f});
    // d(sum)/d(rhs)=1, d(diff)/d(rhs)=-1 => rhs_grad = grad_sum - grad_diff
    expectAllClose(readCpuTensor(rhsGrad_h), {-1.0f, -1.0f, -1.0f, 2.0f, 2.0f, 2.0f});

    cleanupLayers({&lhsIn, &rhsIn, &lhsBridge, &rhsBridge, &custom, &sumSink, &diffSink});
}

TEST(CustomLayer, MultiInputMultiOutputTwoPassForwardBackwardCycleResetsState) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    Tensor lhsPass1_h(cpuPlacement, descriptor);
    Tensor rhsPass1_h(cpuPlacement, descriptor);
    writeCpuTensor(lhsPass1_h, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    writeCpuTensor(rhsPass1_h, {10.0f, 20.0f, 30.0f, 1.0f, 2.0f, 3.0f});

    Tensor lhsPass2_h(cpuPlacement, descriptor);
    Tensor rhsPass2_h(cpuPlacement, descriptor);
    writeCpuTensor(lhsPass2_h, {-1.0f, -2.0f, -3.0f, 8.0f, 9.0f, 10.0f});
    writeCpuTensor(rhsPass2_h, {5.0f, 4.0f, 3.0f, -2.0f, -4.0f, -6.0f});

    NetworkInput lhsIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhsIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivetLhs, gradientRivetRhs;
    CountingPassthrough lhsBridge;
    CountingPassthrough rhsBridge;
    CustomLayer custom(buildTwoInputTwoOutputExpression(gpuPlacement), {"lhs", "rhs"}, {"sum", "diff"}, gpuPlacement, {}, false);
    CountingPassthrough sumSink;
    CountingPassthrough diffSink;

    lhsIn.connectToNextLayer(&gradientRivetLhs);
    gradientRivetLhs.connectToNextLayer(&lhsBridge);

    rhsIn.connectToNextLayer(&gradientRivetRhs);
    gradientRivetRhs.connectToNextLayer(&rhsBridge);

    lhsBridge.connectToNextLayer(&custom, 0, 0);
    rhsBridge.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&sumSink, 0, 0);
    custom.connectToNextLayer(&diffSink, 1, 0);

    compileAndInitialize({&lhsIn, &rhsIn, &gradientRivetLhs, &gradientRivetRhs, &lhsBridge, &rhsBridge, &custom, &sumSink, &diffSink});

    ASSERT_TRUE(sumSink.getErrorOutput().has_value());
    ASSERT_TRUE(diffSink.getErrorOutput().has_value());

    auto runPass = [&](const Tensor& lhs_h,
                       const Tensor& rhs_h,
                       const std::vector<float>& sumGradValues,
                       const std::vector<float>& diffGradValues,
                       const std::vector<float>& expectedSum,
                       const std::vector<float>& expectedDiff,
                       const std::vector<float>& expectedLhsGrad,
                       const std::vector<float>& expectedRhsGrad,
                       int expectedForwardCalls,
                       int expectedBackwardCalls) {
        lhsIn.forward(lhs_h, false, batchSize);
        ASSERT_EQ(sumSink.forwardCalls, expectedForwardCalls - 1);
        ASSERT_EQ(diffSink.forwardCalls, expectedForwardCalls - 1);

        rhsIn.forward(rhs_h, false, batchSize);
        ASSERT_EQ(sumSink.forwardCalls, expectedForwardCalls);
        ASSERT_EQ(diffSink.forwardCalls, expectedForwardCalls);

        Tensor sum_h = copyTensorToCpu(sumSink.getFeatureInput().value(), custom.getStreams()[0]);
        Tensor diff_h = copyTensorToCpu(diffSink.getFeatureInput().value(), custom.getStreams()[0]);
        expectAllClose(readCpuTensor(sum_h), expectedSum);
        expectAllClose(readCpuTensor(diff_h), expectedDiff);

        Tensor sumGrad_h(cpuPlacement, descriptor);
        Tensor diffGrad_h(cpuPlacement, descriptor);
        writeCpuTensor(sumGrad_h, sumGradValues);
        writeCpuTensor(diffGrad_h, diffGradValues);

        sumSink.getErrorOutput().value().copyFromAsync(sumGrad_h, custom.getStreams()[0]);
        diffSink.getErrorOutput().value().copyFromAsync(diffGrad_h, custom.getStreams()[0]);
        Event gradsReady = custom.getStreams()[0].putEvent();
        gradsReady.synchronize();

        sumSink.backward(sumSink.getErrorOutput(), batchSize);
        ASSERT_EQ(lhsBridge.backwardCalls, expectedBackwardCalls - 1);
        ASSERT_EQ(rhsBridge.backwardCalls, expectedBackwardCalls - 1);

        diffSink.backward(diffSink.getErrorOutput(), batchSize);
        ASSERT_EQ(lhsBridge.backwardCalls, expectedBackwardCalls);
        ASSERT_EQ(rhsBridge.backwardCalls, expectedBackwardCalls);

        ASSERT_EQ(custom.getErrorOutputs().size(), 2u);
        ASSERT_TRUE(custom.getErrorOutputs()[0].has_value());
        ASSERT_TRUE(custom.getErrorOutputs()[1].has_value());

        Tensor lhsGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
        Tensor rhsGrad_h = copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0]);
        expectAllClose(readCpuTensor(lhsGrad_h), expectedLhsGrad);
        expectAllClose(readCpuTensor(rhsGrad_h), expectedRhsGrad);
    };

    runPass(lhsPass1_h,
            rhsPass1_h,
            {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
            {2.0f, 2.0f, 2.0f, -1.0f, -1.0f, -1.0f},
            {11.0f, 22.0f, 33.0f, 5.0f, 7.0f, 9.0f},
            {-9.0f, -18.0f, -27.0f, 3.0f, 3.0f, 3.0f},
            {3.0f, 3.0f, 3.0f, 0.0f, 0.0f, 0.0f},
            {-1.0f, -1.0f, -1.0f, 2.0f, 2.0f, 2.0f},
            1,
            1);

    runPass(lhsPass2_h,
            rhsPass2_h,
            {-2.0f, 0.5f, 1.5f, 3.0f, -4.0f, 2.0f},
            {0.25f, -1.0f, 2.5f, -3.0f, 1.0f, 4.0f},
            {4.0f, 2.0f, 0.0f, 6.0f, 5.0f, 4.0f},
            {-6.0f, -6.0f, -6.0f, 10.0f, 13.0f, 16.0f},
            {-1.75f, -0.5f, 4.0f, 0.0f, -3.0f, 6.0f},
            {-2.25f, 1.5f, -1.0f, 6.0f, -5.0f, -2.0f},
            2,
            2);

    cleanupLayers({&lhsIn, &rhsIn, &gradientRivetLhs, &gradientRivetRhs, &lhsBridge, &rhsBridge, &custom, &sumSink, &diffSink});
}

TEST(CustomLayer, ParameterStorageContextIncludesAllNamedInputs) {
    const uint64_t batchSize = 2;
    const uint64_t features = 4;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor lhs_h(cpuPlacement, descriptor);
    Tensor rhs_h(cpuPlacement, descriptor);
    writeCpuTensor(lhs_h, {1.0f, 2.0f, 3.0f, 4.0f, 0.5f, 1.5f, 2.5f, 3.5f});
    writeCpuTensor(rhs_h, {10.0f, 20.0f, 30.0f, 40.0f, 1.0f, 2.0f, 3.0f, 4.0f});

    auto bias = std::make_shared<ContextAwareBiasParameter>();

    NetworkInput lhsIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhsIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CountingPassthrough lhsBridge;
    CountingPassthrough rhsBridge;
    CustomLayer custom(buildTwoInputParameterizedExpression(gpuPlacement), {"lhs", "rhs"}, {"out"}, gpuPlacement, {bias}, true);
    CountingPassthrough sink;

    lhsIn.connectToNextLayer(&lhsBridge);
    rhsIn.connectToNextLayer(&rhsBridge);
    lhsBridge.connectToNextLayer(&custom, 0, 0);
    rhsBridge.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&sink, 0, 0);

    compileAndInitialize({&lhsIn, &rhsIn, &lhsBridge, &rhsBridge, &custom, &sink});

    ASSERT_EQ(bias->seenFeatureInputCount, 2u);
    ASSERT_TRUE(bias->sawLhs);
    ASSERT_TRUE(bias->sawRhs);
    ASSERT_EQ(bias->rhsDimensions, descriptor.getDimensions());
    ASSERT_TRUE(bias->getStorage().has_value());
    ASSERT_EQ(bias->getStorage().value().getDimensions(), (std::vector<unsigned long>{features}));

    cleanupLayers({&lhsIn, &rhsIn, &lhsBridge, &rhsBridge, &custom, &sink});
}

TEST(CustomLayer, MultiInputMultiOutputTwoPassForwardBackwardCycleResetsStateWithReversedSecondPassArrivalOrder) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    Tensor lhsPass1_h(cpuPlacement, descriptor);
    Tensor rhsPass1_h(cpuPlacement, descriptor);
    writeCpuTensor(lhsPass1_h, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    writeCpuTensor(rhsPass1_h, {10.0f, 20.0f, 30.0f, 1.0f, 2.0f, 3.0f});

    Tensor lhsPass2_h(cpuPlacement, descriptor);
    Tensor rhsPass2_h(cpuPlacement, descriptor);
    writeCpuTensor(lhsPass2_h, {-1.0f, -2.0f, -3.0f, 8.0f, 9.0f, 10.0f});
    writeCpuTensor(rhsPass2_h, {5.0f, 4.0f, 3.0f, -2.0f, -4.0f, -6.0f});

    NetworkInput lhsIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhsIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivetLhs, gradientRivetRhs;
    CountingPassthrough lhsBridge;
    CountingPassthrough rhsBridge;
    CustomLayer custom(buildTwoInputTwoOutputExpression(gpuPlacement), {"lhs", "rhs"}, {"sum", "diff"}, gpuPlacement, {}, false);
    CountingPassthrough sumSink;
    CountingPassthrough diffSink;

    lhsIn.connectToNextLayer(&gradientRivetLhs);
    gradientRivetLhs.connectToNextLayer(&lhsBridge);

    rhsIn.connectToNextLayer(&gradientRivetRhs);
    gradientRivetRhs.connectToNextLayer(&rhsBridge);

    lhsBridge.connectToNextLayer(&custom, 0, 0);
    rhsBridge.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&sumSink, 0, 0);
    custom.connectToNextLayer(&diffSink, 1, 0);

    compileAndInitialize({&lhsIn, &rhsIn, &gradientRivetLhs, &gradientRivetRhs, &lhsBridge, &rhsBridge, &custom, &sumSink, &diffSink});

    ASSERT_TRUE(sumSink.getErrorOutput().has_value());
    ASSERT_TRUE(diffSink.getErrorOutput().has_value());

    // Pass 1 in the ordinary arrival order.
    lhsIn.forward(lhsPass1_h, false, batchSize);
    ASSERT_EQ(sumSink.forwardCalls, 0);
    ASSERT_EQ(diffSink.forwardCalls, 0);

    rhsIn.forward(rhsPass1_h, false, batchSize);
    ASSERT_EQ(sumSink.forwardCalls, 1);
    ASSERT_EQ(diffSink.forwardCalls, 1);

    Tensor sumPass1_h = copyTensorToCpu(sumSink.getFeatureInput().value(), custom.getStreams()[0]);
    Tensor diffPass1_h = copyTensorToCpu(diffSink.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(sumPass1_h), {11.0f, 22.0f, 33.0f, 5.0f, 7.0f, 9.0f});
    expectAllClose(readCpuTensor(diffPass1_h), {-9.0f, -18.0f, -27.0f, 3.0f, 3.0f, 3.0f});

    Tensor sumGradPass1_h(cpuPlacement, descriptor);
    Tensor diffGradPass1_h(cpuPlacement, descriptor);
    writeCpuTensor(sumGradPass1_h, {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});
    writeCpuTensor(diffGradPass1_h, {2.0f, 2.0f, 2.0f, -1.0f, -1.0f, -1.0f});

    sumSink.getErrorOutput().value().copyFromAsync(sumGradPass1_h, custom.getStreams()[0]);
    diffSink.getErrorOutput().value().copyFromAsync(diffGradPass1_h, custom.getStreams()[0]);
    Event gradsPass1Ready = custom.getStreams()[0].putEvent();
    gradsPass1Ready.synchronize();

    sumSink.backward(sumSink.getErrorOutput(), batchSize);
    ASSERT_EQ(lhsBridge.backwardCalls, 0);
    ASSERT_EQ(rhsBridge.backwardCalls, 0);

    diffSink.backward(diffSink.getErrorOutput(), batchSize);
    ASSERT_EQ(lhsBridge.backwardCalls, 1);
    ASSERT_EQ(rhsBridge.backwardCalls, 1);

    Tensor lhsGradPass1_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor rhsGradPass1_h = copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(lhsGradPass1_h), {3.0f, 3.0f, 3.0f, 0.0f, 0.0f, 0.0f});
    expectAllClose(readCpuTensor(rhsGradPass1_h), {-1.0f, -1.0f, -1.0f, 2.0f, 2.0f, 2.0f});

    // Pass 2 reverses both forward and backward arrival order to stress the reset logic.
    rhsIn.forward(rhsPass2_h, false, batchSize);
    ASSERT_EQ(sumSink.forwardCalls, 1);
    ASSERT_EQ(diffSink.forwardCalls, 1);

    lhsIn.forward(lhsPass2_h, false, batchSize);
    ASSERT_EQ(sumSink.forwardCalls, 2);
    ASSERT_EQ(diffSink.forwardCalls, 2);

    Tensor sumPass2_h = copyTensorToCpu(sumSink.getFeatureInput().value(), custom.getStreams()[0]);
    Tensor diffPass2_h = copyTensorToCpu(diffSink.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(sumPass2_h), {4.0f, 2.0f, 0.0f, 6.0f, 5.0f, 4.0f});
    expectAllClose(readCpuTensor(diffPass2_h), {-6.0f, -6.0f, -6.0f, 10.0f, 13.0f, 16.0f});

    Tensor sumGradPass2_h(cpuPlacement, descriptor);
    Tensor diffGradPass2_h(cpuPlacement, descriptor);
    writeCpuTensor(sumGradPass2_h, {-2.0f, 0.5f, 1.5f, 3.0f, -4.0f, 2.0f});
    writeCpuTensor(diffGradPass2_h, {0.25f, -1.0f, 2.5f, -3.0f, 1.0f, 4.0f});

    sumSink.getErrorOutput().value().copyFromAsync(sumGradPass2_h, custom.getStreams()[0]);
    diffSink.getErrorOutput().value().copyFromAsync(diffGradPass2_h, custom.getStreams()[0]);
    Event gradsPass2Ready = custom.getStreams()[0].putEvent();
    gradsPass2Ready.synchronize();

    diffSink.backward(diffSink.getErrorOutput(), batchSize);
    ASSERT_EQ(lhsBridge.backwardCalls, 1);
    ASSERT_EQ(rhsBridge.backwardCalls, 1);

    sumSink.backward(sumSink.getErrorOutput(), batchSize);
    ASSERT_EQ(lhsBridge.backwardCalls, 2);
    ASSERT_EQ(rhsBridge.backwardCalls, 2);

    Tensor lhsGradPass2_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor rhsGradPass2_h = copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(lhsGradPass2_h), {-1.75f, -0.5f, 4.0f, 0.0f, -3.0f, 6.0f});
    expectAllClose(readCpuTensor(rhsGradPass2_h), {-2.25f, 1.5f, -1.0f, 6.0f, -5.0f, -2.0f});

    cleanupLayers({&lhsIn, &rhsIn, &gradientRivetLhs, &gradientRivetRhs, &lhsBridge, &rhsBridge, &custom, &sumSink, &diffSink});
}

TEST(CustomLayer, ThreeInputThreeOutputSupportsMultipleSameShapeConnectionsByDifferentLayers) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor a_h(cpuPlacement, descriptor);
    Tensor b_h(cpuPlacement, descriptor);
    Tensor c_h(cpuPlacement, descriptor);
    writeCpuTensor(a_h, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    writeCpuTensor(b_h, {10.0f, 20.0f, 30.0f, -1.0f, -2.0f, -3.0f});
    writeCpuTensor(c_h, {7.0f, 8.0f, 9.0f, 0.5f, 1.5f, 2.5f});

    NetworkInput aIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput bIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput cIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CountingPassthrough aBridge;
    CountingPassthrough bBridge;
    CountingPassthrough cBridge;
    CustomLayer custom(
        buildThreeInputThreeOutputExpression(gpuPlacement), {"a", "b", "c"}, {"out_a", "out_b", "out_c"}, gpuPlacement, {}, true);
    CountingPassthrough sinkB;
    CountingPassthrough sinkC;
    CountingPassthrough sinkA;

    aIn.connectToNextLayer(&aBridge);
    bIn.connectToNextLayer(&bBridge);
    cIn.connectToNextLayer(&cBridge);

    aBridge.connectToNextLayer(&custom, 0, 0);
    bBridge.connectToNextLayer(&custom, 0, 1);
    cBridge.connectToNextLayer(&custom, 0, 2);

    // Connect outputs in a different order than declaration to validate routing by port index.
    custom.connectToNextLayer(&sinkB, 1, 0);
    custom.connectToNextLayer(&sinkC, 2, 0);
    custom.connectToNextLayer(&sinkA, 0, 0);

    compileAndInitialize({&aIn, &bIn, &cIn, &aBridge, &bBridge, &cBridge, &custom, &sinkA, &sinkB, &sinkC});

    aIn.forward(a_h, false, batchSize);
    bIn.forward(b_h, false, batchSize);
    ASSERT_EQ(sinkA.forwardCalls, 0);
    ASSERT_EQ(sinkB.forwardCalls, 0);
    ASSERT_EQ(sinkC.forwardCalls, 0);

    cIn.forward(c_h, false, batchSize);
    ASSERT_EQ(sinkA.forwardCalls, 1);
    ASSERT_EQ(sinkB.forwardCalls, 1);
    ASSERT_EQ(sinkC.forwardCalls, 1);

    Tensor outA_h = copyTensorToCpu(sinkA.getFeatureInput().value(), custom.getStreams()[0]);
    Tensor outB_h = copyTensorToCpu(sinkB.getFeatureInput().value(), custom.getStreams()[0]);
    Tensor outC_h = copyTensorToCpu(sinkC.getFeatureInput().value(), custom.getStreams()[0]);

    expectAllClose(readCpuTensor(outA_h), {2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f});
    expectAllClose(readCpuTensor(outB_h), {12.0f, 22.0f, 32.0f, 1.0f, 0.0f, -1.0f});
    expectAllClose(readCpuTensor(outC_h), {10.0f, 11.0f, 12.0f, 3.5f, 4.5f, 5.5f});

    cleanupLayers({&aIn, &bIn, &cIn, &aBridge, &bBridge, &cBridge, &custom, &sinkA, &sinkB, &sinkC});
}

TEST(CustomLayer, SharedNamedParametersDriveMultipleInputAndOutputConnections) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor x_h(cpuPlacement, descriptor);
    Tensor y_h(cpuPlacement, descriptor);
    writeCpuTensor(x_h, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    writeCpuTensor(y_h, {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f});

    auto scale = std::make_shared<FixedVectorParameter>("scale", std::vector<float>{2.0f, 3.0f, 4.0f}, false);
    auto bias = std::make_shared<FixedVectorParameter>("bias", std::vector<float>{10.0f, 20.0f, 30.0f}, false);

    NetworkInput xIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput yIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CountingPassthrough xBridge;
    CountingPassthrough yBridge;
    CustomLayer custom(
        buildSharedScaleBiasTwoInputTwoOutputExpression(gpuPlacement), {"x", "y"}, {"out_x", "out_y"}, gpuPlacement, {scale, bias}, true);
    CountingPassthrough outYSink;
    CountingPassthrough outXSink;

    xIn.connectToNextLayer(&xBridge);
    yIn.connectToNextLayer(&yBridge);
    xBridge.connectToNextLayer(&custom, 0, 0);
    yBridge.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&outYSink, 1, 0);
    custom.connectToNextLayer(&outXSink, 0, 0);

    compileAndInitialize({&xIn, &yIn, &xBridge, &yBridge, &custom, &outYSink, &outXSink});

    xIn.forward(x_h, false, batchSize);
    ASSERT_EQ(outXSink.forwardCalls, 0);
    ASSERT_EQ(outYSink.forwardCalls, 0);

    yIn.forward(y_h, false, batchSize);
    ASSERT_EQ(outXSink.forwardCalls, 1);
    ASSERT_EQ(outYSink.forwardCalls, 1);

    Tensor outX_h = copyTensorToCpu(outXSink.getFeatureInput().value(), custom.getStreams()[0]);
    Tensor outY_h = copyTensorToCpu(outYSink.getFeatureInput().value(), custom.getStreams()[0]);

    expectAllClose(readCpuTensor(outX_h), {12.0f, 26.0f, 42.0f, 18.0f, 35.0f, 54.0f});
    expectAllClose(readCpuTensor(outY_h), {8.0f, 20.0f, 34.0f, 14.0f, 29.0f, 46.0f});

    cleanupLayers({&xIn, &yIn, &xBridge, &yBridge, &custom, &outYSink, &outXSink});
}

TEST(CustomLayer, SharedNamedParameterGradientsAccumulateAcrossMultipleConnections) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor x_h(cpuPlacement, descriptor);
    Tensor y_h(cpuPlacement, descriptor);
    writeCpuTensor(x_h, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    writeCpuTensor(y_h, {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f});

    auto scale = std::make_shared<FixedVectorParameter>("scale", std::vector<float>{2.0f, 3.0f, 4.0f}, true);
    auto bias = std::make_shared<FixedVectorParameter>("bias", std::vector<float>{10.0f, 20.0f, 30.0f}, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(101, 0.0f, 0.0f, 0.0f, false)));
    bias->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(102, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput xIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput yIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivetX, gradientRivetY;
    CountingPassthrough xBridge;
    CountingPassthrough yBridge;
    CustomLayer custom(
        buildSharedScaleBiasTwoInputTwoOutputExpression(gpuPlacement), {"x", "y"}, {"out_x", "out_y"}, gpuPlacement, {scale, bias}, false);
    CountingPassthrough outXSink;
    CountingPassthrough outYSink;

    xIn.connectToNextLayer(&gradientRivetX);
    gradientRivetX.connectToNextLayer(&xBridge);
    yIn.connectToNextLayer(&gradientRivetY);
    gradientRivetY.connectToNextLayer(&yBridge);

    xBridge.connectToNextLayer(&custom, 0, 0);
    yBridge.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&outXSink, 0, 0);
    custom.connectToNextLayer(&outYSink, 1, 0);

    compileAndInitialize({&xIn, &yIn, &gradientRivetX, &gradientRivetY, &xBridge, &yBridge, &custom, &outXSink, &outYSink});

    xIn.forward(x_h, false, batchSize);
    yIn.forward(y_h, false, batchSize);

    ASSERT_TRUE(outXSink.getErrorOutput().has_value());
    ASSERT_TRUE(outYSink.getErrorOutput().has_value());
    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value());
    ASSERT_TRUE(bias->getOptimizer()->getWeightsGradient().has_value());

    Tensor gradOutX_h(cpuPlacement, descriptor);
    Tensor gradOutY_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOutX_h, {1.0f, 0.0f, -1.0f, 2.0f, 1.0f, 0.5f});
    writeCpuTensor(gradOutY_h, {-2.0f, 3.0f, 1.0f, 0.0f, -1.0f, 2.0f});

    outXSink.getErrorOutput().value().copyFromAsync(gradOutX_h, custom.getStreams()[0]);
    outYSink.getErrorOutput().value().copyFromAsync(gradOutY_h, custom.getStreams()[0]);
    Event gradsReady = custom.getStreams()[0].putEvent();
    gradsReady.synchronize();

    outXSink.backward(outXSink.getErrorOutput(), batchSize);
    ASSERT_EQ(xBridge.backwardCalls, 0);
    ASSERT_EQ(yBridge.backwardCalls, 0);

    outYSink.backward(outYSink.getErrorOutput(), batchSize);
    ASSERT_EQ(xBridge.backwardCalls, 1);
    ASSERT_EQ(yBridge.backwardCalls, 1);

    Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor yGrad_h = copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0]);
    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    Tensor scaleGrad_h = copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);
    Tensor biasGrad_h = copyTensorToCpu(bias->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);

    expectAllClose(readCpuTensor(xGrad_h), {2.0f, 0.0f, -4.0f, 4.0f, 3.0f, 2.0f});
    expectAllClose(readCpuTensor(yGrad_h), {-4.0f, 9.0f, 4.0f, 0.0f, -3.0f, 8.0f});
    expectAllClose(readCpuTensor(scaleGrad_h), {11.0f, 2.0f, 9.0f});
    expectAllClose(readCpuTensor(biasGrad_h), {1.0f, 3.0f, 2.5f});

    cleanupLayers({&xIn, &yIn, &gradientRivetX, &gradientRivetY, &xBridge, &yBridge, &custom, &outXSink, &outYSink});
}

TEST(CustomLayer, SharedNamedParameterGradientsAccumulateAcrossMultipleConnectionsWithNonZeroSgdLearningRate) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor x_h(cpuPlacement, descriptor);
    Tensor y_h(cpuPlacement, descriptor);
    writeCpuTensor(x_h, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    writeCpuTensor(y_h, {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f});

    constexpr float learningRate = 8.0f;
    const std::vector<float> initialScale{2.0f, 3.0f, 4.0f};
    const std::vector<float> initialBias{10.0f, 20.0f, 30.0f};
    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    auto bias = std::make_shared<FixedVectorParameter>("bias", initialBias, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(201, learningRate, 0.0f, 0.0f, false)));
    bias->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(202, learningRate, 0.0f, 0.0f, false)));

    NetworkInput xIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput yIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivetX, gradientRivetY;
    CountingPassthrough xBridge;
    CountingPassthrough yBridge;
    CustomLayer custom(
        buildSharedScaleBiasTwoInputTwoOutputExpression(gpuPlacement), {"x", "y"}, {"out_x", "out_y"}, gpuPlacement, {scale, bias}, false);
    CountingPassthrough outXSink;
    CountingPassthrough outYSink;

    xIn.connectToNextLayer(&gradientRivetX);
    gradientRivetX.connectToNextLayer(&xBridge);
    yIn.connectToNextLayer(&gradientRivetY);
    gradientRivetY.connectToNextLayer(&yBridge);

    xBridge.connectToNextLayer(&custom, 0, 0);
    yBridge.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&outXSink, 0, 0);
    custom.connectToNextLayer(&outYSink, 1, 0);

    compileAndInitialize({&xIn, &yIn, &gradientRivetX, &gradientRivetY, &xBridge, &yBridge, &custom, &outXSink, &outYSink});

    xIn.forward(x_h, false, batchSize);
    yIn.forward(y_h, false, batchSize);

    ASSERT_TRUE(outXSink.getErrorOutput().has_value());
    ASSERT_TRUE(outYSink.getErrorOutput().has_value());
    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value());
    ASSERT_TRUE(bias->getOptimizer()->getWeightsGradient().has_value());
    ASSERT_TRUE(scale->getStorage().has_value());
    ASSERT_TRUE(bias->getStorage().has_value());

    Tensor gradOutX_h(cpuPlacement, descriptor);
    Tensor gradOutY_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOutX_h, {1.0f, 0.0f, -1.0f, 2.0f, 1.0f, 0.5f});
    writeCpuTensor(gradOutY_h, {-2.0f, 3.0f, 1.0f, 0.0f, -1.0f, 2.0f});

    outXSink.getErrorOutput().value().copyFromAsync(gradOutX_h, custom.getStreams()[0]);
    outYSink.getErrorOutput().value().copyFromAsync(gradOutY_h, custom.getStreams()[0]);
    Event gradsReady = custom.getStreams()[0].putEvent();
    gradsReady.synchronize();

    outXSink.backward(outXSink.getErrorOutput(), batchSize);
    ASSERT_EQ(xBridge.backwardCalls, 0);
    ASSERT_EQ(yBridge.backwardCalls, 0);

    outYSink.backward(outYSink.getErrorOutput(), batchSize);
    ASSERT_EQ(xBridge.backwardCalls, 1);
    ASSERT_EQ(yBridge.backwardCalls, 1);

    Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor yGrad_h = copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0]);
    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    Tensor scaleGrad_h = copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);
    Tensor biasGrad_h = copyTensorToCpu(bias->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);
    Tensor scaleWeights_h = copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream);
    Tensor biasWeights_h = copyTensorToCpu(bias->getStorage().value(), gradientUpdateStream);

    expectAllClose(readCpuTensor(xGrad_h), {2.0f, 0.0f, -4.0f, 4.0f, 3.0f, 2.0f});
    expectAllClose(readCpuTensor(yGrad_h), {-4.0f, 9.0f, 4.0f, 0.0f, -3.0f, 8.0f});
    const std::vector<float> expectedScaleGrad{11.0f, 2.0f, 9.0f};
    const std::vector<float> expectedBiasGrad{1.0f, 3.0f, 2.5f};
    expectAllClose(readCpuTensor(scaleGrad_h), expectedScaleGrad);
    expectAllClose(readCpuTensor(biasGrad_h), expectedBiasGrad);
    expectAllClose(readCpuTensor(scaleWeights_h), applySgdReferenceUpdate(initialScale, expectedScaleGrad, learningRate, batchSize));
    expectAllClose(readCpuTensor(biasWeights_h), applySgdReferenceUpdate(initialBias, expectedBiasGrad, learningRate, batchSize));

    cleanupLayers({&xIn, &yIn, &gradientRivetX, &gradientRivetY, &xBridge, &yBridge, &custom, &outXSink, &outYSink});
}

TEST(CustomLayer, SharedNamedParameterGradientsAccumulateAcrossMultipleConnectionsWithNonZeroSgdLearningRateAcrossTwoPasses) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor x_h(cpuPlacement, descriptor);
    Tensor y_h(cpuPlacement, descriptor);
    const std::vector<float> xValues{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> yValues{-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    writeCpuTensor(x_h, xValues);
    writeCpuTensor(y_h, yValues);

    constexpr float learningRate = 8.0f;
    const std::vector<float> initialScale{2.0f, 3.0f, 4.0f};
    const std::vector<float> initialBias{10.0f, 20.0f, 30.0f};
    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    auto bias = std::make_shared<FixedVectorParameter>("bias", initialBias, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(301, learningRate, 0.0f, 0.0f, false)));
    bias->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(302, learningRate, 0.0f, 0.0f, false)));

    NetworkInput xIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput yIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivetX, gradientRivetY;
    CountingPassthrough xBridge;
    CountingPassthrough yBridge;
    CustomLayer custom(
        buildSharedScaleBiasTwoInputTwoOutputExpression(gpuPlacement), {"x", "y"}, {"out_x", "out_y"}, gpuPlacement, {scale, bias}, false);
    CountingPassthrough outXSink;
    CountingPassthrough outYSink;

    xIn.connectToNextLayer(&gradientRivetX);
    gradientRivetX.connectToNextLayer(&xBridge);
    yIn.connectToNextLayer(&gradientRivetY);
    gradientRivetY.connectToNextLayer(&yBridge);

    xBridge.connectToNextLayer(&custom, 0, 0);
    yBridge.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&outXSink, 0, 0);
    custom.connectToNextLayer(&outYSink, 1, 0);

    compileAndInitialize({&xIn, &yIn, &gradientRivetX, &gradientRivetY, &xBridge, &yBridge, &custom, &outXSink, &outYSink});

    ASSERT_TRUE(outXSink.getErrorOutput().has_value());
    ASSERT_TRUE(outYSink.getErrorOutput().has_value());
    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value());
    ASSERT_TRUE(bias->getOptimizer()->getWeightsGradient().has_value());
    ASSERT_TRUE(scale->getStorage().has_value());
    ASSERT_TRUE(bias->getStorage().has_value());

    Tensor gradOutX_h(cpuPlacement, descriptor);
    Tensor gradOutY_h(cpuPlacement, descriptor);
    const std::vector<float> gradOutXValues{1.0f, 0.0f, -1.0f, 2.0f, 1.0f, 0.5f};
    const std::vector<float> gradOutYValues{-2.0f, 3.0f, 1.0f, 0.0f, -1.0f, 2.0f};
    writeCpuTensor(gradOutX_h, gradOutXValues);
    writeCpuTensor(gradOutY_h, gradOutYValues);

    const std::vector<float> expectedScaleGrad = featureWiseScaleGradient({xValues, yValues}, {gradOutXValues, gradOutYValues}, features);
    const std::vector<float> expectedBiasGrad = featureWiseBiasGradient({gradOutXValues, gradOutYValues}, features);
    const std::vector<float> firstPassScale = applySgdReferenceUpdate(initialScale, expectedScaleGrad, learningRate, batchSize);
    const std::vector<float> firstPassBias = applySgdReferenceUpdate(initialBias, expectedBiasGrad, learningRate, batchSize);
    const std::vector<float> secondPassScale = applySgdReferenceUpdate(firstPassScale, expectedScaleGrad, learningRate, batchSize);
    const std::vector<float> secondPassBias = applySgdReferenceUpdate(firstPassBias, expectedBiasGrad, learningRate, batchSize);

    auto runPass = [&](const std::vector<float>& expectedOutX,
                       const std::vector<float>& expectedOutY,
                       const std::vector<float>& expectedXGrad,
                       const std::vector<float>& expectedYGrad,
                       const std::vector<float>& expectedScaleGrad,
                       const std::vector<float>& expectedBiasGrad,
                       const std::vector<float>& expectedScaleWeights,
                       const std::vector<float>& expectedBiasWeights,
                       int expectedForwardCalls,
                       int expectedBackwardCalls) {
        xIn.forward(x_h, false, batchSize);
        ASSERT_EQ(outXSink.forwardCalls, expectedForwardCalls - 1);
        ASSERT_EQ(outYSink.forwardCalls, expectedForwardCalls - 1);

        yIn.forward(y_h, false, batchSize);
        ASSERT_EQ(outXSink.forwardCalls, expectedForwardCalls);
        ASSERT_EQ(outYSink.forwardCalls, expectedForwardCalls);

        Tensor outX_h = copyTensorToCpu(outXSink.getFeatureInput().value(), custom.getStreams()[0]);
        Tensor outY_h = copyTensorToCpu(outYSink.getFeatureInput().value(), custom.getStreams()[0]);
        expectAllClose(readCpuTensor(outX_h), expectedOutX);
        expectAllClose(readCpuTensor(outY_h), expectedOutY);

        outXSink.getErrorOutput().value().copyFromAsync(gradOutX_h, custom.getStreams()[0]);
        outYSink.getErrorOutput().value().copyFromAsync(gradOutY_h, custom.getStreams()[0]);
        Event gradsReady = custom.getStreams()[0].putEvent();
        gradsReady.synchronize();

        outXSink.backward(outXSink.getErrorOutput(), batchSize);
        ASSERT_EQ(xBridge.backwardCalls, expectedBackwardCalls - 1);
        ASSERT_EQ(yBridge.backwardCalls, expectedBackwardCalls - 1);

        outYSink.backward(outYSink.getErrorOutput(), batchSize);
        ASSERT_EQ(xBridge.backwardCalls, expectedBackwardCalls);
        ASSERT_EQ(yBridge.backwardCalls, expectedBackwardCalls);

        Tensor xGrad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
        Tensor yGrad_h = copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0]);
        Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
        Tensor scaleGrad_h = copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);
        Tensor biasGrad_h = copyTensorToCpu(bias->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);
        Tensor scaleWeights_h = copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream);
        Tensor biasWeights_h = copyTensorToCpu(bias->getStorage().value(), gradientUpdateStream);

        expectAllClose(readCpuTensor(xGrad_h), expectedXGrad);
        expectAllClose(readCpuTensor(yGrad_h), expectedYGrad);
        expectAllClose(readCpuTensor(scaleGrad_h), expectedScaleGrad);
        expectAllClose(readCpuTensor(biasGrad_h), expectedBiasGrad);
        expectAllClose(readCpuTensor(scaleWeights_h), expectedScaleWeights);
        expectAllClose(readCpuTensor(biasWeights_h), expectedBiasWeights);
    };

    runPass(scaleBiasForward(xValues, initialScale, initialBias),
            scaleBiasForward(yValues, initialScale, initialBias),
            {2.0f, 0.0f, -4.0f, 4.0f, 3.0f, 2.0f},
            {-4.0f, 9.0f, 4.0f, 0.0f, -3.0f, 8.0f},
            expectedScaleGrad,
            expectedBiasGrad,
            firstPassScale,
            firstPassBias,
            1,
            1);

    runPass(scaleBiasForward(xValues, firstPassScale, firstPassBias),
            scaleBiasForward(yValues, firstPassScale, firstPassBias),
            scaleInputGradient(gradOutXValues, firstPassScale),
            scaleInputGradient(gradOutYValues, firstPassScale),
            expectedScaleGrad,
            expectedBiasGrad,
            secondPassScale,
            secondPassBias,
            2,
            2);

    cleanupLayers({&xIn, &yIn, &gradientRivetX, &gradientRivetY, &xBridge, &yBridge, &custom, &outXSink, &outYSink});
}

TEST(CustomLayer, MultiInterfaceTwoInputTwoOutputForwardWaitsIndependentlyAndRoutesByEncodedPort) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    const std::vector<float> lhs0Values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> rhs0Values{10.0f, 20.0f, 30.0f, 1.0f, 2.0f, 3.0f};
    const std::vector<float> lhs1Values{-1.0f, -2.0f, -3.0f, 8.0f, 9.0f, 10.0f};
    const std::vector<float> rhs1Values{5.0f, 4.0f, 3.0f, -2.0f, -4.0f, -6.0f};

    Tensor lhs0_h(cpuPlacement, descriptor);
    Tensor rhs0_h(cpuPlacement, descriptor);
    Tensor lhs1_h(cpuPlacement, descriptor);
    Tensor rhs1_h(cpuPlacement, descriptor);
    writeCpuTensor(lhs0_h, lhs0Values);
    writeCpuTensor(rhs0_h, rhs0Values);
    writeCpuTensor(lhs1_h, lhs1Values);
    writeCpuTensor(rhs1_h, rhs1Values);

    NetworkInput lhs0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhs0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput lhs1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhs1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CountingPassthrough lhs0Bridge;
    CountingPassthrough rhs0Bridge;
    CountingPassthrough lhs1Bridge;
    CountingPassthrough rhs1Bridge;
    CustomLayer custom(buildTwoInputTwoOutputExpression(gpuPlacement), {"lhs", "rhs"}, {"sum", "diff"}, gpuPlacement, {}, true);
    CountingPassthrough sum0Sink;
    CountingPassthrough diff0Sink;
    CountingPassthrough sum1Sink;
    CountingPassthrough diff1Sink;

    lhs0In.connectToNextLayer(&lhs0Bridge);
    rhs0In.connectToNextLayer(&rhs0Bridge);
    lhs1In.connectToNextLayer(&lhs1Bridge);
    rhs1In.connectToNextLayer(&rhs1Bridge);

    // Application 0: encoded inputs 0=lhs, 1=rhs.
    lhs0Bridge.connectToNextLayer(&custom, 0, 0);
    rhs0Bridge.connectToNextLayer(&custom, 0, 1);
    // Application 1: encoded inputs 2=lhs, 3=rhs.
    lhs1Bridge.connectToNextLayer(&custom, 0, 2);
    rhs1Bridge.connectToNextLayer(&custom, 0, 3);

    // Encoded outputs: app0 sum/diff are 0/1, app1 sum/diff are 2/3.
    custom.connectToNextLayer(&sum0Sink, 0, 0);
    custom.connectToNextLayer(&diff0Sink, 1, 0);
    custom.connectToNextLayer(&sum1Sink, 2, 0);
    custom.connectToNextLayer(&diff1Sink, 3, 0);

    compileAndInitialize({&lhs0In,
                          &rhs0In,
                          &lhs1In,
                          &rhs1In,
                          &lhs0Bridge,
                          &rhs0Bridge,
                          &lhs1Bridge,
                          &rhs1Bridge,
                          &custom,
                          &sum0Sink,
                          &diff0Sink,
                          &sum1Sink,
                          &diff1Sink});

    lhs0In.forward(lhs0_h, false, batchSize);
    ASSERT_EQ(sum0Sink.forwardCalls, 0);
    ASSERT_EQ(diff0Sink.forwardCalls, 0);
    ASSERT_EQ(sum1Sink.forwardCalls, 0);
    ASSERT_EQ(diff1Sink.forwardCalls, 0);

    rhs1In.forward(rhs1_h, false, batchSize);
    ASSERT_EQ(sum0Sink.forwardCalls, 0);
    ASSERT_EQ(diff0Sink.forwardCalls, 0);
    ASSERT_EQ(sum1Sink.forwardCalls, 0);
    ASSERT_EQ(diff1Sink.forwardCalls, 0);

    rhs0In.forward(rhs0_h, false, batchSize);
    ASSERT_EQ(sum0Sink.forwardCalls, 1);
    ASSERT_EQ(diff0Sink.forwardCalls, 1);
    ASSERT_EQ(sum1Sink.forwardCalls, 0);
    ASSERT_EQ(diff1Sink.forwardCalls, 0);

    lhs1In.forward(lhs1_h, false, batchSize);
    ASSERT_EQ(sum0Sink.forwardCalls, 1);
    ASSERT_EQ(diff0Sink.forwardCalls, 1);
    ASSERT_EQ(sum1Sink.forwardCalls, 1);
    ASSERT_EQ(diff1Sink.forwardCalls, 1);

    Tensor sum0_h = copyTensorToCpu(sum0Sink.getFeatureInput().value(), custom.getStreams()[0]);
    Tensor diff0_h = copyTensorToCpu(diff0Sink.getFeatureInput().value(), custom.getStreams()[0]);
    Tensor sum1_h = copyTensorToCpu(sum1Sink.getFeatureInput().value(), custom.getStreams()[2]);
    Tensor diff1_h = copyTensorToCpu(diff1Sink.getFeatureInput().value(), custom.getStreams()[2]);

    expectAllClose(readCpuTensor(sum0_h), {11.0f, 22.0f, 33.0f, 5.0f, 7.0f, 9.0f});
    expectAllClose(readCpuTensor(diff0_h), {-9.0f, -18.0f, -27.0f, 3.0f, 3.0f, 3.0f});
    expectAllClose(readCpuTensor(sum1_h), {4.0f, 2.0f, 0.0f, 6.0f, 5.0f, 4.0f});
    expectAllClose(readCpuTensor(diff1_h), {-6.0f, -6.0f, -6.0f, 10.0f, 13.0f, 16.0f});

    cleanupLayers({&lhs0In,
                   &rhs0In,
                   &lhs1In,
                   &rhs1In,
                   &lhs0Bridge,
                   &rhs0Bridge,
                   &lhs1Bridge,
                   &rhs1Bridge,
                   &custom,
                   &sum0Sink,
                   &diff0Sink,
                   &sum1Sink,
                   &diff1Sink});
}

TEST(CustomLayer, MultiInterfaceSharedInputTensorMarksAliasedInterfacesAndFiresIndependently) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    const std::vector<float> sharedValues{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> rhs0Values{10.0f, 20.0f, 30.0f, 1.0f, 2.0f, 3.0f};
    const std::vector<float> rhs1Values{5.0f, 4.0f, 3.0f, -2.0f, -4.0f, -6.0f};

    Tensor shared_h(cpuPlacement, descriptor);
    Tensor rhs0_h(cpuPlacement, descriptor);
    Tensor rhs1_h(cpuPlacement, descriptor);
    writeCpuTensor(shared_h, sharedValues);
    writeCpuTensor(rhs0_h, rhs0Values);
    writeCpuTensor(rhs1_h, rhs1Values);

    NetworkInput sharedIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhs0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhs1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    TensorFanout sharedFanout;
    CountingPassthrough rhs0Bridge;
    CountingPassthrough rhs1Bridge;
    CustomLayer custom(buildTwoInputTwoOutputExpression(gpuPlacement), {"lhs", "rhs"}, {"sum", "diff"}, gpuPlacement, {}, true);
    CountingPassthrough sum0Sink;
    CountingPassthrough diff0Sink;
    CountingPassthrough sum1Sink;
    CountingPassthrough diff1Sink;

    sharedIn.connectToNextLayer(&sharedFanout);
    rhs0In.connectToNextLayer(&rhs0Bridge);
    rhs1In.connectToNextLayer(&rhs1Bridge);

    // The same physical tensor participates in lhs for two otherwise-distinct complete interfaces.
    sharedFanout.connectToNextLayer(&custom, 0, 0);
    rhs0Bridge.connectToNextLayer(&custom, 0, 1);
    sharedFanout.connectToNextLayer(&custom, 0, 2);
    rhs1Bridge.connectToNextLayer(&custom, 0, 3);

    custom.connectToNextLayer(&sum0Sink, 0, 0);
    custom.connectToNextLayer(&diff0Sink, 1, 0);
    custom.connectToNextLayer(&sum1Sink, 2, 0);
    custom.connectToNextLayer(&diff1Sink, 3, 0);

    compileAndInitialize(
        {&sharedIn, &rhs0In, &rhs1In, &sharedFanout, &rhs0Bridge, &rhs1Bridge, &custom, &sum0Sink, &diff0Sink, &sum1Sink, &diff1Sink});

    sharedIn.forward(shared_h, false, batchSize);
    ASSERT_EQ(sum0Sink.forwardCalls, 0);
    ASSERT_EQ(diff0Sink.forwardCalls, 0);
    ASSERT_EQ(sum1Sink.forwardCalls, 0);
    ASSERT_EQ(diff1Sink.forwardCalls, 0);

    rhs0In.forward(rhs0_h, false, batchSize);
    ASSERT_EQ(sum0Sink.forwardCalls, 1);
    ASSERT_EQ(diff0Sink.forwardCalls, 1);
    ASSERT_EQ(sum1Sink.forwardCalls, 0);
    ASSERT_EQ(diff1Sink.forwardCalls, 0);

    rhs1In.forward(rhs1_h, false, batchSize);
    ASSERT_EQ(sum0Sink.forwardCalls, 1);
    ASSERT_EQ(diff0Sink.forwardCalls, 1);
    ASSERT_EQ(sum1Sink.forwardCalls, 1);
    ASSERT_EQ(diff1Sink.forwardCalls, 1);

    Tensor sum0_h = copyTensorToCpu(sum0Sink.getFeatureInput().value(), custom.getStreams()[0]);
    Tensor diff0_h = copyTensorToCpu(diff0Sink.getFeatureInput().value(), custom.getStreams()[0]);
    Tensor sum1_h = copyTensorToCpu(sum1Sink.getFeatureInput().value(), custom.getStreams()[2]);
    Tensor diff1_h = copyTensorToCpu(diff1Sink.getFeatureInput().value(), custom.getStreams()[2]);

    expectAllClose(readCpuTensor(sum0_h), {11.0f, 22.0f, 33.0f, 5.0f, 7.0f, 9.0f});
    expectAllClose(readCpuTensor(diff0_h), {-9.0f, -18.0f, -27.0f, 3.0f, 3.0f, 3.0f});
    expectAllClose(readCpuTensor(sum1_h), {6.0f, 6.0f, 6.0f, 2.0f, 1.0f, 0.0f});
    expectAllClose(readCpuTensor(diff1_h), {-4.0f, -2.0f, 0.0f, 6.0f, 9.0f, 12.0f});

    cleanupLayers(
        {&sharedIn, &rhs0In, &rhs1In, &sharedFanout, &rhs0Bridge, &rhs1Bridge, &custom, &sum0Sink, &diff0Sink, &sum1Sink, &diff1Sink});
}

TEST(CustomLayer, SharedParameterGradientsAccumulateAcrossTwoCompleteInterfaces) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    const std::vector<float> x0Values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> y0Values{-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> x1Values{2.0f, 1.0f, 0.0f, -1.0f, -2.0f, -3.0f};
    const std::vector<float> y1Values{3.0f, 1.0f, -1.0f, 0.0f, 2.0f, 4.0f};

    const std::vector<float> gradOutX0Values{1.0f, 0.0f, -1.0f, 2.0f, 1.0f, 0.5f};
    const std::vector<float> gradOutY0Values{-2.0f, 3.0f, 1.0f, 0.0f, -1.0f, 2.0f};
    const std::vector<float> gradOutX1Values{0.5f, -1.0f, 2.0f, -0.5f, 1.5f, -2.0f};
    const std::vector<float> gradOutY1Values{1.0f, 1.0f, 0.0f, -1.0f, 2.0f, -0.5f};

    Tensor x0_h(cpuPlacement, descriptor);
    Tensor y0_h(cpuPlacement, descriptor);
    Tensor x1_h(cpuPlacement, descriptor);
    Tensor y1_h(cpuPlacement, descriptor);
    writeCpuTensor(x0_h, x0Values);
    writeCpuTensor(y0_h, y0Values);
    writeCpuTensor(x1_h, x1Values);
    writeCpuTensor(y1_h, y1Values);

    Tensor gradOutX0_h(cpuPlacement, descriptor);
    Tensor gradOutY0_h(cpuPlacement, descriptor);
    Tensor gradOutX1_h(cpuPlacement, descriptor);
    Tensor gradOutY1_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOutX0_h, gradOutX0Values);
    writeCpuTensor(gradOutY0_h, gradOutY0Values);
    writeCpuTensor(gradOutX1_h, gradOutX1Values);
    writeCpuTensor(gradOutY1_h, gradOutY1Values);

    auto scale = std::make_shared<FixedVectorParameter>("scale", std::vector<float>{2.0f, 3.0f, 4.0f}, true);
    auto bias = std::make_shared<FixedVectorParameter>("bias", std::vector<float>{10.0f, 20.0f, 30.0f}, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(401, 0.0f, 0.0f, 0.0f, false)));
    bias->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(402, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput x0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput y0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput x1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput y1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet x0Rivet, y0Rivet, x1Rivet, y1Rivet;
    CountingPassthrough x0Bridge, y0Bridge, x1Bridge, y1Bridge;
    CustomLayer custom(
        buildSharedScaleBiasTwoInputTwoOutputExpression(gpuPlacement), {"x", "y"}, {"out_x", "out_y"}, gpuPlacement, {scale, bias}, false);
    CountingPassthrough outX0Sink, outY0Sink, outX1Sink, outY1Sink;

    x0In.connectToNextLayer(&x0Rivet);
    x0Rivet.connectToNextLayer(&x0Bridge);
    y0In.connectToNextLayer(&y0Rivet);
    y0Rivet.connectToNextLayer(&y0Bridge);
    x1In.connectToNextLayer(&x1Rivet);
    x1Rivet.connectToNextLayer(&x1Bridge);
    y1In.connectToNextLayer(&y1Rivet);
    y1Rivet.connectToNextLayer(&y1Bridge);

    x0Bridge.connectToNextLayer(&custom, 0, 0);
    y0Bridge.connectToNextLayer(&custom, 0, 1);
    x1Bridge.connectToNextLayer(&custom, 0, 2);
    y1Bridge.connectToNextLayer(&custom, 0, 3);

    custom.connectToNextLayer(&outX0Sink, 0, 0);
    custom.connectToNextLayer(&outY0Sink, 1, 0);
    custom.connectToNextLayer(&outX1Sink, 2, 0);
    custom.connectToNextLayer(&outY1Sink, 3, 0);

    compileAndInitialize({&x0In,
                          &y0In,
                          &x1In,
                          &y1In,
                          &x0Rivet,
                          &y0Rivet,
                          &x1Rivet,
                          &y1Rivet,
                          &x0Bridge,
                          &y0Bridge,
                          &x1Bridge,
                          &y1Bridge,
                          &custom,
                          &outX0Sink,
                          &outY0Sink,
                          &outX1Sink,
                          &outY1Sink});

    x0In.forward(x0_h, false, batchSize);
    y0In.forward(y0_h, false, batchSize);
    x1In.forward(x1_h, false, batchSize);
    y1In.forward(y1_h, false, batchSize);

    outX0Sink.getErrorOutput().value().copyFromAsync(gradOutX0_h, custom.getStreams()[0]);
    outY0Sink.getErrorOutput().value().copyFromAsync(gradOutY0_h, custom.getStreams()[0]);
    outX1Sink.getErrorOutput().value().copyFromAsync(gradOutX1_h, custom.getStreams()[2]);
    outY1Sink.getErrorOutput().value().copyFromAsync(gradOutY1_h, custom.getStreams()[2]);
    Event app0GradsReady = custom.getStreams()[0].putEvent();
    Event app1GradsReady = custom.getStreams()[2].putEvent();
    app0GradsReady.synchronize();
    app1GradsReady.synchronize();

    outX0Sink.backward(outX0Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 0);
    ASSERT_EQ(y0Bridge.backwardCalls, 0);

    outY0Sink.backward(outY0Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 1);
    ASSERT_EQ(y0Bridge.backwardCalls, 1);
    ASSERT_EQ(x1Bridge.backwardCalls, 0);
    ASSERT_EQ(y1Bridge.backwardCalls, 0);

    outY1Sink.backward(outY1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x1Bridge.backwardCalls, 0);
    ASSERT_EQ(y1Bridge.backwardCalls, 0);

    outX1Sink.backward(outX1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x1Bridge.backwardCalls, 1);
    ASSERT_EQ(y1Bridge.backwardCalls, 1);

    const std::vector<float> scaleValues{2.0f, 3.0f, 4.0f};
    const std::vector<float> expectedScaleGrad = featureWiseScaleGradient(
        {x0Values, y0Values, x1Values, y1Values}, {gradOutX0Values, gradOutY0Values, gradOutX1Values, gradOutY1Values}, features);
    const std::vector<float> expectedBiasGrad =
        featureWiseBiasGradient({gradOutX0Values, gradOutY0Values, gradOutX1Values, gradOutY1Values}, features);

    ASSERT_EQ(custom.getErrorOutputs().size(), 4u);
    Tensor x0Grad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    Tensor y0Grad_h = copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0]);
    Tensor x1Grad_h = copyTensorToCpu(custom.getErrorOutputs()[2].value(), custom.getStreams()[2]);
    Tensor y1Grad_h = copyTensorToCpu(custom.getErrorOutputs()[3].value(), custom.getStreams()[2]);
    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    Tensor scaleGrad_h = copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);
    Tensor biasGrad_h = copyTensorToCpu(bias->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);

    expectAllClose(readCpuTensor(x0Grad_h), scaleInputGradient(gradOutX0Values, scaleValues));
    expectAllClose(readCpuTensor(y0Grad_h), scaleInputGradient(gradOutY0Values, scaleValues));
    expectAllClose(readCpuTensor(x1Grad_h), scaleInputGradient(gradOutX1Values, scaleValues));
    expectAllClose(readCpuTensor(y1Grad_h), scaleInputGradient(gradOutY1Values, scaleValues));
    expectAllClose(readCpuTensor(scaleGrad_h), expectedScaleGrad);
    expectAllClose(readCpuTensor(biasGrad_h), expectedBiasGrad);

    cleanupLayers({&x0In,
                   &y0In,
                   &x1In,
                   &y1In,
                   &x0Rivet,
                   &y0Rivet,
                   &x1Rivet,
                   &y1Rivet,
                   &x0Bridge,
                   &y0Bridge,
                   &x1Bridge,
                   &y1Bridge,
                   &custom,
                   &outX0Sink,
                   &outY0Sink,
                   &outX1Sink,
                   &outY1Sink});
}

TEST(CustomLayer, MultiInterfaceSharedParameterForwardBackwardThreePassesResetBookkeepingAcrossBatches) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    const std::vector<float> x0Values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> y0Values{-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> x1Values{2.0f, 1.0f, 0.0f, -1.0f, -2.0f, -3.0f};
    const std::vector<float> y1Values{3.0f, 1.0f, -1.0f, 0.0f, 2.0f, 4.0f};

    const std::vector<float> gradOutX0Values{1.0f, 0.0f, -1.0f, 2.0f, 1.0f, 0.5f};
    const std::vector<float> gradOutY0Values{-2.0f, 3.0f, 1.0f, 0.0f, -1.0f, 2.0f};
    const std::vector<float> gradOutX1Values{0.5f, -1.0f, 2.0f, -0.5f, 1.5f, -2.0f};
    const std::vector<float> gradOutY1Values{1.0f, 1.0f, 0.0f, -1.0f, 2.0f, -0.5f};

    Tensor x0_h(cpuPlacement, descriptor);
    Tensor y0_h(cpuPlacement, descriptor);
    Tensor x1_h(cpuPlacement, descriptor);
    Tensor y1_h(cpuPlacement, descriptor);
    writeCpuTensor(x0_h, x0Values);
    writeCpuTensor(y0_h, y0Values);
    writeCpuTensor(x1_h, x1Values);
    writeCpuTensor(y1_h, y1Values);

    Tensor gradOutX0_h(cpuPlacement, descriptor);
    Tensor gradOutY0_h(cpuPlacement, descriptor);
    Tensor gradOutX1_h(cpuPlacement, descriptor);
    Tensor gradOutY1_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOutX0_h, gradOutX0Values);
    writeCpuTensor(gradOutY0_h, gradOutY0Values);
    writeCpuTensor(gradOutX1_h, gradOutX1Values);
    writeCpuTensor(gradOutY1_h, gradOutY1Values);

    std::vector<float> expectedScale{2.0f, 3.0f, 4.0f};
    std::vector<float> expectedBias{10.0f, 20.0f, 30.0f};
    const std::vector<float> expectedScaleGrad = featureWiseScaleGradient(
        {x0Values, y0Values, x1Values, y1Values}, {gradOutX0Values, gradOutY0Values, gradOutX1Values, gradOutY1Values}, features);
    const std::vector<float> expectedBiasGrad =
        featureWiseBiasGradient({gradOutX0Values, gradOutY0Values, gradOutX1Values, gradOutY1Values}, features);

    auto scale = std::make_shared<FixedVectorParameter>("scale", expectedScale, true);
    auto bias = std::make_shared<FixedVectorParameter>("bias", expectedBias, true);
    constexpr float learningRate = 8.0f;
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(501, learningRate, 0.0f, 0.0f, false)));
    bias->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(502, learningRate, 0.0f, 0.0f, false)));

    NetworkInput x0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput y0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput x1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput y1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet x0Rivet, y0Rivet, x1Rivet, y1Rivet;
    CountingPassthrough x0Bridge, y0Bridge, x1Bridge, y1Bridge;
    CustomLayer custom(
        buildSharedScaleBiasTwoInputTwoOutputExpression(gpuPlacement), {"x", "y"}, {"out_x", "out_y"}, gpuPlacement, {scale, bias}, false);
    CountingPassthrough outX0Sink, outY0Sink, outX1Sink, outY1Sink;

    x0In.connectToNextLayer(&x0Rivet);
    x0Rivet.connectToNextLayer(&x0Bridge);
    y0In.connectToNextLayer(&y0Rivet);
    y0Rivet.connectToNextLayer(&y0Bridge);
    x1In.connectToNextLayer(&x1Rivet);
    x1Rivet.connectToNextLayer(&x1Bridge);
    y1In.connectToNextLayer(&y1Rivet);
    y1Rivet.connectToNextLayer(&y1Bridge);

    x0Bridge.connectToNextLayer(&custom, 0, 0);
    y0Bridge.connectToNextLayer(&custom, 0, 1);
    x1Bridge.connectToNextLayer(&custom, 0, 2);
    y1Bridge.connectToNextLayer(&custom, 0, 3);

    custom.connectToNextLayer(&outX0Sink, 0, 0);
    custom.connectToNextLayer(&outY0Sink, 1, 0);
    custom.connectToNextLayer(&outX1Sink, 2, 0);
    custom.connectToNextLayer(&outY1Sink, 3, 0);

    compileAndInitialize({&x0In,
                          &y0In,
                          &x1In,
                          &y1In,
                          &x0Rivet,
                          &y0Rivet,
                          &x1Rivet,
                          &y1Rivet,
                          &x0Bridge,
                          &y0Bridge,
                          &x1Bridge,
                          &y1Bridge,
                          &custom,
                          &outX0Sink,
                          &outY0Sink,
                          &outX1Sink,
                          &outY1Sink});

    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    ASSERT_EQ(custom.getErrorOutputs().size(), 4u);

    auto copyGradientsToDevice = [&]() {
        outX0Sink.getErrorOutput().value().copyFromAsync(gradOutX0_h, custom.getStreams()[0]);
        outY0Sink.getErrorOutput().value().copyFromAsync(gradOutY0_h, custom.getStreams()[0]);
        outX1Sink.getErrorOutput().value().copyFromAsync(gradOutX1_h, custom.getStreams()[2]);
        outY1Sink.getErrorOutput().value().copyFromAsync(gradOutY1_h, custom.getStreams()[2]);
        Event app0GradsReady = custom.getStreams()[0].putEvent();
        Event app1GradsReady = custom.getStreams()[2].putEvent();
        app0GradsReady.synchronize();
        app1GradsReady.synchronize();
    };

    auto expectCurrentForwardOutputs = [&]() {
        Tensor outX0_h = copyTensorToCpu(outX0Sink.getFeatureInput().value(), custom.getStreams()[0]);
        Tensor outY0_h = copyTensorToCpu(outY0Sink.getFeatureInput().value(), custom.getStreams()[0]);
        Tensor outX1_h = copyTensorToCpu(outX1Sink.getFeatureInput().value(), custom.getStreams()[2]);
        Tensor outY1_h = copyTensorToCpu(outY1Sink.getFeatureInput().value(), custom.getStreams()[2]);

        expectAllClose(readCpuTensor(outX0_h), scaleBiasForward(x0Values, expectedScale, expectedBias));
        expectAllClose(readCpuTensor(outY0_h), scaleBiasForward(y0Values, expectedScale, expectedBias));
        expectAllClose(readCpuTensor(outX1_h), scaleBiasForward(x1Values, expectedScale, expectedBias));
        expectAllClose(readCpuTensor(outY1_h), scaleBiasForward(y1Values, expectedScale, expectedBias));
    };

    auto expectCurrentBackwardOutputsAndWeights = [&]() {
        Tensor x0Grad_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
        Tensor y0Grad_h = copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0]);
        Tensor x1Grad_h = copyTensorToCpu(custom.getErrorOutputs()[2].value(), custom.getStreams()[2]);
        Tensor y1Grad_h = copyTensorToCpu(custom.getErrorOutputs()[3].value(), custom.getStreams()[2]);
        Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
        Tensor scaleGrad_h = copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);
        Tensor biasGrad_h = copyTensorToCpu(bias->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream);

        expectAllClose(readCpuTensor(x0Grad_h), scaleInputGradient(gradOutX0Values, expectedScale));
        expectAllClose(readCpuTensor(y0Grad_h), scaleInputGradient(gradOutY0Values, expectedScale));
        expectAllClose(readCpuTensor(x1Grad_h), scaleInputGradient(gradOutX1Values, expectedScale));
        expectAllClose(readCpuTensor(y1Grad_h), scaleInputGradient(gradOutY1Values, expectedScale));
        expectAllClose(readCpuTensor(scaleGrad_h), expectedScaleGrad);
        expectAllClose(readCpuTensor(biasGrad_h), expectedBiasGrad);

        const float effectiveStep = sgdReferenceStep(learningRate, 2 * batchSize);
        subtractScaledInPlace(expectedScale, expectedScaleGrad, effectiveStep);
        subtractScaledInPlace(expectedBias, expectedBiasGrad, effectiveStep);

        gradientUpdateStream = custom.getGradientUpdateStream().value();
        Tensor scaleWeights_h = copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream);
        Tensor biasWeights_h = copyTensorToCpu(bias->getStorage().value(), gradientUpdateStream);
        expectAllClose(readCpuTensor(scaleWeights_h), expectedScale);
        expectAllClose(readCpuTensor(biasWeights_h), expectedBias);
    };

    // Pass 1: complete application 0 first, then application 1.
    x0In.forward(x0_h, false, batchSize);
    ASSERT_EQ(outX0Sink.forwardCalls, 0);
    y0In.forward(y0_h, false, batchSize);
    ASSERT_EQ(outX0Sink.forwardCalls, 1);
    ASSERT_EQ(outY0Sink.forwardCalls, 1);

    y1In.forward(y1_h, false, batchSize);
    ASSERT_EQ(outX1Sink.forwardCalls, 0);
    x1In.forward(x1_h, false, batchSize);
    ASSERT_EQ(outX1Sink.forwardCalls, 1);
    ASSERT_EQ(outY1Sink.forwardCalls, 1);
    expectCurrentForwardOutputs();
    copyGradientsToDevice();
    outX0Sink.backward(outX0Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 0);
    outY0Sink.backward(outY0Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 1);
    ASSERT_EQ(y0Bridge.backwardCalls, 1);
    outY1Sink.backward(outY1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x1Bridge.backwardCalls, 0);
    outX1Sink.backward(outX1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x1Bridge.backwardCalls, 1);
    ASSERT_EQ(y1Bridge.backwardCalls, 1);
    expectCurrentBackwardOutputsAndWeights();

    // Pass 2: interleave the two applications and complete application 1 first.
    y1In.forward(y1_h, false, batchSize);
    x0In.forward(x0_h, false, batchSize);
    ASSERT_EQ(outX0Sink.forwardCalls, 1);
    ASSERT_EQ(outX1Sink.forwardCalls, 1);
    x1In.forward(x1_h, false, batchSize);
    ASSERT_EQ(outX1Sink.forwardCalls, 2);
    ASSERT_EQ(outY1Sink.forwardCalls, 2);
    y0In.forward(y0_h, false, batchSize);
    ASSERT_EQ(outX0Sink.forwardCalls, 2);
    ASSERT_EQ(outY0Sink.forwardCalls, 2);
    expectCurrentForwardOutputs();
    copyGradientsToDevice();
    outX1Sink.backward(outX1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x1Bridge.backwardCalls, 1);
    outY1Sink.backward(outY1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x1Bridge.backwardCalls, 2);
    ASSERT_EQ(y1Bridge.backwardCalls, 2);
    outY0Sink.backward(outY0Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 1);
    outX0Sink.backward(outX0Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 2);
    ASSERT_EQ(y0Bridge.backwardCalls, 2);
    expectCurrentBackwardOutputsAndWeights();

    // Pass 3: complete application 1 first in forward, but application 0 first in backward.
    x1In.forward(x1_h, false, batchSize);
    y1In.forward(y1_h, false, batchSize);
    ASSERT_EQ(outX1Sink.forwardCalls, 3);
    ASSERT_EQ(outY1Sink.forwardCalls, 3);
    y0In.forward(y0_h, false, batchSize);
    ASSERT_EQ(outX0Sink.forwardCalls, 2);
    x0In.forward(x0_h, false, batchSize);
    ASSERT_EQ(outX0Sink.forwardCalls, 3);
    ASSERT_EQ(outY0Sink.forwardCalls, 3);
    expectCurrentForwardOutputs();
    copyGradientsToDevice();
    outY0Sink.backward(outY0Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 2);
    outX0Sink.backward(outX0Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 3);
    ASSERT_EQ(y0Bridge.backwardCalls, 3);
    outX1Sink.backward(outX1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x1Bridge.backwardCalls, 2);
    outY1Sink.backward(outY1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x1Bridge.backwardCalls, 3);
    ASSERT_EQ(y1Bridge.backwardCalls, 3);
    expectCurrentBackwardOutputsAndWeights();

    cleanupLayers({&x0In,
                   &y0In,
                   &x1In,
                   &y1In,
                   &x0Rivet,
                   &y0Rivet,
                   &x1Rivet,
                   &y1Rivet,
                   &x0Bridge,
                   &y0Bridge,
                   &x1Bridge,
                   &y1Bridge,
                   &custom,
                   &outX0Sink,
                   &outY0Sink,
                   &outX1Sink,
                   &outY1Sink});
}

TEST(CustomLayer, MultiInterfaceOutputConstructionRequiresCompleteInputInterface) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;
    (void)batchSize;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    NetworkInput lhs0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhs0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput lhs1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhs1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());

    CountingPassthrough lhs0Bridge;
    CountingPassthrough rhs0Bridge;
    CountingPassthrough lhs1Bridge;
    CountingPassthrough rhs1Bridge;

    CountingPassthrough sum1Sink;
    CountingPassthrough diff1Sink;

    CustomLayer custom(buildTwoInputTwoOutputExpression(gpuPlacement), {"lhs", "rhs"}, {"sum", "diff"}, gpuPlacement, {}, true);

    lhs0In.connectToNextLayer(&lhs0Bridge);
    rhs0In.connectToNextLayer(&rhs0Bridge);
    lhs1In.connectToNextLayer(&lhs1Bridge);
    rhs1In.connectToNextLayer(&rhs1Bridge);

    // Keep application indices dense. App 0 is fully connected and acts as the
    // reference interface for expression preparation/storage context.
    lhs0Bridge.connectToNextLayer(&custom, 0, 0);  // app 0, lhs
    rhs0Bridge.connectToNextLayer(&custom, 0, 1);  // app 0, rhs

    // Application 1 lhs is connected, but application 1 rhs is intentionally missing.
    lhs1Bridge.connectToNextLayer(&custom, 0, 2);  // app 1, lhs

    try {
        custom.connectToNextLayer(&sum1Sink, 2, 0);  // app 1, sum
        FAIL() << "Expected output construction for an incomplete input interface to fail.";
    } catch (const std::runtime_error& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("application 1"), std::string::npos);
        EXPECT_NE(message.find("rhs"), std::string::npos);
    }

    // After completing the input interface, both app-1 outputs can be constructed.
    rhs1Bridge.connectToNextLayer(&custom, 0, 3);  // app 1, rhs

    EXPECT_NO_THROW(custom.connectToNextLayer(&sum1Sink, 2, 0));
    EXPECT_NO_THROW(custom.connectToNextLayer(&diff1Sink, 3, 0));
}

TEST(CustomLayer, MultiInterfaceThreeApplicationsForwardReadinessAndEncodedRouting) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    const std::vector<float> lhs0Values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> rhs0Values{10.0f, 20.0f, 30.0f, 1.0f, 2.0f, 3.0f};
    const std::vector<float> lhs1Values{-1.0f, -2.0f, -3.0f, 8.0f, 9.0f, 10.0f};
    const std::vector<float> rhs1Values{5.0f, 4.0f, 3.0f, -2.0f, -4.0f, -6.0f};
    const std::vector<float> lhs2Values{0.5f, 1.5f, 2.5f, -3.5f, -4.5f, -5.5f};
    const std::vector<float> rhs2Values{-0.5f, 2.0f, -2.5f, 3.5f, 4.5f, -6.5f};

    Tensor lhs0_h(cpuPlacement, descriptor);
    Tensor rhs0_h(cpuPlacement, descriptor);
    Tensor lhs1_h(cpuPlacement, descriptor);
    Tensor rhs1_h(cpuPlacement, descriptor);
    Tensor lhs2_h(cpuPlacement, descriptor);
    Tensor rhs2_h(cpuPlacement, descriptor);
    writeCpuTensor(lhs0_h, lhs0Values);
    writeCpuTensor(rhs0_h, rhs0Values);
    writeCpuTensor(lhs1_h, lhs1Values);
    writeCpuTensor(rhs1_h, rhs1Values);
    writeCpuTensor(lhs2_h, lhs2Values);
    writeCpuTensor(rhs2_h, rhs2Values);

    NetworkInput lhs0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhs0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput lhs1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhs1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput lhs2In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput rhs2In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CountingPassthrough lhs0Bridge, rhs0Bridge, lhs1Bridge, rhs1Bridge, lhs2Bridge, rhs2Bridge;
    CustomLayer custom(buildTwoInputTwoOutputExpression(gpuPlacement), {"lhs", "rhs"}, {"sum", "diff"}, gpuPlacement, {}, true);
    CountingPassthrough sum0Sink, diff0Sink, sum1Sink, diff1Sink, sum2Sink, diff2Sink;

    lhs0In.connectToNextLayer(&lhs0Bridge);
    rhs0In.connectToNextLayer(&rhs0Bridge);
    lhs1In.connectToNextLayer(&lhs1Bridge);
    rhs1In.connectToNextLayer(&rhs1Bridge);
    lhs2In.connectToNextLayer(&lhs2Bridge);
    rhs2In.connectToNextLayer(&rhs2Bridge);

    lhs0Bridge.connectToNextLayer(&custom, 0, 0);
    rhs0Bridge.connectToNextLayer(&custom, 0, 1);
    lhs1Bridge.connectToNextLayer(&custom, 0, 2);
    rhs1Bridge.connectToNextLayer(&custom, 0, 3);
    lhs2Bridge.connectToNextLayer(&custom, 0, 4);
    rhs2Bridge.connectToNextLayer(&custom, 0, 5);

    custom.connectToNextLayer(&sum0Sink, 0, 0);
    custom.connectToNextLayer(&diff0Sink, 1, 0);
    custom.connectToNextLayer(&sum1Sink, 2, 0);
    custom.connectToNextLayer(&diff1Sink, 3, 0);
    custom.connectToNextLayer(&sum2Sink, 4, 0);
    custom.connectToNextLayer(&diff2Sink, 5, 0);

    compileAndInitialize({&lhs0In,
                          &rhs0In,
                          &lhs1In,
                          &rhs1In,
                          &lhs2In,
                          &rhs2In,
                          &lhs0Bridge,
                          &rhs0Bridge,
                          &lhs1Bridge,
                          &rhs1Bridge,
                          &lhs2Bridge,
                          &rhs2Bridge,
                          &custom,
                          &sum0Sink,
                          &diff0Sink,
                          &sum1Sink,
                          &diff1Sink,
                          &sum2Sink,
                          &diff2Sink});

    auto add = [](const std::vector<float>& a, const std::vector<float>& b) {
        std::vector<float> out(a.size());
        for (uint64_t i = 0; i < a.size(); ++i)
            out[i] = a[i] + b[i];
        return out;
    };
    auto sub = [](const std::vector<float>& a, const std::vector<float>& b) {
        std::vector<float> out(a.size());
        for (uint64_t i = 0; i < a.size(); ++i)
            out[i] = a[i] - b[i];
        return out;
    };

    // Interleave arrivals so app 2 completes first, then app 0, then app 1.
    lhs0In.forward(lhs0_h, false, batchSize);
    rhs2In.forward(rhs2_h, false, batchSize);
    lhs1In.forward(lhs1_h, false, batchSize);
    ASSERT_EQ(sum0Sink.forwardCalls, 0);
    ASSERT_EQ(sum1Sink.forwardCalls, 0);
    ASSERT_EQ(sum2Sink.forwardCalls, 0);

    lhs2In.forward(lhs2_h, false, batchSize);
    ASSERT_EQ(sum2Sink.forwardCalls, 1);
    ASSERT_EQ(diff2Sink.forwardCalls, 1);
    ASSERT_EQ(sum0Sink.forwardCalls, 0);
    ASSERT_EQ(sum1Sink.forwardCalls, 0);

    rhs0In.forward(rhs0_h, false, batchSize);
    ASSERT_EQ(sum0Sink.forwardCalls, 1);
    ASSERT_EQ(diff0Sink.forwardCalls, 1);
    ASSERT_EQ(sum1Sink.forwardCalls, 0);

    rhs1In.forward(rhs1_h, false, batchSize);
    ASSERT_EQ(sum1Sink.forwardCalls, 1);
    ASSERT_EQ(diff1Sink.forwardCalls, 1);

    expectAllClose(readCpuTensor(copyTensorToCpu(sum0Sink.getFeatureInput().value(), custom.getStreams()[0])), add(lhs0Values, rhs0Values));
    expectAllClose(readCpuTensor(copyTensorToCpu(diff0Sink.getFeatureInput().value(), custom.getStreams()[0])),
                   sub(lhs0Values, rhs0Values));
    expectAllClose(readCpuTensor(copyTensorToCpu(sum1Sink.getFeatureInput().value(), custom.getStreams()[2])), add(lhs1Values, rhs1Values));
    expectAllClose(readCpuTensor(copyTensorToCpu(diff1Sink.getFeatureInput().value(), custom.getStreams()[2])),
                   sub(lhs1Values, rhs1Values));
    expectAllClose(readCpuTensor(copyTensorToCpu(sum2Sink.getFeatureInput().value(), custom.getStreams()[4])), add(lhs2Values, rhs2Values));
    expectAllClose(readCpuTensor(copyTensorToCpu(diff2Sink.getFeatureInput().value(), custom.getStreams()[4])),
                   sub(lhs2Values, rhs2Values));

    cleanupLayers({&lhs0In,
                   &rhs0In,
                   &lhs1In,
                   &rhs1In,
                   &lhs2In,
                   &rhs2In,
                   &lhs0Bridge,
                   &rhs0Bridge,
                   &lhs1Bridge,
                   &rhs1Bridge,
                   &lhs2Bridge,
                   &rhs2Bridge,
                   &custom,
                   &sum0Sink,
                   &diff0Sink,
                   &sum1Sink,
                   &diff1Sink,
                   &sum2Sink,
                   &diff2Sink});
}

TEST(CustomLayer, MultiInterfaceSparseDownstreamBackpropWaitsOnlyForConnectedGradientOutputs) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    const std::vector<float> x0Values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> y0Values{-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> x1Values{2.0f, 1.0f, 0.0f, -1.0f, -2.0f, -3.0f};
    const std::vector<float> y1Values{3.0f, 1.0f, -1.0f, 0.0f, 2.0f, 4.0f};

    const std::vector<float> gradOutX0Values{1.0f, 0.0f, -1.0f, 2.0f, 1.0f, 0.5f};
    const std::vector<float> gradOutY1Values{1.0f, 1.0f, 0.0f, -1.0f, 2.0f, -0.5f};

    Tensor x0_h(cpuPlacement, descriptor);
    Tensor y0_h(cpuPlacement, descriptor);
    Tensor x1_h(cpuPlacement, descriptor);
    Tensor y1_h(cpuPlacement, descriptor);
    Tensor gradOutX0_h(cpuPlacement, descriptor);
    Tensor gradOutY1_h(cpuPlacement, descriptor);
    writeCpuTensor(x0_h, x0Values);
    writeCpuTensor(y0_h, y0Values);
    writeCpuTensor(x1_h, x1Values);
    writeCpuTensor(y1_h, y1Values);
    writeCpuTensor(gradOutX0_h, gradOutX0Values);
    writeCpuTensor(gradOutY1_h, gradOutY1Values);

    const std::vector<float> scaleValues{2.0f, 3.0f, 4.0f};
    const std::vector<float> biasValues{10.0f, 20.0f, 30.0f};
    auto scale = std::make_shared<FixedVectorParameter>("scale", scaleValues, true);
    auto bias = std::make_shared<FixedVectorParameter>("bias", biasValues, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(601, 0.0f, 0.0f, 0.0f, false)));
    bias->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(602, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput x0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput y0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput x1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput y1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet x0Rivet, y0Rivet, x1Rivet, y1Rivet;
    CountingPassthrough x0Bridge, y0Bridge, x1Bridge, y1Bridge;
    CustomLayer custom(
        buildSharedScaleBiasTwoInputTwoOutputExpression(gpuPlacement), {"x", "y"}, {"out_x", "out_y"}, gpuPlacement, {scale, bias}, false);
    CountingPassthrough outX0Sink, outY0InferenceSink, outX1InferenceSink, outY1Sink;
    outY0InferenceSink.setConstructForInferenceOnly(true);
    outX1InferenceSink.setConstructForInferenceOnly(true);

    x0In.connectToNextLayer(&x0Rivet);
    x0Rivet.connectToNextLayer(&x0Bridge);
    y0In.connectToNextLayer(&y0Rivet);
    y0Rivet.connectToNextLayer(&y0Bridge);
    x1In.connectToNextLayer(&x1Rivet);
    x1Rivet.connectToNextLayer(&x1Bridge);
    y1In.connectToNextLayer(&y1Rivet);
    y1Rivet.connectToNextLayer(&y1Bridge);

    x0Bridge.connectToNextLayer(&custom, 0, 0);
    y0Bridge.connectToNextLayer(&custom, 0, 1);
    x1Bridge.connectToNextLayer(&custom, 0, 2);
    y1Bridge.connectToNextLayer(&custom, 0, 3);

    custom.connectToNextLayer(&outX0Sink, 0, 0);
    custom.connectToNextLayer(&outY0InferenceSink, 1, 0);
    custom.connectToNextLayer(&outX1InferenceSink, 2, 0);
    custom.connectToNextLayer(&outY1Sink, 3, 0);

    compileAndInitialize({&x0In,
                          &y0In,
                          &x1In,
                          &y1In,
                          &x0Rivet,
                          &y0Rivet,
                          &x1Rivet,
                          &y1Rivet,
                          &x0Bridge,
                          &y0Bridge,
                          &x1Bridge,
                          &y1Bridge,
                          &custom,
                          &outX0Sink,
                          &outY0InferenceSink,
                          &outX1InferenceSink,
                          &outY1Sink});

    ASSERT_TRUE(outX0Sink.getErrorOutput().has_value());
    ASSERT_TRUE(!outY0InferenceSink.getErrorOutput().has_value());
    ASSERT_TRUE(!outX1InferenceSink.getErrorOutput().has_value());
    ASSERT_TRUE(outY1Sink.getErrorOutput().has_value());

    x0In.forward(x0_h, false, batchSize);
    y0In.forward(y0_h, false, batchSize);
    x1In.forward(x1_h, false, batchSize);
    y1In.forward(y1_h, false, batchSize);

    outX0Sink.getErrorOutput().value().copyFromAsync(gradOutX0_h, custom.getStreams()[0]);
    outY1Sink.getErrorOutput().value().copyFromAsync(gradOutY1_h, custom.getStreams()[2]);
    Event app0GradReady = custom.getStreams()[0].putEvent();
    Event app1GradReady = custom.getStreams()[2].putEvent();
    app0GradReady.synchronize();
    app1GradReady.synchronize();

    outX0Sink.backward(outX0Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 1);
    ASSERT_EQ(y0Bridge.backwardCalls, 1);
    ASSERT_EQ(x1Bridge.backwardCalls, 0);
    ASSERT_EQ(y1Bridge.backwardCalls, 0);

    outY1Sink.backward(outY1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x1Bridge.backwardCalls, 1);
    ASSERT_EQ(y1Bridge.backwardCalls, 1);

    const std::vector<float> zeroGradient(batchSize * features, 0.0f);
    expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0])),
                   scaleInputGradient(gradOutX0Values, scaleValues));
    expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0])), zeroGradient);
    expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[2].value(), custom.getStreams()[2])), zeroGradient);
    expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[3].value(), custom.getStreams()[2])),
                   scaleInputGradient(gradOutY1Values, scaleValues));

    const std::vector<float> expectedScaleGrad =
        featureWiseScaleGradient({x0Values, y1Values}, {gradOutX0Values, gradOutY1Values}, features);
    const std::vector<float> expectedBiasGrad = featureWiseBiasGradient({gradOutX0Values, gradOutY1Values}, features);

    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    expectAllClose(readCpuTensor(copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream)),
                   expectedScaleGrad);
    expectAllClose(readCpuTensor(copyTensorToCpu(bias->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream)),
                   expectedBiasGrad);
    expectAllClose(readCpuTensor(copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream)), scaleValues);
    expectAllClose(readCpuTensor(copyTensorToCpu(bias->getStorage().value(), gradientUpdateStream)), biasValues);

    cleanupLayers({&x0In,
                   &y0In,
                   &x1In,
                   &y1In,
                   &x0Rivet,
                   &y0Rivet,
                   &x1Rivet,
                   &y1Rivet,
                   &x0Bridge,
                   &y0Bridge,
                   &x1Bridge,
                   &y1Bridge,
                   &custom,
                   &outX0Sink,
                   &outY0InferenceSink,
                   &outX1InferenceSink,
                   &outY1Sink});
}

TEST(CustomLayer, MultiInterfaceNoBackpropApplicationDoesNotDelaySharedWeightUpdate) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    const std::vector<float> x0Values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> y0Values{-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> x1Values{2.0f, 1.0f, 0.0f, -1.0f, -2.0f, -3.0f};
    const std::vector<float> y1Values{3.0f, 1.0f, -1.0f, 0.0f, 2.0f, 4.0f};
    const std::vector<float> gradOutX1Values{0.5f, -1.0f, 2.0f, -0.5f, 1.5f, -2.0f};
    const std::vector<float> gradOutY1Values{1.0f, 1.0f, 0.0f, -1.0f, 2.0f, -0.5f};

    Tensor x0_h(cpuPlacement, descriptor);
    Tensor y0_h(cpuPlacement, descriptor);
    Tensor x1_h(cpuPlacement, descriptor);
    Tensor y1_h(cpuPlacement, descriptor);
    Tensor gradOutX1_h(cpuPlacement, descriptor);
    Tensor gradOutY1_h(cpuPlacement, descriptor);
    writeCpuTensor(x0_h, x0Values);
    writeCpuTensor(y0_h, y0Values);
    writeCpuTensor(x1_h, x1Values);
    writeCpuTensor(y1_h, y1Values);
    writeCpuTensor(gradOutX1_h, gradOutX1Values);
    writeCpuTensor(gradOutY1_h, gradOutY1Values);

    const std::vector<float> initialScale{2.0f, 3.0f, 4.0f};
    const std::vector<float> initialBias{10.0f, 20.0f, 30.0f};
    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    auto bias = std::make_shared<FixedVectorParameter>("bias", initialBias, true);
    constexpr float learningRate = 8.0f;
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(701, learningRate, 0.0f, 0.0f, false)));
    bias->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(702, learningRate, 0.0f, 0.0f, false)));

    NetworkInput x0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput y0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput x1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput y1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet x0Rivet, y0Rivet, x1Rivet, y1Rivet;
    CountingPassthrough x0Bridge, y0Bridge, x1Bridge, y1Bridge;
    CustomLayer custom(
        buildSharedScaleBiasTwoInputTwoOutputExpression(gpuPlacement), {"x", "y"}, {"out_x", "out_y"}, gpuPlacement, {scale, bias}, false);
    CountingPassthrough outX0InferenceSink, outY0InferenceSink, outX1Sink, outY1Sink;
    outX0InferenceSink.setConstructForInferenceOnly(true);
    outY0InferenceSink.setConstructForInferenceOnly(true);

    x0In.connectToNextLayer(&x0Rivet);
    x0Rivet.connectToNextLayer(&x0Bridge);
    y0In.connectToNextLayer(&y0Rivet);
    y0Rivet.connectToNextLayer(&y0Bridge);
    x1In.connectToNextLayer(&x1Rivet);
    x1Rivet.connectToNextLayer(&x1Bridge);
    y1In.connectToNextLayer(&y1Rivet);
    y1Rivet.connectToNextLayer(&y1Bridge);

    x0Bridge.connectToNextLayer(&custom, 0, 0);
    y0Bridge.connectToNextLayer(&custom, 0, 1);
    x1Bridge.connectToNextLayer(&custom, 0, 2);
    y1Bridge.connectToNextLayer(&custom, 0, 3);

    custom.connectToNextLayer(&outX0InferenceSink, 0, 0);
    custom.connectToNextLayer(&outY0InferenceSink, 1, 0);
    custom.connectToNextLayer(&outX1Sink, 2, 0);
    custom.connectToNextLayer(&outY1Sink, 3, 0);

    compileAndInitialize({&x0In,
                          &y0In,
                          &x1In,
                          &y1In,
                          &x0Rivet,
                          &y0Rivet,
                          &x1Rivet,
                          &y1Rivet,
                          &x0Bridge,
                          &y0Bridge,
                          &x1Bridge,
                          &y1Bridge,
                          &custom,
                          &outX0InferenceSink,
                          &outY0InferenceSink,
                          &outX1Sink,
                          &outY1Sink});

    ASSERT_TRUE(!outX0InferenceSink.getErrorOutput().has_value());
    ASSERT_TRUE(!outY0InferenceSink.getErrorOutput().has_value());
    ASSERT_TRUE(outX1Sink.getErrorOutput().has_value());
    ASSERT_TRUE(outY1Sink.getErrorOutput().has_value());

    x0In.forward(x0_h, false, batchSize);
    y0In.forward(y0_h, false, batchSize);
    x1In.forward(x1_h, false, batchSize);
    y1In.forward(y1_h, false, batchSize);

    outX1Sink.getErrorOutput().value().copyFromAsync(gradOutX1_h, custom.getStreams()[2]);
    outY1Sink.getErrorOutput().value().copyFromAsync(gradOutY1_h, custom.getStreams()[2]);
    Event gradsReady = custom.getStreams()[2].putEvent();
    gradsReady.synchronize();

    outX1Sink.backward(outX1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x1Bridge.backwardCalls, 0);
    ASSERT_EQ(y1Bridge.backwardCalls, 0);

    outY1Sink.backward(outY1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x1Bridge.backwardCalls, 1);
    ASSERT_EQ(y1Bridge.backwardCalls, 1);
    ASSERT_EQ(x0Bridge.backwardCalls, 0);
    ASSERT_EQ(y0Bridge.backwardCalls, 0);

    const std::vector<float> expectedScaleGrad =
        featureWiseScaleGradient({x1Values, y1Values}, {gradOutX1Values, gradOutY1Values}, features);
    const std::vector<float> expectedBiasGrad = featureWiseBiasGradient({gradOutX1Values, gradOutY1Values}, features);
    const std::vector<float> expectedScale = applySgdReferenceUpdate(initialScale, expectedScaleGrad, learningRate, batchSize);
    const std::vector<float> expectedBias = applySgdReferenceUpdate(initialBias, expectedBiasGrad, learningRate, batchSize);

    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    expectAllClose(readCpuTensor(copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream)),
                   expectedScaleGrad);
    expectAllClose(readCpuTensor(copyTensorToCpu(bias->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream)),
                   expectedBiasGrad);
    expectAllClose(readCpuTensor(copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream)), expectedScale);
    expectAllClose(readCpuTensor(copyTensorToCpu(bias->getStorage().value(), gradientUpdateStream)), expectedBias);

    cleanupLayers({&x0In,
                   &y0In,
                   &x1In,
                   &y1In,
                   &x0Rivet,
                   &y0Rivet,
                   &x1Rivet,
                   &y1Rivet,
                   &x0Bridge,
                   &y0Bridge,
                   &x1Bridge,
                   &y1Bridge,
                   &custom,
                   &outX0InferenceSink,
                   &outY0InferenceSink,
                   &outX1Sink,
                   &outY1Sink});
}

TEST(CustomLayer, TrainingDisabledParameterDoesNotReceiveGradientOrUpdateButStillAffectsInputGradient) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    const std::vector<float> xValues{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> yValues{-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> gradOutXValues{1.0f, 0.0f, -1.0f, 2.0f, 1.0f, 0.5f};
    const std::vector<float> gradOutYValues{-2.0f, 3.0f, 1.0f, 0.0f, -1.0f, 2.0f};

    Tensor x_h(cpuPlacement, descriptor);
    Tensor y_h(cpuPlacement, descriptor);
    Tensor gradOutX_h(cpuPlacement, descriptor);
    Tensor gradOutY_h(cpuPlacement, descriptor);
    writeCpuTensor(x_h, xValues);
    writeCpuTensor(y_h, yValues);
    writeCpuTensor(gradOutX_h, gradOutXValues);
    writeCpuTensor(gradOutY_h, gradOutYValues);

    const std::vector<float> scaleValues{2.0f, 3.0f, 4.0f};
    const std::vector<float> biasValues{10.0f, 20.0f, 30.0f};

    auto scale = std::make_shared<FixedVectorParameter>("scale", scaleValues, true);
    auto bias = std::make_shared<FixedVectorParameter>("bias", biasValues, true);

    // scale is trainable in principle, but frozen for this compiled graph.
    // If your setter has a different name, this is the one line to rename.
    scale->setTrainingEnabled(false);

    constexpr float learningRate = 8.0f;
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(801, learningRate, 0.0f, 0.0f, false)));
    bias->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(802, learningRate, 0.0f, 0.0f, false)));

    NetworkInput xIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput yIn(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet xRivet, yRivet;
    CountingPassthrough xBridge, yBridge;

    CustomLayer custom(
        buildSharedScaleBiasTwoInputTwoOutputExpression(gpuPlacement), {"x", "y"}, {"out_x", "out_y"}, gpuPlacement, {scale, bias}, false);

    CountingPassthrough outXSink;
    CountingPassthrough outYSink;

    xIn.connectToNextLayer(&xRivet);
    xRivet.connectToNextLayer(&xBridge);
    yIn.connectToNextLayer(&yRivet);
    yRivet.connectToNextLayer(&yBridge);

    xBridge.connectToNextLayer(&custom, 0, 0);
    yBridge.connectToNextLayer(&custom, 0, 1);

    custom.connectToNextLayer(&outXSink, 0, 0);
    custom.connectToNextLayer(&outYSink, 1, 0);

    compileAndInitialize({&xIn, &yIn, &xRivet, &yRivet, &xBridge, &yBridge, &custom, &outXSink, &outYSink});

    ASSERT_TRUE(outXSink.getErrorOutput().has_value());
    ASSERT_TRUE(outYSink.getErrorOutput().has_value());
    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    ASSERT_TRUE(scale->getStorage().has_value());
    ASSERT_TRUE(bias->getStorage().has_value());

    xIn.forward(x_h, false, batchSize);
    yIn.forward(y_h, false, batchSize);

    outXSink.getErrorOutput().value().copyFromAsync(gradOutX_h, custom.getStreams()[0]);
    outYSink.getErrorOutput().value().copyFromAsync(gradOutY_h, custom.getStreams()[0]);
    Event gradsReady = custom.getStreams()[0].putEvent();
    gradsReady.synchronize();

    outXSink.backward(outXSink.getErrorOutput(), batchSize);
    ASSERT_EQ(xBridge.backwardCalls, 0);
    ASSERT_EQ(yBridge.backwardCalls, 0);

    outYSink.backward(outYSink.getErrorOutput(), batchSize);
    ASSERT_EQ(xBridge.backwardCalls, 1);
    ASSERT_EQ(yBridge.backwardCalls, 1);

    // Even though scale is frozen for training, it is still part of the forward expression
    // and must still be used as a constant when computing input gradients.
    expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0])),
                   scaleInputGradient(gradOutXValues, scaleValues));
    expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0])),
                   scaleInputGradient(gradOutYValues, scaleValues));

    const std::vector<float> expectedBiasGrad = featureWiseBiasGradient({gradOutXValues, gradOutYValues}, features);
    const std::vector<float> expectedBias = applySgdReferenceUpdate(biasValues, expectedBiasGrad, learningRate, batchSize);

    // bias participates in compiled training.
    ASSERT_TRUE(bias->getOptimizer()->getWeightsGradient().has_value());
    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    expectAllClose(readCpuTensor(copyTensorToCpu(bias->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream)),
                   expectedBiasGrad);
    expectAllClose(readCpuTensor(copyTensorToCpu(bias->getStorage().value(), gradientUpdateStream)), expectedBias);

    // scale does not participate in compiled training. It must not be updated even though
    // it is mathematically needed for dx/dy.
    expectAllClose(readCpuTensor(copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream)), scaleValues);

    cleanupLayers({&xIn, &yIn, &xRivet, &yRivet, &xBridge, &yBridge, &custom, &outXSink, &outYSink});
}

TEST(CustomLayer, MultiInterfaceSparseDownstreamBackpropResetsAcrossPassesAndReversedOrder) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    const std::vector<float> x0Values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> y0Values{-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> x1Values{2.0f, 1.0f, 0.0f, -1.0f, -2.0f, -3.0f};
    const std::vector<float> y1Values{3.0f, 1.0f, -1.0f, 0.0f, 2.0f, 4.0f};

    const std::vector<float> gradOutX0Values{1.0f, 0.0f, -1.0f, 2.0f, 1.0f, 0.5f};
    const std::vector<float> gradOutY1Values{1.0f, 1.0f, 0.0f, -1.0f, 2.0f, -0.5f};

    Tensor x0_h(cpuPlacement, descriptor);
    Tensor y0_h(cpuPlacement, descriptor);
    Tensor x1_h(cpuPlacement, descriptor);
    Tensor y1_h(cpuPlacement, descriptor);
    Tensor gradOutX0_h(cpuPlacement, descriptor);
    Tensor gradOutY1_h(cpuPlacement, descriptor);
    writeCpuTensor(x0_h, x0Values);
    writeCpuTensor(y0_h, y0Values);
    writeCpuTensor(x1_h, x1Values);
    writeCpuTensor(y1_h, y1Values);
    writeCpuTensor(gradOutX0_h, gradOutX0Values);
    writeCpuTensor(gradOutY1_h, gradOutY1Values);

    const std::vector<float> scaleValues{2.0f, 3.0f, 4.0f};
    const std::vector<float> biasValues{10.0f, 20.0f, 30.0f};

    auto scale = std::make_shared<FixedVectorParameter>("scale", scaleValues, true);
    auto bias = std::make_shared<FixedVectorParameter>("bias", biasValues, true);

    // Zero LR keeps weights fixed so each pass should produce the same gradients.
    // This makes stale gradient accumulation/reset bugs easy to detect.
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(901, 0.0f, 0.0f, 0.0f, false)));
    bias->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(902, 0.0f, 0.0f, 0.0f, false)));

    NetworkInput x0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput y0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput x1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput y1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());

    GradientRivet x0Rivet, y0Rivet, x1Rivet, y1Rivet;
    CountingPassthrough x0Bridge, y0Bridge, x1Bridge, y1Bridge;

    CustomLayer custom(
        buildSharedScaleBiasTwoInputTwoOutputExpression(gpuPlacement), {"x", "y"}, {"out_x", "out_y"}, gpuPlacement, {scale, bias}, false);

    CountingPassthrough outX0Sink;
    CountingPassthrough outY0InferenceSink;
    CountingPassthrough outX1InferenceSink;
    CountingPassthrough outY1Sink;
    outY0InferenceSink.setConstructForInferenceOnly(true);
    outX1InferenceSink.setConstructForInferenceOnly(true);

    x0In.connectToNextLayer(&x0Rivet);
    x0Rivet.connectToNextLayer(&x0Bridge);
    y0In.connectToNextLayer(&y0Rivet);
    y0Rivet.connectToNextLayer(&y0Bridge);
    x1In.connectToNextLayer(&x1Rivet);
    x1Rivet.connectToNextLayer(&x1Bridge);
    y1In.connectToNextLayer(&y1Rivet);
    y1Rivet.connectToNextLayer(&y1Bridge);

    x0Bridge.connectToNextLayer(&custom, 0, 0);
    y0Bridge.connectToNextLayer(&custom, 0, 1);
    x1Bridge.connectToNextLayer(&custom, 0, 2);
    y1Bridge.connectToNextLayer(&custom, 0, 3);

    // app 0 only receives out_x gradient; app 1 only receives out_y gradient.
    custom.connectToNextLayer(&outX0Sink, 0, 0);
    custom.connectToNextLayer(&outY0InferenceSink, 1, 0);
    custom.connectToNextLayer(&outX1InferenceSink, 2, 0);
    custom.connectToNextLayer(&outY1Sink, 3, 0);

    compileAndInitialize({&x0In,
                          &y0In,
                          &x1In,
                          &y1In,
                          &x0Rivet,
                          &y0Rivet,
                          &x1Rivet,
                          &y1Rivet,
                          &x0Bridge,
                          &y0Bridge,
                          &x1Bridge,
                          &y1Bridge,
                          &custom,
                          &outX0Sink,
                          &outY0InferenceSink,
                          &outX1InferenceSink,
                          &outY1Sink});

    ASSERT_TRUE(outX0Sink.getErrorOutput().has_value());
    ASSERT_TRUE(!outY0InferenceSink.getErrorOutput().has_value());
    ASSERT_TRUE(!outX1InferenceSink.getErrorOutput().has_value());
    ASSERT_TRUE(outY1Sink.getErrorOutput().has_value());
    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    ASSERT_TRUE(scale->getOptimizer()->getWeightsGradient().has_value());
    ASSERT_TRUE(bias->getOptimizer()->getWeightsGradient().has_value());

    const std::vector<float> zeroGradient(batchSize * features, 0.0f);
    const std::vector<float> expectedScaleGrad =
        featureWiseScaleGradient({x0Values, y1Values}, {gradOutX0Values, gradOutY1Values}, features);
    const std::vector<float> expectedBiasGrad = featureWiseBiasGradient({gradOutX0Values, gradOutY1Values}, features);

    auto copySparseGradientsToDevice = [&]() {
        outX0Sink.getErrorOutput().value().copyFromAsync(gradOutX0_h, custom.getStreams()[0]);
        outY1Sink.getErrorOutput().value().copyFromAsync(gradOutY1_h, custom.getStreams()[2]);

        Event app0GradReady = custom.getStreams()[0].putEvent();
        Event app1GradReady = custom.getStreams()[2].putEvent();
        app0GradReady.synchronize();
        app1GradReady.synchronize();
    };

    auto expectSparseBackwardResults = [&]() {
        expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0])),
                       scaleInputGradient(gradOutX0Values, scaleValues));
        expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0])), zeroGradient);
        expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[2].value(), custom.getStreams()[2])), zeroGradient);
        expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[3].value(), custom.getStreams()[2])),
                       scaleInputGradient(gradOutY1Values, scaleValues));

        Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
        expectAllClose(readCpuTensor(copyTensorToCpu(scale->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream)),
                       expectedScaleGrad);
        expectAllClose(readCpuTensor(copyTensorToCpu(bias->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream)),
                       expectedBiasGrad);

        expectAllClose(readCpuTensor(copyTensorToCpu(scale->getStorage().value(), gradientUpdateStream)), scaleValues);
        expectAllClose(readCpuTensor(copyTensorToCpu(bias->getStorage().value(), gradientUpdateStream)), biasValues);
    };

    // Pass 1: app 0 completes first in forward and backward.
    x0In.forward(x0_h, false, batchSize);
    y0In.forward(y0_h, false, batchSize);
    ASSERT_EQ(outX0Sink.forwardCalls, 1);
    ASSERT_EQ(outY0InferenceSink.forwardCalls, 1);
    ASSERT_EQ(outX1InferenceSink.forwardCalls, 0);
    ASSERT_EQ(outY1Sink.forwardCalls, 0);

    x1In.forward(x1_h, false, batchSize);
    y1In.forward(y1_h, false, batchSize);
    ASSERT_EQ(outX1InferenceSink.forwardCalls, 1);
    ASSERT_EQ(outY1Sink.forwardCalls, 1);

    copySparseGradientsToDevice();

    outX0Sink.backward(outX0Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 1);
    ASSERT_EQ(y0Bridge.backwardCalls, 1);
    ASSERT_EQ(x1Bridge.backwardCalls, 0);
    ASSERT_EQ(y1Bridge.backwardCalls, 0);

    outY1Sink.backward(outY1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 1);
    ASSERT_EQ(y0Bridge.backwardCalls, 1);
    ASSERT_EQ(x1Bridge.backwardCalls, 1);
    ASSERT_EQ(y1Bridge.backwardCalls, 1);

    expectSparseBackwardResults();

    // Pass 2: app 1 completes first in forward and backward. This stresses that
    // the sparse expected-gradient masks and clear-first/accumulate bookkeeping reset.
    y1In.forward(y1_h, false, batchSize);
    x1In.forward(x1_h, false, batchSize);
    ASSERT_EQ(outX1InferenceSink.forwardCalls, 2);
    ASSERT_EQ(outY1Sink.forwardCalls, 2);
    ASSERT_EQ(outX0Sink.forwardCalls, 1);
    ASSERT_EQ(outY0InferenceSink.forwardCalls, 1);

    y0In.forward(y0_h, false, batchSize);
    x0In.forward(x0_h, false, batchSize);
    ASSERT_EQ(outX0Sink.forwardCalls, 2);
    ASSERT_EQ(outY0InferenceSink.forwardCalls, 2);

    copySparseGradientsToDevice();

    outY1Sink.backward(outY1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 1);
    ASSERT_EQ(y0Bridge.backwardCalls, 1);
    ASSERT_EQ(x1Bridge.backwardCalls, 2);
    ASSERT_EQ(y1Bridge.backwardCalls, 2);

    outX0Sink.backward(outX0Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 2);
    ASSERT_EQ(y0Bridge.backwardCalls, 2);
    ASSERT_EQ(x1Bridge.backwardCalls, 2);
    ASSERT_EQ(y1Bridge.backwardCalls, 2);

    expectSparseBackwardResults();

    cleanupLayers({&x0In,
                   &y0In,
                   &x1In,
                   &y1In,
                   &x0Rivet,
                   &y0Rivet,
                   &x1Rivet,
                   &y1Rivet,
                   &x0Bridge,
                   &y0Bridge,
                   &x1Bridge,
                   &y1Bridge,
                   &custom,
                   &outX0Sink,
                   &outY0InferenceSink,
                   &outX1InferenceSink,
                   &outY1Sink});
}

DynamicExpression buildSplitScaleSharedBiasTwoInputTwoOutputExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        auto x = Expression::input("x");
        auto y = Expression::input("y");
        auto scaleX = Expression::input("scale_x");
        auto scaleY = Expression::input("scale_y");
        auto bias = Expression::input("bias");
        auto expressionOutputs = Expression::outputs({
            {"out_x", x * scaleX + bias},
            {"out_y", y * scaleY + bias},
        });
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

TEST(CustomLayer, MultiInterfaceEffectiveBatchSizeIsTrackedPerParameterForSparseApplications) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    const std::vector<float> x0Values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> y0Values{-1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> x1Values{2.0f, 1.0f, 0.0f, -1.0f, -2.0f, -3.0f};
    const std::vector<float> y1Values{3.0f, 1.0f, -1.0f, 0.0f, 2.0f, 4.0f};

    const std::vector<float> gradOutX0Values{1.0f, 0.0f, -1.0f, 2.0f, 1.0f, 0.5f};
    const std::vector<float> gradOutY1Values{1.0f, 1.0f, 0.0f, -1.0f, 2.0f, -0.5f};

    Tensor x0_h(cpuPlacement, descriptor);
    Tensor y0_h(cpuPlacement, descriptor);
    Tensor x1_h(cpuPlacement, descriptor);
    Tensor y1_h(cpuPlacement, descriptor);
    Tensor gradOutX0_h(cpuPlacement, descriptor);
    Tensor gradOutY1_h(cpuPlacement, descriptor);
    writeCpuTensor(x0_h, x0Values);
    writeCpuTensor(y0_h, y0Values);
    writeCpuTensor(x1_h, x1Values);
    writeCpuTensor(y1_h, y1Values);
    writeCpuTensor(gradOutX0_h, gradOutX0Values);
    writeCpuTensor(gradOutY1_h, gradOutY1Values);

    const std::vector<float> scaleXValues{2.0f, 3.0f, 4.0f};
    const std::vector<float> scaleYValues{-1.0f, 0.5f, 2.0f};
    const std::vector<float> biasValues{10.0f, 20.0f, 30.0f};

    auto scaleX = std::make_shared<FixedVectorParameter>("scale_x", scaleXValues, true);
    auto scaleY = std::make_shared<FixedVectorParameter>("scale_y", scaleYValues, true);
    auto bias = std::make_shared<FixedVectorParameter>("bias", biasValues, true);

    constexpr float learningRate = 8.0f;
    scaleX->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(1001, learningRate, 0.0f, 0.0f, false)));
    scaleY->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(1002, learningRate, 0.0f, 0.0f, false)));
    bias->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(1003, learningRate, 0.0f, 0.0f, false)));

    NetworkInput x0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput y0In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput x1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    NetworkInput y1In(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet x0Rivet, y0Rivet, x1Rivet, y1Rivet;
    CountingPassthrough x0Bridge, y0Bridge, x1Bridge, y1Bridge;
    CustomLayer custom(buildSplitScaleSharedBiasTwoInputTwoOutputExpression(gpuPlacement),
                       {"x", "y"},
                       {"out_x", "out_y"},
                       gpuPlacement,
                       {scaleX, scaleY, bias},
                       false);
    CountingPassthrough outX0Sink, outY0InferenceSink, outX1InferenceSink, outY1Sink;
    outY0InferenceSink.setConstructForInferenceOnly(true);
    outX1InferenceSink.setConstructForInferenceOnly(true);

    x0In.connectToNextLayer(&x0Rivet);
    x0Rivet.connectToNextLayer(&x0Bridge);
    y0In.connectToNextLayer(&y0Rivet);
    y0Rivet.connectToNextLayer(&y0Bridge);
    x1In.connectToNextLayer(&x1Rivet);
    x1Rivet.connectToNextLayer(&x1Bridge);
    y1In.connectToNextLayer(&y1Rivet);
    y1Rivet.connectToNextLayer(&y1Bridge);

    x0Bridge.connectToNextLayer(&custom, 0, 0);
    y0Bridge.connectToNextLayer(&custom, 0, 1);
    x1Bridge.connectToNextLayer(&custom, 0, 2);
    y1Bridge.connectToNextLayer(&custom, 0, 3);

    // app 0 contributes only through out_x; app 1 contributes only through out_y.
    custom.connectToNextLayer(&outX0Sink, 0, 0);
    custom.connectToNextLayer(&outY0InferenceSink, 1, 0);
    custom.connectToNextLayer(&outX1InferenceSink, 2, 0);
    custom.connectToNextLayer(&outY1Sink, 3, 0);

    compileAndInitialize({&x0In,
                          &y0In,
                          &x1In,
                          &y1In,
                          &x0Rivet,
                          &y0Rivet,
                          &x1Rivet,
                          &y1Rivet,
                          &x0Bridge,
                          &y0Bridge,
                          &x1Bridge,
                          &y1Bridge,
                          &custom,
                          &outX0Sink,
                          &outY0InferenceSink,
                          &outX1InferenceSink,
                          &outY1Sink});

    ASSERT_TRUE(outX0Sink.getErrorOutput().has_value());
    ASSERT_TRUE(!outY0InferenceSink.getErrorOutput().has_value());
    ASSERT_TRUE(!outX1InferenceSink.getErrorOutput().has_value());
    ASSERT_TRUE(outY1Sink.getErrorOutput().has_value());

    x0In.forward(x0_h, false, batchSize);
    y0In.forward(y0_h, false, batchSize);
    x1In.forward(x1_h, false, batchSize);
    y1In.forward(y1_h, false, batchSize);

    outX0Sink.getErrorOutput().value().copyFromAsync(gradOutX0_h, custom.getStreams()[0]);
    outY1Sink.getErrorOutput().value().copyFromAsync(gradOutY1_h, custom.getStreams()[2]);
    Event app0GradReady = custom.getStreams()[0].putEvent();
    Event app1GradReady = custom.getStreams()[2].putEvent();
    app0GradReady.synchronize();
    app1GradReady.synchronize();

    outX0Sink.backward(outX0Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x0Bridge.backwardCalls, 1);
    ASSERT_EQ(y0Bridge.backwardCalls, 1);
    ASSERT_EQ(x1Bridge.backwardCalls, 0);
    ASSERT_EQ(y1Bridge.backwardCalls, 0);

    outY1Sink.backward(outY1Sink.getErrorOutput(), batchSize);
    ASSERT_EQ(x1Bridge.backwardCalls, 1);
    ASSERT_EQ(y1Bridge.backwardCalls, 1);

    const std::vector<float> zeroGradient(batchSize * features, 0.0f);
    expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0])),
                   scaleInputGradient(gradOutX0Values, scaleXValues));
    expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[0])), zeroGradient);
    expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[2].value(), custom.getStreams()[2])), zeroGradient);
    expectAllClose(readCpuTensor(copyTensorToCpu(custom.getErrorOutputs()[3].value(), custom.getStreams()[2])),
                   scaleInputGradient(gradOutY1Values, scaleYValues));

    const std::vector<float> expectedScaleXGrad = featureWiseScaleGradient({x0Values}, {gradOutX0Values}, features);
    const std::vector<float> expectedScaleYGrad = featureWiseScaleGradient({y1Values}, {gradOutY1Values}, features);
    const std::vector<float> expectedBiasGrad = featureWiseBiasGradient({gradOutX0Values, gradOutY1Values}, features);

    const std::vector<float> expectedScaleX = applySgdReferenceUpdate(scaleXValues, expectedScaleXGrad, learningRate, batchSize);
    const std::vector<float> expectedScaleY = applySgdReferenceUpdate(scaleYValues, expectedScaleYGrad, learningRate, batchSize);
    const std::vector<float> expectedBias = applySgdReferenceUpdate(biasValues, expectedBiasGrad, learningRate, 2 * batchSize);

    Stream gradientUpdateStream = custom.getGradientUpdateStream().value();
    expectAllClose(readCpuTensor(copyTensorToCpu(scaleX->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream)),
                   expectedScaleXGrad);
    expectAllClose(readCpuTensor(copyTensorToCpu(scaleY->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream)),
                   expectedScaleYGrad);
    expectAllClose(readCpuTensor(copyTensorToCpu(bias->getOptimizer()->getWeightsGradient().value(), gradientUpdateStream)),
                   expectedBiasGrad);

    expectAllClose(readCpuTensor(copyTensorToCpu(scaleX->getStorage().value(), gradientUpdateStream)), expectedScaleX);
    expectAllClose(readCpuTensor(copyTensorToCpu(scaleY->getStorage().value(), gradientUpdateStream)), expectedScaleY);
    expectAllClose(readCpuTensor(copyTensorToCpu(bias->getStorage().value(), gradientUpdateStream)), expectedBias);

    cleanupLayers({&x0In,
                   &y0In,
                   &x1In,
                   &y1In,
                   &x0Rivet,
                   &y0Rivet,
                   &x1Rivet,
                   &y1Rivet,
                   &x0Bridge,
                   &y0Bridge,
                   &x1Bridge,
                   &y1Bridge,
                   &custom,
                   &outX0Sink,
                   &outY0InferenceSink,
                   &outX1InferenceSink,
                   &outY1Sink});
}

// ---- A trainable embedding table in a CustomLayer (log 67). The table of an EMBEDDING_LOOKUP trains as an Embedding
// layer's weights do: AutoDiff routes the lookup's gradient to Thor's embedding backward, which reduces the gradient
// rows by index and applies the optimizer's update to the rows hit. The optimizer gets no dense gradient buffer.

// A [rows, columns] FP32 table with fixed initial values, placed with the layer's "indices" input.
class FixedEmbeddingTableParameter : public PhysicalParameter {
   public:
    FixedEmbeddingTableParameter(std::string name, uint64_t rows, uint64_t columns, std::vector<float> initialValues)
        : PhysicalParameter(std::move(name), true), rows(rows), columns(columns), initialValues(std::move(initialValues)) {}

    void createStorage(const StorageContext& context) override {
        const TensorPlacement tablePlacement = context.getInput("indices").getPlacement();
        storage = Tensor(tablePlacement, TensorDescriptor(DataType::FP32, {rows, columns}));
        Tensor init_h(cpuPlacement, TensorDescriptor(DataType::FP32, {rows, columns}));
        writeCpuTensor(init_h, initialValues);

        Stream initStream = gradientUpdateStream.has_value() ? gradientUpdateStream.value() : Stream(tablePlacement);
        storage.value().copyFromAsync(init_h, initStream);
        Event ready = initStream.putEvent();
        ready.synchronize();
    }

   private:
    uint64_t rows;
    uint64_t columns;
    std::vector<float> initialValues;
};

// out = lookup(indices, table), times x when timesX.
DynamicExpression buildEmbeddingLookupExpression(const TensorPlacement& placement, std::optional<uint64_t> paddingIndex, bool timesX) {
    return DynamicExpression([placement, paddingIndex, timesX](const DynamicExpression::TensorMap& inputs,
                                                               const DynamicExpression::TensorMap& outputs,
                                                               Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        const Expression indices = Expression::input("indices");
        const Expression table = Expression::input("table", DataType::FP32, DataType::FP32);
        Expression out = Expression::embeddingLookup(indices, table, paddingIndex);
        if (timesX) {
            out = out * Expression::input("x", DataType::FP32, DataType::FP32);
        }
        const Outputs expressionOutputs = Expression::outputs({{"out", out}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

Tensor makeCpuUint32IndexTensor(const std::vector<uint64_t>& dims, const std::vector<uint32_t>& values) {
    Tensor tensor(cpuPlacement, TensorDescriptor(DataType::UINT32, dims));
    EXPECT_EQ(tensorNumel(tensor), values.size());
    auto* ptr = static_cast<uint32_t*>(tensor.getMemPtr());
    for (uint64_t i = 0; i < values.size(); ++i)
        ptr[i] = values[i];
    return tensor;
}

// One plain SGD pass of an embedding table: rowGradients' row t goes to table row indices[t]; the padding row and
// rows no index names don't move.
std::vector<float> embeddingTableSgdReference(std::vector<float> table,
                                              const std::vector<uint32_t>& indices,
                                              const std::vector<float>& rowGradients,
                                              uint64_t embeddingDim,
                                              std::optional<uint64_t> paddingIndex,
                                              float learningRate,
                                              uint64_t batchSize) {
    std::vector<float> tableGradient(table.size(), 0.0f);
    for (uint64_t token = 0; token < indices.size(); ++token) {
        if (paddingIndex.has_value() && indices[token] == paddingIndex.value())
            continue;
        for (uint64_t d = 0; d < embeddingDim; ++d)
            tableGradient[indices[token] * embeddingDim + d] += rowGradients[token * embeddingDim + d];
    }
    subtractScaledInPlace(table, tableGradient, sgdReferenceStep(learningRate, batchSize));
    return table;
}

// The Embedding layer's own case: the lookup is the layer's output, so its gradient is the layer's error input and the
// backward expression has nothing to compute. Same table, indices and gradient as EmbeddingSparseBackwardTest's
// EndToEndPlainSgdUpdatesDuplicateRowsAndSkipsPaddingRow.
TEST(CustomLayer, EmbeddingTableTrainsThroughTheEmbeddingBackwardWhenTheLookupIsTheOutput) {
    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t embeddingDim = 3;
    constexpr uint64_t batchSize = 2;
    constexpr float learningRate = 0.2f;
    const std::optional<uint64_t> paddingIndex = 0;

    const std::vector<float> initialTable{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f};
    const std::vector<uint32_t> indices{2, 0, 2, 4, 1, 2, 0, 1};
    const std::vector<float> outputGradient{
        1.0f,  -2.0f, 3.0f,  100.0f, 100.0f, 100.0f, 4.0f,   5.0f,   -6.0f,  7.0f, -8.0f, 9.0f,
        -1.0f, 2.0f,  -3.0f, 10.0f,  -11.0f, 12.0f,  200.0f, 200.0f, 200.0f, 5.0f, -4.0f, 3.0f,
    };

    auto table = std::make_shared<FixedEmbeddingTableParameter>("table", vocabularySize, embeddingDim, initialTable);
    table->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(9930, learningRate, 0.0f, 0.0f, false)));

    NetworkInput indicesIn(gpuPlacement, DataType::UINT32, std::vector<uint64_t>{batchSize, 4});
    CustomLayer custom(buildEmbeddingLookupExpression(gpuPlacement, paddingIndex, false), {"indices"}, {"out"}, gpuPlacement, {table}, false);
    CountingPassthrough sink;

    indicesIn.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&indicesIn, &custom, &sink});

    EXPECT_FALSE(table->getOptimizer()->getWeightsGradient().has_value())
        << "An embedding table's optimizer must not allocate a dense [vocabulary, dim] gradient.";

    // The layer's backward is the table's embedding backward alone, counted as an Embedding layer counts its own: the
    // lookup's gradient [2, 4, 3] FP32 (96 bytes) and the indices [2, 4] UINT32 (32) read, and the 8 indices' selected
    // rows of 3 FP32 gradients (96) written. Half the batch is half of each.
    EXPECT_EQ(custom.logicalByteCountBackward(), 224U);
    EXPECT_EQ(custom.logicalByteCountBackward(1), 112U);

    Tensor indices_h = makeCpuUint32IndexTensor({batchSize, 4}, indices);
    indicesIn.forward(indices_h, false, batchSize);

    // The forward: each index's table row, zeros for the padding index.
    ASSERT_TRUE(sink.getFeatureInput().has_value());
    Tensor out_h = copyTensorToCpu(sink.getFeatureInput().value(), custom.getStreams()[0]);
    std::vector<float> expectedOut;
    for (uint32_t index : indices)
        for (uint64_t d = 0; d < embeddingDim; ++d)
            expectedOut.push_back(index == paddingIndex.value() ? 0.0f : initialTable[index * embeddingDim + d]);
    expectAllClose(readCpuTensor(out_h), expectedOut);

    ASSERT_TRUE(sink.getErrorOutput().has_value());
    Tensor gradOut_h(cpuPlacement, TensorDescriptor(DataType::FP32, {batchSize, 4, embeddingDim}));
    writeCpuTensor(gradOut_h, outputGradient);
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();

    sink.backward(sink.getErrorOutput(), batchSize);

    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    Stream updateStream = custom.getGradientUpdateStream().value();
    Tensor table_h = copyTensorToCpu(table->getStorage().value(), updateStream);
    const std::vector<float> tableAfterOnePass =
        embeddingTableSgdReference(initialTable, indices, outputGradient, embeddingDim, paddingIndex, learningRate, batchSize);
    expectAllClose(readCpuTensor(table_h), tableAfterOnePass, 2e-5f, 2e-5f);
    EXPECT_FALSE(table->getOptimizer()->getWeightsGradient().has_value());

    // A second pass relaunches the same captured backward on the updated table.
    indicesIn.forward(indices_h, false, batchSize);
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();
    sink.backward(sink.getErrorOutput(), batchSize);
    Tensor tableAfterTwoPasses_h = copyTensorToCpu(table->getStorage().value(), updateStream);
    expectAllClose(readCpuTensor(tableAfterTwoPasses_h),
                   embeddingTableSgdReference(tableAfterOnePass, indices, outputGradient, embeddingDim, paddingIndex, learningRate, batchSize),
                   2e-5f,
                   2e-5f);

    cleanupLayers({&indicesIn, &custom, &sink});
}

// out = lookup(indices, table) * x: the lookup's gradient, dOut * x, is computed by the backward expression, beside
// x's own gradient, dOut * lookup. The embedding backward reads it from the backward plan's output.
TEST(CustomLayer, EmbeddingTableTrainsThroughTheEmbeddingBackwardWhenTheLookupGradientIsComputed) {
    constexpr uint64_t vocabularySize = 5;
    constexpr uint64_t embeddingDim = 3;
    constexpr uint64_t batchSize = 2;
    constexpr float learningRate = 0.2f;
    const std::optional<uint64_t> paddingIndex = 0;

    const std::vector<float> initialTable{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f};
    const std::vector<uint32_t> indices{2, 0, 2, 4, 1, 2, 0, 1};
    std::vector<float> x(indices.size() * embeddingDim);
    std::vector<float> outputGradient(x.size());
    for (uint64_t i = 0; i < x.size(); ++i) {
        x[i] = 0.5f * static_cast<float>(i % 5) - 1.0f;                // -1, -0.5, 0, 0.5, 1
        outputGradient[i] = 0.25f * static_cast<float>(i % 7) - 0.5f;  // -0.5 ... 1
    }

    auto table = std::make_shared<FixedEmbeddingTableParameter>("table", vocabularySize, embeddingDim, initialTable);
    table->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(9931, learningRate, 0.0f, 0.0f, false)));

    const std::vector<uint64_t> xDims{batchSize, 4, embeddingDim};
    NetworkInput indicesIn(gpuPlacement, DataType::UINT32, std::vector<uint64_t>{batchSize, 4});
    NetworkInput xIn(gpuPlacement, DataType::FP32, xDims);
    GradientRivet gradientRivet;
    CountingPassthrough xBridge;
    CustomLayer custom(
        buildEmbeddingLookupExpression(gpuPlacement, paddingIndex, true), {"indices", "x"}, {"out"}, gpuPlacement, {table}, false);
    CountingPassthrough sink;

    indicesIn.connectToNextLayer(&custom, 0, 0);
    xIn.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&xBridge);
    xBridge.connectToNextLayer(&custom, 0, 1);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&indicesIn, &xIn, &gradientRivet, &xBridge, &custom, &sink});

    EXPECT_FALSE(table->getOptimizer()->getWeightsGradient().has_value())
        << "An embedding table's optimizer must not allocate a dense [vocabulary, dim] gradient.";

    Tensor indices_h = makeCpuUint32IndexTensor({batchSize, 4}, indices);
    Tensor x_h(cpuPlacement, TensorDescriptor(DataType::FP32, xDims));
    writeCpuTensor(x_h, x);
    indicesIn.forward(indices_h, false, batchSize);
    xIn.forward(x_h, false, batchSize);

    ASSERT_TRUE(sink.getErrorOutput().has_value());
    Tensor gradOut_h(cpuPlacement, TensorDescriptor(DataType::FP32, xDims));
    writeCpuTensor(gradOut_h, outputGradient);
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();

    sink.backward(sink.getErrorOutput(), batchSize);

    // The lookup's gradient rows are dOut * x; x's gradient is dOut * the looked-up row (zeros for the padding index).
    std::vector<float> lookupGradient(x.size());
    std::vector<float> expectedXGradient(x.size());
    for (uint64_t token = 0; token < indices.size(); ++token) {
        for (uint64_t d = 0; d < embeddingDim; ++d) {
            const uint64_t i = token * embeddingDim + d;
            lookupGradient[i] = outputGradient[i] * x[i];
            expectedXGradient[i] =
                indices[token] == paddingIndex.value() ? 0.0f : outputGradient[i] * initialTable[indices[token] * embeddingDim + d];
        }
    }

    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    Stream updateStream = custom.getGradientUpdateStream().value();
    Tensor table_h = copyTensorToCpu(table->getStorage().value(), updateStream);
    expectAllClose(readCpuTensor(table_h),
                   embeddingTableSgdReference(initialTable, indices, lookupGradient, embeddingDim, paddingIndex, learningRate, batchSize),
                   2e-5f,
                   2e-5f);
    EXPECT_FALSE(table->getOptimizer()->getWeightsGradient().has_value());

    ASSERT_EQ(custom.getErrorOutputs().size(), 2u);
    ASSERT_TRUE(custom.getErrorOutputs()[1].has_value());
    Tensor xGradient_h = copyTensorToCpu(custom.getErrorOutputs()[1].value(), custom.getStreams()[1]);
    expectAllClose(readCpuTensor(xGradient_h), expectedXGradient);

    cleanupLayers({&indicesIn, &xIn, &gradientRivet, &xBridge, &custom, &sink});
}


// ---- A CustomLayer compiles once (log 69). Its constructor marks every parameter as needing an expression recompile,
// and only forward() cleared that, by compiling the whole layer again: every layer with a parameter compiled at
// compile() and again on its first forward. compileImpl() now clears it. What that second compile did pick up, an error
// input replaced after compile, asks for a recompile itself.

TEST(CustomLayer, ALayerWithParametersDoesNotCompileAgainOnItsFirstForward) {
    const uint64_t batchSize = 2;
    const uint64_t features = 2;
    constexpr float learningRate = 0.25f;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    const std::vector<float> featureIn{1.0f, 2.0f, 3.0f, 4.0f};
    writeCpuTensor(featureIn_h, featureIn);

    const std::vector<float> initialScale{2.0f, 3.0f};
    auto scale = std::make_shared<FixedVectorParameter>("scale", initialScale, true);
    scale->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(9940, learningRate, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    SharedBackwardInspectableCustomLayer custom(buildSingleInputScaleExpression(gpuPlacement), {"x"}, {"out"}, gpuPlacement, {scale}, false);
    CountingPassthrough sink;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sink});

    ASSERT_EQ(custom.sharedBackwardBuilds().size(), 1u);
    ASSERT_EQ(custom.stampedSharedBackwardPlans().size(), 1u);

    input.forward(featureIn_h, false, batchSize);

    // One build and one stamped plan still: the first forward used to make a second of each.
    EXPECT_EQ(custom.sharedBackwardBuilds().size(), 1u);
    EXPECT_EQ(custom.stampedSharedBackwardPlans().size(), 1u);

    // And the plans compile() made are the ones that train: out = x * scale.
    Tensor gradOut_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOut_h, {1.0f, 1.0f, 1.0f, 1.0f});
    sink.getErrorOutput().value().copyFromAsync(gradOut_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();
    sink.backward(sink.getErrorOutput(), batchSize);

    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    Stream stream = custom.getGradientUpdateStream().value();
    Tensor scaleWeights_h = copyTensorToCpu(scale->getStorage().value(), stream);
    expectAllClose(readCpuTensor(scaleWeights_h), applySgdReferenceUpdate(initialScale, {4.0f, 6.0f}, learningRate, batchSize));
    Tensor inputGradient_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(inputGradient_h), {2.0f, 3.0f, 2.0f, 3.0f});

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sink});
}

// An error input pruned after compile (an inactive loss prunes its path when a batch is submitted) changes what the
// backward waits for and reads, so the next forward compiles again. Two outputs, out_a = x * scale_a and
// out_b = x * scale_b; out_b's gradient is pruned after compile, and the layer trains on out_a's alone.
TEST(CustomLayer, AnErrorInputPrunedAfterCompileRecompilesTheLayerOnTheNextForward) {
    const uint64_t batchSize = 2;
    const uint64_t features = 2;
    constexpr float learningRate = 0.25f;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    const std::vector<float> featureIn{1.0f, 2.0f, 3.0f, 4.0f};
    writeCpuTensor(featureIn_h, featureIn);

    const std::vector<float> initialScaleA{2.0f, 3.0f};
    const std::vector<float> initialScaleB{5.0f, 7.0f};
    auto scaleA = std::make_shared<FixedVectorParameter>("scale_a", initialScaleA, true);
    auto scaleB = std::make_shared<FixedVectorParameter>("scale_b", initialScaleB, true);
    scaleA->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(9941, learningRate, 0.0f, 0.0f, false)));
    scaleB->setOptimizer(std::static_pointer_cast<Optimizer>(std::make_shared<Sgd>(9942, learningRate, 0.0f, 0.0f, false)));

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    SharedBackwardInspectableCustomLayer custom(buildTwoOutputIndependentScaleSharedBackwardExpression(gpuPlacement),
                                                {"x"},
                                                {"out_a", "out_b"},
                                                gpuPlacement,
                                                {scaleA, scaleB},
                                                false);
    CountingPassthrough sinkA;
    CountingPassthrough sinkB;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sinkA, 0, 0);
    custom.connectToNextLayer(&sinkB, 1, 0);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sinkA, &sinkB});

    const size_t buildsAfterCompile = custom.sharedBackwardBuilds().size();
    ASSERT_GE(buildsAfterCompile, 1u);

    // Prune out_b's gradient, as an inactive loss does.
    ASSERT_TRUE(sinkB.getErrorOutput().has_value());
    custom.replaceErrorInput(sinkB.getErrorOutput(), std::nullopt);

    input.forward(featureIn_h, false, batchSize);
    EXPECT_EQ(custom.sharedBackwardBuilds().size(), 2 * buildsAfterCompile) << "the forward after the pruning compiles again";

    Tensor gradOutA_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOutA_h, {1.0f, 1.0f, 1.0f, 1.0f});
    sinkA.getErrorOutput().value().copyFromAsync(gradOutA_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();
    sinkA.backward(sinkA.getErrorOutput(), batchSize);

    // out_a alone trains: scale_a moves by its gradient, x gets dOutA * scale_a, and scale_b stays.
    ASSERT_TRUE(custom.getGradientUpdateStream().has_value());
    Stream stream = custom.getGradientUpdateStream().value();
    Tensor scaleA_h = copyTensorToCpu(scaleA->getStorage().value(), stream);
    expectAllClose(readCpuTensor(scaleA_h), applySgdReferenceUpdate(initialScaleA, {4.0f, 6.0f}, learningRate, batchSize));
    Tensor scaleB_h = copyTensorToCpu(scaleB->getStorage().value(), stream);
    expectAllClose(readCpuTensor(scaleB_h), initialScaleB);
    Tensor inputGradient_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(inputGradient_h), {2.0f, 3.0f, 2.0f, 3.0f});

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sinkA, &sinkB});
}

// A layer without parameters needs that recompile too (log 70). It never recompiled, so after one of its two outputs'
// gradients was pruned it kept waiting for both and never ran its backward: nothing went upstream.
DynamicExpression buildTwoOutputScaledExpression(const TensorPlacement& placement) {
    return DynamicExpression([placement](const DynamicExpression::TensorMap& inputs,
                                         const DynamicExpression::TensorMap& outputs,
                                         Stream& stream) -> DynamicExpressionBuild {
        (void)stream;
        const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
        const Outputs expressionOutputs = Expression::outputs(
            {{"out_a", x * Expression::constantScalar(2.0)}, {"out_b", x * Expression::constantScalar(3.0)}});
        return DynamicExpressionBuild{
            std::make_shared<FusedEquation>(FusedEquation::compile(expressionOutputs.physicalOutputs(), placement.getDeviceNum())),
            inputs,
            {},
            outputs,
            {}};
    });
}

TEST(CustomLayer, AParameterlessLayerRunsItsBackwardAfterOneOfItsErrorInputsIsPrunedAfterCompile) {
    const uint64_t batchSize = 2;
    const uint64_t features = 2;

    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});
    Tensor featureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(featureIn_h, {1.0f, 2.0f, 3.0f, 4.0f});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    GradientRivet gradientRivet;
    CountingPassthrough bridge;
    CustomLayer custom(buildTwoOutputScaledExpression(gpuPlacement), {"x"}, {"out_a", "out_b"}, gpuPlacement, {}, false);
    CountingPassthrough sinkA;
    CountingPassthrough sinkB;

    input.connectToNextLayer(&gradientRivet);
    gradientRivet.connectToNextLayer(&bridge);
    bridge.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sinkA, 0, 0);
    custom.connectToNextLayer(&sinkB, 1, 0);
    compileAndInitialize({&input, &gradientRivet, &bridge, &custom, &sinkA, &sinkB});

    // Prune out_b's gradient, as an inactive loss does.
    ASSERT_TRUE(sinkA.getErrorOutput().has_value());
    ASSERT_TRUE(sinkB.getErrorOutput().has_value());
    custom.replaceErrorInput(sinkB.getErrorOutput(), std::nullopt);

    input.forward(featureIn_h, false, batchSize);
    Tensor outA_h = copyTensorToCpu(sinkA.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(outA_h), {2.0f, 4.0f, 6.0f, 8.0f});

    Tensor gradOutA_h(cpuPlacement, descriptor);
    writeCpuTensor(gradOutA_h, {1.0f, -1.0f, 0.5f, 2.0f});
    sinkA.getErrorOutput().value().copyFromAsync(gradOutA_h, custom.getStreams()[0]);
    custom.getStreams()[0].synchronize();
    sinkA.backward(sinkA.getErrorOutput(), batchSize);

    // out_a's gradient is all the layer waits for now: its backward runs and x gets 2 * dOutA.
    ASSERT_EQ(bridge.backwardCalls, 1) << "the layer still waited for the pruned gradient";
    ASSERT_TRUE(custom.getErrorOutputs()[0].has_value());
    Tensor inputGradient_h = copyTensorToCpu(custom.getErrorOutputs()[0].value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(inputGradient_h), {2.0f, -2.0f, 1.0f, 4.0f});

    // And its next forward runs: it is no longer waiting on a backward that can't come.
    Tensor secondFeatureIn_h(cpuPlacement, descriptor);
    writeCpuTensor(secondFeatureIn_h, {-1.0f, 0.0f, 5.0f, 0.5f});
    input.forward(secondFeatureIn_h, false, batchSize);
    Tensor secondOutA_h = copyTensorToCpu(sinkA.getFeatureInput().value(), custom.getStreams()[0]);
    expectAllClose(readCpuTensor(secondOutA_h), {-2.0f, 0.0f, 10.0f, 1.0f});

    cleanupLayers({&input, &gradientRivet, &bridge, &custom, &sinkA, &sinkB});
}

// TrainableLayer had a `compiled` member of its own that hid Layer's and was never set, so the "before compile only"
// checks of its subclasses (CustomLayer's connections, replaceErrorOutput and declarePackedRowsInputs; Embedding's
// ragged connections) never fired (log 70). With the member gone they read Layer's flag.
TEST(CustomLayer, PackedRowsInputsCanOnlyBeDeclaredBeforeCompile) {
    const uint64_t batchSize = 2;
    const uint64_t features = 3;
    TensorDescriptor descriptor(DataType::FP32, {batchSize, features});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    CustomLayer custom(buildSingleInputSingleOutputExpression(gpuPlacement), gpuPlacement, {}, true);
    CountingPassthrough sink;

    input.connectToNextLayer(&custom);
    custom.connectToNextLayer(&sink);

    EXPECT_NO_THROW(custom.declarePackedRowsInputs(std::vector<PackedRowsInputPort>{}));
    compileAndInitialize({&input, &custom, &sink});
    EXPECT_ANY_THROW(custom.declarePackedRowsInputs(std::vector<PackedRowsInputPort>{}));

    cleanupLayers({&input, &custom, &sink});
}

}  // namespace
