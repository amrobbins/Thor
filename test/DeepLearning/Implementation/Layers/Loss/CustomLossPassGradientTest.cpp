#include "test/DeepLearning/Implementation/Layers/LayerTestHelper.h"
#include "test/DeepLearning/Implementation/Layers/NoOpLayer.h"

#include "DeepLearning/Implementation/Layers/Loss/CustomLoss.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Implementation/Layers/Utility/Stub.h"
#include "Utilities/Expression/Expression.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

using namespace std;
using namespace ThorImplementation;

namespace {

// loss = (predictions - labels)^2, the gradient by autodiff: what the public MSE builds.
DynamicExpression squaredErrorExpression() {
    Expression predictions = Expression::input("predictions", DataType::FP32, DataType::FP32);
    Expression labels = Expression::input("labels", DataType::FP32, DataType::FP32);
    Expression diff = predictions - labels;
    return DynamicExpression::fromExpressionDefinition(ExpressionDefinition::fromOutputs(
        Expression::outputs({{"loss", (diff * diff).withOutputDType(DataType::FP32)}})));
}

// A squared-error CustomLoss with a view of which plans it stamped.
class InspectableSquaredErrorLoss : public CustomLoss {
   public:
    InspectableSquaredErrorLoss() : CustomLoss(squaredErrorExpression(), std::nullopt) {}
    bool lossAndGradientInOneLaunch() const { return lossAndGradientStamped != nullptr; }
    bool separateGradientPlan() const { return gradientStamped != nullptr; }
    bool lossPlan() const { return lossStamped != nullptr; }
};

constexpr float kSentinel = 12345.0f;

struct MseNetwork {
    vector<shared_ptr<Layer>> layers;
    shared_ptr<NetworkInput> predictionsInput;
    shared_ptr<NetworkInput> labelsInput;
    shared_ptr<InspectableSquaredErrorLoss> loss;
    shared_ptr<NetworkOutput> lossOutput;
};

// predictions -> NoOpLayer -> squared-error loss (FP32 throughout). The NoOpLayer is not a CustomLayer, so the loss computes its own
// gradient rather than fusing it into the layer that produced the predictions.
// Where not `reported`, the raw loss goes to a Stub, as LossShape::NONE has it.
MseNetwork buildMseNetwork(const Tensor& predictionsGpu, const Tensor& labelsGpu, bool reported = true) {
    const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    MseNetwork net;
    net.predictionsInput = make_shared<NetworkInput>(predictionsGpu);
    shared_ptr<NoOpLayer> noOpLayer = make_shared<NoOpLayer>();
    net.labelsInput = make_shared<NetworkInput>(labelsGpu);
    net.loss = make_shared<InspectableSquaredErrorLoss>();
    shared_ptr<Layer> reader;
    if (reported)
        reader = net.lossOutput = make_shared<NetworkOutput>(gpuPlacement);
    else
        reader = make_shared<Stub>();
    net.layers = {net.predictionsInput, noOpLayer, net.labelsInput, net.loss, reader};

    LayerTestHelper::connectTwoLayers(net.predictionsInput, noOpLayer);
    LayerTestHelper::connectTwoLayers(noOpLayer, net.loss, 0, (int)Loss::ConnectionType::FORWARD_BACKWARD);
    LayerTestHelper::connectTwoLayers(net.labelsInput, net.loss, 0, (int)Loss::ConnectionType::LABELS);
    LayerTestHelper::connectTwoLayers(net.loss, reader, 0);
    LayerTestHelper::initializeNetwork(net.layers);
    return net;
}

vector<float> download(const Tensor& gpu) {
    const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    Tensor cpu = gpu.clone(cpuPlacement);
    Stream stream = Stream::getNextDownloadStream(0);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const float* values = cpu.getMemPtr<float>();
    return vector<float>(values, values + cpu.getTotalNumElements());
}

}  // namespace

// The prediction gradient is written only in a training pass of an active loss, by the same launch as the loss.
TEST(CustomLossPassGradient, GradientOnlyInTrainingPassesOfAnActiveLoss) {
    const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    const vector<uint64_t> dimensions = {37, 19};

    Tensor predictionsCpu(cpuPlacement, TensorDescriptor(DataType::FP32, dimensions));
    Tensor labelsCpu(cpuPlacement, TensorDescriptor(DataType::FP32, dimensions));
    mt19937 rng(1803);
    uniform_real_distribution<float> uniform(-2.0f, 2.0f);
    const uint64_t n = predictionsCpu.getTotalNumElements();
    vector<float> expectedLoss(n);
    vector<float> expectedGradient(n);
    for (uint64_t i = 0; i < n; ++i) {
        const float p = uniform(rng);
        const float l = uniform(rng);
        predictionsCpu.getMemPtr<float>()[i] = p;
        labelsCpu.getMemPtr<float>()[i] = l;
        const float diff = p - l;
        expectedLoss[i] = diff * diff;
        expectedGradient[i] = diff * (2.0f * Loss::getLossScalingFactor());
    }

    MseNetwork net = buildMseNetwork(predictionsCpu.clone(gpuPlacement), labelsCpu.clone(gpuPlacement));
    ASSERT_TRUE(net.loss->lossAndGradientInOneLaunch());
    ASSERT_FALSE(net.loss->separateGradientPlan());
    // Not fused into the producer: this loss writes the gradient, so a partial batch's gradient tail is zeroed.
    ASSERT_FALSE(net.loss->isGradientFusedIntoDrivingLayer());
    ASSERT_TRUE(net.loss->predictionGradientTailNeedsZeroing());
    ASSERT_TRUE(net.loss->getErrorOutput().has_value());
    Tensor gradient = net.loss->getErrorOutput().value();
    Tensor rawLoss = net.lossOutput->getFeatureOutput().value();

    auto runBatch = [&](bool validationPass) {
        Stream lossStream = net.loss->getStream();
        gradient.fill(kSentinel, lossStream);
        rawLoss.fill(kSentinel, lossStream);
        lossStream.synchronize();
        net.predictionsInput->forward(predictionsCpu, validationPass);
        net.labelsInput->forward(labelsCpu, validationPass);
        Stream::deviceSynchronize(0);
    };
    auto expectLoss = [&](const char* what) {
        const vector<float> loss = download(rawLoss);
        for (uint64_t i = 0; i < n; ++i)
            ASSERT_EQ(loss[i], expectedLoss[i]) << what << " loss element " << i;
    };
    auto expectGradient = [&](const vector<float>& expected, const char* what) {
        const vector<float> values = download(gradient);
        for (uint64_t i = 0; i < n; ++i)
            ASSERT_EQ(values[i], expected[i]) << what << " gradient element " << i;
    };
    const vector<float> untouched(n, kSentinel);

    runBatch(/*validationPass=*/true);
    expectLoss("validation");
    expectGradient(untouched, "validation");

    runBatch(/*validationPass=*/false);
    expectLoss("training");
    expectGradient(expectedGradient, "training");

    // Validation again after training: still no gradient write.
    runBatch(/*validationPass=*/true);
    expectLoss("second validation");
    expectGradient(untouched, "second validation");

    // An inactive loss has no backward pass to read a gradient.
    net.loss->setTrainingActive(false);
    runBatch(/*validationPass=*/false);
    expectLoss("inactive training");
    expectGradient(untouched, "inactive training");

    LayerTestHelper::tearDownNetwork(net.layers);
}

// Nothing reads the raw loss: no pass writes it, and a training pass of an active loss writes the gradient.
TEST(CustomLossPassGradient, ALossThatNothingReadsIsNotMade) {
    const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    const vector<uint64_t> dimensions = {37, 19};
    Tensor predictionsCpu(cpuPlacement, TensorDescriptor(DataType::FP32, dimensions));
    Tensor labelsCpu(cpuPlacement, TensorDescriptor(DataType::FP32, dimensions));
    const uint64_t n = predictionsCpu.getTotalNumElements();
    vector<float> expected(n);
    for (uint64_t i = 0; i < n; ++i) {
        const float p = static_cast<float>(i % 29) * 0.125f - 1.5f, l = static_cast<float>(i % 31) * 0.0625f - 1.0f;
        predictionsCpu.getMemPtr<float>()[i] = p;
        labelsCpu.getMemPtr<float>()[i] = l;
        expected[i] = (p - l) * (2.0f * Loss::getLossScalingFactor());
    }

    MseNetwork net = buildMseNetwork(predictionsCpu.clone(gpuPlacement), labelsCpu.clone(gpuPlacement), /*reported=*/false);
    ASSERT_FALSE(net.loss->rawLossIsRead());
    ASSERT_FALSE(net.loss->lossPlan());
    ASSERT_FALSE(net.loss->lossAndGradientInOneLaunch());
    ASSERT_TRUE(net.loss->separateGradientPlan());
    Tensor gradient = net.loss->getErrorOutput().value();
    Tensor rawLoss = net.loss->getFeatureOutput().value();
    const vector<float> untouched(n, kSentinel);
    const auto runBatch = [&](bool validationPass, const vector<float>& expectedGradient, const char* what) {
        SCOPED_TRACE(what);
        Stream lossStream = net.loss->getStream();
        gradient.fill(kSentinel, lossStream);
        rawLoss.fill(kSentinel, lossStream);
        lossStream.synchronize();
        net.predictionsInput->forward(predictionsCpu, validationPass);
        net.labelsInput->forward(labelsCpu, validationPass);
        Stream::deviceSynchronize(0);
        EXPECT_TRUE(download(rawLoss) == untouched);
        EXPECT_TRUE(download(gradient) == expectedGradient);
    };
    runBatch(/*validationPass=*/true, untouched, "validation");
    runBatch(/*validationPass=*/false, expected, "training");
    net.loss->setTrainingActive(false);
    runBatch(/*validationPass=*/false, untouched, "inactive training");

    LayerTestHelper::tearDownNetwork(net.layers);
}
