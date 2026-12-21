#include "test/DeepLearning/Implementation/Layers/LayerTestHelper.h"
#include "test/DeepLearning/Implementation/Layers/NoOpLayer.h"

#include "DeepLearning/Implementation/Layers/Loss/BoxIouLossExpression.h"
#include "DeepLearning/Implementation/Layers/Loss/CustomLoss.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

using namespace std;
using namespace ThorImplementation;

namespace {

constexpr float kSentinel = 12345.0f;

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

// A partial batch's inactive boxes come out as zero loss and zero gradient (the CustomLoss the IoU losses stamp, and the
// Loss tail zeroing); the valid boxes come out exactly as in a full batch of the same data and pass type.
TEST(BoxIouLossPartialBatch, InactiveBoxesAreZeroAndValidBoxesMatchAFullBatch) {
    const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    constexpr uint32_t batch = 9;
    constexpr uint32_t boxesPerExample = 3;
    constexpr uint32_t validExamples = 5;
    const vector<uint64_t> dimensions = {batch, boxesPerExample, 4};

    Tensor predictionsCpu(cpuPlacement, TensorDescriptor(DataType::FP32, dimensions));
    Tensor labelsCpu(cpuPlacement, TensorDescriptor(DataType::FP32, dimensions));
    mt19937 rng(1805);
    uniform_real_distribution<float> corner(0.0f, 10.0f);
    uniform_real_distribution<float> extent(0.5f, 5.0f);
    for (Tensor* boxes : {&predictionsCpu, &labelsCpu}) {
        float* values = boxes->getMemPtr<float>();
        for (uint32_t box = 0; box < batch * boxesPerExample; ++box) {
            const float x1 = corner(rng);
            const float y1 = corner(rng);
            values[4 * box + 0] = x1;
            values[4 * box + 1] = y1;
            values[4 * box + 2] = x1 + extent(rng);
            values[4 * box + 3] = y1 + extent(rng);
        }
    }

    for (BoxIouExpressionKind kind :
         {BoxIouExpressionKind::IOU, BoxIouExpressionKind::GIOU, BoxIouExpressionKind::DIOU, BoxIouExpressionKind::CIOU}) {
        auto predictionsInput = make_shared<NetworkInput>(predictionsCpu.clone(gpuPlacement));
        auto noOpLayer = make_shared<NoOpLayer>();
        auto labelsInput = make_shared<NetworkInput>(labelsCpu.clone(gpuPlacement));
        // What the API IoU losses stamp.
        auto loss = make_shared<CustomLoss>(boxIouLossExpression(kind, 1.0e-7f), std::nullopt);
        auto lossOutput = make_shared<NetworkOutput>(gpuPlacement);
        vector<shared_ptr<Layer>> layers = {predictionsInput, noOpLayer, labelsInput, loss, lossOutput};
        LayerTestHelper::connectTwoLayers(predictionsInput, noOpLayer);
        LayerTestHelper::connectTwoLayers(noOpLayer, loss, 0, (int)Loss::ConnectionType::FORWARD_BACKWARD);
        LayerTestHelper::connectTwoLayers(labelsInput, loss, 0, (int)Loss::ConnectionType::LABELS);
        LayerTestHelper::connectTwoLayers(loss, lossOutput, 0);
        LayerTestHelper::initializeNetwork(layers);

        ASSERT_TRUE(loss->getErrorOutput().has_value());
        Tensor gradient = loss->getErrorOutput().value();
        Tensor rawLoss = lossOutput->getFeatureOutput().value();
        auto runBatch = [&](bool validationPass, uint32_t validExampleCount) {
            Stream lossStream = loss->getStream();
            gradient.fill(kSentinel, lossStream);
            rawLoss.fill(kSentinel, lossStream);
            lossStream.synchronize();
            predictionsInput->forward(predictionsCpu, validationPass, validExampleCount);
            labelsInput->forward(labelsCpu, validationPass, validExampleCount);
            Stream::deviceSynchronize(0);
        };

        // Full-batch references, one per pass type: without a gradient the loss runs as a plan of its own,
        // which can differ from the training path's loss in the last bit.
        runBatch(/*validationPass=*/false, batch);
        const vector<float> fullTrainingLoss = download(rawLoss);
        const vector<float> fullGradient = download(gradient);
        runBatch(/*validationPass=*/true, batch);
        const vector<float> fullValidationLoss = download(rawLoss);

        const uint64_t validBoxes = uint64_t{validExamples} * boxesPerExample;
        for (bool validationPass : {false, true}) {
            const vector<float>& fullLoss = validationPass ? fullValidationLoss : fullTrainingLoss;
            runBatch(validationPass, validExamples);
            const vector<float> partialLoss = download(rawLoss);
            for (uint64_t box = 0; box < partialLoss.size(); ++box) {
                const float expected = box < validBoxes ? fullLoss[box] : 0.0f;
                ASSERT_EQ(partialLoss[box], expected)
                    << "kind " << static_cast<int>(kind) << " validation " << validationPass << " loss box " << box;
            }
            const vector<float> partialGradient = download(gradient);
            for (uint64_t i = 0; i < partialGradient.size(); ++i) {
                // Validation computes no gradient: the tensor keeps the sentinel.
                const float expected = validationPass ? kSentinel : (i / 4 < validBoxes ? fullGradient[i] : 0.0f);
                ASSERT_EQ(partialGradient[i], expected)
                    << "kind " << static_cast<int>(kind) << " validation " << validationPass << " gradient element " << i;
            }
        }

        LayerTestHelper::tearDownNetwork(layers);
    }
}
