// The dense-label categorical cross-entropy loss layer on logits (CategoricalCrossEntropyWithLogits): one loss a row,
// the gradient written by the forward launch of a training pass only, a partial batch's valid rows only, and the
// probabilities output written when connected.

#include "DeepLearning/Implementation/Layers/Loss/CategoricalCrossEntropyWithLogits.h"

#include "DeepLearning/Implementation/Layers/Layer.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"

#include "gtest/gtest.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace ThorImplementation;
using namespace std;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                     \
    do {                                                                                                          \
        int cudaDeviceCountForTest = 0;                                                                           \
        const cudaError_t cudaStatusForTest = cudaGetDeviceCount(&cudaDeviceCountForTest);                       \
        if (cudaStatusForTest != cudaSuccess || cudaDeviceCountForTest <= 0) {                                    \
            GTEST_SKIP() << "CUDA device is required for CategoricalCrossEntropyWithLogits execution tests.";   \
        }                                                                                                         \
    } while (false)

class Endpoint final : public Layer {
   public:
    void forward(optional<Tensor> input, bool validationPass, uint32_t batchSize = 0) override {
        (void)validationPass;
        lastForward = input;
        lastForwardBatchSize = batchSize;
    }

    void backward(optional<Tensor> error, uint32_t batchSize = 0) override {
        lastBackward = error;
        lastBackwardBatchSize = batchSize;
    }

    optional<Tensor> lastForward;
    optional<Tensor> lastBackward;
    uint32_t lastForwardBatchSize = 0;
    uint32_t lastBackwardBatchSize = 0;

   private:
    void infer(optional<Tensor>, optional<Tensor>, Stream) override {}
    void backProp(optional<Tensor>, optional<Tensor>, optional<Tensor>, Stream) override {}
};

void toGpu(const vector<float>& values, Tensor gpuTensor, Stream stream) {
    Tensor cpuTensor(TensorPlacement(TensorPlacement::MemDevices::CPU), gpuTensor.getDescriptor());
    ASSERT_EQ(cpuTensor.getTotalNumElements(), values.size());
    copy(values.begin(), values.end(), static_cast<float*>(cpuTensor.getMemPtr()));
    gpuTensor.copyFromAsync(cpuTensor, stream);
    stream.synchronize();
}

vector<float> fromGpu(const Tensor& gpuTensor, Stream stream) {
    Tensor cpuTensor(TensorPlacement(TensorPlacement::MemDevices::CPU), gpuTensor.getDescriptor());
    cpuTensor.copyFromAsync(gpuTensor, stream);
    stream.synchronize();
    vector<float> result(cpuTensor.getTotalNumElements());
    copy(static_cast<float*>(cpuTensor.getMemPtr()), static_cast<float*>(cpuTensor.getMemPtr()) + result.size(), result.begin());
    return result;
}

constexpr float kLossSentinel = -77.0f;
constexpr float kGradientSentinel = -55.0f;

struct Pass {
    vector<float> loss;           // [batch x tokens]
    vector<float> gradient;       // [batch x tokens x classes], the error output after the pass
    vector<float> probabilities;  // with probabilities connected
    bool backwardCalled = false;
    uint32_t forwardBatchSize = 0;
    uint32_t backwardBatchSize = 0;
    bool probabilitiesForwarded = false;
    uint32_t probabilitiesForwardBatchSize = 0;
};

// One pass of a [batch, tokens, classes] FP32 layer whose outputs start as sentinels.
Pass runPass(const vector<float>& logitsHost,
             const vector<float>& labelsHost,
             uint32_t batch,
             uint32_t tokens,
             uint32_t classes,
             bool validationPass,
             uint32_t validExamples,
             optional<float> lossWeight,
             bool connectProbabilities) {
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream predictionsStream(0);
    Stream labelsStream(0);
    Tensor predictions(gpu, TensorDescriptor(DataType::FP32, {batch, tokens, classes}));
    Tensor labels(gpu, TensorDescriptor(DataType::FP32, {batch, tokens, classes}));
    toGpu(logitsHost, predictions, predictionsStream);
    toGpu(labelsHost, labels, labelsStream);

    CategoricalCrossEntropyWithLogits loss(DataType::FP32, lossWeight);
    Endpoint predictionsSource;
    Endpoint labelsSource;
    Endpoint lossSink;
    Endpoint probabilitiesSink;
    EXPECT_TRUE(
        loss.connectToPreviousLayer(&predictionsSource, predictions, predictionsStream, true, static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD))
            .has_value());
    EXPECT_FALSE(loss.connectToPreviousLayer(&labelsSource, labels, labelsStream, false, static_cast<int>(Loss::ConnectionType::LABELS)).has_value());
    loss.connectToNextLayer(&lossSink);
    if (connectProbabilities) loss.connectToNextLayer(&probabilitiesSink, Loss::PROBABILITIES_OUTPUT_CONNECTION_TYPE);
    EXPECT_EQ(loss.getProbabilitiesOutput().has_value(), connectProbabilities);
    loss.compile();
    loss.initialize();
    EXPECT_EQ(loss.getFeatureOutput().value().getDimensions(), (vector<uint64_t>{batch, tokens}));

    const size_t rows = static_cast<size_t>(batch) * tokens;
    toGpu(vector<float>(rows, kLossSentinel), loss.getFeatureOutput().value(), predictionsStream);
    toGpu(vector<float>(rows * classes, kGradientSentinel), loss.getErrorOutput().value(), predictionsStream);
    if (connectProbabilities) toGpu(vector<float>(rows * classes, kGradientSentinel), loss.getProbabilitiesOutput().value(), predictionsStream);

    loss.forward(labels, validationPass, validExamples);
    loss.forward(predictions, validationPass, validExamples);
    Stream::deviceSynchronize(0);

    Pass pass;
    pass.loss = fromGpu(loss.getFeatureOutput().value(), predictionsStream);
    pass.gradient = fromGpu(loss.getErrorOutput().value(), predictionsStream);
    pass.backwardCalled = predictionsSource.lastBackward.has_value();
    pass.forwardBatchSize = lossSink.lastForwardBatchSize;
    pass.backwardBatchSize = predictionsSource.lastBackwardBatchSize;
    if (connectProbabilities) {
        pass.probabilities = fromGpu(loss.getProbabilitiesOutput().value(), predictionsStream);
        pass.probabilitiesForwarded =
            probabilitiesSink.lastForward.has_value() && probabilitiesSink.lastForward.value() == loss.getProbabilitiesOutput().value();
        pass.probabilitiesForwardBatchSize = probabilitiesSink.lastForwardBatchSize;
    }
    loss.cleanup();
    return pass;
}

// Logits of every row; labels smoothed toward one class a row (rows summing to 1), one row with half the mass and
// one with none.
void makeCase(uint32_t rows, uint32_t classes, vector<float>& logits, vector<float>& labels) {
    logits.assign(static_cast<size_t>(rows) * classes, 0.0f);
    labels.assign(static_cast<size_t>(rows) * classes, 0.0f);
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t target = (row * 11 + 4) % classes;
        for (uint32_t c = 0; c < classes; ++c) {
            logits[static_cast<size_t>(row) * classes + c] = 0.21f * static_cast<float>(row) - 0.33f * static_cast<float>((c * 7) % 13) + 0.15f;
            labels[static_cast<size_t>(row) * classes + c] = (c == target ? 0.9f : 0.0f) + 0.1f / static_cast<float>(classes);
        }
        if (row == 2) {
            for (uint32_t c = 0; c < classes; ++c) labels[static_cast<size_t>(row) * classes + c] *= 0.5f;
        }
        if (row == 3) {
            for (uint32_t c = 0; c < classes; ++c) labels[static_cast<size_t>(row) * classes + c] = 0.0f;
        }
    }
}

// Rows [0, endRow) against the reference in double: loss (-sum y log softmax) x weight, and with checkGradient the
// gradient (softmax x sum y - y) x weight; with probabilities, softmax.
void expectRowsMatchReference(const Pass& pass,
                              const vector<float>& logits,
                              const vector<float>& labels,
                              uint32_t endRow,
                              uint32_t classes,
                              float weight,
                              bool checkGradient,
                              bool checkProbabilities) {
    for (uint32_t row = 0; row < endRow; ++row) {
        const size_t offset = static_cast<size_t>(row) * classes;
        double rowMax = -numeric_limits<double>::infinity();
        for (uint32_t c = 0; c < classes; ++c) rowMax = max(rowMax, static_cast<double>(logits[offset + c]));
        double sum = 0.0, mass = 0.0;
        for (uint32_t c = 0; c < classes; ++c) {
            sum += exp(static_cast<double>(logits[offset + c]) - rowMax);
            mass += labels[offset + c];
        }
        double wantLoss = 0.0;
        for (uint32_t c = 0; c < classes; ++c)
            wantLoss -= labels[offset + c] * (static_cast<double>(logits[offset + c]) - rowMax - log(sum));
        EXPECT_NEAR(pass.loss[row], wantLoss * weight, 2.0e-5 * (1.0 + abs(wantLoss))) << "row " << row;
        for (uint32_t c = 0; c < classes; ++c) {
            const double softmax = exp(static_cast<double>(logits[offset + c]) - rowMax) / sum;
            if (checkGradient)
                EXPECT_NEAR(pass.gradient[offset + c], (softmax * mass - labels[offset + c]) * weight, 2.0e-6) << "row " << row << " class " << c;
            if (checkProbabilities)
                EXPECT_NEAR(pass.probabilities[offset + c], softmax, 2.0e-6) << "row " << row << " class " << c;
        }
    }
}

}  // namespace

TEST(CategoricalCrossEntropyWithLogits, TrainingPassWritesTheLossAndGradient) {
    REQUIRE_CUDA_DEVICE();
    constexpr uint32_t batch = 4, tokens = 3, classes = 37;
    vector<float> logits, labels;
    makeCase(batch * tokens, classes, logits, labels);
    const Pass pass = runPass(logits, labels, batch, tokens, classes, false, 0, 0.5f, false);
    EXPECT_TRUE(pass.backwardCalled);
    EXPECT_EQ(pass.forwardBatchSize, batch);
    EXPECT_EQ(pass.backwardBatchSize, batch);
    expectRowsMatchReference(pass, logits, labels, batch * tokens, classes, 0.5f, true, false);
    // The row without label mass: loss 0, gradient 0.
    EXPECT_EQ(pass.loss[3], 0.0f);
    for (uint32_t c = 0; c < classes; ++c) EXPECT_EQ(pass.gradient[3 * classes + c], 0.0f) << c;
}

// A validation pass has no backward pass, so nothing reads dL/dlogits: the layer must not write it.
TEST(CategoricalCrossEntropyWithLogits, ValidationPassComputesTheLossAndWritesNoGradient) {
    REQUIRE_CUDA_DEVICE();
    constexpr uint32_t batch = 4, tokens = 3, classes = 37;
    vector<float> logits, labels;
    makeCase(batch * tokens, classes, logits, labels);
    const Pass training = runPass(logits, labels, batch, tokens, classes, false, 0, nullopt, false);
    const Pass validation = runPass(logits, labels, batch, tokens, classes, true, 0, nullopt, false);
    EXPECT_FALSE(validation.backwardCalled);
    EXPECT_EQ(validation.forwardBatchSize, batch);
    expectRowsMatchReference(validation, logits, labels, batch * tokens, classes, 1.0f, false, false);
    for (uint32_t row = 0; row < batch * tokens; ++row) EXPECT_FLOAT_EQ(validation.loss[row], training.loss[row]) << "row " << row;
    for (size_t i = 0; i < validation.gradient.size(); ++i)
        ASSERT_EQ(validation.gradient[i], kGradientSentinel) << "gradient element " << i << " written in a validation pass";
}

// A partial batch: only the valid examples' rows are computed (the others hold NaN logits); the loss and gradient of
// the rest of the physical batch are zero.
TEST(CategoricalCrossEntropyWithLogits, PartialBatchComputesItsValidExamplesAndZeroesTheRest) {
    REQUIRE_CUDA_DEVICE();
    constexpr uint32_t batch = 6, validExamples = 4, tokens = 3, classes = 37;
    constexpr uint32_t rows = batch * tokens, validRows = validExamples * tokens;
    vector<float> logits, labels;
    makeCase(rows, classes, logits, labels);
    for (size_t i = static_cast<size_t>(validRows) * classes; i < logits.size(); ++i) logits[i] = numeric_limits<float>::quiet_NaN();
    const Pass training = runPass(logits, labels, batch, tokens, classes, false, validExamples, nullopt, false);
    EXPECT_TRUE(training.backwardCalled);
    EXPECT_EQ(training.forwardBatchSize, validExamples);
    EXPECT_EQ(training.backwardBatchSize, validExamples);
    expectRowsMatchReference(training, logits, labels, validRows, classes, 1.0f, true, false);
    for (uint32_t row = validRows; row < rows; ++row) {
        EXPECT_EQ(training.loss[row], 0.0f) << "row " << row;
        for (uint32_t c = 0; c < classes; ++c) EXPECT_EQ(training.gradient[static_cast<size_t>(row) * classes + c], 0.0f) << "row " << row;
    }
}

// The probabilities output: written, when connected, in training and validation passes alike; a partial batch's tail
// is zero; the consumer gets the tensor with the batch's valid example count. Unconnected, it does not exist.
TEST(CategoricalCrossEntropyWithLogits, ProbabilitiesOutputIsWrittenWhenConnected) {
    REQUIRE_CUDA_DEVICE();
    constexpr uint32_t batch = 5, validExamples = 3, tokens = 2, classes = 41;
    constexpr uint32_t rows = batch * tokens, validRows = validExamples * tokens;
    vector<float> logits, labels;
    makeCase(rows, classes, logits, labels);
    for (size_t i = static_cast<size_t>(validRows) * classes; i < logits.size(); ++i) logits[i] = numeric_limits<float>::quiet_NaN();
    for (const bool validationPass : {false, true}) {
        const Pass with = runPass(logits, labels, batch, tokens, classes, validationPass, validExamples, 2.0f, true);
        EXPECT_TRUE(with.probabilitiesForwarded) << validationPass;
        EXPECT_EQ(with.probabilitiesForwardBatchSize, validExamples) << validationPass;
        expectRowsMatchReference(with, logits, labels, validRows, classes, 2.0f, !validationPass, true);
        for (size_t i = static_cast<size_t>(validRows) * classes; i < with.probabilities.size(); ++i)
            ASSERT_EQ(with.probabilities[i], 0.0f) << "tail element " << i;
        if (validationPass) {
            for (size_t i = 0; i < with.gradient.size(); ++i) ASSERT_EQ(with.gradient[i], kGradientSentinel) << i;
        }
    }
}

TEST(CategoricalCrossEntropyWithLogits, RejectsLabelsOfAnotherTypeOrShape) {
    REQUIRE_CUDA_DEVICE();
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    for (const int which : {0, 1}) {
        Stream predictionsStream(0);
        Stream labelsStream(0);
        Tensor predictions(gpu, TensorDescriptor(DataType::FP32, {4, 10}));
        Tensor labels = which == 0 ? Tensor(gpu, TensorDescriptor(DataType::FP16, {4, 10})) : Tensor(gpu, TensorDescriptor(DataType::FP32, {4, 1}));
        CategoricalCrossEntropyWithLogits loss(DataType::FP32);
        Endpoint predictionsSource;
        Endpoint labelsSource;
        Endpoint lossSink;
        loss.connectToPreviousLayer(&predictionsSource, predictions, predictionsStream, true, static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD));
        loss.connectToPreviousLayer(&labelsSource, labels, labelsStream, false, static_cast<int>(Loss::ConnectionType::LABELS));
        loss.connectToNextLayer(&lossSink);
        SCOPED_TRACE(which == 0 ? "FP16 labels with FP32 logits" : "labels [4, 1]");
        EXPECT_THROW(loss.compile(), std::invalid_argument);
    }
}

// Ragged: packed [capacity, classes] logits and labels on a partition whose active count arrives as an input. The launch
// covers the active tokens (5, past the 3 examples: no example tail is masked), from the published host count; with
// none published, from the device count. With the publication the device count is set to the whole capacity, so a
// launch that read it would write the poisoned rows; without one it is this batch's count and must cap the launch.
TEST(CategoricalCrossEntropyWithLogits, RaggedLaunchCoversTheActiveTokens) {
    REQUIRE_CUDA_DEVICE();
    constexpr uint32_t logicalBatchSize = 3;
    constexpr uint32_t capacity = 8;
    constexpr uint32_t activeRows = 5;
    constexpr uint32_t classes = 4;
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    for (const bool published : {true, false}) {
        for (const DataType countType : {DataType::UINT32, DataType::UINT64}) {
            SCOPED_TRACE(string(published ? "published" : "device count") + (countType == DataType::UINT64 ? " uint64" : " uint32"));
            Stream predictionsStream(0);
            Stream labelsStream(0);
            Stream activeCountStream(0);
            Tensor predictions(gpu, TensorDescriptor(DataType::FP32, {capacity, classes}));
            Tensor labels(gpu, TensorDescriptor(DataType::FP32, {capacity, classes}));
            Tensor activeCount(gpu, TensorDescriptor(countType, {1}));

            vector<float> logits, targets;
            makeCase(activeRows, classes, logits, targets);
            logits.resize(static_cast<size_t>(capacity) * classes, numeric_limits<float>::quiet_NaN());
            targets.resize(static_cast<size_t>(capacity) * classes, numeric_limits<float>::quiet_NaN());
            toGpu(logits, predictions, predictionsStream);
            toGpu(targets, labels, labelsStream);
            {
                Tensor cpuCount(TensorPlacement(TensorPlacement::MemDevices::CPU), activeCount.getDescriptor());
                const uint64_t deviceCount = published ? capacity : activeRows;
                if (countType == DataType::UINT32)
                    *static_cast<uint32_t*>(cpuCount.getMemPtr()) = static_cast<uint32_t>(deviceCount);
                else
                    *static_cast<uint64_t*>(cpuCount.getMemPtr()) = deviceCount;
                activeCount.copyFromAsync(cpuCount, activeCountStream);
                activeCountStream.synchronize();
            }

            CategoricalCrossEntropyWithLogits loss(DataType::FP32, nullopt, logicalBatchSize);
            Endpoint predictionsSource;
            Endpoint labelsSource;
            Endpoint activeCountSource;
            Endpoint lossSink;
            Endpoint probabilitiesSink;
            ASSERT_TRUE(loss.connectToPreviousLayer(&predictionsSource, predictions, predictionsStream, true,
                                                    static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD))
                            .has_value());
            ASSERT_FALSE(
                loss.connectToPreviousLayer(&labelsSource, labels, labelsStream, false, static_cast<int>(Loss::ConnectionType::LABELS))
                    .has_value());
            ASSERT_FALSE(loss.connectToPreviousLayer(&activeCountSource, activeCount, activeCountStream, false,
                                                     CategoricalCrossEntropyWithLogits::ACTIVE_COUNT_CONNECTION_TYPE)
                             .has_value());
            loss.connectToNextLayer(&lossSink);
            loss.connectToNextLayer(&probabilitiesSink, Loss::PROBABILITIES_OUTPUT_CONNECTION_TYPE);
            loss.compile();
            EXPECT_EQ(loss.getFeatureOutput().value().getDimensions(), vector<uint64_t>{capacity});
            if (published) {
                RowPartitionRuntime::publishHostState(activeCount, RowPartitionDescriptor(logicalBatchSize, capacity, countType),
                                                      activeCount.getTensorId(), {0, 2, 2, activeRows});
                // Bytes a row: logits 16, labels 16, loss 4, probabilities 16; the gradient 16 (counted in backward).
                EXPECT_EQ(loss.logicalByteCountForward(0), 5u * 52u);
                EXPECT_EQ(loss.logicalByteCountBackward(0), 5u * 48u);
                EXPECT_EQ(loss.logicalByteCountForward(2), 2u * 52u);  // the first two examples: 2 tokens
                EXPECT_EQ(loss.logicalByteCountBackward(2), 2u * 48u);
            } else {
                EXPECT_EQ(loss.logicalByteCountForward(0), 0u);  // no host partition to count from
            }
            loss.initialize();
            const size_t elements = static_cast<size_t>(capacity) * classes;
            toGpu(vector<float>(capacity, kLossSentinel), loss.getFeatureOutput().value(), predictionsStream);
            toGpu(vector<float>(elements, kGradientSentinel), loss.getErrorOutput().value(), predictionsStream);
            toGpu(vector<float>(elements, kGradientSentinel), loss.getProbabilitiesOutput().value(), predictionsStream);

            loss.forward(labels, false, logicalBatchSize);
            loss.forward(activeCount, false, logicalBatchSize);
            loss.forward(predictions, false, logicalBatchSize);
            Stream::deviceSynchronize(0);

            Pass pass;
            pass.loss = fromGpu(loss.getFeatureOutput().value(), predictionsStream);
            pass.gradient = fromGpu(loss.getErrorOutput().value(), predictionsStream);
            pass.probabilities = fromGpu(loss.getProbabilitiesOutput().value(), predictionsStream);
            EXPECT_EQ(lossSink.lastForwardBatchSize, logicalBatchSize);
            ASSERT_TRUE(predictionsSource.lastBackward.has_value());
            EXPECT_EQ(predictionsSource.lastBackwardBatchSize, logicalBatchSize);
            EXPECT_TRUE(probabilitiesSink.lastForward.has_value());
            expectRowsMatchReference(pass, logits, targets, activeRows, classes, 1.0f, true, true);
            for (uint32_t row = activeRows; row < capacity; ++row) {
                EXPECT_EQ(pass.loss[row], kLossSentinel) << "row " << row;
                for (uint32_t c = 0; c < classes; ++c) {
                    EXPECT_EQ(pass.gradient[static_cast<size_t>(row) * classes + c], kGradientSentinel) << "row " << row;
                    EXPECT_EQ(pass.probabilities[static_cast<size_t>(row) * classes + c], kGradientSentinel) << "row " << row;
                }
            }
            loss.cleanup();
        }
    }
}
