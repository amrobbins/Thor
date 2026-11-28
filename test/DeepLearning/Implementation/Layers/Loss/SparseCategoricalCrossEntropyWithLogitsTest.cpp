#include "DeepLearning/Implementation/Layers/Loss/SparseCategoricalCrossEntropyWithLogits.h"

#include "DeepLearning/Implementation/Layers/Layer.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"

#include "gtest/gtest.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

using namespace ThorImplementation;
using namespace std;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                          \
    do {                                                                                                               \
        int cudaDeviceCountForTest = 0;                                                                                \
        const cudaError_t cudaStatusForTest = cudaGetDeviceCount(&cudaDeviceCountForTest);                            \
        if (cudaStatusForTest != cudaSuccess || cudaDeviceCountForTest <= 0) {                                         \
            GTEST_SKIP() << "CUDA device is required for SparseCategoricalCrossEntropyWithLogits execution tests.";  \
        }                                                                                                              \
    } while (false)

class PassiveEndpoint final : public Layer {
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

void copyFloatVectorToGpu(const vector<float>& values, Tensor gpuTensor, Stream stream) {
    Tensor cpuTensor(TensorPlacement(TensorPlacement::MemDevices::CPU), gpuTensor.getDescriptor());
    ASSERT_EQ(cpuTensor.getTotalNumElements(), values.size());
    copy(values.begin(), values.end(), static_cast<float*>(cpuTensor.getMemPtr()));
    gpuTensor.copyFromAsync(cpuTensor, stream);
    stream.synchronize();
}

vector<float> copyFloatVectorFromGpu(const Tensor& gpuTensor, Stream stream) {
    Tensor cpuTensor(TensorPlacement(TensorPlacement::MemDevices::CPU), gpuTensor.getDescriptor());
    cpuTensor.copyFromAsync(gpuTensor, stream);
    stream.synchronize();
    vector<float> result(cpuTensor.getTotalNumElements());
    copy(static_cast<float*>(cpuTensor.getMemPtr()),
         static_cast<float*>(cpuTensor.getMemPtr()) + result.size(),
         result.begin());
    return result;
}

void copyLabelsToGpu(const vector<uint32_t>& values, Tensor gpuTensor, Stream stream) {
    Tensor cpuTensor(TensorPlacement(TensorPlacement::MemDevices::CPU), gpuTensor.getDescriptor());
    ASSERT_EQ(cpuTensor.getTotalNumElements(), values.size());
    copy(values.begin(), values.end(), static_cast<uint32_t*>(cpuTensor.getMemPtr()));
    gpuTensor.copyFromAsync(cpuTensor, stream);
    stream.synchronize();
}

void copyMaskToGpu(const vector<uint8_t>& values, Tensor gpuTensor, Stream stream) {
    Tensor cpuTensor(TensorPlacement(TensorPlacement::MemDevices::CPU), gpuTensor.getDescriptor());
    ASSERT_EQ(cpuTensor.getTotalNumElements(), values.size());
    copy(values.begin(), values.end(), static_cast<uint8_t*>(cpuTensor.getMemPtr()));
    gpuTensor.copyFromAsync(cpuTensor, stream);
    stream.synchronize();
}

void copyActiveCountToGpu(uint64_t activeCount, DataType dataType, Tensor gpuTensor, Stream stream) {
    Tensor cpuTensor(TensorPlacement(TensorPlacement::MemDevices::CPU), gpuTensor.getDescriptor());
    if (dataType == DataType::UINT32)
        *static_cast<uint32_t*>(cpuTensor.getMemPtr()) = static_cast<uint32_t>(activeCount);
    else
        *static_cast<uint64_t*>(cpuTensor.getMemPtr()) = activeCount;
    gpuTensor.copyFromAsync(cpuTensor, stream);
    stream.synchronize();
}

float expectedLoss(const float* logits, uint32_t numClasses, uint32_t label) {
    float rowMax = -numeric_limits<float>::infinity();
    for (uint32_t c = 0; c < numClasses; ++c)
        rowMax = max(rowMax, logits[c]);
    float sumExp = 0.0f;
    for (uint32_t c = 0; c < numClasses; ++c)
        sumExp += expf(logits[c] - rowMax);
    return logf(sumExp) + rowMax - logits[label];
}

}  // namespace

TEST(SparseCategoricalCrossEntropyWithLogits, RaggedManagedActiveCountUsesPackedPrefixNotLogicalBatchCardinality) {
    REQUIRE_CUDA_DEVICE();

    constexpr uint32_t logicalBatchSize = 3;
    constexpr uint32_t rowCapacity = 8;
    constexpr uint32_t activeRows = 5;
    constexpr uint32_t numClasses = 4;
    constexpr float lossSentinel = -77.0f;
    constexpr float gradientSentinel = -55.0f;

    const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    for (DataType activeCountDataType : {DataType::UINT32, DataType::UINT64}) {
        Stream predictionsStream(0);
        Stream labelsStream(0);
        Stream maskStream(0);
        Stream activeCountStream(0);

        Tensor predictions(gpuPlacement, TensorDescriptor(DataType::FP32, {rowCapacity, numClasses}));
        Tensor labels(gpuPlacement, TensorDescriptor(DataType::UINT32, {rowCapacity}));
        Tensor mask(gpuPlacement, TensorDescriptor(DataType::UINT8, {rowCapacity}));
        Tensor activeCount(gpuPlacement, TensorDescriptor(activeCountDataType, {1}));

        vector<float> logitsHost(static_cast<size_t>(rowCapacity) * numClasses,
                                 numeric_limits<float>::quiet_NaN());
        vector<uint32_t> labelsHost(rowCapacity, numeric_limits<uint32_t>::max());
        vector<uint8_t> maskHost(rowCapacity, 0xff);
        for (uint32_t row = 0; row < activeRows; ++row) {
            labelsHost[row] = (row + 1) % numClasses;
            maskHost[row] = 1;
            for (uint32_t c = 0; c < numClasses; ++c)
                logitsHost[static_cast<size_t>(row) * numClasses + c] =
                    0.2f * static_cast<float>(row) - 0.35f * static_cast<float>(c) + 0.1f;
        }

        copyFloatVectorToGpu(logitsHost, predictions, predictionsStream);
        copyLabelsToGpu(labelsHost, labels, labelsStream);
        copyMaskToGpu(maskHost, mask, maskStream);
        copyActiveCountToGpu(activeRows, activeCountDataType, activeCount, activeCountStream);

        SparseCategoricalCrossEntropyWithLogits loss(
            DataType::FP32, nullopt, nullopt, logicalBatchSize);
        PassiveEndpoint predictionsSource;
        PassiveEndpoint labelsSource;
        PassiveEndpoint maskSource;
        PassiveEndpoint activeCountSource;
        PassiveEndpoint lossSink;

        ASSERT_TRUE(loss.connectToPreviousLayer(&predictionsSource,
                                                predictions,
                                                predictionsStream,
                                                true,
                                                static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD))
                        .has_value());
        ASSERT_FALSE(loss.connectToPreviousLayer(&labelsSource,
                                                 labels,
                                                 labelsStream,
                                                 false,
                                                 static_cast<int>(Loss::ConnectionType::LABELS))
                         .has_value());
        ASSERT_FALSE(loss.connectToPreviousLayer(&maskSource,
                                                 mask,
                                                 maskStream,
                                                 false,
                                                 SparseCategoricalCrossEntropyWithLogits::MASK_CONNECTION_TYPE)
                         .has_value());
        ASSERT_FALSE(loss.connectToPreviousLayer(&activeCountSource,
                                                 activeCount,
                                                 activeCountStream,
                                                 false,
                                                 SparseCategoricalCrossEntropyWithLogits::ACTIVE_COUNT_CONNECTION_TYPE)
                         .has_value());
        loss.connectToNextLayer(&lossSink);
        loss.compile();

        // Logical-work telemetry follows authoritative host partition metadata,
        // not the managed active-count scalar payload. These three logical rows
        // contain 2, 0, and 3 packed tokens.
        RowPartitionRuntime::publishHostState(
            activeCount,
            RowPartitionDescriptor(logicalBatchSize, rowCapacity, activeCountDataType),
            activeCount.getTensorId(),
            {0, 2, 2, 5});
        EXPECT_EQ(loss.logicalByteCountForward(0), 125U);
        EXPECT_EQ(loss.logicalByteCountBackward(0), 185U);
        EXPECT_EQ(loss.logicalByteCountForward(2), 50U);
        EXPECT_EQ(loss.logicalByteCountBackward(2), 74U);

        loss.initialize();

        ASSERT_TRUE(loss.getFeatureOutput().has_value());
        ASSERT_TRUE(loss.getErrorOutput().has_value());
        copyFloatVectorToGpu(vector<float>(rowCapacity, lossSentinel), loss.getFeatureOutput().value(), predictionsStream);
        copyFloatVectorToGpu(vector<float>(static_cast<size_t>(rowCapacity) * numClasses, gradientSentinel),
                             loss.getErrorOutput().value(),
                             predictionsStream);

        // activeRows (5) intentionally exceeds logicalBatchSize (3). A dense
        // partial-batch mask would incorrectly erase tokens 3 and 4.
        loss.forward(labels, false, logicalBatchSize);
        loss.forward(mask, false, logicalBatchSize);
        loss.forward(activeCount, false, logicalBatchSize);
        loss.forward(predictions, false, logicalBatchSize);

        Stream::deviceSynchronize(0);
        const vector<float> actualLoss = copyFloatVectorFromGpu(lossSink.lastForward.value(), predictionsStream);
        const vector<float> actualGradient = copyFloatVectorFromGpu(predictionsSource.lastBackward.value(), predictionsStream);

        EXPECT_EQ(lossSink.lastForwardBatchSize, logicalBatchSize);
        EXPECT_EQ(predictionsSource.lastBackwardBatchSize, logicalBatchSize);
        for (uint32_t row = 0; row < activeRows; ++row) {
            const size_t rowOffset = static_cast<size_t>(row) * numClasses;
            EXPECT_NEAR(actualLoss[row], expectedLoss(logitsHost.data() + rowOffset, numClasses, labelsHost[row]), 1.0e-5f);

            float rowMax = -numeric_limits<float>::infinity();
            for (uint32_t c = 0; c < numClasses; ++c)
                rowMax = max(rowMax, logitsHost[rowOffset + c]);
            float sumExp = 0.0f;
            for (uint32_t c = 0; c < numClasses; ++c)
                sumExp += expf(logitsHost[rowOffset + c] - rowMax);
            for (uint32_t c = 0; c < numClasses; ++c) {
                const float probability = expf(logitsHost[rowOffset + c] - rowMax) / sumExp;
                const float expectedGradient = probability - (c == labelsHost[row] ? 1.0f : 0.0f);
                EXPECT_NEAR(actualGradient[rowOffset + c], expectedGradient, 1.0e-5f);
            }
        }
        for (uint32_t row = activeRows; row < rowCapacity; ++row) {
            EXPECT_EQ(actualLoss[row], lossSentinel);
            for (uint32_t c = 0; c < numClasses; ++c)
                EXPECT_EQ(actualGradient[static_cast<size_t>(row) * numClasses + c], gradientSentinel);
        }

        loss.cleanup();
    }
}

// The same packed prefix with FP16 and BF16 logits: the gradient has the logits' type.
// The launch takes its active rows from the host partition published on the active-count carrier; the device scalar
// is read only when there is no publication. Here the device scalar is set to the whole capacity, so a launch that read
// it would compute (and write) the poisoned rows 5..7; with the publication those rows keep their sentinels. Without a
// publication the same scalar governs and the poisoned rows are computed (NaN logits give NaN there).
TEST(SparseCategoricalCrossEntropyWithLogits, RaggedLaunchUsesThePublishedHostActiveCount) {
    REQUIRE_CUDA_DEVICE();

    constexpr uint32_t logicalBatchSize = 3;
    constexpr uint32_t rowCapacity = 8;
    constexpr uint32_t activeRows = 5;
    constexpr uint32_t numClasses = 37;
    constexpr float lossSentinel = -77.0f;
    constexpr float gradientSentinel = -55.0f;

    const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    for (const bool published : {true, false}) {
        Stream predictionsStream(0);
        Stream labelsStream(0);
        Stream activeCountStream(0);

        Tensor predictions(gpuPlacement, TensorDescriptor(DataType::FP32, {rowCapacity, numClasses}));
        Tensor labels(gpuPlacement, TensorDescriptor(DataType::UINT32, {rowCapacity}));
        Tensor activeCount(gpuPlacement, TensorDescriptor(DataType::UINT32, {1}));

        vector<float> logitsHost(static_cast<size_t>(rowCapacity) * numClasses, numeric_limits<float>::quiet_NaN());
        vector<uint32_t> labelsHost(rowCapacity, 1);
        for (uint32_t row = 0; row < activeRows; ++row) {
            labelsHost[row] = (3 * row + 2) % numClasses;
            for (uint32_t c = 0; c < numClasses; ++c)
                logitsHost[static_cast<size_t>(row) * numClasses + c] =
                    0.13f * static_cast<float>(row) - 0.07f * static_cast<float>((c * 5) % 11) + 0.2f;
        }
        copyFloatVectorToGpu(logitsHost, predictions, predictionsStream);
        copyLabelsToGpu(labelsHost, labels, labelsStream);
        copyActiveCountToGpu(rowCapacity, DataType::UINT32, activeCount, activeCountStream);  // not this batch's count

        SparseCategoricalCrossEntropyWithLogits loss(DataType::FP32, nullopt, nullopt, logicalBatchSize);
        PassiveEndpoint predictionsSource;
        PassiveEndpoint labelsSource;
        PassiveEndpoint activeCountSource;
        PassiveEndpoint lossSink;
        ASSERT_TRUE(loss.connectToPreviousLayer(&predictionsSource,
                                                predictions,
                                                predictionsStream,
                                                true,
                                                static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD))
                        .has_value());
        ASSERT_FALSE(loss.connectToPreviousLayer(
                             &labelsSource, labels, labelsStream, false, static_cast<int>(Loss::ConnectionType::LABELS))
                         .has_value());
        ASSERT_FALSE(loss.connectToPreviousLayer(&activeCountSource,
                                                 activeCount,
                                                 activeCountStream,
                                                 false,
                                                 SparseCategoricalCrossEntropyWithLogits::ACTIVE_COUNT_CONNECTION_TYPE)
                         .has_value());
        loss.connectToNextLayer(&lossSink);
        loss.compile();
        if (published) {
            RowPartitionRuntime::publishHostState(activeCount,
                                                  RowPartitionDescriptor(logicalBatchSize, rowCapacity, DataType::UINT32),
                                                  activeCount.getTensorId(),
                                                  {0, 2, 2, activeRows});
        }
        loss.initialize();
        copyFloatVectorToGpu(vector<float>(rowCapacity, lossSentinel), loss.getFeatureOutput().value(), predictionsStream);
        copyFloatVectorToGpu(vector<float>(static_cast<size_t>(rowCapacity) * numClasses, gradientSentinel),
                             loss.getErrorOutput().value(),
                             predictionsStream);

        loss.forward(labels, false, logicalBatchSize);
        loss.forward(activeCount, false, logicalBatchSize);
        loss.forward(predictions, false, logicalBatchSize);
        Stream::deviceSynchronize(0);
        const vector<float> actualLoss = copyFloatVectorFromGpu(lossSink.lastForward.value(), predictionsStream);
        const vector<float> actualGradient = copyFloatVectorFromGpu(predictionsSource.lastBackward.value(), predictionsStream);

        for (uint32_t row = 0; row < activeRows; ++row) {
            const size_t rowOffset = static_cast<size_t>(row) * numClasses;
            EXPECT_NEAR(actualLoss[row], expectedLoss(logitsHost.data() + rowOffset, numClasses, labelsHost[row]), 1.0e-5f)
                << "published " << published << " row " << row;
            float rowMax = -numeric_limits<float>::infinity();
            for (uint32_t c = 0; c < numClasses; ++c) rowMax = max(rowMax, logitsHost[rowOffset + c]);
            float sumExp = 0.0f;
            for (uint32_t c = 0; c < numClasses; ++c) sumExp += expf(logitsHost[rowOffset + c] - rowMax);
            for (uint32_t c = 0; c < numClasses; ++c) {
                const float expected = expf(logitsHost[rowOffset + c] - rowMax) / sumExp - (c == labelsHost[row] ? 1.0f : 0.0f);
                EXPECT_NEAR(actualGradient[rowOffset + c], expected, 1.0e-5f) << "published " << published << " row " << row;
            }
        }
        for (uint32_t row = activeRows; row < rowCapacity; ++row) {
            if (published) {
                EXPECT_EQ(actualLoss[row], lossSentinel) << "row " << row;
                for (uint32_t c = 0; c < numClasses; ++c)
                    EXPECT_EQ(actualGradient[static_cast<size_t>(row) * numClasses + c], gradientSentinel) << "row " << row;
            } else {
                EXPECT_TRUE(std::isnan(actualLoss[row])) << "row " << row;  // the device count (8) was read
            }
        }
        loss.cleanup();
    }
}

TEST(SparseCategoricalCrossEntropyWithLogits, RaggedHalfPrecisionLogitsMatchReference) {
    REQUIRE_CUDA_DEVICE();

    constexpr uint32_t logicalBatchSize = 3;
    constexpr uint32_t rowCapacity = 8;
    constexpr uint32_t activeRows = 5;
    constexpr uint32_t numClasses = 37;  // rows that do not end on a 16-byte boundary
    constexpr float lossSentinel = -77.0f;
    constexpr float gradientSentinel = -55.0f;

    const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    for (DataType logitsDataType : {DataType::FP16, DataType::BF16}) {
        auto store = [&](void* out, size_t i, float v) {
            if (logitsDataType == DataType::FP16)
                static_cast<__half*>(out)[i] = __float2half_rn(v);
            else
                static_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(v);
        };
        auto load = [&](const void* in, size_t i) {
            return logitsDataType == DataType::FP16 ? __half2float(static_cast<const __half*>(in)[i])
                                                    : __bfloat162float(static_cast<const __nv_bfloat16*>(in)[i]);
        };
        const float storageRelative = logitsDataType == DataType::FP16 ? 0x1p-11f : 0x1p-8f;

        Stream predictionsStream(0);
        Stream labelsStream(0);
        Stream activeCountStream(0);

        Tensor predictions(gpuPlacement, TensorDescriptor(logitsDataType, {rowCapacity, numClasses}));
        Tensor labels(gpuPlacement, TensorDescriptor(DataType::UINT32, {rowCapacity}));
        Tensor activeCount(gpuPlacement, TensorDescriptor(DataType::UINT32, {1}));

        // Logits as the floats their stored bits decode to; NaN past the active rows.
        Tensor predictionsHost(cpuPlacement, predictions.getDescriptor());
        vector<float> logitsHost(static_cast<size_t>(rowCapacity) * numClasses);
        vector<uint32_t> labelsHost(rowCapacity, numeric_limits<uint32_t>::max());
        for (uint32_t row = 0; row < rowCapacity; ++row) {
            if (row < activeRows)
                labelsHost[row] = (row * 11 + 1) % numClasses;
            for (uint32_t c = 0; c < numClasses; ++c) {
                const size_t i = static_cast<size_t>(row) * numClasses + c;
                const float value = row < activeRows ? 0.2f * static_cast<float>(row) - 0.35f * static_cast<float>((c * 7) % 13) + 0.1f
                                                     : numeric_limits<float>::quiet_NaN();
                store(predictionsHost.getMemPtr(), i, value);
                logitsHost[i] = load(predictionsHost.getMemPtr(), i);
            }
        }
        predictions.copyFromAsync(predictionsHost, predictionsStream);
        predictionsStream.synchronize();
        copyLabelsToGpu(labelsHost, labels, labelsStream);
        copyActiveCountToGpu(activeRows, DataType::UINT32, activeCount, activeCountStream);

        SparseCategoricalCrossEntropyWithLogits loss(DataType::FP32, nullopt, nullopt, logicalBatchSize);
        PassiveEndpoint predictionsSource;
        PassiveEndpoint labelsSource;
        PassiveEndpoint activeCountSource;
        PassiveEndpoint lossSink;

        ASSERT_TRUE(loss.connectToPreviousLayer(&predictionsSource,
                                                predictions,
                                                predictionsStream,
                                                true,
                                                static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD))
                        .has_value());
        ASSERT_FALSE(loss.connectToPreviousLayer(&labelsSource,
                                                 labels,
                                                 labelsStream,
                                                 false,
                                                 static_cast<int>(Loss::ConnectionType::LABELS))
                         .has_value());
        ASSERT_FALSE(loss.connectToPreviousLayer(&activeCountSource,
                                                 activeCount,
                                                 activeCountStream,
                                                 false,
                                                 SparseCategoricalCrossEntropyWithLogits::ACTIVE_COUNT_CONNECTION_TYPE)
                         .has_value());
        loss.connectToNextLayer(&lossSink);
        loss.compile();
        RowPartitionRuntime::publishHostState(
            activeCount, RowPartitionDescriptor(logicalBatchSize, rowCapacity, DataType::UINT32), activeCount.getTensorId(), {0, 2, 2, 5});
        loss.initialize();

        ASSERT_TRUE(loss.getFeatureOutput().has_value());
        ASSERT_TRUE(loss.getErrorOutput().has_value());
        ASSERT_EQ(loss.getErrorOutput().value().getDataType(), logitsDataType);
        copyFloatVectorToGpu(vector<float>(rowCapacity, lossSentinel), loss.getFeatureOutput().value(), predictionsStream);
        {
            Tensor sentinelHost(cpuPlacement, predictions.getDescriptor());
            for (size_t i = 0; i < static_cast<size_t>(rowCapacity) * numClasses; ++i)
                store(sentinelHost.getMemPtr(), i, gradientSentinel);
            Tensor errorOutput = loss.getErrorOutput().value();
            errorOutput.copyFromAsync(sentinelHost, predictionsStream);
            predictionsStream.synchronize();
        }

        loss.forward(labels, false, logicalBatchSize);
        loss.forward(activeCount, false, logicalBatchSize);
        loss.forward(predictions, false, logicalBatchSize);

        Stream::deviceSynchronize(0);
        const vector<float> actualLoss = copyFloatVectorFromGpu(lossSink.lastForward.value(), predictionsStream);
        Tensor gradientHost(cpuPlacement, predictions.getDescriptor());
        gradientHost.copyFromAsync(predictionsSource.lastBackward.value(), predictionsStream);
        predictionsStream.synchronize();

        for (uint32_t row = 0; row < activeRows; ++row) {
            const size_t rowOffset = static_cast<size_t>(row) * numClasses;
            EXPECT_NEAR(actualLoss[row], expectedLoss(logitsHost.data() + rowOffset, numClasses, labelsHost[row]), 2.0e-5f);

            float rowMax = -numeric_limits<float>::infinity();
            for (uint32_t c = 0; c < numClasses; ++c)
                rowMax = max(rowMax, logitsHost[rowOffset + c]);
            float sumExp = 0.0f;
            for (uint32_t c = 0; c < numClasses; ++c)
                sumExp += expf(logitsHost[rowOffset + c] - rowMax);
            for (uint32_t c = 0; c < numClasses; ++c) {
                const float probability = expf(logitsHost[rowOffset + c] - rowMax) / sumExp;
                const float expectedGradient = probability - (c == labelsHost[row] ? 1.0f : 0.0f);
                // The stored value is within half a unit in the last place of the kernel's float result.
                const float magnitude = c == labelsHost[row] ? 1.0f : fabsf(expectedGradient);
                EXPECT_NEAR(load(gradientHost.getMemPtr(), rowOffset + c), expectedGradient, magnitude * (storageRelative * 1.05f + 2.0e-5f) + 1.0e-7f)
                    << "row " << row << " class " << c;
            }
        }
        for (uint32_t row = activeRows; row < rowCapacity; ++row) {
            EXPECT_EQ(actualLoss[row], lossSentinel);
            for (uint32_t c = 0; c < numClasses; ++c)
                EXPECT_EQ(load(gradientHost.getMemPtr(), static_cast<size_t>(row) * numClasses + c), gradientSentinel);
        }

        loss.cleanup();
    }
}

namespace {

struct DensePass {
    vector<float> loss;      // [batch x tokens]
    vector<float> gradient;  // [batch x tokens x classes], as the layer's error output holds it after the pass
    vector<float> probabilities;  // with probabilities connected: [batch x tokens x classes]
    bool backwardCalled = false;
    bool probabilitiesForwarded = false;
    uint32_t forwardBatchSize = 0;
    uint32_t backwardBatchSize = 0;
    uint32_t probabilitiesForwardBatchSize = 0;
};

// One pass of a dense [batch, tokens, classes] FP32 loss layer whose loss and gradient tensors start as sentinels.
DensePass runDensePass(const vector<float>& logitsHost,
                       const vector<uint32_t>& labelsHost,
                       uint32_t batch,
                       uint32_t tokens,
                       uint32_t classes,
                       bool validationPass,
                       uint32_t validExamples,
                       float lossSentinel,
                       float gradientSentinel,
                       bool connectProbabilities = false) {
    const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    Stream predictionsStream(0);
    Stream labelsStream(0);
    Tensor predictions(gpuPlacement, TensorDescriptor(DataType::FP32, {batch, tokens, classes}));
    Tensor labels(gpuPlacement, TensorDescriptor(DataType::UINT32, {batch, tokens}));
    copyFloatVectorToGpu(logitsHost, predictions, predictionsStream);
    copyLabelsToGpu(labelsHost, labels, labelsStream);

    SparseCategoricalCrossEntropyWithLogits loss(DataType::FP32);
    PassiveEndpoint predictionsSource;
    PassiveEndpoint labelsSource;
    PassiveEndpoint lossSink;
    PassiveEndpoint probabilitiesSink;
    EXPECT_TRUE(loss.connectToPreviousLayer(&predictionsSource,
                                            predictions,
                                            predictionsStream,
                                            true,
                                            static_cast<int>(Loss::ConnectionType::FORWARD_BACKWARD))
                    .has_value());
    EXPECT_FALSE(
        loss.connectToPreviousLayer(&labelsSource, labels, labelsStream, false, static_cast<int>(Loss::ConnectionType::LABELS)).has_value());
    loss.connectToNextLayer(&lossSink);
    if (connectProbabilities) loss.connectToNextLayer(&probabilitiesSink, Loss::PROBABILITIES_OUTPUT_CONNECTION_TYPE);
    EXPECT_EQ(loss.getProbabilitiesOutput().has_value(), connectProbabilities);
    loss.compile();
    loss.initialize();

    const size_t rows = static_cast<size_t>(batch) * tokens;
    copyFloatVectorToGpu(vector<float>(rows, lossSentinel), loss.getFeatureOutput().value(), predictionsStream);
    copyFloatVectorToGpu(vector<float>(rows * classes, gradientSentinel), loss.getErrorOutput().value(), predictionsStream);
    if (connectProbabilities)
        copyFloatVectorToGpu(vector<float>(rows * classes, gradientSentinel), loss.getProbabilitiesOutput().value(), predictionsStream);

    loss.forward(labels, validationPass, validExamples);
    loss.forward(predictions, validationPass, validExamples);
    Stream::deviceSynchronize(0);

    DensePass pass;
    pass.loss = copyFloatVectorFromGpu(loss.getFeatureOutput().value(), predictionsStream);
    pass.gradient = copyFloatVectorFromGpu(loss.getErrorOutput().value(), predictionsStream);
    pass.backwardCalled = predictionsSource.lastBackward.has_value();
    pass.forwardBatchSize = lossSink.lastForwardBatchSize;
    pass.backwardBatchSize = predictionsSource.lastBackwardBatchSize;
    if (connectProbabilities) {
        pass.probabilities = copyFloatVectorFromGpu(loss.getProbabilitiesOutput().value(), predictionsStream);
        pass.probabilitiesForwarded = probabilitiesSink.lastForward.has_value() &&
                                      probabilitiesSink.lastForward.value() == loss.getProbabilitiesOutput().value();
        pass.probabilitiesForwardBatchSize = probabilitiesSink.lastForwardBatchSize;
    }
    loss.cleanup();
    return pass;
}

void expectRowsMatchReference(const DensePass& pass,
                              const vector<float>& logitsHost,
                              const vector<uint32_t>& labelsHost,
                              uint32_t firstRow,
                              uint32_t endRow,
                              uint32_t classes,
                              bool checkGradient) {
    for (uint32_t row = firstRow; row < endRow; ++row) {
        const size_t rowOffset = static_cast<size_t>(row) * classes;
        EXPECT_NEAR(pass.loss[row], expectedLoss(logitsHost.data() + rowOffset, classes, labelsHost[row]), 1.0e-5f) << "row " << row;
        if (!checkGradient)
            continue;
        float rowMax = -numeric_limits<float>::infinity();
        for (uint32_t c = 0; c < classes; ++c)
            rowMax = max(rowMax, logitsHost[rowOffset + c]);
        float sumExp = 0.0f;
        for (uint32_t c = 0; c < classes; ++c)
            sumExp += expf(logitsHost[rowOffset + c] - rowMax);
        for (uint32_t c = 0; c < classes; ++c) {
            const float expectedGradient = expf(logitsHost[rowOffset + c] - rowMax) / sumExp - (c == labelsHost[row] ? 1.0f : 0.0f);
            EXPECT_NEAR(pass.gradient[rowOffset + c], expectedGradient, 1.0e-5f) << "row " << row << " class " << c;
        }
    }
}

}  // namespace

// A validation pass has no backward pass, so nothing reads dL/dlogits: the layer must not write it.
TEST(SparseCategoricalCrossEntropyWithLogits, ValidationPassComputesTheLossAndWritesNoGradient) {
    REQUIRE_CUDA_DEVICE();

    constexpr uint32_t batch = 4;
    constexpr uint32_t tokens = 3;
    constexpr uint32_t classes = 37;
    constexpr uint32_t rows = batch * tokens;
    constexpr float lossSentinel = -77.0f;
    constexpr float gradientSentinel = -55.0f;

    vector<float> logitsHost(static_cast<size_t>(rows) * classes);
    vector<uint32_t> labelsHost(rows);
    for (uint32_t row = 0; row < rows; ++row) {
        labelsHost[row] = (row * 11 + 1) % classes;
        for (uint32_t c = 0; c < classes; ++c)
            logitsHost[static_cast<size_t>(row) * classes + c] = 0.2f * static_cast<float>(row) - 0.35f * static_cast<float>((c * 7) % 13) + 0.1f;
    }

    const DensePass training = runDensePass(logitsHost, labelsHost, batch, tokens, classes, false, 0, lossSentinel, gradientSentinel);
    EXPECT_TRUE(training.backwardCalled);
    EXPECT_EQ(training.forwardBatchSize, batch);
    expectRowsMatchReference(training, logitsHost, labelsHost, 0, rows, classes, true);

    const DensePass validation = runDensePass(logitsHost, labelsHost, batch, tokens, classes, true, 0, lossSentinel, gradientSentinel);
    EXPECT_FALSE(validation.backwardCalled);
    EXPECT_EQ(validation.forwardBatchSize, batch);
    expectRowsMatchReference(validation, logitsHost, labelsHost, 0, rows, classes, false);
    for (uint32_t row = 0; row < rows; ++row)
        EXPECT_FLOAT_EQ(validation.loss[row], training.loss[row]) << "row " << row;
    for (size_t i = 0; i < validation.gradient.size(); ++i)
        ASSERT_EQ(validation.gradient[i], gradientSentinel) << "gradient element " << i << " written in a validation pass";
}

// A partial batch: only the valid examples' rows are computed (the others hold NaN logits and labels that are not
// classes here); the loss and gradient of the rest of the physical batch are zero.
TEST(SparseCategoricalCrossEntropyWithLogits, DensePartialBatchComputesItsValidExamplesAndZeroesTheRest) {
    REQUIRE_CUDA_DEVICE();

    constexpr uint32_t batch = 6;
    constexpr uint32_t validExamples = 4;
    constexpr uint32_t tokens = 3;
    constexpr uint32_t classes = 37;
    constexpr uint32_t rows = batch * tokens;
    constexpr uint32_t validRows = validExamples * tokens;
    constexpr float lossSentinel = -77.0f;
    constexpr float gradientSentinel = -55.0f;

    vector<float> logitsHost(static_cast<size_t>(rows) * classes, numeric_limits<float>::quiet_NaN());
    vector<uint32_t> labelsHost(rows, numeric_limits<uint32_t>::max());
    for (uint32_t row = 0; row < validRows; ++row) {
        labelsHost[row] = (row * 5 + 2) % classes;
        for (uint32_t c = 0; c < classes; ++c)
            logitsHost[static_cast<size_t>(row) * classes + c] = 0.15f * static_cast<float>(row) - 0.3f * static_cast<float>((c * 5) % 11) - 0.2f;
    }

    const DensePass training =
        runDensePass(logitsHost, labelsHost, batch, tokens, classes, false, validExamples, lossSentinel, gradientSentinel);
    EXPECT_TRUE(training.backwardCalled);
    EXPECT_EQ(training.forwardBatchSize, validExamples);
    EXPECT_EQ(training.backwardBatchSize, validExamples);
    expectRowsMatchReference(training, logitsHost, labelsHost, 0, validRows, classes, true);
    for (uint32_t row = validRows; row < rows; ++row) {
        EXPECT_EQ(training.loss[row], 0.0f) << "row " << row;
        for (uint32_t c = 0; c < classes; ++c)
            EXPECT_EQ(training.gradient[static_cast<size_t>(row) * classes + c], 0.0f) << "row " << row << " class " << c;
    }

    // The same batch in a validation pass: the valid examples' loss, a zero loss tail, no gradient at all.
    const DensePass validation =
        runDensePass(logitsHost, labelsHost, batch, tokens, classes, true, validExamples, lossSentinel, gradientSentinel);
    EXPECT_FALSE(validation.backwardCalled);
    expectRowsMatchReference(validation, logitsHost, labelsHost, 0, validRows, classes, false);
    for (uint32_t row = validRows; row < rows; ++row)
        EXPECT_EQ(validation.loss[row], 0.0f) << "row " << row;
    for (size_t i = 0; i < validation.gradient.size(); ++i)
        ASSERT_EQ(validation.gradient[i], gradientSentinel) << "gradient element " << i << " written in a validation pass";
}

// The probabilities output: written, when connected, by the loss's launch in training and validation passes alike, for
// every valid row whatever its label (one not a class here); a partial batch's tail is zero; the consumer is handed the
// tensor with the batch's valid example count. The loss and gradient are those of a launch without it.
TEST(SparseCategoricalCrossEntropyWithLogits, ProbabilitiesOutputIsWrittenWhenConnected) {
    REQUIRE_CUDA_DEVICE();

    constexpr uint32_t batch = 5;
    constexpr uint32_t validExamples = 3;
    constexpr uint32_t tokens = 2;
    constexpr uint32_t classes = 41;
    constexpr uint32_t rows = batch * tokens;
    constexpr uint32_t validRows = validExamples * tokens;
    constexpr float lossSentinel = -77.0f;
    constexpr float gradientSentinel = -55.0f;

    vector<float> logitsHost(static_cast<size_t>(rows) * classes, numeric_limits<float>::quiet_NaN());
    vector<uint32_t> labelsHost(rows, numeric_limits<uint32_t>::max());
    for (uint32_t row = 0; row < validRows; ++row) {
        labelsHost[row] = row == 1 ? classes + 3 : (row * 7 + 3) % classes;  // row 1: not a class (loss 0, still predicted)
        for (uint32_t c = 0; c < classes; ++c)
            logitsHost[static_cast<size_t>(row) * classes + c] = 0.11f * static_cast<float>(row) - 0.27f * static_cast<float>((c * 3) % 17) + 0.4f;
    }

    for (const bool validationPass : {false, true}) {
        const DensePass without =
            runDensePass(logitsHost, labelsHost, batch, tokens, classes, validationPass, validExamples, lossSentinel, gradientSentinel);
        const DensePass with =
            runDensePass(logitsHost, labelsHost, batch, tokens, classes, validationPass, validExamples, lossSentinel, gradientSentinel, true);
        EXPECT_TRUE(with.probabilitiesForwarded) << validationPass;
        EXPECT_EQ(with.probabilitiesForwardBatchSize, validExamples) << validationPass;
        ASSERT_EQ(with.loss.size(), without.loss.size());
        ASSERT_EQ(with.gradient.size(), without.gradient.size());
        for (size_t i = 0; i < with.loss.size(); ++i) EXPECT_NEAR(with.loss[i], without.loss[i], 1.0e-6f) << "loss " << i;
        for (size_t i = 0; i < with.gradient.size(); ++i) EXPECT_NEAR(with.gradient[i], without.gradient[i], 1.0e-6f) << "gradient " << i;
        for (uint32_t row = 0; row < rows; ++row) {
            const size_t rowOffset = static_cast<size_t>(row) * classes;
            if (row >= validRows) {
                for (uint32_t c = 0; c < classes; ++c)
                    EXPECT_EQ(with.probabilities[rowOffset + c], 0.0f) << "tail row " << row << " class " << c;
                continue;
            }
            float rowMax = -numeric_limits<float>::infinity();
            for (uint32_t c = 0; c < classes; ++c)
                rowMax = max(rowMax, logitsHost[rowOffset + c]);
            float sumExp = 0.0f;
            for (uint32_t c = 0; c < classes; ++c)
                sumExp += expf(logitsHost[rowOffset + c] - rowMax);
            for (uint32_t c = 0; c < classes; ++c) {
                EXPECT_NEAR(with.probabilities[rowOffset + c], expf(logitsHost[rowOffset + c] - rowMax) / sumExp, 1.0e-6f)
                    << "row " << row << " class " << c << " validation " << validationPass;
            }
        }
    }
}
