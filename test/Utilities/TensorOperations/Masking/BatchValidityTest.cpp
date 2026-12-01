#include "Utilities/TensorOperations/Masking/BatchValidity.h"
#include "test/Utilities/TensorOperations/Reduction/ReductionTestSupport.h"

#include "gtest/gtest.h"

#include <limits>
#include <vector>

using namespace ThorImplementation;
using namespace ThorImplementation::ReductionTestSupport;

TEST(BatchValidity, ZeroInvalidBatchTailPreservesValidPrefix) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor values = makeGpuTensor({1.0f, 2.0f, 3.0f,
                                   4.0f, 5.0f, 6.0f,
                                   7.0f, 8.0f, 9.0f,
                                   10.0f, 11.0f, 12.0f},
                                  {4, 3},
                                  stream);

    zeroInvalidBatchTail(values, 2, stream);
    stream.synchronize();

    expectFloatVectorNear(copyGpuTensorAsFloat(values, stream),
                          {1.0f, 2.0f, 3.0f,
                           4.0f, 5.0f, 6.0f,
                           0.0f, 0.0f, 0.0f,
                           0.0f, 0.0f, 0.0f});
}

TEST(BatchValidity, WritesDenseValidityMaskForEveryElementInEachRow) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor mask = makeGpuTensor(std::vector<float>(4, -1.0f), {4, 1}, stream, DataType::FP32);

    writeBatchValidityMask(mask, 3, stream);
    stream.synchronize();

    expectFloatVectorNear(copyGpuTensorAsFloat(mask, stream), {1.0f, 1.0f, 1.0f, 0.0f});
}

TEST(BatchValidity, FullBatchRewriteClearsPriorTailMasking) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor mask = makeGpuTensor(std::vector<float>(4, -1.0f), {4, 1}, stream, DataType::FP32);

    writeBatchValidityMask(mask, 2, stream);
    writeBatchValidityMask(mask, 4, stream);
    stream.synchronize();

    expectFloatVectorNear(copyGpuTensorAsFloat(mask, stream), {1.0f, 1.0f, 1.0f, 1.0f});
}

TEST(BatchValidity, RejectsInvalidCardinality) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor values = makeGpuTensor(std::vector<float>(8, 1.0f), {4, 2}, stream);

    EXPECT_THROW(zeroInvalidBatchTail(values, 0, stream), std::logic_error);
    EXPECT_THROW(zeroInvalidBatchTail(values, 5, stream), std::logic_error);
    EXPECT_THROW(writeBatchValidityMask(values, 0, stream), std::logic_error);
    EXPECT_THROW(writeBatchValidityMask(values, 5, stream), std::logic_error);
}

TEST(BatchValidity, IfChangedWritesOnlyANewCountOrANewTensor) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor mask = makeGpuTensor(std::vector<float>(4, -1.0f), {4, 1}, stream, DataType::FP32);
    BatchValidityMaskWritten written;

    writeBatchValidityMaskIfChanged(mask, 4, stream, written);
    stream.synchronize();
    expectFloatVectorNear(copyGpuTensorAsFloat(mask, stream), {1.0f, 1.0f, 1.0f, 1.0f});
    ASSERT_TRUE(written.tensorId.has_value());
    EXPECT_EQ(written.tensorId.value(), mask.getTensorId());
    EXPECT_EQ(written.validExampleCount, 4u);

    // The same count again is not written: a value planted in the mask survives.
    mask.fill(-1.0f, stream);
    writeBatchValidityMaskIfChanged(mask, 4, stream, written);
    stream.synchronize();
    expectFloatVectorNear(copyGpuTensorAsFloat(mask, stream), {-1.0f, -1.0f, -1.0f, -1.0f});

    // A new count is written.
    writeBatchValidityMaskIfChanged(mask, 2, stream, written);
    stream.synchronize();
    expectFloatVectorNear(copyGpuTensorAsFloat(mask, stream), {1.0f, 1.0f, 0.0f, 0.0f});
    EXPECT_EQ(written.validExampleCount, 2u);

    // The same count into another tensor is written.
    Tensor other = makeGpuTensor(std::vector<float>(4, -1.0f), {4, 1}, stream, DataType::FP32);
    writeBatchValidityMaskIfChanged(other, 2, stream, written);
    stream.synchronize();
    expectFloatVectorNear(copyGpuTensorAsFloat(other, stream), {1.0f, 1.0f, 0.0f, 0.0f});
    EXPECT_EQ(written.tensorId.value(), other.getTensorId());
}

// Rows of 12 bytes: the uint32_t path.
TEST(BatchValidity, ReplicateLastValidBatchRowCopiesItIntoEveryTailRow) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Tensor values = makeGpuTensor({1.0f, 2.0f, 3.0f,
                                   4.0f, 5.0f, 6.0f,
                                   nan, nan, nan,
                                   nan, nan, nan},
                                  {4, 3},
                                  stream);

    replicateLastValidBatchRow(values, 2, stream);
    stream.synchronize();

    expectFloatVectorNear(copyGpuTensorAsFloat(values, stream),
                          {1.0f, 2.0f, 3.0f,
                           4.0f, 5.0f, 6.0f,
                           4.0f, 5.0f, 6.0f,
                           4.0f, 5.0f, 6.0f});
}

// Rows of 32 bytes: the 16-byte path, over higher-rank examples.
TEST(BatchValidity, ReplicateLastValidBatchRowCopiesWholeHigherRankExamples) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::vector<float> initial(5 * 2 * 4);
    for (size_t i = 0; i < initial.size(); ++i)
        initial[i] = static_cast<float>(i);
    Tensor values = makeGpuTensor(initial, {5, 2, 4}, stream);

    replicateLastValidBatchRow(values, 3, stream);
    stream.synchronize();

    std::vector<float> expected = initial;
    for (size_t row = 3; row < 5; ++row)
        for (size_t i = 0; i < 8; ++i)
            expected[row * 8 + i] = initial[2 * 8 + i];
    expectFloatVectorNear(copyGpuTensorAsFloat(values, stream), expected);
}

// Rows of 3 bytes: the byte path.
TEST(BatchValidity, ReplicateLastValidBatchRowHandlesRowsOfAnyByteSize) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor values = makeGpuUnsignedTensor({1, 2, 3, 4, 5, 6, 200, 201, 202, 203, 204, 205}, {4, 3}, stream, DataType::UINT8);

    replicateLastValidBatchRow(values, 1, stream);
    stream.synchronize();

    EXPECT_EQ(copyGpuTensorAsUnsigned(values, stream), (std::vector<uint64_t>{1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3}));
}

TEST(BatchValidity, ReplicateLastValidBatchRowLeavesAFullBatchAloneAndRejectsInvalidCardinality) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor values = makeGpuTensor({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, stream);

    replicateLastValidBatchRow(values, 2, stream);
    stream.synchronize();
    expectFloatVectorNear(copyGpuTensorAsFloat(values, stream), {1.0f, 2.0f, 3.0f, 4.0f});

    EXPECT_THROW(replicateLastValidBatchRow(values, 0, stream), std::logic_error);
    EXPECT_THROW(replicateLastValidBatchRow(values, 3, stream), std::logic_error);
}
