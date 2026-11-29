#include "DeepLearning/Implementation/Tensor/RaggedTensor.h"
#include "Utilities/TensorOperations/Ragged/RowPartition.h"
#include "Utilities/TensorOperations/Ragged/RuntimeExtent.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <limits>

#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                          \
    do {                                                                                                                \
        int cuda_device_count_for_test = 0;                                                                             \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test);                       \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {                                    \
            GTEST_SKIP() << "CUDA device is required for row partition tests.";                                         \
        }                                                                                                               \
    } while (false)

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

template <typename T>
DataType dtypeFor();

template <>
DataType dtypeFor<uint32_t>() {
    return DataType::UINT32;
}

template <>
DataType dtypeFor<uint64_t>() {
    return DataType::UINT64;
}

template <>
DataType dtypeFor<int32_t>() {
    return DataType::INT32;
}

template <>
DataType dtypeFor<float>() {
    return DataType::FP32;
}

template <typename T>
Tensor makeGpuVector(const std::vector<T>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtypeFor<T>(), {static_cast<uint64_t>(values.size())}));
    auto* cpu_ptr = cpu.getMemPtr<T>();
    for (size_t i = 0; i < values.size(); ++i) {
        cpu_ptr[i] = values[i];
    }

    Tensor gpu(gpuPlacement, TensorDescriptor(dtypeFor<T>(), {static_cast<uint64_t>(values.size())}));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

template <typename T>
std::vector<T> copyGpuVector(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();

    std::vector<T> values(cpu.getTotalNumElements());
    const auto* ptr = cpu.getMemPtr<T>();
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = ptr[i];
    }
    return values;
}

template <typename T>
void expectOffsetsToLengthsDType() {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor offsets = makeGpuVector<T>({T{0}, T{3}, T{3}, T{7}, T{8}}, stream);
    Tensor lengths(gpuPlacement, TensorDescriptor(dtypeFor<T>(), {4}));

    rowPartitionOffsetsToLengths(offsets, lengths, 4, stream);
    stream.synchronize();

    EXPECT_EQ(copyGpuVector<T>(lengths, stream), (std::vector<T>{T{3}, T{0}, T{4}, T{1}}));
}

template <typename OffsetT>
void expectOffsetsToInt32LengthsCheckedDType() {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor offsets = makeGpuVector<OffsetT>({OffsetT{0}, OffsetT{3}, OffsetT{3}, OffsetT{7}, OffsetT{8}}, stream);
    Tensor lengths = makeGpuVector<int32_t>({-7, -7, -7, -7}, stream);
    Tensor errorBits = makeGpuVector<uint32_t>({99U}, stream);

    rowPartitionOffsetsToInt32LengthsChecked(offsets, lengths, errorBits, 4, 8, 4, stream);
    stream.synchronize();

    EXPECT_EQ(copyGpuVector<int32_t>(lengths, stream), (std::vector<int32_t>{3, 0, 4, 1}));
    EXPECT_EQ(copyGpuVector<uint32_t>(errorBits, stream), (std::vector<uint32_t>{0U}));
}

}  // namespace

TEST(RowPartition, ReportsSupportedOffsetDTypes) {
    EXPECT_TRUE(isRowPartitionOffsetDTypeSupported(DataType::UINT32));
    EXPECT_TRUE(isRowPartitionOffsetDTypeSupported(DataType::UINT64));
    EXPECT_FALSE(isRowPartitionOffsetDTypeSupported(DataType::INT32));
    EXPECT_FALSE(isRowPartitionOffsetDTypeSupported(DataType::FP32));
}


TEST(RowPartition, ActiveValueCountIsTheLastOffsetWithoutCopyOrView) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor offsets = makeGpuVector<uint32_t>({0U, 2U, 5U, 5U}, stream);
    const RaggedRuntimeExtent extent = raggedRuntimeExtentFromOffsets(offsets, 3, 8);

    EXPECT_EQ(extent.activeValueCount.tensor.getTensorId(), offsets.getTensorId());
    EXPECT_EQ(extent.activeValueCount.index, 3U);
    EXPECT_EQ(extent.activeValueCount.getDataType(), DataType::UINT32);
    EXPECT_EQ(extent.activeValueCount.getPlacement(), offsets.getPlacement());
    EXPECT_EQ(extent.activeValueCount.pointer<uint32_t>(), offsets.getMemPtr<uint32_t>() + 3);

    uint32_t hostValue = 0U;
    ASSERT_EQ(cudaMemcpyAsync(&hostValue, extent.activeValueCount.pointer<uint32_t>(), sizeof(uint32_t), cudaMemcpyDeviceToHost,
                              stream.getStream()),
              cudaSuccess);
    stream.synchronize();
    EXPECT_EQ(hostValue, 5U);
}


TEST(RowPartition, HostPartitionPublicationCanRideOnGenericCarrierWithoutBecomingOffsets) {
    const RowPartitionDescriptor descriptor(3, 8, DataType::UINT32, 5);
    Tensor offsets(cpuPlacement, descriptor.getOffsetsDescriptor());
    RowPartitionRuntime canonical(offsets, descriptor);
    canonical.setHostOffsets({0, 2, 2, 6});

    Tensor valuesCarrier(cpuPlacement, TensorDescriptor(DataType::FP32, {8, 4}));
    canonical.publishHostStateTo(valuesCarrier);

    RowPartitionRuntime carried = RowPartitionRuntime::fromHostStateCarrier(valuesCarrier, descriptor);
    EXPECT_EQ(carried.getRowPartitionId(), canonical.getRowPartitionId());
    EXPECT_TRUE(carried.sharesPartitionWith(canonical));
    EXPECT_FALSE(carried.hasDeviceOffsetsRepresentation());
    EXPECT_EQ(carried.requireHostOffsets(), (std::vector<uint64_t>{0, 2, 2, 6}));
    EXPECT_EQ(carried.requireHostActiveValueCount(), 6U);
    EXPECT_EQ(carried.requireHostMaxActiveRowLength(), 4U);
    EXPECT_THROW((void)carried.getOffsets(), std::runtime_error);
}


TEST(RowPartition, HostPartitionPublicationPropagatesAcrossPartitionPreservingValueTensor) {
    const RowPartitionDescriptor descriptor(2, 6, DataType::UINT64, 4);
    Tensor sourceCarrier(cpuPlacement, TensorDescriptor(DataType::BF16, {6, 3}));
    RowPartitionRuntime::publishHostState(sourceCarrier, descriptor, 0x6B000005ULL, {0, 1, 5});

    Tensor outputValues(cpuPlacement, TensorDescriptor(DataType::FP32, {6, 7}));
    RowPartitionRuntime::propagateHostState(sourceCarrier, outputValues);

    RowPartitionRuntime propagated = RowPartitionRuntime::fromHostStateCarrier(outputValues, descriptor);
    EXPECT_EQ(propagated.getRowPartitionId(), 0x6B000005ULL);
    EXPECT_FALSE(propagated.hasDeviceOffsetsRepresentation());
    EXPECT_EQ(propagated.requireHostOffsets(), (std::vector<uint64_t>{0, 1, 5}));
    EXPECT_EQ(propagated.requireHostActiveValueCount(), 5U);
    EXPECT_EQ(propagated.requireHostMaxActiveRowLength(), 4U);
}

TEST(RowPartition, LogicalWorkNonEmptySummaryIsOptInExactAndTracksPublications) {
    const RowPartitionDescriptor descriptor(4, 12, DataType::UINT32);
    Tensor offsets(cpuPlacement, descriptor.getOffsetsDescriptor());
    RowPartitionRuntime partition(offsets, descriptor);
    partition.setHostOffsets({0, 2, 2, 5, 6});  // lengths [2, 0, 3, 1]

    // Unused logical-work summaries are not maintained for unrelated ragged
    // partitions. Registration derives the already-published state once.
    EXPECT_FALSE(RowPartitionRuntime::getPublishedHostNonEmptyRowCountIfAvailable(offsets).has_value());
    EXPECT_FALSE(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(offsets, 2).has_value());
    RowPartitionRuntime::registerLogicalWorkNonEmptyRowCount(offsets);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountIfAvailable(offsets), 3U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(offsets, 0), 0U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(offsets, 1), 1U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(offsets, 2), 1U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(offsets, 3), 2U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(offsets, 4), 3U);

    // Subsequent publications fold the exact count and every row prefix into
    // the validation pass; telemetry only performs an O(1) indexed lookup.
    partition.setHostOffsets({0, 0, 4, 4, 7});  // lengths [0, 4, 0, 3]
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountIfAvailable(offsets), 2U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(offsets, 1), 0U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(offsets, 2), 1U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(offsets, 3), 1U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(offsets, 4), 2U);

    // Normal training stamps before the first batch publishes offsets. Prefix
    // storage is allocated at registration time, then populated by publication
    // without a telemetry-driven allocation or second scan.
    Tensor futureOffsets(cpuPlacement, descriptor.getOffsetsDescriptor());
    RowPartitionRuntime future(futureOffsets, descriptor);
    RowPartitionRuntime::registerLogicalWorkNonEmptyRowCount(futureOffsets);
    EXPECT_FALSE(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(futureOffsets, 2).has_value());
    future.setHostOffsets({0, 1, 1, 5, 5});  // lengths [1, 0, 4, 0]
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountIfAvailable(futureOffsets), 2U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(futureOffsets, 1), 1U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(futureOffsets, 2), 1U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(futureOffsets, 3), 2U);
}

TEST(RowPartition, LogicalWorkPairSummaryIsExactDeduplicatedAndTracksBothPartitions) {
    const RowPartitionDescriptor descriptor(4, 12, DataType::UINT32);
    Tensor firstOffsets(cpuPlacement, descriptor.getOffsetsDescriptor());
    Tensor secondOffsets(cpuPlacement, descriptor.getOffsetsDescriptor());
    RowPartitionRuntime first(firstOffsets, descriptor);
    RowPartitionRuntime second(secondOffsets, descriptor);

    first.setHostOffsets({0, 2, 2, 5, 6});   // lengths [2, 0, 3, 1]
    second.setHostOffsets({0, 1, 4, 4, 6});  // lengths [1, 3, 0, 2]

    // Self-attention uses sum(length^2); cross-attention uses sum(q_i * k_i).
    RowPartitionRuntime::registerLogicalWorkRowPartitionPair(firstOffsets, firstOffsets);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostSumSquaredRowLengthsIfAvailable(firstOffsets), 14U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostRowLengthProductSumIfAvailable(firstOffsets, firstOffsets), 14U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostRowLengthProductSumForPrefixIfAvailable(firstOffsets, firstOffsets, 0), 0U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostRowLengthProductSumForPrefixIfAvailable(firstOffsets, firstOffsets, 2), 4U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostRowLengthProductSumForPrefixIfAvailable(firstOffsets, firstOffsets, 3), 13U);

    RowPartitionRuntime::registerLogicalWorkRowPartitionPair(firstOffsets, secondOffsets);
    RowPartitionRuntime::registerLogicalWorkRowPartitionPair(firstOffsets, secondOffsets);  // deduplicated
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostRowLengthProductSumIfAvailable(firstOffsets, secondOffsets), 4U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostRowLengthProductSumForPrefixIfAvailable(firstOffsets, secondOffsets, 1), 2U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostRowLengthProductSumForPrefixIfAvailable(firstOffsets, secondOffsets, 3), 2U);

    // Updating only one side refreshes an exact pairing against the partner's
    // current publication without a later telemetry scan.
    first.setHostOffsets({0, 1, 3, 3, 7});  // lengths [1, 2, 0, 4]
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostSumSquaredRowLengthsIfAvailable(firstOffsets), 21U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostRowLengthProductSumIfAvailable(firstOffsets, secondOffsets), 15U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostRowLengthProductSumForPrefixIfAvailable(firstOffsets, secondOffsets, 2), 7U);

    // Updating the partner invalidates the first side's older generation; the
    // newly published side carries the exact current pair summary instead.
    second.setHostOffsets({0, 2, 3, 6, 6});  // lengths [2, 1, 3, 0]
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostRowLengthProductSumIfAvailable(firstOffsets, secondOffsets), 4U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostRowLengthProductSumForPrefixIfAvailable(firstOffsets, secondOffsets, 2), 4U);

    // Normal training stamps before the first batch publishes host metadata. A
    // pre-registered pair becomes exact as soon as both partitions arrive.
    Tensor futureFirstOffsets(cpuPlacement, descriptor.getOffsetsDescriptor());
    Tensor futureSecondOffsets(cpuPlacement, descriptor.getOffsetsDescriptor());
    RowPartitionRuntime futureFirst(futureFirstOffsets, descriptor);
    RowPartitionRuntime futureSecond(futureSecondOffsets, descriptor);
    RowPartitionRuntime::registerLogicalWorkRowPartitionPair(futureFirstOffsets, futureSecondOffsets);
    futureFirst.setHostOffsets({0, 3, 3, 4, 6});   // lengths [3, 0, 1, 2]
    EXPECT_FALSE(RowPartitionRuntime::getPublishedHostRowLengthProductSumIfAvailable(
                     futureFirstOffsets, futureSecondOffsets)
                     .has_value());
    futureSecond.setHostOffsets({0, 1, 3, 6, 6});  // lengths [1, 2, 3, 0]
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostRowLengthProductSumIfAvailable(
                  futureFirstOffsets, futureSecondOffsets),
              6U);
    EXPECT_EQ(RowPartitionRuntime::getPublishedHostRowLengthProductSumForPrefixIfAvailable(
                  futureFirstOffsets, futureSecondOffsets, 2),
              3U);
}

TEST(RowPartition, CanonicalAndBackendOffsetDTypePoliciesAreExplicitlyDistinct) {
    EXPECT_EQ(kDefaultRowPartitionOffsetDataType, DataType::UINT32);
    EXPECT_TRUE(isCanonicalRowPartitionOffsetDataType(DataType::UINT32));
    EXPECT_TRUE(isCanonicalRowPartitionOffsetDataType(DataType::UINT64));
    EXPECT_FALSE(isCanonicalRowPartitionOffsetDataType(DataType::INT32));
    EXPECT_TRUE(canonicalRowPartitionOffsetCanRepresent(DataType::UINT32, std::numeric_limits<uint32_t>::max()));
    EXPECT_FALSE(canonicalRowPartitionOffsetCanRepresent(
        DataType::UINT32, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1ULL));
    EXPECT_TRUE(isCudnnRaggedOffsetDataType(DataType::INT32));
    EXPECT_FALSE(isCudnnRaggedOffsetDataType(DataType::UINT32));
    EXPECT_TRUE(isCudnnCtcLengthDataType(DataType::INT32));
}

TEST(RowPartition, RuntimeExtentBuildsFromOffsetsWithStaticCapacityAndTrailingElements) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor offsets = makeGpuVector<uint64_t>({0ULL, 1ULL, 4ULL}, stream);
    RaggedRuntimeExtent extent = raggedRuntimeExtentFromOffsets(offsets, 2, 9, 7);

    EXPECT_TRUE(extent.isInitialized());
    EXPECT_EQ(extent.activeValueCount.pointer<uint64_t>(), offsets.getMemPtr<uint64_t>() + 2);
    EXPECT_EQ(extent.maxActiveValues, 9ULL);
    EXPECT_EQ(extent.elementsPerValue, 7ULL);
    EXPECT_EQ(extent.maxLaunchElements(), 63ULL);
    EXPECT_EQ(extent.maxGridDimX(16), 4U);
}

TEST(RowPartition, RaggedTensorRuntimeExtentDerivesTrailingElementsPerValue) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor values(gpuPlacement, TensorDescriptor(DataType::FP32, {9, 3, 4}));
    Tensor offsets = makeGpuVector<uint32_t>({0U, 2U, 5U}, stream);
    RaggedTensor ragged(values, offsets);
    ragged.getRowPartitionRuntime().setHostOffsets({0, 2, 5});

    const RaggedRuntimeExtent extent = ragged.getRuntimeExtent();
    EXPECT_EQ(extent.maxActiveValues, 9ULL);
    EXPECT_EQ(extent.elementsPerValue, 12ULL);
    EXPECT_EQ(extent.maxLaunchElements(), 108ULL);
    EXPECT_EQ(extent.activeValueCount.pointer<uint32_t>(), offsets.getMemPtr<uint32_t>() + 2);
}

TEST(RowPartition, RaggedTensorRuntimeExtentRequiresAuthoritativeHostPartition) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor values(gpuPlacement, TensorDescriptor(DataType::FP32, {9, 3}));
    Tensor offsets = makeGpuVector<uint32_t>({0U, 2U, 5U}, stream);
    RaggedTensor ragged(values, offsets);

    EXPECT_THROW((void)ragged.getRuntimeExtent(), std::runtime_error);
}

TEST(RowPartition, RuntimeExtentRejectsInvalidStaticCapacityAndElementsPerValue) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor offsets = makeGpuVector<uint32_t>({0U, 1U}, stream);
    EXPECT_THROW(static_cast<void>(raggedRuntimeExtentFromOffsets(offsets, 1, 0, 1)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(raggedRuntimeExtentFromOffsets(offsets, 1, 1, 0)), std::invalid_argument);
}

template <typename OffsetT>
void expectR10LMetricStructuralHelpersDType() {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    // The final two rows deliberately contain values that belong to an invalid
    // logical tail batch. Clamping must make those rows empty without touching
    // packed values, and active-scalar counting must stop at offsets[2].
    Tensor offsets = makeGpuVector<OffsetT>({OffsetT{0}, OffsetT{2}, OffsetT{5}, OffsetT{8}, OffsetT{9}}, stream);
    Tensor clamped(gpuPlacement, TensorDescriptor(dtypeFor<OffsetT>(), {5}));
    Tensor activeScalarCount(gpuPlacement, TensorDescriptor(DataType::FP32, {1}));

    rowPartitionClampOffsetsToValidRows(offsets, clamped, 4, 2, stream);
    rowPartitionActiveScalarCount(offsets, activeScalarCount, 2, 3, stream);
    stream.synchronize();

    EXPECT_EQ(copyGpuVector<OffsetT>(clamped, stream),
              (std::vector<OffsetT>{OffsetT{0}, OffsetT{2}, OffsetT{5}, OffsetT{5}, OffsetT{5}}));
    const std::vector<float> count = copyGpuVector<float>(activeScalarCount, stream);
    ASSERT_EQ(count.size(), 1U);
    EXPECT_FLOAT_EQ(count.front(), 15.0F);
}

TEST(RowPartition, R10LMetricStructuralHelpersUint32) { expectR10LMetricStructuralHelpersDType<uint32_t>(); }

TEST(RowPartition, R10LMetricStructuralHelpersUint64) { expectR10LMetricStructuralHelpersDType<uint64_t>(); }

TEST(RowPartition, OffsetsToLengthsUint32) { expectOffsetsToLengthsDType<uint32_t>(); }

TEST(RowPartition, OffsetsToLengthsUint64) { expectOffsetsToLengthsDType<uint64_t>(); }

TEST(RowPartition, OffsetsToInt32LengthsCheckedUint32) { expectOffsetsToInt32LengthsCheckedDType<uint32_t>(); }

TEST(RowPartition, OffsetsToInt32LengthsCheckedUint64) { expectOffsetsToInt32LengthsCheckedDType<uint64_t>(); }

TEST(RowPartition, OffsetsToInt32LengthsCheckedReportsMalformedPartitionAndZerosAllLengths) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor offsets = makeGpuVector<uint32_t>({1U, 3U, 2U, 9U}, stream);
    Tensor lengths = makeGpuVector<int32_t>({91, 92, 93}, stream);
    Tensor errorBits = makeGpuVector<uint32_t>({0xffffffffU}, stream);

    rowPartitionOffsetsToInt32LengthsChecked(offsets, lengths, errorBits, 3, 8, 8, stream);
    stream.synchronize();

    const uint32_t expected = static_cast<uint32_t>(ROW_PARTITION_OFFSETS_MUST_START_AT_ZERO) |
                              static_cast<uint32_t>(ROW_PARTITION_OFFSETS_MUST_BE_MONOTONIC) |
                              static_cast<uint32_t>(ROW_PARTITION_OFFSETS_EXCEED_CAPACITY);
    EXPECT_EQ(copyGpuVector<uint32_t>(errorBits, stream), (std::vector<uint32_t>{expected}));
    EXPECT_EQ(copyGpuVector<int32_t>(lengths, stream), (std::vector<int32_t>{0, 0, 0}));
}

TEST(RowPartition, OffsetsToInt32LengthsCheckedReportsBackendMaximumAndZerosAllLengths) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor offsets = makeGpuVector<uint64_t>({0ULL, 3ULL, 5ULL}, stream);
    Tensor lengths = makeGpuVector<int32_t>({81, 82}, stream);
    Tensor errorBits = makeGpuVector<uint32_t>({0U}, stream);

    rowPartitionOffsetsToInt32LengthsChecked(offsets, lengths, errorBits, 2, 5, 2, stream);
    stream.synchronize();

    EXPECT_EQ(copyGpuVector<uint32_t>(errorBits, stream),
              (std::vector<uint32_t>{static_cast<uint32_t>(ROW_PARTITION_ROW_LENGTH_EXCEEDS_MAX)}));
    EXPECT_EQ(copyGpuVector<int32_t>(lengths, stream), (std::vector<int32_t>{0, 0}));
}

TEST(RowPartition, OffsetsToInt32LengthsCheckedReportsInt32OverflowWithoutLargeAllocation) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const uint64_t tooLargeForInt32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1ULL;
    Tensor offsets = makeGpuVector<uint64_t>({0ULL, tooLargeForInt32}, stream);
    Tensor lengths = makeGpuVector<int32_t>({73}, stream);
    Tensor errorBits = makeGpuVector<uint32_t>({0U}, stream);

    rowPartitionOffsetsToInt32LengthsChecked(
        offsets, lengths, errorBits, 1, tooLargeForInt32, std::numeric_limits<uint64_t>::max(), stream);
    stream.synchronize();

    EXPECT_EQ(copyGpuVector<uint32_t>(errorBits, stream),
              (std::vector<uint32_t>{static_cast<uint32_t>(ROW_PARTITION_ROW_LENGTH_EXCEEDS_INT32)}));
    EXPECT_EQ(copyGpuVector<int32_t>(lengths, stream), (std::vector<int32_t>{0}));
}

TEST(RowPartition, OffsetsToRowIdsLeavesUnusedCapacityUntouched) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor offsets = makeGpuVector<uint32_t>({0U, 2U, 2U, 5U}, stream);
    Tensor rowIds = makeGpuVector<uint32_t>({999U, 999U, 999U, 999U, 999U, 999U, 999U}, stream);

    rowPartitionOffsetsToRowIds(offsets, rowIds, 3, 7, stream);
    stream.synchronize();

    EXPECT_EQ(copyGpuVector<uint32_t>(rowIds, stream), (std::vector<uint32_t>{0U, 0U, 2U, 2U, 2U, 999U, 999U}));
}

TEST(RowPartition, ValidateOffsetsDebugReportsBitMaskWithoutHostSyncInsideCall) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor offsets = makeGpuVector<uint32_t>({1U, 3U, 2U, 9U}, stream);
    Tensor errorBits(gpuPlacement, TensorDescriptor(DataType::UINT32, {1}));

    rowPartitionValidateOffsetsDebug(offsets, errorBits, 3, 8, stream);
    stream.synchronize();

    const uint32_t expected = static_cast<uint32_t>(ROW_PARTITION_OFFSETS_MUST_START_AT_ZERO) |
                              static_cast<uint32_t>(ROW_PARTITION_OFFSETS_MUST_BE_MONOTONIC) |
                              static_cast<uint32_t>(ROW_PARTITION_OFFSETS_EXCEED_CAPACITY);
    EXPECT_EQ(copyGpuVector<uint32_t>(errorBits, stream), (std::vector<uint32_t>{expected}));
}

TEST(RowPartition, ValidateOffsetsDebugReturnsZeroForValidOffsets) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor offsets = makeGpuVector<uint64_t>({0ULL, 0ULL, 3ULL, 3ULL, 8ULL}, stream);
    Tensor errorBits(gpuPlacement, TensorDescriptor(DataType::UINT32, {1}));

    rowPartitionValidateOffsetsDebug(offsets, errorBits, 4, 8, stream);
    stream.synchronize();

    EXPECT_EQ(copyGpuVector<uint32_t>(errorBits, stream), (std::vector<uint32_t>{0U}));
}

TEST(RowPartition, RejectsSignedLengthAndOffsetDTypes) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor offsets = makeGpuVector<int32_t>({0, 1, 3, 6}, stream);
    Tensor lengths(gpuPlacement, TensorDescriptor(DataType::INT32, {3}));

    EXPECT_THROW(rowPartitionOffsetsToLengths(offsets, lengths, 3, stream), std::invalid_argument);
}

TEST(RowPartition, OffsetsToRopePositionIdsWritesOnlyLogicalActiveCapacity) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor offsets = makeGpuVector<uint32_t>({0U, 2U, 2U, 5U}, stream);
    Tensor origins = makeGpuVector<int32_t>({10, 20, 30}, stream);
    Tensor positions(gpuPlacement, TensorDescriptor(DataType::FP32, {7}));
    positions.fill(999.0, stream);

    rowPartitionOffsetsToRopePositionIds(offsets, &origins, 123, positions, 3, 7, stream);
    stream.synchronize();

    // This is a write-boundary assertion for the helper, not a semantic assertion
    // about ragged tail contents: rows outside offsets[B] must simply be untouched.
    EXPECT_EQ(copyGpuVector<float>(positions, stream),
              (std::vector<float>{10.0f, 11.0f, 30.0f, 31.0f, 32.0f, 999.0f, 999.0f}));

    Tensor shorterOffsets = makeGpuVector<uint32_t>({0U, 1U, 1U, 3U}, stream);
    rowPartitionOffsetsToRopePositionIds(shorterOffsets, &origins, 123, positions, 3, 7, stream);
    stream.synchronize();
    EXPECT_EQ(copyGpuVector<float>(positions, stream),
              (std::vector<float>{10.0f, 30.0f, 31.0f, 31.0f, 32.0f, 999.0f, 999.0f}));
}

// Rows spread over blocks: a row of 70,001 values (dozens of 1,024-value chunks), runs of empty and one-value rows that
// cross chunk boundaries, then the same offsets with a capacity below offsets[B] (values from the capacity on are not
// written). Against the host rule, origin(r) + i - offsets[r].
TEST(RowPartition, OffsetsToRopePositionIdsSpreadsRowsOverBlocks) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    std::vector<uint64_t> offsetValues{0};
    std::vector<int32_t> originValues;
    auto addRow = [&](uint64_t length, int32_t origin) {
        offsetValues.push_back(offsetValues.back() + length);
        originValues.push_back(origin);
    };
    addRow(70001, -5);
    for (uint32_t r = 0; r < 3000; ++r) addRow(r % 4 == 0 ? 0 : (r % 7 == 0 ? 600 : 1), static_cast<int32_t>(r));
    addRow(5000, 1 << 20);
    const uint64_t batch = originValues.size();
    const uint64_t total = offsetValues.back();

    Tensor offsets = makeGpuVector<uint64_t>(offsetValues, stream);
    Tensor origins = makeGpuVector<int32_t>(originValues, stream);
    for (const uint64_t capacity : {total + 37, total - 2500}) {
        SCOPED_TRACE("capacity " + std::to_string(capacity));
        Tensor positions(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity}));
        positions.fill(-1.0, stream);
        rowPartitionOffsetsToRopePositionIds(offsets, &origins, 0, positions, batch, capacity, stream);
        stream.synchronize();

        std::vector<float> expected(capacity, -1.0f);
        for (uint64_t r = 0; r < batch; ++r) {
            for (uint64_t i = offsetValues[r]; i < offsetValues[r + 1] && i < capacity; ++i)
                expected[i] = static_cast<float>(static_cast<int64_t>(originValues[r]) + static_cast<int64_t>(i - offsetValues[r]));
        }
        const std::vector<float> actual = copyGpuVector<float>(positions, stream);
        ASSERT_EQ(actual.size(), expected.size());
        uint64_t mismatches = 0;
        for (uint64_t i = 0; i < capacity; ++i) {
            if (actual[i] != expected[i] && ++mismatches <= 5) ADD_FAILURE() << "value " << i << ": " << actual[i] << ", expected " << expected[i];
        }
        EXPECT_EQ(mismatches, 0u);
    }
}

TEST(RowPartition, OffsetsToRopePositionIdsResetsScalarOriginAtEveryRaggedRow) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor offsets = makeGpuVector<uint64_t>({0ULL, 2ULL, 4ULL}, stream);
    Tensor positions(gpuPlacement, TensorDescriptor(DataType::FP32, {4}));

    rowPartitionOffsetsToRopePositionIds(offsets, nullptr, 7, positions, 2, 4, stream);
    stream.synchronize();

    EXPECT_EQ(copyGpuVector<float>(positions, stream), (std::vector<float>{7.0f, 8.0f, 7.0f, 8.0f}));
}
