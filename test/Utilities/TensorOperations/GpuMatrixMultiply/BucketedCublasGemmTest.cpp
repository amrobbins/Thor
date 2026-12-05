#include "Utilities/TensorOperations/GpuMatrixMultiply/BucketedCublasGemm.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/GuardedDeviceTensor.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/RaggedMatmulCapacityBuckets.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

constexpr uint64_t kFullRows = 66;
constexpr uint64_t kInner = 16;
constexpr uint64_t kOutput = 8;
constexpr float kSentinel = -777.0f;

BucketedCublasGemmShape forwardShape() {
    return BucketedCublasGemmShape{static_cast<int>(kFullRows),
                                   static_cast<int>(kInner),
                                   static_cast<int>(kInner),
                                   static_cast<int>(kOutput),
                                   static_cast<int>(kInner),
                                   static_cast<int>(kOutput),
                                   static_cast<int>(kOutput),
                                   static_cast<int>(kOutput),
                                   false,
                                   false,
                                   false};
}

void fillInputs(float *A, float *B) {
    for (uint64_t row = 0; row < kFullRows; ++row) {
        for (uint64_t col = 0; col < kInner; ++col) {
            A[row * kInner + col] = static_cast<float>(static_cast<int>(row % 11) - 5) * 0.125f + static_cast<float>(col) * 0.03125f;
        }
    }
    for (uint64_t row = 0; row < kInner; ++row) {
        for (uint64_t col = 0; col < kOutput; ++col) {
            B[row * kOutput + col] = static_cast<float>(static_cast<int>((row + 2 * col) % 7) - 3) * 0.0625f;
        }
    }
}

float referenceValue(const float *A, const float *B, uint64_t row, uint64_t col) {
    float value = 0.0f;
    for (uint64_t k = 0; k < kInner; ++k) {
        value += A[row * kInner + k] * B[k * kOutput + col];
    }
    return value;
}

}  // namespace

TEST(BucketedCublasGemm, RowsABindingUsesSelectedCachedDescriptorAgainstFullCapacityAllocation) {
    ScopedGpu scopedGpu(0);
    Stream stream(0);
    auto& cublas = CublasMatrixMultiply::instance();
    cublas.clearOptimalKernelSelectionCacheForTests();

    BucketedCublasGemm gemm = BucketedCublasGemm::build(0,
                                                        kFullRows,
                                                        forwardShape(),
                                                        BucketedCublasGemmRowBinding::RowsA,
                                                        CublasMatrixMultiply::MatmulDataTypes::same(DataType::FP32));
    const size_t selectionsAfterFirstFamily = cublas.cachedOptimalKernelSelectionCountForTests();
    ASSERT_GT(selectionsAfterFirstFamily, 0u);

    BucketedCublasGemm peer = BucketedCublasGemm::build(0,
                                                        kFullRows,
                                                        forwardShape(),
                                                        BucketedCublasGemmRowBinding::RowsA,
                                                        CublasMatrixMultiply::MatmulDataTypes::same(DataType::FP32));
    EXPECT_EQ(cublas.cachedOptimalKernelSelectionCountForTests(), selectionsAfterFirstFamily);
    for (const uint64_t activeRows : {0u, 20u, 33u, 65u}) {
        EXPECT_EQ(gemm.getSelectedKernelSelectionForTests(activeRows), peer.getSelectedKernelSelectionForTests(activeRows));
        EXPECT_NE(gemm.getSelectedExecutionStateIdForTests(activeRows), peer.getSelectedExecutionStateIdForTests(activeRows));
    }
    const uint64_t materializationsAfterFamilies = CublasKernel::materializationCountForTests();
    cublas.clearOptimalKernelSelectionCacheForTests();
    ASSERT_EQ(cublas.cachedOptimalKernelSelectionCountForTests(), 0u);

    EXPECT_EQ(gemm.getCapacityBuckets(), (std::vector<uint64_t>{8, 16, 32, 64, 66}));
    EXPECT_EQ(gemm.getSelectedCapacityRows(0), 8U);
    EXPECT_EQ(gemm.getSelectedCapacityRows(7), 8U);
    EXPECT_EQ(gemm.getSelectedCapacityRows(9), 16U);
    EXPECT_EQ(gemm.getSelectedCapacityRows(20), 32U);
    EXPECT_EQ(gemm.getSelectedCapacityRows(32), 32U);
    EXPECT_EQ(gemm.getSelectedCapacityRows(33), 64U);

    const CublasKernelRequirement smallRequirement = gemm.getSelectedKernelRequirement(20);
    EXPECT_EQ(smallRequirement.kernelRequirement.rowsA, 32);
    EXPECT_EQ(smallRequirement.kernelRequirement.rowsB, static_cast<int>(kInner));

    const CublasKernelRequirement largeRequirement = gemm.getSelectedKernelRequirement(33);
    EXPECT_EQ(largeRequirement.kernelRequirement.rowsA, 64);
    const CublasKernelRequirement fullRequirement = gemm.getSelectedKernelRequirement(65);
    EXPECT_EQ(fullRequirement.kernelRequirement.rowsA, static_cast<int>(kFullRows));

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

    TensorDescriptor ADescriptor(DataType::FP32, {kFullRows, kInner});
    TensorDescriptor BDescriptor(DataType::FP32, {kInner, kOutput});
    TensorDescriptor outputDescriptor(DataType::FP32, {kFullRows, kOutput});

    Tensor A(cpuPlacement, ADescriptor);
    Tensor B(cpuPlacement, BDescriptor);
    Tensor C(cpuPlacement, outputDescriptor);
    Tensor D(cpuPlacement, outputDescriptor);
    Tensor DAfter(cpuPlacement, outputDescriptor);
    Tensor ADevice(gpuPlacement, ADescriptor);
    Tensor BDevice(gpuPlacement, BDescriptor);
    Tensor CDevice(gpuPlacement, outputDescriptor);
    Tensor DDevice(gpuPlacement, outputDescriptor);

    float *AMem = static_cast<float *>(A.getMemPtr());
    float *BMem = static_cast<float *>(B.getMemPtr());
    float *CMem = static_cast<float *>(C.getMemPtr());
    float *DMem = static_cast<float *>(D.getMemPtr());
    fillInputs(AMem, BMem);
    for (uint64_t i = 0; i < kFullRows * kOutput; ++i) {
        CMem[i] = 0.0f;
        DMem[i] = kSentinel;
    }

    ADevice.copyFromAsync(A, stream);
    BDevice.copyFromAsync(B, stream);
    CDevice.copyFromAsync(C, stream);
    DDevice.copyFromAsync(D, stream);

    std::optional<Tensor> workspace;
    if (gemm.getWorkspaceSizeInBytes() > 0) {
        workspace = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {gemm.getWorkspaceSizeInBytes()}));
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    ASSERT_EQ(gemm.launchUncheckedPrevalidated(20, ADevice, BDevice, CDevice, DDevice, workspace, &alpha, &beta, stream),
              CUBLAS_STATUS_SUCCESS);

    DAfter.copyFromAsync(DDevice, stream);
    stream.synchronize();

    const float *afterSmall = static_cast<const float *>(DAfter.getMemPtr());
    for (uint64_t row = 0; row < 32; ++row) {
        for (uint64_t col = 0; col < kOutput; ++col) {
            EXPECT_NEAR(afterSmall[row * kOutput + col], referenceValue(AMem, BMem, row, col), 1.0e-4f);
        }
    }
    for (uint64_t row = 32; row < kFullRows; ++row) {
        for (uint64_t col = 0; col < kOutput; ++col) {
            EXPECT_EQ(afterSmall[row * kOutput + col], kSentinel)
                << "row " << row << " col " << col << " changed beyond the selected M=32 descriptor";
        }
    }

    DDevice.copyFromAsync(D, stream);
    ASSERT_EQ(gemm.launchUncheckedPrevalidated(33, ADevice, BDevice, CDevice, DDevice, workspace, &alpha, &beta, stream),
              CUBLAS_STATUS_SUCCESS);
    DAfter.copyFromAsync(DDevice, stream);
    stream.synchronize();

    const float *afterLarge = static_cast<const float *>(DAfter.getMemPtr());
    for (uint64_t row = 0; row < 64; ++row) {
        for (uint64_t col = 0; col < kOutput; ++col) {
            EXPECT_NEAR(afterLarge[row * kOutput + col], referenceValue(AMem, BMem, row, col), 1.0e-4f);
        }
    }
    for (uint64_t row = 64; row < kFullRows; ++row) {
        for (uint64_t col = 0; col < kOutput; ++col) {
            EXPECT_EQ(afterLarge[row * kOutput + col], kSentinel)
                << "row " << row << " col " << col << " changed beyond the selected M=64 descriptor";
        }
    }

    EXPECT_EQ(CublasKernel::materializationCountForTests(), materializationsAfterFamilies)
        << "Bucketed cuBLASLt runtime must use the prebuilt executable family without rematerializing kernels.";
    EXPECT_EQ(cublas.cachedOptimalKernelSelectionCountForTests(), 0u)
        << "Bucketed cuBLASLt runtime must not consult/repopulate the global selection family.";
}

TEST(BucketedCublasGemm, RowsAAndRowsBBindingBucketsTheRawReductionRowsTogether) {
    ScopedGpu scopedGpu(0);

    const BucketedCublasGemmShape weightGradientShape{static_cast<int>(kFullRows),
                                                       static_cast<int>(kInner),
                                                       static_cast<int>(kFullRows),
                                                       static_cast<int>(kOutput),
                                                       static_cast<int>(kInner),
                                                       static_cast<int>(kOutput),
                                                       static_cast<int>(kOutput),
                                                       static_cast<int>(kOutput),
                                                       true,
                                                       false,
                                                       false};

    BucketedCublasGemm gemm = BucketedCublasGemm::build(0,
                                                        kFullRows,
                                                        weightGradientShape,
                                                        BucketedCublasGemmRowBinding::RowsAAndRowsB,
                                                        CublasMatrixMultiply::MatmulDataTypes::same(DataType::FP32));

    const BucketedCublasGemmShape smallShape = gemm.getSelectedShape(20);
    EXPECT_EQ(smallShape.rowsA, 32);
    EXPECT_EQ(smallShape.rowsB, 32);
    EXPECT_TRUE(smallShape.transposeA);

    const CublasKernelRequirement smallRequirement = gemm.getSelectedKernelRequirement(20);
    EXPECT_EQ(smallRequirement.kernelRequirement.rowsA, 32);
    EXPECT_EQ(smallRequirement.kernelRequirement.rowsB, 32);
    EXPECT_TRUE(smallRequirement.kernelRequirement.transposeA);

    const BucketedCublasGemmShape largeShape = gemm.getSelectedShape(33);
    EXPECT_EQ(largeShape.rowsA, 64);
    EXPECT_EQ(largeShape.rowsB, 64);

    const BucketedCublasGemmShape fullShape = gemm.getSelectedShape(65);
    EXPECT_EQ(fullShape.rowsA, static_cast<int>(kFullRows));
    EXPECT_EQ(fullShape.rowsB, static_cast<int>(kFullRows));
}

// A GEMM by column group (a grouped convolution's three GEMMs): one cuBLASLt batch a bucket, every packed-row operand a
// column block of its rows, the output too. The three GEMMs of a `rows`-row capacity at `active` rows, which fall in the
// bucket of `bucket` rows.
void expectColumnGroupsMultiply(uint64_t rows, uint64_t active, uint64_t bucket) {
    ScopedGpu scopedGpu(0);
    Stream stream(0);
    constexpr uint64_t groups = 3, k = 5, n = 4;
    // A bucket under kMinStridedBatchRows rows (only a capacity under it has one) multiplies that many rows of
    // zero-padded copies.
    const bool padded = bucket < BucketedCublasGemm::kMinStridedBatchRows;
    const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

    std::vector<float> x(rows * groups * k), w(groups * k * n), p(rows * groups * n);
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(static_cast<int>((i * 7) % 13) - 6) * 0.125f;
    for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<float>(static_cast<int>((i * 5) % 11) - 5) * 0.0625f;
    for (size_t i = 0; i < p.size(); ++i) p[i] = static_cast<float>(static_cast<int>((i * 3) % 17) - 8) * 0.03125f;

    const auto run = [&](BucketedCublasGemmRowBinding binding,
                         uint32_t colsA,
                         uint32_t other,
                         bool transposeB,
                         const std::vector<float>& a,
                         const std::vector<float>& b,
                         uint64_t dElements) {
        const BucketedCublasGemm::ColumnGroupGemm form = BucketedCublasGemm::columnGroupGemm(rows, binding, groups, colsA, other, transposeB);
        BucketedCublasGemm gemm = BucketedCublasGemm::build(
            0, rows, form.shape, binding, CublasMatrixMultiply::MatmulDataTypes::same(DataType::FP32), false, {}, form.batchConfig);
        EXPECT_EQ(gemm.getSelectedShape(active).rowsA, static_cast<int>(bucket));
        EXPECT_EQ(gemm.isPaddedToBatchMinimum(active), padded);
        EXPECT_EQ(gemm.getSelectedKernelRequirement(active).kernelRequirement.batchConfig, form.batchConfig);
        EXPECT_EQ(gemm.getSelectedKernelRequirement(active).kernelRequirement.rowsA,
                  static_cast<int>(padded ? BucketedCublasGemm::kMinStridedBatchRows : bucket));
        EXPECT_NO_THROW(gemm.requireOperandAlignment(Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, {a.size()})),
                                                     Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, {b.size()})),
                                                     Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, {dElements})),
                                                     Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, {dElements}))));

        const auto toDevice = [&](const std::vector<float>& values) {
            Tensor host(cpuPlacement, TensorDescriptor(DataType::FP32, {values.size()}));
            std::copy(values.begin(), values.end(), static_cast<float*>(host.getMemPtr()));
            Tensor device(gpuPlacement, TensorDescriptor(DataType::FP32, {values.size()}));
            device.copyFromAsync(host, stream);
            stream.synchronize();
            return device;
        };
        Tensor aDevice = toDevice(a), bDevice = toDevice(b), dDevice = toDevice(std::vector<float>(dElements, kSentinel));
        std::optional<Tensor> workspace;
        if (gemm.getWorkspaceSizeInBytes() > 0) {
            workspace = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {gemm.getWorkspaceSizeInBytes()}));
        }
        const float alpha = 1.0f, beta = 0.0f;
        EXPECT_EQ(gemm.launchUncheckedPrevalidated(active, aDevice, bDevice, dDevice, dDevice, workspace, &alpha, &beta, stream),
                  CUBLAS_STATUS_SUCCESS);
        Tensor host(cpuPlacement, TensorDescriptor(DataType::FP32, {dElements}));
        host.copyFromAsync(dDevice, stream);
        stream.synchronize();
        const float* values = static_cast<const float*>(host.getMemPtr());
        return std::vector<float>(values, values + dElements);
    };

    {
        SCOPED_TRACE("planes from the input: D[:, j n ...] = X[:, j k ...] x W_j");
        const std::vector<float> d = run(BucketedCublasGemmRowBinding::RowsA, k, n, false, x, w, rows * groups * n);
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint64_t j = 0; j < groups; ++j) {
                for (uint64_t q = 0; q < n; ++q) {
                    if (r >= bucket) {
                        ASSERT_EQ(d[r * groups * n + j * n + q], kSentinel) << "row " << r << " is past the bucket";
                        continue;
                    }
                    float expected = 0.0f;
                    for (uint64_t c = 0; c < k; ++c) expected += x[r * groups * k + j * k + c] * w[(j * k + c) * n + q];
                    ASSERT_NEAR(d[r * groups * n + j * n + q], expected, 1.0e-4f) << "row " << r << " group " << j << " column " << q;
                }
            }
        }
    }
    {
        SCOPED_TRACE("the input's gradient: D[:, j k ...] = dP[:, j n ...] x W_j^T");
        const std::vector<float> d = run(BucketedCublasGemmRowBinding::RowsA, n, k, true, p, w, rows * groups * k);
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint64_t j = 0; j < groups; ++j) {
                for (uint64_t c = 0; c < k; ++c) {
                    if (r >= bucket) {
                        ASSERT_EQ(d[r * groups * k + j * k + c], kSentinel) << "row " << r << " is past the bucket";
                        continue;
                    }
                    float expected = 0.0f;
                    for (uint64_t q = 0; q < n; ++q) expected += p[r * groups * n + j * n + q] * w[(j * k + c) * n + q];
                    ASSERT_NEAR(d[r * groups * k + j * k + c], expected, 1.0e-4f) << "row " << r << " group " << j << " column " << c;
                }
            }
        }
    }
    {
        SCOPED_TRACE("the filter's gradient: D_j = X[:, j k ...]^T x dP[:, j n ...] over the bucket's rows");
        const std::vector<float> d = run(BucketedCublasGemmRowBinding::RowsAAndRowsB, k, n, false, x, p, groups * k * n);
        for (uint64_t j = 0; j < groups; ++j) {
            for (uint64_t c = 0; c < k; ++c) {
                for (uint64_t q = 0; q < n; ++q) {
                    float expected = 0.0f;
                    for (uint64_t r = 0; r < bucket; ++r) expected += x[r * groups * k + j * k + c] * p[r * groups * n + j * n + q];
                    ASSERT_NEAR(d[(j * k + c) * n + q], expected, 1.0e-3f) << "group " << j << " row " << c << " column " << q;
                }
            }
        }
    }
}

// A bucket of kMinStridedBatchRows rows runs the strided batch.
TEST(BucketedCublasGemm, ColumnGroupsMultiplyColumnBlocksOfThePackedRows) { expectColumnGroupsMultiply(200, 100, 128); }

// cuBLASLt reads far past an input addressed as column blocks when it has fewer than 128 rows, so a strided batch's
// smallest bucket is 128 rows: fewer active rows run it on the operands themselves (rows 40 to 127 of a 200-row
// capacity sanitized like any bucket's), and only a capacity under 128 rows has a smaller bucket, which multiplies 128
// rows of zero-padded copies and reads and writes the bucket's rows and no others.
TEST(BucketedCublasGemm, AStridedBatchIsNeverGivenFewerThanTheBatchMinimumOfRows) {
    EXPECT_EQ(BucketedCublasGemm::kMinStridedBatchRows, 128u);
    expectColumnGroupsMultiply(200, 40, 128);
    expectColumnGroupsMultiply(200, 1, 128);
    expectColumnGroupsMultiply(200, 129, 200);
    expectColumnGroupsMultiply(66, 66, 66);
    expectColumnGroupsMultiply(66, 20, 66);
    expectColumnGroupsMultiply(66, 5, 66);
}

// The same three GEMMs at the width of a real layer (C 512 in 8 groups, 3 taps, BF16): every bucket's selection
// contest runs, and the family multiplies right at 16 and 64 active rows (both in the 128-row bucket), at 128 and at
// full capacity. Tests at a few channels never reached the fault above.
TEST(BucketedCublasGemm, ColumnGroupFamiliesBuildAndMultiplyAtARealWidth) {
    ScopedGpu scopedGpu(0);
    Stream stream(0);
    constexpr uint64_t rows = 2048, groups = 8, k = 64, n = 192;
    const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

    // Small multiples of 1/8: exact in BF16, and so are their sums here.
    const auto values = [](uint64_t count, uint64_t step, uint64_t modulus) {
        std::vector<float> v(count);
        for (uint64_t i = 0; i < count; ++i) v[i] = static_cast<float>(static_cast<int>((i * step) % modulus) - static_cast<int>(modulus / 2)) * 0.125f;
        return v;
    };
    const std::vector<float> x = values(rows * groups * k, 7, 5), w = values(groups * k * n, 5, 7), p = values(rows * groups * n, 3, 5);
    const auto toDevice = [&](const std::vector<float>& host) {
        Tensor staged(cpuPlacement, TensorDescriptor(DataType::BF16, {host.size()}));
        uint16_t* bits = static_cast<uint16_t*>(staged.getMemPtr());
        for (size_t i = 0; i < host.size(); ++i) {
            uint32_t word = 0;
            std::memcpy(&word, &host[i], sizeof(word));
            bits[i] = static_cast<uint16_t>(word >> 16);
        }
        Tensor device(gpuPlacement, TensorDescriptor(DataType::BF16, {host.size()}));
        device.copyFromAsync(staged, stream);
        stream.synchronize();
        return device;
    };
    const auto toHost = [&](const Tensor& device) {
        Tensor staged(cpuPlacement, TensorDescriptor(DataType::BF16, {device.getTotalNumElements()}));
        staged.copyFromAsync(device, stream);
        stream.synchronize();
        const uint16_t* bits = static_cast<const uint16_t*>(staged.getMemPtr());
        std::vector<float> host(device.getTotalNumElements());
        for (size_t i = 0; i < host.size(); ++i) {
            const uint32_t word = static_cast<uint32_t>(bits[i]) << 16;
            std::memcpy(&host[i], &word, sizeof(word));
        }
        return host;
    };
    Tensor xDevice = toDevice(x), wDevice = toDevice(w), pDevice = toDevice(p);

    struct Form {
        const char* name;
        BucketedCublasGemmRowBinding binding;
        uint32_t colsA, other;
        bool transposeB;
        Tensor a, b;
        uint64_t dElements;
    };
    const std::vector<Form> forms = {
        {"planes from the input", BucketedCublasGemmRowBinding::RowsA, k, n, false, xDevice, wDevice, rows * groups * n},
        {"the input's gradient", BucketedCublasGemmRowBinding::RowsA, n, k, true, pDevice, wDevice, rows * groups * k},
        {"the filter's gradient", BucketedCublasGemmRowBinding::RowsAAndRowsB, k, n, false, xDevice, pDevice, groups * k * n},
    };
    for (const Form& form : forms) {
        SCOPED_TRACE(form.name);
        const BucketedCublasGemm::ColumnGroupGemm gemmForm =
            BucketedCublasGemm::columnGroupGemm(rows, form.binding, groups, form.colsA, form.other, form.transposeB);
        BucketedCublasGemm gemm = BucketedCublasGemm::build(
            0, rows, gemmForm.shape, form.binding, CublasMatrixMultiply::MatmulDataTypes::same(DataType::BF16), false, {}, gemmForm.batchConfig);
        Tensor dDevice(gpuPlacement, TensorDescriptor(DataType::BF16, {form.dElements}));
        ASSERT_NO_THROW(gemm.requireOperandAlignment(form.a, form.b, dDevice, dDevice));
        std::optional<Tensor> workspace;
        if (gemm.getWorkspaceSizeInBytes() > 0) {
            workspace = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {gemm.getWorkspaceSizeInBytes()}));
        }
        for (const uint64_t active : {uint64_t(16), uint64_t(64), uint64_t(128), rows}) {
            SCOPED_TRACE("active rows " + std::to_string(active));
            EXPECT_FALSE(gemm.isPaddedToBatchMinimum(active));
            const uint64_t selected = gemm.getSelectedCapacityRows(active);
            EXPECT_EQ(selected, std::max<uint64_t>(active, BucketedCublasGemm::kMinStridedBatchRows));
            const float alpha = 1.0f, beta = 0.0f;
            ASSERT_EQ(gemm.launchUncheckedPrevalidated(active, form.a, form.b, dDevice, dDevice, workspace, &alpha, &beta, stream),
                      CUBLAS_STATUS_SUCCESS);
            const std::vector<float> d = toHost(dDevice);
            // Entries spread over the groups, the rows and the columns.
            for (uint64_t sample = 0; sample < 257; ++sample) {
                const uint64_t j = sample % groups;
                double expected = 0.0;
                float got = 0.0f;
                if (form.binding == BucketedCublasGemmRowBinding::RowsAAndRowsB) {
                    const uint64_t c = (sample * 13) % k, q = (sample * 29) % n;
                    // Over the bucket's rows: a plan sanitizes the rows past the active ones, this test does not.
                    for (uint64_t r = 0; r < selected; ++r) expected += static_cast<double>(x[r * groups * k + j * k + c]) * p[r * groups * n + j * n + q];
                    got = d[(j * k + c) * n + q];
                } else if (form.transposeB) {
                    const uint64_t r = (sample * 31) % active, c = (sample * 13) % k;
                    for (uint64_t q = 0; q < n; ++q) expected += static_cast<double>(p[r * groups * n + j * n + q]) * w[(j * k + c) * n + q];
                    got = d[r * groups * k + j * k + c];
                } else {
                    const uint64_t r = (sample * 31) % active, q = (sample * 29) % n;
                    for (uint64_t c = 0; c < k; ++c) expected += static_cast<double>(x[r * groups * k + j * k + c]) * w[(j * k + c) * n + q];
                    got = d[r * groups * n + j * n + q];
                }
                ASSERT_NEAR(got, expected, 0.02 * std::abs(expected) + 0.05) << "sample " << sample << " group " << j;
            }
        }
    }
}

// How far cuBLASLt reads past an input at small row counts (see BucketedCublasGemm::kMinStridedBatchRows) is a property
// of the GPU and the cuBLAS build, so this checks the bound where the tests run. Every candidate algorithm of every
// bucket of the column-group GEMMs of two layers (C 512 in 32 groups, 3 taps; C 1024 in 2 groups, 3 taps) is launched
// once, in BF16, on operands that end 128 bytes (Thor's tensor contract) before unmapped memory: what a selection
// contest and a layer's own tensors may give it. A candidate that reads further faults the device, and this test (and
// the GPU work of the rest of the run) fails. The contests stop after their candidates and select nothing.
TEST(BucketedCublasGemm, ColumnGroupFamiliesReadNothingPastTheirOperands) {
    if (!GuardedDeviceTensor::supported(0)) {
        GTEST_SKIP() << "needs CUDA virtual memory support";
    }
    ScopedGpu scopedGpu(0);
    Stream stream(0);
    constexpr uint64_t guardBytes = 128;
    const float one = 1.0f, zero = 0.0f;
    const CublasMatrixMultiply::MatmulDataTypes types = CublasMatrixMultiply::MatmulDataTypes::same(DataType::BF16);
    CublasMatrixMultiply::ContestDiagnostics& diagnostics = CublasMatrixMultiply::contestDiagnosticsForTests();
    struct ResetDiagnostics {
        CublasMatrixMultiply::ContestDiagnostics& diagnostics;
        ~ResetDiagnostics() {
            diagnostics.eachCandidate = nullptr;
            diagnostics.stopAfterCandidates = false;
        }
    } reset{diagnostics};

    struct Layer {
        const char* name;
        uint64_t capacity, groups, cg, n;
    };
    for (const Layer layer : {Layer{"C 512 in 32 groups", 1024, 32, 16, 48}, Layer{"C 1024 in 2 groups", 512, 2, 512, 1536}}) {
        SCOPED_TRACE(layer.name);
        const uint64_t most = layer.capacity * layer.groups * std::max(layer.cg, layer.n) + layer.groups * layer.cg * layer.n;
        GuardedDeviceTensor ga(DataType::BF16, most, 0), gb(DataType::BF16, most, 0), gd(DataType::BF16, most, 0);
        std::optional<Tensor> workspace;
        uint64_t ran = 0;
        diagnostics.stopAfterCandidates = true;
        diagnostics.eachCandidate = [&](CublasKernel& kernel) {
            const KernelRequirement r = kernel.getCublasKernelRequirement().kernelRequirement;
            const uint64_t count = static_cast<uint64_t>(r.batchConfig.batchCount);
            const auto storage = [&](int rows, int cols, int ld, int64_t stride) {
                return (count - 1) * static_cast<uint64_t>(stride) + static_cast<uint64_t>(rows - 1) * static_cast<uint64_t>(ld) +
                       static_cast<uint64_t>(cols);
            };
            const int dRows = r.transposeA ? r.colsA : r.rowsA, dCols = r.transposeB ? r.rowsB : r.colsB;
            const uint64_t quantum = CublasOperandAlignment::of(guardBytes);
            const TensorSpan a = ga.endingBefore(storage(r.rowsA, r.colsA, r.ldA, r.batchConfig.strideA), guardBytes, quantum);
            const TensorSpan b = gb.endingBefore(storage(r.rowsB, r.colsB, r.ldB, r.batchConfig.strideB), guardBytes, quantum);
            const TensorSpan d = gd.endingBefore(storage(dRows, dCols, r.ldD, r.batchConfig.strideD), guardBytes, quantum);
            if (!kernel.getAlgorithmAlignment().satisfiedBy(CublasKernel::operandAlignmentOf(a, b, d, d))) {
                return;
            }
            const uint64_t workspaceBytes = kernel.getWorkspaceSizeInBytes(0);
            if (workspaceBytes > 0 && (!workspace.has_value() || workspace->getArraySizeInBytes() < workspaceBytes)) {
                workspace = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, 0), TensorDescriptor(DataType::UINT8, {workspaceBytes}));
            }
            if (kernel.runWithoutChecks(a, b, d, d, workspace, &one, &zero, stream) != CUBLAS_STATUS_SUCCESS) {
                return;
            }
            stream.synchronize();
            ++ran;
        };

        struct Form {
            const char* name;
            BucketedCublasGemmRowBinding binding;
            uint32_t colsA, other;
            bool transposeB;
        };
        const uint32_t cg = static_cast<uint32_t>(layer.cg), n = static_cast<uint32_t>(layer.n);
        for (const Form form : {Form{"planes", BucketedCublasGemmRowBinding::RowsA, cg, n, false},
                                Form{"input gradient", BucketedCublasGemmRowBinding::RowsA, n, cg, true},
                                Form{"filter gradient", BucketedCublasGemmRowBinding::RowsAAndRowsB, cg, n, false}}) {
            const BucketedCublasGemm::ColumnGroupGemm full = BucketedCublasGemm::columnGroupGemm(
                layer.capacity, form.binding, static_cast<uint32_t>(layer.groups), form.colsA, form.other, form.transposeB);
            for (const uint64_t bucket : makeRaggedMatmulCapacityBuckets(layer.capacity, BucketedCublasGemm::kMinStridedBatchRows)) {
                SCOPED_TRACE(std::string(form.name) + ", bucket of " + std::to_string(bucket) + " rows");
                BucketedCublasGemmShape shape = full.shape;
                shape.rowsA = static_cast<int>(bucket);
                if (form.binding == BucketedCublasGemmRowBinding::RowsAAndRowsB) {
                    shape.rowsB = static_cast<int>(bucket);
                }
                ran = 0;
                EXPECT_THROW(CublasMatrixMultiply::instance().chooseOptimalStridedBatchedGemmKernel(0,
                                                                                                      shape.rowsA,
                                                                                                      shape.colsA,
                                                                                                      shape.rowsB,
                                                                                                      shape.colsB,
                                                                                                      shape.ldA,
                                                                                                      shape.ldB,
                                                                                                      shape.ldC,
                                                                                                      shape.ldD,
                                                                                                      shape.transposeA,
                                                                                                      shape.transposeB,
                                                                                                      shape.transposeC,
                                                                                                      types,
                                                                                                      full.batchConfig),
                             CublasMatrixMultiply::ContestStopped);
                stream.synchronize();
                EXPECT_GT(ran, 0u) << "no candidate ran (a selection for this shape cached by an earlier test skips the contest)";
            }
        }
    }
}

TEST(BucketedCublasGemm, ColumnGroupShapesAreTheBatchOfTheGroups) {
    const BucketedCublasGemm::ColumnGroupGemm planes =
        BucketedCublasGemm::columnGroupGemm(1000, BucketedCublasGemmRowBinding::RowsA, 8, 64, 192);
    EXPECT_EQ(planes.shape.rowsA, 1000);
    EXPECT_EQ(planes.shape.colsA, 64);
    EXPECT_EQ(planes.shape.ldA, 512);
    EXPECT_EQ(planes.shape.rowsB, 64);
    EXPECT_EQ(planes.shape.colsB, 192);
    EXPECT_EQ(planes.shape.ldD, 1536);
    EXPECT_EQ(planes.batchConfig, CublasStridedBatchConfig::strided(8, 64, 64 * 192, 192, 192));

    const BucketedCublasGemm::ColumnGroupGemm inputGradient =
        BucketedCublasGemm::columnGroupGemm(1000, BucketedCublasGemmRowBinding::RowsA, 8, 192, 64, true);
    EXPECT_EQ(inputGradient.shape.rowsB, 64);
    EXPECT_EQ(inputGradient.shape.colsB, 192);
    EXPECT_TRUE(inputGradient.shape.transposeB);
    EXPECT_EQ(inputGradient.shape.ldA, 1536);
    EXPECT_EQ(inputGradient.shape.ldD, 512);
    EXPECT_EQ(inputGradient.batchConfig, CublasStridedBatchConfig::strided(8, 192, 64 * 192, 64, 64));

    const BucketedCublasGemm::ColumnGroupGemm filterGradient =
        BucketedCublasGemm::columnGroupGemm(1000, BucketedCublasGemmRowBinding::RowsAAndRowsB, 8, 64, 192);
    EXPECT_TRUE(filterGradient.shape.transposeA);
    EXPECT_EQ(filterGradient.shape.rowsB, 1000);
    EXPECT_EQ(filterGradient.shape.ldB, 1536);
    EXPECT_EQ(filterGradient.shape.ldD, 192);
    EXPECT_EQ(filterGradient.batchConfig, CublasStridedBatchConfig::strided(8, 64, 192, 64 * 192, 64 * 192));

    EXPECT_THROW((void)BucketedCublasGemm::columnGroupGemm(1000, BucketedCublasGemmRowBinding::RowsA, 1, 64, 192), std::invalid_argument);
    EXPECT_THROW((void)BucketedCublasGemm::columnGroupGemm(1000, BucketedCublasGemmRowBinding::RowsB, 8, 64, 192), std::invalid_argument);
    EXPECT_THROW((void)BucketedCublasGemm::columnGroupGemm(1000, BucketedCublasGemmRowBinding::RowsAAndRowsB, 8, 64, 192, true),
                 std::invalid_argument);
}

TEST(BucketedCublasGemm, RejectsFullShapeThatDoesNotMatchBoundCapacityRowsBeforeKernelSelection) {
    BucketedCublasGemmShape shape = forwardShape();
    shape.rowsA = 65;

    EXPECT_THROW((void)BucketedCublasGemm::build(0,
                                                66,
                                                shape,
                                                BucketedCublasGemmRowBinding::RowsA,
                                                CublasMatrixMultiply::MatmulDataTypes::same(DataType::FP32)),
                 std::invalid_argument);
}
