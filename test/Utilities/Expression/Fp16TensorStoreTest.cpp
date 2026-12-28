#include "Utilities/Expression/Fp16TensorScale.h"
#include "Utilities/Expression/Fp16TensorStore.h"
#include "Utilities/Expression/MatmulScalarKernel.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

uint32_t bitsOf(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}
float floatOf(uint32_t bits) {
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
uint16_t halfBits(__half value) {
    uint16_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// z as the dtype: FP32 as it is, BF16 and FP16 rounded to nearest. Returns the values z holds, as FP32.
std::vector<float> uploadAs(const std::vector<float>& values, DataType dtype, Tensor& gpu, Stream& stream) {
    gpu = Tensor(gpuPlacement, TensorDescriptor(dtype, {values.size()}));
    Tensor cpu = gpu.clone(cpuPlacement);
    std::vector<float> held(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        if (dtype == DataType::FP32) {
            cpu.getMemPtr<float>()[i] = held[i] = values[i];
        } else if (dtype == DataType::BF16) {
            cpu.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16_rn(values[i]);
            held[i] = __bfloat162float(cpu.getMemPtr<__nv_bfloat16>()[i]);
        } else {
            cpu.getMemPtr<__half>()[i] = __float2half_rn(values[i]);
            held[i] = __half2float(cpu.getMemPtr<__half>()[i]);
        }
    }
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return held;
}

std::vector<uint8_t> bytesFromGpu(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const uint8_t* const in = static_cast<const uint8_t*>(cpu.getMemPtr<void>());
    return std::vector<uint8_t>(in, in + cpu.getArraySizeInBytes());
}

std::vector<uint16_t> halvesFromGpu(const Tensor& gpu, Stream& stream) {
    const std::vector<uint8_t> bytes = bytesFromGpu(gpu, stream);
    std::vector<uint16_t> halves(gpu.getTotalNumElements());
    std::memcpy(halves.data(), bytes.data(), halves.size() * sizeof(uint16_t));
    return halves;
}

Fp16TensorScale::Record recordFromGpu(const Tensor& state, Stream& stream) {
    const std::vector<uint8_t> bytes = bytesFromGpu(state, stream);
    Fp16TensorScale::Record record;
    std::memcpy(&record, bytes.data(), sizeof(record));
    return record;
}

Fp16TensorScale::Scale scaleFromGpu(const Tensor& scale, Stream& stream) {
    const std::vector<uint8_t> bytes = bytesFromGpu(scale, stream);
    Fp16TensorScale::Scale held;
    std::memcpy(&held, bytes.data(), sizeof(held));
    return held;
}

// What the store writes of a value under exponent e: value 2^e, saturated at 65504, to nearest.
uint16_t expectedHalf(float value, int32_t exponent) {
    float scaled = value * std::ldexp(1.0F, exponent);
    if (std::isfinite(scaled) && std::fabs(scaled) > Fp16TensorScale::kFp16Largest) scaled = std::copysign(Fp16TensorScale::kFp16Largest, scaled);
    return halfBits(__float2half_rn(scaled));
}

uint32_t amaxBitsOf(const std::vector<float>& values) {
    uint32_t amax = 0;
    for (float value : values) amax = std::max(amax, Fp16TensorScale::magnitudeBits(value));
    return amax;
}

std::vector<float> gaussian(size_t count, double scale, uint32_t seed) {
    std::mt19937 generator(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<float> values(count);
    for (float& value : values) value = static_cast<float>(normal(generator) * scale);
    return values;
}

struct StoredTensor {
    Tensor z, y, state, scale;
};

// The tensors a store of `elements` writes (y of these dims), its state zeroed.
void makeStored(StoredTensor& tensor, const Fp16TensorStoreKernel& kernel, const std::vector<uint64_t>& dims, Stream& stream) {
    tensor.y = Tensor(gpuPlacement, TensorDescriptor(DataType::FP16, dims));
    tensor.state = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {kernel.stateBytes()}));
    tensor.scale = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT32, {Fp16TensorScale::kScaleElements}));
    Fp16TensorStoreKernel::resetState(tensor.state, stream);
}

}  // namespace

TEST(Fp16TensorScale, TheExponentPutsTheAmaxInItsBinade) {
    for (const float amax : {1.0F, 0.75F, 1e-6F, 3e-38F, 1e-40F, 1e-45F, 65504.0F, 1e6F, 3.4e38F, 63.9F, 64.0F, 32.0F}) {
        SCOPED_TRACE(amax);
        const int32_t exponent = Fp16TensorScale::nextExponent(bitsOf(amax), 99);
        const double scaled = std::ldexp(static_cast<double>(amax), exponent);
        if (exponent > Fp16TensorScale::kLeastExponent && exponent < Fp16TensorScale::kGreatestExponent) {
            EXPECT_GE(scaled, 32.0);
            EXPECT_LT(scaled, 64.0);
        } else if (exponent == Fp16TensorScale::kGreatestExponent) {
            EXPECT_LT(scaled, 64.0);
        } else {
            EXPECT_GE(scaled, 32.0);
        }
    }
    EXPECT_EQ(Fp16TensorScale::nextExponent(bitsOf(1.0F), 0), 5);
    EXPECT_EQ(Fp16TensorScale::nextExponent(bitsOf(1e-40F), 0), Fp16TensorScale::kGreatestExponent);
    // FP32's last binade, [2^127, 2^128): the least exponent the rule gives, inside the range.
    EXPECT_EQ(Fp16TensorScale::nextExponent(bitsOf(3.4e38F), 0), Fp16TensorScale::kAmaxExponent - 128);
    EXPECT_GE(Fp16TensorScale::kAmaxExponent - 128, Fp16TensorScale::kLeastExponent);
    // Nothing to go on: the exponent stays.
    EXPECT_EQ(Fp16TensorScale::nextExponent(0, 7), 7);
    EXPECT_EQ(Fp16TensorScale::nextExponent(Fp16TensorScale::magnitudeBits(std::numeric_limits<float>::infinity()), -3), -3);
    EXPECT_EQ(Fp16TensorScale::nextExponent(Fp16TensorScale::magnitudeBits(std::numeric_limits<float>::quiet_NaN()), 12), 12);
    EXPECT_EQ(Fp16TensorScale::magnitudeBits(-2.0F), bitsOf(2.0F));
}

TEST(Fp16TensorScale, AGemmsAlphaUndoesBothOperandsPowers) {
    EXPECT_EQ(Fp16TensorScale::gemmAlpha(0, 0), 1.0F);
    EXPECT_EQ(Fp16TensorScale::gemmAlpha(20, -7), std::ldexp(1.0F, -13));
    EXPECT_EQ(Fp16TensorScale::gemmAlpha(-30, -5), std::ldexp(1.0F, 35));
    // At the ends of the range alpha stays a normal FP32.
    EXPECT_EQ(Fp16TensorScale::gemmAlpha(127, 127), std::ldexp(1.0F, -126));
    EXPECT_EQ(Fp16TensorScale::gemmAlpha(-122, -122), std::ldexp(1.0F, 127));
    EXPECT_EQ(sizeof(Fp16TensorScale::Scale), 4 * Fp16TensorScale::kScaleElements);
}

// Write by write, for each dtype of z: the first write stores the values as they are (e = 0) and records their amax; the
// next stores them under the exponent that amax gives, element for element as the host rounds it, and keeps it.
TEST(Fp16TensorStore, AWriteStoresWithTheExponentItsPreviousWriteChose) {
    Stream stream(0);
    for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP16}) {
        for (const size_t count : {size_t{100003}, size_t{8}, size_t{5}, size_t{4u << 20}}) {
            SCOPED_TRACE(std::to_string(static_cast<int>(dtype)) + ", " + std::to_string(count) + " elements");
            Fp16TensorStore::Spec spec;
            spec.input_dtype = dtype;
            Fp16TensorStoreKernel kernel(spec, 0);
            // Values about 1e-3 (FP16 holds them unscaled, so a value of the FP16 z is exact; scaled, as many bits).
            StoredTensor tensor;
            const std::vector<float> held = uploadAs(gaussian(count, 1e-3, 5), dtype, tensor.z, stream);
            makeStored(tensor, kernel, {count}, stream);

            kernel.run(tensor.z, tensor.y, tensor.state, tensor.scale, stream);
            const uint32_t amax = amaxBitsOf(held);
            const int32_t exponent = Fp16TensorScale::nextExponent(amax, 0);
            Fp16TensorScale::Record record = recordFromGpu(tensor.state, stream);
            EXPECT_EQ(record.exponent, 0);
            EXPECT_EQ(scaleFromGpu(tensor.scale, stream).exponent, 0);
            EXPECT_EQ(record.amax_bits, amax);
            EXPECT_EQ(record.next_exponent, exponent);
            EXPECT_EQ(record.arrivals, 0U);
            std::vector<uint16_t> y = halvesFromGpu(tensor.y, stream);
            for (size_t i = 0; i < count; ++i) ASSERT_EQ(y[i], expectedHalf(held[i], 0)) << "element " << i;

            kernel.run(tensor.z, tensor.y, tensor.state, tensor.scale, stream);
            record = recordFromGpu(tensor.state, stream);
            EXPECT_EQ(record.exponent, exponent);
            EXPECT_EQ(record.next_exponent, exponent);
            EXPECT_EQ(record.arrivals, 0U);
            // The copy's scale is the exponent its values were stored with, and their amax.
            EXPECT_EQ(scaleFromGpu(tensor.scale, stream).exponent, exponent);
            EXPECT_EQ(scaleFromGpu(tensor.scale, stream).amax_bits, amax);
            y = halvesFromGpu(tensor.y, stream);
            for (size_t i = 0; i < count; ++i) ASSERT_EQ(y[i], expectedHalf(held[i], exponent)) << "element " << i;
            // Scaled, the amax lies in [32, 64).
            const double scaled_amax = std::ldexp(static_cast<double>(floatOf(amax)), exponent);
            EXPECT_GE(scaled_amax, 32.0);
            EXPECT_LT(scaled_amax, 64.0);
        }
    }
}

// Values past FP16's range: the first write saturates them at 65504 rather than writing infinity, and records their amax,
// so the next write holds them. Infinity and NaN are stored as they are, and an amax that is not finite keeps the exponent.
TEST(Fp16TensorStore, AValuePastTheRangeSaturatesAndTheNextWriteBacksOff) {
    Stream stream(0);
    Fp16TensorStore::Spec spec;
    Fp16TensorStoreKernel kernel(spec, 0);
    const size_t count = 50001;
    std::vector<float> values = gaussian(count, 3e5, 9);
    StoredTensor tensor;
    uploadAs(values, DataType::FP32, tensor.z, stream);
    makeStored(tensor, kernel, {count}, stream);

    kernel.run(tensor.z, tensor.y, tensor.state, tensor.scale, stream);
    std::vector<uint16_t> y = halvesFromGpu(tensor.y, stream);
    size_t saturated = 0;
    for (size_t i = 0; i < count; ++i) {
        ASSERT_EQ(y[i], expectedHalf(values[i], 0)) << "element " << i;
        ASSERT_TRUE(std::isfinite(__half2float(*reinterpret_cast<const __half*>(&y[i]))));
        saturated += std::fabs(values[i]) > Fp16TensorScale::kFp16Largest;
    }
    EXPECT_GT(saturated, count / 2);
    const int32_t exponent = Fp16TensorScale::nextExponent(amaxBitsOf(values), 0);
    EXPECT_LT(exponent, 0);
    EXPECT_EQ(recordFromGpu(tensor.state, stream).next_exponent, exponent);

    kernel.run(tensor.z, tensor.y, tensor.state, tensor.scale, stream);
    y = halvesFromGpu(tensor.y, stream);
    for (size_t i = 0; i < count; ++i) {
        ASSERT_EQ(y[i], expectedHalf(values[i], exponent)) << "element " << i;
        ASSERT_LT(std::fabs(__half2float(*reinterpret_cast<const __half*>(&y[i]))), 64.0F);
    }

    // A NaN and an infinity: stored as they are, and the exponent stays.
    values[17] = std::numeric_limits<float>::quiet_NaN();
    values[40000] = -std::numeric_limits<float>::infinity();
    uploadAs(values, DataType::FP32, tensor.z, stream);
    kernel.run(tensor.z, tensor.y, tensor.state, tensor.scale, stream);
    const Fp16TensorScale::Record record = recordFromGpu(tensor.state, stream);
    EXPECT_EQ(record.exponent, exponent);
    EXPECT_EQ(record.next_exponent, exponent);
    EXPECT_GE(record.amax_bits, 0x7F800000U);
    y = halvesFromGpu(tensor.y, stream);
    EXPECT_TRUE(std::isnan(__half2float(*reinterpret_cast<const __half*>(&y[17]))));
    EXPECT_EQ(__half2float(*reinterpret_cast<const __half*>(&y[40000])), -std::numeric_limits<float>::infinity());
    EXPECT_EQ(y[3], expectedHalf(values[3], exponent));
}

// A write with no write before it to go by (a tensor's first, frozen weights' only one) is made twice, and is under its own
// amax's exponent: a gradient about 1e-9, every value of which one pass stores as 0, and weights loaded over ones 2^40
// larger, which the old exponent would store as 0 too.
TEST(Fp16TensorStore, AFirstWriteIsUnderItsOwnExponent) {
    Stream stream(0);
    Fp16TensorStore::Spec spec;
    Fp16TensorStoreKernel kernel(spec, 0);
    const size_t count = 70001;
    const std::vector<float> values = gaussian(count, 1e-9, 31);
    StoredTensor tensor, once;
    uploadAs(values, DataType::FP32, tensor.z, stream);
    makeStored(tensor, kernel, {count}, stream);
    makeStored(once, kernel, {count}, stream);

    // One pass: e = 0, and nothing of the tensor is left.
    kernel.run(tensor.z, once.y, once.state, once.scale, stream);
    for (const uint16_t half : halvesFromGpu(once.y, stream)) ASSERT_EQ(half & 0x7FFFU, 0U);

    kernel.runWithOwnScale(tensor.z, tensor.y, tensor.state, tensor.scale, stream);
    const int32_t exponent = Fp16TensorScale::nextExponent(amaxBitsOf(values), 0);
    EXPECT_GT(exponent, 30);
    Fp16TensorScale::Record record = recordFromGpu(tensor.state, stream);
    EXPECT_EQ(record.exponent, exponent);
    EXPECT_EQ(record.next_exponent, exponent);
    EXPECT_EQ(scaleFromGpu(tensor.scale, stream).exponent, exponent);
    std::vector<uint16_t> y = halvesFromGpu(tensor.y, stream);
    size_t zeros = 0;
    for (size_t i = 0; i < count; ++i) {
        ASSERT_EQ(y[i], expectedHalf(values[i], exponent)) << "element " << i;
        zeros += (y[i] & 0x7FFFU) == 0;
    }
    EXPECT_EQ(zeros, 0U);

    // Other values in the same tensor, 2^-40 of the last ones: under their own exponent too, whatever the state held.
    const std::vector<float> loaded = gaussian(count, 1e-9 * std::ldexp(1.0, -40), 32);
    uploadAs(loaded, DataType::FP32, tensor.z, stream);
    kernel.runWithOwnScale(tensor.z, tensor.y, tensor.state, tensor.scale, stream);
    const int32_t loaded_exponent = Fp16TensorScale::nextExponent(amaxBitsOf(loaded), 0);
    EXPECT_GE(loaded_exponent, exponent + 38);
    record = recordFromGpu(tensor.state, stream);
    EXPECT_EQ(record.exponent, loaded_exponent);
    EXPECT_EQ(scaleFromGpu(tensor.scale, stream).exponent, loaded_exponent);
    y = halvesFromGpu(tensor.y, stream);
    for (size_t i = 0; i < count; ++i) ASSERT_EQ(y[i], expectedHalf(loaded[i], loaded_exponent)) << "element " << i;
}

// The kernel's exponent rule is the host's (Fp16TensorScale::deviceText against nextExponent): a tensor whose amax is each of
// these, subnormals and the ends of FP32's range among them.
TEST(Fp16TensorStore, TheKernelsExponentIsTheHosts) {
    Stream stream(0);
    Fp16TensorStore::Spec spec;
    Fp16TensorStoreKernel kernel(spec, 0);
    for (const float amax : {1.0F, -0.75F, 1e-6F, 3e-38F, 1e-40F, 1e-45F, 65504.0F, 1e6F, 3.4e38F, 63.9F, 64.0F, 32.0F, 1.5e-5F, 7e4F}) {
        SCOPED_TRACE(amax);
        StoredTensor tensor;
        uploadAs({0.0F, amax / 2, 0.0F, amax, -amax / 4, 0.0F, 0.0F, 0.0F, amax / 8}, DataType::FP32, tensor.z, stream);
        makeStored(tensor, kernel, {9}, stream);
        kernel.run(tensor.z, tensor.y, tensor.state, tensor.scale, stream);
        const Fp16TensorScale::Record record = recordFromGpu(tensor.state, stream);
        EXPECT_EQ(record.amax_bits, Fp16TensorScale::magnitudeBits(amax));
        EXPECT_EQ(record.next_exponent, Fp16TensorScale::nextExponent(Fp16TensorScale::magnitudeBits(amax), 0));
    }
}

// A copy's scale goes with the copy: a GEMM's alpha is made on the device of its two operands' scales
// (launchFp16ScaledGemmFactors), whichever was written last, and of 0 for an operand with none. A tensor written once
// (frozen weights) keeps its scale while the other's moves.
TEST(Fp16TensorStore, AGemmsFactorsAreMadeOfItsOperandsScales) {
    Stream stream(0);
    Fp16TensorStore::Spec spec;
    Fp16TensorStoreKernel store(spec, 0);
    StoredTensor a, b;
    uploadAs(gaussian(4096, 1e-4, 1), DataType::FP32, a.z, stream);
    uploadAs(gaussian(4096, 1e3, 2), DataType::FP32, b.z, stream);
    makeStored(a, store, {4096}, stream);
    makeStored(b, store, {4096}, stream);
    Tensor factors(gpuPlacement, TensorDescriptor(DataType::FP32, {Fp16TensorScale::kGemmFactorElements}));
    const auto factorsNow = [&](const Tensor* lhs, const Tensor* rhs) {
        factors.memsetAsync(stream, 0x7F);
        launchFp16ScaledGemmFactors(lhs != nullptr ? lhs->getMemPtr<uint32_t>() : nullptr, rhs != nullptr ? rhs->getMemPtr<uint32_t>() : nullptr,
                                    factors.getMemPtr<float>(), stream);
        const std::vector<uint8_t> bytes = bytesFromGpu(factors, stream);
        std::pair<float, float> held;
        std::memcpy(&held.first, bytes.data(), 4);
        std::memcpy(&held.second, bytes.data() + 4, 4);
        return held;
    };

    store.runWithOwnScale(a.z, a.y, a.state, a.scale, stream);
    store.runWithOwnScale(b.z, b.y, b.state, b.scale, stream);
    const int32_t ea = scaleFromGpu(a.scale, stream).exponent, eb = scaleFromGpu(b.scale, stream).exponent;
    EXPECT_GT(ea, 10);
    EXPECT_LT(eb, -3);
    EXPECT_EQ(factorsNow(&a.scale, &b.scale), std::make_pair(std::ldexp(1.0F, -(ea + eb)), 0.0F));
    EXPECT_EQ(factorsNow(&b.scale, &a.scale), std::make_pair(std::ldexp(1.0F, -(ea + eb)), 0.0F));
    // An operand stored as plain FP16 has no scale: 2^0.
    EXPECT_EQ(factorsNow(&a.scale, nullptr), std::make_pair(std::ldexp(1.0F, -ea), 0.0F));
    EXPECT_EQ(factorsNow(nullptr, nullptr), std::make_pair(1.0F, 0.0F));

    // B is not written again; A's values grow 2^10, so its exponent drops by 10 a write later.
    uploadAs(gaussian(4096, 1e-4 * 1024, 1), DataType::FP32, a.z, stream);
    for (int write = 0; write < 2; ++write) store.run(a.z, a.y, a.state, a.scale, stream);
    EXPECT_EQ(scaleFromGpu(a.scale, stream).exponent, ea - 10);
    EXPECT_EQ(scaleFromGpu(b.scale, stream).exponent, eb);
    EXPECT_EQ(factorsNow(&a.scale, &b.scale), std::make_pair(std::ldexp(1.0F, -(ea - 10 + eb)), 0.0F));
}

namespace {

// A GEMM of two stored FP16 copies on cuBLASLt, alpha and beta read from the device (CUBLASLT_POINTER_MODE_DEVICE), made of
// the copies' scales by the launch before it, into FP32: D [rowsD, colsD].
std::vector<float> runScaledGemm(const StoredTensor& A, const StoredTensor& B, int rowsA, int colsA, int rowsB, int colsB, bool transposeA,
                                 bool transposeB, Stream& stream) {
    const int gpuNum = 0;
    const int rowsD = transposeA ? colsA : rowsA;
    const int colsD = transposeB ? rowsB : colsB;
    const CublasMatrixMultiply::MatmulDataTypes dataTypes(DataType::FP16, DataType::FP16, DataType::FP32, DataType::FP32, DataType::FP32);
    CublasMatrixMultiply::instance().chooseOptimalGemmKernel(
        gpuNum, rowsA, colsA, rowsB, colsB, colsA, colsB, colsD, colsD, transposeA, transposeB, false, dataTypes, false);
    bool kernelWillRunOnGpu = false;
    const uint64_t workspaceBytes = CublasMatrixMultiply::instance().getGemmWorkspaceSizeInBytes(
        gpuNum, rowsA, colsA, rowsB, colsB, colsA, colsB, colsD, colsD, transposeA, transposeB, false, dataTypes, kernelWillRunOnGpu);
    std::optional<Tensor> workspace;
    if (workspaceBytes > 0) workspace = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {workspaceBytes}));
    CublasKernel kernel = CublasMatrixMultiply::instance().materializeSelectedGemmKernel(
        gpuNum, rowsA, colsA, rowsB, colsB, colsA, colsB, colsD, colsD, transposeA, transposeB, false, dataTypes, workspace.has_value());
    Tensor D(gpuPlacement, TensorDescriptor(DataType::FP32, {static_cast<uint64_t>(rowsD), static_cast<uint64_t>(colsD)}));
    D.memsetAsync(stream, 0x7F);
    Tensor factors(gpuPlacement, TensorDescriptor(DataType::FP32, {Fp16TensorScale::kGemmFactorElements}));
    launchFp16ScaledGemmFactors(A.scale.getMemPtr<uint32_t>(), B.scale.getMemPtr<uint32_t>(), factors.getMemPtr<float>(), stream);
    kernel.executeKernel(A.y, B.y, D, D, colsA, colsB, colsD, colsD, workspace, factors.getMemPtr<float>(), factors.getMemPtr<float>() + 1, stream,
                         CublasScalarPointerMode::Device);
    Tensor cpu = D.clone(cpuPlacement);
    cpu.copyFromAsync(D, stream);
    stream.synchronize();
    return std::vector<float>(cpu.getMemPtr<float>(), cpu.getMemPtr<float>() + cpu.getTotalNumElements());
}

}  // namespace

// A layer's forward X W (NN) and weight gradient X^T dY (TN as Thor names it: A transposed), on operands plain FP16 cannot hold:
// X about 1e-5 (FP16's subnormals), W about 3e5 (past 65504), dY about 1e-9 (under FP16's least). Stored under their scales,
// each GEMM is the product of the FP32 values to FP16's precision: a normalized RMS error under 1e-3 (the rounding of two
// FP16 operands is about 3e-4 relative), against the host's product in double.
TEST(Fp16TensorScaledGemm, AGemmOfScaledOperandsIsTheProductOfTheirValues) {
    Stream stream(0);
    const int rows = 256, in = 192, out = 160;
    Fp16TensorStore::Spec spec;
    Fp16TensorStoreKernel store(spec, 0);
    const auto stored = [&](const std::vector<float>& values, uint64_t rows_of, uint64_t columns) {
        StoredTensor tensor;
        uploadAs(values, DataType::FP32, tensor.z, stream);
        makeStored(tensor, store, {rows_of, columns}, stream);
        store.runWithOwnScale(tensor.z, tensor.y, tensor.state, tensor.scale, stream);
        return tensor;
    };
    const auto rmsError = [](const std::vector<float>& got, const std::vector<double>& want) {
        double error = 0.0, norm = 0.0;
        for (size_t i = 0; i < want.size(); ++i) {
            error += (got[i] - want[i]) * (got[i] - want[i]);
            norm += want[i] * want[i];
        }
        return std::sqrt(error / norm);
    };

    const std::vector<float> x = gaussian(static_cast<size_t>(rows) * in, 1e-5, 21);
    const std::vector<float> w = gaussian(static_cast<size_t>(in) * out, 3e5, 22);
    const std::vector<float> dy = gaussian(static_cast<size_t>(rows) * out, 1e-9, 23);
    const StoredTensor sx = stored(x, rows, in), sw = stored(w, in, out), sdy = stored(dy, rows, out);

    // Forward: Y [rows, out] = X [rows, in] W [in, out].
    {
        const std::vector<float> got = runScaledGemm(sx, sw, rows, in, in, out, false, false, stream);
        std::vector<double> want(static_cast<size_t>(rows) * out, 0.0);
        for (int r = 0; r < rows; ++r)
            for (int k = 0; k < in; ++k)
                for (int c = 0; c < out; ++c) want[r * out + c] += static_cast<double>(x[r * in + k]) * w[k * out + c];
        EXPECT_LT(rmsError(got, want), 1e-3);
    }
    // Weight gradient: dW [in, out] = X^T [in, rows] dY [rows, out], on the same copy of X: a tensor-wide scale has no
    // direction.
    {
        const std::vector<float> got = runScaledGemm(sx, sdy, rows, in, rows, out, true, false, stream);
        std::vector<double> want(static_cast<size_t>(in) * out, 0.0);
        for (int r = 0; r < rows; ++r)
            for (int k = 0; k < in; ++k)
                for (int c = 0; c < out; ++c) want[k * out + c] += static_cast<double>(x[r * in + k]) * dy[r * out + c];
        EXPECT_LT(rmsError(got, want), 1e-3);
    }
}
