// The block-quantizing epilogue (Utilities/Expression/Fp8BlockStoreSource.h): what its source holds for a spec, and, on
// a device, that every byte it writes is Thor's rule's (thor/Rounding.h, "Block scales"): the values, each FP8 tensor
// under its blocks' scales, and every scale of the GEMM's tiles, the padding's included, with nothing else touched.
// The rule and the tiles against cuBLASLt itself: thor_library_support_probe (--case=vec32_ue8m0).

#include "Utilities/Expression/Fp8BlockStore.h"
#include "Utilities/Expression/Fp8BlockStoreSource.h"
#include "Utilities/Expression/FusableKernels.h"
#include "Utilities/Expression/KernelStitcher.h"
#include "Utilities/Expression/StitchedKernels.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;
using DirectConv1d::Epilogue;
using Fp8BlockStore::Spec;

namespace {

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

#define REQUIRE_CUDA_DEVICE()                                                           \
    do {                                                                                 \
        int cuda_device_count_for_test = 0;                                              \
        if (cudaGetDeviceCount(&cuda_device_count_for_test) != cudaSuccess ||            \
            cuda_device_count_for_test <= 0) {                                           \
            GTEST_SKIP() << "A CUDA device is required for the FP8 block store's tests."; \
        }                                                                                \
    } while (false)

size_t count(const std::string& text, const std::string& what) {
    size_t found = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++found;
    return found;
}

uint64_t bytesOf(DataType dtype) { return dtype == DataType::FP32 ? 4 : (dtype == DataType::FP16 || dtype == DataType::BF16) ? 2 : 1; }

// A tensor on the GPU holding these bytes (a typed pointer is checked against the dtype: the bytes go as they are).
Tensor gpuOfBytes(DataType dtype, uint64_t elements, const std::vector<uint8_t>& bytes, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtype, {elements}));
    EXPECT_EQ(elements * bytesOf(dtype), bytes.size());
    std::memcpy(cpu.getMemPtr<void>(), bytes.data(), bytes.size());
    Tensor gpu(gpuPlacement, TensorDescriptor(dtype, {elements}));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<uint8_t> bytesFromGpu(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const uint8_t* const in = static_cast<const uint8_t*>(cpu.getMemPtr<void>());
    return std::vector<uint8_t>(in, in + cpu.getTotalNumElements() * bytesOf(gpu.getDataType()));
}

// value as dtype's storage, appended; and what that storage holds, as FP32.
float append(std::vector<uint8_t>& bytes, DataType dtype, float value) {
    const auto push = [&](const void* from, size_t size) {
        const uint8_t* const b = static_cast<const uint8_t*>(from);
        bytes.insert(bytes.end(), b, b + size);
    };
    switch (dtype) {
        case DataType::FP16: {
            const __half h = thor::rounding::toFp16(value);
            push(&h, sizeof(h));
            return __half2float(h);
        }
        case DataType::BF16: {
            const __nv_bfloat16 b = thor::rounding::toBf16(value);
            push(&b, sizeof(b));
            return __bfloat162float(b);
        }
        case DataType::FP8_E4M3: {
            const __nv_fp8_e4m3 e = thor::rounding::toE4m3(value);
            push(&e, sizeof(e));
            return 0.0f;
        }
        case DataType::FP8_E5M2: {
            const __nv_fp8_e5m2 e = thor::rounding::toE5m2(value);
            push(&e, sizeof(e));
            return 0.0f;
        }
        default:
            push(&value, sizeof(value));
            return value;
    }
}

enum class Activation { NONE, BIAS, BIAS_RELU, BIAS_RELU_PLUS_VALUE };

struct Case {
    std::string name;
    DataType input = DataType::BF16;
    uint64_t rows = 0;
    uint64_t capacity = 0;  // the tensors' rows: what is past `rows` must be left as it was
    uint64_t columns = 0;
    Activation activation = Activation::BIAS_RELU;
    std::optional<DataType> values;
    std::optional<DataType> along_rows;
    std::optional<DataType> along_columns;
    bool non_finite = false;  // an infinity and a NaN among z
};

Spec specOf(const Case& c) {
    Spec spec;
    spec.input_dtype = c.input;
    spec.columns = c.columns;
    switch (c.activation) {
        case Activation::NONE:
            break;
        case Activation::BIAS:
            spec.epilogue = Epilogue::bias(c.input);
            break;
        case Activation::BIAS_RELU:
            spec.epilogue = Epilogue::biasRelu(c.input);
            break;
        case Activation::BIAS_RELU_PLUS_VALUE:
            spec.epilogue = Epilogue{{c.input}, {}, "(fmaxf({acc} + {e0}, 0.0f) + {v0})"};
            spec.epilogue.value_operands = {c.input};
            break;
    }
    spec.values = c.values;
    spec.along_rows = c.along_rows;
    spec.along_columns = c.along_columns;
    return spec;
}

const uint8_t kUntouched = 0xA5;

// One FP8 tensor of the case as Thor's rule has it: blocks of 32 along K (the columns, or the rows), each block's
// scale from its amax and its elements stored under it; the scales in the GEMM's tiles, 0 where a block has no values.
struct Expected {
    std::vector<uint8_t> elements;
    std::vector<uint8_t> scales;
};
Expected expectedFp8(const Case& c, const std::vector<float>& u, DataType dtype, bool along_rows, uint64_t scale_capacity) {
    const float largest = dtype == DataType::FP8_E5M2 ? thor::rounding::kE5m2Largest : thor::rounding::kE4m3Largest;
    const uint64_t outers = along_rows ? c.rows : c.columns;
    const uint64_t k = along_rows ? c.columns : c.rows;
    Expected expected;
    expected.elements.assign(c.capacity * c.columns, kUntouched);
    expected.scales.assign(scale_capacity, kUntouched);
    std::fill(expected.scales.begin(), expected.scales.begin() + thor::rounding::ue8m0ScaleBytes(outers, k), 0);
    const uint64_t padded = thor::rounding::ue8m0PaddedBlocks(k);
    for (uint64_t outer = 0; outer < outers; ++outer) {
        for (uint64_t block = 0; block * 32 < k; ++block) {
            const uint64_t end = std::min(k, block * 32 + 32);
            const auto at = [&](uint64_t l) { return along_rows ? outer * c.columns + l : l * c.columns + outer; };
            float amax = 0.0f;
            for (uint64_t l = block * 32; l < end; ++l) amax = thor::rounding::amaxWith(amax, u[at(l)]);
            const unsigned char scale = thor::rounding::ue8m0ScaleOf(amax, largest);
            expected.scales[thor::rounding::ue8m0ScaleOffset(outer, block, padded)] = scale;
            for (uint64_t l = block * 32; l < end; ++l) {
                const float scaled = u[at(l)] * thor::rounding::ue8m0Reciprocal(scale);
                expected.elements[at(l)] =
                    dtype == DataType::FP8_E5M2 ? thor::rounding::toE5m2(scaled).__x : thor::rounding::toE4m3(scaled).__x;
            }
        }
    }
    return expected;
}

void expectSameBytes(const std::vector<uint8_t>& got, const std::vector<uint8_t>& want, const std::string& what, uint64_t per_row) {
    ASSERT_EQ(got.size(), want.size()) << what;
    uint64_t differing = 0, first = 0;
    for (uint64_t i = 0; i < got.size(); ++i) {
        if (got[i] != want[i] && differing++ == 0) first = i;
    }
    EXPECT_EQ(differing, 0u) << what << ": " << differing << " bytes differ, the first at byte " << first << " (row " << first / per_row
                             << "): " << static_cast<int>(got[first]) << " for " << static_cast<int>(want[first]);
}

void runCase(const Case& c, uint32_t seed) {
    SCOPED_TRACE(c.name);
    Stream stream(0);
    const Spec spec = specOf(c);
    const Fp8BlockStoreKernel kernel(spec, 0);
    std::printf("  fp8 block store, %s: %llu of %llu rows by %llu, registers %u, blocks an SM %u\n", c.name.c_str(),
                static_cast<unsigned long long>(c.rows), static_cast<unsigned long long>(c.capacity),
                static_cast<unsigned long long>(c.columns), kernel.registersPerThread(), kernel.blocksPerSm());

    // z with a magnitude that changes along both axes, whole blocks of zeros, one large value; a bias; a value operand.
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    const uint64_t elements = c.rows * c.columns;
    std::vector<uint8_t> z_bytes, bias_bytes, operand_bytes;
    std::vector<float> z(elements), bias(c.columns), operand(elements);
    for (uint64_t r = 0; r < c.rows; ++r) {
        for (uint64_t col = 0; col < c.columns; ++col) {
            float value = unit(gen) * std::ldexp(1.0f, static_cast<int>((r / 7 + col / 5) % 9) - 4);
            if ((r / 32 + col / 32) % 5 == 3) value = 0.0f;
            if (r == 3 % c.rows && col == 5) value = 3.0e4f;
            if (c.non_finite && r == 1 % c.rows && col == 9) value = std::numeric_limits<float>::infinity();
            if (c.non_finite && r == 2 % c.rows && col == 40 % c.columns) value = std::numeric_limits<float>::quiet_NaN();
            z[r * c.columns + col] = append(z_bytes, c.input, value);
        }
    }
    for (uint64_t col = 0; col < c.columns; ++col) bias[col] = append(bias_bytes, c.input, 0.5f * unit(gen));
    for (uint64_t i = 0; i < elements; ++i) operand[i] = append(operand_bytes, c.input, 2.0f * unit(gen));

    // The epilogue's values, in FP32 as the kernel has them (an addition and a maximum: the same bits on both sides).
    std::vector<float> u(elements);
    for (uint64_t r = 0; r < c.rows; ++r) {
        for (uint64_t col = 0; col < c.columns; ++col) {
            const uint64_t i = r * c.columns + col;
            switch (c.activation) {
                case Activation::NONE:
                    u[i] = z[i];
                    break;
                case Activation::BIAS:
                    u[i] = z[i] + bias[col];
                    break;
                case Activation::BIAS_RELU:
                    u[i] = std::fmax(z[i] + bias[col], 0.0f);
                    break;
                case Activation::BIAS_RELU_PLUS_VALUE:
                    u[i] = std::fmax(z[i] + bias[col], 0.0f) + operand[i];
                    break;
            }
        }
    }

    Tensor z_gpu = gpuOfBytes(c.input, elements, z_bytes, stream);  // exactly the launch's rows
    std::vector<Tensor> channel_operands, value_operands;
    if (c.activation != Activation::NONE) channel_operands.push_back(gpuOfBytes(c.input, c.columns, bias_bytes, stream));
    if (c.activation == Activation::BIAS_RELU_PLUS_VALUE) value_operands.push_back(gpuOfBytes(c.input, elements, operand_bytes, stream));

    // Every output holds kUntouched before the launch, and has room past what the launch writes.
    const uint64_t capacity_elements = c.capacity * c.columns;
    const auto untouched = [&](DataType dtype, uint64_t count_of) {
        return gpuOfBytes(dtype, count_of, std::vector<uint8_t>(count_of * bytesOf(dtype), kUntouched), stream);
    };
    const uint64_t rows_scale_capacity = Fp8BlockStore::alongRowsScaleBytes(spec, c.rows) + 64;
    const uint64_t columns_scale_capacity = Fp8BlockStore::alongColumnsScaleBytes(spec, c.rows) + 64;
    Tensor values = untouched(c.values.value_or(DataType::BF16), capacity_elements);
    Tensor yr = untouched(c.along_rows.value_or(DataType::FP8_E4M3), capacity_elements);
    Tensor yc = untouched(c.along_columns.value_or(DataType::FP8_E4M3), capacity_elements);
    Tensor yr_scales = untouched(DataType::UINT8, rows_scale_capacity);
    Tensor yc_scales = untouched(DataType::UINT8, columns_scale_capacity);
    Fp8BlockStoreKernel::Outputs outputs;
    if (c.values.has_value()) outputs.values = &values;
    if (c.along_rows.has_value()) {
        outputs.along_rows = &yr;
        outputs.along_rows_scales = &yr_scales;
    }
    if (c.along_columns.has_value()) {
        outputs.along_columns = &yc;
        outputs.along_columns_scales = &yc_scales;
    }
    kernel.run(z_gpu, channel_operands, value_operands, outputs, c.rows, stream);
    stream.synchronize();

    if (c.values.has_value()) {
        std::vector<uint8_t> want;
        for (uint64_t i = 0; i < elements; ++i) append(want, c.values.value(), u[i]);
        want.resize(capacity_elements * bytesOf(c.values.value()), kUntouched);
        expectSameBytes(bytesFromGpu(values, stream), want, "the values", c.columns * bytesOf(c.values.value()));
    }
    if (c.along_rows.has_value()) {
        const Expected expected = expectedFp8(c, u, c.along_rows.value(), /*along_rows=*/true, rows_scale_capacity);
        expectSameBytes(bytesFromGpu(yr, stream), expected.elements, "the tensor along rows", c.columns);
        expectSameBytes(bytesFromGpu(yr_scales, stream), expected.scales, "the scales along rows", 1);
    }
    if (c.along_columns.has_value()) {
        const Expected expected = expectedFp8(c, u, c.along_columns.value(), /*along_rows=*/false, columns_scale_capacity);
        expectSameBytes(bytesFromGpu(yc, stream), expected.elements, "the tensor along columns", c.columns);
        expectSameBytes(bytesFromGpu(yc_scales, stream), expected.scales, "the scales along columns", 1);
    }
}

Spec bothWays(DataType input, uint64_t columns) {
    Spec spec;
    spec.input_dtype = input;
    spec.columns = columns;
    spec.epilogue = Epilogue::biasRelu(input);
    spec.along_rows = DataType::FP8_E4M3;
    spec.along_columns = DataType::FP8_E4M3;
    return spec;
}

}  // namespace

// What the kernel does not run is refused when its source is asked for.
TEST(Fp8BlockStore, ASpecTheKernelDoesNotRunIsRefused) {
    EXPECT_NO_THROW(Fp8BlockStore::validate(bothWays(DataType::BF16, 1024)));
    for (const uint64_t columns : {0ull, 8ull, 24ull, 1000ull}) {
        EXPECT_THROW(Fp8BlockStore::validate(bothWays(DataType::BF16, columns)), std::invalid_argument) << columns;
    }
    Spec spec = bothWays(DataType::BF16, 64);
    spec.along_rows.reset();
    spec.along_columns.reset();
    EXPECT_THROW(Fp8BlockStore::validate(spec), std::invalid_argument);  // nothing to store by the block
    spec = bothWays(DataType::BF16, 64);
    spec.along_rows = DataType::BF16;
    EXPECT_THROW(Fp8BlockStore::validate(spec), std::invalid_argument);
    spec = bothWays(DataType::BF16, 64);
    spec.values = DataType::FP8_E4M3;
    EXPECT_THROW(Fp8BlockStore::validate(spec), std::invalid_argument);
    spec = bothWays(DataType::FP8_E4M3, 64);
    EXPECT_THROW((void)Fp8BlockStore::emit(spec), std::invalid_argument);
}

// The source holds what the spec asks for and no more. A lane holds 16 bytes of z of each of its rows, a block's amax is
// put together from the lanes' parts by the lane that owns it, and a lane's every store of a tensor is its columns of
// one row; the launch covers every tile of the scales.
TEST(Fp8BlockStore, TheSourcePutsABlockTogetherFromItsLanesParts) {
    // 16-bit z: 8 columns a lane, 4 lanes a row, 8 rows a step, 4 steps.
    const std::string bf16 = Fp8BlockStore::emit(bothWays(DataType::BF16, 272)).source;
    EXPECT_EQ(count(bf16, "const unsigned int g = lane % 4u;"), 1u);
    EXPECT_EQ(count(bf16, "const unsigned int p = lane / 4u;"), 1u);
    EXPECT_EQ(count(bf16, "*reinterpret_cast<const float4*>(z + first + "), 4u);  // a 16-byte load a step
    EXPECT_EQ(count(bf16, "*reinterpret_cast<const float4*>(e0 + c + 0)"), 1u);   // the bias once a lane
    EXPECT_EQ(count(bf16, "__shared__ float row_parts[1056];"), 1u);              // 8 warps of 4 steps of 33
    EXPECT_EQ(count(bf16, "__shared__ float column_parts[2304];"), 1u);           // 8 warps of 8 columns of 36
    EXPECT_EQ(count(bf16, "__shared__ float row_reciprocals[256];"), 1u);
    EXPECT_EQ(count(bf16, "__shared__ float column_reciprocals[256];"), 1u);
    EXPECT_EQ(count(bf16, "__syncwarp();"), 2u);
    EXPECT_EQ(count(bf16, "thor::rounding::ue8m0ScaleOf("), 2u);  // a lane owns one row's block and one column's
    // The scales of the block's 2 by 4 tiles, by one warp a tensor after a barrier: 4 blocks of K at once along rows, 2
    // along columns; no scale by itself.
    EXPECT_EQ(count(bf16, "__syncthreads();"), 1u);
    EXPECT_EQ(count(bf16, "yr_scales + thor::rounding::ue8m0ScaleOffset(block_row * 32ull + lane, block_column, 12ull);"), 1u);
    EXPECT_EQ(count(bf16, "yc_scales + thor::rounding::ue8m0ScaleOffset(block_column * 32ull + lane, block_row, thor::rounding::ue8m0PaddedBlocks(rows));"), 1u);
    EXPECT_EQ(count(bf16, "*reinterpret_cast<unsigned long long*>(at) = "), 1u);
    EXPECT_EQ(count(bf16, "*reinterpret_cast<unsigned short*>(at + "), 4u);
    EXPECT_EQ(count(bf16, "_scales[thor::rounding"), 0u);
    Spec columns_only = bothWays(DataType::BF16, 272);
    columns_only.along_rows.reset();
    const std::string tall = Fp8BlockStore::emit(columns_only).source;  // 4 tiles of rows by 2 of columns: 4 blocks of K at once
    EXPECT_EQ(count(tall, "*reinterpret_cast<unsigned long long*>(at) = "), 1u);
    EXPECT_EQ(count(tall, "*reinterpret_cast<unsigned short*>(at + "), 0u);
    EXPECT_EQ(count(bf16, "*reinterpret_cast<unsigned long long*>(yr + first + "), 4u);  // 8 bytes a step of each tensor
    EXPECT_EQ(count(bf16, "*reinterpret_cast<unsigned long long*>(yc + first + "), 4u);
    EXPECT_EQ(count(bf16, " y,"), 0u);  // no values beside: no argument for them
    EXPECT_EQ(count(bf16, "thor::rounding::toE4m3x4("), 16u);  // 8 bytes a step of 4 steps, of each of two tensors

    // FP32 z: 4 columns a lane, 8 lanes a row, 4 rows a step, 8 steps; along rows only has no column's shared memory.
    Spec rows_only = bothWays(DataType::FP32, 64);
    rows_only.along_columns.reset();
    rows_only.along_rows = DataType::FP8_E5M2;
    rows_only.values = DataType::BF16;
    const std::string fp32 = Fp8BlockStore::emit(rows_only).source;
    EXPECT_EQ(count(fp32, "const unsigned int g = lane % 8u;"), 1u);
    EXPECT_EQ(count(fp32, "*reinterpret_cast<const float4*>(z + first + "), 8u);
    EXPECT_EQ(count(fp32, "__shared__ float row_parts[2112];"), 1u);  // 8 warps of 8 steps of 33
    EXPECT_EQ(count(fp32, "column_parts"), 0u);
    EXPECT_EQ(count(fp32, "yc"), 0u);
    EXPECT_EQ(count(fp32, "*reinterpret_cast<unsigned int*>(yr + first + "), 8u);  // 4 bytes a step
    EXPECT_EQ(count(fp32, "*reinterpret_cast<unsigned long long*>(y + first + "), 8u);  // 4 BF16 values a step
    EXPECT_EQ(count(fp32, "__nv_fp8_e5m2* yr, unsigned char* yr_scales"), 1u);
    EXPECT_EQ(count(fp32, "thor::rounding::kE5m2Largest"), 1u);
    EXPECT_EQ(count(fp32, "thor::rounding::toE5m2x4("), 8u);
    EXPECT_EQ(count(fp32, "__nv_bfloat16* y,"), 1u);

    // Tiles: rows and columns each to the next multiple of 128, in thirty-twos; 8 tiles a block.
    const Spec spec = bothWays(DataType::BF16, 272);
    EXPECT_EQ(Fp8BlockStore::tiles(spec, 200), 8u * 12u);
    EXPECT_EQ(Fp8BlockStore::gridBlocks(spec, 200), 12u);
    EXPECT_EQ(Fp8BlockStore::tiles(spec, 1), 4u * 12u);
    EXPECT_EQ(Fp8BlockStore::gridBlocks(bothWays(DataType::BF16, 16), 1), 2u);
    // And those tiles are the scales' bytes: a byte an (outer, block), outer and blocks both padded.
    EXPECT_EQ(Fp8BlockStore::alongRowsScaleBytes(spec, 200), 256u * 12u);
    EXPECT_EQ(Fp8BlockStore::alongColumnsScaleBytes(spec, 200), 384u * 8u);
    EXPECT_EQ(Fp8BlockStore::alongRowsScaleBytes(spec, 200), Fp8BlockStore::tiles(spec, 200) * 32u);
    EXPECT_EQ(Fp8BlockStore::alongColumnsScaleBytes(spec, 200), Fp8BlockStore::tiles(spec, 200) * 32u);
}

// On a device: every byte of every output is the rule's, bit for bit, over rows and columns that are and are not whole
// tiles or whole blocks, each input type, each set of outputs, both FP8 formats, an infinity and a NaN (in E4M3, which
// has one NaN a sign); what is past the launch's rows, and past a tensor's scales, is left as it was.
TEST(Fp8BlockStore, EveryByteItStoresIsTheRules) {
    REQUIRE_CUDA_DEVICE();
    const DataType bf16 = DataType::BF16, fp16 = DataType::FP16, fp32 = DataType::FP32, e4m3 = DataType::FP8_E4M3, e5m2 = DataType::FP8_E5M2;
    const std::vector<Case> cases = {
        {"bf16 both ways with values, 200 of 210 by 272", bf16, 200, 210, 272, Activation::BIAS_RELU, bf16, e4m3, e4m3},
        {"bf16 one row by 16", bf16, 1, 1, 16, Activation::NONE, std::nullopt, e4m3, e4m3},
        {"bf16 along rows, 5 by 64", bf16, 5, 8, 64, Activation::BIAS, std::nullopt, e4m3, std::nullopt},
        {"bf16 along columns with fp32 values, 129 by 16", bf16, 129, 129, 16, Activation::NONE, fp32, std::nullopt, e4m3},
        {"fp32 both ways e5m2, 33 by 48", fp32, 33, 40, 48, Activation::BIAS, std::nullopt, e5m2, e5m2},
        {"fp32 along rows, non-finite, 70 by 96", fp32, 70, 70, 96, Activation::BIAS, std::nullopt, e4m3, std::nullopt, true},
        {"fp32 both ways with values, 128 by 128", fp32, 128, 128, 128, Activation::BIAS_RELU, fp32, e4m3, e4m3},
        {"fp16 both ways with values, 64 by 80", fp16, 64, 70, 80, Activation::BIAS_RELU, fp16, e4m3, e5m2},
        {"bf16 with a value operand, 257 by 160", bf16, 257, 260, 160, Activation::BIAS_RELU_PLUS_VALUE, bf16, e4m3, e4m3},
        {"bf16 both ways, non-finite, 300 by 144", bf16, 300, 300, 144, Activation::BIAS, std::nullopt, e4m3, e4m3, true},
        {"fp32 with bf16 values, 141 of 150 by 144", fp32, 141, 150, 144, Activation::BIAS_RELU_PLUS_VALUE, bf16, e4m3, e4m3},
        {"bf16 with fp32 values, 45 by 96", bf16, 45, 45, 96, Activation::BIAS, fp32, e4m3, e5m2},
    };
    uint32_t seed = 2326;
    for (const Case& c : cases) runCase(c, seed++);
}

// The launch is refused where what it is handed is not what the kernel stores, or is too short for the rows.
TEST(Fp8BlockStore, ALaunchIsHandedWhatItsKernelStores) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Spec spec = bothWays(DataType::BF16, 64);
    spec.along_columns.reset();
    const Fp8BlockStoreKernel kernel(spec, 0);
    const uint64_t rows = 40;
    Tensor z(gpuPlacement, TensorDescriptor(DataType::BF16, {rows * 64}));
    Tensor bias(gpuPlacement, TensorDescriptor(DataType::BF16, {64}));
    Tensor yr(gpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {rows * 64}));
    Tensor scales(gpuPlacement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongRowsScaleBytes(spec, rows)}));
    Tensor short_scales(gpuPlacement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongRowsScaleBytes(spec, rows) - 1}));
    Fp8BlockStoreKernel::Outputs outputs;
    outputs.along_rows = &yr;
    outputs.along_rows_scales = &scales;
    EXPECT_NO_THROW(kernel.run(z, {bias}, {}, outputs, rows, stream));
    EXPECT_THROW(kernel.run(z, {}, {}, outputs, rows, stream), std::invalid_argument);       // the epilogue's bias
    EXPECT_THROW(kernel.run(z, {bias}, {}, outputs, rows + 1, stream), std::invalid_argument);  // z is 40 rows
    Fp8BlockStoreKernel::Outputs wrong = outputs;
    wrong.along_rows_scales = &short_scales;
    EXPECT_THROW(kernel.run(z, {bias}, {}, wrong, rows, stream), std::invalid_argument);
    wrong = outputs;
    wrong.along_columns = &yr;  // the kernel stores nothing along columns
    wrong.along_columns_scales = &scales;
    EXPECT_THROW(kernel.run(z, {bias}, {}, wrong, rows, stream), std::invalid_argument);
    wrong = outputs;
    wrong.values = &z;
    EXPECT_THROW(kernel.run(z, {bias}, {}, wrong, rows, stream), std::invalid_argument);
    stream.synchronize();
}

// z and a value operand as rows at a pitch (Spec::z_pitch, value_operand_pitches): a gated unit's two halves of one
// [rows, 2F] tensor, read where they are. Every byte the kernel writes is the bytes it writes from the same values as
// dense tensors. A span at another pitch than the spec's is refused, and so is a pitched spec run on tensors.
TEST(Fp8BlockStore, RowsAtAPitchAreReadWhereTheyAre) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        SCOPED_TRACE(dtype == DataType::BF16 ? "BF16" : "FP32");
        const uint64_t rows = 200, half = 96;
        std::mt19937 gen(91);
        std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
        std::vector<uint8_t> wide, value, gate;
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint64_t c = 0; c < 2 * half; ++c) {
                const float x = unit(gen) * std::ldexp(1.0f, static_cast<int>((r / 9 + c / 7) % 7) - 3);
                append(wide, dtype, x);
                append(c < half ? value : gate, dtype, x);
            }
        }
        const Tensor wide_gpu = gpuOfBytes(dtype, rows * 2 * half, wide, stream);
        const Tensor value_gpu = gpuOfBytes(dtype, rows * half, value, stream);
        const Tensor gate_gpu = gpuOfBytes(dtype, rows * half, gate, stream);

        Spec dense;
        dense.input_dtype = dtype;
        dense.columns = half;
        dense.values = DataType::BF16;
        dense.along_rows = DataType::FP8_E4M3;
        dense.along_columns = DataType::FP8_E5M2;
        dense.epilogue.value_operands = {dtype};
        dense.epilogue.statements = {"const float gate{j} = {v0};"};
        dense.epilogue.result = "{acc} * (gate{j} / (1.0f + expf(-gate{j})))";
        Spec pitched = dense;
        pitched.z_pitch = 2 * half;
        pitched.value_operand_pitches = {2 * half};
        EXPECT_EQ(Fp8BlockStore::emit(dense).source.find("_first = "), std::string::npos) << "a dense spec's source is as it was";
        EXPECT_NE(Fp8BlockStore::emit(pitched).source.find("z_first = "), std::string::npos);

        const auto run = [&](const Spec& spec, bool spans) {
            const Fp8BlockStoreKernel kernel(spec, 0);
            Tensor y(gpuPlacement, TensorDescriptor(DataType::BF16, {rows, half}));
            Tensor yr(gpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {rows, half}));
            Tensor yc(gpuPlacement, TensorDescriptor(DataType::FP8_E5M2, {rows, half}));
            Tensor yr_scales(gpuPlacement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongRowsScaleBytes(spec, rows)}));
            Tensor yc_scales(gpuPlacement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongColumnsScaleBytes(spec, rows)}));
            Fp8BlockStoreKernel::Outputs outputs{&y, &yr, &yr_scales, &yc, &yc_scales};
            if (spans) {
                const StridedSpan z_span(wide_gpu, 0, {rows, half}, {2 * half, 1});
                const StridedSpan gate_span(wide_gpu, half, {rows, half}, {2 * half, 1});
                EXPECT_EQ(Fp8BlockStoreKernel::rowPitch(z_span), std::optional<uint64_t>(2 * half));
                kernel.runOnSpans(z_span, {}, {gate_span}, outputs, rows, stream);
                EXPECT_THROW(kernel.runOnSpans(value_gpu, {}, {gate_span}, outputs, rows, stream), std::invalid_argument) << "z at its columns";
                EXPECT_THROW(kernel.run(value_gpu, {}, {gate_gpu}, outputs, rows, stream), std::invalid_argument) << "a pitched spec on tensors";
            } else {
                kernel.run(value_gpu, {}, {gate_gpu}, outputs, rows, stream);
            }
            stream.synchronize();
            return std::vector<std::vector<uint8_t>>{bytesFromGpu(y, stream), bytesFromGpu(yr, stream), bytesFromGpu(yr_scales, stream),
                                                     bytesFromGpu(yc, stream), bytesFromGpu(yc_scales, stream)};
        };
        const std::vector<std::vector<uint8_t>> want = run(dense, false);
        const std::vector<std::vector<uint8_t>> got = run(pitched, true);
        const char* names[] = {"the values", "along rows", "the scales along rows", "down the columns", "the scales down the columns"};
        for (size_t i = 0; i < want.size(); ++i) expectSameBytes(got[i], want[i], names[i], i % 2 == 0 && i > 0 ? 1 : half);
    }
}

// A gated unit's gradient computed in column windows (Spec::windows): the two halves of dX, each from dH and the two
// halves of the unit's input read at their pitch, with no z. Every byte the kernel writes is the bytes the plain kernel
// writes from the same gradient, worked out beforehand, as FP32. The epilogues only multiply and add, so the values
// worked out here are the GPU's. A window may be left out: its columns are 0.
TEST(Fp8BlockStore, AGatedUnitsGradientIsComputedInItsColumnWindows) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (const auto& [rows, half] : std::vector<std::pair<uint64_t, uint64_t>>{{200, 96}, {37, 64}, {64, 32}}) {
            for (int layout = 0; layout < 3; ++layout) {  // both windows; the second only; the first only
                SCOPED_TRACE(std::string(dtype == DataType::BF16 ? "BF16" : "FP32") + " rows " + std::to_string(rows) + " half " +
                             std::to_string(half) + " layout " + std::to_string(layout));
                const uint64_t columns = 2 * half;
                std::vector<uint8_t> dh_bytes, x_bytes, z_bytes;
                std::vector<float> dh(rows * half), x(rows * columns);
                for (uint64_t r = 0; r < rows; ++r) {
                    for (uint64_t c = 0; c < half; ++c) dh[r * half + c] = append(dh_bytes, dtype, std::sin(0.3f * r + 0.7f * c) * (1 + r % 3));
                    for (uint64_t c = 0; c < columns; ++c) x[r * columns + c] = append(x_bytes, dtype, std::cos(0.11f * r - 0.23f * c) * 2);
                }
                for (uint64_t r = 0; r < rows; ++r) {
                    for (uint64_t c = 0; c < columns; ++c) {
                        const uint64_t lc = c % half;
                        const float v0 = dh[r * half + lc], v1 = x[r * columns + lc], v2 = x[r * columns + half + lc];
                        float u = 0.0f;
                        if (c < half && layout != 1) u = v0 * v2;
                        if (c >= half && layout != 2) {
                            const float t = v1 * v0;
                            u = t * (1.0f + v2);
                        }
                        append(z_bytes, DataType::FP32, u);
                    }
                }
                const Tensor dh_gpu = gpuOfBytes(dtype, rows * half, dh_bytes, stream);
                const Tensor x_gpu = gpuOfBytes(dtype, rows * columns, x_bytes, stream);
                const Tensor z_gpu = gpuOfBytes(DataType::FP32, rows * columns, z_bytes, stream);

                Spec dense;
                dense.input_dtype = DataType::FP32;
                dense.columns = columns;
                dense.values = DataType::FP32;
                dense.along_rows = DataType::FP8_E4M3;
                dense.along_columns = DataType::FP8_E5M2;
                dense.epilogue.result = "{acc}";
                Spec windowed = dense;
                windowed.input_dtype = dtype;
                windowed.epilogue.value_operands = {dtype, dtype, dtype};
                windowed.value_operand_pitches = {half, columns, columns};
                if (layout != 1) windowed.windows.push_back({0, half, {}, "{v0} * {v2}"});
                if (layout != 2) windowed.windows.push_back({half, half, {"const float t{j} = {v1} * {v0};"}, "t{j} * (1.0f + {v2})"});

                const auto run = [&](const Spec& spec) {
                    const Fp8BlockStoreKernel kernel(spec, 0);
                    Tensor y(gpuPlacement, TensorDescriptor(DataType::FP32, {rows, columns}));
                    Tensor yr(gpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {rows, columns}));
                    Tensor yc(gpuPlacement, TensorDescriptor(DataType::FP8_E5M2, {rows, columns}));
                    Tensor yr_scales(gpuPlacement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongRowsScaleBytes(spec, rows)}));
                    Tensor yc_scales(gpuPlacement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongColumnsScaleBytes(spec, rows)}));
                    Fp8BlockStoreKernel::Outputs outputs{&y, &yr, &yr_scales, &yc, &yc_scales};
                    if (spec.windows.empty()) {
                        kernel.run(z_gpu, {}, {}, outputs, rows, stream);
                    } else {
                        const StridedSpan dh_span(dh_gpu, 0, {rows, half}, {half, 1});
                        const StridedSpan value_span(x_gpu, 0, {rows, half}, {columns, 1});
                        const StridedSpan gate_span(x_gpu, half, {rows, half}, {columns, 1});
                        kernel.runOnSpans(dh_span, {}, {dh_span, value_span, gate_span}, outputs, rows, stream);
                        EXPECT_THROW(kernel.run(z_gpu, {}, {}, outputs, rows, stream), std::invalid_argument) << "a windowed spec on tensors";
                    }
                    stream.synchronize();
                    return std::vector<std::vector<uint8_t>>{bytesFromGpu(y, stream), bytesFromGpu(yr, stream), bytesFromGpu(yr_scales, stream),
                                                             bytesFromGpu(yc, stream), bytesFromGpu(yc_scales, stream)};
                };
                const std::vector<std::vector<uint8_t>> want = run(dense);
                const std::vector<std::vector<uint8_t>> got = run(windowed);
                const char* names[] = {"the values", "along rows", "the scales along rows", "down the columns", "the scales down the columns"};
                for (size_t i = 0; i < want.size(); ++i) expectSameBytes(got[i], want[i], names[i], i == 0 ? 4 * columns : i % 2 == 0 ? 1 : columns);
            }
        }
    }
}

namespace {

// z = relu(a + bias) over [rows, columns]: a pointwise kernel in any loop, as a layer's emitted expression is given.
FusableKernel reluOfSum(DataType dtype, uint64_t rows, uint64_t columns) {
    const Expression sum = Expression::input("a") + Expression::input("b");
    return fusablePointwise("relu_add", Expression::outputs({{"y", sum.relu()}}).physicalOutputs(),
                            {{"a", {"a", dtype, rows * columns}}, {"b", {"bias", dtype, columns}}}, {{"y", {"z", dtype, rows * columns}}}, columns);
}

const std::map<std::string, std::string> kStoreTensors = {{"z", "z"}, {"yr", "yr"}, {"yr_scales", "yr_scales"}, {"yc", "yc"}, {"yc_scales", "yc_scales"}};

}  // namespace

// The store as the kernel stitcher takes it (Fp8BlockStore::fusableSource): a loop of its own whose z is loaded at a mark, so
// that what makes z runs there and z is not written; its channel and value operands, and every output, are its own. Alone it is
// the store. A kernel before it may make z and nothing else of it; no kernel joins after it.
TEST(Fp8BlockStore, TheStitcherTakesWhatMakesItsMatrixAndNothingAfter) {
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        SCOPED_TRACE(dtype == DataType::BF16 ? "BF16" : "FP32");
        const uint64_t rows = 70, columns = 96;
        Spec spec = bothWays(dtype, columns);
        spec.epilogue = Epilogue{};
        spec.epilogue.result = "{acc}";
        const FusableKernel store = Fp8BlockStoreKernel::fusable(spec, rows, kStoreTensors);
        const KernelStitcher::KernelSource& source = store.source;
        EXPECT_EQ(source.label, "fp8_block_store");
        EXPECT_TRUE(source.ownsLoop());
        EXPECT_TRUE(source.sensitive);
        EXPECT_EQ(source.elements_per_slot, dtype == DataType::BF16 ? 8u : 4u);  // 16 bytes of z
        EXPECT_EQ(source.channels, columns);
        EXPECT_EQ(count(source.body, "@stitch load ;; z"), 32u / source.elements_per_slot);  // a step's slot
        EXPECT_EQ(count(source.body, "@stitch setup"), 1u);
        for (const KernelStitcher::KernelPort& port : source.outputs) EXPECT_EQ(port.access, KernelStitcher::PortAccess::Other) << port.name;

        const FusableKernel producer = reluOfSum(dtype, rows, columns);
        EXPECT_EQ(KernelStitcher::whyNotFused({producer.source}, store.source), "");
        const KernelStitcher::StitchedKernel fused = KernelStitcher::stitch({producer.source, store.source}, {});
        for (const KernelStitcher::StitchedKernel::Argument& argument : fused.arguments) EXPECT_NE(argument.name, "z");
        EXPECT_EQ(fused.owner, 1);
        EXPECT_EQ(count(fused.source, "(z + ("), 0u);  // z's loads (a packet of a slot: z + (index + first))
        const KernelStitcher::StitchedKernel kept = KernelStitcher::stitch({producer.source, store.source}, {"z"});
        EXPECT_TRUE(std::any_of(kept.arguments.begin(), kept.arguments.end(), [](const auto& argument) { return argument.name == "z" && argument.written; }));
        const KernelStitcher::StitchedKernel alone = KernelStitcher::stitch({store.source}, {});
        EXPECT_EQ(count(alone.source, "(z + ("), 32u / source.elements_per_slot);  // a packet a step's slot

        // What makes a value operand, and what reads a copy, are not one kernel with it.
        Spec with_operand = spec;
        with_operand.epilogue.value_operands = {DataType::FP32};
        with_operand.epilogue.result = "{acc} * {v0}";
        std::map<std::string, std::string> tensors = kStoreTensors;
        tensors.emplace("v0", "z");
        tensors["z"] = "w";
        EXPECT_NE(KernelStitcher::whyNotFused({reluOfSum(DataType::FP32, rows, columns).source}, Fp8BlockStoreKernel::fusable(with_operand, rows, tensors).source), "");
        KernelStitcher::KernelSource reader = producer.source;
        reader.inputs[0].tensor = "yr";
        reader.inputs[0].dtype = DataType::FP8_E4M3;
        reader.outputs[0].tensor = "after";
        EXPECT_NE(KernelStitcher::whyNotFused({store.source}, reader), "");
    }
    // Windows, or rows at a pitch, are not stitched.
    Spec pitched = bothWays(DataType::BF16, 64);
    pitched.z_pitch = 128;
    EXPECT_THROW((void)Fp8BlockStore::fusableSource(pitched, 8), std::invalid_argument);
}

// Stitched after the kernel that makes its matrix, the store stores what it stores of that matrix as computed, in FP32: every
// byte of both copies and their scales is the store's of an FP32 z holding relu(a + bias), for BF16 tensors too (z is not
// rounded to BF16 where the kernel makes it). Apart, the kernels store the same of an FP32 z.
TEST(Fp8BlockStore, StitchedAfterWhatMakesItsMatrixItStoresThatMatrixAsComputed) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const uint64_t rows = 150, columns = 96;  // rows past a tile of 128, columns past one of 32
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        SCOPED_TRACE(dtype == DataType::BF16 ? "BF16" : "FP32");
        std::vector<uint8_t> a_bytes, bias_bytes, z_bytes;
        std::vector<float> a(rows * columns), bias(columns);
        for (uint64_t i = 0; i < a.size(); ++i)
            a[i] = append(a_bytes, dtype, 3.0f * std::sin(0.37f * static_cast<float>(i) + 0.1f) * (1.0f + static_cast<float>(i / columns % 9)));
        for (uint64_t c = 0; c < columns; ++c) bias[c] = append(bias_bytes, dtype, 0.25f * std::cos(1.3f * static_cast<float>(c)));
        for (uint64_t i = 0; i < a.size(); ++i) {
            const float sum = a[i] + bias[i % columns];
            (void)append(z_bytes, DataType::FP32, sum > 0.0f ? sum : 0.0f);
        }

        // Want: the store of an FP32 z.
        Spec reference = bothWays(DataType::FP32, columns);
        reference.epilogue = Epilogue{};
        reference.epilogue.result = "{acc}";
        const Fp8BlockStoreKernel kernel(reference, 0);
        const Tensor z = gpuOfBytes(DataType::FP32, rows * columns, z_bytes, stream);
        Tensor yr(gpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {rows * columns}));
        Tensor yc(gpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {rows * columns}));
        Tensor yr_scales(gpuPlacement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongRowsScaleBytes(reference, rows)}));
        Tensor yc_scales(gpuPlacement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongColumnsScaleBytes(reference, rows)}));
        Fp8BlockStoreKernel::Outputs outputs;
        outputs.along_rows = &yr;
        outputs.along_rows_scales = &yr_scales;
        outputs.along_columns = &yc;
        outputs.along_columns_scales = &yc_scales;
        kernel.run(z, {}, {}, outputs, rows, stream);
        const std::map<std::string, std::vector<uint8_t>> want = {{"yr", bytesFromGpu(yr, stream)},
                                                                  {"yc", bytesFromGpu(yc, stream)},
                                                                  {"yr_scales", bytesFromGpu(yr_scales, stream)},
                                                                  {"yc_scales", bytesFromGpu(yc_scales, stream)}};

        Spec spec = reference;
        spec.input_dtype = dtype;
        const std::vector<FusableKernel> sequence = {reluOfSum(dtype, rows, columns), Fp8BlockStoreKernel::fusable(spec, rows, kStoreTensors)};
        for (const KernelStitcher::Grouping grouping : {KernelStitcher::Grouping::Fused, KernelStitcher::Grouping::Separate}) {
            // Apart, z is written in its dtype: compared only where that is FP32.
            if (grouping == KernelStitcher::Grouping::Separate && dtype != DataType::FP32) continue;
            const StitchedKernels stitched(sequence, {}, grouping, /*at_limit=*/false, stream);
            EXPECT_EQ(stitched.kernels().size(), grouping == KernelStitcher::Grouping::Fused ? 1u : 2u);
            EXPECT_EQ(stitched.tensors().contains("z"), grouping == KernelStitcher::Grouping::Separate);
            std::unordered_map<std::string, Tensor> tensors;
            for (const auto& [name, need] : stitched.tensors()) {
                if (name == "a") {
                    tensors.emplace(name, gpuOfBytes(dtype, rows * columns, a_bytes, stream));
                } else if (name == "bias") {
                    tensors.emplace(name, gpuOfBytes(dtype, columns, bias_bytes, stream));
                } else {
                    Tensor written(gpuPlacement, TensorDescriptor(need.dtype, {need.elements}));
                    written.memsetAsync(stream, 0xA5);  // every byte is written
                    tensors.emplace(name, written);
                }
            }
            stitched.run(tensors, stream);
            for (const auto& [name, bytes] : want) expectSameBytes(bytesFromGpu(tensors.at(name), stream), bytes, name, name == "yr" || name == "yc" ? columns : 1);
        }
    }
}
