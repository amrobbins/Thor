// The unfold that writes FP8 blocks (Utilities/Expression/Fp8UnfoldStoreSource.h): what it refuses, that its source
// reads x once and stores every plane, and, on a device, that every byte it writes is Thor's rule's on the unfolded
// matrix (thor/Rounding.h, "Block scales"), the scales' padding included. The convolution its tensors make through the
// FP8 GEMMs: CublasFp8BlockScaledGemmTest.cpp.

#include "Utilities/Expression/Fp8UnfoldStore.h"
#include "Utilities/Expression/Fp8UnfoldStoreSource.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;
using Fp8UnfoldStore::Spec;

namespace {

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
const uint8_t kUntouched = 0xA5;
const uint64_t kRoom = 64;  // bytes past what a launch writes, to be left as they were

Spec specOf(DataType dtype, uint32_t height, uint32_t width, uint32_t channels, uint32_t kernel_height, uint32_t kernel_width) {
    Spec spec;
    spec.input_dtype = dtype;
    spec.height = height;
    spec.width = width;
    spec.channels = channels;
    spec.kernel_height = kernel_height;
    spec.kernel_width = kernel_width;
    spec.along_rows = DataType::FP8_E4M3;
    spec.along_columns = DataType::FP8_E4M3;
    return spec;
}

// The same at a stride, with `padding` zeros above and to the left, its planes out_height by out_width.
Spec stridedSpecOf(DataType dtype, uint32_t height, uint32_t width, uint32_t channels, uint32_t kernel_height, uint32_t kernel_width,
                   uint32_t stride_height, uint32_t stride_width, uint32_t padding_height, uint32_t padding_width, uint32_t out_height,
                   uint32_t out_width) {
    Spec spec = specOf(dtype, height, width, channels, kernel_height, kernel_width);
    spec.stride_height = stride_height;
    spec.stride_width = stride_width;
    spec.padding_height = padding_height;
    spec.padding_width = padding_width;
    spec.out_height = out_height;
    spec.out_width = out_width;
    return spec;
}

size_t count(const std::string& text, const std::string& what) {
    size_t found = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++found;
    return found;
}

Tensor untouched(DataType dtype, uint64_t bytes, Stream& stream) {
    Tensor gpu(gpuPlacement, TensorDescriptor(dtype, {bytes}));
    gpu.memsetAsync(stream, kUntouched);
    return gpu;
}

std::vector<uint8_t> bytesFromGpu(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const uint8_t* const in = static_cast<const uint8_t*>(cpu.getMemPtr<void>());
    return std::vector<uint8_t>(in, in + cpu.getArraySizeInBytes());
}

// A matrix [rows, columns] under Thor's rule, its blocks of 32 along the columns or down the rows.
struct Quantized {
    std::vector<uint8_t> elements;
    std::vector<uint8_t> scales;
};
Quantized quantized(const std::vector<float>& m, uint64_t rows, uint64_t columns, bool along_rows, DataType dtype) {
    const bool e5m2 = dtype == DataType::FP8_E5M2;
    const uint64_t outers = along_rows ? rows : columns, k = along_rows ? columns : rows;
    const uint64_t padded = thor::rounding::ue8m0PaddedBlocks(k);
    Quantized q;
    q.elements.resize(rows * columns);
    q.scales.assign(thor::rounding::ue8m0ScaleBytes(outers, k), 0);
    for (uint64_t outer = 0; outer < outers; ++outer) {
        for (uint64_t block = 0; block * 32 < k; ++block) {
            const auto at = [&](uint64_t l) { return along_rows ? outer * columns + l : l * columns + outer; };
            const uint64_t end = std::min(k, block * 32 + 32);
            float amax = 0.0f;
            for (uint64_t l = block * 32; l < end; ++l) amax = thor::rounding::amaxWith(amax, m[at(l)]);
            const unsigned char scale = thor::rounding::ue8m0ScaleOf(amax, e5m2 ? thor::rounding::kE5m2Largest : thor::rounding::kE4m3Largest);
            q.scales[thor::rounding::ue8m0ScaleOffset(outer, block, padded)] = scale;
            for (uint64_t l = block * 32; l < end; ++l) {
                const float scaled = m[at(l)] * thor::rounding::ue8m0Reciprocal(scale);
                q.elements[at(l)] = e5m2 ? thor::rounding::toE5m2(scaled).__x : thor::rounding::toE4m3(scaled).__x;
            }
        }
    }
    return q;
}

void expectSameBytes(const std::vector<uint8_t>& got, std::vector<uint8_t> want, const std::string& what) {
    want.resize(want.size() + kRoom, kUntouched);
    ASSERT_EQ(got.size(), want.size()) << what;
    uint64_t differing = 0, first = 0;
    for (uint64_t i = 0; i < got.size(); ++i)
        if (got[i] != want[i] && differing++ == 0) first = i;
    EXPECT_EQ(differing, 0u) << what << ": " << differing << " bytes differ, the first at byte " << first << ": " << static_cast<int>(got[first])
                             << " for " << static_cast<int>(want[first]);
}

void runCase(const Spec& spec, uint64_t images, uint32_t seed) {
    const uint64_t H = spec.height, W = spec.width, C = spec.channels, T = spec.taps();
    const uint64_t OH = spec.outHeight(), OW = spec.outWidth();  // the planes'
    const uint64_t CP = spec.paddedChannels();                   // a plane's width along rows: its last columns 0
    const std::string name = std::to_string(images) + " images of " + std::to_string(H) + "x" + std::to_string(W) + "x" + std::to_string(C) +
                             ", kernel " + std::to_string(spec.kernel_height) + "x" + std::to_string(spec.kernel_width) +
                             (spec.rows_by_image ? ", a row an image" : "") +
                             (spec.same() ? std::string()
                                          : ", stride " + std::to_string(spec.stride_height) + "x" + std::to_string(spec.stride_width) + ", padding " +
                                                std::to_string(spec.paddingHeight()) + "x" + std::to_string(spec.paddingWidth()) + ", planes " +
                                                std::to_string(OH) + "x" + std::to_string(OW));
    SCOPED_TRACE(name);
    Stream stream(0);
    const Fp8UnfoldStoreKernel kernel(spec, 0);
    std::printf("  fp8 unfold, %s: registers %u, blocks an SM %u\n", name.c_str(), kernel.registersPerThread(), kernel.blocksPerSm());

    // x with a magnitude that changes along both axes, and whole blocks of zeros.
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::vector<float> x(images * H * W * C);
    Tensor x_cpu(cpuPlacement, TensorDescriptor(spec.input_dtype, {images, H, W, C}));
    for (uint64_t i = 0; i < x.size(); ++i) {
        const uint64_t c = i % C, r = i / C;
        const float value = (r / 32 + c / 32) % 5 == 3 ? 0.0f : unit(gen) * std::ldexp(1.0f, static_cast<int>((r / 7 + c / 5) % 9) - 4);
        if (spec.input_dtype == DataType::BF16) {
            x_cpu.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(value);
            x[i] = __bfloat162float(x_cpu.getMemPtr<__nv_bfloat16>()[i]);
        } else {
            x_cpu.getMemPtr<float>()[i] = value;
            x[i] = value;
        }
    }
    Tensor x_gpu(gpuPlacement, TensorDescriptor(spec.input_dtype, {images, H, W, C}));
    x_gpu.copyFromAsync(x_cpu, stream);

    // The unfolded matrices: rows image, position; and rows position, image, the images padded to thirty-twos with 0.
    const uint64_t padded = (images + 31) / 32 * 32, column_taps = spec.columns_unfolded ? T : 1;
    std::vector<float> rows_matrix(images * OH * OW * T * CP, 0.0f), columns_matrix(OH * OW * padded * column_taps * C, 0.0f);
    for (uint64_t n = 0; n < images; ++n) {
        for (uint64_t s = 0; s < OH * OW; ++s) {
            for (uint64_t t = 0; t < T; ++t) {
                const int64_t h = static_cast<int64_t>(s / OW * spec.stride_height + t / spec.kernel_width) - spec.paddingHeight();
                const int64_t w = static_cast<int64_t>(s % OW * spec.stride_width + t % spec.kernel_width) - spec.paddingWidth();
                // With the positions reversed, position s's row is as far from the end.
                const uint64_t row = spec.reversed ? OH * OW - 1 - s : s;
                const bool in = h >= 0 && h < static_cast<int64_t>(H) && w >= 0 && w < static_cast<int64_t>(W);
                for (uint64_t c = 0; c < C; ++c) {
                    const float value = in ? x[((n * H + static_cast<uint64_t>(h)) * W + static_cast<uint64_t>(w)) * C + c] : 0.0f;
                    rows_matrix[((n * OH * OW + row) * T + t) * CP + c] = value;
                    if (spec.columns_unfolded)
                        columns_matrix[((row * padded + n) * T + t) * C + c] = value;
                    else if (t == T / 2)
                        columns_matrix[(row * padded + n) * C + c] = value;
                }
            }
        }
    }

    Tensor yr, yr_scales, yc, yc_scales;
    Fp8UnfoldStoreKernel::Outputs outputs;
    if (spec.along_rows.has_value()) {
        yr = untouched(spec.along_rows.value(), rows_matrix.size() + kRoom, stream);
        yr_scales = untouched(DataType::UINT8, Fp8UnfoldStore::alongRowsScaleBytes(spec, images) + kRoom, stream);
        outputs.along_rows = &yr;
        outputs.along_rows_scales = &yr_scales;
    }
    if (spec.along_columns.has_value()) {
        yc = untouched(spec.along_columns.value(), columns_matrix.size() + kRoom, stream);
        yc_scales = untouched(DataType::UINT8, Fp8UnfoldStore::alongColumnsScaleBytes(spec, images) + kRoom, stream);
        outputs.along_columns = &yc;
        outputs.along_columns_scales = &yc_scales;
    }
    const uint64_t scratch_bytes = Fp8UnfoldStore::scratchBytes(spec, images);
    Tensor scratch = untouched(DataType::UINT8, scratch_bytes + kRoom, stream);
    kernel.run(x_gpu, outputs, scratch, images, stream);
    stream.synchronize();

    const std::vector<uint8_t> scratch_after = bytesFromGpu(scratch, stream);
    EXPECT_TRUE(std::all_of(scratch_after.begin() + static_cast<int64_t>(scratch_bytes), scratch_after.end(), [](uint8_t b) { return b == kUntouched; }));
    if (spec.along_rows.has_value()) {
        // The same values as rows of positions, or as rows of whole images: blocks of other scales' places.
        const Quantized want = spec.rows_by_image ? quantized(rows_matrix, images, OH * OW * T * CP, /*along_rows=*/true, spec.along_rows.value())
                                                  : quantized(rows_matrix, images * OH * OW, T * CP, /*along_rows=*/true, spec.along_rows.value());
        expectSameBytes(bytesFromGpu(yr, stream), want.elements, "the planes along rows");
        expectSameBytes(bytesFromGpu(yr_scales, stream), want.scales, "the scales along rows");
    }
    if (spec.along_columns.has_value()) {
        const Quantized want = quantized(columns_matrix, OH * OW * padded, column_taps * C, /*along_rows=*/false, spec.along_columns.value());
        expectSameBytes(bytesFromGpu(yc, stream), want.elements, "the tensor along columns");
        expectSameBytes(bytesFromGpu(yc_scales, stream), want.scales, "the scales along columns");
    }
}

}  // namespace

TEST(Fp8UnfoldStore, ASpecTheKernelDoesNotRunIsRefused) {
    const DataType bf16 = DataType::BF16;
    EXPECT_NO_THROW(Fp8UnfoldStore::validate(specOf(bf16, 14, 14, 256, 3, 3)));
    EXPECT_NO_THROW(Fp8UnfoldStore::validate(specOf(bf16, 1, 64, 32, 1, 5)));                       // rank 1
    EXPECT_NO_THROW(Fp8UnfoldStore::validate(specOf(bf16, 14, 14, 48, 3, 3)));                      // half a tile of channels
    EXPECT_NO_THROW(Fp8UnfoldStore::validate(specOf(bf16, 14, 14, 16, 3, 3)));
    EXPECT_THROW(Fp8UnfoldStore::validate(specOf(bf16, 14, 14, 40, 3, 3)), std::invalid_argument);  // no multiple of 16
    EXPECT_NO_THROW(Fp8UnfoldStore::validate(specOf(bf16, 14, 14, 64, 2, 3)));  // an even side: a zero above, none below
    EXPECT_THROW(Fp8UnfoldStore::validate(specOf(bf16, 14, 14, 64, 7, 7)), std::invalid_argument);  // 49 taps
    EXPECT_THROW(Fp8UnfoldStore::validate(specOf(bf16, 1, 14, 64, 5, 1)), std::invalid_argument);   // past the whole image
    EXPECT_THROW(Fp8UnfoldStore::validate(specOf(DataType::FP8_E4M3, 14, 14, 64, 3, 3)), std::invalid_argument);
    Spec spec = specOf(bf16, 14, 14, 64, 3, 3);
    spec.along_rows.reset();
    spec.along_columns.reset();
    EXPECT_THROW(Fp8UnfoldStore::validate(spec), std::invalid_argument);
    spec.along_rows = bf16;
    EXPECT_THROW(Fp8UnfoldStore::validate(spec), std::invalid_argument);

    // Strided, or padded otherwise than by half.
    EXPECT_NO_THROW(Fp8UnfoldStore::validate(stridedSpecOf(bf16, 56, 56, 128, 3, 3, 2, 2, 1, 1, 28, 28)));  // ResNet's
    EXPECT_NO_THROW(Fp8UnfoldStore::validate(stridedSpecOf(bf16, 56, 56, 256, 1, 1, 2, 2, 0, 0, 28, 28)));  // and its shortcut
    EXPECT_NO_THROW(Fp8UnfoldStore::validate(stridedSpecOf(bf16, 56, 56, 96, 2, 2, 2, 2, 0, 0, 28, 28)));   // ConvNeXt's
    EXPECT_NO_THROW(Fp8UnfoldStore::validate(stridedSpecOf(bf16, 15, 15, 64, 3, 3, 1, 1, 0, 0, 13, 13)));   // no padding
    const auto refused = [](const Spec& refused_spec, const std::string& why) {
        const char* const reason = Fp8UnfoldStore::refusal(refused_spec);
        ASSERT_NE(reason, nullptr) << why;
        EXPECT_NE(std::string(reason).find(why), std::string::npos) << reason;
        EXPECT_THROW(Fp8UnfoldStore::validate(refused_spec), std::invalid_argument);
    };
    refused(stridedSpecOf(bf16, 14, 14, 64, 3, 3, 1, 1, 2, 2, 16, 16), "more positions");   // planes larger than the image
    refused(stridedSpecOf(bf16, 16, 16, 64, 3, 3, 4, 4, 0, 0, 4, 4), "narrower than its stride");
    refused(stridedSpecOf(bf16, 14, 14, 64, 3, 3, 2, 2, 3, 1, 7, 7), "less than the kernel's side");
    spec = stridedSpecOf(bf16, 14, 14, 64, 3, 3, 2, 2, 1, 1, 7, 7);
    spec.reversed = true;
    refused(spec, "nothing is reversed");
    spec.reversed = false;
    spec.columns_unfolded = false;
    refused(spec, "is the planes");
}

// Channels that are 16 more than a multiple of 32: along rows a plane is as wide as the next multiple, along columns the
// tensor is exactly the channels wide, and the last tile's upper lanes read nothing.
TEST(Fp8UnfoldStore, ChannelsInSixteensPadAPlaneAlongRows) {
    const Spec half = specOf(DataType::BF16, 14, 14, 48, 3, 3);
    EXPECT_EQ(half.paddedChannels(), 64u);
    EXPECT_EQ(half.rowsColumns(), 9u * 64u);
    EXPECT_EQ(half.columnsColumns(), 9u * 48u);
    EXPECT_EQ(Fp8UnfoldStore::gridBlocks(half, 64), 196u);  // 196 positions by 2 x 32 images by 2 tiles of channels, 4 a block
    EXPECT_EQ(Fp8UnfoldStore::rowsScratchBytes(half, 60), 64u * 2u * 224u);
    EXPECT_EQ(Fp8UnfoldStore::alongRowsScaleBytes(half, 64), thor::rounding::ue8m0ScaleBytes(64 * 196, 9 * 64));
    EXPECT_EQ(Fp8UnfoldStore::alongColumnsScaleBytes(half, 64), thor::rounding::ue8m0ScaleBytes(9 * 48, 64 * 196));
    const std::string source = Fp8UnfoldStore::emit(half).source;
    EXPECT_EQ(count(source, "const bool channel_in = c < 48u;"), 1u);
    EXPECT_EQ(count(source, " && channel_in) {"), 4u);          // each step's load
    EXPECT_EQ(count(source, "        if (channel_in) {"), 9u);  // each plane's stores along columns
    EXPECT_EQ(count(source, "const unsigned long long at = to_1 * 576ull + 64ull;"), 1u);
    EXPECT_EQ(count(source, "const unsigned long long down = to_1 * position_stride + 48ull;"), 1u);
    // Channels in 32s have no such test: their kernels are as they were.
    EXPECT_EQ(count(Fp8UnfoldStore::emit(specOf(DataType::BF16, 14, 14, 64, 3, 3)).source, "channel_in"), 0u);
    EXPECT_EQ(specOf(DataType::BF16, 14, 14, 64, 3, 3).paddedChannels(), 64u);

    // A row an image: a filter of 80 outputs, 3 x 3 taps and 48 inputs as [80, 9 * 64].
    Spec filter = specOf(DataType::BF16, 3, 3, 48, 1, 1);
    filter.along_columns.reset();
    filter.rows_by_image = true;
    EXPECT_NO_THROW(Fp8UnfoldStore::validate(filter));
    EXPECT_EQ(Fp8UnfoldStore::alongRowsRows(filter, 80), 80u);
    EXPECT_EQ(filter.rowsColumns(), 9u * 64u);
    EXPECT_EQ(Fp8UnfoldStore::alongRowsScaleBytes(filter, 80), thor::rounding::ue8m0ScaleBytes(80, 9 * 64));
    // The values lie as they do by position; only the scales' places differ.
    Spec by_position = filter;
    by_position.rows_by_image = false;
    EXPECT_EQ(Fp8UnfoldStore::emit(filter).source, Fp8UnfoldStore::emit(by_position).source);
    EXPECT_NE(Fp8UnfoldStore::emit(filter).scales_source, Fp8UnfoldStore::emit(by_position).scales_source);
    filter.kernel_width = 3;
    EXPECT_THROW(Fp8UnfoldStore::validate(filter), std::invalid_argument);
    filter.kernel_width = 1;
    filter.reversed = true;
    EXPECT_THROW(Fp8UnfoldStore::validate(filter), std::invalid_argument);
}

// An axis at a stride: which of the image's rows have warps, and which of them store each plane's zeros.
TEST(Fp8UnfoldStore, AnAxisAtAStrideTakesTheRowsItsPlanesHold) {
    using Fp8UnfoldStore::AxisPlan;
    using Fp8UnfoldStore::axisPlan;
    // 3 taps, stride 2, a zero above: plane 0 holds the odd rows, at (row + 1) / 2, and is 0 at its first row, which an
    // even row stores.
    AxisPlan plan = axisPlan(56, 3, 2, 1, 28).value();
    EXPECT_EQ(plan.first, 0u);
    EXPECT_EQ(plan.step, 1u);
    EXPECT_EQ(plan.count, 56u);
    ASSERT_EQ(plan.zeros.size(), 3u);
    ASSERT_EQ(plan.zeros[0].size(), 1u);
    EXPECT_EQ(plan.zeros[0][0].from, 0u);
    EXPECT_EQ(plan.zeros[0][0].to, 0u);
    EXPECT_TRUE(plan.zeros[1].empty());
    EXPECT_TRUE(plan.zeros[2].empty());
    // No zero above, one below (the image's last row is plane 1's last): plane 2 is 0 at its last row.
    plan = axisPlan(56, 3, 2, 0, 28).value();
    EXPECT_EQ(plan.count, 56u);
    EXPECT_TRUE(plan.zeros[0].empty());
    ASSERT_EQ(plan.zeros[2].size(), 1u);
    EXPECT_EQ(plan.zeros[2][0].to, 27u);
    EXPECT_EQ(plan.zeros[2][0].from, 0u);  // plane 2 holds the even rows from 2 on, so not the image's first
    // One tap at stride 2: every other row, and no zeros.
    plan = axisPlan(56, 1, 2, 0, 28).value();
    EXPECT_EQ(plan.first, 0u);
    EXPECT_EQ(plan.step, 2u);
    EXPECT_EQ(plan.count, 28u);
    EXPECT_TRUE(plan.zeros[0].empty());
    // No padding: the rows the planes reach, here all but the last.
    plan = axisPlan(8, 3, 2, 0, 3).value();
    EXPECT_EQ(plan.count, 7u);
    // Every plane's rows are stored once: those it holds, and its zeros.
    for (const uint32_t stride : {1u, 2u, 3u}) {
        for (const uint32_t kernel : {1u, 2u, 3u, 5u}) {
            for (uint32_t padding = 0; padding < kernel; ++padding) {
                for (const uint32_t size : {5u, 8u, 9u}) {
                    if (size + padding < kernel) continue;
                    const uint32_t out = (size + padding - kernel) / stride + 1;
                    const std::optional<AxisPlan> axis = axisPlan(size, kernel, stride, padding, out);
                    if (kernel < stride && kernel > 1) {
                        EXPECT_FALSE(axis.has_value());
                        continue;
                    }
                    ASSERT_TRUE(axis.has_value()) << size << ' ' << kernel << ' ' << stride << ' ' << padding;
                    for (uint32_t k = 0; k < kernel; ++k) {
                        std::vector<uint32_t> stored(out, 0);
                        for (uint32_t r = 0; r < axis->count; ++r) {
                            const int64_t over = static_cast<int64_t>(axis->first + r * axis->step) + padding - k;
                            if (over >= 0 && over % stride == 0 && over / stride < out) ++stored[static_cast<size_t>(over / stride)];
                        }
                        for (const AxisPlan::Zero& zero : axis->zeros[k]) {
                            EXPECT_EQ((zero.from - axis->first) % axis->step, 0u);
                            EXPECT_LT((zero.from - axis->first) / axis->step, axis->count);
                            const int64_t at = static_cast<int64_t>(zero.to) * stride + k - padding;
                            EXPECT_TRUE(at < 0 || at >= size);
                            ++stored[zero.to];
                        }
                        for (const uint32_t times : stored) EXPECT_EQ(times, 1u) << size << ' ' << kernel << ' ' << stride << ' ' << padding << ' ' << k;
                    }
                }
            }
        }
    }
}

// x is read once and each block made once, however many planes it is stored in; the scales go through scratch, and the
// second kernel stores them 16 bytes a lane.
TEST(Fp8UnfoldStore, TheSourceReadsOnceAndStoresEveryPlane) {
    const Spec both = specOf(DataType::BF16, 14, 14, 256, 3, 3);
    const std::string source = Fp8UnfoldStore::emit(both).source;
    EXPECT_EQ(count(source, "_scales["), 0u);
    EXPECT_EQ(count(source, "sr[((tile_image * 32ull + lane) * 8ull + tile_channel) * 224ull + position] = row_scale;"), 1u);
    EXPECT_EQ(count(source, "sc[tile * 32ull + lane] = column_scale;"), 1u);
    const std::string scales = Fp8UnfoldStore::emit(both).scales_source;
    EXPECT_EQ(count(scales, "*reinterpret_cast<uint4*>(yr_scales + "), 1u);
    EXPECT_EQ(count(scales, "*reinterpret_cast<uint4*>(yc_scales + "), 1u);
    EXPECT_EQ(count(source, "*reinterpret_cast<const float4*>(z + "), 4u);
    EXPECT_EQ(count(source, "thor::rounding::toE4m3x4("), 16u);  // 8 bytes a step of 4 steps, of each of two tensors
    EXPECT_EQ(count(source, "thor::rounding::ue8m0ScaleOf("), 2u);
    EXPECT_EQ(count(source, "__syncwarp();"), 2u);
    EXPECT_EQ(count(source, "*reinterpret_cast<unsigned long long*>(yr_"), 36u);  // 9 planes of 4 steps
    EXPECT_EQ(count(source, "*reinterpret_cast<unsigned long long*>(yc_"), 36u);
    Spec alone = both;
    alone.columns_unfolded = false;
    const std::string centre = Fp8UnfoldStore::emit(alone).source;
    EXPECT_EQ(count(centre, "*reinterpret_cast<unsigned long long*>(yr_"), 36u);
    EXPECT_EQ(count(centre, "*reinterpret_cast<unsigned long long*>(yc_"), 4u);

    EXPECT_EQ(Fp8UnfoldStore::gridBlocks(both, 64), 784u);  // 196 positions by 2 x 32 images by 8 x 32 channels, 4 a block
    // A byte a block: along rows the positions to the next multiple of 32, along columns the images.
    EXPECT_EQ(Fp8UnfoldStore::rowsScratchBytes(both, 60), 64u * 8u * 224u);
    EXPECT_EQ(Fp8UnfoldStore::scratchBytes(both, 60), 64u * 8u * 224u + 196u * 2u * 8u * 32u);
    // Reversed: each position's row is as far from the end, in both kernels.
    Spec reversed = alone;
    reversed.reversed = true;
    EXPECT_EQ(count(Fp8UnfoldStore::emit(reversed).source, " = 195u - (h_to_"), 9u);
    EXPECT_EQ(count(Fp8UnfoldStore::emit(both).source, "195u - "), 0u);
    EXPECT_EQ(count(Fp8UnfoldStore::emit(reversed).scales_source, "position = 195u - "), 2u);
    EXPECT_EQ(Fp8UnfoldStore::scalesGridBlocks(both, 64),
              ((Fp8UnfoldStore::alongRowsScaleBytes(both, 64) + Fp8UnfoldStore::alongColumnsScaleBytes(both, 64)) / 512 + 3) / 4);
    EXPECT_EQ(Fp8UnfoldStore::alongRowsRows(both, 40), 40u * 196u);
    EXPECT_EQ(Fp8UnfoldStore::alongColumnsRows(both, 40), 64u * 196u);
    EXPECT_EQ(Fp8UnfoldStore::alongRowsScaleBytes(both, 64), thor::rounding::ue8m0ScaleBytes(64 * 196, 9 * 256));
    EXPECT_EQ(Fp8UnfoldStore::alongColumnsScaleBytes(alone, 40), thor::rounding::ue8m0ScaleBytes(256, 64 * 196));

    // At stride 2 a position of x is in the planes whose offset has its parity, a store that is skipped elsewhere; the
    // tensors are the planes' size, a quarter of x's positions.
    const Spec strided = stridedSpecOf(DataType::BF16, 28, 28, 256, 3, 3, 2, 2, 1, 1, 14, 14);
    const std::string strided_source = Fp8UnfoldStore::emit(strided).source;
    EXPECT_EQ(count(strided_source, "*reinterpret_cast<const float4*>(z + "), 4u);
    EXPECT_EQ(count(strided_source, "thor::rounding::toE4m3x4("), 16u);
    EXPECT_EQ(count(strided_source, "    if (do_"), 9u);
    EXPECT_EQ(count(strided_source, "h_over_0 % 2 == 0"), 1u);
    EXPECT_EQ(count(strided_source, "*reinterpret_cast<unsigned long long*>(yr_"), 36u);
    EXPECT_EQ(count(source, "do_"), 0u);  // a "same" kernel stores every plane
    EXPECT_EQ(Fp8UnfoldStore::gridBlocks(strided, 64), 4u * 784u);  // a warp a tile of x's 784 positions
    EXPECT_EQ(Fp8UnfoldStore::alongRowsRows(strided, 40), 40u * 196u);
    EXPECT_EQ(Fp8UnfoldStore::alongColumnsRows(strided, 40), 64u * 196u);
    EXPECT_EQ(Fp8UnfoldStore::alongRowsScaleBytes(strided, 64), thor::rounding::ue8m0ScaleBytes(64 * 196, 9 * 256));
    EXPECT_EQ(Fp8UnfoldStore::rowsScratchBytes(strided, 60), 64u * 8u * 800u);  // by x's positions, to thirty-twos
    // A 1x1 at stride 2 has warps for the positions it reads, every other one along each axis.
    const Spec shortcut = stridedSpecOf(DataType::BF16, 28, 28, 256, 1, 1, 2, 2, 0, 0, 14, 14);
    EXPECT_EQ(Fp8UnfoldStore::gridBlocks(shortcut, 64), 784u);
    EXPECT_EQ(count(Fp8UnfoldStore::emit(shortcut).source, "const unsigned int h = 0u + taken / 14u * 2u;"), 1u);
    EXPECT_EQ(Fp8UnfoldStore::scratchBytes(shortcut, 64), 64u * 8u * 800u + 196u * 2u * 8u * 32u);
}

// On a device: every byte of every tensor and of its scales is the rule's on the unfolded matrix, over image sizes down
// to one position, batches that are and are not thirty-twos, each input type and format, and each set of tensors.
TEST(Fp8UnfoldStore, EveryByteItStoresIsTheRules) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) GTEST_SKIP() << "A CUDA device is required.";
    const DataType bf16 = DataType::BF16, fp32 = DataType::FP32;
    uint32_t seed = 2434;
    runCase(specOf(bf16, 5, 7, 64, 3, 3), 70, seed++);
    runCase(specOf(bf16, 14, 14, 96, 3, 3), 64, seed++);
    runCase(specOf(fp32, 6, 2, 32, 3, 5), 65, seed++);
    runCase(specOf(bf16, 1, 1, 32, 3, 3), 32, seed++);
    runCase(specOf(bf16, 7, 7, 128, 1, 1), 31, seed++);
    Spec spec = specOf(bf16, 2, 9, 64, 5, 5);
    spec.columns_unfolded = false;
    runCase(spec, 100, seed++);
    spec = specOf(bf16, 4, 4, 32, 3, 3);
    spec.along_columns.reset();
    runCase(spec, 1, seed++);
    spec = specOf(bf16, 4, 4, 32, 3, 3);
    spec.along_rows.reset();
    runCase(spec, 33, seed++);
    spec = specOf(fp32, 3, 5, 96, 3, 3);
    spec.along_rows = DataType::FP8_E5M2;
    runCase(spec, 40, seed++);
    spec = specOf(fp32, 1, 13, 64, 1, 5);
    spec.along_columns = DataType::FP8_E5M2;
    runCase(spec, 32, seed++);
    // The positions reversed; and a filter of 96 outputs, 9 taps and 64 inputs as its images, mirrored.
    spec = specOf(bf16, 5, 7, 64, 3, 3);
    spec.reversed = true;
    runCase(spec, 70, seed++);
    spec = specOf(bf16, 1, 9, 64, 1, 1);
    spec.along_rows.reset();
    spec.columns_unfolded = false;
    spec.reversed = true;
    runCase(spec, 96, seed++);
}

// Channels in sixteens: 48, 16 and 80 of them, each input type, each set of tensors, reversed, at a stride, and with a row
// an image (a forward's filter, of channels in sixteens and in thirty-twos).
TEST(Fp8UnfoldStore, EveryByteItStoresOfChannelsInSixteensIsTheRules) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) GTEST_SKIP() << "A CUDA device is required.";
    const DataType bf16 = DataType::BF16, fp32 = DataType::FP32;
    uint32_t seed = 2447;
    runCase(specOf(bf16, 5, 7, 48, 3, 3), 70, seed++);
    runCase(specOf(fp32, 4, 4, 80, 3, 3), 33, seed++);
    runCase(specOf(bf16, 14, 14, 144, 3, 3), 64, seed++);
    runCase(specOf(bf16, 7, 7, 112, 1, 1), 31, seed++);
    Spec spec = specOf(bf16, 5, 7, 16, 3, 3);
    spec.columns_unfolded = false;
    runCase(spec, 64, seed++);
    spec = specOf(bf16, 4, 6, 48, 3, 3);
    spec.along_columns.reset();
    runCase(spec, 1, seed++);
    spec = specOf(bf16, 4, 4, 16, 3, 3);
    spec.along_rows.reset();
    runCase(spec, 33, seed++);
    spec = specOf(fp32, 3, 5, 48, 1, 5);
    spec.along_rows = DataType::FP8_E5M2;
    spec.along_columns = DataType::FP8_E5M2;
    runCase(spec, 40, seed++);
    spec = specOf(bf16, 5, 7, 48, 3, 3);
    spec.reversed = true;
    runCase(spec, 70, seed++);
    // A filter of 96 outputs, 9 taps and 48 inputs as its images, mirrored; and one of 80 outputs.
    for (const uint64_t outputs : {96u, 80u}) {
        spec = specOf(bf16, 1, 9, 48, 1, 1);
        spec.along_rows.reset();
        spec.columns_unfolded = false;
        spec.reversed = true;
        runCase(spec, outputs, seed++);
    }
    runCase(stridedSpecOf(bf16, 8, 8, 48, 3, 3, 2, 2, 1, 1, 4, 4), 40, seed++);
    runCase(stridedSpecOf(fp32, 6, 8, 80, 1, 1, 2, 2, 0, 0, 3, 4), 65, seed++);
    runCase(stridedSpecOf(bf16, 8, 8, 16, 2, 2, 2, 2, 0, 0, 4, 4), 34, seed++);
    runCase(stridedSpecOf(bf16, 6, 7, 48, 3, 3, 1, 1, 0, 0, 4, 5), 40, seed++);
    // A row an image.
    const auto byImage = [&](DataType dtype, uint32_t height, uint32_t width, uint32_t channels, uint64_t images) {
        Spec filter = specOf(dtype, height, width, channels, 1, 1);
        filter.along_columns.reset();
        filter.rows_by_image = true;
        runCase(filter, images, seed++);
    };
    byImage(bf16, 3, 3, 48, 40);
    byImage(bf16, 1, 9, 64, 33);
    byImage(fp32, 3, 3, 16, 96);
    byImage(bf16, 5, 5, 80, 7);
}

// The same at a stride and with other paddings: ResNet's 3x3 at stride 2 (a zero above and to the left), the same padded
// below and to the right instead, an odd image, a 1x1 at stride 2 that reads every other position, a 2x2 at its own
// stride, no padding at all, stride 3, strides and sides that differ by axis, and planes smaller than the image allows.
TEST(Fp8UnfoldStore, EveryByteItStoresAtAStrideIsTheRules) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) GTEST_SKIP() << "A CUDA device is required.";
    const DataType bf16 = DataType::BF16, fp32 = DataType::FP32;
    uint32_t seed = 2443;
    runCase(stridedSpecOf(bf16, 8, 8, 64, 3, 3, 2, 2, 1, 1, 4, 4), 40, seed++);
    runCase(stridedSpecOf(bf16, 28, 28, 96, 3, 3, 2, 2, 1, 1, 14, 14), 64, seed++);
    runCase(stridedSpecOf(bf16, 8, 6, 32, 3, 3, 2, 2, 0, 0, 4, 3), 33, seed++);
    runCase(stridedSpecOf(bf16, 7, 9, 64, 3, 3, 2, 2, 1, 1, 4, 5), 32, seed++);
    runCase(stridedSpecOf(fp32, 6, 8, 64, 1, 1, 2, 2, 0, 0, 3, 4), 65, seed++);
    runCase(stridedSpecOf(bf16, 8, 8, 96, 2, 2, 2, 2, 0, 0, 4, 4), 34, seed++);
    runCase(stridedSpecOf(bf16, 6, 7, 32, 3, 3, 1, 1, 0, 0, 4, 5), 40, seed++);
    runCase(stridedSpecOf(bf16, 6, 10, 32, 3, 5, 2, 1, 1, 2, 3, 10), 36, seed++);
    runCase(stridedSpecOf(bf16, 8, 8, 32, 4, 4, 2, 2, 1, 1, 4, 4), 33, seed++);
    runCase(stridedSpecOf(bf16, 8, 8, 32, 3, 3, 2, 2, 1, 1, 3, 3), 32, seed++);
    Spec spec = stridedSpecOf(fp32, 9, 9, 32, 3, 3, 3, 3, 1, 1, 3, 3);
    spec.along_rows = DataType::FP8_E5M2;
    spec.along_columns = DataType::FP8_E5M2;
    runCase(spec, 20, seed++);
    spec = stridedSpecOf(bf16, 7, 5, 32, 1, 1, 2, 2, 0, 0, 4, 3);
    spec.along_rows.reset();
    runCase(spec, 31, seed++);
    spec = stridedSpecOf(bf16, 9, 7, 64, 5, 5, 2, 2, 2, 2, 5, 4);
    spec.along_columns.reset();
    runCase(spec, 64, seed++);
}
