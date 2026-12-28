#include "Utilities/TensorOperations/DeepLearning/LayerNormForward.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Expression/Fp8BlockStore.h"
#include "Utilities/Expression/Fp8BlockStoreSource.h"
#include "Utilities/Expression/PackedLayerNormBackwardKernel.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <optional>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

bool hasCudaDevice() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

TensorPlacement cpu() { return TensorPlacement(TensorPlacement::MemDevices::CPU); }
TensorPlacement gpu() { return TensorPlacement(TensorPlacement::MemDevices::GPU, 0); }

float readAsFloat(const Tensor& host, DataType dtype, uint64_t i) {
    switch (dtype) {
        case DataType::FP16:
            return __half2float(host.getMemPtr<half>()[i]);
        case DataType::BF16:
            return __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
        default:
            return host.getMemPtr<float>()[i];
    }
}

void writeFromFloat(Tensor& host, DataType dtype, uint64_t i, float value) {
    switch (dtype) {
        case DataType::FP16:
            host.getMemPtr<half>()[i] = __float2half_rn(value);
            return;
        case DataType::BF16:
            host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16_rn(value);
            return;
        default:
            host.getMemPtr<float>()[i] = value;
            return;
    }
}

Tensor toDevice(const Tensor& host, Stream& stream) {
    Tensor device(gpu(), host.getDescriptor());
    device.copyFromAsync(host, stream);
    return device;
}

Tensor toHost(const Tensor& device, Stream& stream) {
    Tensor host(cpu(), device.getDescriptor());
    host.copyFromAsync(device, stream);
    stream.synchronize();
    return host;
}

// A value pattern with a different mean and spread in every row, and FP32 scale and bias that differ by channel.
Tensor hostRows(DataType dtype, uint64_t capacityRows, uint64_t features) {
    Tensor host(cpu(), TensorDescriptor(dtype, {capacityRows, features}));
    for (uint64_t r = 0; r < capacityRows; ++r) {
        for (uint64_t c = 0; c < features; ++c) {
            const float value = 0.25f * static_cast<float>(static_cast<int>((r * 31 + c * 17) % 29) - 14) * (1.0f + 0.125f * static_cast<float>(r % 5)) +
                                0.5f * static_cast<float>(r % 3);
            writeFromFloat(host, dtype, r * features + c, value);
        }
    }
    return host;
}

Tensor hostParameter(uint64_t features, float base, float step, uint64_t period) {
    Tensor host(cpu(), TensorDescriptor(DataType::FP32, {features}));
    for (uint64_t c = 0; c < features; ++c)
        host.getMemPtr<float>()[c] = base + step * static_cast<float>(c % period);
    return host;
}

// Kernels, each compiled once for the tests of this file: they are kept, for a kernel's module lives as long as it does.
const NormForwardKernel& kernelFor(const Tensor& input, const Tensor& output, const Tensor& scale, const Tensor& bias, uint64_t features) {
    static auto* const kept = new std::deque<NormForwardKernel>();  // never destroyed: CUDA is gone by then
    return kept->emplace_back(input, output, scale, bias, features);
}

// The launch on `rows` of a [capacityRows, features] tensor against a double-precision reference: y on the rows, the
// rows past them untouched, and for a training forward each row's mean and 1 / sqrt(variance + epsilon). The output is
// `outDtype` (the input's type when unset); `form`, when given, is the kernel form the launch must take.
void checkForward(DataType dtype,
                  uint64_t rows,
                  uint64_t capacityRows,
                  uint64_t features,
                  bool training,
                  Stream& stream,
                  std::optional<DataType> outDtype = std::nullopt,
                  std::optional<LayerNormForwardKernelForm> form = std::nullopt) {
    const DataType outType = outDtype.value_or(dtype);
    SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + " -> " + TensorDescriptor::getElementTypeName(outType) + " rows=" +
                 std::to_string(rows) + " of " + std::to_string(capacityRows) + " features=" + std::to_string(features) +
                 (training ? " training" : " inference"));
    ASSERT_TRUE(layerNormForwardKernelCovers(dtype, features));
    const double epsilon = 1.0e-5;

    const Tensor hostInput = hostRows(dtype, capacityRows, features);
    const Tensor hostScale = hostParameter(features, 0.5f, 0.125f, 7);
    const Tensor hostBias = hostParameter(features, -0.3f, 0.0625f, 11);
    const Tensor input = toDevice(hostInput, stream);
    const Tensor scale = toDevice(hostScale, stream);
    const Tensor bias = toDevice(hostBias, stream);
    Tensor output(gpu(), TensorDescriptor(outType, {capacityRows, features}));
    output.memsetAsync(stream, 0xFF);  // NaN in every float type: every element of the rows must be written
    const NormForwardKernel& kernel = kernelFor(input, output, scale, bias, features);
    if (form.has_value()) {
        ASSERT_EQ(static_cast<int>(kernel.form()), static_cast<int>(form.value()));
    }
    Tensor mean(gpu(), TensorDescriptor(DataType::FP32, {capacityRows}));
    Tensor invStd(gpu(), TensorDescriptor(DataType::FP32, {capacityRows}));
    mean.memsetAsync(stream, 0xFF);
    invStd.memsetAsync(stream, 0xFF);

    kernel.launch(input,
                  output,
                  scale,
                  bias,
                  training ? std::optional<Tensor>(mean) : std::nullopt,
                  training ? std::optional<Tensor>(invStd) : std::nullopt,
                  rows,
                  rows,
                  /*centered=*/true,
                  epsilon,
                  stream);
    const Tensor hostOutput = toHost(output, stream);
    const Tensor hostMean = toHost(mean, stream);
    const Tensor hostInvStd = toHost(invStd, stream);

    // One unit in the last place of the storage type, relative to a value's binade: the result is the FP32 value
    // rounded to nearest, so it lies within half of one, plus FP32's own error.
    const double ulp = outType == DataType::FP32 ? 1.0e-5 : (outType == DataType::FP16 ? 1.0 / 1024.0 : 1.0 / 128.0);
    uint64_t wrong = 0;
    for (uint64_t r = 0; r < capacityRows; ++r) {
        if (r >= rows) {
            for (uint64_t c = 0; c < features; ++c) {
                if (!std::isnan(readAsFloat(hostOutput, outType, r * features + c)) && wrong++ < 8)
                    ADD_FAILURE() << "row " << r << " past the launch's rows was written at feature " << c;
            }
            if ((!std::isnan(hostMean.getMemPtr<float>()[r]) || !std::isnan(hostInvStd.getMemPtr<float>()[r])) && wrong++ < 8)
                ADD_FAILURE() << "row " << r << " past the launch's rows had its statistics written";
            continue;
        }
        double rowMean = 0.0;
        for (uint64_t c = 0; c < features; ++c)
            rowMean += readAsFloat(hostInput, dtype, r * features + c);
        rowMean /= static_cast<double>(features);
        double variance = 0.0;
        for (uint64_t c = 0; c < features; ++c) {
            const double d = readAsFloat(hostInput, dtype, r * features + c) - rowMean;
            variance += d * d;
        }
        variance /= static_cast<double>(features);
        const double rowInvStd = 1.0 / std::sqrt(variance + epsilon);
        for (uint64_t c = 0; c < features; ++c) {
            const double expected =
                (readAsFloat(hostInput, dtype, r * features + c) - rowMean) * rowInvStd * hostScale.getMemPtr<float>()[c] +
                hostBias.getMemPtr<float>()[c];
            const double got = readAsFloat(hostOutput, outType, r * features + c);
            if (!(std::fabs(got - expected) <= ulp * std::max(1.0, 2.0 * std::fabs(expected)) + 1.0e-5) && wrong++ < 8)
                ADD_FAILURE() << "row " << r << " feature " << c << ": got " << got << ", expected " << expected;
        }
        if (training) {
            const double gotMean = hostMean.getMemPtr<float>()[r];
            const double gotInvStd = hostInvStd.getMemPtr<float>()[r];
            if (!(std::fabs(gotMean - rowMean) <= 1.0e-5 * std::max(1.0, std::fabs(rowMean))) && wrong++ < 8)
                ADD_FAILURE() << "row " << r << " mean: got " << gotMean << ", expected " << rowMean;
            if (!(std::fabs(gotInvStd - rowInvStd) <= 1.0e-5 * rowInvStd) && wrong++ < 8)
                ADD_FAILURE() << "row " << r << " 1/sqrt(variance + epsilon): got " << gotInvStd << ", expected " << rowInvStd;
        } else if ((!std::isnan(hostMean.getMemPtr<float>()[r]) || !std::isnan(hostInvStd.getMemPtr<float>()[r])) && wrong++ < 8) {
            ADD_FAILURE() << "row " << r << ": an inference forward wrote statistics";
        }
    }
    EXPECT_EQ(wrong, 0u);
}

}  // namespace

// Every width of FP16, BF16 or FP32.
TEST(LayerNormForward, CoversEveryWidthOfTheThreeTypes) {
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        for (const uint64_t features : {1, 4, 6, 8, 96, 100, 2052, 4096, 4104, 5120, 8192, 40000})
            EXPECT_TRUE(layerNormForwardKernelCovers(dtype, features)) << TensorDescriptor::getElementTypeName(dtype) << " " << features;
    }
    EXPECT_FALSE(layerNormForwardKernelCovers(DataType::BF16, 0));
    EXPECT_FALSE(layerNormForwardKernelCovers(DataType::FP8_E4M3, 16));
    EXPECT_FALSE(layerNormForwardKernelCovers(DataType::UINT8, 16));
}

// The form a launch takes, by the rows: packets on a few threads or a warp up to 256, a block a row up to 4096 and past
// it (the wide form), values one at a time for any other width or for an output type other than the input's.
TEST(LayerNormForward, ChoosesItsFormByTheRows) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    const auto formOf = [](DataType in, DataType out, uint64_t features) {
        const Tensor input(gpu(), TensorDescriptor(in, {2, features}));
        const Tensor output(gpu(), TensorDescriptor(out, {2, features}));
        const Tensor scale(gpu(), TensorDescriptor(DataType::FP32, {features}));
        const Tensor bias(gpu(), TensorDescriptor(DataType::FP32, {features}));
        return layerNormForwardKernelForm(input, output, scale, bias, features);
    };
    using Form = LayerNormForwardKernelForm;
    EXPECT_EQ(formOf(DataType::BF16, DataType::BF16, 96), Form::RowPackets);
    EXPECT_EQ(formOf(DataType::BF16, DataType::BF16, 2048), Form::RowPackets);     // 256 packets
    EXPECT_EQ(formOf(DataType::FP32, DataType::FP32, 1024), Form::RowPackets);
    EXPECT_EQ(formOf(DataType::BF16, DataType::BF16, 2056), Form::BlockPackets);   // 257 packets
    EXPECT_EQ(formOf(DataType::BF16, DataType::BF16, 4096), Form::BlockPackets);
    EXPECT_EQ(formOf(DataType::FP16, DataType::FP16, 32768), Form::BlockPackets);  // 4096 packets
    EXPECT_EQ(formOf(DataType::FP32, DataType::FP32, 1028), Form::BlockPackets);
    EXPECT_EQ(formOf(DataType::BF16, DataType::BF16, 32776), Form::WidePackets);   // 4097 packets
    EXPECT_EQ(formOf(DataType::FP32, DataType::FP32, 1 << 20), Form::WidePackets);
    EXPECT_EQ(formOf(DataType::BF16, DataType::BF16, 32772), Form::BlockElements);  // not whole packets
    EXPECT_EQ(formOf(DataType::BF16, DataType::BF16, 100), Form::WarpElements);     // 200 bytes a row
    EXPECT_EQ(formOf(DataType::FP32, DataType::FP32, 6), Form::WarpElements);
    EXPECT_EQ(formOf(DataType::FP16, DataType::FP16, 1025), Form::BlockElements);
    EXPECT_EQ(formOf(DataType::BF16, DataType::FP32, 96), Form::WarpElements);      // types differ
    EXPECT_EQ(formOf(DataType::FP32, DataType::BF16, 4096), Form::BlockElements);
}

// Every kernel of every type: a row on 1, 2, 4, 8 and 16 threads (1 to 16 packets, with packet counts that leave
// threads idle), on a warp with 1, 2, 4 and 8 packets a thread (with rows that leave a thread's last loads empty), and
// on a block with two (257 to 512 packets); row counts that end inside a block and inside a warp; launches on a prefix
// of the tensor's rows; training (statistics written) and inference (none).
TEST(LayerNormForward, MatchesTheReferenceForEveryKernelAndType) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    // {rows, capacity rows, 16-byte packets a row}
    const std::vector<std::vector<uint64_t>> shapes = {
        {300, 300, 1}, {131, 140, 2}, {70, 70, 3},  {65, 65, 4},   {37, 40, 5},   {33, 33, 8},   {19, 19, 12}, {16, 21, 16},
        {9, 9, 17},    {8, 11, 32},   {9, 9, 48},   {5, 5, 100},   {3, 4, 200},   {2, 2, 400},   {9, 9, 512},  {1, 1, 12},
        {1000, 1000, 12}, {11, 12, 256}, {7, 7, 257}, {3, 3, 300}};
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        const uint64_t packetElements = dtype == DataType::FP32 ? 4 : 8;
        for (const std::vector<uint64_t>& shape : shapes) {
            checkForward(dtype, shape[0], shape[1], shape[2] * packetElements, /*training=*/true, stream);
            checkForward(dtype, shape[0], shape[1], shape[2] * packetElements, /*training=*/false, stream);
        }
    }
}

// The other forms: a block a row (257 to 4096 packets, and the wide form past them), values one at a time on a warp
// (any width up to 1024) and on a block (past it), with row counts that end inside a block and launches on a prefix of
// the rows. The wide rows end inside a thread's group of loads in each of its passes.
TEST(LayerNormForward, MatchesTheReferenceForLongRowsAndAnyWidth) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    using Form = LayerNormForwardKernelForm;
    struct Case {
        DataType dtype;
        uint64_t rows, capacity, features;
        Form form;
    };
    const std::vector<Case> cases = {
        {DataType::BF16, 3, 4, 4104, Form::BlockPackets},   {DataType::BF16, 2, 2, 8192, Form::BlockPackets},
        {DataType::FP16, 2, 3, 16392, Form::BlockPackets},  {DataType::BF16, 1, 2, 32768, Form::BlockPackets},
        {DataType::FP32, 3, 3, 2052, Form::BlockPackets},   {DataType::FP32, 2, 2, 16384, Form::BlockPackets},
        {DataType::BF16, 13, 16, 100, Form::WarpElements},  {DataType::FP16, 9, 9, 4, Form::WarpElements},
        {DataType::FP32, 17, 20, 6, Form::WarpElements},    {DataType::FP32, 8, 8, 1, Form::WarpElements},
        {DataType::BF16, 5, 5, 1023, Form::WarpElements},   {DataType::FP16, 3, 4, 1025, Form::BlockElements},
        {DataType::BF16, 2, 2, 5001, Form::BlockElements},  {DataType::BF16, 2, 3, 40000, Form::WidePackets},
        {DataType::FP32, 2, 2, 16388, Form::WidePackets},   {DataType::FP16, 3, 3, 32776, Form::WidePackets},
        {DataType::FP32, 1, 2, 20000, Form::WidePackets},   {DataType::BF16, 2, 2, 49160, Form::WidePackets},
        // 144 MB of x and y: past what the wide form takes a block a row, so its blocks (those that keep 16 MiB of
        // rows in hand, 255 on a 5090) take several rows each, block b rows b, b + grid, ....
        {DataType::FP32, 1100, 1100, 16388, Form::WidePackets},
        {DataType::BF16, 2, 2, 40004, Form::BlockElements}, {DataType::FP32, 2, 2, 16390, Form::BlockElements}};
    for (const Case& c : cases) {
        checkForward(c.dtype, c.rows, c.capacity, c.features, /*training=*/true, stream, std::nullopt, c.form);
        checkForward(c.dtype, c.rows, c.capacity, c.features, /*training=*/false, stream, std::nullopt, c.form);
    }
}

// An output type other than the input's (the Expression stage allows it): values one at a time, every pair of types.
TEST(LayerNormForward, MatchesTheReferenceWhenTheOutputTypeDiffers) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    const DataType types[] = {DataType::BF16, DataType::FP16, DataType::FP32};
    for (const DataType in : types) {
        for (const DataType out : types) {
            if (in == out)
                continue;
            checkForward(in, 21, 24, 96, /*training=*/true, stream, out, LayerNormForwardKernelForm::WarpElements);
            checkForward(in, 3, 3, 2000, /*training=*/false, stream, out, LayerNormForwardKernelForm::BlockElements);
        }
    }
}

// The layer's backward: Thor's LayerNorm backward kernel on every row (the dense layer and the dense Expression stage),
// reading the statistics the forward saved, against a double-precision reference for dx, dscale and dbias. Widths on
// each of the backward's loads: 16-byte vectors, and one value at a time (100 BF16 features, 6 FP32).
TEST(LayerNormForward, ThorsBackwardFromTheForwardsStatisticsMatchesTheReference) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    const std::vector<std::pair<DataType, std::vector<uint64_t>>> cases = {{DataType::BF16, {64, 96}},
                                                                           {DataType::FP16, {40, 384}},
                                                                           {DataType::FP32, {33, 64}},
                                                                           {DataType::BF16, {17, 100}},
                                                                           {DataType::FP32, {29, 6}},
                                                                           {DataType::BF16, {4, 8192}}};
    for (const auto& [dtype, shape] : cases) {
        const uint64_t rows = shape[0], features = shape[1];
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + " rows=" + std::to_string(rows) + " features=" + std::to_string(features));
        const double epsilon = 1.0e-5;
        const Tensor hostInput = hostRows(dtype, rows, features);
        Tensor hostDy(cpu(), hostInput.getDescriptor());
        for (uint64_t i = 0; i < rows * features; ++i)
            writeFromFloat(hostDy, dtype, i, 0.125f * static_cast<float>(static_cast<int>((i * 13) % 19) - 9));
        const Tensor hostScale = hostParameter(features, 0.5f, 0.125f, 7);
        const Tensor x = toDevice(hostInput, stream);
        const Tensor dy = toDevice(hostDy, stream);
        const Tensor scale = toDevice(hostScale, stream);
        const Tensor bias = toDevice(hostParameter(features, -0.3f, 0.0625f, 11), stream);

        Tensor y(gpu(), hostInput.getDescriptor());
        Tensor mean(gpu(), TensorDescriptor(DataType::FP32, {rows})), invStd(gpu(), TensorDescriptor(DataType::FP32, {rows}));
        kernelFor(x, y, scale, bias, features).launch(x, y, scale, bias, mean, invStd, rows, rows, /*centered=*/true, epsilon, stream);

        const PackedLayerNormBackwardPlan plan = planPackedLayerNormBackward(dtype, rows, features, 0);
        const Tensor workspace(gpu(), TensorDescriptor(DataType::UINT8, {std::max<uint64_t>(plan.workspaceBytes, 256)}));
        Tensor dx(gpu(), hostInput.getDescriptor());
        Tensor dscale(gpu(), TensorDescriptor(DataType::FP32, {features})), dbias(gpu(), TensorDescriptor(DataType::FP32, {features}));
        launchPackedLayerNormBackwardActivePrefix(plan, x, scale, dy, mean, invStd, dx, dscale, dbias, workspace, rows, stream.getStream());
        const Tensor hostDx = toHost(dx, stream), hostDscale = toHost(dscale, stream), hostDbias = toHost(dbias, stream);

        std::vector<double> refDscale(features, 0.0), refDbias(features, 0.0);
        const float dxTolerance = dtype == DataType::FP32 ? 2.0e-5f : (dtype == DataType::FP16 ? 2.0e-3f : 1.6e-2f);
        uint64_t wrong = 0;
        for (uint64_t r = 0; r < rows; ++r) {
            double m = 0.0, var = 0.0;
            for (uint64_t c = 0; c < features; ++c)
                m += readAsFloat(hostInput, dtype, r * features + c);
            m /= static_cast<double>(features);
            for (uint64_t c = 0; c < features; ++c) {
                const double d = readAsFloat(hostInput, dtype, r * features + c) - m;
                var += d * d;
            }
            var /= static_cast<double>(features);
            const double rstd = 1.0 / std::sqrt(var + epsilon);
            double meanG = 0.0, meanGXhat = 0.0;
            for (uint64_t c = 0; c < features; ++c) {
                const double xhat = (readAsFloat(hostInput, dtype, r * features + c) - m) * rstd;
                const double g = readAsFloat(hostDy, dtype, r * features + c) * hostScale.getMemPtr<float>()[c];
                meanG += g;
                meanGXhat += g * xhat;
                refDscale[c] += readAsFloat(hostDy, dtype, r * features + c) * xhat;
                refDbias[c] += readAsFloat(hostDy, dtype, r * features + c);
            }
            meanG /= static_cast<double>(features);
            meanGXhat /= static_cast<double>(features);
            for (uint64_t c = 0; c < features; ++c) {
                const double xhat = (readAsFloat(hostInput, dtype, r * features + c) - m) * rstd;
                const double g = readAsFloat(hostDy, dtype, r * features + c) * hostScale.getMemPtr<float>()[c];
                const double expected = rstd * (g - meanG - xhat * meanGXhat);
                const double got = readAsFloat(hostDx, dtype, r * features + c);
                if (!(std::fabs(got - expected) <= dxTolerance * std::max(1.0, std::fabs(expected))) && wrong++ < 8)
                    ADD_FAILURE() << "dx row " << r << " feature " << c << ": got " << got << ", expected " << expected;
            }
        }
        for (uint64_t c = 0; c < features; ++c) {
            const double gotScale = hostDscale.getMemPtr<float>()[c], gotBias = hostDbias.getMemPtr<float>()[c];
            if (!(std::fabs(gotScale - refDscale[c]) <= 1.0e-3 * std::max(1.0, std::fabs(refDscale[c]))) && wrong++ < 8)
                ADD_FAILURE() << "dscale " << c << ": got " << gotScale << ", expected " << refDscale[c];
            if (!(std::fabs(gotBias - refDbias[c]) <= 1.0e-3 * std::max(1.0, std::fabs(refDbias[c]))) && wrong++ < 8)
                ADD_FAILURE() << "dbias " << c << ": got " << gotBias << ", expected " << refDbias[c];
        }
        EXPECT_EQ(wrong, 0u);
    }
}

// A norm that writes its rows as an FP8 copy along rows (NormForwardFp8RowsKernel) writes what the norm and then Thor's FP8
// block store of its rows write: the same bytes of the copy, every byte of its scales (the padding past the rows and past
// a row's blocks too), the same statistics, and the same rows where it is given them.
TEST(LayerNormForward, WritingItsRowsAsAnFp8CopyIsTheStoreOfItsRows) {
    if (!hasCudaDevice()) GTEST_SKIP() << "A CUDA device is required.";
    EXPECT_TRUE(normForwardFp8RowsCovers(DataType::BF16, 2048));
    EXPECT_TRUE(normForwardFp8RowsCovers(DataType::FP32, 1024));
    EXPECT_FALSE(normForwardFp8RowsCovers(DataType::BF16, 2056)) << "past 256 packets";
    EXPECT_FALSE(normForwardFp8RowsCovers(DataType::FP32, 1040)) << "past 256 packets";
    EXPECT_FALSE(normForwardFp8RowsCovers(DataType::BF16, 24)) << "features not a multiple of 16";
    EXPECT_FALSE(normForwardFp8RowsCovers(DataType::FP8_E4M3, 64));

    struct Case {
        DataType dtype;
        uint64_t features, rows;
        bool centered, bias, values, e5m2;
    };
    const std::vector<Case> cases = {{DataType::BF16, 2048, 200, false, false, false, false}, {DataType::BF16, 1024, 37, true, true, false, false},
                                     {DataType::BF16, 272, 64, true, true, true, false},     {DataType::BF16, 256, 129, false, false, true, true},
                                     {DataType::FP16, 512, 300, true, true, false, false},   {DataType::FP32, 1024, 130, false, false, false, false},
                                     {DataType::FP32, 48, 17, true, true, true, true},       {DataType::BF16, 16, 5, false, false, false, false},
                                     {DataType::BF16, 1536, 1024, true, false, false, false}};
    Stream stream(0);
    for (const Case& c : cases) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(c.dtype) + " features " + std::to_string(c.features) + " rows " + std::to_string(c.rows));
        const DataType fp8 = c.e5m2 ? DataType::FP8_E5M2 : DataType::FP8_E4M3;
        const uint64_t scaleBytes = thor::rounding::ue8m0ScaleBytes(c.rows, c.features);
        const Tensor input = toDevice(hostRows(c.dtype, c.rows, c.features), stream);
        const Tensor scale = toDevice(hostParameter(c.features, 0.5f, 0.125f, 7), stream);
        const std::optional<Tensor> bias = c.bias ? std::optional<Tensor>(toDevice(hostParameter(c.features, -0.3f, 0.0625f, 11), stream)) : std::nullopt;
        const auto filled = [&](DataType dtype, std::vector<uint64_t> dims) {
            Tensor t(gpu(), TensorDescriptor(dtype, dims));
            t.memsetAsync(stream, 0xEE);
            return t;
        };
        // The norm, then the store of its rows.
        Tensor rows = filled(c.dtype, {c.rows, c.features});
        Tensor copy = filled(fp8, {c.rows, c.features}), scales = filled(DataType::UINT8, {scaleBytes});
        Tensor mean = filled(DataType::FP32, {c.rows}), invStd = filled(DataType::FP32, {c.rows});
        const Tensor biasOrScale = bias.value_or(scale);  // the kernel is the same with or without one
        const NormForwardKernel& norm = kernelFor(input, rows, scale, biasOrScale, c.features);
        norm.launch(input, rows, scale, bias, c.centered ? std::optional<Tensor>(mean) : std::nullopt, invStd, c.rows, c.rows, c.centered, 1.0e-5, stream);
        Fp8BlockStore::Spec spec;
        spec.input_dtype = c.dtype;
        spec.columns = c.features;
        spec.along_rows = fp8;
        spec.epilogue.result = "{acc}";
        const Fp8BlockStoreKernel store(spec, 0);
        store.run(rows, {}, {}, Fp8BlockStoreKernel::Outputs{.along_rows = &copy, .along_rows_scales = &scales}, c.rows, stream);
        // The norm that writes them itself.
        Tensor rows2 = filled(c.dtype, {c.rows, c.features});
        Tensor copy2 = filled(fp8, {c.rows, c.features}), scales2 = filled(DataType::UINT8, {scaleBytes});
        Tensor mean2 = filled(DataType::FP32, {c.rows}), invStd2 = filled(DataType::FP32, {c.rows});
        const NormForwardFp8RowsKernel fused(c.dtype, fp8, c.features, 0);
        fused.launch(input, c.values ? std::optional<Tensor>(rows2) : std::nullopt, copy2, scales2, scale, bias,
                     c.centered ? std::optional<Tensor>(mean2) : std::nullopt, invStd2, c.rows, c.rows, c.centered, 1.0e-5, stream);
        const auto same = [&](const Tensor& a, const Tensor& b, const char* what) {
            const Tensor ha = toHost(a, stream), hb = toHost(b, stream);
            const uint64_t bytes = ha.getArraySizeInBytes();
            // As bytes, whatever the dtype: getMemPtr<unsigned char> is only for a UINT8 tensor.
            const unsigned char* const pa = static_cast<const unsigned char*>(ha.getMemPtr<void>());
            const unsigned char* const pb = static_cast<const unsigned char*>(hb.getMemPtr<void>());
            uint64_t differing = 0, first = 0;
            for (uint64_t i = 0; i < bytes; ++i) {
                if (pa[i] != pb[i] && differing++ == 0) first = i;
            }
            EXPECT_EQ(differing, 0u) << what << ": " << differing << " bytes differ, the first at " << first;
        };
        same(copy2, copy, "the copy");
        same(scales2, scales, "the scales");
        same(invStd2, invStd, "1 / RMS or deviation");
        if (c.centered) same(mean2, mean, "the mean");
        if (c.values) same(rows2, rows, "the rows");
        else same(rows2, filled(c.dtype, {c.rows, c.features}), "the rows, not given and not written");
    }
}
