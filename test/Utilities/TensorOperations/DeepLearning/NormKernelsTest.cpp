// Thor's kernels for the row norms beside LayerNorm: RMSNorm (no mean, optional bias) and AdaptiveLayerNorm (a scale and
// bias row a sample), forward (NormForwardKernel) and backward (planPackedNormBackward / launchPackedNormBackward),
// against double-precision references; and the batch normalization plan's wave with several samples.
#include "Utilities/Expression/PackedLayerNormBackwardKernel.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"
#include "Utilities/TensorOperations/DeepLearning/LayerNormForward.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

// The plans of this file, whose kernels stay compiled: a plan's own are there while it is, and most plans here share theirs.
void keepKernels(const PackedLayerNormBackwardPlan& plan) {
    static std::vector<std::shared_ptr<const PackedLayerNormBackwardKernels>> kept;
    kept.push_back(plan.kernels);
}
PackedLayerNormBackwardPlan layerNormPlan(DataType dtype, uint64_t rows, uint64_t hidden, int gpu, PackedLayerNormBackwardTuning tuning = {}) {
    PackedLayerNormBackwardPlan plan = planPackedLayerNormBackward(dtype, rows, hidden, gpu, tuning);
    keepKernels(plan);
    return plan;
}
PackedLayerNormBackwardPlan normPlan(DataType dtype, uint64_t samples, uint64_t rows, uint64_t hidden, int gpu, PackedLayerNormBackwardTuning tuning = {}) {
    PackedLayerNormBackwardPlan plan = planPackedNormBackward(dtype, samples, rows, hidden, gpu, tuning);
    keepKernels(plan);
    return plan;
}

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

// Rows with a different mean and spread each (and a nonzero mean, which RMSNorm keeps).
Tensor hostRows(DataType dtype, uint64_t rows, uint64_t features, uint64_t seed) {
    Tensor host(cpu(), TensorDescriptor(dtype, {rows, features}));
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t c = 0; c < features; ++c) {
            const float value = 0.25f * static_cast<float>(static_cast<int>((r * 31 + c * 17 + seed * 7) % 29) - 14) *
                                    (1.0f + 0.125f * static_cast<float>(r % 5)) +
                                0.5f * static_cast<float>((r + seed) % 3);
            writeFromFloat(host, dtype, r * features + c, value);
        }
    return host;
}

// FP32 [rows, features] parameters that differ by row (sample) and column.
Tensor hostParameters(uint64_t rows, uint64_t features, float base, float step, uint64_t period, float rowStep) {
    Tensor host(cpu(), TensorDescriptor(DataType::FP32, {rows, features}));
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t c = 0; c < features; ++c)
            host.getMemPtr<float>()[r * features + c] = base + step * static_cast<float>(c % period) + rowStep * static_cast<float>(r);
    return host;
}

double ulpOf(DataType dtype) { return dtype == DataType::FP32 ? 1.0e-5 : (dtype == DataType::FP16 ? 1.0 / 1024.0 : 1.0 / 128.0); }

// The forward kernels, each compiled once for the tests of this file: they are kept, for a kernel's module lives as long as
// it does.
const NormForwardKernel& kernelFor(const Tensor& x, const Tensor& y, const Tensor& scale, const std::optional<Tensor>& bias, uint64_t features) {
    static auto* const kept = new std::deque<NormForwardKernel>();  // never destroyed: CUDA is gone by then
    return kept->emplace_back(x, y, scale, bias, features);
}

// The forward on samples x rowsPerSample rows: y, invStd, and mean (LayerNorm's; RMSNorm leaves it untouched).
void checkForward(DataType dtype, uint64_t samples, uint64_t rowsPerSample, uint64_t features, bool centered, bool withBias, bool training,
                  Stream& stream, std::optional<LayerNormForwardKernelForm> form = std::nullopt) {
    SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + " samples=" + std::to_string(samples) + " rows=" + std::to_string(rowsPerSample) +
                 " features=" + std::to_string(features) + (centered ? " LayerNorm" : " RMSNorm") + (withBias ? " +bias" : "") +
                 (training ? " training" : " inference"));
    const uint64_t rows = samples * rowsPerSample;
    const double epsilon = 1.0e-5;
    const Tensor hostX = hostRows(dtype, rows, features, 1);
    const Tensor hostScale = hostParameters(samples, features, 0.5f, 0.125f, 7, 0.0625f);
    const Tensor hostBias = hostParameters(samples, features, -0.3f, 0.0625f, 11, -0.125f);
    const Tensor x = toDevice(hostX, stream);
    const Tensor scale = toDevice(hostScale, stream);
    const std::optional<Tensor> bias = withBias ? std::optional<Tensor>(toDevice(hostBias, stream)) : std::nullopt;
    Tensor y(gpu(), TensorDescriptor(dtype, {rows, features}));
    y.memsetAsync(stream, 0xFF);
    Tensor mean(gpu(), TensorDescriptor(DataType::FP32, {rows}));
    Tensor invStd(gpu(), TensorDescriptor(DataType::FP32, {rows}));
    mean.memsetAsync(stream, 0xFF);
    invStd.memsetAsync(stream, 0xFF);
    const NormForwardKernel& kernel = kernelFor(x, y, scale, bias, features);
    if (form.has_value()) {
        ASSERT_EQ(static_cast<int>(kernel.form()), static_cast<int>(form.value()));
    }
    kernel.launch(x,
                  y,
                  scale,
                  bias,
                  training && centered ? std::optional<Tensor>(mean) : std::nullopt,
                  training ? std::optional<Tensor>(invStd) : std::nullopt,
                  rows,
                  rowsPerSample,
                  centered,
                  epsilon,
                  stream);
    const Tensor hostY = toHost(y, stream);
    const Tensor hostMean = toHost(mean, stream);
    const Tensor hostInvStd = toHost(invStd, stream);
    const double ulp = ulpOf(dtype);
    uint64_t bad = 0;
    for (uint64_t r = 0; r < rows; ++r) {
        const uint64_t s = r / rowsPerSample;
        double sum = 0.0;
        for (uint64_t c = 0; c < features; ++c) sum += readAsFloat(hostX, dtype, r * features + c);
        const double m = centered ? sum / static_cast<double>(features) : 0.0;
        double squares = 0.0;
        for (uint64_t c = 0; c < features; ++c) {
            const double d = readAsFloat(hostX, dtype, r * features + c) - m;
            squares += d * d;
        }
        const double rstd = 1.0 / std::sqrt(squares / static_cast<double>(features) + epsilon);
        for (uint64_t c = 0; c < features; ++c) {
            const uint64_t a = s * features + c;
            const double want = (readAsFloat(hostX, dtype, r * features + c) - m) * rstd * hostScale.getMemPtr<float>()[a] +
                                (withBias ? hostBias.getMemPtr<float>()[a] : 0.0);
            const double got = readAsFloat(hostY, dtype, r * features + c);
            if (!(std::fabs(got - want) <= 0.51 * ulp * std::max(1.0, 2.0 * std::fabs(want)) + 4.0e-6)) {
                if (bad++ < 4) ADD_FAILURE() << "y[" << r << "][" << c << "] = " << got << ", want " << want;
            }
        }
        uint32_t untouched = 0xFFFFFFFFu, meanBits = 0, invStdBits = 0;
        std::memcpy(&meanBits, hostMean.getMemPtr<float>() + r, 4);
        std::memcpy(&invStdBits, hostInvStd.getMemPtr<float>() + r, 4);
        if (training) {
            EXPECT_NEAR(hostInvStd.getMemPtr<float>()[r], rstd, 2.0e-6 * rstd) << "row " << r;
        } else {
            EXPECT_EQ(invStdBits, untouched) << "row " << r;
        }
        if (training && centered) {
            EXPECT_NEAR(hostMean.getMemPtr<float>()[r], m, 2.0e-6 * std::max(1.0, std::fabs(m))) << "row " << r;
        } else {
            EXPECT_EQ(meanBits, untouched) << "row " << r;
        }
    }
    EXPECT_EQ(bad, 0u);
}

// The backward on samples x rowsPerSample rows against a double reference, from statistics the forward wrote: dX, dScale
// [samples, hidden] and, for LayerNorm, dBias (RMSNorm's is absent). Twice, the same bits (dX alone where slices are
// claimed). tuning: the plan's (a grid forces the blocks a sample, so the finalize); finalize: the one expected, if any.
void checkBackward(DataType dtype, uint64_t samples, uint64_t rowsPerSample, uint64_t hidden, bool centered, Stream& stream,
                   PackedLayerNormBackwardTuning tuning = {}, std::optional<PackedLayerNormBackwardFinalize> finalize = std::nullopt) {
    SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + " samples=" + std::to_string(samples) + " rows=" + std::to_string(rowsPerSample) +
                 " hidden=" + std::to_string(hidden) + (centered ? " LayerNorm" : " RMSNorm") + " grid=" + std::to_string(tuning.gridBlocks) +
                 " schedule=" + std::to_string(static_cast<uint32_t>(tuning.schedule)));
    const uint64_t rows = samples * rowsPerSample;
    const Tensor hostX = hostRows(dtype, rows, hidden, 1);
    const Tensor hostDy = hostRows(dtype, rows, hidden, 5);
    const Tensor hostScale = hostParameters(samples, hidden, 0.5f, 0.125f, 7, 0.0625f);
    const Tensor x = toDevice(hostX, stream);
    const Tensor dy = toDevice(hostDy, stream);
    const Tensor scale = toDevice(hostScale, stream);
    Tensor y(gpu(), TensorDescriptor(dtype, {rows, hidden}));
    Tensor mean(gpu(), TensorDescriptor(DataType::FP32, {rows}));
    Tensor invStd(gpu(), TensorDescriptor(DataType::FP32, {rows}));
    const std::optional<Tensor> meanIn = centered ? std::optional<Tensor>(mean) : std::nullopt;
    kernelFor(x, y, scale, std::nullopt, hidden).launch(x, y, scale, std::nullopt, meanIn, invStd, rows, rowsPerSample, centered, 1.0e-5, stream);
    const Tensor hostMean = toHost(mean, stream);
    const Tensor hostInvStd = toHost(invStd, stream);

    const PackedLayerNormBackwardPlan plan = normPlan(dtype, samples, rowsPerSample, hidden, 0, tuning);
    const PackedLayerNormBackwardLaunchShape shape = packedLayerNormBackwardLaunchShape(plan, rowsPerSample);
    const bool claimed = tuning.schedule == PackedLayerNormBackwardSchedule::Claimed;
    EXPECT_EQ(shape.claimed, claimed);  // these launches are small: none claims unless asked to
    EXPECT_LE(static_cast<uint64_t>(shape.blocks) * samples, std::max<uint64_t>(plan.maxPartials, samples));
    if (finalize.has_value()) {
        EXPECT_EQ(static_cast<uint32_t>(packedLayerNormBackwardFinalize(plan, shape)), static_cast<uint32_t>(finalize.value()));
    }
    Tensor workspace(gpu(), TensorDescriptor(DataType::UINT8, {std::max<uint64_t>(plan.workspaceBytes, 256)}));
    if (claimed) initializePackedLayerNormBackwardWorkspace(workspace, stream.getStream());  // claims from the first launch
    Tensor dx(gpu(), TensorDescriptor(dtype, {rows, hidden}));
    Tensor dScale(gpu(), TensorDescriptor(DataType::FP32, {samples, hidden}));
    Tensor dBias(gpu(), TensorDescriptor(DataType::FP32, {samples, hidden}));
    dx.memsetAsync(stream, 0xFF);
    dScale.memsetAsync(stream, 0xFF);
    dBias.memsetAsync(stream, 0xFF);
    const std::optional<Tensor> dBiasOut = centered ? std::optional<Tensor>(dBias) : std::nullopt;
    launchPackedNormBackward(plan, x, scale, dy, meanIn, invStd, dx, dScale, dBiasOut, workspace, stream.getStream());
    const Tensor hostDx = toHost(dx, stream);
    const Tensor hostDScale = toHost(dScale, stream);
    const Tensor hostDBias = toHost(dBias, stream);

    const double ulp = ulpOf(dtype);
    uint64_t bad = 0;
    std::vector<double> wantScale(samples * hidden, 0.0), wantBias(samples * hidden, 0.0);
    for (uint64_t r = 0; r < rows; ++r) {
        const uint64_t s = r / rowsPerSample;
        const double mu = centered ? hostMean.getMemPtr<float>()[r] : 0.0;
        const double inv = hostInvStd.getMemPtr<float>()[r];
        double sumQ = 0.0, sumQZ = 0.0;
        for (uint64_t c = 0; c < hidden; ++c) {
            const double q = readAsFloat(hostDy, dtype, r * hidden + c) * hostScale.getMemPtr<float>()[s * hidden + c];
            const double z = (readAsFloat(hostX, dtype, r * hidden + c) - mu) * inv;
            sumQ += q;
            sumQZ += q * z;
        }
        for (uint64_t c = 0; c < hidden; ++c) {
            const double d = readAsFloat(hostDy, dtype, r * hidden + c);
            const double q = d * hostScale.getMemPtr<float>()[s * hidden + c];
            const double z = (readAsFloat(hostX, dtype, r * hidden + c) - mu) * inv;
            const double want = inv * (q - (centered ? sumQ / static_cast<double>(hidden) : 0.0) - z * sumQZ / static_cast<double>(hidden));
            const double got = readAsFloat(hostDx, dtype, r * hidden + c);
            if (!(std::fabs(got - want) <= ulp * std::max(1.0, std::fabs(want)) + 1.0e-4 * inv)) {
                if (bad++ < 4) ADD_FAILURE() << "dx[" << r << "][" << c << "] = " << got << ", want " << want;
            }
            wantScale[s * hidden + c] += d * z;
            wantBias[s * hidden + c] += d;
        }
    }
    for (uint64_t i = 0; i < samples * hidden; ++i) {
        EXPECT_NEAR(hostDScale.getMemPtr<float>()[i], wantScale[i], 1.0e-4 * (1.0 + std::fabs(wantScale[i]))) << "dScale " << i;
        if (centered) {
            EXPECT_NEAR(hostDBias.getMemPtr<float>()[i], wantBias[i], 1.0e-4 * (1.0 + std::fabs(wantBias[i]))) << "dBias " << i;
        } else {
            uint32_t bits = 0;
            std::memcpy(&bits, hostDBias.getMemPtr<float>() + i, 4);
            EXPECT_EQ(bits, 0xFFFFFFFFu) << "RMSNorm wrote dBias " << i;
        }
    }
    EXPECT_EQ(bad, 0u);

    // The same bits on a second run; under claimed slices dX alone (which block adds which rows to dScale is by timing).
    launchPackedNormBackward(plan, x, scale, dy, meanIn, invStd, dx, dScale, dBiasOut, workspace, stream.getStream());
    const Tensor againDx = toHost(dx, stream);
    const Tensor againDScale = toHost(dScale, stream);
    EXPECT_EQ(std::memcmp(againDx.getMemPtr(), hostDx.getMemPtr(), hostDx.getArraySizeInBytes()), 0);
    if (claimed) {
        for (uint64_t i = 0; i < samples * hidden; ++i)
            EXPECT_NEAR(againDScale.getMemPtr<float>()[i], wantScale[i], 1.0e-4 * (1.0 + std::fabs(wantScale[i]))) << "dScale " << i;
    } else {
        EXPECT_EQ(std::memcmp(againDScale.getMemPtr(), hostDScale.getMemPtr(), hostDScale.getArraySizeInBytes()), 0);
    }
}

}  // namespace

TEST(NormKernels, RmsNormForwardMatchesTheReference) {
    if (!hasCudaDevice()) GTEST_SKIP() << "No CUDA device";
    Stream stream(0);
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        const uint64_t e = dtype == DataType::FP32 ? 4 : 8;
        for (const bool training : {true, false}) {
            checkForward(dtype, 1, 300, e, false, false, training, stream, LayerNormForwardKernelForm::RowPackets);
            checkForward(dtype, 1, 37, 48 * e, false, false, training, stream, LayerNormForwardKernelForm::RowPackets);
            checkForward(dtype, 1, 5, 600 * e, false, false, training, stream, LayerNormForwardKernelForm::BlockPackets);
            checkForward(dtype, 1, 4, 300 * e, false, false, training, stream, LayerNormForwardKernelForm::BlockPackets);  // two packets a thread
            checkForward(dtype, 1, 2, 4101 * e, false, false, training, stream, LayerNormForwardKernelForm::WidePackets);
            checkForward(dtype, 1, 33, 101, false, false, training, stream, LayerNormForwardKernelForm::WarpElements);
            checkForward(dtype, 1, 3, 1501, false, false, training, stream, LayerNormForwardKernelForm::BlockElements);
        }
        checkForward(dtype, 1, 17, 5 * e, false, true, true, stream);  // with a bias
    }
}

TEST(NormKernels, AdaptiveLayerNormForwardTakesASampleScaleAndBias) {
    if (!hasCudaDevice()) GTEST_SKIP() << "No CUDA device";
    Stream stream(0);
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        const uint64_t e = dtype == DataType::FP32 ? 4 : 8;
        for (const bool training : {true, false}) {
            checkForward(dtype, 3, 23, 3 * e, true, true, training, stream, LayerNormForwardKernelForm::RowPackets);
            checkForward(dtype, 4, 9, 144 * e, true, true, training, stream, LayerNormForwardKernelForm::RowPackets);
            checkForward(dtype, 2, 3, 600 * e, true, true, training, stream, LayerNormForwardKernelForm::BlockPackets);
            checkForward(dtype, 2, 2, 4100 * e + 4 * e, true, true, training, stream, LayerNormForwardKernelForm::WidePackets);
            checkForward(dtype, 3, 11, 101, true, true, training, stream, LayerNormForwardKernelForm::WarpElements);
            checkForward(dtype, 2, 3, 1501, true, true, training, stream, LayerNormForwardKernelForm::BlockElements);
        }
    }
}

TEST(NormKernels, NormForwardRefusesAMeanForRmsNormAndUnevenSamples) {
    if (!hasCudaDevice()) GTEST_SKIP() << "No CUDA device";
    Stream stream(0);
    const Tensor x(gpu(), TensorDescriptor(DataType::BF16, {12, 64}));
    Tensor y(gpu(), TensorDescriptor(DataType::BF16, {12, 64}));
    const Tensor scale(gpu(), TensorDescriptor(DataType::FP32, {3, 64}));
    const Tensor stats(gpu(), TensorDescriptor(DataType::FP32, {12}));
    const NormForwardKernel& kernel = kernelFor(x, y, scale, std::nullopt, 64);
    EXPECT_ANY_THROW(kernel.launch(x, y, scale, std::nullopt, stats, stats, 12, 12, false, 1.0e-5, stream));
    EXPECT_ANY_THROW(kernel.launch(x, y, scale, std::nullopt, std::nullopt, std::nullopt, 12, 5, true, 1.0e-5, stream));
    EXPECT_ANY_THROW(kernel.launch(x, y, scale, std::nullopt, std::nullopt, std::nullopt, 12, 2, true, 1.0e-5, stream));  // 6 scale rows
    EXPECT_NO_THROW(kernel.launch(x, y, scale, std::nullopt, std::nullopt, stats, 12, 4, false, 1.0e-5, stream));
    stream.synchronize();
}

TEST(NormKernels, RmsNormBackwardMatchesTheReference) {
    if (!hasCudaDevice()) GTEST_SKIP() << "No CUDA device";
    Stream stream(0);
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        checkBackward(dtype, 1, 300, 64, false, stream);
        checkBackward(dtype, 1, 257, 384, false, stream);
        checkBackward(dtype, 1, 2048, 1024, false, stream);
        checkBackward(dtype, 1, 9, 4160, false, stream);
        checkBackward(dtype, 1, 13, 101, false, stream);  // not whole 16-byte vectors
    }
    checkBackward(DataType::BF16, 1, 4, 16384, false, stream);         // chunked
    checkBackward(DataType::BF16, 1, 3, 16384 + 4096, false, stream);  // strips
    // One sample claims its slices when asked to (and on its own past the cache: the LayerNorm launch's rule).
    PackedLayerNormBackwardTuning claimed;
    claimed.schedule = PackedLayerNormBackwardSchedule::Claimed;
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        checkBackward(dtype, 1, 3001, 64, false, stream, claimed);
        checkBackward(dtype, 1, 2048, 1024, false, stream, claimed);
        checkBackward(dtype, 1, 2048, 1024, true, stream, claimed);  // LayerNorm through the sampled form
    }
    const PackedLayerNormBackwardPlan large = normPlan(DataType::BF16, 1, uint64_t{1} << 20, 256, 0);
    EXPECT_TRUE(packedLayerNormBackwardLaunchShape(large, uint64_t{1} << 20).claimed);   // 1.5 GB of x, dY and dX
    EXPECT_FALSE(packedLayerNormBackwardLaunchShape(large, 99999).claimed);              // 154 MB
}

TEST(NormKernels, AdaptiveLayerNormBackwardSumsEachSample) {
    if (!hasCudaDevice()) GTEST_SKIP() << "No CUDA device";
    Stream stream(0);
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        checkBackward(dtype, 3, 100, 64, true, stream);
        checkBackward(dtype, 4, 257, 384, true, stream);
        checkBackward(dtype, 2, 9, 4160, true, stream);
        checkBackward(dtype, 3, 13, 101, true, stream);
    }
    checkBackward(DataType::BF16, 32, 256, 1152, true, stream);  // a DiT-like shape: few blocks a sample
    checkBackward(DataType::BF16, 400, 8, 256, true, stream);    // more samples than a wave's blocks: one block a sample
    checkBackward(DataType::BF16, 2, 3, 16384 + 4096, true, stream);  // strips
    checkBackward(DataType::BF16, 3, 50, 384, false, stream);         // RMSNorm with a scale a sample
    // The three finalizes, each forced by the grid: none (one block a sample writes its dScale / dBias row), flat (2 to
    // 16 blocks a sample), classes (more). Whole 16-byte vectors and not (101); RMSNorm's absent dBias.
    using Finalize = PackedLayerNormBackwardFinalize;
    const auto grid = [](uint32_t blocks) {
        PackedLayerNormBackwardTuning tuning;
        tuning.gridBlocks = blocks;
        return tuning;
    };
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        for (const bool centered : {true, false}) {
            checkBackward(dtype, 5, 96, 384, centered, stream, grid(1), Finalize::None);
            checkBackward(dtype, 5, 96, 384, centered, stream, grid(3), Finalize::Flat);
            // rows of one group: a grid of g blocks over g * k rows is g blocks of k rounds
            checkBackward(dtype, 3, 36, 4160, centered, stream, grid(9), Finalize::Flat);  // two rounds of a thread's loads
            checkBackward(dtype, 3, 32, 4160, centered, stream, grid(16), Finalize::Flat);
            checkBackward(dtype, 3, 34, 4160, centered, stream, grid(17), Finalize::Classes);
            checkBackward(dtype, 4, 37, 101, centered, stream, grid(1), Finalize::None);
            checkBackward(dtype, 4, 37, 101, centered, stream, grid(2), Finalize::Flat);
        }
    }
    checkBackward(DataType::BF16, 300, 3, 4096, true, stream);                                   // many samples of a few tokens
    checkBackward(DataType::BF16, 2000, 2, 1024, true, stream, {}, Finalize::None);              // one round a sample: one block
    checkBackward(DataType::BF16, 3, 2, 16384 + 4096, true, stream, grid(1), Finalize::None);    // strips, each writing its columns
    checkBackward(DataType::BF16, 1, 3, 384, false, stream, {}, Finalize::None);                 // one sample, one round
    // More samples than a wave has blocks: a block a sample (several waves), RMSNorm and FP32 too, and three blocks a
    // sample through the flat finalize (1200 blocks). And samples whose blocks leave a part of the wave empty.
    checkBackward(DataType::BF16, 400, 8, 256, false, stream, {}, Finalize::None);
    checkBackward(DataType::FP32, 700, 5, 96, true, stream, {}, Finalize::None);
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        checkBackward(dtype, 400, 24, 384, true, stream, grid(3), Finalize::Flat);
        checkBackward(dtype, 400, 24, 384, false, stream, grid(3), Finalize::Flat);
    }
    checkBackward(DataType::BF16, 130, 162, 768, true, stream);
}

TEST(NormKernels, EachBackwardLaunchRefusesTheOthersPlan) {
    if (!hasCudaDevice()) GTEST_SKIP() << "No CUDA device";
    Stream stream(0);
    const uint64_t rows = 8, hidden = 64;
    const Tensor x(gpu(), TensorDescriptor(DataType::BF16, {rows, hidden}));
    Tensor dx(gpu(), TensorDescriptor(DataType::BF16, {rows, hidden}));
    const Tensor scale(gpu(), TensorDescriptor(DataType::FP32, {hidden}));
    Tensor dScale(gpu(), TensorDescriptor(DataType::FP32, {hidden}));
    Tensor dBias(gpu(), TensorDescriptor(DataType::FP32, {hidden}));
    const Tensor stats(gpu(), TensorDescriptor(DataType::FP32, {rows}));
    const PackedLayerNormBackwardPlan layerNorm = layerNormPlan(DataType::BF16, rows, hidden, 0);
    const PackedLayerNormBackwardPlan norms = normPlan(DataType::BF16, 1, rows, hidden, 0);
    const Tensor workspace(gpu(), TensorDescriptor(DataType::UINT8, {std::max(layerNorm.workspaceBytes, norms.workspaceBytes)}));
    EXPECT_ANY_THROW(launchPackedNormBackward(layerNorm, x, scale, x, stats, stats, dx, dScale, dBias, workspace, stream.getStream()));
    EXPECT_ANY_THROW(launchPackedLayerNormBackwardActivePrefix(norms, x, scale, x, stats, stats, dx, dScale, dBias, workspace, rows,
                                                               stream.getStream()));
    PackedLayerNormBackwardTuning claimed;
    claimed.schedule = PackedLayerNormBackwardSchedule::Claimed;
    EXPECT_ANY_THROW((void)normPlan(DataType::BF16, 2, rows, hidden, 0, claimed));
}

// Samples and slices share one wave of row blocks: rounded down, so their blocks all fit it (InstanceNorm's backward ran a
// tail past the wave when rounded up: Log 200).
TEST(NormKernels, BatchNormPlansFitTheWave) {
    if (!hasCudaDevice()) GTEST_SKIP() << "No CUDA device";
    int multiprocessors = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    const uint64_t wave = 2 * static_cast<uint64_t>(multiprocessors);
    struct Shape {
        uint64_t samples, rows, channels;
    };
    for (const Shape& s : std::vector<Shape>{{16, 128 * 128, 64}, {16, 64 * 64, 256}, {8, 256 * 256, 64}, {64, 56 * 56, 256}, {3, 50000, 64}}) {
        const BatchNormKernelPlan plan = planInstanceNormKernels(DataType::BF16, s.samples, s.rows, s.channels, 0);
        EXPECT_LE(static_cast<uint64_t>(plan.rowBlocks) * plan.slices * s.samples, wave) << s.samples << " x " << s.rows << " x " << s.channels;
    }
    for (const uint64_t channels : {64ull, 576ull, 1280ull}) {  // 576: 3 slices
        const BatchNormKernelPlan plan = planBatchNormKernels(DataType::BF16, 200704, channels, 0);
        EXPECT_LE(static_cast<uint64_t>(plan.rowBlocks) * plan.slices, wave) << channels;
    }
}
