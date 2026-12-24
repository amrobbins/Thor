#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/BatchNormEpilogueKernels.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/Expression.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

using namespace ThorImplementation;

// Thor's batch normalization kernels against a double-precision reference: the training forward (saved and running
// statistics, y), the backward (dx, dscale, dbias) and the inference forward, for FP16, BF16 and FP32 rows: the plan's
// kernels alone (BatchNormKernels.h), and with an activation the kernels compiled with its expression as their epilogue
// (BatchNormEpilogueKernels.h).

namespace {

bool hasCudaDevice() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

TensorPlacement cpu() { return TensorPlacement(TensorPlacement::MemDevices::CPU); }
TensorPlacement gpu() { return TensorPlacement(TensorPlacement::MemDevices::GPU, 0); }

float readAsFloat(const Tensor& host, DataType dtype, uint64_t i) {
    if (dtype == DataType::FP32)
        return host.getMemPtr<float>()[i];
    if (dtype == DataType::FP16)
        return __half2float(host.getMemPtr<__half>()[i]);
    return __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
}

void writeFromFloat(Tensor& host, DataType dtype, uint64_t i, float value) {
    if (dtype == DataType::FP32)
        host.getMemPtr<float>()[i] = value;
    else if (dtype == DataType::FP16)
        host.getMemPtr<__half>()[i] = __float2half_rn(value);
    else
        host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16_rn(value);
}

Tensor toDevice(const Tensor& host, Stream& stream) {
    Tensor device(gpu(), host.getDescriptor());
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

Tensor toHost(const Tensor& device, Stream& stream) {
    Tensor host(cpu(), device.getDescriptor());
    host.copyFromAsync(device, stream);
    stream.synchronize();
    return host;
}

Tensor floats(const std::vector<float>& values, Stream& stream) {
    Tensor host(cpu(), TensorDescriptor(DataType::FP32, {values.size()}));
    std::copy(values.begin(), values.end(), host.getMemPtr<float>());
    return toDevice(host, stream);
}

// The kernels of the plans launched here, which stay compiled: a plan's own are there while it is, and most plans here share
// theirs.
void keepKernels(const BatchNormKernelPlan& plan) {
    static std::vector<std::shared_ptr<const BatchNormKernels>> kept;
    kept.push_back(plan.kernels);
}

// None: the plan's kernels. The others: kernels compiled with the activation as an expression of z. Identity is z
// itself through that path.
enum class Act { None, Identity, Relu, Relu6, Swish };

const char* nameOf(Act act) {
    switch (act) {
        case Act::None:
            return "none";
        case Act::Identity:
            return "identity epilogue";
        case Act::Relu:
            return "relu";
        case Act::Relu6:
            return "relu6";
        case Act::Swish:
            return "swish";
    }
    return "";
}

Expression expressionOf(Act act) {
    const Expression z = Expression::input(kDirectConv1dEpilogueInput);
    switch (act) {
        case Act::Relu:
            return z.relu();
        case Act::Relu6:
            return z.relu6();
        case Act::Swish:
            return z.swish();
        default:
            return z;
    }
}

double logistic(double v) { return 1.0 / (1.0 + std::exp(-v)); }

double activate(Act act, double v) {
    if (act == Act::Relu)
        return std::max(0.0, v);
    if (act == Act::Relu6)
        return std::min(6.0, std::max(0.0, v));
    if (act == Act::Swish)
        return v * logistic(v);
    return v;
}

// The activation's derivative as Thor's autodiff gives it: relu passes nothing at 0, nor relu6 at 0 and 6.
double slope(Act act, float v) {
    if (act == Act::Relu)
        return v > 0.0f ? 1.0 : 0.0;
    if (act == Act::Relu6)
        return v > 0.0f && v < 6.0f ? 1.0 : 0.0;
    if (act == Act::Swish)
        return logistic(v) * (1.0 + v * (1.0 - logistic(v)));
    return 1.0;
}

// The three launches for an activation: the plan's for None, else the epilogue kernels (compiled once for an
// expression, a type and a form on a GPU: the direct kernels' cache).
class Kernels {
   public:
    Kernels(Act act, const BatchNormKernelPlan& plan) : plan(plan) {
        if (act != Act::None)
            jit = std::make_unique<BatchNormEpilogueKernels>(expressionOf(act), plan.dtype, plan.form, plan.gpuNum);
    }

    void forwardTraining(const Tensor& x, Tensor& y, const Tensor& gamma, const Tensor& beta, Tensor& runMean, Tensor& runVar, Tensor& saveMean,
                         Tensor& saveInvStd, double factor, double epsilon, const Tensor& workspace, Stream& stream) const {
        if (jit)
            jit->forwardTraining(plan, x, y, gamma, beta, runMean, runVar, saveMean, saveInvStd, factor, epsilon, workspace, stream);
        else
            launchBatchNormForwardTraining(plan, x, y, gamma, beta, runMean, runVar, saveMean, saveInvStd, factor, epsilon, workspace, stream);
    }

    void forwardInference(const Tensor& x, Tensor& y, const Tensor& gamma, const Tensor& beta, const Tensor& runMean, const Tensor& runVar,
                          double epsilon, const Tensor& workspace, Stream& stream) const {
        if (jit)
            jit->forwardInference(plan, x, y, gamma, beta, runMean, runVar, epsilon, workspace, stream);
        else
            launchBatchNormForwardInference(plan, x, y, gamma, beta, runMean, runVar, epsilon, workspace, stream);
    }

    void backward(const Tensor& x, const Tensor& dy, std::optional<Tensor> dx, const Tensor& gamma, const Tensor& beta, const Tensor& saveMean,
                  const Tensor& saveInvStd, Tensor& dGamma, Tensor& dBeta, const Tensor& workspace, Stream& stream) const {
        if (jit)
            jit->backward(plan, x, dy, dx, gamma, beta, saveMean, saveInvStd, dGamma, dBeta, workspace, stream);
        else
            launchBatchNormBackward(plan, x, dy, dx, gamma, beta, saveMean, saveInvStd, dGamma, dBeta, workspace, stream);
    }

   private:
    BatchNormKernelPlan plan;
    std::unique_ptr<BatchNormEpilogueKernels> jit;
};

void checkShape(DataType dtype, uint64_t rows, uint64_t channels, Act act, Stream& stream, bool packetsAllowed = true,
                const BatchNormKernelTuning& tuning = {}) {
    SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + " rows=" + std::to_string(rows) + " channels=" + std::to_string(channels) +
                 " activation=" + nameOf(act));
    ASSERT_TRUE(batchNormKernelsCover(dtype, channels));
    const double epsilon = 1.0e-5, factor = 0.1;
    Tensor hostX(cpu(), TensorDescriptor(dtype, {rows, channels}));
    Tensor hostDy(cpu(), TensorDescriptor(dtype, {rows, channels}));
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < channels; ++c) {
            const float spread = 0.5f + 0.25f * static_cast<float>(c % 4);
            const float value = spread * static_cast<float>(static_cast<int>((r * 37 + c * 11) % 23) - 11) / 11.0f + 1.0f +
                                0.5f * static_cast<float>(c % 3) + (c == 1 ? 50.0f : 0.0f);  // channel 1: a large mean
            writeFromFloat(hostX, dtype, r * channels + c, value);
            writeFromFloat(hostDy, dtype, r * channels + c, 0.125f * static_cast<float>(static_cast<int>((r * 13 + c * 7) % 17) - 8));
        }
    }
    std::vector<float> gamma(channels), beta(channels), runningMean(channels, 0.25f), runningVariance(channels, 2.0f);
    for (uint64_t c = 0; c < channels; ++c) {
        gamma[c] = 0.75f + 0.5f * static_cast<float>(c % 3);
        beta[c] = 1.5f + 0.5f * static_cast<float>(c % 5);
    }
    const Tensor x = toDevice(hostX, stream), dy = toDevice(hostDy, stream);
    Tensor y(gpu(), hostX.getDescriptor()), dx(gpu(), hostX.getDescriptor());
    const Tensor gammaT = floats(gamma, stream), betaT = floats(beta, stream);
    Tensor runMeanT = floats(runningMean, stream), runVarT = floats(runningVariance, stream);
    Tensor saveMean = floats(std::vector<float>(channels, 0.0f), stream), saveInvStd = floats(std::vector<float>(channels, 0.0f), stream);
    Tensor dGamma = floats(std::vector<float>(channels, 0.0f), stream), dBeta = floats(std::vector<float>(channels, 0.0f), stream);
    const BatchNormKernelPlan plan = planBatchNormKernels(dtype, rows, channels, 0, packetsAllowed, tuning);
    SCOPED_TRACE(std::string(plan.form == BatchNormKernelForm::Packets ? "packets" : "elements") + ", " + std::to_string(plan.slices) +
                 " slices, " + std::to_string(plan.rowBlocks) + " row blocks");
    const Tensor workspace(gpu(), TensorDescriptor(DataType::UINT8, {plan.workspaceBytes}));
    keepKernels(plan);

    const Kernels kernels(act, plan);
    kernels.forwardTraining(x, y, gammaT, betaT, runMeanT, runVarT, saveMean, saveInvStd, factor, epsilon, workspace, stream);
    kernels.backward(x, dy, dx, gammaT, betaT, saveMean, saveInvStd, dGamma, dBeta, workspace, stream);
    const Tensor hostY = toHost(y, stream), hostDx = toHost(dx, stream);
    const Tensor hostMean = toHost(saveMean, stream), hostInvStd = toHost(saveInvStd, stream);
    const Tensor hostRunMean = toHost(runMeanT, stream), hostRunVar = toHost(runVarT, stream);
    const Tensor hostDGamma = toHost(dGamma, stream), hostDBeta = toHost(dBeta, stream);

    const double ulp = dtype == DataType::FP32 ? 2.0e-5 : (dtype == DataType::FP16 ? 2.0 / 1024.0 : 2.0 / 128.0);
    uint64_t wrong = 0;
    for (uint64_t c = 0; c < channels; ++c) {
        double mean = 0.0, variance = 0.0;
        for (uint64_t r = 0; r < rows; ++r)
            mean += readAsFloat(hostX, dtype, r * channels + c);
        mean /= static_cast<double>(rows);
        for (uint64_t r = 0; r < rows; ++r) {
            const double d = readAsFloat(hostX, dtype, r * channels + c) - mean;
            variance += d * d;
        }
        variance /= static_cast<double>(rows);
        const double invStd = 1.0 / std::sqrt(variance + epsilon);
        const double unbiased = rows > 1 ? variance * static_cast<double>(rows) / static_cast<double>(rows - 1) : variance;
        if (!(std::fabs(hostMean.getMemPtr<float>()[c] - mean) <= 1.0e-5 * std::max(1.0, std::fabs(mean))) && wrong++ < 8)
            ADD_FAILURE() << "channel " << c << " mean " << hostMean.getMemPtr<float>()[c] << ", expected " << mean;
        if (!(std::fabs(hostInvStd.getMemPtr<float>()[c] - invStd) <= 1.0e-4 * invStd) && wrong++ < 8)
            ADD_FAILURE() << "channel " << c << " inverse std " << hostInvStd.getMemPtr<float>()[c] << ", expected " << invStd;
        const double expectedRunMean = (1.0 - factor) * runningMean[c] + factor * mean;
        const double expectedRunVar = (1.0 - factor) * runningVariance[c] + factor * unbiased;
        if (!(std::fabs(hostRunMean.getMemPtr<float>()[c] - expectedRunMean) <= 1.0e-5 * std::max(1.0, std::fabs(expectedRunMean))) &&
            wrong++ < 8)
            ADD_FAILURE() << "channel " << c << " running mean " << hostRunMean.getMemPtr<float>()[c] << ", expected " << expectedRunMean;
        if (!(std::fabs(hostRunVar.getMemPtr<float>()[c] - expectedRunVar) <= 1.0e-4 * std::max(1.0, expectedRunVar)) && wrong++ < 8)
            ADD_FAILURE() << "channel " << c << " running variance " << hostRunVar.getMemPtr<float>()[c] << ", expected " << expectedRunVar;

        // The backward reference from the kernel's own saved statistics, with the pre-activation as the kernels compute it.
        const float savedMean = hostMean.getMemPtr<float>()[c], savedInvStd = hostInvStd.getMemPtr<float>()[c];
        const float a = gamma[c] * savedInvStd;
        double sumG = 0.0, sumGX = 0.0;
        std::vector<double> g(rows), xhat(rows);
        for (uint64_t r = 0; r < rows; ++r) {
            const float xf = readAsFloat(hostX, dtype, r * channels + c);
            const double expected = activate(act, (xf - mean) * invStd * gamma[c] + beta[c]);
            const double got = readAsFloat(hostY, dtype, r * channels + c);
            if (!(std::fabs(got - expected) <= ulp * std::max(1.0, std::fabs(expected)) + 1.0e-4) && wrong++ < 8)
                ADD_FAILURE() << "y row " << r << " channel " << c << ": " << got << ", expected " << expected;
            const float pre = std::fma(xf - savedMean, a, beta[c]);
            g[r] = readAsFloat(hostDy, dtype, r * channels + c) * slope(act, pre);
            xhat[r] = (static_cast<double>(xf) - savedMean) * savedInvStd;
            sumG += g[r];
            sumGX += g[r] * xhat[r];
        }
        if (!(std::fabs(hostDBeta.getMemPtr<float>()[c] - sumG) <= 1.0e-3 * std::max(1.0, std::fabs(sumG))) && wrong++ < 8)
            ADD_FAILURE() << "channel " << c << " dbias " << hostDBeta.getMemPtr<float>()[c] << ", expected " << sumG;
        if (!(std::fabs(hostDGamma.getMemPtr<float>()[c] - sumGX) <= 1.0e-3 * std::max(1.0, std::fabs(sumGX))) && wrong++ < 8)
            ADD_FAILURE() << "channel " << c << " dscale " << hostDGamma.getMemPtr<float>()[c] << ", expected " << sumGX;
        for (uint64_t r = 0; r < rows; ++r) {
            const double expected = static_cast<double>(a) * (g[r] - sumG / static_cast<double>(rows) - xhat[r] * sumGX / static_cast<double>(rows));
            const double got = readAsFloat(hostDx, dtype, r * channels + c);
            if (!(std::fabs(got - expected) <= ulp * std::max(1.0, std::fabs(expected)) + 1.0e-4) && wrong++ < 8)
                ADD_FAILURE() << "dx row " << r << " channel " << c << ": " << got << ", expected " << expected;
        }
    }

    // The inference forward from the running statistics the training forward left.
    kernels.forwardInference(x, y, gammaT, betaT, runMeanT, runVarT, epsilon, workspace, stream);
    const Tensor hostYInfer = toHost(y, stream);
    for (uint64_t c = 0; c < channels; ++c) {
        const double rm = hostRunMean.getMemPtr<float>()[c], rv = hostRunVar.getMemPtr<float>()[c];
        for (uint64_t r = 0; r < rows; ++r) {
            const double expected = activate(act, (readAsFloat(hostX, dtype, r * channels + c) - rm) / std::sqrt(rv + epsilon) * gamma[c] + beta[c]);
            const double got = readAsFloat(hostYInfer, dtype, r * channels + c);
            if (!(std::fabs(got - expected) <= ulp * std::max(1.0, std::fabs(expected)) + 1.0e-4) && wrong++ < 8)
                ADD_FAILURE() << "inference y row " << r << " channel " << c << ": " << got << ", expected " << expected;
        }
    }
    EXPECT_EQ(wrong, 0u);
}

// Instance normalization (planInstanceNormKernels): `samples` tensors of [rows, channels], each with its own statistics
// (each sample its own offset and spread, so a statistic taken across samples shows), one gamma and beta; dgamma and
// dbeta the sums over the samples. None: the plan's kernels; otherwise the epilogue kernels.
// The offsets repeat every 64 samples (neighbours still differ): y is checked against the exact mean, and the saved
// FP32 mean is rounded to half an ulp of it, which the scale a = gamma / std multiplies. At offsets past 512 that is
// 3e-5 * a, over the tolerance where a few rows give a small std (512 samples of 6 rows: 1.4e-4 at a = 4.5, the
// values the kernel's arithmetic gives on the host too).
void checkInstance(DataType dtype, uint64_t samples, uint64_t rows, uint64_t channels, Act act, Stream& stream, bool packetsAllowed = true) {
    SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + " samples=" + std::to_string(samples) + " rows=" + std::to_string(rows) +
                 " channels=" + std::to_string(channels) + " activation=" + nameOf(act));
    const double epsilon = 1.0e-5;
    const uint64_t total = samples * rows * channels;
    Tensor hostX(cpu(), TensorDescriptor(dtype, {samples * rows, channels}));
    Tensor hostDy(cpu(), TensorDescriptor(dtype, {samples * rows, channels}));
    for (uint64_t i = 0; i < total; ++i) {
        const uint64_t n = i / (rows * channels), r = (i / channels) % rows, c = i % channels;
        const float spread = 0.5f + 0.5f * static_cast<float>(n % 3);
        const float value = spread * static_cast<float>(static_cast<int>((r * 37 + c * 11 + n * 5) % 23) - 11) / 11.0f +
                            2.0f * static_cast<float>(n % 64) - 1.0f + 0.25f * static_cast<float>(c % 3) + (c == 1 ? 30.0f : 0.0f);
        writeFromFloat(hostX, dtype, i, value);
        writeFromFloat(hostDy, dtype, i, 0.125f * static_cast<float>(static_cast<int>((r * 13 + c * 7 + n * 3) % 17) - 8));
    }
    std::vector<float> gamma(channels), beta(channels);
    for (uint64_t c = 0; c < channels; ++c) {
        gamma[c] = 0.75f + 0.5f * static_cast<float>(c % 3);
        beta[c] = 1.5f + 0.5f * static_cast<float>(c % 5);
    }
    const Tensor x = toDevice(hostX, stream), dy = toDevice(hostDy, stream);
    Tensor y(gpu(), hostX.getDescriptor()), dx(gpu(), hostX.getDescriptor());
    const Tensor gammaT = floats(gamma, stream), betaT = floats(beta, stream);
    Tensor saveMean = floats(std::vector<float>(samples * channels, 0.0f), stream);
    Tensor saveInvStd = floats(std::vector<float>(samples * channels, 0.0f), stream);
    Tensor dGamma = floats(std::vector<float>(channels, 0.0f), stream), dBeta = floats(std::vector<float>(channels, 0.0f), stream);
    const BatchNormKernelPlan plan = planInstanceNormKernels(dtype, samples, rows, channels, 0, packetsAllowed);
    ASSERT_EQ(plan.samples, samples);
    SCOPED_TRACE(std::string(plan.form == BatchNormKernelForm::Packets ? "packets" : "elements") + ", " + std::to_string(plan.slices) +
                 " slices, " + std::to_string(plan.rowBlocks) + " row blocks a sample");
    const Tensor workspace(gpu(), TensorDescriptor(DataType::UINT8, {plan.workspaceBytes}));
    keepKernels(plan);
    if (act == Act::None) {
        launchInstanceNormForward(plan, x, y, gammaT, betaT, saveMean, saveInvStd, epsilon, workspace, stream);
        launchBatchNormBackward(plan, x, dy, dx, gammaT, betaT, saveMean, saveInvStd, dGamma, dBeta, workspace, stream);
    } else {
        const BatchNormEpilogueKernels kernels(expressionOf(act), dtype, plan.form, 0);
        kernels.instanceNormForward(plan, x, y, gammaT, betaT, saveMean, saveInvStd, epsilon, workspace, stream);
        kernels.backward(plan, x, dy, dx, gammaT, betaT, saveMean, saveInvStd, dGamma, dBeta, workspace, stream);
    }
    const Tensor hostY = toHost(y, stream), hostDx = toHost(dx, stream);
    const Tensor hostMean = toHost(saveMean, stream), hostInvStd = toHost(saveInvStd, stream);
    const Tensor hostDGamma = toHost(dGamma, stream), hostDBeta = toHost(dBeta, stream);

    const double ulp = dtype == DataType::FP32 ? 2.0e-5 : (dtype == DataType::FP16 ? 2.0 / 1024.0 : 2.0 / 128.0);
    uint64_t wrong = 0;
    for (uint64_t c = 0; c < channels; ++c) {
        double totalG = 0.0, totalGX = 0.0;
        for (uint64_t n = 0; n < samples; ++n) {
            const uint64_t k = n * channels + c;
            const auto at = [&](uint64_t r) { return (n * rows + r) * channels + c; };
            double mean = 0.0, variance = 0.0;
            for (uint64_t r = 0; r < rows; ++r)
                mean += readAsFloat(hostX, dtype, at(r));
            mean /= static_cast<double>(rows);
            for (uint64_t r = 0; r < rows; ++r) {
                const double d = readAsFloat(hostX, dtype, at(r)) - mean;
                variance += d * d;
            }
            variance /= static_cast<double>(rows);
            const double invStd = 1.0 / std::sqrt(variance + epsilon);
            if (!(std::fabs(hostMean.getMemPtr<float>()[k] - mean) <= 1.0e-5 * std::max(1.0, std::fabs(mean))) && wrong++ < 8)
                ADD_FAILURE() << "sample " << n << " channel " << c << " mean " << hostMean.getMemPtr<float>()[k] << ", expected " << mean;
            if (!(std::fabs(hostInvStd.getMemPtr<float>()[k] - invStd) <= 1.0e-4 * invStd) && wrong++ < 8)
                ADD_FAILURE() << "sample " << n << " channel " << c << " inverse std " << hostInvStd.getMemPtr<float>()[k] << ", expected " << invStd;
            const float savedMean = hostMean.getMemPtr<float>()[k], savedInvStd = hostInvStd.getMemPtr<float>()[k];
            const float a = gamma[c] * savedInvStd;
            double sumG = 0.0, sumGX = 0.0;
            std::vector<double> g(rows), xhat(rows);
            for (uint64_t r = 0; r < rows; ++r) {
                const float xf = readAsFloat(hostX, dtype, at(r));
                const double expected = activate(act, (xf - mean) * invStd * gamma[c] + beta[c]);
                const double got = readAsFloat(hostY, dtype, at(r));
                if (!(std::fabs(got - expected) <= ulp * std::max(1.0, std::fabs(expected)) + 1.0e-4) && wrong++ < 8)
                    ADD_FAILURE() << "y sample " << n << " row " << r << " channel " << c << ": " << got << ", expected " << expected;
                const float pre = std::fma(xf - savedMean, a, beta[c]);
                g[r] = readAsFloat(hostDy, dtype, at(r)) * slope(act, pre);
                xhat[r] = (static_cast<double>(xf) - savedMean) * savedInvStd;
                sumG += g[r];
                sumGX += g[r] * xhat[r];
            }
            totalG += sumG;
            totalGX += sumGX;
            for (uint64_t r = 0; r < rows; ++r) {
                const double expected =
                    static_cast<double>(a) * (g[r] - sumG / static_cast<double>(rows) - xhat[r] * sumGX / static_cast<double>(rows));
                const double got = readAsFloat(hostDx, dtype, at(r));
                if (!(std::fabs(got - expected) <= ulp * std::max(1.0, std::fabs(expected)) + 1.0e-4) && wrong++ < 8)
                    ADD_FAILURE() << "dx sample " << n << " row " << r << " channel " << c << ": " << got << ", expected " << expected;
            }
        }
        if (!(std::fabs(hostDBeta.getMemPtr<float>()[c] - totalG) <= 1.0e-3 * std::max(1.0, std::fabs(totalG))) && wrong++ < 8)
            ADD_FAILURE() << "channel " << c << " dbias " << hostDBeta.getMemPtr<float>()[c] << ", expected " << totalG;
        if (!(std::fabs(hostDGamma.getMemPtr<float>()[c] - totalGX) <= 1.0e-3 * std::max(1.0, std::fabs(totalGX))) && wrong++ < 8)
            ADD_FAILURE() << "channel " << c << " dscale " << hostDGamma.getMemPtr<float>()[c] << ", expected " << totalGX;
    }
    EXPECT_EQ(wrong, 0u);
}

// Group normalization (planGroupNormKernels): as checkInstance, with a sample's statistics over groups of channels /
// groups neighbouring channels and all its rows. The channels of a group have means of their own (channel 1 far from
// its group's others), every seventh channel a gamma of 0 (its dx is its group's terms alone), and the gradients are
// checked against the group's sums: dx = invStd * (gamma * g - mean of gamma * g - xhat * mean of gamma * g * xhat),
// the means over the group's elements. stages: the finishes in one launch or two (0: the plan's rule).
// outlier: tight channels with each group's first channel far from its others. The finish takes the group's sums about
// that channel's mean, so their difference (the spread of the channels' means) cancels the most there; the statistics
// are then held to FP32's precision, which sums in plain FP32 miss by 10 to 100 times (the kernel keeps two floats).
void checkGroup(DataType dtype, uint64_t samples, uint64_t rows, uint64_t channels, uint64_t groups, Act act, Stream& stream,
                uint32_t stages = 0, bool outlier = false) {
    SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + " samples=" + std::to_string(samples) + " rows=" + std::to_string(rows) +
                 " channels=" + std::to_string(channels) + " groups=" + std::to_string(groups) + " activation=" + nameOf(act) +
                 " stages=" + std::to_string(stages) + (outlier ? " outlier" : ""));
    const double epsilon = 1.0e-5;
    const uint64_t groupChannels = channels / groups;
    const uint64_t total = samples * rows * channels;
    Tensor hostX(cpu(), TensorDescriptor(dtype, {samples * rows, channels}));
    Tensor hostDy(cpu(), TensorDescriptor(dtype, {samples * rows, channels}));
    for (uint64_t i = 0; i < total; ++i) {
        const uint64_t n = i / (rows * channels), r = (i / channels) % rows, c = i % channels;
        const float spread = 0.5f + 0.5f * static_cast<float>(n % 3);
        const float value = spread * static_cast<float>(static_cast<int>((r * 37 + c * 11 + n * 5) % 23) - 11) / 11.0f +
                            2.0f * static_cast<float>(n % 8) - 1.0f + 0.25f * static_cast<float>(c % 3) + 0.75f * static_cast<float>(c % 5) +
                            (c == 1 ? 6.0f : 0.0f);
        const float tight = 0.01f * static_cast<float>(static_cast<int>((r * 37 + c * 11 + n * 5) % 23) - 11) / 11.0f + 5.0f +
                            0.001f * static_cast<float>(c % 7) + (c % groupChannels == 0 ? 300.0f : 0.0f);
        writeFromFloat(hostX, dtype, i, outlier ? tight : value);
        writeFromFloat(hostDy, dtype, i, 0.125f * static_cast<float>(static_cast<int>((r * 13 + c * 7 + n * 3) % 17) - 8));
    }
    std::vector<float> gamma(channels), beta(channels);
    for (uint64_t c = 0; c < channels; ++c) {
        gamma[c] = c % 7 == 3 ? 0.0f : 0.75f + 0.5f * static_cast<float>(c % 3);
        beta[c] = 1.5f + 0.5f * static_cast<float>(c % 5);
    }
    const Tensor x = toDevice(hostX, stream), dy = toDevice(hostDy, stream);
    Tensor y(gpu(), hostX.getDescriptor()), dx(gpu(), hostX.getDescriptor());
    const Tensor gammaT = floats(gamma, stream), betaT = floats(beta, stream);
    Tensor saveMean = floats(std::vector<float>(samples * channels, 0.0f), stream);
    Tensor saveInvStd = floats(std::vector<float>(samples * channels, 0.0f), stream);
    Tensor dGamma = floats(std::vector<float>(channels, 0.0f), stream), dBeta = floats(std::vector<float>(channels, 0.0f), stream);
    BatchNormKernelTuning tuning;
    tuning.groupFinishStages = stages;
    const BatchNormKernelPlan plan = planGroupNormKernels(dtype, samples, rows, channels, groups, 0, true, tuning);
    ASSERT_EQ(plan.samples, samples);
    ASSERT_EQ(plan.groupChannels, groupChannels);
    SCOPED_TRACE(std::string(plan.form == BatchNormKernelForm::Packets ? "packets" : "elements") + ", " + std::to_string(plan.slices) +
                 " slices, " + std::to_string(plan.rowBlocks) + " row blocks a sample");
    const Tensor workspace(gpu(), TensorDescriptor(DataType::UINT8, {plan.workspaceBytes}));
    keepKernels(plan);
    if (act == Act::None) {
        launchInstanceNormForward(plan, x, y, gammaT, betaT, saveMean, saveInvStd, epsilon, workspace, stream);
        launchBatchNormBackward(plan, x, dy, dx, gammaT, betaT, saveMean, saveInvStd, dGamma, dBeta, workspace, stream);
    } else {
        const BatchNormEpilogueKernels kernels(expressionOf(act), dtype, plan.form, 0);
        kernels.instanceNormForward(plan, x, y, gammaT, betaT, saveMean, saveInvStd, epsilon, workspace, stream);
        kernels.backward(plan, x, dy, dx, gammaT, betaT, saveMean, saveInvStd, dGamma, dBeta, workspace, stream);
    }
    const Tensor hostY = toHost(y, stream), hostDx = toHost(dx, stream);
    const Tensor hostMean = toHost(saveMean, stream), hostInvStd = toHost(saveInvStd, stream);
    const Tensor hostDGamma = toHost(dGamma, stream), hostDBeta = toHost(dBeta, stream);

    const double ulp = dtype == DataType::FP32 ? 2.0e-5 : (dtype == DataType::FP16 ? 2.0 / 1024.0 : 2.0 / 128.0);
    const double count = static_cast<double>(rows * groupChannels);
    const double meanTolerance = outlier ? 1.0e-6 : 1.0e-5, invStdTolerance = outlier ? 3.0e-6 : 1.0e-4;
    uint64_t wrong = 0;
    std::vector<double> totalG(channels, 0.0), totalGX(channels, 0.0);
    std::vector<double> g(rows * groupChannels), xhat(rows * groupChannels);
    for (uint64_t n = 0; n < samples; ++n) {
        for (uint64_t group = 0; group < groups; ++group) {
            const uint64_t first = group * groupChannels;
            const auto at = [&](uint64_t r, uint64_t j) { return (n * rows + r) * channels + first + j; };
            double mean = 0.0, variance = 0.0;
            for (uint64_t r = 0; r < rows; ++r)
                for (uint64_t j = 0; j < groupChannels; ++j)
                    mean += readAsFloat(hostX, dtype, at(r, j));
            mean /= count;
            for (uint64_t r = 0; r < rows; ++r)
                for (uint64_t j = 0; j < groupChannels; ++j) {
                    const double d = readAsFloat(hostX, dtype, at(r, j)) - mean;
                    variance += d * d;
                }
            variance /= count;
            const double invStd = 1.0 / std::sqrt(variance + epsilon);
            // The saved statistics: the group's, at each of its channels (the same bits).
            const float savedMean = hostMean.getMemPtr<float>()[n * channels + first];
            const float savedInvStd = hostInvStd.getMemPtr<float>()[n * channels + first];
            if (!(std::fabs(savedMean - mean) <= meanTolerance * std::max(1.0, std::fabs(mean))) && wrong++ < 8)
                ADD_FAILURE() << "sample " << n << " group " << group << " mean " << savedMean << ", expected " << mean;
            if (!(std::fabs(savedInvStd - invStd) <= invStdTolerance * invStd) && wrong++ < 8)
                ADD_FAILURE() << "sample " << n << " group " << group << " inverse std " << savedInvStd << ", expected " << invStd << " (off by "
                              << std::fabs(savedInvStd - invStd) / invStd << " of it)";
            double sumScaledG = 0.0, sumScaledGX = 0.0;
            for (uint64_t j = 0; j < groupChannels; ++j) {
                const uint64_t c = first + j;
                if ((hostMean.getMemPtr<float>()[n * channels + c] != savedMean || hostInvStd.getMemPtr<float>()[n * channels + c] != savedInvStd) &&
                    wrong++ < 8)
                    ADD_FAILURE() << "sample " << n << " channel " << c << ": the saved statistics are not its group's";
                const float a = gamma[c] * savedInvStd;
                for (uint64_t r = 0; r < rows; ++r) {
                    const float xf = readAsFloat(hostX, dtype, at(r, j));
                    const double expected = activate(act, (xf - mean) * invStd * gamma[c] + beta[c]);
                    const double got = readAsFloat(hostY, dtype, at(r, j));
                    if (!(std::fabs(got - expected) <= ulp * std::max(1.0, std::fabs(expected)) + 1.0e-4) && wrong++ < 8)
                        ADD_FAILURE() << "y sample " << n << " row " << r << " channel " << c << ": " << got << ", expected " << expected;
                    const float pre = std::fma(xf - savedMean, a, beta[c]);
                    const double gValue = readAsFloat(hostDy, dtype, at(r, j)) * slope(act, pre);
                    const double xhatValue = (static_cast<double>(xf) - savedMean) * savedInvStd;
                    g[r * groupChannels + j] = gValue;
                    xhat[r * groupChannels + j] = xhatValue;
                    totalG[c] += gValue;
                    totalGX[c] += gValue * xhatValue;
                    sumScaledG += gamma[c] * gValue;
                    sumScaledGX += gamma[c] * gValue * xhatValue;
                }
            }
            for (uint64_t j = 0; j < groupChannels; ++j) {
                const uint64_t c = first + j;
                for (uint64_t r = 0; r < rows; ++r) {
                    const double expected = static_cast<double>(savedInvStd) * (gamma[c] * g[r * groupChannels + j] - sumScaledG / count -
                                                                                xhat[r * groupChannels + j] * sumScaledGX / count);
                    const double got = readAsFloat(hostDx, dtype, at(r, j));
                    if (!(std::fabs(got - expected) <= ulp * std::max(1.0, std::fabs(expected)) + 1.0e-4) && wrong++ < 8)
                        ADD_FAILURE() << "dx sample " << n << " row " << r << " channel " << c << ": " << got << ", expected " << expected;
                }
            }
        }
    }
    for (uint64_t c = 0; c < channels; ++c) {
        if (!(std::fabs(hostDBeta.getMemPtr<float>()[c] - totalG[c]) <= 1.0e-3 * std::max(1.0, std::fabs(totalG[c]))) && wrong++ < 8)
            ADD_FAILURE() << "channel " << c << " dbias " << hostDBeta.getMemPtr<float>()[c] << ", expected " << totalG[c];
        if (!(std::fabs(hostDGamma.getMemPtr<float>()[c] - totalGX[c]) <= 1.0e-3 * std::max(1.0, std::fabs(totalGX[c]))) && wrong++ < 8)
            ADD_FAILURE() << "channel " << c << " dscale " << hostDGamma.getMemPtr<float>()[c] << ", expected " << totalGX[c];
    }
    EXPECT_EQ(wrong, 0u);
}

}  // namespace

// Instance normalization on the batch normalization kernels: a statistic a sample and channel. Packets and elements,
// one slice and several, a one-row sample, many samples sharing the wave; the plan's kernels and the epilogues'.
TEST(BatchNormKernels, InstanceNormMatchesTheReference) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        checkInstance(dtype, 4, 1024, 64, Act::None, stream);
        checkInstance(dtype, 3, 500, 576, Act::None, stream);  // three slices
        checkInstance(dtype, 2, 300, 20, Act::None, stream);   // the element form
        checkInstance(dtype, 5, 1, 16, Act::None, stream);     // one row a sample: variance 0
        checkInstance(dtype, 64, 49, 32, Act::Relu6, stream);  // many samples, one block row each
        // Few row blocks a sample: the finish kernels run a thread a channel of a sample (a warp where there are more
        // than four, as above). A few row blocks each, and many samples of many channels at one.
        checkInstance(dtype, 100, 60, 256, Act::None, stream);
        checkInstance(dtype, 512, 6, 1024, Act::None, stream);
        checkInstance(dtype, 300, 5, 100, Act::Relu6, stream);  // the 16-bit types' element form (200-byte rows)
        // As many samples as a wave has blocks, of few rows: slices wider than 32 packets (64 and 128 by the type: 4
        // and 2 lanes a column; 128 and 256 above, at 512 samples of 6 rows). Fewer samples: slices of 32, more
        // blocks than the wave.
        checkInstance(dtype, 600, 30, 512, Act::None, stream);
        checkInstance(dtype, 200, 61, 1024, Act::Relu6, stream);
        checkInstance(dtype, 3, 700, 21, Act::Swish, stream);  // elements, through the epilogue kernels
    }
}

// The samples share one wave: each takes its part of the blocks. The launches on the running statistics are batch
// normalization's and refuse a plan of several samples.
TEST(BatchNormKernels, InstanceNormPlanSharesTheWave) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    const BatchNormKernelPlan one = planBatchNormKernels(DataType::BF16, 16 * 4096, 64, 0);
    const BatchNormKernelPlan sixteen = planInstanceNormKernels(DataType::BF16, 16, 4096, 64, 0);
    EXPECT_EQ(one.samples, 1u);
    EXPECT_EQ(sixteen.samples, 16u);
    EXPECT_EQ(sixteen.rows, 4096u);
    EXPECT_LE(static_cast<uint64_t>(sixteen.statsBlocks) * 16, static_cast<uint64_t>(one.statsBlocks) + 16);
    EXPECT_GE(sixteen.workspaceBytes, 16 * 6 * 64 * sizeof(float));
    EXPECT_THROW((void)planInstanceNormKernels(DataType::BF16, 0, 4096, 64, 0), std::invalid_argument);
    EXPECT_THROW((void)planInstanceNormKernels(DataType::BF16, 65536, 4, 64, 0), std::invalid_argument);

    Stream stream(0);
    Tensor x(gpu(), TensorDescriptor(DataType::BF16, {16 * 4096, 64}));
    Tensor y(gpu(), x.getDescriptor());
    const Tensor workspace(gpu(), TensorDescriptor(DataType::UINT8, {sixteen.workspaceBytes}));
    Tensor channels = floats(std::vector<float>(64, 1.0f), stream);
    Tensor sampleStats = floats(std::vector<float>(16 * 64, 0.0f), stream);
    EXPECT_THROW(launchBatchNormForwardInference(sixteen, x, y, channels, channels, channels, channels, 1.0e-5, workspace, stream),
                 std::invalid_argument);
    EXPECT_THROW(launchBatchNormStatistics(sixteen, x, channels, channels, channels, channels, sampleStats, sampleStats, 0.1, 1.0e-5, workspace,
                                           stream),
                 std::invalid_argument);
    stream.synchronize();
}

// Group normalization on the same kernels: a statistic a sample and group of channels. The finishes' layouts (lanes for a
// channel's row blocks, groups a block, rounds, one launch or two), the usual 32 groups and one group, packets and
// elements, a one-row sample, many samples, one sample; the plan's kernels and the epilogues'.
TEST(BatchNormKernels, GroupNormMatchesTheReference) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        checkGroup(dtype, 8, 1024, 320, 32, Act::None, stream);    // groups of 10 channels, several a block
        checkGroup(dtype, 2, 4096, 64, 32, Act::Swish, stream);    // many row blocks a sample: 32 lanes a channel
        // One group of 64 channels with many row blocks: by the rule the channels join their row blocks in a launch
        // of their own first; then the same in one launch (a block's rounds) and both forced the other way.
        checkGroup(dtype, 2, 3136, 64, 1, Act::None, stream);
        checkGroup(dtype, 2, 3136, 64, 1, Act::None, stream, 1);
        checkGroup(dtype, 8, 1024, 320, 32, Act::Relu6, stream, 2);
        checkGroup(dtype, 64, 49, 512, 32, Act::Relu6, stream);    // many samples of a few row blocks: a lane a channel
        checkGroup(dtype, 3, 500, 100, 5, Act::None, stream);      // the 16-bit types' element form (200-byte rows)
        checkGroup(dtype, 5, 1, 64, 4, Act::None, stream);         // one row a sample: a group's channels alone
        checkGroup(dtype, 300, 12, 768, 1, Act::None, stream);     // one group wider than a block's threads
        checkGroup(dtype, 400, 30, 512, 32, Act::None, stream);    // as many samples as the wave has blocks: wide slices
        checkGroup(dtype, 1, 2000, 96, 8, Act::None, stream);      // one sample: dgamma and dbeta straight from the finish
        checkGroup(dtype, 2, 1500, 44, 11, Act::None, stream, 2);  // elements, eleven groups of four, two launches
        checkGroup(dtype, 6, 40, 1280, 32, Act::None, stream);     // groups of 40: their slots add in two levels
    }
}

// A group's statistics to FP32's precision where its first channel is far from the others: groups of 256 channels and one
// of 768 (a lane a channel, rounds), and one group of many row blocks in one launch and in two.
TEST(BatchNormKernels, GroupNormStatisticsKeepFp32PrecisionWhereAChannelIsFarFromItsGroup) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    checkGroup(DataType::FP32, 2, 8, 512, 2, Act::None, stream, 0, true);
    checkGroup(DataType::FP32, 2, 6, 768, 1, Act::None, stream, 0, true);
    checkGroup(DataType::FP32, 2, 3000, 256, 1, Act::None, stream, 1, true);
    checkGroup(DataType::FP32, 2, 3000, 256, 1, Act::None, stream, 2, true);
}

// A group plan is the instance plan of its shape (the passes over the rows are the same launches) with the groups'
// width; the groups divide the channels; the launches on running statistics are batch normalization's.
TEST(BatchNormKernels, GroupNormPlanIsTheInstancePlanWithGroups) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    const BatchNormKernelPlan instance = planInstanceNormKernels(DataType::BF16, 8, 1024, 320, 0);
    const BatchNormKernelPlan group = planGroupNormKernels(DataType::BF16, 8, 1024, 320, 32, 0);
    EXPECT_EQ(instance.groupChannels, 1u);
    EXPECT_EQ(group.groupChannels, 10u);
    EXPECT_EQ(group.samples, 8u);
    EXPECT_EQ(group.slices, instance.slices);
    EXPECT_EQ(group.slicePackets, instance.slicePackets);
    EXPECT_EQ(group.rowBlocks, instance.rowBlocks);
    EXPECT_EQ(group.rowsPerBlock, instance.rowsPerBlock);
    EXPECT_EQ(group.statsBlocks, instance.statsBlocks);
    EXPECT_EQ(group.workspaceBytes, instance.workspaceBytes);
    EXPECT_EQ(planGroupNormKernels(DataType::BF16, 8, 1024, 320, 320, 0).groupChannels, 1u);  // a group a channel: instance normalization
    EXPECT_EQ(planGroupNormKernels(DataType::FP32, 8, 1024, 320, 1, 0).groupChannels, 320u);
    EXPECT_THROW((void)planGroupNormKernels(DataType::BF16, 8, 1024, 320, 0, 0), std::invalid_argument);
    EXPECT_THROW((void)planGroupNormKernels(DataType::BF16, 8, 1024, 320, 33, 0), std::invalid_argument);
    EXPECT_THROW((void)planGroupNormKernels(DataType::BF16, 8, 1024, 320, 640, 0), std::invalid_argument);
    BatchNormKernelTuning threeStages;
    threeStages.groupFinishStages = 3;
    EXPECT_THROW((void)planGroupNormKernels(DataType::BF16, 8, 1024, 320, 32, 0, true, threeStages), std::invalid_argument);

    // One sample of groups is still not batch normalization: no running statistics.
    const BatchNormKernelPlan one = planGroupNormKernels(DataType::BF16, 1, 4096, 64, 8, 0);
    Stream stream(0);
    Tensor x(gpu(), TensorDescriptor(DataType::BF16, {4096, 64}));
    Tensor y(gpu(), x.getDescriptor());
    const Tensor workspace(gpu(), TensorDescriptor(DataType::UINT8, {one.workspaceBytes}));
    Tensor channels = floats(std::vector<float>(64, 1.0f), stream);
    EXPECT_THROW(launchBatchNormForwardInference(one, x, y, channels, channels, channels, channels, 1.0e-5, workspace, stream),
                 std::invalid_argument);
    EXPECT_THROW(launchBatchNormStatistics(one, x, channels, channels, channels, channels, channels, channels, 0.1, 1.0e-5, workspace, stream),
                 std::invalid_argument);
    stream.synchronize();
}

TEST(BatchNormKernels, CoverEveryChannelCountOfTheFloatTypes) {
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        EXPECT_TRUE(batchNormKernelsCover(dtype, 1));
        EXPECT_TRUE(batchNormKernelsCover(dtype, 20));
        EXPECT_TRUE(batchNormKernelsCover(dtype, 4096));
        EXPECT_TRUE(batchNormKernelsCover(dtype, kBatchNormMaxChannels));
        EXPECT_FALSE(batchNormKernelsCover(dtype, 0));
        EXPECT_FALSE(batchNormKernelsCover(dtype, kBatchNormMaxChannels + 1));
    }
    EXPECT_FALSE(batchNormKernelsCover(DataType::FP8_E4M3, 32));
    EXPECT_FALSE(batchNormKernelsCover(DataType::INT32, 32));
}

// The form, the slices and the row blocks a plan chooses.
TEST(BatchNormKernels, PlansTheirFormAndPartition) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    const BatchNormKernelPlan c24 = planBatchNormKernels(DataType::BF16, 200704, 24, 0);
    EXPECT_EQ(c24.form, BatchNormKernelForm::Packets);
    EXPECT_EQ(c24.vec, 8u);
    EXPECT_EQ(c24.packets, 3u);
    EXPECT_EQ(c24.slices, 1u);
    EXPECT_EQ(c24.statsBlocks, c24.rowBlocks);
    EXPECT_GE(c24.rowBlocks * c24.rowsPerBlock, 200704u);
    EXPECT_LT((c24.rowBlocks - 1) * c24.rowsPerBlock, 200704u);  // no row block is empty

    const BatchNormKernelPlan c20 = planBatchNormKernels(DataType::BF16, 1000, 20, 0);
    EXPECT_EQ(c20.form, BatchNormKernelForm::Elements);
    EXPECT_EQ(c20.vec, 1u);
    EXPECT_EQ(c20.packets, 20u);

    const BatchNormKernelPlan unaligned = planBatchNormKernels(DataType::BF16, 1000, 24, 0, false);
    EXPECT_EQ(unaligned.form, BatchNormKernelForm::Elements);
    EXPECT_EQ(unaligned.packets, 24u);

    // 2304 BF16 channels: 288 packets, nine slices of 32, and fewer row blocks for the slices.
    const BatchNormKernelPlan wide = planBatchNormKernels(DataType::BF16, 3136, 2304, 0);
    EXPECT_EQ(wide.form, BatchNormKernelForm::Packets);
    EXPECT_EQ(wide.packets, 288u);
    EXPECT_EQ(wide.slices, 9u);
    EXPECT_EQ(wide.slicePackets, 32u);
    EXPECT_EQ(wide.statsBlocks, wide.rowBlocks * 9u);
    // 72 packets: three slices of 24.
    const BatchNormKernelPlan c576 = planBatchNormKernels(DataType::BF16, 12544, 576, 0);
    EXPECT_EQ(c576.slices, 3u);
    EXPECT_EQ(c576.slicePackets, 24u);

    // A small tensor (few packets a thread on any GPU): one slice of 16 to 32 packets is cut in two, a narrower one is
    // not.
    const BatchNormKernelPlan small20 = planBatchNormKernels(DataType::BF16, 64, 160, 0);
    EXPECT_EQ(small20.slices, 2u);
    EXPECT_EQ(small20.slicePackets, 10u);
    EXPECT_EQ(small20.statsBlocks, small20.rowBlocks * 2u);
    const BatchNormKernelPlan small12 = planBatchNormKernels(DataType::BF16, 64, 96, 0);
    EXPECT_EQ(small12.slices, 1u);
    EXPECT_EQ(small12.slicePackets, 12u);
    const BatchNormKernelPlan small64 = planBatchNormKernels(DataType::BF16, 64, 512, 0);
    EXPECT_EQ(small64.slices, 2u);
    EXPECT_EQ(small64.slicePackets, 32u);

    // As many samples as a wave has blocks (4096 are, on any GPU): wider slices, a power of two of packets that gives
    // a thread up to 16 of a sample's rows, to all a block's threads.
    const BatchNormKernelPlan many30 = planInstanceNormKernels(DataType::BF16, 4096, 30, 1024, 0);  // 128 packets
    EXPECT_EQ(many30.slices, 1u);
    EXPECT_EQ(many30.slicePackets, 128u);
    EXPECT_EQ(many30.rowBlocks, 1u);
    const BatchNormKernelPlan many61 = planInstanceNormKernels(DataType::BF16, 4096, 61, 2048, 0);  // 256 packets, 128 a slice
    EXPECT_EQ(many61.slices, 2u);
    EXPECT_EQ(many61.slicePackets, 128u);
    const BatchNormKernelPlan many122 = planInstanceNormKernels(DataType::BF16, 4096, 122, 1024, 0);  // 64 a slice
    EXPECT_EQ(many122.slices, 2u);
    EXPECT_EQ(many122.slicePackets, 64u);
    const BatchNormKernelPlan many244 = planInstanceNormKernels(DataType::BF16, 4096, 244, 1024, 0);  // 16 rows a thread at 32
    EXPECT_EQ(many244.slices, 4u);
    EXPECT_EQ(many244.slicePackets, 32u);
    const BatchNormKernelPlan many15 = planInstanceNormKernels(DataType::FP32, 4096, 15, 1024, 0);  // 256 packets: a thread a column
    EXPECT_EQ(many15.slices, 1u);
    EXPECT_EQ(many15.slicePackets, 256u);
    const BatchNormKernelPlan many96 = planInstanceNormKernels(DataType::BF16, 4096, 7, 768, 0);  // 96 packets: two lanes, 64 threads idle
    EXPECT_EQ(many96.slices, 1u);
    EXPECT_EQ(many96.slicePackets, 96u);
    // Two samples of the same rows fit the wave: slices of 32.
    const BatchNormKernelPlan two30 = planInstanceNormKernels(DataType::BF16, 2, 30, 1024, 0);
    EXPECT_EQ(two30.slices, 4u);
    EXPECT_EQ(two30.slicePackets, 32u);
    // Fewer samples than the wave's blocks keep slices of 32 though those are more blocks than the wave (64 slices
    // a sample here).
    const BatchNormKernelPlan eight30 = planInstanceNormKernels(DataType::BF16, 8, 30, 16384, 0);
    EXPECT_EQ(eight30.slices, 64u);
    EXPECT_EQ(eight30.slicePackets, 32u);

    EXPECT_THROW((void)planBatchNormKernels(DataType::BF16, 0, 24, 0), std::invalid_argument);
    EXPECT_THROW((void)planBatchNormKernels(DataType::BF16, 100, 0, 0), std::invalid_argument);
}

// Shapes that leave a statistics block's threads idle (24 channels: 3 packets, 85 rows a step), give blocks few rows,
// take one row a step (256 packets), or are one row (variance 0); alone and with ReLU and ReLU6 epilogues; FP16, BF16
// and FP32.
TEST(BatchNormKernels, MatchTheReferenceForEveryActivationAndType) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    // The packet form: one slice (24 to 256 channels), several (576, 2048 and 4608 16-bit channels), one row.
    const std::vector<std::pair<uint64_t, uint64_t>> shapes16 = {{1000, 24}, {777, 64}, {3000, 144}, {129, 256},
                                                                 {300, 576}, {70, 2048}, {9, 4608}, {1, 16}};
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        for (const auto& [rows, channels16] : shapes16) {
            const uint64_t channels = dtype == DataType::FP32 ? channels16 / 2 : channels16;
            for (const Act act : {Act::None, Act::Relu, Act::Relu6})
                checkShape(dtype, rows, channels, act, stream);
        }
    }
}

// The element form: channel counts no packet of any of the types takes (1, 3, 21, 1001, one slice and many), and a
// packet shape planned as elements (what a tensor not on a 16-byte boundary gets).
TEST(BatchNormKernels, ElementFormMatchesTheReference) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    const std::vector<std::pair<uint64_t, uint64_t>> shapes = {{2000, 1}, {1000, 3}, {777, 21}, {60, 1001}, {1, 5}};
    for (const DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        for (const auto& [rows, channels] : shapes) {
            EXPECT_EQ(planBatchNormKernels(dtype, rows, channels, 0).form, BatchNormKernelForm::Elements);
            for (const Act act : {Act::None, Act::Relu6})
                checkShape(dtype, rows, channels, act, stream);
        }
        checkShape(dtype, 500, 64, Act::Relu6, stream, false);
    }
}

// The statistics merge over many blocks: MobileNetV2's expand shape at batch 4, BF16.
TEST(BatchNormKernels, MatchTheReferenceAtABlockShape) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    checkShape(DataType::BF16, 4 * 56 * 56, 144, Act::Relu6, stream);
    checkShape(DataType::BF16, 4 * 56 * 56, 144, Act::None, stream);
}

// An epilogue is any pointwise expression of z: a smooth one (swish, whose derivative reads z), and z itself, which
// compiles the same kernels with nothing after the normalization. Both forms.
TEST(BatchNormKernels, EpilogueIsAnExpression) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    for (const Act act : {Act::Swish, Act::Identity}) {
        checkShape(DataType::BF16, 3000, 144, act, stream);
        checkShape(DataType::FP32, 777, 21, act, stream);  // the element form
    }
    checkShape(DataType::FP16, 300, 576, Act::Swish, stream);
}

// The kernels with an epilogue: BatchNormKernels.cuh's at the element type and packet width, with the epilogue's text as
// their EPILOGUE. No GPU needed.
TEST(BatchNormKernels, EpilogueKernelSourceNamesItsBodyAndRefusesOperands) {
    const Expression z = Expression::input(kDirectConv1dEpilogueInput);
    const DirectConv1d::Epilogue relu = directConv1dKernelEpilogue(z.relu(), DirectConv1dBias{0.0});
    const std::string apply = batchNormEpilogueKernelSource(relu, DataType::BF16, BatchNormKernelForm::Packets, BatchNormEpilogueKernel::Apply);
    EXPECT_NE(apply.find("thor_batchnorm_apply("), std::string::npos);
    EXPECT_NE(apply.find("using T = __nv_bfloat16;"), std::string::npos);
    EXPECT_NE(apply.find("constexpr int VEC = 8;"), std::string::npos);
    EXPECT_NE(apply.find("using EPILOGUE = Epilogue;"), std::string::npos);
    EXPECT_LT(apply.find("struct Epilogue {"), apply.find("using EPILOGUE = Epilogue;"));
    EXPECT_EQ(apply.find('{' + std::string("acc}")), std::string::npos);
    EXPECT_EQ(apply.find('{' + std::string("j}")), std::string::npos);
    const std::string sums =
        batchNormEpilogueKernelSource(relu, DataType::FP32, BatchNormKernelForm::Packets, BatchNormEpilogueKernel::BackwardSums);
    EXPECT_NE(sums.find("using T = float;"), std::string::npos);
    EXPECT_NE(sums.find("constexpr int VEC = 4;"), std::string::npos);
    const std::string elements =
        batchNormEpilogueKernelSource(relu, DataType::FP16, BatchNormKernelForm::Elements, BatchNormEpilogueKernel::BackwardApply);
    EXPECT_NE(elements.find("using T = __half;"), std::string::npos);
    EXPECT_NE(elements.find("constexpr int VEC = 1;"), std::string::npos);
    EXPECT_EQ(batchNormEpilogueKernelName(BatchNormEpilogueKernel::BackwardSums), "thor_batchnorm_backward_sums");

    // z itself: nothing after the normalization, and a derivative of one.
    const DirectConv1d::Epilogue identity = directConv1dKernelEpilogue(z, DirectConv1dBias{0.0});
    const std::string plain =
        batchNormEpilogueKernelSource(identity, DataType::FP32, BatchNormKernelForm::Packets, BatchNormEpilogueKernel::BackwardSums);
    EXPECT_NE(plain.find("return acc;"), std::string::npos);
    EXPECT_NE(plain.find("return 1.0f;"), std::string::npos);

    // An epilogue with a per-channel operand (a convolution's bias) is not a batch normalization's.
    const DirectConv1d::Epilogue withBias = directConv1dKernelEpilogue(z.relu(), DirectConv1dBias{DataType::FP32});
    EXPECT_THROW((void)batchNormEpilogueKernelSource(withBias, DataType::BF16, BatchNormKernelForm::Packets, BatchNormEpilogueKernel::Apply),
                 std::invalid_argument);
    EXPECT_THROW((void)batchNormEpilogueKernelSource(relu, DataType::INT32, BatchNormKernelForm::Packets, BatchNormEpilogueKernel::Apply),
                 std::invalid_argument);
}

// Epilogue kernels run plans of their own type, form and GPU, and the backward only where it was compiled.
TEST(BatchNormKernels, EpilogueKernelsCheckThePlan) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    const uint64_t rows = 500, channels = 64;
    const BatchNormKernelPlan packets = planBatchNormKernels(DataType::BF16, rows, channels, 0);
    const BatchNormKernelPlan elements = planBatchNormKernels(DataType::BF16, rows, channels, 0, false);
    const BatchNormKernelPlan fp16 = planBatchNormKernels(DataType::FP16, rows, channels, 0);
    const BatchNormEpilogueKernels forwardOnly(expressionOf(Act::Relu), DataType::BF16, BatchNormKernelForm::Packets, 0, false);
    EXPECT_FALSE(forwardOnly.hasBackward());
    EXPECT_NE(forwardOnly.applyKernel().function, nullptr);
    Tensor hostX(cpu(), TensorDescriptor(DataType::BF16, {rows, channels}));
    for (uint64_t i = 0; i < rows * channels; ++i)
        writeFromFloat(hostX, DataType::BF16, i, static_cast<float>(static_cast<int>((i * 37) % 29) - 14) / 7.0f);
    const Tensor x = toDevice(hostX, stream), dy = toDevice(hostX, stream);
    Tensor y(gpu(), hostX.getDescriptor()), dx(gpu(), hostX.getDescriptor());
    const Tensor gamma = floats(std::vector<float>(channels, 1.0f), stream), beta = floats(std::vector<float>(channels, 0.0f), stream);
    Tensor runMean = floats(std::vector<float>(channels, 0.0f), stream), runVar = floats(std::vector<float>(channels, 1.0f), stream);
    Tensor saveMean = floats(std::vector<float>(channels, 0.0f), stream), saveInvStd = floats(std::vector<float>(channels, 0.0f), stream);
    Tensor dGamma = floats(std::vector<float>(channels, 0.0f), stream), dBeta = floats(std::vector<float>(channels, 0.0f), stream);
    const Tensor workspace(gpu(), TensorDescriptor(DataType::UINT8, {std::max(packets.workspaceBytes, elements.workspaceBytes)}));
    EXPECT_NO_THROW(forwardOnly.forwardTraining(packets, x, y, gamma, beta, runMean, runVar, saveMean, saveInvStd, 0.1, 1.0e-5, workspace, stream));
    EXPECT_THROW(forwardOnly.backward(packets, x, dy, dx, gamma, beta, saveMean, saveInvStd, dGamma, dBeta, workspace, stream),
                 std::runtime_error);
    EXPECT_THROW(forwardOnly.forwardTraining(elements, x, y, gamma, beta, runMean, runVar, saveMean, saveInvStd, 0.1, 1.0e-5, workspace, stream),
                 std::invalid_argument);
    EXPECT_THROW(forwardOnly.forwardInference(fp16, x, y, gamma, beta, runMean, runVar, 1.0e-5, workspace, stream), std::invalid_argument);
    stream.synchronize();
}

// The plan's tuning (the benchmark's sweep): narrower slices of the channels, other block counts and the apply passes in
// order give the same values.
TEST(BatchNormKernels, TunedPartitionsMatchTheReference) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    for (const uint32_t slicePackets : {1u, 2u, 5u, 32u}) {
        for (const uint32_t perSm : {1u, 4u}) {
            for (const bool inOrder : {false, true}) {
                BatchNormKernelTuning tuning;
                tuning.slicePackets = slicePackets;
                tuning.blocksPerMultiprocessor = perSm;
                tuning.applyInOrder = inOrder;
                SCOPED_TRACE("slices of " + std::to_string(slicePackets) + " packets, " + std::to_string(perSm) + " blocks an SM" +
                             (inOrder ? ", in order" : ""));
                checkShape(DataType::BF16, 3000, 144, Act::Relu6, stream, true, tuning);
                checkShape(DataType::FP32, 700, 20, Act::None, stream, true, tuning);
                checkShape(DataType::FP16, 900, 20, Act::Relu, stream, true, tuning);  // the element form
            }
        }
    }
    BatchNormKernelTuning narrow;
    narrow.slicePackets = 1;
    const BatchNormKernelPlan plan = planBatchNormKernels(DataType::BF16, 3136, 160, 0, true, narrow);
    EXPECT_EQ(plan.slices, 20u);
    EXPECT_EQ(plan.slicePackets, 1u);
    EXPECT_EQ(plan.statsBlocks, plan.rowBlocks * 20u);
    BatchNormKernelTuning tooWide;
    tooWide.slicePackets = 33;
    EXPECT_THROW((void)planBatchNormKernels(DataType::BF16, 3136, 160, 0, true, tooWide), std::invalid_argument);
}

// Every sum is in a fixed order: two runs of one plan give the same bits (statistics, outputs and gradients), with the
// plan's kernels and with an epilogue's.
TEST(BatchNormKernels, RunsAreTheSameBitsRunToRun) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    for (const auto& [rows, channels, act] : std::vector<std::tuple<uint64_t, uint64_t, Act>>{
             {5000, 144, Act::Relu6}, {5000, 144, Act::None}, {600, 2304, Act::None}, {3000, 20, Act::Relu6}}) {
        SCOPED_TRACE("channels " + std::to_string(channels) + " activation " + nameOf(act));
        Tensor hostX(cpu(), TensorDescriptor(DataType::BF16, {rows, channels})), hostDy(cpu(), TensorDescriptor(DataType::BF16, {rows, channels}));
        for (uint64_t i = 0; i < rows * channels; ++i) {
            writeFromFloat(hostX, DataType::BF16, i, static_cast<float>(static_cast<int>((i * 37) % 29) - 14) / 7.0f + 0.5f);
            writeFromFloat(hostDy, DataType::BF16, i, static_cast<float>(static_cast<int>((i * 13) % 17) - 8) / 8.0f);
        }
        const Tensor x = toDevice(hostX, stream), dy = toDevice(hostDy, stream);
        const Tensor gamma = floats(std::vector<float>(channels, 1.25f), stream), beta = floats(std::vector<float>(channels, 0.5f), stream);
        const BatchNormKernelPlan plan = planBatchNormKernels(DataType::BF16, rows, channels, 0);
        const Tensor workspace(gpu(), TensorDescriptor(DataType::UINT8, {plan.workspaceBytes}));
        keepKernels(plan);
        const Kernels kernels(act, plan);
        std::vector<std::vector<uint8_t>> runs;
        for (int run = 0; run < 2; ++run) {
            Tensor y(gpu(), hostX.getDescriptor()), dx(gpu(), hostX.getDescriptor());
            Tensor runMean = floats(std::vector<float>(channels, 0.0f), stream), runVar = floats(std::vector<float>(channels, 1.0f), stream);
            Tensor saveMean = floats(std::vector<float>(channels, 0.0f), stream), saveInvStd = floats(std::vector<float>(channels, 0.0f), stream);
            Tensor dGamma = floats(std::vector<float>(channels, 0.0f), stream), dBeta = floats(std::vector<float>(channels, 0.0f), stream);
            kernels.forwardTraining(x, y, gamma, beta, runMean, runVar, saveMean, saveInvStd, 0.1, 1.0e-5, workspace, stream);
            kernels.backward(x, dy, dx, gamma, beta, saveMean, saveInvStd, dGamma, dBeta, workspace, stream);
            std::vector<uint8_t> bits;
            for (const Tensor* t : {&y, &dx, &saveMean, &saveInvStd, &runMean, &runVar, &dGamma, &dBeta}) {
                const Tensor host = toHost(*t, stream);
                const uint8_t* p = static_cast<const uint8_t*>(host.getMemPtr());
                bits.insert(bits.end(), p, p + host.getArraySizeInBytes());
            }
            runs.push_back(std::move(bits));
        }
        EXPECT_TRUE(runs[0] == runs[1]);
    }
}

namespace {

void backwardWithoutDx(Act act, Stream& stream) {
    SCOPED_TRACE(std::string("activation ") + nameOf(act));
    const uint64_t rows = 3000, channels = 64;
    Tensor hostX(cpu(), TensorDescriptor(DataType::FP16, {rows, channels})), hostDy(cpu(), TensorDescriptor(DataType::FP16, {rows, channels}));
    for (uint64_t i = 0; i < rows * channels; ++i) {
        writeFromFloat(hostX, DataType::FP16, i, static_cast<float>(static_cast<int>((i * 31) % 23) - 11) / 5.0f);
        writeFromFloat(hostDy, DataType::FP16, i, static_cast<float>(static_cast<int>((i * 17) % 19) - 9) / 16.0f);
    }
    const Tensor x = toDevice(hostX, stream), dy = toDevice(hostDy, stream);
    Tensor y(gpu(), hostX.getDescriptor()), dx(gpu(), hostX.getDescriptor());
    const Tensor gamma = floats(std::vector<float>(channels, 0.75f), stream), beta = floats(std::vector<float>(channels, 0.25f), stream);
    Tensor runMean = floats(std::vector<float>(channels, 0.0f), stream), runVar = floats(std::vector<float>(channels, 1.0f), stream);
    Tensor saveMean = floats(std::vector<float>(channels, 0.0f), stream), saveInvStd = floats(std::vector<float>(channels, 0.0f), stream);
    const BatchNormKernelPlan plan = planBatchNormKernels(DataType::FP16, rows, channels, 0);
    const Tensor workspace(gpu(), TensorDescriptor(DataType::UINT8, {plan.workspaceBytes}));
    keepKernels(plan);
    const Kernels kernels(act, plan);
    kernels.forwardTraining(x, y, gamma, beta, runMean, runVar, saveMean, saveInvStd, 0.1, 1.0e-5, workspace, stream);
    std::vector<std::vector<float>> gradients;
    for (const bool withDx : {true, false}) {
        Tensor dGamma = floats(std::vector<float>(channels, -1.0f), stream), dBeta = floats(std::vector<float>(channels, -1.0f), stream);
        kernels.backward(x, dy, withDx ? std::optional<Tensor>(dx) : std::nullopt, gamma, beta, saveMean, saveInvStd, dGamma, dBeta, workspace,
                         stream);
        for (const Tensor* t : {&dGamma, &dBeta}) {
            const Tensor host = toHost(*t, stream);
            gradients.emplace_back(host.getMemPtr<float>(), host.getMemPtr<float>() + channels);
        }
    }
    EXPECT_TRUE(gradients[0] == gradients[2]) << "dscale differs without a dx";
    EXPECT_TRUE(gradients[1] == gradients[3]) << "dbias differs without a dx";
    bool anyNonzero = false;
    for (const float v : gradients[2])
        anyNonzero = anyNonzero || (v != 0.0f && v != -1.0f);
    EXPECT_TRUE(anyNonzero) << "dscale was not written";
}

}  // namespace

// Without a dx the backward is its sums and its finish: the same dscale and dbias, bit for bit, and nothing else
// written. With the plan's kernels and with an epilogue's.
TEST(BatchNormKernels, BackwardWithoutDxWritesTheSameParameterGradients) {
    if (!hasCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    for (const Act act : {Act::None, Act::Relu})
        backwardWithoutDx(act, stream);
}
