#include "Utilities/Expression/StampedEquation.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/CudnnFrontendPlan.h"
#include "Utilities/TensorOperations/DeepLearning/LayerNormForward.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cmath>
#include <memory>
#include <string>
#include <vector>

using namespace ThorImplementation;

// The Expression LayerNorm stage (StampedLayerNorm) runs its forward on Thor's kernel, every width: no cuDNN; dense,
// every row; packed, the active rows only; a training forward's statistics in the state the backward reads.

namespace {

bool gpuAvailable() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

const TensorPlacement kGpu(TensorPlacement::MemDevices::GPU, 0);
const TensorPlacement kCpu(TensorPlacement::MemDevices::CPU);

Tensor toGpu(const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor host(kCpu, TensorDescriptor(DataType::FP32, dims));
    for (size_t i = 0; i < values.size(); ++i)
        host.getMemPtr<float>()[i] = values[i];
    Tensor device(kGpu, host.getDescriptor());
    device.copyFromAsync(host, stream);
    return device;
}

std::vector<float> readFloats(const Tensor& device, Stream& stream) {
    Tensor host(kCpu, device.getDescriptor());
    host.copyFromAsync(device, stream);
    stream.synchronize();
    return std::vector<float>(host.getMemPtr<float>(), host.getMemPtr<float>() + host.getTotalNumElements());
}

std::shared_ptr<CompiledLayerNorm> compiledLayerNorm(uint64_t hidden, uint64_t capacity, uint64_t batch) {
    auto c = std::make_shared<CompiledLayerNorm>();
    c->normalized_feature_count = hidden;
    c->packed_row_capacity = capacity;
    c->ragged_batch_size = batch;
    c->epsilon = 1.0e-5;
    c->input_dtype = DataType::FP32;
    c->scale_dtype = DataType::FP32;
    c->bias_dtype = DataType::FP32;
    c->output_dtype = DataType::FP32;
    c->compute_dtype = DataType::FP32;
    c->debug_name = "layer_norm_thor_kernel_stage";
    return c;
}

struct Rows {
    std::vector<float> x, gamma, beta;
};

Rows rowsOf(uint64_t rows, uint64_t hidden) {
    Rows r;
    for (uint64_t i = 0; i < rows * hidden; ++i)
        r.x.push_back(0.25f * static_cast<float>(static_cast<int>((i * 7) % 19) - 9) + 0.5f * static_cast<float>(i / hidden % 3));
    for (uint64_t c = 0; c < hidden; ++c) {
        r.gamma.push_back(0.75f + 0.125f * static_cast<float>(c % 5));
        r.beta.push_back(-0.2f + 0.05f * static_cast<float>(c % 3));
    }
    return r;
}

// Row r's normalized values, its mean and 1 / sqrt(variance + epsilon), in double precision.
void reference(const Rows& r, uint64_t row, uint64_t hidden, std::vector<double>& y, double& mean, double& invStd) {
    mean = 0.0;
    for (uint64_t c = 0; c < hidden; ++c)
        mean += r.x[row * hidden + c];
    mean /= static_cast<double>(hidden);
    double variance = 0.0;
    for (uint64_t c = 0; c < hidden; ++c)
        variance += (r.x[row * hidden + c] - mean) * (r.x[row * hidden + c] - mean);
    variance /= static_cast<double>(hidden);
    invStd = 1.0 / std::sqrt(variance + 1.0e-5);
    y.assign(hidden, 0.0);
    for (uint64_t c = 0; c < hidden; ++c)
        y[c] = (r.x[row * hidden + c] - mean) * invStd * r.gamma[c] + r.beta[c];
}

}  // namespace

TEST(LayerNormThorKernelStage, DenseForwardRunsOnTheKernelInInferenceAndTraining) {
    if (!gpuAvailable()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    constexpr uint64_t kRows = 37, kHidden = 96;
    const Rows r = rowsOf(kRows, kHidden);
    Tensor x = toGpu({kRows, kHidden}, r.x, stream);
    Tensor gamma = toGpu({kHidden}, r.gamma, stream);
    Tensor beta = toGpu({kHidden}, r.beta, stream);
    Tensor y(kGpu, TensorDescriptor(DataType::FP32, {kRows, kHidden}));

    auto state = std::make_shared<LayerNormForwardState>();
    const uint64_t cudnnPreparations = cudnnFrontendExecutablePreparationCountForTests();
    StampedLayerNorm stage(compiledLayerNorm(kHidden, 0, 0), x, gamma, beta, y, stream, std::nullopt, state);
    EXPECT_EQ(stage.kernelForm(), LayerNormForwardKernelForm::RowPackets);
    EXPECT_EQ(cudnnFrontendExecutablePreparationCountForTests(), cudnnPreparations) << "the stage prepares no cuDNN plan";

    for (const bool training : {false, true}) {
        SCOPED_TRACE(training ? "training" : "inference");
        if (training)
            stage.retainForwardStateForBackward();
        y.fill(1.0e30, stream);
        stage.runOn(stream);
        const std::vector<float> got = readFloats(y, stream);
        EXPECT_EQ(state->has_valid_state, training);
        std::vector<float> mean, invStd;
        if (training) {
            mean = readFloats(state->mean, stream);
            invStd = readFloats(state->inv_variance, stream);
        }
        for (uint64_t row = 0; row < kRows; ++row) {
            std::vector<double> expected;
            double rowMean = 0.0, rowInvStd = 0.0;
            reference(r, row, kHidden, expected, rowMean, rowInvStd);
            for (uint64_t c = 0; c < kHidden; ++c)
                ASSERT_NEAR(got[row * kHidden + c], expected[c], 2.0e-5 * std::max(1.0, std::fabs(expected[c]))) << "row " << row << " feature " << c;
            if (training) {
                EXPECT_NEAR(mean[row], rowMean, 1.0e-5);
                EXPECT_NEAR(invStd[row], rowInvStd, 1.0e-5 * rowInvStd);
            }
        }
    }
}

// Packed rows: the kernel runs the active rows only and leaves every other row as it was; a training forward records exactly those rows for the packed backward's check.
// AdaptiveLayerNorm's stages: a row of scale and bias a sample, forward and backward, against double precision.
TEST(LayerNormThorKernelStage, ScaleAndBiasOfEachSampleForwardAndBackward) {
    if (!gpuAvailable()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    constexpr uint64_t kSamples = 5, kRowsPerSample = 7, kRows = kSamples * kRowsPerSample;
    for (const uint64_t hidden : {96u, 33u}) {  // whole vectors, single values
        SCOPED_TRACE(std::to_string(hidden) + " features");
        const Rows r = rowsOf(kRows, hidden);
        std::vector<float> gammas, betas, dys;
        for (uint64_t i = 0; i < kSamples * hidden; ++i) {
            gammas.push_back(0.75f + 0.0625f * static_cast<float>(i % 7) + 0.25f * static_cast<float>(i / hidden));
            betas.push_back(-0.5f + 0.125f * static_cast<float>(i % 5) - 0.25f * static_cast<float>(i / hidden));
        }
        for (uint64_t i = 0; i < kRows * hidden; ++i) dys.push_back(0.125f * static_cast<float>(static_cast<int>(i * 11 % 17) - 8));
        const std::vector<uint64_t> affine_dims = {kSamples, hidden};
        Tensor x = toGpu({kRows, hidden}, r.x, stream), gamma = toGpu(affine_dims, gammas, stream), beta = toGpu(affine_dims, betas, stream);
        Tensor dy = toGpu({kRows, hidden}, dys, stream);
        Tensor y(kGpu, dy.getDescriptor()), dx(kGpu, dy.getDescriptor()), dgamma(kGpu, gamma.getDescriptor()), dbeta(kGpu, beta.getDescriptor());

        const auto forward = std::make_shared<StampedLayerNorm>(compiledLayerNorm(hidden, 0, 0), x, gamma, beta, y, stream);
        auto compiled = std::make_shared<CompiledLayerNormBackward>();
        compiled->normalized_feature_count = hidden;
        compiled->input_dtype = compiled->dy_dtype = compiled->dx_dtype = DataType::FP32;
        compiled->produces_dx = compiled->produces_dscale = compiled->produces_dbias = true;
        StampedLayerNormBackward backward(compiled, x, gamma, dy, dx, dgamma, dbeta, stream);
        ASSERT_TRUE(backward.tryLinkForwardStateFrom(forward));
        forward->runOn(stream);
        backward.runOn(stream);

        const std::vector<float> got_y = readFloats(y, stream), got_dx = readFloats(dx, stream), got_dgamma = readFloats(dgamma, stream), got_dbeta = readFloats(dbeta, stream);
        for (uint64_t sample = 0; sample < kSamples; ++sample) {
            Rows of_sample = r;
            of_sample.gamma.assign(gammas.begin() + sample * hidden, gammas.begin() + (sample + 1) * hidden);
            of_sample.beta.assign(betas.begin() + sample * hidden, betas.begin() + (sample + 1) * hidden);
            std::vector<double> want_dgamma(hidden, 0.0), want_dbeta(hidden, 0.0);
            for (uint64_t row = sample * kRowsPerSample; row < (sample + 1) * kRowsPerSample; ++row) {
                std::vector<double> want_y;
                double mean = 0.0, inv_std = 0.0;
                reference(of_sample, row, hidden, want_y, mean, inv_std);
                double sum_q = 0.0, sum_qz = 0.0;
                const auto z = [&](uint64_t c) { return (r.x[row * hidden + c] - mean) * inv_std; };
                const auto q = [&](uint64_t c) { return static_cast<double>(dys[row * hidden + c]) * of_sample.gamma[c]; };
                for (uint64_t c = 0; c < hidden; ++c) {
                    sum_q += q(c);
                    sum_qz += q(c) * z(c);
                    want_dgamma[c] += dys[row * hidden + c] * z(c);
                    want_dbeta[c] += dys[row * hidden + c];
                }
                for (uint64_t c = 0; c < hidden; ++c) {
                    const double want_dx = inv_std * (q(c) - (sum_q + z(c) * sum_qz) / static_cast<double>(hidden));
                    ASSERT_NEAR(got_y[row * hidden + c], want_y[c], 2.0e-5 * std::max(1.0, std::fabs(want_y[c]))) << "y, row " << row << " feature " << c;
                    ASSERT_NEAR(got_dx[row * hidden + c], want_dx, 2.0e-5 * std::max(1.0, std::fabs(want_dx))) << "dX, row " << row << " feature " << c;
                }
            }
            for (uint64_t c = 0; c < hidden; ++c) {
                ASSERT_NEAR(got_dgamma[sample * hidden + c], want_dgamma[c], 1.0e-4 * std::max(1.0, std::fabs(want_dgamma[c]))) << "dScale, sample " << sample << " feature " << c;
                ASSERT_NEAR(got_dbeta[sample * hidden + c], want_dbeta[c], 1.0e-4 * std::max(1.0, std::fabs(want_dbeta[c]))) << "dBias, sample " << sample << " feature " << c;
            }
        }
    }
}

TEST(LayerNormThorKernelStage, PackedForwardRunsOnTheActiveRowsOnly) {
    if (!gpuAvailable()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    constexpr uint64_t kCapacity = 16, kBatch = 2, kHidden = 8;
    constexpr float kSentinel = 32123.0f;
    const Rows r = rowsOf(kCapacity, kHidden);
    Tensor x = toGpu({kCapacity, kHidden}, r.x, stream);
    Tensor gamma = toGpu({kHidden}, r.gamma, stream);
    Tensor beta = toGpu({kHidden}, r.beta, stream);
    Tensor y(kGpu, TensorDescriptor(DataType::FP32, {kCapacity, kHidden}));
    Tensor carrier(kGpu, TensorDescriptor(DataType::UINT32, {kBatch + 1}));

    auto state = std::make_shared<LayerNormForwardState>();
    StampedLayerNorm stage(compiledLayerNorm(kHidden, kCapacity, kBatch), x, gamma, beta, y, stream, carrier, state);
    EXPECT_EQ(stage.kernelForm(), LayerNormForwardKernelForm::RowPackets);
    stage.retainForwardStateForBackward();

    for (const uint64_t active : {7ULL, 0ULL, 16ULL, 3ULL}) {
        SCOPED_TRACE("active=" + std::to_string(active));
        RowPartitionRuntime(carrier, RowPartitionDescriptor(kBatch, kCapacity, DataType::UINT32)).setHostOffsets({0, active / 2, active});
        y.fill(kSentinel, stream);
        stage.runOn(stream);
        const std::vector<float> got = readFloats(y, stream);
        ASSERT_TRUE(state->has_valid_state);
        EXPECT_EQ(state->packed_active_rows, active);
        EXPECT_EQ(state->packed_selected_rows, active);
        const std::vector<float> mean = readFloats(state->mean, stream);
        for (uint64_t row = 0; row < kCapacity; ++row) {
            if (row >= active) {
                for (uint64_t c = 0; c < kHidden; ++c)
                    ASSERT_EQ(got[row * kHidden + c], kSentinel) << "inactive row " << row << " was written";
                continue;
            }
            std::vector<double> expected;
            double rowMean = 0.0, rowInvStd = 0.0;
            reference(r, row, kHidden, expected, rowMean, rowInvStd);
            for (uint64_t c = 0; c < kHidden; ++c)
                ASSERT_NEAR(got[row * kHidden + c], expected[c], 2.0e-5 * std::max(1.0, std::fabs(expected[c]))) << "row " << row;
            EXPECT_NEAR(mean[row], rowMean, 1.0e-5);
        }
    }
}

// Rows that are not whole 16-byte packets run one value at a time, still on Thor's kernel and with no cuDNN plan.
TEST(LayerNormThorKernelStage, RowsOfAnyWidthRunOnTheKernel) {
    if (!gpuAvailable()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    constexpr uint64_t kRows = 4, kHidden = 6;  // 24-byte rows
    const Rows r = rowsOf(kRows, kHidden);
    Tensor x = toGpu({kRows, kHidden}, r.x, stream);
    Tensor gamma = toGpu({kHidden}, r.gamma, stream);
    Tensor beta = toGpu({kHidden}, r.beta, stream);
    Tensor y(kGpu, TensorDescriptor(DataType::FP32, {kRows, kHidden}));
    const uint64_t cudnnPreparations = cudnnFrontendExecutablePreparationCountForTests();
    StampedLayerNorm stage(compiledLayerNorm(kHidden, 0, 0), x, gamma, beta, y, stream);
    EXPECT_EQ(stage.kernelForm(), LayerNormForwardKernelForm::WarpElements);
    EXPECT_EQ(cudnnFrontendExecutablePreparationCountForTests(), cudnnPreparations);
    stage.runOn(stream);
    const std::vector<float> got = readFloats(y, stream);
    for (uint64_t row = 0; row < kRows; ++row) {
        std::vector<double> expected;
        double rowMean = 0.0, rowInvStd = 0.0;
        reference(r, row, kHidden, expected, rowMean, rowInvStd);
        for (uint64_t c = 0; c < kHidden; ++c)
            EXPECT_NEAR(got[row * kHidden + c], expected[c], 2.0e-5 * std::max(1.0, std::fabs(expected[c])));
    }
}
