// A ragged FullyConnected whose GEMMs run block-scaled FP8 (FullyConnected::Builder::fp8BlockScaling over packed ragged
// rows): each GEMM is one bucketed GEMM over the rows of the bucket its active rows select, its operands' FP8 copies
// stored over the rows of that bucket (Fp8BlockLowering.h, Fp8BlockStoreStage.h). Held against the same layer with plain
// GEMMs, from the same weights, on the same batches, and with every inactive input value NaN: an inactive row that
// reached a GEMM (the weight gradient sums over the rows) would make its results NaN.

#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/RaggedCustomLoss.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/RaggedFullyConnected.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include <cuda_runtime.h>
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace Thor;
namespace Impl = ThorImplementation;

namespace {

constexpr uint32_t kBatch = 8;
constexpr uint64_t kMaxValuesPerRow = 24;  // a capacity of 192 rows: buckets 8, 16, 32, 64, 128 and 192
constexpr uint64_t kIn = 64;
constexpr uint64_t kOut = 32;

bool gpuRunsFp8BlockScales() {
    int count = 0;
    cudaDeviceProp prop;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0 && cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.major >= 10;
}

// Each step's row lengths: 5 active rows (the smallest bucket), 70 (a bucket of 128) and every row (the whole capacity).
std::vector<std::vector<uint64_t>> stepLengths() {
    return {{0, 2, 0, 1, 0, 2, 0, 0}, {9, 7, 12, 3, 10, 8, 11, 10}, std::vector<uint64_t>(kBatch, kMaxValuesPerRow)};
}

std::vector<uint64_t> offsetsOf(const std::vector<uint64_t>& lengths) {
    std::vector<uint64_t> offsets(lengths.size() + 1, 0);
    for (size_t r = 0; r < lengths.size(); ++r) offsets[r + 1] = offsets[r] + lengths[r];
    return offsets;
}

float featureValue(uint64_t token, uint64_t feature) {
    return 0.6f * std::sin(0.37f * static_cast<float>(token * kIn + feature) + 1.3f) *
           (0.25f + static_cast<float>((token * 5 + feature) % 7) / 4.0f);
}

float labelValue(uint64_t token, uint64_t feature) { return 0.3f * std::cos(0.23f * static_cast<float>(token * kOut + feature)); }

Batch makeBatch(const RaggedTensor& tokens, const std::vector<uint64_t>& lengths) {
    const Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    const auto descriptor = tokens.getDescriptorForPlacement(kBatch);
    const std::vector<uint64_t> offsets = offsetsOf(lengths);
    Impl::Tensor values(cpu, descriptor.getValuesDescriptor());
    Impl::Tensor boundaries(cpu, descriptor.getOffsetsDescriptor());
    // Inactive rows are NaN: nothing may read them.
    for (uint64_t t = 0; t < kBatch * kMaxValuesPerRow; ++t)
        for (uint64_t c = 0; c < kIn; ++c)
            values.getMemPtr<float>()[t * kIn + c] = t < offsets.back() ? featureValue(t, c) : std::numeric_limits<float>::quiet_NaN();
    for (uint32_t i = 0; i <= kBatch; ++i) boundaries.getMemPtr<uint64_t>()[i] = offsets[i];
    Impl::RowPartitionRuntime runtime(boundaries, descriptor.getRowPartition());
    runtime.setHostOffsets(offsets);
    Impl::Tensor targets(cpu, Impl::TensorDescriptor(Impl::DataType::FP32, {kBatch * kMaxValuesPerRow, kOut}));
    for (uint64_t t = 0; t < kBatch * kMaxValuesPerRow; ++t)
        for (uint64_t c = 0; c < kOut; ++c) targets.getMemPtr<float>()[t * kOut + c] = labelValue(t, c);
    Batch batch;
    batch.insert("tokens", Impl::RaggedTensor(values, runtime));
    batch.insert("labels", Impl::RaggedTensor(targets, runtime));
    batch.setValidExampleCount(kBatch);
    return batch;
}

std::vector<float> download(const Impl::Tensor& value) {
    Impl::Tensor host = value.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
    Stream stream = Stream::getNextDownloadStream(value.getPlacement().getDeviceNum());
    host.copyFromAsync(value, stream);
    stream.synchronize();
    return std::vector<float>(host.getMemPtr<float>(), host.getMemPtr<float>() + host.getTotalNumElements());
}

void upload(Impl::Tensor device, const std::vector<float>& values) {
    Impl::Tensor host = device.clone(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU));
    std::copy(values.begin(), values.end(), host.getMemPtr<float>());
    Stream stream(device.getPlacement().getDeviceNum());
    device.copyFromAsync(host, stream);
    stream.synchronize();
}

struct Step {
    std::vector<float> loss;  // the active rows' raw losses
    std::vector<float> dx;    // the active rows' input gradient
    std::vector<float> weights;  // after the step
};

struct RaggedRun {
    std::vector<Step> steps;
    long forwardStores = -1, backwardStores = -1;
    uint64_t weightQuantizations = 0;
};

long storesIn(const std::shared_ptr<Impl::StampedExecutionPlan>& plan) {
    if (plan == nullptr) return -1;
    const std::vector<std::string> kinds = plan->stageKindNames();
    return std::count(kinds.begin(), kinds.end(), std::string("Fp8BlockStore"));
}

// tokens [kIn] -> FullyConnected (FP32 storage and weights; FP8 GEMMs, all three, or plain) -> sum of squared errors
// against labels; SGD. The input takes a gradient (a rivet), so the layer's three GEMMs all run. `weights`: the weights
// to start from (else the initializer's).
RaggedRun train(bool fp8, const std::optional<std::vector<float>>& weights, std::vector<float>* initialWeights = nullptr) {
    RaggedRun run;
    Network network(fp8 ? "ragged_fc_fp8" : "ragged_fc_plain");
    (void)Sgd::Builder().network(network).initialLearningRate(1.0e-3f).decay(0.f).momentum(0.f).build();
    const RaggedTensor tokens = RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("tokens")
                                    .valuesDataType(Impl::DataType::FP32)
                                    .offsetsDataType(Impl::DataType::UINT64)
                                    .trailingDimensions({kIn})
                                    .maxValuesPerRow(kMaxValuesPerRow)
                                    .build();
    const RaggedTensor labels = RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("labels")
                                    .valuesDataType(Impl::DataType::FP32)
                                    .trailingDimensions({kOut})
                                    .partition(tokens)
                                    .build();
    const GradientRivet rivet = GradientRivet::Builder().network(network).tensor(tokens.getValues()).build();
    FullyConnected::Builder builder;
    builder.network(network)
        .featureInput(tokens.withValues(rivet.getFeatureOutput().value()))
        .numOutputFeatures(kOut)
        .hasBias(true)
        .weightsDataType(Impl::DataType::FP32)
        .computeDataType(Impl::DataType::FP32)
        .outputDataType(Impl::DataType::FP32)
        .noActivation();
    if (fp8) builder.fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true});
    const FullyConnected fc = builder.build();
    const Impl::Expression prediction = Impl::Expression::input("predictions", Impl::DataType::FP32, Impl::DataType::FP32);
    const Impl::Expression label = Impl::Expression::input("labels", Impl::DataType::FP32, Impl::DataType::FP32);
    const Impl::Expression diff = prediction - label;
    const auto loss = Impl::DynamicExpression::fromExpressionDefinition(
        Impl::ExpressionDefinition::fromOutputs(Impl::Expression::outputs({{"loss", (diff * diff).withOutputDType(Impl::DataType::FP32)}})));
    const RaggedCustomLoss raw =
        RaggedCustomLoss::Builder().network(network).predictions(fc.getRaggedFeatureOutput().value()).labels(labels).lossExpression(loss).build();
    (void)NetworkOutput::Builder().network(network).name("raw_loss").inputTensor(raw.getRaggedRawLoss().getValues()).dataType(Impl::DataType::FP32).build();

    std::shared_ptr<PlacedNetwork> placed = network.place(kBatch, false);
    EXPECT_NE(placed, nullptr);
    if (placed == nullptr) return run;
    auto physical = std::dynamic_pointer_cast<Impl::RaggedFullyConnected>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(fc.getId()));
    EXPECT_NE(physical, nullptr);
    if (physical == nullptr) return run;
    Impl::Tensor weightsTensor = physical->getParameterStorage("weights");
    if (weights.has_value()) {
        upload(weightsTensor, weights.value());
        physical->getParameter("weights")->noteValuesChanged();
    }
    if (initialWeights != nullptr) *initialWeights = download(weightsTensor);

    for (const std::vector<uint64_t>& lengths : stepLengths()) {
        const std::vector<uint64_t> offsets = offsetsOf(lengths);
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, makeBatch(tokens, lengths), outputs, ready, false);
        done.synchronize();
        placed->synchronize();
        Step step;
        const std::vector<float> loss = download(outputs.at("raw_loss"));
        step.loss.assign(loss.begin(), loss.begin() + offsets.back() * kOut);
        const std::vector<float> dx = download(physical->getErrorOutputs()[0].value());
        step.dx.assign(dx.begin(), dx.begin() + offsets.back() * kIn);
        step.weights = download(weightsTensor);
        run.steps.push_back(std::move(step));
    }
    const Impl::CustomLayer::StampedPlansForDiagnostics plans = physical->stampedPlansForDiagnostics();
    run.forwardStores = storesIn(plans.forward);
    run.backwardStores = storesIn(plans.backward);
    run.weightQuantizations = physical->fp8WeightQuantizationsForDiagnostics();
    return run;
}

double normalizedDifference(const std::vector<float>& a, const std::vector<float>& b) {
    double difference = 0.0, magnitude = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        difference += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
        magnitude += static_cast<double>(b[i]) * b[i];
    }
    return std::sqrt(difference / std::max(magnitude, 1e-30));
}

bool allFinite(const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

std::vector<float> minus(const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<float> d(a.size());
    for (size_t i = 0; i < a.size(); ++i) d[i] = a[i] - b[i];
    return d;
}

}  // namespace

// Three steps, of 5 active rows (bucket 8), 70 (bucket 128) and all 192: the FP8 layer's losses, input gradients and
// weight updates are the plain layer's to FP8's precision, and finite (no inactive NaN reached them). Its forward stores
// x's copy, its backward dY's two and x's down the columns; its weights are quantized once a step, before the forward.
TEST(RaggedFullyConnectedFp8, ThePackedRowGemmsRunFp8OverTheirBucketsRowsAsThePlainOnesDo) {
    if (!gpuRunsFp8BlockScales()) GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    std::vector<float> initial;
    const RaggedRun fp8 = train(true, std::nullopt, &initial);
    const RaggedRun plain = train(false, initial);
    ASSERT_EQ(fp8.steps.size(), 3u);
    ASSERT_EQ(plain.steps.size(), 3u);
    EXPECT_GE(fp8.forwardStores, 1);
    EXPECT_GE(fp8.backwardStores, 2);
    EXPECT_EQ(plain.forwardStores, 0);
    EXPECT_EQ(plain.backwardStores, 0);
    EXPECT_EQ(fp8.weightQuantizations, 3u) << "W, once each step";
    std::vector<float> fp8Before = initial, plainBefore = initial;
    for (size_t s = 0; s < 3; ++s) {
        SCOPED_TRACE("step " + std::to_string(s));
        const Step& a = fp8.steps[s];
        const Step& b = plain.steps[s];
        ASSERT_EQ(a.loss.size(), b.loss.size());
        ASSERT_EQ(a.dx.size(), b.dx.size());
        EXPECT_TRUE(allFinite(a.loss));
        EXPECT_TRUE(allFinite(a.dx));
        EXPECT_TRUE(allFinite(a.weights));
        const double loss = normalizedDifference(a.loss, b.loss);
        const double dx = normalizedDifference(a.dx, b.dx);
        const double update = normalizedDifference(minus(a.weights, fp8Before), minus(b.weights, plainBefore));
        std::printf("  ragged FP8 against plain, step %zu (%zu active rows): loss %.3g, dX %.3g, weight update %.3g\n", s,
                    a.loss.size() / kOut, loss, dx, update);
        EXPECT_LE(loss, 0.1);
        EXPECT_LE(dx, 0.1);
        EXPECT_LE(update, 0.1);
        fp8Before = a.weights;
        plainBefore = b.weights;
    }
}

// The builder takes a ragged input with fp8BlockScaling, and FP8 ragged inputs and weights (FP8 storage), and refuses an
// FP8 output.
TEST(RaggedFullyConnectedFp8, ARaggedLayerTakesTheRecipeAndFp8Operands) {
    for (const Impl::DataType values : {Impl::DataType::BF16, Impl::DataType::FP8_E4M3}) {
        Network network("ragged_fc_fp8_build");
        const RaggedTensor tokens = RaggedNetworkInput::Builder()
                                        .network(network)
                                        .name("tokens")
                                        .valuesDataType(values)
                                        .offsetsDataType(Impl::DataType::UINT64)
                                        .trailingDimensions({kIn})
                                        .maxValuesPerRow(kMaxValuesPerRow)
                                        .build();
        FullyConnected::Builder builder;
        builder.network(network).featureInput(tokens).numOutputFeatures(kOut).hasBias(true).noActivation();
        if (values == Impl::DataType::BF16) builder.fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true});
        const FullyConnected fc = builder.build();
        EXPECT_EQ(fc.getWeightsDataType(), Impl::DataType::BF16);
        EXPECT_EQ(fc.getOutputDataType(), Impl::DataType::BF16);
        EXPECT_TRUE(fc.getRaggedFeatureOutput().has_value());
    }
    Network network("ragged_fc_fp8_output");
    const RaggedTensor tokens = RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("tokens")
                                    .valuesDataType(Impl::DataType::BF16)
                                    .offsetsDataType(Impl::DataType::UINT64)
                                    .trailingDimensions({kIn})
                                    .maxValuesPerRow(kMaxValuesPerRow)
                                    .build();
    EXPECT_THROW((void)FullyConnected::Builder()
                     .network(network)
                     .featureInput(tokens)
                     .numOutputFeatures(kOut)
                     .outputDataType(Impl::DataType::FP8_E4M3)
                     .noActivation()
                     .build(),
                 std::invalid_argument);
}
