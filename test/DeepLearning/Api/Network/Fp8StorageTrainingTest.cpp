// Training with tensors stored as FP8 (the owner's rule, 27 Dec 2026): a GEMM reading an FP8 operand takes it for what it
// is and block-scales and quantizes the wider one (Fp8BlockLowering.h), in the forward and in each gradient GEMM. A
// network whose input is stored as E4M3 (FC1: E4M3 input x BF16 weights) and whose second layer's weights are stored as
// E4M3 (FC2: BF16 input x E4M3 weights) trains: every GEMM of it is block-scaled FP8 with one operand as stored, FC2's
// weight gradient is FP32, and the update rounds into FP8 weights. Against the same network with those tensors in BF16
// holding the same values (E4M3 values are exact in BF16), from the same weights and batches.

#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Parameter/Parameterizable.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Rounding.h"

#include "cuda_bf16.h"
#include "cuda_fp8.h"
#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace Impl = ThorImplementation;

namespace {

// Blackwell's 32-element UE8M0 block scales: compute capability 10 and up.
bool gpuRunsFp8BlockScales() {
    int count = 0;
    cudaDeviceProp prop;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0 && cudaGetDeviceProperties(&prop, 0) == cudaSuccess &&
           prop.major >= 10;
}

constexpr uint32_t kBatch = 256;
constexpr uint64_t kInFeatures = 64;
constexpr uint64_t kHidden = 128;
constexpr uint64_t kOutFeatures = 64;
constexpr int kSteps = 8;

const Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);

// Values whose magnitudes change along both axes of a matrix, rounded to E4M3 (so a BF16 tensor holds them exactly).
std::vector<float> e4m3Values(uint64_t count, uint64_t salt, float scale) {
    std::vector<float> v(count);
    for (uint64_t i = 0; i < count; ++i) {
        const float value = scale * std::sin(0.37f * static_cast<float>(i) + 1.3f * static_cast<float>(salt)) *
                            (0.25f + static_cast<float>((i * 5 + salt) % 7) / 4.0f);
        v[i] = static_cast<float>(thor::rounding::toE4m3(value));
    }
    return v;
}

void setHost(Impl::Tensor& host, const std::vector<float>& v) {
    for (size_t i = 0; i < v.size(); ++i) {
        switch (host.getDataType()) {
            case Impl::DataType::FP8_E4M3:
                host.getMemPtr<__nv_fp8_e4m3>()[i] = thor::rounding::toE4m3(v[i]);
                break;
            case Impl::DataType::BF16:
                host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(v[i]);
                break;
            case Impl::DataType::FP32:
                host.getMemPtr<float>()[i] = v[i];
                break;
            default:
                FAIL() << "unexpected dtype";
        }
    }
}

std::vector<float> getHost(const Impl::Tensor& host) {
    std::vector<float> v(host.getTotalNumElements());
    for (size_t i = 0; i < v.size(); ++i) {
        switch (host.getDataType()) {
            case Impl::DataType::FP8_E4M3:
                v[i] = static_cast<float>(host.getMemPtr<__nv_fp8_e4m3>()[i]);
                break;
            case Impl::DataType::BF16:
                v[i] = __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
                break;
            default:
                v[i] = host.getMemPtr<float>()[i];
        }
    }
    return v;
}

long stores(const std::shared_ptr<Impl::StampedExecutionPlan>& plan) {
    if (plan == nullptr)
        return -1;
    const std::vector<std::string> kinds = plan->stageKindNames();
    return std::count(kinds.begin(), kinds.end(), std::string("Fp8BlockStore"));
}

struct StorageRun {
    std::vector<double> losses;              // each step's loss, from its forward
    Impl::DataType fc2WeightsDataType = Impl::DataType::FP32;
    Impl::DataType fc2GradientDataType = Impl::DataType::FP8_E4M3;
    bool fc2WeightsMoved = false;
    bool weightsFinite = true;
    long fc1ForwardStores = -1, fc1BackwardStores = -1, fc2ForwardStores = -1, fc2BackwardStores = -1;
    uint64_t fc1WeightQuantizations = 0;  // FC1's weights' copies written before a forward (once a step)
};

// features [kIn] -> FC1 (BF16 weights, ReLU) -> h [kHidden], BF16 -> FC2 (weights in `fc2Weights`) -> MSE against BF16
// labels; FP32 compute throughout. kSteps SGD steps on one batch. fp8: features stored as E4M3 and FC2's weights E4M3;
// else both BF16.
StorageRun train(bool fp8) {
    const Impl::DataType bf16 = Impl::DataType::BF16;
    const Impl::DataType storage = fp8 ? Impl::DataType::FP8_E4M3 : bf16;
    StorageRun run;
    Thor::Network network(fp8 ? "fp8_storage_training" : "fp8_storage_training_reference");
    Thor::NetworkInput features =
        Thor::NetworkInput::Builder().network(network).name("features").dimensions({kInFeatures}).dataType(storage).build();
    Thor::NetworkInput labels =
        Thor::NetworkInput::Builder().network(network).name("labels").dimensions({kOutFeatures}).dataType(bf16).build();
    Thor::FullyConnected fc1 = Thor::FullyConnected::Builder()
                                   .network(network)
                                   .featureInput(features.getFeatureOutput().value())
                                   .numOutputFeatures(kHidden)
                                   .hasBias(true)
                                   .weightsDataType(bf16)
                                   .computeDataType(Impl::DataType::FP32)
                                   .outputDataType(bf16)
                                   .activation(Thor::Relu::Builder().build())
                                   .build();
    Thor::FullyConnected fc2 = Thor::FullyConnected::Builder()
                                   .network(network)
                                   .featureInput(fc1.getFeatureOutput().value())
                                   .numOutputFeatures(kOutFeatures)
                                   .hasBias(true)
                                   .weightsDataType(storage)
                                   .computeDataType(Impl::DataType::FP32)
                                   .outputDataType(bf16)
                                   .noActivation()
                                   .build();
    Thor::MSE loss = Thor::MSE::Builder()
                         .network(network)
                         .predictions(fc2.getFeatureOutput().value())
                         .labels(labels.getFeatureOutput().value())
                         .build();
    Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(Impl::DataType::FP32).build();
    // 2e-3: inside the stable range for this network (at 1e-2 the loss overshoots, 18.9 to 33 after one step, and two runs'
    // trajectories part by more than either's rounding).
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(2.0e-3f).decay(0.0f).momentum(0.0f).build();

    std::shared_ptr<Thor::PlacedNetwork> placed = network.place(kBatch, false, std::vector<int32_t>{0}, 1);
    Stream stream(0);
    uint64_t salt = 0;
    std::vector<std::shared_ptr<Impl::PhysicalParameter>> parameters;
    std::shared_ptr<Impl::PhysicalParameter> fc2Weights;
    for (uint64_t id : {fc1.getId(), fc2.getId()}) {
        std::shared_ptr<Impl::Parameterizable> layer =
            std::dynamic_pointer_cast<Impl::Parameterizable>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id));
        EXPECT_NE(layer, nullptr);
        if (layer == nullptr)
            return run;
        for (const std::string& name : layer->listParameters()) {
            std::shared_ptr<Impl::PhysicalParameter> parameter = layer->getParameter(name);
            Impl::Tensor device = parameter->getStorage().value();
            Impl::Tensor host = device.clone(cpu);
            setHost(host, e4m3Values(device.getTotalNumElements(), salt++, 0.12f));
            device.copyFromAsync(host, stream);
            stream.synchronize();
            parameters.push_back(parameter);
            if (id == fc2.getId() && name == "weights")
                fc2Weights = parameter;
        }
    }
    EXPECT_NE(fc2Weights, nullptr);
    if (fc2Weights == nullptr)
        return run;
    run.fc2WeightsDataType = fc2Weights->getStorage()->getDataType();
    if (fc2Weights->hasOptimizer() && fc2Weights->getOptimizer()->getWeightsGradient().has_value())
        run.fc2GradientDataType = fc2Weights->getOptimizer()->getWeightsGradient()->getDataType();
    const auto readFc2Weights = [&]() {
        Impl::Tensor device = fc2Weights->getStorage().value();
        Impl::Tensor host = device.clone(cpu);
        host.copyFromAsync(device, stream);
        stream.synchronize();
        return getHost(host);
    };
    const std::vector<float> fc2Before = readFc2Weights();

    Impl::Tensor featuresHost(cpu, Impl::TensorDescriptor(storage, {kBatch, kInFeatures}));
    Impl::Tensor labelsHost(cpu, Impl::TensorDescriptor(bf16, {kBatch, kOutFeatures}));
    setHost(featuresHost, e4m3Values(kBatch * kInFeatures, 100, 1.0f));
    setHost(labelsHost, e4m3Values(kBatch * kOutFeatures, 200, 0.5f));
    for (int step = 0; step < kSteps; ++step) {
        const Batch inputs(std::map<std::string, Impl::Tensor>{{"features", featuresHost}, {"labels", labelsHost}});
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        placed->synchronize();
        const Impl::Tensor lossTensor = outputs.at("loss");
        Impl::Tensor host = lossTensor.clone(cpu);
        host.copyFromAsync(lossTensor, stream);
        stream.synchronize();
        double mean = 0.0;
        for (const float v : getHost(host))
            mean += v / static_cast<double>(host.getTotalNumElements());
        run.losses.push_back(mean);
    }

    const std::vector<float> fc2After = readFc2Weights();
    run.fc2WeightsMoved = fc2After != fc2Before;
    for (const std::shared_ptr<Impl::PhysicalParameter>& parameter : parameters) {
        Impl::Tensor device = parameter->getStorage().value();
        Impl::Tensor host = device.clone(cpu);
        host.copyFromAsync(device, stream);
        stream.synchronize();
        for (const float v : getHost(host))
            run.weightsFinite = run.weightsFinite && std::isfinite(v);
    }
    const auto plans = [&](uint64_t id) {
        return std::dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id))
            ->stampedPlansForDiagnostics();
    };
    const Impl::CustomLayer::StampedPlansForDiagnostics p1 = plans(fc1.getId());
    const Impl::CustomLayer::StampedPlansForDiagnostics p2 = plans(fc2.getId());
    run.fc1ForwardStores = stores(p1.forward);
    run.fc1BackwardStores = stores(p1.backward);
    run.fc2ForwardStores = stores(p2.forward);
    run.fc2BackwardStores = stores(p2.backward);
    run.fc1WeightQuantizations =
        std::dynamic_pointer_cast<Impl::CustomLayer>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(fc1.getId()))
            ->fp8WeightQuantizationsForDiagnostics();
    return run;
}

}  // namespace

TEST(Fp8StorageTraining, ANetworkWithAnFp8InputAndFp8WeightsTrainsAsItsBf16TwinDoes) {
    if (!gpuRunsFp8BlockScales())
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    const StorageRun fp8 = train(true);
    const StorageRun bf16 = train(false);
    ASSERT_EQ(fp8.losses.size(), static_cast<size_t>(kSteps));
    ASSERT_EQ(bf16.losses.size(), static_cast<size_t>(kSteps));
    for (int step = 0; step < kSteps; ++step)
        std::printf("  step %d loss: fp8 storage %.6g, bf16 %.6g\n", step, fp8.losses[step], bf16.losses[step]);

    // The FP8 network's GEMMs quantize their wider operands with the block store: FC1's BF16 weights (its E4M3 input read
    // as it is) once a step, by the plan that writes the weights' copies before the forward; FC1's backward dZ = relu'(h)
    // dH for dW = X^T dZ (the store computes relu' itself, in the plan); and h for FC2's forward, stored by FC1 where FC2
    // asks for its copy or by FC2 itself. The BF16 twin quantizes nothing.
    EXPECT_EQ(fp8.fc1WeightQuantizations, static_cast<uint64_t>(kSteps));
    EXPECT_GE(fp8.fc1BackwardStores, 1);
    EXPECT_GE(fp8.fc1ForwardStores + fp8.fc2ForwardStores, 1);
    EXPECT_EQ(bf16.fc1ForwardStores + bf16.fc1BackwardStores + bf16.fc2ForwardStores + bf16.fc2BackwardStores, 0);
    EXPECT_EQ(bf16.fc1WeightQuantizations, 0u);

    // FP8 weights keep their dtype, take an FP32 gradient, and move (the update rounds into them stochastically).
    EXPECT_EQ(fp8.fc2WeightsDataType, Impl::DataType::FP8_E4M3);
    EXPECT_EQ(fp8.fc2GradientDataType, Impl::DataType::FP32);
    EXPECT_EQ(bf16.fc2GradientDataType, Impl::DataType::FP32);
    EXPECT_TRUE(fp8.fc2WeightsMoved);
    EXPECT_TRUE(fp8.weightsFinite);
    EXPECT_TRUE(bf16.weightsFinite);

    // Both learn, and the FP8 network's losses stay within FP8's reach of the BF16 twin's.
    EXPECT_LT(fp8.losses.back(), fp8.losses.front());
    EXPECT_LT(bf16.losses.back(), bf16.losses.front());
    EXPECT_NEAR(fp8.losses.front(), bf16.losses.front(), 0.05 * bf16.losses.front());
    EXPECT_NEAR(fp8.losses.back(), bf16.losses.back(), 0.05 * bf16.losses.back());
}

// An FP8 activation's gradient is BF16 (gradientDataTypeOf, the owner's rule of 27 Dec 2026): features -> FC1 (BF16) -> h, stored
// as E4M3 -> FC2 (BF16 weights, reading h as it is) -> MSE. FC2's gradient of h is a GEMM's, which writes no FP8: it is BF16, and
// so is what the conversion to E4M3 hands back to FC1. The network trains, FC1 included.
TEST(Fp8StorageTraining, AnFp8ActivationsGradientIsBf16) {
    if (!gpuRunsFp8BlockScales())
        GTEST_SKIP() << "32-element UE8M0 block scales need compute capability 10 or later.";
    const Impl::DataType bf16 = Impl::DataType::BF16;
    Thor::Network network("fp8_activation_gradient");
    Thor::NetworkInput features = Thor::NetworkInput::Builder().network(network).name("features").dimensions({kInFeatures}).dataType(bf16).build();
    Thor::NetworkInput labels = Thor::NetworkInput::Builder().network(network).name("labels").dimensions({kOutFeatures}).dataType(bf16).build();
    Thor::FullyConnected fc1 = Thor::FullyConnected::Builder()
                                   .network(network)
                                   .featureInput(features.getFeatureOutput().value())
                                   .numOutputFeatures(kHidden)
                                   .hasBias(true)
                                   .weightsDataType(bf16)
                                   .computeDataType(Impl::DataType::FP32)
                                   .outputDataType(bf16)
                                   .noActivation()
                                   .build();
    Thor::TypeConverter toFp8 =
        Thor::TypeConverter::Builder().network(network).featureInput(fc1.getFeatureOutput().value()).newDataType(Impl::DataType::FP8_E4M3).build();
    ASSERT_EQ(toFp8.getFeatureOutput()->getDataType(), Impl::DataType::FP8_E4M3);
    Thor::FullyConnected fc2 = Thor::FullyConnected::Builder()
                                   .network(network)
                                   .featureInput(toFp8.getFeatureOutput().value())
                                   .numOutputFeatures(kOutFeatures)
                                   .hasBias(true)
                                   .weightsDataType(bf16)
                                   .computeDataType(Impl::DataType::FP32)
                                   .outputDataType(bf16)
                                   .noActivation()
                                   .build();
    Thor::MSE loss = Thor::MSE::Builder().network(network).predictions(fc2.getFeatureOutput().value()).labels(labels.getFeatureOutput().value()).build();
    Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(Impl::DataType::FP32).build();
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(2.0e-3f).decay(0.0f).momentum(0.0f).build();

    std::shared_ptr<Thor::PlacedNetwork> placed = network.place(kBatch, false, std::vector<int32_t>{0}, 1);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
    const std::shared_ptr<Impl::Layer> fc2Layer = stamped.getPhysicalLayerFromApiLayer(fc2.getId());
    const std::shared_ptr<Impl::Layer> converter = stamped.getPhysicalLayerFromApiLayer(toFp8.getId());
    ASSERT_NE(fc2Layer, nullptr);
    ASSERT_NE(converter, nullptr);
    ASSERT_TRUE(fc2Layer->getErrorOutput().has_value());
    EXPECT_EQ(fc2Layer->getErrorOutput()->getDataType(), bf16);  // the gradient of the E4M3 h
    ASSERT_TRUE(converter->getErrorOutput().has_value());
    EXPECT_EQ(converter->getErrorOutput()->getDataType(), bf16);

    Stream stream(0);
    uint64_t salt = 0;
    std::shared_ptr<Impl::PhysicalParameter> fc1Weights;
    for (uint64_t id : {fc1.getId(), fc2.getId()}) {
        std::shared_ptr<Impl::Parameterizable> layer = std::dynamic_pointer_cast<Impl::Parameterizable>(stamped.getPhysicalLayerFromApiLayer(id));
        ASSERT_NE(layer, nullptr);
        for (const std::string& name : layer->listParameters()) {
            std::shared_ptr<Impl::PhysicalParameter> parameter = layer->getParameter(name);
            Impl::Tensor device = parameter->getStorage().value();
            Impl::Tensor host = device.clone(cpu);
            setHost(host, e4m3Values(device.getTotalNumElements(), salt++, 0.12f));
            device.copyFromAsync(host, stream);
            stream.synchronize();
            if (id == fc1.getId() && name == "weights") fc1Weights = parameter;
        }
    }
    ASSERT_NE(fc1Weights, nullptr);
    const auto readFc1Weights = [&]() {
        Impl::Tensor device = fc1Weights->getStorage().value();
        Impl::Tensor host = device.clone(cpu);
        host.copyFromAsync(device, stream);
        stream.synchronize();
        return getHost(host);
    };
    const std::vector<float> before = readFc1Weights();

    Impl::Tensor featuresHost(cpu, Impl::TensorDescriptor(bf16, {kBatch, kInFeatures}));
    Impl::Tensor labelsHost(cpu, Impl::TensorDescriptor(bf16, {kBatch, kOutFeatures}));
    setHost(featuresHost, e4m3Values(kBatch * kInFeatures, 100, 1.0f));
    setHost(labelsHost, e4m3Values(kBatch * kOutFeatures, 200, 0.5f));
    std::vector<double> losses;
    for (int step = 0; step < kSteps; ++step) {
        const Batch inputs(std::map<std::string, Impl::Tensor>{{"features", featuresHost}, {"labels", labelsHost}});
        std::map<std::string, Impl::Tensor> outputs;
        std::map<std::string, Event> ready;
        Event done = placed->submitBatch(0, inputs, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        placed->synchronize();
        const Impl::Tensor lossTensor = outputs.at("loss");
        Impl::Tensor host = lossTensor.clone(cpu);
        host.copyFromAsync(lossTensor, stream);
        stream.synchronize();
        double mean = 0.0;
        for (const float v : getHost(host)) mean += v / static_cast<double>(host.getTotalNumElements());
        losses.push_back(mean);
        std::printf("  step %d loss %.6g\n", step, mean);
    }
    const std::vector<float> after = readFc1Weights();
    EXPECT_NE(after, before);  // FC1 learns through the FP8 activation
    for (const float v : after) ASSERT_TRUE(std::isfinite(v));
    for (const double l : losses) ASSERT_TRUE(std::isfinite(l));
    EXPECT_LT(losses.back(), losses.front());
}
