// Every loss takes floating inputs of every Thor floating dtype (FP8 E4M3, FP8 E5M2, FP16, BF16, FP32: LossDType.h), reads
// them in FP32 and stores the loss in FP32 (plans/Thor_Loss_DType_And_Fused_Reduction_Log_2026-12-23.md). Per loss
// family, a placed network runs forward and backward with the same input values in each dtype (values every FP8 format
// holds exactly), against the FP32 run: the reported loss matches it to FP32 rounding, and each input's gradient to one
// rounding in that input's dtype. The families: element-wise expression losses (MSE, Huber, binary cross-entropy), the
// fused cross-entropy kernels (dense and sparse labels; FP8 logits run their own FP8 kernels), the per-class
// cross-entropy expression, a distribution loss with a learned parameter, and a two-input GAN loss.

#include "DeepLearning/Api/Layers/Loss/BinaryCrossEntropy.h"
#include "DeepLearning/Api/Layers/Loss/CategoricalCrossEntropy.h"
#include "DeepLearning/Api/Layers/Loss/GaussianNLLLoss.h"
#include "DeepLearning/Api/Layers/Loss/HingeGANDiscriminatorLoss.h"
#include "DeepLearning/Api/Layers/Loss/HuberLoss.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/Stream.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace std;

namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = ThorImplementation::DataType;
using LossShape = Api::Loss::LossShape;

namespace {

constexpr uint32_t kBatch = 4;

bool cudaAvailable() {
    int deviceCount = 0;
    return cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount > 0;
}

const vector<DataType> kFloatingDTypes = {DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP16, DataType::BF16, DataType::FP32};

string dtypeName(DataType dtype) { return Impl::TensorDescriptor::getElementTypeName(dtype); }

// Magnitudes with at most 2 significant bits after the leading one: exact in FP8 E5M2 (and so in every floating dtype).
const vector<float> kExact = {0.125f, 0.25f, 0.375f, 0.5f, 0.625f, 0.75f, 0.875f, 1.0f, 1.25f, 1.5f, 1.75f, 2.0f};

float exactValue(uint64_t i) { return kExact[i % kExact.size()]; }

// One input of a loss: a floating input in the dtype under test (or an integer input of a fixed dtype), its per-example
// dimensions and its values (by example and element). Floating inputs are differentiable unless noted: their
// gradients are compared.
struct InputSpec {
    string name;
    vector<uint64_t> dimensions;
    function<float(uint64_t example, uint64_t element)> value;
    bool differentiable = true;
    optional<DataType> fixedDataType;  // an integer input (class indices)
};

struct LossCase {
    string name;
    vector<InputSpec> inputs;
    // The loss on the inputs (by name, in their dtypes), reporting the given shape; returns the reported loss.
    function<Api::Tensor(Api::Network&, map<string, Api::Tensor>&, LossShape)> build;
    vector<LossShape> shapes = {LossShape::BATCH, LossShape::PER_EXAMPLE};
    // The shapes a native kernel runs (the fused cross-entropy), whose gradient of FP8 logits is FP8 as its kernels write
    // it. Elsewhere a gradient is in the input's gradient dtype: BF16 for FP8 (gradientDataTypeOf).
    vector<LossShape> fp8GradientShapes = {};
};

uint64_t elementCount(const vector<uint64_t>& dimensions) {
    uint64_t count = 1;
    for (uint64_t d : dimensions) count *= d;
    return count;
}

struct RunResult {
    vector<float> loss;
    map<string, vector<float>> gradients;
};

vector<float> toHostFloats(const Impl::Tensor& gpuTensor, Stream stream) {
    Impl::Tensor gpuFp32(gpuTensor.getPlacement(), Impl::TensorDescriptor(DataType::FP32, gpuTensor.getDimensions()));
    gpuFp32.copyFromAsync(gpuTensor, stream);
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), gpuFp32.getDescriptor());
    host.copyFromAsync(gpuFp32, stream);
    stream.synchronize();
    const float* p = host.getMemPtr<float>();
    return vector<float>(p, p + host.getTotalNumElements());
}

// NetworkInput (FP32, or the input's fixed dtype) -> TypeConverter to dtype (when it differs) -> GradientRivet (keeps the
// gradient) -> the loss -> NetworkOutput "loss" FP32. Placed for training: the loss's forward runs its backward.
RunResult runCase(const LossCase& lossCase, DataType dtype, LossShape shape) {
    Api::Network network("loss_dtype_matrix_" + lossCase.name);
    map<string, Api::NetworkInput> networkInputs;
    map<string, Api::GradientRivet> rivets;
    map<string, Api::Tensor> lossInputs;
    for (const InputSpec& spec : lossCase.inputs) {
        const DataType inputDataType = spec.fixedDataType.value_or(DataType::FP32);
        Api::NetworkInput networkInput =
            Api::NetworkInput::Builder().network(network).name(spec.name).dimensions(spec.dimensions).dataType(inputDataType).build();
        networkInputs.emplace(spec.name, networkInput);
        Api::Tensor tensor = networkInput.getFeatureOutput().value();
        if (!spec.fixedDataType.has_value() && dtype != DataType::FP32)
            tensor = Api::TypeConverter::Builder().network(network).featureInput(tensor).newDataType(dtype).build().getFeatureOutput().value();
        if (!spec.fixedDataType.has_value() && spec.differentiable) {
            Api::GradientRivet rivet = Api::GradientRivet::Builder().network(network).tensor(tensor).build();
            rivets.emplace(spec.name, rivet);
            tensor = rivet.getFeatureOutput().value();
        }
        lossInputs.emplace(spec.name, tensor);
    }
    Api::Tensor reported = lossCase.build(network, lossInputs, shape);
    EXPECT_EQ(reported.getDataType(), DataType::FP32);
    Api::NetworkOutput::Builder().network(network).name("loss").inputTensor(reported).dataType(DataType::FP32).build();

    shared_ptr<Api::PlacedNetwork> placed = network.place(kBatch, false, {0}, 1);
    THOR_THROW_IF_FALSE(placed != nullptr);
    Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
    shared_ptr<Impl::NetworkOutput> physicalOutput;
    for (const shared_ptr<Impl::NetworkOutput>& output : stamped.getOutputs())
        if (output->getName() == "loss") physicalOutput = output;
    THOR_THROW_IF_FALSE(physicalOutput != nullptr);

    const Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Stream stream = physicalOutput->getStream();
    for (const InputSpec& spec : lossCase.inputs) {
        auto physicalInput =
            dynamic_pointer_cast<Impl::NetworkInput>(stamped.getPhysicalLayerFromApiLayer(networkInputs.at(spec.name).getId()));
        THOR_THROW_IF_FALSE(physicalInput != nullptr);
        vector<uint64_t> dimensions = spec.dimensions;
        dimensions.insert(dimensions.begin(), kBatch);
        const uint64_t perExample = elementCount(spec.dimensions);
        Impl::Tensor host(cpu, Impl::TensorDescriptor(spec.fixedDataType.value_or(DataType::FP32), dimensions));
        for (uint64_t example = 0; example < kBatch; ++example) {
            for (uint64_t element = 0; element < perExample; ++element) {
                const float v = spec.value(example, element);
                const uint64_t i = example * perExample + element;
                if (!spec.fixedDataType.has_value())
                    host.getMemPtr<float>()[i] = v;
                else if (spec.fixedDataType.value() == DataType::UINT32)
                    host.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(v);
                else
                    THOR_UNREACHABLE();
            }
        }
        physicalInput->forward(host, false, kBatch);
    }
    stream.waitEvent(physicalOutput->getOutputReadyEvent());
    stream.synchronize();
    THOR_THROW_IF_FALSE(cudaDeviceSynchronize() == cudaSuccess);  // the backward pass, on the loss's and the layers' streams

    RunResult result;
    Impl::Tensor out = physicalOutput->getFeatureOutput().value();
    const float* lossValues = out.getMemPtr<float>();
    result.loss.assign(lossValues, lossValues + out.getTotalNumElements());
    for (auto& [name, rivet] : rivets) {
        shared_ptr<Impl::Layer> physicalRivet = stamped.getPhysicalLayerFromApiLayer(rivet.getId());
        THOR_THROW_IF_FALSE(physicalRivet != nullptr);
        optional<Impl::Tensor> gradient = physicalRivet->getErrorInput();
        if (!gradient.has_value()) {
            ADD_FAILURE() << lossCase.name << ": no gradient reaches " << name;
            continue;
        }
        const bool native = std::find(lossCase.fp8GradientShapes.begin(), lossCase.fp8GradientShapes.end(), shape) != lossCase.fp8GradientShapes.end();
        EXPECT_EQ(gradient->getDataType(), native ? dtype : Impl::gradientDataTypeOf(dtype)) << name;
        result.gradients[name] = toHostFloats(gradient.value(), stream);
    }
    return result;
}

// A unit in the last place of dtype (one rounding to it, with room), relative, and the smallest step it has near zero.
double relativeTolerance(DataType dtype) {
    switch (dtype) {
        case DataType::FP8_E4M3: return 0.125;
        case DataType::FP8_E5M2: return 0.25;
        case DataType::BF16: return 1.0 / 128.0;
        case DataType::FP16: return 1.0 / 1024.0;
        default: return 1.0e-5;
    }
}

double absoluteTolerance(DataType dtype) {
    switch (dtype) {
        case DataType::FP8_E4M3: return std::ldexp(1.0, -9);
        case DataType::FP8_E5M2: return std::ldexp(1.0, -16);
        default: return 1.0e-7;
    }
}

void expectMatchesFp32Run(const LossCase& lossCase) {
    for (LossShape shape : lossCase.shapes) {
        const RunResult reference = runCase(lossCase, DataType::FP32, shape);
        for (DataType dtype : kFloatingDTypes) {
            SCOPED_TRACE(lossCase.name + " " + dtypeName(dtype) + " shape " + to_string(static_cast<int>(shape)));
            const RunResult got = runCase(lossCase, dtype, shape);
            ASSERT_EQ(got.loss.size(), reference.loss.size());
            for (size_t i = 0; i < got.loss.size(); ++i) {
                ASSERT_TRUE(std::isfinite(reference.loss[i]));
                EXPECT_NEAR(got.loss[i], reference.loss[i], 1.0e-4 * std::abs(reference.loss[i]) + 1.0e-6) << "loss " << i;
            }
            ASSERT_EQ(got.gradients.size(), reference.gradients.size());
            for (const auto& [name, referenceGradient] : reference.gradients) {
                const vector<float>& gradient = got.gradients.at(name);
                ASSERT_EQ(gradient.size(), referenceGradient.size()) << name;
                bool anyNonZero = false;
                for (size_t i = 0; i < gradient.size(); ++i) {
                    anyNonZero = anyNonZero || referenceGradient[i] != 0.0f;
                    const double tolerance = relativeTolerance(dtype) * std::abs(referenceGradient[i]) + absoluteTolerance(dtype);
                    EXPECT_NEAR(gradient[i], referenceGradient[i], tolerance) << name << " gradient " << i;
                }
                EXPECT_TRUE(anyNonZero) << name << ": the reference gradient is all zero";
            }
        }
    }
}

template <typename Builder>
Api::Tensor report(Builder& builder, LossShape shape) {
    if (shape == LossShape::BATCH)
        builder.reportsBatchLoss();
    else if (shape == LossShape::PER_EXAMPLE)
        builder.reportsPerExampleLoss();
    else if (shape == LossShape::PER_OUTPUT)
        builder.reportsPerOutputLoss();
    else
        builder.reportsRawLoss();
    return builder.build().getLoss();
}

// Signed regression values; labels offset from the predictions so every difference is nonzero. Labels take no gradient
// (a loss connects them as labels, without an error tensor).
InputSpec signedInput(const string& name, uint64_t width, uint64_t offset, bool differentiable = true) {
    return InputSpec{name,
                     {width},
                     [=](uint64_t example, uint64_t element) {
                         const uint64_t i = example * width + element + offset;
                         return (i % 3 == 0 ? -1.0f : 1.0f) * exactValue(i * 5);
                     },
                     differentiable};
}

InputSpec signedLabels(uint64_t width, uint64_t offset) { return signedInput("labels", width, offset, /*differentiable=*/false); }

}  // namespace

TEST(LossDTypeMatrix, ElementWiseExpressionLossesMatchTheirFp32Run) {
    if (!cudaAvailable()) GTEST_SKIP() << "CUDA device unavailable";
    constexpr uint64_t width = 3;
    expectMatchesFp32Run(LossCase{"mse",
                                  {signedInput("predictions", width, 0), signedLabels(width, 1)},
                                  [](Api::Network& network, map<string, Api::Tensor>& in, LossShape shape) {
                                      Api::MSE::Builder builder;
                                      builder.network(network).predictions(in.at("predictions")).labels(in.at("labels"));
                                      return report(builder, shape);
                                  }});
    expectMatchesFp32Run(LossCase{"huber",
                                  {signedInput("predictions", width, 0), signedLabels(width, 2)},
                                  [](Api::Network& network, map<string, Api::Tensor>& in, LossShape shape) {
                                      Api::HuberLoss::Builder builder;
                                      builder.network(network).predictions(in.at("predictions")).labels(in.at("labels")).delta(0.5f);
                                      return report(builder, shape);
                                  }});
    // Probabilities in (0, 1) and 0 / 1 labels; the labels take no gradient.
    InputSpec probabilities{"predictions", {width}, [](uint64_t example, uint64_t element) { return exactValue((example * width + element) % 7); }};
    InputSpec binaryLabels{"labels", {width}, [](uint64_t example, uint64_t element) { return (example + element) % 2 == 0 ? 1.0f : 0.0f; },
                           /*differentiable=*/false};
    expectMatchesFp32Run(LossCase{"binary_cross_entropy",
                                  {probabilities, binaryLabels},
                                  [](Api::Network& network, map<string, Api::Tensor>& in, LossShape shape) {
                                      Api::BinaryCrossEntropy::Builder builder;
                                      builder.network(network).predictions(in.at("predictions")).labels(in.at("labels"));
                                      return report(builder, shape);
                                  }});
}

TEST(LossDTypeMatrix, CrossEntropyLossesMatchTheirFp32Run) {
    if (!cudaAvailable()) GTEST_SKIP() << "CUDA device unavailable";
    constexpr uint64_t classes = 5;
    InputSpec logits = signedInput("logits", classes, 0);
    // A distribution over the classes a row: 0.5 / 0.25 / 0.25 on three of them.
    InputSpec denseLabels{"labels", {classes}, [](uint64_t example, uint64_t element) {
                              const uint64_t first = example % classes;
                              if (element == first) return 0.5f;
                              if (element == (first + 1) % classes || element == (first + 3) % classes) return 0.25f;
                              return 0.0f;
                          },
                          /*differentiable=*/false};
    // BATCH / PER_EXAMPLE: the fused kernel; PER_OUTPUT: the per-class expression.
    expectMatchesFp32Run(LossCase{"categorical_cross_entropy",
                                  {logits, denseLabels},
                                  [](Api::Network& network, map<string, Api::Tensor>& in, LossShape shape) {
                                      Api::CategoricalCrossEntropy::Builder builder;
                                      builder.network(network).predictions(in.at("logits")).labels(in.at("labels"));
                                      return report(builder, shape);
                                  },
                                  {LossShape::BATCH, LossShape::PER_EXAMPLE, LossShape::PER_OUTPUT},
                                  {LossShape::BATCH, LossShape::PER_EXAMPLE}});
    InputSpec classIndex{"labels", {1}, [](uint64_t example, uint64_t) { return static_cast<float>((example * 2 + 1) % classes); },
                         /*differentiable=*/false, DataType::UINT32};
    expectMatchesFp32Run(LossCase{"sparse_categorical_cross_entropy",
                                  {logits, classIndex},
                                  [](Api::Network& network, map<string, Api::Tensor>& in, LossShape shape) {
                                      Api::SparseCategoricalCrossEntropy::Builder builder;
                                      builder.network(network).predictions(in.at("logits")).labels(in.at("labels")).numClasses(classes);
                                      return report(builder, shape);
                                  },
                                  {LossShape::BATCH, LossShape::PER_EXAMPLE},
                                  {LossShape::BATCH, LossShape::PER_EXAMPLE}});
}

TEST(LossDTypeMatrix, DistributionAndGanLossesMatchTheirFp32Run) {
    if (!cudaAvailable()) GTEST_SKIP() << "CUDA device unavailable";
    constexpr uint64_t width = 3;
    InputSpec variance{"variance", {width}, [](uint64_t example, uint64_t element) { return exactValue(example * width + element + 4); }};
    expectMatchesFp32Run(LossCase{"gaussian_nll",
                                  {signedInput("predictions", width, 0), signedLabels(width, 1), variance},
                                  [](Api::Network& network, map<string, Api::Tensor>& in, LossShape shape) {
                                      Api::GaussianNLLLoss::Builder builder;
                                      builder.network(network).predictions(in.at("predictions")).labels(in.at("labels")).variance(in.at("variance"));
                                      return report(builder, shape);
                                  }});
    // Scores inside the hinge margins (|score| < 1), so both inputs have gradients.
    InputSpec realScores{"real_scores", {width}, [](uint64_t example, uint64_t element) { return exactValue(example * width + element) * 0.25f; }};
    InputSpec fakeScores{"fake_scores", {width}, [](uint64_t example, uint64_t element) { return -exactValue(example * width + element + 1) * 0.25f; }};
    expectMatchesFp32Run(LossCase{"hinge_gan_discriminator",
                                  {realScores, fakeScores},
                                  [](Api::Network& network, map<string, Api::Tensor>& in, LossShape shape) {
                                      Api::HingeGANDiscriminatorLoss::Builder builder;
                                      builder.network(network).realScores(in.at("real_scores")).fakeScores(in.at("fake_scores"));
                                      return report(builder, shape);
                                  }});
}

namespace {
uint32_t layersOfType(Api::Network& network, const string& type) {
    uint32_t count = 0;
    for (uint32_t i = 0; i < network.getNumLayers(); ++i) count += network.getLayer(i)->getLayerType() == type;
    return count;
}
}  // namespace

// A loss stores its loss in FP32. The fused cross-entropy reads FP8 logits as they are (FP8 kernels: the gradient in FP8,
// rounded once) and writes their predictions (the probabilities) in FP16; labels other than the logits' FP8 type or FP32
// reach the dense-label kernel converted to FP32. Label smoothing has no FP8 kernels: smoothed FP8 logits are widened to
// FP16 (exactly) by a converter.
TEST(LossDTypeMatrix, Fp8LogitsRunTheFusedCrossEntropyInFp8) {
    for (DataType dtype : {DataType::FP8_E4M3, DataType::FP8_E5M2}) {
        SCOPED_TRACE(dtypeName(dtype));
        EXPECT_EQ(Api::CategoricalCrossEntropy::fusedKernelLogitsDataType(dtype), dtype);
        EXPECT_EQ(Api::CategoricalCrossEntropy::fusedKernelLogitsDataType(dtype, /*labelSmoothing=*/true), DataType::FP16);
        for (DataType labelsDType : {dtype, DataType::FP32, DataType::FP16}) {
            Api::Network network("fp8_logits_fused_cross_entropy");
            Api::Tensor logits =
                Api::NetworkInput::Builder().network(network).name("logits").dimensions({5}).dataType(dtype).build().getFeatureOutput().value();
            Api::Tensor labels =
                Api::NetworkInput::Builder().network(network).name("labels").dimensions({5}).dataType(labelsDType).build().getFeatureOutput().value();
            Api::CategoricalCrossEntropy loss =
                Api::CategoricalCrossEntropy::Builder().network(network).predictions(logits).labels(labels).reportsBatchLoss().build();
            EXPECT_EQ(loss.getLoss().getDataType(), DataType::FP32);
            EXPECT_EQ(loss.getPredictions().getDataType(), DataType::FP16);
            // FP16 labels: converted to FP32; FP8 labels in the logits' type and FP32 labels: read as they are.
            EXPECT_EQ(layersOfType(network, "TypeConverter"), labelsDType == DataType::FP16 ? 1u : 0u) << dtypeName(labelsDType);
        }
        for (const float smoothing : {0.0f, 0.1f}) {
            Api::Network network("fp8_logits_fused_sparse_cross_entropy");
            Api::Tensor logits =
                Api::NetworkInput::Builder().network(network).name("logits").dimensions({5}).dataType(dtype).build().getFeatureOutput().value();
            Api::Tensor labels =
                Api::NetworkInput::Builder().network(network).name("labels").dimensions({1}).dataType(DataType::UINT8).build().getFeatureOutput().value();
            Api::SparseCategoricalCrossEntropy loss = Api::SparseCategoricalCrossEntropy::Builder()
                                                          .network(network)
                                                          .predictions(logits)
                                                          .labels(labels)
                                                          .numClasses(5)
                                                          .labelSmoothing(smoothing)
                                                          .reportsBatchLoss()
                                                          .build();
            EXPECT_EQ(loss.getPredictions().getDataType(), DataType::FP16);
            EXPECT_EQ(layersOfType(network, "TypeConverter"), smoothing == 0.0f ? 0u : 1u) << smoothing;
        }
    }
    for (DataType dtype : {DataType::FP16, DataType::BF16, DataType::FP32}) {
        EXPECT_EQ(Api::CategoricalCrossEntropy::fusedKernelLogitsDataType(dtype), dtype);
        EXPECT_EQ(Api::CategoricalCrossEntropy::fusedKernelLogitsDataType(dtype, true), dtype);
    }
}
