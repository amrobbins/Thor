// The API's cross-entropy losses on the fused kernels: dense labels run one loss on the logits for the batch,
// per-example and no-report shapes (labels converted to the logits' type unless they are in it or FP32); the predictions
// of both losses are the loss's probabilities output, written by its launch when consumed; a loaded training artifact
// placed for inference keeps those predictions from a Softmax of the logits; sparse labels take label smoothing.
#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Layers/Activations/Softmax.h"
#include "DeepLearning/Api/Layers/Loss/CategoricalCrossEntropy.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Layers/Loss/CategoricalCrossEntropyWithLogits.h"
#include "DeepLearning/Implementation/Layers/Loss/SparseCategoricalCrossEntropyWithLogits.h"

#include "gtest/gtest.h"
#include "cuda_fp8.h"
#include "cuda_runtime.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace Thor;
using namespace std;
namespace Impl = ThorImplementation;

namespace {

constexpr uint64_t kClasses = 5;
constexpr uint32_t kRows = 3;

// The graph checks without a GPU (evaluateGraph is the network's own, protected).
class FusedTestNetwork : public Network {
   public:
    using Network::Network;
    void markLoadedFromArchiveForTest() { loadedFromArchive = true; }
    StatusCode evaluateGraphForTest(bool inferenceOnly) { return evaluateGraph(inferenceOnly); }
    bool containsTensorForTest(const Tensor& tensor) const { return allTensors.count(tensor) != 0; }
    string drivingLayerTypeForTest(const Tensor& tensor) const {
        auto it = apiTensorToApiDrivingLayer.find(tensor);
        return it == apiTensorToApiDrivingLayer.end() ? string() : it->second->getLayerType();
    }
};

bool cudaAvailable() {
    int deviceCount = 0;
    return cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount > 0;
}

uint32_t countLayerType(Network& network, const string& type) {
    uint32_t count = 0;
    for (uint32_t i = 0; i < network.getNumLayers(); ++i) count += network.getLayer(i)->getLayerType() == type;
    return count;
}

// The loss layer in the network (the public loss is a composite of it and its reporting layers).
shared_ptr<Loss> findLossOfType(Network& network, const string& type) {
    shared_ptr<Loss> found;
    for (uint32_t i = 0; i < network.getNumLayers(); ++i) {
        if (network.getLayer(i)->getLayerType() != type) continue;
        EXPECT_EQ(found, nullptr) << "more than one " << type;
        found = dynamic_pointer_cast<Loss>(network.getLayer(i));
    }
    return found;
}

vector<float> toHost(const Impl::Tensor& tensor) {
    EXPECT_EQ(tensor.getDataType(), DataType::FP32);
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor host = tensor.clone(cpu);
    Stream stream = Stream::getNextDownloadStream(0);
    host.copyFromAsync(tensor, stream);
    stream.synchronize();
    const float* p = host.getMemPtr<float>();
    return vector<float>(p, p + tensor.getTotalNumElements());
}

Impl::Tensor hostTensor(DataType dataType, vector<uint64_t> dimensions) {
    return Impl::Tensor(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), Impl::TensorDescriptor(dataType, dimensions));
}

vector<float> testLogits() {
    vector<float> logits(kRows * kClasses);
    for (uint32_t i = 0; i < logits.size(); ++i) logits[i] = 0.37f * static_cast<float>((i * 7) % 11) - 1.6f;
    return logits;
}

// Soft labels (rows summing to 1).
vector<float> testDenseLabels() {
    vector<float> labels(kRows * kClasses, 0.0f);
    for (uint32_t r = 0; r < kRows; ++r) {
        labels[r * kClasses + r] = 0.7f;
        labels[r * kClasses + (r + 2) % kClasses] = 0.3f;
    }
    return labels;
}

vector<double> softmaxRow(const float* z) {
    double m = -numeric_limits<double>::infinity();
    for (uint64_t c = 0; c < kClasses; ++c) m = max(m, static_cast<double>(z[c]));
    double s = 0.0;
    for (uint64_t c = 0; c < kClasses; ++c) s += exp(static_cast<double>(z[c]) - m);
    vector<double> p(kClasses);
    for (uint64_t c = 0; c < kClasses; ++c) p[c] = exp(static_cast<double>(z[c]) - m) / s;
    return p;
}

struct DenseNetwork {
    Tensor logits;
    Tensor labels;
    shared_ptr<CategoricalCrossEntropy> loss;
};

DenseNetwork buildDense(Network& network,
                        DataType logitsType,
                        DataType labelsType,
                        Loss::LossShape shape,
                        bool predictionsOutput) {
    DenseNetwork d;
    d.logits = NetworkInput::Builder().network(network).name("logits").dimensions({kClasses}).dataType(logitsType).build()
                   .getFeatureOutput().value();
    d.labels = NetworkInput::Builder().network(network).name("labels").dimensions({kClasses}).dataType(labelsType).build()
                   .getFeatureOutput().value();
    CategoricalCrossEntropy::Builder builder;
    builder.network(network).predictions(d.logits).labels(d.labels);
    switch (shape) {
        case Loss::LossShape::BATCH: builder.reportsBatchLoss(); break;
        case Loss::LossShape::PER_EXAMPLE: builder.reportsPerExampleLoss(); break;
        case Loss::LossShape::NONE: builder.reportsNoLoss(); break;
        case Loss::LossShape::RAW: builder.reportsRawLoss(); break;
        case Loss::LossShape::PER_OUTPUT: builder.reportsPerOutputLoss(); break;
    }
    d.loss = make_shared<CategoricalCrossEntropy>(builder.build());
    if (shape != Loss::LossShape::NONE)
        NetworkOutput::Builder().network(network).name("loss").inputTensor(d.loss->getLoss()).dataType(DataType::FP32).build();
    if (predictionsOutput)
        NetworkOutput::Builder().network(network).name("predictions").inputTensor(d.loss->getPredictions()).dataType(DataType::FP32)
            .build();
    return d;
}

}  // namespace

TEST(CategoricalCrossEntropyFused, DenseLabelsBuildOneLossOnTheLogitsWithItsProbabilitiesAsThePredictions) {
    for (Loss::LossShape shape : {Loss::LossShape::BATCH, Loss::LossShape::PER_EXAMPLE, Loss::LossShape::NONE}) {
        FusedTestNetwork network("cce_fused_structure");
        DenseNetwork d = buildDense(network, DataType::FP32, DataType::FP32, shape, /*predictionsOutput=*/true);
        EXPECT_EQ(countLayerType(network, "Softmax"), 0u);
        EXPECT_EQ(countLayerType(network, "TypeConverter"), 0u);
        shared_ptr<Loss> fused = findLossOfType(network, "CategoricalCrossEntropy");
        ASSERT_NE(fused, nullptr);
        EXPECT_TRUE(fused->architectureJson().at("logits_native").get<bool>());
        EXPECT_EQ(fused->getFeatureInput().value(), d.logits);
        ASSERT_TRUE(fused->getProbabilitiesOutput().has_value());
        EXPECT_EQ(d.loss->getPredictions(), fused->getProbabilitiesOutput().value());
        EXPECT_NE(d.loss->getPredictions(), d.logits);
        EXPECT_EQ(d.loss->getPredictions().getDimensions(), d.logits.getDimensions());
        EXPECT_EQ(d.loss->getPredictions().getDataType(), DataType::FP32);
        EXPECT_EQ(fused->getRawLoss().getDimensions(), (vector<uint64_t>{1}));  // one loss a row
        EXPECT_TRUE(fused->architectureJson().contains("probabilities_tensor"));
        EXPECT_EQ(network.evaluateGraphForTest(false), Network::StatusCode::SUCCESS) << "shape " << static_cast<int>(shape);
        EXPECT_EQ(network.drivingLayerTypeForTest(d.loss->getPredictions()), "CategoricalCrossEntropy");
    }
    // RAW and PER_OUTPUT report a loss a class: a CustomLoss on the logits, the predictions a Softmax of the logits
    // beside it (a Stub takes them where nothing else does).
    for (Loss::LossShape shape : {Loss::LossShape::RAW, Loss::LossShape::PER_OUTPUT}) {
        for (bool predictionsOutput : {true, false}) {
            FusedTestNetwork network("cce_per_class_structure");
            DenseNetwork d = buildDense(network, DataType::FP32, DataType::UINT8, shape, predictionsOutput);
            EXPECT_EQ(countLayerType(network, "CategoricalCrossEntropy"), 0u);
            EXPECT_EQ(countLayerType(network, "Softmax"), 1u);
            EXPECT_EQ(countLayerType(network, "Stub"), 1u);
            EXPECT_EQ(countLayerType(network, "TypeConverter"), 1u);  // UINT8 labels to FP32
            shared_ptr<Loss> loss = findLossOfType(network, "CustomLoss");
            ASSERT_NE(loss, nullptr);
            EXPECT_EQ(loss->getFeatureInput().value(), d.logits);
            EXPECT_EQ(loss->getRawLoss().getDimensions(), (vector<uint64_t>{kClasses}));  // a loss a class
            EXPECT_FALSE(loss->getProbabilitiesOutput().has_value());
            EXPECT_EQ(network.drivingLayerTypeForTest(d.loss->getPredictions()), "");  // indexes not built yet
            EXPECT_EQ(network.evaluateGraphForTest(false), Network::StatusCode::SUCCESS);
            EXPECT_EQ(network.drivingLayerTypeForTest(d.loss->getPredictions()), "Softmax");
        }
    }
    // The per-class form takes logits of any floating type (the expression reads them in FP32), not integer ones.
    for (DataType logitsDataType : {DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::BF16}) {
        Network network("cce_per_class_narrow");
        Tensor logits = NetworkInput::Builder().network(network).name("logits").dimensions({kClasses}).dataType(logitsDataType).build()
                            .getFeatureOutput().value();
        Tensor labels = NetworkInput::Builder().network(network).name("labels").dimensions({kClasses}).dataType(logitsDataType).build()
                            .getFeatureOutput().value();
        EXPECT_NO_THROW((void)CategoricalCrossEntropy::Builder().network(network).predictions(logits).labels(labels).reportsRawLoss().build());
    }
    {
        Network network("cce_per_class_int32");
        Tensor logits = NetworkInput::Builder().network(network).name("logits").dimensions({kClasses}).dataType(DataType::INT32).build()
                            .getFeatureOutput().value();
        Tensor labels = NetworkInput::Builder().network(network).name("labels").dimensions({kClasses}).dataType(DataType::FP32).build()
                            .getFeatureOutput().value();
        EXPECT_THROW((void)CategoricalCrossEntropy::Builder().network(network).predictions(logits).labels(labels).reportsRawLoss().build(),
                     runtime_error);
    }
}

TEST(CategoricalCrossEntropyFused, PerClassLossTrainsAndReportsOnTheExpressionPath) {
    if (!cudaAvailable()) GTEST_SKIP() << "CUDA device unavailable";
    for (Loss::LossShape shape : {Loss::LossShape::RAW, Loss::LossShape::PER_OUTPUT}) {
        SCOPED_TRACE(shape == Loss::LossShape::RAW ? "raw" : "per output");
        Network network("cce_per_class_training");
        DenseNetwork d = buildDense(network, DataType::FP32, DataType::FP32, shape, /*predictionsOutput=*/true);
        shared_ptr<Loss> customLoss = findLossOfType(network, "CustomLoss");
        ASSERT_NE(customLoss, nullptr);

        shared_ptr<PlacedNetwork> placed = network.place(kRows, /*inferenceOnly=*/false);
        ASSERT_NE(placed, nullptr);

        const vector<float> logits = testLogits();
        const vector<float> labels = testDenseLabels();
        Impl::Tensor logitsCpu = hostTensor(DataType::FP32, {kRows, kClasses});
        Impl::Tensor labelsCpu = hostTensor(DataType::FP32, {kRows, kClasses});
        copy(logits.begin(), logits.end(), logitsCpu.getMemPtr<float>());
        copy(labels.begin(), labels.end(), labelsCpu.getMemPtr<float>());
        Batch batch;
        batch.insert("logits", logitsCpu);
        batch.insert("labels", labelsCpu);
        map<string, Impl::Tensor> outputs;
        map<string, Event> ready;
        Event done = placed->submitBatch(0, batch, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        placed->synchronize();

        const vector<float> loss = toHost(outputs.at("loss"));
        const vector<float> predictions = toHost(outputs.at("predictions"));
        ASSERT_EQ(loss.size(), shape == Loss::LossShape::RAW ? kRows * kClasses : kClasses);
        vector<double> perOutput(kClasses, 0.0);
        for (uint32_t r = 0; r < kRows; ++r) {
            const vector<double> p = softmaxRow(&logits[r * kClasses]);
            for (uint64_t c = 0; c < kClasses; ++c) {
                const double want = -labels[r * kClasses + c] * log(p[c]);
                perOutput[c] += want / kRows;
                if (shape == Loss::LossShape::RAW) EXPECT_NEAR(loss[r * kClasses + c], want, 1e-5 * (1.0 + want)) << r << " " << c;
                EXPECT_NEAR(predictions[r * kClasses + c], p[c], 1e-6) << r << " " << c;
            }
        }
        if (shape == Loss::LossShape::PER_OUTPUT) {
            for (uint64_t c = 0; c < kClasses; ++c) EXPECT_NEAR(loss[c], perOutput[c], 1e-5 * (1.0 + perOutput[c])) << c;
        }
    }
}

TEST(CategoricalCrossEntropyFused, LabelsAreConvertedUnlessInTheLogitsTypeOrFp32) {
    struct Case {
        DataType logits;
        DataType labels;
        bool converted;
    };
    for (const Case& c : {Case{DataType::FP32, DataType::FP32, false}, Case{DataType::FP16, DataType::FP16, false},
                          Case{DataType::FP16, DataType::FP32, false}, Case{DataType::BF16, DataType::FP32, false},
                          Case{DataType::FP32, DataType::FP16, true}, Case{DataType::FP32, DataType::UINT8, true},
                          Case{DataType::FP16, DataType::BF16, true}, Case{DataType::BF16, DataType::UINT8, true}}) {
        FusedTestNetwork network("cce_fused_label_types");
        DenseNetwork d = buildDense(network, c.logits, c.labels, Loss::LossShape::BATCH, /*predictionsOutput=*/false);
        EXPECT_EQ(countLayerType(network, "TypeConverter"), c.converted ? 1u : 0u)
            << static_cast<int>(c.logits) << " " << static_cast<int>(c.labels);
        shared_ptr<Loss> fused = findLossOfType(network, "CategoricalCrossEntropy");
        ASSERT_NE(fused, nullptr);
        const DataType fusedLabels = fused->getLabels().getDataType();
        EXPECT_TRUE(fusedLabels == c.logits || fusedLabels == DataType::FP32);
        EXPECT_EQ(d.loss->getLabels(), d.labels);  // the public loss keeps the labels it was given
        // Predictions not consumed: the probabilities are no output of the graph (no dangling output).
        EXPECT_EQ(network.evaluateGraphForTest(false), Network::StatusCode::SUCCESS);
        EXPECT_FALSE(network.containsTensorForTest(fused->getProbabilitiesOutput().value()));
    }
}

TEST(CategoricalCrossEntropyFused, SparseLabelsPredictionsAreTheProbabilitiesAndLabelSmoothingIsCarried) {
    FusedTestNetwork network("sparse_ce_fused_structure");
    Tensor logits = NetworkInput::Builder().network(network).name("logits").dimensions({kClasses}).dataType(DataType::FP16).build()
                        .getFeatureOutput().value();
    Tensor labels = NetworkInput::Builder().network(network).name("labels").dimensions({1}).dataType(DataType::UINT16).build()
                        .getFeatureOutput().value();
    SparseCategoricalCrossEntropy loss = SparseCategoricalCrossEntropy::Builder()
                                             .network(network)
                                             .predictions(logits)
                                             .labels(labels)
                                             .numClasses(kClasses)
                                             .labelSmoothing(0.1f)
                                             .reportsBatchLoss()
                                             .build();
    EXPECT_FLOAT_EQ(loss.getLabelSmoothing(), 0.1f);
    shared_ptr<Loss> internal = findLossOfType(network, "SparseCategoricalCrossEntropy");
    ASSERT_NE(internal, nullptr);
    ASSERT_TRUE(internal->getProbabilitiesOutput().has_value());
    EXPECT_EQ(loss.getPredictions(), internal->getProbabilitiesOutput().value());
    EXPECT_EQ(loss.getPredictions().getDataType(), DataType::FP16);
    EXPECT_FLOAT_EQ(internal->architectureJson().at("label_smoothing").get<float>(), 0.1f);
    NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(DataType::FP32).build();
    EXPECT_EQ(network.evaluateGraphForTest(false), Network::StatusCode::SUCCESS);

    for (float bad : {-0.1f, 1.5f, numeric_limits<float>::quiet_NaN()}) {
        SparseCategoricalCrossEntropy::Builder builder;
        EXPECT_THROW(builder.labelSmoothing(bad), invalid_argument) << bad;
    }
    // Without smoothing the json still holds label_smoothing, as 0.
    Network plain("sparse_ce_no_smoothing");
    Tensor plainLogits = NetworkInput::Builder().network(plain).name("logits").dimensions({kClasses}).dataType(DataType::FP32).build()
                             .getFeatureOutput().value();
    Tensor plainLabels = NetworkInput::Builder().network(plain).name("labels").dimensions({1}).dataType(DataType::UINT8).build()
                             .getFeatureOutput().value();
    (void)SparseCategoricalCrossEntropy::Builder().network(plain).predictions(plainLogits).labels(plainLabels).numClasses(kClasses)
        .reportsNoLoss().build();
    shared_ptr<Loss> plainInternal = findLossOfType(plain, "SparseCategoricalCrossEntropy");
    ASSERT_NE(plainInternal, nullptr);
    EXPECT_FLOAT_EQ(plainInternal->architectureJson().at("label_smoothing").get<float>(), 0.0f);
}

TEST(CategoricalCrossEntropyFused, InferenceOfALoadedArtifactReSourcesTheConsumedProbabilitiesFromASoftmax) {
    for (bool sparse : {false, true}) {
        FusedTestNetwork network("cce_fused_pruning");
        Tensor predictions;
        Tensor logits = NetworkInput::Builder().network(network).name("logits").dimensions({kClasses}).dataType(DataType::FP16).build()
                            .getFeatureOutput().value();
        if (sparse) {
            Tensor labels = NetworkInput::Builder().network(network).name("labels").dimensions({1}).dataType(DataType::UINT8).build()
                                .getFeatureOutput().value();
            SparseCategoricalCrossEntropy loss = SparseCategoricalCrossEntropy::Builder().network(network).predictions(logits)
                                                     .labels(labels).numClasses(kClasses).reportsBatchLoss().build();
            NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(DataType::FP32).build();
            predictions = loss.getPredictions();
        } else {
            Tensor labels = NetworkInput::Builder().network(network).name("labels").dimensions({kClasses}).dataType(DataType::FP16)
                                .build().getFeatureOutput().value();
            CategoricalCrossEntropy loss =
                CategoricalCrossEntropy::Builder().network(network).predictions(logits).labels(labels).reportsBatchLoss().build();
            NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(DataType::FP32).build();
            predictions = loss.getPredictions();
        }
        NetworkOutput::Builder().network(network).name("predictions").inputTensor(predictions).dataType(DataType::FP32).build();
        const string lossType = sparse ? "SparseCategoricalCrossEntropy" : "CategoricalCrossEntropy";

        // In-process, training or inference: the loss drives its predictions.
        EXPECT_EQ(network.evaluateGraphForTest(false), Network::StatusCode::SUCCESS);
        EXPECT_EQ(network.drivingLayerTypeForTest(predictions), lossType);
        EXPECT_EQ(network.evaluateGraphForTest(true), Network::StatusCode::SUCCESS);
        EXPECT_EQ(network.drivingLayerTypeForTest(predictions), lossType);

        // A loaded artifact placed for inference: the loss is pruned, a Softmax of the logits drives the same tensor.
        network.markLoadedFromArchiveForTest();
        EXPECT_EQ(network.evaluateGraphForTest(true), Network::StatusCode::SUCCESS);
        EXPECT_EQ(network.drivingLayerTypeForTest(predictions), "Softmax");
        EXPECT_TRUE(network.containsTensorForTest(predictions));
        EXPECT_TRUE(network.containsTensorForTest(logits));
        shared_ptr<Loss> loss = findLossOfType(network, lossType);
        ASSERT_NE(loss, nullptr);
        EXPECT_FALSE(network.containsTensorForTest(loss->getRawLoss()));
        EXPECT_EQ(network.drivingLayerTypeForTest(loss->getRawLoss()), "");

        // Placed for training again: the loss drives them again.
        EXPECT_EQ(network.evaluateGraphForTest(false), Network::StatusCode::SUCCESS);
        EXPECT_EQ(network.drivingLayerTypeForTest(predictions), lossType);
    }
}

TEST(CategoricalCrossEntropyFused, DenseTrainingPassReportsTheLossThePredictionsAndTheGradient) {
    if (!cudaAvailable()) GTEST_SKIP() << "CUDA device unavailable";
    for (bool predictionsOutput : {true, false}) {
        SCOPED_TRACE(predictionsOutput ? "predictions consumed" : "predictions not consumed");
        Network network("cce_fused_training");
        DenseNetwork d = buildDense(network, DataType::FP32, DataType::FP32, Loss::LossShape::PER_EXAMPLE, predictionsOutput);
        shared_ptr<Loss> fused = findLossOfType(network, "CategoricalCrossEntropy");
        ASSERT_NE(fused, nullptr);

        shared_ptr<PlacedNetwork> placed = network.place(kRows, /*inferenceOnly=*/false);
        ASSERT_NE(placed, nullptr);
        auto physical = dynamic_pointer_cast<Impl::CategoricalCrossEntropyWithLogits>(
            placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(fused->getId()));
        ASSERT_NE(physical, nullptr);

        const vector<float> logits = testLogits();
        const vector<float> labels = testDenseLabels();
        Impl::Tensor logitsCpu = hostTensor(DataType::FP32, {kRows, kClasses});
        Impl::Tensor labelsCpu = hostTensor(DataType::FP32, {kRows, kClasses});
        copy(logits.begin(), logits.end(), logitsCpu.getMemPtr<float>());
        copy(labels.begin(), labels.end(), labelsCpu.getMemPtr<float>());
        Batch batch;
        batch.insert("logits", logitsCpu);
        batch.insert("labels", labelsCpu);
        map<string, Impl::Tensor> outputs;
        map<string, Event> ready;
        Event done = placed->submitBatch(0, batch, outputs, ready, /*isInferenceOnly=*/false);
        done.synchronize();
        placed->synchronize();

        const vector<float> loss = toHost(outputs.at("loss"));
        ASSERT_EQ(loss.size(), kRows);
        const double scale = Impl::Loss::getLossScalingFactor();
        ASSERT_TRUE(physical->getErrorOutput().has_value());
        const vector<float> gradient = toHost(physical->getErrorOutput().value());
        vector<float> predictions;
        if (predictionsOutput) predictions = toHost(outputs.at("predictions"));
        EXPECT_EQ(outputs.count("predictions"), predictionsOutput ? 1u : 0u);
        for (uint32_t r = 0; r < kRows; ++r) {
            const vector<double> p = softmaxRow(&logits[r * kClasses]);
            double want = 0.0;
            for (uint64_t c = 0; c < kClasses; ++c) want -= labels[r * kClasses + c] * log(p[c]);
            EXPECT_NEAR(loss[r], want, 1e-5 * (1.0 + want)) << "row " << r;
            for (uint64_t c = 0; c < kClasses; ++c) {
                EXPECT_NEAR(gradient[r * kClasses + c], (p[c] - labels[r * kClasses + c]) * scale, 1e-5 * scale) << r << " " << c;
                if (predictionsOutput) EXPECT_NEAR(predictions[r * kClasses + c], p[c], 1e-6) << r << " " << c;
            }
        }
    }
}

TEST(CategoricalCrossEntropyFused, SparseLabelSmoothingReachesTheKernelAndThePredictionsAreTheProbabilities) {
    if (!cudaAvailable()) GTEST_SKIP() << "CUDA device unavailable";
    constexpr float epsilon = 0.2f;
    Network network("sparse_ce_fused_smoothing");
    Tensor logits = NetworkInput::Builder().network(network).name("logits").dimensions({kClasses}).dataType(DataType::FP32).build()
                        .getFeatureOutput().value();
    Tensor labels = NetworkInput::Builder().network(network).name("labels").dimensions({1}).dataType(DataType::UINT32).build()
                        .getFeatureOutput().value();
    SparseCategoricalCrossEntropy loss = SparseCategoricalCrossEntropy::Builder()
                                             .network(network)
                                             .predictions(logits)
                                             .labels(labels)
                                             .numClasses(kClasses)
                                             .labelSmoothing(epsilon)
                                             .reportsPerExampleLoss()
                                             .build();
    NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(DataType::FP32).build();
    NetworkOutput::Builder().network(network).name("predictions").inputTensor(loss.getPredictions()).dataType(DataType::FP32).build();
    shared_ptr<Loss> internal = findLossOfType(network, "SparseCategoricalCrossEntropy");
    ASSERT_NE(internal, nullptr);

    shared_ptr<PlacedNetwork> placed = network.place(kRows, /*inferenceOnly=*/false);
    ASSERT_NE(placed, nullptr);
    auto physical = dynamic_pointer_cast<Impl::SparseCategoricalCrossEntropyWithLogits>(
        placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(internal->getId()));
    ASSERT_NE(physical, nullptr);
    EXPECT_FLOAT_EQ(physical->getLabelSmoothing(), epsilon);

    const vector<float> logitValues = testLogits();
    const vector<uint32_t> labelValues{1, 4, 0};
    Impl::Tensor logitsCpu = hostTensor(DataType::FP32, {kRows, kClasses});
    Impl::Tensor labelsCpu = hostTensor(DataType::UINT32, {kRows, 1});
    copy(logitValues.begin(), logitValues.end(), logitsCpu.getMemPtr<float>());
    copy(labelValues.begin(), labelValues.end(), labelsCpu.getMemPtr<uint32_t>());
    Batch batch;
    batch.insert("logits", logitsCpu);
    batch.insert("labels", labelsCpu);
    map<string, Impl::Tensor> outputs;
    map<string, Event> ready;
    Event done = placed->submitBatch(0, batch, outputs, ready, /*isInferenceOnly=*/false);
    done.synchronize();
    placed->synchronize();

    const vector<float> lossValues = toHost(outputs.at("loss"));
    const vector<float> predictions = toHost(outputs.at("predictions"));
    const vector<float> gradient = toHost(physical->getErrorOutput().value());
    const double scale = Impl::Loss::getLossScalingFactor();
    ASSERT_EQ(lossValues.size(), kRows);
    for (uint32_t r = 0; r < kRows; ++r) {
        const vector<double> p = softmaxRow(&logitValues[r * kClasses]);
        double want = 0.0;
        for (uint64_t c = 0; c < kClasses; ++c) {
            const double target = (c == labelValues[r] ? 1.0 - epsilon : 0.0) + epsilon / kClasses;
            want -= target * log(p[c]);
            EXPECT_NEAR(gradient[r * kClasses + c], (p[c] - target) * scale, 1e-5 * scale) << r << " " << c;
            EXPECT_NEAR(predictions[r * kClasses + c], p[c], 1e-6) << r << " " << c;
        }
        EXPECT_NEAR(lossValues[r], want, 1e-5 * (1.0 + want)) << "row " << r;
    }
}

TEST(CategoricalCrossEntropyFused, LoadedArtifactPlacedForInferenceKeepsThePredictionsFromASoftmax) {
    if (!cudaAvailable()) GTEST_SKIP() << "CUDA device unavailable";
    for (bool sparse : {false, true}) {
        SCOPED_TRACE(sparse ? "sparse labels" : "dense labels");
        Network network(sparse ? "sparse_ce_fused_saved" : "cce_fused_saved");
        Tensor logits = NetworkInput::Builder().network(network).name("logits").dimensions({kClasses}).dataType(DataType::FP32).build()
                            .getFeatureOutput().value();
        Tensor predictionsTensor;
        if (sparse) {
            Tensor labels = NetworkInput::Builder().network(network).name("labels").dimensions({1}).dataType(DataType::UINT8).build()
                                .getFeatureOutput().value();
            SparseCategoricalCrossEntropy loss = SparseCategoricalCrossEntropy::Builder()
                                                     .network(network)
                                                     .predictions(logits)
                                                     .labels(labels)
                                                     .numClasses(kClasses)
                                                     .labelSmoothing(0.1f)
                                                     .reportsBatchLoss()
                                                     .build();
            NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(DataType::FP32).build();
            predictionsTensor = loss.getPredictions();
        } else {
            Tensor labels = NetworkInput::Builder().network(network).name("labels").dimensions({kClasses}).dataType(DataType::UINT8)
                                .build().getFeatureOutput().value();
            CategoricalCrossEntropy loss =
                CategoricalCrossEntropy::Builder().network(network).predictions(logits).labels(labels).reportsBatchLoss().build();
            NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(DataType::FP32).build();
            predictionsTensor = loss.getPredictions();
        }
        NetworkOutput::Builder().network(network).name("predictions").inputTensor(predictionsTensor).dataType(DataType::FP32).build();

        const auto now = chrono::steady_clock::now().time_since_epoch().count();
        const filesystem::path archive =
            filesystem::temp_directory_path() / (string("thor_ce_fused_") + (sparse ? "sparse_" : "dense_") + to_string(now));
        filesystem::remove_all(archive);
        network.save(archive.string(), /*overwrite=*/true);

        Network loaded(sparse ? "sparse_ce_fused_saved" : "cce_fused_saved");
        ASSERT_NO_THROW(loaded.load(archive.string()));
        shared_ptr<Loss> loadedLoss = findLossOfType(loaded, sparse ? "SparseCategoricalCrossEntropy" : "CategoricalCrossEntropy");
        ASSERT_NE(loadedLoss, nullptr);
        ASSERT_TRUE(loadedLoss->getProbabilitiesOutput().has_value());
        EXPECT_EQ(loadedLoss->getProbabilitiesOutput()->getOriginalId(), predictionsTensor.getOriginalId());
        if (sparse) {
            EXPECT_FLOAT_EQ(dynamic_pointer_cast<CategoricalCrossEntropy>(loadedLoss)->getLabelSmoothing(), 0.1f);
        }

        const vector<float> logitValues = testLogits();
        Impl::Tensor logitsCpu = hostTensor(DataType::FP32, {kRows, kClasses});
        copy(logitValues.begin(), logitValues.end(), logitsCpu.getMemPtr<float>());

        // Inference: the loss and the labels are pruned; the predictions come from a Softmax of the logits.
        {
            shared_ptr<PlacedNetwork> placed = loaded.place(kRows, /*inferenceOnly=*/true);
            ASSERT_NE(placed, nullptr);
            Batch batch;
            batch.insert("logits", logitsCpu);
            map<string, Impl::Tensor> outputs;
            map<string, Event> ready;
            Event done = placed->submitBatch(0, batch, outputs, ready, /*isInferenceOnly=*/true);
            done.synchronize();
            placed->synchronize();
            EXPECT_EQ(outputs.count("loss"), 0u);
            ASSERT_EQ(outputs.count("predictions"), 1u);
            const vector<float> predictions = toHost(outputs.at("predictions"));
            for (uint32_t r = 0; r < kRows; ++r) {
                const vector<double> p = softmaxRow(&logitValues[r * kClasses]);
                for (uint64_t c = 0; c < kClasses; ++c) EXPECT_NEAR(predictions[r * kClasses + c], p[c], 1e-6) << r << " " << c;
            }
        }

        // The graph is fixed at the first placement: this network, pruned for inference, refuses a training placement.
        {
            EXPECT_THROW((void)loaded.place(kRows, /*inferenceOnly=*/false), logic_error);
        }

        // Training placement of the archive loaded again: the predictions come from the loss.
        Network loadedForTraining(sparse ? "sparse_ce_fused_saved" : "cce_fused_saved");
        ASSERT_NO_THROW(loadedForTraining.load(archive.string()));
        {
            shared_ptr<PlacedNetwork> placed = loadedForTraining.place(kRows, /*inferenceOnly=*/false);
            ASSERT_NE(placed, nullptr);
            Batch batch;
            batch.insert("logits", logitsCpu);
            Impl::Tensor labelsCpu = sparse ? hostTensor(DataType::UINT8, {kRows, 1}) : hostTensor(DataType::UINT8, {kRows, kClasses});
            uint8_t* l = labelsCpu.getMemPtr<uint8_t>();
            for (uint64_t i = 0; i < labelsCpu.getTotalNumElements(); ++i) l[i] = sparse ? static_cast<uint8_t>(i % kClasses) : (i % 4 == 0);
            batch.insert("labels", labelsCpu);
            map<string, Impl::Tensor> outputs;
            map<string, Event> ready;
            Event done = placed->submitBatch(0, batch, outputs, ready, /*isInferenceOnly=*/false);
            done.synchronize();
            placed->synchronize();
            ASSERT_EQ(outputs.count("loss"), 1u);
            const vector<float> predictions = toHost(outputs.at("predictions"));
            for (uint32_t r = 0; r < kRows; ++r) {
                const vector<double> p = softmaxRow(&logitValues[r * kClasses]);
                for (uint64_t c = 0; c < kClasses; ++c) EXPECT_NEAR(predictions[r * kClasses + c], p[c], 1e-6) << r << " " << c;
            }
        }
        filesystem::remove_all(archive);
    }
}

// FP8 logits run the fused loss in FP8 (no converter: dense labels in the logits' type, sparse labels without
// smoothing): the predictions (the probabilities) are FP16, the gradient FP8. Trained, saved, loaded and placed for
// inference, where the predictions come from the loss-owned Softmax of the FP8 logits (FP16, the loss's kernel).
TEST(CategoricalCrossEntropyFused, Fp8LogitsTrainSaveAndInferWithFp16Predictions) {
    if (!cudaAvailable()) GTEST_SKIP() << "CUDA device unavailable";
    for (DataType dtype : {DataType::FP8_E4M3, DataType::FP8_E5M2}) {
        for (bool sparse : {false, true}) {
            SCOPED_TRACE(string(dtype == DataType::FP8_E4M3 ? "e4m3 " : "e5m2 ") + (sparse ? "sparse labels" : "dense labels"));
            Network network("ce_fused_fp8");
            Tensor logits = NetworkInput::Builder().network(network).name("logits").dimensions({kClasses}).dataType(dtype).build()
                                .getFeatureOutput().value();
            Tensor predictionsTensor;
            if (sparse) {
                Tensor labels = NetworkInput::Builder().network(network).name("labels").dimensions({1}).dataType(DataType::UINT8).build()
                                    .getFeatureOutput().value();
                SparseCategoricalCrossEntropy loss =
                    SparseCategoricalCrossEntropy::Builder().network(network).predictions(logits).labels(labels).numClasses(kClasses).reportsPerExampleLoss().build();
                NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(DataType::FP32).build();
                predictionsTensor = loss.getPredictions();
            } else {
                Tensor labels = NetworkInput::Builder().network(network).name("labels").dimensions({kClasses}).dataType(dtype).build()
                                    .getFeatureOutput().value();
                CategoricalCrossEntropy loss =
                    CategoricalCrossEntropy::Builder().network(network).predictions(logits).labels(labels).reportsPerExampleLoss().build();
                NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(DataType::FP32).build();
                predictionsTensor = loss.getPredictions();
            }
            EXPECT_EQ(predictionsTensor.getDataType(), DataType::FP16);
            EXPECT_EQ(countLayerType(network, "TypeConverter"), 0u);
            NetworkOutput::Builder().network(network).name("predictions").inputTensor(predictionsTensor).dataType(DataType::FP32).build();

            // The logits as FP8 stores them, and the floats they decode to.
            vector<float> logitValues = testLogits();
            Impl::Tensor logitsCpu = hostTensor(dtype, {kRows, kClasses});
            for (uint64_t i = 0; i < logitValues.size(); ++i) {
                if (dtype == DataType::FP8_E4M3) {
                    logitsCpu.getMemPtr<__nv_fp8_e4m3>()[i] = __nv_fp8_e4m3(logitValues[i]);
                    logitValues[i] = static_cast<float>(logitsCpu.getMemPtr<__nv_fp8_e4m3>()[i]);
                } else {
                    logitsCpu.getMemPtr<__nv_fp8_e5m2>()[i] = __nv_fp8_e5m2(logitValues[i]);
                    logitValues[i] = static_cast<float>(logitsCpu.getMemPtr<__nv_fp8_e5m2>()[i]);
                }
            }
            // One-hot labels: class (r * 3) % kClasses.
            Impl::Tensor labelsCpu = sparse ? hostTensor(DataType::UINT8, {kRows, 1}) : hostTensor(dtype, {kRows, kClasses});
            for (uint32_t r = 0; r < kRows; ++r) {
                const uint32_t hot = (r * 3) % kClasses;
                if (sparse) {
                    labelsCpu.getMemPtr<uint8_t>()[r] = static_cast<uint8_t>(hot);
                } else {
                    for (uint32_t c = 0; c < kClasses; ++c) {
                        const float y = c == hot ? 1.0f : 0.0f;
                        if (dtype == DataType::FP8_E4M3) labelsCpu.getMemPtr<__nv_fp8_e4m3>()[r * kClasses + c] = __nv_fp8_e4m3(y);
                        else labelsCpu.getMemPtr<__nv_fp8_e5m2>()[r * kClasses + c] = __nv_fp8_e5m2(y);
                    }
                }
            }
            auto expectPredictions = [&](const vector<float>& predictions) {
                for (uint32_t r = 0; r < kRows; ++r) {
                    const vector<double> p = softmaxRow(&logitValues[r * kClasses]);
                    for (uint64_t c = 0; c < kClasses; ++c) EXPECT_NEAR(predictions[r * kClasses + c], p[c], p[c] * 0x1p-10 + 1e-7) << r << " " << c;
                }
            };

            {
                shared_ptr<PlacedNetwork> placed = network.place(kRows, /*inferenceOnly=*/false);
                ASSERT_NE(placed, nullptr);
                shared_ptr<Loss> fused = findLossOfType(network, sparse ? "SparseCategoricalCrossEntropy" : "CategoricalCrossEntropy");
                ASSERT_NE(fused, nullptr);
                shared_ptr<Impl::Loss> physical = dynamic_pointer_cast<Impl::Loss>(placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(fused->getId()));
                ASSERT_NE(physical, nullptr);
                Batch batch;
                batch.insert("logits", logitsCpu);
                batch.insert("labels", labelsCpu);
                map<string, Impl::Tensor> outputs;
                map<string, Event> ready;
                Event done = placed->submitBatch(0, batch, outputs, ready, /*isInferenceOnly=*/false);
                done.synchronize();
                placed->synchronize();
                const vector<float> loss = toHost(outputs.at("loss"));
                ASSERT_EQ(loss.size(), kRows);
                for (uint32_t r = 0; r < kRows; ++r) {
                    const vector<double> p = softmaxRow(&logitValues[r * kClasses]);
                    const double want = -log(p[(r * 3) % kClasses]);
                    EXPECT_NEAR(loss[r], want, 1e-5 * (1.0 + want)) << "row " << r;
                }
                expectPredictions(toHost(outputs.at("predictions")));
                ASSERT_TRUE(physical->getErrorOutput().has_value());
                EXPECT_EQ(physical->getErrorOutput()->getDataType(), dtype);  // the gradient in FP8
                ASSERT_TRUE(physical->getProbabilitiesOutput().has_value());
                EXPECT_EQ(physical->getProbabilitiesOutput()->getDataType(), DataType::FP16);
            }

            const auto now = chrono::steady_clock::now().time_since_epoch().count();
            const filesystem::path archive = filesystem::temp_directory_path() / (string("thor_ce_fused_fp8_") + to_string(now));
            filesystem::remove_all(archive);
            network.save(archive.string(), /*overwrite=*/true);
            Network loaded("ce_fused_fp8");
            ASSERT_NO_THROW(loaded.load(archive.string()));
            {
                shared_ptr<PlacedNetwork> placed = loaded.place(kRows, /*inferenceOnly=*/true);
                ASSERT_NE(placed, nullptr);
                Batch batch;
                batch.insert("logits", logitsCpu);
                map<string, Impl::Tensor> outputs;
                map<string, Event> ready;
                Event done = placed->submitBatch(0, batch, outputs, ready, /*isInferenceOnly=*/true);
                done.synchronize();
                placed->synchronize();
                EXPECT_EQ(outputs.count("loss"), 0u);
                ASSERT_EQ(outputs.count("predictions"), 1u);
                expectPredictions(toHost(outputs.at("predictions")));
            }
            filesystem::remove_all(archive);
        }
    }
}
