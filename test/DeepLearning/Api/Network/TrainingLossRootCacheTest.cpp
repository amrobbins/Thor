// PlacedNetwork::submitBatch remembers, per stamp, which training loss roots it last applied and skips resolving and
// applying them again when the next batch asks for the same ones. These tests check that a repeated request still trains
// exactly what it asked for, that a different request is applied (and reports the same errors as before), and that a
// direct StampedNetwork::setActiveTrainingLossRoots call forgets the record.

#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "Utilities/Common/ScopedGpu.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using namespace Thor;
namespace Impl = ThorImplementation;

namespace {

constexpr uint32_t kBatch = 4;

// Two independent heads, each features_x -> FullyConnected(1, no bias, SGD) -> MSE against labels_x.
class TwoHeadNetwork {
   public:
    TwoHeadNetwork() : network("training_loss_root_cache") {
        headA = buildHead("a");
        headB = buildHead("b");
        vector<Event> initializationDone;
        placed = network.place(kBatch, initializationDone, /*inferenceOnly=*/false);
        if (placed == nullptr)
            throw runtime_error("TrainingLossRootCacheTest failed to place the network.");
        for (Event& event : initializationDone)
            event.synchronize();
        setWeight(headA, 1.0f);
        setWeight(headB, 1.0f);
    }

    struct Head {
        uint64_t fullyConnectedId = 0;
        Tensor rawLoss;
    };

    Impl::StampedNetwork& stamp() { return placed->getStampedNetwork(0); }

    // Trains one batch (features 1, labels 0) and waits for it.
    void train(const vector<Tensor>* roots) {
        Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
        Batch batch;
        for (const string suffix : {"a", "b"}) {
            Impl::Tensor features(cpu, Impl::TensorDescriptor(DataType::FP32, {kBatch, 1}));
            Impl::Tensor labels(cpu, Impl::TensorDescriptor(DataType::FP32, {kBatch, 1}));
            std::fill(features.getMemPtr<float>(), features.getMemPtr<float>() + kBatch, 1.0f);
            std::fill(labels.getMemPtr<float>(), labels.getMemPtr<float>() + kBatch, 0.0f);
            batch.insert("features_" + suffix, features);
            batch.insert("labels_" + suffix, labels);
        }
        map<string, Impl::Tensor> outputs;
        map<string, Event> outputReadyEvents;
        Event done = roots == nullptr
                         ? placed->submitBatch(0, batch, outputs, outputReadyEvents, /*isInferenceOnly=*/false)
                         : placed->submitBatch(0, batch, outputs, outputReadyEvents, /*isInferenceOnly=*/false, *roots);
        EXPECT_FALSE(ScopedGpuCurrentDeviceCache::isOpenOnThisThread());
        done.synchronize();
        for (auto& [name, event] : outputReadyEvents) {
            (void)name;
            event.synchronize();
        }
        placed->synchronize();
    }

    float weight(const Head& head) {
        Impl::Tensor storage = weightsStorage(head);
        Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
        Impl::Tensor host = storage.clone(cpu);
        Stream stream = Stream::getNextDownloadStream(0);
        host.copyFromAsync(storage, stream);
        stream.synchronize();
        return host.getMemPtr<float>()[0];
    }

    Network network;
    Head headA;
    Head headB;
    shared_ptr<PlacedNetwork> placed;

   private:
    Head buildHead(const string& suffix) {
        NetworkInput features =
            NetworkInput::Builder().network(network).name("features_" + suffix).dimensions({1}).dataType(DataType::FP32).build();
        NetworkInput labels =
            NetworkInput::Builder().network(network).name("labels_" + suffix).dimensions({1}).dataType(DataType::FP32).build();
        shared_ptr<Sgd> optimizer = Sgd::Builder().initialLearningRate(0.1f).decay(0.0f).momentum(0.0f).build();
        FullyConnected prediction = FullyConnected::Builder()
                                        .network(network)
                                        .featureInput(features.getFeatureOutput().value())
                                        .numOutputFeatures(1)
                                        .hasBias(false)
                                        .weightsDataType(DataType::FP32)
                                        .computeDataType(DataType::FP32)
                                        .outputDataType(DataType::FP32)
                                        .weightsOptimizer(optimizer)
                                        .noActivation()
                                        .build();
        MSE loss = MSE::Builder()
                       .network(network)
                       .predictions(prediction.getFeatureOutput().value())
                       .labels(labels.getFeatureOutput().value())
                       .lossDataType(DataType::FP32)
                       .build();
        NetworkOutput::Builder().network(network).name("loss_" + suffix).inputTensor(loss.getLoss()).dataType(DataType::FP32).build();
        return Head{prediction.getId(), loss.getRawLoss()};
    }

    Impl::Tensor weightsStorage(const Head& head) {
        auto physical = dynamic_pointer_cast<Impl::CustomLayer>(stamp().getPhysicalLayerFromApiLayer(head.fullyConnectedId));
        if (physical == nullptr)
            throw runtime_error("TrainingLossRootCacheTest could not find a physical FullyConnected layer.");
        shared_ptr<Impl::PhysicalParameter> weights = physical->getParameter("weights");
        if (weights == nullptr || !weights->getStorage().has_value())
            throw runtime_error("TrainingLossRootCacheTest could not access FullyConnected weights.");
        return weights->getStorage().value();
    }

    void setWeight(const Head& head, float value) {
        Impl::Tensor storage = weightsStorage(head);
        Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
        Impl::Tensor host = storage.clone(cpu);
        host.getMemPtr<float>()[0] = value;
        Stream stream = Stream::getNextUploadStream(0);
        storage.copyFromAsync(host, stream);
        stream.synchronize();
    }
};

vector<uint64_t> sortedIds(vector<uint64_t> ids) {
    std::sort(ids.begin(), ids.end());
    return ids;
}

}  // namespace

TEST(TrainingLossRootCache, AllRootsAppliedOnceAndBothHeadsKeepTraining) {
    TwoHeadNetwork net;
    const vector<uint64_t> bothIds = sortedIds({net.headA.rawLoss.getOriginalId(), net.headB.rawLoss.getOriginalId()});

    float a = net.weight(net.headA);
    float b = net.weight(net.headB);
    for (int batch = 0; batch < 3; ++batch) {
        net.train(nullptr);
        const Impl::StampedNetwork::AppliedTrainingLossRoots& applied = net.stamp().getAppliedTrainingLossRoots();
        EXPECT_TRUE(applied.valid);
        EXPECT_TRUE(applied.allNetworkRoots);
        EXPECT_EQ(applied.rawRootCount, 2u);
        EXPECT_EQ(net.placed->getActiveTrainingRawLossOriginalIdsForDebug(), bothIds);

        const float nextA = net.weight(net.headA);
        const float nextB = net.weight(net.headB);
        EXPECT_NE(nextA, a) << "batch " << batch;
        EXPECT_NE(nextB, b) << "batch " << batch;
        a = nextA;
        b = nextB;
    }
}

TEST(TrainingLossRootCache, ARepeatedSubsetKeepsTheOtherHeadOutAndAllRootsThenReportsTheReactivation) {
    TwoHeadNetwork net;
    const vector<Tensor> onlyA{net.headA.rawLoss};

    float a = net.weight(net.headA);
    const float b = net.weight(net.headB);
    for (int batch = 0; batch < 3; ++batch) {
        net.train(&onlyA);
        const Impl::StampedNetwork::AppliedTrainingLossRoots& applied = net.stamp().getAppliedTrainingLossRoots();
        EXPECT_TRUE(applied.valid);
        EXPECT_FALSE(applied.allNetworkRoots);
        EXPECT_EQ(applied.requestedOriginalIds, vector<uint64_t>{net.headA.rawLoss.getOriginalId()});
        EXPECT_EQ(applied.rawRootCount, 1u);
        EXPECT_EQ(net.placed->getActiveTrainingRawLossOriginalIdsForDebug(),
                  vector<uint64_t>{net.headA.rawLoss.getOriginalId()});

        const float nextA = net.weight(net.headA);
        EXPECT_NE(nextA, a) << "batch " << batch;
        EXPECT_EQ(net.weight(net.headB), b) << "batch " << batch;
        a = nextA;
    }

    // A different request is resolved and applied again: head B's path was pruned, so asking for every root reports
    // the reactivation exactly as it did before the record existed, and submits nothing.
    try {
        net.train(nullptr);
        FAIL() << "expected the pruned loss's reactivation to be reported";
    } catch (const std::logic_error& error) {
        EXPECT_NE(string(error.what()).find("Cannot reactivate a loss"), string::npos) << error.what();
    }
    EXPECT_FALSE(net.stamp().getAppliedTrainingLossRoots().valid);
    EXPECT_EQ(net.weight(net.headB), b);

    // The original request still works afterwards.
    net.train(&onlyA);
    EXPECT_TRUE(net.stamp().getAppliedTrainingLossRoots().valid);
    EXPECT_NE(net.weight(net.headA), a);
    EXPECT_EQ(net.weight(net.headB), b);
}

TEST(TrainingLossRootCache, ADirectSetActiveTrainingLossRootsCallForgetsTheRecord) {
    TwoHeadNetwork net;
    net.train(nullptr);
    ASSERT_TRUE(net.stamp().getAppliedTrainingLossRoots().valid);

    // Deactivates (and prunes) every loss behind the record's back.
    net.stamp().setActiveTrainingLossRoots({});
    EXPECT_FALSE(net.stamp().getAppliedTrainingLossRoots().valid);
    EXPECT_TRUE(net.placed->getActiveTrainingRawLossOriginalIdsForDebug().empty());

    // The same request as before is therefore applied again, and reports the reactivation instead of being skipped.
    EXPECT_THROW(net.train(nullptr), std::logic_error);
    EXPECT_TRUE(net.placed->getActiveTrainingRawLossOriginalIdsForDebug().empty());
}

TEST(TrainingLossRootCache, AnInferenceSubmitLeavesTheRecordAlone) {
    TwoHeadNetwork net;
    const vector<Tensor> onlyB{net.headB.rawLoss};
    net.train(&onlyB);
    ASSERT_TRUE(net.stamp().getAppliedTrainingLossRoots().valid);

    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Batch batch;
    for (const string suffix : {"a", "b"}) {
        Impl::Tensor features(cpu, Impl::TensorDescriptor(DataType::FP32, {kBatch, 1}));
        Impl::Tensor labels(cpu, Impl::TensorDescriptor(DataType::FP32, {kBatch, 1}));
        std::fill(features.getMemPtr<float>(), features.getMemPtr<float>() + kBatch, 1.0f);
        std::fill(labels.getMemPtr<float>(), labels.getMemPtr<float>() + kBatch, 0.0f);
        batch.insert("features_" + suffix, features);
        batch.insert("labels_" + suffix, labels);
    }
    map<string, Impl::Tensor> outputs;
    map<string, Event> outputReadyEvents;
    Event done = net.placed->submitBatch(0, batch, outputs, outputReadyEvents, /*isInferenceOnly=*/true);
    done.synchronize();
    net.placed->synchronize();

    const Impl::StampedNetwork::AppliedTrainingLossRoots& applied = net.stamp().getAppliedTrainingLossRoots();
    EXPECT_TRUE(applied.valid);
    EXPECT_FALSE(applied.allNetworkRoots);
    EXPECT_EQ(applied.requestedOriginalIds, vector<uint64_t>{net.headB.rawLoss.getOriginalId()});
    EXPECT_EQ(net.placed->getActiveTrainingRawLossOriginalIdsForDebug(),
              vector<uint64_t>{net.headB.rawLoss.getOriginalId()});
}
