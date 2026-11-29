#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"

#include <chrono>
#include <condition_variable>
#include <future>
#include <memory>
#include <atomic>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"
#include "Utilities/Common/PersistingL2Cache.h"
#include "Utilities/Common/SynchronizationDiagnostics.h"

#pragma GCC diagnostic ignored "-Wsign-compare"
#include "gtest/gtest.h"
#pragma GCC diagnostic pop

using namespace ThorImplementation;
using namespace std;

namespace {

struct HostGate {
    mutex mtx;
    condition_variable cv;
    bool released = false;
};

struct WaitForHostGateArgs : public HostFunctionArgsBase {
    explicit WaitForHostGateArgs(shared_ptr<HostGate> gate) : gate(std::move(gate)) {}
    shared_ptr<HostGate> gate;
};

void waitForHostGate(void *rawArgs) {
    auto *args = static_cast<WaitForHostGateArgs *>(rawArgs);
    unique_lock<mutex> lock(args->gate->mtx);
    args->gate->cv.wait(lock, [&] { return args->gate->released; });
}

void releaseHostGate(const shared_ptr<HostGate> &gate) {
    {
        lock_guard<mutex> lock(gate->mtx);
        gate->released = true;
    }
    gate->cv.notify_all();
}

class DelayedConnectedInputCaptureLayer : public Layer {
   public:
    explicit DelayedConnectedInputCaptureLayer(shared_ptr<HostGate> firstReadGate) : firstReadGate(std::move(firstReadGate)) {}

    void forward(std::optional<Tensor> forwardedFeatureInput, bool validationPass, uint32_t batchSize = 0) override {
        (void)validationPass;
        (void)batchSize;

        THOR_THROW_IF_FALSE(forwardedFeatureInput.has_value());
        THOR_THROW_IF_FALSE(featureInput.has_value());
        THOR_THROW_IF_FALSE(forwardedFeatureInput.value().getTensorId() == featureInput.value().getTensorId());

        forwardedTensorIds.push_back(forwardedFeatureInput.value().getTensorId());
        connectedTensorIds.push_back(featureInput.value().getTensorId());
        forwardedMemPtrs.push_back(forwardedFeatureInput.value().getMemPtr<void>());
        connectedMemPtrs.push_back(featureInput.value().getMemPtr<void>());
        THOR_THROW_IF_FALSE(forwardedMemPtrs.back() == connectedMemPtrs.back());

        if (captureOutputs.size() == invocationCount) {
            captureOutputs.push_back(featureInput.value().clone());
        }

        if (invocationCount == 0 && firstReadGate != nullptr) {
            stream.enqueueHostFunction(&waitForHostGate, std::make_unique<WaitForHostGateArgs>(firstReadGate));
        }

        // Intentionally copy from the connected featureInput member, not the forwarded argument.  That models a
        // stamped layer that captured the input tensor during connect/stamp and relies on Tensor backing indirection
        // to see later NetworkInput ping-pong swaps.
        captureOutputs[invocationCount].copyFromAsync(featureInput.value(), stream);
        ++invocationCount;
    }

    void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream inferStream) override {
        (void)inputTensor;
        (void)outputTensor;
        (void)inferStream;
        THOR_UNREACHABLE();
    }

    void backProp(std::optional<Tensor> dataIn,
                  std::optional<Tensor> errorIn,
                  std::optional<Tensor> errorOut,
                  Stream backPropStream) override {
        (void)dataIn;
        (void)errorIn;
        (void)errorOut;
        (void)backPropStream;
        THOR_UNREACHABLE();
    }

    void synchronize() { stream.synchronize(); }

    vector<float> readCapture(uint32_t index) const {
        THOR_THROW_IF_FALSE(index < captureOutputs.size());
        TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
        Tensor cpu(cpuPlacement, captureOutputs[index].getDescriptor());
        Stream downloadStream(captureOutputs[index].getPlacement());
        cpu.copyFromAsync(captureOutputs[index], downloadStream);
        downloadStream.synchronize();

        const float *mem = cpu.getMemPtr<float>();
        return vector<float>(mem, mem + cpu.getTotalNumElements());
    }

    uint32_t invocationCount = 0;
    vector<uint64_t> forwardedTensorIds;
    vector<uint64_t> connectedTensorIds;
    vector<void *> forwardedMemPtrs;
    vector<void *> connectedMemPtrs;

   private:
    shared_ptr<HostGate> firstReadGate;
    vector<Tensor> captureOutputs;
};

Tensor makeFilledGpuTensor(TensorDescriptor descriptor, float value, Stream stream) {
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum());
    Tensor tensor(gpuPlacement, descriptor);
    tensor.fill(value, stream);
    return tensor;
}

void expectAllEqual(const vector<float> &values, float expected) {
    for (uint32_t i = 0; i < values.size(); ++i) {
        ASSERT_EQ(values[i], expected) << "Mismatch at index " << i;
    }
}

class CopyTensorDeviceBatchMaterializer : public Thor::DeviceBatchMaterializer {
   public:
    explicit CopyTensorDeviceBatchMaterializer(Tensor source) : source(std::move(source)) {}

    TensorDescriptor getOutputDescriptor() const override { return source.getDescriptor(); }
    TensorPlacement getOutputPlacement() const override { return source.getPlacement(); }

    void enqueueMaterialization(Tensor& destination, Stream& destinationStream) const override {
        ++enqueueCount;
        destination.copyFromAsync(source, destinationStream);
    }

    uint32_t getEnqueueCount() const { return enqueueCount.load(); }

   private:
    Tensor source;
    mutable std::atomic<uint32_t> enqueueCount{0};
};

class AccessPolicyInspectingDeviceBatchMaterializer : public Thor::DeviceBatchMaterializer {
   public:
    AccessPolicyInspectingDeviceBatchMaterializer(
        Tensor source,
        std::optional<Thor::DeviceBatchAccessPolicy> accessPolicy,
        bool clearPolicyAfterInspection = false)
        : source(std::move(source)),
          accessPolicy(std::move(accessPolicy)),
          clearPolicyAfterInspection(clearPolicyAfterInspection) {}

    TensorDescriptor getOutputDescriptor() const override { return source.getDescriptor(); }
    TensorPlacement getOutputPlacement() const override { return source.getPlacement(); }
    std::optional<Thor::DeviceBatchAccessPolicy> getAccessPolicy() const override {
        return accessPolicy;
    }

    void enqueueMaterialization(Tensor& destination, Stream& destinationStream) const override {
        observedAttribute = {};
        observedStatus = cudaStreamGetAttribute(
            destinationStream.getStream(),
            cudaStreamAttributeAccessPolicyWindow,
            &observedAttribute);
        inspected = true;
        if (clearPolicyAfterInspection) {
            clearResult = ThorImplementation::tryClearPersistingL2AccessPolicyWindow(
                destinationStream.getGpuNum(), destinationStream.getStream());
        }
        destination.copyFromAsync(source, destinationStream);
    }

    bool didInspect() const { return inspected; }
    cudaError_t getObservedStatus() const { return observedStatus; }
    const cudaStreamAttrValue &getObservedAttribute() const { return observedAttribute; }
    const ThorImplementation::PersistingL2OperationResult &getClearResult() const { return clearResult; }

   private:
    Tensor source;
    std::optional<Thor::DeviceBatchAccessPolicy> accessPolicy;
    bool clearPolicyAfterInspection = false;
    mutable bool inspected = false;
    mutable cudaError_t observedStatus = cudaErrorUnknown;
    mutable cudaStreamAttrValue observedAttribute{};
    mutable ThorImplementation::PersistingL2OperationResult clearResult{};
};

class GatedCopyTensorDeviceBatchMaterializer : public Thor::DeviceBatchMaterializer {
   public:
    GatedCopyTensorDeviceBatchMaterializer(
        Tensor source,
        shared_ptr<HostGate> sourceReadGate)
        : source(std::move(source)), sourceReadGate(std::move(sourceReadGate)) {}

    TensorDescriptor getOutputDescriptor() const override { return source.getDescriptor(); }
    TensorPlacement getOutputPlacement() const override { return source.getPlacement(); }

    void enqueueMaterialization(Tensor& destination, Stream& destinationStream) const override {
        destinationStream.enqueueHostFunction(
            &waitForHostGate,
            std::make_unique<WaitForHostGateArgs>(sourceReadGate));
        destination.copyFromAsync(source, destinationStream);
    }

   private:
    Tensor source;
    shared_ptr<HostGate> sourceReadGate;
};

}  // namespace

// Ping-pong was backed out.
// TEST(NetworkInput, ConnectedInputCopySeesBackingSwapsAndInactiveBackingWaitsForPriorConsumers) {
//     if (MachineEvaluator::instance().getNumGpus() == 0) {
//         GTEST_SKIP() << "NetworkInput ping-pong synchronization test requires a GPU";
//     }
//
//     TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
//     TensorDescriptor descriptor(DataType::FP32, {4096});
//     Stream setupStream(0);
//
//     Tensor batch1 = makeFilledGpuTensor(descriptor, 1.0f, setupStream);
//     Tensor batch2 = makeFilledGpuTensor(descriptor, 2.0f, setupStream);
//     Tensor batch3 = makeFilledGpuTensor(descriptor, 3.0f, setupStream);
//     setupStream.synchronize();
//
//     auto firstReadGate = make_shared<HostGate>();
//     NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
//     DelayedConnectedInputCaptureLayer capture(firstReadGate);
//     input.connectToNextLayer(&capture);
//
//     // Batch 1 uses backing A.  Its downstream read is intentionally delayed on the compute stream.
//     input.forward(batch1, false, 1);
//
//     // Batch 2 uses backing B while batch 1 still has queued consumers of backing A.
//     input.forward(batch2, false, 1);
//
//     // Batch 3 wants to reuse backing A.  Correct synchronization queues the upload behind batch 1's reusable event
//     // instead of overwriting backing A before the delayed batch-1 consumer has copied from it.  It should still
//     // return immediately on the host because the wait is enqueued on the upload stream, not synchronized here.
//     auto thirdForward = async(launch::async, [&] { input.forward(batch3, false, 1); });
//     if (thirdForward.wait_for(chrono::seconds(2)) != future_status::ready) {
//         releaseHostGate(firstReadGate);
//         thirdForward.wait();
//         FAIL() << "NetworkInput::forward blocked the host while waiting for the inactive backing to become reusable";
//     }
//     try {
//         thirdForward.get();
//     } catch (...) {
//         releaseHostGate(firstReadGate);
//         throw;
//     }
//
//     releaseHostGate(firstReadGate);
//     capture.synchronize();
//
//     ASSERT_EQ(capture.invocationCount, 3u);
//     ASSERT_EQ(capture.forwardedTensorIds.size(), 3u);
//     ASSERT_EQ(capture.connectedTensorIds.size(), 3u);
//     ASSERT_EQ(capture.forwardedMemPtrs.size(), 3u);
//     ASSERT_EQ(capture.connectedMemPtrs.size(), 3u);
//
//     // The logical tensor identity is stable for an already-connected/stamped downstream layer.
//     EXPECT_EQ(capture.forwardedTensorIds[0], capture.forwardedTensorIds[1]);
//     EXPECT_EQ(capture.forwardedTensorIds[1], capture.forwardedTensorIds[2]);
//     EXPECT_EQ(capture.connectedTensorIds[0], capture.forwardedTensorIds[0]);
//     EXPECT_EQ(capture.connectedTensorIds[1], capture.forwardedTensorIds[1]);
//     EXPECT_EQ(capture.connectedTensorIds[2], capture.forwardedTensorIds[2]);
//
//     // The backing allocation alternates, and the third batch reuses the first backing only after the first consumer
//     // has completed.
//     EXPECT_NE(capture.connectedMemPtrs[0], capture.connectedMemPtrs[1]);
//     EXPECT_EQ(capture.connectedMemPtrs[0], capture.connectedMemPtrs[2]);
//
//     expectAllEqual(capture.readCapture(0), 1.0f);
//     expectAllEqual(capture.readCapture(1), 2.0f);
//     expectAllEqual(capture.readCapture(2), 3.0f);
// }

namespace {

class RuntimeForwardedInputCaptureLayer : public Layer {
   public:
    void forward(std::optional<Tensor> forwardedFeatureInput, bool validationPass, uint32_t batchSize = 0) override {
        (void)validationPass;
        THOR_THROW_IF_FALSE(forwardedFeatureInput.has_value());
        THOR_THROW_IF_FALSE(featureInput.has_value());

        forwardedBatchSizes.push_back(batchSize);
        forwardedTensorIds.push_back(forwardedFeatureInput.value().getTensorId());
        connectedTensorIds.push_back(featureInput.value().getTensorId());
        forwardedMemPtrs.push_back(forwardedFeatureInput.value().getMemPtr<void>());
        connectedMemPtrs.push_back(featureInput.value().getMemPtr<void>());

        TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
        Tensor cpuCopy(cpuPlacement, forwardedFeatureInput.value().getDescriptor());
        cpuCopy.copyFromAsync(forwardedFeatureInput.value(), stream);
        capturedCopies.push_back(cpuCopy);
        ++invocationCount;
    }

    void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream inferStream) override {
        (void)inputTensor;
        (void)outputTensor;
        (void)inferStream;
        THOR_UNREACHABLE();
    }

    void backProp(std::optional<Tensor> dataIn,
                  std::optional<Tensor> errorIn,
                  std::optional<Tensor> errorOut,
                  Stream backPropStream) override {
        (void)dataIn;
        (void)errorIn;
        (void)errorOut;
        (void)backPropStream;
        THOR_UNREACHABLE();
    }

    void synchronize() { stream.synchronize(); }

    vector<float> readCapture(uint32_t index) const {
        THOR_THROW_IF_FALSE(index < capturedCopies.size());
        // The copy into capturedCopies was enqueued on this layer's stream.  The
        // tests call synchronize() before reading, so the CPU tensor is ready.
        const float *mem = capturedCopies[index].getMemPtr<float>();
        return vector<float>(mem, mem + capturedCopies[index].getTotalNumElements());
    }

    uint32_t invocationCount = 0;
    vector<uint32_t> forwardedBatchSizes;
    vector<uint64_t> forwardedTensorIds;
    vector<uint64_t> connectedTensorIds;
    vector<void *> forwardedMemPtrs;
    vector<void *> connectedMemPtrs;

   private:
    vector<Tensor> capturedCopies;
};

class FixedOutputBackpropCaptureLayer : public Layer {
   public:
    explicit FixedOutputBackpropCaptureLayer(Tensor output) : output(std::move(output)) {}

    std::optional<Tensor> createFeatureOutputTensor() override { return output; }

    bool isBackPropStub() override { return false; }

    void backward(std::optional<Tensor> incomingErrorInput, uint32_t batchSize = 0) override {
        (void)batchSize;
        capturedErrors.push_back(incomingErrorInput);
    }

    void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream inferStream) override {
        (void)inputTensor;
        (void)outputTensor;
        (void)inferStream;
        THOR_UNREACHABLE();
    }

    void backProp(std::optional<Tensor> dataIn,
                  std::optional<Tensor> errorIn,
                  std::optional<Tensor> errorOut,
                  Stream backPropStream) override {
        (void)dataIn;
        (void)errorIn;
        (void)errorOut;
        (void)backPropStream;
        THOR_UNREACHABLE();
    }

    Tensor output;
    vector<std::optional<Tensor>> capturedErrors;
};

class BackpropSinkLayer : public Layer {
   public:
    void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream inferStream) override {
        (void)inputTensor;
        (void)outputTensor;
        (void)inferStream;
        THOR_UNREACHABLE();
    }

    void backProp(std::optional<Tensor> dataIn,
                  std::optional<Tensor> errorIn,
                  std::optional<Tensor> errorOut,
                  Stream backPropStream) override {
        (void)dataIn;
        (void)errorIn;
        (void)errorOut;
        (void)backPropStream;
        THOR_UNREACHABLE();
    }
};

}  // namespace

// Network composition primitive: a pass-through NetworkInput binds an upstream
// physical tensor before downstream layers are connected. The downstream layer
// therefore sees the upstream tensor's stable identity at connect/stamp time and
// at runtime; forward() no longer substitutes a different tensor later.
TEST(NetworkInput, PassThroughBindsSourceTensorIdentityBeforeDownstreamConnect) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput pass-through test requires a GPU";
    }

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    Stream setupStream(0);
    Tensor source = makeFilledGpuTensor(descriptor, 7.0f, setupStream);
    setupStream.synchronize();

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions(), NetworkInput::Mode::PassThrough, source);
    EXPECT_TRUE(input.isPassThrough());
    EXPECT_FALSE(input.requiresBatchInput());

    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);

    ASSERT_TRUE(input.getFeatureOutput().has_value());
    ASSERT_EQ(input.getFeatureOutput().value().getTensorId(), source.getTensorId());
    ASSERT_EQ(input.getFeatureOutput().value().getMemPtr<void>(), source.getMemPtr<void>());

    // These are intentionally no-ops for pass-through inputs; pass-through
    // composition must not allocate external-load staging slots.
    input.preallocateInputSlots(3);
    input.setActiveInputSlot(2);

    input.forward(source, false, 1);
    capture.synchronize();

    ASSERT_EQ(capture.invocationCount, 1u);
    ASSERT_EQ(capture.connectedTensorIds[0], source.getTensorId());
    ASSERT_EQ(capture.forwardedTensorIds[0], source.getTensorId());
    ASSERT_EQ(capture.connectedMemPtrs[0], source.getMemPtr<void>());
    ASSERT_EQ(capture.forwardedMemPtrs[0], source.getMemPtr<void>());
    expectAllEqual(capture.readCapture(0), 7.0f);
}

TEST(NetworkInput, PassThroughConnectsAndForwardsBackwardErrorAsIdentity) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput pass-through backward test requires a GPU";
    }

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    Stream setupStream(0);
    Tensor source = makeFilledGpuTensor(descriptor, 1.0f, setupStream);
    setupStream.synchronize();

    FixedOutputBackpropCaptureLayer producer(source);
    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions(), NetworkInput::Mode::PassThrough);
    BackpropSinkLayer sink;

    producer.connectToNextLayer(&input);
    ASSERT_TRUE(input.getErrorOutput().has_value());
    ASSERT_TRUE(producer.getErrorInput().has_value());
    const Tensor provisionalError = input.getErrorOutput().value();
    EXPECT_EQ(producer.getErrorInput().value(), provisionalError);

    input.connectToNextLayer(&sink);
    ASSERT_TRUE(sink.getErrorOutput().has_value());
    ASSERT_TRUE(input.getErrorInput().has_value());
    ASSERT_TRUE(input.getErrorOutput().has_value());
    ASSERT_TRUE(producer.getErrorInput().has_value());

    // The pass-through input is a differentiable identity edge: once the
    // downstream side exists, the provisional upstream error tensor is fused
    // into the downstream error tensor instead of materializing a copy.
    EXPECT_NE(provisionalError, sink.getErrorOutput().value());
    EXPECT_EQ(input.getErrorInput().value(), sink.getErrorOutput().value());
    EXPECT_EQ(input.getErrorOutput().value(), sink.getErrorOutput().value());
    EXPECT_EQ(producer.getErrorInput().value(), sink.getErrorOutput().value());

    input.backward(sink.getErrorOutput(), 1);

    ASSERT_EQ(producer.capturedErrors.size(), 1u);
    ASSERT_TRUE(producer.capturedErrors[0].has_value());
    EXPECT_EQ(producer.capturedErrors[0].value(), sink.getErrorOutput().value());
}

TEST(NetworkInput, ExternalLoadInputRemainsBackwardBoundary) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput backward-boundary test requires a GPU";
    }

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    BackpropSinkLayer sink;
    input.connectToNextLayer(&sink);

    EXPECT_FALSE(input.getErrorInput().has_value());
    EXPECT_FALSE(input.getErrorOutput().has_value());
    EXPECT_FALSE(sink.getErrorOutput().has_value());
}


// Default behavior remains conservative: regular NetworkInputs materialize into
// their owned feature tensor unless constructed in explicit pass-through mode.
TEST(NetworkInput, SamePlacementInputStillCopiesByDefault) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput same-placement default copy test requires a GPU";
    }

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    Stream setupStream(0);
    Tensor externalInput = makeFilledGpuTensor(descriptor, 3.0f, setupStream);
    setupStream.synchronize();

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    EXPECT_FALSE(input.isPassThrough());
    EXPECT_TRUE(input.requiresBatchInput());
    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);

    input.forward(externalInput, false, 1);
    capture.synchronize();

    ASSERT_EQ(capture.invocationCount, 1u);
    ASSERT_EQ(capture.forwardedTensorIds[0], input.getFeatureOutput().value().getTensorId());
    ASSERT_NE(capture.forwardedTensorIds[0], externalInput.getTensorId());
    EXPECT_EQ(capture.forwardedMemPtrs[0], input.getFeatureOutput().value().getMemPtr<void>());
    expectAllEqual(capture.readCapture(0), 3.0f);
}

// The network converts nothing at its inputs: an input of a type other than the NetworkInput's is refused, from the
// same placement or another, and nothing reaches the next layer.
TEST(NetworkInput, RefusesAnInputOfAnotherDataType) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput data type refusal test requires a GPU";
    }

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    NetworkInput input(gpuPlacement, DataType::FP32, std::vector<uint64_t>{4});
    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);

    for (const TensorPlacement placement : {gpuPlacement, cpuPlacement}) {
        Tensor fp16Input(placement, TensorDescriptor(DataType::FP16, {4}));
        try {
            input.forward(fp16Input, false, 1);
            FAIL() << "Expected NetworkInput to refuse an FP16 input to an FP32 NetworkInput";
        } catch (const std::invalid_argument &e) {
            EXPECT_NE(std::string(e.what()).find("takes fp32 values and was given fp16"), std::string::npos) << e.what();
        }
    }
    EXPECT_EQ(capture.invocationCount, 0u);
}

TEST(NetworkInput, DeviceLoadCopiesDirectlyWithoutAllocatingInputSlots) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput device-load test requires a GPU";
    }

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    Stream setupStream(0);
    Tensor deviceBatchTensor = makeFilledGpuTensor(descriptor, 5.0f, setupStream);
    setupStream.synchronize();

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);

    EXPECT_EQ(input.getNumInputSlots(), 0u);
    input.configureBatchInputPlacement(gpuPlacement);
    EXPECT_TRUE(input.isDeviceLoad());
    input.preallocateInputSlots(4);
    input.setActiveInputSlot(3);
    EXPECT_EQ(input.getNumInputSlots(), 0u);

    input.forward(deviceBatchTensor, false, 1);
    capture.synchronize();

    ASSERT_EQ(capture.invocationCount, 1u);
    ASSERT_EQ(capture.forwardedTensorIds[0], input.getFeatureOutput().value().getTensorId());
    ASSERT_NE(capture.forwardedTensorIds[0], deviceBatchTensor.getTensorId());
    EXPECT_EQ(capture.forwardedMemPtrs[0], input.getFeatureOutput().value().getMemPtr<void>());
    expectAllEqual(capture.readCapture(0), 5.0f);
}

TEST(NetworkInput, DeviceLoadCanFallBackToHostStagingBeforeSubmission) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput device-load fallback test requires a GPU";
    }

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);

    input.configureBatchInputPlacement(gpuPlacement);
    input.preallocateInputSlots(4);
    ASSERT_TRUE(input.isDeviceLoad());
    ASSERT_EQ(input.getNumInputSlots(), 0u);

    input.configureBatchInputPlacement(cpuPlacement);
    input.preallocateInputSlots(4);
    EXPECT_FALSE(input.isDeviceLoad());
    EXPECT_EQ(input.getNumInputSlots(), 4u);
}

TEST(NetworkInput, RepeatedPlacementConfigurationIsIdempotentButModeChangeWithSlotsIsRejected) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput placement reconfiguration test requires a GPU";
    }

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);

    input.configureBatchInputPlacement(cpuPlacement);
    input.preallocateInputSlots(4);
    ASSERT_EQ(input.getNumInputSlots(), 4u);

    EXPECT_NO_THROW(input.configureBatchInputPlacement(cpuPlacement));
    EXPECT_THROW(input.configureBatchInputPlacement(gpuPlacement), std::logic_error);
}

TEST(NetworkInput, HostBatchPlacementRetainsRequestedStagingRingDepth) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput staged-load test requires a GPU";
    }

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);

    EXPECT_EQ(input.getNumInputSlots(), 0u);
    input.configureBatchInputPlacement(cpuPlacement);
    EXPECT_FALSE(input.isDeviceLoad());
    input.preallocateInputSlots(4);
    EXPECT_EQ(input.getNumInputSlots(), 4u);
}

TEST(NetworkInput, PassThroughRejectsDifferentRuntimeTensor) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput pass-through validation test requires a GPU";
    }

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    Stream setupStream(0);
    Tensor source = makeFilledGpuTensor(descriptor, 1.0f, setupStream);
    Tensor differentSource = makeFilledGpuTensor(descriptor, 2.0f, setupStream);
    setupStream.synchronize();

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions(), NetworkInput::Mode::PassThrough, source);
    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);

    EXPECT_ANY_THROW(input.forward(differentSource, false, 1));
}

TEST(NetworkInput, PassThroughRejectsDescriptorOrPlacementMismatch) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput pass-through validation test requires a GPU";
    }

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    TensorDescriptor wrongDescriptor(DataType::FP32, {5});
    Tensor cpuSource(cpuPlacement, descriptor);
    Tensor gpuWrongShape(gpuPlacement, wrongDescriptor);

    EXPECT_ANY_THROW(NetworkInput(gpuPlacement, DataType::FP32, descriptor.getDimensions(), NetworkInput::Mode::PassThrough, cpuSource));
    EXPECT_ANY_THROW(NetworkInput(gpuPlacement, DataType::FP32, descriptor.getDimensions(), NetworkInput::Mode::PassThrough, gpuWrongShape));
}

TEST(NetworkInput, DeviceReferenceAppliesAndClearsMaterializerAccessPolicyBeforeMaterialization) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput access-policy test requires a GPU";
    }

    const ThorImplementation::PersistingL2Capabilities capabilities =
        ThorImplementation::queryPersistingL2Capabilities(0);
    if (!capabilities.query_succeeded || !capabilities.supported) {
        GTEST_SKIP() << "persisting L2 unavailable: " << capabilities.detail;
    }

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    Stream setupStream(0);
    Tensor source = makeFilledGpuTensor(descriptor, 6.0f, setupStream);
    setupStream.synchronize();
    const uint64_t sourceBytes = source.getDescriptor().getArraySizeInBytes();
    if (capabilities.max_access_policy_window_bytes < sourceBytes) {
        GTEST_SKIP() << "device access-policy window is smaller than the test source";
    }

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);
    input.configureBatchInputSource(
        Thor::BatchFieldSourceDescription::deviceReference(gpuPlacement));
    input.preallocateInputSlots(1);

    const Thor::DeviceBatchAccessPolicy policy{
        .deviceNum = 0,
        .tensorId = source.getTensorId(),
        .base = source.getMemPtr<void>(),
        .bytes = sourceBytes,
        .persistingHitRatio = 0.75f,
        .generation = 3,
    };
    auto withPolicy = std::make_shared<AccessPolicyInspectingDeviceBatchMaterializer>(
        source, policy);
    input.forward(Thor::DeviceBatchReference(withPolicy, 1), false, 1);
    ASSERT_TRUE(withPolicy->didInspect());
    ASSERT_EQ(withPolicy->getObservedStatus(), cudaSuccess);
    const cudaStreamAttrValue &applied = withPolicy->getObservedAttribute();
    EXPECT_EQ(applied.accessPolicyWindow.base_ptr, source.getMemPtr<void>());
    EXPECT_EQ(applied.accessPolicyWindow.num_bytes, sourceBytes);
    EXPECT_FLOAT_EQ(applied.accessPolicyWindow.hitRatio, 0.75f);
    EXPECT_EQ(applied.accessPolicyWindow.hitProp, cudaAccessPropertyPersisting);
    EXPECT_EQ(applied.accessPolicyWindow.missProp, cudaAccessPropertyStreaming);

    auto withoutPolicy = std::make_shared<AccessPolicyInspectingDeviceBatchMaterializer>(
        source, std::nullopt);
    input.forward(Thor::DeviceBatchReference(withoutPolicy, 1), false, 1);
    ASSERT_TRUE(withoutPolicy->didInspect());
    ASSERT_EQ(withoutPolicy->getObservedStatus(), cudaSuccess);
    EXPECT_EQ(withoutPolicy->getObservedAttribute().accessPolicyWindow.num_bytes, 0u);

    capture.synchronize();
    expectAllEqual(capture.readCapture(0), 6.0f);
    expectAllEqual(capture.readCapture(1), 6.0f);
}

TEST(NetworkInput, DeviceReferenceAccessPolicyCacheRefreshesWhenManagerGenerationChanges) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput access-policy cache test requires a GPU";
    }

    const ThorImplementation::PersistingL2Capabilities capabilities =
        ThorImplementation::queryPersistingL2Capabilities(0);
    if (!capabilities.query_succeeded || !capabilities.supported) {
        GTEST_SKIP() << "persisting L2 unavailable: " << capabilities.detail;
    }

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    Stream setupStream(0);
    Tensor source = makeFilledGpuTensor(descriptor, 7.0f, setupStream);
    setupStream.synchronize();
    const uint64_t sourceBytes = source.getDescriptor().getArraySizeInBytes();
    if (capabilities.max_access_policy_window_bytes < sourceBytes) {
        GTEST_SKIP() << "device access-policy window is smaller than the test source";
    }

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);
    input.configureBatchInputSource(
        Thor::BatchFieldSourceDescription::deviceReference(gpuPlacement));
    input.preallocateInputSlots(1);

    Thor::DeviceBatchAccessPolicy policy{
        .deviceNum = 0,
        .tensorId = source.getTensorId(),
        .base = source.getMemPtr<void>(),
        .bytes = sourceBytes,
        .persistingHitRatio = 0.75f,
        .generation = 21,
    };

    // First application installs the window. The materializer then clears the
    // raw CUDA attribute behind Stream's back, leaving only Stream's cached
    // key. That gives this test a direct way to distinguish no-op vs refresh.
    auto first = std::make_shared<AccessPolicyInspectingDeviceBatchMaterializer>(
        source, policy, true);
    input.forward(Thor::DeviceBatchReference(first, 1), false, 1);
    ASSERT_TRUE(first->didInspect());
    ASSERT_EQ(first->getObservedStatus(), cudaSuccess);
    EXPECT_EQ(first->getObservedAttribute().accessPolicyWindow.base_ptr, source.getMemPtr<void>());
    EXPECT_EQ(first->getObservedAttribute().accessPolicyWindow.num_bytes, sourceBytes);
    ASSERT_TRUE(first->getClearResult().succeeded()) << first->getClearResult().detail;

    // An identical source/generation is cached, so NetworkInput should not
    // issue another cudaStreamSetAttribute call. The raw attribute therefore
    // remains cleared for this test probe.
    auto sameGeneration = std::make_shared<AccessPolicyInspectingDeviceBatchMaterializer>(
        source, policy);
    input.forward(Thor::DeviceBatchReference(sameGeneration, 1), false, 1);
    ASSERT_TRUE(sameGeneration->didInspect());
    ASSERT_EQ(sameGeneration->getObservedStatus(), cudaSuccess);
    EXPECT_EQ(sameGeneration->getObservedAttribute().accessPolicyWindow.num_bytes, 0u);

    // A device-wide manager rebalance increments generation. Even if this
    // source's region and ratio happen to be unchanged, the new generation
    // must force a refresh of the stream attribute.
    ++policy.generation;
    auto nextGeneration = std::make_shared<AccessPolicyInspectingDeviceBatchMaterializer>(
        source, policy);
    input.forward(Thor::DeviceBatchReference(nextGeneration, 1), false, 1);
    ASSERT_TRUE(nextGeneration->didInspect());
    ASSERT_EQ(nextGeneration->getObservedStatus(), cudaSuccess);
    EXPECT_EQ(nextGeneration->getObservedAttribute().accessPolicyWindow.base_ptr, source.getMemPtr<void>());
    EXPECT_EQ(nextGeneration->getObservedAttribute().accessPolicyWindow.num_bytes, sourceBytes);
    EXPECT_FLOAT_EQ(nextGeneration->getObservedAttribute().accessPolicyWindow.hitRatio, 0.75f);

    capture.synchronize();
    expectAllEqual(capture.readCapture(0), 7.0f);
    expectAllEqual(capture.readCapture(1), 7.0f);
    expectAllEqual(capture.readCapture(2), 7.0f);
}

// A managed row-partition carrier's bytes are written by its stamp (from the batch metadata ring); the input waits for
// them, publishes the authoritative host partition on the carrier and copies nothing: it has no staging slots.
TEST(NetworkInput, ManagedCarrierPublishesHostPartitionAndCopiesNothing) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput managed carrier test requires a GPU";
    }

    constexpr uint64_t batchSize = 3;
    constexpr RowPartitionId logicalPartitionId = 0x6B000001ULL;
    const RowPartitionDescriptor descriptor(batchSize, 8, DataType::UINT32, 4);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    for (const bool activeCountOnly : {true, false}) {
        SCOPED_TRACE(activeCountOnly ? "active count" : "offsets");
        const vector<uint64_t> dimensions =
            activeCountOnly ? vector<uint64_t>{1} : descriptor.getOffsetsDescriptor().getDimensions();
        NetworkInput input(gpuPlacement, DataType::UINT32, dimensions);
        RuntimeForwardedInputCaptureLayer capture;
        input.connectToNextLayer(&capture);

        // The stamp's fill, on another stream: the input must wait for it.
        Tensor carrier = input.getFeatureOutput().value();
        Stream fillStream(0);
        carrier.fill(7.0, fillStream);
        Event filled = fillStream.putEvent();
        input.forwardManagedRowPartitionCarrier(
            false, descriptor, static_cast<uint32_t>(batchSize), {0, 1, 3, 6}, logicalPartitionId, filled);
        for (Event event : input.getSynchronizeEvents()) event.synchronize();
        EXPECT_EQ(input.getNumInputSlots(), 0u);

        RowPartitionRuntime published = RowPartitionRuntime::fromHostStateCarrier(carrier, descriptor);
        EXPECT_EQ(published.getRowPartitionId(), logicalPartitionId);
        if (activeCountOnly) EXPECT_FALSE(published.hasDeviceOffsetsRepresentation());
        EXPECT_EQ(published.requireHostOffsets(), (vector<uint64_t>{0, 1, 3, 6}));
        EXPECT_EQ(published.requireHostActiveValueCount(), 6u);
        EXPECT_EQ(published.requireHostMaxActiveRowLength(), 3u);

        Tensor downloaded(cpuPlacement, carrier.getDescriptor());
        Stream downloadStream(0);
        downloaded.copyFromAsync(carrier, downloadStream);
        downloadStream.synchronize();
        for (uint64_t i = 0; i < downloaded.getTotalNumElements(); ++i)
            EXPECT_EQ(downloaded.getMemPtr<uint32_t>()[i], 7u) << "the carrier's bytes are the stamp's, untouched";
    }
}

TEST(NetworkInput, DeviceReferenceUsesReferenceRingAndMaterializesDirectlyIntoFeatureOutput) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput device-reference test requires a GPU";
    }

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    Stream setupStream(0);
    Tensor firstSource = makeFilledGpuTensor(descriptor, 11.0f, setupStream);
    Tensor secondSource = makeFilledGpuTensor(descriptor, 22.0f, setupStream);
    Tensor replacementSource = makeFilledGpuTensor(descriptor, 33.0f, setupStream);
    setupStream.synchronize();

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);

    input.configureBatchInputSource(Thor::BatchFieldSourceDescription::deviceReference(gpuPlacement));
    EXPECT_TRUE(input.isDeviceReferenceLoad());
    input.preallocateInputSlots(3);
    EXPECT_EQ(input.getNumInputSlots(), 3u);

    auto firstMaterializer = std::make_shared<CopyTensorDeviceBatchMaterializer>(firstSource);
    std::weak_ptr<CopyTensorDeviceBatchMaterializer> firstWeak = firstMaterializer;
    Thor::DeviceBatchReference firstReference(firstMaterializer, 1);
    input.setActiveInputSlot(2);
    input.forward(firstReference, false, 1);
    capture.synchronize();
    EXPECT_EQ(firstMaterializer->getEnqueueCount(), 1u);
    expectAllEqual(capture.readCapture(0), 11.0f);

    // The selected ring slot owns the queued reference after the caller drops
    // its handles. A different slot must not release it.
    firstReference = Thor::DeviceBatchReference();
    firstMaterializer.reset();
    EXPECT_FALSE(firstWeak.expired());

    auto secondMaterializer = std::make_shared<CopyTensorDeviceBatchMaterializer>(secondSource);
    Thor::DeviceBatchReference secondReference(secondMaterializer, 1);
    input.setActiveInputSlot(1);
    input.forward(secondReference, false, 1);
    capture.synchronize();
    EXPECT_FALSE(firstWeak.expired());
    expectAllEqual(capture.readCapture(1), 22.0f);

    // Reusing slot two replaces its prior reference after the queue slot has
    // become available, releasing the old materializer without any tensor ring.
    auto replacementMaterializer = std::make_shared<CopyTensorDeviceBatchMaterializer>(replacementSource);
    Thor::DeviceBatchReference replacementReference(replacementMaterializer, 1);
    input.setActiveInputSlot(2);
    input.forward(replacementReference, false, 1);
    capture.synchronize();
    EXPECT_TRUE(firstWeak.expired());
    expectAllEqual(capture.readCapture(2), 33.0f);

    ASSERT_TRUE(input.getFeatureOutput().has_value());
    EXPECT_EQ(capture.forwardedTensorIds[0], input.getFeatureOutput().value().getTensorId());
    EXPECT_EQ(capture.forwardedMemPtrs[0], input.getFeatureOutput().value().getMemPtr<void>());
}

TEST(NetworkInput, DeviceReferenceForwardsValidExampleCountBelowPhysicalCapacity) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput partial device-reference test requires a GPU";
    }

    constexpr uint32_t physicalBatchCapacity = 4;
    constexpr uint32_t validExampleCount = 2;
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {physicalBatchCapacity, 3});
    Stream setupStream(0);
    Tensor source = makeFilledGpuTensor(descriptor, 5.0f, setupStream);
    setupStream.synchronize();

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);
    input.configureBatchInputSource(Thor::BatchFieldSourceDescription::deviceReference(gpuPlacement));

    auto materializer = std::make_shared<CopyTensorDeviceBatchMaterializer>(source);
    Thor::DeviceBatchReference reference(materializer, physicalBatchCapacity);
    input.forward(reference, false, validExampleCount);
    capture.synchronize();

    ASSERT_EQ(capture.forwardedBatchSizes.size(), 1u);
    EXPECT_EQ(capture.forwardedBatchSizes.front(), validExampleCount);
    EXPECT_ANY_THROW(input.forward(reference, false, 0));
    EXPECT_ANY_THROW(input.forward(reference, false, physicalBatchCapacity + 1));
}

TEST(NetworkInput, DeviceReferenceConfigurationRejectsMaterializedTensorSubmission) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput device-reference validation test requires a GPU";
    }

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    Stream setupStream(0);
    Tensor tensor = makeFilledGpuTensor(descriptor, 1.0f, setupStream);
    setupStream.synchronize();

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);
    input.configureBatchInputSource(Thor::BatchFieldSourceDescription::deviceReference(gpuPlacement));
    input.preallocateInputSlots(2);

    EXPECT_ANY_THROW(input.forward(tensor, false, 1));
}

#ifdef THOR_DEBUG
TEST(NetworkInput, StagedTrackedSourceSharesOneCompletionEventForSourceReuseAndProcessingDependency) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput synchronization-count test requires a GPU";
    }

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    Tensor cpuSource(cpuPlacement, descriptor);
    float* values = cpuSource.getMemPtr<float>();
    for (uint32_t i = 0; i < 4; ++i) values[i] = 5.0f;

    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    RuntimeForwardedInputCaptureLayer capture;
    input.connectToNextLayer(&capture);
    input.configureBatchInputSource(Thor::BatchFieldSourceDescription::materialized(cpuPlacement));
    input.preallocateInputSlots(1);

    vector<Event> consumedEvents;
    Thor::BatchSourceOwner sourceOwner(
        [&](vector<Event> events) { consumedEvents = std::move(events); });
    Thor::BatchSourceReference sourceReference = sourceOwner.getReference();

    resetSynchronizationOperationCountsForTests();
    input.forward(cpuSource, false, 1, sourceReference);
    const SynchronizationOperationCounts counts = synchronizationOperationCountsForTests();

    // One record is the shared load-complete/source-consumed event and the
    // other marks the staging buffer writable after its processing-stream copy.
    // The old path recorded a third event at the same load-stream completion
    // point solely for outputBufferLoadedEvent.
    EXPECT_EQ(counts.eventRecordCount, 2u);
    EXPECT_EQ(counts.streamWaitEventCount, 2u);
    EXPECT_EQ(counts.hostEventSynchronizeCount, 0u);

    sourceOwner.release();
    ASSERT_EQ(consumedEvents.size(), 1u);
    EXPECT_TRUE(consumedEvents.front().usesBlockingSync());

    capture.synchronize();
    expectAllEqual(capture.readCapture(0), 5.0f);
}

#endif

TEST(NetworkInput, DirectSourceIsConsumedBeforeDownstreamProcessingCompletes) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput source-consumption test requires a GPU";
    }

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    Tensor cpuSource(cpuPlacement, descriptor);
    float* values = cpuSource.getMemPtr<float>();
    for (uint32_t i = 0; i < 4; ++i) {
        values[i] = 7.0f;
    }

    auto downstreamGate = make_shared<HostGate>();
    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    DelayedConnectedInputCaptureLayer capture(downstreamGate);
    input.connectToNextLayer(&capture);
    input.configureBatchInputSource(
        Thor::BatchFieldSourceDescription::materialized(cpuPlacement));
    input.preallocateInputSlots(1);

    vector<Event> consumedEvents;
    Thor::BatchSourceOwner sourceOwner(
        [&](vector<Event> events) { consumedEvents = std::move(events); });
    Thor::BatchSourceReference sourceReference = sourceOwner.getReference();

    input.forward(cpuSource, false, 1, sourceReference);
    sourceOwner.release();
    ASSERT_EQ(consumedEvents.size(), 1u);

    auto waitForConsumption = async(launch::async, [event = consumedEvents.front()]() mutable {
        event.synchronize();
    });
    if (waitForConsumption.wait_for(chrono::seconds(2)) != future_status::ready) {
        releaseHostGate(downstreamGate);
        waitForConsumption.get();
        FAIL() << "Direct source remained leased until downstream processing completed";
    }
    waitForConsumption.get();

    // The downstream stream is still blocked, proving the source-consumed
    // event marks only the CPU source -> NetworkInput staging copy.
    {
        lock_guard<mutex> guard(downstreamGate->mtx);
        EXPECT_FALSE(downstreamGate->released);
    }
    releaseHostGate(downstreamGate);
    capture.synchronize();
    expectAllEqual(capture.readCapture(0), 7.0f);
}

TEST(NetworkInput, ReferenceSourceIsConsumedBeforeDownstreamProcessingCompletes) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput reference-consumption test requires a GPU";
    }

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    Stream setupStream(0);
    Tensor source = makeFilledGpuTensor(descriptor, 9.0f, setupStream);
    setupStream.synchronize();

    auto downstreamGate = make_shared<HostGate>();
    NetworkInput input(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    DelayedConnectedInputCaptureLayer capture(downstreamGate);
    input.connectToNextLayer(&capture);
    input.configureBatchInputSource(
        Thor::BatchFieldSourceDescription::deviceReference(gpuPlacement));
    input.preallocateInputSlots(1);

    vector<Event> consumedEvents;
    Thor::BatchSourceOwner sourceOwner(
        [&](vector<Event> events) { consumedEvents = std::move(events); });
    Thor::BatchSourceReference sourceReference = sourceOwner.getReference();
    auto materializer = std::make_shared<CopyTensorDeviceBatchMaterializer>(source);
    Thor::DeviceBatchReference reference(materializer, 1);

    input.forward(reference, false, 1, sourceReference);
    sourceOwner.release();
    ASSERT_EQ(consumedEvents.size(), 1u);

    auto waitForConsumption = async(launch::async, [event = consumedEvents.front()]() mutable {
        event.synchronize();
    });
    if (waitForConsumption.wait_for(chrono::seconds(2)) != future_status::ready) {
        releaseHostGate(downstreamGate);
        waitForConsumption.get();
        FAIL() << "Reference selection remained leased until downstream processing completed";
    }
    waitForConsumption.get();

    {
        lock_guard<mutex> guard(downstreamGate->mtx);
        EXPECT_FALSE(downstreamGate->released);
    }
    releaseHostGate(downstreamGate);
    capture.synchronize();
    expectAllEqual(capture.readCapture(0), 9.0f);
}

TEST(NetworkInput, SharedReferenceSourceWaitsForEveryInputMaterialization) {
    if (MachineEvaluator::instance().getNumGpus() == 0) {
        GTEST_SKIP() << "NetworkInput shared-source consumption test requires a GPU";
    }

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(DataType::FP32, {4});
    Stream setupStream(0);
    Tensor source = makeFilledGpuTensor(descriptor, 13.0f, setupStream);
    setupStream.synchronize();

    NetworkInput fastInput(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    RuntimeForwardedInputCaptureLayer fastCapture;
    fastInput.connectToNextLayer(&fastCapture);
    fastInput.configureBatchInputSource(
        Thor::BatchFieldSourceDescription::deviceReference(gpuPlacement));
    fastInput.preallocateInputSlots(1);

    NetworkInput gatedInput(gpuPlacement, DataType::FP32, descriptor.getDimensions());
    RuntimeForwardedInputCaptureLayer gatedCapture;
    gatedInput.connectToNextLayer(&gatedCapture);
    gatedInput.configureBatchInputSource(
        Thor::BatchFieldSourceDescription::deviceReference(gpuPlacement));
    gatedInput.preallocateInputSlots(1);

    vector<Event> consumedEvents;
    Thor::BatchSourceOwner sourceOwner(
        [&](vector<Event> events) { consumedEvents = std::move(events); });
    Thor::BatchSourceReference sourceReference = sourceOwner.getReference();

    auto fastMaterializer = std::make_shared<CopyTensorDeviceBatchMaterializer>(source);
    auto sourceReadGate = make_shared<HostGate>();
    auto gatedMaterializer = std::make_shared<GatedCopyTensorDeviceBatchMaterializer>(
        source,
        sourceReadGate);

    fastInput.forward(
        Thor::DeviceBatchReference(fastMaterializer, 1),
        false,
        1,
        sourceReference);
    gatedInput.forward(
        Thor::DeviceBatchReference(gatedMaterializer, 1),
        false,
        1,
        sourceReference);
    sourceOwner.release();

    ASSERT_EQ(consumedEvents.size(), 2u);
    auto fastConsumed = async(launch::async, [event = consumedEvents[0]]() mutable {
        event.synchronize();
    });
    EXPECT_EQ(fastConsumed.wait_for(chrono::seconds(2)), future_status::ready);
    fastConsumed.get();

    auto gatedConsumed = async(launch::async, [event = consumedEvents[1]]() mutable {
        event.synchronize();
    });
    EXPECT_EQ(gatedConsumed.wait_for(chrono::milliseconds(50)), future_status::timeout)
        << "Shared source was reported reusable before every NetworkInput consumed it";

    releaseHostGate(sourceReadGate);
    EXPECT_EQ(gatedConsumed.wait_for(chrono::seconds(2)), future_status::ready);
    gatedConsumed.get();
    fastCapture.synchronize();
    gatedCapture.synchronize();
}
