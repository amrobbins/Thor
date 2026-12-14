#include <optional>
#include "DeepLearning/Api/Optimizers/Adam.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Adam.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"

#include "gtest/gtest.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;

namespace Api = Thor;
namespace Impl = ThorImplementation;

namespace {

Impl::TensorPlacement cpuPlacement(Impl::TensorPlacement::MemDevices::CPU);
Impl::TensorPlacement gpuPlacement(Impl::TensorPlacement::MemDevices::GPU, 0);

using DataType = Impl::DataType;

void synchronizeEvents(std::vector<Event> events) {
    for (Event& event : events)
        event.synchronize();
}

void expectHyperParameter(const std::unordered_map<std::string, float>& parameters, const std::string& name, float expected) {
    ASSERT_TRUE(parameters.contains(name)) << "Missing hyperparameter: " << name;
    EXPECT_FLOAT_EQ(parameters.at(name), expected) << "Mismatch for hyperparameter: " << name;
}

void expectAllClose(const std::vector<float>& actual, const std::vector<float>& expected, float atol = 1e-5f, float rtol = 1e-5f) {
    ASSERT_EQ(actual.size(), expected.size());

    for (uint64_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        const float tol = atol + rtol * std::fabs(expected[i]);
        EXPECT_LE(diff, tol) << "Mismatch at index " << i << ": actual=" << actual[i] << ", expected=" << expected[i];
    }
}

void writeCpuFp32Tensor(Impl::Tensor& tensor, const std::vector<float>& values) {
    ASSERT_EQ(tensor.getPlacement(), cpuPlacement);
    ASSERT_EQ(tensor.getDataType(), DataType::FP32);
    ASSERT_EQ(tensor.getTotalNumElements(), values.size());

    float* ptr = tensor.getMemPtr<float>();
    for (uint64_t i = 0; i < values.size(); ++i)
        ptr[i] = values[i];
}

std::vector<float> readCpuFp32Tensor(const Impl::Tensor& tensor) {
    EXPECT_EQ(tensor.getPlacement(), cpuPlacement);
    EXPECT_EQ(tensor.getDataType(), DataType::FP32);

    std::vector<float> values(tensor.getTotalNumElements());
    const float* ptr = tensor.getMemPtr<float>();
    for (uint64_t i = 0; i < values.size(); ++i)
        values[i] = ptr[i];

    return values;
}

void copyValuesToGpuFp32Tensor(Impl::Tensor& gpuTensor, const std::vector<float>& values, Stream& stream) {
    ASSERT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    ASSERT_EQ(gpuTensor.getDataType(), DataType::FP32);
    ASSERT_EQ(gpuTensor.getTotalNumElements(), values.size());

    Impl::Tensor host(cpuPlacement, gpuTensor.getDescriptor());
    writeCpuFp32Tensor(host, values);

    gpuTensor.copyFromAsync(host, stream);
    stream.synchronize();
}

std::vector<float> copyGpuFp32TensorToValues(const Impl::Tensor& gpuTensor, Stream& stream) {
    EXPECT_EQ(gpuTensor.getPlacement(), gpuPlacement);
    EXPECT_EQ(gpuTensor.getDataType(), DataType::FP32);

    Impl::Tensor host = gpuTensor.clone(cpuPlacement);
    host.copyFromAsync(gpuTensor, stream);
    stream.synchronize();

    return readCpuFp32Tensor(host);
}

Impl::Tensor requireOptimizerStorage(const std::shared_ptr<Impl::Adam>& adam, const std::string& name) {
    if (adam == nullptr)
        throw std::runtime_error("Adam optimizer is null.");

    if (!adam->hasParameter(name))
        throw std::runtime_error("Adam optimizer is missing parameter: " + name);

    std::optional<Impl::Tensor> storage = adam->getParameter(name)->getStorage();
    if (!storage.has_value())
        throw std::runtime_error("Adam optimizer parameter has no storage: " + name);

    return storage.value();
}

std::shared_ptr<Impl::Adam> stampCompileAdam(Api::Adam& adam, Impl::Tensor& weights, Stream& stream) {
    std::shared_ptr<Impl::Optimizer> physicalOptimizer = adam.stamp(nullptr);
    std::shared_ptr<Impl::Adam> physicalAdam = std::dynamic_pointer_cast<Impl::Adam>(physicalOptimizer);
    if (physicalAdam == nullptr)
        throw std::runtime_error("Api::Adam did not stamp an Impl::Adam.");

    adam.compile(physicalOptimizer, weights, stream);
    stream.synchronize();

    return physicalAdam;
}

}  // namespace

TEST(AdamApi, BuilderDefaultsSettersAndArchitectureJson) {
    std::shared_ptr<Api::Adam> adam = Api::Adam::Builder().build();
    ASSERT_NE(adam, nullptr);

    EXPECT_EQ(adam->getType(), "Adam");
    EXPECT_FLOAT_EQ(adam->getAlpha(), 0.001f);
    EXPECT_FLOAT_EQ(adam->getBeta1(), 0.9f);
    EXPECT_FLOAT_EQ(adam->getBeta2(), 0.999f);
    EXPECT_FLOAT_EQ(adam->getEpsilon(), 1e-7f);
    EXPECT_FALSE(adam->getAmsgrad());
    EXPECT_FALSE(adam->getStateDataType().has_value());  // by the weights
    EXPECT_EQ(adam->getOriginalId(), adam->getId());

    adam->setAlpha(0.02f);
    adam->setBeta1(0.75f);
    adam->setBeta2(0.92f);
    adam->setEpsilon(1e-5f);

    EXPECT_FLOAT_EQ(adam->getAlpha(), 0.02f);
    EXPECT_FLOAT_EQ(adam->getBeta1(), 0.75f);
    EXPECT_FLOAT_EQ(adam->getBeta2(), 0.92f);
    EXPECT_FLOAT_EQ(adam->getEpsilon(), 1e-5f);

    json j = adam->architectureJson();
    ASSERT_EQ(j.at("optimizer_type").get<std::string>(), "adam");
    ASSERT_EQ(j.at("version").get<std::string>(), adam->getVersion());
    ASSERT_EQ(j.at("id").get<uint64_t>(), adam->getId());
    EXPECT_FLOAT_EQ(j.at("t").get<float>(), 0.0f);
    EXPECT_FLOAT_EQ(j.at("alpha").get<float>(), 0.02f);
    EXPECT_FLOAT_EQ(j.at("beta1").get<float>(), 0.75f);
    EXPECT_FLOAT_EQ(j.at("beta2").get<float>(), 0.92f);
    EXPECT_FLOAT_EQ(j.at("epsilon").get<float>(), 1e-5f);
    EXPECT_FALSE(j.at("amsgrad").get<bool>());
    EXPECT_EQ(j.at("state_dtype").get<std::string>(), "auto");
    EXPECT_EQ(j.at("state_round_step").get<uint32_t>(), 0u);
}

TEST(AdamApi, BuilderCustomValuesStampAndCompilePhysicalAdam) {
    Stream stream(gpuPlacement);

    constexpr float alpha = 0.01f;
    constexpr float beta1 = 0.8f;
    constexpr float beta2 = 0.95f;
    constexpr float epsilon = 1e-4f;

    std::shared_ptr<Api::Adam> adam = Api::Adam::Builder().alpha(alpha).beta1(beta1).beta2(beta2).epsilon(epsilon).amsgrad(true).build();
    ASSERT_NE(adam, nullptr);

    Impl::Tensor weights(gpuPlacement, Impl::TensorDescriptor(DataType::FP32, {2, 3}));
    copyValuesToGpuFp32Tensor(weights, {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f}, stream);

    std::shared_ptr<Impl::Adam> physicalAdam = stampCompileAdam(*adam, weights, stream);
    ASSERT_NE(physicalAdam, nullptr);

    EXPECT_TRUE(physicalAdam->isCompiled());
    EXPECT_EQ(physicalAdam->getId(), adam->getId());
    EXPECT_FLOAT_EQ(physicalAdam->getT(), 0.0f);
    EXPECT_FLOAT_EQ(physicalAdam->getAlpha(), alpha);
    EXPECT_FLOAT_EQ(physicalAdam->getBeta1(), beta1);
    EXPECT_FLOAT_EQ(physicalAdam->getBeta2(), beta2);
    EXPECT_FLOAT_EQ(physicalAdam->getEpsilon(), epsilon);
    EXPECT_TRUE(adam->getAmsgrad());
    EXPECT_TRUE(physicalAdam->getAmsgrad());

    std::optional<Impl::Tensor> gradient = physicalAdam->getWeightsGradient();
    ASSERT_TRUE(gradient.has_value());
    EXPECT_EQ(gradient.value().getPlacement(), gpuPlacement);
    EXPECT_EQ(gradient.value().getDataType(), DataType::FP32);
    EXPECT_EQ(gradient.value().getDimensions(), weights.getDimensions());

    Impl::Tensor m = requireOptimizerStorage(physicalAdam, "m");
    Impl::Tensor v = requireOptimizerStorage(physicalAdam, "v");
    Impl::Tensor vhat = requireOptimizerStorage(physicalAdam, "vhat");

    EXPECT_EQ(m.getPlacement(), gpuPlacement);
    EXPECT_EQ(v.getPlacement(), gpuPlacement);
    EXPECT_EQ(vhat.getPlacement(), gpuPlacement);
    EXPECT_EQ(m.getDataType(), DataType::FP32);
    EXPECT_EQ(v.getDataType(), DataType::FP32);
    EXPECT_EQ(vhat.getDataType(), DataType::FP32);
    EXPECT_EQ(m.getDimensions(), weights.getDimensions());
    EXPECT_EQ(v.getDimensions(), weights.getDimensions());
    EXPECT_EQ(vhat.getDimensions(), weights.getDimensions());

    std::unordered_map<std::string, float> params = physicalAdam->getAllHyperParameters();
    ASSERT_EQ(params.size(), 6u);
    expectHyperParameter(params, "t", 0.0f);
    expectHyperParameter(params, "alpha", alpha);
    expectHyperParameter(params, "beta1", beta1);
    expectHyperParameter(params, "beta2", beta2);
    expectHyperParameter(params, "epsilon", epsilon);
    expectHyperParameter(params, "stateRoundStep", 0.0f);
}

// The state's dtype: chosen in the builder, stamped into the physical optimizer (by the weights when unset), kept
// through the json, which must record it.
TEST(AdamApi, StateDataTypeIsStampedSerializedAndDeserialized) {
    Stream stream(gpuPlacement);

    EXPECT_THROW((void)Api::Adam::Builder().stateDataType(DataType::FP16).build(), std::logic_error);

    struct Case {
        std::optional<DataType> option;
        const char* name;
        DataType stateForFp32Weights;
        DataType stateForBf16Weights;
    };
    const std::vector<Case> cases{
        {DataType::FP32, "fp32", DataType::FP32, DataType::FP32},
        {DataType::BF16, "bf16", DataType::BF16, DataType::BF16},
        {std::nullopt, "auto", DataType::FP32, DataType::BF16},
    };
    for (const Case& c : cases) {
        std::shared_ptr<Api::Adam> adam = Api::Adam::Builder().amsgrad(true).stateDataType(c.option).build();
        ASSERT_NE(adam, nullptr);
        EXPECT_EQ(adam->getStateDataType(), c.option) << c.name;

        const json j = adam->architectureJson();
        EXPECT_EQ(j.at("state_dtype").get<std::string>(), c.name);

        std::shared_ptr<thor_file::TarReader> archiveReader;
        std::shared_ptr<Api::Adam> deserialized =
            std::dynamic_pointer_cast<Api::Adam>(Api::Optimizer::deserialize(archiveReader, j));
        ASSERT_NE(deserialized, nullptr);
        EXPECT_EQ(deserialized->getStateDataType(), c.option) << c.name;

        for (DataType weightsDataType : {DataType::FP32, DataType::BF16}) {
            const DataType expected = weightsDataType == DataType::FP32 ? c.stateForFp32Weights : c.stateForBf16Weights;
            for (const std::shared_ptr<Api::Adam>& apiAdam : {adam, deserialized}) {
                Impl::Tensor weights(gpuPlacement, Impl::TensorDescriptor(weightsDataType, {2, 3}));
                std::shared_ptr<Impl::Adam> physicalAdam = stampCompileAdam(*apiAdam, weights, stream);
                ASSERT_NE(physicalAdam, nullptr);
                EXPECT_EQ(physicalAdam->getStateDataType(), c.option) << c.name;
                for (const char* state : {"m", "v", "vhat"}) {
                    EXPECT_EQ(requireOptimizerStorage(physicalAdam, state).getDataType(), expected) << c.name << " " << state;
                }
            }
        }
    }

    // The builder's default is by the weights.
    {
        std::shared_ptr<Api::Adam> byDefault = Api::Adam::Builder().build();
        Impl::Tensor fp32Weights(gpuPlacement, Impl::TensorDescriptor(DataType::FP32, {2, 3}));
        Impl::Tensor fp16Weights(gpuPlacement, Impl::TensorDescriptor(DataType::FP16, {2, 3}));
        EXPECT_EQ(requireOptimizerStorage(stampCompileAdam(*byDefault, fp32Weights, stream), "m").getDataType(), DataType::FP32);
        EXPECT_EQ(requireOptimizerStorage(stampCompileAdam(*byDefault, fp16Weights, stream), "m").getDataType(), DataType::BF16);
    }

    // The json must record the state dtype and the rounding step.
    std::shared_ptr<thor_file::TarReader> archiveReader;
    json withoutStateDataType = Api::Adam::Builder().build()->architectureJson();
    withoutStateDataType.erase("state_dtype");
    EXPECT_THROW((void)Api::Optimizer::deserialize(archiveReader, withoutStateDataType), std::exception);
    json withoutRoundStep = Api::Adam::Builder().build()->architectureJson();
    withoutRoundStep.erase("state_round_step");
    EXPECT_THROW((void)Api::Optimizer::deserialize(archiveReader, withoutRoundStep), std::exception);

    json unsupported = Api::Adam::Builder().build()->architectureJson();
    unsupported["state_dtype"] = "fp16";
    EXPECT_THROW((void)Api::Optimizer::deserialize(archiveReader, unsupported), std::runtime_error);
}

TEST(AdamApi, InitializeFirstStampZerosMomentParameters) {
    Stream stream(gpuPlacement);

    std::shared_ptr<Api::Adam> adam = Api::Adam::Builder().alpha(0.01f).beta1(0.8f).beta2(0.95f).epsilon(1e-4f).build();
    ASSERT_NE(adam, nullptr);

    Impl::Tensor weights(gpuPlacement, Impl::TensorDescriptor(DataType::FP32, {2, 2}));
    copyValuesToGpuFp32Tensor(weights, {1.0f, 2.0f, 3.0f, 4.0f}, stream);

    std::shared_ptr<Impl::Adam> physicalAdam = stampCompileAdam(*adam, weights, stream);

    Impl::Tensor m = requireOptimizerStorage(physicalAdam, "m");
    Impl::Tensor v = requireOptimizerStorage(physicalAdam, "v");

    copyValuesToGpuFp32Tensor(m, {1.0f, -2.0f, 3.0f, -4.0f}, stream);
    copyValuesToGpuFp32Tensor(v, {5.0f, 6.0f, 7.0f, 8.0f}, stream);

    std::vector<Event> initEvents = adam->initialize(physicalAdam, /*isFirstStamp=*/true, nullptr, std::nullopt);
    synchronizeEvents(initEvents);
    stream.synchronize();

    expectAllClose(copyGpuFp32TensorToValues(m, stream), {0.0f, 0.0f, 0.0f, 0.0f});
    expectAllClose(copyGpuFp32TensorToValues(v, stream), {0.0f, 0.0f, 0.0f, 0.0f});
}

TEST(AdamApi, InitializeFirstStampZerosAmsgradVhat) {
    Stream stream(gpuPlacement);

    std::shared_ptr<Api::Adam> adam = Api::Adam::Builder().alpha(0.01f).beta1(0.8f).beta2(0.95f).epsilon(1e-4f).amsgrad(true).build();
    ASSERT_NE(adam, nullptr);

    Impl::Tensor weights(gpuPlacement, Impl::TensorDescriptor(DataType::FP32, {2, 2}));
    copyValuesToGpuFp32Tensor(weights, {1.0f, 2.0f, 3.0f, 4.0f}, stream);

    std::shared_ptr<Impl::Adam> physicalAdam = stampCompileAdam(*adam, weights, stream);

    Impl::Tensor m = requireOptimizerStorage(physicalAdam, "m");
    Impl::Tensor v = requireOptimizerStorage(physicalAdam, "v");
    Impl::Tensor vhat = requireOptimizerStorage(physicalAdam, "vhat");

    copyValuesToGpuFp32Tensor(m, {1.0f, -2.0f, 3.0f, -4.0f}, stream);
    copyValuesToGpuFp32Tensor(v, {5.0f, 6.0f, 7.0f, 8.0f}, stream);
    copyValuesToGpuFp32Tensor(vhat, {9.0f, 10.0f, 11.0f, 12.0f}, stream);

    std::vector<Event> initEvents = adam->initialize(physicalAdam, /*isFirstStamp=*/true, nullptr, std::nullopt);
    synchronizeEvents(initEvents);
    stream.synchronize();

    expectAllClose(copyGpuFp32TensorToValues(m, stream), {0.0f, 0.0f, 0.0f, 0.0f});
    expectAllClose(copyGpuFp32TensorToValues(v, stream), {0.0f, 0.0f, 0.0f, 0.0f});
    expectAllClose(copyGpuFp32TensorToValues(vhat, stream), {0.0f, 0.0f, 0.0f, 0.0f});
}

TEST(AdamApi, InitializeNonFirstStampCopiesMomentParametersFromSisterOptimizer) {
    Stream stream(gpuPlacement);

    std::shared_ptr<Api::Adam> adam = Api::Adam::Builder().alpha(0.01f).beta1(0.8f).beta2(0.95f).epsilon(1e-4f).build();
    ASSERT_NE(adam, nullptr);

    Impl::Tensor sisterWeights(gpuPlacement, Impl::TensorDescriptor(DataType::FP32, {2, 3}));
    Impl::Tensor targetWeights(gpuPlacement, Impl::TensorDescriptor(DataType::FP32, {2, 3}));
    copyValuesToGpuFp32Tensor(sisterWeights, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, stream);
    copyValuesToGpuFp32Tensor(targetWeights, {-1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f}, stream);

    std::shared_ptr<Impl::Adam> sisterAdam = stampCompileAdam(*adam, sisterWeights, stream);
    std::shared_ptr<Impl::Adam> targetAdam = stampCompileAdam(*adam, targetWeights, stream);

    Impl::Tensor sisterM = requireOptimizerStorage(sisterAdam, "m");
    Impl::Tensor sisterV = requireOptimizerStorage(sisterAdam, "v");
    Impl::Tensor targetM = requireOptimizerStorage(targetAdam, "m");
    Impl::Tensor targetV = requireOptimizerStorage(targetAdam, "v");

    const std::vector<float> expectedM{1.5f, -2.5f, 3.5f, -4.5f, 5.5f, -6.5f};
    const std::vector<float> expectedV{0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f};

    copyValuesToGpuFp32Tensor(sisterM, expectedM, stream);
    copyValuesToGpuFp32Tensor(sisterV, expectedV, stream);

    copyValuesToGpuFp32Tensor(targetM, {100.0f, 101.0f, 102.0f, 103.0f, 104.0f, 105.0f}, stream);
    copyValuesToGpuFp32Tensor(targetV, {200.0f, 201.0f, 202.0f, 203.0f, 204.0f, 205.0f}, stream);

    std::optional<Event> sisterReadyEvent = stream.putEvent(false, true);

    std::vector<Event> initEvents = adam->initialize(targetAdam, /*isFirstStamp=*/false, sisterAdam, sisterReadyEvent);
    synchronizeEvents(initEvents);
    stream.synchronize();

    expectAllClose(copyGpuFp32TensorToValues(targetM, stream), expectedM);
    expectAllClose(copyGpuFp32TensorToValues(targetV, stream), expectedV);
}

TEST(AdamApi, InitializeRejectsSavedStateThatDoesNotMatchThePlacedState) {
    Stream stream(gpuPlacement);

    std::shared_ptr<Api::Adam> adam = Api::Adam::Builder().alpha(0.01f).amsgrad(true).build();
    ASSERT_NE(adam, nullptr);
    Impl::Tensor weights(gpuPlacement, Impl::TensorDescriptor(DataType::FP32, {2, 2}));
    std::shared_ptr<Impl::Adam> physicalAdam = stampCompileAdam(*adam, weights, stream);

    thor_file::TarWriter archiveWriter("adam_api_mismatched_state_test");
    json stateJson = adam->serialize(archiveWriter, stream, physicalAdam, "layer123_weights", /*saveOptimizerState=*/true);
    // A save without amsgrad's vhat, loaded into an Adam that uses amsgrad: vhat is not silently started from zero.
    stateJson.erase("vhat_tensor");
    std::shared_ptr<thor_file::TarReader> noArchive;
    std::shared_ptr<Api::Adam> loaded = std::dynamic_pointer_cast<Api::Adam>(Api::Optimizer::deserialize(noArchive, stateJson));
    ASSERT_NE(loaded, nullptr);
    Impl::Tensor loadedWeights(gpuPlacement, Impl::TensorDescriptor(DataType::FP32, {2, 2}));
    std::shared_ptr<Impl::Adam> physicalLoaded = stampCompileAdam(*loaded, loadedWeights, stream);

    try {
        (void)loaded->initialize(physicalLoaded, /*isFirstStamp=*/true, nullptr, std::nullopt);
        FAIL() << "A saved state without vhat initialized an amsgrad Adam.";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("was saved with state [m, v], but placed it has state [m, v, vhat]"), std::string::npos)
            << e.what();
    }
}

TEST(AdamApi, SerializeArchitectureOnlyAndDeserialize) {
    constexpr float alpha = 0.123f;
    constexpr float beta1 = 0.456f;
    constexpr float beta2 = 0.789f;
    constexpr float epsilon = 1e-4f;

    std::shared_ptr<Api::Adam> adam = Api::Adam::Builder().alpha(alpha).beta1(beta1).beta2(beta2).epsilon(epsilon).amsgrad(true).build();
    ASSERT_NE(adam, nullptr);

    json j = adam->architectureJson();

    std::shared_ptr<thor_file::TarReader> archiveReader;
    std::shared_ptr<Api::Optimizer> optimizer = Api::Optimizer::deserialize(archiveReader, j);
    std::shared_ptr<Api::Adam> deserializedAdam = std::dynamic_pointer_cast<Api::Adam>(optimizer);
    ASSERT_NE(deserializedAdam, nullptr);

    EXPECT_EQ(deserializedAdam->getOriginalId(), adam->getId());
    EXPECT_FLOAT_EQ(deserializedAdam->getAlpha(), alpha);
    EXPECT_FLOAT_EQ(deserializedAdam->getBeta1(), beta1);
    EXPECT_FLOAT_EQ(deserializedAdam->getBeta2(), beta2);
    EXPECT_FLOAT_EQ(deserializedAdam->getEpsilon(), epsilon);
    EXPECT_TRUE(deserializedAdam->getAmsgrad());

    Stream stream(gpuPlacement);
    Impl::Tensor weights(gpuPlacement, Impl::TensorDescriptor(DataType::FP32, {2, 2}));
    copyValuesToGpuFp32Tensor(weights, {1.0f, 2.0f, 3.0f, 4.0f}, stream);

    std::shared_ptr<Impl::Adam> physicalAdam = stampCompileAdam(*deserializedAdam, weights, stream);
    ASSERT_NE(physicalAdam, nullptr);

    EXPECT_EQ(physicalAdam->getId(), deserializedAdam->getId());
    EXPECT_FLOAT_EQ(physicalAdam->getAlpha(), alpha);
    EXPECT_FLOAT_EQ(physicalAdam->getBeta1(), beta1);
    EXPECT_FLOAT_EQ(physicalAdam->getBeta2(), beta2);
    EXPECT_FLOAT_EQ(physicalAdam->getEpsilon(), epsilon);
    EXPECT_TRUE(physicalAdam->getAmsgrad());
}

TEST(AdamApi, SerializeWithStateRecordsMomentFilesAndPhysicalTime) {
    Stream stream(gpuPlacement);

    constexpr float alpha = 0.01f;
    constexpr float beta1 = 0.8f;
    constexpr float beta2 = 0.95f;
    constexpr float epsilon = 1e-4f;

    std::shared_ptr<Api::Adam> adam = Api::Adam::Builder().alpha(alpha).beta1(beta1).beta2(beta2).epsilon(epsilon).amsgrad(true).build();
    ASSERT_NE(adam, nullptr);

    Impl::Tensor weights(gpuPlacement, Impl::TensorDescriptor(DataType::FP32, {2, 2}));
    copyValuesToGpuFp32Tensor(weights, {1.0f, 2.0f, 3.0f, 4.0f}, stream);

    std::shared_ptr<Impl::Adam> physicalAdam = stampCompileAdam(*adam, weights, stream);

    Impl::Tensor m = requireOptimizerStorage(physicalAdam, "m");
    Impl::Tensor v = requireOptimizerStorage(physicalAdam, "v");
    Impl::Tensor vhat = requireOptimizerStorage(physicalAdam, "vhat");
    copyValuesToGpuFp32Tensor(m, {0.1f, 0.2f, 0.3f, 0.4f}, stream);
    copyValuesToGpuFp32Tensor(v, {1.1f, 1.2f, 1.3f, 1.4f}, stream);
    copyValuesToGpuFp32Tensor(vhat, {2.1f, 2.2f, 2.3f, 2.4f}, stream);
    physicalAdam->setT(12.0f);
    physicalAdam->setStateRoundStep(77);

    thor_file::TarWriter archiveWriter("adam_api_test");
    json stateJson = adam->serialize(archiveWriter, stream, physicalAdam, "layer123_weights", /*saveOptimizerState=*/true);

    ASSERT_EQ(stateJson.at("optimizer_type").get<std::string>(), "adam");
    ASSERT_EQ(stateJson.at("version").get<std::string>(), adam->getVersion());
    EXPECT_EQ(stateJson.at("id").get<uint64_t>(), adam->getId());
    EXPECT_FLOAT_EQ(stateJson.at("t").get<float>(), 12.0f);
    EXPECT_FLOAT_EQ(stateJson.at("alpha").get<float>(), alpha);
    EXPECT_FLOAT_EQ(stateJson.at("beta1").get<float>(), beta1);
    EXPECT_FLOAT_EQ(stateJson.at("beta2").get<float>(), beta2);
    EXPECT_FLOAT_EQ(stateJson.at("epsilon").get<float>(), epsilon);
    EXPECT_TRUE(stateJson.at("amsgrad").get<bool>());
    EXPECT_EQ(stateJson.at("state_dtype").get<std::string>(), "auto");
    // The rounding step is saved from the physical optimizer, as t is, and a stamp of the loaded optimizer starts
    // from it.
    EXPECT_EQ(stateJson.at("state_round_step").get<uint32_t>(), 77u);
    {
        json loadedJson = stateJson;
        loadedJson.erase("m_tensor");
        loadedJson.erase("v_tensor");
        loadedJson.erase("vhat_tensor");
        std::shared_ptr<thor_file::TarReader> noArchive;
        std::shared_ptr<Api::Adam> loaded =
            std::dynamic_pointer_cast<Api::Adam>(Api::Optimizer::deserialize(noArchive, loadedJson));
        ASSERT_NE(loaded, nullptr);
        Impl::Tensor loadedWeights(gpuPlacement, Impl::TensorDescriptor(DataType::FP32, {2, 2}));
        std::shared_ptr<Impl::Adam> physicalLoaded = stampCompileAdam(*loaded, loadedWeights, stream);
        EXPECT_FLOAT_EQ(physicalLoaded->getT(), 12.0f);
        EXPECT_EQ(physicalLoaded->getStateRoundStep(), 77u);
    }

    ASSERT_TRUE(stateJson.contains("m_tensor"));
    ASSERT_TRUE(stateJson.contains("v_tensor"));
    ASSERT_TRUE(stateJson.contains("vhat_tensor"));
    EXPECT_EQ(stateJson.at("m_tensor").get<std::string>(), "layer123_weights_adam_m.tensor");
    EXPECT_EQ(stateJson.at("v_tensor").get<std::string>(), "layer123_weights_adam_v.tensor");
    EXPECT_EQ(stateJson.at("vhat_tensor").get<std::string>(), "layer123_weights_adam_vhat.tensor");

    EXPECT_FALSE(stateJson.contains("m_bias_tensor"));
    EXPECT_FALSE(stateJson.contains("v_bias_tensor"));

    thor_file::TarWriter architectureOnlyWriter("adam_api_architecture_only_test");
    json architectureOnlyJson = adam->serialize(architectureOnlyWriter, stream, nullptr, "", /*saveOptimizerState=*/false);

    EXPECT_FALSE(architectureOnlyJson.contains("m_tensor"));
    EXPECT_FALSE(architectureOnlyJson.contains("v_tensor"));
    EXPECT_FALSE(architectureOnlyJson.contains("vhat_tensor"));
    EXPECT_TRUE(architectureOnlyJson.at("amsgrad").get<bool>());
    EXPECT_FLOAT_EQ(architectureOnlyJson.at("t").get<float>(), 0.0f);
    EXPECT_EQ(architectureOnlyJson.at("state_round_step").get<uint32_t>(), 0u);
}
