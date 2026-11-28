// The state dtype option (Optimizer::setStateDataType) and the stochastic rounding of BF16 state, for every
// optimizer: the state is stored in the dtype chosen, and an update that stores it in BF16 stores one of the two BF16
// values around what the same update stores in FP32, rounded stochastically, while the weights move as with FP32 state.

#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Optimizers/ASGD.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Adadelta.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Adafactor.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Adagrad.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Adam.h"
#include "DeepLearning/Implementation/Layers/Optimizers/AdamW.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Adamax.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Lamb.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Lars.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Muon.h"
#include "DeepLearning/Implementation/Layers/Optimizers/NAdam.h"
#include "DeepLearning/Implementation/Layers/Optimizers/RAdam.h"
#include "DeepLearning/Implementation/Layers/Optimizers/RMSprop.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

struct OptimizerCase {
    std::string name;
    std::function<std::shared_ptr<Optimizer>(uint64_t id)> make;
    // The state dtype an optimizer constructed without the option has for FP32 / BF16 weights (by the weights, for
    // every optimizer, since 1672).
    DataType defaultStateForFp32Weights;
    DataType defaultStateForBf16Weights;
};

std::vector<OptimizerCase> everyOptimizer() {
    return {
        {"Adam", [](uint64_t id) { return std::make_shared<Adam>(id, 0.01f, 0.9f, 0.999f, 1e-8f); }, DataType::FP32, DataType::BF16},
        {"AdamAmsgrad",
         [](uint64_t id) { return std::make_shared<Adam>(id, 0.01f, 0.9f, 0.999f, 1e-8f, /*amsgrad=*/true); },
         DataType::FP32,
         DataType::BF16},
        {"AdamW", [](uint64_t id) { return std::make_shared<AdamW>(id, 0.01f, 0.9f, 0.999f, 1e-8f, 0.01f); }, DataType::FP32, DataType::BF16},
        {"NAdam", [](uint64_t id) { return std::make_shared<NAdam>(id, 0.01f, 0.9f, 0.999f, 1e-8f); }, DataType::FP32, DataType::BF16},
        {"RAdam", [](uint64_t id) { return std::make_shared<RAdam>(id, 0.01f, 0.9f, 0.999f, 1e-8f); }, DataType::FP32, DataType::BF16},
        {"Adamax", [](uint64_t id) { return std::make_shared<Adamax>(id, 0.01f, 0.9f, 0.999f, 1e-8f); }, DataType::FP32, DataType::BF16},
        {"Lamb", [](uint64_t id) { return std::make_shared<Lamb>(id, 0.01f, 0.9f, 0.999f, 1e-6f, 0.01f, 1e-6f); }, DataType::FP32, DataType::BF16},
        {"Lars", [](uint64_t id) { return std::make_shared<Lars>(id, 0.01f, 0.9f, 1e-4f, 0.001f, 1e-8f, false); }, DataType::FP32, DataType::BF16},
        {"Muon",
         [](uint64_t id) {
             return std::make_shared<Muon>(id,
                                           0.02f,
                                           0.95f,
                                           1e-8f,
                                           0.0f,
                                           true,
                                           NewtonSchulzOrthogonalizationOptions{},
                                           std::make_shared<AdamW>(id + 100000, 0.01f, 0.9f, 0.999f, 1e-8f, 0.01f));
         },
         DataType::FP32,
         DataType::BF16},
        {"SgdMomentum", [](uint64_t id) { return std::make_shared<Sgd>(id, 0.01f, 0.0f, 0.9f, false); }, DataType::FP32, DataType::BF16},
        {"SgdNesterov", [](uint64_t id) { return std::make_shared<Sgd>(id, 0.01f, 0.0f, 0.9f, true); }, DataType::FP32, DataType::BF16},
        {"ASGD", [](uint64_t id) { return std::make_shared<ASGD>(id, 0.01f, 1e-4f, 0.75f, 1.0f, 0.0f); }, DataType::FP32, DataType::BF16},
        {"RMSprop", [](uint64_t id) { return std::make_shared<RMSprop>(id, 0.01f, 0.9f, 1e-8f); }, DataType::FP32, DataType::BF16},
        {"Adagrad", [](uint64_t id) { return std::make_shared<Adagrad>(id, 0.01f, 1e-10f); }, DataType::FP32, DataType::BF16},
        {"Adadelta", [](uint64_t id) { return std::make_shared<Adadelta>(id, 1.0f, 0.9f, 1e-6f); }, DataType::FP32, DataType::BF16},
        {"Adafactor", [](uint64_t id) { return std::make_shared<Adafactor>(id, 0.01f, 0.999f, 1e-30f, 0.0f, true); }, DataType::FP32, DataType::BF16},
    };
}

// The optimizer that owns the state tensors: Muon and Adafactor delegate to the one they select at compile.
Optimizer& stateOwner(const std::shared_ptr<Optimizer>& optimizer) {
    if (auto muon = std::dynamic_pointer_cast<Muon>(optimizer); muon != nullptr) {
        EXPECT_NE(muon->getSelectedOptimizer(), nullptr);
        return *muon->getSelectedOptimizer();
    }
    if (auto adafactor = std::dynamic_pointer_cast<Adafactor>(optimizer); adafactor != nullptr) {
        EXPECT_NE(adafactor->getSelectedOptimizer(), nullptr);
        return *adafactor->getSelectedOptimizer();
    }
    return *optimizer;
}

std::vector<std::string> stateNames(const std::shared_ptr<Optimizer>& optimizer) {
    std::vector<std::string> names;
    for (const std::string& name : stateOwner(optimizer).getOptimizerParameterNames()) {
        if (name != "weights") {
            names.push_back(name);
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

std::vector<float> pseudoRandomValues(uint64_t count, uint32_t seed, float scale) {
    std::vector<float> values(count);
    uint32_t x = seed * 2654435761U + 12345U;
    for (uint64_t i = 0; i < count; ++i) {
        x = x * 1664525U + 1013904223U;
        values[i] = scale * (static_cast<float>(x >> 8) / 8388608.0f - 1.0f);  // [-scale, scale)
    }
    return values;
}

void writeGpuFp32(Tensor gpuTensor, const std::vector<float>& values, Stream& stream) {
    ASSERT_EQ(gpuTensor.getDataType(), DataType::FP32);
    ASSERT_EQ(gpuTensor.getTotalNumElements(), values.size());
    Tensor host(cpuPlacement, gpuTensor.getDescriptor());
    std::memcpy(host.getMemPtr(), values.data(), values.size() * sizeof(float));
    gpuTensor.copyFromAsync(host, stream);
    stream.synchronize();
}

// FP32 and BF16 tensors (a BF16 value is the upper half of the FP32 value it equals).
std::vector<float> readGpu(const Tensor& gpuTensor, Stream& stream) {
    Tensor host = gpuTensor.clone(cpuPlacement);
    host.copyFromAsync(gpuTensor, stream);
    stream.synchronize();
    std::vector<float> values(host.getTotalNumElements());
    if (host.getDataType() == DataType::FP32) {
        std::memcpy(values.data(), host.getMemPtr(), values.size() * sizeof(float));
    } else {
        EXPECT_EQ(host.getDataType(), DataType::BF16);
        const uint16_t* halves = static_cast<const uint16_t*>(host.getMemPtr());
        for (uint64_t i = 0; i < values.size(); ++i) {
            const uint32_t bits = static_cast<uint32_t>(halves[i]) << 16;
            std::memcpy(&values[i], &bits, sizeof(float));
        }
    }
    return values;
}

// FP32 values or BF16 values (each must be one) into an FP32 or a BF16 tensor.
void writeGpu(Tensor gpuTensor, const std::vector<float>& values, Stream& stream) {
    if (gpuTensor.getDataType() == DataType::FP32) {
        writeGpuFp32(gpuTensor, values, stream);
        return;
    }
    ASSERT_EQ(gpuTensor.getDataType(), DataType::BF16);
    ASSERT_EQ(gpuTensor.getTotalNumElements(), values.size());
    Tensor host(cpuPlacement, gpuTensor.getDescriptor());
    uint16_t* halves = static_cast<uint16_t*>(host.getMemPtr());
    for (uint64_t i = 0; i < values.size(); ++i) {
        uint32_t bits;
        std::memcpy(&bits, &values[i], sizeof(bits));
        ASSERT_EQ(bits & 0xFFFFU, 0U) << "not a BF16 value: " << values[i];
        halves[i] = static_cast<uint16_t>(bits >> 16);
    }
    gpuTensor.copyFromAsync(host, stream);
    stream.synchronize();
}

float bf16RoundToNearestEven(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    bits = (bits + 0x7FFFU + ((bits >> 16) & 1U)) & 0xFFFF0000U;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// The distance between neighbouring BF16 values at a magnitude (8 significant bits).
float bf16StepAt(float magnitude) {
    if (magnitude == 0.0f) {
        return 0.0f;
    }
    int exponent = 0;
    std::frexp(magnitude, &exponent);  // magnitude = f * 2^exponent, f in [0.5, 1)
    return std::ldexp(1.0f, exponent - 8);
}

}  // namespace

TEST(OptimizerStateDataType, StateIsStoredInTheChosenDataTypeAndDefaultsFollowTheWeights) {
    Stream stream(gpuPlacement);
    uint64_t id = 1000;
    for (const OptimizerCase& c : everyOptimizer()) {
        for (DataType weightsDType : {DataType::FP32, DataType::BF16}) {
            // nullopt: the optimizer's own default; then each choice.
            for (std::optional<std::optional<DataType>> choice :
                 {std::optional<std::optional<DataType>>{},
                  std::optional<std::optional<DataType>>{std::optional<DataType>(DataType::FP32)},
                  std::optional<std::optional<DataType>>{std::optional<DataType>(DataType::BF16)},
                  std::optional<std::optional<DataType>>{std::optional<DataType>()}}) {
                const std::string label = c.name + (weightsDType == DataType::FP32 ? " FP32 weights" : " BF16 weights") +
                                          (!choice.has_value()              ? " default"
                                           : !choice.value().has_value()     ? " by the weights"
                                           : choice.value() == DataType::FP32 ? " FP32"
                                                                              : " BF16");
                DataType expected;
                if (!choice.has_value()) {
                    expected = weightsDType == DataType::FP32 ? c.defaultStateForFp32Weights : c.defaultStateForBf16Weights;
                } else if (!choice.value().has_value()) {
                    expected = weightsDType == DataType::FP32 ? DataType::FP32 : DataType::BF16;
                } else {
                    expected = choice.value().value();
                }

                std::shared_ptr<Optimizer> optimizer = c.make(id++);
                if (choice.has_value()) {
                    optimizer->setStateDataType(choice.value());
                }
                Tensor weights(gpuPlacement, TensorDescriptor(weightsDType, {8, 16}));
                optimizer->compile(weights, stream);
                stream.synchronize();

                const std::vector<std::string> names = stateNames(optimizer);
                EXPECT_FALSE(names.empty()) << label;
                for (const std::string& name : names) {
                    EXPECT_EQ(stateOwner(optimizer).getOptimizerParameterTensor(name).getDataType(), expected) << label << " " << name;
                }

                // A clone keeps the choice.
                std::shared_ptr<Optimizer> clone = optimizer->clone();
                EXPECT_EQ(clone->getStateDataType(), optimizer->getStateDataType()) << label;
                EXPECT_EQ(clone->isStateDataTypeWeightsDataType(), optimizer->isStateDataTypeWeightsDataType()) << label;
            }
        }
        EXPECT_THROW(c.make(id++)->setStateDataType(DataType::FP16), std::invalid_argument);
    }
}

// FP16 weights, where following the weights (BF16 state, the default) and the legacy choice of the weights' own dtype
// (FP16 state: SGD's velocity before 1672, kept for saved networks that recorded it) differ.
TEST(OptimizerStateDataType, Fp16WeightsGetBf16StateByDefaultAndFp16StateByTheLegacyWeightsDataTypeChoice) {
    Stream stream(gpuPlacement);
    uint64_t id = 1500;
    for (const OptimizerCase& c : everyOptimizer()) {
        for (bool legacyWeightsDataType : {false, true}) {
            const std::string label = c.name + (legacyWeightsDataType ? " weights' dtype" : " default");
            std::shared_ptr<Optimizer> optimizer = c.make(id++);
            if (legacyWeightsDataType)
                optimizer->setStateDataTypeToWeightsDataType();
            EXPECT_EQ(optimizer->isStateDataTypeWeightsDataType(), legacyWeightsDataType) << label;
            EXPECT_FALSE(optimizer->getStateDataType().has_value()) << label;

            Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP16, {8, 16}));
            optimizer->compile(weights, stream);
            stream.synchronize();

            const std::vector<std::string> names = stateNames(optimizer);
            EXPECT_FALSE(names.empty()) << label;
            for (const std::string& name : names) {
                EXPECT_EQ(stateOwner(optimizer).getOptimizerParameterTensor(name).getDataType(),
                          legacyWeightsDataType ? DataType::FP16 : DataType::BF16)
                    << label << " " << name;
            }
        }
    }
}

// From the same state and gradient, the update that stores its state in BF16 stores one of the two BF16 values around
// what the same update stores in FP32, and (since the weights' update uses the state's FP32 value) moves the weights as
// the FP32 one does. Over the run some values round away from the nearest one: the rounding is stochastic.
TEST(OptimizerStateDataType, Bf16StateIsOneOfTheTwoBf16ValuesAroundTheFp32StateAfterEveryUpdate) {
    Stream stream(gpuPlacement);
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t steps = 4;
    uint64_t id = 2000;

    // A matrix (Muon's matrix path, Adafactor's factored path) and a vector (Muon's fallback, Adafactor unfactored).
    for (const std::vector<uint64_t>& dims : {std::vector<uint64_t>{8, 16}, std::vector<uint64_t>{128}}) {
        const uint64_t count = dims.size() == 2 ? dims[0] * dims[1] : dims[0];
        for (const OptimizerCase& c : everyOptimizer()) {
            const std::string label = c.name + (dims.size() == 2 ? " [8, 16]" : " [128]");
            std::shared_ptr<Optimizer> bf16 = c.make(id++);
            std::shared_ptr<Optimizer> fp32 = c.make(id++);
            bf16->setStateDataType(DataType::BF16);
            fp32->setStateDataType(DataType::FP32);

            const std::vector<float> initialWeights = pseudoRandomValues(count, 7, 1.0f);
            Tensor bf16Weights(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
            Tensor fp32Weights(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
            writeGpuFp32(bf16Weights, initialWeights, stream);
            writeGpuFp32(fp32Weights, initialWeights, stream);
            bf16->compile(bf16Weights, stream);
            fp32->compile(fp32Weights, stream);
            stream.synchronize();

            const std::vector<std::string> names = stateNames(bf16);
            ASSERT_FALSE(names.empty()) << label;
            ASSERT_EQ(names, stateNames(fp32)) << label;

            uint64_t roundedAway = 0;
            uint64_t compared = 0;
            for (uint32_t step = 0; step < steps; ++step) {
                // The FP32 twin starts this update from the BF16 one's state and weights.
                for (const std::string& name : names) {
                    writeGpuFp32(stateOwner(fp32).getOptimizerParameterTensor(name),
                                 readGpu(stateOwner(bf16).getOptimizerParameterTensor(name), stream),
                                 stream);
                }
                writeGpuFp32(fp32Weights, readGpu(bf16Weights, stream), stream);

                const std::vector<float> gradient = pseudoRandomValues(count, 100 + step, 2.0f);
                for (const std::shared_ptr<Optimizer>& optimizer : {bf16, fp32}) {
                    std::optional<Tensor> gradientTensor = optimizer->getWeightsGradient();
                    ASSERT_TRUE(gradientTensor.has_value()) << label;
                    writeGpuFp32(gradientTensor.value(), gradient, stream);
                    optimizer->updateWeights(batchSize);
                }
                stream.synchronize();

                for (const std::string& name : names) {
                    ASSERT_EQ(stateOwner(bf16).getOptimizerParameterTensor(name).getDataType(), DataType::BF16) << label << " " << name;
                    const std::vector<float> stored = readGpu(stateOwner(bf16).getOptimizerParameterTensor(name), stream);
                    const std::vector<float> exact = readGpu(stateOwner(fp32).getOptimizerParameterTensor(name), stream);
                    ASSERT_EQ(stored.size(), exact.size());
                    for (uint64_t i = 0; i < stored.size(); ++i) {
                        // Slack for the two kernels' FP32 values differing in their last places (contractions).
                        const float slack = 4e-7f * std::fabs(exact[i]) + 1e-38f;
                        EXPECT_LE(std::fabs(stored[i] - exact[i]), bf16StepAt(std::fabs(exact[i]) + slack) + slack)
                            << label << " step " << step << " " << name << " at " << i << ": BF16 " << stored[i] << ", FP32 " << exact[i];
                        roundedAway += stored[i] != bf16RoundToNearestEven(exact[i]) ? 1 : 0;
                        ++compared;
                    }
                }

                const std::vector<float> bf16WeightsAfter = readGpu(bf16Weights, stream);
                const std::vector<float> fp32WeightsAfter = readGpu(fp32Weights, stream);
                for (uint64_t i = 0; i < count; ++i) {
                    EXPECT_NEAR(bf16WeightsAfter[i], fp32WeightsAfter[i], 1e-5f * std::fabs(fp32WeightsAfter[i]) + 1e-7f)
                        << label << " step " << step << " weights at " << i;
                }
            }

            // AMSGrad's vhat (a running maximum) rounds to nearest; every other state stochastically.
            if (c.name != "AdamAmsgrad") {
                EXPECT_GT(roundedAway, 0u) << label << ": no value rounded away from the nearest of " << compared;
            }
            EXPECT_EQ(bf16->getStateRoundStep(), steps) << label;
            EXPECT_EQ(fp32->getStateRoundStep(), steps) << label;
        }
    }
}

// 1684: every optimizer computes its new weights in FP32, so BF16 weights are stored rounded stochastically: one of
// the two BF16 values around what the same update gives FP32 weights holding the same values (FP32 state on both, so
// only the weights' storage differs), and some away from the nearest. The rounding step advances for the weights.
TEST(OptimizerStateDataType, Bf16WeightsAreOneOfTheTwoBf16ValuesAroundTheFp32WeightsAfterEveryUpdate) {
    Stream stream(gpuPlacement);
    constexpr uint32_t batchSize = 4;
    constexpr uint32_t steps = 4;
    uint64_t id = 2500;

    std::vector<OptimizerCase> cases = everyOptimizer();
    cases.push_back({"Sgd", [](uint64_t id) { return std::make_shared<Sgd>(id, 0.01f, 0.0f, 0.0f, false); }, DataType::FP32, DataType::BF16});
    for (const std::vector<uint64_t>& dims : {std::vector<uint64_t>{8, 16}, std::vector<uint64_t>{128}}) {
        const uint64_t count = dims.size() == 2 ? dims[0] * dims[1] : dims[0];
        for (const OptimizerCase& c : cases) {
            const std::string label = c.name + (dims.size() == 2 ? " [8, 16]" : " [128]");
            std::shared_ptr<Optimizer> bf16 = c.make(id++);
            std::shared_ptr<Optimizer> fp32 = c.make(id++);
            bf16->setStateDataType(DataType::FP32);
            fp32->setStateDataType(DataType::FP32);

            std::vector<float> initialWeights = pseudoRandomValues(count, 11, 1.0f);
            for (float& w : initialWeights) w = bf16RoundToNearestEven(w);
            Tensor bf16Weights(gpuPlacement, TensorDescriptor(DataType::BF16, dims));
            Tensor fp32Weights(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
            writeGpu(bf16Weights, initialWeights, stream);
            writeGpu(fp32Weights, initialWeights, stream);
            bf16->compile(bf16Weights, stream);
            fp32->compile(fp32Weights, stream);
            stream.synchronize();

            const std::vector<std::string> names = stateNames(bf16);
            ASSERT_EQ(names, stateNames(fp32)) << label;

            uint64_t roundedAway = 0;
            uint64_t compared = 0;
            for (uint32_t step = 0; step < steps; ++step) {
                // The FP32 twin starts this update from the BF16 one's state and weights.
                for (const std::string& name : names) {
                    writeGpu(stateOwner(fp32).getOptimizerParameterTensor(name),
                             readGpu(stateOwner(bf16).getOptimizerParameterTensor(name), stream),
                             stream);
                }
                writeGpu(fp32Weights, readGpu(bf16Weights, stream), stream);

                std::vector<float> gradient = pseudoRandomValues(count, 200 + step, 2.0f);
                for (float& g : gradient) g = bf16RoundToNearestEven(g);  // the BF16 weights' gradient is BF16
                for (const std::shared_ptr<Optimizer>& optimizer : {bf16, fp32}) {
                    std::optional<Tensor> gradientTensor = optimizer->getWeightsGradient();
                    ASSERT_TRUE(gradientTensor.has_value()) << label;
                    writeGpu(gradientTensor.value(), gradient, stream);
                    optimizer->updateWeights(batchSize);
                }
                stream.synchronize();

                const std::vector<float> stored = readGpu(bf16Weights, stream);
                const std::vector<float> exact = readGpu(fp32Weights, stream);
                ASSERT_EQ(stored.size(), exact.size());
                for (uint64_t i = 0; i < count; ++i) {
                    // Slack for the two kernels' FP32 values differing in their last places (contractions).
                    const float slack = 4e-7f * std::fabs(exact[i]) + 1e-38f;
                    EXPECT_LE(std::fabs(stored[i] - exact[i]), bf16StepAt(std::fabs(exact[i]) + slack) + slack)
                        << label << " step " << step << " weights at " << i << ": BF16 " << stored[i] << ", FP32 " << exact[i];
                    roundedAway += stored[i] != bf16RoundToNearestEven(exact[i]) ? 1 : 0;
                    ++compared;
                }
            }

            // LARS's trust coefficient of 0.001 makes its updates about 1e-5, a few thousandths of a BF16 step here:
            // in four updates only a handful of draws would round away, so it is not held to one.
            if (c.name != "Lars") {
                EXPECT_GT(roundedAway, 0u) << label << ": no weight rounded away from the nearest of " << compared;
            }
            EXPECT_EQ(bf16->getStateRoundStep(), steps) << label;
        }
    }
}

TEST(OptimizerStateDataType, RoundStepIsInTheSnapshotRestoredAndCloned) {
    Stream stream(gpuPlacement);
    uint64_t id = 3000;
    for (const OptimizerCase& c : everyOptimizer()) {
        std::shared_ptr<Optimizer> optimizer = c.make(id++);
        optimizer->setStateDataType(DataType::BF16);
        Tensor weights(gpuPlacement, TensorDescriptor(DataType::FP32, {8, 16}));
        optimizer->compile(weights, stream);
        stream.synchronize();

        optimizer->setStateRoundStep(4321);
        EXPECT_EQ(optimizer->getStateRoundStep(), 4321u) << c.name;
        std::unordered_map<std::string, float> snapshot = optimizer->getAllHyperParameters();
        ASSERT_TRUE(snapshot.contains("stateRoundStep")) << c.name;
        EXPECT_FLOAT_EQ(snapshot.at("stateRoundStep"), 4321.0f) << c.name;

        std::shared_ptr<Optimizer> clone = optimizer->clone();
        EXPECT_EQ(clone->getStateRoundStep(), 4321u) << c.name;
        EXPECT_EQ(clone->getStateDataType(), std::optional<DataType>(DataType::BF16)) << c.name;

        std::shared_ptr<Optimizer> other = c.make(id++);
        other->setStateDataType(DataType::BF16);
        Tensor otherWeights(gpuPlacement, TensorDescriptor(DataType::FP32, {8, 16}));
        other->compile(otherWeights, stream);
        stream.synchronize();
        other->restoreHyperParameters(snapshot);
        EXPECT_EQ(other->getStateRoundStep(), 4321u) << c.name;

        optimizer->setStateRoundStep((1U << 24) + 5U);
        EXPECT_EQ(optimizer->getStateRoundStep(), 5u) << c.name;
    }
}
