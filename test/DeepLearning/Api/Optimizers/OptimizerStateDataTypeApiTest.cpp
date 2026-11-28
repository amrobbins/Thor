// The state dtype option through the API: every optimizer's Builder takes it, the json records it (and a json from
// before the option keeps the state it had), a stamp carries it and the saved rounding step to the physical optimizer,
// and a json saved with state records each state's dtype.

#include "DeepLearning/Api/Optimizers/ASGD.h"
#include "DeepLearning/Api/Optimizers/Adadelta.h"
#include "DeepLearning/Api/Optimizers/Adafactor.h"
#include "DeepLearning/Api/Optimizers/Adagrad.h"
#include "DeepLearning/Api/Optimizers/Adam.h"
#include "DeepLearning/Api/Optimizers/AdamW.h"
#include "DeepLearning/Api/Optimizers/Adamax.h"
#include "DeepLearning/Api/Optimizers/Lamb.h"
#include "DeepLearning/Api/Optimizers/Lars.h"
#include "DeepLearning/Api/Optimizers/Muon.h"
#include "DeepLearning/Api/Optimizers/NAdam.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"
#include "DeepLearning/Api/Optimizers/RAdam.h"
#include "DeepLearning/Api/Optimizers/RMSprop.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"

#include "gtest/gtest.h"

#include <nlohmann/json.hpp>

#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace Api = Thor;
namespace Impl = ThorImplementation;

namespace {

using DataType = Impl::DataType;
using Option = std::optional<std::optional<DataType>>;  // unset, or the builder's choice (nullopt: by the weights)

Impl::TensorPlacement gpuPlacement(Impl::TensorPlacement::MemDevices::GPU, 0);

template <typename Builder>
std::shared_ptr<Api::Optimizer> buildWith(Builder builder, const Option& option) {
    if (option.has_value())
        builder.stateDataType(option.value());
    return builder.build();
}

enum class Default { FP32, ByWeights, WeightsDataType };

struct OptimizerCase {
    std::string name;
    std::function<std::shared_ptr<Api::Optimizer>(const Option&)> build;
    Default byDefault;
};

std::vector<OptimizerCase> everyOptimizer() {
    return {
        {"adam", [](const Option& o) { return buildWith(Api::Adam::Builder(), o); }, Default::ByWeights},
        {"adamw", [](const Option& o) { return buildWith(Api::AdamW::Builder(), o); }, Default::ByWeights},
        {"nadam", [](const Option& o) { return buildWith(Api::NAdam::Builder(), o); }, Default::ByWeights},
        {"radam", [](const Option& o) { return buildWith(Api::RAdam::Builder(), o); }, Default::ByWeights},
        {"adamax", [](const Option& o) { return buildWith(Api::Adamax::Builder(), o); }, Default::ByWeights},
        {"lamb", [](const Option& o) { return buildWith(Api::Lamb::Builder(), o); }, Default::ByWeights},
        {"lars", [](const Option& o) { return buildWith(Api::Lars::Builder(), o); }, Default::ByWeights},
        {"muon", [](const Option& o) { return buildWith(Api::Muon::Builder(), o); }, Default::ByWeights},
        {"asgd", [](const Option& o) { return buildWith(Api::ASGD::Builder(), o); }, Default::ByWeights},
        {"rmsprop", [](const Option& o) { return buildWith(Api::RMSprop::Builder(), o); }, Default::ByWeights},
        {"adagrad", [](const Option& o) { return buildWith(Api::Adagrad::Builder(), o); }, Default::ByWeights},
        {"adadelta", [](const Option& o) { return buildWith(Api::Adadelta::Builder(), o); }, Default::ByWeights},
        {"adafactor", [](const Option& o) { return buildWith(Api::Adafactor::Builder(), o); }, Default::ByWeights},
        {"sgd", [](const Option& o) { return buildWith(Api::Sgd::Builder().momentum(0.9f), o); }, Default::ByWeights},
    };
}

std::optional<DataType> expectedDataType(Default byDefault, const Option& option) {
    if (option.has_value())
        return option.value();
    if (byDefault == Default::FP32)
        return DataType::FP32;
    return std::nullopt;
}

bool expectedWeightsDataType(Default byDefault, const Option& option) { return !option.has_value() && byDefault == Default::WeightsDataType; }

std::string expectedJsonName(Default byDefault, const Option& option) {
    if (expectedWeightsDataType(byDefault, option))
        return "weights";
    const std::optional<DataType> dataType = expectedDataType(byDefault, option);
    if (!dataType.has_value())
        return "auto";
    return dataType.value() == DataType::FP32 ? "fp32" : "bf16";
}

std::shared_ptr<Api::Optimizer> deserialized(const json& j) {
    std::shared_ptr<thor_file::TarReader> noArchive;
    return Api::Optimizer::deserialize(noArchive, j, nullptr);
}

const std::vector<Option>& everyOption() {
    static const std::vector<Option> options = {Option{}, Option{DataType::FP32}, Option{DataType::BF16}, std::make_optional(std::optional<DataType>{})};
    return options;
}

std::string optionName(const Option& option) {
    if (!option.has_value())
        return "unset";
    if (!option.value().has_value())
        return "by the weights";
    return option.value().value() == DataType::FP32 ? "fp32" : "bf16";
}

// Every "<name>_tensor" of j and of a nested fallback's saved state, with the json it is in.
void collectStateFiles(const json& j, std::vector<std::pair<const json*, std::string>>& files) {
    for (const auto& [key, value] : j.items()) {
        if (value.is_string() && key.size() > 7 && key.compare(key.size() - 7, 7, "_tensor") == 0)
            files.emplace_back(&j, key.substr(0, key.size() - 7));
    }
    if (j.contains("fallback_optimizer_state"))
        collectStateFiles(j.at("fallback_optimizer_state"), files);
}

}  // namespace

TEST(OptimizerStateDataTypeApi, EveryBuilderTakesTheStateDataTypeAndTheJsonRecordsIt) {
    for (const OptimizerCase& c : everyOptimizer()) {
        for (const Option& option : everyOption()) {
            const std::string label = c.name + ", " + optionName(option);
            std::shared_ptr<Api::Optimizer> optimizer = c.build(option);
            ASSERT_NE(optimizer, nullptr) << label;
            EXPECT_EQ(optimizer->getStateDataType(), expectedDataType(c.byDefault, option)) << label;
            EXPECT_EQ(optimizer->isStateDataTypeWeightsDataType(), expectedWeightsDataType(c.byDefault, option)) << label;

            const json j = optimizer->architectureJson();
            ASSERT_TRUE(j.contains("state_dtype")) << label;
            EXPECT_EQ(j.at("state_dtype").get<std::string>(), expectedJsonName(c.byDefault, option)) << label;
            EXPECT_EQ(j.at("state_round_step").get<uint32_t>(), 0u) << label;

            std::shared_ptr<Api::Optimizer> loaded = deserialized(j);
            ASSERT_NE(loaded, nullptr) << label;
            EXPECT_EQ(loaded->getStateDataType(), optimizer->getStateDataType()) << label;
            EXPECT_EQ(loaded->isStateDataTypeWeightsDataType(), optimizer->isStateDataTypeWeightsDataType()) << label;
            EXPECT_EQ(loaded->architectureJson().at("state_dtype"), j.at("state_dtype")) << label;

            // A json from before the option: the state it had then (FP32; SGD's velocity the weights' dtype), not the
            // default of a new optimizer.
            json legacy = j;
            legacy.erase("state_dtype");
            legacy.erase("state_round_step");
            std::shared_ptr<Api::Optimizer> fromLegacy = deserialized(legacy);
            ASSERT_NE(fromLegacy, nullptr) << label;
            if (c.name == "sgd") {
                EXPECT_TRUE(fromLegacy->isStateDataTypeWeightsDataType()) << label;
                EXPECT_FALSE(fromLegacy->getStateDataType().has_value()) << label;
            } else {
                EXPECT_FALSE(fromLegacy->isStateDataTypeWeightsDataType()) << label;
                EXPECT_EQ(fromLegacy->getStateDataType(), std::optional<DataType>(DataType::FP32)) << label;
            }

            json unsupported = j;
            unsupported["state_dtype"] = "fp16";
            {
                SCOPED_TRACE(label);
                EXPECT_THROW((void)deserialized(unsupported), std::runtime_error);
            }
        }
        SCOPED_TRACE(c.name);
        EXPECT_THROW((void)c.build(Option{DataType::FP16}), std::invalid_argument);
        EXPECT_THROW((void)c.build(Option{DataType::FP8_E4M3}), std::invalid_argument);
    }
}

TEST(OptimizerStateDataTypeApi, StampCarriesTheOptionAndTheSavedRoundStep) {
    for (const OptimizerCase& c : everyOptimizer()) {
        for (const Option& option : everyOption()) {
            const std::string label = c.name + ", " + optionName(option);
            std::shared_ptr<Api::Optimizer> optimizer = c.build(option);
            std::shared_ptr<Impl::Optimizer> physical = optimizer->stamp(nullptr);
            ASSERT_NE(physical, nullptr) << label;
            EXPECT_EQ(physical->getStateDataType(), optimizer->getStateDataType()) << label;
            EXPECT_EQ(physical->isStateDataTypeWeightsDataType(), optimizer->isStateDataTypeWeightsDataType()) << label;
            EXPECT_EQ(physical->getStateRoundStep(), 0u) << label;

            json j = optimizer->architectureJson();
            j["state_round_step"] = 4321u;
            std::shared_ptr<Api::Optimizer> loaded = deserialized(j);
            ASSERT_NE(loaded, nullptr) << label;
            EXPECT_EQ(loaded->stamp(nullptr)->getStateRoundStep(), 4321u) << label;

            loaded->initializeStateAsNew();
            EXPECT_EQ(loaded->stamp(nullptr)->getStateRoundStep(), 0u) << label;
        }
    }
}

TEST(OptimizerStateDataTypeApi, SavedStateRecordsEachStateDataTypeAndTheRoundStep) {
    Stream stream(gpuPlacement);
    uint32_t archiveNumber = 0;
    for (const OptimizerCase& c : everyOptimizer()) {
        // [8, 16]: Muon's matrix path, Adafactor factored. [128]: Muon's fallback, Adafactor unfactored.
        for (const std::vector<uint64_t>& shape : {std::vector<uint64_t>{8, 16}, std::vector<uint64_t>{128}}) {
            for (DataType stateDataType : {DataType::BF16, DataType::FP32}) {
                const std::string label =
                    c.name + (shape.size() == 2 ? " [8, 16] " : " [128] ") + (stateDataType == DataType::BF16 ? "bf16" : "fp32");
                std::shared_ptr<Api::Optimizer> optimizer = c.build(Option{stateDataType});
                std::shared_ptr<Impl::Optimizer> physical = optimizer->stamp(nullptr);
                Impl::Tensor weights(gpuPlacement, Impl::TensorDescriptor(DataType::FP32, shape));
                optimizer->compile(physical, weights, stream);
                stream.synchronize();
                physical->setStateRoundStep(1234);

                thor_file::TarWriter archiveWriter("optimizer_state_dtype_api_test_" + std::to_string(archiveNumber++));
                const json j = optimizer->serialize(archiveWriter, stream, physical, "layer7_weights", /*saveOptimizerState=*/true);
                EXPECT_EQ(j.at("state_round_step").get<uint32_t>(), 1234u) << label;
                EXPECT_EQ(j.at("state_dtype").get<std::string>(), stateDataType == DataType::BF16 ? "bf16" : "fp32") << label;

                std::vector<std::pair<const json*, std::string>> files;
                collectStateFiles(j, files);
                EXPECT_FALSE(files.empty()) << label;
                for (const auto& [where, stateName] : files) {
                    ASSERT_TRUE(where->contains(stateName + "_dtype")) << label << ": " << stateName;
                    EXPECT_EQ(where->at(stateName + "_dtype").get<std::string>(), stateDataType == DataType::BF16 ? "bf16" : "fp32")
                        << label << ": " << stateName;
                    EXPECT_EQ(where->at("state_round_step").get<uint32_t>(), 1234u) << label << ": " << stateName;
                }

                // Loaded, it stamps with the saved option and round step.
                std::shared_ptr<Api::Optimizer> loaded = deserialized(j);
                ASSERT_NE(loaded, nullptr) << label;
                std::shared_ptr<Impl::Optimizer> loadedPhysical = loaded->stamp(nullptr);
                EXPECT_EQ(loadedPhysical->getStateDataType(), std::optional<DataType>(stateDataType)) << label;
                EXPECT_EQ(loadedPhysical->getStateRoundStep(), 1234u) << label;
            }
        }
    }
}
