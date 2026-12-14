#pragma once

#include "DeepLearning/Implementation/Layers/Optimizers/Optimizer.h"
#include "Utilities/Expression/Expression.h"

#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ThorImplementation {

// How an optimizer state is rounded when it is stored narrower than FP32: a state that follows the optimizer's state
// dtype option, and a state of a fixed dtype (an optimizer's own state(name, dtype)) whose new value the update computes
// in FP32.
enum class CustomOptimizerStateRounding {
    // An accumulating store (the default): rounded as Thor's stochastic-rounding setting says for the storage dtype
    // (Utilities/Common/RoundingSetting.h; stochastically for BF16 and FP8 by default, to nearest for FP16). Rounded
    // stochastically, a state updated by steps smaller than half its last place, as an exponential average with a decay
    // near 1 is, still moves, and stays unbiased.
    Accumulating,
    // To nearest, whatever the setting: for a state that never needs to creep, such as a running maximum.
    Nearest,
};

struct CustomOptimizerStateSpec {
    std::string name;
    DataType dtype = DataType::FP32;
    std::optional<std::vector<uint64_t>> shape = std::nullopt;
    bool useWeightsDType = false;
    // The state's dtype is the optimizer's state dtype option (Optimizer::setStateDataType), not `dtype`, and the
    // optimizer rounds its output into that dtype (as `rounding` says). The update expression returns the state's
    // new value in FP32 and uses that FP32 value for the rest of the update.
    bool followsStateDataType = false;
    CustomOptimizerStateRounding rounding = CustomOptimizerStateRounding::Accumulating;

    // A state of the weights' shape (or `shape`) in a fixed dtype. Stored narrower than FP32, an Accumulating one is
    // rounded as Thor's stochastic-rounding setting says for that dtype wherever the update computes its new value (as
    // the weights are): in FP32, or with a final op asking for 16-bit compute, which is moved to FP32 for the store. A
    // Nearest one, and any whose new value is not a computed value (a leaf, a stage boundary), to nearest.
    static CustomOptimizerStateSpec sameShapeAsWeights(std::string name,
                                                       DataType dtype = DataType::FP32,
                                                       CustomOptimizerStateRounding rounding = CustomOptimizerStateRounding::Accumulating,
                                                       std::optional<std::vector<uint64_t>> shape = std::nullopt) {
        CustomOptimizerStateSpec spec{std::move(name), dtype, std::move(shape), false};
        spec.rounding = rounding;
        return spec;
    }

    // A state of the weights' shape and dtype, rounded as sameShapeAsWeights says.
    static CustomOptimizerStateSpec sameShapeAndDTypeAsWeights(
        std::string name, CustomOptimizerStateRounding rounding = CustomOptimizerStateRounding::Accumulating) {
        CustomOptimizerStateSpec spec{std::move(name), DataType::FP32, std::nullopt, true};
        spec.rounding = rounding;
        return spec;
    }

    // A state of the weights' shape (or `shape`) stored in the optimizer's state dtype.
    static CustomOptimizerStateSpec optimizerState(std::string name,
                                                   CustomOptimizerStateRounding rounding = CustomOptimizerStateRounding::Accumulating,
                                                   std::optional<std::vector<uint64_t>> shape = std::nullopt) {
        CustomOptimizerStateSpec spec{std::move(name), DataType::FP32, std::move(shape), false};
        spec.followsStateDataType = true;
        spec.rounding = rounding;
        return spec;
    }

    [[nodiscard]] static bool isNarrowWeightsDType(DataType weightsDType) { return Optimizer::isNarrowWeightsDataType(weightsDType); }
};

struct CustomOptimizerUpdateExpression {
    std::vector<std::pair<std::string, Expression>> outputs;
};

class CustomOptimizerUpdateContext {
   public:
    enum class Mode { Dense, SparseRows };

    CustomOptimizerUpdateContext(const Tensor& weights,
                                 Expression gradient,
                                 std::string namePrefix,
                                 Mode mode,
                                 std::unordered_map<std::string, DataType> stateDataTypes = {});

    [[nodiscard]] const Tensor& weightsTensor() const { return weights_; }
    [[nodiscard]] const std::string& namePrefix() const { return namePrefix_; }
    [[nodiscard]] Mode mode() const { return mode_; }
    [[nodiscard]] bool isDense() const { return mode_ == Mode::Dense; }
    [[nodiscard]] bool isSparseRows() const { return mode_ == Mode::SparseRows; }

    [[nodiscard]] Expression weights(DataType outputDType = DataType::FP32, DataType computeDType = DataType::FP32) const;
    [[nodiscard]] Expression gradient() const { return gradient_; }
    [[nodiscard]] Expression state(const std::string& name,
                                   DataType outputDType = DataType::FP32,
                                   DataType computeDType = DataType::FP32) const;
    [[nodiscard]] Expression runtimeScalar(const std::string& name,
                                           DataType outputDType = DataType::FP32,
                                           DataType computeDType = DataType::FP32) const;
    // The dtype of a state's storage (what its output is stored as).
    [[nodiscard]] DataType stateDataType(const std::string& name) const;
    // The seed of this update's stochastic rounding (a runtime scalar; created once per expression).
    [[nodiscard]] Expression stateRoundSeed() const;
    [[nodiscard]] bool usesStateRoundSeed() const { return stateRoundSeed_.has_value(); }
    // The seed of the weights' stochastic rounding (a runtime scalar of its own, so the weights' rounding does not
    // repeat the states'; created once per expression).
    [[nodiscard]] Expression weightsRoundSeed() const;
    [[nodiscard]] bool usesWeightsRoundSeed() const { return weightsRoundSeed_.has_value(); }

    [[nodiscard]] std::string weightsInputName() const;
    [[nodiscard]] std::string stateInputName(const std::string& name) const;
    [[nodiscard]] std::string runtimeScalarName(const std::string& name) const;

   private:
    const Tensor& weights_;
    Expression gradient_;
    std::string namePrefix_;
    Mode mode_;
    std::unordered_map<std::string, DataType> stateDataTypes_;
    mutable std::optional<Expression> stateRoundSeed_;
    mutable std::optional<Expression> weightsRoundSeed_;
};

class CustomOptimizer : public Optimizer {
   public:
    using UpdateExpressionBuilder = std::function<CustomOptimizerUpdateExpression(const CustomOptimizerUpdateContext&)>;
    using RuntimeScalarBuilder = std::function<std::unordered_map<std::string, float>(uint32_t batchSize,
                                                                                      const std::string& namePrefix)>;
    using HyperParameterUpdateBuilder = std::function<std::unordered_map<std::string, float>(uint64_t epoch,
                                                                                             uint64_t batch,
                                                                                             uint64_t batchesPerEpoch)>;
    using HyperParameterSnapshotBuilder = std::function<std::unordered_map<std::string, float>()>;
    using HyperParameterRestoreBuilder = std::function<void(const std::unordered_map<std::string, float>&)>;

    CustomOptimizer(uint64_t id,
                    std::vector<CustomOptimizerStateSpec> stateSpecs,
                    UpdateExpressionBuilder updateExpressionBuilder,
                    RuntimeScalarBuilder runtimeScalarBuilder = {},
                    bool supportsSparseRowGradients = false,
                    HyperParameterUpdateBuilder hyperParameterUpdateBuilder = {},
                    HyperParameterSnapshotBuilder hyperParameterSnapshotBuilder = {},
                    HyperParameterRestoreBuilder hyperParameterRestoreBuilder = {});

    void compile(const Tensor& weights, Stream& gradientUpdateStream, bool materializeDenseGradient = true) override;
    SparseRowGradient compileSparseRows(const Tensor& weights, uint64_t maxSparseRows, Stream& gradientUpdateStream) override;

    [[nodiscard]] bool supportsSparseRowGradients() const override { return supportsSparseRowGradients_; }
    [[nodiscard]] bool supportsSparseRowUpdateFusion() const override { return supportsSparseRowGradients_; }
    [[nodiscard]] bool supportsDenseUpdateFusion() const override { return true; }

    [[nodiscard]] DenseOptimizerExpression toDenseUpdateExpression(const Tensor& weights,
                                                                   const Expression& gradient,
                                                                   const std::string& namePrefix) override;
    [[nodiscard]] SparseRowOptimizerExpression toSparseRowUpdateExpression(const Tensor& weights,
                                                                           SparseRowGradient& sparseRowGradient) override;

    [[nodiscard]] std::unordered_map<std::string, float> denseUpdateRuntimeScalars(uint32_t batchSize,
                                                                                   const std::string& namePrefix) override;
    [[nodiscard]] std::unordered_map<std::string, float> sparseRowUpdateRuntimeScalars(uint32_t batchSize) override;

    void updateWeights(uint32_t batchSize) override;
    void updateSparseRows(uint32_t batchSize) override;

    std::unordered_map<std::string, float> updateHyperParameters(uint64_t epoch, uint64_t batch, uint64_t batchesPerEpoch) override;
    std::unordered_map<std::string, float> getAllHyperParameters() override;
    void restoreHyperParameters(const std::unordered_map<std::string, float>& hyperParameters) override;

    const std::vector<CustomOptimizerStateSpec>& getStateSpecs() const { return stateSpecs_; }

    std::shared_ptr<Optimizer> clone() const override {
        auto copy = std::make_shared<CustomOptimizer>(getId(),
                                                      stateSpecs_,
                                                      updateExpressionBuilder_,
                                                      runtimeScalarBuilder_,
                                                      supportsSparseRowGradients_,
                                                      hyperParameterUpdateBuilder_,
                                                      hyperParameterSnapshotBuilder_,
                                                      hyperParameterRestoreBuilder_);
        copyStateStorageOptionsTo(*copy);
        return copy;
    }

    // The runtime scalar holding the stochastic rounding's seed (no optimizer's own scalar may take the name).
    static constexpr const char* kStateRoundSeedName = "stateRoundSeed";
    // The runtime scalar holding the weights' rounding seed.
    static constexpr const char* kWeightsRoundSeedName = "weightsRoundSeed";
    // The weights' rounding seed at a rounding step: the seed of the step with some of its 24 bits flipped, so it
    // differs from the states' seed of the same update (a weight and a state holding the same value round apart).
    [[nodiscard]] static float weightsStochasticRoundSeed(uint32_t step);
    // The hyperparameter-snapshot entry holding the rounding step.
    static constexpr const char* kStateRoundStepName = "stateRoundStep";

   private:
    void validateReadyToBuildExpression(const Tensor& weights) const;
    void ensureStateParameters(const Tensor& weights);
    CustomOptimizerUpdateExpression buildAndValidateUpdateExpression(const CustomOptimizerUpdateContext& context);
    [[nodiscard]] bool hasStateFollowingStateDataType() const;
    // Whether the optimizer keeps a rounding step: it has a state following the state dtype option, or an update
    // expression rounds a state or the weights stochastically. The step advances with every update and is snapshotted.
    [[nodiscard]] bool usesRoundingStep() const;
    std::unordered_map<std::string, Tensor> stateInputTensors(const std::string& namePrefix);
    std::unordered_map<std::string, DataType> stateDataTypes();
    std::unordered_map<std::string, Tensor> preallocatedOutputTensors(const CustomOptimizerUpdateExpression& updateExpression,
                                                                      const Tensor& weights);

    std::vector<CustomOptimizerStateSpec> stateSpecs_;
    UpdateExpressionBuilder updateExpressionBuilder_;
    RuntimeScalarBuilder runtimeScalarBuilder_;
    HyperParameterUpdateBuilder hyperParameterUpdateBuilder_;
    HyperParameterSnapshotBuilder hyperParameterSnapshotBuilder_;
    HyperParameterRestoreBuilder hyperParameterRestoreBuilder_;
    bool supportsSparseRowGradients_ = false;
    // Set once an update expression stores a state (one following the state dtype option, or a fixed-dtype
    // Accumulating one) through the stochastic rounding: the runtime scalars then carry the seed.
    bool roundsState_ = false;
    // Narrow weights whose new value the update computes in FP32, in a dtype the stochastic-rounding setting rounds
    // stochastically: stored rounded stochastically.
    bool roundsWeights_ = false;
};

}  // namespace ThorImplementation
