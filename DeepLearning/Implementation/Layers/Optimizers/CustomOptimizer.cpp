#include "DeepLearning/Implementation/Layers/Optimizers/CustomOptimizer.h"

#include "DeepLearning/Implementation/Initializers/ZerosInitializer.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Diagnostics/TrainingDiagnostics.h"
#include "Utilities/Expression/ExpressionInternal.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Common/RoundingSetting.h"
#include "Utilities/Expression/StochasticRound.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <stdexcept>

using namespace std;

namespace ThorImplementation {

CustomOptimizerUpdateContext::CustomOptimizerUpdateContext(const Tensor& weights,
                                                           Expression gradient,
                                                           std::string namePrefix,
                                                           Mode mode,
                                                           std::unordered_map<std::string, DataType> stateDataTypes)
    : weights_(weights),
      gradient_(std::move(gradient)),
      namePrefix_(std::move(namePrefix)),
      mode_(mode),
      stateDataTypes_(std::move(stateDataTypes)) {}

DataType CustomOptimizerUpdateContext::stateDataType(const std::string& name) const {
    auto it = stateDataTypes_.find(name);
    if (it == stateDataTypes_.end()) {
        throw std::invalid_argument("CustomOptimizer has no state named '" + name + "'.");
    }
    return it->second;
}

Expression CustomOptimizerUpdateContext::stateRoundSeed() const {
    if (!stateRoundSeed_.has_value()) {
        stateRoundSeed_ = runtimeScalar(CustomOptimizer::kStateRoundSeedName, DataType::FP32, DataType::FP32);
    }
    return stateRoundSeed_.value();
}

Expression CustomOptimizerUpdateContext::weightsRoundSeed() const {
    if (!weightsRoundSeed_.has_value()) {
        weightsRoundSeed_ = runtimeScalar(CustomOptimizer::kWeightsRoundSeedName, DataType::FP32, DataType::FP32);
    }
    return weightsRoundSeed_.value();
}

namespace {

// How an update output's root node computes, for an accumulating store: in FP32 (asked for, or the default for fused
// pointwise nodes), in a narrow float (asked for: FP16, BF16, or FP8, which pointwise nodes compute in BF16), or
// neither: a leaf (an unchanged input or a constant) or a stage boundary (a matmul, a normalization: its own output
// policy), or a non-float compute dtype.
enum class StoreRootCompute { Fp32, Narrow, Other };

StoreRootCompute storeRootCompute(const Expression& expression) {
    if (!ExpressionInternalAccess::hasRoot(expression)) {
        return StoreRootCompute::Other;
    }
    const ExprOp op = ExpressionInternalAccess::rootOp(expression);
    if (Expression::isLeafOp(op) || isExpressionCompilerStageBoundaryOp(op)) {
        return StoreRootCompute::Other;
    }
    const std::optional<DataType> computeDType = ExpressionInternalAccess::rootSemantics(expression).compute_dtype;
    if (!computeDType.has_value() || computeDType.value() == DataType::FP32) {
        return StoreRootCompute::Fp32;
    }
    switch (computeDType.value()) {
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return StoreRootCompute::Narrow;
        default:
            return StoreRootCompute::Other;
    }
}

// A root asked to compute in a narrow float, moved to FP32 for the stochastic store: the root node alone (typically the
// update's final add, w - delta or beta * s + delta) computes in FP32 and gives its FP32 value; its operands keep the
// arithmetic they ask for. Rounded to nearest in 16 bits first, an update under half a 16-bit step of the stored value
// would be lost before the stochastic rounding saw it (BF16 compute into E4M3 weights: everything under 1/32 of an FP8
// step); in FP32 the stochastic rounding gets all of it. The cost is one op in FP32 instead of 16 bits in a stage that is
// memory bound, and the stochastic rounding's FP32 node already keeps the stage off the packed 16-bit paths.
Expression withFp32Root(const Expression& expression) { return expression.withDTypes(DataType::FP32, DataType::FP32); }

// The FP32 value an accumulating store rounds stochastically, or nullopt where the store is the expression's own
// conversion (to nearest): a root computing in FP32 gives its value as is, a narrow-compute root is moved to FP32
// (withFp32Root), anything else (storeRootCompute's Other) is not rounded stochastically.
std::optional<Expression> stochasticStoreValue(const Expression& expression) {
    switch (storeRootCompute(expression)) {
        case StoreRootCompute::Fp32:
            return expression.withOutputDType(DataType::FP32);
        case StoreRootCompute::Narrow:
            return withFp32Root(expression);
        case StoreRootCompute::Other:
            return std::nullopt;
    }
    return std::nullopt;
}

// Whether an accumulating store into `dtype` rounds stochastically: a narrow float that Thor's stochastic-rounding
// setting rounds so, read when the update expression is built (as the kernel compiled from it will read it). Where the
// setting says to nearest, the store is a plain conversion and the update needs no seed or stochastic-round stage.
bool accumulatingStoreRoundsStochastically(DataType dtype) {
    const bool narrowFloat =
        dtype == DataType::BF16 || dtype == DataType::FP16 || dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2;
    return narrowFloat && thor::rounding::usesStochasticRounding(dtype);
}

}  // namespace

float CustomOptimizer::weightsStochasticRoundSeed(uint32_t step) { return stochasticRoundSeed(step ^ 0x5A5A5AU); }

Expression CustomOptimizerUpdateContext::weights(DataType outputDType, DataType computeDType) const {
    return Expression::input(weightsInputName(), outputDType, computeDType);
}

Expression CustomOptimizerUpdateContext::state(const std::string& name, DataType outputDType, DataType computeDType) const {
    if (name.empty()) {
        throw std::invalid_argument("CustomOptimizer state input name cannot be empty.");
    }
    return Expression::input(stateInputName(name), outputDType, computeDType);
}

Expression CustomOptimizerUpdateContext::runtimeScalar(const std::string& name, DataType outputDType, DataType computeDType) const {
    if (name.empty()) {
        throw std::invalid_argument("CustomOptimizer runtime scalar name cannot be empty.");
    }
    return Expression::runtimeScalar(runtimeScalarName(name), outputDType, computeDType);
}

std::string CustomOptimizerUpdateContext::weightsInputName() const { return namePrefix_ + "weights_in"; }

std::string CustomOptimizerUpdateContext::stateInputName(const std::string& name) const { return namePrefix_ + name + "_in"; }

std::string CustomOptimizerUpdateContext::runtimeScalarName(const std::string& name) const { return namePrefix_ + name; }

namespace {

#if THOR_ENABLE_TRAINING_UPDATE_DIAGNOSTICS
bool trainingUpdateDiagnosticsEnabled() {
    const char* value = std::getenv("THOR_TRAINING_UPDATE_DIAGNOSTICS");
    return value != nullptr && value[0] != '\0' && std::string(value) != "0";
}
#else
constexpr bool trainingUpdateDiagnosticsEnabled() { return false; }
#endif

std::string joinRuntimeScalars(const std::unordered_map<std::string, float>& scalars) {
    std::vector<std::string> items;
    items.reserve(scalars.size());
    for (const auto& [name, value] : scalars) {
        items.push_back(name + "=" + std::to_string(value));
    }
    std::sort(items.begin(), items.end());
    std::string result;
    for (const std::string& item : items) {
        if (!result.empty()) {
            result += ",";
        }
        result += item;
    }
    if (result.empty()) {
        return "<none>";
    }
    return result;
}

void validateName(const std::string& name, const std::string& what) {
    if (name.empty()) {
        throw std::invalid_argument("CustomOptimizer " + what + " name cannot be empty.");
    }
    if (name == "weights" || name == "weights_in" || name == "gradient") {
        throw std::invalid_argument("CustomOptimizer " + what + " name '" + name + "' is reserved.");
    }
    if (name.length() >= 2 && name[0] == '_' && name[1] == '_') {
        throw std::invalid_argument("CustomOptimizer " + what + " name cannot start with __: " + name);
    }
}

std::vector<uint64_t> stateShapeForWeights(const CustomOptimizerStateSpec& spec, const Tensor& weights) {
    return spec.shape.value_or(weights.getDimensions());
}

}  // namespace

CustomOptimizer::CustomOptimizer(uint64_t id,
                                 std::vector<CustomOptimizerStateSpec> stateSpecs,
                                 UpdateExpressionBuilder updateExpressionBuilder,
                                 RuntimeScalarBuilder runtimeScalarBuilder,
                                 bool supportsSparseRowGradients,
                                 HyperParameterUpdateBuilder hyperParameterUpdateBuilder,
                                 HyperParameterSnapshotBuilder hyperParameterSnapshotBuilder,
                                 HyperParameterRestoreBuilder hyperParameterRestoreBuilder)
    : Optimizer(id),
      stateSpecs_(std::move(stateSpecs)),
      updateExpressionBuilder_(std::move(updateExpressionBuilder)),
      runtimeScalarBuilder_(std::move(runtimeScalarBuilder)),
      hyperParameterUpdateBuilder_(std::move(hyperParameterUpdateBuilder)),
      hyperParameterSnapshotBuilder_(std::move(hyperParameterSnapshotBuilder)),
      hyperParameterRestoreBuilder_(std::move(hyperParameterRestoreBuilder)),
      supportsSparseRowGradients_(supportsSparseRowGradients) {
    if (!updateExpressionBuilder_) {
        throw std::invalid_argument("CustomOptimizer requires an update expression builder.");
    }

    std::set<std::string> seenStateNames;
    for (const CustomOptimizerStateSpec& spec : stateSpecs_) {
        validateName(spec.name, "state");
        if (!seenStateNames.insert(spec.name).second) {
            throw std::invalid_argument("Duplicate CustomOptimizer state name: " + spec.name);
        }
        if (spec.shape.has_value()) {
            if (spec.shape->empty()) {
                throw std::invalid_argument("CustomOptimizer state '" + spec.name + "' shape cannot be empty.");
            }
            for (uint64_t dim : spec.shape.value()) {
                if (dim == 0) {
                    throw std::invalid_argument("CustomOptimizer state '" + spec.name + "' shape cannot contain zero dimensions.");
                }
            }
        }
    }
}

void CustomOptimizer::validateReadyToBuildExpression(const Tensor& weights) const {
    THOR_THROW_IF_FALSE(weights.isInitialized());
    THOR_THROW_IF_FALSE(gradientUpdateStream.isInitialized());
    if (weights.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        throw std::invalid_argument("CustomOptimizer weights tensor must be on GPU.");
    }
}

void CustomOptimizer::ensureStateParameters(const Tensor& weights) {
    validateReadyToBuildExpression(weights);

    const DataType weightsDType = weights.getDescriptor().getDataType();
    const auto stateDTypeForWeights = [&](const CustomOptimizerStateSpec& spec) {
        if (spec.followsStateDataType) {
            return resolveStateDataType(weightsDType);
        }
        return spec.useWeightsDType ? weightsDType : spec.dtype;
    };

    for (const CustomOptimizerStateSpec& spec : stateSpecs_) {
        const std::vector<uint64_t> stateShape = stateShapeForWeights(spec, weights);
        const DataType stateDType = stateDTypeForWeights(spec);
        if (!hasParameter(spec.name)) {
            auto parameter = std::make_shared<PhysicalParameter>(spec.name, false, stateShape, stateDType);
            auto initializer = std::make_shared<ZerosInitializer>();
            parameter->setInitializer(initializer->clone());
            addParameter(parameter);
            parameter->compileStorage(weights);
            parameter->compileInitializer();
            THOR_THROW_IF_FALSE(parameter->getStorage().has_value());
            parameter->initialize(gradientUpdateStream);
            continue;
        }

        std::shared_ptr<PhysicalParameter> parameter = getParameter(spec.name);
        if (!parameter->getStorage().has_value()) {
            parameter->compileStorage(weights);
            parameter->compileInitializer();
            THOR_THROW_IF_FALSE(parameter->getStorage().has_value());
            parameter->initialize(gradientUpdateStream);
        }

        Tensor storage = parameter->getStorage().value();
        if (storage.getDimensions() != stateShape) {
            throw std::runtime_error("CustomOptimizer state '" + spec.name + "' storage shape does not match the requested shape.");
        }
        // A state whose dtype is left to the weights keeps whichever of FP32 and BF16 its storage already has.
        const bool eitherOfTwo = spec.followsStateDataType && !getStateDataType().has_value() &&
                                 (storage.getDataType() == DataType::FP32 || storage.getDataType() == DataType::BF16);
        if (storage.getDataType() != stateDType && !eitherOfTwo) {
            throw std::runtime_error("CustomOptimizer state '" + spec.name + "' storage dtype does not match the requested dtype.");
        }
    }
}

bool CustomOptimizer::hasStateFollowingStateDataType() const {
    return std::any_of(stateSpecs_.begin(), stateSpecs_.end(), [](const CustomOptimizerStateSpec& spec) { return spec.followsStateDataType; });
}

bool CustomOptimizer::usesRoundingStep() const { return hasStateFollowingStateDataType() || roundsState_ || roundsWeights_; }

CustomOptimizerUpdateExpression CustomOptimizer::buildAndValidateUpdateExpression(const CustomOptimizerUpdateContext& context) {
    CustomOptimizerUpdateExpression updateExpression = updateExpressionBuilder_(context);

    // A state that follows the state dtype option is returned in FP32; it is rounded here into its storage's dtype: an
    // accumulating state as the stochastic-rounding setting says for that dtype, any other to nearest. A fixed-dtype
    // Accumulating state computed in FP32 is rounded the same way. The rest of the update (the weights, other states)
    // uses the FP32 value it was computed from.
    for (auto& [name, expression] : updateExpression.outputs) {
        auto specIt = std::find_if(stateSpecs_.begin(), stateSpecs_.end(), [&](const CustomOptimizerStateSpec& spec) {
            return spec.name == name;
        });
        if (specIt == stateSpecs_.end()) {
            continue;
        }
        const DataType storageDType = context.stateDataType(name);
        if (!specIt->followsStateDataType) {
            // A fixed-dtype state (an optimizer's own state(name, dtype)): the update returns its new value as it chooses.
            // An Accumulating one whose new value is a computed value (stochasticStoreValue: in FP32, or moved to FP32
            // from 16-bit compute) is stored as the setting says for its dtype, as the weights are; otherwise its store
            // is the expression's own conversion (to nearest).
            if (specIt->rounding == CustomOptimizerStateRounding::Accumulating && accumulatingStoreRoundsStochastically(storageDType)) {
                if (std::optional<Expression> value = stochasticStoreValue(expression)) {
                    expression = value->stochasticRound(storageDType, context.stateRoundSeed());
                }
            }
            continue;
        }
        if (specIt->rounding == CustomOptimizerStateRounding::Accumulating && accumulatingStoreRoundsStochastically(storageDType)) {
            // Returned in FP32 as asked, its value is rounded as is; a root asked to compute in 16 bits is moved to FP32
            // first (withFp32Root), so its update reaches the rounding whole.
            const Expression value = storeRootCompute(expression) == StoreRootCompute::Narrow ? withFp32Root(expression) : expression;
            expression = value.stochasticRound(storageDType, context.stateRoundSeed());
        } else if (storageDType != DataType::FP32) {
            expression = expression.withOutputDType(storageDType);
        }
    }
    if (context.usesStateRoundSeed()) {
        roundsState_ = true;
    }

    // Weights are an accumulating store: narrow weights (BF16, FP16, FP8) are stored rounded stochastically wherever the
    // update computes the new weight (a fused pointwise node) and Thor's stochastic-rounding setting says so for their
    // dtype (Utilities/Common/RoundingSetting.h; on by default for BF16 and both FP8, off for FP16). An update under half
    // a step of the weights' dtype (BF16: 8 significant bits, so Adam's ~1e-3 steps on weights of magnitude 1/4 and up;
    // FP8: 3 or 4 bits) is then kept on average instead of lost at every update. A new weight computed in FP32 is
    // rounded as is; one whose final op asks for 16-bit compute has that op moved to FP32 (withFp32Root), the rest of the
    // update keeping its 16-bit arithmetic. Where the new weight is not a computed value (a leaf, a stage boundary), or
    // the setting says to nearest, it is stored as before (no FP32 stage is added to round it).
    const DataType weightsDType = context.weightsTensor().getDataType();
    if (accumulatingStoreRoundsStochastically(weightsDType)) {
        for (auto& [name, expression] : updateExpression.outputs) {
            if (name != "weights") {
                continue;
            }
            if (std::optional<Expression> value = stochasticStoreValue(expression)) {
                expression = value->stochasticRound(weightsDType, context.weightsRoundSeed());
            }
        }
    }
    if (context.usesWeightsRoundSeed()) {
        roundsWeights_ = true;
    }

    if (updateExpression.outputs.empty()) {
        throw std::runtime_error("CustomOptimizer update expression must produce at least the 'weights' output.");
    }

    std::set<std::string> allowedOutputs{"weights"};
    for (const CustomOptimizerStateSpec& spec : stateSpecs_) {
        allowedOutputs.insert(spec.name);
    }

    std::set<std::string> seenOutputs;
    bool hasWeightsOutput = false;
    for (const auto& [name, _] : updateExpression.outputs) {
        if (name.empty()) {
            throw std::runtime_error("CustomOptimizer update expression output name cannot be empty.");
        }
        if (!allowedOutputs.contains(name)) {
            throw std::runtime_error("CustomOptimizer update expression returned unknown output '" + name + "'.");
        }
        if (!seenOutputs.insert(name).second) {
            throw std::runtime_error("CustomOptimizer update expression returned duplicate output '" + name + "'.");
        }
        if (name == "weights") {
            hasWeightsOutput = true;
        }
    }

    if (!hasWeightsOutput) {
        throw std::runtime_error("CustomOptimizer update expression must produce a 'weights' output.");
    }

    return updateExpression;
}

std::unordered_map<std::string, Tensor> CustomOptimizer::stateInputTensors(const std::string& namePrefix) {
    std::unordered_map<std::string, Tensor> inputs;
    inputs.reserve(stateSpecs_.size());
    for (const CustomOptimizerStateSpec& spec : stateSpecs_) {
        THOR_THROW_IF_FALSE(hasParameter(spec.name));
        std::optional<Tensor> storage = getParameter(spec.name)->getStorage();
        THOR_THROW_IF_FALSE(storage.has_value());
        inputs[namePrefix + spec.name + "_in"] = storage.value();
    }
    return inputs;
}

std::unordered_map<std::string, DataType> CustomOptimizer::stateDataTypes() {
    std::unordered_map<std::string, DataType> dtypes;
    dtypes.reserve(stateSpecs_.size());
    for (const CustomOptimizerStateSpec& spec : stateSpecs_) {
        THOR_THROW_IF_FALSE(hasParameter(spec.name));
        std::optional<Tensor> storage = getParameter(spec.name)->getStorage();
        THOR_THROW_IF_FALSE(storage.has_value());
        dtypes[spec.name] = storage.value().getDataType();
    }
    return dtypes;
}

std::unordered_map<std::string, Tensor> CustomOptimizer::preallocatedOutputTensors(
    const CustomOptimizerUpdateExpression& updateExpression,
    const Tensor& weights) {
    std::unordered_map<std::string, Tensor> outputs;
    outputs.reserve(updateExpression.outputs.size());
    for (const auto& [name, _] : updateExpression.outputs) {
        if (name == "weights") {
            outputs[name] = weights;
            continue;
        }
        THOR_THROW_IF_FALSE(hasParameter(name));
        std::optional<Tensor> storage = getParameter(name)->getStorage();
        THOR_THROW_IF_FALSE(storage.has_value());
        outputs[name] = storage.value();
    }
    return outputs;
}

void CustomOptimizer::compile(const Tensor& weights, Stream& gradientUpdateStream, bool materializeDenseGradient) {
    THOR_THROW_IF_FALSE(!compiled);
    THOR_THROW_IF_FALSE(gradientUpdateStream.isInitialized());
    THOR_THROW_IF_FALSE(weights.isInitialized());
    THOR_THROW_IF_FALSE(weights.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);

    this->gradientUpdateStream = gradientUpdateStream;
    this->weights = weights;
    ensureStateParameters(weights);

    if (!materializeDenseGradient) {
        compiled = true;
        return;
    }

    // In the weights' dtype, or the dtype the layer's weight-gradient kernel writes (setDenseGradientDataType).
    this->weightsGradient = denseGradientDataType.has_value() && denseGradientDataType.value() != weights.getDataType()
                                ? Tensor(weights.getPlacement(), TensorDescriptor(denseGradientDataType.value(), weights.getDimensions()))
                                : weights.clone();

    Expression gradientInput = Expression::input("gradient", DataType::FP32, DataType::FP32);
    CustomOptimizerUpdateContext context(weights, gradientInput, "", CustomOptimizerUpdateContext::Mode::Dense, stateDataTypes());
    CustomOptimizerUpdateExpression updateExpression = buildAndValidateUpdateExpression(context);

    std::unordered_map<std::string, Tensor> stampInputs;
    stampInputs[context.weightsInputName()] = weights;
    THOR_THROW_IF_FALSE(weightsGradient.has_value());
    stampInputs["gradient"] = weightsGradient.value();
    for (auto& [name, tensor] : stateInputTensors("")) {
        stampInputs[name] = tensor;
    }

    std::unordered_map<std::string, TensorScalarBinding> tensorScalarInputs;
    std::unordered_map<std::string, Tensor> preallocatedOutputs = preallocatedOutputTensors(updateExpression, weights);

    Outputs outputs = Expression::outputs(updateExpression.outputs);
    FusedEquation updateEquation = FusedEquation::compile(outputs.physicalOutputs(), weights.getPlacement().getDeviceNum());
    updateEquationStamped = std::make_unique<StampedExecutionPlan>(
        updateEquation.stamp(stampInputs, gradientUpdateStream, tensorScalarInputs, preallocatedOutputs));

    compiled = true;
}

DenseOptimizerExpression CustomOptimizer::toDenseUpdateExpression(const Tensor& weights,
                                                                  const Expression& gradient,
                                                                  const std::string& namePrefix) {
    validateReadyToBuildExpression(weights);
    ensureStateParameters(weights);

    CustomOptimizerUpdateContext context(weights, gradient, namePrefix, CustomOptimizerUpdateContext::Mode::Dense, stateDataTypes());
    CustomOptimizerUpdateExpression updateExpression = buildAndValidateUpdateExpression(context);

    DenseOptimizerExpression result;
    result.inputs[context.weightsInputName()] = weights;
    for (auto& [name, tensor] : stateInputTensors(namePrefix)) {
        result.inputs[name] = tensor;
    }
    result.preallocatedOutputs = preallocatedOutputTensors(updateExpression, weights);

    Outputs outputs = Expression::outputs(updateExpression.outputs);
    result.outputs = outputs.physicalOutputs();
    return result;
}

SparseRowOptimizerExpression CustomOptimizer::toSparseRowUpdateExpression(const Tensor& weights, SparseRowGradient& sparseRowGradient) {
    if (!supportsSparseRowGradients_) {
        throw std::runtime_error("CustomOptimizer does not support sparse row gradients.");
    }

    validateReadyToBuildExpression(weights);
    sparseRowGradient.validate();

    const std::vector<uint64_t> weightDims = weights.getDimensions();
    if (weightDims.size() != 2 || weightDims[0] == 0 || weightDims[1] == 0) {
        throw std::invalid_argument("Sparse CustomOptimizer weights tensor must have shape [vocabulary_size, embedding_dim].");
    }
    if (sparseRowGradient.embeddingDim != weightDims[1]) {
        throw std::invalid_argument("Sparse CustomOptimizer sparse-gradient embedding dimension does not match weights.");
    }
    if (sparseRowGradient.vocabularySize != weightDims[0]) {
        throw std::invalid_argument("Sparse CustomOptimizer sparse-gradient vocabulary size does not match weights.");
    }

    ensureStateParameters(weights);

    Expression gradientInput = Expression::input("gradient", DataType::FP32, DataType::FP32);
    CustomOptimizerUpdateContext context(weights, gradientInput, "", CustomOptimizerUpdateContext::Mode::SparseRows, stateDataTypes());
    CustomOptimizerUpdateExpression updateExpression = buildAndValidateUpdateExpression(context);

    SparseRowOptimizerExpression result;
    result.inputs[context.weightsInputName()] = SparseRowUpdateTensorBinding{weights, SparseRowUpdateTensorKind::IndexedRows};
    result.inputs["gradient"] = SparseRowUpdateTensorBinding{sparseRowGradient.values, SparseRowUpdateTensorKind::DenseLogicalRows};
    result.indexedOutputs["weights"] = weights;

    for (const CustomOptimizerStateSpec& spec : stateSpecs_) {
        std::optional<Tensor> storage = getParameter(spec.name)->getStorage();
        THOR_THROW_IF_FALSE(storage.has_value());
        result.inputs[context.stateInputName(spec.name)] = SparseRowUpdateTensorBinding{storage.value(), SparseRowUpdateTensorKind::IndexedRows};
        result.indexedOutputs[spec.name] = storage.value();
    }

    Outputs outputs = Expression::outputs(updateExpression.outputs);
    result.outputs = outputs.physicalOutputs();
    return result;
}

SparseRowGradient CustomOptimizer::compileSparseRows(const Tensor& weights, uint64_t maxSparseRows, Stream& gradientUpdateStream) {
    if (!supportsSparseRowGradients_) {
        throw std::runtime_error("CustomOptimizer does not support sparse row gradients.");
    }

    THOR_THROW_IF_FALSE(!compiled);
    THOR_THROW_IF_FALSE(gradientUpdateStream.isInitialized());
    THOR_THROW_IF_FALSE(weights.isInitialized());
    THOR_THROW_IF_FALSE(weights.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);

    const std::vector<uint64_t> weightDims = weights.getDimensions();
    if (weightDims.size() != 2 || weightDims[0] == 0 || weightDims[1] == 0) {
        throw std::invalid_argument("Sparse CustomOptimizer weights tensor must have shape [vocabulary_size, embedding_dim].");
    }
    if (maxSparseRows == 0) {
        throw std::invalid_argument("Sparse CustomOptimizer maxSparseRows must be non-zero.");
    }
    if (maxSparseRows > weightDims[0]) {
        throw std::invalid_argument("Sparse CustomOptimizer maxSparseRows cannot exceed the embedding vocabulary size.");
    }

    this->gradientUpdateStream = gradientUpdateStream;
    this->weights = weights;
    this->sparseRowGradient = SparseRowGradient::allocate(weights.getPlacement(),
                                                          maxSparseRows,
                                                          weightDims[0],
                                                          weightDims[1],
                                                          DataType::FP32,
                                                          SparseRowGradient::chooseRowDataType(weightDims[0]));
    THOR_THROW_IF_FALSE(sparseRowGradient.has_value());

    ensureStateParameters(weights);
    SparseRowOptimizerExpression updateExpression = toSparseRowUpdateExpression(weights, sparseRowGradient.value());

    sparseUpdatePlan = SparseRowUpdatePlan::compile(updateExpression.outputs,
                                                    sparseRowGradient->rows,
                                                    sparseRowGradient->numRows,
                                                    updateExpression.inputs,
                                                    updateExpression.indexedOutputs,
                                                    weights.getPlacement().getDeviceNum());

    compiled = true;
    return sparseRowGradient.value();
}

std::unordered_map<std::string, float> CustomOptimizer::denseUpdateRuntimeScalars(uint32_t batchSize,
                                                                                  const std::string& namePrefix) {
    THOR_THROW_IF_FALSE(batchSize > 0);
    std::unordered_map<std::string, float> scalars;
    if (runtimeScalarBuilder_) {
        scalars = runtimeScalarBuilder_(batchSize, namePrefix);
    }
    // The seed is named only when an update expression uses it (a runtime scalar the expression does not take is an
    // error downstream); the step advances with every update either way, so a restored step means the same thing.
    if (usesRoundingStep()) {
        if (roundsState_) {
            const std::string seedName = namePrefix + kStateRoundSeedName;
            if (scalars.contains(seedName)) {
                throw std::logic_error("CustomOptimizer runtime scalar '" + seedName + "' is reserved for the state's rounding seed.");
            }
            scalars[seedName] = stochasticRoundSeed(getStateRoundStep());
        }
        if (roundsWeights_) {
            const std::string seedName = namePrefix + kWeightsRoundSeedName;
            if (scalars.contains(seedName)) {
                throw std::logic_error("CustomOptimizer runtime scalar '" + seedName + "' is reserved for the weights' rounding seed.");
            }
            scalars[seedName] = weightsStochasticRoundSeed(getStateRoundStep());
        }
        setStateRoundStep(getStateRoundStep() + 1U);
    }
    return scalars;
}

std::unordered_map<std::string, float> CustomOptimizer::sparseRowUpdateRuntimeScalars(uint32_t batchSize) {
    return denseUpdateRuntimeScalars(batchSize, "");
}

void CustomOptimizer::updateWeights(uint32_t batchSize) {
    THOR_THROW_IF_FALSE(compiled);
    THOR_THROW_IF_FALSE(weightsGradient.has_value());
    THOR_THROW_IF_FALSE(weightsGradient.value().isInitialized());
    THOR_THROW_IF_FALSE(weightsGradient.value().getPlacement() == weights.getPlacement());
    THOR_THROW_IF_FALSE(updateEquationStamped != nullptr);

    std::unordered_map<std::string, float> runtimeScalars = denseUpdateRuntimeScalars(batchSize, "");
    if (trainingUpdateDiagnosticsEnabled()) {
        std::fprintf(stderr,
                     "THOR_TRAINING_UPDATE_DIAGNOSTIC optimizer=CustomOptimizer update_weights batch=%u runtime_scalars=%s gradient_initialized=%d\n",
                     batchSize,
                     joinRuntimeScalars(runtimeScalars).c_str(),
                     weightsGradient.value().isInitialized() ? 1 : 0);
    }
    updateEquationStamped->run(runtimeScalars);
}

void CustomOptimizer::updateSparseRows(uint32_t batchSize) {
    THOR_THROW_IF_FALSE(compiled);
    THOR_THROW_IF_FALSE(sparseRowGradient.has_value());
    THOR_THROW_IF_FALSE(sparseUpdatePlan != nullptr);

    sparseRowGradient->validate();
    sparseUpdatePlan->run(sparseRowUpdateRuntimeScalars(batchSize), gradientUpdateStream);
}

std::unordered_map<std::string, float> CustomOptimizer::updateHyperParameters(uint64_t epoch,
                                                                              uint64_t batch,
                                                                              uint64_t batchesPerEpoch) {
    if (!hyperParameterUpdateBuilder_) {
        return {};
    }
    return hyperParameterUpdateBuilder_(epoch, batch, batchesPerEpoch);
}

std::unordered_map<std::string, float> CustomOptimizer::getAllHyperParameters() {
    std::unordered_map<std::string, float> hyperParameters;
    if (hyperParameterSnapshotBuilder_) {
        hyperParameters = hyperParameterSnapshotBuilder_();
    }
    // The rounding step is runtime state like an update count (under 2^24, so a float holds it exactly).
    if (usesRoundingStep()) {
        hyperParameters[kStateRoundStepName] = static_cast<float>(getStateRoundStep());
    }
    return hyperParameters;
}

void CustomOptimizer::restoreHyperParameters(const std::unordered_map<std::string, float>& hyperParameters) {
    if (hyperParameterRestoreBuilder_) {
        hyperParameterRestoreBuilder_(hyperParameters);
    }
    // Restored with the update count, the next update's seed is the one the source would use. A snapshot without the
    // step leaves it.
    if (auto it = hyperParameters.find(kStateRoundStepName); it != hyperParameters.end() && it->second >= 0.0f) {
        setStateRoundStep(static_cast<uint32_t>(std::fmod(std::round(static_cast<double>(it->second)),
                                                          static_cast<double>(kStochasticRoundSeedSteps))));
    }
}

}  // namespace ThorImplementation
