#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Implementation/Parameter/Parameterizable.h"

#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Optimizers/SparseRowGradient.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/Expression/SparseRowUpdate.h"

// New Shape: an optimizer optimizes exactly 1 tensor.
// Dense optimizers own dense gradient storage. Sparse-row optimizers own reduced sparse gradient storage.

namespace ThorImplementation {

// Expression-backed sparse-row optimizer update definition.
//
// This is intentionally analogous to API activations' toExpression() pattern, but lives on the
// physical optimizer because optimizer expressions are stateful: they bind indexed parameter/state
// tensors, dense logical sparse-gradient rows, and runtime scalar hyperparameters.  The same object
// is consumed today by SparseRowUpdatePlan and can be consumed later by an embedding sparse-gradient
// reducer that provides the `gradient` input as a local reduced value instead of a materialized
// SparseRowGradient::values tensor.
struct SparseRowOptimizerExpression {
    PhysicalOutputs outputs;
    std::unordered_map<std::string, SparseRowUpdateTensorBinding> inputs;
    std::unordered_map<std::string, Tensor> indexedOutputs;
};

// Expression-backed dense optimizer update definition.
//
// This is the dense counterpart to SparseRowOptimizerExpression: a layer can provide
// `gradient` as an expression node instead of as a materialized Tensor, and the
// optimizer supplies the parameter/state read inputs plus preallocated parameter/state
// outputs.  CustomLayer uses this to fuse dParameter computation directly into the
// optimizer update when there is exactly one input application connection, so there is
// no need for an intermediate dense gradient write/read round trip.
struct DenseOptimizerExpression {
    PhysicalOutputs outputs;
    std::unordered_map<std::string, Tensor> inputs;
    std::unordered_map<std::string, Tensor> preallocatedOutputs;
};

class Optimizer : public Parameterizable {
   public:

    Optimizer(uint64_t id) : id(id) {}

    virtual void compile(const Tensor &weights, Stream &gradientUpdateStream, bool materializeDenseGradient = true) = 0;
    virtual SparseRowGradient compileSparseRows(const Tensor &weights, uint64_t maxSparseRows, Stream &gradientUpdateStream) {
        (void)weights;
        (void)maxSparseRows;
        (void)gradientUpdateStream;
        throw std::runtime_error("Optimizer does not support sparse row gradients.");
    }
    bool isCompiled() const { return compiled; }

    [[nodiscard]] virtual bool supportsSparseRowGradients() const { return false; }

    // Returns the expression equivalent of this optimizer's sparse-row update over an already-reduced
    // SparseRowGradient. Production Embedding requires this fused sparse-row update surface and no longer
    // falls back to a materialized SparseRowGradient::values optimizer update.
    //
    // The returned expression convention is:
    //   - indexed inputs/outputs are addressed by SparseRowGradient::rows[logical_row]
    //   - dense logical inputs are addressed by logical sparse row
    //   - runtime scalar inputs are supplied by updateSparseRows()
    //
    // Keeping this optimizer math as an expression lets the embedding reducer inline the same expression
    // after computing the local reduced `gradient` value, avoiding the materialized SparseRowGradient::values
    // round trip without inventing optimizer-specific CUDA code for every optimizer.
    [[nodiscard]] virtual SparseRowOptimizerExpression toSparseRowUpdateExpression(const Tensor &weights, SparseRowGradient &sparseRowGradient) {
        (void)weights;
        (void)sparseRowGradient;
        throw std::runtime_error("Optimizer does not support sparse-row update expressions.");
    }

    [[nodiscard]] virtual bool supportsSparseRowUpdateFusion() const { return false; }

    [[nodiscard]] virtual bool supportsDenseUpdateFusion() const { return false; }

    [[nodiscard]] virtual DenseOptimizerExpression toDenseUpdateExpression(const Tensor &weights,
                                                                           const Expression &gradient,
                                                                           const std::string &namePrefix) {
        (void)weights;
        (void)gradient;
        (void)namePrefix;
        throw std::runtime_error("Optimizer does not support dense update expressions.");
    }

    [[nodiscard]] virtual std::unordered_map<std::string, float> denseUpdateRuntimeScalars(uint32_t batchSize,
                                                                                           const std::string &namePrefix) {
        (void)batchSize;
        (void)namePrefix;
        throw std::runtime_error("Optimizer does not expose dense update runtime scalars.");
    }

    [[nodiscard]] virtual std::unordered_map<std::string, float> sparseRowUpdateRuntimeScalars(uint32_t batchSize) {
        (void)batchSize;
        throw std::runtime_error("Optimizer does not expose sparse-row update runtime scalars.");
    }

    // Note: It is the responsibility of the layer to ensure all dependencies are available at the start of gradient update stream,
    //       and that the data stream will be blocked until the end of the gradient update stream
    virtual void updateWeights(uint32_t batchSize) = 0;
    virtual void updateSparseRows(uint32_t batchSize) {
        (void)batchSize;
        throw std::runtime_error("Optimizer does not support sparse row gradients.");
    }

    virtual std::unordered_map<std::string, float> updateHyperParameters(uint64_t epoch, uint64_t batch, uint64_t batchesPerEpoch) = 0;
    virtual std::unordered_map<std::string, float> getAllHyperParameters() = 0;

    // Restore non-tensor optimizer runtime state such as Adam-family step counters
    // and scheduler counters. Tensor-backed optimizer state is copied separately.
    virtual void restoreHyperParameters(const std::unordered_map<std::string, float> &hyperParameters) {
        (void)hyperParameters;
    }

    virtual Stream getGradientUpdateStream() const { return gradientUpdateStream; }

    // ---- The dtype the optimizer stores its per-weight state in (moments, velocities, accumulators) ----
    //
    // FP32; BF16 (half the state's memory and memory traffic; a state stored in BF16 is rounded stochastically, see
    // Utilities/Expression/StochasticRound.h, unless the optimizer asks for round to nearest or Thor's stochastic-rounding
    // setting turns BF16's off, Utilities/Common/RoundingSetting.h); or nullopt, by the
    // weights: BF16 for weights of 16 bits or fewer (FP16, BF16, FP8), FP32 otherwise, the default of every optimizer.
    // Set before compiling. A legacy fourth choice, the weights' own dtype, is what SGD's velocity used before this
    // option existed; it is kept so that such a saved optimizer loads as it was.
    virtual void setStateDataType(std::optional<DataType> stateDataType) {
        THOR_THROW_IF_FALSE(!compiled);
        if (stateDataType.has_value() && stateDataType.value() != DataType::FP32 && stateDataType.value() != DataType::BF16) {
            throw std::invalid_argument("An optimizer's state dtype must be FP32 or BF16 (or unset, to follow the weights).");
        }
        stateDataType_ = stateDataType;
        stateDataTypeIsWeightsDataType_ = false;
    }
    virtual void setStateDataTypeToWeightsDataType() {
        THOR_THROW_IF_FALSE(!compiled);
        stateDataType_ = std::nullopt;
        stateDataTypeIsWeightsDataType_ = true;
    }
    [[nodiscard]] std::optional<DataType> getStateDataType() const { return stateDataType_; }
    [[nodiscard]] bool isStateDataTypeWeightsDataType() const { return stateDataTypeIsWeightsDataType_; }
    // The dtype a state that follows this option is stored in, for weights of this dtype.
    [[nodiscard]] DataType resolveStateDataType(DataType weightsDataType) const {
        if (stateDataTypeIsWeightsDataType_) {
            return weightsDataType;
        }
        if (stateDataType_.has_value()) {
            return stateDataType_.value();
        }
        return isNarrowWeightsDataType(weightsDataType) ? DataType::BF16 : DataType::FP32;
    }
    // Weights of 16 bits or fewer: the weights whose state is BF16 when the option is unset.
    [[nodiscard]] static bool isNarrowWeightsDataType(DataType weightsDataType) {
        return weightsDataType == DataType::FP16 || weightsDataType == DataType::BF16 || weightsDataType == DataType::FP8_E4M3 ||
               weightsDataType == DataType::FP8_E5M2;
    }

    // The number of the next update's stochastic-rounding seed (modulo 2^24): runtime state like an update count,
    // advanced by every update, saved and restored with the optimizer.
    [[nodiscard]] virtual uint32_t getStateRoundStep() const { return stateRoundStep_; }
    virtual void setStateRoundStep(uint32_t step) { stateRoundStep_ = step % (1U << 24); }

    uint64_t getId() const { return id; }
    bool operator==(const Optimizer &other) const { return id == other.id; }

    static std::string listOfStrings(const std::vector<std::string> &items) {
        std::string listAsString;

        for (size_t i = 0; i < items.size(); ++i) {
            listAsString += items[i];
            if (i + 1 < items.size()) {
                listAsString += ", ";
            }
        }

        if (listAsString.empty())
            listAsString = "<none>";

        return listAsString;
    }

    // The optimizer that holds this one's state (its moments, velocities, accumulators) as parameters: itself, or, for
    // an optimizer that hands its updates to one it selects per weights (Muon, Adafactor), the selected one's.
    virtual Optimizer &stateOptimizer() { return *this; }

    std::vector<std::string> getOptimizerParameterNames() {
        if (!compiled)
            throw std::runtime_error("getOptimizerParameterNames() called on an uncompiled optimizer. It must be compiled first.");
        if (Optimizer &owner = stateOptimizer(); &owner != this)
            return owner.getOptimizerParameterNames();
        if (updateEquationStamped != nullptr)
            return updateEquationStamped->outputNames();
        if (sparseUpdatePlan != nullptr)
            return sparseUpdatePlan->outputNames();
        return listParameters();
    }

    Tensor getOptimizerParameterTensor(const std::string &parameterName) {
        if (!compiled)
            throw std::runtime_error("getOptimizerParameterTensor() called on an uncompiled optimizer. It must be compiled first.");
        if (Optimizer &owner = stateOptimizer(); &owner != this)
            return owner.getOptimizerParameterTensor(parameterName);
        if (updateEquationStamped == nullptr && sparseUpdatePlan == nullptr) {
            if (!hasParameter(parameterName))
                throw std::runtime_error("Request to get optimizer parameter " + parameterName +
                                         " but the optimizer has no parameter by that name."
                                         " Parameters: " +
                                         listOfStrings(getOptimizerParameterNames()));
            return getParameterStorage(parameterName);
        }
        std::unordered_map<std::string, Tensor> optimizerParameters =
            updateEquationStamped != nullptr ? updateEquationStamped->getFinalOutputs() : sparseUpdatePlan->getFinalOutputs();
        if (!optimizerParameters.contains(parameterName))
            throw std::runtime_error("Request to get optimizer parameter " + parameterName +
                                     " but the optimizer has no parameter by that name."
                                     " Parameters: " +
                                     listOfStrings(getOptimizerParameterNames()));
        return optimizerParameters[parameterName];
    }

    ~Optimizer() override = default;

    std::optional<Tensor> getWeightsGradient() { return weightsGradient; }
    std::optional<SparseRowGradient> getSparseRowGradient() { return sparseRowGradient; }

    virtual std::shared_ptr<Optimizer> clone() const = 0;

   protected:
    Tensor weights;
    Stream gradientUpdateStream;
    bool compiled = false;

    std::optional<Tensor> weightsGradient;
    std::optional<SparseRowGradient> sparseRowGradient;

    std::unique_ptr<StampedExecutionPlan> updateEquationStamped;
    std::unique_ptr<SparseRowUpdatePlan> sparseUpdatePlan;

    // For clone(): the state dtype option and the rounding step carry over to the copy.
    void copyStateStorageOptionsTo(Optimizer &other) const {
        other.stateDataType_ = stateDataType_;
        other.stateDataTypeIsWeightsDataType_ = stateDataTypeIsWeightsDataType_;
        other.stateRoundStep_ = getStateRoundStep();
    }

    // By the weights unless chosen.
    std::optional<DataType> stateDataType_ = std::nullopt;
    bool stateDataTypeIsWeightsDataType_ = false;
    uint32_t stateRoundStep_ = 0;

   private:
    const uint64_t id;
};

}  // namespace ThorImplementation
