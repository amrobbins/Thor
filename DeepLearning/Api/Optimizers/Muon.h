#pragma once

#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Optimizers/AdamW.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Muon.h"
#include "Utilities/Expression/NewtonSchulzOrthogonalization.h"

#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace Thor {

class Muon : public Optimizer {
   public:
    class Builder;
    Muon();
    Muon(uint64_t originalId);
    ~Muon() override = default;

    std::shared_ptr<ThorImplementation::Optimizer> stamp(std::shared_ptr<ThorImplementation::TrainableLayer> trainableLayer) override;
    void initializeStateAsNew() override;
    void clearInitializeStateAsNew() override;
    std::vector<Event> initialize(std::shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                                  bool isFirstStamp,
                                  std::shared_ptr<ThorImplementation::Optimizer> physicalSisterOptimizer,
                                  std::optional<Event> sisterOptimizerLoadedEvent) override;

    void setAlpha(float newAlpha);
    float getAlpha() const;
    void setBeta(float newBeta);
    float getBeta() const;
    void setEpsilon(float newEpsilon);
    float getEpsilon() const;
    void setWeightDecay(float newWeightDecay);
    float getWeightDecay() const;
    void setNesterov(bool newNesterov);
    bool getNesterov() const;
    uint32_t getNumIterations() const;
    float getCoefficientA() const;
    float getCoefficientB() const;
    float getCoefficientC() const;
    ThorImplementation::MuonUpdateScale getUpdateScale() const;
    DataType getNewtonSchulzComputeDataType() const;
    bool isFallbackOnly() const;
    std::shared_ptr<Optimizer> getFallbackOptimizer() const;

    // A copy of this Muon whose fallback updates every parameter it is attached to, whatever its shape. For the weights
    // Muon's matrix update is not meant for: embedding tables (Embedding layers get this automatically when Muon is the
    // network default) and the output head, e.g. FullyConnected::Builder().weightsOptimizer(muon->asFallbackOnly()).
    std::shared_ptr<Muon> asFallbackOnly() const;

    static std::string updateScaleName(ThorImplementation::MuonUpdateScale updateScale);
    static ThorImplementation::MuonUpdateScale updateScaleFromName(const std::string& name);

    nlohmann::json serialize(thor_file::TarWriter& archiveWriter,
                             Stream stream,
                             std::shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                             std::string filenamePrefix,
                             bool saveOptimizerState) const override;
    static std::shared_ptr<Optimizer> deserialize(std::shared_ptr<thor_file::TarReader>& archiveReader,
                                                  const nlohmann::json& j);

    nlohmann::json architectureJson() const override;

    std::string getType() const override { return "Muon"; }

   protected:
    std::shared_ptr<Optimizer> clone() const override;

   private:
    static std::shared_ptr<Optimizer> makeDefaultFallbackOptimizer();

    float alpha;
    float beta;
    float epsilon;
    float weightDecay;
    bool nesterov;
    ThorImplementation::NewtonSchulzOrthogonalizationOptions orthogonalizationOptions;
    ThorImplementation::MuonUpdateScale updateScale = ThorImplementation::MuonUpdateScale::None;
    bool fallbackOnly = false;
    std::shared_ptr<Optimizer> fallbackOptimizer;

    // Which optimizer's state a loaded Muon was saved with ("muon" or "fallback"), until its first placement checks it.
    std::optional<std::string> savedSelectedOptimizer;
};

class Muon::Builder : public OptimizerStateDataTypeOption<Muon::Builder> {
   public:
    virtual std::shared_ptr<Muon> build() {
        if (!_alpha.has_value())
            _alpha = 0.02f;
        if (!_beta.has_value())
            _beta = 0.95f;
        if (!_epsilon.has_value())
            _epsilon = 1.0e-8f;
        if (!_weightDecay.has_value())
            _weightDecay = 0.0f;
        if (!_nesterov.has_value())
            _nesterov = true;
        if (!_numIterations.has_value())
            _numIterations = 5;
        if (!_coefficientA.has_value())
            _coefficientA = 3.4445f;
        if (!_coefficientB.has_value())
            _coefficientB = -4.775f;
        if (!_coefficientC.has_value())
            _coefficientC = 2.0315f;
        if (!_updateScale.has_value())
            _updateScale = ThorImplementation::MuonUpdateScale::Original;
        if (!_newtonSchulzComputeDataType.has_value())
            _newtonSchulzComputeDataType = DataType::BF16;
        if (!_fallbackOnly.has_value())
            _fallbackOnly = false;
        if (_fallbackOptimizer == nullptr)
            _fallbackOptimizer = Muon::makeDefaultFallbackOptimizer();

        Muon muon;
        muon.alpha = _alpha.value();
        muon.beta = _beta.value();
        muon.epsilon = _epsilon.value();
        muon.weightDecay = _weightDecay.value();
        muon.nesterov = _nesterov.value();
        muon.orthogonalizationOptions.numIterations = _numIterations.value();
        muon.orthogonalizationOptions.coefficientA = _coefficientA.value();
        muon.orthogonalizationOptions.coefficientB = _coefficientB.value();
        muon.orthogonalizationOptions.coefficientC = _coefficientC.value();
        muon.orthogonalizationOptions.epsilon = _epsilon.value();
        muon.orthogonalizationOptions.computeDType = _newtonSchulzComputeDataType.value();
        muon.orthogonalizationOptions.outputDType = ThorImplementation::DataType::FP32;
        muon.updateScale = _updateScale.value();
        muon.fallbackOnly = _fallbackOnly.value();
        muon.fallbackOptimizer = _fallbackOptimizer->clone();

        THOR_THROW_IF_FALSE(muon.alpha > 0.0f);
        THOR_THROW_IF_FALSE(muon.beta >= 0.0f && muon.beta < 1.0f);
        THOR_THROW_IF_FALSE(muon.epsilon > 0.0f);
        THOR_THROW_IF_FALSE(muon.weightDecay >= 0.0f);
        THOR_THROW_IF_FALSE(muon.orthogonalizationOptions.numIterations > 0);
        THOR_THROW_IF_FALSE(std::isfinite(muon.orthogonalizationOptions.coefficientA));
        THOR_THROW_IF_FALSE(std::isfinite(muon.orthogonalizationOptions.coefficientB));
        THOR_THROW_IF_FALSE(std::isfinite(muon.orthogonalizationOptions.coefficientC));
        THOR_THROW_IF_FALSE(muon.fallbackOptimizer != nullptr);
        validateNewtonSchulzComputeDataType(_newtonSchulzComputeDataType.value());

        applyStateDataTypeOption(muon);

        if (_network.has_value() && _network.value() != nullptr) {
            muon.addToNetwork(_network.value());
            THOR_THROW_IF_FALSE(std::dynamic_pointer_cast<Muon>(_network.value()->getDefaultOptimizer()) != nullptr);
            return std::dynamic_pointer_cast<Muon>(_network.value()->getDefaultOptimizer());
        }
        return std::dynamic_pointer_cast<Muon>(muon.clone());
    }

    virtual Muon::Builder& network(Network& network) {
        THOR_THROW_IF_FALSE(!this->_network.has_value());
        this->_network = &network;
        return *this;
    }
    virtual Muon::Builder& alpha(float alpha) {
        THOR_THROW_IF_FALSE(!this->_alpha.has_value());
        this->_alpha = alpha;
        return *this;
    }
    virtual Muon::Builder& beta(float beta) {
        THOR_THROW_IF_FALSE(!this->_beta.has_value());
        this->_beta = beta;
        return *this;
    }
    virtual Muon::Builder& epsilon(float epsilon) {
        THOR_THROW_IF_FALSE(!this->_epsilon.has_value());
        this->_epsilon = epsilon;
        return *this;
    }
    virtual Muon::Builder& weightDecay(float weightDecay) {
        THOR_THROW_IF_FALSE(!this->_weightDecay.has_value());
        this->_weightDecay = weightDecay;
        return *this;
    }
    virtual Muon::Builder& nesterov(bool nesterov) {
        THOR_THROW_IF_FALSE(!this->_nesterov.has_value());
        this->_nesterov = nesterov;
        return *this;
    }
    virtual Muon::Builder& numIterations(uint32_t numIterations) {
        THOR_THROW_IF_FALSE(!this->_numIterations.has_value());
        this->_numIterations = numIterations;
        return *this;
    }
    virtual Muon::Builder& coefficientA(float coefficientA) {
        THOR_THROW_IF_FALSE(!this->_coefficientA.has_value());
        this->_coefficientA = coefficientA;
        return *this;
    }
    virtual Muon::Builder& coefficientB(float coefficientB) {
        THOR_THROW_IF_FALSE(!this->_coefficientB.has_value());
        this->_coefficientB = coefficientB;
        return *this;
    }
    virtual Muon::Builder& coefficientC(float coefficientC) {
        THOR_THROW_IF_FALSE(!this->_coefficientC.has_value());
        this->_coefficientC = coefficientC;
        return *this;
    }
    // How the orthogonalized update is scaled for each matrix's shape (see ThorImplementation::MuonUpdateScale).
    // Original (default) matches Keller Jordan's reference Muon and its alpha = 0.02. MatchAdamWRms makes the update's
    // RMS about 0.2, like AdamW's, so use an AdamW-like alpha (e.g. 1e-3) and weight decay with it.
    virtual Muon::Builder& updateScale(ThorImplementation::MuonUpdateScale updateScale) {
        THOR_THROW_IF_FALSE(!this->_updateScale.has_value());
        this->_updateScale = updateScale;
        return *this;
    }
    // The Newton-Schulz GEMMs' compute dtype: BF16 (default, as the reference runs them, on tensor cores), TF32, or FP32
    // (exact, but CUDA-core GEMMs). Momentum and the final update are FP32 whichever is chosen.
    virtual Muon::Builder& newtonSchulzComputeDataType(DataType computeDataType) {
        THOR_THROW_IF_FALSE(!this->_newtonSchulzComputeDataType.has_value());
        validateNewtonSchulzComputeDataType(computeDataType);
        this->_newtonSchulzComputeDataType = computeDataType;
        return *this;
    }
    // When true the fallback updates every parameter, whatever its shape (see Muon::asFallbackOnly).
    virtual Muon::Builder& fallbackOnly(bool fallbackOnly) {
        THOR_THROW_IF_FALSE(!this->_fallbackOnly.has_value());
        this->_fallbackOnly = fallbackOnly;
        return *this;
    }
    // The fallback stores its state in Muon's state dtype (Muon's stateDataType, not the fallback's own).
    virtual Muon::Builder& fallbackOptimizer(std::shared_ptr<Optimizer> fallbackOptimizer) {
        THOR_THROW_IF_FALSE(this->_fallbackOptimizer == nullptr);
        THOR_THROW_IF_FALSE(fallbackOptimizer != nullptr);
        this->_fallbackOptimizer = fallbackOptimizer->clone();
        return *this;
    }

    static void validateNewtonSchulzComputeDataType(DataType computeDataType) {
        if (computeDataType != DataType::BF16 && computeDataType != DataType::TF32 && computeDataType != DataType::FP32) {
            throw std::invalid_argument("Muon's Newton-Schulz compute dtype must be BF16, TF32 or FP32.");
        }
    }

   private:
    std::optional<Network*> _network;
    std::optional<float> _alpha;
    std::optional<float> _beta;
    std::optional<float> _epsilon;
    std::optional<float> _weightDecay;
    std::optional<bool> _nesterov;
    std::optional<uint32_t> _numIterations;
    std::optional<float> _coefficientA;
    std::optional<float> _coefficientB;
    std::optional<float> _coefficientC;
    std::optional<ThorImplementation::MuonUpdateScale> _updateScale;
    std::optional<DataType> _newtonSchulzComputeDataType;
    std::optional<bool> _fallbackOnly;
    std::shared_ptr<Optimizer> _fallbackOptimizer;
};

}  // namespace Thor
