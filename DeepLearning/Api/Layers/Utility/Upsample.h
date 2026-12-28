#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/Layer.h"

#include <optional>
#include <vector>

namespace ThorImplementation {
class Expression;
}

namespace Thor {

/**
 * Upsampling of a channels-last feature tensor [spatial..., C] over its spatial axes: one for [W, C], two for
 * [H, W, C], three for [D, H, W, C]. The layer takes its rank from its input.
 *
 * It is given a whole factor for each spatial axis (scale), or the output's length along each (outputSize, any, an axis
 * shorter than the input's too), outermost first.
 *
 *   NEAREST  output position o repeats input position floor(o * in / out).
 *   LINEAR   each output is interpolated between the two inputs around it along every axis (bilinear over two axes,
 *            trilinear over three), on half-pixel centres; with alignCorners the first and last output positions are at
 *            the first and last input positions.
 *
 * It runs as an expression (Expression::upsample, Expression::upsampleTo): by whole factors NEAREST is a broadcast, which
 * fuses with what reads it, and its gradient a sum on Thor's reducer; the others are Thor's upsampling kernels.
 */
class Upsample : public Layer {
   public:
    class Builder;

    Upsample() { initialized = false; }

    ~Upsample() override {}

    std::shared_ptr<Layer> clone() const override { return std::make_shared<Upsample>(*this); }

    enum class Mode { NEAREST, LINEAR };

    std::vector<uint64_t> getOutputDimensions() const { return featureOutput.value().getDimensions(); }
    Mode getMode() const { return mode; }
    bool getAlignCorners() const { return alignCorners; }
    // One entry a spatial axis, outermost first.
    uint32_t getSpatialRank() const { return static_cast<uint32_t>(featureInput.value().getDimensions().size() - 1); }
    // The factors, of a layer given them; nullopt of one given a size.
    const std::optional<std::vector<uint32_t>>& getScale() const { return scale; }
    std::vector<uint32_t> getOutputSize() const;

    std::string getLayerType() const override { return "Upsample"; }

    nlohmann::json architectureJson() const override;
    static void deserialize(const nlohmann::json &j, Network *network);

    // What the layer computes of its placed input [N, spatial..., C], an input named "feature_input": the expression its
    // stamp compiles.
    ThorImplementation::Expression outputExpression() const;

    // The output: the backward reads no value of the forward.
    uint64_t getFirstInstanceMemRequirementInBytes(uint32_t batchSize, ThorImplementation::TensorPlacement tensorPlacement) const override;

   protected:
    std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                     std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     const bool inferenceOnly) const override;

   private:
    // Sets the feature output from the feature input and the factors or the size, which it checks.
    void resolveOutput();

    Mode mode = Mode::NEAREST;
    bool alignCorners = false;
    // One of the two.
    std::optional<std::vector<uint32_t>> scale, outputSize;
};

// featureInput and one of scale and outputSize are required, the latter with one entry a spatial axis, outermost first. The
// mode defaults to NEAREST. alignCorners is a LINEAR layer's.
class Upsample::Builder {
   public:
    virtual ~Builder() = default;

    virtual Upsample build();

    virtual Upsample::Builder &network(Network &_network) {
        THOR_THROW_IF_FALSE(!this->_network.has_value());
        this->_network = &_network;
        return *this;
    }

    virtual Upsample::Builder &featureInput(Tensor _featureInput) {
        THOR_THROW_IF_FALSE(!this->_featureInput.has_value());
        this->_featureInput = _featureInput;
        return *this;
    }

    // A whole factor for each spatial axis.
    virtual Upsample::Builder &scale(std::vector<uint32_t> _scale) {
        THOR_THROW_IF_FALSE(!this->_scale.has_value() && !this->_outputSize.has_value());
        this->_scale = std::move(_scale);
        return *this;
    }

    // The output's length along each spatial axis.
    virtual Upsample::Builder &outputSize(std::vector<uint32_t> _outputSize) {
        THOR_THROW_IF_FALSE(!this->_scale.has_value() && !this->_outputSize.has_value());
        this->_outputSize = std::move(_outputSize);
        return *this;
    }

    virtual Upsample::Builder &mode(Upsample::Mode _mode) {
        THOR_THROW_IF_FALSE(!this->_mode.has_value());
        THOR_THROW_IF_FALSE(_mode == Upsample::Mode::NEAREST || _mode == Upsample::Mode::LINEAR);
        this->_mode = _mode;
        return *this;
    }

    virtual Upsample::Builder &alignCorners(bool _alignCorners = true) {
        THOR_THROW_IF_FALSE(!this->_alignCorners.has_value());
        this->_alignCorners = _alignCorners;
        return *this;
    }

   private:
    std::optional<Network *> _network;
    std::optional<Tensor> _featureInput;
    std::optional<std::vector<uint32_t>> _scale, _outputSize;
    std::optional<Upsample::Mode> _mode;
    std::optional<bool> _alignCorners;
};

NLOHMANN_JSON_SERIALIZE_ENUM(Upsample::Mode,
                             {
                                 {Upsample::Mode::NEAREST, "nearest"},
                                 {Upsample::Mode::LINEAR, "linear"},
                             })

}  // namespace Thor
