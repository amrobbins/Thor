#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/Layer.h"

#include <optional>
#include <stdexcept>
#include <vector>

namespace ThorImplementation {
class Expression;
}

namespace Thor {

/**
 * Max or average pooling of a channels-last feature tensor [spatial..., C] over its spatial axes: one for [W, C], two
 * for [H, W, C], three for [D, H, W, C]. The layer takes its rank from its input.
 *
 * A window, a stride and a padding before and after are given for each spatial axis, outermost first. A window's first
 * position along an axis is output * stride - paddingBefore, and an axis has the outputs whose windows fit in its
 * padded input. Padding is not part of a window: a maximum is of the input positions inside, and an average divides by
 * how many are inside. Of equal maxima the first in row order takes the gradient.
 *
 * It runs as an expression (Expression::maxPool, Expression::averagePool) on Thor's pooling kernels, or on Thor's
 * reducer where an average's windows tile its input or are the whole of it.
 */
class Pooling : public Layer {
   public:
    class Builder;

    Pooling() { initialized = false; }

    ~Pooling() override {}

    std::shared_ptr<Layer> clone() const override { return std::make_shared<Pooling>(*this); }

    enum class Type { AVERAGE = 3, MAX };

    std::vector<uint64_t> getOutputDimensions() { return featureOutput.value().getDimensions(); }
    Type getPoolingType() const { return type; }
    // One entry a spatial axis, outermost first.
    uint32_t getSpatialRank() const { return static_cast<uint32_t>(window.size()); }
    const std::vector<uint32_t>& getWindow() const { return window; }
    const std::vector<uint32_t>& getStride() const { return stride; }
    const std::vector<uint32_t>& getPaddingBefore() const { return paddingBefore; }
    const std::vector<uint32_t>& getPaddingAfter() const { return paddingAfter; }

    std::string getLayerType() const override { return "Pooling"; }

    nlohmann::json architectureJson() const override;
    static void deserialize(const nlohmann::json &j, Network *network);

    // What the layer computes of its placed input [N, spatial..., C], an input named "feature_input": the expression its
    // stamp compiles. A pooling of the windows, an axis of one output given a stride of its window.
    ThorImplementation::Expression outputExpression() const;

    // The output, and beside it each maximum's place where a maximum's windows share positions.
    uint64_t getFirstInstanceMemRequirementInBytes(uint32_t batchSize, ThorImplementation::TensorPlacement tensorPlacement) const override;

    // An axis's outputs: the windows that fit in its padded input.
    static uint32_t computeOutputDimension(uint32_t inputSize, uint32_t stride, uint32_t windowSize, uint32_t paddingBefore, uint32_t paddingAfter);
    // The paddings that give ceil(inputSize / stride) outputs: their sum split in two, the odd one after.
    static void computeSamePadding(uint32_t inputSize, uint32_t stride, uint32_t windowSize, uint32_t &paddingBefore, uint32_t &paddingAfter);

   protected:
    std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                     std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     const bool inferenceOnly) const override;

   private:
    // Sets the feature output from the feature input and the windows, which it checks.
    void resolveOutput();
    // A maximum whose windows share positions: its training forward keeps each maximum's place.
    bool keepsPlaces() const;

    Type type = Type::MAX;
    std::vector<uint32_t> window, stride, paddingBefore, paddingAfter;
};

// featureInput, type and window are required, each with one entry a spatial axis, outermost first. The stride
// defaults to 1 and the padding to 0 along each axis; padding({..}) is the same before and after an axis,
// padding(before, after) is each side's, samePadding() gives each axis ceil(input / stride) outputs, and noPadding()
// says there is none. The padding is said one way.
class Pooling::Builder {
   public:
    virtual ~Builder() = default;

    virtual Pooling build();

    virtual Pooling::Builder &network(Network &_network) {
        THOR_THROW_IF_FALSE(!this->_network.has_value());
        this->_network = &_network;
        return *this;
    }

    virtual Pooling::Builder &featureInput(Tensor _featureInput) {
        THOR_THROW_IF_FALSE(!this->_featureInput.has_value());
        this->_featureInput = _featureInput;
        return *this;
    }

    virtual Pooling::Builder &type(Pooling::Type _type) {
        THOR_THROW_IF_FALSE(_type == Pooling::Type::AVERAGE || _type == Pooling::Type::MAX);
        this->_type = _type;
        return *this;
    }

    virtual Pooling::Builder &window(std::vector<uint32_t> _window) {
        THOR_THROW_IF_FALSE(!this->_window.has_value());
        this->_window = std::move(_window);
        return *this;
    }

    virtual Pooling::Builder &stride(std::vector<uint32_t> _stride) {
        THOR_THROW_IF_FALSE(!this->_stride.has_value());
        this->_stride = std::move(_stride);
        return *this;
    }

    // The same padding before and after each axis.
    virtual Pooling::Builder &padding(std::vector<uint32_t> _padding) { return padding(_padding, _padding); }

    virtual Pooling::Builder &padding(std::vector<uint32_t> _paddingBefore, std::vector<uint32_t> _paddingAfter) {
        requireNoPaddingYet();
        this->_paddingBefore = std::move(_paddingBefore);
        this->_paddingAfter = std::move(_paddingAfter);
        return *this;
    }

    // Every axis: ceil(input / stride) outputs.
    virtual Pooling::Builder &samePadding() {
        requireNoPaddingYet();
        this->_samePadding = true;
        return *this;
    }

    virtual Pooling::Builder &noPadding() {
        requireNoPaddingYet();
        this->_noPadding = true;
        return *this;
    }

   private:
    void requireNoPaddingYet() const { THOR_THROW_IF_FALSE(!_paddingBefore.has_value() && !_samePadding && !_noPadding); }

    std::optional<Network *> _network;
    std::optional<Tensor> _featureInput;
    std::optional<Pooling::Type> _type;
    std::optional<std::vector<uint32_t>> _window, _stride, _paddingBefore, _paddingAfter;
    bool _samePadding = false, _noPadding = false;
};

NLOHMANN_JSON_SERIALIZE_ENUM(Pooling::Type,
                             {
                                 {Pooling::Type::AVERAGE, "average"},
                                 {Pooling::Type::MAX, "max"},
                             })

}  // namespace Thor
