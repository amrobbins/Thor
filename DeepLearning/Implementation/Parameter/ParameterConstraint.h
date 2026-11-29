#pragma once

#include <memory>
#include <stdexcept>
#include <string>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"

namespace ThorImplementation {

// Clamps numElements values of dataType (FP16, BF16, FP32, FP64, FP8_E4M3 or FP8_E5M2) in place: a value below
// minValue becomes minValue as the dtype stores it (Tensor::storageBitsOf), a value above maxValue becomes maxValue.
// Every other value, NaN included, keeps its bits. A NaN bound, a minimum of -infinity and a maximum of +infinity clamp
// nothing. Requires minValue <= maxValue when both are given, and values aligned to its element size.
void launchClampParameter(void* values,
                          DataType dataType,
                          uint64_t numElements,
                          bool hasMinValue,
                          double minValue,
                          bool hasMaxValue,
                          double maxValue,
                          int gpuNum,
                          Stream stream);

class ParameterConstraint {
   public:
    virtual ~ParameterConstraint() = default;

    virtual void apply(Tensor& parameterStorage, Stream& stream) const = 0;
    [[nodiscard]] virtual bool supportsDenseExpressionFusion() const { return false; }
    [[nodiscard]] virtual Expression applyDenseExpressionConstraint(const Expression& unconstrainedParameterUpdate,
                                                                    const std::string& namePrefix) const {
        (void)unconstrainedParameterUpdate;
        (void)namePrefix;
        throw std::runtime_error("ParameterConstraint does not support dense expression fusion.");
    }
    [[nodiscard]] virtual std::shared_ptr<ParameterConstraint> clone() const = 0;
    [[nodiscard]] virtual std::string getConstraintType() const = 0;
};

class NonNegativeParameterConstraint : public ParameterConstraint {
   public:
    void apply(Tensor& parameterStorage, Stream& stream) const override;
    [[nodiscard]] bool supportsDenseExpressionFusion() const override;
    [[nodiscard]] Expression applyDenseExpressionConstraint(const Expression& unconstrainedParameterUpdate,
                                                            const std::string& namePrefix) const override;
    [[nodiscard]] std::shared_ptr<ParameterConstraint> clone() const override;
    [[nodiscard]] std::string getConstraintType() const override;
};

class NonPositiveParameterConstraint : public ParameterConstraint {
   public:
    void apply(Tensor& parameterStorage, Stream& stream) const override;
    [[nodiscard]] bool supportsDenseExpressionFusion() const override;
    [[nodiscard]] Expression applyDenseExpressionConstraint(const Expression& unconstrainedParameterUpdate,
                                                            const std::string& namePrefix) const override;
    [[nodiscard]] std::shared_ptr<ParameterConstraint> clone() const override;
    [[nodiscard]] std::string getConstraintType() const override;
};

class MinParameterConstraint : public ParameterConstraint {
   public:
    explicit MinParameterConstraint(double minValue);

    void apply(Tensor& parameterStorage, Stream& stream) const override;
    [[nodiscard]] bool supportsDenseExpressionFusion() const override;
    [[nodiscard]] Expression applyDenseExpressionConstraint(const Expression& unconstrainedParameterUpdate,
                                                            const std::string& namePrefix) const override;
    [[nodiscard]] std::shared_ptr<ParameterConstraint> clone() const override;
    [[nodiscard]] std::string getConstraintType() const override;
    [[nodiscard]] double getMinValue() const;

   private:
    double minValue;
};

class MaxParameterConstraint : public ParameterConstraint {
   public:
    explicit MaxParameterConstraint(double maxValue);

    void apply(Tensor& parameterStorage, Stream& stream) const override;
    [[nodiscard]] bool supportsDenseExpressionFusion() const override;
    [[nodiscard]] Expression applyDenseExpressionConstraint(const Expression& unconstrainedParameterUpdate,
                                                            const std::string& namePrefix) const override;
    [[nodiscard]] std::shared_ptr<ParameterConstraint> clone() const override;
    [[nodiscard]] std::string getConstraintType() const override;
    [[nodiscard]] double getMaxValue() const;

   private:
    double maxValue;
};

class MinMaxParameterConstraint : public ParameterConstraint {
   public:
    MinMaxParameterConstraint(double minValue, double maxValue);

    void apply(Tensor& parameterStorage, Stream& stream) const override;
    [[nodiscard]] bool supportsDenseExpressionFusion() const override;
    [[nodiscard]] Expression applyDenseExpressionConstraint(const Expression& unconstrainedParameterUpdate,
                                                            const std::string& namePrefix) const override;
    [[nodiscard]] std::shared_ptr<ParameterConstraint> clone() const override;
    [[nodiscard]] std::string getConstraintType() const override;
    [[nodiscard]] double getMinValue() const;
    [[nodiscard]] double getMaxValue() const;

   private:
    double minValue;
    double maxValue;
};

}  // namespace ThorImplementation
