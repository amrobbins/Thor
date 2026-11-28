#pragma once

#include "DeepLearning/Implementation/Layers/Optimizers/CustomOptimizer.h"

#include <memory>
#include <optional>

namespace ThorImplementation {

class Adam final : public CustomOptimizer {
   public:
    // stateDataType: the dtype m and v (and AMSGrad's vhat) are stored in (Optimizer::setStateDataType). nullopt, the
    // default, chooses by the weights: BF16 for weights of 16 bits or fewer (FP16, BF16, FP8), FP32 otherwise. Or
    // FP32, or BF16, whatever the weights. In BF16, m and v are rounded stochastically, which keeps them unbiased, and
    // vhat, a running maximum, to nearest. The update itself is computed in FP32 from the moments before rounding.
    Adam(uint64_t id,
         float alpha,
         float beta1,
         float beta2,
         float epsilon,
         bool amsgrad = false,
         std::optional<DataType> stateDataType = std::nullopt);

    float getT() const;
    float getAlpha() const;
    float getBeta1() const;
    float getBeta2() const;
    float getEpsilon() const;
    bool getAmsgrad() const;

    void setT(float t);
    void setAlpha(float alpha);
    void setBeta1(float beta1);
    void setBeta2(float beta2);
    void setEpsilon(float epsilon);

    std::shared_ptr<Optimizer> clone() const override;

    struct RuntimeState;

   private:
    Adam(uint64_t id, std::shared_ptr<RuntimeState> runtimeState);

    std::shared_ptr<RuntimeState> runtimeState;
};

}  // namespace ThorImplementation
