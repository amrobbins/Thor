#pragma once

#include <optional>
#include <span>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledEquation.h"
#include "Utilities/Expression/CudaHelpers.h"

namespace ThorImplementation {

class EquationRunner {
   public:
    // A flat kernel covers the largest output's elements.
    static void run(const std::shared_ptr<CompiledEquation>& compiledEquation,
                    const std::vector<RuntimeInputValue>& inputs,
                    const std::vector<Tensor>& outputs,
                    Stream& stream);

    // runtimeScalarValues: the values of the RuntimeScalarFp32 slots, in slot order, in place of whatever `inputs`
    // holds in those slots, so a caller with per-launch values need not copy `inputs`. One value per such slot.
    static void run(const std::shared_ptr<CompiledEquation>& compiledEquation,
                    const std::vector<RuntimeInputValue>& inputs,
                    const std::vector<Tensor>& outputs,
                    Stream& stream,
                    std::span<const float> runtimeScalarValues);
};

}  // namespace ThorImplementation
