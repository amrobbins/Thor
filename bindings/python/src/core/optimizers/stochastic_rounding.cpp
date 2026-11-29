#include <nanobind/nanobind.h>

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Common/RoundingSetting.h"

namespace nb = nanobind;
using namespace nb::literals;

using DataType = ThorImplementation::DataType;

// Thor's stochastic-rounding setting (Utilities/Common/RoundingSetting.h), on thor.optimizers: the accumulating stores
// it governs are the optimizers' (weights, and the state that accumulates).
void bind_stochastic_rounding(nb::module_ &optimizers) {
    optimizers.def(
        "set_stochastic_rounding",
        [](DataType dtype, bool stochastic) { thor::rounding::setStochasticRounding(dtype, stochastic); },
        "dtype"_a,
        "stochastic"_a,
        R"nbdoc(
Set whether accumulating stores into ``dtype`` round stochastically or to nearest.

The accumulating stores are an optimizer's: the weights, and the state that accumulates (moments, velocities,
accumulators; not a running maximum such as AMSGrad's ``vhat``). Rounded stochastically, an update smaller than half a
step of the stored dtype still moves the value on average, so narrow weights and states keep learning; rounded to
nearest, such an update is lost. Every other store rounds to nearest whatever this setting.

Defaults: on for ``thor.DataType.bf16``, ``thor.DataType.fp8_e4m3`` and ``thor.DataType.fp8_e5m2``; off for
``thor.DataType.fp16``.

The setting is process-wide, and it is not saved with a network. It is read when an optimizer is compiled (when a
network is placed), so set it before that: an optimizer already compiled keeps the rounding it was compiled with.

Parameters
----------
dtype : thor.DataType
    ``bf16``, ``fp16``, ``fp8_e4m3`` or ``fp8_e5m2``. Any other dtype raises ``ValueError``.
stochastic : bool
    True to round stochastically, False to round to nearest.
)nbdoc");

    optimizers.def(
        "uses_stochastic_rounding",
        [](DataType dtype) { return thor::rounding::usesStochasticRounding(dtype); },
        "dtype"_a,
        R"nbdoc(
Whether accumulating stores into ``dtype`` round stochastically (see ``set_stochastic_rounding``).

``dtype`` is ``bf16``, ``fp16``, ``fp8_e4m3`` or ``fp8_e5m2``; any other dtype raises ``ValueError``.
)nbdoc");

    optimizers.def(
        "reset_stochastic_rounding",
        []() { thor::rounding::resetStochasticRounding(); },
        R"nbdoc(
Put the stochastic-rounding setting back to its defaults: on for bf16, fp8_e4m3 and fp8_e5m2, off for fp16.
)nbdoc");
}
