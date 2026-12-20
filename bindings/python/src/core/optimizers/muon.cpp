#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>

#include "DeepLearning/Api/DataType.h"
#include "DeepLearning/Api/Optimizers/Muon.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace std;
using namespace Thor;

void bind_muon(nb::module_& optimizers) {
    auto muon = nb::class_<Muon, Optimizer>(optimizers, "Muon");
    muon.attr("__module__") = "thor.optimizers";

    muon.def_static(
        "__new__",
        [](nb::handle cls,
           float alpha,
           float beta,
           float epsilon,
           float weight_decay,
           bool nesterov,
           uint32_t num_iterations,
           float coefficient_a,
           float coefficient_b,
           float coefficient_c,
           shared_ptr<Optimizer> fallback_optimizer,
           shared_ptr<Network> network, std::optional<DataType> state_dtype,
           const string& update_scale,
           std::optional<DataType> newton_schulz_compute_dtype,
           bool fallback_only) -> shared_ptr<Muon> {
            (void)cls;
            if (alpha <= 0.0f)
                throw nb::value_error(("Muon builder: alpha must be > 0. alpha: " + to_string(alpha)).c_str());
            if (beta < 0.0f || beta >= 1.0f)
                throw nb::value_error(("Muon builder: assertion 0 <= beta < 1 failed. beta: " + to_string(beta)).c_str());
            if (epsilon <= 0.0f)
                throw nb::value_error(("Muon builder: epsilon must be > 0. epsilon: " + to_string(epsilon)).c_str());
            if (weight_decay < 0.0f)
                throw nb::value_error(("Muon builder: weight_decay must be >= 0. weight_decay: " + to_string(weight_decay)).c_str());
            if (num_iterations == 0)
                throw nb::value_error("Muon builder: num_iterations must be > 0.");
            ThorImplementation::MuonUpdateScale updateScale;
            try {
                updateScale = Muon::updateScaleFromName(update_scale);
            } catch (const std::invalid_argument& e) {
                throw nb::value_error(("Muon builder: " + string(e.what())).c_str());
            }
            const DataType computeDType = newton_schulz_compute_dtype.value_or(DataType::BF16);
            if (computeDType != DataType::BF16 && computeDType != DataType::TF32 && computeDType != DataType::FP32) {
                throw nb::value_error(
                    "Muon builder: newton_schulz_compute_dtype must be thor.DataType.bf16, thor.DataType.tf32, thor.DataType.fp32 or None.");
            }

            Muon::Builder builder;
            builder.alpha(alpha)
                .beta(beta)
                .epsilon(epsilon)
                .weightDecay(weight_decay)
                .nesterov(nesterov)
                .numIterations(num_iterations)
                .coefficientA(coefficient_a)
                .coefficientB(coefficient_b)
                .coefficientC(coefficient_c)
                .updateScale(updateScale)
                .newtonSchulzComputeDataType(computeDType)
                .fallbackOnly(fallback_only);

            if (fallback_optimizer != nullptr)
                builder.fallbackOptimizer(fallback_optimizer);
            if (state_dtype.has_value() && state_dtype.value() != DataType::FP32 && state_dtype.value() != DataType::BF16) {
                throw nb::value_error("Muon builder: state_dtype must be thor.DataType.fp32, thor.DataType.bf16 or None.");
            }
            builder.stateDataType(state_dtype);

            if (network != nullptr)
                builder.network(*network);

            shared_ptr<Optimizer> base = builder.build();
            shared_ptr<Muon> muon = dynamic_pointer_cast<Muon>(base);
            if (!muon)
                throw nb::type_error("Muon builder did not return a Muon instance");
            return muon;
        },
        "cls"_a,
        "alpha"_a = 0.02f,
        "beta"_a = 0.95f,
        "epsilon"_a = 1.0e-8f,
        "weight_decay"_a = 0.0f,
        "nesterov"_a = true,
        "num_iterations"_a = 5,
        "coefficient_a"_a = 3.4445f,
        "coefficient_b"_a = -4.775f,
        "coefficient_c"_a = 2.0315f,
        "fallback_optimizer"_a.none() = nb::none(),
        "network"_a.none() = nb::none(),
        "state_dtype"_a.none() = nb::none(),
        "update_scale"_a = "original",
        "newton_schulz_compute_dtype"_a.none() = nb::none(),
        "fallback_only"_a = false,
        R"nbdoc(Construct a Muon optimizer.)nbdoc");

    muon.def(
        "__init__",
        [](Muon* self,
           float alpha,
           float beta,
           float epsilon,
           float weight_decay,
           bool nesterov,
           uint32_t num_iterations,
           float coefficient_a,
           float coefficient_b,
           float coefficient_c,
           shared_ptr<Optimizer> fallback_optimizer,
           shared_ptr<Network> network, std::optional<DataType> state_dtype,
           const string& update_scale,
           std::optional<DataType> newton_schulz_compute_dtype,
           bool fallback_only) -> void {
            (void)self;
            (void)alpha;
            (void)beta;
            (void)epsilon;
            (void)weight_decay;
            (void)nesterov;
            (void)num_iterations;
            (void)coefficient_a;
            (void)coefficient_b;
            (void)coefficient_c;
            (void)fallback_optimizer;
            (void)network;
            (void)state_dtype;
            (void)update_scale;
            (void)newton_schulz_compute_dtype;
            (void)fallback_only;
        },
        "alpha"_a = 0.02f,
        "beta"_a = 0.95f,
        "epsilon"_a = 1.0e-8f,
        "weight_decay"_a = 0.0f,
        "nesterov"_a = true,
        "num_iterations"_a = 5,
        "coefficient_a"_a = 3.4445f,
        "coefficient_b"_a = -4.775f,
        "coefficient_c"_a = 2.0315f,
        "fallback_optimizer"_a.none() = nb::none(),
        "network"_a.none() = nb::none(),
        "state_dtype"_a.none() = nb::none(),
        "update_scale"_a = "original",
        "newton_schulz_compute_dtype"_a.none() = nb::none(),
        "fallback_only"_a = false,
        R"nbdoc(Construct a Muon optimizer.)nbdoc");

    muon.def_prop_ro(
        "update_scale",
        [](Muon &self) -> string { return Muon::updateScaleName(self.getUpdateScale()); },
        "How the orthogonalized update is scaled for each matrix's shape: 'none', 'original' or 'match_adamw_rms'.");
    muon.def_prop_ro(
        "newton_schulz_compute_dtype",
        [](Muon &self) -> DataType { return self.getNewtonSchulzComputeDataType(); },
        "The Newton-Schulz GEMMs' compute dtype.");
    muon.def_prop_ro(
        "fallback_only",
        [](Muon &self) -> bool { return self.isFallbackOnly(); },
        "Whether the fallback optimizer updates every parameter, whatever its shape.");
    muon.def(
        "as_fallback_only",
        [](Muon &self) -> shared_ptr<Muon> { return self.asFallbackOnly(); },
        "A copy of this Muon whose fallback updates every parameter it is attached to (for an output head).");

    muon.def_prop_ro(
        "state_dtype",
        [](Muon &self) -> std::optional<DataType> { return self.getStateDataType(); },
        "The data type the optimizer's state is stored in, or None when it follows each parameter's weights.");

    muon.attr("__doc__") = R"doc(
Muon optimizer.

Muon applies momentum to dense rank-2 matrix parameters, orthogonalizes the
resulting update with Newton-Schulz iterations, scales it for the matrix's shape,
and applies a decoupled weight decay term. Non-matrix parameters, sparse-row
updates and embedding tables are routed to a fallback optimizer. The builder
default fallback is AdamW.

Parameters
----------
alpha : float, default 0.02
    Matrix-path learning rate.
beta : float, default 0.95
    Momentum coefficient.
epsilon : float, default 1e-8
    Newton-Schulz normalization epsilon.
weight_decay : float, default 0.0
    Decoupled matrix-path weight decay.
nesterov : bool, default True
    Whether to use a Nesterov-style momentum source before orthogonalization.
num_iterations : int, default 5
    Number of Newton-Schulz iterations.
update_scale : str, default "original"
    How the orthogonalized update is scaled for each matrix's shape. An orthogonalized
    m x n update has per-element RMS 1/sqrt(max(m, n)), so without a factor wider layers
    take smaller steps. ``"original"``: sqrt(max(1, fan_out / fan_in)), Keller Jordan's
    reference Muon, which ``alpha=0.02`` is tuned for. ``"match_adamw_rms"``:
    0.2 * sqrt(max(m, n)) (Moonshot), an update RMS like AdamW's, so use an AdamW-like
    alpha (e.g. 1e-3) and weight decay. ``"none"``: no factor.
newton_schulz_compute_dtype : thor.DataType or None, default None
    The Newton-Schulz GEMMs' compute dtype. ``None`` is bf16, as the reference runs them,
    on tensor cores. ``thor.DataType.tf32`` or ``thor.DataType.fp32`` are more exact and
    slower (fp32 GEMMs do not use tensor cores). Momentum and the update are fp32 either way.
fallback_only : bool, default False
    When True the fallback updates every parameter, whatever its shape. Muon's matrix
    update is not meant for embedding tables or the output head: Embedding layers get a
    fallback-only copy of a default Muon automatically; for the output head pass
    ``weights_optimizer=muon.as_fallback_only()``.
fallback_optimizer : thor.optimizers.Optimizer, default None
    Optimizer used for non-matrix parameters and sparse-row updates. When omitted,
    AdamW is used.
network : thor.Network, default None
    When network is passed in, this optimizer is set as the network default optimizer.
state_dtype : thor.DataType or None, default None
    The data type the optimizer's per-weight state is stored in. ``None`` chooses by each
    parameter's weights: bf16 for weights of 16 bits or fewer (fp16, bf16, fp8), fp32
    otherwise. ``thor.DataType.fp32`` or ``thor.DataType.bf16`` sets it whatever the weights.
    bf16 state takes half the memory and half the memory traffic of an update. It is rounded
    stochastically, and the update is computed in fp32 from the state before it is rounded.
    Muon's choice applies to its fallback optimizer's state too (the fallback's own
    ``state_dtype`` is not used).
)doc";
}
