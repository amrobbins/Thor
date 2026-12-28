#include <nanobind/nanobind.h>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <utility>

#include "DeepLearning/Api/Layers/Layer.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "bindings/python/src/core/network_registry.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace std;
using namespace Thor;
namespace pybind = Thor::PythonBindings;

namespace {

nb::dict cudaKernelSourceInspectionToPython(const ThorImplementation::CudaKernelSourceInspection& info) {
    nb::dict entry;
    entry["name"] = info.name;
    entry["entrypoint"] = info.entrypoint;
    entry["source"] = info.source;
    entry["compiled_source"] = info.compiled_source;
    entry["compiled_source_hash"] = info.compiled_source_hash;
    entry["loaded_source_compilation_allowed"] = info.loaded_source_compilation_allowed;
    entry["source_encrypted"] = info.source_encrypted;
    if (!info.source_encryption_algorithm.empty()) {
        entry["source_encryption_algorithm"] = info.source_encryption_algorithm;
    }
    if (!info.source_decryption_key_fingerprint.empty()) {
        entry["source_decryption_key_fingerprint"] = info.source_decryption_key_fingerprint;
    }
    if (!info.signature_algorithm.empty()) {
        entry["signature_algorithm"] = info.signature_algorithm;
    }
    if (!info.signing_public_key_fingerprint.empty()) {
        entry["signing_public_key_fingerprint"] = info.signing_public_key_fingerprint;
    }
    if (!info.signature.empty()) {
        entry["signature"] = info.signature;
    }
    return entry;
}

nb::list cudaKernelSourceInspectionListToPython(const std::vector<ThorImplementation::CudaKernelSourceInspection>& infos) {
    nb::list result;
    for (const ThorImplementation::CudaKernelSourceInspection& info : infos) {
        result.append(cudaKernelSourceInspectionToPython(info));
    }
    return result;
}

nb::list cudaKernelOutOfBandKeysToPython(const std::vector<ThorImplementation::CudaKernelOutOfBandKeys>& key_sets) {
    nb::list result;
    for (const ThorImplementation::CudaKernelOutOfBandKeys& keys : key_sets) {
        nb::dict entry;
        entry["signing_public_key"] = keys.signing_public_key;
        entry["source_decryption_key"] = keys.source_decryption_key;
        result.append(std::move(entry));
    }
    return result;
}

}  // namespace

void bind_network(nb::module_ &m) {
    auto network = nb::class_<Network>(m, "Network");
    network.attr("__module__") = "thor";

    auto network_status_code_type = nb::enum_<Network::StatusCode>(m, "StatusCode")
                                        .value("success", Network::StatusCode::SUCCESS)
                                        .value("floating_input", Network::StatusCode::FLOATING_INPUT)
                                        .value("dangling_output", Network::StatusCode::DANGLING_OUTPUT)
                                        .value("gpu_out_of_memory", Network::StatusCode::GPU_OUT_OF_MEMORY)
                                        .value("duplicate_named_network_input", Network::StatusCode::DUPLICATE_NAMED_NETWORK_INPUT)
                                        .value("duplicate_named_network_output", Network::StatusCode::DUPLICATE_NAMED_NETWORK_OUTPUT)
                                        .value("deadlock_cycle", Network::StatusCode::DEADLOCK_CYCLE);
    network_status_code_type.attr("__qualname__") = "Network.StatusCode";
    network.attr("StatusCode") = network_status_code_type;

    auto reduction_tuning_depth_type =
        nb::enum_<ThorImplementation::ReductionTuningDepth>(m, "ReductionTuningDepth")
            .value("quick", ThorImplementation::ReductionTuningDepth::Quick)
            .value("regular", ThorImplementation::ReductionTuningDepth::Regular)
            .value("ultra", ThorImplementation::ReductionTuningDepth::Ultra);
    reduction_tuning_depth_type.attr("__qualname__") = "Network.ReductionTuningDepth";
    network.attr("ReductionTuningDepth") = reduction_tuning_depth_type;

    network.def_static(
        "__new__",
        [](nb::handle cls, std::string name, std::optional<uint64_t> seed) -> std::shared_ptr<Network> {
            (void)cls;
            auto network = std::make_shared<Network>(std::move(name));
            network->setSeed(seed);
            pybind::registerPythonNetwork(network);
            return network;
        },
        "cls"_a,
        "name"_a,
        "seed"_a.none() = nb::none(),
        R"nbdoc(
A Network that contains layers.

seed : int or None, default None
    The seed of everything random a placement draws (the weight initializers). Set, every placement of the network
    starts from the same weights, bitwise, run to run and on any machine. None draws a new seed for each placement
    (``last_placement_seed`` tells which; set it as the seed to reproduce that run). Saved with the network.
)nbdoc");
    network.def("__init__", [](Network*, std::string, std::optional<uint64_t>) {}, "name"_a, "seed"_a.none() = nb::none());
    network.def_prop_rw(
        "seed",
        [](Network &self) -> std::optional<uint64_t> { return self.getSeed(); },
        [](Network &self, std::optional<uint64_t> seed) { self.setSeed(seed); },
        // nanobind rejects None for a setter's argument unless it is marked so.
        nb::for_setter(nb::arg("seed").none()),
        "The seed of everything random a placement draws, or None to draw a new one for each placement.");
    network.def_prop_ro(
        "last_placement_seed",
        [](Network &self) -> std::optional<uint64_t> { return self.getLastPlacementSeed(); },
        "The seed the last placement used (None before the first placement).");

    network.def("get_network_name", &Network::getNetworkName);
    network.def("get_num_trainable_layers", &Network::getNumTrainableLayers);
    network.def("status_code_to_string", &Network::statusCodeToString, "status_code"_a);
    network.def("get_last_graph_validation_error", &Network::getLastGraphValidationError,
                R"nbdoc(
Return the detailed diagnostic from the most recent failed graph validation.

Returns an empty string when no validation failure has been recorded.
)nbdoc");

    network.def("get_architecture_json", &Network::architectureJsonString);
    network.def("save", nb::overload_cast<const std::string &, bool>(&Network::save), "directory"_a, "overwrite"_a = false);
    network.def(
        "_load_in_place",
        [](Network& self,
           const std::string& directory,
           bool allow_unsafe_loaded_cuda_kernel_source,
           const std::string& trusted_cuda_kernel_public_key,
           const std::string& trusted_cuda_kernel_source_decryption_key) {
            self.load(directory,
                      allow_unsafe_loaded_cuda_kernel_source,
                      trusted_cuda_kernel_public_key,
                      trusted_cuda_kernel_source_decryption_key);
        },
        "directory"_a,
        "allow_unsafe_loaded_cuda_kernel_source"_a = false,
        "trusted_cuda_kernel_public_key"_a = "",
        "trusted_cuda_kernel_source_decryption_key"_a = "",
        R"nbdoc(
Load a saved Thor network into this instance.

CudaKernelExpression CUDA source saved by current Thor versions is encrypted in
the model JSON. Loading such a model requires the out-of-band Ed25519 public
signing key and AES-256-GCM source decryption key printed when the model was
saved. Setting ``allow_unsafe_loaded_cuda_kernel_source=True`` additionally
allows the decrypted source to compile/run after signature verification.
)nbdoc");

    network.def_static(
        "_load_from_path",
        [](const std::string& directory,
           const std::string& network_name,
           bool allow_unsafe_loaded_cuda_kernel_source,
           const std::string& trusted_cuda_kernel_public_key,
           const std::string& trusted_cuda_kernel_source_decryption_key) {
            if (network_name.empty()) {
                throw nb::value_error("network_name must be non-empty when loading a Thor Network artifact");
            }
            auto loaded = std::make_shared<Network>(network_name);
            loaded->load(directory,
                         allow_unsafe_loaded_cuda_kernel_source,
                         trusted_cuda_kernel_public_key,
                         trusted_cuda_kernel_source_decryption_key);
            pybind::registerPythonNetwork(loaded);
            return loaded;
        },
        "directory"_a,
        "network_name"_a,
        "allow_unsafe_loaded_cuda_kernel_source"_a = false,
        "trusted_cuda_kernel_public_key"_a = "",
        "trusted_cuda_kernel_source_decryption_key"_a = "",
        R"nbdoc(
Load and return a saved Thor network with the explicit archive/network name.
)nbdoc");

    network.def("cuda_kernel_source_info", [](const Network& self) { return cudaKernelSourceInspectionListToPython(self.cudaKernelSourceInfo()); });
    network.def("cuda_kernel_sources", &Network::cudaKernelSources);
    network.def("cuda_kernel_source_info_json", &Network::cudaKernelSourceInfoJsonString);
    network.def("has_cuda_kernel_expressions", &Network::hasCudaKernelExpressions);
    network.def("capture_cuda_kernel_save_keys_to_file",
                &Network::captureCudaKernelSaveKeysToFile,
                "path"_a,
                "overwrite"_a = false,
                R"nbdoc(
Configure a required out-of-band key capture file for models containing
CudaKernelExpression CUDA source. Training placement refuses to proceed for
such networks until this is configured. The file is created immediately with a
pending marker and overwritten with the final save-time keys when save() runs.
)nbdoc");
    network.def("clear_cuda_kernel_save_key_capture", &Network::clearCudaKernelSaveKeyCapture);
    network.def("cuda_kernel_save_key_capture_configured", &Network::cudaKernelSaveKeyCaptureConfigured);
    network.def("cuda_kernel_signing_public_keys", &Network::cudaKernelSigningPublicKeys);
    network.def("cuda_kernel_out_of_band_keys", [](const Network& self) { return cudaKernelOutOfBandKeysToPython(self.cudaKernelOutOfBandKeys()); });

    network.def("get_default_optimizer", &Network::getDefaultOptimizer);
    network.def("freeze_training", &Network::freezeTraining);
    network.def("unfreeze_training", &Network::unfreezeTraining);
    network.def("reset_optimizers",
                &Network::resetOptimizers,
                R"nbdoc(
Request fresh optimizer state for the next successfully completed training phase.

Learned parameter values are preserved. Adam moments, momentum/accumulator tensors,
and optimizer runtime counters are initialized as they are for a newly placed network.
If the training attempt fails and is retried, the retry also starts with fresh optimizer
state. The request is consumed only after a training phase completes successfully.
)nbdoc");
    network.def("set_training_dropout_enabled",
                &Network::setTrainingDropoutEnabled,
                "enabled"_a,
                R"nbdoc(
Set transient training-time dropout policy for every controllable layer in this API network.

This does not change configured dropout probabilities and is not serialized. Validation and
inference remain deterministic. The setting is copied into subsequently placed physical layers.
)nbdoc");
    network.def("is_training_dropout_enabled", &Network::isTrainingDropoutEnabled);
    network.def("set_reduction_tuning_depth",
                &Network::setReductionTuningDepth,
                "depth"_a.none(),
                R"nbdoc(
Set how much stamp-time autotuning this network's reductions may spend: Network.ReductionTuningDepth.quick (the
fewest candidates and rounds), .regular (the default) or .ultra (the most). None clears the setting, which means
regular. A selection tuned at a deeper depth is reused for shallower requests in the same process.

Every reduction stamped when the network is placed uses this depth, including placements made by trainers and
training runs; a network composed from several networks uses the deepest depth set on any of them. The setting
applies to future placements and is not serialized.
)nbdoc");
    network.def("get_reduction_tuning_depth",
                &Network::getReductionTuningDepth,
                R"nbdoc(
Return the depth this network's next placement tunes its reductions at (regular when no depth is set).
)nbdoc");
    network.def("is_reduction_tuning_depth_set",
                [](const Network& self) { return self.getReductionTuningDepthSetting().has_value(); });
    network.def("set_kernel_fusion_enabled",
                &Network::setKernelFusionEnabled,
                "enabled"_a,
                R"nbdoc(
Set whether placing this network fuses kernels across its layers (on by default): neighbouring kernels that fit run as
one, and what only they read is not written to memory. Where a fused kernel would hold a convolution, placement times it
against the kernels apart and keeps the fastest.

Between fused kernels a value keeps its FP32 precision instead of the tensor's data type, so results differ in their last
bits from the same network placed without fusing (for FP8 tensors, see set_fp8_promoted_between_fused_kernels). A network
composed from several networks is placed without where any of them is. The setting applies to future placements, including
those made by trainers and training runs, and is not serialized. The environment variable THOR_KERNEL_FUSION=0 turns fusing
off for every network of the process.
)nbdoc");
    network.def("is_kernel_fusion_enabled", &Network::isKernelFusionEnabled);
    network.def("set_fp8_promoted_between_fused_kernels",
                &Network::setFp8PromotedBetweenFusedKernels,
                "promoted"_a,
                R"nbdoc(
Set whether a value of an FP8 tensor keeps FP32 between fused kernels, as other data types' values do (on by default). On is
more accurate, but changes an FP8 network's results by up to a step of FP8 (6 % in E4M3, 12 % in E5M2) from the same network
placed without fusing, and what fuses can depend on a placement's timings, so two placements may differ by as much. Off,
such a value is rounded to FP8 where an unfused network would store it, so fused and unfused compute the same. A network
composed from several networks is placed with it off where any of them has it off. The setting applies to future
placements and is not serialized.
)nbdoc");
    network.def("is_fp8_promoted_between_fused_kernels", &Network::isFp8PromotedBetweenFusedKernels);
    network.def("set_gradient_streams_enabled",
                &Network::setGradientStreamsEnabled,
                "enabled"_a,
                R"nbdoc(
Set whether a training placement of this network gives gradient work streams of its own (on by default). On, a layer
updates its parameters on one of three gradient-update streams the model shares, beside the backward of the layers
before it, and a layer's backward runs its independent stages (the weights' gradients beside the input's) on helper
streams. Off, both run on the layer's data stream: the updates right after its backward, and the backward's stages one
after another.

Each kernel computes the same either way; the order of work on the GPU, and so what is in the L2 cache, is not. A
network composed from several networks is placed with them off where any of them has them off. The setting applies to
future placements and is not serialized. The environment variable THOR_GRADIENT_STREAMS=0 turns them off for every
network of the process.
)nbdoc");
    network.def("is_gradient_streams_enabled", &Network::isGradientStreamsEnabled);
    network.def("get_num_training_dropout_controllable_layers",
                &Network::getNumTrainingDropoutControllableLayers);
    network.def("get_trainable_parameter_references", &Network::getTrainableParameterReferences, "training_enabled_only"_a = true);

    network.def(
        "place",
        [](Network &self,
           uint32_t batch_size,
           bool inference_only,
           std::vector<int32_t> forced_devices,
           uint32_t forced_num_stamps_per_gpu,
           bool network_outputs_on_gpu) {
            nb::gil_scoped_release release;
            shared_ptr<PlacedNetwork> placedNetwork =
                self.place(batch_size, inference_only, forced_devices, forced_num_stamps_per_gpu, network_outputs_on_gpu);
            return placedNetwork;
        },
        "batch_size"_a,
        "inference_only"_a = false,
        "forced_devices"_a = std::vector<int32_t>{},
        "forced_num_stamps_per_gpu"_a = 0,
        "network_outputs_on_gpu"_a = false,
        R"nbdoc(
Place / compile the network for execution.

Parameters
----------
batch_size : int
inference_only : bool, default False
forced_devices : list[int], default []
    Device ids to force placement onto. Thor places on one GPU today, so this is
    [] or [0].
forced_num_stamps_per_gpu : int, default 0
    Stamps per GPU; 0 or 1 today.
network_outputs_on_gpu : bool, default False
    Stamp NetworkOutput layers to GPU instead of CPU. When the producer tensor is
    already on that GPU, NetworkOutput aliases the producer instead of copying, so
    ensemble runtime can aggregate member outputs on device before one final
    materialization copy.

Returns
-------
thor.runtime.PlacedNetwork
    Its parameters are initialized when this returns.
)nbdoc");
}
