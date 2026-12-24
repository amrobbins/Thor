#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__linux__)
#include <sys/resource.h>
#endif

namespace nb = nanobind;
using namespace nb::literals;

#include "DeepLearning/Api/BatchValidity.h"
#include "DeepLearning/Api/Layers/Metrics/MetricAggregation.h"
#include "DeepLearning/Api/Tensor/Tensor.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"
#include "bindings/python/src/core/network_registry.h"

using DataType = ThorImplementation::DataType;

namespace {

void raiseOpenFileSoftLimitToHardLimit() {
#if defined(__linux__)
    struct rlimit limit {};
    if (::getrlimit(RLIMIT_NOFILE, &limit) != 0) {
        const int errorNumber = errno;
        throw std::runtime_error(
            std::string("Thor failed to read RLIMIT_NOFILE during import: ") + std::strerror(errorNumber));
    }

    if (limit.rlim_cur == limit.rlim_max) {
        return;
    }

    const rlim_t oldSoftLimit = limit.rlim_cur;
    limit.rlim_cur = limit.rlim_max;
    if (::setrlimit(RLIMIT_NOFILE, &limit) != 0) {
        const int errorNumber = errno;
        throw std::runtime_error(
            std::string("Thor failed to raise the RLIMIT_NOFILE soft limit from ") +
            std::to_string(static_cast<unsigned long long>(oldSoftLimit)) + " to the process hard limit " +
            std::to_string(static_cast<unsigned long long>(limit.rlim_max)) + " during import: " +
            std::strerror(errorNumber));
    }
#endif
}

}  // namespace

// Forward declarations for per-feature binders
void bind_version(nb::module_ &thor);
void bind_network(nb::module_ &thor);
void bind_placed_network(nb::module_ &thor);
void bind_tensor(nb::module_ &thor);
void bind_ragged_tensor(nb::module_ &thor);
void bind_parameter(nb::module_ &thor);
void bind_training(nb::module_ &training);

void bind_activations(nb::module_ &activations);
void bind_initializers(nb::module_ &initializers);
void bind_layers(nb::module_ &layers);
void bind_losses(nb::module_ &losses);
void bind_metrics(nb::module_ &metrics);
void bind_optimizers(nb::module_ &optimizers);
void bind_physical(nb::module_ &physical);
void bind_random(nb::module_ &random);

NB_MODULE(_thor, thor) {
    raiseOpenFileSoftLimitToHardLimit();

    thor.doc() = "Thor Python bindings";

    bind_version(thor);
    thor.attr("BATCH_VALIDITY_MASK_NAME") = Thor::BATCH_VALIDITY_MASK_NAME;
    thor.attr("METRIC_AGGREGATION_NUMERATOR_NAME") = Thor::METRIC_AGGREGATION_NUMERATOR_NAME;
    thor.attr("METRIC_AGGREGATION_DENOMINATOR_NAME") = Thor::METRIC_AGGREGATION_DENOMINATOR_NAME;

    auto dt = nb::enum_<DataType>(thor, "DataType")
                  .value("bool", DataType::BOOLEAN)
                  .value("int8", DataType::INT8)
                  .value("uint8", DataType::UINT8)
                  .value("int16", DataType::INT16)
                  .value("uint16", DataType::UINT16)
                  .value("int32", DataType::INT32)
                  .value("uint32", DataType::UINT32)
                  .value("int64", DataType::INT64)
                  .value("uint64", DataType::UINT64)
                  // .value("fp8_e4m3", DataType::FP8_E4M3)
                  // .value("fp8_e5m2", DataType::FP8_E5M2)
                  // .value("bf16", DataType::BF16)
                  .value("fp16", DataType::FP16)
                  .value("fp32", DataType::FP32)
                  .value("fp64", DataType::FP64)
                  .value("bf16", DataType::BF16)
                  .value("tf32", DataType::TF32)
                  .value("fp8_e4m3", DataType::FP8_E4M3)
                  .value("fp8_e5m2", DataType::FP8_E5M2);
    dt.attr("__module__") = "thor";

    auto metricAggregation = nb::enum_<Thor::MetricAggregation>(thor, "MetricAggregation")
                                 .value("MEAN_BY_EXAMPLE", Thor::MetricAggregation::MEAN_BY_EXAMPLE)
                                 .value("SUM", Thor::MetricAggregation::SUM)
                                 .value("MIN", Thor::MetricAggregation::MIN)
                                 .value("MAX", Thor::MetricAggregation::MAX)
                                 .value("RATIO", Thor::MetricAggregation::RATIO);
    metricAggregation.attr("__module__") = "thor";

    bind_tensor(thor);
    bind_ragged_tensor(thor);
    bind_parameter(thor);
    bind_network(thor);
    bind_placed_network(thor);

    // thor.runtime.set_strict_fp32 / strict_fp32 (bindings/python/src/thor/runtime/__init__.py).
    thor.def(
        "_set_strict_fp32",
        [](bool strict) { ThorImplementation::CublasMatrixMultiply::setStrictFp32(strict); },
        "strict"_a);
    thor.def("_strict_fp32", []() { return ThorImplementation::CublasMatrixMultiply::strictFp32(); });

    thor.def(
        "_infer_network_for_tensors",
        [](const std::vector<Thor::Tensor>& tensors) -> std::shared_ptr<Thor::Network> {
            if (tensors.empty()) {
                throw nb::value_error("thor.einsum() requires at least one operand.");
            }
            const std::vector<std::shared_ptr<Thor::Network>> matches =
                Thor::PythonBindings::pythonNetworksContainingAllTensors(tensors);
            if (matches.empty()) {
                throw nb::value_error(
                    "thor.einsum() could not infer a Network containing every operand; "
                    "pass network=... explicitly or ensure all operands belong to the same Python-created Network.");
            }
            if (matches.size() != 1) {
                throw nb::value_error(
                    "thor.einsum() found more than one live Network containing every operand; "
                    "pass network=... explicitly to disambiguate.");
            }
            return matches.front();
        },
        "tensors"_a);

    auto activations = thor.def_submodule("activations");
    bind_activations(activations);

    auto initializers = thor.def_submodule("initializers");
    bind_initializers(initializers);

    auto layers = thor.def_submodule("layers");
    bind_layers(layers);

    auto losses = thor.def_submodule("losses");
    bind_losses(losses);

    auto metrics = thor.def_submodule("metrics");
    bind_metrics(metrics);

    auto optimizers = thor.def_submodule("optimizers");
    bind_optimizers(optimizers);

    auto training = thor.def_submodule("training");
    bind_training(training);

    auto physical = thor.def_submodule("physical");
    bind_physical(physical);

    auto random = thor.def_submodule("random");
    bind_random(random);
}
