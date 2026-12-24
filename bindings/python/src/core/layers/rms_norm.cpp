#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "DeepLearning/Api/Initializers/Initializer.h"
#include "DeepLearning/Api/Layers/Layer.h"
#include "DeepLearning/Api/Layers/Utility/RMSNorm.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Tensor/Tensor.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"
#include "Utilities/Expression/Expression.h"
#include "bindings/python/src/core/cast.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace std;
using namespace Thor;
namespace pybind = Thor::PythonBindings;

using DataType = ThorImplementation::DataType;

namespace {

vector<uint64_t> normalizedShapeFromPython(const nb::object& obj, const Tensor& featureInput) {
    if (obj.is_none()) {
        const vector<uint64_t> dims = featureInput.getDimensions();
        if (dims.empty()) {
            throw nb::value_error("RMSNorm instance: feature_input must have at least one feature dimension.");
        }
        return {dims.back()};
    }
    return pybind::castArgument<vector<uint64_t>>(obj, "RMSNorm", "normalized_shape", "Sequence[int] or None", false);
}

std::optional<DataType> optionalDataTypeFromPython(const nb::object& obj,
                                                   const char* functionName,
                                                   const char* argumentName) {
    if (obj.is_none()) {
        return std::nullopt;
    }
    return pybind::castArgument<DataType>(obj, functionName, argumentName, "thor.DataType or None", false);
}

ThorImplementation::Expression makePythonEpilogueInput(const nb::object& outputDTypeObj, const nb::object& computeDTypeObj) {
    std::optional<DataType> outputDType = optionalDataTypeFromPython(outputDTypeObj, "RMSNorm.epilogue_input", "output_dtype");
    std::optional<DataType> computeDType = optionalDataTypeFromPython(computeDTypeObj, "RMSNorm.epilogue_input", "compute_dtype");
    return RMSNorm::epilogueInput(computeDType, outputDType);
}

ThorImplementation::Expression makePythonEpilogueAuxInput(const std::string& inputName,
                                                          const nb::object& outputDTypeObj,
                                                          const nb::object& computeDTypeObj) {
    std::optional<DataType> outputDType = optionalDataTypeFromPython(outputDTypeObj, "RMSNorm.epilogue_aux_input", "output_dtype");
    std::optional<DataType> computeDType = optionalDataTypeFromPython(computeDTypeObj, "RMSNorm.epilogue_aux_input", "compute_dtype");
    return RMSNorm::epilogueAuxInput(inputName, computeDType, outputDType);
}

void applyPythonEpilogueInputs(RMSNorm::Builder& builder, const nb::object& epilogueInputs) {
    if (epilogueInputs.is_none()) {
        return;
    }
    nb::dict inputsDict = pybind::castOrTypeError<nb::dict>(
        epilogueInputs, "RMSNorm() argument 'epilogue_inputs'", "dict[str, thor.Tensor | thor.RaggedTensor] or None", false);
    size_t index = 0;
    for (auto item : inputsDict) {
        const std::string keyContext = "RMSNorm() argument 'epilogue_inputs' key[" + std::to_string(index) + "]";
        std::string name = pybind::castOrTypeError<std::string>(item.first, keyContext, "str", false);
        const std::string valueContext = "RMSNorm() argument 'epilogue_inputs'[" + name + "]";
        if (nb::isinstance<RaggedTensor>(item.second)) {
            builder.epilogueInput(name, nb::cast<RaggedTensor>(item.second));
        } else if (nb::isinstance<Tensor>(item.second)) {
            builder.epilogueInput(name, nb::cast<Tensor>(item.second));
        } else {
            throw nb::type_error((valueContext + ": expected thor.Tensor or thor.RaggedTensor, got " +
                                  pybind::pythonTypeName(item.second)).c_str());
        }
        ++index;
    }
}

void applyPythonEpilogue(RMSNorm::Builder& builder, const nb::object& epilogue) {
    if (epilogue.is_none()) {
        return;
    }
    builder.epilogue(pybind::castArgument<ThorImplementation::Expression>(
        epilogue, "RMSNorm", "epilogue", "thor.physical.Expression or None", false));
}

}  // namespace

void bind_rms_norm(nb::module_& m) {
    auto rms_norm = nb::class_<RMSNorm, TrainableLayer>(m, "RMSNorm");
    rms_norm.attr("__module__") = "thor.layers";

    rms_norm.def(
        "__init__",
        [](RMSNorm* self,
           Network& network,
           nb::object feature_input,
           nb::object normalized_shape,
           double epsilon,
           nb::object parameter_data_type,
           shared_ptr<Initializer> weights_initializer,
           shared_ptr<Optimizer> weights_optimizer,
           nb::object epilogue,
           nb::object epilogue_inputs) {
            if (!(epsilon > 0.0)) {
                throw nb::value_error("RMSNorm instance: epsilon must be > 0.");
            }

            Tensor valuesInput;
            RMSNorm::Builder builder;
            builder.network(network);
            if (nb::isinstance<RaggedTensor>(feature_input)) {
                RaggedTensor raggedInput = nb::cast<RaggedTensor>(feature_input);
                valuesInput = raggedInput.getValues();
                builder.featureInput(raggedInput);
            } else if (nb::isinstance<Tensor>(feature_input)) {
                valuesInput = nb::cast<Tensor>(feature_input);
                builder.featureInput(valuesInput);
            } else {
                throw nb::type_error("RMSNorm feature_input must be thor.Tensor or thor.RaggedTensor.");
            }

            vector<uint64_t> shape = normalizedShapeFromPython(normalized_shape, valuesInput);
            builder.normalizedShape(shape).epsilon(epsilon);
            if (!parameter_data_type.is_none()) {
                builder.parameterDataType(pybind::castArgument<DataType>(
                    parameter_data_type, "RMSNorm", "parameter_data_type", "thor.DataType or None", false));
            }
            applyPythonEpilogueInputs(builder, epilogue_inputs);
            applyPythonEpilogue(builder, epilogue);
            if (weights_initializer != nullptr)
                builder.weightsInitializer(weights_initializer);
            builder.weightsOptimizer(weights_optimizer);

            new (self) RMSNorm(std::move(builder.build()));
        },
        "network"_a,
        "feature_input"_a,
        "normalized_shape"_a.none() = nb::none(),
        "epsilon"_a = 1.0e-5,
        "parameter_data_type"_a.none() = nb::none(),
        "weights_initializer"_a.none() = nb::none(),
        "weights_optimizer"_a.none() = nb::none(),
        "epilogue"_a.none() = nb::none(),
        "epilogue_inputs"_a.none() = nb::none());

    rms_norm.def_static(
        "epilogue_input",
        &makePythonEpilogueInput,
        "output_dtype"_a.none() = nb::none(),
        "compute_dtype"_a.none() = nb::none(),
        R"nbdoc(
            Return the single tensor input expression expected by an RMSNorm epilogue.
            )nbdoc");

    rms_norm.def_static(
        "epilogue_aux_input",
        &makePythonEpilogueAuxInput,
        "name"_a,
        "output_dtype"_a.none() = nb::none(),
        "compute_dtype"_a.none() = nb::none(),
        R"nbdoc(
            Return a named auxiliary tensor input expression for an RMSNorm epilogue.
            Bind the same name to a tensor with the ``epilogue_inputs`` constructor argument.
            With a ragged feature input, the binding must be a ``thor.RaggedTensor`` sharing the exact row partition.
            )nbdoc");

    rms_norm.def(
        "get_feature_output",
        [](RMSNorm& self) -> nb::object {
            if (std::optional<RaggedTensor> raggedOutput = self.getRaggedFeatureOutput(); raggedOutput.has_value()) {
                return nb::cast(raggedOutput.value());
            }
            return nb::cast(self.getFeatureOutput().value());
        },
        R"nbdoc(Return the logical output produced by this layer. Ragged inputs preserve their row partition.)nbdoc");

    rms_norm.def("get_use_ragged", &RMSNorm::getUseRagged);
    rms_norm.def("get_normalized_shape", [](RMSNorm& self) { return self.getNormalizedShape(); });
    rms_norm.def("get_epsilon", [](RMSNorm& self) { return self.getEpsilon(); });
    rms_norm.def("get_parameter_data_type", [](RMSNorm& self) { return self.getParameterDataType(); });

    rms_norm.attr("__doc__") = R"nbdoc(
        Root Mean Square Layer Normalization over a contiguous trailing normalized shape.

        Parameters
        ----------
        network : thor.Network
            Network the layer should be added to.
        feature_input : thor.Tensor or thor.RaggedTensor
            Input feature tensor for this layer. Ragged inputs are normalized token-wise over their trailing value dimensions.
        normalized_shape : Sequence[int] or None, default None
            Trailing feature dimensions to normalize over. None normalizes the final feature dimension.
        epsilon : float, default 1e-5
            Positive numerical-stability epsilon.
        parameter_data_type : thor.DataType or None, default None
            Data type for scale weights. None chooses fp32.
        epilogue : thor.physical.Expression or None, default None
            Optional expression applied after RMSNorm. Build it from ``RMSNorm.epilogue_input()``.
            With a Swish/SiLU epilogue, an inference RMSNorm may take bf16 scale weights (with bf16
            feature inputs); they are widened to fp32 for the normalization.
        epilogue_inputs : dict[str, thor.Tensor | thor.RaggedTensor] or None, default None
            Named auxiliary tensors referenced by ``RMSNorm.epilogue_aux_input()``. With a ragged
            feature input, every auxiliary must be a RaggedTensor sharing its exact row partition.
        )nbdoc";
}
