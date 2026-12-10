#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Api/BatchValidity.h"
#include "DeepLearning/Api/Layers/Learning/CustomLayer.h"
#include "DeepLearning/Api/Layers/Learning/TrainableLayer.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"
#include "DeepLearning/Api/Parameter/ParameterSpecification.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"
#include "DeepLearning/Api/Tensor/Tensor.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/ReshapeSinking.h"
#include "bindings/python/src/core/cast.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace std;
namespace pybind = Thor::PythonBindings;

using namespace Thor;
using DataType = ThorImplementation::DataType;
using PhysicalTensor = ThorImplementation::Tensor;
using TensorMap = std::unordered_map<std::string, Tensor>;
using RaggedTensorMap = std::unordered_map<std::string, RaggedTensor>;
using PhysicalTensorMap = std::unordered_map<std::string, PhysicalTensor>;
using Expression = ThorImplementation::Expression;
using Outputs = ThorImplementation::Outputs;
using ExpressionDefinition = ThorImplementation::ExpressionDefinition;
using DynamicExpression = ThorImplementation::DynamicExpression;
using DynamicExpressionBuild = ThorImplementation::DynamicExpressionBuild;
using FusedEquation = ThorImplementation::FusedEquation;

namespace {

class GilSafePythonObject {
   public:
    explicit GilSafePythonObject(nb::handle object) : object(object.ptr()) {
        nb::gil_scoped_acquire gil;
        Py_XINCREF(this->object);
    }

    GilSafePythonObject(const GilSafePythonObject&) = delete;
    GilSafePythonObject& operator=(const GilSafePythonObject&) = delete;

    ~GilSafePythonObject() {
        if (object == nullptr)
            return;

        nb::gil_scoped_acquire gil;
        Py_XDECREF(object);
    }

    nb::handle get() const { return nb::handle(object); }

   private:
    PyObject* object = nullptr;
};

struct OrderedApiInputs {
    std::vector<std::string> names;
    bool ragged = false;
    TensorMap tensors;
    RaggedTensorMap raggedTensors;
};

struct CustomLayerTensorSpec {
    CustomLayerTensorSpec() = default;
    CustomLayerTensorSpec(std::vector<uint64_t> shape, DataType dtype) : shape(std::move(shape)), dtype(dtype) {}

    std::vector<uint64_t> shape;
    DataType dtype = DataType::FP32;
};

class CustomLayerSpecContext {
   public:
    explicit CustomLayerSpecContext(const OrderedApiInputs& inputs) {
        for (const std::string& name : inputs.names) {
            if (inputs.ragged) {
                const RaggedTensor& tensor = inputs.raggedTensors.at(name);
                inputSpecs.emplace(name, CustomLayerTensorSpec{tensor.getTrailingDimensions(), tensor.getValuesDataType()});
            } else {
                const Tensor& tensor = inputs.tensors.at(name);
                inputSpecs.emplace(name, CustomLayerTensorSpec{tensor.getDimensions(), tensor.getDataType()});
            }
        }
    }

    CustomLayerTensorSpec inputSpec(const std::string& name) const {
        auto it = inputSpecs.find(name);
        if (it == inputSpecs.end())
            throw std::runtime_error("CustomLayerSpecContext has no input named '" + name + "'.");
        return it->second;
    }

    const std::unordered_map<std::string, CustomLayerTensorSpec>& inputs() const { return inputSpecs; }

   private:
    std::unordered_map<std::string, CustomLayerTensorSpec> inputSpecs;
};

OrderedApiInputs apiInputsFromPythonDict(nb::dict mapping, const std::string& what) {
    OrderedApiInputs result;
    result.names.reserve(mapping.size());
    std::optional<bool> raggedKind;

    for (auto item : mapping) {
        std::string name = pybind::castOrTypeError<std::string>(item.first, "CustomLayer " + what + " key", "str", false);
        if (std::find(result.names.begin(), result.names.end(), name) != result.names.end()) {
            throw std::runtime_error("CustomLayer " + what + " contains duplicate name '" + name + "'.");
        }

        const bool isDense = nb::isinstance<Tensor>(item.second);
        const bool isRagged = nb::isinstance<RaggedTensor>(item.second);
        if (!isDense && !isRagged) {
            pybind::raiseCastTypeError(
                "CustomLayer " + what + " value", "thor.Tensor or thor.RaggedTensor", item.second);
        }
        if (!raggedKind.has_value()) {
            raggedKind = isRagged;
        } else if (raggedKind.value() != isRagged) {
            throw nb::type_error("CustomLayer inputs may not mix thor.Tensor and thor.RaggedTensor values in one interface.");
        }

        result.names.push_back(name);
        if (isRagged) {
            result.raggedTensors.emplace(
                std::move(name), pybind::castOrTypeError<RaggedTensor>(item.second, "CustomLayer " + what + " value", "thor.RaggedTensor", false));
        } else {
            result.tensors.emplace(
                std::move(name), pybind::castOrTypeError<Tensor>(item.second, "CustomLayer " + what + " value", "thor.Tensor", false));
        }
    }

    if (result.names.empty()) {
        throw std::runtime_error("CustomLayer requires at least one " + what + ".");
    }
    result.ragged = raggedKind.value_or(false);
    return result;
}

OrderedApiInputs normalizeInputs(nb::object inputsObj) {
    if (nb::isinstance<Tensor>(inputsObj)) {
        OrderedApiInputs result;
        result.names.push_back("feature_input");
        result.tensors.emplace(
            "feature_input", pybind::castOrTypeError<Tensor>(inputsObj, "CustomLayer inputs", "thor.Tensor", false));
        return result;
    }
    if (nb::isinstance<RaggedTensor>(inputsObj)) {
        OrderedApiInputs result;
        result.names.push_back("feature_input");
        result.ragged = true;
        result.raggedTensors.emplace(
            "feature_input", pybind::castOrTypeError<RaggedTensor>(inputsObj, "CustomLayer inputs", "thor.RaggedTensor", false));
        return result;
    }

    if (!nb::isinstance<nb::dict>(inputsObj)) {
        pybind::raiseCastTypeError(
            "CustomLayer inputs", "thor.Tensor, thor.RaggedTensor, or dict[str, thor.Tensor | thor.RaggedTensor]", inputsObj);
    }

    return apiInputsFromPythonDict(
        pybind::castOrTypeError<nb::dict>(
            inputsObj, "CustomLayer inputs", "dict[str, thor.Tensor | thor.RaggedTensor]", false),
        "inputs");
}

std::vector<std::string> normalizeOutputNames(nb::object outputNamesObj, const OrderedApiInputs& inputs) {
    if (outputNamesObj.is_none()) {
        if (inputs.names.size() == 1 && inputs.names[0] == "feature_input") {
            return {"feature_output"};
        }
        throw nb::value_error(
            "CustomLayer with named inputs requires output_names. Omit output_names only when using the single-tensor convenience form.");
    }

    if (nb::isinstance<nb::str>(outputNamesObj)) {
        return {pybind::castOrTypeError<std::string>(outputNamesObj, "CustomLayer output_names", "str", false)};
    }

    if (!nb::isinstance<nb::sequence>(outputNamesObj)) {
        pybind::raiseCastTypeError("CustomLayer output_names", "str or sequence[str]", outputNamesObj);
    }

    std::vector<std::string> names;
    nb::sequence sequence = pybind::castOrTypeError<nb::sequence>(outputNamesObj, "CustomLayer output_names", "sequence[str]", false);
    for (nb::handle item : sequence) {
        names.push_back(pybind::castOrTypeError<std::string>(item, "CustomLayer output_names item", "str", false));
    }

    if (names.empty()) {
        throw nb::value_error("CustomLayer requires at least one output name.");
    }

    return names;
}

struct DeclaredOutputInterface {
    std::optional<TensorMap> dense;
    std::optional<RaggedTensorMap> ragged;
};

DeclaredOutputInterface outputInterfaceFromSpecs(nb::object specsObj,
                                                  const OrderedApiInputs& inputs,
                                                  const std::vector<std::string>& outputNames) {
    if (specsObj.is_none())
        return {};

    nb::object resolved = specsObj;
    if (nb::isinstance<nb::callable>(resolved)) {
        CustomLayerSpecContext context(inputs);
        resolved = nb::borrow<nb::callable>(resolved)(nb::cast(context));
    }
    if (resolved.is_none())
        return {};
    if (!nb::isinstance<nb::dict>(resolved)) {
        pybind::raiseCastTypeError("CustomLayer output_specs return value", "dict[str, thor.layers.TensorSpec] or None", resolved);
    }

    nb::dict mapping = pybind::castOrTypeError<nb::dict>(
        resolved, "CustomLayer output_specs return value", "dict[str, thor.layers.TensorSpec]", false);
    std::set<std::string> expected(outputNames.begin(), outputNames.end());
    std::set<std::string> actual;
    TensorMap denseOutputs;
    RaggedTensorMap raggedOutputs;
    std::optional<RaggedTensor> raggedPartition;
    if (inputs.ragged) {
        const RaggedTensor& reference = inputs.raggedTensors.at(inputs.names.front());
        raggedPartition = reference;
    }

    for (auto item : mapping) {
        std::string name = pybind::castOrTypeError<std::string>(item.first, "CustomLayer output_specs key", "str", false);
        CustomLayerTensorSpec spec = pybind::castOrTypeError<CustomLayerTensorSpec>(
            item.second, "CustomLayer output_specs value", "thor.layers.TensorSpec", false);
        if (!Tensor::dataTypeValid(spec.dtype))
            throw nb::value_error("CustomLayer TensorSpec.dtype is invalid.");
        for (uint64_t dimension : spec.shape) {
            if (dimension == 0)
                throw nb::value_error("CustomLayer TensorSpec.shape dimensions must be greater than zero.");
        }
        actual.insert(name);
        if (inputs.ragged) {
            std::vector<uint64_t> valuesShape;
            valuesShape.reserve(spec.shape.size() + 1);
            valuesShape.push_back(raggedPartition->getMaxValuesPerRow());
            valuesShape.insert(valuesShape.end(), spec.shape.begin(), spec.shape.end());
            raggedOutputs.emplace(name, raggedPartition->withValues(Tensor(spec.dtype, valuesShape)));
        } else {
            denseOutputs.emplace(name, Tensor(spec.dtype, spec.shape));
        }
    }
    if (actual != expected) {
        throw std::runtime_error("CustomLayer output_specs names must exactly match output_names.");
    }

    DeclaredOutputInterface result;
    if (inputs.ragged)
        result.ragged = std::move(raggedOutputs);
    else
        result.dense = std::move(denseOutputs);
    return result;
}

std::vector<std::shared_ptr<ParameterSpecification>> parametersFromPythonObject(nb::object obj) {
    std::vector<std::shared_ptr<ParameterSpecification>> result;
    if (obj.is_none()) {
        return result;
    }

    if (nb::isinstance<nb::dict>(obj)) {
        throw nb::type_error(
            "CustomLayer parameters() must return list[thor.parameters.ParameterSpecification], not dict[str, thor.parameters.ParameterSpecification]. "
            "Parameter names are owned by the Parameter objects themselves.");
    }

    if (!nb::isinstance<nb::list>(obj)) {
        pybind::raiseCastTypeError(
            "CustomLayer parameters() return value", "list[thor.parameters.ParameterSpecification]", obj);
    }

    nb::list parameters = pybind::castOrTypeError<nb::list>(
        obj, "CustomLayer parameters() return value", "list[thor.parameters.ParameterSpecification]", false);
    result.reserve(parameters.size());
    size_t index = 0;
    for (nb::handle item : parameters) {
        auto parameter = pybind::castOrTypeError<std::shared_ptr<ParameterSpecification>>(
            item,
            "CustomLayer parameters()[" + std::to_string(index) + "]",
            "thor.parameters.ParameterSpecification",
            false);
        if (parameter == nullptr) {
            throw nb::value_error(("CustomLayer parameters()[" + std::to_string(index) + "] may not be None.").c_str());
        }
        result.push_back(std::move(parameter));
        ++index;
    }
    return result;
}

nb::callable callableFromPythonObject(nb::object obj, const std::string& what) {
    if (!nb::isinstance<nb::callable>(obj)) {
        pybind::raiseCastTypeError("CustomLayer " + what, "callable", obj);
    }

    return nb::borrow<nb::callable>(obj);
}

std::vector<std::string> parameterNames(const std::vector<std::shared_ptr<ParameterSpecification>>& parameters) {
    std::vector<std::string> names;
    names.reserve(parameters.size());
    std::set<std::string> seen;
    for (const auto& parameter : parameters) {
        if (parameter == nullptr) {
            throw std::runtime_error("CustomLayer received a null Parameter.");
        }
        const std::string& name = parameter->getName();
        if (!seen.insert(name).second) {
            throw std::runtime_error("CustomLayer received duplicate Parameter name '" + name + "'.");
        }
        names.push_back(name);
    }
    return names;
}

std::vector<std::string> concatenateInputNames(const std::vector<std::string>& featureInputNames,
                                               const std::vector<std::string>& parameterNames) {
    std::vector<std::string> result;
    result.reserve(featureInputNames.size() + parameterNames.size());
    std::set<std::string> seen;
    for (const std::string& name : featureInputNames) {
        if (!seen.insert(name).second) {
            throw std::runtime_error("CustomLayer duplicate input name '" + name + "'.");
        }
        result.push_back(name);
    }
    for (const std::string& name : parameterNames) {
        if (!seen.insert(name).second) {
            throw std::runtime_error("CustomLayer Parameter name '" + name + "' conflicts with a feature input name.");
        }
        result.push_back(name);
    }
    return result;
}

std::set<std::string> toNameSet(const std::vector<std::string>& names) { return std::set<std::string>(names.begin(), names.end()); }

std::set<std::string> toNameSet(const PhysicalTensorMap& tensors) {
    std::set<std::string> names;
    for (const auto& [name, _] : tensors) {
        names.insert(name);
    }
    return names;
}

void validateCustomLayerExpressionInputs(const std::vector<std::string>& expectedInputNames,
                                         const std::set<std::string>& actualInputNames) {
    const std::set<std::string> expectedInputNameSet = toNameSet(expectedInputNames);

    std::set<std::string> unknownActualInputs;
    for (const auto& name : actualInputNames) {
        if (!expectedInputNameSet.contains(name)) {
            unknownActualInputs.insert(name);
        }
    }

    if (unknownActualInputs.empty()) {
        return;
    }

    std::string expectedInputNamesString;
    for (const auto& name : expectedInputNameSet) {
        expectedInputNamesString += name + " ";
    }

    std::string actualInputNamesString;
    for (const auto& name : actualInputNames) {
        actualInputNamesString += name + " ";
    }

    std::string unknownActualInputsString;
    for (const auto& name : unknownActualInputs) {
        unknownActualInputsString += name + " ";
    }

    throw std::runtime_error("CustomLayer expression used undeclared inputs. Declared inputs: " + expectedInputNamesString +
                             " Actual inputs used by prepared expression: " + actualInputNamesString +
                             " Unknown inputs: " + unknownActualInputsString);
}

PhysicalTensorMap selectNamedTensors(const PhysicalTensorMap& tensors, const std::set<std::string>& names, const std::string& what) {
    PhysicalTensorMap selected;
    for (const std::string& name : names) {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("CustomLayer missing " + what + " '" + name + "'.");
        }
        selected.emplace(name, it->second);
    }
    return selected;
}

void validateCustomLayerForwardOutputs(const std::vector<std::string>& expectedOutputNames,
                                       const std::set<std::string>& actualOutputNames) {
    const std::set<std::string> expectedOutputNameSet = toNameSet(expectedOutputNames);
    if (actualOutputNames == expectedOutputNameSet) {
        return;
    }

    std::string expectedOutputNamesString;
    for (const auto& name : expectedOutputNameSet) {
        expectedOutputNamesString += name + " ";
    }

    std::string actualOutputNamesString;
    for (const auto& name : actualOutputNames) {
        actualOutputNamesString += name + " ";
    }

    throw std::runtime_error("CustomLayer forward output mismatch. Expected outputs: " + expectedOutputNamesString +
                             " Actual outputs returned by build(context): " + actualOutputNamesString);
}

void validateDeclaredParametersReferenced(const PhysicalTensorMap& parameterTensors,
                                          const std::set<std::string>& actualInputNames,
                                          const std::vector<std::string>& outputNames) {
    const std::set<std::string> outputNameSet = toNameSet(outputNames);

    for (const auto& [name, _] : parameterTensors) {
        // Defer parameter/output name collisions to the implementation-side placement path.
        if (outputNameSet.contains(name)) {
            continue;
        }

        if (!actualInputNames.contains(name)) {
            throw std::runtime_error("Unexpected input sent to fused equation: " + name);
        }
    }
}

std::vector<std::pair<std::string, Expression>> expressionsFromPythonDict(nb::dict mapping) {
    std::vector<std::pair<std::string, Expression>> namedExpressions;
    namedExpressions.reserve(mapping.size());
    for (auto item : mapping) {
        std::string name = pybind::castOrTypeError<std::string>(
            item.first, "CustomLayer build(context) return dict key", "str", false);
        Expression expression = pybind::castOrTypeError<Expression>(
            item.second, "CustomLayer build(context) return dict value", "thor.physical.Expression", false);
        namedExpressions.emplace_back(std::move(name), std::move(expression));
    }
    return namedExpressions;
}

void applyActivationToNamedExpressions(std::vector<std::pair<std::string, Expression>>& namedExpressions,
                                       const std::shared_ptr<Activation>& activation) {
    if (activation == nullptr)
        return;

    for (auto& [name, expression] : namedExpressions) {
        (void)name;
        expression = activation->toExpression(expression);
    }
}

PhysicalTensorMap selectNamedTensors(const PhysicalTensorMap& tensors, const std::vector<std::string>& names, const std::string& what) {
    PhysicalTensorMap selected;
    for (const std::string& name : names) {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("CustomLayer missing " + what + " '" + name + "'.");
        }
        selected.emplace(name, it->second);
    }
    return selected;
}

class CustomLayerBuildContext {
   public:
    CustomLayerBuildContext(PhysicalTensorMap featureInputs, PhysicalTensorMap parameterTensors, PhysicalTensorMap outputs, Stream& stream)
        : featureInputs(std::move(featureInputs)),
          parameterTensors(std::move(parameterTensors)),
          outputs(std::move(outputs)),
          stream(&stream) {}

    const PhysicalTensorMap& inputs() const { return featureInputs; }
    const PhysicalTensorMap& parameters() const { return parameterTensors; }
    const PhysicalTensorMap& output_tensors() const { return outputs; }
    Stream& getStream() const { return *stream; }
    int32_t deviceNum() const { return stream->getGpuNum(); }

    PhysicalTensor inputTensor(const std::string& name) const { return getFrom(featureInputs, name, "feature input"); }
    PhysicalTensor parameterTensor(const std::string& name) const { return getFrom(parameterTensors, name, "parameter"); }
    PhysicalTensor outputTensor(const std::string& name) const { return getFrom(outputs, name, "output"); }

    bool hasInput(const std::string& name) const { return featureInputs.contains(name); }
    bool hasParameter(const std::string& name) const { return parameterTensors.contains(name); }
    bool hasOutput(const std::string& name) const { return outputs.contains(name); }

    Expression input(const std::string& name, nb::object outputDTypeObj, nb::object computeDTypeObj) const {
        require(featureInputs, name, "feature input");
        return expressionInput(name, outputDTypeObj, computeDTypeObj, std::nullopt);
    }

    Expression param(const std::string& name, nb::object outputDTypeObj, nb::object computeDTypeObj) const {
        const PhysicalTensor& tensor = require(parameterTensors, name, "parameter");
        return expressionInput(name, outputDTypeObj, computeDTypeObj, tensor.getDescriptor().getDataType());
    }

   private:
    static PhysicalTensor getFrom(const PhysicalTensorMap& tensors, const std::string& name, const std::string& what) {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("CustomLayerBuildContext has no " + what + " named '" + name + "'.");
        }
        return it->second;
    }

    static const PhysicalTensor& require(const PhysicalTensorMap& tensors, const std::string& name, const std::string& what) {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("CustomLayerBuildContext has no " + what + " named '" + name + "'.");
        }
        return it->second;
    }

    static Expression expressionInput(const std::string& name,
                                      nb::object outputDTypeObj,
                                      nb::object computeDTypeObj,
                                      std::optional<DataType> defaultDType) {
        std::optional<DataType> outputDType = std::nullopt;
        std::optional<DataType> computeDType = std::nullopt;

        if (!outputDTypeObj.is_none()) {
            outputDType = pybind::castOrTypeError<DataType>(
                outputDTypeObj, "CustomLayerBuildContext.input/param() argument 'output_dtype'", "thor.DataType or None", false);
        } else if (defaultDType.has_value()) {
            outputDType = defaultDType.value();
        }

        if (!computeDTypeObj.is_none()) {
            computeDType = pybind::castOrTypeError<DataType>(
                computeDTypeObj, "CustomLayerBuildContext.input/param() argument 'compute_dtype'", "thor.DataType or None", false);
        } else if (defaultDType.has_value()) {
            computeDType = defaultDType.value();
        }

        return Expression::input(name, computeDType, outputDType);
    }

    PhysicalTensorMap featureInputs;
    PhysicalTensorMap parameterTensors;
    PhysicalTensorMap outputs;
    Stream* stream;
};

DynamicExpressionBuild callBuildCallableForContext(nb::callable callable,
                                                   const std::vector<std::string>& expectedInputNames,
                                                   const std::vector<std::string>& outputNames,
                                                   const PhysicalTensorMap& inputs,
                                                   const PhysicalTensorMap& featureInputs,
                                                   const PhysicalTensorMap& parameterTensors,
                                                   const PhysicalTensorMap& outputs,
                                                   Stream& stream,
                                                   std::shared_ptr<Activation> activation) {
    CustomLayerBuildContext context(featureInputs, parameterTensors, outputs, stream);
    nb::object result = callable(nb::cast(context));

    if (nb::isinstance<DynamicExpressionBuild>(result)) {
        if (activation != nullptr) {
            throw std::runtime_error(
                "CustomLayer activation can only be stitched when build(context) returns dict[str, thor.physical.Expression].");
        }
        DynamicExpressionBuild build = pybind::castOrTypeError<DynamicExpressionBuild>(
            result, "CustomLayer build(context) return value", "thor.physical.DynamicExpressionBuild", false);
        validateCustomLayerExpressionInputs(expectedInputNames, toNameSet(build.stamp_inputs));
        validateCustomLayerForwardOutputs(outputNames, toNameSet(build.equation->getOutputNames()));
        return build;
    }

    if (!nb::isinstance<nb::dict>(result)) {
        pybind::raiseCastTypeError("CustomLayer build(context) return value",
                                   "dict[str, thor.physical.Expression] or thor.physical.DynamicExpressionBuild",
                                   result);
    }

    nb::dict resultDict = pybind::castOrTypeError<nb::dict>(
        result, "CustomLayer build(context) return value", "dict[str, thor.physical.Expression]", false);
    std::vector<std::pair<std::string, Expression>> namedExpressions = expressionsFromPythonDict(resultDict);
    applyActivationToNamedExpressions(namedExpressions, activation);
    Outputs expressionOutputs = Expression::outputs(namedExpressions);
    auto serializedDefinition = std::make_shared<ExpressionDefinition>(ExpressionDefinition::fromOutputs(expressionOutputs));
    std::set<std::string> actualInputNames = expressionOutputs.getInputNames();
    validateCustomLayerExpressionInputs(expectedInputNames, actualInputNames);
    validateDeclaredParametersReferenced(parameterTensors, actualInputNames, outputNames);
    validateCustomLayerForwardOutputs(outputNames, toNameSet(expressionOutputs.outputNames()));

    PhysicalTensorMap usedInputs = selectNamedTensors(inputs, actualInputNames, "expression input");

    // Compiled through sinkReshapesInUserExpression, so a pointwise op after a reshape of a matmul's result (the
    // activation appended above included) can fold into the GEMM; serializedDefinition stays as the user wrote it.
    return DynamicExpressionBuild{
        .equation = std::make_shared<FusedEquation>(FusedEquation::compile(
            ThorImplementation::sinkReshapesInUserExpression(serializedDefinition->outputs, usedInputs), stream.getGpuNum())),
        .stamp_inputs = usedInputs,
        .tensor_scalar_inputs = {},
        .preallocated_outputs = outputs,
        .requested_output_shapes = {},
        .pre_forward_hook = {},
        .serialized_definition = serializedDefinition,
    };
}

DynamicExpression makeDynamicExpressionFromCallable(nb::callable buildCallable,
                                                    std::vector<std::string> featureInputNames,
                                                    std::vector<std::string> outputNames,
                                                    std::vector<std::string> parameterNames,
                                                    std::shared_ptr<Activation> activation) {
    std::vector<std::string> expectedInputNames = concatenateInputNames(featureInputNames, parameterNames);
    auto buildCallableRef = std::make_shared<GilSafePythonObject>(buildCallable);

    return DynamicExpression(
        expectedInputNames,
        outputNames,
        [buildCallableRef,
         expectedInputNames,
         outputNames = std::move(outputNames),
         featureInputNames = std::move(featureInputNames),
         parameterNames = std::move(parameterNames),
         activation = std::move(activation)](const PhysicalTensorMap& inputs, const PhysicalTensorMap& outputs, Stream& stream) -> DynamicExpressionBuild {
            nb::gil_scoped_acquire gil;

            PhysicalTensorMap featureInputs = selectNamedTensors(inputs, featureInputNames, "feature input");
            PhysicalTensorMap parameterTensors = selectNamedTensors(inputs, parameterNames, "parameter");
            nb::callable callable = nb::borrow<nb::callable>(buildCallableRef->get());
            return callBuildCallableForContext(
                callable, expectedInputNames, outputNames, inputs, featureInputs, parameterTensors, outputs, stream, activation);
        });
}

DynamicExpression makeDynamicExpressionFromSelf(nb::handle selfHandle,
                                                std::vector<std::string> featureInputNames,
                                                std::vector<std::string> outputNames,
                                                std::vector<std::string> parameterNames,
                                                std::shared_ptr<Activation> activation) {
    nb::gil_scoped_acquire gil;
    nb::object weakrefModule = nb::module_::import_("weakref");
    nb::object selfWeakref = weakrefModule.attr("ref")(nb::borrow<nb::object>(selfHandle));
    auto selfWeakrefRef = std::make_shared<GilSafePythonObject>(selfWeakref);

    std::vector<std::string> expectedInputNames = concatenateInputNames(featureInputNames, parameterNames);
    return DynamicExpression(
        expectedInputNames,
        outputNames,
        [selfWeakrefRef,
         expectedInputNames,
         outputNames = std::move(outputNames),
         featureInputNames = std::move(featureInputNames),
         parameterNames = std::move(parameterNames),
         activation = std::move(activation)](const PhysicalTensorMap& inputs, const PhysicalTensorMap& outputs, Stream& stream) -> DynamicExpressionBuild {
            nb::gil_scoped_acquire gil;

            nb::object owner = nb::borrow<nb::object>(selfWeakrefRef->get())();
            if (owner.is_none()) {
                throw std::runtime_error("Python CustomLayer object no longer exists.");
            }

            nb::object buildAttr = owner.attr("build");
            if (!nb::isinstance<nb::callable>(buildAttr)) {
                pybind::raiseCastTypeError("CustomLayer build attribute", "callable", buildAttr);
            }

            PhysicalTensorMap featureInputs = selectNamedTensors(inputs, featureInputNames, "feature input");
            PhysicalTensorMap parameterTensors = selectNamedTensors(inputs, parameterNames, "parameter");
            return callBuildCallableForContext(nb::borrow<nb::callable>(buildAttr),
                                               expectedInputNames,
                                               outputNames,
                                               inputs,
                                               featureInputs,
                                               parameterTensors,
                                               outputs,
                                               stream,
                                               activation);
        });
}

}  // namespace

void bind_custom_layer(nb::module_& layers) {
    auto tensorSpec = nb::class_<CustomLayerTensorSpec>(layers, "TensorSpec");
    tensorSpec.attr("__module__") = "thor.layers";
    tensorSpec.def(nb::init<std::vector<uint64_t>, DataType>(), "shape"_a, "dtype"_a);
    tensorSpec.def_rw("shape", &CustomLayerTensorSpec::shape);
    tensorSpec.def_rw("dtype", &CustomLayerTensorSpec::dtype);

    auto specContext = nb::class_<CustomLayerSpecContext>(layers, "CustomLayerSpecContext");
    specContext.attr("__module__") = "thor.layers";
    specContext.def("input_spec", &CustomLayerSpecContext::inputSpec, "name"_a);
    specContext.def_prop_ro("inputs", &CustomLayerSpecContext::inputs, nb::rv_policy::reference_internal);

    auto context = nb::class_<CustomLayerBuildContext>(layers, "CustomLayerBuildContext");
    context.attr("__module__") = "thor.layers";
    context.def_prop_ro("inputs", &CustomLayerBuildContext::inputs, nb::rv_policy::reference_internal);
    context.def_prop_ro("input_tensors", &CustomLayerBuildContext::inputs, nb::rv_policy::reference_internal);
    context.def_prop_ro("parameters", &CustomLayerBuildContext::parameters, nb::rv_policy::reference_internal);
    context.def_prop_ro("parameter_tensors", &CustomLayerBuildContext::parameters, nb::rv_policy::reference_internal);
    context.def_prop_ro("param_tensors", &CustomLayerBuildContext::parameters, nb::rv_policy::reference_internal);
    context.def_prop_ro("outputs", &CustomLayerBuildContext::output_tensors, nb::rv_policy::reference_internal);
    context.def_prop_ro("output_tensors", &CustomLayerBuildContext::output_tensors, nb::rv_policy::reference_internal);
    context.def_prop_ro("stream", &CustomLayerBuildContext::getStream, nb::rv_policy::reference_internal);
    context.def_prop_ro("device_num", &CustomLayerBuildContext::deviceNum);
    context.def("input_tensor", &CustomLayerBuildContext::inputTensor, "name"_a);
    context.def("parameter_tensor", &CustomLayerBuildContext::parameterTensor, "name"_a);
    context.def("param_tensor", &CustomLayerBuildContext::parameterTensor, "name"_a);
    context.def("output_tensor", &CustomLayerBuildContext::outputTensor, "name"_a);
    context.def("has_input", &CustomLayerBuildContext::hasInput, "name"_a);
    context.def("has_parameter", &CustomLayerBuildContext::hasParameter, "name"_a);
    context.def("has_param", &CustomLayerBuildContext::hasParameter, "name"_a);
    context.def("has_output", &CustomLayerBuildContext::hasOutput, "name"_a);
    context.def(
        "input", &CustomLayerBuildContext::input, "name"_a, "output_dtype"_a.none() = nb::none(), "compute_dtype"_a.none() = nb::none());
    context.def(
        "param", &CustomLayerBuildContext::param, "name"_a, "output_dtype"_a.none() = nb::none(), "compute_dtype"_a.none() = nb::none());

    auto custom_layer = nb::class_<CustomLayer, TrainableLayer>(layers, "CustomLayer", nb::is_weak_referenceable());
    custom_layer.attr("__module__") = "thor.layers";

    custom_layer.def(
        "__init__",
        [](nb::handle pySelf,
           Network& network,
           nb::object inputsObj,
           nb::object outputNamesObj,
           nb::object buildObj,
           nb::object parametersObj,
           std::shared_ptr<Optimizer> optimizer,
           std::shared_ptr<Activation> activation,
           nb::object outputSpecsObj,
           bool usesBatchValidity,
           bool requiresFullBatch) {
            OrderedApiInputs inputs = normalizeInputs(inputsObj);
            CustomLayer* self = nb::inst_ptr<CustomLayer>(pySelf.ptr());

            std::vector<std::string> outputNames = normalizeOutputNames(outputNamesObj, inputs);

            nb::object pySelfObj;
            if (parametersObj.is_none() || buildObj.is_none() || outputSpecsObj.is_none()) {
                pySelfObj = nb::borrow<nb::object>(pySelf);
            }

            nb::object resolvedOutputSpecs = outputSpecsObj;
            if (resolvedOutputSpecs.is_none() && pySelfObj.is_valid()) {
                resolvedOutputSpecs = pySelfObj.attr("output_specs")(nb::cast(CustomLayerSpecContext(inputs)));
            }
            DeclaredOutputInterface declaredOutputInterface =
                outputInterfaceFromSpecs(resolvedOutputSpecs, inputs, outputNames);

            std::vector<std::shared_ptr<ParameterSpecification>> parameters;
            if (parametersObj.is_none()) {
                nb::gil_scoped_acquire gil;
                if (!pySelfObj.is_valid()) {
                    throw std::runtime_error("CustomLayer constructor could not access the Python instance for parameters().");
                }
                nb::object hookResult = pySelfObj.attr("parameters")();
                parameters = parametersFromPythonObject(hookResult);
            } else {
                parameters = parametersFromPythonObject(parametersObj);
            }
            std::vector<std::string> paramNames = parameterNames(parameters);
            std::vector<std::string> expressionFeatureInputNames = inputs.names;
            if (usesBatchValidity) {
                expressionFeatureInputNames.push_back(Thor::BATCH_VALIDITY_MASK_NAME);
            }

            DynamicExpression expr = [&]() {
                if (buildObj.is_none()) {
                    return makeDynamicExpressionFromSelf(pySelfObj.is_valid() ? nb::handle(pySelfObj) : pySelf,
                                                         expressionFeatureInputNames,
                                                         outputNames,
                                                         paramNames,
                                                         activation);
                }

                if (nb::isinstance<DynamicExpression>(buildObj)) {
                    if (activation != nullptr) {
                        throw std::runtime_error(
                            "CustomLayer activation can only be stitched when build is a Python callable returning "
                            "dict[str, thor.physical.Expression].");
                    }

                    DynamicExpression dynamicExpr = pybind::castOrTypeError<DynamicExpression>(
                        buildObj, "CustomLayer build", "thor.physical.DynamicExpression", false);
                    validateCustomLayerExpressionInputs(concatenateInputNames(expressionFeatureInputNames, paramNames),
                                                        toNameSet(dynamicExpr.getExpectedInputNames()));
                    validateCustomLayerForwardOutputs(outputNames, toNameSet(dynamicExpr.getExpectedOutputNames()));
                    return dynamicExpr;
                }

                return makeDynamicExpressionFromCallable(callableFromPythonObject(buildObj, "build"),
                                                         expressionFeatureInputNames,
                                                         outputNames,
                                                         paramNames,
                                                         activation);
            }();

            CustomLayer::Builder builder;
            builder.network(network)
                .expression(std::move(expr))
                .inputNames(inputs.names)
                .outputNames(outputNames)
                .parameters(parameters);
            if (inputs.ragged)
                builder.inputInterface(inputs.raggedTensors);
            else
                builder.inputInterface(inputs.tensors);

            if (declaredOutputInterface.ragged.has_value())
                builder.outputInterface(declaredOutputInterface.ragged.value());
            else if (declaredOutputInterface.dense.has_value())
                builder.outputInterface(declaredOutputInterface.dense.value());

            if (optimizer != nullptr) {
                builder.optimizer(std::move(optimizer));
            }
            if (usesBatchValidity) {
                builder.usesBatchValidity();
            }
            if (requiresFullBatch) {
                builder.requiresFullBatch();
            }

            CustomLayer built = builder.build();
            new (self) CustomLayer(std::move(built));
            nb::inst_mark_ready(pySelf);
        },
        "network"_a,
        "inputs"_a,
        "output_names"_a.none() = nb::none(),
        "build"_a.none() = nb::none(),
        "parameters"_a.none() = nb::none(),
        "optimizer"_a.none() = nb::none(),
        "activation"_a.none() = nb::none(),
        "output_specs"_a.none() = nb::none(),
        "uses_batch_validity"_a = false,
        "requires_full_batch"_a = false,
        nb::keep_alive<2, 1>(),
        R"nbdoc(
Python-facing CustomLayer.

The C++ API layer owns the CustomLayer construction logic, including named input/output
interfaces and logical output tensor inference. Python can use it either directly by
passing build=..., output_specs=..., and parameters=..., or by subclassing and overriding
output_specs(context), parameters(), and build(context).

The build argument may be either a Python callable or a thor.physical.DynamicExpression.
When output_specs is supplied, API output-shape construction uses only logical, batch-free
TensorSpec values. Before the layer is accepted into the model, Thor probes the physical
builder to require a pure tensor expression whose ExpressionDefinition is identical across
batch probes or can be safely generalized to internal symbolic dimensions. Builders with
pre-forward callbacks, runtime scalar bindings, or other non-declarative state are rejected
during CustomLayer construction; generic Python CustomLayer instances are never runtime-only.
CudaKernelExpression.as_dynamic_expression() remains serializable when its signed
ExpressionDefinition is already batch-polymorphic. Terminal storage aliases such as
strided_view are materialized generically into the layer's dense public output tensor.

Convenience forms:
- inputs=<thor.Tensor or thor.RaggedTensor> defaults to {"feature_input": tensor}
- output_names omitted defaults to ["feature_output"]
- ragged inputs produce partition-preserving thor.RaggedTensor outputs; all named ragged inputs must share one logical row partition
- activation=<thor.activations.Activation> stitches that activation onto each returned expression before compilation
- uses_batch_validity=True declares runtime batch-validity use; Thor currently exposes it as
  ``thor.BATCH_VALIDITY_MASK_NAME`` through ``context.input(...)``
- requires_full_batch=True rejects partial-tail submissions for batch-coupled expressions that do not implement masked semantics
        )nbdoc");

    custom_layer.def("parameters", [](nb::handle) { return nb::list(); });
    custom_layer.def("output_specs", [](nb::handle, const CustomLayerSpecContext&) { return nb::none(); }, "context"_a);
    custom_layer.def(
        "build",
        [](nb::handle, const CustomLayerBuildContext&) -> nb::dict {
            throw std::runtime_error("CustomLayer subclasses must override build(context), or pass build=... to the constructor.");
        },
        "context"_a);

    custom_layer.def_prop_ro("uses_batch_validity", &CustomLayer::usesBatchValidity);
    custom_layer.def_prop_ro("requires_full_batch", &CustomLayer::requiresFullBatch);
    custom_layer.def_prop_ro("use_ragged", &CustomLayer::getUseRagged);
    custom_layer.def("get_use_ragged", &CustomLayer::getUseRagged);
    custom_layer.def(
        "get_input_interface",
        [](const CustomLayer& self, uint32_t interfaceIndex) -> nb::object {
            if (self.getUseRagged())
                return nb::cast(self.getRaggedInputInterface(interfaceIndex));
            return nb::cast(self.getInputInterface(interfaceIndex));
        },
        "interface_index"_a = 0);
    custom_layer.def(
        "get_output_interface",
        [](const CustomLayer& self, nb::object inputsObj) -> nb::object {
            OrderedApiInputs inputs = normalizeInputs(inputsObj);
            if (self.getUseRagged()) {
                if (!inputs.ragged)
                    throw nb::type_error("Ragged CustomLayer get_output_interface requires RaggedTensor inputs.");
                return nb::cast(self.getRaggedOutputInterface(inputs.raggedTensors));
            }
            if (inputs.ragged)
                throw nb::type_error("Dense CustomLayer get_output_interface requires Tensor inputs.");
            return nb::cast(self.getOutputInterface(inputs.tensors));
        },
        "inputs"_a);
    custom_layer.def(
        "get_output_interface_by_index",
        [](const CustomLayer& self, uint32_t interfaceIndex) -> nb::object {
            if (self.getUseRagged())
                return nb::cast(self.getRaggedOutputInterfaceByIndex(interfaceIndex));
            return nb::cast(self.getOutputInterfaceByIndex(interfaceIndex));
        },
        "interface_index"_a = 0);
    custom_layer.def(
        "get_output",
        [](const CustomLayer& self, const std::string& name, uint32_t interfaceIndex) -> nb::object {
            if (self.getUseRagged())
                return nb::cast(self.getRaggedOutput(name, interfaceIndex));
            return nb::cast(self.getOutput(name, interfaceIndex));
        },
        "name"_a,
        "interface_index"_a = 0);
    custom_layer.def(
        "__getitem__",
        [](const CustomLayer& self, const std::string& name) -> nb::object {
            if (self.getUseRagged())
                return nb::cast(self.getRaggedOutput(name));
            return nb::cast(self.getOutput(name));
        },
        "name"_a);
    custom_layer.def_prop_ro(
        "outputs",
        [](const CustomLayer& self) -> nb::object {
            if (self.getUseRagged())
                return nb::cast(self.getRaggedOutputInterfaceByIndex(0));
            return nb::cast(self.getOutputInterfaceByIndex(0));
        });
    custom_layer.def("get_input_names", &CustomLayer::getInputNames);
    custom_layer.def("get_output_names", &CustomLayer::getOutputNames);
    custom_layer.def("get_parameters", &CustomLayer::getParameters, nb::rv_policy::reference_internal);
    custom_layer.def("get_bound_parameter", &CustomLayer::getBoundParameter, "placed_network"_a, "name"_a);
    custom_layer.def("get_bound_parameters", &CustomLayer::getBoundParameters, "placed_network"_a);
}
