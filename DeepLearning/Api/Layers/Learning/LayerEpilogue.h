#pragma once

#include <optional>
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/Expression.h"

#include <exception>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace Thor {

// Layer epilogues are expression graphs, not Activation objects.  A backend may
// recognize a canonical expression (for example RMSNorm followed by Swish) and
// fuse it as an optimization, but that recognition must not leak into the public
// layer API as an activation-specific epilogue overload.
class LayerEpilogue {
   public:
    [[nodiscard]] static ThorImplementation::Expression input(
        const std::string& inputName,
        std::optional<ThorImplementation::DataType> computeDType = std::nullopt,
        std::optional<ThorImplementation::DataType> outputDType = std::nullopt) {
        return ThorImplementation::Expression::input(inputName, computeDType, outputDType);
    }

   public:
    [[nodiscard]] static ThorImplementation::ExpressionDefinition makeDefinition(const ThorImplementation::Expression& expression,
                                                                                 const std::string& inputName,
                                                                                 const std::string& outputName,
                                                                                 const std::string& layerType) {
        return makeDefinition(expression, inputName, {}, outputName, layerType);
    }

    [[nodiscard]] static ThorImplementation::ExpressionDefinition makeDefinition(const ThorImplementation::Expression& expression,
                                                                                 const std::string& primaryInputName,
                                                                                 const std::vector<std::string>& auxiliaryInputNames,
                                                                                 const std::string& outputName,
                                                                                 const std::string& layerType) {
        ThorImplementation::ExpressionDefinition definition =
            ThorImplementation::ExpressionDefinition::fromOutputs(ThorImplementation::Expression::outputs({{outputName, expression}}));
        validateDefinition(definition, primaryInputName, auxiliaryInputNames, outputName, layerType);
        return definition;
    }

    static void validateExpression(const ThorImplementation::Expression& expression,
                                   const std::string& inputName,
                                   const std::string& outputName,
                                   const std::string& layerType) {
        (void)makeDefinition(expression, inputName, outputName, layerType);
    }

    static void validateExpression(const ThorImplementation::Expression& expression,
                                   const std::string& primaryInputName,
                                   const std::vector<std::string>& auxiliaryInputNames,
                                   const std::string& outputName,
                                   const std::string& layerType) {
        (void)makeDefinition(expression, primaryInputName, auxiliaryInputNames, outputName, layerType);
    }

    static void validateDefinition(const ThorImplementation::ExpressionDefinition& definition,
                                   const std::string& inputName,
                                   const std::string& outputName,
                                   const std::string& layerType) {
        validateDefinition(definition, inputName, {}, outputName, layerType);
    }

    static void validateDefinition(const ThorImplementation::ExpressionDefinition& definition,
                                   const std::string& primaryInputName,
                                   const std::vector<std::string>& auxiliaryInputNames,
                                   const std::string& outputName,
                                   const std::string& layerType) {
        definition.validate();
        if (definition.outputs.outputs.size() != 1 || definition.outputs.outputs.front().name != outputName) {
            throw std::invalid_argument(layerType + " epilogue expression must have exactly one output named " + outputName + ".");
        }
        if (definition.outputs.expr == nullptr) {
            throw std::invalid_argument(layerType + " epilogue expression must have a backing expression graph.");
        }

        std::set<std::string> expectedInputNames;
        expectedInputNames.insert(primaryInputName);
        for (const std::string& auxiliaryInputName : auxiliaryInputNames) {
            if (auxiliaryInputName.empty()) {
                throw std::invalid_argument(layerType + " epilogue auxiliary input name cannot be empty.");
            }
            if (!expectedInputNames.insert(auxiliaryInputName).second) {
                throw std::invalid_argument(layerType + " epilogue auxiliary input name is duplicated or collides with the primary input: " +
                                            auxiliaryInputName + ".");
            }
        }

        std::set<std::string> actualInputNames;
        bool foundPrimaryInput = false;
        for (const ThorImplementation::NamedInput& input : definition.outputs.expr->inputs) {
            if (input.kind != ThorImplementation::NamedInput::Kind::Tensor) {
                throw std::invalid_argument(layerType + " epilogue expression input " + input.name + " must be a tensor input.");
            }
            actualInputNames.insert(input.name);
            if (input.name == primaryInputName) {
                foundPrimaryInput = true;
            }
        }

        if (!foundPrimaryInput) {
            throw std::invalid_argument(layerType + " epilogue expression must include tensor input named " + primaryInputName + ".");
        }
        if (actualInputNames != expectedInputNames) {
            std::string expected;
            for (const std::string& name : expectedInputNames) {
                if (!expected.empty()) expected += ", ";
                expected += name;
            }
            std::string actual;
            for (const std::string& name : actualInputNames) {
                if (!actual.empty()) actual += ", ";
                actual += name;
            }
            throw std::invalid_argument(layerType + " epilogue expression input mismatch. Expected tensor inputs {" + expected +
                                        "}; got {" + actual + "}.");
        }
    }

    // FullyConnected, Attention and RMSNorm compute their output folded to [rows, features] (the matmul's, or RMSNorm's
    // [rows, hidden]). On a dense input they reshape it to the public shape and run the epilogue there, as written; the
    // epilogue must keep that shape. Compiling the layer's expression through sinkReshapesBelowPointwiseOps then moves
    // a pointwise epilogue back onto the fold, where an added tensor lowers into the GEMM, and leaves any other on the
    // public shape. A ragged input's packed values have no dense public shape: these layers run its epilogue on them and
    // accept only a pointwise one, as Transpose and Activation do.

    // The epilogue's first node whose op is not pointwise (isPointwiseOp), or nullptr when every op is.
    [[nodiscard]] static const ThorImplementation::ExprNode* firstNonPointwiseNode(
        const ThorImplementation::ExpressionDefinition& definition) {
        if (definition.outputs.expr == nullptr) {
            throw std::invalid_argument("Layer epilogue expression must have a backing expression graph.");
        }
        for (const ThorImplementation::ExprNode& node : definition.outputs.expr->nodes) {
            if (!ThorImplementation::isPointwiseOp(node.op)) {
                return &node;
            }
        }
        return nullptr;
    }

    // For an epilogue on a ragged input, which the layer runs on the packed values.
    static void validatePointwise(const ThorImplementation::ExpressionDefinition& definition, const std::string& layerType) {
        const ThorImplementation::ExprNode* node = firstNonPointwiseNode(definition);
        if (node != nullptr) {
            const ThorImplementation::ExprOpInfo* info = ThorImplementation::findExprOpInfo(node->op);
            throw std::invalid_argument(layerType +
                                        " epilogue must be pointwise on a ragged input: the layer runs it on the packed values, "
                                        "where an op that uses axes or shape would act on the wrong axes. It contains " +
                                        std::string(info != nullptr ? info->external_name : "an unknown op") + ".");
        }
    }

    // The epilogue must give back the shape it is given, since the layer's output keeps it. Every input (the primary and
    // each auxiliary) has the output's shape, outputDims, batch included.
    static void validateShapePreserving(const ThorImplementation::ExpressionDefinition& definition,
                                        const std::vector<uint64_t>& outputDims,
                                        const std::string& layerType) {
        if (definition.outputs.expr == nullptr || definition.outputs.outputs.size() != 1) {
            throw std::invalid_argument(layerType + " epilogue expression must have exactly one output and a backing graph.");
        }
        std::unordered_map<std::string, std::vector<uint64_t>> inputDims;
        for (const ThorImplementation::NamedInput& input : definition.outputs.expr->inputs) {
            inputDims.emplace(input.name, outputDims);
        }
        std::vector<uint64_t> resultDims;
        try {
            resultDims = ThorImplementation::inferOutputDims(definition.outputs, inputDims).front();
        } catch (const std::exception& e) {
            throw std::invalid_argument(layerType + " epilogue must keep the output's shape " + dimsString(outputDims) + ": " +
                                        e.what());
        }
        if (resultDims != outputDims) {
            throw std::invalid_argument(layerType + " epilogue must keep the output's shape: it maps " + dimsString(outputDims) +
                                        " to " + dimsString(resultDims) + ".");
        }
    }

    // The batch a layer checks its epilogue with when it is built, before the batch is known: 2, not 1, so an epilogue
    // that drops or squeezes the batch axis does not pass as keeping the shape. Placement checks again with the real one.
    static constexpr uint64_t kBuildCheckBatchSize = 2;

    // The check a folding layer (FullyConnected, Attention, RMSNorm) makes when it is built or deserialized, and again
    // when it is placed: pointwise on a ragged input; otherwise keeping outputDims, the public shape with the batch.
    static void validateForFoldingLayer(const ThorImplementation::ExpressionDefinition& definition,
                                        bool raggedInput,
                                        const std::vector<uint64_t>& outputDims,
                                        const std::string& layerType) {
        if (raggedInput) {
            validatePointwise(definition, layerType);
        } else {
            validateShapePreserving(definition, outputDims, layerType);
        }
    }

    [[nodiscard]] static std::vector<uint64_t> withBuildCheckBatch(const std::vector<uint64_t>& dimsWithoutBatch) {
        std::vector<uint64_t> dims;
        dims.reserve(dimsWithoutBatch.size() + 1);
        dims.push_back(kBuildCheckBatchSize);
        dims.insert(dims.end(), dimsWithoutBatch.begin(), dimsWithoutBatch.end());
        return dims;
    }

    [[nodiscard]] static ThorImplementation::Expression expressionFromDefinition(const ThorImplementation::ExpressionDefinition& definition,
                                                                                 const std::string& inputName,
                                                                                 const std::string& outputName,
                                                                                 const std::string& layerType) {
        return expressionFromDefinition(definition, inputName, {}, outputName, layerType);
    }

    [[nodiscard]] static ThorImplementation::Expression expressionFromDefinition(const ThorImplementation::ExpressionDefinition& definition,
                                                                                 const std::string& primaryInputName,
                                                                                 const std::vector<std::string>& auxiliaryInputNames,
                                                                                 const std::string& outputName,
                                                                                 const std::string& layerType) {
        validateDefinition(definition, primaryInputName, auxiliaryInputNames, outputName, layerType);
        ThorImplementation::Outputs logicalOutputs =
            ThorImplementation::Outputs::fromPhysicalOutputs(definition.outputs);
        return logicalOutputs.outputExpression(outputName);
    }

    [[nodiscard]] static ThorImplementation::Expression apply(const ThorImplementation::Expression& input,
                                                              const ThorImplementation::Expression& epilogue,
                                                              const std::string& inputName) {
        return epilogue.substituteInput(inputName, input);
    }

    [[nodiscard]] static bool hasSameCanonicalForm(const ThorImplementation::Expression& lhs,
                                                   const ThorImplementation::Expression& rhs,
                                                   const std::string& inputName,
                                                   const std::string& outputName,
                                                   const std::string& layerType) {
        ThorImplementation::ExpressionDefinition lhsDefinition = makeDefinition(lhs, inputName, outputName, layerType);
        ThorImplementation::ExpressionDefinition rhsDefinition = makeDefinition(rhs, inputName, outputName, layerType);
        return ThorImplementation::canonicalize(lhsDefinition.outputs) == ThorImplementation::canonicalize(rhsDefinition.outputs);
    }

    [[nodiscard]] static bool hasSameCanonicalForm(const ThorImplementation::Expression& lhs,
                                                   const ThorImplementation::Expression& rhs,
                                                   const std::string& primaryInputName,
                                                   const std::vector<std::string>& auxiliaryInputNames,
                                                   const std::string& outputName,
                                                   const std::string& layerType) {
        ThorImplementation::ExpressionDefinition lhsDefinition =
            makeDefinition(lhs, primaryInputName, auxiliaryInputNames, outputName, layerType);
        ThorImplementation::ExpressionDefinition rhsDefinition =
            makeDefinition(rhs, primaryInputName, auxiliaryInputNames, outputName, layerType);
        return ThorImplementation::canonicalize(lhsDefinition.outputs) == ThorImplementation::canonicalize(rhsDefinition.outputs);
    }

   private:
    [[nodiscard]] static std::string dimsString(const std::vector<uint64_t>& dims) {
        std::string text = "[";
        for (size_t i = 0; i < dims.size(); ++i) {
            if (i != 0) text += ", ";
            text += std::to_string(dims[i]);
        }
        return text + "]";
    }
};

}  // namespace Thor
