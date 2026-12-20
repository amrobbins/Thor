#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/RaggedExpression.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

// The expression of a ragged CustomLayer: the user's build sees each ragged input as a RaggedExpression and each dense
// input as an Expression, and returns named outputs, each ragged on one of the inputs' row partitions or dense.
namespace Thor {

class RaggedBuildInputs {
   public:
    // A ragged input: its packed values with their row partition and descriptor. Inputs on one partition share the
    // partition expression, so valuewise ops between them and attention across them line up.
    [[nodiscard]] const ThorImplementation::RaggedExpression& ragged(const std::string& name) const;
    // A dense feature input ([B, ...]) or a parameter.
    [[nodiscard]] ThorImplementation::Expression input(const std::string& name) const;
    // A dense feature input's or a parameter's dtype.
    [[nodiscard]] ThorImplementation::DataType inputDataType(const std::string& name) const;
    [[nodiscard]] bool isParameter(const std::string& name) const { return parameterNames.contains(name); }

    std::unordered_map<std::string, ThorImplementation::RaggedExpression> raggedInputs;
    std::unordered_map<std::string, ThorImplementation::Expression> denseInputs;
    std::unordered_map<std::string, ThorImplementation::DataType> denseDataTypes;
    std::set<std::string> parameterNames;
};

using RaggedBuildOutput = std::variant<ThorImplementation::Expression, ThorImplementation::RaggedExpression>;
using RaggedBuildOutputs = std::map<std::string, RaggedBuildOutput>;
using RaggedBuildFn = std::function<RaggedBuildOutputs(const RaggedBuildInputs&)>;

// What a ragged CustomLayer runs, independent of B: its inputs and outputs, the row partitions they sit on, and its
// expression for a one-row batch with the fields that scale with B (a ragged extent's batch size and capacity, a
// reshape of B * M rows). The build is probed at B = 2, 3 and 4; a field that is not B times one per-row value at all
// three is refused, so what is saved runs the same at every B.
class RaggedBuildPlan {
   public:
    struct Partition {
        std::string portName;  // the physical input carrying its [B + 1] offsets
        ThorImplementation::DataType offsetsDataType;
        uint64_t maxValuesPerRow = 0;
    };
    // A feature input or an output. dims are logical: [M, trailing...] when ragged, else without the batch dimension.
    struct Port {
        std::string name;
        ThorImplementation::DataType dataType;
        std::vector<uint64_t> dims;
        std::optional<uint32_t> partition;
    };

    // Parameter tensors for a probe: called with the probe's physical feature inputs, adds each parameter by name.
    using ParameterProbe = std::function<void(std::unordered_map<std::string, ThorImplementation::Tensor>& inputs)>;

    // inputs: the feature inputs (ragged ones name their partition). Output names and shapes come from the build.
    [[nodiscard]] static RaggedBuildPlan analyze(const RaggedBuildFn& build,
                                                 std::vector<Port> inputs,
                                                 std::vector<Partition> partitions,
                                                 const ParameterProbe& parameterProbe);

    [[nodiscard]] const std::vector<Port>& getInputs() const { return inputs; }
    [[nodiscard]] const std::vector<Partition>& getPartitions() const { return partitions; }
    [[nodiscard]] const std::vector<Port>& getOutputs() const { return outputs; }
    [[nodiscard]] const std::vector<std::string>& getBatchScaledFields() const { return batchScaledFields; }

    // The physical input names: the feature inputs, then the partitions' offsets ports.
    [[nodiscard]] std::vector<std::string> physicalInputNames() const;
    [[nodiscard]] std::vector<std::string> outputNames() const;

    // The expression for B rows.
    [[nodiscard]] ThorImplementation::ExpressionDefinition forBatch(uint64_t batchSize) const;
    // The physical layer's expression: at each stamp, B from the first partition's offsets ([B + 1]).
    [[nodiscard]] ThorImplementation::DynamicExpression dynamicExpression(const std::vector<std::string>& parameterNames) const;

    [[nodiscard]] nlohmann::json architectureJson() const;
    [[nodiscard]] static RaggedBuildPlan deserialize(const nlohmann::json& j,
                                                     bool allowUnsafeLoadedCudaSource,
                                                     const std::string& trustedPublicKey,
                                                     const std::string& trustedSourceDecryptionKey);

   private:
    void validate() const;

    std::vector<Port> inputs;
    std::vector<Partition> partitions;
    std::vector<Port> outputs;
    // The graph for B = 1, as ExpressionDefinition::architectureJson() writes it.
    nlohmann::json perRowDefinition;
    // JSON pointers into perRowDefinition whose value is per-row: B rows carry B times it.
    std::vector<std::string> batchScaledFields;
};

}  // namespace Thor
