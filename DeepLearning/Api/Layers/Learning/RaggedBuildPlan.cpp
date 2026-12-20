#include "DeepLearning/Api/Layers/Learning/RaggedBuildPlan.h"

#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/ReshapeSinking.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>

using ThorImplementation::DataType;
using ThorImplementation::Expression;
using ThorImplementation::ExpressionDefinition;
using ThorImplementation::RaggedExpression;
using ThorImplementation::RaggedTensorDescriptor;
using json = nlohmann::json;
using PhysicalTensor = ThorImplementation::Tensor;
using PhysicalTensorMap = std::unordered_map<std::string, PhysicalTensor>;

namespace Thor {

namespace {

constexpr const char* kWho = "Ragged CustomLayer: ";
constexpr uint64_t kProbeBatches[] = {2, 3, 4};

uint64_t checkedMul(uint64_t a, uint64_t b, const std::string& what) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
        throw std::overflow_error(std::string(kWho) + what + " overflows uint64.");
    return a * b;
}

std::string pointerToken(const std::string& key) {
    std::string token;
    for (char c : key) {
        if (c == '~')
            token += "~0";
        else if (c == '/')
            token += "~1";
        else
            token += c;
    }
    return token;
}

// unit: a copy of the B = 2 graph; a field that varies becomes its per-row value and its pointer is recorded.
void generalize(json& unit,
                const json& two,
                const json& three,
                const json& four,
                const std::string& pointer,
                std::vector<std::string>& fields) {
    const std::string where = pointer.empty() ? std::string("/") : pointer;
    if (two.type() != three.type() || two.type() != four.type())
        throw std::invalid_argument(std::string(kWho) + "the build's expression changes form with the batch size at " +
                                    where + ".");
    if (two.is_object()) {
        if (two.size() != three.size() || two.size() != four.size())
            throw std::invalid_argument(std::string(kWho) + "the build's expression changes form with the batch size at " +
                                        where + ".");
        for (auto it = two.begin(); it != two.end(); ++it) {
            if (!three.contains(it.key()) || !four.contains(it.key()))
                throw std::invalid_argument(std::string(kWho) + "the build's expression changes form with the batch size at " +
                                            where + ".");
            generalize(unit[it.key()], it.value(), three.at(it.key()), four.at(it.key()),
                       pointer + "/" + pointerToken(it.key()), fields);
        }
        return;
    }
    if (two.is_array()) {
        if (two.size() != three.size() || two.size() != four.size())
            throw std::invalid_argument(std::string(kWho) + "the build's expression changes form with the batch size at " +
                                        where + ".");
        for (size_t i = 0; i < two.size(); ++i)
            generalize(unit[i], two[i], three[i], four[i], pointer + "/" + std::to_string(i), fields);
        return;
    }
    if (two == three && two == four) return;
    if (two.is_number_integer() && three.is_number_integer() && four.is_number_integer()) {
        const auto atTwo = two.get<int64_t>();
        if (atTwo > 0 && atTwo % 2 == 0 && three.get<int64_t>() == 3 * (atTwo / 2) && four.get<int64_t>() == 4 * (atTwo / 2)) {
            if (two.is_number_unsigned())
                unit = static_cast<uint64_t>(atTwo / 2);
            else
                unit = atTwo / 2;
            fields.push_back(pointer);
            return;
        }
    }
    throw std::invalid_argument(std::string(kWho) + "the build captured a value that does not scale with the batch size at " +
                                where + " (B=2: " + two.dump() + ", B=3: " + three.dump() + ", B=4: " + four.dump() +
                                "). A ragged build may depend on B only through its inputs.");
}

PhysicalTensor cpuTensor(DataType dataType, std::vector<uint64_t> dims) {
    const ThorImplementation::TensorPlacement cpu(ThorImplementation::TensorPlacement::MemDevices::CPU, 0);
    return PhysicalTensor(cpu, ThorImplementation::TensorDescriptor(dataType, std::move(dims)));
}

json withoutHash(json j) {
    j.erase("content_hash");
    return j;
}

std::optional<uint32_t> optionalIndex(const json& j) {
    if (j.is_null()) return std::nullopt;
    return j.get<uint32_t>();
}

json portJson(const RaggedBuildPlan::Port& port) {
    return json{{"name", port.name},
                {"data_type", port.dataType},
                {"dims", port.dims},
                {"partition", port.partition.has_value() ? json(port.partition.value()) : json(nullptr)}};
}

RaggedBuildPlan::Port portFromJson(const json& j) {
    return RaggedBuildPlan::Port{j.at("name").get<std::string>(),
                                 j.at("data_type").get<DataType>(),
                                 j.at("dims").get<std::vector<uint64_t>>(),
                                 optionalIndex(j.at("partition"))};
}

}  // namespace

const RaggedExpression& RaggedBuildInputs::ragged(const std::string& name) const {
    const auto found = raggedInputs.find(name);
    if (found != raggedInputs.end()) return found->second;
    if (denseInputs.contains(name))
        throw std::invalid_argument(std::string(kWho) + "input '" + name + "' is dense; read it with input().");
    throw std::invalid_argument(std::string(kWho) + "there is no ragged input named '" + name + "'.");
}

Expression RaggedBuildInputs::input(const std::string& name) const {
    const auto found = denseInputs.find(name);
    if (found != denseInputs.end()) return found->second;
    if (raggedInputs.contains(name))
        throw std::invalid_argument(std::string(kWho) + "input '" + name + "' is ragged; read it with ragged().");
    throw std::invalid_argument(std::string(kWho) + "there is no dense input or parameter named '" + name + "'.");
}

DataType RaggedBuildInputs::inputDataType(const std::string& name) const {
    const auto found = denseDataTypes.find(name);
    if (found != denseDataTypes.end()) return found->second;
    (void)input(name);
    throw std::logic_error(std::string(kWho) + "no dtype recorded for '" + name + "'.");
}

void RaggedBuildPlan::validate() const {
    std::set<std::string> names;
    for (const Partition& partition : partitions) {
        if (partition.portName.empty() || partition.maxValuesPerRow == 0 ||
            !ThorImplementation::RowPartitionDescriptor::isValidOffsetsDataType(partition.offsetsDataType))
            throw std::invalid_argument(std::string(kWho) + "a row partition needs a port name, M > 0 and uint32/uint64 offsets.");
        if (!names.insert(partition.portName).second)
            throw std::invalid_argument(std::string(kWho) + "duplicate input name '" + partition.portName + "'.");
    }
    std::vector<bool> used(partitions.size(), false);
    bool anyRagged = false;
    for (const Port& input : inputs) {
        if (input.name.empty() || !names.insert(input.name).second)
            throw std::invalid_argument(std::string(kWho) + "input names must be distinct and non-empty ('" + input.name + "').");
        if (input.name.starts_with("__"))
            throw std::invalid_argument(std::string(kWho) + "input name '" + input.name + "' uses the reserved prefix __.");
        if (!input.partition.has_value()) continue;
        anyRagged = true;
        if (input.partition.value() >= partitions.size())
            throw std::invalid_argument(std::string(kWho) + "input '" + input.name + "' names a missing row partition.");
        used[input.partition.value()] = true;
        if (input.dims.empty() || input.dims.front() != partitions[input.partition.value()].maxValuesPerRow)
            throw std::invalid_argument(std::string(kWho) + "ragged input '" + input.name +
                                        "' must be [M, ...] with its row partition's M.");
    }
    if (!anyRagged) throw std::invalid_argument(std::string(kWho) + "needs at least one ragged input.");
    if (std::find(used.begin(), used.end(), false) != used.end())
        throw std::invalid_argument(std::string(kWho) + "every row partition must carry an input.");
}

std::vector<std::string> RaggedBuildPlan::physicalInputNames() const {
    std::vector<std::string> names;
    for (const Port& input : inputs) names.push_back(input.name);
    for (const Partition& partition : partitions) names.push_back(partition.portName);
    return names;
}

std::vector<std::string> RaggedBuildPlan::outputNames() const {
    std::vector<std::string> names;
    for (const Port& output : outputs) names.push_back(output.name);
    return names;
}

RaggedBuildPlan RaggedBuildPlan::analyze(const RaggedBuildFn& build,
                                         std::vector<Port> inputs,
                                         std::vector<Partition> partitions,
                                         const ParameterProbe& parameterProbe) {
    if (!build) throw std::invalid_argument(std::string(kWho) + "requires a build function.");
    RaggedBuildPlan plan;
    plan.inputs = std::move(inputs);
    plan.partitions = std::move(partitions);
    plan.validate();

    struct Probe {
        json graph;
        std::vector<Port> outputs;
    };
    auto probe = [&](uint64_t batch) -> Probe {
        std::vector<Expression> offsets;
        for (const Partition& partition : plan.partitions)
            offsets.push_back(Expression::input(partition.portName, std::nullopt, partition.offsetsDataType));

        RaggedBuildInputs context;
        PhysicalTensorMap fakeInputs;
        for (const Port& input : plan.inputs) {
            if (input.partition.has_value()) {
                const Partition& partition = plan.partitions[input.partition.value()];
                const uint64_t capacity = checkedMul(batch, partition.maxValuesPerRow, "B * M");
                const std::vector<uint64_t> trailing(input.dims.begin() + 1, input.dims.end());
                context.raggedInputs.emplace(
                    input.name,
                    RaggedExpression(Expression::input(input.name, std::nullopt, input.dataType),
                                     offsets[input.partition.value()],
                                     RaggedTensorDescriptor(input.dataType,
                                                            trailing,
                                                            batch,
                                                            capacity,
                                                            partition.maxValuesPerRow,
                                                            partition.offsetsDataType)));
                std::vector<uint64_t> physical = input.dims;
                physical.front() = capacity;
                fakeInputs.emplace(input.name, cpuTensor(input.dataType, physical));
            } else {
                context.denseInputs.emplace(input.name, Expression::input(input.name));
                context.denseDataTypes.emplace(input.name, input.dataType);
                std::vector<uint64_t> physical{batch};
                physical.insert(physical.end(), input.dims.begin(), input.dims.end());
                fakeInputs.emplace(input.name, cpuTensor(input.dataType, physical));
            }
        }
        for (const Partition& partition : plan.partitions)
            fakeInputs.emplace(partition.portName, cpuTensor(partition.offsetsDataType, {batch + 1}));
        if (parameterProbe) {
            const PhysicalTensorMap featureInputs = fakeInputs;
            parameterProbe(fakeInputs);
            for (const auto& [name, tensor] : fakeInputs) {
                if (featureInputs.contains(name)) continue;
                context.denseInputs.emplace(name, Expression::input(name));
                context.denseDataTypes.emplace(name, tensor.getDataType());
                context.parameterNames.insert(name);
            }
        }

        const RaggedBuildOutputs built = build(context);
        if (built.empty()) throw std::invalid_argument(std::string(kWho) + "the build returned no outputs.");

        Probe result;
        std::vector<std::pair<std::string, Expression>> named;
        for (const auto& [name, output] : built) {
            if (name.empty() || name.starts_with("__"))
                throw std::invalid_argument(std::string(kWho) + "output name '" + name + "' is empty or reserved.");
            Port port{name, DataType::FP32, {}, std::nullopt};
            if (const auto* ragged = std::get_if<RaggedExpression>(&output)) {
                if (!ragged->isInitialized())
                    throw std::invalid_argument(std::string(kWho) + "output '" + name + "' is an uninitialized RaggedExpression.");
                for (uint32_t p = 0; p < offsets.size() && !port.partition.has_value(); ++p) {
                    if (ragged->getOffsets().isSameLogicalNode(offsets[p])) port.partition = p;
                }
                if (!port.partition.has_value())
                    throw std::invalid_argument(std::string(kWho) + "ragged output '" + name +
                                                "' is not on the row partition of any input.");
                const Partition& partition = plan.partitions[port.partition.value()];
                if (ragged->getBatchSize() != batch || !ragged->hasMaxValuesPerRow() ||
                    ragged->getMaxValuesPerRow() != partition.maxValuesPerRow ||
                    ragged->getMaxTotalValues() != batch * partition.maxValuesPerRow)
                    throw std::invalid_argument(std::string(kWho) + "ragged output '" + name +
                                                "' must keep its row partition's batch and M.");
                named.emplace_back(name, ragged->getValues());
            } else {
                named.emplace_back(name, std::get<Expression>(output));
            }
            result.outputs.push_back(std::move(port));
        }

        const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Expression::outputs(named));
        if (definition.hasCudaKernelExpressions())
            throw std::invalid_argument(std::string(kWho) + "CUDA-kernel expressions are not supported in a ragged build.");
        const ThorImplementation::FusedEquation equation = ThorImplementation::FusedEquation::compile(definition.outputs, 0);
        const auto shapes = equation.getOutputShapes(fakeInputs);
        const auto dataTypes = equation.getOutputDataTypes(fakeInputs);
        for (Port& port : result.outputs) {
            const auto shape = shapes.find(port.name);
            const auto dataType = dataTypes.find(port.name);
            if (shape == shapes.end() || dataType == dataTypes.end())
                throw std::runtime_error(std::string(kWho) + "could not infer output '" + port.name + "'.");
            const uint64_t leading = port.partition.has_value()
                                         ? batch * plan.partitions[port.partition.value()].maxValuesPerRow
                                         : batch;
            if (shape->second.empty() || shape->second.front() != leading)
                throw std::invalid_argument(std::string(kWho) + "output '" + port.name + "' must lead with " +
                                            (port.partition.has_value() ? "its partition's B * M rows." : "the batch."));
            port.dataType = dataType->second;
            port.dims = shape->second;
            if (port.partition.has_value())
                port.dims.front() = plan.partitions[port.partition.value()].maxValuesPerRow;
            else
                port.dims.erase(port.dims.begin());
        }
        result.graph = withoutHash(definition.architectureJson());
        return result;
    };

    std::vector<Probe> probes;
    for (uint64_t batch : kProbeBatches) probes.push_back(probe(batch));
    for (size_t i = 1; i < probes.size(); ++i) {
        if (probes[i].outputs.size() != probes[0].outputs.size())
            throw std::invalid_argument(std::string(kWho) + "the build's outputs change with the batch size.");
        for (size_t o = 0; o < probes[0].outputs.size(); ++o) {
            const Port& a = probes[0].outputs[o];
            const Port& b = probes[i].outputs[o];
            if (a.name != b.name || a.dataType != b.dataType || a.dims != b.dims || a.partition != b.partition)
                throw std::invalid_argument(std::string(kWho) + "output '" + a.name + "' changes with the batch size.");
        }
    }
    plan.outputs = probes[0].outputs;

    json unit = probes[0].graph;
    generalize(unit, probes[0].graph, probes[1].graph, probes[2].graph, "", plan.batchScaledFields);
    ExpressionDefinition perRow = ExpressionDefinition::fromGeneratedJson(unit);
    perRow.validate();
    plan.perRowDefinition = perRow.architectureJson();

    for (size_t i = 0; i < probes.size(); ++i) {
        if (withoutHash(plan.forBatch(kProbeBatches[i]).architectureJson()) != probes[i].graph)
            throw std::logic_error(std::string(kWho) + "the batch-scaled expression does not reproduce its probe at B=" +
                                   std::to_string(kProbeBatches[i]) + ".");
    }
    return plan;
}

ExpressionDefinition RaggedBuildPlan::forBatch(uint64_t batchSize) const {
    if (batchSize == 0) throw std::invalid_argument(std::string(kWho) + "B must be positive.");
    json graph = withoutHash(perRowDefinition);
    for (const std::string& field : batchScaledFields) {
        json& value = graph.at(json::json_pointer(field));
        if (value.is_number_unsigned())
            value = checkedMul(value.get<uint64_t>(), batchSize, "a batch-scaled field");
        else if (value.is_number_integer() && value.get<int64_t>() > 0)
            value = static_cast<int64_t>(checkedMul(static_cast<uint64_t>(value.get<int64_t>()), batchSize, "a batch-scaled field"));
        else
            throw std::invalid_argument(std::string(kWho) + "batch-scaled field " + field + " is not a positive integer.");
    }
    return ExpressionDefinition::fromGeneratedJson(graph);
}

ThorImplementation::DynamicExpression RaggedBuildPlan::dynamicExpression(const std::vector<std::string>& parameterNames) const {
    std::vector<std::string> expectedInputs = physicalInputNames();
    expectedInputs.insert(expectedInputs.end(), parameterNames.begin(), parameterNames.end());
    auto plan = std::make_shared<const RaggedBuildPlan>(*this);
    auto cache = std::make_shared<std::pair<std::mutex, std::map<uint64_t, std::shared_ptr<const ExpressionDefinition>>>>();
    using TensorMap = ThorImplementation::DynamicExpression::TensorMap;
    return ThorImplementation::DynamicExpression(
        expectedInputs,
        outputNames(),
        [plan, cache](const TensorMap& tensors, const TensorMap& outputs, Stream& stream) {
            const std::vector<uint64_t>& offsetsDims = tensors.at(plan->partitions.front().portName).getDimensions();
            if (offsetsDims.size() != 1 || offsetsDims.front() < 2)
                throw std::runtime_error(std::string(kWho) + "row-partition offsets must be [B + 1] with B > 0.");
            const uint64_t batch = offsetsDims.front() - 1;
            for (const Partition& partition : plan->partitions) {
                if (tensors.at(partition.portName).getDimensions() != std::vector<uint64_t>{batch + 1})
                    throw std::runtime_error(std::string(kWho) + "its row partitions disagree on B.");
            }
            std::shared_ptr<const ExpressionDefinition> definition;
            {
                std::lock_guard<std::mutex> lock(cache->first);
                auto& cached = cache->second[batch];
                if (cached == nullptr) cached = std::make_shared<const ExpressionDefinition>(plan->forBatch(batch));
                definition = cached;
            }
            return ThorImplementation::DynamicExpressionBuild{
                .equation = std::make_shared<ThorImplementation::FusedEquation>(ThorImplementation::FusedEquation::compile(
                    ThorImplementation::sinkReshapesInUserExpression(definition->outputs, tensors), stream.getGpuNum())),
                .stamp_inputs = tensors,
                .tensor_scalar_inputs = {},
                .preallocated_outputs = outputs,
                .requested_output_shapes = {},
                .pre_forward_hook = {},
                .serialized_definition = definition,
            };
        });
}

json RaggedBuildPlan::architectureJson() const {
    json j;
    j["version"] = "1.0.0";
    j["inputs"] = json::array();
    for (const Port& input : inputs) j["inputs"].push_back(portJson(input));
    j["partitions"] = json::array();
    for (const Partition& partition : partitions)
        j["partitions"].push_back(json{{"port_name", partition.portName},
                                       {"offsets_data_type", partition.offsetsDataType},
                                       {"max_values_per_row", partition.maxValuesPerRow}});
    j["outputs"] = json::array();
    for (const Port& output : outputs) j["outputs"].push_back(portJson(output));
    j["per_row_expression"] = perRowDefinition;
    j["batch_scaled_fields"] = batchScaledFields;
    return j;
}

RaggedBuildPlan RaggedBuildPlan::deserialize(const json& j,
                                             bool allowUnsafeLoadedCudaSource,
                                             const std::string& trustedPublicKey,
                                             const std::string& trustedSourceDecryptionKey) {
    if (j.at("version").get<std::string>() != "1.0.0")
        throw std::runtime_error(std::string(kWho) + "unsupported saved plan version " + j.at("version").get<std::string>() + ".");
    RaggedBuildPlan plan;
    for (const json& input : j.at("inputs")) plan.inputs.push_back(portFromJson(input));
    for (const json& partition : j.at("partitions"))
        plan.partitions.push_back(Partition{partition.at("port_name").get<std::string>(),
                                            partition.at("offsets_data_type").get<DataType>(),
                                            partition.at("max_values_per_row").get<uint64_t>()});
    for (const json& output : j.at("outputs")) plan.outputs.push_back(portFromJson(output));
    plan.validate();
    for (const Port& output : plan.outputs) {
        if (output.partition.has_value() &&
            (output.partition.value() >= plan.partitions.size() || output.dims.empty() ||
             output.dims.front() != plan.partitions[output.partition.value()].maxValuesPerRow))
            throw std::runtime_error(std::string(kWho) + "saved output '" + output.name + "' does not fit its row partition.");
    }
    // The saved graph's hash is checked here; the per-B graphs are built from the checked one.
    const ExpressionDefinition perRow = ExpressionDefinition::deserialize(
        j.at("per_row_expression"), allowUnsafeLoadedCudaSource, trustedPublicKey, trustedSourceDecryptionKey);
    if (perRow.hasCudaKernelExpressions())
        throw std::runtime_error(std::string(kWho) + "CUDA-kernel expressions are not supported in a ragged build.");
    plan.perRowDefinition = perRow.architectureJson();
    plan.batchScaledFields = j.at("batch_scaled_fields").get<std::vector<std::string>>();
    for (const std::string& field : plan.batchScaledFields) {
        if (!plan.perRowDefinition.contains(json::json_pointer(field)))
            throw std::runtime_error(std::string(kWho) + "saved batch-scaled field " + field + " is not in its expression.");
    }
    (void)plan.forBatch(1);
    return plan;
}

}  // namespace Thor
