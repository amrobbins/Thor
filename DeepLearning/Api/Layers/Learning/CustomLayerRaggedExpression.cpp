// CustomLayer's ragged-expression form: CustomLayer(RaggedBuildFn, ...). The build is analyzed into a RaggedBuildPlan;
// the layer's physical inputs are the feature inputs (ragged ones packed [B * M, ...]) and one offsets port per row
// partition, and a ragged output is declared packed on its partition (as Attention declares its own).
#include "DeepLearning/Api/Layers/Learning/CustomLayer.h"

#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <algorithm>
#include <stdexcept>

using json = nlohmann::json;
using PhysicalTensor = ThorImplementation::Tensor;
using PhysicalTensorMap = std::unordered_map<std::string, PhysicalTensor>;

namespace Thor {

namespace {

constexpr const char* kWho = "Ragged CustomLayer: ";
// A row partition's offsets port: "<its first input>.row_partition". Physical ports may not use the reserved __
// prefix; a user input of the same name is refused as a duplicate.
constexpr const char* kPartitionPortSuffix = ".row_partition";

struct InputGrouping {
    std::vector<RaggedBuildPlan::Port> inputs;
    std::vector<RaggedBuildPlan::Partition> partitions;
};

// The inputs sorted by name; the ragged ones grouped by row partition, each partition named after its first input.
InputGrouping groupInputs(const CustomLayer::MixedTensorMap& interface) {
    std::vector<std::string> names;
    for (const auto& [name, input] : interface) {
        (void)input;
        names.push_back(name);
    }
    std::sort(names.begin(), names.end());

    InputGrouping grouping;
    std::vector<RaggedTensor> leaders;
    for (const std::string& name : names) {
        const auto& input = interface.at(name);
        if (const auto* ragged = std::get_if<RaggedTensor>(&input)) {
            if (!ragged->isInitialized() || !ragged->hasMaxValuesPerRow() || ragged->getValuesDimensions().empty() ||
                ragged->getValuesDimensions().front() != ragged->getMaxValuesPerRow() ||
                ragged->getOffsetsDimensions() != std::vector<uint64_t>{1}) {
                throw std::invalid_argument(std::string(kWho) + "ragged input '" + name +
                                            "' needs logical values [M, ...] and a [1] row-partition token.");
            }
            std::optional<uint32_t> partition;
            for (uint32_t p = 0; p < leaders.size() && !partition.has_value(); ++p) {
                if (leaders[p].sharesPartitionWith(*ragged)) partition = p;
            }
            if (!partition.has_value()) {
                partition = static_cast<uint32_t>(leaders.size());
                leaders.push_back(*ragged);
                grouping.partitions.push_back(RaggedBuildPlan::Partition{
                    name + kPartitionPortSuffix, ragged->getOffsetsDataType(), ragged->getMaxValuesPerRow()});
            } else if (grouping.partitions[partition.value()].maxValuesPerRow != ragged->getMaxValuesPerRow()) {
                throw std::invalid_argument(std::string(kWho) + "ragged inputs on one row partition must share M; '" + name +
                                            "' differs.");
            }
            grouping.inputs.push_back(
                RaggedBuildPlan::Port{name, ragged->getValuesDataType(), ragged->getValuesDimensions(), partition});
        } else {
            const Tensor& dense = std::get<Tensor>(input);
            if (!dense.isInitialized())
                throw std::invalid_argument(std::string(kWho) + "input '" + name + "' is uninitialized.");
            grouping.inputs.push_back(RaggedBuildPlan::Port{name, dense.getDataType(), dense.getDimensions(), std::nullopt});
        }
    }
    return grouping;
}

bool samePorts(const std::vector<RaggedBuildPlan::Port>& a, const std::vector<RaggedBuildPlan::Port>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].name != b[i].name || a[i].dataType != b[i].dataType || a[i].dims != b[i].dims || a[i].partition != b[i].partition)
            return false;
    }
    return true;
}

bool samePartitions(const std::vector<RaggedBuildPlan::Partition>& a, const std::vector<RaggedBuildPlan::Partition>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].portName != b[i].portName || a[i].offsetsDataType != b[i].offsetsDataType ||
            a[i].maxValuesPerRow != b[i].maxValuesPerRow)
            return false;
    }
    return true;
}

// The input on each row partition the partition is named after (its first, by name), in one application.
const RaggedTensor& partitionLeader(const RaggedBuildPlan& plan, const CustomLayer::MixedTensorMap& interface, uint32_t partition) {
    for (const RaggedBuildPlan::Port& input : plan.getInputs()) {
        if (input.partition == partition) return std::get<RaggedTensor>(interface.at(input.name));
    }
    throw std::logic_error(std::string(kWho) + "a row partition carries no input.");
}

uint32_t portIndex(const std::vector<std::string>& names, const std::string& name) {
    const auto found = std::find(names.begin(), names.end(), name);
    if (found == names.end()) throw std::logic_error(std::string(kWho) + "missing physical port '" + name + "'.");
    return static_cast<uint32_t>(std::distance(names.begin(), found));
}

}  // namespace

CustomLayer::CustomLayer(RaggedBuildFn build,
                         const std::vector<MixedTensorMap>& inputInterfaces,
                         std::vector<std::shared_ptr<ParameterSpecification>> parameters)
    : CustomLayer(planRaggedExpression(build, inputInterfaces, parameters), inputInterfaces, parameters, {}) {}

CustomLayer::CustomLayer(RaggedBuildPlan plan,
                         const std::vector<MixedTensorMap>& inputInterfaces,
                         std::vector<std::shared_ptr<ParameterSpecification>> parameters,
                         std::vector<TensorMap> outputInterfaces)
    : CustomLayer(plan.dynamicExpression(parameterNames(parameters)),
                  plan.physicalInputNames(),
                  plan.outputNames(),
                  raggedExpressionPhysicalInterfaces(plan, inputInterfaces),
                  raggedExpressionOutputInterfaces(plan, inputInterfaces.size(), std::move(outputInterfaces)),
                  parameters,
                  SerializationContract::LAYER_PROVIDES_OWN_ARCHITECTURE,
                  false,
                  false,
                  raggedExpressionPackedInputNames(plan),
                  raggedExpressionPackedOutputNames(plan)) {
    raggedExpressionInputInterfaces = inputInterfaces;
    raggedOutputInterfaces.clear();
    for (size_t application = 0; application < inputInterfaces.size(); ++application) {
        RaggedTensorMap raggedOutputs;
        for (const RaggedBuildPlan::Port& output : plan.getOutputs()) {
            if (!output.partition.has_value()) continue;
            raggedOutputs.emplace(output.name,
                                  partitionLeader(plan, inputInterfaces[application], output.partition.value())
                                      .withValues(this->outputInterfaces[application].at(output.name)));
        }
        raggedOutputInterfaces.push_back(std::move(raggedOutputs));
    }
    raggedBuildPlan = std::move(plan);
}

std::vector<std::string> CustomLayer::parameterNames(const std::vector<std::shared_ptr<ParameterSpecification>>& parameters) {
    std::vector<std::string> names;
    for (const auto& parameter : parameters) {
        if (parameter == nullptr) throw std::invalid_argument(std::string(kWho) + "a parameter is null.");
        names.push_back(parameter->getName());
    }
    return names;
}

RaggedBuildPlan CustomLayer::planRaggedExpression(const RaggedBuildFn& build,
                                                  const std::vector<MixedTensorMap>& inputInterfaces,
                                                  const std::vector<std::shared_ptr<ParameterSpecification>>& parameters) {
    if (inputInterfaces.empty()) throw std::invalid_argument(std::string(kWho) + "requires at least one input interface.");
    InputGrouping grouping = groupInputs(inputInterfaces.front());
    const std::vector<std::string> names = parameterNames(parameters);
    RaggedBuildPlan::ParameterProbe parameterProbe = [&parameters](PhysicalTensorMap& inputs) {
        const ThorImplementation::PhysicalParameter::StorageContext storageContext(inputs);
        for (const auto& parameter : parameters) {
            std::shared_ptr<ThorImplementation::PhysicalParameter> physical = parameter->stamp();
            physical->compileStorage(storageContext);
            const std::optional<PhysicalTensor> storage = physical->getStorage();
            if (!storage.has_value())
                throw std::runtime_error(std::string(kWho) + "could not infer parameter '" + parameter->getName() + "'.");
            if (!inputs.emplace(parameter->getName(), storage.value()).second)
                throw std::invalid_argument(std::string(kWho) + "parameter '" + parameter->getName() +
                                            "' has the name of an input.");
        }
    };
    return RaggedBuildPlan::analyze(build, std::move(grouping.inputs), std::move(grouping.partitions), parameterProbe);
}

std::vector<CustomLayer::TensorMap> CustomLayer::raggedExpressionPhysicalInterfaces(
    const RaggedBuildPlan& plan, const std::vector<MixedTensorMap>& inputInterfaces) {
    if (inputInterfaces.empty()) throw std::invalid_argument(std::string(kWho) + "requires at least one input interface.");
    std::vector<TensorMap> physical;
    for (size_t application = 0; application < inputInterfaces.size(); ++application) {
        const MixedTensorMap& interface = inputInterfaces[application];
        const InputGrouping grouping = groupInputs(interface);
        if (!samePorts(grouping.inputs, plan.getInputs()) || !samePartitions(grouping.partitions, plan.getPartitions()))
            throw std::invalid_argument(std::string(kWho) + "application " + std::to_string(application) +
                                        " does not match the layer's inputs: names, shapes, dtypes and which inputs "
                                        "share a row partition must agree.");
        TensorMap tensors;
        for (const RaggedBuildPlan::Port& input : plan.getInputs()) {
            const auto& value = interface.at(input.name);
            tensors.emplace(input.name,
                            input.partition.has_value() ? std::get<RaggedTensor>(value).getValues() : std::get<Tensor>(value));
        }
        for (uint32_t p = 0; p < plan.getPartitions().size(); ++p)
            tensors.emplace(plan.getPartitions()[p].portName, partitionLeader(plan, interface, p).getRowPartitionToken());
        physical.push_back(std::move(tensors));
    }
    return physical;
}

std::vector<CustomLayer::TensorMap> CustomLayer::raggedExpressionOutputInterfaces(const RaggedBuildPlan& plan,
                                                                                  size_t applications,
                                                                                  std::vector<TensorMap> outputInterfaces) {
    if (outputInterfaces.empty()) {
        for (size_t application = 0; application < applications; ++application) {
            TensorMap outputs;
            for (const RaggedBuildPlan::Port& output : plan.getOutputs())
                outputs.emplace(output.name, Tensor(output.dataType, output.dims));
            outputInterfaces.push_back(std::move(outputs));
        }
        return outputInterfaces;
    }
    if (outputInterfaces.size() != applications)
        throw std::invalid_argument(std::string(kWho) + "needs one output interface per application.");
    for (const TensorMap& outputs : outputInterfaces) {
        if (outputs.size() != plan.getOutputs().size())
            throw std::invalid_argument(std::string(kWho) + "an output interface does not match the build's outputs.");
        for (const RaggedBuildPlan::Port& output : plan.getOutputs()) {
            const auto found = outputs.find(output.name);
            if (found == outputs.end() || found->second.getDataType() != output.dataType ||
                found->second.getDimensions() != output.dims)
                throw std::invalid_argument(std::string(kWho) + "output '" + output.name + "' does not match the build.");
        }
    }
    return outputInterfaces;
}

std::set<std::string> CustomLayer::raggedExpressionPackedInputNames(const RaggedBuildPlan& plan) {
    std::set<std::string> names;
    for (const RaggedBuildPlan::Port& input : plan.getInputs()) {
        if (input.partition.has_value()) names.insert(input.name);
    }
    for (const RaggedBuildPlan::Partition& partition : plan.getPartitions()) names.insert(partition.portName);
    return names;
}

std::set<std::string> CustomLayer::raggedExpressionPackedOutputNames(const RaggedBuildPlan& plan) {
    std::set<std::string> names;
    for (const RaggedBuildPlan::Port& output : plan.getOutputs()) {
        if (output.partition.has_value()) names.insert(output.name);
    }
    return names;
}

void CustomLayer::declareRaggedExpressionGeometry(
    std::vector<ThorImplementation::CustomLayer::DeclaredOutputDescriptor>& declared) const {
    THOR_THROW_IF_FALSE(raggedBuildPlan.has_value());
    const RaggedBuildPlan& plan = raggedBuildPlan.value();
    THOR_THROW_IF_FALSE(declared.size() == outputNames.size());
    std::vector<ThorImplementation::CustomLayer::PackedRaggedInputGeometry> raggedInputs;
    for (const RaggedBuildPlan::Port& input : plan.getInputs()) {
        if (!input.partition.has_value()) continue;
        const RaggedBuildPlan::Partition& partition = plan.getPartitions()[input.partition.value()];
        raggedInputs.push_back({portIndex(inputNames, input.name), portIndex(inputNames, partition.portName), partition.maxValuesPerRow});
    }
    for (uint32_t o = 0; o < outputNames.size(); ++o) {
        const RaggedBuildPlan::Port& output = plan.getOutputs()[o];
        THOR_THROW_IF_FALSE(output.name == outputNames[o]);
        if (!output.partition.has_value()) continue;
        const RaggedBuildPlan::Partition& partition = plan.getPartitions()[output.partition.value()];
        ThorImplementation::CustomLayer::PackedRaggedOutputGeometry geometry;
        geometry.offsetsPort = portIndex(inputNames, partition.portName);
        geometry.maxValuesPerRow = partition.maxValuesPerRow;
        geometry.raggedInputs = raggedInputs;
        declared[o].dimensionsIncludeBatch = false;
        declared[o].packedRaggedByPartition = std::move(geometry);
    }
}

void CustomLayer::declareRaggedExpressionPackedInputs(ThorImplementation::CustomLayer& physical) const {
    THOR_THROW_IF_FALSE(raggedBuildPlan.has_value());
    std::vector<ThorImplementation::PackedRowsInputPort> ports;
    for (const RaggedBuildPlan::Port& input : raggedBuildPlan->getInputs()) {
        if (!input.partition.has_value()) continue;
        ports.push_back(ThorImplementation::PackedRowsInputPort{
            portIndex(inputNames, input.name),
            portIndex(inputNames, raggedBuildPlan->getPartitions()[input.partition.value()].portName),
            0});
    }
    physical.declarePackedRowsInputs(ports);
}

bool CustomLayer::isRaggedExpressionPartitionToken(const Tensor& tensor) const {
    for (const MixedTensorMap& interface : raggedExpressionInputInterfaces) {
        for (const auto& [name, input] : interface) {
            (void)name;
            const auto* ragged = std::get_if<RaggedTensor>(&input);
            if (ragged != nullptr && ragged->getRowPartitionToken() == tensor) return true;
        }
    }
    return false;
}

json CustomLayer::raggedExpressionArchitectureJson() const {
    THOR_THROW_IF_FALSE(raggedBuildPlan.has_value());
    json j;
    j["factory"] = Layer::Factory::Learning.value();
    j["version"] = "1.0.0";
    j["layer_type"] = "custom_layer";
    j["input_names"] = inputNames;
    j["output_names"] = outputNames;
    j["uses_batch_validity"] = false;
    j["requires_full_batch"] = false;
    j["input_interfaces"] = json::array();
    for (const TensorMap& inputInterface : inputInterfaces) {
        json interfaceJson;
        for (const std::string& name : inputNames) interfaceJson[name] = inputInterface.at(name).architectureJson();
        j["input_interfaces"].push_back(std::move(interfaceJson));
    }
    j["output_interfaces"] = json::array();
    for (const TensorMap& outputInterface : outputInterfaces) {
        json interfaceJson;
        for (const std::string& name : outputNames) interfaceJson[name] = outputInterface.at(name).architectureJson();
        j["output_interfaces"].push_back(std::move(interfaceJson));
    }
    j["parameters"] = json::object();
    for (const auto& parameter : parameters) {
        if (parameter != nullptr) j["parameters"][parameter->getName()] = parameter->architectureJson();
    }
    j["ragged_expression"] = raggedBuildPlan->architectureJson();
    return j;
}

void CustomLayer::deserializeRaggedExpression(std::shared_ptr<thor_file::TarReader>& archiveReader,
                                              const json& j,
                                              Network* network) {
    THOR_THROW_IF_FALSE(network != nullptr);
    RaggedBuildPlan plan = RaggedBuildPlan::deserialize(j.at("ragged_expression"),
                                                        network->allowUnsafeLoadedCudaKernelSourceCompilation(),
                                                        network->trustedLoadedCudaKernelPublicKey(),
                                                        network->trustedLoadedCudaKernelSourceDecryptionKey());
    if (j.at("input_names").get<std::vector<std::string>>() != plan.physicalInputNames() ||
        j.at("output_names").get<std::vector<std::string>>() != plan.outputNames())
        throw std::runtime_error(std::string(kWho) + "saved port names disagree with its saved plan.");

    std::vector<MixedTensorMap> inputInterfaces;
    for (const json& interfaceJson : j.at("input_interfaces")) {
        auto tensor = [&](const std::string& name) {
            return network->getApiTensorByOriginalId(interfaceJson.at(name).at("id").get<uint64_t>());
        };
        MixedTensorMap interface;
        for (const RaggedBuildPlan::Port& input : plan.getInputs()) {
            if (input.partition.has_value()) {
                const RaggedBuildPlan::Partition& partition = plan.getPartitions()[input.partition.value()];
                interface.emplace(input.name,
                                  RaggedTensor::logical(tensor(input.name), tensor(partition.portName), partition.maxValuesPerRow));
            } else {
                interface.emplace(input.name, tensor(input.name));
            }
        }
        inputInterfaces.push_back(std::move(interface));
    }

    std::vector<TensorMap> outputInterfaces;
    for (const json& interfaceJson : j.at("output_interfaces")) {
        TensorMap outputs;
        for (const std::string& name : plan.outputNames()) outputs.emplace(name, Tensor::deserialize(interfaceJson.at(name)));
        outputInterfaces.push_back(std::move(outputs));
    }

    const json& parametersJson = j.at("parameters");
    if (!parametersJson.is_object())
        throw std::runtime_error(std::string(kWho) + "parameters must be an object keyed by parameter name.");
    std::vector<std::shared_ptr<ParameterSpecification>> parameters;
    for (auto it = parametersJson.begin(); it != parametersJson.end(); ++it)
        parameters.push_back(
            std::make_shared<ParameterSpecification>(ParameterSpecification::deserialize(it.value(), archiveReader)));

    CustomLayer customLayer(std::move(plan), inputInterfaces, std::move(parameters), std::move(outputInterfaces));
    customLayer.initialized = true;
    customLayer.addToNetwork(network);
}

}  // namespace Thor
