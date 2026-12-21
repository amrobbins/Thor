// StampedEinsumOperandBackward, the per-operand einsum backward that EinsumLayer stamps (and the Expression einsum's
// backward stage will): every operand's gradient against a brute-force host gradient, without a leading batch axis
// (the equation describes the tensors as they are, as Expression::einsum's will) and with one (the layer's implicit
// batch axis). The equations cover each piece of the plan: a plain contraction, repeated labels (diagonal scatter),
// labels only one operand holds (broadcast restoration), singleton broadcasting (keep-axis sums), three operands, and
// an outer product. Values are multiples of 1/8, so FP32 sums are exact.

#include "Utilities/TensorOperations/Einsum/EinsumBackwardPlanner.h"
#include "Utilities/TensorOperations/Einsum/EinsumOperandBackward.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

bool haveGpu() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

uint64_t elementCount(const std::vector<uint64_t>& dims) {
    uint64_t count = 1;
    for (uint64_t d : dims) count *= d;
    return count;
}

std::vector<float> randomValues(uint64_t count, std::mt19937& rng) {
    std::uniform_int_distribution<int> distribution(-8, 8);
    std::vector<float> values(count);
    for (float& value : values) value = static_cast<float>(distribution(rng)) * 0.125f;
    return values;
}

Tensor gpuTensor(const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
    std::copy(values.begin(), values.end(), cpu.getMemPtr<float>());
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
    gpu.copyFromAsync(cpu, stream);
    return gpu;
}

std::vector<float> hostValues(const Tensor& gpu, Stream& stream) {
    Tensor cpu(cpuPlacement, gpu.getDescriptor());
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    return std::vector<float>(cpu.getMemPtr<float>(), cpu.getMemPtr<float>() + cpu.getTotalNumElements());
}

struct Equation {
    std::vector<std::string> inputs;
    std::string output;
};

Equation split(const std::string& equation) {
    Equation result;
    const size_t arrow = equation.find("->");
    std::string lhs = equation.substr(0, arrow);
    result.output = equation.substr(arrow + 2);
    size_t start = 0;
    while (true) {
        const size_t comma = lhs.find(',', start);
        result.inputs.push_back(lhs.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return result;
}

uint64_t flatIndex(const std::string& labels, const std::vector<uint64_t>& dims, const std::map<char, uint64_t>& at) {
    uint64_t index = 0;
    for (size_t axis = 0; axis < labels.size(); ++axis) {
        const uint64_t value = dims[axis] == 1 ? 0 : at.at(labels[axis]);  // a singleton broadcasts
        index = index * dims[axis] + value;
    }
    return index;
}

// d(sum(dOut * einsum(operands))) / d(operands[target]), by visiting every assignment of the labels.
std::vector<float> referenceGradient(const std::string& equation,
                                     const std::vector<std::vector<uint64_t>>& dims,
                                     const std::vector<std::vector<float>>& operands,
                                     const std::vector<uint64_t>& outputDims,
                                     const std::vector<float>& dOut,
                                     size_t target) {
    const Equation parsed = split(equation);
    std::map<char, uint64_t> extent;
    for (size_t o = 0; o < parsed.inputs.size(); ++o) {
        for (size_t axis = 0; axis < parsed.inputs[o].size(); ++axis) {
            uint64_t& e = extent[parsed.inputs[o][axis]];
            e = std::max(e, dims[o][axis]);
        }
    }
    std::vector<char> labels;
    for (const auto& [label, e] : extent) labels.push_back(label);

    std::vector<float> gradient(elementCount(dims[target]), 0.0f);
    std::map<char, uint64_t> at;
    for (char label : labels) at[label] = 0;
    while (true) {
        float term = dOut[flatIndex(parsed.output, outputDims, at)];
        for (size_t o = 0; o < operands.size(); ++o) {
            if (o != target) term *= operands[o][flatIndex(parsed.inputs[o], dims[o], at)];
        }
        // A repeated label writes the diagonal only; a singleton axis receives the sum over the label's extent.
        gradient[flatIndex(parsed.inputs[target], dims[target], at)] += term;

        size_t position = 0;
        while (position < labels.size()) {
            uint64_t& value = at[labels[position]];
            if (++value < extent[labels[position]]) break;
            value = 0;
            ++position;
        }
        if (position == labels.size()) break;
    }
    return gradient;
}

// The equation with a leading label (one not in it) on every term: what the layer's batch axis means.
std::string withLeadingLabel(const std::string& equation, char label) {
    std::string result(1, label);
    for (char c : equation) {
        result.push_back(c);
        if (c == ',' || c == '>') result.push_back(label);
    }
    return result;
}

void expectGradientsMatch(const std::string& equation,
                          const std::vector<std::vector<uint64_t>>& featureDims,
                          std::optional<uint64_t> batch) {
    SCOPED_TRACE(equation + (batch.has_value() ? " with a batch axis" : ""));
    Stream stream(0);
    std::mt19937 rng(7);

    const EinsumLayerBackwardPlan plan = EinsumBackwardPlanner::parseAndPlan(equation, featureDims);
    auto physical = [&](const std::vector<uint64_t>& feature) {
        if (!batch.has_value()) return feature;
        std::vector<uint64_t> dims{batch.value()};
        dims.insert(dims.end(), feature.begin(), feature.end());
        return dims;
    };

    std::vector<std::vector<uint64_t>> dims;
    std::vector<std::vector<float>> values;
    std::vector<Tensor> operands;
    for (const std::vector<uint64_t>& feature : featureDims) {
        dims.push_back(physical(feature));
        values.push_back(randomValues(elementCount(dims.back()), rng));
        operands.push_back(gpuTensor(dims.back(), values.back(), stream));
    }
    const std::vector<uint64_t> outputDims = physical(plan.feature_equation.output_dimensions);
    const std::vector<float> dOutValues = randomValues(elementCount(outputDims), rng);
    const Tensor dOut = gpuTensor(outputDims, dOutValues, stream);
    stream.synchronize();

    const std::string referenceEquation = batch.has_value() ? withLeadingLabel(equation, 'Z') : equation;
    for (uint32_t operand = 0; operand < operands.size(); ++operand) {
        SCOPED_TRACE("operand " + std::to_string(operand));
        Tensor gradient(gpuPlacement, operands[operand].getDescriptor());
        std::shared_ptr<StampedEinsumOperandBackward> backward =
            StampedEinsumOperandBackward::stamp(plan, operand, batch, dOut, operands, gradient, stream);
        EXPECT_EQ(backward->hasPostprocess(), StampedEinsumOperandBackward::needsPostprocess(plan.operand_gradients[operand]));
        backward->runOn(stream);
        const std::vector<float> actual = hostValues(gradient, stream);
        const std::vector<float> expected = referenceGradient(referenceEquation, dims, values, outputDims, dOutValues, operand);
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < actual.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1.0e-6f) << "element " << i;
        }
    }
}

const std::vector<std::pair<std::string, std::vector<std::vector<uint64_t>>>> kCases = {
    {"ij,jk->ik", {{5, 7}, {7, 3}}},            // contraction
    {"ii,i->i", {{4, 4}, {4}}},                 // repeated label: diagonal scatter
    {"ij,j->j", {{3, 6}, {6}}},                 // i only in operand 0: broadcast restoration
    {"qij,qjk->qik", {{1, 2, 3}, {2, 3, 2}}},  // singleton q in operand 0: keep-axis sum
    {"ij,jk,kl->il", {{3, 4}, {4, 5}, {5, 2}}},  // three operands
    {"i,j->ij", {{5}, {3}}},                    // outer product
};

}  // namespace

TEST(EinsumOperandBackward, WithoutABatchAxisMatchesTheBruteForceGradient) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    for (const auto& [equation, dims] : kCases) {
        expectGradientsMatch(equation, dims, std::nullopt);
    }
}

TEST(EinsumOperandBackward, WithTheLayersBatchAxisMatchesTheBruteForceGradient) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    for (const auto& [equation, dims] : kCases) {
        expectGradientsMatch(equation, dims, 3);
    }
}
