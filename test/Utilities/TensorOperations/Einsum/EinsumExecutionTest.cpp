#include "Utilities/TensorOperations/Einsum/Einsum.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                          \
    do {                                                                                                                \
        int cuda_device_count_for_test = 0;                                                                             \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test);                       \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {                                    \
            GTEST_SKIP() << "CUDA device is required for Einsum execution tests.";                                      \
        }                                                                                                               \
    } while (false)

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

Tensor makeGpuTensor(const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
    if (cpu.getTotalNumElements() != values.size()) {
        throw std::runtime_error("makeGpuTensor value count mismatch.");
    }
    auto* ptr = cpu.getMemPtr<float>();
    for (size_t i = 0; i < values.size(); ++i) {
        ptr[i] = values[i];
    }

    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> copyToCpu(const Tensor& gpu, Stream& stream) {
    Tensor cpu(cpuPlacement, gpu.getDescriptor());
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();

    std::vector<float> values(cpu.getTotalNumElements());
    const auto* ptr = cpu.getMemPtr<float>();
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = ptr[i];
    }
    return values;
}

void expectNear(const std::vector<float>& actual, const std::vector<float>& expected, float atol = 1.0e-5f) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], atol) << "index " << i;
    }
}

std::vector<float> randomSmallValues(size_t count, std::mt19937& rng) {
    std::uniform_int_distribution<int> distribution(-8, 8);
    std::vector<float> values(count);
    for (float& value : values) {
        value = static_cast<float>(distribution(rng)) * 0.125f;
    }
    return values;
}

struct RandomizedEinsumDifferentialCase {
    std::string equation;
    std::vector<std::vector<uint64_t>> dimensions;
};

uint32_t randomizedEinsumDifferentialSeed() {
    const char* seed_environment = std::getenv("THOR_EINSUM_RANDOM_DIFFERENTIAL_SEED");
    return seed_environment != nullptr ? static_cast<uint32_t>(std::stoul(seed_environment)) : 0xE15A0304u;
}

int randomizedEinsumDifferentialRunsPerOperandCount() {
    const char* runs_environment = std::getenv("THOR_EINSUM_RANDOM_DIFFERENTIAL_RUNS_PER_OPERAND_COUNT");
    const int runs = runs_environment != nullptr ? std::stoi(runs_environment) : 1;
    if (runs <= 0) {
        throw std::invalid_argument("THOR_EINSUM_RANDOM_DIFFERENTIAL_RUNS_PER_OPERAND_COUNT must be positive.");
    }
    return runs;
}

std::string describeDimensions(const std::vector<std::vector<uint64_t>>& dimensions) {
    std::ostringstream out;
    out << '[';
    for (size_t operand = 0; operand < dimensions.size(); ++operand) {
        if (operand != 0) {
            out << ',';
        }
        out << '[';
        for (size_t axis = 0; axis < dimensions[operand].size(); ++axis) {
            if (axis != 0) {
                out << ',';
            }
            out << dimensions[operand][axis];
        }
        out << ']';
    }
    out << ']';
    return out.str();
}

std::string describeVector(const std::vector<uint64_t>& values) {
    std::ostringstream out;
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        out << values[i];
    }
    out << ']';
    return out.str();
}

std::vector<Tensor> makeGpuTensors(const std::vector<std::vector<uint64_t>>& dimensions,
                                   const std::vector<std::vector<float>>& values,
                                   Stream& stream) {
    if (dimensions.size() != values.size()) {
        throw std::invalid_argument("makeGpuTensors dimensions/value count mismatch.");
    }

    std::vector<Tensor> cpu_inputs;
    std::vector<Tensor> gpu_inputs;
    cpu_inputs.reserve(dimensions.size());
    gpu_inputs.reserve(dimensions.size());
    for (size_t operand = 0; operand < dimensions.size(); ++operand) {
        cpu_inputs.emplace_back(cpuPlacement, TensorDescriptor(DataType::FP32, dimensions[operand]));
        if (cpu_inputs.back().getTotalNumElements() != values[operand].size()) {
            throw std::invalid_argument("makeGpuTensors operand value count mismatch.");
        }
        auto* cpu_values = cpu_inputs.back().getMemPtr<float>();
        std::copy(values[operand].begin(), values[operand].end(), cpu_values);

        gpu_inputs.emplace_back(gpuPlacement, TensorDescriptor(DataType::FP32, dimensions[operand]));
        gpu_inputs.back().copyFromAsync(cpu_inputs.back(), stream);
    }
    // Keep every source Tensor alive until all H2D copies complete, but pay only
    // one host synchronization per randomized case rather than one per operand.
    stream.synchronize();
    return gpu_inputs;
}

std::vector<float> evaluateEinsumOnHost(const std::string& equation,
                                        const std::vector<std::vector<uint64_t>>& dimensions,
                                        const std::vector<std::vector<float>>& inputs) {
    if (dimensions.size() != inputs.size()) {
        throw std::invalid_argument("Host einsum reference dimensions/input count mismatch.");
    }

    const ResolvedEinsumEquation resolved = EinsumParser::parseAndResolve(equation, dimensions);
    std::vector<int32_t> iteration_labels = resolved.output_labels;
    iteration_labels.insert(
        iteration_labels.end(), resolved.reduction_labels.begin(), resolved.reduction_labels.end());

    size_t iteration_count = 1;
    for (int32_t label : iteration_labels) {
        iteration_count *= static_cast<size_t>(resolved.label_dimensions.at(static_cast<size_t>(label)));
    }
    size_t output_count = 1;
    for (uint64_t dimension : resolved.output_dimensions) {
        output_count *= static_cast<size_t>(dimension);
    }
    std::vector<float> output(output_count, 0.0f);
    std::vector<uint64_t> label_indices(resolved.label_dimensions.size(), 0);

    for (size_t linear_iteration = 0; linear_iteration < iteration_count; ++linear_iteration) {
        size_t remainder = linear_iteration;
        for (auto label = iteration_labels.rbegin(); label != iteration_labels.rend(); ++label) {
            const uint64_t dimension = resolved.label_dimensions.at(static_cast<size_t>(*label));
            label_indices.at(static_cast<size_t>(*label)) = static_cast<uint64_t>(remainder % dimension);
            remainder /= static_cast<size_t>(dimension);
        }

        float product = 1.0f;
        for (size_t operand = 0; operand < resolved.inputs.size(); ++operand) {
            const auto& axis_labels = resolved.inputs[operand].axis_labels;
            size_t input_offset = 0;
            for (size_t axis = 0; axis < axis_labels.size(); ++axis) {
                const uint64_t local_dimension = dimensions[operand][axis];
                const uint64_t logical_index = label_indices.at(static_cast<size_t>(axis_labels[axis]));
                const uint64_t local_index = local_dimension == 1 ? 0 : logical_index;
                input_offset = input_offset * static_cast<size_t>(local_dimension) +
                               static_cast<size_t>(local_index);
            }
            product *= inputs[operand].at(input_offset);
        }

        size_t output_offset = 0;
        for (size_t axis = 0; axis < resolved.output_labels.size(); ++axis) {
            output_offset = output_offset * static_cast<size_t>(resolved.output_dimensions[axis]) +
                            static_cast<size_t>(
                                label_indices.at(static_cast<size_t>(resolved.output_labels[axis])));
        }
        output.at(output_offset) += product;
    }
    return output;
}

RandomizedEinsumDifferentialCase makeRandomizedEinsumDifferentialCase(
    size_t operand_count, int trial, std::mt19937& rng) {
    if (operand_count < 2 || operand_count > 10) {
        throw std::invalid_argument("Randomized einsum differential cases support two through ten operands.");
    }

    static const std::string label_pool = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    size_t next_label_index = 0;
    const auto next_label = [&]() -> char {
        if (next_label_index >= label_pool.size()) {
            throw std::logic_error("Randomized einsum differential case exhausted the label pool.");
        }
        return label_pool[next_label_index++];
    };

    std::vector<std::vector<char>> operand_labels(operand_count);
    std::vector<std::vector<std::pair<char, uint64_t>>> local_dimensions(operand_count);
    const auto add_label = [&](size_t operand, char label, uint64_t dimension) {
        operand_labels.at(operand).push_back(label);
        auto& dimensions_for_operand = local_dimensions.at(operand);
        const auto existing = std::find_if(dimensions_for_operand.begin(),
                                           dimensions_for_operand.end(),
                                           [&](const auto& item) { return item.first == label; });
        if (existing == dimensions_for_operand.end()) {
            dimensions_for_operand.emplace_back(label, dimension);
        } else if (existing->second != dimension) {
            throw std::logic_error("Randomized einsum differential case assigned inconsistent local dimensions.");
        }
    };
    const auto local_dimension = [&](size_t operand, char label) -> uint64_t {
        const auto& dimensions_for_operand = local_dimensions.at(operand);
        const auto existing = std::find_if(dimensions_for_operand.begin(),
                                           dimensions_for_operand.end(),
                                           [&](const auto& item) { return item.first == label; });
        if (existing == dimensions_for_operand.end()) {
            throw std::logic_error("Randomized einsum differential case is missing a local dimension.");
        }
        return existing->second;
    };

    // A connected chain is the backbone. Every connector dimension is two so
    // that no trial degenerates into an all-unit contraction. Additional
    // labels below create broadcast, reduction, diagonal, and cyclic structure
    // without making the whole-equation generic reference large.
    std::vector<char> connector_labels(operand_count + 1);
    for (char& label : connector_labels) {
        label = next_label();
    }
    for (size_t operand = 0; operand < operand_count; ++operand) {
        add_label(operand, connector_labels[operand], 2);
        add_label(operand, connector_labels[operand + 1], 2);
    }

    std::vector<char> output_labels = {connector_labels.front(), connector_labels.back()};

    const bool add_batch = (operand_count % 2) == 1;
    if (add_batch) {
        const char batch_label = next_label();
        output_labels.push_back(batch_label);
        std::bernoulli_distribution broadcast_distribution(0.35);
        bool any_full_batch = false;
        for (size_t operand = 0; operand < operand_count; ++operand) {
            const bool broadcast = broadcast_distribution(rng);
            const uint64_t local_batch_dimension = broadcast ? 1 : 2;
            any_full_batch = any_full_batch || local_batch_dimension == 2;
            add_label(operand, batch_label, local_batch_dimension);
        }
        if (!any_full_batch) {
            auto& dimensions_for_operand = local_dimensions.front();
            auto batch = std::find_if(dimensions_for_operand.begin(),
                                      dimensions_for_operand.end(),
                                      [&](const auto& item) { return item.first == batch_label; });
            batch->second = 2;
        }
    }

    const bool add_local_reduction = (operand_count % 3) != 1;
    if (add_local_reduction) {
        std::uniform_int_distribution<size_t> operand_distribution(0, operand_count - 1);
        add_label(operand_distribution(rng), next_label(), 2);
    }

    const bool add_cross_link = operand_count >= 4 && (operand_count % 2) == 0;
    if (add_cross_link) {
        std::uniform_int_distribution<size_t> first_distribution(0, operand_count - 3);
        const size_t first = first_distribution(rng);
        std::uniform_int_distribution<size_t> second_distribution(first + 2, operand_count - 1);
        const size_t second = second_distribution(rng);
        const char cross_label = next_label();
        add_label(first, cross_label, 2);
        add_label(second, cross_label, 2);
    }

    const bool add_diagonal = operand_count >= 3 && (operand_count % 3) == 0;
    if (add_diagonal) {
        std::uniform_int_distribution<size_t> operand_distribution(0, operand_count - 1);
        const size_t operand = operand_distribution(rng);
        std::uniform_int_distribution<size_t> axis_distribution(0, operand_labels[operand].size() - 1);
        const char diagonal_label = operand_labels[operand][axis_distribution(rng)];
        add_label(operand, diagonal_label, local_dimension(operand, diagonal_label));
    }

    // A nonzero trial count is intended for stress/reproduction runs. Perturb
    // one extra structural feature so repeated trials do more than reshuffle
    // the same axes.
    if (trial > 0 && operand_count >= 4) {
        std::uniform_int_distribution<size_t> operand_distribution(0, operand_count - 1);
        add_label(operand_distribution(rng), next_label(), 2);
    }

    std::vector<std::vector<uint64_t>> dimensions(operand_count);
    std::vector<std::string> subscripts(operand_count);
    for (size_t operand = 0; operand < operand_count; ++operand) {
        std::shuffle(operand_labels[operand].begin(), operand_labels[operand].end(), rng);
        subscripts[operand].assign(operand_labels[operand].begin(), operand_labels[operand].end());
        dimensions[operand].reserve(operand_labels[operand].size());
        for (char label : operand_labels[operand]) {
            dimensions[operand].push_back(local_dimension(operand, label));
        }
    }
    std::shuffle(output_labels.begin(), output_labels.end(), rng);

    std::ostringstream equation;
    for (size_t operand = 0; operand < operand_count; ++operand) {
        if (operand != 0) {
            equation << ',';
        }
        equation << subscripts[operand];
    }
    equation << "->";
    for (char label : output_labels) {
        equation << label;
    }

    return RandomizedEinsumDifferentialCase{equation.str(), std::move(dimensions)};
}

bool reductionMatchesOriginalDiagonalView(const EinsumPlan& plan,
                                         const StampedReductionStageDiagnostic& reduction) {
    for (const EinsumLogicalOperandPlan& operand : plan.logical_operands) {
        if (!operand.diagonal_view) {
            continue;
        }
        if (operand.dimensions == reduction.input_dimensions
            && operand.strides_elements == reduction.input_strides_elements) {
            return true;
        }
    }
    return false;
}

void expectEinsumViewGateNoLegacyMapper(const StampedEinsum& einsum, const std::string& context) {
    const std::vector<StampedReductionStageDiagnostic> reductions =
        einsum.getStandaloneReductionDiagnostics();
    for (const StampedReductionStageDiagnostic& reduction : reductions) {
        EXPECT_TRUE(reduction.path == ReductionLayout::SingleOutput
                    || reduction.path == ReductionLayout::TrailingBlock
                    || reduction.path == ReductionLayout::MiddleBlock
                    || reduction.path == ReductionLayout::DisjointRuns)
            << "Einsum selected a non-ordained reduction path after DELETE. " << context
            << " stage_index=" << reduction.stage_index
            << " input_dimensions=" << describeVector(reduction.input_dimensions)
            << " input_strides=" << describeVector(reduction.input_strides_elements)
            << " reduction_axes=" << describeVector(reduction.reduction_axes);
    }
}

}  // namespace

TEST(EinsumExecution, DirectGemmUsesMatrixPathWithoutStandaloneReduction) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 3}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor rhs = makeGpuTensor({3, 2}, {7, 8, 9, 10, 11, 12}, stream);

    auto einsum = Einsum("ik,kj->ij").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_EQ(einsum->getGenericExecutionReason(), EinsumGenericExecutionReason::NONE);
    EXPECT_FALSE(einsum->isWholeEquationGenericFallback());
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul"}));
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{2, 2}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {58, 64, 139, 154});
}

TEST(EinsumExecution, BlasAddressableDiagonalFeedsGemmAsZeroCopyView) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, stream);
    Tensor rhs = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("iik,kj->ij").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().operands[0].requiresDiagonalExtraction());
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul"}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {22, 28, 103, 136});
}

TEST(EinsumExecution, NonBlasAddressableDiagonalMaterializesOnlyOperandBeforeGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 3, 3},
                               {1, 2, 3, 4, 5, 6, 7, 8, 9,
                                10, 11, 12, 13, 14, 15, 16, 17, 18},
                               stream);
    Tensor rhs = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("ikk,kj->ij").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().operands[0].requiresDiagonalExtraction());
    // The label order itself is already canonical. The materialization is
    // required only because the diagonal K stride is not a BLAS matrix plane.
    EXPECT_FALSE(einsum->getPlan().matrix_multiply->lhs.requires_materialized_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    // The same-dtype permutation copy is Thor's dense copy, not a fused kernel.
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "DenseCopy"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {61, 76, 142, 184});
}

TEST(EinsumExecution, NonBlasAddressableDiagonalMaterializationComposesWithSwappedOutputGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 3, 3},
                               {1, 2, 3, 4, 5, 6, 7, 8, 9,
                                10, 11, 12, 13, 14, 15, 16, 17, 18},
                               stream);
    Tensor rhs = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("ikk,kj->ji").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->requires_output_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    // The same-dtype permutation copy is Thor's dense copy, not a fused kernel.
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "DenseCopy"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {61, 142, 76, 184});
}

TEST(EinsumExecution, RhsBlasAddressableDiagonalFeedsGemmWithoutMaterialization) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 3}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor rhs = makeGpuTensor({3, 3, 2},
                               {1, 2, 3, 4, 5, 6,
                                7, 8, 9, 10, 11, 12,
                                13, 14, 15, 16, 17, 18},
                               stream);

    auto einsum = Einsum("ik,kkj->ij").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().operands[1].requiresDiagonalExtraction());
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul"}));

    einsum->run();
    // rhs diagonal rows are [1,2], [9,10], [17,18].
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {70, 76, 151, 166});
}

TEST(EinsumExecution, BlasAddressableDiagonalFeedsStridedBatchedGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 2, 2},
                               {1, 2, 3, 4, 5, 6, 7, 8,
                                9, 10, 11, 12, 13, 14, 15, 16},
                               stream);
    Tensor rhs = makeGpuTensor({2, 2, 1}, {1, 2, 3, 4}, stream);

    auto einsum = Einsum("biik,bkj->bij").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().operands[0].requiresDiagonalExtraction());
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::BATCHED_GEMM);
    EXPECT_TRUE(einsum->usesStridedBatchedGemm());
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul"}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {5, 23, 67, 109});
}

TEST(EinsumExecution, DiagonalPreReductionHappensBeforeGemmOnTheDiagonalViewsDenseCopy) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 2, 3},
                               {1, 2, 3, 4, 5, 6,
                                7, 8, 9, 10, 11, 12,
                                13, 14, 15, 16, 17, 18,
                                19, 20, 21, 22, 23, 24},
                               stream);
    Tensor rhs = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("iirk,kj->ij").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().operands[0].requiresDiagonalExtraction());
    EXPECT_FALSE(einsum->getPlan().matrix_multiply->lhs_reduction_labels.empty());
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    // The repeated-label diagonal view [2, 2, 3] with strides [18, 3, 1] has gaps between its slabs (case H), which the
    // reducer refuses: Expression copies it dense (copyToDenseAsync) and reduces that.
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "DenseCopy"), 1);

    const std::vector<StampedReductionStageDiagnostic> reductions =
        einsum->getStandaloneReductionDiagnostics();
    ASSERT_EQ(reductions.size(), 1u);
    EXPECT_EQ(reductions[0].path, ReductionLayout::MiddleBlock);
    EXPECT_EQ(reductions[0].input_dimensions, (std::vector<uint64_t>{2, 2, 3}));
    EXPECT_EQ(reductions[0].input_strides_elements, (std::vector<uint64_t>{6, 3, 1}));
    EXPECT_EQ(reductions[0].reduction_axes, (std::vector<uint64_t>{1}));
    EXPECT_FALSE(reductionMatchesOriginalDiagonalView(einsum->getPlan(), reductions[0]));
    expectEinsumViewGateNoLegacyMapper(*einsum, "equation=iirk,kj->ij");

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {71, 92, 395, 524});
}

TEST(EinsumExecution, DiagonalLocalReductionBeforePairProductIsTrackedByViewGate) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<uint64_t> lhs_dimensions = {2, 2, 3};
    const std::vector<uint64_t> rhs_dimensions = {2};
    const std::vector<float> lhs_values = {1, 2, 3, 4, 5, 6,
                                           7, 8, 9, 10, 11, 12};
    const std::vector<float> rhs_values = {2, 3};
    Tensor lhs = makeGpuTensor(lhs_dimensions, lhs_values, stream);
    Tensor rhs = makeGpuTensor(rhs_dimensions, rhs_values, stream);

    auto einsum = Einsum("iir,j->rj").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().pair_product.has_value());
    EXPECT_TRUE(einsum->getPlan().operands[0].requiresDiagonalExtraction());
    EXPECT_FALSE(einsum->getPlan().pair_product->lhs_reduction_labels.empty());
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::PAIR_PRODUCT);
    EXPECT_TRUE(einsum->usesStandaloneReduction());

    // The same pitched diagonal outside GEMM lowering ([2, 3] with strides [9, 1]) is copied dense first.
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "DenseCopy"), 1);
    const std::vector<StampedReductionStageDiagnostic> reductions =
        einsum->getStandaloneReductionDiagnostics();
    ASSERT_EQ(reductions.size(), 1u);
    EXPECT_EQ(reductions[0].path, ReductionLayout::MiddleBlock);
    EXPECT_EQ(reductions[0].input_dimensions, (std::vector<uint64_t>{2, 3}));
    EXPECT_EQ(reductions[0].input_strides_elements, (std::vector<uint64_t>{3, 1}));
    EXPECT_EQ(reductions[0].reduction_axes, (std::vector<uint64_t>{0}));
    EXPECT_FALSE(reductionMatchesOriginalDiagonalView(einsum->getPlan(), reductions[0]));
    expectEinsumViewGateNoLegacyMapper(*einsum, "equation=iir,j->rj");

    einsum->run();
    const std::vector<float> reference =
        evaluateEinsumOnHost("iir,j->rj", {lhs_dimensions, rhs_dimensions}, {lhs_values, rhs_values});
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), reference);
}

TEST(EinsumExecution, DotProductUsesGemmIntrinsicReductionAndPhysicalScalarOutput) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({3}, {1, 2, 3}, stream);
    Tensor rhs = makeGpuTensor({3}, {4, 5, 6}, stream);

    auto einsum = Einsum("i,i->").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_TRUE(einsum->getPlan().equation.output_dimensions.empty());
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{1}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {32});
}

TEST(EinsumExecution, FlattenedMatrixGroupsLowerThroughExpressionMatmul) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}, stream);
    Tensor rhs = makeGpuTensor({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}, stream);

    auto einsum = Einsum("abc,cde->abde").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul"}));
    EXPECT_TRUE(einsum->getOutputTensor().isDenseContiguous());
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{2, 2, 2, 2}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream),
               {11, 14, 17, 20, 23, 30, 37, 44, 35, 46, 57, 68, 47, 62, 77, 92});
}

TEST(EinsumExecution, DirectGemmUsesTransposeFlagsWithoutMaterialization) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    // Equation ki,jk->ij.  Stored lhs is KxI and rhs is JxK.
    Tensor lhs = makeGpuTensor({3, 2}, {1, 4, 2, 5, 3, 6}, stream);
    Tensor rhs = makeGpuTensor({2, 3}, {7, 9, 11, 8, 10, 12}, stream);

    auto einsum = Einsum("ki,jk->ij").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->lhs.transpose);
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->rhs.transpose);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {58, 64, 139, 154});
}


TEST(EinsumExecution, InterleavedLhsMatrixGroupsMaterializeOnlyOperandThenGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 3, 2},
                               {1, 2,
                                3, 4,
                                5, 6,
                                7, 8,
                                9, 10,
                                11, 12},
                               stream);
    Tensor rhs = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("acb,cd->abd").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->lhs.requires_materialized_permutation);
    EXPECT_FALSE(einsum->getPlan().matrix_multiply->rhs.requires_materialized_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    // The same-dtype permutation copy is Thor's dense copy, not a fused kernel.
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "DenseCopy"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {35, 44, 44, 56, 89, 116, 98, 128});
}

TEST(EinsumExecution, BothInterleavedMatrixOperandsMaterializeIndependentlyBeforeOneGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 3, 2},
                               {1, 2,
                                3, 4,
                                5, 6,
                                7, 8,
                                9, 10,
                                11, 12},
                               stream);
    Tensor rhs = makeGpuTensor({2, 3, 2},
                               {1, 2,
                                3, 4,
                                5, 6,
                                7, 8,
                                9, 10,
                                11, 12},
                               stream);

    auto einsum = Einsum("acb,dce->abde").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->lhs.requires_materialized_permutation);
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->rhs.requires_materialized_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    // The same-dtype permutation copy is Thor's dense copy, not a fused kernel.
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "DenseCopy"), 2);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream),
               {35, 44, 89, 98,
                44, 56, 116, 128,
                89, 116, 251, 278,
                98, 128, 278, 308});
}

TEST(EinsumExecution, PreReductionCanExposeInterleavedOperandMaterializationBeforeGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 3, 2},
                               {1, 2, 3, 4, 5, 6,
                                7, 8, 9, 10, 11, 12,
                                13, 14, 15, 16, 17, 18,
                                19, 20, 21, 22, 23, 24},
                               stream);
    Tensor rhs = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("arcb,cd->abd").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->lhs.requires_materialized_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    // The same-dtype permutation copy is Thor's dense copy, not a fused kernel.
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "DenseCopy"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {124, 160, 142, 184, 340, 448, 358, 472});
}


TEST(EinsumExecution, MaterializedOperandStillUsesBatchBroadcastMatmul) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 3, 2},
                               {1, 2, 3, 4, 5, 6,
                                7, 8, 9, 10, 11, 12,
                                13, 14, 15, 16, 17, 18,
                                19, 20, 21, 22, 23, 24},
                               stream);
    Tensor rhs = makeGpuTensor({1, 3, 2}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("xacb,xcd->xabd").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->lhs.requires_materialized_permutation);
    EXPECT_FALSE(einsum->getPlan().matrix_multiply->rhs.requires_materialized_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::BATCHED_GEMM);
    EXPECT_TRUE(einsum->usesStridedBatchedGemm());
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    // The same-dtype permutation copy is Thor's dense copy, not a fused kernel.
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "DenseCopy"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream),
               {35, 44, 44, 56,
                89, 116, 98, 128,
                143, 188, 152, 200,
                197, 260, 206, 272});
}

TEST(EinsumExecution, MaterializedOperandCanFeedSwappedOutputGemmOrientation) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 3, 2},
                               {1, 2,
                                3, 4,
                                5, 6,
                                7, 8,
                                9, 10,
                                11, 12},
                               stream);
    Tensor rhs = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("acb,cd->dab").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->lhs.requires_materialized_permutation);
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->requires_output_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    // The same-dtype permutation copy is Thor's dense copy, not a fused kernel.
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "DenseCopy"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {35, 44, 89, 98, 44, 56, 116, 128});
}

TEST(EinsumExecution, RequestedMatrixOutputTransposeIsFoldedIntoGemmOrientation) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 3}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor rhs = makeGpuTensor({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, stream);

    auto einsum = Einsum("ik,kj->ji").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->requires_output_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul"}));
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{4, 2}));
    EXPECT_TRUE(einsum->getOutputTensor().isDenseContiguous());

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {38, 83, 44, 98, 50, 113, 56, 128});
}

TEST(EinsumExecution, SwappedOutputInvertsExistingOperandTransposeFlagsInsideGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    // Equation ki,jk->ji. The normal ij contraction requires both stored
    // operands transposed; the swapped-output GEMM must therefore consume both
    // stored tensors without transpose after reversing operand order.
    Tensor lhs = makeGpuTensor({3, 2}, {1, 4, 2, 5, 3, 6}, stream);
    Tensor rhs = makeGpuTensor({2, 3}, {7, 9, 11, 8, 10, 12}, stream);

    auto einsum = Einsum("ki,jk->ji").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->lhs.transpose);
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->rhs.transpose);
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->requires_output_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul"}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {58, 139, 64, 154});
}

TEST(EinsumExecution, FlattenedFreeGroupsSwapThroughGemmOrientation) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}, stream);
    Tensor rhs = makeGpuTensor({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}, stream);

    auto einsum = Einsum("abc,cde->deab").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->requires_output_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul"}));
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{2, 2, 2, 2}));
    EXPECT_TRUE(einsum->getOutputTensor().isDenseContiguous());

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream),
               {11, 23, 35, 47, 14, 30, 46, 62, 17, 37, 57, 77, 20, 44, 68, 92});
}

TEST(EinsumExecution, InterleavedBatchOutputPermutationMaterializesOnlyCompactPostGemmResult) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, stream);
    Tensor rhs = makeGpuTensor({2, 3, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, stream);

    auto einsum = Einsum("bia,bac->ibc").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->requires_output_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::BATCHED_GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul", "DenseCopy"}));
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{2, 2, 2}));
    EXPECT_TRUE(einsum->getOutputTensor().isDenseContiguous());

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {22, 28, 220, 244, 49, 64, 301, 334});
}

TEST(EinsumExecution, InterleavedFreeGroupsUseCompactPostGemmMaterialization) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, stream);
    Tensor rhs = makeGpuTensor({3, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, stream);

    auto einsum = Einsum("abc,cde->adbe").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->requires_output_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul", "DenseCopy"}));
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{2, 2, 2, 2}));
    EXPECT_TRUE(einsum->getOutputTensor().isDenseContiguous());

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream),
               {38, 44, 83, 98, 50, 56, 113, 128, 128, 152, 173, 206, 176, 200, 239, 272});
}

TEST(EinsumExecution, OperandAndOutputPermutationsMaterializeIndependentlyAroundGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 3, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, stream);
    Tensor rhs = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("acb,cd->bda").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->lhs.requires_materialized_permutation);
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->requires_output_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(),
              (std::vector<std::string>{"DenseCopy", "Matmul", "DenseCopy"}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {35, 89, 44, 116, 44, 98, 56, 128});
}

TEST(EinsumExecution, GeneralPostGemmOutputPermutationWritesPreallocatedOutput) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, stream);
    Tensor rhs = makeGpuTensor({2, 3, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, stream);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 2, 2}));
    void* expected_ptr = output.getMemPtr<void>();

    auto einsum = Einsum("bia,bac->ibc").stamp({lhs, rhs}, output, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::BATCHED_GEMM);
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul", "DenseCopy"}));
    EXPECT_EQ(einsum->getOutputTensor().getMemPtr<void>(), expected_ptr);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {22, 28, 220, 244, 49, 64, 301, 334});
}

TEST(EinsumExecution, RequestedMatrixOutputTransposeWritesPreallocatedOutput) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 3}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor rhs = makeGpuTensor({3, 2}, {7, 8, 9, 10, 11, 12}, stream);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 2}));
    void* expected_ptr = output.getMemPtr<void>();

    auto einsum = Einsum("ik,kj->ji").stamp({lhs, rhs}, output, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul"}));
    EXPECT_EQ(einsum->getOutputTensor().getMemPtr<void>(), expected_ptr);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {58, 139, 64, 154});
}

TEST(EinsumExecution, BatchedGemmCanSwapFinalMatrixGroupsAfterContraction) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 3},
                               {1, 2, 3,
                                4, 5, 6,
                                2, 0, 1,
                                1, 3, 2},
                               stream);
    Tensor rhs = makeGpuTensor({2, 3, 2},
                               {7, 8,
                                9, 10,
                                11, 12,
                                1, 2,
                                3, 4,
                                5, 6},
                               stream);

    auto einsum = Einsum("bij,bjk->bki").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::BATCHED_GEMM);
    EXPECT_TRUE(einsum->usesStridedBatchedGemm());
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul"}));
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{2, 2, 2}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream),
               {58, 139,
                64, 154,
                7, 20,
                10, 26});
}

TEST(EinsumExecution, DirectBatchedGemmUsesOneStridedBatchedKernelWithoutStandaloneReduction) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 3},
                               {1, 2, 3,
                                4, 5, 6,
                                2, 0, 1,
                                1, 3, 2},
                               stream);
    Tensor rhs = makeGpuTensor({2, 3, 2},
                               {7, 8,
                                9, 10,
                                11, 12,
                                1, 2,
                                3, 4,
                                5, 6},
                               stream);

    auto einsum = Einsum("bij,bjk->bik").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::BATCHED_GEMM);
    EXPECT_TRUE(einsum->usesStridedBatchedGemm());
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul"}));
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{2, 2, 2}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream),
               {58, 64,
                139, 154,
                7, 10,
                20, 26});
}

TEST(EinsumExecution, EllipsisBatchBroadcastUsesExpressionMatmulZeroStrideWithoutReduction) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 3},
                               {1, 2, 3,
                                4, 5, 6,
                                7, 8, 9,
                                10, 11, 12},
                               stream);
    Tensor rhs = makeGpuTensor({3, 2},
                               {1, 0,
                                0, 1,
                                1, 1},
                               stream);

    auto einsum = Einsum("...ik,...kj->...ij").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_FALSE(einsum->getPlan().matrix_multiply->direct);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::BATCHED_GEMM);
    EXPECT_TRUE(einsum->usesStridedBatchedGemm());
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(), (std::vector<std::string>{"Matmul"}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {4, 5, 10, 11, 16, 17, 22, 23});
}

TEST(EinsumExecution, CrossBatchBroadcastUsesExpressionGroupedMatmulWithoutReduction) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 1, 2, 3},
                               {1, 2, 3,
                                4, 5, 6,
                                7, 8, 9,
                                10, 11, 12},
                               stream);
    Tensor rhs = makeGpuTensor({1, 3, 3, 2},
                               {1, 2, 3, 4, 5, 6,
                                7, 8, 9, 10, 11, 12,
                                13, 14, 15, 16, 17, 18},
                               stream);

    auto einsum = Einsum("abik,abkj->abij").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_FALSE(einsum->getPlan().matrix_multiply->direct);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::BATCHED_GEMM);
    EXPECT_TRUE(einsum->usesStridedBatchedGemm());
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(),
              (std::vector<std::string>{"Matmul", "Matmul", "DependencyBarrier"}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream),
               {22, 28, 49, 64,
                58, 64, 139, 154,
                94, 100, 229, 244,
                76, 100, 103, 136,
                220, 244, 301, 334,
                364, 388, 499, 532});
}

TEST(EinsumExecution, CrossBatchBroadcastCanSwapOutputGroupsInsideGroupedMatmul) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 1, 2, 3},
                               {1, 2, 3,
                                4, 5, 6,
                                7, 8, 9,
                                10, 11, 12},
                               stream);
    Tensor rhs = makeGpuTensor({1, 3, 3, 2},
                               {1, 2, 3, 4, 5, 6,
                                7, 8, 9, 10, 11, 12,
                                13, 14, 15, 16, 17, 18},
                               stream);

    auto einsum = Einsum("abik,abkj->abji").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->requires_output_permutation);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::BATCHED_GEMM);
    EXPECT_TRUE(einsum->usesStridedBatchedGemm());
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getExpressionStageKindNames(),
              (std::vector<std::string>{"Matmul", "Matmul", "DependencyBarrier"}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream),
               {22, 49, 28, 64,
                58, 139, 64, 154,
                94, 229, 100, 244,
                76, 103, 100, 136,
                220, 301, 244, 334,
                364, 499, 388, 532});
}

TEST(EinsumExecution, DirectBatchedGemmPreservesTransposeFlagsInStridedBatchedKernel) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    // Equation bki,bjk->bij. Stored lhs is BxKxI and rhs is BxJxK.
    Tensor lhs = makeGpuTensor({2, 3, 2},
                               {1, 4,
                                2, 5,
                                3, 6,
                                2, 1,
                                0, 3,
                                1, 2},
                               stream);
    Tensor rhs = makeGpuTensor({2, 2, 3},
                               {7, 9, 11,
                                8, 10, 12,
                                1, 3, 5,
                                2, 4, 6},
                               stream);

    auto einsum = Einsum("bki,bjk->bij").stamp({lhs, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->lhs.transpose);
    EXPECT_TRUE(einsum->getPlan().matrix_multiply->rhs.transpose);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::BATCHED_GEMM);
    EXPECT_TRUE(einsum->usesStridedBatchedGemm());
    EXPECT_FALSE(einsum->usesStandaloneReduction());

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream),
               {58, 64,
                139, 154,
                7, 10,
                20, 26});
}

TEST(EinsumExecution, UnaryPermutationMaterializesIntoThorOutputWithoutReduction) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor input = makeGpuTensor({2, 3}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("ij->ji").stamp({input}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GENERIC);
    EXPECT_EQ(einsum->getGenericExecutionReason(), EinsumGenericExecutionReason::UNARY_DIRECT);
    EXPECT_FALSE(einsum->isWholeEquationGenericFallback());
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{3, 2}));
    EXPECT_NE(einsum->getOutputTensor().getMemPtr<void>(), input.getMemPtr<void>());
    EXPECT_TRUE(einsum->getOutputTensor().isDenseContiguous());

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {1, 4, 2, 5, 3, 6});
}

TEST(EinsumExecution, PairProductOuterProductNeedsNoReduction) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2}, {2, 3}, stream);
    Tensor rhs = makeGpuTensor({3}, {5, 7, 11}, stream);

    auto einsum = Einsum("i,j->ij").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::PAIR_PRODUCT);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 1);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {10, 14, 22, 15, 21, 33});
}

TEST(EinsumExecution, IndependentReductionsLowerBeforePairProduct) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 3}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor rhs = makeGpuTensor({2, 2}, {1, 2, 3, 4}, stream);

    auto einsum = Einsum("ir,sj->ij").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::PAIR_PRODUCT);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getStandaloneReductionPaths().size(), 2u);
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 2);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 1);

    einsum->run();
    // sum_r(lhs)=[6,15], sum_s(rhs)=[4,6], then their outer product.
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {24, 36, 60, 90});
}

TEST(EinsumExecution, OneSidedReductionLowersBeforePairProduct) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 3}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor rhs = makeGpuTensor({2}, {7, 11}, stream);

    auto einsum = Einsum("ir,j->ij").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::PAIR_PRODUCT);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 1);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {42, 66, 105, 165});
}

TEST(EinsumExecution, PairProductPreservesSharedOutputBatchLabels) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 2},
                               {1, 2, 3, 4,
                                5, 6, 7, 8},
                               stream);
    Tensor rhs = makeGpuTensor({2, 2}, {2, 3, 5, 7}, stream);

    auto einsum = Einsum("bir,bj->bij").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::PAIR_PRODUCT);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 1);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {6, 9, 14, 21, 55, 77, 75, 105});
}

TEST(EinsumExecution, DiagonalViewCanPreReduceBeforePairProduct) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 2},
                               {1, 2, 3, 4,
                                5, 6, 7, 8},
                               stream);
    Tensor rhs = makeGpuTensor({2}, {3, 5}, stream);

    auto einsum = Einsum("iir,j->ij").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::PAIR_PRODUCT);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 1);

    einsum->run();
    // Diagonal i selects [1,2] and [7,8]; reduce r -> [3,15].
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {9, 15, 45, 75});
}

TEST(EinsumExecution, FullyReducedOperandsPairProductProducesPhysicalScalar) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({3}, {1, 2, 3}, stream);
    Tensor rhs = makeGpuTensor({2}, {4, 5}, stream);

    auto einsum = Einsum("i,j->").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::PAIR_PRODUCT);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getStandaloneReductionPaths().size(), 2u);
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{1}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {54});
}

TEST(EinsumExecution, OneSidedReductionLowersToCentralReductionThenGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 3},
                               {1, 2, 3,
                                4, 5, 6,
                                7, 8, 9,
                                10, 11, 12},
                               stream);
    Tensor rhs = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("irk,kj->ij").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    ASSERT_TRUE(einsum->getStandaloneReductionPath().has_value());
    EXPECT_EQ(einsum->getStandaloneReductionPath().value(), ReductionLayout::MiddleBlock);
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    ASSERT_TRUE(einsum->getPlan().matrix_multiply.has_value());
    EXPECT_FALSE(einsum->getPlan().matrix_multiply->lhs_reduction_labels.empty());

    einsum->run();
    // i=0: sum_r(lhs)=[5,7,9], then [5,7,9] @ rhs = [71,92].
    // i=1: sum_r(lhs)=[17,19,21] -> [179,236].
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {71, 92, 179, 236});
}

TEST(EinsumExecution, PreReductionCanFeedSwappedOrientationGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 3},
                               {1, 2, 3,
                                4, 5, 6,
                                7, 8, 9,
                                10, 11, 12},
                               stream);
    Tensor rhs = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("irk,kj->ji").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {71, 179, 92, 236});
}

TEST(EinsumExecution, PreReductionFeedsBatchedGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 1, 2, 2},
                               {1, 2, 3, 4,
                                5, 6, 7, 8},
                               stream);
    Tensor rhs = makeGpuTensor({2, 2, 1}, {1, 2, 3, 4}, stream);

    auto einsum = Einsum("birk,bkj->bij").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::BATCHED_GEMM);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    EXPECT_TRUE(einsum->usesStridedBatchedGemm());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {16, 92});
}

TEST(EinsumExecution, BothOperandPreReductionsFeedOneGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2, 3},
                               {1, 2, 3,
                                4, 5, 6,
                                7, 8, 9,
                                10, 11, 12},
                               stream);
    Tensor rhs = makeGpuTensor({3, 2, 2},
                               {1, 2,
                                3, 4,
                                5, 6,
                                7, 8,
                                9, 10,
                                11, 12},
                               stream);

    auto einsum = Einsum("irk,ksj->ij").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getStandaloneReductionPaths().size(), 2u);
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 2);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {284, 326, 716, 830});
}

TEST(EinsumExecution, ExactThreeOperandElementwiseThenDotUsesSelectedPairTree) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({2, 3}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor b = makeGpuTensor({2, 3}, {2, 3, 4, 5, 6, 7}, stream);
    Tensor c = makeGpuTensor({2, 3}, {1, 1, 2, 2, 1, 1}, stream);

    auto einsum = Einsum("ij,ij,ij->i").stamp({a, b, c}, stream);
    ASSERT_TRUE(einsum->getPlan().exact_contraction.has_value());
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::EXACT_CONTRACTION);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {32, 112});
}

TEST(EinsumExecution, ExactThreeOperandPlannerExecutesRightToLeftGemmChainWithZeroCopyIntermediateView) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({4, 2}, {1, 2, 3, 4, 5, 6, 7, 8}, stream);
    Tensor b = makeGpuTensor({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8}, stream);
    Tensor c = makeGpuTensor({4, 2}, {1, 2, 3, 4, 5, 6, 7, 8}, stream);

    auto einsum = Einsum("ab,bc,cd->ad").stamp({a, b, c}, stream);
    ASSERT_TRUE(einsum->getPlan().exact_contraction.has_value());
    const EinsumExactContractionPlan& exact = *einsum->getPlan().exact_contraction;
    ASSERT_EQ(exact.steps.size(), 2u);
    EXPECT_EQ(exact.steps[0].lhs_source_mask, 2u);
    EXPECT_EQ(exact.steps[0].rhs_source_mask, 4u);
    EXPECT_FALSE(exact.steps[0].physical_candidate.result.dense_storage);
    EXPECT_FALSE(exact.steps[0].physical_candidate.output_materialized);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::EXACT_CONTRACTION);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 2);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream),
               {278, 340, 606, 740, 934, 1140, 1262, 1540});
}

TEST(EinsumExecution, ExactThreeOperandTreeComposesKBroadcastPairProductWithGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 1}, {2, 3}, stream);
    Tensor middle = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor rhs = makeGpuTensor({2, 2}, {1, 2, 3, 4}, stream);

    auto einsum = Einsum("ik,kj,jl->il").stamp({lhs, middle, rhs}, stream);
    ASSERT_TRUE(einsum->getPlan().exact_contraction.has_value());
    const EinsumExactContractionPlan& exact = *einsum->getPlan().exact_contraction;
    ASSERT_EQ(exact.steps.size(), 2u);
    EXPECT_EQ(exact.steps[0].physical_candidate.kind, EinsumPlanKind::PAIR_PRODUCT);
    EXPECT_EQ(exact.steps[1].physical_candidate.kind, EinsumPlanKind::GEMM);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::EXACT_CONTRACTION);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getStandaloneReductionPaths().size(), 1u);
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {90, 132, 135, 198});
}

TEST(EinsumExecution, ExactFourOperandGemmChainExecutesSelectedTree) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({2, 2}, {1, 2, 3, 4}, stream);
    Tensor b = makeGpuTensor({2, 2}, {1, 0, 0, 1}, stream);
    Tensor c = makeGpuTensor({2, 2}, {2, 0, 0, 3}, stream);
    Tensor d = makeGpuTensor({2, 2}, {1, 1, 1, 0}, stream);

    auto einsum = Einsum("ij,jk,kl,lm->im").stamp({a, b, c, d}, stream);
    ASSERT_TRUE(einsum->getPlan().exact_contraction.has_value());
    ASSERT_EQ(einsum->getPlan().exact_contraction->steps.size(), 3u);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::EXACT_CONTRACTION);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 3);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {8, 2, 18, 6});
}

TEST(EinsumExecution, ExactFiveOperandGemmChainExecutesSelectedTree) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({2, 2}, {1, 2, 3, 4}, stream);
    Tensor b = makeGpuTensor({2, 2}, {1, 0, 0, 1}, stream);
    Tensor c = makeGpuTensor({2, 2}, {2, 0, 0, 3}, stream);
    Tensor d = makeGpuTensor({2, 2}, {1, 1, 1, 0}, stream);
    Tensor e = makeGpuTensor({2, 2}, {1, 2, 0, 1}, stream);

    auto einsum = Einsum("ij,jk,kl,lm,mn->in").stamp({a, b, c, d, e}, stream);
    ASSERT_TRUE(einsum->getPlan().exact_contraction.has_value());
    ASSERT_EQ(einsum->getPlan().exact_contraction->steps.size(), 4u);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::EXACT_CONTRACTION);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 4);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {8, 18, 18, 42});
}

TEST(EinsumExecution, SixOperandBridgeGemmChainExecutesSelectedTree) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({2, 2}, {1, 2, 3, 4}, stream);
    Tensor b = makeGpuTensor({2, 2}, {1, 0, 0, 1}, stream);
    Tensor c = makeGpuTensor({2, 2}, {2, 0, 0, 3}, stream);
    Tensor d = makeGpuTensor({2, 2}, {1, 0, 0, 1}, stream);
    Tensor e = makeGpuTensor({2, 2}, {1, 1, 1, 0}, stream);
    Tensor f = makeGpuTensor({2, 2}, {1, 2, 0, 1}, stream);

    auto einsum = Einsum("ij,jk,kl,lm,mn,no->io").stamp({a, b, c, d, e, f}, stream);
    ASSERT_TRUE(einsum->getPlan().exact_contraction.has_value());
    const EinsumExactContractionPlan& bridged = *einsum->getPlan().exact_contraction;
    EXPECT_EQ(bridged.planning_mode, EinsumContractionPlanningMode::SIX_OPERAND_BRIDGE);
    ASSERT_EQ(bridged.steps.size(), 5u);
    EXPECT_EQ(bridged.steps.back().result_source_mask, 63u);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::EXACT_CONTRACTION);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 5);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {8, 18, 18, 42});
}

TEST(EinsumExecution, SevenOperandBeamPlanExecutesSelectedContractionTree) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({2, 2}, {1, 2, 3, 4}, stream);
    Tensor b = makeGpuTensor({2, 2}, {1, 0, 0, 1}, stream);
    Tensor c = makeGpuTensor({2, 2}, {2, 0, 0, 3}, stream);
    Tensor d = makeGpuTensor({2, 2}, {1, 0, 0, 1}, stream);
    Tensor e = makeGpuTensor({2, 2}, {1, 1, 1, 0}, stream);
    Tensor f = makeGpuTensor({2, 2}, {1, 2, 0, 1}, stream);
    Tensor g = makeGpuTensor({2, 2}, {1, 0, 0, 1}, stream);

    auto einsum = Einsum("ij,jk,kl,lm,mn,no,op->ip").stamp({a, b, c, d, e, f, g}, stream);
    EXPECT_FALSE(einsum->getPlan().exact_contraction.has_value());
    ASSERT_TRUE(einsum->getPlan().beam_contraction.has_value());
    ASSERT_EQ(einsum->getPlan().beam_contraction->steps.size(), 6u);
    EXPECT_EQ(einsum->getPlan().beam_contraction->steps.back().result_source_mask, 127u);

    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::BEAM_CONTRACTION);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 6);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {8, 18, 18, 42});
}

TEST(EinsumExecution, EightOperandBeamPlanExecutesBeyondFirstBeamDepth) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::vector<Tensor> inputs;
    inputs.reserve(8);
    for (int operand = 0; operand < 8; ++operand) {
        inputs.push_back(makeGpuTensor({2, 2}, {1, 0, 0, 1}, stream));
    }

    auto einsum = Einsum("ij,jk,kl,lm,mn,no,op,pq->iq").stamp(inputs, stream);
    ASSERT_TRUE(einsum->getPlan().beam_contraction.has_value());
    const EinsumBeamContractionPlan& beam = *einsum->getPlan().beam_contraction;
    EXPECT_EQ(beam.beam_levels, 3u);
    ASSERT_EQ(beam.steps.size(), 7u);
    EXPECT_EQ(beam.steps.back().result_source_mask, 255u);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::BEAM_CONTRACTION);
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 7);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {1, 0, 0, 1});
}

TEST(EinsumExecution, SevenOperandBeamBranchingTreeUsesExpressionHelperLane) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor ab = makeGpuTensor({2, 2}, std::vector<float>(4, 1.0f), stream);
    Tensor bc = makeGpuTensor({2, 2}, std::vector<float>(4, 1.0f), stream);
    Tensor de = makeGpuTensor({2, 2}, std::vector<float>(4, 1.0f), stream);
    Tensor ef = makeGpuTensor({2, 2}, std::vector<float>(4, 1.0f), stream);
    Tensor gh = makeGpuTensor({2, 2}, std::vector<float>(4, 1.0f), stream);
    Tensor hi = makeGpuTensor({2, 2}, std::vector<float>(4, 1.0f), stream);
    Tensor cdfg = makeGpuTensor({2, 2, 2, 2}, std::vector<float>(16, 1.0f), stream);

    Einsum operation("ab,bc,de,ef,gh,hi,cdfg->ai");
    auto optimized = operation.stamp({ab, bc, de, ef, gh, hi, cdfg}, stream);
    auto reference = operation.stampGenericReference({ab, bc, de, ef, gh, hi, cdfg}, stream);

    ASSERT_TRUE(optimized->getPlan().beam_contraction.has_value());
    const EinsumBeamContractionPlan& beam = *optimized->getPlan().beam_contraction;
    ASSERT_EQ(beam.steps.size(), 6u);
    // The selected tree builds three independent two-operand branches before
    // joining them through the rank-four connector. Expression owns the actual
    // concurrency and assigns at least one branch to a helper lane.
    EXPECT_EQ(beam.steps[0].result_source_mask, 3u);
    EXPECT_EQ(beam.steps[1].result_source_mask, 12u);
    EXPECT_EQ(beam.steps[2].result_source_mask, 48u);
    EXPECT_EQ(optimized->getExecutionPath(), EinsumExecutionPath::BEAM_CONTRACTION);
    const std::vector<StampedMatmulStageDiagnostic> matmul_stages =
        optimized->getExpressionMatmulStageDiagnostics();
    ASSERT_EQ(matmul_stages.size(), 6u);
    EXPECT_TRUE(std::any_of(matmul_stages.begin(), matmul_stages.end(), [](const auto& stage) {
        return stage.lane_index > 0;
    }));
    EXPECT_EQ(reference->getExecutionPath(), EinsumExecutionPath::GENERIC);

    optimized->run();
    reference->run();
    expectNear(copyToCpu(optimized->getOutputTensor(), stream),
               copyToCpu(reference->getOutputTensor(), stream));
}

TEST(EinsumExecution, SevenOperandBeamTreeExecutesLocalReductionAndBatchBroadcast) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor bxij = makeGpuTensor({2, 2, 2, 2}, std::vector<float>(16, 1.0f), stream);
    Tensor bjk = makeGpuTensor({2, 2, 2}, std::vector<float>(8, 1.0f), stream);
    Tensor kl = makeGpuTensor({2, 2}, std::vector<float>(4, 1.0f), stream);
    Tensor lm = makeGpuTensor({2, 2}, std::vector<float>(4, 1.0f), stream);
    Tensor mn = makeGpuTensor({2, 2}, std::vector<float>(4, 1.0f), stream);
    Tensor no = makeGpuTensor({2, 2}, std::vector<float>(4, 1.0f), stream);
    Tensor op = makeGpuTensor({2, 2}, std::vector<float>(4, 1.0f), stream);

    Einsum operation("bxij,bjk,kl,lm,mn,no,op->bip");
    auto optimized = operation.stamp({bxij, bjk, kl, lm, mn, no, op}, stream);
    auto reference = operation.stampGenericReference({bxij, bjk, kl, lm, mn, no, op}, stream);

    ASSERT_TRUE(optimized->getPlan().beam_contraction.has_value());
    EXPECT_EQ(optimized->getExecutionPath(), EinsumExecutionPath::BEAM_CONTRACTION);
    EXPECT_TRUE(optimized->usesStandaloneReduction());
    EXPECT_TRUE(optimized->usesStridedBatchedGemm());
    const std::vector<std::string> stage_kinds = optimized->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 6);
    EXPECT_GT(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);
    EXPECT_EQ(reference->getExecutionPath(), EinsumExecutionPath::GENERIC);

    optimized->run();
    reference->run();
    expectNear(copyToCpu(optimized->getOutputTensor(), stream),
               copyToCpu(reference->getOutputTensor(), stream));
}

TEST(EinsumExecution, ExactFiveOperandBranchingTreeExecutesIndependentBranchesBeforeJoin) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({2, 3}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor b = makeGpuTensor({3, 2}, {1, 0, 2, 1, 0, 1}, stream);
    Tensor d_to_e = makeGpuTensor({2, 3}, {1, 2, 0, 0, 1, 3}, stream);
    Tensor e_to_f = makeGpuTensor({3, 2}, {1, 2, 0, 1, 2, 0}, stream);
    Tensor c_to_d = makeGpuTensor({2, 2}, {1, 1, 0, 2}, stream);

    auto einsum = Einsum("ab,bc,de,ef,cd->af").stamp({a, b, d_to_e, e_to_f, c_to_d}, stream);
    ASSERT_TRUE(einsum->getPlan().exact_contraction.has_value());
    const EinsumExactContractionPlan& exact = *einsum->getPlan().exact_contraction;
    ASSERT_EQ(exact.steps.size(), 4u);
    // The selected postorder tree first builds the two independent chain
    // branches {de,ef} and {ab,bc}, then joins them through cd.
    EXPECT_EQ(exact.steps[0].result_source_mask, 12u);
    EXPECT_EQ(exact.steps[1].result_source_mask, 3u);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::EXACT_CONTRACTION);
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 4);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {95, 35, 230, 92});
}

TEST(EinsumExecution, ExactFourOperandBatchedGemmChainUsesStridedBatchedExecution) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({2, 2, 2},
                             {1, 2, 3, 4,
                              2, 0, 1, 3},
                             stream);
    Tensor b = makeGpuTensor({2, 2, 2},
                             {1, 0, 0, 2,
                              2, 1, 0, 1},
                             stream);
    Tensor c = makeGpuTensor({2, 2, 2},
                             {1, 1, 0, 1,
                              1, 0, 1, 1},
                             stream);
    Tensor d = makeGpuTensor({2, 2, 2},
                             {2, 0, 1, 1,
                              1, 2, 0, 1},
                             stream);

    auto einsum = Einsum("bij,bjk,bkl,blm->bim").stamp({a, b, c, d}, stream);
    ASSERT_TRUE(einsum->getPlan().exact_contraction.has_value());
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::EXACT_CONTRACTION);
    EXPECT_TRUE(einsum->usesStridedBatchedGemm());
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 3);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {7, 5, 17, 11, 6, 14, 6, 16});
}

TEST(EinsumExecution, ExactFourOperandDiagonalChainPreservesZeroCopyDiagonalWhenBlasAddressable) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor diagonal = makeGpuTensor({2, 2, 3},
                                    {1, 2, 3, 4, 5, 6,
                                     7, 8, 9, 10, 11, 12},
                                    stream);
    Tensor b = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor c = makeGpuTensor({2, 2}, {1, 0, 0, 1}, stream);
    Tensor d = makeGpuTensor({2, 2}, {2, 1, 1, 3}, stream);

    auto einsum = Einsum("iik,kj,jl,lm->im").stamp({diagonal, b, c, d}, stream);
    ASSERT_TRUE(einsum->getPlan().exact_contraction.has_value());
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::EXACT_CONTRACTION);
    EXPECT_FALSE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 3);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {72, 106, 342, 511});
}

TEST(EinsumExecution, ExactFourOperandTreeComposesOperandLocalCubReductionWithGemmChain) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({2, 2, 3},
                             {1, 2, 3, 4, 5, 6,
                              7, 8, 9, 10, 11, 12},
                             stream);
    Tensor b = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor c = makeGpuTensor({2, 2}, {1, 0, 0, 1}, stream);
    Tensor d = makeGpuTensor({2, 2}, {2, 1, 1, 3}, stream);

    auto einsum = Einsum("irk,kj,jl,lm->im").stamp({a, b, c, d}, stream);
    ASSERT_TRUE(einsum->getPlan().exact_contraction.has_value());
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::EXACT_CONTRACTION);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 3);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 0);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {234, 347, 594, 887});
}

TEST(EinsumExecution, ExactFourOperandTreeComposesSharedKBroadcastPairProductAndGemmChain) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({2, 1}, {2, 3}, stream);
    Tensor b = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor c = makeGpuTensor({2, 2}, {1, 0, 0, 1}, stream);
    Tensor d = makeGpuTensor({2, 2}, {2, 1, 1, 3}, stream);

    auto einsum = Einsum("ik,kj,jl,lm->im").stamp({a, b, c, d}, stream);
    ASSERT_TRUE(einsum->getPlan().exact_contraction.has_value());
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::EXACT_CONTRACTION);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 2);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {60, 90, 90, 135});
}

TEST(EinsumExecution, ExactFourOperandTreeHonorsNonCanonicalFinalOutputOrder) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({2, 3}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor b = makeGpuTensor({3, 2}, {1, 0, 2, 1, 0, 1}, stream);
    Tensor c = makeGpuTensor({2, 3}, {1, 2, 0, 0, 1, 3}, stream);
    Tensor d = makeGpuTensor({3, 2}, {1, 2, 0, 1, 2, 0}, stream);

    auto einsum = Einsum("ab,bc,cd,de->ea").stamp({a, b, c, d}, stream);
    ASSERT_TRUE(einsum->getPlan().exact_contraction.has_value());
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::EXACT_CONTRACTION);
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{2, 2}));
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 3);

    einsum->run();
    // Requested e,a order is the transpose of the natural a,e chain result.
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {35, 80, 25, 67});
}

// "ijk->ki" reduces the input's bytes in physical order (the dense [i, j, k] over j, no input copy), then a DenseCopy
// stage writes the [i, k] result rotated into the [k, i] output.
TEST(EinsumExecution, UnaryPermutationAndReductionReducesTheBytesThenCopiesTheResultRotated) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor input = makeGpuTensor({2, 3, 2},
                                 {1, 2,
                                  3, 4,
                                  5, 6,
                                  7, 8,
                                  9, 10,
                                  11, 12},
                                 stream);

    auto einsum = Einsum("ijk->ki").stamp({input}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GENERIC);
    EXPECT_EQ(einsum->getGenericExecutionReason(), EinsumGenericExecutionReason::UNARY_DIRECT);
    EXPECT_FALSE(einsum->isWholeEquationGenericFallback());
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    ASSERT_TRUE(einsum->getStandaloneReductionPath().has_value());
    EXPECT_EQ(einsum->getStandaloneReductionPath().value(), ReductionLayout::MiddleBlock);
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{2, 2}));
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "DenseCopy"), 1);
    const std::vector<StampedReductionStageDiagnostic> reductions = einsum->getStandaloneReductionDiagnostics();
    ASSERT_EQ(reductions.size(), 1u);
    EXPECT_EQ(reductions[0].input_dimensions, (std::vector<uint64_t>{2, 3, 2}));
    EXPECT_EQ(reductions[0].input_strides_elements, (std::vector<uint64_t>{6, 2, 1}));

    einsum->run();
    // k-major, i-minor output after summing j.
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {9, 27, 12, 30});
}

TEST(EinsumExecution, DiagonalFullReductionUsesCubAndMapsLogicalScalarToPhysicalOne) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor input = makeGpuTensor({3, 3},
                                 {1, 2, 3,
                                  4, 5, 6,
                                  7, 8, 9},
                                 stream);

    auto einsum = Einsum("ii->").stamp({input}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GENERIC);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    ASSERT_TRUE(einsum->getStandaloneReductionPath().has_value());
    EXPECT_EQ(einsum->getStandaloneReductionPath().value(), ReductionLayout::SingleOutput);
    EXPECT_TRUE(einsum->getPlan().equation.output_dimensions.empty());
    EXPECT_EQ(einsum->getOutputTensor().getDimensions(), (std::vector<uint64_t>{1}));

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {15});
}

TEST(EinsumExecution, FullyBroadcastSharedContractionReducesBeforePairProduct) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 1}, {2, 3}, stream);
    Tensor rhs = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("ik,kj->ij").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::PAIR_PRODUCT);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getStandaloneReductionPaths().size(), 1u);
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 1);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {18, 24, 27, 36});
}

TEST(EinsumExecution, PartialSharedContractionBroadcastReducesBeforeRemainingGemm) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 1, 2}, {1, 2, 3, 4}, stream);
    Tensor rhs = makeGpuTensor({3, 2, 2},
                               {1, 2, 3, 4,
                                5, 6, 7, 8,
                                9, 10, 11, 12},
                               stream);

    auto einsum = Einsum("ikl,klj->ij").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::GEMM);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getStandaloneReductionPaths().size(), 1u);
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 1);

    einsum->run();
    // sum_k(rhs)=[[15,18],[21,24]], then lhs[:,0,:] @ sum_k(rhs).
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {57, 66, 129, 150});
}

TEST(EinsumExecution, OppositeSharedBroadcastsNormalizeEveryKBeforePairProduct) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 1, 2}, {1, 2, 3, 4}, stream);
    Tensor rhs = makeGpuTensor({3, 1, 2}, {1, 2, 3, 4, 5, 6}, stream);

    auto einsum = Einsum("ikl,klj->ij").stamp({lhs, rhs}, stream);
    EXPECT_EQ(einsum->getExecutionPath(), EinsumExecutionPath::PAIR_PRODUCT);
    EXPECT_TRUE(einsum->usesStandaloneReduction());
    EXPECT_EQ(einsum->getStandaloneReductionPaths().size(), 2u);
    const std::vector<std::string> stage_kinds = einsum->getExpressionStageKindNames();
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Reduction"), 2);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "Matmul"), 0);
    EXPECT_EQ(std::count(stage_kinds.begin(), stage_kinds.end(), "FusedKernel"), 1);

    einsum->run();
    // lhs: reduce l -> [3,7], rhs: reduce k -> [9,12], then outer product.
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), {27, 36, 63, 84});
}

TEST(EinsumExecution, WritesIntoPreallocatedThorOutput) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 3}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor rhs = makeGpuTensor({3, 2}, {7, 8, 9, 10, 11, 12}, stream);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 2}));
    void* expected_ptr = output.getMemPtr<void>();

    auto einsum = Einsum("ik,kj->ij").stamp({lhs, rhs}, output, stream);
    EXPECT_EQ(einsum->getOutputTensor().getMemPtr<void>(), expected_ptr);

    einsum->run();
    expectNear(copyToCpu(output, stream), {58, 64, 139, 154});
}

TEST(EinsumExecution, RejectsOutputThatOverlapsAnInput) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs = makeGpuTensor({2, 2}, {1, 2, 3, 4}, stream);
    Tensor rhs = makeGpuTensor({2, 2}, {5, 6, 7, 8}, stream);

    EXPECT_THROW((void)Einsum("ik,kj->ij").stamp({lhs, rhs}, lhs, stream), std::invalid_argument);
}

TEST(EinsumExecution, CommonTwoToTenOperandFamiliesSelectOptimizedPlansWithoutGenericPairSteps) {
    struct AuditCase {
        const char* equation;
        std::vector<std::vector<uint64_t>> dimensions;
    };
    const std::vector<AuditCase> cases = {
        {"ik,kj->ij", {{3, 4}, {4, 5}}},
        {"bij,bjk->bik", {{2, 3, 4}, {2, 4, 5}}},
        {"iik,kj->ij", {{3, 3, 4}, {4, 5}}},
        {"i,j->ij", {{3}, {4}}},
        {"ir,sj->ij", {{3, 2}, {5, 4}}},
        {"ab,bc,cd->ad", {{2, 3}, {3, 4}, {4, 5}}},
        {"ab,bc,cd,de->ae", {{2, 3}, {3, 4}, {4, 5}, {5, 2}}},
        {"ab,bc,cd,de,ef->af", {{2, 3}, {3, 4}, {4, 5}, {5, 3}, {3, 2}}},
        {"ab,bc,cd,de,ef,fg->ag", {{2, 3}, {3, 4}, {4, 5}, {5, 3}, {3, 4}, {4, 2}}},
        {"ab,bc,cd,de,ef,fg,gh->ah",
         {{2, 3}, {3, 4}, {4, 5}, {5, 3}, {3, 4}, {4, 5}, {5, 2}}},
        {"zab,zbc,zcd,zde,zef,zfg,zgh->zah",
         {{2, 3, 4}, {2, 4, 5}, {2, 5, 3}, {2, 3, 4}, {2, 4, 5}, {2, 5, 3}, {2, 3, 4}}},
        {"ab,bc,cd,de,ef,fg,bg->ae",
         {{3, 3}, {3, 3}, {3, 3}, {3, 3}, {3, 3}, {3, 3}, {3, 3}}},
        {"bxij,bjk,kl,lm,mn,no,op->bip",
         {{2, 3, 4, 5}, {2, 5, 3}, {3, 4}, {4, 3}, {3, 5}, {5, 3}, {3, 4}}},
        {"ab,bc,cd,de,ef,fg,gh,hi,ij,jk->ak",
         {{2, 3}, {3, 4}, {4, 5}, {5, 3}, {3, 4}, {4, 5}, {5, 3}, {3, 4}, {4, 5}, {5, 2}}},
    };

    for (const AuditCase& test_case : cases) {
        // This is a planner-family audit. Full optimized lowering/execution for
        // every operand count is covered by the randomized differential test
        // below, so avoid paying Expression compilation/stamping cost here.
        const EinsumPlan plan = EinsumPlanner::parseAndPlan(test_case.equation, test_case.dimensions);

        const auto assert_no_generic_pair_steps = [&](const auto& contraction) {
            for (const EinsumExactContractionStep& step : contraction.steps) {
                EXPECT_NE(step.physical_candidate.kind, EinsumPlanKind::GENERAL)
                    << "equation=" << test_case.equation
                    << " result_mask=" << step.result_source_mask;
            }
        };
        if (plan.pair_contraction.has_value()) {
            EXPECT_NE(plan.pair_contraction->kind, EinsumPlanKind::GENERAL)
                << "equation=" << test_case.equation;
        }
        if (plan.exact_contraction.has_value()) {
            assert_no_generic_pair_steps(*plan.exact_contraction);
        }
        if (plan.beam_contraction.has_value()) {
            assert_no_generic_pair_steps(*plan.beam_contraction);
        }

        if (test_case.dimensions.size() >= 3 && test_case.dimensions.size() <= 6) {
            EXPECT_TRUE(plan.exact_contraction.has_value()) << "equation=" << test_case.equation;
        } else if (test_case.dimensions.size() >= 7) {
            EXPECT_TRUE(plan.beam_contraction.has_value()) << "equation=" << test_case.equation;
        }
    }
}

TEST(EinsumExecution, GenericReferenceExplicitlyBypassesSelectedExactTree) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({2, 3}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor b = makeGpuTensor({3, 2}, {1, 0, 2, 1, 0, 1}, stream);
    Tensor c = makeGpuTensor({2, 2}, {2, 1, 1, 3}, stream);

    Einsum operation("ab,bc,cd->ad");
    auto optimized = operation.stamp({a, b, c}, stream);
    auto reference = operation.stampGenericReference({a, b, c}, stream);
    ASSERT_TRUE(optimized->getPlan().exact_contraction.has_value());
    ASSERT_TRUE(reference->getPlan().exact_contraction.has_value());
    EXPECT_EQ(optimized->getExecutionPath(), EinsumExecutionPath::EXACT_CONTRACTION);
    EXPECT_EQ(optimized->getGenericExecutionReason(), EinsumGenericExecutionReason::NONE);
    EXPECT_FALSE(optimized->isWholeEquationGenericFallback());
    EXPECT_EQ(reference->getExecutionPath(), EinsumExecutionPath::GENERIC);
    EXPECT_EQ(reference->getGenericExecutionReason(), EinsumGenericExecutionReason::EXPLICIT_REFERENCE);
    EXPECT_FALSE(reference->isWholeEquationGenericFallback());

    optimized->run();
    reference->run();
    expectNear(copyToCpu(optimized->getOutputTensor(), stream),
               copyToCpu(reference->getOutputTensor(), stream));
}

TEST(EinsumExecution, ContractionTreePreservesPairLocalSingletonBatchUntilLaterBroadcast) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    // This is the first failing case found by the randomized 2-10 operand
    // differential stress run from THOR_EINSUM_RANDOM_DIFFERENTIAL_SEED=
    // 0xE15A0304 with 10 runs per operand count.  The first selected pair is
    // operands 1 and 2.  Their shared e extent is locally 1 even though the
    // whole equation resolves e to 2 because operand 0 supplies the later
    // non-singleton broadcast extent.
    const std::string equation = "efaba,bec,cde->ade";
    const std::vector<std::vector<uint64_t>> dimensions = {
        {2, 2, 2, 2, 2},
        {2, 1, 2},
        {2, 2, 1},
    };
    std::mt19937 rng(0x305u);
    std::vector<Tensor> inputs;
    for (const auto& operand_dimensions : dimensions) {
        size_t element_count = 1;
        for (uint64_t dimension : operand_dimensions) {
            element_count *= static_cast<size_t>(dimension);
        }
        inputs.push_back(
            makeGpuTensor(operand_dimensions, randomSmallValues(element_count, rng), stream));
    }

    Einsum operation(equation);
    auto optimized = operation.stamp(inputs, stream);
    auto reference = operation.stampGenericReference(inputs, stream);
    ASSERT_TRUE(optimized->getPlan().exact_contraction.has_value());
    ASSERT_EQ(optimized->getPlan().exact_contraction->steps.size(), 2u);

    const EinsumExactContractionStep& first_step =
        optimized->getPlan().exact_contraction->steps.front();
    EXPECT_EQ(first_step.lhs_source_mask, 2u);
    EXPECT_EQ(first_step.rhs_source_mask, 4u);
    EXPECT_EQ(first_step.physical_candidate.kind, EinsumPlanKind::BATCHED_GEMM);

    const int32_t batch_label = EinsumParser::labelId('e');
    const auto batch_axis = std::find(first_step.physical_candidate.result.labels.begin(),
                                      first_step.physical_candidate.result.labels.end(),
                                      batch_label);
    ASSERT_NE(batch_axis, first_step.physical_candidate.result.labels.end());
    const size_t batch_axis_index = static_cast<size_t>(
        batch_axis - first_step.physical_candidate.result.labels.begin());
    EXPECT_EQ(first_step.physical_candidate.result.dimensions[batch_axis_index], 1u);
    EXPECT_EQ(optimized->getPlan().equation.label_dimensions[static_cast<size_t>(batch_label)], 2u);

    optimized->run();
    reference->run();
    expectNear(copyToCpu(optimized->getOutputTensor(), stream),
               copyToCpu(reference->getOutputTensor(), stream),
               1.0e-4f);
}

TEST(EinsumExecution, UnsupportedDiagonalPreReductionMaterializesOperandBeforeReduction) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const std::string equation = "bae,fbefc,edc->ade";
    const std::vector<std::vector<uint64_t>> dimensions = {
        {2, 2, 2},
        {2, 2, 2, 2, 2},
        {1, 2, 2},
    };
    std::vector<std::vector<float>> input_values;
    input_values.reserve(dimensions.size());
    for (size_t operand = 0; operand < dimensions.size(); ++operand) {
        size_t element_count = 1;
        for (uint64_t dimension : dimensions[operand]) {
            element_count *= static_cast<size_t>(dimension);
        }
        std::vector<float> values(element_count);
        for (size_t element = 0; element < element_count; ++element) {
            const int centered = static_cast<int>((element + 3 * operand) % 11) - 5;
            values[element] = static_cast<float>(centered) * 0.125f;
        }
        input_values.push_back(std::move(values));
    }

    std::vector<Tensor> inputs = makeGpuTensors(dimensions, input_values, stream);
    const std::vector<float> reference_values =
        evaluateEinsumOnHost(equation, dimensions, input_values);

    auto einsum = Einsum(equation).stamp(inputs, stream);
    EXPECT_NE(einsum->getExecutionPath(), EinsumExecutionPath::GENERIC);
    EXPECT_EQ(einsum->getGenericExecutionReason(), EinsumGenericExecutionReason::NONE);
    expectEinsumViewGateNoLegacyMapper(*einsum, "equation=" + equation);

    // fbefc diagonalizes to logical [f,b,e,c] with strides [18,8,4,1].
    // Reducing f directly would require the benchmark-only arbitrary mapper
    // because retained [b,e,c] contains internal gaps. Einsum should instead
    // materialize that operand to dense [8,4,2,1] storage before reduction.
    bool found_materialized_diagonal_reduction = false;
    for (const StampedReductionStageDiagnostic& reduction : einsum->getStandaloneReductionDiagnostics()) {
        if (reduction.input_dimensions == (std::vector<uint64_t>{2, 2, 2, 2})
            && reduction.input_strides_elements == (std::vector<uint64_t>{8, 4, 2, 1})
            && reduction.reduction_axes == (std::vector<uint64_t>{0})) {
            found_materialized_diagonal_reduction = true;
        }
    }
    EXPECT_TRUE(found_materialized_diagonal_reduction);

    einsum->run();
    expectNear(copyToCpu(einsum->getOutputTensor(), stream), reference_values, 1.0e-4f);
}

TEST(EinsumExecution, RandomizedTwoToTenOperandNetworksMatchHostReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const uint32_t seed = randomizedEinsumDifferentialSeed();
    const int runs_per_operand_count = randomizedEinsumDifferentialRunsPerOperandCount();
    std::mt19937 rng(seed);

    for (size_t operand_count = 2; operand_count <= 10; ++operand_count) {
        for (int trial = 0; trial < runs_per_operand_count; ++trial) {
            const RandomizedEinsumDifferentialCase test_case =
                makeRandomizedEinsumDifferentialCase(operand_count, trial, rng);

            try {
                std::vector<std::vector<float>> input_values;
                input_values.reserve(operand_count);
                for (const auto& dimensions : test_case.dimensions) {
                    size_t element_count = 1;
                    for (uint64_t dimension : dimensions) {
                        element_count *= static_cast<size_t>(dimension);
                    }
                    input_values.push_back(randomSmallValues(element_count, rng));
                }
                std::vector<Tensor> inputs = makeGpuTensors(test_case.dimensions, input_values, stream);
                const std::vector<float> reference_values =
                    evaluateEinsumOnHost(test_case.equation, test_case.dimensions, input_values);

                Einsum operation(test_case.equation);
                auto optimized = operation.stamp(inputs, stream);

                ASSERT_NE(optimized->getExecutionPath(), EinsumExecutionPath::GENERIC)
                    << "Randomized einsum unexpectedly reached generic execution. Reproduce with "
                    << "THOR_EINSUM_RANDOM_DIFFERENTIAL_SEED=" << seed
                    << " THOR_EINSUM_RANDOM_DIFFERENTIAL_RUNS_PER_OPERAND_COUNT=" << runs_per_operand_count
                    << ". operand_count=" << operand_count << " trial=" << trial
                    << " equation=" << test_case.equation
                    << " dimensions=" << describeDimensions(test_case.dimensions);
                EXPECT_EQ(optimized->getGenericExecutionReason(), EinsumGenericExecutionReason::NONE);
                EXPECT_FALSE(optimized->isWholeEquationGenericFallback());
                if (operand_count >= 3 && operand_count <= 6) {
                    ASSERT_TRUE(optimized->getPlan().exact_contraction.has_value())
                        << "equation=" << test_case.equation;
                } else if (operand_count >= 7) {
                    ASSERT_TRUE(optimized->getPlan().beam_contraction.has_value())
                        << "equation=" << test_case.equation;
                }

                const auto assert_no_generic_pair_steps = [&](const auto& contraction) {
                    for (const EinsumExactContractionStep& step : contraction.steps) {
                        ASSERT_NE(step.physical_candidate.kind, EinsumPlanKind::GENERAL)
                            << "equation=" << test_case.equation
                            << " result_mask=" << step.result_source_mask;
                    }
                };
                if (optimized->getPlan().exact_contraction.has_value()) {
                    assert_no_generic_pair_steps(*optimized->getPlan().exact_contraction);
                }
                if (optimized->getPlan().beam_contraction.has_value()) {
                    assert_no_generic_pair_steps(*optimized->getPlan().beam_contraction);
                }

                expectEinsumViewGateNoLegacyMapper(
                    *optimized,
                    "randomized equation=" + test_case.equation +
                        " dimensions=" + describeDimensions(test_case.dimensions));

                optimized->run();
                const std::vector<float> optimized_values = copyToCpu(optimized->getOutputTensor(), stream);
                ASSERT_EQ(optimized_values.size(), reference_values.size())
                    << "equation=" << test_case.equation;
                for (size_t element = 0; element < optimized_values.size(); ++element) {
                    const float expected = reference_values[element];
                    const float tolerance = 5.0e-4f + 5.0e-4f * std::abs(expected);
                    if (std::abs(optimized_values[element] - expected) > tolerance) {
                        FAIL() << "Randomized einsum differential mismatch. Reproduce with "
                               << "THOR_EINSUM_RANDOM_DIFFERENTIAL_SEED=" << seed
                               << " THOR_EINSUM_RANDOM_DIFFERENTIAL_RUNS_PER_OPERAND_COUNT="
                               << runs_per_operand_count << ". operand_count=" << operand_count
                               << " trial=" << trial << " equation=" << test_case.equation
                               << " dimensions=" << describeDimensions(test_case.dimensions)
                               << " element=" << element << " actual=" << optimized_values[element]
                               << " expected=" << expected << " tolerance=" << tolerance;
                    }
                }
            } catch (const std::exception& error) {
                FAIL() << "Randomized einsum differential threw an exception. Reproduce with "
                       << "THOR_EINSUM_RANDOM_DIFFERENTIAL_SEED=" << seed
                       << " THOR_EINSUM_RANDOM_DIFFERENTIAL_RUNS_PER_OPERAND_COUNT="
                       << runs_per_operand_count << ". operand_count=" << operand_count
                       << " trial=" << trial << " equation=" << test_case.equation
                       << " dimensions=" << describeDimensions(test_case.dimensions)
                       << " exception=" << error.what();
            }
        }
    }
}
