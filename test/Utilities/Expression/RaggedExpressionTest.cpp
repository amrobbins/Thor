#include "test/Utilities/TensorOperations/CopyConvertingAcrossPlacements.h"
#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "Utilities/Expression/RaggedExpression.h"
#include "test/Utilities/Expression/AutoDiffTestSupport.h"

#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Common/CudnnFrontendPlan.h"

#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/RaggedTailPoison.h"
#include "Utilities/TensorOperations/Reduction/Planner/DenseReductionSelectionCache.h"

#include "cuda_runtime.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <unordered_map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

RaggedTensorDescriptor makeDescriptor(DataType values_dtype = DataType::FP32,
                                      std::vector<uint64_t> trailing_dimensions = {4},
                                      uint64_t batch_size = 3,
                                      uint64_t max_total_values = 9,
                                      DataType offsets_dtype = DataType::UINT32) {
    return RaggedTensorDescriptor(values_dtype,
                                  trailing_dimensions,
                                  batch_size,
                                  max_total_values,
                                  max_total_values,
                                  offsets_dtype);
}

ExprNode outputNode(const Expression& expression) {
    const PhysicalExpression physical = expression.expression();
    return physical.nodes.at(physical.output_node);
}

struct MarkedValueNodes {
    ExprNode marker;
    ExprNode values;
};

MarkedValueNodes markedValueNodes(const Expression& expression) {
    const PhysicalExpression physical = expression.expression();
    const ExprNode marker = physical.nodes.at(physical.output_node);
    if (marker.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
        throw std::runtime_error("test expected a ragged runtime extent marker.");
    }
    return MarkedValueNodes{marker, physical.nodes.at(marker.lhs)};
}

#define REQUIRE_CUDA_DEVICE()                                                                                          \
    do {                                                                                                                \
        int cuda_device_count_for_test = 0;                                                                             \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test);                       \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {                                    \
            GTEST_SKIP() << "CUDA device is required for ragged expression execution tests.";                          \
        }                                                                                                               \
    } while (false)

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

uint64_t tensorNumel(const Tensor& tensor) {
    uint64_t numel = 1;
    for (uint64_t dim : tensor.getDimensions()) {
        numel *= dim;
    }
    return numel;
}

template <typename T>
DataType dtypeFor();

template <>
DataType dtypeFor<float>() {
    return DataType::FP32;
}

template <>
DataType dtypeFor<uint32_t>() {
    return DataType::UINT32;
}

template <>
DataType dtypeFor<uint64_t>() {
    return DataType::UINT64;
}

template <typename T>
Tensor makeGpuTensor(const std::vector<uint64_t>& dims, const std::vector<T>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtypeFor<T>(), dims));
    if (tensorNumel(cpu) != values.size()) {
        throw std::runtime_error("makeGpuTensor value count mismatch.");
    }
    T* ptr = cpu.getMemPtr<T>();
    for (size_t i = 0; i < values.size(); ++i) {
        ptr[i] = values[i];
    }

    Tensor gpu(gpuPlacement, TensorDescriptor(dtypeFor<T>(), dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

template <typename T>
void overwriteGpuTensor(Tensor& gpu, const std::vector<T>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtypeFor<T>(), gpu.getDimensions()));
    if (tensorNumel(cpu) != values.size()) {
        throw std::runtime_error("overwriteGpuTensor value count mismatch.");
    }
    T* ptr = cpu.getMemPtr<T>();
    for (size_t i = 0; i < values.size(); ++i) {
        ptr[i] = values[i];
    }
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
}


Tensor makeGpuTensorFromFloats(const std::vector<uint64_t>& dims,
                               const std::vector<float>& values,
                               DataType dtype,
                               Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtype, dims));
    if (tensorNumel(cpu) != values.size()) {
        throw std::runtime_error("makeGpuTensorFromFloats value count mismatch.");
    }
    switch (dtype) {
        case DataType::FP16: {
            __half* ptr = cpu.getMemPtr<__half>();
            for (size_t i = 0; i < values.size(); ++i) ptr[i] = __float2half(values[i]);
            break;
        }
        case DataType::BF16: {
            __nv_bfloat16* ptr = cpu.getMemPtr<__nv_bfloat16>();
            for (size_t i = 0; i < values.size(); ++i) ptr[i] = __float2bfloat16(values[i]);
            break;
        }
        case DataType::FP32: {
            float* ptr = cpu.getMemPtr<float>();
            for (size_t i = 0; i < values.size(); ++i) ptr[i] = values[i];
            break;
        }
        default:
            throw std::runtime_error("makeGpuTensorFromFloats test helper supports FP16/BF16/FP32 only.");
    }

    Tensor gpu(gpuPlacement, TensorDescriptor(dtype, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> copyToCpuFloatValues(const Tensor& gpu, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, gpu.getDimensions()));
    copyConvertingAcrossPlacements(cpu, gpu, stream);
    const float* ptr = cpu.getMemPtr<float>();
    return std::vector<float>(ptr, ptr + cpu.getTotalNumElements());
}

std::vector<float> copyToCpuValues(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const float* ptr = cpu.getMemPtr<float>();
    return std::vector<float>(ptr, ptr + cpu.getTotalNumElements());
}

void expectNear(const std::vector<float>& actual, const std::vector<float>& expected, float atol = 1.0e-5F) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], atol) << "index " << i;
    }
}

// For a caller-provided output that the test filled with a marker: the first activeElements values are checked always,
// the kept marker past them only when THOR_RAGGED_POISON_TAILS is not 2. At 2 the plan fills a caller's output past
// the active values with NaN before each run (RaggedTailPoison.h): keeping the marker is a stronger promise than the
// ragged contract makes, and the mode checks that nothing relies on it.
void expectNearActiveThenKeptMarker(const std::vector<float>& actual,
                                    const std::vector<float>& expected,
                                    uint64_t activeElements,
                                    float atol) {
    ASSERT_EQ(actual.size(), expected.size());
    ASSERT_LE(activeElements, actual.size());
    const bool callerTailsPoisoned = raggedTailPoison() == RaggedTailPoison::FloatingPointAndCallerOutputs;
    const size_t checked = callerTailsPoisoned ? static_cast<size_t>(activeElements) : actual.size();
    for (size_t i = 0; i < checked; ++i) {
        EXPECT_NEAR(actual[i], expected[i], atol) << "index " << i;
    }
}

void expectNearRelative(const std::vector<float>& actual,
                        const std::vector<float>& expected,
                        float atol,
                        float rtol) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        const float tolerance = std::max(atol, rtol * std::fabs(expected[i]));
        EXPECT_NEAR(actual[i], expected[i], tolerance) << "index " << i;
    }
}

std::vector<float> cpuSegmentSoftmax(const std::vector<float>& values,
                                     const std::vector<uint64_t>& offsets,
                                     bool log_softmax) {
    std::vector<float> output(values.size(), 0.0F);
    if (offsets.empty()) {
        return output;
    }

    for (size_t row = 0; row + 1 < offsets.size(); ++row) {
        const uint64_t begin = offsets[row];
        const uint64_t end = offsets[row + 1];
        if (begin == end) {
            continue;
        }

        float row_max = values.at(begin);
        for (uint64_t i = begin + 1; i < end; ++i) {
            row_max = std::max(row_max, values.at(i));
        }

        double denominator = 0.0;
        for (uint64_t i = begin; i < end; ++i) {
            denominator += std::exp(static_cast<double>(values.at(i) - row_max));
        }
        const double log_denominator = std::log(denominator);

        for (uint64_t i = begin; i < end; ++i) {
            if (log_softmax) {
                output.at(i) = static_cast<float>(static_cast<double>(values.at(i) - row_max) - log_denominator);
            } else {
                output.at(i) = static_cast<float>(std::exp(static_cast<double>(values.at(i) - row_max)) / denominator);
            }
        }
    }
    return output;
}

double cpuWeightedSegmentSoftmaxObjective(const std::vector<float>& values,
                                         const std::vector<uint64_t>& offsets,
                                         const std::vector<float>& upstream,
                                         bool log_softmax) {
    const std::vector<float> output = cpuSegmentSoftmax(values, offsets, log_softmax);
    double objective = 0.0;
    const uint64_t active_values = offsets.empty() ? 0 : offsets.back();
    for (uint64_t i = 0; i < active_values; ++i) {
        objective += static_cast<double>(output.at(i)) * static_cast<double>(upstream.at(i));
    }
    return objective;
}

std::vector<float> finiteDifferenceSegmentSoftmaxGradient(const std::vector<float>& values,
                                                          const std::vector<uint64_t>& offsets,
                                                          const std::vector<float>& upstream,
                                                          bool log_softmax,
                                                          float epsilon = 1.0e-3F) {
    std::vector<float> gradient(values.size(), 0.0F);
    const uint64_t active_values = offsets.empty() ? 0 : offsets.back();
    for (uint64_t i = 0; i < active_values; ++i) {
        std::vector<float> plus = values;
        std::vector<float> minus = values;
        plus.at(i) += epsilon;
        minus.at(i) -= epsilon;
        const double plus_objective = cpuWeightedSegmentSoftmaxObjective(plus, offsets, upstream, log_softmax);
        const double minus_objective = cpuWeightedSegmentSoftmaxObjective(minus, offsets, upstream, log_softmax);
        gradient.at(i) = static_cast<float>((plus_objective - minus_objective) / (2.0 * static_cast<double>(epsilon)));
    }
    return gradient;
}

std::vector<float> cpuVectorSegmentSoftmax(const std::vector<float>& values,
                                           const std::vector<uint64_t>& offsets,
                                           uint64_t elements_per_value,
                                           bool log_softmax) {
    std::vector<float> output(values.size(), 0.0F);
    for (size_t row = 0; row + 1 < offsets.size(); ++row) {
        const uint64_t begin = offsets[row];
        const uint64_t end = offsets[row + 1];
        for (uint64_t component = 0; component < elements_per_value; ++component) {
            if (begin == end) continue;
            float row_max = values.at(begin * elements_per_value + component);
            for (uint64_t value_index = begin + 1; value_index < end; ++value_index) {
                row_max = std::max(row_max, values.at(value_index * elements_per_value + component));
            }
            double denominator = 0.0;
            for (uint64_t value_index = begin; value_index < end; ++value_index) {
                denominator += std::exp(
                    static_cast<double>(values.at(value_index * elements_per_value + component) - row_max));
            }
            const double log_denominator = std::log(denominator);
            for (uint64_t value_index = begin; value_index < end; ++value_index) {
                const double shifted = static_cast<double>(values.at(value_index * elements_per_value + component) - row_max);
                output.at(value_index * elements_per_value + component) = log_softmax
                    ? static_cast<float>(shifted - log_denominator)
                    : static_cast<float>(std::exp(shifted) / denominator);
            }
        }
    }
    return output;
}

double cpuWeightedVectorSegmentSoftmaxObjective(const std::vector<float>& values,
                                                 const std::vector<uint64_t>& offsets,
                                                 uint64_t elements_per_value,
                                                 const std::vector<float>& upstream,
                                                 bool log_softmax) {
    const std::vector<float> output = cpuVectorSegmentSoftmax(values, offsets, elements_per_value, log_softmax);
    double objective = 0.0;
    const uint64_t active_elements = (offsets.empty() ? 0 : offsets.back()) * elements_per_value;
    for (uint64_t i = 0; i < active_elements; ++i) {
        objective += static_cast<double>(output.at(i)) * static_cast<double>(upstream.at(i));
    }
    return objective;
}

std::vector<float> finiteDifferenceVectorSegmentSoftmaxGradient(const std::vector<float>& values,
                                                                const std::vector<uint64_t>& offsets,
                                                                uint64_t elements_per_value,
                                                                const std::vector<float>& upstream,
                                                                bool log_softmax,
                                                                float epsilon = 1.0e-3F) {
    std::vector<float> gradient(values.size(), 0.0F);
    const uint64_t active_elements = (offsets.empty() ? 0 : offsets.back()) * elements_per_value;
    for (uint64_t i = 0; i < active_elements; ++i) {
        std::vector<float> plus = values;
        std::vector<float> minus = values;
        plus.at(i) += epsilon;
        minus.at(i) -= epsilon;
        const double plus_objective =
            cpuWeightedVectorSegmentSoftmaxObjective(plus, offsets, elements_per_value, upstream, log_softmax);
        const double minus_objective =
            cpuWeightedVectorSegmentSoftmaxObjective(minus, offsets, elements_per_value, upstream, log_softmax);
        gradient.at(i) = static_cast<float>((plus_objective - minus_objective) / (2.0 * static_cast<double>(epsilon)));
    }
    return gradient;
}

double cpuWeightedVectorSegmentMinMaxObjective(const std::vector<float>& values,
                                                const std::vector<uint64_t>& offsets,
                                                uint64_t elements_per_value,
                                                const std::vector<float>& upstream,
                                                bool minimum) {
    double objective = 0.0;
    for (size_t row = 0; row + 1 < offsets.size(); ++row) {
        const uint64_t begin = offsets[row];
        const uint64_t end = offsets[row + 1];
        for (uint64_t component = 0; component < elements_per_value; ++component) {
            if (begin == end) continue;
            float winner = values.at(begin * elements_per_value + component);
            for (uint64_t value_index = begin + 1; value_index < end; ++value_index) {
                const float candidate = values.at(value_index * elements_per_value + component);
                winner = minimum ? std::min(winner, candidate) : std::max(winner, candidate);
            }
            objective += static_cast<double>(winner) *
                         static_cast<double>(upstream.at(row * elements_per_value + component));
        }
    }
    return objective;
}

std::vector<float> finiteDifferenceVectorSegmentMinMaxGradient(const std::vector<float>& values,
                                                               const std::vector<uint64_t>& offsets,
                                                               uint64_t elements_per_value,
                                                               const std::vector<float>& upstream,
                                                               bool minimum,
                                                               float epsilon = 1.0e-3F) {
    std::vector<float> gradient(values.size(), 0.0F);
    const uint64_t active_elements = (offsets.empty() ? 0 : offsets.back()) * elements_per_value;
    for (uint64_t i = 0; i < active_elements; ++i) {
        std::vector<float> plus = values;
        std::vector<float> minus = values;
        plus.at(i) += epsilon;
        minus.at(i) -= epsilon;
        const double plus_objective =
            cpuWeightedVectorSegmentMinMaxObjective(plus, offsets, elements_per_value, upstream, minimum);
        const double minus_objective =
            cpuWeightedVectorSegmentMinMaxObjective(minus, offsets, elements_per_value, upstream, minimum);
        gradient.at(i) = static_cast<float>((plus_objective - minus_objective) / (2.0 * static_cast<double>(epsilon)));
    }
    return gradient;
}

double cpuWeightedSegmentMinMaxObjective(const std::vector<float>& values,
                                         const std::vector<uint64_t>& offsets,
                                         const std::vector<float>& upstream,
                                         bool minimum) {
    double objective = 0.0;
    for (size_t row = 0; row + 1 < offsets.size(); ++row) {
        const uint64_t begin = offsets[row];
        const uint64_t end = offsets[row + 1];
        if (begin == end) {
            continue;
        }
        float winner = values.at(begin);
        for (uint64_t i = begin + 1; i < end; ++i) {
            winner = minimum ? std::min(winner, values.at(i)) : std::max(winner, values.at(i));
        }
        objective += static_cast<double>(winner) * static_cast<double>(upstream.at(row));
    }
    return objective;
}

std::vector<float> finiteDifferenceSegmentMinMaxGradient(const std::vector<float>& values,
                                                         const std::vector<uint64_t>& offsets,
                                                         const std::vector<float>& upstream,
                                                         bool minimum,
                                                         float epsilon = 1.0e-3F) {
    std::vector<float> gradient(values.size(), 0.0F);
    const uint64_t active_values = offsets.empty() ? 0 : offsets.back();
    for (uint64_t i = 0; i < active_values; ++i) {
        std::vector<float> plus = values;
        std::vector<float> minus = values;
        plus.at(i) += epsilon;
        minus.at(i) -= epsilon;
        const double plus_objective = cpuWeightedSegmentMinMaxObjective(plus, offsets, upstream, minimum);
        const double minus_objective = cpuWeightedSegmentMinMaxObjective(minus, offsets, upstream, minimum);
        gradient.at(i) = static_cast<float>((plus_objective - minus_objective) / (2.0 * static_cast<double>(epsilon)));
    }
    return gradient;
}

Tensor runExpressionOutput(const Expression& expression,
                           const std::unordered_map<std::string, Tensor>& inputs,
                           const std::string& output_name,
                           Stream& stream,
                           const std::optional<Tensor>& preallocated_output = std::nullopt) {
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{output_name, expression}}).physicalOutputs(), 0);
    std::unordered_map<std::string, Tensor> preallocated;
    if (preallocated_output.has_value()) {
        preallocated.emplace(output_name, preallocated_output.value());
    }
    StampedExecutionPlan plan = equation.stamp(inputs, stream, {}, preallocated);
    plan.run();

    // Keep the stamped plan and its operation-specific temporary storage alive
    // until the enqueued work has completed. In particular, CUB segmented
    // reductions retain their temporary storage through execution. Destroying
    // the plan before synchronization can surface as a cudaFree failure during
    // stack unwinding instead of a useful test failure at the operation site.
    stream.synchronize();
    return plan.output(output_name);
}

Tensor runBackwardOutput(const Expression& forward_expression,
                         const std::unordered_map<std::string, Tensor>& inputs,
                         const std::string& wrt_name,
                         const std::string& upstream_input_name,
                         Stream& stream,
                         const std::optional<Tensor>& preallocated_output = std::nullopt) {
    FusedEquation forward =
        FusedEquation::compile(Expression::outputs({{"y", forward_expression}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({wrt_name}, upstream_input_name);

    const std::string output_name = wrt_name + "_grad";
    std::unordered_map<std::string, Tensor> preallocated;
    if (preallocated_output.has_value()) {
        preallocated.emplace(output_name, preallocated_output.value());
    }

    auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(inputs, stream, {}, preallocated);
    forward_plan.run();
    backward_plan.run();
    stream.synchronize();
    return backward_plan.output(output_name);
}

bool containsOp(const PhysicalOutputs& outputs, ExprOp op) {
    if (!outputs.expr) {
        return false;
    }
    for (const ExprNode& node : outputs.expr->nodes) {
        if (node.op == op) {
            return true;
        }
    }
    return false;
}

void resolveRaggedBackwardTestDTypes(PhysicalOutputs& outputs,
                                        DataType offsets_dtype,
                                        DataType value_dtype = DataType::FP32) {
    if (!outputs.expr) {
        throw std::runtime_error("resolveRaggedBackwardTestDTypes requires non-null outputs.expr.");
    }

    std::vector<DataType> input_dtypes(outputs.expr->inputs.size(), value_dtype);
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.slot >= input_dtypes.size()) {
            throw std::runtime_error("ragged backward test input slot is out of range.");
        }
        if (input.name == "x.offsets") {
            input_dtypes[input.slot] = offsets_dtype;
        }
    }
    resolveOutputsDTypesInPlace(outputs, input_dtypes);
}

template <typename OffsetT>
void runSegmentSoftmaxAutodiffCase(bool log_softmax, float unused_gradient_sentinel) {
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t max_total_values = 8;
    const RaggedExpression ragged = RaggedExpression::input(
        "x", makeDescriptor(DataType::FP32, {}, batch_size, max_total_values, dtypeFor<OffsetT>()));

    const std::vector<float> values_host{0.7F, -1.2F, 2.1F, 0.3F, -0.8F, 50.0F, 60.0F, 70.0F};
    const std::vector<uint64_t> offsets_host{0ULL, 2ULL, 2ULL, 5ULL};
    const std::vector<OffsetT> offsets_typed{
        static_cast<OffsetT>(0), static_cast<OffsetT>(2), static_cast<OffsetT>(2), static_cast<OffsetT>(5)};
    const std::vector<float> upstream_host{0.4F, -1.1F, 0.7F, 1.3F, -0.2F, 17.0F, 19.0F, 23.0F};

    Tensor values = makeGpuTensor<float>({max_total_values}, values_host, stream);
    Tensor offsets = makeGpuTensor<OffsetT>({batch_size + 1}, offsets_typed, stream);
    Tensor upstream = makeGpuTensor<float>({max_total_values}, upstream_host, stream);
    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values}));
    gradient.fill(unused_gradient_sentinel, stream);

    const Expression forward =
        log_softmax ? ragged.segment_log_softmax().getValues() : ragged.segment_softmax().getValues();
    const Tensor result = runBackwardOutput(forward,
                                            {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                            "x.values",
                                            "dy",
                                            stream,
                                            gradient);

    std::vector<float> expected = finiteDifferenceSegmentSoftmaxGradient(
        values_host, offsets_host, upstream_host, log_softmax);
    for (uint64_t i = offsets_host.back(); i < max_total_values; ++i) {
        expected.at(i) = unused_gradient_sentinel;
    }
    expectNear(copyToCpuValues(result, stream), expected, log_softmax ? 4.0e-3F : 2.0e-3F);
}

template <typename OffsetT>
void runVectorSegmentSoftmaxAutodiffCase(bool log_softmax, float unused_gradient_sentinel) {
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t max_total_values = 7;
    constexpr uint64_t elements_per_value = 2;
    const RaggedExpression ragged = RaggedExpression::input(
        "x", makeDescriptor(DataType::FP32, {elements_per_value}, batch_size, max_total_values, dtypeFor<OffsetT>()));

    const std::vector<float> values_host{
        0.2F, -0.4F,
        1.1F, 0.3F,
        -0.7F, 1.5F,
        0.6F, -1.2F,
        1.8F, 0.9F,
        99.0F, 100.0F,
        101.0F, 102.0F};
    const std::vector<uint64_t> offsets_host{0ULL, 2ULL, 2ULL, 5ULL};
    const std::vector<OffsetT> offsets_typed{
        static_cast<OffsetT>(0), static_cast<OffsetT>(2), static_cast<OffsetT>(2), static_cast<OffsetT>(5)};
    const std::vector<float> upstream_host{
        0.7F, -1.1F,
        -0.2F, 0.5F,
        1.3F, -0.4F,
        0.6F, 0.8F,
        -0.9F, 1.4F,
        3.0F, 4.0F,
        5.0F, 6.0F};

    Tensor values = makeGpuTensor<float>({max_total_values, elements_per_value}, values_host, stream);
    Tensor offsets = makeGpuTensor<OffsetT>({batch_size + 1}, offsets_typed, stream);
    Tensor upstream = makeGpuTensor<float>({max_total_values, elements_per_value}, upstream_host, stream);
    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values, elements_per_value}));
    gradient.fill(unused_gradient_sentinel, stream);

    const Expression forward = log_softmax ? ragged.segment_log_softmax().getValues() : ragged.segment_softmax().getValues();
    const Tensor result = runBackwardOutput(forward,
                                            {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                            "x.values",
                                            "dy",
                                            stream,
                                            gradient);

    std::vector<float> expected = finiteDifferenceVectorSegmentSoftmaxGradient(
        values_host, offsets_host, elements_per_value, upstream_host, log_softmax);
    for (uint64_t value_index = offsets_host.back(); value_index < max_total_values; ++value_index) {
        for (uint64_t component = 0; component < elements_per_value; ++component) {
            expected.at(value_index * elements_per_value + component) = unused_gradient_sentinel;
        }
    }
    expectNear(copyToCpuValues(result, stream), expected, 3.0e-3F);
}

template <typename OffsetT>
void runVectorSegmentMinMaxFiniteDifferenceCase(bool minimum, float unused_gradient_sentinel) {
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t max_total_values = 7;
    constexpr uint64_t elements_per_value = 3;
    const RaggedExpression ragged = RaggedExpression::input(
        "x", makeDescriptor(DataType::FP32, {elements_per_value}, batch_size, max_total_values, dtypeFor<OffsetT>()));

    const std::vector<float> values_host{
        2.0F, -1.0F, 0.5F,
        -0.5F, 3.0F, 1.7F,
        0.25F, -2.0F, 4.0F,
        1.2F, 0.6F, -3.0F,
        -1.5F, 2.2F, 0.9F,
        99.0F, 100.0F, 101.0F,
        102.0F, 103.0F, 104.0F};
    const std::vector<uint64_t> offsets_host{0ULL, 2ULL, 2ULL, 5ULL};
    const std::vector<OffsetT> offsets_typed{
        static_cast<OffsetT>(0), static_cast<OffsetT>(2), static_cast<OffsetT>(2), static_cast<OffsetT>(5)};
    const std::vector<float> upstream_host{
        0.7F, -1.1F, 0.4F,
        4.0F, 5.0F, 6.0F,
        -0.3F, 1.2F, 2.5F};

    Tensor values = makeGpuTensor<float>({max_total_values, elements_per_value}, values_host, stream);
    Tensor offsets = makeGpuTensor<OffsetT>({batch_size + 1}, offsets_typed, stream);
    Tensor upstream = makeGpuTensor<float>({batch_size, elements_per_value}, upstream_host, stream);
    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values, elements_per_value}));
    gradient.fill(unused_gradient_sentinel, stream);

    const Expression forward = minimum ? ragged.segment_min() : ragged.segment_max();
    const Tensor result = runBackwardOutput(forward,
                                            {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                            "x.values",
                                            "dy",
                                            stream,
                                            gradient);

    std::vector<float> expected = finiteDifferenceVectorSegmentMinMaxGradient(
        values_host, offsets_host, elements_per_value, upstream_host, minimum);
    for (uint64_t value_index = offsets_host.back(); value_index < max_total_values; ++value_index) {
        for (uint64_t component = 0; component < elements_per_value; ++component) {
            expected.at(value_index * elements_per_value + component) = unused_gradient_sentinel;
        }
    }
    expectNear(copyToCpuValues(result, stream), expected, 2.0e-3F);
}

template <typename OffsetT>
void runSegmentMinMaxFiniteDifferenceCase(bool minimum, float unused_gradient_sentinel) {
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t max_total_values = 8;
    const RaggedExpression ragged = RaggedExpression::input(
        "x", makeDescriptor(DataType::FP32, {}, batch_size, max_total_values, dtypeFor<OffsetT>()));

    const std::vector<float> values_host{2.0F, -1.0F, 0.25F, 3.0F, -4.0F, 1.5F, 99.0F, 100.0F};
    const std::vector<uint64_t> offsets_host{0ULL, 2ULL, 4ULL, 6ULL};
    const std::vector<OffsetT> offsets_typed{
        static_cast<OffsetT>(0), static_cast<OffsetT>(2), static_cast<OffsetT>(4), static_cast<OffsetT>(6)};
    const std::vector<float> upstream_host{0.7F, -1.2F, 2.5F};

    Tensor values = makeGpuTensor<float>({max_total_values}, values_host, stream);
    Tensor offsets = makeGpuTensor<OffsetT>({batch_size + 1}, offsets_typed, stream);
    Tensor upstream = makeGpuTensor<float>({batch_size}, upstream_host, stream);
    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values}));
    gradient.fill(unused_gradient_sentinel, stream);

    const Expression forward = minimum ? ragged.segment_min() : ragged.segment_max();
    const Tensor result = runBackwardOutput(forward,
                                            {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                            "x.values",
                                            "dy",
                                            stream,
                                            gradient);

    std::vector<float> expected =
        finiteDifferenceSegmentMinMaxGradient(values_host, offsets_host, upstream_host, minimum);
    for (uint64_t i = offsets_host.back(); i < max_total_values; ++i) {
        expected.at(i) = unused_gradient_sentinel;
    }
    expectNear(copyToCpuValues(result, stream), expected, 2.0e-3F);
}

template <typename OffsetT>
void runSegmentMinMaxAutodiffCase(bool minimum, float unused_gradient_sentinel) {
    Stream stream(0);

    constexpr uint64_t batch_size = 4;
    constexpr uint64_t max_total_values = 10;
    const RaggedExpression ragged = RaggedExpression::input(
        "x", makeDescriptor(DataType::FP32, {}, batch_size, max_total_values, dtypeFor<OffsetT>()));

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> values_host{
        2.0F, -1.0F, -1.0F,
        nan, 5.0F, nan,
        4.0F, 4.0F,
        99.0F, 100.0F};
    const std::vector<OffsetT> offsets_host{
        static_cast<OffsetT>(0), static_cast<OffsetT>(3), static_cast<OffsetT>(3),
        static_cast<OffsetT>(6), static_cast<OffsetT>(8)};
    const std::vector<float> upstream_host{10.0F, 20.0F, 30.0F, 40.0F};

    Tensor values = makeGpuTensor<float>({max_total_values}, values_host, stream);
    Tensor offsets = makeGpuTensor<OffsetT>({batch_size + 1}, offsets_host, stream);
    Tensor upstream = makeGpuTensor<float>({batch_size}, upstream_host, stream);
    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values}));
    gradient.fill(unused_gradient_sentinel, stream);

    const Expression forward = minimum ? ragged.segment_min() : ragged.segment_max();
    const Tensor result = runBackwardOutput(forward,
                                            {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                            "x.values",
                                            "dy",
                                            stream,
                                            gradient);

    std::vector<float> expected(max_total_values, 0.0F);
    if (minimum) {
        expected[1] = 10.0F;  // first -1 wins row-0 tie
    } else {
        expected[0] = 10.0F;
    }
    // Row 1 is empty. In row 2 NaNs propagate and the first NaN wins.
    expected[3] = 30.0F;
    // Row 3 is a tie; the lowest packed index wins.
    expected[6] = 40.0F;
    expected[8] = unused_gradient_sentinel;
    expected[9] = unused_gradient_sentinel;

    expectNear(copyToCpuValues(result, stream), expected);
}


}  // namespace

TEST(RaggedExpression, WrapsValuesOffsetsAndBuildsRuntimeExtentAlias) {
    const RaggedTensorDescriptor descriptor = makeDescriptor(DataType::FP32, {4, 2}, 5, 17, DataType::UINT64);
    const Expression values = Expression::input("labels.values");
    const Expression offsets = Expression::input("labels.offsets");

    const RaggedExpression ragged(values, offsets, descriptor);

    EXPECT_TRUE(ragged.isInitialized());
    const MarkedValueNodes marked = markedValueNodes(ragged.getValues());
    EXPECT_EQ(marked.values.op, ExprOp::INPUT);
    EXPECT_EQ(marked.marker.ragged_runtime_batch_size, descriptor.getBatchSize());
    EXPECT_EQ(marked.marker.ragged_runtime_max_active_values, descriptor.getMaxTotalValues());
    EXPECT_EQ(marked.marker.ragged_runtime_elements_per_value, 8ULL);
    EXPECT_TRUE(ragged.getOffsets().isSameLogicalNode(offsets));
    EXPECT_EQ(ragged.getDescriptor(), descriptor);

    const RaggedExpressionRuntimeExtent& extent = ragged.getRuntimeExtent();
    EXPECT_TRUE(extent.isInitialized());
    EXPECT_EQ(extent.maxActiveValues, descriptor.getMaxTotalValues());
    EXPECT_EQ(extent.elementsPerValue, 8);
    EXPECT_EQ(extent.maxLaunchElements(), 17 * 8);

    // The active count is offsets[B], addressed by index: no strided-view expression.
    EXPECT_TRUE(extent.activeValueCountSource.isSameLogicalNode(offsets));
    EXPECT_EQ(extent.activeValueCountIndex, descriptor.getBatchSize());
}


TEST(RaggedExpression, ActiveCountCarrierMarksRuntimeExtentWithoutOffsetsIndexing) {
    const RaggedTensorDescriptor descriptor = makeDescriptor(DataType::FP32, {4}, 3, 11, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input(
        "labels.values",
        "labels.active_count",
        descriptor,
        RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);

    const MarkedValueNodes marked = markedValueNodes(ragged.getValues());
    EXPECT_EQ(marked.marker.ragged_runtime_extent_source, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);
    EXPECT_EQ(marked.marker.ragged_runtime_batch_size, descriptor.getBatchSize());
    EXPECT_EQ(marked.marker.ragged_runtime_max_active_values, descriptor.getMaxTotalValues());

    EXPECT_EQ(ragged.getRuntimeExtent().activeValueCountIndex, 0ULL);
    const PhysicalExpression activeCountPhysical = ragged.getRuntimeExtent().activeValueCountSource.expression();
    const ExprNode& activeCountNode = activeCountPhysical.nodes.at(activeCountPhysical.output_node);
    EXPECT_EQ(activeCountNode.op, ExprOp::INPUT);
    ASSERT_LT(activeCountNode.input_slot, activeCountPhysical.inputs.size());
    EXPECT_EQ(activeCountPhysical.inputs.at(activeCountNode.input_slot).name, "labels.active_count");

    EXPECT_THROW((void)ragged.segment_sum(), std::invalid_argument);
}

TEST(RaggedExpression, LogicalInputCreatesValuesAndOffsetsInputs) {
    const RaggedExpression ragged = RaggedExpression::input("labels", makeDescriptor(DataType::FP16, {7}, 2, 11));

    EXPECT_EQ(ragged.getValuesDataType(), DataType::FP16);
    EXPECT_EQ(ragged.getOffsetsDataType(), DataType::UINT32);

    const std::set<std::string> allInputs = ragged.getInputNames();
    EXPECT_TRUE(allInputs.contains("labels.values"));
    EXPECT_TRUE(allInputs.contains("labels.offsets"));

    const std::set<std::string> differentiableInputs = ragged.getDifferentiableInputNames();
    EXPECT_TRUE(differentiableInputs.contains("labels.values"));
    EXPECT_FALSE(differentiableInputs.contains("labels.offsets"));

    const std::set<std::string> metadataInputs = ragged.getMetadataInputNames();
    EXPECT_FALSE(metadataInputs.contains("labels.values"));
    EXPECT_TRUE(metadataInputs.contains("labels.offsets"));
}

TEST(RaggedExpression, UnaryValuewiseOpPreservesOffsetsAndRuntimeExtent) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor());

    const RaggedExpression result = ragged.abs();

    EXPECT_TRUE(result.getOffsets().isSameLogicalNode(ragged.getOffsets()));
    EXPECT_TRUE(result.getRuntimeExtent().activeValueCountSource.isSameLogicalNode(ragged.getRuntimeExtent().activeValueCountSource));
    EXPECT_EQ(result.getRuntimeExtent().activeValueCountIndex, ragged.getRuntimeExtent().activeValueCountIndex);
    EXPECT_EQ(result.getRuntimeExtent().maxActiveValues, ragged.getRuntimeExtent().maxActiveValues);
    EXPECT_EQ(result.getRuntimeExtent().elementsPerValue, ragged.getRuntimeExtent().elementsPerValue);
    EXPECT_EQ(result.getDescriptor(), ragged.getDescriptor());

    EXPECT_EQ(markedValueNodes(result.getValues()).values.op, ExprOp::ABS);
}

TEST(RaggedExpression, CastChangesValuesDTypeButPreservesOffsetsMetadataAndExtent) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {3}, 4, 12, DataType::UINT64));

    const RaggedExpression result = ragged.cast(DataType::FP16);

    EXPECT_EQ(result.getValuesDataType(), DataType::FP16);
    EXPECT_EQ(result.getOffsetsDataType(), DataType::UINT64);
    EXPECT_EQ(result.getValuesDimensions(), ragged.getValuesDimensions());
    EXPECT_TRUE(result.getOffsets().isSameLogicalNode(ragged.getOffsets()));
    EXPECT_TRUE(result.getRuntimeExtent().activeValueCountSource.isSameLogicalNode(ragged.getRuntimeExtent().activeValueCountSource));
    EXPECT_EQ(result.getRuntimeExtent().activeValueCountIndex, ragged.getRuntimeExtent().activeValueCountIndex);
    EXPECT_EQ(markedValueNodes(result.getValues()).values.op, ExprOp::CAST);
}

TEST(RaggedExpression, WithValuesCanChangeTrailingShapeAndRecomputesRuntimeWidth) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {8}, 4, 12, DataType::UINT64));
    const RaggedTensorDescriptor narrowed_descriptor = makeDescriptor(DataType::FP32, {3}, 4, 12, DataType::UINT64);

    const RaggedExpression result = ragged.withValues(Expression::input("narrow.values"), narrowed_descriptor);

    EXPECT_EQ(result.getTrailingDimensions(), std::vector<uint64_t>({3}));
    EXPECT_TRUE(result.getOffsets().isSameLogicalNode(ragged.getOffsets()));
    EXPECT_TRUE(result.getRuntimeExtent().activeValueCountSource.isSameLogicalNode(ragged.getRuntimeExtent().activeValueCountSource));
    EXPECT_EQ(result.getRuntimeExtent().activeValueCountIndex, ragged.getRuntimeExtent().activeValueCountIndex);
    EXPECT_EQ(result.getRuntimeExtent().maxActiveValues, 12ULL);
    EXPECT_EQ(result.getRuntimeExtent().elementsPerValue, 3ULL);
    EXPECT_EQ(result.getRuntimeExtent().maxLaunchElements(), 36ULL);
    EXPECT_EQ(markedValueNodes(result.getValues()).marker.ragged_runtime_elements_per_value, 3ULL);
}

TEST(RaggedExpression, TrailingSlicePreservesPartitionAndUsesSourceStrides) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {8}, 3, 9));

    const RaggedExpression result = ragged.sliceLastDimension(2, 3);

    EXPECT_EQ(result.getValuesDimensions(), std::vector<uint64_t>({9, 3}));
    EXPECT_EQ(result.getTrailingDimensions(), std::vector<uint64_t>({3}));
    EXPECT_TRUE(result.getOffsets().isSameLogicalNode(ragged.getOffsets()));
    EXPECT_TRUE(result.getRuntimeExtent().activeValueCountSource.isSameLogicalNode(ragged.getRuntimeExtent().activeValueCountSource));
    EXPECT_EQ(result.getRuntimeExtent().activeValueCountIndex, ragged.getRuntimeExtent().activeValueCountIndex);
    EXPECT_EQ(result.getRuntimeExtent().elementsPerValue, 3ULL);

    const MarkedValueNodes marked = markedValueNodes(result.getValues());
    EXPECT_EQ(marked.values.op, ExprOp::STRIDED_VIEW);
    EXPECT_EQ(marked.values.view_dims, std::vector<uint64_t>({9, 3}));
    EXPECT_EQ(marked.values.view_strides, std::vector<uint64_t>({8, 1}));
    EXPECT_EQ(marked.values.view_element_offset, 2ULL);
    EXPECT_EQ(marked.marker.ragged_runtime_elements_per_value, 3ULL);
}

TEST(RaggedExpression, TrailingSliceSupportsNonLastTrailingAxis) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {4, 6}, 3, 9));

    const RaggedExpression result = ragged.sliceTrailingDimension(0, 1, 2);

    EXPECT_EQ(result.getValuesDimensions(), std::vector<uint64_t>({9, 2, 6}));
    EXPECT_EQ(result.getTrailingDimensions(), std::vector<uint64_t>({2, 6}));
    EXPECT_EQ(result.getRuntimeExtent().elementsPerValue, 12ULL);

    const MarkedValueNodes marked = markedValueNodes(result.getValues());
    EXPECT_EQ(marked.values.op, ExprOp::STRIDED_VIEW);
    EXPECT_EQ(marked.values.view_dims, std::vector<uint64_t>({9, 2, 6}));
    EXPECT_EQ(marked.values.view_strides, std::vector<uint64_t>({24, 6, 1}));
    EXPECT_EQ(marked.values.view_element_offset, 6ULL);
}

TEST(RaggedExpression, TrailingSliceRejectsInvalidRanges) {
    const RaggedExpression vector = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {8}, 3, 9));
    const RaggedExpression scalar = RaggedExpression::input("scalar", makeDescriptor(DataType::FP32, {}, 3, 9));

    EXPECT_THROW((void)vector.sliceTrailingDimension(1, 0, 1), std::invalid_argument);
    EXPECT_THROW((void)vector.sliceLastDimension(8, 1), std::invalid_argument);
    EXPECT_THROW((void)vector.sliceLastDimension(7, 2), std::invalid_argument);
    EXPECT_THROW((void)vector.sliceLastDimension(0, 0), std::invalid_argument);
    EXPECT_THROW((void)scalar.sliceLastDimension(0, 1), std::invalid_argument);
}

TEST(RaggedExpression, BinaryCompositionAfterTrailingSlicePreservesNarrowRuntimeExtent) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {8}, 3, 9));
    const RaggedExpression lhs = ragged.sliceLastDimension(0, 4);
    const RaggedExpression rhs = ragged.sliceLastDimension(4, 4);

    const RaggedExpression result = lhs + rhs;

    EXPECT_EQ(result.getTrailingDimensions(), std::vector<uint64_t>({4}));
    EXPECT_EQ(result.getRuntimeExtent().elementsPerValue, 4ULL);
    EXPECT_TRUE(result.getOffsets().isSameLogicalNode(ragged.getOffsets()));
    EXPECT_EQ(markedValueNodes(result.getValues()).values.op, ExprOp::ADD);
}

TEST(RaggedExpression, NestedTrailingSlicesCanonicalizeToOriginalStorageStrides) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {8}, 3, 9));
    const RaggedExpression first = ragged.sliceLastDimension(2, 4);
    const RaggedExpression second = first.sliceLastDimension(1, 2);

    EXPECT_EQ(second.getTrailingDimensions(), std::vector<uint64_t>({2}));
    EXPECT_EQ(second.getRuntimeExtent().elementsPerValue, 2ULL);
    const MarkedValueNodes marked = markedValueNodes(second.getValues());
    EXPECT_EQ(marked.values.op, ExprOp::STRIDED_VIEW);
    EXPECT_EQ(marked.values.view_dims, std::vector<uint64_t>({9, 2}));
    EXPECT_EQ(marked.values.view_strides, std::vector<uint64_t>({8, 1}));
    EXPECT_EQ(marked.values.view_element_offset, 3ULL);
}

TEST(RaggedExpression, TrailingSliceAutodiffRewrapsScatterWithSourceRowWidth) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {6}, 3, 9));
    const RaggedExpression first_half = ragged.sliceLastDimension(0, 3);
    const RaggedExpression second_half = ragged.sliceLastDimension(3, 3);
    const RaggedExpression combined = first_half + second_half;

    const PhysicalOutputs forward = Expression::outputs({{"y", combined.getValues()}}).physicalOutputs();
    PhysicalOutputs backward = buildSelfContainedBackwardOutputs(forward, {"x.values"});
    resolveRaggedBackwardTestDTypes(backward, DataType::UINT32);

    bool found_source_width_marker = false;
    for (const ExprNode& node : backward.expr->nodes) {
        if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT || node.ragged_runtime_elements_per_value != 6ULL) continue;
        ASSERT_LT(node.lhs, backward.expr->nodes.size());
        if (backward.expr->nodes.at(node.lhs).op != ExprOp::STRIDED_VIEW_BACKWARD) continue;

        found_source_width_marker = true;
        EXPECT_EQ(node.ragged_runtime_batch_size, 3ULL);
        EXPECT_EQ(node.ragged_runtime_max_active_values, 9ULL);
        ASSERT_NE(node.rhs, UINT32_MAX);
        ASSERT_LT(node.rhs, backward.expr->nodes.size());
        const ExprNode& offsets = backward.expr->nodes.at(node.rhs);
        EXPECT_EQ(offsets.op, ExprOp::INPUT);
        ASSERT_LT(offsets.input_slot, backward.expr->inputs.size());
        EXPECT_EQ(backward.expr->inputs.at(offsets.input_slot).name, "x.offsets");
    }
    EXPECT_TRUE(found_source_width_marker);
    const std::vector<PhysicalExecutionStage> stages = planStagesForTest(backward);
    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "ragged_trailing_slice_backward");
    EXPECT_NE(source.find("runtime_numel_u64 = active_values * 6ULL"), std::string::npos);
}

TEST(RaggedExpression, BinaryOpWithSameOffsetsSucceeds) {
    const RaggedTensorDescriptor descriptor = makeDescriptor();
    const Expression offsets = Expression::input("shared.offsets");
    const RaggedExpression lhs(Expression::input("lhs.values"), offsets, descriptor);
    const RaggedExpression rhs(Expression::input("rhs.values"), offsets, descriptor);

    const RaggedExpression result = lhs + rhs;

    EXPECT_TRUE(result.getOffsets().isSameLogicalNode(offsets));
    EXPECT_TRUE(result.getRuntimeExtent().activeValueCountSource.isSameLogicalNode(lhs.getRuntimeExtent().activeValueCountSource));
    EXPECT_EQ(result.getRuntimeExtent().activeValueCountIndex, lhs.getRuntimeExtent().activeValueCountIndex);
    EXPECT_EQ(result.getDescriptor(), lhs.getDescriptor());
    EXPECT_EQ(markedValueNodes(result.getValues()).values.op, ExprOp::ADD);
}

TEST(RaggedExpression, BinaryOpWithDifferentOffsetsRejects) {
    const RaggedTensorDescriptor descriptor = makeDescriptor();
    const RaggedExpression lhs(Expression::input("lhs.values"), Expression::input("lhs.offsets"), descriptor);
    const RaggedExpression rhs(Expression::input("rhs.values"), Expression::input("rhs.offsets"), descriptor);

    EXPECT_THROW((void)(lhs + rhs), std::invalid_argument);
}

TEST(RaggedExpression, BinaryOpWithDifferentValuesDescriptorRejects) {
    const Expression offsets = Expression::input("shared.offsets");
    const RaggedExpression lhs(Expression::input("lhs.values"), offsets, makeDescriptor(DataType::FP32, {4}, 3, 9));
    const RaggedExpression rhs(Expression::input("rhs.values"), offsets, makeDescriptor(DataType::FP32, {5}, 3, 9));

    EXPECT_THROW((void)(lhs + rhs), std::invalid_argument);
}

TEST(RaggedExpression, ComparisonOpProducesBooleanValuesAndPreservesOffsets) {
    const RaggedTensorDescriptor descriptor = makeDescriptor();
    const Expression offsets = Expression::input("shared.offsets");
    const RaggedExpression lhs(Expression::input("lhs.values"), offsets, descriptor);
    const RaggedExpression rhs(Expression::input("rhs.values"), offsets, descriptor);

    const RaggedExpression result = lhs.lessThan(rhs);

    EXPECT_EQ(result.getValuesDataType(), DataType::BOOLEAN);
    EXPECT_TRUE(result.getOffsets().isSameLogicalNode(offsets));
    EXPECT_EQ(markedValueNodes(result.getValues()).values.op, ExprOp::LESS);
}

TEST(RaggedExpression, NonScalarConvenienceSegmentOpsUseGeneralizedSegmentSemantics) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {4}, 3, 9));

    EXPECT_NO_THROW((void)ragged.softmax());
    EXPECT_NO_THROW((void)ragged.reduce_sum());
    EXPECT_EQ(outputNode(ragged.reduce_sum()).ragged_runtime_elements_per_value, 4ULL);
}


TEST(RaggedExpression, SegmentReductionsBuildDensePerRowOutputsForScalarValues) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {}, 4, 12));

    const Expression sum = ragged.segment_sum();
    const Expression min = ragged.segment_min();
    const Expression max = ragged.segment_max();
    const Expression mean = ragged.segment_mean();

    EXPECT_EQ(outputNode(sum).op, ExprOp::SEGMENTED_REDUCE_SUM);
    EXPECT_EQ(outputNode(min).op, ExprOp::SEGMENTED_REDUCE_MIN);
    EXPECT_EQ(outputNode(max).op, ExprOp::SEGMENTED_REDUCE_MAX);
    EXPECT_EQ(outputNode(mean).op, ExprOp::SEGMENTED_REDUCE_MEAN);
    EXPECT_EQ(outputNode(sum).ragged_runtime_batch_size, 4ULL);
    EXPECT_EQ(outputNode(sum).ragged_runtime_max_active_values, 12ULL);
}

TEST(RaggedExpression, SegmentSumCanEmitFp32WithoutWideningLowPrecisionInputMaterialization) {
    for (DataType sourceDType : {DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP16, DataType::BF16}) {
        const RaggedExpression ragged =
            RaggedExpression::input("x", makeDescriptor(sourceDType, {2}, 3, 9, DataType::UINT32));
        PhysicalOutputs outputs =
            Expression::outputs({{"y", ragged.segment_sum().withOutputDType(DataType::FP32)}}).physicalOutputs();

        std::vector<DataType> inputDTypes(outputs.expr->inputs.size(), sourceDType);
        for (const NamedInput& input : outputs.expr->inputs) {
            if (input.name == "x.offsets")
                inputDTypes.at(input.slot) = DataType::UINT32;
        }
        ASSERT_NO_THROW(resolveOutputsDTypesInPlace(outputs, inputDTypes));

        bool foundSegmentedSum = false;
        bool foundValuesInput = false;
        for (uint32_t nodeIndex = 0; nodeIndex < outputs.expr->nodes.size(); ++nodeIndex) {
            const ExprNode& node = outputs.expr->nodes[nodeIndex];
            if (node.op == ExprOp::SEGMENTED_REDUCE_SUM) {
                foundSegmentedSum = true;
                ASSERT_TRUE(node.output_dtype.has_value());
                EXPECT_EQ(node.output_dtype.value(), DataType::FP32);
            }
            if (node.op == ExprOp::INPUT && node.input_slot < outputs.expr->inputs.size() &&
                outputs.expr->inputs.at(node.input_slot).name == "x.values") {
                foundValuesInput = true;
                ASSERT_TRUE(node.input_tensor_dtype.has_value());
                ASSERT_TRUE(node.output_dtype.has_value());
                EXPECT_EQ(node.input_tensor_dtype.value(), sourceDType);
                EXPECT_EQ(node.output_dtype.value(), sourceDType);
                const std::optional<DataType> storageDType = materializedValueStorageDType(*outputs.expr, nodeIndex);
                ASSERT_TRUE(storageDType.has_value());
                EXPECT_EQ(storageDType.value(), sourceDType);
            }
        }
        EXPECT_TRUE(foundSegmentedSum);
        EXPECT_TRUE(foundValuesInput);
    }
}

TEST(RaggedExpression, SegmentReductionsCarryVectorElementsPerValueMetadata) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2, 3}, 3, 9));

    for (const Expression& reduction :
         {ragged.segment_sum(), ragged.segment_min(), ragged.segment_max(), ragged.segment_mean()}) {
        const ExprNode node = outputNode(reduction);
        EXPECT_EQ(node.ragged_runtime_batch_size, 3ULL);
        EXPECT_EQ(node.ragged_runtime_max_active_values, 9ULL);
        EXPECT_EQ(node.ragged_runtime_elements_per_value, 6ULL);
    }
    EXPECT_NO_THROW((void)ragged.segment_softmax());
    EXPECT_NO_THROW((void)ragged.segment_log_softmax());
}

TEST(RaggedExpression, SegmentReductionCanonicalizationSupportsAllOpsAndIncludesRaggedMetadata) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2, 3}, 3, 9));

    for (const Expression& reduction :
         {ragged.segment_sum(), ragged.segment_min(), ragged.segment_max(), ragged.segment_mean()}) {
        const std::string canonical = canonicalize(reduction.expression());
        EXPECT_NE(canonical.find("ragged_runtime_batch_size=3;"), std::string::npos);
        EXPECT_NE(canonical.find("ragged_runtime_max_active_values=9;"), std::string::npos);
        EXPECT_NE(canonical.find("ragged_runtime_elements_per_value=6;"), std::string::npos);
    }

    const RaggedExpression larger_capacity =
        RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2, 3}, 3, 12));
    EXPECT_NE(canonicalize(ragged.segment_sum().expression()), canonicalize(larger_capacity.segment_sum().expression()));
}

TEST(RaggedExpression, SegmentedMinMaxBackwardCanonicalizationIncludesRaggedMetadata) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2, 3}, 3, 9));

    for (const Expression& reduction : {ragged.segment_min(), ragged.segment_max()}) {
        const PhysicalOutputs forward = Expression::outputs({{"y", reduction}}).physicalOutputs();
        const PhysicalOutputs backward =
            buildBackwardOutputsWithForwardValueRequirements(forward, {"x.values"}).outputs;
        const std::string canonical = canonicalize(backward);
        EXPECT_NE(canonical.find("ragged_runtime_batch_size=3;"), std::string::npos);
        EXPECT_NE(canonical.find("ragged_runtime_max_active_values=9;"), std::string::npos);
        EXPECT_NE(canonical.find("ragged_runtime_elements_per_value=6;"), std::string::npos);
    }
}

TEST(RaggedExpression, SegmentMeanBuildsOneDirectSegmentedReductionForScalarValues) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {}, 3, 9));

    const Expression mean = ragged.segment_mean();
    const PhysicalExpression physical = mean.expression();

    ASSERT_EQ(physical.nodes.size(), 3U);
    const ExprNode& mean_node = physical.nodes.at(physical.output_node);
    EXPECT_EQ(mean_node.op, ExprOp::SEGMENTED_REDUCE_MEAN);
    EXPECT_EQ(physical.nodes.at(mean_node.lhs).op, ExprOp::INPUT);
    EXPECT_EQ(physical.nodes.at(mean_node.rhs).op, ExprOp::INPUT);
}

TEST(RaggedExpression, SegmentMeanAcceptsFp8BecauseCentralCubMeanAccumulatesInFp32) {
    const RaggedExpression e4m3 = RaggedExpression::input("e4m3", makeDescriptor(DataType::FP8_E4M3, {}, 3, 9));
    const RaggedExpression e5m2 = RaggedExpression::input("e5m2", makeDescriptor(DataType::FP8_E5M2, {}, 3, 9));

    EXPECT_EQ(outputNode(e4m3.segment_mean()).op, ExprOp::SEGMENTED_REDUCE_MEAN);
    EXPECT_EQ(outputNode(e5m2.segment_mean()).op, ExprOp::SEGMENTED_REDUCE_MEAN);
}

TEST(RaggedExpression, OrdinarySoftmaxAndLogSoftmaxNormalizeFinalTrailingDimensionAndRemainDistinctFromSegmentedOps) {
    for (DataType offsets_dtype : {DataType::UINT32, DataType::UINT64}) {
        const RaggedExpression ragged =
            RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2, 3}, 3, 9, offsets_dtype));

        const RaggedExpression ordinary = ragged.softmax();
        EXPECT_TRUE(ordinary.getOffsets().isSameLogicalNode(ragged.getOffsets()));
        EXPECT_TRUE(ordinary.getRuntimeExtent().activeValueCountSource.isSameLogicalNode(ragged.getRuntimeExtent().activeValueCountSource));
        EXPECT_EQ(ordinary.getRuntimeExtent().activeValueCountIndex, ragged.getRuntimeExtent().activeValueCountIndex);
        EXPECT_EQ(ordinary.getDescriptor(), ragged.getDescriptor());

        const PhysicalExpression ordinary_physical = ordinary.getValues().expression();
        const ExprNode& result_extent = ordinary_physical.nodes.at(ordinary_physical.output_node);
        ASSERT_EQ(result_extent.op, ExprOp::RAGGED_VALUEWISE_EXTENT);
        const ExprNode& softmax = ordinary_physical.nodes.at(result_extent.lhs);
        ASSERT_EQ(softmax.op, ExprOp::SOFTMAX);
        EXPECT_EQ(softmax.softmax_algorithm, CUDNN_SOFTMAX_ACCURATE);
        EXPECT_EQ(softmax.softmax_mode, CUDNN_SOFTMAX_MODE_CHANNEL);
        ASSERT_LT(softmax.lhs, ordinary_physical.nodes.size());
        EXPECT_EQ(ordinary_physical.nodes.at(softmax.lhs).op, ExprOp::RAGGED_VALUEWISE_EXTENT)
            << "ordinary ragged Softmax must consume the active-prefix marker directly";

        const RaggedExpression log_ordinary = ragged.log_softmax();
        const PhysicalExpression log_physical = log_ordinary.getValues().expression();
        const ExprNode& log_extent = log_physical.nodes.at(log_physical.output_node);
        ASSERT_EQ(log_extent.op, ExprOp::RAGGED_VALUEWISE_EXTENT);
        const ExprNode& log_softmax = log_physical.nodes.at(log_extent.lhs);
        ASSERT_EQ(log_softmax.op, ExprOp::SOFTMAX);
        EXPECT_EQ(log_softmax.softmax_algorithm, CUDNN_SOFTMAX_LOG);
        EXPECT_EQ(log_softmax.softmax_mode, CUDNN_SOFTMAX_MODE_CHANNEL);
        ASSERT_LT(log_softmax.lhs, log_physical.nodes.size());
        EXPECT_EQ(log_physical.nodes.at(log_softmax.lhs).op, ExprOp::RAGGED_VALUEWISE_EXTENT);

        EXPECT_EQ(markedValueNodes(ragged.segment_softmax().getValues()).values.op, ExprOp::DIV);
        EXPECT_EQ(markedValueNodes(ragged.segment_log_softmax().getValues()).values.op, ExprOp::SUB);
        EXPECT_NE(canonicalize(Expression::outputs({{"y", ordinary.getValues()}}).physicalOutputs()),
                  canonicalize(Expression::outputs({{"y", ragged.segment_softmax().getValues()}}).physicalOutputs()));
        EXPECT_NE(canonicalize(Expression::outputs({{"y", log_ordinary.getValues()}}).physicalOutputs()),
                  canonicalize(Expression::outputs({{"y", ragged.segment_log_softmax().getValues()}}).physicalOutputs()));
    }
}

TEST(RaggedExpression, OrdinarySoftmaxRejectsScalarAndUnsupportedFloatingStorage) {
    const RaggedExpression scalar = RaggedExpression::input("scalar", makeDescriptor(DataType::FP32, {}, 3, 9));
    EXPECT_THROW((void)scalar.softmax(), std::invalid_argument);
    EXPECT_THROW((void)scalar.log_softmax(), std::invalid_argument);

    const RaggedExpression fp64 = RaggedExpression::input("fp64", makeDescriptor(DataType::FP64, {4}, 3, 9));
    EXPECT_THROW((void)fp64.softmax(), std::invalid_argument);
    EXPECT_THROW((void)fp64.log_softmax(), std::invalid_argument);
}

TEST(RaggedExpression, OrdinarySoftmaxCompilerConsumesExtentAndAutodiffUsesDedicatedBackwardBoundary) {
    for (DataType value_dtype : {DataType::FP16, DataType::BF16, DataType::FP32}) {
        for (bool logarithmic : {false, true}) {
            SCOPED_TRACE(TensorDescriptor::getElementTypeName(value_dtype));
            SCOPED_TRACE(logarithmic ? "log_softmax" : "softmax");
            const RaggedExpression ragged =
                RaggedExpression::input("x", makeDescriptor(value_dtype, {2, 3}, 3, 9));
            const RaggedExpression transformed = logarithmic ? ragged.log_softmax() : ragged.softmax();

            PhysicalOutputs forward = Expression::outputs({{"y", transformed.getValues()}}).physicalOutputs();
            resolveRaggedBackwardTestDTypes(forward, DataType::UINT32, value_dtype);
            const std::vector<PhysicalExecutionStage> forward_stages =
                planStagesForTest(forward);
            size_t forward_softmax_stages = 0;
            for (const PhysicalExecutionStage& stage : forward_stages) {
                if (stage.kind != PhysicalExecutionStage::Kind::Softmax) {
                    continue;
                }
                ++forward_softmax_stages;
                EXPECT_EQ(stage.input_value_ids.size(), 2u);
                const std::shared_ptr<CompiledSoftmax> compiled = EquationCompiler::compileSoftmax(stage.expr);
                ASSERT_NE(compiled, nullptr);
                EXPECT_TRUE(compiled->isRagged());
                EXPECT_FALSE(compiled->backward);
                EXPECT_EQ(compiled->input_dtype, value_dtype);
                EXPECT_EQ(compiled->output_dtype, value_dtype);
                EXPECT_EQ(compiled->ragged_offsets_input_slot, 1u);
                EXPECT_EQ(compiled->ragged_batch_size, 3u);
                EXPECT_EQ(compiled->ragged_max_active_values, 9u);
                EXPECT_EQ(compiled->ragged_elements_per_value, 6u);
                EXPECT_EQ(compiled->algorithm, logarithmic ? CUDNN_SOFTMAX_LOG : CUDNN_SOFTMAX_ACCURATE);
            }
            EXPECT_EQ(forward_softmax_stages, 1u);

            PhysicalOutputs backward = buildBackwardOutputsWithForwardValueRequirements(
                                           forward,
                                           {"x.values"},
                                           std::unordered_map<std::string, std::string>{{"y", "dy"}},
                                           std::unordered_map<std::string, DataType>{{"y", value_dtype}},
                                           std::unordered_map<std::string, std::vector<uint64_t>>{
                                               {"x.values", {9, 2, 3}},
                                               {"x.offsets", {4}},
                                           })
                                           .outputs;
            resolveRaggedBackwardTestDTypes(backward, DataType::UINT32, value_dtype);

            size_t ragged_backward_ops = 0;
            for (const ExprNode& node : backward.expr->nodes) {
                ragged_backward_ops += node.op == ExprOp::RAGGED_SOFTMAX_BACKWARD ? 1u : 0u;
                EXPECT_NE(node.op, ExprOp::REDUCE_SUM)
                    << "ordinary ragged Softmax autodiff must not expand through capacity-wide reductions";
            }
            EXPECT_EQ(ragged_backward_ops, 1u);

            const std::vector<PhysicalExecutionStage> backward_stages =
                planStagesForTest(backward);
            size_t backward_softmax_stages = 0;
            for (const PhysicalExecutionStage& stage : backward_stages) {
                if (stage.kind != PhysicalExecutionStage::Kind::Softmax) {
                    continue;
                }
                const std::shared_ptr<CompiledSoftmax> compiled = EquationCompiler::compileSoftmax(stage.expr);
                ASSERT_NE(compiled, nullptr);
                if (!compiled->backward) {
                    continue;
                }
                ++backward_softmax_stages;
                EXPECT_TRUE(compiled->isRagged());
                EXPECT_EQ(stage.input_value_ids.size(), 3u);
                EXPECT_EQ(compiled->input_dtype, value_dtype);
                EXPECT_EQ(compiled->output_dtype, value_dtype);
                EXPECT_EQ(compiled->ragged_offsets_input_slot, 2u);
                EXPECT_EQ(compiled->ragged_batch_size, 3u);
                EXPECT_EQ(compiled->ragged_max_active_values, 9u);
                EXPECT_EQ(compiled->ragged_elements_per_value, 6u);
                EXPECT_EQ(compiled->algorithm, logarithmic ? CUDNN_SOFTMAX_LOG : CUDNN_SOFTMAX_ACCURATE);
            }
            EXPECT_EQ(backward_softmax_stages, 1u);
        }
    }
}

// A requested output that is a ragged Softmax backward must have its dY produced before it, as a dependency would.
// Scaling the forward makes dY a computed value (3 * dy) rather than an input, which the requested-output path of the
// planner must emit before the stage that reads it.
TEST(RaggedExpression, RequestedSoftmaxBackwardOutputEmitsComputedGradientFirst) {
    for (bool logarithmic : {false, true}) {
        SCOPED_TRACE(logarithmic ? "log_softmax" : "softmax");
        const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2, 3}, 3, 9));
        const RaggedExpression transformed = logarithmic ? ragged.log_softmax() : ragged.softmax();
        const Expression scaled = transformed.getValues() * Expression::constantScalar(3.0);

        PhysicalOutputs forward = Expression::outputs({{"y", scaled}}).physicalOutputs();
        resolveRaggedBackwardTestDTypes(forward, DataType::UINT32);
        PhysicalOutputs backward = buildBackwardOutputsWithForwardValueRequirements(
                                       forward,
                                       {"x.values"},
                                       std::unordered_map<std::string, std::string>{{"y", "dy"}},
                                       std::unordered_map<std::string, DataType>{{"y", DataType::FP32}},
                                       std::unordered_map<std::string, std::vector<uint64_t>>{
                                           {"x.values", {9, 2, 3}},
                                           {"x.offsets", {4}},
                                       })
                                       .outputs;
        resolveRaggedBackwardTestDTypes(backward, DataType::UINT32);

        std::vector<PhysicalExecutionStage> stages;
        ASSERT_NO_THROW(stages = planStagesForTest(backward));

        std::set<uint32_t> produced;
        for (uint32_t slot = 0; slot < backward.expr->numInputs(); ++slot) {
            produced.insert(slot);
        }
        size_t backward_softmax_stages = 0;
        for (size_t i = 0; i < stages.size(); ++i) {
            const PhysicalExecutionStage& stage = stages[i];
            for (uint32_t value_id : stage.input_value_ids) {
                EXPECT_TRUE(produced.contains(value_id))
                    << "stage " << i << " (" << executionStageKindName(stage.kind) << ") reads value " << value_id
                    << " before any stage produces it";
            }
            for (const CompiledStageOutput& output : stage.outputs) {
                produced.insert(output.value_id);
            }
            if (stage.kind == PhysicalExecutionStage::Kind::Softmax && stage.input_value_ids.size() == 3u) {
                ++backward_softmax_stages;
            }
        }
        EXPECT_EQ(backward_softmax_stages, 1u);
    }
}

TEST(RaggedExpression, LogicalWorkUsesAuthoritativeHostValidRowPrefix) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t capacity = 8;
    constexpr uint64_t channels = 2;

    const RaggedTensorDescriptor descriptor =
        makeDescriptor(DataType::FP32, {channels}, batch_size, capacity, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    const Expression bias = Expression::input("bias", std::nullopt, DataType::FP32);
    const Expression y = ragged.getValues() + bias;

    Tensor values = makeGpuTensor<float>({capacity, channels}, std::vector<float>(capacity * channels, 1.0F), stream);
    // Deliberately leave the device offsets payload inconsistent with the host
    // publication. Logical-work telemetry must use authoritative host metadata
    // and must not inspect/synchronize device offsets merely to count work.
    Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 0U, 0U, 0U}, stream);
    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
    partition.setHostOffsets({0, 2, 5, 7});
    Tensor bias_tensor = makeGpuTensor<float>({channels}, {0.5F, -0.25F}, stream);

    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    StampedExecutionPlan plan =
        equation.stamp({{"x.values", values}, {"x.offsets", offsets}, {"bias", bias_tensor}}, stream);

    // ADD contributes one FLOP per active FP32 element. Logical bytes are one
    // active x read + one active y write plus one fixed bias-vector read while
    // the active prefix is non-empty.
    EXPECT_EQ(plan.logicalFlopCount(), 7U * channels);
    EXPECT_EQ(plan.logicalByteCount(), 7U * channels * sizeof(float) * 2U + channels * sizeof(float));

    // A partial dense tail contains only rows [0, validExampleCount). The
    // semantic packed extent is hostOffsets[2] == 5, not hostOffsets.back()==7.
    EXPECT_EQ(plan.logicalFlopCount(2), 5U * channels);
    EXPECT_EQ(plan.logicalByteCount(2), 5U * channels * sizeof(float) * 2U + channels * sizeof(float));

    // Reuse the same stamped plan with a different authoritative partition.
    // Capacity and device storage are unchanged; logical work follows only the
    // newly published semantic active extent.
    partition.setHostOffsets({0, 1, 1, 3});
    EXPECT_EQ(plan.logicalFlopCount(), 3U * channels);
    EXPECT_EQ(plan.logicalByteCount(), 3U * channels * sizeof(float) * 2U + channels * sizeof(float));
    EXPECT_EQ(plan.logicalFlopCount(2), 1U * channels);
    EXPECT_EQ(plan.logicalByteCount(2), 1U * channels * sizeof(float) * 2U + channels * sizeof(float));

    partition.setHostOffsets({0, 0, 0, 0});
    EXPECT_EQ(plan.logicalFlopCount(), 0U);
    EXPECT_EQ(plan.logicalByteCount(), 0U);
}

TEST(RaggedExpression, DeviceActiveCountCarrierUsesPublishedHostPartition) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t capacity = 8;
    constexpr uint64_t channels = 2;

    const RaggedTensorDescriptor descriptor =
        makeDescriptor(DataType::FP32, {channels}, batch_size, capacity, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input(
        "x.values",
        "x.active_count",
        descriptor,
        RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);
    const Expression y = ragged.getValues() * 2.0;

    Tensor values = makeGpuTensor<float>({capacity, channels}, std::vector<float>(capacity * channels, 1.0F), stream);
    // The device scalar is deliberately stale. The carrier's authoritative host
    // publication includes the complete row partition needed for valid-prefix
    // accounting, so telemetry must never read the device scalar.
    Tensor active_count = makeGpuTensor<uint32_t>({1}, {0U}, stream);
    RowPartitionRuntime::publishHostState(
        active_count,
        RowPartitionDescriptor(batch_size, capacity, DataType::UINT32),
        active_count.getTensorId(),
        {0, 2, 5, 7});

    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    StampedExecutionPlan plan =
        equation.stamp({{"x.values", values}, {"x.active_count", active_count}}, stream);

    EXPECT_EQ(plan.logicalFlopCount(), 7U * channels);
    EXPECT_EQ(plan.logicalByteCount(), 7U * channels * sizeof(float) * 2U);
    EXPECT_EQ(plan.logicalFlopCount(2), 5U * channels);
    EXPECT_EQ(plan.logicalByteCount(2), 5U * channels * sizeof(float) * 2U);
}

TEST(RaggedExpression, TailPoisonFillsThePlansOwnExtentBoundedOutputPastTheActiveValues) {
    // THOR_RAGGED_POISON_TAILS: a fused stage bounded by the ragged extent writes the active values of an output the
    // plan allocated and leaves the rest; under the poison mode the rest is NaN on every run. Off, nothing is filled.
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t channels = 2;
    constexpr uint64_t capacity = 8;
    const std::vector<uint64_t> host_offsets{0, 2, 5, 7};
    const RaggedTensorDescriptor descriptor = makeDescriptor(DataType::FP32, {channels}, batch_size, capacity, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    const Expression y = ragged.getValues() + 1.0;

    Tensor values = makeGpuTensor<float>({capacity, channels}, std::vector<float>(capacity * channels, 1.0F), stream);
    Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 2U, 5U, 7U}, stream);
    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
    partition.setHostOffsets(host_offsets);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);

    {
        ScopedRaggedTailPoisonForTest poison(RaggedTailPoison::Off);
        StampedExecutionPlan plan = equation.stamp({{"x.values", values}, {"x.offsets", offsets}}, stream);
        EXPECT_TRUE(plan.poisonedBeforeRun().empty());
    }

    ScopedRaggedTailPoisonForTest poison(RaggedTailPoison::FloatingPoint);
    StampedExecutionPlan plan = equation.stamp({{"x.values", values}, {"x.offsets", offsets}}, stream);
    ASSERT_FALSE(plan.poisonedBeforeRun().empty());
    // The output starts as finite values, so a NaN past the active ones can only come from the fill.
    Tensor output = plan.output("y");
    output.fill(5.0F, stream);
    plan.run();
    stream.synchronize();
    const std::vector<float> actual = copyToCpuValues(plan.output("y"), stream);
    ASSERT_EQ(actual.size(), capacity * channels);
    const uint64_t active_elements = host_offsets.back() * channels;
    for (uint64_t i = 0; i < actual.size(); ++i) {
        if (i < active_elements) {
            EXPECT_EQ(actual[i], 2.0F) << "element " << i;
        } else {
            EXPECT_TRUE(std::isnan(actual[i])) << "element " << i << " past the active values: " << actual[i];
        }
    }
}

TEST(RaggedExpression, TailPoisonLevelTwoFillsACallersOutputPastTheActiveValuesOnly) {
    // THOR_RAGGED_POISON_TAILS=2: a caller-provided output of a stage bounded by the ragged extent is filled past the
    // partition's active values before each run, and its active values are the stage's. Under "1" its tail is kept.
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t channels = 2;
    constexpr uint64_t capacity = 8;
    const std::vector<uint64_t> host_offsets{0, 2, 5, 7};
    const RaggedTensorDescriptor descriptor = makeDescriptor(DataType::FP32, {channels}, batch_size, capacity, DataType::UINT32);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    const Expression y = ragged.getValues() + 1.0;

    Tensor values = makeGpuTensor<float>({capacity, channels}, std::vector<float>(capacity * channels, 1.0F), stream);
    Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 2U, 5U, 7U}, stream);
    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
    partition.setHostOffsets(host_offsets);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, channels}));
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    const uint64_t active_elements = host_offsets.back() * channels;

    auto run = [&](RaggedTailPoison mode) {
        ScopedRaggedTailPoisonForTest poison(mode);
        StampedExecutionPlan plan = equation.stamp({{"x.values", values}, {"x.offsets", offsets}}, stream, {}, {{"y", output}});
        output.fill(5.0F, stream);
        plan.run();
        stream.synchronize();
        return std::make_pair(plan.poisonedTailsBeforeRun().size(), copyToCpuValues(output, stream));
    };

    const auto [kept_records, kept] = run(RaggedTailPoison::FloatingPoint);
    EXPECT_EQ(kept_records, 0U);
    ASSERT_EQ(kept.size(), capacity * channels);
    for (uint64_t i = 0; i < kept.size(); ++i) EXPECT_EQ(kept[i], i < active_elements ? 2.0F : 5.0F) << "element " << i;

    const auto [filled_records, filled] = run(RaggedTailPoison::FloatingPointAndCallerOutputs);
    EXPECT_EQ(filled_records, 1U);
    ASSERT_EQ(filled.size(), capacity * channels);
    for (uint64_t i = 0; i < filled.size(); ++i) {
        if (i < active_elements) {
            EXPECT_EQ(filled[i], 2.0F) << "element " << i;
        } else {
            EXPECT_TRUE(std::isnan(filled[i])) << "element " << i << " past the active values: " << filled[i];
        }
    }
}

TEST(RaggedExpression, LogicalWorkIsInvariantToUnusedPackedCapacity) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t channels = 2;
    const std::vector<uint64_t> host_offsets{0, 2, 5, 7};

    auto logical_work_for_capacity = [&](uint64_t capacity) {
        const RaggedTensorDescriptor descriptor =
            makeDescriptor(DataType::FP32, {channels}, batch_size, capacity, DataType::UINT32);
        const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
        const Expression y = ragged.getValues() + 1.0;

        Tensor values = makeGpuTensor<float>(
            {capacity, channels}, std::vector<float>(capacity * channels, 1.0F), stream);
        Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 0U, 0U, 0U}, stream);
        RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
        partition.setHostOffsets(host_offsets);

        FusedEquation equation =
            FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
        StampedExecutionPlan plan = equation.stamp({{"x.values", values}, {"x.offsets", offsets}}, stream);
        return std::vector<uint64_t>{plan.logicalFlopCount(), plan.logicalByteCount()};
    };

    EXPECT_EQ(logical_work_for_capacity(8), logical_work_for_capacity(16));
}

TEST(RaggedExpression, PackedCapacityFillIsCountedOverTheActivePrefixOnly) {
    // Autodiff seeds a derived gradient with FILL(1) in the shape of its packed output. The ragged stage produces that
    // constant over the active values alone, as it reads a packed input over them.
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t channels = 2;
    const std::vector<uint64_t> host_offsets{0, 2, 5, 7};

    auto logical_work_for_capacity = [&](uint64_t capacity) {
        const RaggedTensorDescriptor descriptor =
            makeDescriptor(DataType::FP32, {channels}, batch_size, capacity, DataType::UINT32);
        const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
        const Expression y = ragged.getValues() * Expression::fill(3.0, {capacity, channels}, DataType::FP32);

        Tensor values = makeGpuTensor<float>(
            {capacity, channels}, std::vector<float>(capacity * channels, 1.0F), stream);
        Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 0U, 0U, 0U}, stream);
        RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
        partition.setHostOffsets(host_offsets);

        FusedEquation equation =
            FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
        StampedExecutionPlan plan = equation.stamp({{"x.values", values}, {"x.offsets", offsets}}, stream);
        // The fill's write, the reads of x and the fill, and the write of y.
        EXPECT_EQ(plan.logicalByteCount(), 7U * channels * sizeof(float) * 4U);
        EXPECT_EQ(plan.logicalByteCount(2), 5U * channels * sizeof(float) * 4U);
        return std::vector<uint64_t>{plan.logicalFlopCount(), plan.logicalByteCount(), plan.logicalByteCount(2)};
    };

    EXPECT_EQ(logical_work_for_capacity(8), logical_work_for_capacity(16));
}

TEST(RaggedExpression, RaggedSoftmaxLogicalWorkUsesActivePrefixAndIgnoresUnusedCapacity) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t outer_per_value = 2;
    constexpr uint64_t channels = 3;
    constexpr uint64_t elements_per_value = outer_per_value * channels;
    const std::vector<uint64_t> host_offsets{0, 2, 5, 7};

    auto logical_work_for = [&](uint64_t capacity, bool log_softmax) {
        const RaggedTensorDescriptor descriptor =
            makeDescriptor(DataType::FP32, {outer_per_value, channels}, batch_size, capacity, DataType::UINT32);
        const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
        const RaggedExpression y = log_softmax ? ragged.log_softmax() : ragged.softmax();

        Tensor values = makeGpuTensor<float>(
            {capacity, outer_per_value, channels}, std::vector<float>(capacity * elements_per_value, 1.0F), stream);
        // Device metadata is deliberately stale. Logical-work telemetry must
        // consume only the authoritative host partition.
        Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 0U, 0U, 0U}, stream);
        RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
        partition.setHostOffsets(host_offsets);

        FusedEquation forward =
            FusedEquation::compile(Expression::outputs({{"y", y.getValues()}}).physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"x.values"}, "dy");
        Tensor dy = makeGpuTensor<float>(
            {capacity, outer_per_value, channels}, std::vector<float>(capacity * elements_per_value, 1.0F), stream);
        auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(
            {{"x.values", values}, {"x.offsets", offsets}, {"dy", dy}}, stream);

        const uint64_t full_elements = 7U * elements_per_value;
        const uint64_t prefix_elements = 5U * elements_per_value;
        EXPECT_EQ(forward_plan.logicalFlopCount(), full_elements * 5U);
        EXPECT_EQ(forward_plan.logicalByteCount(), full_elements * sizeof(float) * 2U);
        EXPECT_EQ(backward_plan.logicalFlopCount(), full_elements * 5U);
        EXPECT_EQ(backward_plan.logicalByteCount(), full_elements * sizeof(float) * 3U);
        EXPECT_EQ(forward_plan.logicalFlopCount(2), prefix_elements * 5U);
        EXPECT_EQ(forward_plan.logicalByteCount(2), prefix_elements * sizeof(float) * 2U);
        EXPECT_EQ(backward_plan.logicalFlopCount(2), prefix_elements * 5U);
        EXPECT_EQ(backward_plan.logicalByteCount(2), prefix_elements * sizeof(float) * 3U);

        std::vector<uint64_t> work{forward_plan.logicalFlopCount(),
                                   forward_plan.logicalByteCount(),
                                   backward_plan.logicalFlopCount(),
                                   backward_plan.logicalByteCount(),
                                   forward_plan.logicalFlopCount(2),
                                   forward_plan.logicalByteCount(2),
                                   backward_plan.logicalFlopCount(2),
                                   backward_plan.logicalByteCount(2)};

        partition.setHostOffsets({0, 0, 0, 0});
        EXPECT_EQ(forward_plan.logicalFlopCount(), 0U);
        EXPECT_EQ(forward_plan.logicalByteCount(), 0U);
        EXPECT_EQ(backward_plan.logicalFlopCount(), 0U);
        EXPECT_EQ(backward_plan.logicalByteCount(), 0U);
        return work;
    };

    EXPECT_EQ(logical_work_for(8, false), logical_work_for(16, false));
    EXPECT_EQ(logical_work_for(8, true), logical_work_for(16, true));
}

TEST(RaggedExpression, SegmentedScanAndMinMaxBackwardUseOnlyActivePrefix) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    const std::vector<uint64_t> host_offsets{0, 2, 5, 7};

    auto logical_work_for_capacity = [&](uint64_t capacity) {
        // Keep this test isolated to the scan family.  Using a higher-
        // level RaggedExpression operation such as segment_softmax() also lowers
        // segmented reduction/broadcast stages, whose runtime-active accounting
        // has its own tests (SegmentedReductionsUseActivePrefix...,
        // SegmentedBroadcastBackwardUsesSameValidPrefix...).
        //
        // A plain segmented scan is still a genuine row-partition-driven ragged
        // operator: its semantic extent comes from the authoritative host offsets.
        // Unlike ragged.getValues(), the plain input does not already carry a
        // valuewise ragged-runtime-extent annotation, so the public segmentedScan
        // API is the canonical construction and does not require the private
        // RaggedExpression metadata-bearing helper.
        const Expression values_expr = Expression::input("x.values", DataType::FP32, DataType::FP32);
        const Expression offsets_expr = Expression::input("x.offsets", DataType::UINT32, DataType::UINT32);
        const Expression y = values_expr.segmentedScan(offsets_expr, ScanOp::Max, true, false);

        Tensor values = makeGpuTensor<float>({capacity}, std::vector<float>(capacity, 1.0F), stream);
        Tensor dy = makeGpuTensor<float>({capacity}, std::vector<float>(capacity, 1.0F), stream);
        Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 0U, 0U, 0U}, stream);
        RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
        partition.setHostOffsets(host_offsets);

        FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"x.values"}, "dy");
        auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(
            {{"x.values", values}, {"x.offsets", offsets}, {"dy", dy}}, stream);

        const auto logical_work = [&](uint64_t valid_rows) {
            return std::vector<uint64_t>{forward_plan.logicalFlopCount(valid_rows),
                                         forward_plan.logicalByteCount(valid_rows),
                                         backward_plan.logicalFlopCount(valid_rows),
                                         backward_plan.logicalByteCount(valid_rows)};
        };

        const std::vector<uint64_t> full_work = logical_work(0);
        const std::vector<uint64_t> prefix_work = logical_work(2);
        EXPECT_GT(full_work[0], 0U);
        EXPECT_GT(full_work[1], 0U);
        EXPECT_GT(full_work[2], 0U);
        EXPECT_GT(full_work[3], 0U);
        EXPECT_LT(prefix_work[0], full_work[0]);
        EXPECT_LT(prefix_work[1], full_work[1]);
        EXPECT_LT(prefix_work[2], full_work[2]);
        EXPECT_LT(prefix_work[3], full_work[3]);

        // Change only rows after the valid two-row prefix. The prefix telemetry
        // must remain unchanged even though complete-batch logical work changes.
        partition.setHostOffsets({0, 2, 5, 8});
        EXPECT_EQ(logical_work(2), prefix_work);
        EXPECT_NE(logical_work(0), full_work);

        std::vector<uint64_t> result = full_work;
        result.insert(result.end(), prefix_work.begin(), prefix_work.end());
        return result;
    };

    // The same semantic row partition must report the same logical work despite
    // a larger unused packed capacity.
    EXPECT_EQ(logical_work_for_capacity(8), logical_work_for_capacity(16));
}

TEST(RaggedExpression, SegmentedReduceMinMaxBackwardUsesActivePrefixAndValidSegmentGradient) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    const std::vector<uint64_t> host_offsets{0, 2, 5, 7};

    auto logical_work_for_capacity = [&](uint64_t capacity) {
        const RaggedTensorDescriptor descriptor =
            makeDescriptor(DataType::FP32, {}, batch_size, capacity, DataType::UINT32);
        const RaggedExpression ragged = RaggedExpression::input("x", descriptor);

        FusedEquation forward = FusedEquation::compile(
            Expression::outputs({{"y", ragged.segment_max()}}).physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"x.values"}, "dy");

        Tensor values = makeGpuTensor<float>({capacity}, std::vector<float>(capacity, 1.0F), stream);
        Tensor dy = makeGpuTensor<float>({batch_size}, std::vector<float>(batch_size, 1.0F), stream);
        Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 0U, 0U, 0U}, stream);
        RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
        partition.setHostOffsets(host_offsets);

        auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(
            {{"x.values", values}, {"x.offsets", offsets}, {"dy", dy}}, stream);

        // Forward segmented reduction has its own test. This gates only the
        // min/max backward routing stage.
        const uint64_t full_active_values = 7U;
        const uint64_t prefix_active_values = 5U;
        constexpr uint64_t valid_rows = 2;
        EXPECT_EQ(backward_plan.logicalFlopCount(), full_active_values * 2U);
        EXPECT_EQ(backward_plan.logicalByteCount(),
                  full_active_values * sizeof(float) * 2U + batch_size * sizeof(float));
        EXPECT_EQ(backward_plan.logicalFlopCount(valid_rows), prefix_active_values * 2U);
        EXPECT_EQ(backward_plan.logicalByteCount(valid_rows),
                  prefix_active_values * sizeof(float) * 2U + valid_rows * sizeof(float));

        return std::vector<uint64_t>{backward_plan.logicalFlopCount(),
                                     backward_plan.logicalByteCount(),
                                     backward_plan.logicalFlopCount(valid_rows),
                                     backward_plan.logicalByteCount(valid_rows)};
    };

    EXPECT_EQ(logical_work_for_capacity(8), logical_work_for_capacity(16));
}

TEST(RaggedExpression, PackedLayerNormCountsActivePrefixAndFixedAffineOperands) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t hidden = 4;
    const std::vector<uint64_t> host_offsets{0, 2, 5, 7};

    auto logical_work_for_capacity = [&](uint64_t capacity) {
        const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
        const Expression scale = Expression::input("scale", DataType::FP32, DataType::FP32);
        const Expression bias = Expression::input("bias", DataType::FP32, DataType::FP32);
        const Expression offsets_expr = Expression::input("offsets", DataType::UINT32, DataType::UINT32);
        const Expression packed = x.withRaggedRuntimeExtent(offsets_expr, batch_size, capacity, hidden);
        const Expression y = Expression::layerNorm(
            packed, scale, bias, hidden, 1.0e-5, DataType::FP32, DataType::FP32, capacity);

        Tensor x_tensor = makeGpuTensor<float>(
            {capacity, hidden}, std::vector<float>(capacity * hidden, 1.0F), stream);
        Tensor scale_tensor = makeGpuTensor<float>({hidden}, std::vector<float>(hidden, 1.0F), stream);
        Tensor bias_tensor = makeGpuTensor<float>({hidden}, std::vector<float>(hidden, 0.0F), stream);
        Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 0U, 0U, 0U}, stream);
        RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
        partition.setHostOffsets(host_offsets);

        FusedEquation equation =
            FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
        StampedExecutionPlan plan = equation.stamp(
            {{"x", x_tensor}, {"scale", scale_tensor}, {"bias", bias_tensor}, {"offsets", offsets}}, stream);

        const uint64_t full_elements = 7U * hidden;
        const uint64_t prefix_elements = 5U * hidden;
        EXPECT_EQ(plan.logicalFlopCount(), full_elements * 8U);
        EXPECT_EQ(plan.logicalByteCount(),
                  full_elements * sizeof(float) * 2U + hidden * sizeof(float) * 2U);
        EXPECT_EQ(plan.logicalFlopCount(2), prefix_elements * 8U);
        EXPECT_EQ(plan.logicalByteCount(2),
                  prefix_elements * sizeof(float) * 2U + hidden * sizeof(float) * 2U);

        return std::vector<uint64_t>{plan.logicalFlopCount(),
                                     plan.logicalByteCount(),
                                     plan.logicalFlopCount(2),
                                     plan.logicalByteCount(2)};
    };

    EXPECT_EQ(logical_work_for_capacity(9), logical_work_for_capacity(18));
}

// A packed norm's backward reads x where it is, through its row partition: the plan has no kernel copying x (with
// its marker) into a tensor nothing reads (plan audit, 2262).
TEST(RaggedExpression, PackedNormBackwardReadsXWhereItIs) {
    constexpr uint64_t batch_size = 3;
    constexpr uint64_t capacity = 9;
    constexpr uint64_t hidden = 4;
    for (const bool layer_norm : {false, true}) {
        SCOPED_TRACE(layer_norm ? "LayerNorm" : "RMSNorm");
        const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
        const Expression scale = Expression::input("scale", DataType::FP32, DataType::FP32);
        const Expression offsets = Expression::input("offsets", DataType::UINT32, DataType::UINT32);
        const Expression packed = x.withRaggedRuntimeExtent(offsets, batch_size, capacity, hidden);
        const Expression y =
            layer_norm ? Expression::layerNorm(packed, scale, Expression::input("bias", DataType::FP32, DataType::FP32), hidden,
                                               1.0e-5, DataType::FP32, DataType::FP32, capacity)
                       : Expression::rmsNorm(packed, scale, hidden, 1.0e-5, DataType::FP32, DataType::FP32, capacity);
        const PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
        // The norm VJP needs the forward's shapes.
        std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims{
            {"x", {capacity, hidden}}, {"scale", {hidden}}, {"offsets", {batch_size + 1}}};
        if (layer_norm)
            forward_input_dims.emplace("bias", std::vector<uint64_t>{hidden});
        PhysicalOutputs backward =
            buildBackwardOutputsWithForwardValueRequirements(forward, {"x", "scale"}, std::string("dy"), forward_input_dims)
                .outputs;
        std::vector<DataType> input_dtypes(backward.expr->inputs.size(), DataType::FP32);
        std::optional<uint32_t> x_slot;
        for (const NamedInput& input : backward.expr->inputs) {
            if (input.name.ends_with("offsets"))
                input_dtypes.at(input.slot) = DataType::UINT32;
            if (input.name == "x")
                x_slot = input.slot;
        }
        ASSERT_TRUE(x_slot.has_value());
        resolveOutputsDTypesInPlace(backward, input_dtypes);

        for (const PhysicalExecutionStage& stage : planStagesForTest(backward)) {
            if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel)
                continue;
            EXPECT_EQ(std::count(stage.input_value_ids.begin(), stage.input_value_ids.end(), x_slot.value()), 0)
                << "a fused kernel reads x: the norm backward reads x itself";
        }
    }
}

// A packed-row projection of a reshaped value, as Attention's output projection reads its heads: merged =
// marker(reshape(O [rows, H, D]) to [rows, H * D]), y = merged @ W, where O is a ragged value's execution values: O's
// own marker of the same row partition (RaggedExpression::getValues; ragged attention's output is one). The forward
// and the weight gradient merged^T @ dy read O where it is, through the row partition: their plans have no fused
// kernel copying O with its marker first. The ragged attention forwards and backwards had that kernel (plan audit
// 2259-2273: "FusedKernel reads {offsets, fwd:ret O} writes [rows,H,D]" before the output projection's matmuls).
// On failure the expression's nodes and stages are printed.
TEST(RaggedExpression, PackedProjectionOfAReshapedValueReadsItWhereItIs) {
    constexpr uint64_t batch_size = 2;
    constexpr uint64_t capacity = 8;
    constexpr uint64_t heads = 2;
    constexpr uint64_t head_dim = 4;
    constexpr uint64_t width = heads * head_dim;
    constexpr uint64_t out_features = 3;
    for (const bool retained : {false, true})
    for (const bool marked : {false, true}) {
        SCOPED_TRACE(retained ? "O a stage's output the backward retains (softmax, as attention's O)" : "O an input");
        SCOPED_TRACE(marked ? "O behind its own marker of the same partition" : "O unmarked");
        const Expression a = Expression::input("a", DataType::FP32, DataType::FP32);
        const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
        const Expression offsets = Expression::input("offsets", DataType::UINT32, DataType::UINT32);
        const Expression source = retained ? a.softmax() : a;
        const Expression o = marked ? source.withRaggedRuntimeExtent(offsets, batch_size, capacity, width) : source;
        const Expression merged = o.reshape({capacity, width}).withRaggedRuntimeExtent(offsets, batch_size, capacity, width);
        const Expression y = Expression::matmul(merged, w, false, false, DataType::FP32, DataType::FP32, capacity);
        const PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
        const std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims{
            {"a", {capacity, heads, head_dim}}, {"w", {width, out_features}}, {"offsets", {batch_size + 1}}};
        PhysicalOutputs backward =
            buildBackwardOutputsWithForwardValueRequirements(forward, {"w"}, std::string("dy"), forward_input_dims).outputs;
        std::vector<DataType> input_dtypes(backward.expr->inputs.size(), DataType::FP32);
        for (const NamedInput& input : backward.expr->inputs) {
            if (input.name.ends_with("offsets"))
                input_dtypes.at(input.slot) = DataType::UINT32;
        }
        resolveOutputsDTypesInPlace(backward, input_dtypes);

        PhysicalOutputs resolved_forward = forward;
        std::vector<DataType> forward_dtypes(resolved_forward.expr->inputs.size(), DataType::FP32);
        for (const NamedInput& input : resolved_forward.expr->inputs) {
            if (input.name == "offsets")
                forward_dtypes.at(input.slot) = DataType::UINT32;
        }
        resolveOutputsDTypesInPlace(resolved_forward, forward_dtypes);
        size_t forward_fused = 0;
        for (const PhysicalExecutionStage& stage : planStagesForTest(resolved_forward))
            forward_fused += stage.kind == PhysicalExecutionStage::Kind::FusedKernel ? 1u : 0u;
        EXPECT_EQ(forward_fused, 0u) << "the forward copies O before its matmul";

        std::string listing = "backward nodes:\n";
        for (uint32_t i = 0; i < backward.expr->nodes.size(); ++i) {
            const ExprNode& node = backward.expr->nodes[i];
            const ExprOpInfo* info = findExprOpInfo(node.op);
            listing += "  " + std::to_string(i) + " " + (info != nullptr ? info->name : "?");
            if (node.op == ExprOp::INPUT && node.input_slot < backward.expr->inputs.size())
                listing += " " + backward.expr->inputs[node.input_slot].name;
            for (const uint32_t operand : {node.lhs, node.rhs, node.aux})
                if (operand != UINT32_MAX)
                    listing += " " + std::to_string(operand);
            if (node.op == ExprOp::RESHAPE) {
                listing += " to [";
                for (const uint64_t d : node.reshape_dims)
                    listing += std::to_string(d) + ",";
                listing += "]";
            }
            if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT)
                listing += " per-value " + std::to_string(node.ragged_runtime_elements_per_value) + " capacity " +
                           std::to_string(node.ragged_runtime_max_active_values);
            listing += "\n";
        }
        const std::vector<PhysicalExecutionStage> stages = planStagesForTest(backward);
        listing += "stages:";
        size_t fused = 0;
        for (const PhysicalExecutionStage& stage : stages) {
            listing += " " + std::to_string(static_cast<int>(stage.kind));
            fused += stage.kind == PhysicalExecutionStage::Kind::FusedKernel ? 1u : 0u;
        }
        EXPECT_EQ(fused, 0u) << "the weight gradient copies its operand before the matmul\n" << listing;
        EXPECT_EQ(std::count_if(stages.begin(), stages.end(),
                                [](const PhysicalExecutionStage& stage) {
                                    return stage.kind == PhysicalExecutionStage::Kind::Matmul;
                                }),
                  1)
            << listing;
    }
}

TEST(RaggedExpression, PackedRmsNormUsesActivePrefixRequestedOutputsAndCapacityInvariantWork) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t hidden = 4;
    const std::vector<uint64_t> host_offsets{0, 2, 5, 7};

    auto both_routes_work_for_capacity = [&](uint64_t capacity) {
        const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
        const Expression scale = Expression::input("scale", DataType::FP32, DataType::FP32);
        const Expression offsets_expr = Expression::input("offsets", DataType::UINT32, DataType::UINT32);
        const Expression packed = x.withRaggedRuntimeExtent(offsets_expr, batch_size, capacity, hidden);
        const Expression y = Expression::rmsNorm(
            packed, scale, hidden, 1.0e-5, DataType::FP32, DataType::FP32, capacity);

        FusedEquation forward =
            FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"x", "scale"}, "dy");

        Tensor x_tensor = makeGpuTensor<float>(
            {capacity, hidden}, std::vector<float>(capacity * hidden, 1.0F), stream);
        Tensor scale_tensor = makeGpuTensor<float>({hidden}, std::vector<float>(hidden, 1.0F), stream);
        Tensor dy_tensor = makeGpuTensor<float>(
            {capacity, hidden}, std::vector<float>(capacity * hidden, 1.0F), stream);
        Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 0U, 0U, 0U}, stream);
        RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
        partition.setHostOffsets(host_offsets);

        auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(
            {{"x", x_tensor}, {"scale", scale_tensor}, {"offsets", offsets}, {"dy", dy_tensor}}, stream);

        const uint64_t full_elements = 7U * hidden;
        const uint64_t prefix_elements = 5U * hidden;
        EXPECT_EQ(forward_plan.logicalFlopCount(), full_elements * 6U);
        EXPECT_EQ(forward_plan.logicalByteCount(),
                  full_elements * sizeof(float) * 2U + hidden * sizeof(float));
        EXPECT_EQ(backward_plan.logicalFlopCount(), full_elements * 12U);
        EXPECT_EQ(backward_plan.logicalByteCount(),
                  full_elements * sizeof(float) * 3U + hidden * sizeof(float) * 2U);
        EXPECT_EQ(forward_plan.logicalFlopCount(2), prefix_elements * 6U);
        EXPECT_EQ(forward_plan.logicalByteCount(2),
                  prefix_elements * sizeof(float) * 2U + hidden * sizeof(float));
        EXPECT_EQ(backward_plan.logicalFlopCount(2), prefix_elements * 12U);
        EXPECT_EQ(backward_plan.logicalByteCount(2),
                  prefix_elements * sizeof(float) * 3U + hidden * sizeof(float) * 2U);

        return std::vector<uint64_t>{forward_plan.logicalFlopCount(),
                                     forward_plan.logicalByteCount(),
                                     backward_plan.logicalFlopCount(),
                                     backward_plan.logicalByteCount(),
                                     forward_plan.logicalFlopCount(2),
                                     forward_plan.logicalByteCount(2),
                                     backward_plan.logicalFlopCount(2),
                                     backward_plan.logicalByteCount(2)};
    };

    EXPECT_EQ(both_routes_work_for_capacity(9), both_routes_work_for_capacity(18));

    // Prove logical bytes follow authored gradient routes rather than cuDNN's
    // physical requirement to allocate both dX and dScale.
    constexpr uint64_t capacity = 9;
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression scale = Expression::input("scale", DataType::FP32, DataType::FP32);
    const Expression offsets_expr = Expression::input("offsets", DataType::UINT32, DataType::UINT32);
    const Expression packed = x.withRaggedRuntimeExtent(offsets_expr, batch_size, capacity, hidden);
    const Expression y = Expression::rmsNorm(
        packed, scale, hidden, 1.0e-5, DataType::FP32, DataType::FP32, capacity);
    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);

    Tensor x_tensor = makeGpuTensor<float>(
        {capacity, hidden}, std::vector<float>(capacity * hidden, 1.0F), stream);
    Tensor scale_tensor = makeGpuTensor<float>({hidden}, std::vector<float>(hidden, 1.0F), stream);
    Tensor dy_tensor = makeGpuTensor<float>(
        {capacity, hidden}, std::vector<float>(capacity * hidden, 1.0F), stream);
    Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 0U, 0U, 0U}, stream);
    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
    partition.setHostOffsets(host_offsets);

    auto backward_bytes_for = [&](const std::vector<std::string>& requested_inputs) {
        FusedEquation backward = forward.compileBackward(requested_inputs, "dy");
        auto plans = backward.stampForwardBackwardPair(
            {{"x", x_tensor}, {"scale", scale_tensor}, {"offsets", offsets}, {"dy", dy_tensor}}, stream);
        return plans.second.logicalByteCount();
    };

    const uint64_t active_elements = 7U * hidden;
    EXPECT_EQ(backward_bytes_for({"x"}),
              active_elements * sizeof(float) * 3U + hidden * sizeof(float));
    EXPECT_EQ(backward_bytes_for({"scale"}),
              active_elements * sizeof(float) * 2U + hidden * sizeof(float) * 2U);
    EXPECT_EQ(backward_bytes_for({"x", "scale"}),
              active_elements * sizeof(float) * 3U + hidden * sizeof(float) * 2U);

    partition.setHostOffsets({0, 0, 0, 0});
    EXPECT_EQ(backward_bytes_for({"x"}), 0U);
    EXPECT_EQ(backward_bytes_for({"scale"}), hidden * sizeof(float));
    EXPECT_EQ(backward_bytes_for({"x", "scale"}), hidden * sizeof(float));
}


TEST(RaggedExpression, SegmentedReductionsUseActivePrefixValidRowsAndExactMeanDistribution) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 4;
    constexpr uint64_t channels = 2;
    constexpr uint64_t valid_rows = 3;
    const std::vector<uint64_t> host_offsets{0, 2, 2, 5, 6};  // lengths [2,0,3,1]

    auto logical_work_for = [&](uint64_t capacity,
                                ExprOp op,
                                const std::vector<uint64_t>& published_offsets) {
        const RaggedTensorDescriptor descriptor =
            makeDescriptor(DataType::FP32, {channels}, batch_size, capacity, DataType::UINT32);
        const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
        const Expression y = [&]() -> Expression {
            switch (op) {
                case ExprOp::SEGMENTED_REDUCE_SUM:
                    return ragged.segment_sum();
                case ExprOp::SEGMENTED_REDUCE_MIN:
                    return ragged.segment_min();
                case ExprOp::SEGMENTED_REDUCE_MAX:
                    return ragged.segment_max();
                case ExprOp::SEGMENTED_REDUCE_MEAN:
                    return ragged.segment_mean();
                default:
                    throw std::invalid_argument("Test requires a segmented reduction op.");
            }
        }();

        Tensor values = makeGpuTensor<float>(
            {capacity, channels}, std::vector<float>(capacity * channels, 1.0F), stream);
        // Device offsets are deliberately stale. Logical accounting must use
        // only the authoritative published host partition.
        Tensor offsets = makeGpuTensor<uint32_t>(
            {batch_size + 1}, std::vector<uint32_t>(batch_size + 1, 0U), stream);
        RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
        partition.setHostOffsets(published_offsets);

        FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
        StampedExecutionPlan plan = equation.stamp({{"x.values", values}, {"x.offsets", offsets}}, stream);
        return std::vector<uint64_t>{plan.logicalFlopCount(),
                                     plan.logicalByteCount(),
                                     plan.logicalFlopCount(valid_rows),
                                     plan.logicalByteCount(valid_rows)};
    };

    const uint64_t full_active_elements = 6U * channels;
    const uint64_t prefix_active_elements = 5U * channels;
    const uint64_t full_output_elements = batch_size * channels;
    const uint64_t prefix_output_elements = valid_rows * channels;
    const uint64_t full_bytes = (full_active_elements + full_output_elements) * sizeof(float);
    const uint64_t prefix_bytes = (prefix_active_elements + prefix_output_elements) * sizeof(float);

    for (ExprOp op : {ExprOp::SEGMENTED_REDUCE_SUM,
                      ExprOp::SEGMENTED_REDUCE_MIN,
                      ExprOp::SEGMENTED_REDUCE_MAX}) {
        const std::vector<uint64_t> work = logical_work_for(12, op, host_offsets);
        EXPECT_EQ(work, (std::vector<uint64_t>{full_active_elements, full_bytes,
                                               prefix_active_elements, prefix_bytes}));
        EXPECT_EQ(work, logical_work_for(24, op, host_offsets));
    }

    // Mean adds one division per channel for every non-empty row.  The full
    // partition has 3 non-empty rows; the first 3 valid rows have 2.
    const std::vector<uint64_t> mean_work =
        logical_work_for(12, ExprOp::SEGMENTED_REDUCE_MEAN, host_offsets);
    EXPECT_EQ(mean_work,
              (std::vector<uint64_t>{full_active_elements + 3U * channels,
                                     full_bytes,
                                     prefix_active_elements + 2U * channels,
                                     prefix_bytes}));
    EXPECT_EQ(mean_work, logical_work_for(24, ExprOp::SEGMENTED_REDUCE_MEAN, host_offsets));

    // Same total active values, different row distribution: sum/min/max work is
    // unchanged, while mean changes exactly with the non-empty-row count.
    const std::vector<uint64_t> redistributed{0, 1, 3, 5, 6};  // [1,2,2,1], 4 non-empty
    const std::vector<uint64_t> redistributed_sum =
        logical_work_for(12, ExprOp::SEGMENTED_REDUCE_SUM, redistributed);
    EXPECT_EQ(redistributed_sum[0], full_active_elements);
    EXPECT_EQ(redistributed_sum[1], full_bytes);
    const std::vector<uint64_t> redistributed_mean =
        logical_work_for(12, ExprOp::SEGMENTED_REDUCE_MEAN, redistributed);
    EXPECT_EQ(redistributed_mean[0], full_active_elements + 4U * channels);
    EXPECT_EQ(redistributed_mean[1], full_bytes);
    EXPECT_EQ(redistributed_mean[2], prefix_active_elements + 3U * channels);
    EXPECT_EQ(redistributed_mean[3], prefix_bytes);

    // Empty valid rows still produce segment outputs, so logical bytes contain
    // the valid segment-side writes even when packed input work is zero.
    const std::vector<uint64_t> empty =
        logical_work_for(12, ExprOp::SEGMENTED_REDUCE_MEAN, {0, 0, 0, 0, 0});
    EXPECT_EQ(empty[0], 0U);
    EXPECT_EQ(empty[1], full_output_elements * sizeof(float));
    EXPECT_EQ(empty[2], 0U);
    EXPECT_EQ(empty[3], prefix_output_elements * sizeof(float));
}

TEST(RaggedExpression, SegmentedBroadcastBackwardUsesSameValidPrefixAndIgnoresCapacity) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 4;
    constexpr uint64_t channels = 2;
    constexpr uint64_t valid_rows = 3;
    const std::vector<uint64_t> host_offsets{0, 2, 2, 5, 6};

    auto backward_work_for = [&](uint64_t capacity, bool normalized) {
        const RaggedTensorDescriptor descriptor =
            makeDescriptor(DataType::FP32, {channels}, batch_size, capacity, DataType::UINT32);
        const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
        const Expression y = normalized ? ragged.segment_mean() : ragged.segment_sum();
        FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"x.values"}, "dy");

        Tensor values = makeGpuTensor<float>(
            {capacity, channels}, std::vector<float>(capacity * channels, 1.0F), stream);
        Tensor dy = makeGpuTensor<float>(
            {batch_size, channels}, std::vector<float>(batch_size * channels, 1.0F), stream);
        Tensor offsets = makeGpuTensor<uint32_t>(
            {batch_size + 1}, std::vector<uint32_t>(batch_size + 1, 0U), stream);
        RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
        partition.setHostOffsets(host_offsets);

        auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(
            {{"x.values", values}, {"x.offsets", offsets}, {"dy", dy}}, stream);
        (void)forward_plan;

        const auto work = [&](uint64_t rows) {
            return std::vector<uint64_t>{backward_plan.logicalFlopCount(rows),
                                         backward_plan.logicalByteCount(rows)};
        };
        const std::vector<uint64_t> full_work = work(0);
        const std::vector<uint64_t> prefix_work = work(valid_rows);

        // Mutating only the tail row must not alter valid-prefix accounting.
        partition.setHostOffsets({0, 2, 2, 5, 8});
        EXPECT_EQ(work(valid_rows), prefix_work);
        EXPECT_NE(work(0), full_work);

        std::vector<uint64_t> result = full_work;
        result.insert(result.end(), prefix_work.begin(), prefix_work.end());
        return result;
    };

    const uint64_t full_active_elements = 6U * channels;
    const uint64_t prefix_active_elements = 5U * channels;
    const uint64_t full_segment_elements = batch_size * channels;
    const uint64_t prefix_segment_elements = valid_rows * channels;
    const uint64_t full_bytes = (full_segment_elements + full_active_elements) * sizeof(float);
    const uint64_t prefix_bytes = (prefix_segment_elements + prefix_active_elements) * sizeof(float);

    const std::vector<uint64_t> sum_work = backward_work_for(12, false);
    EXPECT_EQ(sum_work,
              (std::vector<uint64_t>{full_active_elements, full_bytes,
                                     prefix_active_elements, prefix_bytes}));
    EXPECT_EQ(sum_work, backward_work_for(24, false));

    const std::vector<uint64_t> mean_work = backward_work_for(12, true);
    EXPECT_EQ(mean_work,
              (std::vector<uint64_t>{full_active_elements * 2U, full_bytes,
                                     prefix_active_elements * 2U, prefix_bytes}));
    EXPECT_EQ(mean_work, backward_work_for(24, true));
}

TEST(RaggedExpression, OrdinarySoftmaxExecutionUsesExactActivePrefixAndFinalAxis) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t capacity = 5;
    constexpr uint64_t active_values = 4;
    constexpr uint64_t outer_per_value = 2;
    constexpr uint64_t channels = 3;
    constexpr float sentinel = 73.0F;

    const RaggedTensorDescriptor descriptor = makeDescriptor(DataType::FP32, {outer_per_value, channels}, batch_size, capacity);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    const RaggedExpression ordinary = ragged.softmax();

    std::vector<float> packed(capacity * outer_per_value * channels, std::numeric_limits<float>::quiet_NaN());
    for (uint64_t i = 0; i < active_values * outer_per_value * channels; ++i) {
        packed[i] = static_cast<float>((static_cast<int>(i * 7) % 19) - 8) * 0.31F;
    }
    Tensor x = makeGpuTensor<float>({capacity, outer_per_value, channels}, packed, stream);
    Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0, 2, 2, 4}, stream);
    RowPartitionRuntime(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32))
        .setHostOffsets({0, 2, 2, 4});

    std::vector<float> output_init(capacity * outer_per_value * channels, sentinel);
    Tensor output = makeGpuTensor<float>({capacity, outer_per_value, channels}, output_init, stream);
    Tensor result = runExpressionOutput(ordinary.getValues(),
                                        {{"x.values", x}, {"x.offsets", offsets}},
                                        "y",
                                        stream,
                                        output);
    const std::vector<float> actual = copyToCpuValues(result, stream);

    std::vector<float> expected(output_init);
    for (uint64_t value = 0; value < active_values; ++value) {
        for (uint64_t outer = 0; outer < outer_per_value; ++outer) {
            const uint64_t base = (value * outer_per_value + outer) * channels;
            float maximum = -std::numeric_limits<float>::infinity();
            for (uint64_t c = 0; c < channels; ++c) maximum = std::max(maximum, packed[base + c]);
            float sum = 0.0F;
            for (uint64_t c = 0; c < channels; ++c) sum += std::exp(packed[base + c] - maximum);
            for (uint64_t c = 0; c < channels; ++c) expected[base + c] = std::exp(packed[base + c] - maximum) / sum;
        }
    }
    expectNearActiveThenKeptMarker(actual, expected, active_values * outer_per_value * channels, 2.0e-5F);

    Tensor segmented = runExpressionOutput(ragged.segment_softmax().getValues(),
                                           {{"x.values", x}, {"x.offsets", offsets}},
                                           "segmented",
                                           stream);
    const std::vector<float> segmented_values = copyToCpuValues(segmented, stream);
    bool found_deliberate_difference = false;
    for (uint64_t i = 0; i < active_values * outer_per_value * channels; ++i) {
        found_deliberate_difference = found_deliberate_difference || std::fabs(segmented_values[i] - actual[i]) > 1.0e-4F;
    }
    EXPECT_TRUE(found_deliberate_difference)
        << "ordinary final-axis Softmax and segmented sequence Softmax must have different semantics";

    std::vector<float> dy_values(capacity * outer_per_value * channels, std::numeric_limits<float>::quiet_NaN());
    for (uint64_t i = 0; i < active_values * outer_per_value * channels; ++i) {
        dy_values[i] = static_cast<float>((static_cast<int>(i * 5) % 13) - 6) * 0.17F;
    }
    Tensor dy = makeGpuTensor<float>({capacity, outer_per_value, channels}, dy_values, stream);
    std::vector<float> dx_init(capacity * outer_per_value * channels, sentinel);
    Tensor dx = makeGpuTensor<float>({capacity, outer_per_value, channels}, dx_init, stream);
    Tensor backward = runBackwardOutput(ordinary.getValues(),
                                        {{"x.values", x}, {"x.offsets", offsets}, {"dy", dy}},
                                        "x.values",
                                        "dy",
                                        stream,
                                        dx);
    const std::vector<float> actual_dx = copyToCpuValues(backward, stream);
    std::vector<float> expected_dx(dx_init);
    for (uint64_t value = 0; value < active_values; ++value) {
        for (uint64_t outer = 0; outer < outer_per_value; ++outer) {
            const uint64_t base = (value * outer_per_value + outer) * channels;
            float dot = 0.0F;
            for (uint64_t c = 0; c < channels; ++c) dot += dy_values[base + c] * expected[base + c];
            for (uint64_t c = 0; c < channels; ++c) {
                expected_dx[base + c] = expected[base + c] * (dy_values[base + c] - dot);
            }
        }
    }
    expectNearActiveThenKeptMarker(actual_dx, expected_dx, active_values * outer_per_value * channels, 3.0e-5F);
}

TEST(RaggedExpression, OrdinarySoftmaxReusesOneStampedStateAcrossShortLongAllEmptyShortActivePrefixes) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t capacity = 6;
    constexpr uint64_t channels = 3;
    constexpr float sentinel = 411.0F;

    const RaggedTensorDescriptor descriptor =
        makeDescriptor(DataType::FP32, {channels}, batch_size, capacity, DataType::UINT32);
    const RaggedExpression ordinary = RaggedExpression::input("x", descriptor).softmax();

    Tensor x = makeGpuTensor<float>({capacity, channels},
                                    std::vector<float>(capacity * channels, std::numeric_limits<float>::quiet_NaN()),
                                    stream);
    Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 1U, 1U, 2U}, stream);
    RowPartitionRuntime partition(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32));
    partition.setHostOffsets({0, 1, 1, 2});

    Tensor output(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, channels}));
    output.fill(sentinel, stream);

    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"y", ordinary.getValues()}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x.values", x}, {"x.offsets", offsets}},
                                               stream,
                                               {},
                                               {{"y", output}});

    auto run_case = [&](const std::vector<uint32_t>& device_offsets, int seed) {
        ASSERT_EQ(device_offsets.size(), batch_size + 1);
        const uint64_t active_values = device_offsets.back();

        std::vector<float> packed(capacity * channels, std::numeric_limits<float>::quiet_NaN());
        for (uint64_t i = 0; i < active_values * channels; ++i) {
            packed[i] = static_cast<float>((static_cast<int>(i * 7) + seed * 5) % 23 - 11) * 0.21F;
        }
        overwriteGpuTensor<float>(x, packed, stream);
        overwriteGpuTensor<uint32_t>(offsets, device_offsets, stream);
        std::vector<uint64_t> host_offsets(device_offsets.begin(), device_offsets.end());
        partition.setHostOffsets(std::move(host_offsets));
        output.fill(sentinel, stream);

        plan.run();
        stream.synchronize();
        const std::vector<float> actual = copyToCpuValues(plan.output("y"), stream);
        std::vector<float> expected(capacity * channels, sentinel);
        for (uint64_t value = 0; value < active_values; ++value) {
            const uint64_t base = value * channels;
            float maximum = -std::numeric_limits<float>::infinity();
            for (uint64_t c = 0; c < channels; ++c) maximum = std::max(maximum, packed[base + c]);
            float denominator = 0.0F;
            for (uint64_t c = 0; c < channels; ++c) denominator += std::exp(packed[base + c] - maximum);
            for (uint64_t c = 0; c < channels; ++c) {
                expected[base + c] = std::exp(packed[base + c] - maximum) / denominator;
            }
        }
        expectNearActiveThenKeptMarker(actual, expected, active_values * channels, 3.0e-5F);
    };

    run_case({0U, 1U, 1U, 2U}, 1);  // short, with an interleaved empty row
    run_case({0U, 2U, 4U, 5U}, 2);  // long
    run_case({0U, 0U, 0U, 0U}, 3);  // all empty: true no-op over output storage
    run_case({0U, 0U, 1U, 2U}, 4);  // short again, different partition
}

TEST(RaggedExpression, OrdinarySoftmaxRuntimeRequiresAuthoritativeHostPartition) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 2;
    constexpr uint64_t capacity = 4;
    constexpr uint64_t channels = 3;
    const RaggedExpression ordinary =
        RaggedExpression::input("x", makeDescriptor(DataType::FP32, {channels}, batch_size, capacity)).softmax();

    Tensor x = makeGpuTensor<float>({capacity, channels},
                                    {0.1F, 0.2F, 0.3F,
                                     0.4F, 0.5F, 0.6F,
                                     99.0F, 99.0F, 99.0F,
                                     99.0F, 99.0F, 99.0F},
                                    stream);
    Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 1U, 2U}, stream);

    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"y", ordinary.getValues()}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x.values", x}, {"x.offsets", offsets}}, stream);

    try {
        plan.run();
        FAIL() << "Expected ordinary ragged Softmax to require an authoritative host row partition.";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("authoritative host row partition"), std::string::npos);
    }
}

TEST(RaggedExpression, OrdinaryLogSoftmaxExecutionSupportsUint64OffsetsAndDedicatedBackward) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 2;
    constexpr uint64_t capacity = 4;
    constexpr uint64_t active_values = 3;
    constexpr uint64_t outer_per_value = 2;
    constexpr uint64_t channels = 2;
    constexpr float sentinel = -91.0F;

    const RaggedTensorDescriptor descriptor =
        makeDescriptor(DataType::FP32, {outer_per_value, channels}, batch_size, capacity, DataType::UINT64);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    const RaggedExpression log_softmax = ragged.log_softmax();

    std::vector<float> packed(capacity * outer_per_value * channels, std::numeric_limits<float>::quiet_NaN());
    for (uint64_t i = 0; i < active_values * outer_per_value * channels; ++i) {
        packed[i] = static_cast<float>((static_cast<int>(i * 11) % 17) - 8) * 0.23F;
    }
    Tensor x = makeGpuTensor<float>({capacity, outer_per_value, channels}, packed, stream);
    Tensor offsets = makeGpuTensor<uint64_t>({batch_size + 1}, {0, 1, 3}, stream);
    RowPartitionRuntime(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT64))
        .setHostOffsets({0, 1, 3});

    Tensor y = makeGpuTensor<float>({capacity, outer_per_value, channels},
                                    std::vector<float>(capacity * outer_per_value * channels, sentinel),
                                    stream);
    Tensor result = runExpressionOutput(log_softmax.getValues(),
                                        {{"x.values", x}, {"x.offsets", offsets}},
                                        "y",
                                        stream,
                                        y);
    const std::vector<float> actual = copyToCpuValues(result, stream);
    std::vector<float> expected(capacity * outer_per_value * channels, sentinel);
    for (uint64_t value = 0; value < active_values; ++value) {
        for (uint64_t outer = 0; outer < outer_per_value; ++outer) {
            const uint64_t base = (value * outer_per_value + outer) * channels;
            const float maximum = std::max(packed[base], packed[base + 1]);
            const float log_denom = maximum + std::log(std::exp(packed[base] - maximum) + std::exp(packed[base + 1] - maximum));
            expected[base] = packed[base] - log_denom;
            expected[base + 1] = packed[base + 1] - log_denom;
        }
    }
    expectNearActiveThenKeptMarker(actual, expected, active_values * outer_per_value * channels, 3.0e-5F);

    std::vector<float> dy_values(capacity * outer_per_value * channels, std::numeric_limits<float>::quiet_NaN());
    for (uint64_t i = 0; i < active_values * outer_per_value * channels; ++i) {
        dy_values[i] = static_cast<float>((static_cast<int>(i * 3) % 9) - 4) * 0.19F;
    }
    Tensor dy = makeGpuTensor<float>({capacity, outer_per_value, channels}, dy_values, stream);
    Tensor dx = makeGpuTensor<float>({capacity, outer_per_value, channels},
                                     std::vector<float>(capacity * outer_per_value * channels, sentinel),
                                     stream);
    Tensor backward = runBackwardOutput(log_softmax.getValues(),
                                        {{"x.values", x}, {"x.offsets", offsets}, {"dy", dy}},
                                        "x.values",
                                        "dy",
                                        stream,
                                        dx);
    const std::vector<float> actual_dx = copyToCpuValues(backward, stream);
    std::vector<float> expected_dx(capacity * outer_per_value * channels, sentinel);
    for (uint64_t value = 0; value < active_values; ++value) {
        for (uint64_t outer = 0; outer < outer_per_value; ++outer) {
            const uint64_t base = (value * outer_per_value + outer) * channels;
            const float sum_dy = dy_values[base] + dy_values[base + 1];
            for (uint64_t c = 0; c < channels; ++c) {
                expected_dx[base + c] = dy_values[base + c] - std::exp(expected[base + c]) * sum_dy;
            }
        }
    }
    expectNearActiveThenKeptMarker(actual_dx, expected_dx, active_values * outer_per_value * channels, 4.0e-5F);
}

TEST(RaggedExpression, SegmentSoftmaxPreservesOffsetsAndRuntimeExtentForScalarValues) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {}, 3, 9));

    const RaggedExpression result = ragged.segment_softmax();

    EXPECT_TRUE(result.getOffsets().isSameLogicalNode(ragged.getOffsets()));
    EXPECT_TRUE(result.getRuntimeExtent().activeValueCountSource.isSameLogicalNode(ragged.getRuntimeExtent().activeValueCountSource));
    EXPECT_EQ(result.getRuntimeExtent().activeValueCountIndex, ragged.getRuntimeExtent().activeValueCountIndex);
    EXPECT_EQ(result.getDescriptor(), ragged.getDescriptor());
    EXPECT_EQ(markedValueNodes(result.getValues()).values.op, ExprOp::DIV);
}

TEST(RaggedExpression, SegmentLogSoftmaxPreservesOffsetsAndRuntimeExtentForScalarValues) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {}, 3, 9));

    const RaggedExpression result = ragged.segment_log_softmax();

    EXPECT_TRUE(result.getOffsets().isSameLogicalNode(ragged.getOffsets()));
    EXPECT_TRUE(result.getRuntimeExtent().activeValueCountSource.isSameLogicalNode(ragged.getRuntimeExtent().activeValueCountSource));
    EXPECT_EQ(result.getRuntimeExtent().activeValueCountIndex, ragged.getRuntimeExtent().activeValueCountIndex);
    EXPECT_EQ(result.getDescriptor(), ragged.getDescriptor());
    EXPECT_EQ(markedValueNodes(result.getValues()).values.op, ExprOp::SUB);
}

TEST(RaggedExpression, SegmentSoftmaxAndLogSoftmaxAutodiffBuildThroughExistingSegmentedScanBackward) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {}, 3, 9));

    const PhysicalOutputs softmax_outputs =
        Expression::outputs({{"y", ragged.segment_softmax().getValues()}}).physicalOutputs();
    size_t softmax_segmented_scans = 0;
    for (const ExprNode& node : softmax_outputs.expr->nodes) {
        if (node.op == ExprOp::SEGMENTED_SCAN) {
            ++softmax_segmented_scans;
            EXPECT_EQ(node.ragged_runtime_batch_size, 3ULL);
            EXPECT_EQ(node.ragged_runtime_max_active_values, 9ULL);
            EXPECT_EQ(node.ragged_runtime_elements_per_value, 1ULL);
        }
    }
    EXPECT_GT(softmax_segmented_scans, 0U);

    PhysicalOutputs softmax_backward =
        buildBackwardOutputsWithForwardValueRequirements(softmax_outputs, {"x.values"}).outputs;
    resolveRaggedBackwardTestDTypes(softmax_backward, DataType::UINT32);
    EXPECT_TRUE(containsOp(softmax_backward, ExprOp::RAGGED_VALUEWISE_EXTENT));
    EXPECT_TRUE(containsOp(softmax_backward, ExprOp::SEGMENTED_SCAN));
    EXPECT_TRUE(containsOp(softmax_backward, ExprOp::SEGMENTED_SCAN_MAX_BACKWARD));
    EXPECT_NO_THROW((void)planStagesForTest(softmax_backward));
    for (const ExprNode& node : softmax_backward.expr->nodes) {
        if (node.op == ExprOp::SEGMENTED_SCAN || node.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD) {
            EXPECT_EQ(node.ragged_runtime_batch_size, 3ULL);
            EXPECT_EQ(node.ragged_runtime_max_active_values, 9ULL);
            EXPECT_EQ(node.ragged_runtime_elements_per_value, 1ULL);
        }
    }
    EXPECT_THROW((void)buildSelfContainedBackwardOutputs(softmax_outputs, {"x.offsets"}), std::runtime_error);

    const PhysicalOutputs log_softmax_outputs =
        Expression::outputs({{"y", ragged.segment_log_softmax().getValues()}}).physicalOutputs();
    size_t log_softmax_segmented_scans = 0;
    for (const ExprNode& node : log_softmax_outputs.expr->nodes) {
        if (node.op == ExprOp::SEGMENTED_SCAN) {
            ++log_softmax_segmented_scans;
            EXPECT_EQ(node.ragged_runtime_batch_size, 3ULL);
            EXPECT_EQ(node.ragged_runtime_max_active_values, 9ULL);
            EXPECT_EQ(node.ragged_runtime_elements_per_value, 1ULL);
        }
    }
    EXPECT_GT(log_softmax_segmented_scans, 0U);

    PhysicalOutputs log_softmax_backward =
        buildBackwardOutputsWithForwardValueRequirements(log_softmax_outputs, {"x.values"}).outputs;
    resolveRaggedBackwardTestDTypes(log_softmax_backward, DataType::UINT32);
    EXPECT_TRUE(containsOp(log_softmax_backward, ExprOp::RAGGED_VALUEWISE_EXTENT));
    EXPECT_TRUE(containsOp(log_softmax_backward, ExprOp::SEGMENTED_SCAN));
    EXPECT_TRUE(containsOp(log_softmax_backward, ExprOp::SEGMENTED_SCAN_MAX_BACKWARD));
    EXPECT_NO_THROW((void)planStagesForTest(log_softmax_backward));
    for (const ExprNode& node : log_softmax_backward.expr->nodes) {
        if (node.op == ExprOp::SEGMENTED_SCAN || node.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD) {
            EXPECT_EQ(node.ragged_runtime_batch_size, 3ULL);
            EXPECT_EQ(node.ragged_runtime_max_active_values, 9ULL);
            EXPECT_EQ(node.ragged_runtime_elements_per_value, 1ULL);
        }
    }
    EXPECT_THROW((void)buildSelfContainedBackwardOutputs(log_softmax_outputs, {"x.offsets"}), std::runtime_error);
}

TEST(RaggedExpression, SegmentedScanCanCarryReverseFlagForRowLocalBroadcasts) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {}, 3, 9));

    const Expression reverseScan =
        Expression::input("x.values", DataType::FP32).segmentedScan(ragged.getOffsets(), ScanOp::Sum, true, true);

    const ExprNode scanNode = outputNode(reverseScan);
    EXPECT_EQ(scanNode.op, ExprOp::SEGMENTED_SCAN);
    EXPECT_TRUE(scanNode.scan_reverse);
}


TEST(RaggedExpression, ValuewiseAutodiffPreservesRuntimeExtentAndRejectsOffsets) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2}, 3, 6));
    const PhysicalOutputs outputs = Expression::outputs({{"y", ragged.relu().getValues()}}).physicalOutputs();

    const PhysicalOutputs backward = buildSelfContainedBackwardOutputs(outputs, {"x.values"});
    EXPECT_TRUE(containsOp(backward, ExprOp::RAGGED_VALUEWISE_EXTENT));
    EXPECT_THROW((void)buildSelfContainedBackwardOutputs(outputs, {"x.offsets"}), std::runtime_error);
}

TEST(RaggedExpression, BroadcastParameterGradientReducesOnlyAuthoritativePackedRows) {
    constexpr uint64_t batchSize = 3;
    constexpr uint64_t maxTotalValues = 8;
    constexpr uint64_t width = 4;

    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression scale = Expression::input("scale", DataType::FP32, DataType::FP32);
    const Expression offsets = Expression::input("offsets", std::nullopt, DataType::UINT32);
    const Expression y = (x * scale).withRaggedRuntimeExtent(offsets, batchSize, maxTotalValues, width);
    const PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();

    const std::unordered_map<std::string, std::vector<uint64_t>> inputDims{
        {"x", {maxTotalValues, width}},
        {"scale", {width}},
        {"offsets", {batchSize + 1}},
    };
    PhysicalOutputs backward = buildSelfContainedBackwardOutputs(forward, {"scale"}, std::nullopt, inputDims);

    std::vector<DataType> backwardInputDTypes(backward.expr->inputs.size(), DataType::FP32);
    for (const NamedInput& input : backward.expr->inputs) {
        if (input.name == "offsets") {
            ASSERT_LT(input.slot, backwardInputDTypes.size());
            backwardInputDTypes[input.slot] = DataType::UINT32;
        }
    }
    resolveOutputsDTypesInPlace(backward, backwardInputDTypes);

    EXPECT_TRUE(containsOp(backward, ExprOp::SEGMENTED_REDUCE_SUM));
    EXPECT_TRUE(containsOp(backward, ExprOp::REDUCE_SUM));
    EXPECT_NO_THROW((void)planStagesForTest(backward));
}

TEST(RaggedExpression, AllDifferentiableActiveLocalBroadcastParametersUseSegmentedReduction) {
    constexpr uint64_t batch_size = 3;
    constexpr uint64_t max_total_values = 8;
    constexpr uint64_t width = 4;

    enum class BinaryKind { Add, Sub, Mul, Div, Pow, Min, Max, Where };
    for (BinaryKind kind : {BinaryKind::Add,
                            BinaryKind::Sub,
                            BinaryKind::Mul,
                            BinaryKind::Div,
                            BinaryKind::Pow,
                            BinaryKind::Min,
                            BinaryKind::Max,
                            BinaryKind::Where}) {
        SCOPED_TRACE(static_cast<int>(kind));
        const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
        const Expression parameter = Expression::input("parameter", DataType::FP32, DataType::FP32);
        const Expression offsets = Expression::input("offsets", std::nullopt, DataType::UINT32);
        const Expression value = [&]() -> Expression {
            switch (kind) {
                case BinaryKind::Add:
                    return x + parameter;
                case BinaryKind::Sub:
                    return x - parameter;
                case BinaryKind::Mul:
                    return x * parameter;
                case BinaryKind::Div:
                    return x / parameter;
                case BinaryKind::Pow:
                    return x.pow(parameter);
                case BinaryKind::Min:
                    return x.min(parameter);
                case BinaryKind::Max:
                    return x.max(parameter);
                case BinaryKind::Where:
                    return Expression::where(x > Expression::constantScalar(0.0), x, parameter);
            }
            throw std::logic_error("unhandled binary-kind test case");
        }();
        const PhysicalOutputs forward = Expression::outputs(
            {{"y", value.withRaggedRuntimeExtent(offsets, batch_size, max_total_values, width)}})
                                            .physicalOutputs();
        PhysicalOutputs backward = buildBackwardOutputsWithForwardValueRequirements(
                                       forward,
                                       {"parameter"},
                                       std::nullopt,
                                       std::unordered_map<std::string, std::vector<uint64_t>>{
                                           {"x", {max_total_values, width}},
                                           {"parameter", {width}},
                                           {"offsets", {batch_size + 1}},
                                       })
                                       .outputs;
        std::vector<DataType> input_dtypes(backward.expr->inputs.size(), DataType::FP32);
        for (const NamedInput& input : backward.expr->inputs) {
            if (input.name == "offsets") {
                input_dtypes.at(input.slot) = DataType::UINT32;
                continue;
            }
            if (input.name.rfind("__thor_saved_forward_value_", 0) == 0) {
                for (const ExprNode& node : backward.expr->nodes) {
                    if (node.op == ExprOp::INPUT && node.input_slot == input.slot && node.input_tensor_dtype.has_value()) {
                        input_dtypes.at(input.slot) = node.input_tensor_dtype.value();
                        break;
                    }
                }
            }
        }
        resolveOutputsDTypesInPlace(backward, input_dtypes);
        EXPECT_TRUE(containsOp(backward, ExprOp::SEGMENTED_REDUCE_SUM));
        EXPECT_TRUE(containsOp(backward, ExprOp::REDUCE_SUM));
        EXPECT_NO_THROW((void)planStagesForTest(backward));
    }

    // Scalar-tensor parameters reduce both the authoritative packed axis and
    // trailing feature axes. They still must consume packed axis 0 through the
    // segmented reduction before any ordinary dense reduction.
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression scalar_parameter = Expression::input("scalar_parameter", DataType::FP32, DataType::FP32);
    const Expression offsets = Expression::input("offsets", std::nullopt, DataType::UINT32);
    const PhysicalOutputs scalar_forward = Expression::outputs(
        {{"y", (x * scalar_parameter).withRaggedRuntimeExtent(offsets, batch_size, max_total_values, width)}})
                                                     .physicalOutputs();
    PhysicalOutputs scalar_backward = buildSelfContainedBackwardOutputs(
        scalar_forward,
        {"scalar_parameter"},
        std::nullopt,
        std::unordered_map<std::string, std::vector<uint64_t>>{
            {"x", {max_total_values, width}},
            {"scalar_parameter", {1}},
            {"offsets", {batch_size + 1}},
        });
    std::vector<DataType> scalar_input_dtypes(scalar_backward.expr->inputs.size(), DataType::FP32);
    for (const NamedInput& input : scalar_backward.expr->inputs) {
        if (input.name == "offsets") {
            scalar_input_dtypes.at(input.slot) = DataType::UINT32;
        }
    }
    resolveOutputsDTypesInPlace(scalar_backward, scalar_input_dtypes);
    EXPECT_TRUE(containsOp(scalar_backward, ExprOp::SEGMENTED_REDUCE_SUM));
    EXPECT_TRUE(containsOp(scalar_backward, ExprOp::REDUCE_SUM));
    EXPECT_NO_THROW((void)planStagesForTest(scalar_backward));
}

TEST(RaggedExpression, SegmentSumAndMeanAutodiffLowerThroughSegmentedBroadcast) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {}, 3, 7));

    const PhysicalOutputs sum_outputs = Expression::outputs({{"y", ragged.segment_sum()}}).physicalOutputs();
    const PhysicalOutputs sum_backward = buildSelfContainedBackwardOutputs(sum_outputs, {"x.values"});
    ASSERT_TRUE(containsOp(sum_backward, ExprOp::SEGMENTED_BROADCAST));
    EXPECT_TRUE(containsOp(sum_backward, ExprOp::RAGGED_VALUEWISE_EXTENT));

    bool found_sum_broadcast = false;
    for (const ExprNode& node : sum_backward.expr->nodes) {
        if (node.op == ExprOp::SEGMENTED_BROADCAST) {
            found_sum_broadcast = true;
            EXPECT_FALSE(node.segmented_broadcast_normalize_by_length);
            EXPECT_EQ(node.ragged_runtime_max_active_values, 7ULL);
        }
    }
    EXPECT_TRUE(found_sum_broadcast);

    const PhysicalOutputs mean_outputs = Expression::outputs({{"y", ragged.segment_mean()}}).physicalOutputs();
    const PhysicalOutputs mean_backward = buildSelfContainedBackwardOutputs(mean_outputs, {"x.values"});
    bool found_mean_broadcast = false;
    for (const ExprNode& node : mean_backward.expr->nodes) {
        if (node.op == ExprOp::SEGMENTED_BROADCAST) {
            found_mean_broadcast = true;
            EXPECT_TRUE(node.segmented_broadcast_normalize_by_length);
            EXPECT_EQ(node.ragged_runtime_max_active_values, 7ULL);
        }
    }
    EXPECT_TRUE(found_mean_broadcast);

    EXPECT_THROW((void)buildSelfContainedBackwardOutputs(sum_outputs, {"x.offsets"}), std::runtime_error);
    EXPECT_THROW((void)buildSelfContainedBackwardOutputs(mean_outputs, {"x.offsets"}), std::runtime_error);
}

TEST(RaggedExpression, VectorSegmentSumAndMeanAutodiffCarryGeneralizedBroadcastMetadata) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2, 3}, 3, 7));

    for (const Expression& forward : {ragged.segment_sum(), ragged.segment_mean()}) {
        const PhysicalOutputs backward =
            buildSelfContainedBackwardOutputs(Expression::outputs({{"y", forward}}).physicalOutputs(), {"x.values"});
        bool found_broadcast = false;
        bool found_extent = false;
        for (const ExprNode& node : backward.expr->nodes) {
            if (node.op == ExprOp::SEGMENTED_BROADCAST) {
                found_broadcast = true;
                EXPECT_EQ(node.ragged_runtime_max_active_values, 7ULL);
                EXPECT_EQ(node.ragged_runtime_elements_per_value, 6ULL);
            }
            if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
                found_extent = true;
                EXPECT_EQ(node.ragged_runtime_elements_per_value, 6ULL);
            }
        }
        EXPECT_TRUE(found_broadcast);
        EXPECT_TRUE(found_extent);
    }
}

TEST(RaggedExpression, SegmentMinMaxAutodiffLowersThroughSegmentedArgReductionBackward) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {}, 4, 10));

    PhysicalOutputs min_backward =
        buildBackwardOutputsWithForwardValueRequirements(
            Expression::outputs({{"y", ragged.segment_min()}}).physicalOutputs(), {"x.values"})
            .outputs;
    resolveRaggedBackwardTestDTypes(min_backward, DataType::UINT32);
    EXPECT_TRUE(containsOp(min_backward, ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD));
    EXPECT_TRUE(containsOp(min_backward, ExprOp::RAGGED_VALUEWISE_EXTENT));
    EXPECT_NO_THROW((void)planStagesForTest(min_backward));

    PhysicalOutputs max_backward =
        buildBackwardOutputsWithForwardValueRequirements(
            Expression::outputs({{"y", ragged.segment_max()}}).physicalOutputs(), {"x.values"})
            .outputs;
    resolveRaggedBackwardTestDTypes(max_backward, DataType::UINT64);
    EXPECT_TRUE(containsOp(max_backward, ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD));
    EXPECT_TRUE(containsOp(max_backward, ExprOp::RAGGED_VALUEWISE_EXTENT));
    EXPECT_NO_THROW((void)planStagesForTest(max_backward));

    EXPECT_THROW(
        (void)buildSelfContainedBackwardOutputs(Expression::outputs({{"y", ragged.segment_min()}}).physicalOutputs(), {"x.offsets"}),
        std::runtime_error);
    EXPECT_THROW(
        (void)buildSelfContainedBackwardOutputs(Expression::outputs({{"y", ragged.segment_max()}}).physicalOutputs(), {"x.offsets"}),
        std::runtime_error);
}

TEST(RaggedExpression, VectorSegmentMinMaxAutodiffLowersThroughGeneralizedWinnerRouting) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2, 2}, 4, 10));

    PhysicalOutputs min_backward =
        buildBackwardOutputsWithForwardValueRequirements(
            Expression::outputs({{"y", ragged.segment_min()}}).physicalOutputs(), {"x.values"})
            .outputs;
    resolveRaggedBackwardTestDTypes(min_backward, DataType::UINT32);
    EXPECT_TRUE(containsOp(min_backward, ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD));
    EXPECT_NO_THROW((void)planStagesForTest(min_backward));
    bool found_min = false;
    for (const ExprNode& node : min_backward.expr->nodes) {
        if (node.op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD) {
            found_min = true;
            EXPECT_EQ(node.ragged_runtime_elements_per_value, 4ULL);
        }
    }
    EXPECT_TRUE(found_min);

    PhysicalOutputs max_backward =
        buildBackwardOutputsWithForwardValueRequirements(
            Expression::outputs({{"y", ragged.segment_max()}}).physicalOutputs(), {"x.values"})
            .outputs;
    resolveRaggedBackwardTestDTypes(max_backward, DataType::UINT64);
    EXPECT_TRUE(containsOp(max_backward, ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD));
    EXPECT_NO_THROW((void)planStagesForTest(max_backward));
    bool found_max = false;
    for (const ExprNode& node : max_backward.expr->nodes) {
        if (node.op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD) {
            found_max = true;
            EXPECT_EQ(node.ragged_runtime_elements_per_value, 4ULL);
        }
    }
    EXPECT_TRUE(found_max);
}

TEST(RaggedExpression, SegmentMinMaxAutodiffMatchesFiniteDifferencesAwayFromTies) {
    REQUIRE_CUDA_DEVICE();

    runSegmentMinMaxFiniteDifferenceCase<uint32_t>(true, 777.0F);
    runSegmentMinMaxFiniteDifferenceCase<uint64_t>(true, 778.0F);
    runSegmentMinMaxFiniteDifferenceCase<uint32_t>(false, -777.0F);
    runSegmentMinMaxFiniteDifferenceCase<uint64_t>(false, -778.0F);
}

TEST(RaggedExpression, SegmentMinMaxAutodiffRoutesFirstWinnerForTiesNansAndEmptyRows) {
    REQUIRE_CUDA_DEVICE();

    runSegmentMinMaxAutodiffCase<uint32_t>(true, 777.0F);
    runSegmentMinMaxAutodiffCase<uint64_t>(true, 778.0F);
    runSegmentMinMaxAutodiffCase<uint32_t>(false, -777.0F);
    runSegmentMinMaxAutodiffCase<uint64_t>(false, -778.0F);
}

// A training segment min / max keeps its winners (SegmentedArgReducer and the values from its winners, no reducer
// change): the backward reads the forward's indices and writes the gradient's active prefix in one pass. The forward's
// values are the value reduction's; ties go to the lowest packed index; reserved capacity is untouched.
TEST(RaggedExpression, SegmentMinMaxBackwardReadsTheForwardsWinnersInOnePass) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    constexpr uint64_t batch_size = 4;
    constexpr uint64_t max_total_values = 10;
    const std::vector<uint32_t> offsets_host{0U, 3U, 3U, 6U, 8U};  // segment 1 empty; rows 8 and 9 reserved
    for (const uint64_t d : {1ULL, 3ULL}) {
        for (const bool minimum : {true, false}) {
            SCOPED_TRACE(std::string(minimum ? "segment_min" : "segment_max") + " D=" + std::to_string(d));
            const std::vector<uint64_t> trailing = d == 1 ? std::vector<uint64_t>{} : std::vector<uint64_t>{d};
            const RaggedExpression ragged =
                RaggedExpression::input("x", makeDescriptor(DataType::FP32, trailing, batch_size, max_total_values));
            std::vector<float> values_host(max_total_values * d);
            for (uint64_t i = 0; i < values_host.size(); ++i) {
                values_host[i] = static_cast<float>(static_cast<int>((i * 5) % 7) - 3);  // ties within segments
            }
            std::vector<float> upstream_host(batch_size * d);
            for (uint64_t i = 0; i < upstream_host.size(); ++i) upstream_host[i] = 10.0F * static_cast<float>(i + 1);

            std::vector<uint64_t> value_dims{max_total_values};
            std::vector<uint64_t> output_dims{batch_size};
            if (d != 1) {
                value_dims.push_back(d);
                output_dims.push_back(d);
            }
            Tensor values = makeGpuTensor<float>(value_dims, values_host, stream);
            Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, offsets_host, stream);
            Tensor upstream = makeGpuTensor<float>(output_dims, upstream_host, stream);
            Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, value_dims));
            gradient.fill(777.0, stream);

            const Expression forward_expression = minimum ? ragged.segment_min() : ragged.segment_max();
            const std::vector<float> standalone = copyToCpuValues(
                runExpressionOutput(forward_expression, {{"x.values", values}, {"x.offsets", offsets}}, "y", stream), stream);

            FusedEquation forward =
                FusedEquation::compile(Expression::outputs({{"y", forward_expression}}).physicalOutputs(), 0);
            FusedEquation backward = forward.compileBackward({"x.values"}, "dy");
            auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(
                {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}}, stream, {}, {{"x.values_grad", gradient}});
            EXPECT_EQ(backward_plan.reduceMinMaxBackwardRoutes(), (std::vector<std::pair<bool, bool>>{{true, true}}));
            forward_plan.run();
            backward_plan.run();
            stream.synchronize();
            // Exactly equal, the empty segment's +inf / -inf included (EXPECT_NEAR takes inf - inf as NaN).
            const std::vector<float> linked = copyToCpuValues(forward_plan.output("y"), stream);
            ASSERT_EQ(linked.size(), standalone.size());
            for (size_t i = 0; i < linked.size(); ++i) {
                EXPECT_EQ(linked[i], standalone[i]) << "index " << i;
            }
            for (uint64_t c = 0; c < d; ++c) {
                EXPECT_EQ(linked[1 * d + c], minimum ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity())
                    << "the empty segment, component " << c;
            }

            std::vector<float> expected(max_total_values * d, 777.0F);
            for (uint64_t i = 0; i < offsets_host.back() * d; ++i) expected[i] = 0.0F;
            for (uint64_t b = 0; b < batch_size; ++b) {
                for (uint64_t c = 0; c < d; ++c) {
                    int64_t winner = -1;
                    for (uint64_t r = offsets_host[b]; r < offsets_host[b + 1]; ++r) {
                        const float v = values_host[r * d + c];
                        if (winner < 0 || (minimum ? v < values_host[winner] : v > values_host[winner])) {
                            winner = static_cast<int64_t>(r * d + c);
                        }
                    }
                    if (winner >= 0) expected[static_cast<uint64_t>(winner)] = upstream_host[b * d + c];
                }
            }
            expectNear(copyToCpuValues(backward_plan.output("x.values_grad"), stream), expected, 0.0F);
        }
    }
}

TEST(RaggedExpression, ValuewiseAutodiffExecutesOnlyOverActivePackedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2}, 3, 6));
    Tensor values = makeGpuTensor<float>({6, 2},
                                         {-1.0F, 2.0F,
                                          3.0F, -4.0F,
                                          5.0F, 6.0F,
                                          -7.0F, 8.0F,
                                          9.0F, -10.0F,
                                          11.0F, 12.0F},
                                         stream);
    Tensor offsets = makeGpuTensor<uint32_t>({4}, {0U, 1U, 1U, 3U}, stream);
    Tensor upstream = makeGpuTensor<float>({6, 2},
                                           {1.0F, 2.0F,
                                            3.0F, 4.0F,
                                            5.0F, 6.0F,
                                            7.0F, 8.0F,
                                            9.0F, 10.0F,
                                            11.0F, 12.0F},
                                           stream);
    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {6, 2}));
    gradient.fill(777.0, stream);

    const Tensor result = runBackwardOutput(ragged.relu().getValues(),
                                            {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                            "x.values",
                                            "dy",
                                            stream,
                                            gradient);

    expectNear(copyToCpuValues(result, stream),
               {0.0F, 2.0F,
                3.0F, 0.0F,
                5.0F, 6.0F,
                777.0F, 777.0F,
                777.0F, 777.0F,
                777.0F, 777.0F});
}

TEST(RaggedExpression, TrailingSlicesComposeAndAutodiffOnlyAcrossActivePackedRows) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t max_total_values = 5;
    constexpr uint64_t source_width = 6;
    constexpr uint64_t half_width = 3;
    const RaggedExpression ragged =
        RaggedExpression::input("x", makeDescriptor(DataType::FP32, {source_width}, batch_size, max_total_values));
    const RaggedExpression first_half = ragged.sliceLastDimension(0, half_width);
    const RaggedExpression second_half = ragged.sliceLastDimension(half_width, half_width);
    const RaggedExpression combined = first_half + second_half;

    Tensor values = makeGpuTensor<float>({max_total_values, source_width},
                                         {1.0F, 2.0F, 3.0F, 10.0F, 20.0F, 30.0F,
                                          4.0F, 5.0F, 6.0F, 40.0F, 50.0F, 60.0F,
                                          7.0F, 8.0F, 9.0F, 70.0F, 80.0F, 90.0F,
                                          1001.0F, 1002.0F, 1003.0F, 1010.0F, 1020.0F, 1030.0F,
                                          2001.0F, 2002.0F, 2003.0F, 2010.0F, 2020.0F, 2030.0F},
                                         stream);
    Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 1U, 1U, 3U}, stream);

    Tensor forward_output(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values, half_width}));
    forward_output.fill(777.0, stream);
    const Tensor forward_result = runExpressionOutput(
        combined.getValues(), {{"x.values", values}, {"x.offsets", offsets}}, "y", stream, forward_output);
    expectNear(copyToCpuValues(forward_result, stream),
               {11.0F, 22.0F, 33.0F,
                44.0F, 55.0F, 66.0F,
                77.0F, 88.0F, 99.0F,
                777.0F, 777.0F, 777.0F,
                777.0F, 777.0F, 777.0F});

    Tensor upstream = makeGpuTensor<float>({max_total_values, half_width},
                                           {1.0F, 2.0F, 3.0F,
                                            4.0F, 5.0F, 6.0F,
                                            7.0F, 8.0F, 9.0F,
                                            100.0F, 200.0F, 300.0F,
                                            400.0F, 500.0F, 600.0F},
                                           stream);
    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values, source_width}));
    gradient.fill(777.0, stream);

    const Tensor backward_result = runBackwardOutput(combined.getValues(),
                                                     {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                                     "x.values",
                                                     "dy",
                                                     stream,
                                                     gradient);
    expectNear(copyToCpuValues(backward_result, stream),
               {1.0F, 2.0F, 3.0F, 1.0F, 2.0F, 3.0F,
                4.0F, 5.0F, 6.0F, 4.0F, 5.0F, 6.0F,
                7.0F, 8.0F, 9.0F, 7.0F, 8.0F, 9.0F,
                777.0F, 777.0F, 777.0F, 777.0F, 777.0F, 777.0F,
                777.0F, 777.0F, 777.0F, 777.0F, 777.0F, 777.0F});
}

TEST(RaggedExpression, NestedTrailingSlicesExecuteAndAutodiffThroughComposedViews) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 2;
    constexpr uint64_t max_total_values = 4;
    constexpr uint64_t source_width = 8;
    const RaggedExpression ragged =
        RaggedExpression::input("x", makeDescriptor(DataType::FP32, {source_width}, batch_size, max_total_values));
    const RaggedExpression nested = ragged.sliceLastDimension(2, 4).sliceLastDimension(1, 2);

    // Consecutive ragged slices must collapse to one storage view.  The first slice
    // selects columns [2, 6) with row stride 8; the second selects [1, 3) within
    // that view, so the canonical storage view is columns [3, 5) with the original
    // row stride preserved.
    const PhysicalExpression nested_physical = nested.getValues().expression();
    const ExprNode& extent_node = nested_physical.nodes.at(nested_physical.output_node);
    ASSERT_EQ(extent_node.op, ExprOp::RAGGED_VALUEWISE_EXTENT);
    const ExprNode& nested_view = nested_physical.nodes.at(extent_node.lhs);
    ASSERT_EQ(nested_view.op, ExprOp::STRIDED_VIEW);
    EXPECT_EQ(nested_view.view_dims, (std::vector<uint64_t>{max_total_values, 2}));
    EXPECT_EQ(nested_view.view_strides, (std::vector<uint64_t>{source_width, 1}));
    EXPECT_EQ(nested_view.view_element_offset, 3U);
    ASSERT_LT(nested_view.lhs, nested_physical.nodes.size());
    EXPECT_NE(nested_physical.nodes.at(nested_view.lhs).op, ExprOp::STRIDED_VIEW);

    Tensor values = makeGpuTensor<float>({max_total_values, source_width},
                                         {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F,
                                          11.0F, 12.0F, 13.0F, 14.0F, 15.0F, 16.0F, 17.0F, 18.0F,
                                          101.0F, 102.0F, 103.0F, 104.0F, 105.0F, 106.0F, 107.0F, 108.0F,
                                          201.0F, 202.0F, 203.0F, 204.0F, 205.0F, 206.0F, 207.0F, 208.0F},
                                         stream);
    Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 1U, 2U}, stream);

    Tensor forward_output(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values, 2}));
    forward_output.fill(777.0, stream);
    const Tensor forward_result =
        runExpressionOutput(nested.getValues(), {{"x.values", values}, {"x.offsets", offsets}}, "y", stream, forward_output);
    expectNear(copyToCpuValues(forward_result, stream),
               {4.0F, 5.0F,
                14.0F, 15.0F,
                777.0F, 777.0F,
                777.0F, 777.0F});

    Tensor upstream = makeGpuTensor<float>({max_total_values, 2},
                                           {2.0F, 3.0F,
                                            5.0F, 7.0F,
                                            100.0F, 200.0F,
                                            300.0F, 400.0F},
                                           stream);
    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values, source_width}));
    gradient.fill(777.0, stream);
    const Tensor backward_result = runBackwardOutput(nested.getValues(),
                                                     {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                                     "x.values",
                                                     "dy",
                                                     stream,
                                                     gradient);
    expectNear(copyToCpuValues(backward_result, stream),
               {0.0F, 0.0F, 0.0F, 2.0F, 3.0F, 0.0F, 0.0F, 0.0F,
                0.0F, 0.0F, 0.0F, 5.0F, 7.0F, 0.0F, 0.0F, 0.0F,
                777.0F, 777.0F, 777.0F, 777.0F, 777.0F, 777.0F, 777.0F, 777.0F,
                777.0F, 777.0F, 777.0F, 777.0F, 777.0F, 777.0F, 777.0F, 777.0F});
}

TEST(RaggedExpression, SegmentSoftmaxAutodiffMatchesFiniteDifferencesForBothOffsetDTypes) {
    REQUIRE_CUDA_DEVICE();

    runSegmentSoftmaxAutodiffCase<uint32_t>(false, 777.0F);
    runSegmentSoftmaxAutodiffCase<uint64_t>(false, 778.0F);
}

TEST(RaggedExpression, SegmentLogSoftmaxAutodiffMatchesFiniteDifferencesForBothOffsetDTypes) {
    REQUIRE_CUDA_DEVICE();

    runSegmentSoftmaxAutodiffCase<uint32_t>(true, -777.0F);
    runSegmentSoftmaxAutodiffCase<uint64_t>(true, -778.0F);
}

TEST(RaggedExpression, SegmentSumAndMeanAutodiffExecuteWithEmptyRowsAndUnusedCapacity) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const RaggedExpression ragged =
        RaggedExpression::input("x", makeDescriptor(DataType::FP32, {}, 3, 7, DataType::UINT64));
    Tensor values = makeGpuTensor<float>({7}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 99.0F, 100.0F}, stream);
    Tensor offsets = makeGpuTensor<uint64_t>({4}, {0ULL, 2ULL, 2ULL, 5ULL}, stream);
    Tensor upstream = makeGpuTensor<float>({3}, {10.0F, 20.0F, 30.0F}, stream);

    Tensor sum_gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {7}));
    sum_gradient.fill(777.0, stream);
    const Tensor sum_result = runBackwardOutput(ragged.segment_sum(),
                                                {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                                "x.values",
                                                "dy",
                                                stream,
                                                sum_gradient);
    expectNear(copyToCpuValues(sum_result, stream), {10.0F, 10.0F, 30.0F, 30.0F, 30.0F, 777.0F, 777.0F});

    Tensor mean_gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {7}));
    mean_gradient.fill(888.0, stream);
    const Tensor mean_result = runBackwardOutput(ragged.segment_mean(),
                                                 {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                                 "x.values",
                                                 "dy",
                                                 stream,
                                                 mean_gradient);
    expectNear(copyToCpuValues(mean_result, stream), {5.0F, 5.0F, 10.0F, 10.0F, 10.0F, 888.0F, 888.0F});
}

TEST(RaggedExpression, VectorSegmentSumAndMeanAutodiffExecuteAcrossTrailingDimensions) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t max_total_values = 7;
    const RaggedExpression ragged =
        RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2, 2}, batch_size, max_total_values, DataType::UINT64));
    const std::vector<float> values_host{
        1.0F, 2.0F, 3.0F, 4.0F,
        5.0F, 6.0F, 7.0F, 8.0F,
        9.0F, 10.0F, 11.0F, 12.0F,
        13.0F, 14.0F, 15.0F, 16.0F,
        17.0F, 18.0F, 19.0F, 20.0F,
        99.0F, 100.0F, 101.0F, 102.0F,
        103.0F, 104.0F, 105.0F, 106.0F};
    Tensor values = makeGpuTensor<float>({max_total_values, 2, 2}, values_host, stream);
    Tensor offsets = makeGpuTensor<uint64_t>({batch_size + 1}, {0ULL, 2ULL, 2ULL, 5ULL}, stream);
    const std::vector<float> upstream_host{
        1.0F, 2.0F, 3.0F, 4.0F,
        5.0F, 6.0F, 7.0F, 8.0F,
        9.0F, 10.0F, 11.0F, 12.0F};
    Tensor upstream = makeGpuTensor<float>({batch_size, 2, 2}, upstream_host, stream);

    Tensor sum_gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values, 2, 2}));
    sum_gradient.fill(777.0, stream);
    const Tensor sum_result = runBackwardOutput(ragged.segment_sum(),
                                                {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                                "x.values",
                                                "dy",
                                                stream,
                                                sum_gradient);
    const std::vector<float> sum_expected{
        1.0F, 2.0F, 3.0F, 4.0F,
        1.0F, 2.0F, 3.0F, 4.0F,
        9.0F, 10.0F, 11.0F, 12.0F,
        9.0F, 10.0F, 11.0F, 12.0F,
        9.0F, 10.0F, 11.0F, 12.0F,
        777.0F, 777.0F, 777.0F, 777.0F,
        777.0F, 777.0F, 777.0F, 777.0F};
    expectNear(copyToCpuValues(sum_result, stream), sum_expected);

    Tensor mean_gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values, 2, 2}));
    mean_gradient.fill(888.0, stream);
    const Tensor mean_result = runBackwardOutput(ragged.segment_mean(),
                                                 {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                                 "x.values",
                                                 "dy",
                                                 stream,
                                                 mean_gradient);
    const std::vector<float> mean_expected{
        0.5F, 1.0F, 1.5F, 2.0F,
        0.5F, 1.0F, 1.5F, 2.0F,
        3.0F, 10.0F / 3.0F, 11.0F / 3.0F, 4.0F,
        3.0F, 10.0F / 3.0F, 11.0F / 3.0F, 4.0F,
        3.0F, 10.0F / 3.0F, 11.0F / 3.0F, 4.0F,
        888.0F, 888.0F, 888.0F, 888.0F,
        888.0F, 888.0F, 888.0F, 888.0F};
    expectNear(copyToCpuValues(mean_result, stream), mean_expected, 2.0e-5F);
}

TEST(RaggedExpression, VectorSegmentAutodiffExecutesForFp16Bf16AndFp32) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 2;
    constexpr uint64_t max_total_values = 5;
    const std::vector<float> values_host{
        1.0F, 5.0F,
        2.0F, 4.0F,
        -1.0F, 3.0F,
        0.0F, 2.0F,
        99.0F, 100.0F};
    const std::vector<float> upstream_host{3.0F, 4.0F, 5.0F, 6.0F};
    Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 2U, 4U}, stream);

    for (DataType dtype : {DataType::FP16, DataType::BF16, DataType::FP32}) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype));
        const RaggedExpression ragged =
            RaggedExpression::input("x", makeDescriptor(dtype, {2}, batch_size, max_total_values, DataType::UINT32));
        Tensor values = makeGpuTensorFromFloats({max_total_values, 2}, values_host, dtype, stream);
        Tensor upstream = makeGpuTensorFromFloats({batch_size, 2}, upstream_host, dtype, stream);

        Tensor sum_gradient(gpuPlacement, TensorDescriptor(dtype, {max_total_values, 2}));
        sum_gradient.fill(77.0, stream);
        const Tensor sum_result = runBackwardOutput(ragged.segment_sum(),
                                                    {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                                    "x.values",
                                                    "dy",
                                                    stream,
                                                    sum_gradient);
        expectNear(copyToCpuFloatValues(sum_result, stream),
                   {3.0F, 4.0F, 3.0F, 4.0F, 5.0F, 6.0F, 5.0F, 6.0F, 77.0F, 77.0F},
                   2.0e-2F);

        Tensor min_gradient(gpuPlacement, TensorDescriptor(dtype, {max_total_values, 2}));
        min_gradient.fill(88.0, stream);
        const Tensor min_result = runBackwardOutput(ragged.segment_min(),
                                                    {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                                    "x.values",
                                                    "dy",
                                                    stream,
                                                    min_gradient);
        expectNear(copyToCpuFloatValues(min_result, stream),
                   {3.0F, 0.0F, 0.0F, 4.0F, 5.0F, 0.0F, 0.0F, 6.0F, 88.0F, 88.0F},
                   2.0e-2F);
    }
}

TEST(RaggedExpression, VectorSegmentMinBackwardReusesDynamicActivePrefixWithoutTouchingReservedCapacity) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 2;
    constexpr uint64_t max_total_values = 5;
    constexpr uint64_t elements_per_value = 2;
    const RaggedExpression ragged = RaggedExpression::input(
        "x", makeDescriptor(DataType::FP32, {elements_per_value}, batch_size, max_total_values, DataType::UINT32));
    Tensor values = makeGpuTensor<float>({max_total_values, elements_per_value},
                                         {1.0F, 10.0F,
                                          2.0F, 9.0F,
                                          3.0F, 8.0F,
                                          4.0F, 7.0F,
                                          99.0F, 100.0F},
                                         stream);
    Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 1U, 3U}, stream);
    Tensor upstream = makeGpuTensor<float>({batch_size, elements_per_value}, {10.0F, 11.0F, 20.0F, 21.0F}, stream);
    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values, elements_per_value}));
    gradient.fill(777.0, stream);

    FusedEquation forward =
        FusedEquation::compile(Expression::outputs({{"y", ragged.segment_min()}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x.values"}, "dy");
    StampedExecutionPlan plan = backward.stamp({{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                               stream,
                                               {},
                                               {{"x.values_grad", gradient}});

    plan.run();
    stream.synchronize();
    expectNear(copyToCpuValues(plan.output("x.values_grad"), stream),
               {10.0F, 11.0F,
                20.0F, 0.0F,
                0.0F, 21.0F,
                777.0F, 777.0F,
                777.0F, 777.0F});

    overwriteGpuTensor<uint32_t>(offsets, {0U, 2U, 4U}, stream);
    gradient.fill(888.0, stream);
    plan.run();
    stream.synchronize();
    expectNear(copyToCpuValues(plan.output("x.values_grad"), stream),
               {10.0F, 0.0F,
                0.0F, 11.0F,
                20.0F, 0.0F,
                0.0F, 21.0F,
                888.0F, 888.0F});
}

TEST(RaggedExpression, VectorSegmentMinMaxAutodiffMatchesFiniteDifferencesAndPreservesUnusedCapacity) {
    REQUIRE_CUDA_DEVICE();

    runVectorSegmentMinMaxFiniteDifferenceCase<uint32_t>(true, 777.0F);
    runVectorSegmentMinMaxFiniteDifferenceCase<uint64_t>(true, 778.0F);
    runVectorSegmentMinMaxFiniteDifferenceCase<uint32_t>(false, -777.0F);
    runVectorSegmentMinMaxFiniteDifferenceCase<uint64_t>(false, -778.0F);
}

TEST(RaggedExpression, VectorSegmentMinMaxAutodiffRoutesFirstWinnerForTiesNansAndEmptyRows) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 4;
    constexpr uint64_t max_total_values = 10;
    constexpr uint64_t elements_per_value = 2;
    const RaggedExpression ragged = RaggedExpression::input(
        "x", makeDescriptor(DataType::FP32, {elements_per_value}, batch_size, max_total_values, DataType::UINT64));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> values_host{
        2.0F, 4.0F,
        -1.0F, 7.0F,
        -1.0F, 7.0F,
        nan, 5.0F,
        3.0F, -2.0F,
        nan, 8.0F,
        4.0F, 1.0F,
        4.0F, 1.0F,
        99.0F, 100.0F,
        101.0F, 102.0F};
    Tensor values = makeGpuTensor<float>({max_total_values, elements_per_value}, values_host, stream);
    Tensor offsets = makeGpuTensor<uint64_t>({batch_size + 1}, {0ULL, 3ULL, 3ULL, 6ULL, 8ULL}, stream);
    Tensor upstream = makeGpuTensor<float>({batch_size, elements_per_value},
                                           {10.0F, 11.0F, 20.0F, 21.0F, 30.0F, 31.0F, 40.0F, 41.0F},
                                           stream);

    for (bool minimum : {true, false}) {
        const float sentinel = minimum ? 777.0F : -777.0F;
        Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values, elements_per_value}));
        gradient.fill(sentinel, stream);
        const Expression forward = minimum ? ragged.segment_min() : ragged.segment_max();
        const Tensor result = runBackwardOutput(forward,
                                                {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                                "x.values",
                                                "dy",
                                                stream,
                                                gradient);
        std::vector<float> expected(max_total_values * elements_per_value, 0.0F);
        if (minimum) {
            expected[1 * elements_per_value + 0] = 10.0F;  // first -1 in row 0
            expected[0 * elements_per_value + 1] = 11.0F;  // 4 is row-0 minimum for component 1
        } else {
            expected[0 * elements_per_value + 0] = 10.0F;  // 2 is row-0 maximum for component 0
            expected[1 * elements_per_value + 1] = 11.0F;  // first 7 in row-0 tie
        }
        // Row 1 is empty. For row 2, NaNs propagate and the first NaN wins component 0.
        expected[3 * elements_per_value + 0] = 30.0F;
        if (minimum) {
            expected[4 * elements_per_value + 1] = 31.0F;
        } else {
            expected[5 * elements_per_value + 1] = 31.0F;
        }
        // Row 3 ties in both components; the first packed value wins.
        expected[6 * elements_per_value + 0] = 40.0F;
        expected[6 * elements_per_value + 1] = 41.0F;
        for (uint64_t value_index = 8; value_index < max_total_values; ++value_index) {
            for (uint64_t component = 0; component < elements_per_value; ++component) {
                expected[value_index * elements_per_value + component] = sentinel;
            }
        }
        expectNear(copyToCpuValues(result, stream), expected);
    }
}

TEST(RaggedExpression, VectorSegmentSoftmaxAndLogSoftmaxAutodiffMatchFiniteDifferences) {
    REQUIRE_CUDA_DEVICE();

    runVectorSegmentSoftmaxAutodiffCase<uint32_t>(false, 777.0F);
    runVectorSegmentSoftmaxAutodiffCase<uint64_t>(false, 778.0F);
    runVectorSegmentSoftmaxAutodiffCase<uint32_t>(true, -777.0F);
    runVectorSegmentSoftmaxAutodiffCase<uint64_t>(true, -778.0F);
}

TEST(RaggedExpression, ValuewiseExecutionReadsActiveExtentOnDeviceAndReusesOneStampedPlan) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const RaggedTensorDescriptor descriptor = makeDescriptor(DataType::FP32, {2}, 3, 6);
    const RaggedExpression ragged = RaggedExpression::input("x", descriptor);
    const Expression output_expression = ragged.relu().getValues();

    Tensor values = makeGpuTensor<float>({6, 2},
                                         {-1.0F, 2.0F,
                                          -3.0F, 4.0F,
                                          5.0F, -6.0F,
                                          7.0F, -8.0F,
                                          9.0F, -10.0F,
                                          11.0F, -12.0F},
                                         stream);
    Tensor offsets = makeGpuTensor<uint32_t>({4}, {0U, 2U, 2U, 3U}, stream);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::FP32, {6, 2}));
    output.fill(777.0, stream);

    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", output_expression}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x.values", values}, {"x.offsets", offsets}}, stream, {}, {{"y", output}});
    plan.run();
    expectNear(copyToCpuValues(output, stream),
               {0.0F, 2.0F, 0.0F, 4.0F, 5.0F, 0.0F,
                777.0F, 777.0F, 777.0F, 777.0F, 777.0F, 777.0F});

    // Change only offsets[B] and replay the already-stamped plan. This exercises
    // device-side logical extent without shape recompilation or host readback.
    overwriteGpuTensor<uint32_t>(offsets, {0U, 1U, 3U, 5U}, stream);
    output.fill(888.0, stream);
    plan.run();
    expectNear(copyToCpuValues(output, stream),
               {0.0F, 2.0F, 0.0F, 4.0F, 5.0F, 0.0F, 7.0F, 0.0F, 9.0F, 0.0F,
                888.0F, 888.0F});
}

TEST(RaggedExpression, Bf16ValuewiseVectorPacketsPreserveInactiveCapacityAcrossPartialPacketTail) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t capacity = 13;
    const RaggedExpression ragged =
        RaggedExpression::input("x", makeDescriptor(DataType::BF16, {}, 3, capacity));
    const Expression output_expression = ragged.relu().getValues();

    Tensor values = makeGpuTensorFromFloats({capacity},
                                            {-1.0F, 2.0F, -3.0F, 4.0F, 5.0F, -6.0F, 7.0F,
                                             -8.0F, 9.0F, -10.0F, 11.0F, -12.0F, 13.0F},
                                            DataType::BF16,
                                            stream);
    Tensor offsets = makeGpuTensor<uint32_t>({4}, {0U, 2U, 2U, 5U}, stream);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::BF16, {capacity}));
    output.fill(77.0, stream);

    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", output_expression}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x.values", values}, {"x.offsets", offsets}}, stream, {}, {{"y", output}});
    plan.run();
    expectNear(copyToCpuFloatValues(output, stream),
               {0.0F, 2.0F, 0.0F, 4.0F, 5.0F,
                77.0F, 77.0F, 77.0F, 77.0F, 77.0F, 77.0F, 77.0F, 77.0F},
               2.0e-2F);

    // Exercise the final packet at full logical capacity. Its 16-byte load may
    // extend into Thor's terminal tensor guard, while the masked store writes
    // only the thirteen logical values.
    overwriteGpuTensor<uint32_t>(offsets, {0U, 4U, 9U, 13U}, stream);
    output.fill(88.0, stream);
    plan.run();
    expectNear(copyToCpuFloatValues(output, stream),
               {0.0F, 2.0F, 0.0F, 4.0F, 5.0F, 0.0F, 7.0F,
                0.0F, 9.0F, 0.0F, 11.0F, 0.0F, 13.0F},
               2.0e-2F);
}

TEST(RaggedExpression, LowPrecisionStorageFp32ComputeWidePacketsPreserveInactiveCapacityAndPartialTail) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t capacity = 13;
    const std::vector<float> values{-1.25F, 2.0F, -3.5F, 4.25F, 5.0F, -6.5F, 7.25F,
                                    -8.0F, 9.5F, -10.25F, 11.0F, -12.5F, 13.25F};

    for (DataType storage_dtype : {DataType::BF16, DataType::FP16}) {
        Tensor x = makeGpuTensorFromFloats({capacity}, values, storage_dtype, stream);
        Tensor active_count = makeGpuTensor<uint32_t>({1}, {5U}, stream);
        Tensor output(gpuPlacement, TensorDescriptor(storage_dtype, {capacity}));
        output.fill(77.0, stream);

        const Expression ex = Expression::input("x", DataType::FP32, storage_dtype);
        const Expression count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
        const Expression expression = (ex * ex)
                                          .withComputeDType(DataType::FP32)
                                          .withOutputDType(storage_dtype)
                                          .withRaggedRuntimeExtent(
                                              count, 3, capacity, 1, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);

        FusedEquation equation = FusedEquation::compile(Expression::outputs({{"out", expression}}).physicalOutputs(), 0);
        StampedExecutionPlan plan = equation.stamp(
            {{"x", x}, {"active_count", active_count}}, stream, {}, {{"out", output}});

        const auto compiled_kernels = plan.fusedKernelCompiledEquationsForDiagnostics();
        ASSERT_EQ(compiled_kernels.size(), 1U);
        ASSERT_NE(compiled_kernels.front(), nullptr);
        ASSERT_NE(compiled_kernels.front()->kernel, nullptr);
        ASSERT_TRUE(compiled_kernels.front()->uses_device_runtime_extent);
        int active_blocks_per_sm = 0;
        CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks_per_sm, compiled_kernels.front()->kernel, 256, 0));
        cudaDeviceProp device_properties{};
        ASSERT_EQ(cudaGetDeviceProperties(&device_properties, 0), cudaSuccess);
        const int multiprocessor_count = device_properties.multiProcessorCount;
        ASSERT_GT(active_blocks_per_sm, 0);
        ASSERT_GT(multiprocessor_count, 0);
        EXPECT_EQ(compiled_kernels.front()->device_runtime_extent_occupancy_grid_blocks,
                  static_cast<uint32_t>(active_blocks_per_sm * multiprocessor_count));

        auto quantize_to_storage = [&](float value) {
            switch (storage_dtype) {
                case DataType::BF16:
                    return __bfloat162float(__float2bfloat16(value));
                case DataType::FP16:
                    return __half2float(__float2half(value));
                default:
                    throw std::runtime_error("low-precision FP32-compute test expected BF16 or FP16 storage.");
            }
        };
        auto expected_for_active = [&](uint64_t active, float sentinel) {
            std::vector<float> expected(capacity, quantize_to_storage(sentinel));
            for (uint64_t i = 0; i < active; ++i) {
                const float stored_input = quantize_to_storage(values[i]);
                expected[i] = quantize_to_storage(stored_input * stored_input);
            }
            return expected;
        };

        plan.run();
        expectNear(copyToCpuFloatValues(output, stream), expected_for_active(5, 77.0F), 1.0e-3F);

        // Replay the same stamped plan with a changed device extent. Capacity 13
        // forces the last vector8 packet through the masked scalar tail store.
        overwriteGpuTensor<uint32_t>(active_count, {13U}, stream);
        output.fill(88.0, stream);
        plan.run();
        expectNear(copyToCpuFloatValues(output, stream), expected_for_active(13, 88.0F), 1.0e-3F);
    }
}

TEST(RaggedExpression, Bf16RaggedBroadcastVectorPacketsPreserveInactiveCapacityAndReplayActiveExtent) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t capacity = 13;
    constexpr uint64_t width = 8;
    constexpr float sentinel_first = 77.0F;
    constexpr float sentinel_second = 88.0F;

    std::vector<float> values(capacity * width);
    for (uint64_t row = 0; row < capacity; ++row) {
        for (uint64_t col = 0; col < width; ++col) {
            values[row * width + col] = static_cast<float>(row * 3) + static_cast<float>(col) * 0.25F - 4.0F;
        }
    }
    const std::vector<float> bias{0.5F, -1.0F, 1.5F, -2.0F, 2.5F, -3.0F, 3.5F, -4.0F};

    Tensor gpu_values = makeGpuTensorFromFloats({capacity, width}, values, DataType::BF16, stream);
    Tensor gpu_bias = makeGpuTensorFromFloats({1, width}, bias, DataType::BF16, stream);
    Tensor active_count = makeGpuTensor<uint32_t>({1}, {5U}, stream);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::BF16, {capacity, width}));
    output.fill(sentinel_first, stream);

    const Expression x = Expression::input("x", DataType::BF16, DataType::BF16);
    const Expression y = Expression::input("bias", DataType::BF16, DataType::BF16);
    const Expression count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
    const Expression expression = (x + y).withRaggedRuntimeExtent(
        count, 3, capacity, width, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);

    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"out", expression}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp(
        {{"x", gpu_values}, {"bias", gpu_bias}, {"active_count", active_count}}, stream, {}, {{"out", output}});

    auto expected_for_active = [&](uint64_t active, float inactive_sentinel) {
        std::vector<float> expected(capacity * width, inactive_sentinel);
        for (uint64_t row = 0; row < active; ++row) {
            for (uint64_t col = 0; col < width; ++col) {
                expected[row * width + col] = values[row * width + col] + bias[col];
            }
        }
        return expected;
    };

    plan.run();
    expectNear(copyToCpuFloatValues(output, stream), expected_for_active(5, sentinel_first), 3.0e-2F);

    overwriteGpuTensor<uint32_t>(active_count, {13U}, stream);
    output.fill(sentinel_second, stream);
    plan.run();
    expectNear(copyToCpuFloatValues(output, stream), expected_for_active(capacity, sentinel_second), 3.0e-2F);
}

TEST(RaggedExpression, Bf16StorageFp32ComputeBroadcastKeepsVector8AndReplaysActiveExtent) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t capacity = 13;
    constexpr uint64_t width = 8;
    std::vector<float> values(capacity * width);
    for (uint64_t row = 0; row < capacity; ++row) {
        for (uint64_t col = 0; col < width; ++col) {
            values[row * width + col] = static_cast<float>(row) * 0.75F + static_cast<float>(col) * 0.125F - 2.0F;
        }
    }
    const std::vector<float> bias{0.5F, -1.0F, 1.5F, -2.0F, 2.5F, -3.0F, 3.5F, -4.0F};

    Tensor gpu_values = makeGpuTensorFromFloats({capacity, width}, values, DataType::BF16, stream);
    Tensor gpu_bias = makeGpuTensorFromFloats({1, width}, bias, DataType::BF16, stream);
    Tensor active_count = makeGpuTensor<uint32_t>({1}, {5U}, stream);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::BF16, {capacity, width}));
    output.fill(77.0, stream);

    const Expression x = Expression::input("x", DataType::FP32, DataType::BF16);
    const Expression y = Expression::input("bias", DataType::FP32, DataType::BF16);
    const Expression count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
    const Expression expression = (x + y)
                                      .withComputeDType(DataType::FP32)
                                      .withOutputDType(DataType::BF16)
                                      .withRaggedRuntimeExtent(
                                          count, 3, capacity, width, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);

    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"out", expression}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp(
        {{"x", gpu_values}, {"bias", gpu_bias}, {"active_count", active_count}}, stream, {}, {{"out", output}});

    auto expected_for_active = [&](uint64_t active, float sentinel) {
        std::vector<float> expected(capacity * width, sentinel);
        for (uint64_t row = 0; row < active; ++row) {
            for (uint64_t col = 0; col < width; ++col) {
                expected[row * width + col] = values[row * width + col] + bias[col];
            }
        }
        return expected;
    };

    plan.run();
    expectNear(copyToCpuFloatValues(output, stream), expected_for_active(5, 77.0F), 3.0e-2F);

    overwriteGpuTensor<uint32_t>(active_count, {13U}, stream);
    output.fill(88.0, stream);
    plan.run();
    expectNear(copyToCpuFloatValues(output, stream), expected_for_active(13, 88.0F), 3.0e-2F);
}

TEST(RaggedExpression, Fp32ValuewiseFourScalarPacketsPreserveInactiveCapacityAndPartialTail) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t capacity = 13;
    const std::vector<float> values{-1.0F, 2.0F, -3.0F, 4.0F, 5.0F, -6.0F, 7.0F,
                                    -8.0F, 9.0F, -10.0F, 11.0F, -12.0F, 13.0F};
    Tensor x = makeGpuTensorFromFloats({capacity}, values, DataType::FP32, stream);
    Tensor active_count = makeGpuTensor<uint32_t>({1}, {5U}, stream);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity}));
    output.fill(77.0, stream);

    const Expression ex = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
    const Expression expression = ex.relu().withRaggedRuntimeExtent(
        count, 3, capacity, 1, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);

    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"out", expression}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp(
        {{"x", x}, {"active_count", active_count}}, stream, {}, {{"out", output}});

    auto expected_for_active = [&](uint64_t active, float sentinel) {
        std::vector<float> expected(capacity, sentinel);
        for (uint64_t i = 0; i < active; ++i) expected[i] = std::max(values[i], 0.0F);
        return expected;
    };

    plan.run();
    expectNear(copyToCpuFloatValues(output, stream), expected_for_active(5, 77.0F), 1.0e-5F);

    overwriteGpuTensor<uint32_t>(active_count, {13U}, stream);
    output.fill(88.0, stream);
    plan.run();
    expectNear(copyToCpuFloatValues(output, stream), expected_for_active(13, 88.0F), 1.0e-5F);
}

TEST(RaggedExpression, Fp32BroadcastFourScalarPacketsPreserveInactiveCapacityAndReplayActiveExtent) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t capacity = 13;
    constexpr uint64_t width = 8;
    std::vector<float> values(capacity * width);
    for (uint64_t row = 0; row < capacity; ++row) {
        for (uint64_t col = 0; col < width; ++col) {
            values[row * width + col] = static_cast<float>(row * 2) + static_cast<float>(col) * 0.125F - 3.0F;
        }
    }
    const std::vector<float> bias{0.5F, -1.0F, 1.5F, -2.0F, 2.5F, -3.0F, 3.5F, -4.0F};

    Tensor gpu_values = makeGpuTensorFromFloats({capacity, width}, values, DataType::FP32, stream);
    Tensor gpu_bias = makeGpuTensorFromFloats({1, width}, bias, DataType::FP32, stream);
    Tensor active_count = makeGpuTensor<uint32_t>({1}, {5U}, stream);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, width}));
    output.fill(77.0, stream);

    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression y = Expression::input("bias", DataType::FP32, DataType::FP32);
    const Expression count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
    const Expression expression = (x + y).withRaggedRuntimeExtent(
        count, 3, capacity, width, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);

    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"out", expression}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp(
        {{"x", gpu_values}, {"bias", gpu_bias}, {"active_count", active_count}}, stream, {}, {{"out", output}});

    auto expected_for_active = [&](uint64_t active, float sentinel) {
        std::vector<float> expected(capacity * width, sentinel);
        for (uint64_t row = 0; row < active; ++row) {
            for (uint64_t col = 0; col < width; ++col) {
                expected[row * width + col] = values[row * width + col] + bias[col];
            }
        }
        return expected;
    };

    plan.run();
    expectNear(copyToCpuFloatValues(output, stream), expected_for_active(5, 77.0F), 1.0e-5F);

    overwriteGpuTensor<uint32_t>(active_count, {13U}, stream);
    output.fill(88.0, stream);
    plan.run();
    expectNear(copyToCpuFloatValues(output, stream), expected_for_active(13, 88.0F), 1.0e-5F);
}

TEST(RaggedExpression, MixedValuewiseFourScalarPacketsPreserveInactiveCapacityAndPartialTail) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t capacity = 13;
    Tensor x = makeGpuTensorFromFloats({capacity},
                                       {-1.0F, 2.0F, -3.0F, 4.0F, 5.0F, -6.0F, 7.0F,
                                        -8.0F, 9.0F, -10.0F, 11.0F, -12.0F, 13.0F},
                                       DataType::BF16,
                                       stream);
    Tensor y = makeGpuTensorFromFloats({capacity},
                                       {0.25F, 0.5F, 0.75F, 1.0F, 1.25F, 1.5F, 1.75F,
                                        2.0F, 2.25F, 2.5F, 2.75F, 3.0F, 3.25F},
                                       DataType::FP32,
                                       stream);
    Tensor active_count = makeGpuTensor<uint32_t>({1}, {5U}, stream);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity}));
    output.fill(77.0, stream);

    const Expression ex = Expression::input("x", DataType::BF16, DataType::BF16);
    const Expression ey = Expression::input("y", DataType::FP32, DataType::FP32);
    const Expression count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
    const Expression expression = (ex + ey).withOutputDType(DataType::FP32).withRaggedRuntimeExtent(
        count, 3, capacity, 1, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);

    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"out", expression}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp(
        {{"x", x}, {"y", y}, {"active_count", active_count}}, stream, {}, {{"out", output}});

    auto expected_for_active = [&](uint64_t active, float sentinel) {
        const std::vector<float> xv{-1.0F, 2.0F, -3.0F, 4.0F, 5.0F, -6.0F, 7.0F,
                                    -8.0F, 9.0F, -10.0F, 11.0F, -12.0F, 13.0F};
        const std::vector<float> yv{0.25F, 0.5F, 0.75F, 1.0F, 1.25F, 1.5F, 1.75F,
                                    2.0F, 2.25F, 2.5F, 2.75F, 3.0F, 3.25F};
        std::vector<float> expected(capacity, sentinel);
        for (uint64_t i = 0; i < active; ++i) expected[i] = xv[i] + yv[i];
        return expected;
    };

    plan.run();
    expectNear(copyToCpuFloatValues(output, stream), expected_for_active(5, 77.0F), 3.0e-2F);

    overwriteGpuTensor<uint32_t>(active_count, {13U}, stream);
    output.fill(88.0, stream);
    plan.run();
    expectNear(copyToCpuFloatValues(output, stream), expected_for_active(13, 88.0F), 3.0e-2F);
}

TEST(RaggedExpression, MixedBroadcastFourScalarPacketsPreserveInactiveCapacityAndReplayActiveExtent) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t capacity = 13;
    constexpr uint64_t width = 8;
    std::vector<float> values(capacity * width);
    for (uint64_t row = 0; row < capacity; ++row) {
        for (uint64_t col = 0; col < width; ++col) {
            values[row * width + col] = static_cast<float>(row * 2) + static_cast<float>(col) * 0.125F - 3.0F;
        }
    }
    const std::vector<float> bias{0.5F, -1.0F, 1.5F, -2.0F, 2.5F, -3.0F, 3.5F, -4.0F};

    Tensor gpu_values = makeGpuTensorFromFloats({capacity, width}, values, DataType::BF16, stream);
    Tensor gpu_bias = makeGpuTensorFromFloats({1, width}, bias, DataType::FP32, stream);
    Tensor active_count = makeGpuTensor<uint32_t>({1}, {5U}, stream);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, width}));
    output.fill(77.0, stream);

    const Expression x = Expression::input("x", DataType::BF16, DataType::BF16);
    const Expression y = Expression::input("bias", DataType::FP32, DataType::FP32);
    const Expression count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
    const Expression expression = (x + y).withOutputDType(DataType::FP32).withRaggedRuntimeExtent(
        count, 3, capacity, width, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);

    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"out", expression}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp(
        {{"x", gpu_values}, {"bias", gpu_bias}, {"active_count", active_count}}, stream, {}, {{"out", output}});

    auto expected_for_active = [&](uint64_t active, float sentinel) {
        std::vector<float> expected(capacity * width, sentinel);
        for (uint64_t row = 0; row < active; ++row) {
            for (uint64_t col = 0; col < width; ++col) {
                expected[row * width + col] = values[row * width + col] + bias[col];
            }
        }
        return expected;
    };

    plan.run();
    expectNear(copyToCpuFloatValues(output, stream), expected_for_active(5, 77.0F), 3.0e-2F);

    overwriteGpuTensor<uint32_t>(active_count, {13U}, stream);
    output.fill(88.0, stream);
    plan.run();
    expectNear(copyToCpuFloatValues(output, stream), expected_for_active(13, 88.0F), 3.0e-2F);
}

TEST(RaggedExpression, SegmentSumMinMaxAndMeanExecuteForEmptyAndSkewedRows) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {}, 4, 9));
    Tensor values = makeGpuTensor<float>({9}, {1.0F, -2.0F, 4.0F, 5.0F, 7.0F, -1.0F, 8.0F, 99.0F, 100.0F}, stream);
    Tensor offsets = makeGpuTensor<uint32_t>({5}, {0U, 3U, 3U, 5U, 7U}, stream);
    const std::unordered_map<std::string, Tensor> inputs{{"x.values", values}, {"x.offsets", offsets}};

    const Tensor sum = runExpressionOutput(ragged.segment_sum(), inputs, "sum", stream);
    const Tensor min = runExpressionOutput(ragged.segment_min(), inputs, "min", stream);
    const Tensor max = runExpressionOutput(ragged.segment_max(), inputs, "max", stream);
    const Tensor mean = runExpressionOutput(ragged.segment_mean(), inputs, "mean", stream);

    expectNear(copyToCpuValues(sum, stream), {3.0F, 0.0F, 12.0F, 7.0F});

    const std::vector<float> min_values = copyToCpuValues(min, stream);
    ASSERT_EQ(min_values.size(), 4U);
    EXPECT_FLOAT_EQ(min_values[0], -2.0F);
    EXPECT_FLOAT_EQ(min_values[2], 5.0F);
    EXPECT_FLOAT_EQ(min_values[3], -1.0F);

    const std::vector<float> max_values = copyToCpuValues(max, stream);
    ASSERT_EQ(max_values.size(), 4U);
    EXPECT_FLOAT_EQ(max_values[0], 4.0F);
    EXPECT_FLOAT_EQ(max_values[2], 7.0F);
    EXPECT_FLOAT_EQ(max_values[3], 8.0F);

    expectNear(copyToCpuValues(mean, stream), {1.0F, 0.0F, 6.0F, 3.5F});
}

TEST(RaggedExpression, SegmentSoftmaxExecutesPerRowAndLeavesUnusedCapacityUntouched) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {}, 3, 8));
    Tensor values = makeGpuTensor<float>({8}, {1.0F, 2.0F, 0.0F, -1.0F, 1.0F, 50.0F, 60.0F, 70.0F}, stream);
    Tensor offsets = makeGpuTensor<uint32_t>({4}, {0U, 2U, 2U, 5U}, stream);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::FP32, {8}));
    output.fill(321.0, stream);

    const Tensor actual = runExpressionOutput(ragged.segment_softmax().getValues(),
                                              {{"x.values", values}, {"x.offsets", offsets}},
                                              "softmax",
                                              stream,
                                              output);

    const float row0_denom = std::exp(1.0F) + std::exp(2.0F);
    const float row2_denom = std::exp(0.0F) + std::exp(-1.0F) + std::exp(1.0F);
    expectNear(copyToCpuValues(actual, stream),
               {std::exp(1.0F) / row0_denom,
                std::exp(2.0F) / row0_denom,
                std::exp(0.0F) / row2_denom,
                std::exp(-1.0F) / row2_denom,
                std::exp(1.0F) / row2_denom,
                321.0F,
                321.0F,
                321.0F},
               2.0e-5F);
}

TEST(RaggedExpression, SegmentLogSoftmaxExecutesPerRowAndLeavesUnusedCapacityUntouched) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {}, 3, 8));
    Tensor values = makeGpuTensor<float>({8}, {1.0F, 2.0F, 0.0F, -1.0F, 1.0F, 50.0F, 60.0F, 70.0F}, stream);
    Tensor offsets = makeGpuTensor<uint32_t>({4}, {0U, 2U, 2U, 5U}, stream);
    Tensor output(gpuPlacement, TensorDescriptor(DataType::FP32, {8}));
    output.fill(-456.0, stream);

    const Tensor actual = runExpressionOutput(ragged.segment_log_softmax().getValues(),
                                              {{"x.values", values}, {"x.offsets", offsets}},
                                              "log_softmax",
                                              stream,
                                              output);

    const float row0_log_denom = std::log(std::exp(1.0F) + std::exp(2.0F));
    const float row2_log_denom = std::log(std::exp(0.0F) + std::exp(-1.0F) + std::exp(1.0F));
    expectNear(copyToCpuValues(actual, stream),
               {1.0F - row0_log_denom,
                2.0F - row0_log_denom,
                0.0F - row2_log_denom,
                -1.0F - row2_log_denom,
                1.0F - row2_log_denom,
                -456.0F,
                -456.0F,
                -456.0F},
               2.0e-5F);
}

TEST(RaggedExpression, VectorSegmentReductionsExecuteForFp16Bf16AndFp32) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const std::vector<float> values{
        1.0F, 10.0F,
        3.0F, 6.0F,
        -1.0F, 4.0F,
        5.0F, -2.0F,
        7.0F, 8.0F,
        91.0F, 92.0F,
        93.0F, 94.0F,
    };
    Tensor offsets = makeGpuTensor<uint32_t>({5}, {0U, 4U, 4U, 5U, 5U}, stream);

    for (DataType dtype : {DataType::FP16, DataType::BF16, DataType::FP32}) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype));
        const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(dtype, {2}, 4, 7));
        Tensor gpu_values = makeGpuTensorFromFloats({7, 2}, values, dtype, stream);
        const std::unordered_map<std::string, Tensor> inputs{{"x.values", gpu_values}, {"x.offsets", offsets}};

        const Tensor sum = runExpressionOutput(ragged.segment_sum(), inputs, "sum", stream);
        const Tensor min = runExpressionOutput(ragged.segment_min(), inputs, "min", stream);
        const Tensor max = runExpressionOutput(ragged.segment_max(), inputs, "max", stream);
        const Tensor mean = runExpressionOutput(ragged.segment_mean(), inputs, "mean", stream);

        EXPECT_EQ(sum.getDimensions(), (std::vector<uint64_t>{4, 2}));
        expectNear(copyToCpuFloatValues(sum, stream), {8.0F, 18.0F, 0.0F, 0.0F, 7.0F, 8.0F, 0.0F, 0.0F}, 2.0e-2F);
        expectNear(copyToCpuFloatValues(mean, stream), {2.0F, 4.5F, 0.0F, 0.0F, 7.0F, 8.0F, 0.0F, 0.0F}, 2.0e-2F);

        const std::vector<float> min_values = copyToCpuFloatValues(min, stream);
        ASSERT_EQ(min_values.size(), 8U);
        EXPECT_NEAR(min_values[0], -1.0F, 2.0e-2F);
        EXPECT_NEAR(min_values[1], -2.0F, 2.0e-2F);
        EXPECT_TRUE(std::isinf(min_values[2]) && min_values[2] > 0.0F);
        EXPECT_TRUE(std::isinf(min_values[3]) && min_values[3] > 0.0F);
        EXPECT_NEAR(min_values[4], 7.0F, 2.0e-2F);
        EXPECT_NEAR(min_values[5], 8.0F, 2.0e-2F);
        EXPECT_TRUE(std::isinf(min_values[6]) && min_values[6] > 0.0F);
        EXPECT_TRUE(std::isinf(min_values[7]) && min_values[7] > 0.0F);

        const std::vector<float> max_values = copyToCpuFloatValues(max, stream);
        ASSERT_EQ(max_values.size(), 8U);
        EXPECT_NEAR(max_values[0], 5.0F, 2.0e-2F);
        EXPECT_NEAR(max_values[1], 10.0F, 2.0e-2F);
        EXPECT_TRUE(std::isinf(max_values[2]) && max_values[2] < 0.0F);
        EXPECT_TRUE(std::isinf(max_values[3]) && max_values[3] < 0.0F);
        EXPECT_NEAR(max_values[4], 7.0F, 2.0e-2F);
        EXPECT_NEAR(max_values[5], 8.0F, 2.0e-2F);
        EXPECT_TRUE(std::isinf(max_values[6]) && max_values[6] < 0.0F);
        EXPECT_TRUE(std::isinf(max_values[7]) && max_values[7] < 0.0F);
    }
}

TEST(RaggedExpression, VectorSegmentSoftmaxExecutesPerComponentAndLeavesUnusedCapacityUntouched) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t max_total_values = 32;
    std::vector<float> values(max_total_values * 2, 91.0F);
    const std::vector<float> active_values{
        1.0F, 10.0F,
        3.0F, 6.0F,
        -1.0F, 4.0F,
        5.0F, -2.0F,
        7.0F, 8.0F,
    };
    std::copy(active_values.begin(), active_values.end(), values.begin());
    Tensor offsets = makeGpuTensor<uint32_t>({5}, {0U, 2U, 2U, 3U, 5U}, stream);

    for (DataType dtype : {DataType::FP16, DataType::BF16, DataType::FP32}) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype));
        const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(dtype, {2}, 4, max_total_values));
        Tensor gpu_values = makeGpuTensorFromFloats({max_total_values, 2}, values, dtype, stream);
        Tensor output(gpuPlacement, TensorDescriptor(dtype, {max_total_values, 2}));
        output.fill(77.0, stream);

        const Tensor actual = runExpressionOutput(ragged.segment_softmax().getValues(),
                                                  {{"x.values", gpu_values}, {"x.offsets", offsets}},
                                                  "softmax",
                                                  stream,
                                                  output);
        const float e2 = std::exp(2.0F);
        const float e10 = std::exp(10.0F);
        std::vector<float> expected(max_total_values * 2, 77.0F);
        const std::vector<float> active_expected{
            1.0F / (1.0F + e2), e10 / (e10 + std::exp(6.0F)),
            e2 / (1.0F + e2), std::exp(6.0F) / (e10 + std::exp(6.0F)),
            1.0F, 1.0F,
            1.0F / (1.0F + e2), 1.0F / (1.0F + e10),
            e2 / (1.0F + e2), e10 / (1.0F + e10),
        };
        std::copy(active_expected.begin(), active_expected.end(), expected.begin());
        expectNear(copyToCpuFloatValues(actual, stream), expected, dtype == DataType::FP32 ? 3.0e-5F : 2.0e-2F);
    }
}

TEST(RaggedExpression, VectorSegmentOperationsSupportMultipleTrailingDimensionsAndUint64Offsets) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const RaggedExpression ragged =
        RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2, 2}, 3, 6, DataType::UINT64));
    Tensor values = makeGpuTensor<float>({6, 2, 2},
                                         {1.0F, 2.0F, 3.0F, 4.0F,
                                          5.0F, 6.0F, 7.0F, 8.0F,
                                          -1.0F, -2.0F, -3.0F, -4.0F,
                                          9.0F, 10.0F, 11.0F, 12.0F,
                                          13.0F, 14.0F, 15.0F, 16.0F,
                                          101.0F, 102.0F, 103.0F, 104.0F},
                                         stream);
    Tensor offsets = makeGpuTensor<uint64_t>({4}, {0ULL, 2ULL, 2ULL, 5ULL}, stream);
    const std::unordered_map<std::string, Tensor> inputs{{"x.values", values}, {"x.offsets", offsets}};

    const Tensor sum = runExpressionOutput(ragged.segment_sum(), inputs, "sum", stream);
    EXPECT_EQ(sum.getDimensions(), (std::vector<uint64_t>{3, 2, 2}));
    expectNear(copyToCpuValues(sum, stream),
               {6.0F, 8.0F, 10.0F, 12.0F,
                0.0F, 0.0F, 0.0F, 0.0F,
                21.0F, 22.0F, 23.0F, 24.0F});

    Tensor softmax_output(gpuPlacement, TensorDescriptor(DataType::FP32, {6, 2, 2}));
    softmax_output.fill(555.0, stream);
    const Tensor softmax = runExpressionOutput(ragged.segment_softmax().getValues(), inputs, "softmax", stream, softmax_output);
    const std::vector<float> softmax_values = copyToCpuValues(softmax, stream);
    ASSERT_EQ(softmax_values.size(), 24U);
    const float small = 1.0F / (1.0F + std::exp(4.0F));
    const float large = 1.0F - small;
    for (size_t component = 0; component < 4; ++component) {
        EXPECT_NEAR(softmax_values[component], small, 3.0e-5F);
        EXPECT_NEAR(softmax_values[4 + component], large, 3.0e-5F);
    }
    for (size_t i = 20; i < 24; ++i) {
        EXPECT_FLOAT_EQ(softmax_values[i], 555.0F);
    }

    Tensor log_softmax_output(gpuPlacement, TensorDescriptor(DataType::FP32, {6, 2, 2}));
    log_softmax_output.fill(-555.0, stream);
    const Tensor log_softmax =
        runExpressionOutput(ragged.segment_log_softmax().getValues(), inputs, "log_softmax", stream, log_softmax_output);
    const std::vector<float> log_softmax_values = copyToCpuValues(log_softmax, stream);
    ASSERT_EQ(log_softmax_values.size(), 24U);
    for (size_t component = 0; component < 4; ++component) {
        EXPECT_NEAR(log_softmax_values[component], std::log(small), 3.0e-5F);
        EXPECT_NEAR(log_softmax_values[4 + component], std::log(large), 3.0e-5F);
    }
    for (size_t i = 20; i < 24; ++i) {
        EXPECT_FLOAT_EQ(log_softmax_values[i], -555.0F);
    }
}

TEST(RaggedExpression, MapValuesWrapsWholePointwiseTailInOneRaggedExtent) {
    RaggedExpression input = RaggedExpression::input("tokens", makeDescriptor(DataType::FP32, {3}, 2, 8));
    RaggedExpression mapped = input.mapValues([](const Expression& values) {
        return (values.swish() + Expression(0.25)).tanh();
    });

    const PhysicalExpression physical = mapped.getValues().expression();
    const ExprNode& marker = physical.nodes.at(physical.output_node);
    ASSERT_EQ(marker.op, ExprOp::RAGGED_VALUEWISE_EXTENT);
    ASSERT_EQ(marker.ragged_runtime_max_active_values, 8ULL);
    ASSERT_EQ(marker.ragged_runtime_elements_per_value, 3ULL);
    EXPECT_EQ(mapped.getOffsets().getInputNames(), (std::set<std::string>{"tokens.offsets"}));
    EXPECT_EQ(mapped.getDifferentiableInputNames(), (std::set<std::string>{"tokens.values"}));

    const PhysicalOutputs outputs = Expression::outputs({{"y", mapped.getValues()}}).physicalOutputs();
    const std::vector<PhysicalExecutionStage> stages = planStagesForTest(outputs);
    ASSERT_EQ(stages.size(), 1U);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
}

TEST(RaggedExpression, MapValuesExecutesAndAutodiffsOnlyAcrossActivePackedRows) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t max_total_values = 6;
    const RaggedExpression input =
        RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2}, 3, max_total_values));
    const RaggedExpression mapped = input.mapValues([](const Expression& values) {
        return values.max(Expression(0.0)) + Expression(0.5);
    });

    Tensor values = makeGpuTensor<float>({max_total_values, 2},
                                         {-2.0F, 1.0F,
                                          3.0F, -4.0F,
                                          5.0F, 6.0F,
                                          101.0F, 102.0F,
                                          103.0F, 104.0F,
                                          105.0F, 106.0F},
                                         stream);
    Tensor offsets = makeGpuTensor<uint32_t>({4}, {0U, 1U, 1U, 3U}, stream);

    Tensor forward_output(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values, 2}));
    forward_output.fill(777.0, stream);
    const Tensor forward_result = runExpressionOutput(
        mapped.getValues(), {{"x.values", values}, {"x.offsets", offsets}}, "y", stream, forward_output);
    expectNear(copyToCpuValues(forward_result, stream),
               {0.5F, 1.5F,
                3.5F, 0.5F,
                5.5F, 6.5F,
                777.0F, 777.0F,
                777.0F, 777.0F,
                777.0F, 777.0F});

    Tensor upstream = makeGpuTensor<float>({max_total_values, 2},
                                           {1.0F, 2.0F,
                                            3.0F, 4.0F,
                                            5.0F, 6.0F,
                                            100.0F, 200.0F,
                                            300.0F, 400.0F,
                                            500.0F, 600.0F},
                                           stream);
    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values, 2}));
    gradient.fill(777.0, stream);
    const Tensor backward_result = runBackwardOutput(mapped.getValues(),
                                                     {{"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}},
                                                     "x.values",
                                                     "dy",
                                                     stream,
                                                     gradient);
    expectNear(copyToCpuValues(backward_result, stream),
               {0.0F, 2.0F,
                3.0F, 0.0F,
                5.0F, 6.0F,
                777.0F, 777.0F,
                777.0F, 777.0F,
                777.0F, 777.0F});
}

TEST(RaggedExpression, PackedRmsNormLowersRowPartitionAsStructuralStageInput) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression scale = Expression::input("scale", DataType::FP32, DataType::FP32);
    const Expression offsets = Expression::input("offsets", DataType::UINT64, DataType::UINT64);
    const Expression packed = x.withRaggedRuntimeExtent(offsets, 3, 9, 4);
    const Expression y = Expression::rmsNorm(packed, scale, 4, 1.0e-5, DataType::FP32, DataType::FP32, 9);

    PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    ASSERT_NE(outputs.expr, nullptr);
    std::vector<DataType> input_dtypes(outputs.expr->numInputs(), DataType::FP32);
    for (const NamedInput& input : outputs.expr->inputs) {
        ASSERT_LT(input.slot, input_dtypes.size());
        if (input.name == "offsets") {
            input_dtypes[input.slot] = DataType::UINT64;
        }
    }
    resolveOutputsDTypesInPlace(outputs, input_dtypes);
    const std::vector<PhysicalExecutionStage> stages = planStagesForTest(outputs);
    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::RmsNorm);
    ASSERT_EQ(stages[0].input_value_ids.size(), 3U);

    const std::shared_ptr<CompiledRmsNorm> compiled = EquationCompiler::compileRmsNorm(stages[0].expr);
    ASSERT_NE(compiled, nullptr);
    EXPECT_EQ(compiled->packed_row_capacity, 9U);
    EXPECT_EQ(compiled->ragged_offsets_input_slot, 2U);
    EXPECT_EQ(compiled->ragged_batch_size, 3U);
}



TEST(RaggedExpression, PackedRmsNormC6OwnsFiniteExecutableFamiliesAndNeverPreparesAtRuntime) {
    REQUIRE_CUDA_DEVICE();

    constexpr uint64_t capacity = 16;
    constexpr uint64_t hidden = 4;
    constexpr uint64_t batch_size = 2;
    const std::vector<uint64_t> buckets = makeRaggedRmsNormCapacityBuckets(capacity);
    ASSERT_EQ(buckets, (std::vector<uint64_t>{8, 16}));

    Stream stream_a(0);
    Stream stream_b(0);
    Tensor x_a(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, hidden}));
    Tensor x_b(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, hidden}));
    Tensor scale_a(gpuPlacement, TensorDescriptor(DataType::FP32, {hidden}));
    Tensor scale_b(gpuPlacement, TensorDescriptor(DataType::FP32, {hidden}));
    Tensor y_a(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, hidden}));
    Tensor y_b(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, hidden}));
    Tensor offsets_a = makeGpuTensor<uint32_t>({batch_size + 1}, {0, 4, 8}, stream_a);
    Tensor offsets_b = makeGpuTensor<uint32_t>({batch_size + 1}, {0, 4, 8}, stream_b);
    x_a.fill(0.5, stream_a);
    x_b.fill(0.5, stream_b);
    scale_a.fill(1.0, stream_a);
    scale_b.fill(1.0, stream_b);
    // The stamped stages read the rows between the active ones and the selected bucket's, which a plan zeroes first
    // (SANITIZE_PACKED_TAIL); built directly here, nothing does. This test checks plan ownership and reuse, not values,
    // so every row of x and dY holds a finite fill instead.

    auto compiled = std::make_shared<CompiledRmsNorm>();
    compiled->normalized_feature_count = hidden;
    compiled->packed_row_capacity = capacity;
    compiled->ragged_batch_size = batch_size;
    compiled->epsilon = 1.0e-5;
    compiled->input_dtype = DataType::FP32;
    compiled->scale_dtype = DataType::FP32;
    compiled->output_dtype = DataType::FP32;
    compiled->compute_dtype = DataType::FP32;
    compiled->debug_name = "packed_rmsnorm_forward";

    CudnnRmsNorm& rms_norm = CudnnRmsNorm::instance();
    rms_norm.clearSelectionCache();
    auto stamp_a = std::make_shared<StampedRmsNorm>(compiled, x_a, scale_a, y_a, stream_a, offsets_a);
    auto stamp_b = std::make_shared<StampedRmsNorm>(compiled, x_b, scale_b, y_b, stream_b, offsets_b);

    ASSERT_EQ(stamp_a->executablePlanCount(), buckets.size());
    ASSERT_EQ(stamp_b->executablePlanCount(), buckets.size());
    EXPECT_EQ(stamp_a->planSelections(), stamp_b->planSelections());
    const std::vector<uintptr_t> ids_a = stamp_a->executablePlanIds();
    const std::vector<uintptr_t> ids_b = stamp_b->executablePlanIds();
    ASSERT_EQ(ids_a.size(), ids_b.size());
    for (size_t i = 0; i < ids_a.size(); ++i) EXPECT_NE(ids_a[i], ids_b[i]);
    EXPECT_EQ(rms_norm.cachedSelectionCount(), buckets.size());

    Tensor dy(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, hidden}));
    Tensor dx(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, hidden}));
    Tensor dscale(gpuPlacement, TensorDescriptor(DataType::FP32, {hidden}));
    dy.fill(1.0, stream_a);
    auto compiled_backward = std::make_shared<CompiledRmsNormBackward>();
    compiled_backward->normalized_feature_count = hidden;
    compiled_backward->packed_row_capacity = capacity;
    compiled_backward->ragged_batch_size = batch_size;
    compiled_backward->epsilon = compiled->epsilon;
    compiled_backward->input_dtype = DataType::FP32;
    compiled_backward->scale_dtype = DataType::FP32;
    compiled_backward->dy_dtype = DataType::FP32;
    compiled_backward->dx_dtype = DataType::FP32;
    compiled_backward->dscale_dtype = DataType::FP32;
    compiled_backward->compute_dtype = DataType::FP32;
    compiled_backward->debug_name = "packed_rmsnorm_backward";

    StampedRmsNormBackward linked_backward(
        compiled_backward, x_a, scale_a, dy, dx, dscale, stream_a, offsets_a);
    EXPECT_EQ(linked_backward.backwardExecutablePlanCount(), buckets.size());
#ifdef THOR_DEBUG
    resetExpressionTestExecutionCounters();
#endif
    EXPECT_THROW(linked_backward.runOn(stream_a), std::runtime_error)
        << "Standalone RMSNorm backward must fail instead of regenerating forward statistics.";
#ifdef THOR_DEBUG
    EXPECT_EQ(expressionTestExecutionCounters().rms_norm.total(), 0U)
        << "A rejected standalone RMSNorm backward must not launch any RMSNorm work.";
#endif
    ASSERT_TRUE(linked_backward.tryLinkForwardStateFrom(stamp_a))
        << "RMSNorm backward must consume the exact invVariance retained by its matching real forward.";

    // Everything below is execution only. Selection state can disappear and
    // every bucket transition must choose among already-owned local plans.
    rms_norm.clearSelectionCache();
    ASSERT_EQ(rms_norm.cachedSelectionCount(), 0U);
    const uint64_t preparations_after_stamping = cudnnFrontendExecutablePreparationCountForTests();
#ifdef THOR_DEBUG
    resetExpressionTestExecutionCounters();
#endif
    for (const uint64_t active_rows : std::vector<uint64_t>{7, 9, capacity}) {
        SCOPED_TRACE("activeRows=" + std::to_string(active_rows));
        RowPartitionRuntime(offsets_a, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32))
            .setHostOffsets({0, active_rows, active_rows});
        RowPartitionRuntime(offsets_b, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32))
            .setHostOffsets({0, active_rows, active_rows});
        stamp_a->runOn(stream_a);
        stamp_b->runOn(stream_b);
        linked_backward.runOn(stream_a);
        stream_a.synchronize();
        stream_b.synchronize();
        EXPECT_EQ(rms_norm.cachedSelectionCount(), 0U);
        EXPECT_EQ(cudnnFrontendExecutablePreparationCountForTests(), preparations_after_stamping)
            << "RMSNorm bucket transitions must not build/replay/deserialize plans at runtime.";
    }
#ifdef THOR_DEBUG
    const ExpressionTestExecutionCounters backward_counters = expressionTestExecutionCounters();
    EXPECT_EQ(backward_counters.rms_norm.forward, 0U)
        << "RMSNorm backward must not regenerate invVariance with a private forward execution.";
#endif
}

TEST(RaggedExpression, PackedLayerNormUsesFiniteRmsNormCapacityFamilyWithoutTailSanitation) {
    REQUIRE_CUDA_DEVICE();

    constexpr uint64_t capacity = 16;
    constexpr uint64_t hidden = 4;
    constexpr uint64_t batch_size = 2;
    constexpr float inactive_sentinel = 32123.0F;
    const std::vector<uint64_t> buckets = makeRaggedRmsNormCapacityBuckets(capacity);
    ASSERT_EQ(buckets, (std::vector<uint64_t>{8, 16}));

    Stream stream_a(0);
    Stream stream_b(0);
    Tensor x_a(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, hidden}));
    Tensor x_b(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, hidden}));
    Tensor scale_a(gpuPlacement, TensorDescriptor(DataType::FP32, {hidden}));
    Tensor scale_b(gpuPlacement, TensorDescriptor(DataType::FP32, {hidden}));
    Tensor bias_a(gpuPlacement, TensorDescriptor(DataType::FP32, {hidden}));
    Tensor bias_b(gpuPlacement, TensorDescriptor(DataType::FP32, {hidden}));
    Tensor y_a(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, hidden}));
    Tensor y_b(gpuPlacement, TensorDescriptor(DataType::FP32, {capacity, hidden}));
    Tensor offsets_a = makeGpuTensor<uint32_t>({batch_size + 1}, {0, 4, 7}, stream_a);
    Tensor offsets_b = makeGpuTensor<uint32_t>({batch_size + 1}, {0, 4, 7}, stream_b);
    x_a.fill(0.5, stream_a);
    x_b.fill(0.75, stream_b);
    scale_a.fill(1.0, stream_a);
    scale_b.fill(1.0, stream_b);
    bias_a.fill(0.0, stream_a);
    bias_b.fill(0.0, stream_b);
    y_a.fill(inactive_sentinel, stream_a);
    y_b.fill(inactive_sentinel, stream_b);

    auto compiled = std::make_shared<CompiledLayerNorm>();
    compiled->normalized_feature_count = hidden;
    compiled->packed_row_capacity = capacity;
    compiled->ragged_batch_size = batch_size;
    compiled->epsilon = 1.0e-5;
    compiled->input_dtype = DataType::FP32;
    compiled->scale_dtype = DataType::FP32;
    compiled->bias_dtype = DataType::FP32;
    compiled->output_dtype = DataType::FP32;
    compiled->compute_dtype = DataType::FP32;
    compiled->debug_name = "packed_layernorm_finite_capacity_family";

    CudnnLayerNorm& layer_norm = CudnnLayerNorm::instance();
    layer_norm.clearSelectionCache();
    auto stamp_a = std::make_shared<StampedLayerNorm>(compiled, x_a, scale_a, bias_a, y_a, stream_a, offsets_a);
    auto stamp_b = std::make_shared<StampedLayerNorm>(compiled, x_b, scale_b, bias_b, y_b, stream_b, offsets_b);

    ASSERT_EQ(stamp_a->executablePlanCount(), buckets.size());
    ASSERT_EQ(stamp_b->executablePlanCount(), buckets.size());
    EXPECT_EQ(stamp_a->planSelections(), stamp_b->planSelections());
    const std::vector<uintptr_t> ids_a = stamp_a->executablePlanIds();
    const std::vector<uintptr_t> ids_b = stamp_b->executablePlanIds();
    ASSERT_EQ(ids_a.size(), ids_b.size());
    for (size_t i = 0; i < ids_a.size(); ++i) EXPECT_NE(ids_a[i], ids_b[i]);
    EXPECT_EQ(layer_norm.cachedSelectionCount(), buckets.size());

    layer_norm.clearSelectionCache();
    ASSERT_EQ(layer_norm.cachedSelectionCount(), 0U);
    const uint64_t preparations_after_stamping = cudnnFrontendExecutablePreparationCountForTests();

    RowPartitionRuntime(offsets_a, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32))
        .setHostOffsets({0, 7, 7});
    RowPartitionRuntime(offsets_b, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32))
        .setHostOffsets({0, 7, 7});
    stamp_a->runOn(stream_a);
    stamp_b->runOn(stream_b);
    stream_a.synchronize();
    stream_b.synchronize();

    EXPECT_EQ(layer_norm.cachedSelectionCount(), 0U);
    EXPECT_EQ(cudnnFrontendExecutablePreparationCountForTests(), preparations_after_stamping)
        << "LayerNorm bucket selection must use only stamp-local prebuilt executables at runtime.";

    // Seven active rows select the 8-row bucket. LayerNorm is row-local, so it
    // deliberately does not sanitize the inactive row inside that bucket; rows
    // outside the selected bucket must not be touched at all.
    const std::vector<float> actual = copyToCpuValues(y_a, stream_a);
    for (uint64_t row = 8; row < capacity; ++row) {
        for (uint64_t channel = 0; channel < hidden; ++channel) {
            EXPECT_EQ(actual[row * hidden + channel], inactive_sentinel)
                << "row outside selected LayerNorm bucket was unexpectedly written";
        }
    }

    // Crossing into the 16-row bucket must select another executable that was
    // already prepared when the stamp was built.
    RowPartitionRuntime(offsets_a, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32))
        .setHostOffsets({0, 9, 9});
    RowPartitionRuntime(offsets_b, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32))
        .setHostOffsets({0, 9, 9});
    stamp_a->runOn(stream_a);
    stamp_b->runOn(stream_b);
    stream_a.synchronize();
    stream_b.synchronize();
    EXPECT_EQ(cudnnFrontendExecutablePreparationCountForTests(), preparations_after_stamping)
        << "LayerNorm bucket transitions must not prepare executables at runtime.";
}

TEST(RaggedExpression, PackedRmsNormAutodiffUsesBucketedCudnnBackwardWithStructuralOffsets) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression scale = Expression::input("scale", DataType::FP32, DataType::FP32);
    const Expression offsets = Expression::input("offsets", DataType::UINT32, DataType::UINT32);
    const Expression packed = x.withRaggedRuntimeExtent(offsets, 3, 9, 4);
    const Expression y = Expression::rmsNorm(packed, scale, 4, 1.0e-5, DataType::FP32, DataType::FP32, 9);

    PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
    std::vector<DataType> forward_input_dtypes;
    forward_input_dtypes.reserve(forward.expr->inputs.size());
    for (const NamedInput& input : forward.expr->inputs) {
        forward_input_dtypes.push_back(input.name == "offsets" ? DataType::UINT32 : DataType::FP32);
    }
    resolveOutputsDTypesInPlace(forward, forward_input_dtypes);

    PhysicalOutputs backward = buildSelfContainedBackwardOutputs(
        forward,
        {"x", "scale"},
        std::unordered_map<std::string, std::string>{{"y", "dy"}},
        std::unordered_map<std::string, DataType>{{"y", DataType::FP32}},
        std::unordered_map<std::string, std::vector<uint64_t>>{
            {"x", {9, 4}},
            {"scale", {4}},
            {"offsets", {4}},
        });
    std::vector<DataType> backward_input_dtypes;
    backward_input_dtypes.reserve(backward.expr->inputs.size());
    for (const NamedInput& input : backward.expr->inputs) {
        backward_input_dtypes.push_back(input.name == "offsets" ? DataType::UINT32 : DataType::FP32);
    }
    resolveOutputsDTypesInPlace(backward, backward_input_dtypes);

    size_t dx_routes = 0;
    size_t dscale_routes = 0;
    for (const ExprNode& node : backward.expr->nodes) {
        dx_routes += node.op == ExprOp::RMSNORM_BACKWARD_X ? 1u : 0u;
        dscale_routes += node.op == ExprOp::RMSNORM_BACKWARD_SCALE ? 1u : 0u;
        EXPECT_NE(node.op, ExprOp::SQRT);
        EXPECT_NE(node.op, ExprOp::REDUCE_AVG);
        EXPECT_NE(node.op, ExprOp::REDUCE_SUM);
    }
    EXPECT_EQ(dx_routes, 1u);
    EXPECT_EQ(dscale_routes, 1u);

    const std::vector<PhysicalExecutionStage> stages = planStagesForTest(backward);
    size_t rms_backward_stage_count = 0;
    for (const PhysicalExecutionStage& stage : stages) {
        if (stage.kind != PhysicalExecutionStage::Kind::RmsNormBackward) {
            continue;
        }
        ++rms_backward_stage_count;
        EXPECT_EQ(stage.input_value_ids.size(), 4u);
        ASSERT_EQ(stage.outputs.size(), 2u);
        const std::shared_ptr<CompiledRmsNormBackward> compiled = EquationCompiler::compileRmsNormBackward(stage.expr);
        ASSERT_NE(compiled, nullptr);
        EXPECT_EQ(compiled->packed_row_capacity, 9u);
        EXPECT_EQ(compiled->ragged_offsets_input_slot, 3u);
        EXPECT_EQ(compiled->ragged_batch_size, 3u);
    }
    EXPECT_EQ(rms_backward_stage_count, 1u);
}


TEST(RaggedExpression, PackedMatmulForwardAndAutodiffUseOffsetsRuntimeWithoutValuesMetadata) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 2;
    constexpr uint64_t capacity = 8;
    constexpr uint64_t active_rows = 3;
    constexpr uint64_t width = 2;

    Tensor values = makeGpuTensor<float>({capacity, width},
                                         {1.0F, 2.0F,
                                          3.0F, 4.0F,
                                          5.0F, 6.0F,
                                          0.0F, 0.0F,
                                          0.0F, 0.0F,
                                          0.0F, 0.0F,
                                          0.0F, 0.0F,
                                          0.0F, 0.0F},
                                         stream);
    Tensor weights = makeGpuTensor<float>({width, width},
                                          {2.0F, 0.0F,
                                           0.0F, 3.0F},
                                          stream);
    Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 1U, 3U}, stream);
    RowPartitionRuntime(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32))
        .setHostOffsets({0, active_rows, active_rows});


    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    const Expression row_offsets = Expression::input("offsets", DataType::UINT32, DataType::UINT32);
    const Expression packed_x = x.withRaggedRuntimeExtent(row_offsets, batch_size, capacity, width);
    const Expression y = Expression::matmul(packed_x,
                                             w,
                                             false,
                                             false,
                                             DataType::FP32,
                                             DataType::FP32,
                                             capacity);

    const std::unordered_map<std::string, Tensor> forward_inputs{{"x", values}, {"w", weights}, {"offsets", offsets}};
    const Tensor forward = runExpressionOutput(y, forward_inputs, "y", stream);
    const std::vector<float> forward_values = copyToCpuValues(forward, stream);
    ASSERT_GE(forward_values.size(), active_rows * width);
    expectNear(std::vector<float>(forward_values.begin(), forward_values.begin() + active_rows * width),
               {2.0F, 6.0F,
                6.0F, 12.0F,
                10.0F, 18.0F});

    Tensor upstream = makeGpuTensor<float>({capacity, width},
                                           {1.0F, 2.0F,
                                            3.0F, 4.0F,
                                            5.0F, 6.0F,
                                            0.0F, 0.0F,
                                            0.0F, 0.0F,
                                            0.0F, 0.0F,
                                            0.0F, 0.0F,
                                            0.0F, 0.0F},
                                           stream);
    const std::unordered_map<std::string, Tensor> backward_inputs{
        {"x", values}, {"w", weights}, {"offsets", offsets}, {"dy", upstream}};

    const Tensor dx = runBackwardOutput(y, backward_inputs, "x", "dy", stream);
    const std::vector<float> dx_values = copyToCpuValues(dx, stream);
    ASSERT_GE(dx_values.size(), active_rows * width);
    expectNear(std::vector<float>(dx_values.begin(), dx_values.begin() + active_rows * width),
               {2.0F, 6.0F,
                6.0F, 12.0F,
                10.0F, 18.0F});

    const Tensor dw = runBackwardOutput(y, backward_inputs, "w", "dy", stream);
    expectNear(copyToCpuValues(dw, stream),
               {35.0F, 44.0F,
                44.0F, 56.0F});

    EXPECT_EQ(RowPartitionRuntime(offsets, RowPartitionDescriptor(batch_size, capacity, DataType::UINT32))
                  .requireHostActiveValueCount(),
              active_rows);
}

TEST(RaggedExpression, RaggedAttentionBackwardConsumesMatchingQueryExtentOnUpstreamGradient) {
    auto build = [](bool use_query_partition_for_do) {
        auto expr = std::make_shared<PhysicalExpression>();
        expr->inputs = {
            NamedInput{"q", 0, NamedInput::Kind::Tensor},
            NamedInput{"k", 1, NamedInput::Kind::Tensor},
            NamedInput{"v", 2, NamedInput::Kind::Tensor},
            NamedInput{"do", 3, NamedInput::Kind::Tensor},
            NamedInput{"q_offsets", 4, NamedInput::Kind::Tensor},
            NamedInput{"kv_offsets", 5, NamedInput::Kind::Tensor},
        };

        auto addInput = [&](uint32_t slot, DataType dtype) {
            ExprNode input;
            input.op = ExprOp::INPUT;
            input.input_slot = slot;
            input.input_tensor_dtype = dtype;
            input.output_dtype = dtype;
            input.compute_dtype = dtype == DataType::FP32 ? std::optional<DataType>(DataType::FP32) : std::nullopt;
            expr->nodes.push_back(std::move(input));
        };
        addInput(0, DataType::FP32);
        addInput(1, DataType::FP32);
        addInput(2, DataType::FP32);
        addInput(3, DataType::FP32);
        addInput(4, DataType::UINT32);
        addInput(5, DataType::UINT32);

        ExprNode extent;
        extent.op = ExprOp::RAGGED_VALUEWISE_EXTENT;
        extent.lhs = 3;
        extent.rhs = use_query_partition_for_do ? 4 : 5;
        extent.ragged_runtime_batch_size = 2;
        extent.ragged_runtime_max_active_values = 6;
        extent.ragged_runtime_elements_per_value = 4;
        extent.output_dtype = DataType::FP32;
        extent.compute_dtype = DataType::FP32;
        expr->nodes.push_back(std::move(extent));

        // Match the real ragged-query Attention training path: the active-aware dO
        // extent can flow through a metadata-only shape transform before cuDNN backward.
        ExprNode reshape;
        reshape.op = ExprOp::RESHAPE;
        reshape.lhs = 6;
        reshape.reshape_dims = {6, 1, 4};
        reshape.output_dtype = DataType::FP32;
        reshape.compute_dtype = DataType::FP32;
        expr->nodes.push_back(std::move(reshape));

        ExprNode backward;
        backward.op = ExprOp::ATTENTION_BACKWARD_Q;
        backward.attention.emplace();
        backward.lhs = 0;
        backward.rhs = 1;
        backward.aux = 2;
        backward.alpha_node = 7;
        backward.attention->use_ragged_offsets = true;
        backward.attention_ragged_offset_q_node = 4;
        backward.attention_ragged_offset_kv_node = 5;
        backward.attention->ragged_query_max_sequence_length = 6;
        backward.attention->ragged_kv_max_sequence_length = 6;
        backward.output_dtype = DataType::FP32;
        backward.compute_dtype = DataType::FP32;
        expr->nodes.push_back(std::move(backward));
        expr->output_node = 8;

        return PhysicalOutputs{
            .expr = std::move(expr),
            .outputs = {NamedOutput{"dq", 8}},
        };
    };

    const PhysicalOutputs matching = build(true);
    const std::vector<PhysicalExecutionStage> stages = planStagesForTest(matching);
    ASSERT_FALSE(stages.empty());
    EXPECT_EQ(stages.back().kind, PhysicalExecutionStage::Kind::AttentionBackward);

    const PhysicalOutputs mismatched = build(false);
    try {
        (void)planStagesForTest(mismatched);
        FAIL() << "Expected ragged Attention backward to reject dO carrying the KV partition.";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("dO carries a row partition other than its own side's"), std::string::npos);
    }
}

TEST(RaggedExpression, LayerNormCanonicalIdentityAndSerializationPreserveConfiguration) {
    const RaggedExpression input =
        RaggedExpression::input("tokens", makeDescriptor(DataType::FP32, {4}, 3, 11, DataType::UINT32));
    const Expression scale = Expression::input("scale", std::nullopt, DataType::FP32);
    const Expression bias = Expression::input("bias", std::nullopt, DataType::FP32);
    const RaggedExpression normalized = input.layerNorm(scale, bias, 2.5e-4, DataType::FP32, DataType::FP16);
    const RaggedExpression different_epsilon = input.layerNorm(scale, bias, 5.0e-4, DataType::FP32, DataType::FP16);

    const std::string canonical = canonicalize(normalized.getValues().expression());
    EXPECT_NE(canonical.find("LAYERNORM"), std::string::npos);
    EXPECT_NE(canonical.find("layer_norm_normalized_feature_count=4;"), std::string::npos);
    EXPECT_NE(canonical.find("layer_norm_packed_row_capacity=11;"), std::string::npos);
    EXPECT_NE(canonical, canonicalize(different_epsilon.getValues().expression()));

    const ExpressionDefinition definition =
        ExpressionDefinition::fromOutputs(Expression::outputs({{"y", normalized.getValues()}}));
    const nlohmann::json payload = definition.architectureJson();
    bool found = false;
    for (const auto& node : payload.at("nodes")) {
        if (node.at("op").get<std::string>() != "layernorm") continue;
        found = true;
        EXPECT_EQ(node.at("layer_norm_normalized_feature_count").get<uint64_t>(), 4ULL);
        EXPECT_DOUBLE_EQ(node.at("layer_norm_epsilon").get<double>(), 2.5e-4);
        EXPECT_EQ(node.at("layer_norm_packed_row_capacity").get<uint64_t>(), 11ULL);
    }
    ASSERT_TRUE(found);

    const ExpressionDefinition loaded = ExpressionDefinition::deserialize(payload);
    EXPECT_EQ(loaded.architectureJson(), payload);
    EXPECT_EQ(loaded.content_hash, definition.content_hash);
}

TEST(RaggedExpression, TrailingTransposePreservesPartitionAndUsesPermutationStrides) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2, 3, 4}, 3, 9));

    const RaggedExpression result = ragged.transposeTrailingDimensions();

    EXPECT_EQ(result.getValuesDimensions(), std::vector<uint64_t>({9, 2, 4, 3}));
    EXPECT_EQ(result.getTrailingDimensions(), std::vector<uint64_t>({2, 4, 3}));
    EXPECT_TRUE(result.getOffsets().isSameLogicalNode(ragged.getOffsets()));
    EXPECT_TRUE(result.getRuntimeExtent().activeValueCountSource.isSameLogicalNode(ragged.getRuntimeExtent().activeValueCountSource));
    EXPECT_EQ(result.getRuntimeExtent().activeValueCountIndex, ragged.getRuntimeExtent().activeValueCountIndex);
    EXPECT_EQ(result.getRuntimeExtent().elementsPerValue, 24ULL);

    const MarkedValueNodes marked = markedValueNodes(result.getValues());
    EXPECT_EQ(marked.values.op, ExprOp::STRIDED_VIEW);
    EXPECT_EQ(marked.values.view_dims, std::vector<uint64_t>({9, 2, 4, 3}));
    EXPECT_EQ(marked.values.view_strides, std::vector<uint64_t>({24, 12, 1, 4}));
    EXPECT_EQ(marked.values.view_element_offset, 0ULL);
    EXPECT_EQ(marked.marker.ragged_runtime_elements_per_value, 24ULL);
}

TEST(RaggedExpression, TrailingTransposeRequiresAtLeastTwoTrailingDimensions) {
    const RaggedExpression vector = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {8}, 3, 9));
    EXPECT_THROW((void)vector.transposeTrailingDimensions(), std::invalid_argument);
}

TEST(RaggedExpression, TrailingTransposeAutodiffScattersPermutationWithinActiveRows) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2, 3, 4}, 3, 9));
    const RaggedExpression transposed = ragged.transposeTrailingDimensions();

    const PhysicalOutputs forward = Expression::outputs({{"y", transposed.getValues()}}).physicalOutputs();
    PhysicalOutputs backward = buildSelfContainedBackwardOutputs(forward, {"x.values"});
    resolveRaggedBackwardTestDTypes(backward, DataType::UINT32);

    bool found_scatter = false;
    for (const ExprNode& node : backward.expr->nodes) {
        if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT || node.ragged_runtime_elements_per_value != 24ULL) continue;
        ASSERT_LT(node.lhs, backward.expr->nodes.size());
        const ExprNode& scatter = backward.expr->nodes.at(node.lhs);
        if (scatter.op != ExprOp::STRIDED_VIEW_BACKWARD) continue;

        found_scatter = true;
        EXPECT_EQ(scatter.fill_dims, std::vector<uint64_t>({9, 2, 3, 4}));
        EXPECT_EQ(scatter.view_dims, std::vector<uint64_t>({9, 2, 4, 3}));
        EXPECT_EQ(scatter.view_strides, std::vector<uint64_t>({24, 12, 1, 4}));
        EXPECT_EQ(scatter.view_element_offset, 0ULL);
        EXPECT_EQ(node.ragged_runtime_batch_size, 3ULL);
        EXPECT_EQ(node.ragged_runtime_max_active_values, 9ULL);
    }
    EXPECT_TRUE(found_scatter);

    const std::vector<PhysicalExecutionStage> stages = planStagesForTest(backward);
    ASSERT_EQ(stages.size(), 1U);
    ASSERT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    const std::string source = CudaSourceEmitter::emitFlat(stages[0], "ragged_trailing_transpose_backward");
    EXPECT_NE(source.find("runtime_numel_u64 = active_values * 24ULL"), std::string::npos);
}

TEST(RaggedExpression, TrailingTransposeComposesWithPrecedingTrailingSlice) {
    const RaggedExpression ragged = RaggedExpression::input("x", makeDescriptor(DataType::FP32, {2, 4, 6}, 3, 9));
    const RaggedExpression sliced = ragged.sliceLastDimension(/*start=*/1, /*length=*/3);
    const RaggedExpression transposed = sliced.transposeTrailingDimensions();

    EXPECT_EQ(transposed.getValuesDimensions(), std::vector<uint64_t>({9, 2, 3, 4}));
    EXPECT_TRUE(transposed.getOffsets().isSameLogicalNode(ragged.getOffsets()));

    const MarkedValueNodes marked = markedValueNodes(transposed.getValues());
    ASSERT_EQ(marked.values.op, ExprOp::STRIDED_VIEW);
    EXPECT_EQ(marked.values.view_dims, std::vector<uint64_t>({9, 2, 3, 4}));
    EXPECT_EQ(marked.values.view_strides, std::vector<uint64_t>({48, 24, 1, 6}));
    EXPECT_EQ(marked.values.view_element_offset, 1ULL);
}

TEST(RaggedExpression, TrailingTransposeBackwardRunsOnlyAcrossActivePackedRows) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t batch_size = 3;
    constexpr uint64_t max_total_values = 5;
    constexpr uint64_t first = 2;
    constexpr uint64_t second = 3;
    constexpr uint64_t elements_per_value = first * second;

    const RaggedExpression ragged = RaggedExpression::input(
        "x", makeDescriptor(DataType::FP32, {first, second}, batch_size, max_total_values, DataType::UINT32));
    const RaggedExpression transposed = ragged.transposeTrailingDimensions();

    std::vector<float> values(max_total_values * elements_per_value, std::numeric_limits<float>::quiet_NaN());
    for (uint64_t i = 0; i < 3 * elements_per_value; ++i) values[i] = static_cast<float>(i + 1);
    Tensor gpu_values = makeGpuTensor<float>({max_total_values, first, second}, values, stream);
    Tensor offsets = makeGpuTensor<uint32_t>({batch_size + 1}, {0U, 1U, 1U, 3U}, stream);

    std::vector<float> upstream_values(max_total_values * elements_per_value, std::numeric_limits<float>::quiet_NaN());
    for (uint64_t i = 0; i < 3 * elements_per_value; ++i) upstream_values[i] = static_cast<float>(100 + i);
    Tensor upstream = makeGpuTensor<float>({max_total_values, second, first}, upstream_values, stream);

    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {max_total_values, first, second}));
    constexpr float inactive_sentinel = 777.0F;
    gradient.fill(inactive_sentinel, stream);

    const Tensor result = runBackwardOutput(transposed.getValues(),
                                            {{"x.values", gpu_values}, {"x.offsets", offsets}, {"dy", upstream}},
                                            "x.values",
                                            "dy",
                                            stream,
                                            gradient);
    const std::vector<float> actual = copyToCpuValues(result, stream);

    std::vector<float> expected(max_total_values * elements_per_value, inactive_sentinel);
    for (uint64_t value = 0; value < 3; ++value) {
        const uint64_t base = value * elements_per_value;
        for (uint64_t i = 0; i < first; ++i) {
            for (uint64_t j = 0; j < second; ++j) {
                expected[base + i * second + j] = upstream_values[base + j * first + i];
            }
        }
    }
    expectNear(actual, expected);
}

// segment_sum / mean / min / max and the segment MIN / MAX backward through Expression on the ragged kernels: the
// outputs and gradients against host references, FP16 / BF16 / FP32, D 1 (KR), 3 (KR in FP16, RK in FP32), 8 and 17
// (RK), UINT32 and UINT64 offsets, random lengths with empty segments, ties (the gradient goes to the first winner),
// and inactive capacity whose gradient keeps its sentinel. Integer values keep SUM and the gradients exact; MEAN to a
// rounding. The stamps tune under the RaggedKR / RaggedRK selection kinds.
TEST(RaggedExpression, SegmentReductionsAndMinMaxBackwardRunOnTheRetainedRaggedKernels) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    using ThorImplementation::ReductionInternal::DenseReductionSelectionKind;
    using ThorImplementation::ReductionInternal::denseReductionSelectionCache;
    denseReductionSelectionCache().clear();
    uint64_t seed = 0x1325;
    const auto next = [&] {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return seed >> 33;
    };
    size_t case_index = 0;
    for (const DataType dtype : {DataType::FP16, DataType::BF16, DataType::FP32}) {
        for (const uint64_t d : {1ULL, 3ULL, 8ULL, 17ULL}) {
            const DataType offsets_dtype = case_index++ % 2 ? DataType::UINT64 : DataType::UINT32;
            SCOPED_TRACE(std::string(TensorDescriptor::getElementTypeName(dtype)) + " D " + std::to_string(d));
            const uint64_t batch = 40 + next() % 60, capacity = 600 + next() % 400;
            const uint64_t active = capacity - capacity / 5;
            std::vector<uint64_t> offsets_host(batch + 1, 0);
            for (uint64_t i = 1; i < batch; ++i) offsets_host[i] = next() % (active + 1);
            offsets_host[batch] = active;
            std::sort(offsets_host.begin(), offsets_host.end());
            for (uint64_t i = 5; i < batch; i += 5) offsets_host[i] = offsets_host[i - 1];  // empty segments
            std::vector<float> values_host(capacity * d), upstream_host(batch * d);
            for (float& v : values_host) v = static_cast<float>(static_cast<int>(next() % 9) - 4);  // many ties
            for (float& v : upstream_host) v = static_cast<float>(1 + next() % 7);
            const std::vector<uint64_t> trailing = d == 1 ? std::vector<uint64_t>{} : std::vector<uint64_t>{d};
            const std::vector<uint64_t> value_dims =
                d == 1 ? std::vector<uint64_t>{capacity} : std::vector<uint64_t>{capacity, d};
            const std::vector<uint64_t> grad_dims =
                d == 1 ? std::vector<uint64_t>{batch} : std::vector<uint64_t>{batch, d};
            const RaggedExpression ragged =
                RaggedExpression::input("x", makeDescriptor(dtype, trailing, batch, capacity, offsets_dtype));
            Tensor values = makeGpuTensorFromFloats(value_dims, values_host, dtype, stream);
            Tensor upstream = makeGpuTensorFromFloats(grad_dims, upstream_host, dtype, stream);
            Tensor offsets;
            if (offsets_dtype == DataType::UINT64) {
                offsets = makeGpuTensor<uint64_t>({batch + 1}, offsets_host, stream);
            } else {
                offsets = makeGpuTensor<uint32_t>({batch + 1},
                                                  std::vector<uint32_t>(offsets_host.begin(), offsets_host.end()),
                                                  stream);
            }
            const std::unordered_map<std::string, Tensor> forward_inputs{{"x.values", values}, {"x.offsets", offsets}};
            const std::unordered_map<std::string, Tensor> backward_inputs{
                {"x.values", values}, {"x.offsets", offsets}, {"dy", upstream}};

            for (int which = 0; which < 4; ++which) {
                SCOPED_TRACE("forward op " + std::to_string(which));
                const Expression e = which == 0   ? ragged.segment_sum()
                                     : which == 1 ? ragged.segment_mean()
                                     : which == 2 ? ragged.segment_min()
                                                  : ragged.segment_max();
                const std::vector<float> got =
                    copyToCpuFloatValues(runExpressionOutput(e, forward_inputs, "y", stream), stream);
                ASSERT_EQ(got.size(), batch * d);
                for (uint64_t s = 0; s < batch; ++s) {
                    for (uint64_t c = 0; c < d; ++c) {
                        const uint64_t begin = offsets_host[s], end = offsets_host[s + 1];
                        float want = which == 2   ? std::numeric_limits<float>::infinity()
                                     : which == 3 ? -std::numeric_limits<float>::infinity()
                                                  : 0.0f;
                        for (uint64_t r = begin; r < end; ++r) {
                            const float v = values_host[r * d + c];
                            want = which == 2 ? std::min(want, v) : which == 3 ? std::max(want, v) : want + v;
                        }
                        if (which == 1) want = end > begin ? want / static_cast<float>(end - begin) : 0.0f;
                        const float g = got[s * d + c];
                        if (which == 1) {
                            ASSERT_NEAR(g, want, 1e-2f * std::max(1.0f, std::fabs(want))) << s << ", " << c;
                        } else {
                            ASSERT_EQ(g, want) << s << ", " << c;
                        }
                    }
                }
            }
            for (const bool minimum : {true, false}) {
                SCOPED_TRACE(minimum ? "segment_min backward" : "segment_max backward");
                Tensor gradient(gpuPlacement, TensorDescriptor(dtype, value_dims));
                gradient.fill(55.0, stream);
                const Expression f = minimum ? ragged.segment_min() : ragged.segment_max();
                const std::vector<float> got = copyToCpuFloatValues(
                    runBackwardOutput(f, backward_inputs, "x.values", "dy", stream, gradient), stream);
                std::vector<float> want(capacity * d, 55.0f);  // inactive rows keep the sentinel
                std::fill(want.begin(), want.begin() + active * d, 0.0f);
                for (uint64_t s = 0; s < batch; ++s) {
                    for (uint64_t c = 0; c < d; ++c) {
                        uint64_t best = offsets_host[s];
                        if (best == offsets_host[s + 1]) continue;  // empty: no winner
                        for (uint64_t r = offsets_host[s]; r < offsets_host[s + 1]; ++r) {
                            const float v = values_host[r * d + c], w = values_host[best * d + c];
                            if (minimum ? v < w : v > w) best = r;
                        }
                        want[best * d + c] = upstream_host[s * d + c];
                    }
                }
                ASSERT_EQ(got.size(), want.size());
                for (size_t i = 0; i < got.size(); ++i) ASSERT_EQ(got[i], want[i]) << i;
            }
        }
    }
    // The stamps went through the ragged selector (both families: D 1 is KR, D 8 and 17 are RK).
    EXPECT_GT(denseReductionSelectionCache().tuningAttempts(DenseReductionSelectionKind::RaggedKR), 0U);
    EXPECT_GT(denseReductionSelectionCache().tuningAttempts(DenseReductionSelectionKind::RaggedRK), 0U);
    denseReductionSelectionCache().clear();
}
