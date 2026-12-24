#include "Utilities/Expression/AutoDiff.h"
#include "test/Utilities/Expression/AutoDiffTestSupport.h"
#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                          \
    do {                                                                                                               \
        int cuda_device_count_for_test = 0;                                                                            \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test);                      \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {                                  \
            GTEST_SKIP() << "CUDA device is required for output materialization execution tests.";                    \
        }                                                                                                              \
    } while (false)

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

Tensor makeInput(Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, {4}));
    auto* ptr = static_cast<float*>(cpu.getMemPtr());
    ptr[0] = 1.0f;
    ptr[1] = -2.0f;
    ptr[2] = 3.5f;
    ptr[3] = 7.0f;

    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, {4}));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> copyToCpu(const Tensor& gpu, Stream& stream) {
    Tensor cpu(cpuPlacement, gpu.getDescriptor());
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const auto* ptr = static_cast<const float*>(cpu.getMemPtr());
    return {ptr[0], ptr[1], ptr[2], ptr[3]};
}

void expectInputValues(const Tensor& tensor, Stream& stream) {
    const std::vector<float> actual = copyToCpu(tensor, stream);
    const std::vector<float> expected{1.0f, -2.0f, 3.5f, 7.0f};
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(actual[i], expected[i]) << "index " << i;
    }
}

PhysicalOutputs duplicateInputOutputs(bool first_requires_distinct) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    PhysicalOutputs outputs = Expression::outputs({{"a", x}, {"b", x}}).physicalOutputs();
    if (first_requires_distinct) {
        outputs.outputs[0].materialization.require_distinct_storage = true;
    }
    return outputs;
}

PhysicalOutputs duplicateComputedOutputs(bool first_requires_distinct) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression y = x + Expression::constantScalar(1.0);
    PhysicalOutputs outputs = Expression::outputs({{"a", y}, {"b", y}}).physicalOutputs();
    if (first_requires_distinct) {
        outputs.outputs[0].materialization.require_distinct_storage = true;
    }
    return outputs;
}

}  // namespace

TEST(ExpressionOutputMaterialization, DuplicateLogicalOutputsMayAliasWithoutDistinctStorageContract) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor input = makeInput(stream);

    FusedEquation equation = FusedEquation::compile(duplicateInputOutputs(false), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", input}}, stream);

    EXPECT_EQ(plan.output("a").getTensorId(), input.getTensorId());
    EXPECT_EQ(plan.output("b").getTensorId(), input.getTensorId());
    EXPECT_EQ(plan.output("a").getTensorId(), plan.output("b").getTensorId());
}

TEST(ExpressionOutputMaterialization, DistinctStorageContractAllocatesSeparateStampedOutputWithoutChangingValue) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor input = makeInput(stream);

    FusedEquation equation = FusedEquation::compile(duplicateInputOutputs(true), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", input}}, stream);

    const uint64_t a_id_before_run = plan.output("a").getTensorId();
    const uint64_t b_id_before_run = plan.output("b").getTensorId();
    EXPECT_NE(a_id_before_run, 0U);
    EXPECT_NE(b_id_before_run, 0U);
    EXPECT_NE(a_id_before_run, b_id_before_run);
    EXPECT_NE(a_id_before_run, input.getTensorId());
    EXPECT_EQ(b_id_before_run, input.getTensorId());

    plan.run();
    stream.synchronize();

    EXPECT_EQ(plan.output("a").getTensorId(), a_id_before_run)
        << "distinct output storage must be allocated while stamping, not during execution";
    EXPECT_EQ(plan.output("b").getTensorId(), b_id_before_run);
    expectInputValues(plan.output("a"), stream);
    expectInputValues(plan.output("b"), stream);
}

TEST(ExpressionOutputMaterialization, DistinctCallerBuffersAreHonored) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor input = makeInput(stream);
    Tensor a_destination(gpuPlacement, TensorDescriptor(DataType::FP32, {4}));
    Tensor b_destination(gpuPlacement, TensorDescriptor(DataType::FP32, {4}));

    FusedEquation equation = FusedEquation::compile(duplicateInputOutputs(true), 0);
    StampedExecutionPlan plan = equation.stamp(
        {{"x", input}}, stream, {}, {{"a", a_destination}, {"b", b_destination}});

    EXPECT_EQ(plan.output("a").getTensorId(), a_destination.getTensorId());
    EXPECT_EQ(plan.output("b").getTensorId(), b_destination.getTensorId());
    EXPECT_NE(plan.output("a").getTensorId(), plan.output("b").getTensorId());

    plan.run();
    stream.synchronize();
    expectInputValues(plan.output("a"), stream);
    expectInputValues(plan.output("b"), stream);
}


TEST(ExpressionOutputMaterialization, PreallocatedDistinctOutputDoesNotForceSiblingToAliasDirectDestination) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor input = makeInput(stream);
    Tensor a_destination(gpuPlacement, TensorDescriptor(DataType::FP32, {4}));

    FusedEquation equation = FusedEquation::compile(duplicateComputedOutputs(true), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", input}}, stream, {}, {{"a", a_destination}});

    EXPECT_EQ(plan.output("a").getTensorId(), a_destination.getTensorId());
    EXPECT_NE(plan.output("a").getTensorId(), plan.output("b").getTensorId())
        << "a direct producer write into a distinct preallocated output must not make an unpreallocated sibling alias it";

    const uint64_t b_id_before_run = plan.output("b").getTensorId();
    plan.run();
    stream.synchronize();
    EXPECT_EQ(plan.output("b").getTensorId(), b_id_before_run);

    const std::vector<float> a_values = copyToCpu(plan.output("a"), stream);
    const std::vector<float> b_values = copyToCpu(plan.output("b"), stream);
    const std::vector<float> expected{2.0f, -1.0f, 4.5f, 8.0f};
    ASSERT_EQ(a_values.size(), expected.size());
    ASSERT_EQ(b_values.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(a_values[i], expected[i]) << "a index " << i;
        EXPECT_FLOAT_EQ(b_values[i], expected[i]) << "b index " << i;
    }
}

TEST(ExpressionOutputMaterialization, AutoDiffDuplicateGradientsShareValueButReturnDistinctTensorAllocations) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor lhs_value = makeInput(stream);
    Tensor rhs_value = makeInput(stream);
    Tensor dy = makeInput(stream);

    const Expression lhs = Expression::input("lhs", DataType::FP32, DataType::FP32);
    const Expression rhs = Expression::input("rhs", DataType::FP32, DataType::FP32);
    PhysicalOutputs forward = Expression::outputs({{"y", lhs + rhs}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, {DataType::FP32, DataType::FP32});
    PhysicalOutputs backward = buildSelfContainedBackwardOutputs(
        forward,
        {"lhs", "rhs"},
        std::optional<std::string>{"dy"},
        std::unordered_map<std::string, std::vector<uint64_t>>{
            {"lhs", {4}},
            {"rhs", {4}},
        });

    ASSERT_EQ(backward.outputs.size(), 2u);
    ASSERT_EQ(backward.outputs[0].node_idx, backward.outputs[1].node_idx);
    ASSERT_FALSE(backward.outputs[0].materialization.require_distinct_storage);
    ASSERT_TRUE(backward.outputs[1].materialization.require_distinct_storage);

    FusedEquation equation = FusedEquation::compile(backward, 0);
    StampedExecutionPlan plan = equation.stamp(
        {{"lhs", lhs_value}, {"rhs", rhs_value}, {"dy", dy}}, stream);

    const uint64_t lhs_grad_id = plan.output("lhs_grad").getTensorId();
    const uint64_t rhs_grad_id = plan.output("rhs_grad").getTensorId();
    EXPECT_NE(lhs_grad_id, rhs_grad_id);

    plan.run();
    stream.synchronize();

    EXPECT_EQ(plan.output("lhs_grad").getTensorId(), lhs_grad_id);
    EXPECT_EQ(plan.output("rhs_grad").getTensorId(), rhs_grad_id);
    expectInputValues(plan.output("lhs_grad"), stream);
    expectInputValues(plan.output("rhs_grad"), stream);
}

// One computed value two outputs need in distinct storage is one fused launch with two stores: one stage, two outputs
// of the same node under value ids of their own (no copy of the value after the launch).
TEST(ExpressionOutputMaterialization, DistinctStorageOfOneComputedValueIsASecondStoreOfItsLaunch) {
    for (const bool flag_on_first : {true, false}) {
        SCOPED_TRACE(flag_on_first ? "contract on the first output" : "contract on the second output");
        PhysicalOutputs outputs = duplicateComputedOutputs(false);
        outputs.outputs[flag_on_first ? 0 : 1].materialization.require_distinct_storage = true;
        const std::vector<PhysicalExecutionStage> stages = planStagesForTest(outputs);
        ASSERT_EQ(stages.size(), 1u);
        const PhysicalExecutionStage& stage = stages.front();
        EXPECT_EQ(stage.kind, PhysicalExecutionStage::Kind::FusedKernel);
        ASSERT_EQ(stage.outputs.size(), 2u);
        EXPECT_EQ(stage.outputs[0].local_node_idx, stage.outputs[1].local_node_idx);
        EXPECT_NE(stage.outputs[0].value_id, stage.outputs[1].value_id);
    }
    // Without the contract the two outputs are one value: one store.
    const std::vector<PhysicalExecutionStage> shared = planStagesForTest(duplicateComputedOutputs(false));
    ASSERT_EQ(shared.size(), 1u);
    EXPECT_EQ(shared.front().outputs.size(), 1u);
}

TEST(ExpressionOutputMaterialization, OneLaunchStoresAComputedValueIntoEachDistinctCallerBuffer) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor input = makeInput(stream);
    const std::vector<float> expected{2.0f, -1.0f, 4.5f, 8.0f};
    for (const bool preallocate_both : {true, false}) {
        SCOPED_TRACE(preallocate_both ? "both caller buffers" : "one caller buffer");
        Tensor a_destination(gpuPlacement, TensorDescriptor(DataType::FP32, {4}));
        Tensor b_destination(gpuPlacement, TensorDescriptor(DataType::FP32, {4}));
        a_destination.memsetAsync(stream, 0xFF);
        b_destination.memsetAsync(stream, 0xFF);

        FusedEquation equation = FusedEquation::compile(duplicateComputedOutputs(true), 0);
        std::unordered_map<std::string, Tensor> preallocated{{"a", a_destination}};
        if (preallocate_both)
            preallocated.emplace("b", b_destination);
        StampedExecutionPlan plan = equation.stamp({{"x", input}}, stream, {}, preallocated);
        EXPECT_EQ(plan.stageCountForDiagnostics(), 1u) << "one launch writes both outputs";
        EXPECT_EQ(plan.output("a").getTensorId(), a_destination.getTensorId());
        if (preallocate_both)
            EXPECT_EQ(plan.output("b").getTensorId(), b_destination.getTensorId());
        EXPECT_NE(plan.output("a").getTensorId(), plan.output("b").getTensorId());

        plan.run();
        stream.synchronize();
        const std::vector<float> a_values = copyToCpu(plan.output("a"), stream);
        const std::vector<float> b_values = copyToCpu(plan.output("b"), stream);
        ASSERT_EQ(a_values.size(), expected.size());
        ASSERT_EQ(b_values.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_FLOAT_EQ(a_values[i], expected[i]) << "a index " << i;
            EXPECT_FLOAT_EQ(b_values[i], expected[i]) << "b index " << i;
        }
    }
}

// 2280: two outputs of one value handed one caller allocation are the caller sharing it (an identity gradient sent
// upstream for two inputs in one tensor), not a broken distinct-storage contract.
TEST(ExpressionOutputMaterialization, AliasedCallerBuffersShareOneValueDespiteDistinctStorageContract) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor input = makeInput(stream);
    Tensor shared_destination(gpuPlacement, TensorDescriptor(DataType::FP32, {4}));

    FusedEquation equation = FusedEquation::compile(duplicateInputOutputs(true), 0);
    StampedExecutionPlan plan =
        equation.stamp({{"x", input}}, stream, {}, {{"a", shared_destination}, {"b", shared_destination}});
    EXPECT_EQ(plan.output("a").getTensorId(), shared_destination.getTensorId());
    EXPECT_EQ(plan.output("b").getTensorId(), shared_destination.getTensorId());
    plan.run();
    stream.synchronize();
    expectInputValues(shared_destination, stream);
}

// The CustomLayer form: both outputs handed back in the input's own tensor, so nothing is copied at all.
TEST(ExpressionOutputMaterialization, OutputsHandedBackInTheirInputsTensorCopyNothing) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor input = makeInput(stream);

    FusedEquation equation = FusedEquation::compile(duplicateInputOutputs(true), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", input}}, stream, {}, {{"a", input}, {"b", input}});
    EXPECT_EQ(plan.outputCopyCountForDiagnostics(), 0u);
    EXPECT_EQ(plan.stageKindNames().size(), 0u);
    EXPECT_EQ(plan.output("a").getTensorId(), input.getTensorId());
    EXPECT_EQ(plan.output("b").getTensorId(), input.getTensorId());
    plan.run();
    stream.synchronize();
    expectInputValues(input, stream);
}

// 2284: an optimizer-style state update. The new state is read by a later stage (a reduction here; Muon's
// Newton-Schulz iterations) and handed back in the state tensor itself. The flat pointwise kernel that computes it
// writes the state tensor in place, element by element, instead of a temporary copied in after the stages.
TEST(ExpressionOutputMaterialization, PointwiseStateUpdateWritesTheStateTensorInPlace) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor state = makeInput(stream);     // {1, -2, 3.5, 7}
    Tensor gradient = makeInput(stream);  // {1, -2, 3.5, 7}

    const Expression m = Expression::input("m", DataType::FP32, DataType::FP32);
    const Expression g = Expression::input("g", DataType::FP32, DataType::FP32);
    const Expression next = Expression::constantScalar(0.5) * m + Expression::constantScalar(0.25) * g;
    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"m_next", next}, {"total", next.reduce_sum()}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"m", state}, {"g", gradient}}, stream, {}, {{"m_next", state}});
    EXPECT_EQ(plan.outputCopyCountForDiagnostics(), 0u) << "the new state is copied into the state tensor";
    EXPECT_EQ(plan.output("m_next").getTensorId(), state.getTensorId());

    plan.run();
    stream.synchronize();
    const std::vector<float> updated = copyToCpu(state, stream);
    const std::vector<float> expected{0.75f, -1.5f, 2.625f, 5.25f};
    ASSERT_EQ(updated.size(), expected.size());
    float sum = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(updated[i], expected[i]) << "index " << i;
        sum += expected[i];
    }
    EXPECT_NEAR(copyToCpu(plan.output("total"), stream).at(0), sum, 1e-5f);
}

// Another stage reads the old state: whether the update then writes in place (ordered after that read) or through a
// temporary, the other stage sees the old values and the state ends up updated.
TEST(ExpressionOutputMaterialization, StateUpdateLeavesTheOldValueToAStageThatReadsIt) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor state = makeInput(stream);
    Tensor gradient = makeInput(stream);

    const Expression m = Expression::input("m", DataType::FP32, DataType::FP32);
    const Expression g = Expression::input("g", DataType::FP32, DataType::FP32);
    const Expression next = Expression::constantScalar(0.5) * m + Expression::constantScalar(0.25) * g;
    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"m_next", next}, {"old_total", m.reduce_sum()}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"m", state}, {"g", gradient}}, stream, {}, {{"m_next", state}});

    plan.run();
    stream.synchronize();
    const std::vector<float> updated = copyToCpu(state, stream);
    const std::vector<float> expected{0.75f, -1.5f, 2.625f, 5.25f};
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(updated[i], expected[i]) << "index " << i;
    }
    EXPECT_NEAR(copyToCpu(plan.output("old_total"), stream).at(0), 1.0f - 2.0f + 3.5f + 7.0f, 1e-5f);
}

// 2285: a value a stage materializes anyway (the new state, read by a reduction) is read by a later fused kernel, not
// recomputed there from the old state and the gradient (two tensors where one will do). Muon's normalization:
// x = m_next * f(reduce(m_next)). The old state is then read by the update kernel alone, which writes it in place.
TEST(ExpressionOutputMaterialization, ConsumerReadsAMaterializedValueInsteadOfRecomputingItFromTwoTensors) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor state = makeInput(stream);     // {1, -2, 3.5, 7}
    Tensor gradient = makeInput(stream);  // {1, -2, 3.5, 7}
    const uintptr_t state_address = reinterpret_cast<uintptr_t>(state.getMemPtr<void>());
    const uintptr_t gradient_address = reinterpret_cast<uintptr_t>(gradient.getMemPtr<void>());

    const Expression m = Expression::input("m", DataType::FP32, DataType::FP32);
    const Expression g = Expression::input("g", DataType::FP32, DataType::FP32);
    const Expression next = Expression::constantScalar(0.5) * m + Expression::constantScalar(0.25) * g;
    const Expression scaled = next * next.reduce_sum();
    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"m_next", next}, {"scaled", scaled}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"m", state}, {"g", gradient}}, stream, {}, {{"m_next", state}});

    // Every stage but the one that computes the new state reads neither the old state nor the gradient.
    const std::vector<StageIoDiagnostic> stages = plan.stageIoDiagnostics();
    size_t readers_of_both = 0;
    for (const StageIoDiagnostic& stage : stages) {
        bool reads_state = false;
        bool reads_gradient = false;
        for (const StageTensorDiagnostic& read : stage.reads) {
            reads_state = reads_state || read.address == state_address;
            reads_gradient = reads_gradient || read.address == gradient_address;
        }
        readers_of_both += reads_state && reads_gradient ? 1 : 0;
    }
    EXPECT_EQ(readers_of_both, 1u) << "a later kernel recomputes the new state from the old state and the gradient";
    EXPECT_EQ(plan.outputCopyCountForDiagnostics(), 0u) << "the new state is copied into the state tensor";

    plan.run();
    stream.synchronize();
    const std::vector<float> expected{0.75f, -1.5f, 2.625f, 5.25f};
    const float sum = 0.75f - 1.5f + 2.625f + 5.25f;
    const std::vector<float> updated = copyToCpu(state, stream);
    const std::vector<float> scaled_values = copyToCpu(plan.output("scaled"), stream);
    ASSERT_EQ(scaled_values.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(updated[i], expected[i]) << "state " << i;
        EXPECT_NEAR(scaled_values[i], expected[i] * sum, 1e-5f) << "scaled " << i;
    }
}

namespace {
// How many stages read both of two tensors.
size_t stagesReadingBoth(const StampedExecutionPlan& plan, uintptr_t first, uintptr_t second) {
    size_t readers = 0;
    for (const StageIoDiagnostic& stage : plan.stageIoDiagnostics()) {
        bool reads_first = false;
        bool reads_second = false;
        for (const StageTensorDiagnostic& read : stage.reads) {
            reads_first = reads_first || read.address == first;
            reads_second = reads_second || read.address == second;
        }
        readers += reads_first && reads_second ? 1 : 0;
    }
    return readers;
}
}  // namespace

// Owner decision (2026-12-19): a BF16 value recomputed from BF16 tensors is read as stored, though the fused recompute
// would compute it in FP32: the stored value keeps as many significand bits as anything the recompute reads.
TEST(ExpressionOutputMaterialization, ConsumerReadsABf16MaterializedValueComputedFromBf16Tensors) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor state(gpuPlacement, TensorDescriptor(DataType::BF16, {4}));
    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::BF16, {4}));
    const uintptr_t state_address = reinterpret_cast<uintptr_t>(state.getMemPtr<void>());
    const uintptr_t gradient_address = reinterpret_cast<uintptr_t>(gradient.getMemPtr<void>());

    const Expression m = Expression::input("m", DataType::BF16, DataType::BF16);
    const Expression g = Expression::input("g", DataType::BF16, DataType::BF16);
    const Expression next = Expression::constantScalar(0.5) * m + Expression::constantScalar(0.25) * g;
    const Expression scaled = next * next.reduce_sum();
    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"m_next", next}, {"scaled", scaled}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"m", state}, {"g", gradient}}, stream, {}, {{"m_next", state}});

    EXPECT_EQ(stagesReadingBoth(plan, state_address, gradient_address), 1u)
        << "a later kernel recomputes the BF16 state from the old state and the gradient";
    EXPECT_EQ(plan.outputCopyCountForDiagnostics(), 0u) << "the new state is copied into the state tensor";
}

// An FP8 copy keeps fewer significand bits than the BF16 tensors it is computed from, so a consumer recomputes the value
// rather than reading the FP8 copy.
TEST(ExpressionOutputMaterialization, ConsumerRecomputesAValueWhoseStoredCopyIsLessPreciseThanItsInputs) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor state(gpuPlacement, TensorDescriptor(DataType::BF16, {4}));
    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::BF16, {4}));
    const uintptr_t state_address = reinterpret_cast<uintptr_t>(state.getMemPtr<void>());
    const uintptr_t gradient_address = reinterpret_cast<uintptr_t>(gradient.getMemPtr<void>());

    const Expression m = Expression::input("m", DataType::BF16, DataType::BF16);
    const Expression g = Expression::input("g", DataType::BF16, DataType::BF16);
    const Expression next =
        (Expression::constantScalar(0.5) * m + Expression::constantScalar(0.25) * g).withOutputDType(DataType::FP8_E4M3);
    const Expression scaled = (next * next.reduce_sum()).withOutputDType(DataType::BF16);
    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"next_fp8", next}, {"scaled", scaled}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"m", state}, {"g", gradient}}, stream);

    EXPECT_GE(stagesReadingBoth(plan, state_address, gradient_address), 2u)
        << "a later kernel reads the FP8 copy in place of recomputing the value from its BF16 inputs";
}
