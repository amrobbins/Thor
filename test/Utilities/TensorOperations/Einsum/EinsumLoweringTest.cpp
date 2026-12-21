// lowerEinsumPlan, the einsum lowering as a function of operand Expressions (einsum phase 0): lowered over operands of
// other names, compiled and stamped as an ordinary FusedEquation, it gives Einsum::stamp's result bit for bit and the
// same execution path, for every path the lowering has (GEMM, batched GEMM, pair product, contraction trees, unary and
// generic).

#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/Einsum/Einsum.h"
#include "Utilities/TensorOperations/Einsum/EinsumLowering.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

bool haveGpu() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

Tensor randomGpuTensor(const std::vector<uint64_t>& dims, std::mt19937& rng, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
    std::uniform_int_distribution<int> distribution(-8, 8);
    float* values = cpu.getMemPtr<float>();
    for (uint64_t i = 0; i < cpu.getTotalNumElements(); ++i) {
        values[i] = static_cast<float>(distribution(rng)) * 0.125f;
    }
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
    gpu.copyFromAsync(cpu, stream);
    return gpu;
}

std::vector<uint32_t> bits(const Tensor& gpu, Stream& stream) {
    Tensor cpu(cpuPlacement, gpu.getDescriptor());
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    std::vector<uint32_t> result(cpu.getTotalNumElements());
    std::memcpy(result.data(), cpu.getMemPtr<float>(), result.size() * sizeof(float));
    return result;
}

void expectLoweringMatchesStamp(const std::string& equation, const std::vector<std::vector<uint64_t>>& dims) {
    SCOPED_TRACE(equation);
    Stream stream(0);
    std::mt19937 rng(1234);
    std::vector<Tensor> inputs;
    for (const std::vector<uint64_t>& d : dims) {
        inputs.push_back(randomGpuTensor(d, rng, stream));
    }

    std::shared_ptr<StampedEinsum> stamped = Einsum(equation).stamp(inputs, stream);
    stamped->run();

    // The same plan, lowered over operands named otherwise, as an ordinary equation.
    std::vector<Expression> operands;
    std::unordered_map<std::string, Tensor> named;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const std::string name = "operand_" + std::to_string(i);
        operands.push_back(Expression::input(name));
        named.emplace(name, inputs[i]);
    }
    const EinsumLowering lowering =
        lowerEinsumPlan(EinsumPlanner::parseAndPlan(equation, dims), operands, dims, DataType::FP32);
    EXPECT_EQ(lowering.execution_path, stamped->getExecutionPath());
    EXPECT_EQ(lowering.generic_execution_reason, stamped->getGenericExecutionReason());

    FusedEquation lowered = FusedEquation::compile(Expression::outputs({{"result", lowering.expression}}).physicalOutputs(), 0);
    // Preallocated, as Einsum::stamp does for a unary view (else the result could be an alias of the input).
    const Tensor preallocated(gpuPlacement, stamped->getOutputTensor().getDescriptor());
    StampedExecutionPlan plan = lowered.stamp(named, stream, {}, {{"result", preallocated}});
    plan.run();
    const Tensor result = plan.output("result");
    ASSERT_EQ(result.getDimensions(), stamped->getOutputTensor().getDimensions());
    EXPECT_EQ(bits(result, stream), bits(stamped->getOutputTensor(), stream));
}

}  // namespace

TEST(EinsumLowering, OverOperandExpressionsMatchesEinsumStamp) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    expectLoweringMatchesStamp("ij,jk->ik", {{33, 17}, {17, 29}});           // GEMM
    expectLoweringMatchesStamp("bij,bjk->bik", {{3, 9, 7}, {3, 7, 5}});      // batched GEMM
    expectLoweringMatchesStamp("ij,ij->ij", {{6, 11}, {6, 11}});              // pair product
    expectLoweringMatchesStamp("ij,jk,kl->il", {{8, 6}, {6, 10}, {10, 4}});  // contraction tree
    expectLoweringMatchesStamp("ii->i", {{9, 9}});                            // unary diagonal
    expectLoweringMatchesStamp("ijk->kj", {{4, 5, 6}});                       // unary permutation and sum
    expectLoweringMatchesStamp("ij,k->", {{5, 3}, {7}});                      // generic product and sum
}

TEST(EinsumLowering, RejectsAnOperandCountOtherThanThePlans) {
    const std::vector<std::vector<uint64_t>> dims{{4, 3}, {3, 2}};
    const EinsumPlan plan = EinsumPlanner::parseAndPlan("ij,jk->ik", dims);
    EXPECT_THROW((void)lowerEinsumPlan(plan, {Expression::input("a")}, {dims[0]}, DataType::FP32), std::invalid_argument);
    EXPECT_THROW((void)lowerEinsumPlan(plan, {Expression::input("a"), Expression::input("b")}, {dims[0]}, DataType::FP32),
                 std::invalid_argument);
}
