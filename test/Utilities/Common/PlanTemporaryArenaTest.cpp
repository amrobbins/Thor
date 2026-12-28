#include "Utilities/Common/GpuTailPageAllocation.h"
#include "Utilities/Common/PlanTemporaryArena.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/PlanFusion.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace ThorImplementation;

namespace {

bool haveVirtualMemoryDevice() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0 && gpuTailPageGranularity(0) != 0;
}

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

constexpr uint64_t kRows = 512;
constexpr uint64_t kInner = 512;
constexpr uint64_t kColumns = 64;

// Small integers: every product and sum below is exact in FP32 (and TF32 operands).
std::vector<float> integerValues(uint64_t count, uint64_t salt) {
    std::vector<float> values(count);
    for (uint64_t i = 0; i < count; ++i)
        values[i] = static_cast<float>(static_cast<int64_t>((i * 5 + salt) % 7) - 3);
    return values;
}

Tensor gpuTensor(const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
    float* data = cpu.getMemPtr<float>();
    for (size_t i = 0; i < values.size(); ++i)
        data[i] = values[i];
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> hostValues(const Tensor& gpu, Stream& stream) {
    Tensor cpu(cpuPlacement, gpu.getDescriptor());
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const float* data = cpu.getMemPtr<float>();
    return std::vector<float>(data, data + gpu.getTotalNumElements());
}

// y = (x * x + x) @ w: the elementwise stage's [kRows, kInner] FP32 output (1 MiB) is a temporary the matmul reads.
FusedEquation temporaryThenMatmulEquation() {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    const Expression y = Expression::matmul(x * x + x, w, false, false, DataType::FP32, DataType::FP32);
    return FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
}

std::vector<float> expectedY(const std::vector<float>& x, const std::vector<float>& w) {
    std::vector<float> y(kRows * kColumns, 0.0f);
    for (uint64_t row = 0; row < kRows; ++row) {
        for (uint64_t inner = 0; inner < kInner; ++inner) {
            const float a = x[row * kInner + inner] * x[row * kInner + inner] + x[row * kInner + inner];
            for (uint64_t column = 0; column < kColumns; ++column)
                y[row * kColumns + column] += a * w[inner * kColumns + column];
        }
    }
    return y;
}

}  // namespace

TEST(PlanTemporaryArena, KeepsItsBaseAsItGrowsAndIsOnePerStream) {
    if (!haveVirtualMemoryDevice())
        GTEST_SKIP() << "A CUDA device with virtual memory management is required.";
    const uint64_t page = gpuTailPageGranularity(0);
    Stream stream(0);
    Stream other(0);
    std::shared_ptr<PlanTemporaryArena> arena = PlanTemporaryArena::forStream(stream);
    ASSERT_NE(arena, nullptr);
    EXPECT_EQ(PlanTemporaryArena::forStream(stream), arena);
    EXPECT_NE(PlanTemporaryArena::forStream(other), arena);
    EXPECT_EQ(arena->mappedBytes(), 0u);

    void* const base = arena->base();
    arena->ensureMapped(1);
    EXPECT_EQ(arena->mappedBytes(), page);
    arena->ensureMapped(3 * page + 1);
    EXPECT_EQ(arena->mappedBytes(), 4 * page);
    arena->ensureMapped(page);
    EXPECT_EQ(arena->mappedBytes(), 4 * page);
    EXPECT_EQ(arena->base(), base);
    EXPECT_TRUE(arena->contains(static_cast<char*>(base) + 4 * page - 1));

    // The pages hold data.
    std::vector<uint8_t> written(4 * page);
    for (size_t i = 0; i < written.size(); ++i)
        written[i] = static_cast<uint8_t>(i * 13 + 7);
    ASSERT_EQ(cudaMemcpyAsync(base, written.data(), written.size(), cudaMemcpyHostToDevice, stream.getStream()),
              cudaSuccess);
    std::vector<uint8_t> read(written.size());
    ASSERT_EQ(cudaMemcpyAsync(read.data(), base, read.size(), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
    stream.synchronize();
    EXPECT_EQ(read, written);
}

TEST(PlanTemporaryArena, ScopesPackAlignedPaddedSegmentsAndNestedScopesPackAfterTheirParent) {
    if (!haveVirtualMemoryDevice())
        GTEST_SKIP() << "A CUDA device with virtual memory management is required.";
    Stream stream(0);
    Stream other(0);
    EXPECT_EQ(ScopedPlanTemporaries::active(), nullptr);
    uint64_t offset = 1;
    {
        ScopedPlanTemporaries outer;
        EXPECT_EQ(ScopedPlanTemporaries::active(), &outer);
        ASSERT_NE(outer.reserve(stream, 1000, offset), nullptr);
        EXPECT_EQ(offset, 0u);
        outer.reserve(stream, 10, offset);
        EXPECT_EQ(offset, 1280u);  // 1000 bytes + 128 of padding, rounded up to 256.
        outer.reserve(other, 10, offset);
        EXPECT_EQ(offset, 0u);  // Each stream packs from its own arena's start.
        {
            ScopedPlanTemporaries inner;
            EXPECT_EQ(ScopedPlanTemporaries::active(), &inner);
            inner.reserve(stream, 300, offset);
            EXPECT_EQ(offset, 1536u);
        }
        EXPECT_EQ(ScopedPlanTemporaries::active(), &outer);
        outer.reserve(stream, 1, offset);
        EXPECT_EQ(offset, 2048u);  // After the inner scope's 300 + 128 bytes.
    }
    EXPECT_EQ(ScopedPlanTemporaries::active(), nullptr);
    {
        ScopedPlanTemporaries later;
        later.reserve(stream, 64, offset);
        EXPECT_EQ(offset, 0u);  // A new scope's plan reuses the stream's arena from its start.
    }
}

TEST(PlanTemporaryArena, ASegmentThatFillsWholePagesPutsItsPaddingOnTheSharedTailPage) {
    if (!haveVirtualMemoryDevice())
        GTEST_SKIP() << "A CUDA device with virtual memory management is required.";
    const uint64_t page = gpuTailPageGranularity(0);
    Stream stream(0);
    uint64_t offset = 1;
    std::shared_ptr<PlanTemporaryArena> arena;
    {
        ScopedPlanTemporaries temporaries;
        arena = temporaries.reserve(stream, 4 * page, offset);
    }
    ASSERT_NE(arena, nullptr);
    EXPECT_EQ(offset, 0u);
    EXPECT_EQ(arena->mappedBytes(), 4 * page);  // Not 5: the padding is on the shared tail page.

    // The padding is mapped and writable; growing the arena moves the tail page past the new pages.
    uint8_t* const padding = static_cast<uint8_t*>(arena->base()) + 4 * page;
    ASSERT_EQ(cudaMemsetAsync(padding, 0xA5, 128, stream.getStream()), cudaSuccess);
    stream.synchronize();
    arena->ensureMapped(5 * page);
    EXPECT_EQ(arena->mappedBytes(), 5 * page);
    std::vector<uint8_t> written(5 * page + 128, 0x3C);
    ASSERT_EQ(cudaMemcpyAsync(arena->base(), written.data(), written.size(), cudaMemcpyHostToDevice, stream.getStream()),
              cudaSuccess);
    std::vector<uint8_t> read(written.size());
    ASSERT_EQ(cudaMemcpyAsync(read.data(), arena->base(), read.size(), cudaMemcpyDeviceToHost, stream.getStream()),
              cudaSuccess);
    stream.synchronize();
    EXPECT_EQ(read, written);
}

TEST(PlanTemporaryArena, PlansOnOneStreamShareTheirTemporariesAndStayCorrect) {
    if (!haveVirtualMemoryDevice())
        GTEST_SKIP() << "A CUDA device with virtual memory management is required.";
    const uint64_t page = gpuTailPageGranularity(0);
    Stream stream(0);
    const std::vector<float> x1 = integerValues(kRows * kInner, 1);
    const std::vector<float> x2 = integerValues(kRows * kInner, 4);
    const std::vector<float> w = integerValues(kInner * kColumns, 2);
    Tensor x1Gpu = gpuTensor({kRows, kInner}, x1, stream);
    Tensor x2Gpu = gpuTensor({kRows, kInner}, x2, stream);
    Tensor wGpu = gpuTensor({kInner, kColumns}, w, stream);

    FusedEquation equation = temporaryThenMatmulEquation();
    std::optional<StampedExecutionPlan> plan1;
    std::optional<StampedExecutionPlan> plan2;
    {
        ScopedPlanTemporaries temporaries;
        plan1.emplace(equation.stamp({{"x", x1Gpu}, {"w", wGpu}}, stream));
    }
    {
        ScopedPlanTemporaries temporaries;
        plan2.emplace(equation.stamp({{"x", x2Gpu}, {"w", wGpu}}, stream));
    }
    ASSERT_TRUE(plan1->usesStreamPlanTemporaries());
    ASSERT_TRUE(plan2->usesStreamPlanTemporaries());
    std::shared_ptr<PlanTemporaryArena> arena = PlanTemporaryArena::forStream(stream);
    // Both plans' 1 MiB temporaries start at the arena's start: one page, not two.
    EXPECT_EQ(arena->mappedBytes(), page);
    EXPECT_FALSE(arena->contains(plan1->output("y").getMemPtr<void>()));
    EXPECT_FALSE(arena->contains(plan2->output("y").getMemPtr<void>()));

    const std::vector<float> expected1 = expectedY(x1, w);
    const std::vector<float> expected2 = expectedY(x2, w);
    for (int pass = 0; pass < 2; ++pass) {
        plan1->run();
        plan2->run();
        EXPECT_EQ(hostValues(plan1->output("y"), stream), expected1) << "pass " << pass;
        EXPECT_EQ(hostValues(plan2->output("y"), stream), expected2) << "pass " << pass;
    }

    // Stamped in one scope, the two plans pack one after the other.
    std::optional<StampedExecutionPlan> plan3;
    std::optional<StampedExecutionPlan> plan4;
    Stream packedStream(0);
    {
        ScopedPlanTemporaries temporaries;
        plan3.emplace(equation.stamp({{"x", x1Gpu}, {"w", wGpu}}, packedStream));
        plan4.emplace(equation.stamp({{"x", x2Gpu}, {"w", wGpu}}, packedStream));
    }
    EXPECT_EQ(PlanTemporaryArena::forStream(packedStream)->mappedBytes(), 2 * page);
    plan3->run();
    plan4->run();
    EXPECT_EQ(hostValues(plan3->output("y"), packedStream), expected1);
    EXPECT_EQ(hostValues(plan4->output("y"), packedStream), expected2);
}

// Where kernels are fused, a temporary is written over an input that the plan may write over, if one stage alone reads that.
TEST(PlanTemporaryArena, ATemporaryIsWrittenOverAnInputThatNothingElseReads) {
    if (!haveVirtualMemoryDevice())
        GTEST_SKIP() << "A CUDA device with virtual memory management is required.";
    Stream stream(0);
    const std::vector<float> x = integerValues(kRows * kInner, 1), w = integerValues(kInner * kColumns, 2);
    std::vector<float> temporary = x;
    for (float& value : temporary) value = value * value + value;
    Tensor wGpu = gpuTensor({kInner, kColumns}, w, stream);
    const auto xIn = [] { return Expression::input("x", DataType::FP32, DataType::FP32); };
    const auto times = [](const Expression& left) { return Expression::matmul(left, Expression::input("w", DataType::FP32, DataType::FP32), false, false, DataType::FP32, DataType::FP32); };
    struct Case {
        const char* name;
        bool told, fusing, read_twice;
    };
    for (const Case& c : {Case{"told", true, true, false}, Case{"not told", false, true, false}, Case{"without fusing", true, false, false}, Case{"another stage reads it", true, true, true}}) {
        SCOPED_TRACE(c.name);
        std::vector<std::pair<std::string, Expression>> outputs = {{"y", times(xIn() * xIn() + xIn())}};
        if (c.read_twice) outputs.emplace_back("z", times(xIn()));
        FusedEquation equation = FusedEquation::compile(Expression::outputs(outputs).physicalOutputs(), 0);
        Tensor xGpu = gpuTensor({kRows, kInner}, x, stream);
        std::optional<StampedExecutionPlan> plan;
        {
            const ScopedKernelFusion fusing(c.fusing);
            ScopedPlanTemporaries temporaries;
            if (c.told) temporaries.mayWriteOver(xGpu.getTensorId());
            plan.emplace(equation.stamp({{"x", xGpu}, {"w", wGpu}}, stream));
        }
        const bool over = c.told && c.fusing && !c.read_twice;
        EXPECT_EQ(plan->usesStreamPlanTemporaries(), !over);
        plan->run();
        EXPECT_EQ(hostValues(plan->output("y"), stream), expectedY(x, w));
        EXPECT_EQ(hostValues(xGpu, stream), over ? temporary : x);
    }
}

TEST(PlanTemporaryArena, APlanWithArenaTemporariesRunsOnlyOnItsStream) {
    if (!haveVirtualMemoryDevice())
        GTEST_SKIP() << "A CUDA device with virtual memory management is required.";
    Stream stream(0);
    Stream other(0);
    Tensor x = gpuTensor({kRows, kInner}, integerValues(kRows * kInner, 1), stream);
    Tensor w = gpuTensor({kInner, kColumns}, integerValues(kInner * kColumns, 2), stream);
    FusedEquation equation = temporaryThenMatmulEquation();

    std::optional<StampedExecutionPlan> pooled;
    {
        ScopedPlanTemporaries temporaries;
        pooled.emplace(equation.stamp({{"x", x}, {"w", w}}, stream));
    }
    ASSERT_TRUE(pooled->usesStreamPlanTemporaries());
    EXPECT_THROW(pooled->runOn(other), std::runtime_error);
    pooled->runOn(stream);
    stream.synchronize();

    // Outside a scope a plan keeps private temporaries and may run anywhere.
    StampedExecutionPlan privatePlan = equation.stamp({{"x", x}, {"w", w}}, stream);
    EXPECT_FALSE(privatePlan.usesStreamPlanTemporaries());
    privatePlan.runOn(other);
    other.synchronize();
    EXPECT_EQ(hostValues(privatePlan.output("y"), other), hostValues(pooled->output("y"), stream));
}
