// A reduction and what makes its input as one kernel (StampedExecutionPlan::fuseReductions and fusionWithSumOf,
// FusableKRSum.h): what the kernel's text holds, which stages of a plan it is made of, and, on a device, that it gives what the
// two kernels give.

#include "DeepLearning/Implementation/Layers/Loss/LossGradientExpression.h"
#include "DeepLearning/Implementation/Layers/Metrics/ReductionMetrics.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledEquation.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusableKernels.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/KernelStitcher.h"
#include "Utilities/Expression/PlanFusion.h"
#include "Utilities/Expression/StageFusion.h"
#include "Utilities/TensorOperations/Reduction/KR/FusableKRSum.h"
#include "Utilities/TensorOperations/Reduction/Reducer.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;
using KernelStitcher::KernelSource;
using KernelStitcher::PortAccess;
using KernelStitcher::StitchedKernel;
namespace KR = ThorImplementation::ReductionInternal::KR;
namespace Metrics = ThorImplementation::ReductionMetricDetail;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                        \
    do {                                                                                                             \
        int cuda_device_count_for_test = 0;                                                                          \
        if (cudaGetDeviceCount(&cuda_device_count_for_test) != cudaSuccess || cuda_device_count_for_test <= 0) {     \
            GTEST_SKIP() << "A CUDA device is required for a fused reduction's launch.";                             \
        }                                                                                                            \
    } while (false)

constexpr DataType kDTypes[] = {DataType::FP32, DataType::BF16, DataType::FP16, DataType::FP8_E4M3, DataType::FP8_E5M2};

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

Expression input(const std::string& name) { return Expression::input(name, DataType::FP32, DataType::FP32); }

// (a - b)^2 v on [rows, columns], v a value a row, into `raw`.
KernelSource squaredDifference(DataType operands, DataType raw, uint64_t rows, uint64_t columns) {
    const Expression difference = input("a") - input("b");
    const uint64_t elements = rows * columns;
    return fusablePointwise("loss", Expression::outputs({{"raw", difference * difference * input("v")}}).physicalOutputs(),
                            {{"a", {"a", operands, elements}}, {"b", {"b", operands, elements}}, {"v", {"v", DataType::FP32, rows, KernelStitcher::indexMapOf({{rows, 1}, {columns, 0}})}}}, {{"raw", {"raw", raw, elements}}})
        .source;
}

// One row of all elements, in chunks (a Split) of `chunk` elements.
KR::KRSegmentShape splitOf(uint64_t elements, uint64_t chunk, uint64_t element_bytes) {
    KR::KRSegmentShape shape;
    shape.rows = 1;
    shape.row_bytes = elements * element_bytes;
    shape.chunk_bytes = chunk * element_bytes;
    shape.group_lanes = KR::KR_THREADS;
    return shape;
}

bool takes(const StitchedKernel& kernel, const std::string& tensor) {
    for (const StitchedKernel::Argument& argument : kernel.arguments)
        if (!argument.is_scalar && argument.name == tensor) return true;
    return false;
}

float valueOf(uint64_t i) { return static_cast<float>(static_cast<int>((i * 2654435761ULL >> 7) % 2001) - 900) / 997.0f; }

Tensor filled(DataType dtype, const std::vector<uint64_t>& dims, uint64_t seed, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtype, dims));
    for (uint64_t i = 0; i < cpu.getTotalNumElements(); ++i) {
        const float value = valueOf(seed * 7919 + i);
        if (dtype == DataType::FP32) cpu.getMemPtr<float>()[i] = value;
        if (dtype == DataType::BF16) cpu.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(value);
        if (dtype == DataType::FP16) cpu.getMemPtr<__half>()[i] = __float2half(value);
        if (dtype == DataType::FP8_E4M3) cpu.getMemPtr<__nv_fp8_e4m3>()[i] = __nv_fp8_e4m3(value);
        if (dtype == DataType::FP8_E5M2) cpu.getMemPtr<__nv_fp8_e5m2>()[i] = __nv_fp8_e5m2(value);
    }
    Tensor gpu(gpuPlacement, TensorDescriptor(dtype, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

// 1 for the valid examples, which are not all of them.
Tensor validity(std::vector<uint64_t> dims, Stream& stream) {
    for (size_t axis = 1; axis < dims.size(); ++axis) dims[axis] = 1;
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
    for (uint64_t i = 0; i < dims.front(); ++i) cpu.getMemPtr<float>()[i] = i < (3 * dims.front() + 3) / 4 ? 1.0f : 0.0f;
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> valuesOf(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    return {cpu.getMemPtr<float>(), cpu.getMemPtr<float>() + cpu.getTotalNumElements()};
}

std::vector<uint8_t> bytesOf(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    // By void: a typed pointer has to be of the tensor's dtype.
    const uint8_t* const bytes = static_cast<const uint8_t*>(cpu.getMemPtr<void>());
    return {bytes, bytes + cpu.getArraySizeInBytes()};
}

// The expression's plan as it is and with its reductions fused: as many as `fused`, and the same values but for the order
// of a sum and the rounding of what is added up. `with_reader` of them are one with what reads them too; nullopt where that
// depends on the shape the reducer has chosen.
void expectFusedGivesTheSame(const Outputs& outputs, const std::unordered_map<std::string, Tensor>& inputs, size_t fused, double tolerance, Stream& stream, std::optional<size_t> with_reader = 0) {
    const FusedEquation equation = FusedEquation::compile(outputs.physicalOutputs(), 0);
    const StampedExecutionPlan plain = equation.stamp(inputs, stream);
    const ScopedKernelFusion keeps_offers(true);
    StampedExecutionPlan plan = equation.stamp(inputs, stream);
    ASSERT_EQ(plan.fuseReductions({}), fused);
    if (with_reader.has_value()) {
        EXPECT_EQ(plan.reductionsFusedWithTheirReader(), *with_reader);
    }
    for (int run = 0; run < 2; ++run) {
        plain.runOn(stream);
        plan.runOn(stream);
        for (const std::string& name : plan.outputNames()) {
            const std::vector<float> want = valuesOf(plain.output(name), stream), got = valuesOf(plan.output(name), stream);
            ASSERT_EQ(want.size(), got.size());
            for (size_t i = 0; i < want.size(); ++i) ASSERT_NEAR(got[i], want[i], tolerance * std::max(1.0, std::abs(static_cast<double>(want[i])))) << name << "[" << i << "]";
        }
    }
}

}  // namespace

TEST(ReductionFusion, AnInputOfOneValueARowIsReadByItsRow) {
    const PhysicalOutputs outputs = Expression::outputs({{"y", input("a") * input("v")}}).physicalOutputs();
    const auto payload = std::make_shared<CompiledEquation>();
    std::vector<uint32_t> ids;
    for (const NamedInput& of : outputs.expr->inputs) ids.push_back(of.slot);
    const CompiledExecutionStage stage(*outputs.expr, payload, ids, {{.name = "y", .local_node_idx = outputs.outputs.front().node_idx, .value_id = 2}});
    const auto fusionOf = [&](const std::vector<uint64_t>& dims, const std::vector<uint64_t>& of_v) {
        std::vector<StageFusionTensor> inputs;
        for (const NamedInput& of : outputs.expr->inputs) inputs.push_back({of.name, DataType::FP32, of.name == "v" ? of_v : dims});
        return payload->stageFusion(stage, inputs, {{"y", DataType::FP32, dims}});
    };
    const auto accessOfV = [](const StageFusion& fusion) {
        for (const KernelStitcher::KernelPort& port : fusion.kernels.at(0).source.inputs)
            if (port.tensor == "v") return port.access;
        return PortAccess::Other;
    };
    for (const auto& [dims, of_v] : std::vector<std::pair<std::vector<uint64_t>, std::vector<uint64_t>>>{{{32, 8}, {32, 1}}, {{8, 8}, {8, 1}}, {{4, 6, 8}, {4, 1, 1}}, {{4, 6, 8}, {4, 6, 1}}, {{1, 8}, {1, 1}}}) {
        const StageFusion fusion = fusionOf(dims, of_v);
        ASSERT_TRUE(fusion.fusable()) << fusion.why_not;
        EXPECT_EQ(accessOfV(fusion), PortAccess::Mapped);
        const StitchedKernel kernel = KernelStitcher::stitch({fusion.kernels[0].source}, {"y"});
        EXPECT_NE(kernel.source.find(dims.front() == 1 ? "[0u]" : "static_cast<unsigned int>(at) / "), std::string::npos) << kernel.source;
    }
    EXPECT_EQ(accessOfV(fusionOf({32, 8}, {1, 8})), PortAccess::Channel);
    EXPECT_EQ(accessOfV(fusionOf({32, 1}, {32, 1})), PortAccess::Elementwise);
    EXPECT_EQ(accessOfV(fusionOf({4, 6, 8}, {1, 6, 1})), PortAccess::Mapped);
    // Rows of an odd number of elements: a slot of one, for it may not cross them.
    EXPECT_EQ(KernelStitcher::stitch({fusionOf({32, 7}, {32, 1}).kernels.at(0).source}, {"y"}).elements_per_slot, 1u);
}

TEST(ReductionFusion, ASumTakesWhatMakesItsInput) {
    const uint64_t rows = 64, columns = 768, elements = rows * columns;
    for (const auto& [operands, raw, slot] : std::vector<std::tuple<DataType, DataType, uint32_t>>{
             {DataType::FP32, DataType::FP32, 1}, {DataType::BF16, DataType::BF16, 2}, {DataType::BF16, DataType::FP32, 2}, {DataType::FP32, DataType::BF16, 1},
             {DataType::FP8_E4M3, DataType::FP8_E4M3, 4}, {DataType::FP8_E5M2, DataType::FP32, 4}}) {
        const KernelSource values = squaredDifference(operands, raw, rows, columns);
        const uint64_t bytes = raw == DataType::FP32 ? 4 : raw == DataType::BF16 ? 2 : 1;
        const FusableKernel sum = KR::fusableKRSum(splitOf(elements, 4096, bytes), raw, "raw", "partials", 1.0f);
        ASSERT_EQ(KernelStitcher::whyNotFused({values}, sum.source), "");
        const StitchedKernel kernel = KernelStitcher::stitch({values, sum.source}, {});
        EXPECT_EQ(kernel.owner, 1);
        EXPECT_EQ(kernel.elements_per_slot, slot);
        EXPECT_NE(kernel.source.find("#define THOR_STITCH_SLOT " + std::to_string(slot) + "\n"), std::string::npos);
        // The values are no tensor, and are added as made, in FP32. The validity is read by its row.
        EXPECT_FALSE(takes(kernel, "raw"));
        for (const char* const tensor : {"a", "b", "v", "partials"}) EXPECT_TRUE(takes(kernel, tensor)) << tensor;
        EXPECT_EQ(kernel.source.find("toBf16"), std::string::npos);
        EXPECT_EQ(kernel.source.find("toE5m2"), std::string::npos);
        EXPECT_EQ(kernel.source.find("toE4m3"), std::string::npos);
        EXPECT_NE(kernel.source.find("/ 768u"), std::string::npos);
        EXPECT_EQ(kernel.source.find("@stitch"), std::string::npos);
        // Where the network rounds FP8 between fused kernels, they are rounded to raw's dtype where that is FP8, as it would
        // hold them.
        {
            const KernelStitcher::ScopedFp8RoundedBetweenKernels rounded(true);
            const StitchedKernel as_stored = KernelStitcher::stitch({values, sum.source}, {});
            EXPECT_EQ(as_stored.source.find("toBf16"), std::string::npos);
            EXPECT_EQ(as_stored.source.find("toE4m3") != std::string::npos, raw == DataType::FP8_E4M3);
        }
        // Where they are read elsewhere too, they are.
        EXPECT_TRUE(takes(KernelStitcher::stitch({values, sum.source}, {"raw"}), "raw"));
    }
}

// The shapes a selected sum may be fused at, on 170 multiprocessors (32 blocks each at the most: 5440).
TEST(ReductionFusion, AFusedSumIsOfferedShapesOfMoreBlocks) {
    namespace KR = ReductionInternal::KR;
    const auto shape = [](uint64_t rows, uint64_t row_bytes, uint64_t chunk_bytes, uint32_t lanes) {
        KR::KRSegmentShape s;
        s.rows = rows;
        s.row_bytes = row_bytes;
        s.chunk_bytes = chunk_bytes;
        s.group_lanes = lanes;
        return s;
    };
    const auto blocks = [](const std::vector<KR::KRSegmentShape>& shapes) {
        std::vector<uint64_t> of;
        for (const KR::KRSegmentShape& s : shapes) of.push_back(KR::fusableKRSumBlocks(s));
        return of;
    };
    // BCE's batch sum at 4096 x 4096: 64 MiB of FP32 in 128 KiB chunks. Halved three times.
    EXPECT_EQ(blocks(KR::fusedKRSumShapes(shape(1, 64ull << 20, 128 << 10, 256), 170)), (std::vector<uint64_t>{512, 1024, 2048, 4096}));
    // MSE's: 32 MiB of BF16 in 8 KiB chunks. 8192 chunks would be more than 5440.
    EXPECT_EQ(blocks(KR::fusedKRSumShapes(shape(1, 32ull << 20, 8 << 10, 256), 170)), (std::vector<uint64_t>{4096}));
    // Chunks no smaller than 4 KiB.
    EXPECT_EQ(blocks(KR::fusedKRSumShapes(shape(1, 1ull << 20, 8 << 10, 256), 170)), (std::vector<uint64_t>{128, 256}));
    // 4096 rows of 16 KiB, 8 lanes a row, where the reducer times a Block first (krBlockFirst): the Block alone, untimed.
    const std::vector<KR::KRSegmentShape> group = KR::fusedKRSumShapes(shape(4096, 16 << 10, 16 << 10, 8), 170);
    EXPECT_EQ(blocks(group), (std::vector<uint64_t>{4096}));
    EXPECT_EQ(group.front().family(), KR::KRFamily::Block);
    // 32 lanes a row (what the reducer chooses for BCE's rows in some processes, a Block in others): the Block.
    const std::vector<KR::KRSegmentShape> warp = KR::fusedKRSumShapes(shape(4096, 16 << 10, 16 << 10, 32), 170);
    EXPECT_EQ(blocks(warp), (std::vector<uint64_t>{4096}));
    EXPECT_EQ(warp.front().family(), KR::KRFamily::Block);
    // Rows of 256 bytes are too short for a Block: lanes only.
    const std::vector<KR::KRSegmentShape> short_rows = KR::fusedKRSumShapes(shape(4096, 256, 256, 4), 170);
    EXPECT_EQ(blocks(short_rows), (std::vector<uint64_t>{64, 128, 256, 512}));
    for (const KR::KRSegmentShape& s : short_rows) EXPECT_EQ(s.family(), KR::KRFamily::Group);
    // 8192 rows of 32 KiB at 16 lanes (the rows at 8192 x 8192 in some processes): the Block the reducer chooses in the
    // others, though that is more than 32 blocks a multiprocessor.
    const std::vector<KR::KRSegmentShape> more_rows = KR::fusedKRSumShapes(shape(8192, 32 << 10, 32 << 10, 16), 170);
    EXPECT_EQ(blocks(more_rows), (std::vector<uint64_t>{8192}));
    EXPECT_EQ(more_rows.front().family(), KR::KRFamily::Block);
    // A million rows: the Block too.
    EXPECT_EQ(blocks(KR::fusedKRSumShapes(shape(1 << 20, 16 << 10, 16 << 10, 8), 170)), (std::vector<uint64_t>{1048576}));
    // Where the reducer times no Block first (krBlockFirst), lanes doubled: rows under 2 KiB; none more for rows of 64 KiB or
    // more at 32 lanes, nor for fewer rows than multiprocessors.
    EXPECT_EQ(blocks(KR::fusedKRSumShapes(shape(4096, 1024, 1024, 16), 170)), (std::vector<uint64_t>{256, 512}));
    EXPECT_EQ(KR::fusedKRSumShapes(shape(4096, 128 << 10, 128 << 10, 32), 170).size(), 1u);
    EXPECT_EQ(KR::fusedKRSumShapes(shape(100, 16 << 10, 16 << 10, 32), 170).size(), 1u);
    // A Block has none to be offered.
    EXPECT_EQ(KR::fusedKRSumShapes(shape(4096, 16 << 10, 16 << 10, 256), 170).size(), 1u);
    // Every one stays its family's target.
    for (const KR::KRSegmentShape& s : group) EXPECT_FALSE(s.staged());
}

TEST(ReductionFusion, ASlotCrossesNoRow) {
    const uint64_t rows = 64, columns = 129;
    const FusableKernel sum = KR::fusableKRSum(splitOf(rows * columns, 4096, 2), DataType::BF16, "raw", "partials", 1.0f);
    EXPECT_EQ(KernelStitcher::stitch({squaredDifference(DataType::BF16, DataType::BF16, rows, columns), sum.source}, {}).elements_per_slot, 1u);
}

// A slot of 4 elements, or 2 where the rows are not whole ones of 4: one conversion out of FP8 for two elements, and one into it.
TEST(ReductionFusion, Fp8IsConvertedTwoAtATime) {
    for (const auto& [dtype, pair] : std::vector<std::pair<DataType, std::string>>{{DataType::FP8_E4M3, "E4m3"}, {DataType::FP8_E5M2, "E5m2"}})
        for (const auto& [columns, slot] : std::vector<std::pair<uint64_t, uint32_t>>{{768, 4}, {1026, 2}, {129, 1}}) {
            const uint64_t rows = 64, elements = rows * columns;
            const Expression difference = input("a") - input("b");
            const KernelSource loss = fusablePointwise("loss", Expression::outputs({{"raw", difference * difference}, {"g", difference + difference}}).physicalOutputs(),
                                                       {{"a", {"a", dtype, elements}}, {"b", {"b", dtype, elements}}},
                                                       {{"raw", {"raw", DataType::FP32, elements}}, {"g", {"g", dtype, elements}}})
                                          .source;
            KR::KRSegmentShape shape;
            shape.rows = rows;
            shape.row_bytes = shape.chunk_bytes = columns * 4;
            shape.group_lanes = 32;
            const FusableKernel sum = KR::fusableKRSum(shape, DataType::FP32, "raw", "sums", 1.0f);
            const StitchedKernel kernel = KernelStitcher::stitch({loss, sum.source}, {});
            EXPECT_EQ(kernel.elements_per_slot, slot);
            EXPECT_TRUE(takes(kernel, "g"));
            const auto times = [&](const std::string& text) {
                size_t count = 0;
                for (size_t at = kernel.source.find(text); at != std::string::npos; at = kernel.source.find(text, at + 1)) ++count;
                return count;
            };
            EXPECT_EQ(times("static_cast<float2>"), 2u * (slot / 2));
            EXPECT_EQ(times("to" + pair + "x2("), slot / 2);
            EXPECT_EQ(times("to" + pair + "("), slot == 1 ? 1u : 0u);
        }
}

// (s / n) w + c on [rows], n a value, w of either dtype and c a value a channel of three, into y: what may read the sums.
KernelSource readerOfTheSums(uint64_t rows, DataType weights) {
    return fusablePointwise("mean", Expression::outputs({{"y", input("s") / input("n") * input("w") + input("c")}}).physicalOutputs(),
                            {{"s", {"s", DataType::FP32, rows}}, {"n", {"n", DataType::FP32, 1, KernelStitcher::IndexMap{}}}, {"w", {"w", weights, rows}}, {"c", {"c", DataType::FP32, 3}}},
                            {{"y", {"y", weights, rows}}}, /*channels=*/3)
        .source;
}

// What reads a row's sum runs where it is stored, an element at a time, whatever a slot of the input is; its operands are
// loaded where the row begins, by the thread that stores.
TEST(ReductionFusion, ASumTakesWhatReadsIt) {
    const uint64_t rows = 96, columns = 768;
    const auto places = [](const std::string& text, const std::string& what) {
        std::vector<size_t> at;
        for (size_t next = text.find(what); next != std::string::npos; next = text.find(what, next + 1)) at.push_back(next);
        return at;
    };
    for (const uint32_t lanes : {32U, KR::KR_THREADS})
        for (const auto& [dtype, slot] : std::vector<std::pair<DataType, uint32_t>>{{DataType::FP32, 1}, {DataType::BF16, 2}, {DataType::FP8_E4M3, 4}}) {
            SCOPED_TRACE(std::to_string(lanes) + " lanes, " + TensorDescriptor::getElementTypeName(dtype));
            KR::KRSegmentShape shape;
            shape.rows = rows;
            shape.row_bytes = shape.chunk_bytes = columns * 4;
            shape.group_lanes = lanes;
            const KernelSource values = squaredDifference(dtype, DataType::FP32, rows, columns), reader = readerOfTheSums(rows, dtype);
            const FusableKernel sum = KR::fusableKRSum(shape, DataType::FP32, "raw", "s", 0.5f);
            ASSERT_EQ(KernelStitcher::whyNotFused({values, sum.source}, reader), "");
            ASSERT_EQ(KernelStitcher::whyNotFused({sum.source}, reader), "");
            const StitchedKernel kernel = KernelStitcher::stitch({values, sum.source, reader}, {});
            EXPECT_EQ(kernel.owner, 1);
            EXPECT_EQ(kernel.elements_per_slot, slot);
            EXPECT_EQ(kernel.elements, rows);
            EXPECT_EQ(kernel.channels, 3u);
            EXPECT_NE(kernel.source.find("#define THOR_STITCH_SLOT " + std::to_string(slot) + "\n"), std::string::npos);
            // Neither the values nor the sums are tensors.
            for (const char* const tensor : {"raw", "s"}) EXPECT_FALSE(takes(kernel, tensor)) << tensor;
            for (const char* const tensor : {"a", "b", "v", "n", "w", "c", "y"}) EXPECT_TRUE(takes(kernel, tensor)) << tensor;
            EXPECT_EQ(kernel.source.find("fp8KRStoreValue<FixedOp>(output"), std::string::npos);
            for (const StitchedKernel::Argument& argument : kernel.arguments) {
                if (argument.name == "w" || argument.name == "y") {  // an element, not a packet
                    EXPECT_EQ(argument.elements, rows);
                    EXPECT_EQ(argument.alignment_bytes, dtype == DataType::FP32 ? 4u : dtype == DataType::BF16 ? 2u : 1u);
                }
            }
            // One value of a row, under the condition the row is stored under; the operands before the row's loop.
            const std::string first = lanes == KR::KR_THREADS ? "if (threadIdx.x == 0) " : "if (lane == 0 && row < rows) ";
            EXPECT_EQ(places(kernel.source, "float fused2_out0_0;").size(), 1u);
            EXPECT_EQ(places(kernel.source, "float fused2_out0_1;").size(), 0u);
            const std::vector<size_t> loads = places(kernel.source, first + "fused2_");
            EXPECT_EQ(loads.size(), 3u) << kernel.source;  // n, w and c
            ASSERT_EQ(places(kernel.source, "word += ").size(), 1u);
            for (const size_t at : loads) EXPECT_LT(at, places(kernel.source, "word += ").front());
            EXPECT_EQ(kernel.source.find("@stitch"), std::string::npos);
            // Where the sums are read elsewhere too, they are stored.
            EXPECT_NE(KernelStitcher::stitch({values, sum.source, reader}, {"s"}).source.find("fp8KRStoreValue<FixedOp>(output"), std::string::npos);
        }
}

// Of a Split it is the finishing kernel that stores the rows' sums, and takes what reads them; its partials are nothing's but its.
TEST(ReductionFusion, ASplitsFinishTakesWhatReadsTheSum) {
    const uint64_t rows = 3, elements = 1 << 16;
    KR::KRSegmentShape shape = splitOf(elements, 4096, 4);
    shape.rows = rows;
    const KernelSource values = squaredDifference(DataType::BF16, DataType::FP32, rows, elements), reader = readerOfTheSums(rows, DataType::FP32);
    const FusableKernel sum = KR::fusableKRSum(shape, DataType::FP32, "raw", "partials", 1.0f), finish = KR::fusableKRFinish(shape, "partials", "s", 0.5f);
    EXPECT_NE(KernelStitcher::whyNotFused({values, sum.source}, finish.source), "");
    const KernelStitcher::Groups groups = KernelStitcher::groupSequence({values, sum.source, finish.source, reader}, KernelStitcher::Grouping::Fused);
    EXPECT_EQ(groups, (KernelStitcher::Groups{{0, 1}, {2, 3}}));
    const StitchedKernel kernel = KernelStitcher::stitch({finish.source, reader}, {});
    EXPECT_EQ(kernel.owner, 0);
    EXPECT_FALSE(takes(kernel, "s"));
    for (const char* const tensor : {"partials", "n", "w", "c", "y"}) EXPECT_TRUE(takes(kernel, tensor)) << tensor;
    // By itself it is the text that nvcc compiles, less its annotations, and is launched over the same rows and chunks.
    EXPECT_NE(KernelStitcher::stitch({finish.source}, {}).source.find("fp8KRStoreValue<FixedOp>(output, output_dtype, row, row_total"), std::string::npos);
    const FusableLaunch launch = finish.launch(DirectConv1dKernel{});
    EXPECT_EQ(launch.blocks, rows);
    ASSERT_EQ(launch.scalars.size(), 6u);
    EXPECT_EQ(std::get<unsigned long long>(launch.scalars[0]), rows);
    EXPECT_EQ(std::get<unsigned long long>(launch.scalars[1]), elements / 4096);
    EXPECT_EQ(std::get<float>(launch.scalars[5]), 0.5f);
    KR::KRSegmentShape block = shape;
    block.chunk_bytes = block.row_bytes;
    EXPECT_THROW((void)KR::fusableKRFinish(block, "partials", "s", 1.0f), std::invalid_argument);
}

// The kernels before a sum have the input's channels, and those after it the output's.
TEST(ReductionFusion, EachSideOfASumHasItsChannels) {
    const uint64_t rows = 96, columns = 768;
    const KernelSource values = fusablePointwise("scaled", Expression::outputs({{"raw", input("a") * input("g")}}).physicalOutputs(),
                                                 {{"a", {"a", DataType::BF16, rows * columns}}, {"g", {"g", DataType::BF16, columns}}}, {{"raw", {"raw", DataType::FP32, rows * columns}}}, /*channels=*/columns)
                                    .source;
    KR::KRSegmentShape shape;
    shape.rows = rows;
    shape.row_bytes = shape.chunk_bytes = columns * 4;
    shape.group_lanes = 32;
    const FusableKernel sum = KR::fusableKRSum(shape, DataType::FP32, "raw", "s", 1.0f);
    const StitchedKernel kernel = KernelStitcher::stitch({values, sum.source, readerOfTheSums(rows, DataType::FP32)}, {});
    EXPECT_NE(kernel.source.find("(w) % 768ull"), std::string::npos) << kernel.source;
    EXPECT_NE(kernel.source.find("(row) % 3ull"), std::string::npos) << kernel.source;
    EXPECT_EQ(kernel.elements_per_slot, 2u);  // the channels of the output do not narrow the input's slot
}

TEST(ReductionFusion, ANarrowSumIsNotRunByItself) {
    const FusableKernel fp8 = KR::fusableKRSum(splitOf(8192, 4096, 1), DataType::FP8_E4M3, "raw", "partials", 1.0f);
    EXPECT_THROW((void)KernelStitcher::stitch({fp8.source}, {}), std::invalid_argument);
    const FusableKernel bf16 = KR::fusableKRSum(splitOf(8192, 4096, 2), DataType::BF16, "raw", "partials", 1.0f);
    EXPECT_THROW((void)KernelStitcher::stitch({bf16.source}, {}), std::invalid_argument);
    const FusableKernel fp32 = KR::fusableKRSum(splitOf(8192, 4096, 4), DataType::FP32, "raw", "partials", 1.0f);
    EXPECT_NE(KernelStitcher::stitch({fp32.source}, {}).source.find("__ldg(words + w)"), std::string::npos);
    EXPECT_NE(KR::whyNoFusableKRSum(splitOf(8192, 4096, 1), DataType::UINT8), "");
}

TEST(ReductionFusion, MetricsAreWhatTheirStagesGive) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    for (const std::vector<uint64_t>& dims : std::vector<std::vector<uint64_t>>{{4096, 1024}, {33, 129}, {64, 3, 16}, {256, 1}, {1, 4096}}) {
        const std::vector<uint64_t> axes = Metrics::allAxes(dims.size()), squeezed = Metrics::squeezeAllButOneAxis(dims.size());
        const Tensor valid = validity(dims, stream);
        const Expression v = input("v");
        for (const DataType dtype : kDTypes) {
            SCOPED_TRACE(std::to_string(dims[0]) + " x " + std::to_string(dims[1]) + " " + TensorDescriptor::getElementTypeName(dtype));
            const Tensor a = filled(dtype, dims, 1, stream), b = filled(dtype, dims, 2, stream);
            const Expression values = Expression::input("a", DataType::FP32, dtype);
            // A mean's division reads the sum, and that of the valid values, which runs beside it: it is fused with a Split's
            // finishing kernel, as the largest of these are, and not with a sum of one kernel.
            const std::optional<size_t> with_division = dims[0] * dims[1] >= (uint64_t{1} << 22) ? std::optional<size_t>(1) : std::nullopt;
            for (const ExprOp op : {ExprOp::REDUCE_AVG, ExprOp::REDUCE_SUM})
                expectFusedGivesTheSame(Expression::outputs({{"metric", Metrics::reduceValidValues(values, v, op, dtype, dims, axes, squeezed)}}), {{"a", a}, {"v", valid}}, 1, 1e-4, stream,
                                        op == ExprOp::REDUCE_AVG ? with_division : std::optional<size_t>(0));
            const Expression difference = input("a") - input("b");
            const Expression loss = (difference * difference * v).reduce_sum(axes, squeezed, DataType::FP32) / v.reduce_sum(axes, squeezed, DataType::FP32);
            expectFusedGivesTheSame(Expression::outputs({{"loss", loss}}), {{"a", a}, {"b", b}, {"v", valid}}, 1, 1e-4, stream, with_division);
        }
    }
}

TEST(ReductionFusion, RowsSumsAreWhatTheirStagesGive) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const Expression difference = input("a") - input("b");
    // Rows from a few lanes' to many chunks'.
    for (const std::vector<uint64_t>& dims : std::vector<std::vector<uint64_t>>{{4096, 64}, {2048, 1000}, {300, 4096}, {512, 16384}, {3, 1048576}})
        for (const DataType dtype : kDTypes) {
            SCOPED_TRACE(std::to_string(dims[0]) + " x " + std::to_string(dims[1]) + " " + TensorDescriptor::getElementTypeName(dtype));
            expectFusedGivesTheSame(Expression::outputs({{"loss", (difference * difference).reduce_sum({1}, {}, DataType::FP32)}}),
                                    {{"a", filled(dtype, dims, 1, stream)}, {"b", filled(dtype, dims, 2, stream)}}, 1, 1e-4, stream);
            // What reads the rows' sums, a weight a row and one value for all: in the sum's kernel, or a Split's finishing one.
            const Expression sums = (difference * difference).reduce_sum({1}, {}, DataType::FP32);
            expectFusedGivesTheSame(Expression::outputs({{"weighted", sums * input("w") + input("w")}}),
                                    {{"a", filled(dtype, dims, 1, stream)}, {"b", filled(dtype, dims, 2, stream)}, {"w", filled(DataType::FP32, {dims[0], 1}, 3, stream)}}, 1, 1e-4, stream,
                                    /*with_reader=*/1);
        }
}

TEST(ReductionFusion, WhatIsReadElsewhereOrHasOptedOutIsNotFused) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<uint64_t> dims = {256, 512};
    const std::unordered_map<std::string, Tensor> inputs = {{"a", filled(DataType::FP32, dims, 1, stream)}, {"b", filled(DataType::FP32, dims, 2, stream)}};
    const Expression difference = input("a") - input("b"), values = difference * difference, sum = values.reduce_sum({0, 1}, {0}, DataType::FP32);
    expectFusedGivesTheSame(Expression::outputs({{"sum", sum}, {"values", values}}), inputs, 0, 0.0, stream);
    // A sum that is the caller's too is stored, and what reads it is by itself.
    expectFusedGivesTheSame(Expression::outputs({{"sum", sum}, {"root", sum.sqrt()}}), inputs, 1, 1e-4, stream);
    expectFusedGivesTheSame(Expression::outputs({{"sum", sum}}).withoutKernelFusion(), inputs, 0, 0.0, stream);
    // No kernel of a mean's division, and none of a maximum, takes its input so.
    expectFusedGivesTheSame(Expression::outputs({{"mean", values.reduce_mean({0, 1}, {0}, DataType::FP32)}}), inputs, 0, 0.0, stream);
    expectFusedGivesTheSame(Expression::outputs({{"max", values.reduce_max({0, 1}, {0}, DataType::FP32)}}), inputs, 0, 0.0, stream);
    // Without the scope the stamp keeps no offers.
    const FusedEquation equation = FusedEquation::compile(Expression::outputs({{"sum", sum}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp(inputs, stream);
    EXPECT_EQ(plan.fuseReductions({}), 0u);
}

// Autodiff seeds a loss's gradient with a tensor of ones, which is one constant at each element.
TEST(ReductionFusion, ATensorOfOneConstantIsReadAsTheConstant) {
    const std::vector<uint64_t> dims = {32, 8};
    const Expression difference = input("a") - input("b");
    const PhysicalOutputs outputs = Expression::outputs({{"y", difference * Expression::fill(3.0, dims)}}).physicalOutputs();
    const auto payload = std::make_shared<CompiledEquation>();
    std::vector<uint32_t> ids;
    std::vector<StageFusionTensor> inputs;
    for (const NamedInput& of : outputs.expr->inputs) {
        ids.push_back(of.slot);
        inputs.push_back({of.name, DataType::FP32, dims});
    }
    const CompiledExecutionStage stage(*outputs.expr, payload, ids, {{.name = "y", .local_node_idx = outputs.outputs.front().node_idx, .value_id = 2}});
    const StageFusion fusion = payload->stageFusion(stage, inputs, {{"y", DataType::FP32, dims}});
    ASSERT_TRUE(fusion.fusable()) << fusion.why_not;
    EXPECT_NE(KernelStitcher::stitch({fusion.kernels.at(0).source}, {"y"}).source.find("3.0f"), std::string::npos);
}

// A loss's plan, with its gradient as in training and without, and the reduction its shaper runs: apart, and with the sum
// made in the loss's kernel, which then leaves the raw loss as it was.
TEST(ReductionFusion, ALossesSumIsMadeAsTheLossIs) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const Expression difference = input("a") - input("b");
    const DynamicExpression loss = DynamicExpression::fromExpressionDefinition(ExpressionDefinition::fromOutputs(
        Expression::outputs({{"loss", (difference * difference).withOutputDType(DataType::FP32)}})));
    const auto stamped = [&](const DynamicExpression& expression, const DynamicExpression::TensorMap& inputs, const DynamicExpression::TensorMap& outputs) {
        return expression.prepare(inputs, outputs, stream).stamp(outputs);
    };
    for (const std::vector<uint64_t>& dims : std::vector<std::vector<uint64_t>>{{4096, 1024}, {8, 131072}, {300, 129}, {256, 1}, {1, 4096}})
        for (const DataType dtype : kDTypes)
            for (const bool gradient : {false, true})
                for (const bool per_example : {false, true}) {
                    if (per_example && dims[1] == 1) continue;  // the raw loss is what is reported
                    SCOPED_TRACE(std::to_string(dims[0]) + " x " + std::to_string(dims[1]) + " " + TensorDescriptor::getElementTypeName(dtype) + (gradient ? ", gradient" : "") +
                                 (per_example ? ", per example" : ""));
                    const DynamicExpression::TensorMap inputs = {{"a", filled(dtype, dims, 1, stream)}, {"b", filled(dtype, dims, 2, stream)}};
                    const DynamicExpression expression =
                        gradient ? autodiffLossAndGradientExpression(loss, {"a"}, {{lossGradientName("a"), dtype}}, "ReductionFusionTest") : loss;
                    const auto outputs = [&]() {
                        DynamicExpression::TensorMap map = {{"loss", Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, dims))}};
                        if (gradient) map.emplace(lossGradientName("a"), Tensor(gpuPlacement, TensorDescriptor(dtype, dims)));
                        return map;
                    };
                    const DynamicExpression::TensorMap apart = outputs(), fused = outputs();
                    const Tensor want(gpuPlacement, TensorDescriptor(DataType::FP32, {per_example ? dims[0] : 1, 1})), got(gpuPlacement, want.getDescriptor());
                    const Reducer reducer(ReductionOp::Sum, per_example ? std::vector<uint32_t>{1} : std::vector<uint32_t>{0, 1}, DataType::FP32, 1.0f);
                    const std::shared_ptr<StampedReducer> sum_apart = reducer.stamp(apart.at("loss"), want, stream), sum = reducer.stamp(fused.at("loss"), got, stream);
                    const float scale = per_example ? 1.0f : 1.0f / static_cast<float>(dims[0]);
                    ASSERT_TRUE(sum->fusableSum().has_value());
                    const bool split = sum->fusableSum()->shape.staged();
                    const Tensor sums = split ? sum->fusedSumPartials() : got;

                    const StampedExecutionPlan plain = stamped(expression, inputs, apart);
                    EXPECT_EQ(plain.fusionWithSumOf(apart.at("loss"), *sum_apart, want, scale, {inputs.at("a")}), nullptr);  // keeps no offers
                    const ScopedKernelFusion keeps_offers(true);
                    StampedExecutionPlan plan = stamped(expression, inputs, fused);
                    const std::shared_ptr<const PlanFusion> as_one = plan.fusionWithSumOf(fused.at("loss"), *sum, sums, scale, {inputs.at("a")});
                    ASSERT_NE(as_one, nullptr);
                    // What the loss is made of is not where its sum may go.
                    EXPECT_EQ(plan.fusionWithSumOf(fused.at("loss"), *sum, inputs.at("a"), scale, {inputs.at("a")}), nullptr);

                    Tensor raw = fused.at("loss");
                    raw.memsetAsync(stream, 0x41);
                    const std::vector<float> untouched = valuesOf(raw, stream);
                    plain.runOn(stream);
                    sum_apart->runOn(stream, scale);
                    plan.runFused(*as_one);
                    sum->finishFusedSumOn(sums, stream, scale);
                    const std::vector<float> wanted = valuesOf(want, stream), made = valuesOf(got, stream);
                    ASSERT_EQ(wanted.size(), made.size());
                    for (size_t i = 0; i < wanted.size(); ++i) ASSERT_NEAR(made[i], wanted[i], 1e-5 * std::max(1.0, std::abs(static_cast<double>(wanted[i])))) << i;
                    EXPECT_TRUE(valuesOf(raw, stream) == untouched);
                    if (gradient) {
                        EXPECT_TRUE(bytesOf(fused.at(lossGradientName("a")), stream) == bytesOf(apart.at(lossGradientName("a")), stream));
                    }
                }
}

// A loss's sum over 4096 x 4096 fused at each shape it may be (fusedSumShapes): of the batch (a Split of 64 MB of FP32,
// whose chunks are halved) and of each example (a row of 16 KB each: a Group, offered more lanes a row and a Block, or a
// Block, offered alone). The same sums at every one, their partials and finish at that shape, every candidate of more
// blocks than the one before and of the selected one's family's target. A shape is chosen once, and only among those.
TEST(ReductionFusion, ALossesSumIsTheSameAtEveryShapeItMayBeFusedAt) {
    REQUIRE_CUDA_DEVICE();
    namespace KR = ReductionInternal::KR;
    Stream stream(0);
    const Expression difference = input("a") - input("b");
    const DynamicExpression loss = DynamicExpression::fromExpressionDefinition(ExpressionDefinition::fromOutputs(
        Expression::outputs({{"loss", (difference * difference).withOutputDType(DataType::FP32)}})));
    const std::vector<uint64_t> dims = {4096, 4096};
    for (const bool per_example : {false, true}) {
        const float scale = per_example ? 1.0f : 1.0f / static_cast<float>(dims[0]);
        const Reducer reducer(ReductionOp::Sum, per_example ? std::vector<uint32_t>{1} : std::vector<uint32_t>{0, 1}, DataType::FP32, 1.0f);
        for (const DataType dtype : {DataType::BF16, DataType::FP8_E4M3}) {
            SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + (per_example ? ", per example" : ", the batch"));
            const DynamicExpression::TensorMap inputs = {{"a", filled(dtype, dims, 1, stream)}, {"b", filled(dtype, dims, 2, stream)}};
            const DynamicExpression expression = autodiffLossAndGradientExpression(loss, {"a"}, {{lossGradientName("a"), dtype}}, "ReductionFusionTest");
            const auto outputs = [&]() {
                return DynamicExpression::TensorMap{{"loss", Tensor(gpuPlacement, TensorDescriptor(DataType::FP32, dims))},
                                                    {lossGradientName("a"), Tensor(gpuPlacement, TensorDescriptor(dtype, dims))}};
            };
            const DynamicExpression::TensorMap apart = outputs();
            const Tensor want(gpuPlacement, TensorDescriptor(DataType::FP32, {per_example ? dims[0] : 1, 1}));
            const std::shared_ptr<StampedReducer> sum_apart = reducer.stamp(apart.at("loss"), want, stream);
            const StampedExecutionPlan plain = expression.prepare(inputs, apart, stream).stamp(apart);
            plain.runOn(stream);
            sum_apart->runOn(stream, scale);
            const std::vector<float> wanted = valuesOf(want, stream);

            const std::vector<KR::KRSegmentShape> shapes = sum_apart->fusedSumShapes();
            ASSERT_GE(shapes.size(), 1u);
            // Which shape the reducer selects is timed when it is stamped, and differs from one process to the next: the
            // batch's sum a Split of 256 to 4096 blocks, an example's 16 or 32 lanes a row or a Block (zips 2506 to 2524).
            // What is offered is fusedKRSumShapes' of whichever it is (AFusedSumIsOfferedShapesOfMoreBlocks is of that rule):
            // here, for an example's rows of 16 KiB, a Block where the reducer selected lanes or a Block.
            const KR::KRSegmentShape selected = sum_apart->fusableSum()->shape;
            {
                int multiprocessors = 0;
                ASSERT_EQ(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
                EXPECT_EQ(shapes, KR::fusedKRSumShapes(selected, static_cast<uint32_t>(multiprocessors))) << "selected " << KR::krShapeName(selected);
            }
            if (selected.family() == KR::KRFamily::Group || selected.family() == KR::KRFamily::Block) {
                KR::KRSegmentShape block = selected;
                block.group_lanes = KR::KR_THREADS;
                EXPECT_EQ(shapes, std::vector<KR::KRSegmentShape>{block}) << "selected " << KR::krShapeName(selected);
            } else {
                EXPECT_EQ(shapes.front(), selected);
            }
            EXPECT_LE(shapes.size(), 4u);
            for (size_t s = 1; s < shapes.size(); ++s) {
                EXPECT_GT(KR::fusableKRSumBlocks(shapes[s]), KR::fusableKRSumBlocks(shapes[s - 1])) << KR::krShapeName(shapes[s]);
                EXPECT_EQ(shapes[s].staged(), shapes.front().staged()) << KR::krShapeName(shapes[s]);
                EXPECT_TRUE(KR::fp8KRSegmentShapeLegal(shapes[s])) << KR::krShapeName(shapes[s]);
            }
            for (const KR::KRSegmentShape& shape : shapes) {
                SCOPED_TRACE(KR::krShapeName(shape));
                const DynamicExpression::TensorMap fused = outputs();
                const Tensor got(gpuPlacement, want.getDescriptor());
                const std::shared_ptr<StampedReducer> sum = reducer.stamp(fused.at("loss"), got, stream);
                sum->useFusedSumShape(shape);
                EXPECT_EQ(sum->fusableSum()->shape, shape);
                EXPECT_NO_THROW(sum->useFusedSumShape(shape));  // the same again
                if (shape != shapes.front()) {
                    EXPECT_THROW(sum->useFusedSumShape(shapes.front()), std::logic_error);  // another: no
                }
                const Tensor sums = shape.staged() ? sum->fusedSumPartials() : got;
                const ScopedKernelFusion keeps_offers(true);
                StampedExecutionPlan plan = expression.prepare(inputs, fused, stream).stamp(fused);
                const std::shared_ptr<const PlanFusion> as_one = plan.fusionWithSumOf(fused.at("loss"), *sum, sums, scale, {inputs.at("a")});
                ASSERT_NE(as_one, nullptr);
                plan.runFused(*as_one);
                sum->finishFusedSumOn(sums, stream, scale);
                const std::vector<float> made = valuesOf(got, stream);
                ASSERT_EQ(made.size(), wanted.size());
                for (size_t i = 0; i < wanted.size(); ++i) ASSERT_NEAR(made[i], wanted[i], 1e-5 * std::max(1.0, std::abs(static_cast<double>(wanted[i])))) << i;
                EXPECT_TRUE(bytesOf(fused.at(lossGradientName("a")), stream) == bytesOf(apart.at(lossGradientName("a")), stream));
            }
            // Not one of them.
            const std::shared_ptr<StampedReducer> other = reducer.stamp(apart.at("loss"), want, stream);
            KR::KRSegmentShape odd = shapes.front();
            odd.chunk_bytes += 16;
            odd.rows += 1;
            EXPECT_THROW(other->useFusedSumShape(odd), std::invalid_argument);
        }
    }
}
