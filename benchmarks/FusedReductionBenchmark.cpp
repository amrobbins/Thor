// thor_fused_reduction_benchmark: what fusing a reducer with the pointwise kernel that makes its input could give, before
// any of Thor's reducers is changed (plans/Thor_Reducer_Fusion_Scope_2026-12-24.md, step 0). The fused kernels are this
// benchmark's own text (FusedReductionKernels.h): the R / KR kernels' loops with the operation written in.
//
// Tensors a and b are [B, F] in --dtypes, v is [B, 1] in FP32 (1 for a valid row, 0 for another). What is measured:
//   loss + gradient  (a - b)^2, reduced, and 2 (a - b) stored in a's dtype: a loss that computes its gradient
//   loss             (a - b)^2, reduced: a loss whose gradient the layer before it computes
//   mean metric      a v, reduced to one value (Thor stores a v in a's dtype)
//   loss metric      (a - b)^2 v, reduced to one value
//   average metric   the mean metric divided by the valid values, as a network's average is (ReductionMetrics.h): the one
//                    whose sum something reads. Library rows only
//   sum              the reducer by itself on an FP32 tensor, its kernel through NVRTC and with wider slots: what the
//                    changes would do to a reducer that fuses with nothing
// Reported: batch (one value) or per_example (one a row).
//
// Rows of each:
//   today            Thor's kernels as they run now: the expression's kernel, then the stamped Reducer (its own contest).
//                    Its reducer's shape is given: s<bytes> a Split of that many bytes a chunk, b a Block, g<lanes> a Group
//   library          (metrics) the same plan with its reduction fused as the network's metrics have it
//                    (StampedExecutionPlan::fuseReductions), at the reducer's own shape
//   library, divided apart   (average metric) the same with the sum an output too, so that it is stored and the division
//                    is by itself: what fusing the sum with what reads it is measured against
//   slot N           a fused kernel whose threads load N neighbouring elements at a time (KR.cu's slot is 4 bytes of the
//                    reducer's input: one element of an FP32 raw loss, two of a BF16 metric's product)
//   slot N, at load  and make their values where they load them, not once all of a step's loads are out
//   rows by block    (metrics) a block's chunk lies in one row, whose v it loads once; else each slot divides for its row
// each at the shape that was fastest of those tried, and once more at the reducer's own shape where that is another: how much
// a fused reducer that keeps the reducer's selection gives away.
//
// cold_us: every run on another set of tensors, sets that together are at least 3 x L2, so what a run reads comes from
// memory, except what an earlier kernel of the same run wrote. warm_us: one set every run. The rows of a case are timed in
// turn, a pass of about --pass-us each; the median of --samples passes is given. TB/s is what a row's kernels read and
// write, over cold_us. "saves" is against today.
// Every row's results are compared with today's on one set: the sums within 1e-4, the gradient bit for bit. A row that
// differs says so, and the exit code is 1.
//
//   thor_fused_reduction_benchmark [--ops=loss_gradient,loss,mean_metric,loss_metric,average_metric,sum] [--dtypes=bf16,fp32,fp8_e4m3]
//       [--sizes=1024x1024,4096x4096,8192x8192] [--reports=batch,per_example] [--samples=9] [--pass-us=3000] [--csv=<file>]
//       [--library-only]   (today and library rows; cases that have no library row are left out)

#include "benchmarks/DirectKernelTiming.h"
#include "benchmarks/FusedReductionKernels.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/PlanFusion.h"
#include "Utilities/TensorOperations/Reduction/Reducer.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;
using namespace ThorImplementation::DirectKernelTiming;
namespace Fused = ThorImplementation::FusedReductionKernels;
using Fused::Operation;
using Fused::RowValue;

namespace {

constexpr int kGpu = 0;
constexpr uint32_t kBlockThreads = 256;
constexpr uint64_t kMaxChunks = 4096;  // KR_MAX_CHUNKS

struct NamedOperation {
    const char* name;
    const char* title;
    Operation operation;
    bool divided = false;  // by the valid values, after the sum
};
constexpr NamedOperation kOperations[] = {
    {"loss_gradient", "loss + gradient", Operation::LossGradient}, {"loss", "loss", Operation::Loss},
    {"mean_metric", "mean metric", Operation::Mean},               {"loss_metric", "loss metric", Operation::LossMetric},
    {"average_metric", "average metric", Operation::Mean, true},   {"sum", "sum", Operation::Sum},
};
struct NamedDType {
    const char* name;
    DataType dtype;
    const char* type;  // in the kernels
};
constexpr NamedDType kDTypes[] = {{"bf16", DataType::BF16, "__nv_bfloat16"}, {"fp32", DataType::FP32, "float"}, {"fp8_e4m3", DataType::FP8_E4M3, "__nv_fp8_e4m3"}};

struct Options {
    std::vector<std::string> operations{"loss_gradient", "loss", "mean_metric", "loss_metric", "average_metric", "sum"};
    std::vector<std::string> dtypes{"bf16", "fp32", "fp8_e4m3"};
    std::vector<std::string> reports{"batch", "per_example"};
    std::vector<std::pair<uint64_t, uint64_t>> sizes{{1024, 1024}, {4096, 4096}, {8192, 8192}};
    int samples = 9;
    double pass_us = 3000.0;
    bool library_only = false;
    std::string csv;
};

struct Case {
    NamedOperation operation;
    NamedDType dtype;
    uint64_t batch = 0, features = 0;
    bool per_example = false;
};

Tensor empty(DataType dtype, const std::vector<uint64_t>& dims) {
    return Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, kGpu), TensorDescriptor(dtype, dims));
}

// The tensor's bytes on the host.
std::vector<uint8_t> hostBytes(const Tensor& tensor, Stream& stream) {
    Tensor host = tensor.clone(TensorPlacement(TensorPlacement::MemDevices::CPU));
    host.copyFromAsync(tensor, stream);
    stream.synchronize();
    std::vector<uint8_t> bytes(host.getArraySizeInBytes());
    std::memcpy(bytes.data(), host.getMemPtr<void>(), bytes.size());
    return bytes;
}

std::vector<float> hostFloats(const Tensor& tensor, Stream& stream) {
    const std::vector<uint8_t> bytes = hostBytes(tensor, stream);
    std::vector<float> values(bytes.size() / sizeof(float));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
    return values;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

double microseconds(const std::function<void(size_t)>& run, size_t sets, int iterations, size_t& next, Stream& stream) {
    Event start = stream.putEvent(true);
    for (int i = 0; i < iterations; ++i) run(sets == 1 ? 0 : next++ % sets);
    Event stop = stream.putEvent(true, true);
    return 1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / iterations;
}

// The tensors of one run. raw: what the pointwise kernel makes and the reducer reads. partials: a fused Split's.
struct Set {
    Tensor a, b, raw, gradient, out, partials;
};

// How the rows of a reduction are shared among blocks: 0 lanes a Split or Block (chunk elements a block), else a Group.
struct Shape {
    uint64_t chunk = 0;
    uint32_t lanes = 0;
    bool operator==(const Shape&) const = default;
};
std::string nameOf(const Shape& shape, uint64_t row, uint64_t element_bytes) {
    if (shape.lanes != 0) return "g" + std::to_string(shape.lanes);
    return shape.chunk >= row ? "b" : "s" + std::to_string(shape.chunk * element_bytes);
}
// The shape in a KR pass's name ("retained_fp32_kr:s16384"); none for a Pack, or for a reduction of several passes.
std::optional<Shape> shapeOf(const StampedReducer& reducer, uint64_t row, uint64_t element_bytes) {
    const std::vector<DensePhysicalPassDiagnostic> passes = reducer.getDensePhysicalPassDiagnostics();
    if (passes.size() != 1) return std::nullopt;
    const std::string shape = passes.front().family.substr(passes.front().family.find(':') + 1);
    if (shape == "b") return Shape{row, 0};
    if (shape.size() > 1 && shape[0] == 's') return Shape{std::stoull(shape.substr(1)) / element_bytes, 0};
    if (shape.size() > 1 && shape[0] == 'g') return Shape{row, static_cast<uint32_t>(std::stoul(shape.substr(1)))};
    return std::nullopt;
}
std::string shapeNamesOf(const StampedReducer& reducer) {
    std::string names;
    for (const DensePhysicalPassDiagnostic& pass : reducer.getDensePhysicalPassDiagnostics())
        names += (names.empty() ? "" : "+") + pass.family.substr(pass.family.find(':') + 1);
    return names;
}

// Queues a kernel compiled here. pointers and values: its parameters', in order.
class Launch {
   public:
    explicit Launch(const DirectConv1dKernel& kernel) : kernel_(kernel) {}
    void pointer(const Tensor& tensor) { add(reinterpret_cast<uint64_t>(tensor.getMemPtr<void>())); }
    void wide(uint64_t value) { add(value); }
    void narrow(uint32_t value) { add(value); }  // read as its low 4 bytes
    void run(uint64_t blocks, Stream& stream) {
        std::vector<void*> arguments;
        for (uint64_t& value : values_) arguments.push_back(&value);
        const unsigned int grid = static_cast<unsigned int>(std::min<uint64_t>(blocks, static_cast<uint64_t>(std::numeric_limits<int32_t>::max())));
        CU_CHECK(cuLaunchKernel(kernel_.function, grid, 1, 1, kBlockThreads, 1, 1, 0, stream.getStream(), arguments.data(), nullptr));
    }

   private:
    void add(uint64_t value) { values_.push_back(value); }
    const DirectConv1dKernel& kernel_;
    std::vector<uint64_t> values_;
};

// One form's kernels.
struct Compiled {
    Fused::Form form;
    DirectConv1dKernel split;
    std::optional<DirectConv1dKernel> group;
};

struct Row {
    std::string how, shape;
    uint32_t launches = 1, registers = 0, blocks_per_sm = 0, local_bytes = 0;
    double compile_ms = 0.0, bytes = 0.0;
    std::function<void(size_t)> run;
    std::vector<double> cold, warm;
    std::string note;
};

bool runCase(const Case& of, const Options& options, std::vector<std::string>& csv) {
    Stream stream(kGpu);
    const ScopedGpu scoped(kGpu);
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, kGpu) != cudaSuccess) throw std::runtime_error("no device properties");
    const Operation operation = of.operation.operation;
    const bool metric = Fused::takesRowValue(operation), has_b = Fused::takesB(operation), gradient = operation == Operation::LossGradient;
    const bool pointwise = operation != Operation::Sum;
    const uint64_t batch = of.batch, features = of.features, elements = batch * features;
    const uint64_t bytes = Fused::elementBytes(of.dtype.type);
    // The reducer's input: an FP32 raw loss, a metric's product in its values' dtype, or a itself.
    const DataType raw_dtype = operation == Operation::Mean ? of.dtype.dtype : DataType::FP32;
    const uint64_t raw_bytes = raw_dtype == DataType::FP32 ? 4 : bytes;
    const uint64_t rows = of.per_example ? batch : 1, row = elements / rows;
    const double tensor = static_cast<double>(elements * bytes), raw = static_cast<double>(elements * raw_bytes);

    // Values in [0, 1]: a sum of them is as large as what is added, so an error in it shows.
    const auto values = [&]() {
        Tensor made = empty(of.dtype.dtype, {batch, features});
        made.fillRandom(0.0, 1.0, stream);
        return made;
    };
    // A quarter of the rows is not valid.
    const Tensor valid = empty(DataType::FP32, {batch, 1});
    {
        Tensor host = valid.clone(TensorPlacement(TensorPlacement::MemDevices::CPU));
        float* const flags = host.getMemPtr<float>();
        for (uint64_t r = 0; r < batch; ++r) flags[r] = r < batch - batch / 4 ? 1.0f : 0.0f;
        Tensor on_device = valid;
        on_device.copyFromAsync(host, stream);
        stream.synchronize();
    }
    const uint64_t l2 = static_cast<uint64_t>(properties.l2CacheSize), read = elements * bytes * (has_b ? 2 : 1);
    const size_t set_count = static_cast<size_t>(std::clamp<uint64_t>((3 * l2 + read - 1) / read, 2, 320));
    const std::vector<uint64_t> out_dims = metric ? std::vector<uint64_t>{1} : of.per_example ? std::vector<uint64_t>{batch, 1} : std::vector<uint64_t>{1, 1};
    std::vector<Set> sets(set_count);
    for (Set& set : sets) {
        set.a = values();
        if (has_b) set.b = values();
        if (pointwise && !metric) set.raw = empty(raw_dtype, {batch, features});
        if (gradient) set.gradient = empty(of.dtype.dtype, {batch, features});
        set.out = empty(DataType::FP32, out_dims);
        set.partials = empty(DataType::FP32, {elements / 1024 + batch});  // a chunk is 1024 elements or more, or what is left of a row
    }
    stream.synchronize();

    std::vector<Row> table;
    // ---- Today: Thor's own kernels, stamped for every set.
    std::unique_ptr<FusedEquation> metric_equation, stored_sum_equation;
    std::vector<std::unique_ptr<StampedExecutionPlan>> plans;
    std::vector<std::shared_ptr<StampedReducer>> reducers;
    std::shared_ptr<StampedReducer> selected;  // the reduction that `today` runs, for its shape
    {
        Row today;
        today.how = "today";
        const std::vector<uint32_t> axes = of.per_example ? std::vector<uint32_t>{1} : std::vector<uint32_t>{0, 1};
        const Reducer reducer(ReductionOp::Sum, axes, DataType::FP32, 1.0f);
        const Expression a = Expression::input("a", DataType::FP32, of.dtype.dtype), b = Expression::input("b", DataType::FP32, of.dtype.dtype);
        const Expression v = Expression::input("v", DataType::FP32, DataType::FP32);
        if (metric) {
            // As ReductionMetrics.h's sum and LossExpression.h's batch loss metric have it: one plan, whose second stage reduces.
            const Expression product = operation == Operation::Mean ? (a * v).withOutputDType(raw_dtype) : ((a - b) * (a - b) * v).withOutputDType(DataType::FP32);
            const Expression sum = product.reduce_sum({0, 1}, {0}, DataType::FP32);
            const Expression metric_value = of.operation.divided ? sum / (v.reduce_sum({0, 1}, {0}, DataType::FP32) * Expression::constantScalar(static_cast<double>(features))) : sum;
            const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Expression::outputs({{"metric", metric_value}}));
            if (of.operation.divided)
                stored_sum_equation = std::make_unique<FusedEquation>(
                    FusedEquation::compile(ExpressionDefinition::fromOutputs(Expression::outputs({{"metric", metric_value}, {"sum", sum}})).outputs, kGpu));
            metric_equation = std::make_unique<FusedEquation>(FusedEquation::compile(definition.outputs, kGpu));
            for (Set& set : sets) {
                std::unordered_map<std::string, Tensor> inputs = {{"a", set.a}, {"v", valid}};
                if (has_b) inputs.emplace("b", set.b);
                plans.push_back(std::make_unique<StampedExecutionPlan>(metric_equation->stamp(inputs, stream, {}, {{"metric", set.out}})));
            }
            // The plan's reducer is not to be had from it; the same reduction is selected again (from the cache).
            const Tensor like = empty(raw_dtype, {batch, features});
            selected = reducer.stamp(like, stream);
            today.launches = static_cast<uint32_t>(plans.front()->stageCount());
            today.bytes = tensor * (has_b ? 2.0 : 1.0) + 2.0 * raw;
            today.run = [&](size_t i) { plans[i]->runOn(stream); };
        } else {
            if (pointwise) {
                std::vector<std::pair<std::string, Expression>> outputs = {{"raw", ((a - b) * (a - b)).withOutputDType(DataType::FP32)}};
                const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(
                    gradient ? Expression::outputs({outputs.front(), {"gradient", ((a - b) * Expression(2.0)).withOutputDType(of.dtype.dtype)}}) : Expression::outputs({outputs.front()}));
                const FusedEquation equation = FusedEquation::compile(definition.outputs, kGpu);
                for (Set& set : sets) {
                    std::unordered_map<std::string, Tensor> into = {{"raw", set.raw}};
                    if (gradient) into.emplace("gradient", set.gradient);
                    plans.push_back(std::make_unique<StampedExecutionPlan>(equation.stamp({{"a", set.a}, {"b", set.b}}, stream, {}, into)));
                }
            }
            for (Set& set : sets) reducers.push_back(reducer.stamp(pointwise ? set.raw : set.a, set.out, stream));
            selected = reducers.front();
            today.launches = static_cast<uint32_t>((pointwise ? plans.front()->stageCount() : 0) + reducers.front()->getDenseExecutablePassCount());
            today.bytes = pointwise ? 2.0 * tensor + 2.0 * raw + (gradient ? tensor : 0.0) : raw;
            today.run = [&, pointwise](size_t i) {
                if (pointwise) plans[i]->runOn(stream);
                reducers[i]->runOn(stream);
            };
        }
        today.shape = shapeNamesOf(*selected);
        if (const std::optional<Shape> shape = shapeOf(*selected, row, raw_bytes); shape && shape->lanes == 0 && shape->chunk < row) ++today.launches;  // a Split's finish
        table.push_back(std::move(today));
    }

    // ---- The library's own fused plan.
    std::vector<std::unique_ptr<StampedExecutionPlan>> fused_plans, apart_plans;
    if (metric) {
        const ScopedKernelFusion keeps_offers(true);
        for (Set& set : sets) {
            std::unordered_map<std::string, Tensor> inputs = {{"a", set.a}, {"v", valid}};
            if (has_b) inputs.emplace("b", set.b);
            fused_plans.push_back(std::make_unique<StampedExecutionPlan>(metric_equation->stamp(inputs, stream, {}, {{"metric", set.out}})));
            if (fused_plans.back()->fuseReductions({set.a}) != 1) throw std::runtime_error("the library does not fuse this metric (THOR_EXPRESSION_PLAN_AUDIT=1 says why)");
            if (stored_sum_equation == nullptr) continue;
            apart_plans.push_back(std::make_unique<StampedExecutionPlan>(stored_sum_equation->stamp(inputs, stream, {}, {{"metric", set.out}})));
            if (apart_plans.back()->fuseReductions({set.a}) != 1) throw std::runtime_error("the library does not fuse this metric's sum (THOR_EXPRESSION_PLAN_AUDIT=1 says why)");
        }
        Row library;
        library.how = "library";
        library.shape = table.front().shape;
        library.launches = table.front().launches - 1 - static_cast<uint32_t>(fused_plans.front()->reductionsFusedWithTheirReader());  // the values, and what reads the sum
        library.bytes = tensor * (has_b ? 2.0 : 1.0);
        library.run = [&](size_t i) { fused_plans[i]->runOn(stream); };
        table.push_back(std::move(library));
        if (!apart_plans.empty()) {
            Row apart;
            apart.how = "library, divided apart";
            apart.shape = table.front().shape;
            apart.launches = table.front().launches - 1;
            apart.bytes = tensor * (has_b ? 2.0 : 1.0);
            apart.run = [&](size_t i) { apart_plans[i]->runOn(stream); };
            table.push_back(std::move(apart));
        }
    }

    // ---- The fused kernels.
    const DirectConv1dKernel finish = compileDirectKernel(Fused::finishSource("fused_reduction_finish"), "fused_reduction_finish", 1, kGpu, kBlockThreads);
    std::vector<std::unique_ptr<Compiled>> compiled;  // stays where it is: rows refer to it
    // A form at a shape, on set i. Its first launch, and the finish where a row has several chunks (or v is by block).
    const auto runFused = [&](const Compiled& kernels, const Shape& shape, size_t i) {
        const Set& set = sets[i];
        const uint32_t slot = kernels.form.neighbours;
        const bool by_block = kernels.form.row_value == RowValue::Block;
        const uint64_t own_rows = by_block ? batch : rows, own_row = by_block ? features : row;
        const uint64_t chunks = shape.lanes != 0 || shape.chunk >= own_row ? 1 : (own_row + shape.chunk - 1) / shape.chunk;
        const bool finishes = chunks > 1 || own_rows != rows;
        Launch launch(shape.lanes != 0 ? *kernels.group : kernels.split);
        launch.pointer(set.a);
        if (has_b) launch.pointer(set.b);
        if (gradient) launch.pointer(set.gradient);
        if (metric) launch.pointer(valid);
        launch.wide(own_rows);
        launch.wide(own_row / slot);
        if (shape.lanes != 0) {
            uint32_t shift = 0;
            while ((1U << shift) < shape.lanes) ++shift;
            launch.narrow(shift);
        } else {
            launch.wide(std::min(shape.chunk, own_row) / slot);
            launch.wide(chunks);
        }
        if (kernels.form.row_value == RowValue::Element) launch.narrow(static_cast<uint32_t>(features));
        launch.pointer(finishes ? set.partials : set.out);
        const uint64_t groups = shape.lanes != 0 ? kBlockThreads / shape.lanes : 1;
        launch.run(shape.lanes != 0 ? (own_rows + groups - 1) / groups : own_rows * chunks, stream);
        if (!finishes) return;
        Launch last(finish);
        last.pointer(set.partials);
        last.wide(rows);
        last.wide(own_rows * chunks / rows);
        last.pointer(set.out);
        last.run(rows, stream);
    };
    const std::optional<Shape> reducers_shape = shapeOf(*selected, row, raw_bytes);
    size_t next_probe = 0;
    const auto addForm = [&](uint32_t slot, bool at_the_load, RowValue row_value) {
        auto kernels = std::make_unique<Compiled>();
        kernels->form = {operation, of.dtype.type, slot, slot >= 8 ? 2U : 4U, at_the_load, row_value};
        const uint32_t inputs = 1U + (has_b ? 1U : 0U) + (metric ? 1U : 0U);
        kernels->split = compileDirectKernel(Fused::source(kernels->form, Fused::Kind::Split, "fused_reduction_split"), "fused_reduction_split", inputs, kGpu, kBlockThreads);
        const bool grouped = of.per_example;
        if (grouped) kernels->group = compileDirectKernel(Fused::source(kernels->form, Fused::Kind::Group, "fused_reduction_group"), "fused_reduction_group", inputs, kGpu, kBlockThreads);
        const Compiled& form = *compiled.emplace_back(std::move(kernels));

        // Every shape in reach: chunks of a power of two, at least one a thread and one block an SM; whole rows; groups.
        const bool by_block = row_value == RowValue::Block;
        const uint64_t own_rows = by_block ? batch : rows, own_row = by_block ? features : row;
        std::vector<Shape> shapes = {};
        if (own_rows > 1) shapes.push_back({own_row, 0});
        for (uint64_t chunk = 1024; chunk < own_row; chunk *= 2) {
            const uint64_t chunks = (own_row + chunk - 1) / chunk;
            if (chunks > kMaxChunks || own_rows * chunks * 2 < static_cast<uint64_t>(properties.multiProcessorCount) || chunk % (static_cast<uint64_t>(kBlockThreads) * slot) != 0) continue;
            shapes.push_back({chunk, 0});
        }
        if (grouped)
            for (const uint32_t lanes : {16U, 32U}) shapes.push_back({row, lanes});
        // The reducer's own shape, where this form can run it.
        const bool reaches = reducers_shape.has_value() && !by_block && (reducers_shape->lanes == 0 || grouped) && reducers_shape->chunk % slot == 0;
        if (reaches && std::find(shapes.begin(), shapes.end(), *reducers_shape) == shapes.end()) shapes.push_back(*reducers_shape);
        if (shapes.empty()) shapes.push_back({own_row, 0});

        std::vector<double> times;
        for (const Shape& shape : shapes) {
            const std::function<void(size_t)> run = [&](size_t i) { runFused(form, shape, i); };
            const int once = static_cast<int>(set_count);
            const double first = microseconds(run, set_count, once, next_probe, stream);
            const int rounds = std::clamp(static_cast<int>(1000.0 / std::max(first, 1.0) / once), 1, 32);
            std::vector<double> of_shape;
            for (int k = 0; k < 3; ++k) of_shape.push_back(microseconds(run, set_count, rounds * once, next_probe, stream));
            times.push_back(median(of_shape));
        }
        const size_t best = static_cast<size_t>(std::min_element(times.begin(), times.end()) - times.begin());
        const auto add = [&](const Shape& shape, const std::string& suffix) {
            Row fused;
            fused.how = "slot " + std::to_string(slot) + (at_the_load ? ", at load" : "") + (by_block ? ", rows by block" : "") + suffix;
            fused.shape = nameOf(shape, own_row, raw_bytes);
            const DirectConv1dKernel& main = shape.lanes != 0 ? *form.group : form.split;
            fused.launches = shape.lanes == 0 && (shape.chunk < own_row || own_rows != rows) ? 2 : 1;
            fused.registers = main.registers_per_thread;
            fused.blocks_per_sm = main.blocks_per_sm;
            fused.local_bytes = main.local_bytes_per_thread;
            fused.compile_ms = main.compile_ms;
            fused.bytes = tensor * ((has_b ? 2.0 : 1.0) + (gradient ? 1.0 : 0.0));
            fused.run = [&runFused, kept = &form, shape](size_t i) { runFused(*kept, shape, i); };
            table.push_back(std::move(fused));
        };
        add(shapes[best], "");
        if (reaches && !(shapes[best] == *reducers_shape)) add(*reducers_shape, ", reducer's shape");
    };
    for (const uint32_t slot : {1U, 2U, 4U, 8U, 16U}) {
        if (options.library_only || of.operation.divided || slot * bytes > 16 || row % slot != 0 || features % slot != 0) continue;
        const RowValue row_value = metric ? RowValue::Element : RowValue::None;
        addForm(slot, false, row_value);
        if (slot == 1 && pointwise) addForm(slot, true, row_value);
        if (metric) addForm(slot, false, RowValue::Block);
    }

    // ---- Every row's results against today's, on the first set.
    bool ok = true;
    const auto clearResults = [&]() {
        cudaMemsetAsync(sets[0].out.getMemPtr<void>(), 0xFF, sets[0].out.getArraySizeInBytes(), stream.getStream());
        if (gradient) cudaMemsetAsync(sets[0].gradient.getMemPtr<void>(), 0xFF, sets[0].gradient.getArraySizeInBytes(), stream.getStream());
    };
    clearResults();
    table.front().run(0);
    const std::vector<float> want = hostFloats(sets[0].out, stream);
    const std::vector<uint8_t> want_gradient = gradient ? hostBytes(sets[0].gradient, stream) : std::vector<uint8_t>{};
    for (size_t r = 1; r < table.size(); ++r) {
        clearResults();
        table[r].run(0);
        const std::vector<float> got = hostFloats(sets[0].out, stream);
        uint64_t differ = 0;
        for (size_t i = 0; i < want.size(); ++i)
            if (!(std::fabs(got[i] - want[i]) <= 1.0e-4f * std::fabs(want[i]))) ++differ;
        if (differ != 0) table[r].note = format("  WRONG: %lu of %lu sums", static_cast<unsigned long>(differ), static_cast<unsigned long>(want.size()));
        if (gradient && hostBytes(sets[0].gradient, stream) != want_gradient) table[r].note += "  WRONG gradient";
        ok = ok && table[r].note.empty();
    }

    // ---- Every row in turn, a pass each, cold and then warm; the first round is not kept.
    std::vector<size_t> next(table.size(), 0);
    std::vector<int> iterations;
    for (size_t r = 0; r < table.size(); ++r) {
        const double once = microseconds(table[r].run, set_count, static_cast<int>(2 * set_count), next[r], stream);
        iterations.push_back((static_cast<int>(options.pass_us / std::max(once, 0.1) / static_cast<double>(set_count)) + 1) * static_cast<int>(set_count));
    }
    for (int sample = -1; sample < options.samples; ++sample) {
        for (size_t r = 0; r < table.size(); ++r) {
            const double cold = microseconds(table[r].run, set_count, iterations[r], next[r], stream);
            const double warm = microseconds(table[r].run, 1, iterations[r], next[r], stream);
            if (sample < 0) continue;
            table[r].cold.push_back(cold);
            table[r].warm.push_back(warm);
        }
    }

    const char* const report = of.per_example ? "per example" : "batch";
    std::printf("\n%s, %s, %s, %lu x %lu: a tensor %.1f MB, %zu sets\n", of.operation.title, of.dtype.name, report, static_cast<unsigned long>(batch),
                static_cast<unsigned long>(features), tensor / 1.0e6, set_count);
    std::printf("  %-40s %-12s %8s %5s %7s %6s %8s %9s %6s %7s %9s %7s\n", "kernels", "shape", "launches", "regs", "blk/SM", "local", "jit_ms", "cold_us", "TB/s", "saves", "warm_us", "saves");
    const double today_cold = median(table.front().cold), today_warm = median(table.front().warm);
    size_t fastest = 0;
    for (size_t r = 0; r < table.size(); ++r)
        if (median(table[r].cold) < median(table[fastest].cold)) fastest = r;
    for (size_t r = 0; r < table.size(); ++r) {
        const Row& line = table[r];
        const double cold = median(line.cold), warm = median(line.warm);
        const std::string cold_saves = r == 0 ? "" : format("%.1f%%", 100.0 * (1.0 - cold / today_cold)), warm_saves = r == 0 ? "" : format("%.1f%%", 100.0 * (1.0 - warm / today_warm));
        std::printf("  %-40s %-12s %8u %5u %7u %6u %8.0f %9.2f %6.2f %7s %9.2f %7s%s\n", (line.how + (r == fastest ? " *" : "")).c_str(), line.shape.c_str(), line.launches, line.registers,
                    line.blocks_per_sm, line.local_bytes, line.compile_ms, cold, line.bytes / cold / 1.0e6, cold_saves.c_str(), warm, warm_saves.c_str(), line.note.c_str());
        csv.push_back(format("%s,%s,%s,%lu,%lu,\"%s\",%s,%u,%u,%u,%u,%.1f,%.0f,%.3f,%.3f,%s", of.operation.name, of.dtype.name, of.per_example ? "per_example" : "batch",
                             static_cast<unsigned long>(batch), static_cast<unsigned long>(features), line.how.c_str(), line.shape.c_str(), line.launches, line.registers, line.blocks_per_sm,
                             line.local_bytes, line.compile_ms, line.bytes, cold, warm, line.note.empty() ? "ok" : "wrong"));
    }
    std::fflush(stdout);
    return ok;
}

template <typename Named, size_t N>
Named named(const Named (&all)[N], const std::string& name) {
    for (const Named& one : all)
        if (name == one.name) return one;
    throw std::invalid_argument("no such choice: " + name);
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            const auto takes = [&](const char* name) { return arg.rfind(name, 0) == 0; };
            const std::string value = arg.substr(std::min(arg.size(), arg.find('=') + 1));
            if (takes("--ops=")) {
                options.operations = splitList(value, ',');
            } else if (takes("--dtypes=")) {
                options.dtypes = splitList(value, ',');
            } else if (takes("--reports=")) {
                options.reports = splitList(value, ',');
            } else if (takes("--sizes=")) {
                options.sizes.clear();
                for (const std::string& size : splitList(value, ',')) {
                    const size_t x = size.find('x');
                    if (x == std::string::npos) throw std::invalid_argument("--sizes takes BxF items");
                    options.sizes.emplace_back(std::stoull(size.substr(0, x)), std::stoull(size.substr(x + 1)));
                    if (options.sizes.back().first * options.sizes.back().second > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("--sizes: at most 2^32 - 1 elements");
                }
            } else if (takes("--samples=")) {
                options.samples = std::max(1, std::stoi(value));
            } else if (takes("--pass-us=")) {
                options.pass_us = std::max(100.0, std::stod(value));
            } else if (arg == "--library-only") {
                options.library_only = true;
            } else if (takes("--csv=")) {
                options.csv = value;
            } else {
                throw std::invalid_argument("unknown argument " + arg);
            }
        }
        for (const std::string& name : options.operations) (void)named(kOperations, name);
        for (const std::string& name : options.dtypes) (void)named(kDTypes, name);
        for (const std::string& name : options.reports)
            if (name != "batch" && name != "per_example") throw std::invalid_argument("--reports takes batch, per_example");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, kGpu) != cudaSuccess) {
        std::fprintf(stderr, "no CUDA device\n");
        return 2;
    }
    std::printf("%s; %d samples of %.0f us a row, in turn; cold: another set of tensors every run (*: the fastest cold)\n", properties.name, options.samples, options.pass_us);
    std::vector<std::string> csv = {"operation,dtype,report,batch,features,kernels,shape,launches,registers,blocks_per_sm,local_bytes,compile_ms,bytes,cold_us,warm_us,check"};
    bool ok = true;
    for (const std::string& operation_name : options.operations) {
        const NamedOperation operation = named(kOperations, operation_name);
        const bool metric = Fused::takesRowValue(operation.operation);
        for (const auto& [batch, features] : options.sizes) {
            for (const std::string& report : options.reports) {
                if (metric && report != "batch") continue;  // a metric is one value
                for (const std::string& dtype_name : options.dtypes) {
                    // The reducer by itself is measured on FP32, a raw loss's dtype, whatever --dtypes says.
                    if (operation.operation == Operation::Sum && dtype_name != options.dtypes.front()) continue;
                    const NamedDType dtype = named(kDTypes, operation.operation == Operation::Sum ? "fp32" : dtype_name);
                    if (options.library_only && !metric) continue;
                    try {
                        ok = runCase({operation, dtype, batch, features, report == "per_example"}, options, csv) && ok;
                    } catch (const std::exception& error) {
                        std::printf("\n%s, %s, %s, %lu x %lu: failed: %s\n", operation.title, dtype.name, report.c_str(), static_cast<unsigned long>(batch),
                                    static_cast<unsigned long>(features), error.what());
                        ok = false;
                    }
                }
            }
        }
    }
    if (!options.csv.empty()) {
        std::FILE* const file = std::fopen(options.csv.c_str(), "w");
        if (file == nullptr) {
            std::fprintf(stderr, "cannot write %s\n", options.csv.c_str());
            return 2;
        }
        for (const std::string& line : csv) std::fprintf(file, "%s\n", line.c_str());
        std::fclose(file);
    }
    return ok ? 0 : 1;
}
